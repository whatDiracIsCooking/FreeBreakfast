//! One vector's 4-RDM contracted with a one-body operator in its last
//! generator, CASPT2's dm4f (`docs/caspt2.md`, "Conventions and layouts"),
//! `n⁶` row-major as [`trans_rdm3`]'s dm3:
//!
//! ```text
//! dm4f[p, q, r, s, t, u] = Σ_wx f_wx ⟨c| E_pq E_rs E_tu E_wx |c⟩ = ⟨c| E_pq E_rs E_tu |Fc⟩
//! ```
//!
//! `F = Σ_wx f_wx E_wx`, so dm4f is [`trans_rdm3`]'s dm3 between ⟨c| and
//! F|c⟩, and the 4-RDM is never held. F|c⟩ takes one gather and one gemv:
//! [`fb_ci_rdm3_gather_phi`](crate::fb_ci_rdm3_gather_phi) writes
//! `Φ[J, pq] = ⟨c|E_pq|J⟩ = ⟨J|E_qp|c⟩`, and `Fc = Φ f`, which is
//! `Σ_pq f_pq E_qp |c⟩`, F|c⟩ for the symmetric f the page fixes. F is
//! spin-free, so F|c⟩ keeps the vector's string sets and swap parity, and
//! the transition folds as one vector's would: over the triangle Φ's rows
//! are the triangle's, F|c⟩'s triangle is two gemvs a string, and its other
//! half is [`fb_ci_rdm3_mirror`](crate::fb_ci_rdm3_mirror)'s.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut, split_at_mut, wwr_blas_operation,
};

use super::rdm3::{Parity, folds, sigma, trans_fixed, trans_rdm3, walked};
use crate::launch::rdm as launch;
use crate::launch::rdm::{ONE_HOP_MAX_ORBITALS, wedge_rows};
use crate::strings::DeviceStringSet;

const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// The doubles of scratch [`rdm4_f`] takes over `n` orbitals and `n_det`
/// determinants of a vector declared `parity`, at a tile of `width`: F|c⟩,
/// `n_det`, the transition dm1 and dm2 [`trans_rdm3`] writes beside dm3,
/// `n² + n⁴`, and [`trans_rdm3`]'s own, its fixed regions (the bra's Φ,
/// which holds the vector's Φ for F|c⟩ first, the pair indices and Out) and
/// its tile of `n² + P` doubles a determinant, `P = n² (n² + 1) / 2`. A
/// caller budgets `rdm4_f_scratch_len(n, n_det, 1, parity)` at least, and
/// with `width` every walked determinant for one tile. A call that cannot
/// fold, a declared parity over two sets, takes [`Parity::None`]'s.
///
/// ```
/// use fb_ci::rdm::{Parity, rdm4_f_scratch_len};
///
/// // A tile is n² + P doubles a determinant: 16 + 136 at four orbitals.
/// let one = rdm4_f_scratch_len(4, 36, 1, Parity::None);
/// assert_eq!(rdm4_f_scratch_len(4, 36, 36, Parity::None) - one, 35 * 152);
/// // Folded, Φ holds the triangle's 21 rows of 16 doubles, not 36.
/// assert_eq!(one - rdm4_f_scratch_len(4, 36, 1, Parity::Even), 15 * 16);
/// ```
#[debug_requires(
    parity == Parity::None || n_det.isqrt().pow(2) == n_det,
    "a declared parity is over one set for both spins, m² determinants"
)]
#[must_use]
pub fn rdm4_f_scratch_len(n: usize, n_det: usize, width: usize, parity: Parity) -> usize {
    let nn = n * n;
    let fixed = trans_fixed(n, n_det, parity != Parity::None);
    n_det + nn + n.pow(4) + fixed + width * (nn + wedge_rows(n))
}

/// dm4f into `dm4f`, `n⁶` row-major (the module's layout), of the
/// full-layout unit vector `vector` over `alpha` and `beta` and the active
/// operator `f`, `n²` row-major, on `gpu`'s stream with its BLAS: F|c⟩ by
/// [`fb_ci_rdm3_gather_phi`](crate::fb_ci_rdm3_gather_phi) and Φ's gemv
/// into the scratch, then [`trans_rdm3`] of the vector and F|c⟩, tiled
/// over the determinants at the widest tile `scratch` holds past
/// [`rdm4_f_scratch_len`]`(n, n_det, 0, parity)`. Returns the number of
/// tiles. It does not synchronize.
///
/// `f` is read as `Σ_pq f_pq E_qp`, F for a symmetric f. `parity` is the
/// vector's, as [`rdm3`](super::rdm3)'s: [`Parity::Even`] or
/// [`Parity::Odd`] over one set for both spins walks the triangle alone,
/// its tiles counting triangle elements; anything else walks every
/// determinant.
///
/// # Errors
/// `InvalidConfig` for a vector whose length is not `n_α n_β`;
/// `Unsupported` for more than 16 orbitals, the one-hop kernels' bound, and
/// for a scratch under [`rdm4_f_scratch_len`]`(n, n_α n_β, 1, parity)`, a
/// tile of one determinant; each before anything is enqueued, `dm4f`
/// untouched. Then the failure of an enqueue, a launch, a gemm or a gemv.
#[debug_requires(
    eq!(alpha.n_orbitals(), beta.n_orbitals()) && le!(1, alpha.n_orbitals()),
    "the sets span the same orbitals"
)]
#[debug_requires(eq!(f.len(), alpha.n_orbitals().pow(2)), "f is n²")]
#[debug_requires(eq!(dm4f.len(), alpha.n_orbitals().pow(6)), "dm4f is n⁶")]
pub fn rdm4_f(
    gpu: &GpuResources,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (vector, parity): (&impl DeviceSlice<f64>, Parity),
    f: &impl DeviceSlice<f64>,
    dm4f: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<usize> {
    let n = alpha.n_orbitals();
    let nn = n * n;
    let (n_alpha, n_beta) = (alpha.strings().len(), beta.strings().len());
    let n_det = n_alpha * n_beta;
    if vector.len() != n_det {
        return Err(Error::config(format!(
            "rdm4_f: the vector holds {} doubles, but {n_alpha} × {n_beta} determinants are \
             {n_det}",
            vector.len()
        )));
    }
    if n > ONE_HOP_MAX_ORBITALS {
        return Err(Error::unsupported(format!(
            "rdm4_f: {n} orbitals, past the one-hop kernels' {ONE_HOP_MAX_ORBITALS}"
        )));
    }
    let folded = folds(alpha, beta, (parity, parity));
    let walks = if folded { parity } else { Parity::None };
    let least = rdm4_f_scratch_len(n, n_det, 1, walks);
    if scratch.len() < least {
        return Err(Error::unsupported(format!(
            "rdm4_f: a tile of one determinant over {n} orbitals and {n_det} determinants needs \
             {least} doubles of scratch, and the scratch holds {}",
            scratch.len()
        )));
    }
    let (mut ket, mut rest) = split_at_mut(scratch, n_det);
    let (mut dm2f, mut rest) = split_at_mut(&mut rest, nn);
    let (mut dm3f, mut rest) = split_at_mut(&mut rest, n.pow(4));
    // The vector's Φ sits where trans_rdm3 gathers its bra's, at the same
    // rows, so it fits that region.
    let mut phi = part_mut(&mut rest, 0, nn * walked(n_det, folded));
    launch::gather_phi(gpu, folded, n, (alpha, beta), None, vector, &mut phi)?;
    if folded {
        folded_ket(gpu, (n, n_alpha, sigma(folded, parity)), &phi, f, &mut ket)?;
    } else {
        // n² is at most 2⁸ and the determinants within the gather's i32.
        let (nn32, d32) = (nn as i32, n_det as i32);
        gpu.gemv(OP_T, nn32, d32, 1.0, &phi, nn32, f, 0.0, &mut ket)?;
    }
    trans_rdm3(
        gpu,
        (alpha, beta),
        (vector, &ket),
        (parity, parity),
        (&mut dm2f, &mut dm3f, dm4f),
        &mut rest,
    )
}

/// F|c⟩ into the full-layout `ket`, `m²` over one set of `m` strings, from
/// a folded Φ, `m (m + 1) / 2 × n²` row-major over the triangle's rows, of a
/// vector of swap parity `sigma`, and `f`: string a's rows `(a, 0..a)` into
/// `ket(a, 0..a)` at twice their value and its row `(a, a)` into
/// `ket(a, a)`, the rest zero, which the mirror's `(y + σ S y) / 2` makes
/// the whole vector. Two gemvs a string, and the mirror.
fn folded_ket(
    gpu: &GpuResources,
    (n, m, sigma): (usize, usize, i32),
    phi: &impl DeviceSlice<f64>,
    f: &impl DeviceSlice<f64>,
    ket: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let nn = n * n;
    // n² is at most 2⁸, and a string's rows at most m, within the gather's
    // i32.
    let nn32 = nn as i32;
    gpu.stream().zero(ket)?;
    for a in 0..m {
        let row = a * (a + 1) / 2 * nn;
        if a > 0 {
            let lower = part(phi, row, a * nn);
            let mut own = part_mut(ket, a * m, a);
            gpu.gemv(OP_T, nn32, a as i32, 2.0, &lower, nn32, f, 0.0, &mut own)?;
        }
        let diagonal = part(phi, row + a * nn, nn);
        let mut own = part_mut(ket, a * m + a, 1);
        gpu.gemv(OP_T, nn32, 1, 1.0, &diagonal, nn32, f, 0.0, &mut own)?;
    }
    launch::mirror(gpu, sigma, m, ket)
}
