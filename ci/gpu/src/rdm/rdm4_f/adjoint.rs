//! [`rdm4_f`](super::rdm4_f)'s adjoint, [`rdm4_f_adjoint`], and its scratch
//! ([`rdm4_f_adjoint_scratch_len`]).

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, le};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, part_mut, split_at_mut};
use fb_recipes::{axpy, symmetrize};

use crate::launch::rdm as launch;
use crate::rdm::rdm3::{Parity, not_over_a_space, rdm3_adjoint_scratch_len, trans_rdm3_adjoint};
use crate::rdm::{scratch_len, trans_rdm1};
use crate::sigma::Layout;
use crate::strings::DeviceStringSet;

/// The doubles of scratch [`rdm4_f_adjoint`] takes over `n` orbitals and
/// `n_det` determinants, at a tile of `width`.
///
/// They are F|c⟩ and [`trans_rdm3_adjoint`]'s two bars, `n_det` each, and the
/// larger of that adjoint's own, [`rdm3_adjoint_scratch_len`]'s without the
/// f3 bars, and f̄'s, two `n²` and [`trans_rdm1`]'s [`scratch_len`], which
/// share one region. A caller budgets
/// `rdm4_f_adjoint_scratch_len(n, n_det, 1)` at least, and with `width`
/// every walked determinant for one tile. No region depends on the
/// vector's parity.
///
/// ```
/// use fb_ci::rdm::{Parity, rdm3_adjoint_scratch_len, rdm4_f_adjoint_scratch_len};
///
/// let dm3s = rdm3_adjoint_scratch_len(6, 400, 400, Parity::None, false);
/// assert_eq!(rdm4_f_adjoint_scratch_len(6, 400, 400), 3 * 400 + dm3s);
/// ```
#[must_use]
pub fn rdm4_f_adjoint_scratch_len(n: usize, n_det: usize, width: usize) -> usize {
    let dm3s = rdm3_adjoint_scratch_len(n, n_det, width, Parity::None, false);
    3 * n_det + dm3s.max(2 * n * n + scratch_len(n, n_det))
}

/// What [`rdm4_f_adjoint`] is taken at: [`rdm4_f`](super::rdm4_f)'s own
/// inputs, by its names.
pub struct Rdm4FInputs<'a, C, F> {
    /// The α strings' set.
    pub alpha: &'a DeviceStringSet<'a>,
    /// The β strings' set, over the same orbitals.
    pub beta: &'a DeviceStringSet<'a>,
    /// The CI vector c, `n_α n_β` in the full layout.
    pub vector: &'a C,
    /// The vector's swap parity, as its caller declares it.
    pub parity: Parity,
    /// The symmetric active operator f, `n²`.
    pub f: &'a F,
}

/// The adjoint of [`rdm4_f`](super::rdm4_f): the bars of E = ⟨dm4f̄, dm4f⟩ added onto the
/// vector's and onto f's; returns the number of tiles.
///
/// With `dm4f_bar`, `n⁶` in dm4f's layout, the vector's bar is added onto
/// `vector_bar`, `n_α n_β`, and f's onto `f_bar`, `n²`, on `gpu`'s stream
/// with its BLAS. It does not synchronize. With
/// `X = Σ dm4f̄[p, q, r, s, t, u] E_pq E_rs E_tu`, E is ⟨c| X F |c⟩, and
/// [`trans_rdm3_adjoint`] of `dm4f_bar` between ⟨c| and F|c⟩ gives
///
/// ```text
/// b = X F |c⟩        k = Xᵀ |c⟩
/// c̄ += b + F k       f̄_wx += ½ (⟨k| E_wx |c⟩ + ⟨k| E_xw |c⟩)
/// ```
///
/// F|c⟩ and F k are each one pass of
/// [`fb_ci_rdm3_dm1_adjoint`](crate::fb_ci_rdm3_dm1_adjoint), which adds
/// `Σ_wx f_wx E_wx v`, and ⟨k|E_wx|c⟩ is [`trans_rdm1`]'s.
///
/// **c̄ is raw**, ∂E/∂c with no projection against c. **f̄ is symmetric**,
/// to be paired with a symmetric δf over every ordered pair,
/// `δE = Σ_wx f̄_wx δf_wx`.
///
/// The tile is [`trans_rdm3_adjoint`]'s, the widest `scratch` holds past
/// [`rdm4_f_adjoint_scratch_len`]'s other regions, at most every
/// determinant. F|c⟩ shares the vector's parity: declared over one set for
/// both spins, the tiles walk the triangle alone.
///
/// # Errors
/// `Unsupported` over a restricted space, whose tables the α set carries;
/// `InvalidConfig` for a vector whose length is not `n_α n_β`;
/// `Unsupported` for a scratch under
/// [`rdm4_f_adjoint_scratch_len`]`(n, n_α n_β, 1)`; each before anything is
/// enqueued, the outputs untouched. Then the failure of an enqueue, a
/// launch or a BLAS call.
#[debug_requires(
    eq!(at.alpha.n_orbitals(), at.beta.n_orbitals()) && le!(1, at.alpha.n_orbitals()),
    "the sets span the same orbitals"
)]
#[debug_requires(
    eq!(at.f.len(), at.alpha.n_orbitals().pow(2)) && eq!(f_bar.len(), at.f.len()),
    "f and f_bar are n²"
)]
#[debug_requires(eq!(dm4f_bar.len(), at.alpha.n_orbitals().pow(6)), "dm4f_bar is n⁶")]
#[debug_requires(eq!(vector_bar.len(), at.vector.len()), "vector_bar is the vector's")]
pub fn rdm4_f_adjoint(
    gpu: &GpuResources,
    at: &Rdm4FInputs<'_, impl DeviceSlice<f64>, impl DeviceSlice<f64>>,
    dm4f_bar: &impl DeviceSlice<f64>,
    vector_bar: &mut impl DeviceSliceMut<f64>,
    f_bar: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<usize> {
    let Rdm4FInputs {
        alpha,
        beta,
        vector,
        parity,
        f,
    } = *at;
    let n = alpha.n_orbitals();
    let nn = n * n;
    let (n_alpha, n_beta) = (alpha.strings().len(), beta.strings().len());
    let n_det = n_alpha * n_beta;
    not_over_a_space("rdm4_f_adjoint", alpha)?;
    if vector.len() != n_det {
        return Err(Error::config(format!(
            "rdm4_f_adjoint: the vector holds {} doubles, but {n_alpha} × {n_beta} determinants \
             are {n_det}",
            vector.len()
        )));
    }
    let least = rdm4_f_adjoint_scratch_len(n, n_det, 1);
    if scratch.len() < least {
        return Err(Error::unsupported(format!(
            "rdm4_f_adjoint: a tile of one determinant over {n} orbitals and {n_det} \
             determinants needs {least} doubles of scratch, and the scratch holds {}",
            scratch.len()
        )));
    }
    let (mut ket, mut rest) = split_at_mut(scratch, n_det);
    let (mut bra_bar, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut ket_bar, mut rest) = split_at_mut(&mut rest, n_det);
    let all = launch::Span {
        n,
        alpha,
        beta,
        space: None,
        begin: 0,
        count: n_det,
    };
    gpu.stream().zero(&mut ket)?;
    launch::dm1_adjoint(gpu, false, &all, f, vector, &mut ket)?;
    let tiles = trans_rdm3_adjoint(
        gpu,
        (alpha, beta),
        (vector, &ket),
        (parity, parity),
        dm4f_bar,
        (&mut bra_bar, &mut ket_bar),
        &mut rest,
    )?;
    axpy(gpu, 1.0, &bra_bar, vector_bar)?;
    launch::dm1_adjoint(gpu, false, &all, f, &ket_bar, vector_bar)?;

    let (mut gamma, mut rest) = split_at_mut(&mut rest, nn);
    let (mut half, mut rest) = split_at_mut(&mut rest, nn);
    trans_rdm1(
        gpu,
        (alpha, beta),
        Layout::Full,
        &ket_bar,
        vector,
        &mut gamma,
        &mut rest,
    )?;
    let symmetric = (0.5, fb_recipes::Parity::Symmetric);
    symmetrize(gpu, n, symmetric, &gamma, &mut half)?;
    axpy(gpu, 1.0, &half, &mut part_mut(f_bar, 0, nn))?;
    Ok(tiles)
}
