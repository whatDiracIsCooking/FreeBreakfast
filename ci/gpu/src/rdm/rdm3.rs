//! One vector's 3-RDM and its two contracted 4-RDMs on the device, the
//! three `n⁶` tensors SC- and PC-NEVPT2 read of a reference state. The port
//! of `cpp-final:src/nevpt2/rdm`'s one-vector `rdms` (its README is the
//! spec), over this crate's two string sets, so any `N_α` and `N_β`.
//!
//! **The layout is PySCF's**, `n⁶` row-major, `(p, q, r, s, t, u)` at
//! `((((p n + q) n + r) n + s) n + t) n + u`:
//!
//! ```text
//! dm3[p, q, r, s, t, u]  = ⟨c| E_pq E_rs E_tu |c⟩
//! f3ca[p, q, r, s, t, u] = Σ_ijk (ki|uj) ⟨c| E_pq E_rs E_tj E_ki |c⟩
//! f3ac[p, q, r, s, t, u] = Σ_ijk (ik|jt) ⟨c| E_pq E_rs E_ju E_ik |c⟩
//! ```
//!
//! spin-summed: dm3 is `fci.rdm.make_dm123`'s raw third (before
//! `reorder_dm123`), and f3ca and f3ac are `mrpt.nevpt2._contract4pdm`'s
//! `'NEVPTkern_cedf_aedf'` and `'NEVPTkern_aedf_ecdf'`, the 4-RDM contracted
//! with the integrals, which is never formed. `(tu|vw)` is `n⁴` row-major
//! `(t, u, v, w)`, chemists' order, as [`crate::sigma`] takes it.
//!
//! **Per tile of determinants K**, one thread a determinant gathers
//! `R[tu, K] = ⟨K|E_tu|c⟩` over K's own lists and
//! `L2[pqrs, K] = ⟨c|E_pq E_rs|K⟩` over K's and then the intermediate
//! string's, both row-major `[·, K]` at the tile's width. Then
//! `dm3 += L2 Rᵀ` is one gemm; per order the consume
//! `W[a, f, K] = Σ_pqx (ax|qp) L2[p, q, x, f, K]` (ca) or
//! `Σ_pqx (ax|qp) L2[p, q, f, x, K]` (ac) is `n²` gemms, one per contracted
//! x and free f, each over the pair pq; and `f3 += L2 Wᵀ` one gemm. The ca
//! order's W is written `(f, a)`-major, so its digest lands each row's last
//! two axes where `'NEVPTkern_cedf_aedf'` wants them with no scatter. After
//! the last tile, per order, fdm2 (`(tu|vw)` contracted with the summed dm3)
//! and PySCF's wedge reconstruction run once, in place on f3. Nothing is
//! atomic and every sum has a fixed order, so a run's result does not
//! depend on scheduling; tiles of another width sum in another order, which
//! moves the result by roundoff alone.
//!
//! **The tile is as wide as the scratch allows**: the scratch the caller
//! passes is the budget, [`rdm3_scratch_len`]`(n, width)` doubles for a
//! tile of `width` determinants, the widest that fits, at most every
//! determinant; the last tile takes the remainder. Its regions are the
//! consume's copy of `(tu|vw)` and fdm2 (`n⁴` each) and the tile's R, L2 and
//! W (`2 n² + n⁴` per determinant).
//!
//! **Between two vectors**, [`trans_rdm3`] is the same gather with L2 over
//! the bra ⟨I| and R over the ket |J⟩, so `dm3 += L2 Rᵀ` is
//! `⟨I|E_pq E_rs E_tu|J⟩` as it stands, and per tile `dm1 += Rᵀ c_I` and
//! `dm2 += L2ᵀ c_J` one gemv each over the tile's slice of the other vector:
//!
//! ```text
//! dm1[p, q]                = ⟨I| E_pq |J⟩
//! dm2[p, q, r, s]          = ⟨I| E_pq E_rs |J⟩
//! dm3[p, q, r, s, t, u]    = ⟨I| E_pq E_rs E_tu |J⟩
//! ```
//!
//! dm2 and dm3 in `make_dm123(I, J)`'s order, dm1 the transpose of its (in
//! dm2's order, [`trans_rdm1`](super::trans_rdm1)'s). No f3: QD-NEVPT2 reads
//! f3ca and f3ac on a root's diagonal alone, which [`rdm3`] gives, so the
//! transition build has no consume, fdm2 or wedge and reads no integrals.
//! Its scratch is R and L2 alone, `n² + n⁴` doubles a determinant, so
//! [`rdm3_scratch_len`]`(n, width)` holds a tile at least `width` wide. At
//! one vector for both, at the same tile width, dm3 is [`rdm3`]'s operation
//! for operation.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut, split_at_mut, wwr_blas_operation,
};

use crate::launch::rdm as launch;
use crate::strings::DeviceStringSet;

/// The doubles of scratch [`rdm3`] takes over `n` orbitals at a tile of
/// `width` determinants: the consume's `(tu|vw)` and fdm2, `n⁴` each, and
/// the tile's R, L2 and W, `2 n² + n⁴` a determinant. A caller budgets
/// `rdm3_scratch_len(n, 1)` at least, and `rdm3_scratch_len(n, n_det)` for
/// one tile.
#[must_use]
pub fn rdm3_scratch_len(n: usize, width: usize) -> usize {
    let (nn, n4) = (n * n, n.pow(4));
    2 * n4 + width * (2 * nn + n4)
}

/// dm3 into `dm3`, f3ca into `f3ca` and f3ac into `f3ac`, each `n⁶`
/// row-major, of the full-layout unit vector `vector` over `alpha` and
/// `beta`, with the integrals `eri`, on `gpu`'s stream with its BLAS (the
/// module's conventions), tiled over the determinants at the widest tile
/// `scratch` holds: [`fb_ci_rdm3_consume_eri`](crate::fb_ci_rdm3_consume_eri)
/// once, per tile [`fb_ci_rdm3_gather`](crate::fb_ci_rdm3_gather) and the
/// gemms, then per order [`fb_ci_rdm3_fdm2`](crate::fb_ci_rdm3_fdm2) and
/// [`fb_ci_rdm3_wedge`](crate::fb_ci_rdm3_wedge). Returns the number of
/// tiles. It does not synchronize.
///
/// # Errors
/// `InvalidConfig` for a vector whose length is not `n_α n_β`;
/// `Unsupported` for a scratch under [`rdm3_scratch_len`]`(n, 1)`, a tile
/// of one determinant; both before anything is enqueued, the outputs
/// untouched. Then the failure of an enqueue, a launch or a gemm.
#[debug_requires(
    eq!(alpha.n_orbitals(), beta.n_orbitals()) && le!(1, alpha.n_orbitals()),
    "the sets span the same orbitals"
)]
#[debug_requires(eq!(eri.len(), alpha.n_orbitals().pow(4)), "eri is n⁴")]
#[debug_requires(
    eq!(dm3.len(), alpha.n_orbitals().pow(6))
        && eq!(f3ca.len(), alpha.n_orbitals().pow(6))
        && eq!(f3ac.len(), alpha.n_orbitals().pow(6)),
    "dm3, f3ca and f3ac are n⁶"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the two sets, the vector and the integrals, the three outputs and the scratch"
)]
pub fn rdm3(
    gpu: &GpuResources,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    vector: &impl DeviceSlice<f64>,
    eri: &impl DeviceSlice<f64>,
    dm3: &mut impl DeviceSliceMut<f64>,
    f3ca: &mut impl DeviceSliceMut<f64>,
    f3ac: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<usize> {
    const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
    const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
    let n = alpha.n_orbitals();
    let (nn, n4) = (n * n, n.pow(4));
    let (n_alpha, n_beta) = (alpha.strings().len(), beta.strings().len());
    let n_det = n_alpha * n_beta;
    if vector.len() != n_det {
        return Err(Error::config(format!(
            "rdm3: the vector holds {} doubles, but {n_alpha} × {n_beta} determinants are {n_det}",
            vector.len()
        )));
    }
    if scratch.len() < rdm3_scratch_len(n, 1) {
        return Err(Error::unsupported(format!(
            "rdm3: a tile of one determinant over {n} orbitals needs {} doubles of scratch, and \
             the scratch holds {}",
            rdm3_scratch_len(n, 1),
            scratch.len()
        )));
    }
    // The widest tile the scratch holds, at most every determinant, and
    // narrow enough that a tile's n² · width, the consume's leading
    // dimension, fits the BLAS's i32.
    let width = ((scratch.len() - rdm3_scratch_len(n, 0)) / (2 * nn + n4))
        .min(n_det)
        .min(i32::MAX as usize / nn);
    let (mut consume, mut rest) = split_at_mut(scratch, n4);
    let (mut fdm2, mut rest) = split_at_mut(&mut rest, n4);
    let (mut r, mut rest) = split_at_mut(&mut rest, nn * width);
    let (mut l2, mut w) = split_at_mut(&mut rest, n4 * width);

    let stream = gpu.stream();
    stream.zero(dm3)?;
    stream.zero(f3ca)?;
    stream.zero(f3ac)?;
    launch::consume_eri(gpu, n, eri, &mut consume)?;
    let mut tiles = 0;
    for begin in (0..n_det).step_by(width) {
        let count = width.min(n_det - begin);
        let mut rt = part_mut(&mut r, 0, count * nn);
        let mut l2t = part_mut(&mut l2, 0, count * n4);
        launch::gather_r_l2(
            gpu,
            n,
            (alpha, beta),
            (begin, count),
            (vector, vector),
            &mut rt,
            &mut l2t,
        )?;
        // count is at most i32::MAX / n², and n⁴ at most 2²⁴: every
        // dimension and leading dimension below fits the BLAS's i32.
        let (nn32, n4_32, c32) = (nn as i32, n4 as i32, count as i32);
        // dm3[pqrs, tu] += Σ_K L2[pqrs, K] R[tu, K]: column-major, dm3 is
        // n² × n⁴ and R and L2 count × n² and count × n⁴.
        gpu.gemm(
            OP_T, OP_N, nn32, n4_32, c32, 1.0, &rt, c32, &l2t, c32, 1.0, dm3, nn32,
        )?;
        // f3 += L2 Wᵀ per order, W the consume's over this tile.
        let mut wt = part_mut(&mut w, 0, count * nn);
        consume_w(gpu, n, count, true, &consume, &l2t, &mut wt)?;
        gpu.gemm(
            OP_T, OP_N, nn32, n4_32, c32, 1.0, &wt, c32, &l2t, c32, 1.0, f3ca, nn32,
        )?;
        consume_w(gpu, n, count, false, &consume, &l2t, &mut wt)?;
        gpu.gemm(
            OP_T, OP_N, nn32, n4_32, c32, 1.0, &wt, c32, &l2t, c32, 1.0, f3ac, nn32,
        )?;
        tiles += 1;
    }
    // fdm2 and the wedge need the fully summed dm3 and f3.
    launch::fdm2(gpu, false, n, eri, &*dm3, &mut fdm2)?;
    launch::wedge(gpu, n, &fdm2, f3ca)?;
    launch::fdm2(gpu, true, n, eri, &*dm3, &mut fdm2)?;
    launch::wedge(gpu, n, &fdm2, f3ac)?;
    Ok(tiles)
}

/// The transition dm1 into `dm1` (`n²`), dm2 into `dm2` (`n⁴`) and dm3 into
/// `dm3` (`n⁶`), each row-major, between the full-layout unit vectors `bra`
/// and `ket` over `alpha` and `beta`, on `gpu`'s stream with its BLAS (the
/// module's conventions), tiled over the determinants at the widest tile of
/// `n² + n⁴` doubles a determinant that `scratch` holds: per tile
/// [`fb_ci_rdm3_gather`](crate::fb_ci_rdm3_gather), dm3's gemm and the dm1
/// and dm2 gemvs. Returns the number of tiles. It does not synchronize.
///
/// # Errors
/// `InvalidConfig` for a bra or a ket whose length is not `n_α n_β`;
/// `Unsupported` for a scratch under `n² + n⁴` doubles, a tile of one
/// determinant; both before anything is enqueued, the outputs untouched.
/// Then the failure of an enqueue, a launch, a gemm or a gemv.
#[debug_requires(
    eq!(alpha.n_orbitals(), beta.n_orbitals()) && le!(1, alpha.n_orbitals()),
    "the sets span the same orbitals"
)]
#[debug_requires(
    eq!(dm1.len(), alpha.n_orbitals().pow(2))
        && eq!(dm2.len(), alpha.n_orbitals().pow(4))
        && eq!(dm3.len(), alpha.n_orbitals().pow(6)),
    "dm1, dm2 and dm3 are n², n⁴ and n⁶"
)]
pub fn trans_rdm3(
    gpu: &GpuResources,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    (bra, ket): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (dm1, dm2, dm3): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<usize> {
    const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
    const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
    let n = alpha.n_orbitals();
    let (nn, n4) = (n * n, n.pow(4));
    let (n_alpha, n_beta) = (alpha.strings().len(), beta.strings().len());
    let n_det = n_alpha * n_beta;
    for (what, v) in [("bra", bra.len()), ("ket", ket.len())] {
        if v != n_det {
            return Err(Error::config(format!(
                "trans_rdm3: the {what} holds {v} doubles, but {n_alpha} × {n_beta} determinants \
                 are {n_det}"
            )));
        }
    }
    let per_det = nn + n4;
    if scratch.len() < per_det {
        return Err(Error::unsupported(format!(
            "trans_rdm3: a tile of one determinant over {n} orbitals needs {per_det} doubles of \
             scratch, and the scratch holds {}",
            scratch.len()
        )));
    }
    // The widest tile the scratch holds, at most every determinant, and
    // within the BLAS's i32.
    let width = (scratch.len() / per_det).min(n_det).min(i32::MAX as usize);
    let (mut r, mut l2) = split_at_mut(scratch, nn * width);

    let stream = gpu.stream();
    stream.zero(dm1)?;
    stream.zero(dm2)?;
    stream.zero(dm3)?;
    let mut tiles = 0;
    for begin in (0..n_det).step_by(width) {
        let count = width.min(n_det - begin);
        let mut rt = part_mut(&mut r, 0, count * nn);
        let mut l2t = part_mut(&mut l2, 0, count * n4);
        launch::gather_r_l2(
            gpu,
            n,
            (alpha, beta),
            (begin, count),
            (bra, ket),
            &mut rt,
            &mut l2t,
        )?;
        // count is at most i32::MAX, and n⁴ at most 2²⁴: every dimension
        // and leading dimension below fits the BLAS's i32.
        let (nn32, n4_32, c32) = (nn as i32, n4 as i32, count as i32);
        // dm3[pqrs, tu] += Σ_K L2[pqrs, K] R[tu, K], as in rdm3.
        gpu.gemm(
            OP_T, OP_N, nn32, n4_32, c32, 1.0, &rt, c32, &l2t, c32, 1.0, dm3, nn32,
        )?;
        // dm1[tu] += Σ_K R[tu, K] bra[K] and dm2[pqrs] += Σ_K L2[pqrs, K]
        // ket[K]: R and L2 are column-major count × n² and count × n⁴.
        let (bra_t, ket_t) = (part(bra, begin, count), part(ket, begin, count));
        gpu.gemv(OP_T, c32, nn32, 1.0, &rt, c32, &bra_t, 1.0, dm1)?;
        gpu.gemv(OP_T, c32, n4_32, 1.0, &l2t, c32, &ket_t, 1.0, dm2)?;
        tiles += 1;
    }
    Ok(tiles)
}

/// One order's consume over a tile of `count` determinants into `w`,
/// `count n²` overwritten:
/// `W[a, f, K] = Σ_pqx consume[x, a, p, q] L2[p, q, x, f, K]` written
/// `(f, a)`-major with `ca`, and `Σ_pqx consume[x, a, p, q]
/// L2[p, q, f, x, K]` written `(a, f)`-major without. One gemm a contracted
/// x and free f, `k` the pair pq, x ascending into each `(·, f)` block:
/// the ac order's blocks interleave, which a strided batch over f, whose
/// operands the wrapper holds apart, cannot write.
fn consume_w(
    gpu: &GpuResources,
    n: usize,
    count: usize,
    ca: bool,
    consume: &impl DeviceSlice<f64>,
    l2: &impl DeviceSlice<f64>,
    w: &mut impl DeviceSliceMut<f64>,
) -> Status {
    const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
    let nn = n * n;
    let nw = n * count;
    // L2[p, q, x, f, K]'s offsets of x and f, and W's of a and f.
    let (x_stride, f_stride) = if ca { (nw, count) } else { (count, nw) };
    let (a_stride, w_stride) = if ca { (count, nw) } else { (nw, count) };
    // As in rdm3: n² · count and every dimension fit the BLAS's i32.
    let (c32, n32, nn32) = (count as i32, n as i32, nn as i32);
    for f in 0..n {
        let mut wf = part_mut(w, f * w_stride, w.len() - f * w_stride);
        for x in 0..n {
            let at = x * x_stride + f * f_stride;
            let a = part(l2, at, l2.len() - at);
            let b = part(consume, x * nn * n, nn * n);
            let beta = if x == 0 { 0.0 } else { 1.0 };
            gpu.gemm(
                OP_N,
                OP_N,
                c32,
                n32,
                nn32,
                1.0,
                &a,
                nn32 * c32,
                &b,
                nn32,
                beta,
                &mut wf,
                a_stride as i32,
            )?;
        }
    }
    Ok(())
}
