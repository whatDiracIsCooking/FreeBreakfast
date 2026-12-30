//! Contracts one aux block's X into a run's derivative J/K terms.

use std::ops::Range;

use fb_core::error_handling::Status;
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::budget::DeviceTenant;
use fb_core_gpu::device::{
    DeviceSliceMut, GpuResources, OP_N, OP_T, Part, PartMut, blas_extent, part, part_mut,
};

#[cfg(doc)]
use super::blocks::walk_blocks;
use crate::df_eri::EriDims;
#[cfg(doc)]
use crate::df_eri::EriManager;

/// What one aux block's X adds to a run's terms at one left factor `c`
/// (`n_ao × o`) against R's fitted pairs `cf` (`c_R`, `n_aux × o n_ao` at
/// `P + n_aux (j + o n)`), through `∂(mn|P)/∂A_k = −[m on A] X_mn − [n on
/// A] X_nm + [P on A] (X_mn + X_nm)`: K's `Σ_j T^x_Lj c_Rjᵀ` into `kh`,
/// every run coordinate's `n_ao²` slab; with `coulomb`, `(d, jh)`, the
/// half `Σ_P d_P ([P on A] X − [m on A] X)` of `T^x d` into `jh`; with
/// `fit`, `(D, g)`, `u^x`'s rows into `g` (`n_aux` a coordinate). `own`
/// is the block's atom when it is in the run, which reads the block
/// whole, and X's rows are `(r0, n_row)` (every row of a run atom's
/// block, the run's alone of a block outside it, [`walk_blocks`]). `e`,
/// `zb`, `zv`, `za`, `cfb` and `fm` are the layout's regions of those
/// names, the block's scratch.
///
/// `nr` is K's right side's width: `n_ao` for K's own `n_ao²` slabs, or
/// R's `k` with R folded in ([`EriManager::jk_derivative_first_order`]):
/// `cf` then holds `c_R R` (`n_aux × o k` at `P + n_aux (i + o j)`), every
/// term is the same gemm with `k` columns where it had `n_ao`, and `kh`'s
/// slabs are `n_ao × k`, `K R`, coordinate `xl` at `n_ao k xl`. J's half
/// stays `n_ao²` a coordinate.
#[expect(
    clippy::too_many_arguments,
    reason = "the block's inputs and its regions spelled out"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the block's three kinds of term, step for step"
)]
pub(super) fn contract_block(
    gpu: &GpuResources,
    (d, orbital, run, nb_max): (&EriDims, &[Range<usize>], &Range<usize>, usize),
    (own, funcs, (r0, n_row)): (Option<usize>, &Range<usize>, (usize, usize)),
    (x, cf, c, (o, nr)): (
        &DeviceTenant<f64>,
        &DeviceTenant<f64>,
        Part<'_, f64>,
        (usize, usize),
    ),
    [e, zb, zv, za, cfb, fm]: [&mut DeviceTenant<f64>; 6],
    kh: &mut impl DeviceSliceMut<f64>,
    mut coulomb: Option<(Part<'_, f64>, PartMut<'_, f64>)>,
    mut fit: Option<(Part<'_, f64>, PartMut<'_, f64>)>,
) -> Status {
    let (n, q) = (d.n_ao, d.n_aux);
    let (n2, no, nnr, onr) = (n * n, n * o, n * nr, o * nr);
    let (ni, qi, n2i, oi, nri) = (
        blas_extent("n", n)?,
        blas_extent("q", q)?,
        blas_extent("n2", n2)?,
        blas_extent("o", o)?,
        blas_extent("nr", nr)?,
    );
    let (p0, nb) = (funcs.start, funcs.len());
    let nbi = blas_extent("nb", nb)?;
    let cb = part(cf, p0, q * onr - p0);
    if let Some(block_atom) = own {
        // Zb_P,ln = Σ_i c_P,in C_li at p + nb (l + n n'), and Zv
        // the same at l + n (p + nb n').
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            nbi,
            ni,
            oi,
            1.0,
            &cb,
            qi,
            i64::from(qi) * i64::from(oi),
            &c,
            ni,
            0,
            0.0,
            &mut *zb,
            nbi,
            i64::from(nbi) * i64::from(ni),
            nri,
        )?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            ni,
            nbi,
            oi,
            1.0,
            &c,
            ni,
            0,
            &cb,
            qi,
            i64::from(qi) * i64::from(oi),
            0.0,
            &mut *zv,
            ni,
            i64::from(ni) * i64::from(nbi),
            nri,
        )?;
        for k in 0..3 {
            let xk = part(x, k * n2 * nb, n2 * nb);
            // E, X[k] transposed: at r + n c + n² p it is
            // X[k][c][r][p], the derivative on the column's centre.
            fb_recipes::transpose(gpu, (nb, n2, 1), &xk, &mut part_mut(&mut *e, 0, n2 * nb))?;
            let ek = part(e, 0, n2 * nb);
            // [P on A]: the block's own atom, in the run.
            {
                let xl = 3 * (block_atom - run.start) + k;
                let (at, atk) = (xl * n2, xl * nnr);
                if let Some((dv, jh)) = coulomb.as_mut() {
                    gpu.gemv(
                        OP_T,
                        nbi,
                        n2i,
                        1.0,
                        &xk,
                        nbi,
                        &part(&*dv, p0, nb),
                        1.0,
                        &mut part_mut(&mut *jh, at, n2),
                    )?;
                }
                if let Some((dm, g)) = fit.as_mut() {
                    gpu.gemv(
                        OP_N,
                        nbi,
                        n2i,
                        2.0,
                        &xk,
                        nbi,
                        &*dm,
                        1.0,
                        &mut part_mut(&mut *g, p0 + q * xl, nb),
                    )?;
                }
                let nbi_ni = blas_extent("nb * n", nb * n)?;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    ni,
                    nri,
                    nbi_ni,
                    1.0,
                    &xk,
                    nbi_ni,
                    &*zb,
                    nbi_ni,
                    1.0,
                    &mut part_mut(&mut *kh, atk, nnr),
                    ni,
                )?;
                let ni_nbi = blas_extent("n * nb", n * nb)?;
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    nri,
                    ni_nbi,
                    1.0,
                    &ek,
                    ni,
                    &*zv,
                    ni_nbi,
                    1.0,
                    &mut part_mut(&mut *kh, atk, nnr),
                    ni,
                )?;
            }
        }
    }
    // [m on A]: every run atom's orbital rows of X; K's
    // through Y_m,(P,i) = Σ_l X_ml,P C_li at
    // p + nc (i + o (m − m0)), then −Σ_(P,i) Y c_P,in
    // against B's rows of c packed, at p + nc (i + o n'),
    // the block's functions `nc` at a time, at most the
    // largest atom's, which the packed rows' room holds.
    for cut in chunk_ranges(0..nb, nb_max) {
        let (c0, nc) = (cut.start, cut.len());
        let nci = blas_extent("nc", nc)?;
        let cc = part(cf, p0 + c0, q * onr - p0 - c0);
        let onri = blas_extent("onr", onr)?;
        gpu.stream().copy_2d(&mut *cfb, nci, &cc, qi, nci, onri)?;
        for k in 0..3 {
            for a in run.clone() {
                let ma = &orbital[a];
                let w = ma.len();
                if w == 0 {
                    continue;
                }
                let (m0, wi) = (ma.start, blas_extent("w", w)?);
                let xl = 3 * (a - run.start) + k;
                let (at, atk) = (xl * n2, xl * nnr);
                let at_x = nb * (k * n_row * n + n * (m0 - r0)) + c0;
                let xa = part(x, at_x, nb * n * w - c0);
                if let Some((dv, jh)) = coulomb.as_mut() {
                    let ni_wi = blas_extent("n * w", n * w)?;
                    gpu.gemv(
                        OP_T,
                        nci,
                        ni_wi,
                        -1.0,
                        &xa,
                        nbi,
                        &part(&*dv, p0 + c0, nc),
                        1.0,
                        &mut part_mut(&mut *jh, at + n * m0, n * w),
                    )?;
                }
                if let Some((dm, g)) = fit.as_mut() {
                    gpu.gemv(
                        OP_N,
                        nci,
                        blas_extent("n * w", n * w)?,
                        -2.0,
                        &xa,
                        nbi,
                        &part(&*dm, n * m0, n * w),
                        1.0,
                        &mut part_mut(&mut *g, p0 + c0 + q * xl, nc),
                    )?;
                }
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    nci,
                    oi,
                    ni,
                    1.0,
                    &xa,
                    nbi,
                    i64::from(nbi) * i64::from(ni),
                    &c,
                    ni,
                    0,
                    0.0,
                    &mut *fm,
                    nci,
                    i64::from(nci) * i64::from(oi),
                    wi,
                )?;
                let nci_oi = blas_extent("nc * o", nc * o)?;
                gpu.gemm(
                    OP_T,
                    OP_N,
                    wi,
                    nri,
                    nci_oi,
                    -1.0,
                    &part(fm, 0, nc * o * w),
                    nci_oi,
                    &*cfb,
                    nci_oi,
                    1.0,
                    &mut part_mut(&mut *kh, atk + m0, nnr - m0),
                    ni,
                )?;
            }
        }
    }
    // [l on A]: every run atom's K term over l on A alone,
    // `−Σ_(l on A, P) X_lm,P Z_P,ln`, by one gemm of
    // contraction `w nb`: Za_(l,P),n = Σ_i C_li c_P,in over
    // A's rows l, at (l − m0) + w (p + nb n'), once for the
    // three k, and X[k]'s rows on A transposed into E, at
    // m + n ((l − m0) + w p).
    for a in run.clone() {
        let ma = &orbital[a];
        let w = ma.len();
        if w == 0 {
            continue;
        }
        let (m0, wi) = (ma.start, blas_extent("w", w)?);
        let wb = blas_extent("w * nb", w * nb)?;
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            wi,
            nbi,
            oi,
            1.0,
            &part(&c, m0, no - m0),
            ni,
            0,
            &cb,
            qi,
            i64::from(qi) * i64::from(oi),
            0.0,
            &mut *za,
            wi,
            i64::from(wb),
            nri,
        )?;
        for k in 0..3 {
            let atk = (3 * (a - run.start) + k) * nnr;
            let xa = part(x, nb * (k * n_row * n + n * (m0 - r0)), nb * n * w);
            fb_recipes::transpose(
                gpu,
                (nb, n * w, 1),
                &xa,
                &mut part_mut(&mut *e, 0, n * w * nb),
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                nri,
                wb,
                -1.0,
                &part(e, 0, n * w * nb),
                ni,
                &part(za, 0, w * nb * nr),
                wb,
                1.0,
                &mut part_mut(&mut *kh, atk, nnr),
                ni,
            )?;
        }
    }
    Ok(())
}
