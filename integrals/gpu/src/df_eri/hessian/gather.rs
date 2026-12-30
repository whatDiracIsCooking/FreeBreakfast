//! Rotates a localized batch's store columns and gathers the rows the fitted
//! pair norm keeps.

use std::ops::Range;

use fb_core::error_handling::Result;
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, OP_N, OP_T, Ring, blas_extent, part,
    part_mut, split_at_mut,
};

#[cfg(doc)]
use super::Localized;
#[cfg(doc)]
use crate::df_eri::EriManager;
use crate::df_eri::layout::Regions;
use crate::stride;

/// A localized batch's columns `js` of `store` (`n_aux × n_occ × n_occ` at
/// C, [`EriManager::hessian`]'s layout), rotated by `rot` (U on the
/// device, `n_occ²`), and its gathered rows ([`Localized`]): returns the
/// rows as runs `(g, a, len)`, rows `a..a + len` at gathered rows `g..g +
/// len` in increasing order, and their count `ob`, and leaves in `cf` the
/// rotated columns over the gathered rows, `S′_ab` at `Q + n_aux (g + ob
/// jl)` for `b = j0 + jl` and row a gathered at g. `r`, `x` and the
/// pinned `h_pairs` (a column) and `h_x` are its scratch, which the walk
/// rewrites after it:
///
/// 1. `Ŝ = S U[:, js]`, `(n_aux n_occ) × jb`, through `cf` a run of at
///    most `columns` store columns at a time, then `S′_b = Ŝ_b U`, a
///    batch over b, at `r`'s second block of `n_aux n_occ jb`;
/// 2. `N = Lᵀ S′` at its third block, a panel of L's columns at a time
///    copied into `x` with their upper rows zeroed (the factor's buffer
///    keeps the metric's upper triangle), and `‖N_ab‖²` at its first;
/// 3. those down, the rows on the host, and `cf` packed from `S′` a run
///    at a time.
#[expect(clippy::too_many_arguments, reason = "a localized batch's inputs")]
#[expect(clippy::too_many_lines, reason = "the gathered rows, step for step")]
#[expect(clippy::type_complexity, reason = "the runs and their count, as above")]
pub(super) fn gather(
    gpu: &GpuResources,
    ring: &ForkStream,
    (pinned, lp, h_pairs, h_x): (&mut PinnedBuf<u8>, &Regions, usize, usize),
    (store, tau): (&[f64], f64),
    (cf, r, x): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    (rot, l_fac): (&impl DeviceSlice<f64>, &DeviceBuf<f64>),
    (q, o, columns): (usize, usize, usize),
    js: &Range<usize>,
) -> Result<(Vec<(usize, usize, usize)>, usize)> {
    let (j0, jb) = (js.start, js.len());
    let whole = q * o * jb;
    let (qi, oi, jbi, qoi) = (
        blas_extent("q", q)?,
        blas_extent("o", o)?,
        blas_extent("jb", jb)?,
        blas_extent("q * o", q * o)?,
    );
    // Ŝ = S U[:, js], a run of store columns at a time through cf.
    for cut in chunk_ranges(0..o, columns) {
        let (c0, nc) = (cut.start, cut.len());
        let h_col = pinned.tenant(&lp.span::<f64>(h_pairs, q * o));
        let from = &store[q * o * c0..][..q * o * nc];
        let to = &mut part_mut(&mut *cf, 0, q * o * nc);
        drop(Ring::upload_chunked(gpu.stream(), ring, h_col, from, to, true)?.home()?);
        gpu.gemm(
            OP_N,
            OP_N,
            qoi,
            jbi,
            blas_extent("nc", nc)?,
            1.0,
            &part(&*cf, 0, q * o * nc),
            qoi,
            &part(rot, c0 + o * j0, o * jb - c0),
            oi,
            if c0 == 0 { 0.0 } else { 1.0 },
            &mut part_mut(&mut *r, 0, whole),
            qoi,
        )?;
    }
    // S′_b = Ŝ_b U into the second block.
    {
        let (hat, mut turned) = split_at_mut(&mut *r, whole);
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            qi,
            oi,
            oi,
            1.0,
            &hat,
            qi,
            stride("q * o", q * o)?,
            rot,
            oi,
            0,
            0.0,
            &mut part_mut(&mut turned, 0, whole),
            qi,
            stride("q * o", q * o)?,
            jbi,
        )?;
    }
    // N = Lᵀ S′ into the third block, a panel of L's lower columns at a
    // time, then ‖N_ab‖² into the first.
    let pw = q.min(x.len() / q);
    for cut in chunk_ranges(0..q, pw) {
        let (p0, pn) = (cut.start, cut.len());
        let mut panel = part_mut(&mut *x, 0, q * pn);
        gpu.stream().zero(&mut panel)?;
        for c in 0..pn {
            let col = p0 + c;
            gpu.stream().copy_device(
                &mut part_mut(&mut panel, q * c + col, q - col),
                &part(l_fac, col + q * col, q - col),
            )?;
        }
        let (turned, mut below) = split_at_mut(&mut *r, 2 * whole);
        let oi_jbi = blas_extent("o * jb", o * jb)?;
        gpu.gemm(
            OP_T,
            OP_N,
            blas_extent("pn", pn)?,
            oi_jbi,
            qi,
            1.0,
            &part(&*x, 0, q * pn),
            qi,
            &part(&turned, whole, whole),
            qi,
            0.0,
            &mut part_mut(&mut below, p0, whole - p0),
            qi,
        )?;
    }
    {
        let (mut first, rest) = split_at_mut(&mut *r, 2 * whole);
        let norms = part(&rest, 0, whole);
        let q_64 = stride("q", q)?;
        gpu.gemm_strided_batched(
            OP_T,
            OP_N,
            1,
            1,
            qi,
            1.0,
            &norms,
            qi,
            q_64,
            &norms,
            qi,
            q_64,
            0.0,
            &mut part_mut(&mut first, 0, o * jb),
            1,
            1,
            blas_extent("o * jb", o * jb)?,
        )?;
    }
    ring.fork_from(gpu.stream())?;
    let home = pinned.tenant(&lp.span::<f64>(h_x, o * jb));
    let home = ring_wait!(ring.stream().download(home, &part(&*r, 0, o * jb))?)?;
    ring.record_join()?;
    ring.join_into(gpu.stream())?;
    // Row a is kept when some b of the batch has a pair at or past τ, and
    // the batch's own rows always.
    let keep: Vec<bool> = (0..o)
        .map(|a| js.contains(&a) || (0..jb).any(|jl| home[a + o * jl] >= tau * tau))
        .collect();
    drop(home);
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    let mut ob = 0;
    for a in (0..o).filter(|&a| keep[a]) {
        match runs.last_mut() {
            Some((_, a0, len)) if *a0 + *len == a => *len += 1,
            _ => runs.push((ob, a, 1)),
        }
        ob += 1;
    }
    // cf packed from S′ a run at a time.
    let obi = blas_extent("q * ob", q * ob)?;
    for &(g, a, len) in &runs {
        let turned = part(&*r, whole + q * a, whole - q * a);
        gpu.stream().copy_2d(
            &mut part_mut(&mut *cf, q * g, q * ob * jb - q * g),
            obi,
            &turned,
            qoi,
            blas_extent("q * len", q * len)?,
            jbi,
        )?;
    }
    Ok((runs, ob))
}
