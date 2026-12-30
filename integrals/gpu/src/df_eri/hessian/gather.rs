//! Rotates a localized batch's store columns and gathers the rows the fitted
//! pair norm keeps.

use std::ops::Range;

use fb_core::error_handling::{Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::budget::{DeviceBuf, DeviceTenant, PinnedBuf};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, OP_N, OP_T, Ring, blas_extent, part, part_mut,
    split_at_mut,
};

#[cfg(doc)]
use super::Localized;
#[cfg(doc)]
use crate::df_eri::EriManager;
use crate::df_eri::layout::Regions;
use crate::stride;

/// What a localized run's batches read ([`Localized`]), the same at every
/// batch.
pub(super) struct Rotated<'a> {
    /// The store at C, `n_aux × n_occ × n_occ` on the host
    /// ([`EriManager::hessian`]'s layout).
    pub(super) store: &'a [f64],
    /// τ, the fitted pair norm a row is kept at.
    pub(super) tau: f64,
    /// U on the device, `n_occ²`.
    pub(super) rot: &'a DeviceTenant<f64>,
    /// The fit's factor L, whose buffer keeps the metric's upper triangle.
    pub(super) l_fac: &'a DeviceBuf<f64>,
    /// `n_aux`.
    pub(super) q: usize,
    /// `n_occ`.
    pub(super) o: usize,
    /// The store columns a batch holds at most.
    pub(super) columns: usize,
}

/// The scratch of [`gather`], which the walk rewrites after it.
pub(super) struct Scratch<'a> {
    /// The ERI buffer's pinned staging and its regions.
    pub(super) pinned: &'a mut PinnedBuf<u8>,
    pub(super) lp: &'a Regions,
    /// The pinned region of one column of a slab, `n_aux n_occ`.
    pub(super) h_pairs: usize,
    /// The pinned region the pair norms come down into.
    pub(super) h_x: usize,
    /// The sides' columns: left holding the rotated columns over the
    /// gathered rows.
    pub(super) cf: &'a mut DeviceTenant<f64>,
    /// The sides' blocks: three blocks of `n_aux n_occ jb` here.
    pub(super) r: &'a mut DeviceTenant<f64>,
    /// An aux atom's X: a panel of L's columns here.
    pub(super) x: &'a mut DeviceTenant<f64>,
}

/// One run of a batch's gathered rows: rows `row..row + len` at gathered
/// rows `at..at + len`.
#[derive(Clone, Copy)]
pub(super) struct Run {
    pub(super) at: usize,
    pub(super) row: usize,
    pub(super) len: usize,
}

/// A batch's gathered rows: their runs in increasing order and their count.
pub(super) struct Gathered {
    pub(super) runs: Vec<Run>,
    pub(super) count: usize,
}

/// A localized batch's columns `js` of `from.store`, rotated by `from.rot`,
/// and its gathered rows ([`Localized`]): returns the rows, and leaves in
/// `cf` the rotated columns over the gathered rows, `S′_ab` at `Q + n_aux
/// (g + ob jl)` for `b = j0 + jl` and row a gathered at g of `ob`:
///
/// 1. `Ŝ = S U[:, js]`, `(n_aux n_occ) × jb`, through `cf` a run of at
///    most `columns` store columns at a time, then `S′_b = Ŝ_b U`, a
///    batch over b, at `r`'s second block of `n_aux n_occ jb`
///    ([`rotate`]);
/// 2. `N = Lᵀ S′` at its third block, a panel of L's columns at a time
///    copied into `x` with their upper rows zeroed, and `‖N_ab‖²` at its
///    first ([`pair_norms`]);
/// 3. those down, the rows on the host ([`kept_rows`]), and `cf` packed
///    from `S′` a run at a time ([`pack`]).
pub(super) fn gather(
    gpu: &GpuResources,
    ring: &ForkStream,
    from: &Rotated<'_>,
    scratch: &mut Scratch<'_>,
    js: &Range<usize>,
) -> Result<Gathered> {
    rotate(gpu, ring, from, scratch, js)?;
    pair_norms(gpu, from, scratch, js)?;
    let rows = kept_rows(gpu, ring, from, scratch, js)?;
    pack(gpu, from, scratch, js, &rows)?;
    Ok(rows)
}

/// Forms `Ŝ = S U[:, js]` at `r`'s first block, a run of store columns at
/// a time up through `cf`, then `S′_b = Ŝ_b U` at its second.
fn rotate(
    gpu: &GpuResources,
    ring: &ForkStream,
    from: &Rotated<'_>,
    scratch: &mut Scratch<'_>,
    js: &Range<usize>,
) -> Status {
    let Rotated {
        store,
        rot,
        q,
        o,
        columns,
        ..
    } = *from;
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
        let h_col = (scratch.pinned).tenant(&scratch.lp.span::<f64>(scratch.h_pairs, q * o));
        let from = &store[q * o * c0..][..q * o * nc];
        let to = &mut part_mut(&mut *scratch.cf, 0, q * o * nc);
        drop(Ring::upload_chunked(gpu.stream(), ring, h_col, from, to, true)?.home()?);
        gpu.gemm(
            OP_N,
            OP_N,
            qoi,
            jbi,
            blas_extent("nc", nc)?,
            1.0,
            &part(&*scratch.cf, 0, q * o * nc),
            qoi,
            &part(rot, c0 + o * j0, o * jb - c0),
            oi,
            if c0 == 0 { 0.0 } else { 1.0 },
            &mut part_mut(&mut *scratch.r, 0, whole),
            qoi,
        )?;
    }
    // S′_b = Ŝ_b U into the second block.
    let (hat, mut turned) = split_at_mut(&mut *scratch.r, whole);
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
    )
}

/// Forms `N = Lᵀ S′` at `r`'s third block, a panel of L's lower columns
/// at a time through `x`, then `‖N_ab‖²` at its first.
fn pair_norms(
    gpu: &GpuResources,
    from: &Rotated<'_>,
    scratch: &mut Scratch<'_>,
    js: &Range<usize>,
) -> Status {
    let Rotated { l_fac, q, o, .. } = *from;
    let jb = js.len();
    let whole = q * o * jb;
    let qi = blas_extent("q", q)?;
    let (x, r) = (&mut *scratch.x, &mut *scratch.r);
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
    )
}

/// Brings the pair norms down and picks the batch's rows on the host: row
/// a is kept when some b of the batch has a pair at or past τ, and the
/// batch's own rows always.
fn kept_rows(
    gpu: &GpuResources,
    ring: &ForkStream,
    from: &Rotated<'_>,
    scratch: &mut Scratch<'_>,
    js: &Range<usize>,
) -> Result<Gathered> {
    let Rotated { tau, o, .. } = *from;
    let jb = js.len();
    ring.fork_from(gpu.stream())?;
    let home = (scratch.pinned).tenant(&scratch.lp.span::<f64>(scratch.h_x, o * jb));
    let home = ring_wait!(
        ring.stream()
            .download(home, &part(&*scratch.r, 0, o * jb))?
    )?;
    ring.record_join()?;
    ring.join_into(gpu.stream())?;
    let keep: Vec<bool> = (0..o)
        .map(|a| js.contains(&a) || (0..jb).any(|jl| home[a + o * jl] >= tau * tau))
        .collect();
    drop(home);
    let mut runs: Vec<Run> = Vec::new();
    let mut count = 0;
    for a in (0..o).filter(|&a| keep[a]) {
        match runs.last_mut() {
            Some(Run { row, len, .. }) if *row + *len == a => *len += 1,
            _ => runs.push(Run {
                at: count,
                row: a,
                len: 1,
            }),
        }
        count += 1;
    }
    Ok(Gathered { runs, count })
}

/// Packs `cf` from `S′`, `r`'s second block, a run of the gathered rows
/// at a time.
fn pack(
    gpu: &GpuResources,
    from: &Rotated<'_>,
    scratch: &mut Scratch<'_>,
    js: &Range<usize>,
    rows: &Gathered,
) -> Status {
    let Rotated { q, o, .. } = *from;
    let (jb, ob) = (js.len(), rows.count);
    let whole = q * o * jb;
    let (jbi, qoi) = (blas_extent("jb", jb)?, blas_extent("q * o", q * o)?);
    let obi = blas_extent("q * ob", q * ob)?;
    for &Run { at: g, row: a, len } in &rows.runs {
        let turned = part(&*scratch.r, whole + q * a, whole - q * a);
        gpu.stream().copy_2d(
            &mut part_mut(&mut *scratch.cf, q * g, q * ob * jb - q * g),
            obi,
            &turned,
            qoi,
            blas_extent("q * len", q * len)?,
            jbi,
        )?;
    }
    Ok(())
}
