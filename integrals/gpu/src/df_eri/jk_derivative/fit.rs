//! Fits a block of a derivative J/K's factors across the GPUs: the pass over
//! a GPU's share of B's rows, the sum of every GPU's piece onto gpu0, and the
//! block's fitted pairs.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::budget::{DeviceBuf, DeviceTenant, PinnedBuf, PinnedTenant};
use fb_core_gpu::device::{
    ForkStream, GpuResources, LEFT, LOWER, NON_UNIT, OP_N, OP_T, Part, blas_extent, part, part_mut,
};
use fb_core_gpu::flow::fan_out;
use fb_integrals_sys::{gather_tables, packed_gather};

use super::plan::{DerivativeLayout, crossing};
use crate::df_eri::fragments::broadcast;
use crate::df_eri::layout::Regions;
use crate::df_eri::manager::GpuState;
use crate::df_eri::pass::pair_columns;
use crate::df_eri::{EriDims, GPU0};

/// One pass over a GPU's `share` of B's rows, `rows` a batch: each batch's
/// squares `B_Q`, its rows among the share's first `on_card` (the GPU's
/// resident ones) gathered where they lie in `resident` and the rest
/// uploaded from `b`, the host copy, first, on `ring`'s stream through the
/// J/K call's gather; then `f(gpu, first row, rows, squares)` on the GPU's
/// stream, the ring stream joined into it behind the gather and forked
/// from it behind `f`. The pass stages in regions of the caller's layout,
/// `r` of the ERI buffer and `p` of its pinned staging: the gather weights
/// (the J/K call's first region, written by the build), the gather tables,
/// a batch's packed rows and its squares; the tables' and the packed rows'
/// host ends.
#[expect(
    clippy::too_many_arguments,
    reason = "the pass's inputs and its regions spelled out"
)]
pub(in crate::df_eri) fn walk_b(
    (d, basis, b, rows): (&EriDims, &BasisSet, &[f64], usize),
    (share, on_card): (Range<usize>, usize),
    gpu: &GpuResources,
    ring: &ForkStream,
    (buf, pinned, resident): (&mut DeviceBuf<u8>, &mut PinnedBuf<u8>, &DeviceBuf<f64>),
    (r, [weights, tables, staging, squares]): (&Regions, [usize; 4]),
    (p, [h_tables, h_packed]): (&Regions, [usize; 2]),
    mut f: impl FnMut(&GpuResources, usize, usize, Part<'_, f64>) -> Status,
) -> Status {
    let (n, n_col) = (d.n_ao, d.n_col);
    let n2 = n * n;
    let up = ring.stream();
    let weights = buf.tenant(&r.span::<f64>(weights, n_col));
    let mut staging = buf.tenant(&r.span::<f64>(staging, rows * n_col));
    let mut squares = buf.tenant(&r.span::<f64>(squares, rows * n2));
    let t_dev = buf.tenant(&r.span::<i32>(tables, 2 * n_col));
    // The gather tables, checked and uploaded on the ring stream behind
    // the GPU's work so far.
    ring.fork_from(gpu.stream())?;
    let mut h_t = pinned.tenant(&p.span::<i32>(h_tables, 2 * n_col));
    pair_columns(d, basis, |col, m, nn, _| {
        h_t[col] = m;
        h_t[n_col + col] = nn;
    });
    let (gather, tables_up) = gather_tables(up, (n, n_col), h_t, t_dev)?;
    drop(ring_wait!(tables_up)?);
    let mut h_packed = Some(pinned.tenant(&p.span::<f64>(h_packed, rows * n_col)));
    for cut in chunk_ranges(share.clone(), rows) {
        let (p0, r) = (cut.start, cut.len());
        let here = (share.start + on_card).saturating_sub(p0).min(r);
        if here > 0 {
            packed_gather(
                &gather,
                here,
                &weights,
                &part(resident, n_col * (p0 - share.start), n_col * here),
                &mut part_mut(&mut squares, 0, here * n2),
            )?;
        }
        let (from, len) = (p0 + here, (r - here) * n_col);
        let packed_up = if len > 0 {
            let mut packed = h_packed.take().expect("the packed rows' host end is home");
            packed[..len].copy_from_slice(&b[n_col * from..][..len]);
            let packed_up = up.upload(&mut part_mut(&mut staging, 0, len), packed)?;
            packed_gather(
                &gather,
                r - here,
                &weights,
                &part(&staging, 0, len),
                &mut part_mut(&mut squares, here * n2, (r - here) * n2),
            )?;
            Some(packed_up)
        } else {
            None
        };
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        f(gpu, p0, r, part(&squares, 0, r * n2))?;
        // The next batch's upload and gather behind the compute.
        ring.fork_from(gpu.stream())?;
        if let Some(packed_up) = packed_up {
            h_packed = Some(ring_wait!(packed_up)?);
        }
    }
    drop(gather);
    ring.record_join()?;
    ring.join_into(gpu.stream())
}

/// `len` elements at `at` of region `region` of every GPU's ERI buffer
/// summed onto gpu0's, on the host in GPU order: each GPU's piece down on
/// its first ring stream, forked from its stream behind the work that
/// wrote it, into its host end of what crosses, region `h_x` of `p`; each
/// added into gpu0's, and the sum up into gpu0's piece, every copy waited
/// for. `gpu0s` is gpu0's tenant of the region, which the caller holds;
/// every other GPU's is carved here, at region `region` of `r`.
pub(in crate::df_eri) fn sum_onto_gpu0(
    gpus: &[&mut GpuResources],
    state: &mut [GpuState],
    (r, p, h_x): (&Regions, &Regions, usize),
    (region, at, len): (usize, usize, usize),
    gpu0s: &mut DeviceTenant<f64>,
) -> Status {
    let mut sum: Option<PinnedTenant<f64>> = None;
    for (gpu, st) in gpus.iter().zip(state.iter_mut()) {
        let ring = &st.ring[0];
        ring.fork_from(gpu.stream())?;
        let theirs = (gpu.gpu() != GPU0).then(|| st.buf.tenant(&r.span::<f64>(region, at + len)));
        let piece = part(theirs.as_ref().unwrap_or(gpu0s), at, len);
        let h = st.pinned.tenant(&p.span::<f64>(h_x, len));
        let h = ring_wait!(ring.stream().download(h, &piece)?)?;
        match &mut sum {
            None => sum = Some(h),
            Some(sum) => sum.iter_mut().zip(h.iter()).for_each(|(s, x)| *s += x),
        }
    }
    let sum = sum.expect("at least one GPU");
    drop(ring_wait!(
        state[GPU0].ring[0]
            .stream()
            .upload(&mut part_mut(gpu0s, at, len), sum)?
    )?);
    Ok(())
}

/// The call's fit of one block of the factors' columns, `L` and `R` on
/// gpu0 at `kb` columns each: on several GPUs the block's factors to the
/// others through the host, R alone or R then L side by side, gathered
/// first into gpu0's own region of the copies; then every GPU's pass over
/// its share of B's rows, `Rᵀ B_Q` and with two factors `Lᵀ B_Q`
/// transposed into its rows of c, and with `gamma` `γ_Q = B_Q · D` into
/// its rows of d, the rest zero; summed onto gpu0 on the host in GPU
/// order, c a run of whole columns at a time; then on gpu0 `c = L⁻ᵀ c`
/// and with `gamma` `d = L⁻ᵀ γ` (L here the metric's factor, `l_fac`).
/// `dm`, `dv` and `cf` are gpu0's tenants of D, d and c, density `i`'s
/// of its group, whose regions every other GPU carves its own at, and
/// `per_run` the call's run, which sizes the host end of what crosses.
#[expect(clippy::type_complexity, reason = "the pass's reads and the shares")]
#[expect(
    clippy::too_many_lines,
    reason = "one block's fit across the GPUs: every stage waits on the streams the last one forked"
)]
pub(super) fn fit_block(
    gpus: &mut [&mut GpuResources],
    state: &mut [GpuState],
    (l, reads, shares): (
        &DerivativeLayout,
        (&EriDims, &BasisSet, &[f64], usize),
        &[(Range<usize>, usize)],
    ),
    l_fac: &DeviceBuf<f64>,
    (left, right, kb): (Part<'_, f64>, Option<Part<'_, f64>>, usize),
    (gamma, per_run, i): (bool, usize, usize),
    [dm, dv, cf]: [&mut DeviceTenant<f64>; 3],
) -> Status {
    let (d, rows) = (reads.0, reads.3);
    let (n, q) = (d.n_ao, d.n_aux);
    let two = right.is_some();
    let (no, n2) = (n * kb, n * n);
    let nc = if two { 2 * no } else { no };
    let (ni, qi, oi, noi, n2i) = (
        blas_extent("n", n)?,
        blas_extent("q", q)?,
        blas_extent("kb", kb)?,
        blas_extent("no", no)?,
        blas_extent("n2", n2)?,
    );
    let several = gpus.len() > 1;
    let rf = right.unwrap_or(left);
    // Every ring stream forked behind its GPU's work so far, which may
    // still read the last block's copies.
    for (gpu, st) in gpus.iter().zip(state.iter()) {
        st.ring[0].fork_from(gpu.stream())?;
    }
    if several {
        let to_c = l.r.span(l.cc, nc);
        if two {
            let mut both = state[GPU0].buf.tenant(&l.r.span::<f64>(l.cc, nc));
            let up = gpus[GPU0].stream();
            up.copy_device(&mut part_mut(&mut both, 0, no), &rf)?;
            up.copy_device(&mut part_mut(&mut both, no, no), &left)?;
            state[GPU0].ring[0].fork_from(up)?;
            broadcast(state, &part(&both, 0, nc), &to_c, &l.p.span(l.h_x, nc))?;
        } else {
            broadcast(state, &left, &to_c, &l.p.span(l.h_x, no))?;
        }
    }
    let mut theirs: Vec<[DeviceTenant<f64>; 3]> = (state.iter_mut().skip(1))
        .map(|st| {
            let mut tenant = |at: usize, len: usize| st.buf.tenant(&l.r.span::<f64>(at, len));
            [
                tenant(l.dm[i], n2),
                tenant(l.dv[i], q),
                tenant(l.cf[i], q * nc),
            ]
        })
        .collect();
    let ins = std::iter::once([&mut *dm, &mut *dv, &mut *cf])
        .chain(theirs.iter_mut().map(|[a, b, c]| [a, b, c]));
    let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
        .zip(shares)
        .zip(ins)
        .collect();
    fan_out(work, |(((gpu, st), share), [dm, dv, cf])| {
        let ring = &st.ring[0];
        let buf = &mut st.buf;
        let mut tenant = |at: usize, len: usize| buf.tenant(&l.r.span::<f64>(at, len));
        let (mut half, cc) = (tenant(l.half, rows * no), tenant(l.cc, nc));
        let dm: &DeviceTenant<f64> = dm;
        // Each factor whose pairs are fitted, and where its pairs lie
        // in c: R's at the head, L's past them.
        let (r_f, l_f) = if gpu.gpu() == GPU0 {
            (rf, left)
        } else {
            (part(&cc, 0, no), part(&cc, if two { no } else { 0 }, no))
        };
        let both = [(r_f, 0), (l_f, q * no)];
        let fitted = &both[..if two { 2 } else { 1 }];
        if gamma {
            gpu.stream().zero(dv)?;
        }
        gpu.stream().zero(cf)?;
        walk_b(
            reads,
            share.clone(),
            gpu,
            ring,
            (&mut st.buf, &mut st.pinned, &st.resident),
            (&l.r, [l.weights, l.tables, l.staging, l.squares]),
            (&l.p, [l.h_tables, l.h_packed]),
            |gpu, p0, r, sq| {
                let ri = blas_extent("r", r)?;
                if gamma {
                    gpu.gemv(
                        OP_T,
                        n2i,
                        ri,
                        1.0,
                        &sq,
                        n2i,
                        dm,
                        0.0,
                        &mut part_mut(&mut *dv, p0, r),
                    )?;
                }
                // Fᵀ B_Q for each fitted factor F, o × n at
                // (i + o s) + n o Q, then into its c's rows at
                // P + n_aux (i + o s).
                for &(f, at) in fitted {
                    gpu.gemm_strided_batched(
                        OP_T,
                        OP_N,
                        oi,
                        ni,
                        ni,
                        1.0,
                        &f,
                        ni,
                        0,
                        &sq,
                        ni,
                        i64::from(n2i),
                        0.0,
                        &mut part_mut(&mut half, 0, r * no),
                        oi,
                        i64::from(noi),
                        ri,
                    )?;
                    let hb = part(&half, 0, r * no);
                    gpu.geam(
                        OP_T,
                        OP_T,
                        ri,
                        noi,
                        1.0,
                        &hb,
                        noi,
                        0.0,
                        &hb,
                        noi,
                        &mut part_mut(&mut *cf, at + p0, q * no - p0),
                        qi,
                    )?;
                }
                Ok(())
            },
        )
    })?;
    drop(theirs);
    let (side, lower, non_unit) = (LEFT, LOWER, NON_UNIT);
    if several {
        if gamma {
            sum_onto_gpu0(gpus, state, (&l.r, &l.p, l.h_x), (l.dv[i], 0, q), dv)?;
        }
        let step = crossing(d, (per_run, nc / n, 1)) / q;
        for c0 in (0..nc).step_by(step) {
            let len = q * step.min(nc - c0);
            sum_onto_gpu0(gpus, state, (&l.r, &l.p, l.h_x), (l.cf[i], q * c0, len), cf)?;
        }
    }
    if gamma {
        fb_recipes::trsm(
            gpus[GPU0], side, lower, OP_T, non_unit, qi, 1, 1.0, l_fac, qi, dv, qi,
        )?;
    }
    fb_recipes::trsm(
        gpus[GPU0],
        side,
        lower,
        OP_T,
        non_unit,
        qi,
        blas_extent("nc", nc)?,
        1.0,
        l_fac,
        qi,
        cf,
        qi,
    )
}
