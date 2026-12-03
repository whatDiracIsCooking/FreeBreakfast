//! The triangle pass (`docs/conventional_eri.md`, "The pass"): `y = S x`
//! for a symmetric slab `S` over packed pairs, stored as its lower
//! triangle, and one packed vector or several, a row batch at a time.
//!
//! A row batch `start..end` on a GPU is its `(end − start) × end`
//! rectangle, row `r` at `(r − start) · end` ("The layout"): read
//! column-major it is `Tᵀ`, an `end × (end − start)` matrix at leading
//! dimension `end`, its first `start` rows `Lᵀ` and the rest the diagonal
//! square `Q`, whose read half is then its upper triangle. So, with `x`
//! and `y` `n_pp × k` column-major,
//!
//! ```text
//! y[start..end] += L x[0..start]       gemv, transposed (gemm)
//! y[0..start]   += Lᵀ x[start..end]    gemv (gemm)
//! y[start..end] += Q x[start..end]     symv over Q's upper half as stored (symm)
//! ```

#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "its callers are the products (#2329); its tests call it now"
    )
)]

use std::ops::Range;

use contracts::debug_requires;
use fb_core::error_handling::Status;
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{DeviceBuf, DeviceTenant, PinnedTenant};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, Part, PartMut, part, part_mut,
    wwr_blas_fill_mode, wwr_blas_operation, wwr_blas_side_mode,
};
use fb_core_gpu::flow::fan_out;

use super::pidx;
use super::rows::{GpuRows, rectangle};
use crate::df_eri::{Fragment, GPU0, GpuState, Regions, broadcast, reduce, rotate};

/// A pass's tenants of each GPU's ERI buffer and pinned staging: its
/// vectors' copy and its fragment, their host ends for the broadcast and
/// the reduce, and each ring buffer's rectangle and its pinned end.
pub(crate) struct PassLayout {
    pub(crate) r: Regions,
    pub(crate) p: Regions,
    x: usize,
    y: usize,
    h_x: usize,
    h_y: usize,
    ring: Vec<usize>,
    h_ring: Vec<usize>,
    /// The vectors' length, `n_pp`, and their count.
    n_pp: usize,
    k: usize,
    /// The elements of the largest streamed rectangle.
    most: usize,
}

/// A pass's layout over `k` vectors of `n_pp`, at a ring of `depth`
/// buffers each holding a rectangle of `most` elements.
pub(crate) fn pass_layout(n_pp: usize, k: usize, most: usize, depth: usize) -> PassLayout {
    let (mut r, mut p) = (Regions::default(), Regions::default());
    let len = n_pp * k;
    let (x, y) = (r.add::<f64>(len), r.add::<f64>(len));
    let (h_x, h_y) = (p.add::<f64>(len), p.add::<f64>(len));
    let ring = (0..depth).map(|_| r.add::<f64>(most)).collect();
    let h_ring = (0..depth).map(|_| p.add::<f64>(most)).collect();
    PassLayout {
        r,
        p,
        x,
        y,
        h_x,
        h_y,
        ring,
        h_ring,
        n_pp,
        k,
        most,
    }
}

/// `y = S x` over every GPU, `S` the slab of `l.n_pp` rows whose packed
/// rows are `host` and whose resident rows on each GPU are `resident`'s,
/// the slab's two homes
/// (`docs/conventional_eri.md`, "The layout"), `x` and `y`
/// on gpu0, each `l.k` vectors of `l.n_pp`, column-major. Each GPU passes
/// over its `rows` into a whole fragment of `y` in its ERI buffer, its
/// resident batches where they lie and the rest through its ring
/// ([`gpu_pass`]); `x` crosses to the other GPUs through the host first
/// ([`broadcast`]), and the fragments are summed onto `y` ([`reduce`]): a
/// copy on one GPU, the collectives' sum over a clique, a host sum for
/// logical GPUs sharing a device. Only the rows `host` streams are read
/// from it. On return every copy of the manager's streams has run; the
/// products are on gpu0's stream, `y` ready behind them.
///
/// The batches' order, their cuts and resident against streamed rows move
/// only rounding, never promised bitwise ("The pass").
///
/// # Errors
/// A copy's failure or the library's refusal.
#[debug_requires(eq!(gpus.len(), state.len()), "one state a GPU")]
#[debug_requires(eq!(gpus.len(), resident.len()), "one slab's resident rows a GPU")]
#[debug_requires(eq!(gpus.len(), rows.len()), "one set of rows a GPU")]
#[debug_requires(eq!(x.len(), l.n_pp * l.k), "x holds k vectors")]
#[debug_requires(eq!(y.len(), l.n_pp * l.k), "y holds k vectors")]
#[debug_requires(lt!(0, l.k), "at least one vector")]
pub(crate) fn pass(
    gpus: &mut [&mut GpuResources],
    state: &mut [GpuState],
    (resident, host): (&[DeviceBuf<f64>], &[f64]),
    rows: &[GpuRows],
    l: &PassLayout,
    x: Part<'_, f64>,
    y: &mut PartMut<'_, f64>,
) -> Status {
    let len = l.n_pp * l.k;
    // The ring's first use on each GPU: its streams.
    for (gpu, st) in gpus.iter().zip(state.iter_mut()) {
        if st.ring.len() < l.ring.len() {
            let physical = gpu.physical();
            st.ring = (0..l.ring.len())
                .map(|_| ForkStream::new(physical))
                .collect();
        }
    }
    // The ERI buffer may still be read by the GPU's stream (the last call's
    // fragment on its way to the caller): every manager stream is forked
    // from its GPU's stream before it writes the buffer, and gpu0's first
    // one before it reads `x`.
    for (gpu, st) in gpus.iter().zip(state.iter()) {
        for fork in &st.ring {
            fork.fork_from(gpu.stream())?;
        }
    }
    if gpus.len() > 1 {
        broadcast(state, &x, &l.r.span(l.x, len), &l.p.span(l.h_x, len))?;
    }
    let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
        .zip(resident.iter().zip(rows))
        .collect();
    fan_out(work, |((gpu, st), (resident, rows))| {
        let here = (gpu.gpu() == GPU0).then_some(x);
        gpu_pass(gpu, st, resident, host, rows, l, here)
    })?;
    let mut fragment = [Fragment::new(l.r.span(l.y, len), l.p.span(l.h_y, len), y)];
    reduce(gpus, state, &mut fragment)
}

/// One GPU's part of [`pass`]: its fragment of `y` zeroed, then each of its
/// batches applied to it on the GPU's stream ([`apply`]), `here` the
/// caller's `x` on gpu0 and the broadcast's copy on every other GPU. A
/// resident batch is read where it lies. A streamed one is expanded from
/// the host's packed rows into its ring buffer's pinned end, row `r` at
/// `(r − start) · end`, the square's upper half left as it was, uploaded on
/// the ring buffer's stream, joined into the GPU's stream for its
/// products, and the ring buffer forked back from it behind them, so its
/// next upload waits for them ([`rotate`]). The fragment is read on the
/// manager's first stream, forked from the GPU's behind the products.
///
/// # Errors
/// A copy's failure or the library's refusal.
#[debug_requires(le!(rows.resident, rows.batches.len()), "the resident batches are batches")]
fn gpu_pass(
    gpu: &mut GpuResources,
    st: &mut GpuState,
    resident: &DeviceBuf<f64>,
    host: &[f64],
    rows: &GpuRows,
    l: &PassLayout,
    here: Option<Part<'_, f64>>,
) -> Status {
    let len = l.n_pp * l.k;
    let copy = st.buf.tenant(&l.r.span::<f64>(l.x, len));
    let x = here.unwrap_or_else(|| part(&copy, 0, len));
    let mut y = st.buf.tenant(&l.r.span::<f64>(l.y, len));
    gpu.stream().zero(&mut y)?;
    let (on_gpu, streamed) = rows.batches.split_at(rows.resident);
    let mut at = 0;
    for b in on_gpu {
        let t = part(resident, at, rectangle(b));
        apply(gpu, &t, b, l, &x, &mut y)?;
        at += rectangle(b);
    }
    let mut buffers: Vec<DeviceTenant<f64>> = (l.ring.iter())
        .map(|&at| st.buf.tenant(&l.r.span::<f64>(at, l.most)))
        .collect();
    let mut homes: Vec<Option<PinnedTenant<f64>>> = (l.h_ring.iter())
        .map(|&at| Some(st.pinned.tenant(&l.p.span::<f64>(at, l.most))))
        .collect();
    let ring = &st.ring;
    rotate(
        ring.len(),
        streamed,
        &mut homes,
        |homes, s, b| {
            let fork = &ring[s];
            let n = rectangle(b);
            // INVARIANT: the ring lands a buffer's last copy, bringing its
            // pinned end home, before the buffer's next batch.
            let mut h = homes[s].take().expect("the buffer's pinned end is home");
            for r in b.clone() {
                let to = (r - b.start) * b.end;
                h[to..=to + r].copy_from_slice(&host[pidx(r, 0)..=pidx(r, r)]);
            }
            let up = fork
                .stream()
                .upload(&mut part_mut(&mut buffers[s], 0, n), h)?;
            fork.record_join()?;
            fork.join_into(gpu.stream())?;
            apply(gpu, &part(&buffers[s], 0, n), b, l, &x, &mut y)?;
            fork.fork_from(gpu.stream())?;
            Ok(up)
        },
        |homes, s, up| {
            homes[s] = Some(ring_wait!(up)?);
            Ok(())
        },
    )?;
    st.ring[0].fork_from(gpu.stream())
}

/// One batch `b`'s products onto `y` on `gpu`'s stream, `t` its rectangle
/// (the module's three lines): gemv and symv for one vector, gemm and symm
/// for several. A batch at the first row has no `L`.
///
/// # Errors
/// The library's refusal.
#[debug_requires(eq!(t.len(), rectangle(b)), "t is the batch's rectangle")]
#[debug_requires(le!(b.end, l.n_pp), "the batch is inside the slab")]
fn apply(
    gpu: &mut GpuResources,
    t: &Part<'_, f64>,
    b: &Range<usize>,
    l: &PassLayout,
    x: &impl DeviceSlice<f64>,
    y: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (start, end) = (b.start, b.end);
    let (s, w, e) = (start as i32, b.len() as i32, end as i32);
    let (n_pp, k) = (l.n_pp as i32, l.k as i32);
    let (op_n, op_t) = (
        wwr_blas_operation::WWR_BLAS_OP_N,
        wwr_blas_operation::WWR_BLAS_OP_T,
    );
    let upper = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_UPPER;
    // The square: Tᵀ's rows from `start` on.
    let q = part(t, start, t.len() - start);
    // x's and y's rows from `start` on, every column.
    let tail = l.n_pp * l.k - start;
    if l.k == 1 {
        if start > 0 {
            let lower = part(x, 0, start);
            gpu.gemv(
                op_t,
                s,
                w,
                1.0,
                t,
                e,
                &lower,
                1.0,
                &mut part_mut(y, start, b.len()),
            )?;
            let rows = part(x, start, b.len());
            gpu.gemv(
                op_n,
                s,
                w,
                1.0,
                t,
                e,
                &rows,
                1.0,
                &mut part_mut(y, 0, start),
            )?;
        }
        let rows = part(x, start, b.len());
        return gpu.symv(
            upper,
            w,
            1.0,
            &q,
            e,
            &rows,
            1.0,
            &mut part_mut(y, start, b.len()),
        );
    }
    if start > 0 {
        let mut y_rows = part_mut(y, start, tail);
        gpu.gemm(
            op_t,
            op_n,
            w,
            k,
            s,
            1.0,
            t,
            e,
            x,
            n_pp,
            1.0,
            &mut y_rows,
            n_pp,
        )?;
        let x_rows = part(x, start, tail);
        gpu.gemm(op_n, op_n, s, k, w, 1.0, t, e, &x_rows, n_pp, 1.0, y, n_pp)?;
    }
    let left = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
    let x_rows = part(x, start, tail);
    let mut y_rows = part_mut(y, start, tail);
    gpu.symm(
        left,
        upper,
        w,
        k,
        1.0,
        &q,
        e,
        &x_rows,
        n_pp,
        1.0,
        &mut y_rows,
        n_pp,
    )
}
