//! The step's copies between its pinned ends and gpu0, in a module of
//! their own beside [`layout()`](super::layout()), which would pass its
//! file's length cap with them.

use fb_core::error_handling::Result;
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use crate::steps::GPU0;
use crate::steps::nevpt2::hessian::files::Nevpt2HessianResponseOutput;

/// The head of the pinned end `end`, `len` doubles, up into `dst`'s
/// head; the end handed back once the copy is done.
pub(in crate::steps::nevpt2::hessian) fn up<'l>(
    held: &mut Held<'_>,
    end: PinnedScratch<'l, f64>,
    len: usize,
    dst: &mut impl DeviceSliceMut<f64>,
) -> Result<PinnedScratch<'l, f64>> {
    let stream = held.gpu(GPU0).stream();
    Ok(turn_read!(stream.upload(&mut part_mut(dst, 0, len), end)?)?)
}

/// `src`, `len` doubles of gpu0, down into the head of the pinned end
/// `end`, handed back once the copy is done.
pub(in crate::steps::nevpt2::hessian) fn down<'l>(
    held: &mut Held<'_>,
    end: PinnedScratch<'l, f64>,
    src: &impl DeviceSlice<f64>,
    len: usize,
) -> Result<PinnedScratch<'l, f64>> {
    let stream = held.gpu(GPU0).stream();
    Ok(turn_read!(stream.download(end, &part(src, 0, len))?)?)
}

/// `host` up into `dst`'s head through the pinned end `end`.
pub(in crate::steps::nevpt2::hessian) fn copy_up<'l>(
    held: &mut Held<'_>,
    mut end: PinnedScratch<'l, f64>,
    host: &[f64],
    dst: &mut impl DeviceSliceMut<f64>,
) -> Result<PinnedScratch<'l, f64>> {
    end[..host.len()].copy_from_slice(host);
    up(held, end, host.len(), dst)
}

/// The cubic's kept tangents ([`Nevpt2HessianRequest::kept_tangents`](crate::Nevpt2HessianRequest::kept_tangents)), where `out` keeps them:
/// each of gpu0's `stacks` down into its heap buffer ([`down_into`]), and
/// Q's `rows` beside them. An empty one,
/// [`batches`](super::super::batches::batches) keeps as it forms it.
///
/// # Panics
/// As [`down_into`] does.
pub(in crate::steps::nevpt2::hessian) fn keep<S: DeviceSlice<f64>>(
    held: &mut Held<'_>,
    io: &mut Option<PinnedScratch<'_, f64>>,
    stacks: [&S; 5],
    out: &mut Nevpt2HessianResponseOutput,
    rows: &[f64],
) -> Result<()> {
    let Some((kept, q)) = &mut out.kept else {
        return Ok(());
    };
    for (src, dst) in stacks.into_iter().zip(kept) {
        if src.len() > 0 {
            down_into(held, io, src, dst)?;
        }
    }
    q.copy_from_slice(rows);
    Ok(())
}

/// `src`'s head, `dst`'s doubles of gpu0, down into `dst`, as wide a run
/// as the pinned end `io` holds at a time; the end put back once the
/// copies are done.
///
/// # Panics
/// If the end is not home: an earlier copy failed and took it.
pub(in crate::steps::nevpt2::hessian) fn down_into(
    held: &mut Held<'_>,
    io: &mut Option<PinnedScratch<'_, f64>>,
    src: &impl DeviceSlice<f64>,
    dst: &mut [f64],
) -> Result<()> {
    let mut end = io.take().expect("the copies' host end is home");
    let width = end.len();
    // On gpu0's own stream: `Ring::download_chunked` copies on a fork stream.
    for (at, into) in dst.chunks_mut(width).enumerate() {
        let len = into.len();
        end = down(held, end, &part(src, at * width, len), len)?;
        into.copy_from_slice(&end[..len]);
    }
    *io = Some(end);
    Ok(())
}
