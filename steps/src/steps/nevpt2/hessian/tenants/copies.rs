//! The step's copies between its pinned ends and gpu0, in a module of
//! their own beside [`layout`](super::layout), which would pass its
//! file's length cap with them.

use fb_core::error_handling::Result;
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use crate::steps::GPU0;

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
