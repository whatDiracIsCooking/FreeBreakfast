//! Sizes the host end a product's walks share for a batch worth its round
//! trips.

use fb_core::error_handling::Result;
use fb_core_gpu::budget::widest_in;

use crate::class::{Batch, Class, sizes};
use crate::integrals::Counts;

/// The most doubles a wider batch takes the host end to, 64 MiB.
///
/// A bound, not a tuning: a copy of it takes milliseconds on any bus,
/// where the round trip it saves waits tens of microseconds, so a wider
/// end has nothing left to save. A batch of one row past it, a large
/// molecule's, keeps its own.
const HOST_END: usize = (64 << 20) / size_of::<f64>();

/// The pinned doubles of the walks of a product whose stages take `work`
/// doubles on the device in turn: those of the widest batch that fits
/// them and [`HOST_END`], a batch of one row's where none wider does.
///
/// Over `walks`' `(d, p)`, the device and pinned doubles of a batch of
/// `w` rows, it is `p(w*)`, `w* = max { w : d(w) ≤ room, p(w) ≤ 64 MiB }`,
/// and never under `p(1)`. `room` is `work` less what the walks' stage
/// holds beside them, `stage` being that stage's doubles at the walks'.
/// So it adds nothing on the device: the largest stage takes `work`
/// anyway, and [`Batch::Budget`] fits each walk's batch to the two when
/// the walk starts. At a [`Batch::Width`] it is that batch's.
///
/// # Errors
/// `stage`'s, and `walks`' at a batch of one row.
pub(in crate::nevpt2) fn host_end(
    counts: &Counts,
    batch: Batch,
    work: usize,
    stage: impl Fn(usize) -> Result<usize>,
    walks: impl Fn(Batch) -> Result<(usize, usize)>,
) -> Result<usize> {
    if let Batch::Width(_) = batch {
        return Ok(walks(batch)?.1);
    }
    let least = walks(Batch::Width(1))?.1;
    let room = work.saturating_sub(stage(work)?.saturating_sub(work));
    let extent = Class::ALL
        .iter()
        .map(|&c| sizes(c, counts).1)
        .max()
        .unwrap_or(0);
    let within = |w: usize| {
        walks(Batch::Width(w))
            .ok()
            .filter(|&(device, pinned)| device <= room && pinned <= HOST_END)
    };
    let wide = widest_in(1, extent, |w| within(w).is_some()).and_then(within);
    Ok(wide.map_or(least, |(_, pinned)| pinned.max(least)))
}
