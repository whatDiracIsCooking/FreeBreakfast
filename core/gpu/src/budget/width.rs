//! A step's adaptive width: the widest of its admissible widths whose
//! bytes fit its room in every kind (`docs/memory.md`, "Adaptive widths").

use contracts::debug_requires;

/// The widest of `widths` whose `bytes`, `(device, pinned)` at that
/// width, are within `room`, `(device, pinned)`, in both kinds; `None`
/// when the least is not, which the step refuses.
///
/// `widths` are the step's admissible widths, ascending, the last the
/// most it wants: those its dimensions allow (a batch's extents within a
/// 32-bit index, say), the widths that cost the same left out. `bytes`
/// reads the width's bytes off the layout the step allocates at it, so
/// there is no second formula beside the layout, and is non-decreasing
/// over `widths` in each kind: the search bisects, calling `bytes` at
/// about `log₂ widths.len()` of them. `room` is the step's own limit,
/// never what is left of a cap: a width is a function of the step's
/// limit alone (`docs/memory.md`, "Batched only").
///
/// ```
/// use fb_core_gpu::budget::{Layout, widest};
///
/// // A task with no chemistry: `w` rows of 1 KiB on the device and
/// // `w²` of 256 B pinned.
/// let bytes = |w: usize| {
///     let (mut device, mut pinned) = (Layout::new(), Layout::new());
///     device.span::<u8>(w << 10);
///     pinned.span::<u8>((w * w) << 8);
///     (device.bytes(), pinned.bytes())
/// };
/// let widths = [1, 2, 4, 8, 16, 32];
/// // The device binds first.
/// assert_eq!(widest(&widths, (20 << 10, 1 << 20), bytes), Some(16));
/// // The pinned staging binds first.
/// assert_eq!(widest(&widths, (1 << 20, 20 << 10), bytes), Some(8));
/// // Not even the least fits.
/// assert_eq!(widest(&widths, (512, 1 << 20), bytes), None);
/// ```
#[debug_requires(widths.is_sorted_by(|a, b| a < b), "the widths ascend")]
pub fn widest(
    widths: &[usize],
    room: (u64, u64),
    mut bytes: impl FnMut(usize) -> (usize, usize),
) -> Option<usize> {
    let fits = |&w: &usize| {
        let (device, pinned) = bytes(w);
        device as u64 <= room.0 && pinned as u64 <= room.1
    };
    let count = widths.partition_point(fits);
    count.checked_sub(1).map(|last| widths[last])
}
