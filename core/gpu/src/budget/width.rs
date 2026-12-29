//! A step's adaptive width: the widest of its admissible widths whose
//! bytes fit its room in both kinds (`docs/memory.md`, "Adaptive widths"),
//! the same search over a range of widths, and a chunk's rows under a cap.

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

/// The widest of `lo..=hi` that `fits`; `None` when `lo` does not, or the
/// range is empty, which the caller refuses in its own words.
///
/// The search is [`widest`]'s over a range of widths rather than a list,
/// for a fit that is a predicate and not a layout's two kinds (a share of
/// a buffer already made, say). `fits` is monotone, true up to the widest
/// and false past it, and is called at about `log₂ (hi - lo)` widths.
///
/// ```
/// use fb_core_gpu::budget::widest_in;
///
/// // A batch of `w` rows of 3 KiB within 20 KiB.
/// let fits = |w: usize| (3 * w) << 10 <= 20 << 10;
/// assert_eq!(widest_in(1, 100, fits), Some(6));
/// // The range stops below the fit.
/// assert_eq!(widest_in(1, 4, fits), Some(4));
/// // Not even the least fits.
/// assert_eq!(widest_in(7, 100, fits), None);
/// ```
pub fn widest_in(lo: usize, hi: usize, mut fits: impl FnMut(usize) -> bool) -> Option<usize> {
    if lo > hi || !fits(lo) {
        return None;
    }
    let (mut lo, mut hi) = (lo, hi);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Some(lo)
}

/// How many of `rows` rows of `bytes_per_row` each a chunk of
/// `cap_bytes` takes.
///
/// As many as it holds, at least one, so a row past the
/// cap still makes progress, and at most `rows` (one when `rows` is 0); a
/// row of no bytes takes them all.
///
/// ```
/// use fb_core_gpu::budget::rows_under;
///
/// assert_eq!(rows_under(1 << 20, 3 << 10, 1000), 341);
/// assert_eq!(rows_under(1 << 20, 3 << 10, 100), 100);
/// // One row is past the cap: it goes alone.
/// assert_eq!(rows_under(1 << 10, 3 << 10, 100), 1);
/// ```
pub fn rows_under(cap_bytes: usize, bytes_per_row: usize, rows: usize) -> usize {
    cap_bytes
        .checked_div(bytes_per_row)
        .unwrap_or(usize::MAX)
        .clamp(1, rows.max(1))
}
