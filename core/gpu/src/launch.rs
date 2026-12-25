//! The runtime's own kernel launches, each a safe call over a [`Stream`]
//! and its slices: [`unpack_lower`], a packed lower triangle written out
//! as its square, which [`upload_triangle`](crate::flow::upload_triangle)
//! launches on each GPU and a caller holding a triangle on the device
//! launches itself.

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32};

use crate::bindings::fb_unpack_lower;
use crate::device::{
    DeviceSlice, DeviceSliceMut, ScopedDevice, Stream, launch_status, write_address,
};

#[cfg(test)]
mod tests;

/// `full`, the `n × n` symmetric matrix, written from `packed`, its
/// packed lower triangle (`(p, q)`, `q <= p`, at
/// [`lower_index`](fb_core::primitives::lower_index)`(p, q)`, as
/// `fb-integrals-host`'s `*_into` write it), on `stream`: one
/// [`fb_unpack_lower`] launch, the device's out-of-place
/// [`fb_core::primitives::unpack_lower`]. `(i, j)` and `(j, i)` are the same bits,
/// and every element of `full` is written and none read. An `n` of 0
/// enqueues nothing.
///
/// # Errors
/// The launch's failure, as [`launch_status`] maps it; a fault inside the
/// kernel surfaces at the next sync.
#[requires(fits_i32!(n), "fb_unpack_lower: n is an i32")]
#[requires(
    eq!(Some(packed.len()), n.checked_mul(n + 1).map(|t| t / 2)),
    "fb_unpack_lower: packed is the n (n + 1) / 2 doubles of the triangle"
)]
#[requires(
    eq!(Some(full.len()), n.checked_mul(n)),
    "fb_unpack_lower: full is the n × n doubles of the matrix"
)]
#[track_caller]
pub fn unpack_lower(
    stream: &Stream,
    n: usize,
    packed: &impl DeviceSlice<f64>,
    full: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(stream.physical());
    // SAFETY: packed is the n (n + 1) / 2 doubles every read indexes and
    // full the n² every store does (the contracts, n an i32, so the cast is
    // exact); full has no other user until the enqueued work finishes
    // (DeviceSliceMut's promise), so it is apart from packed; the call only
    // enqueues, on the stream whose device is current.
    let launch =
        || unsafe { fb_unpack_lower(stream.raw(), n as i32, packed.as_ptr(), write_address(full)) };
    launch_status("fb_unpack_lower", launch)
}
