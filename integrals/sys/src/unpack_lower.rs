//! A packed lower triangle unpacked on the device: [`fb_unpack_lower`]
//! over `fb_core_gpu::device`'s stream and slices ([`unpack_lower`]), what
//! a host step uploads the host integrals' triangle into and writes its
//! square from.

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ScopedDevice, Stream, launch_status, write_address,
};

use crate::fb_unpack_lower;

/// `full`, the `n × n` symmetric matrix, written from `packed`, its
/// packed lower triangle (`(p, q)`, `q <= p`, at `p (p + 1) / 2 + q`, as
/// `fb-integrals-host`'s `*_into` write it), on `stream`: one
/// [`fb_unpack_lower`] launch. `(i, j)` and `(j, i)` are the same bits,
/// and every element of `full` is written and none read. An `n` of 0
/// enqueues nothing.
///
/// # Errors
/// The launch's failure, as [`fb_core_gpu::device::launch_status`] maps
/// it; a fault inside the kernel surfaces at the next sync.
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
