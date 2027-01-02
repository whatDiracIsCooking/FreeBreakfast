//! A square packed into a lower triangle on the device, each pair's two
//! elements summed ([`pack_lower`] over [`fb_pack_lower`]), the
//! conventional ERI's packed density; its unpack is the runtime's own
//! (`fb_core_gpu::launch::unpack_lower`).

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ScopedDevice, Stream, launch_status, write_address,
};

use crate::fb_pack_lower;

/// Writes `packed`, a packed lower triangle, from `full`, `n × n`
/// column-major, on `stream`, in one [`fb_pack_lower`] launch.
///
/// The triangle holds `(p, q)`, `q <= p`, at `p (p + 1) / 2 + q`. `(p, q)`,
/// `q < p`, is `full`'s `(p, q) + (q, p)` and `(p, p)` its `(p, p)`, so a
/// sum over every ordered pair is a sum over packed pairs; a non-symmetric
/// `full` packs its symmetric part, twice it off the diagonal. Every element
/// of `packed` is written and none read. An `n` of 0 enqueues nothing.
///
/// # Errors
/// The launch's failure, as [`fb_core_gpu::device::launch_status`] maps
/// it; a fault inside the kernel surfaces at the next sync.
#[requires(fits_i32!(n), "fb_pack_lower: n is an i32")]
#[requires(
    eq!(Some(full.len()), n.checked_mul(n)),
    "fb_pack_lower: full is the n × n doubles of the matrix"
)]
#[requires(
    eq!(Some(packed.len()), n.checked_mul(n + 1).map(|t| t / 2)),
    "fb_pack_lower: packed is the n (n + 1) / 2 doubles of the triangle"
)]
#[track_caller]
pub fn pack_lower(
    stream: &Stream,
    n: usize,
    full: &impl DeviceSlice<f64>,
    packed: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(stream.physical());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "pack_lower's contracts: each count is an i32"
    )]
    // SAFETY: full is the n² doubles every read indexes and packed the
    // n (n + 1) / 2 every store does (the contracts, n an i32, so the cast
    // is exact); packed has no other user until the enqueued work finishes
    // (DeviceSliceMut's promise), so it is apart from full; the call only
    // enqueues, on the stream whose device is current.
    let launch = || unsafe {
        fb_pack_lower(
            stream.raw(),
            n as i32,
            full.as_ptr().on(stream),
            write_address(packed, stream),
        )
    };
    launch_status("fb_pack_lower", launch)
}
