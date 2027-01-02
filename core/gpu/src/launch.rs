//! The runtime's own kernel launches, each a safe call over a [`Stream`]
//! and its slices.
//!
//! [`unpack_lower`] is a packed lower triangle written out
//! as its square, which [`upload_triangle`](crate::flow::upload_triangle)
//! launches on each GPU and a caller holding a triangle on the device
//! launches itself, and [`unpack_lower_batch`] a batch of them into a
//! strided block, the CCSD dress phase's.

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::primitives::checked_triangle_len;
use fb_core::{eq, fits_i32, le};

use crate::bindings::fb_unpack_lower;
use crate::device::{
    DeviceSlice, DeviceSliceMut, ScopedDevice, Stream, device_of, launch_status, write_address,
};

#[cfg(test)]
mod tests;

/// `full`, the `n × n` symmetric matrix, written from `packed`, its
/// packed lower triangle, on `stream`.
///
/// `packed` holds `(p, q)`, `q <= p`, at
/// [`lower_index`](fb_core::primitives::lower_index)`(p, q)`, as
/// `fb-integrals-host`'s `*_into` write it. This is the device's
/// out-of-place [`fb_core::primitives::unpack_lower`], [`unpack_lower_batch`]
/// of one triangle into the whole of `full`. `(i, j)` and `(j, i)` are the
/// same bits, and every element of `full` is written and none read. An `n`
/// of 0 enqueues nothing.
///
/// # Errors
/// The launch's failure, as [`launch_status`] maps it; a fault inside the
/// kernel surfaces at the next sync.
#[requires(fits_i32!(n), "fb_unpack_lower: n is an i32")]
#[requires(
    eq!(Some(packed.len()), checked_triangle_len(n)),
    "fb_unpack_lower: packed is the n (n + 1) / 2 doubles of the triangle"
)]
#[requires(
    eq!(Some(full.len()), n.checked_mul(n)),
    "fb_unpack_lower: full is the n × n doubles of the matrix"
)]
#[requires(
    eq!(device_of(packed, stream.physical()), Some(stream.physical()))
        && eq!(device_of(full, stream.physical()), Some(stream.physical())),
    "fb_unpack_lower: packed and full are on the stream's device"
)]
#[track_caller]
pub fn unpack_lower(
    stream: &Stream,
    n: usize,
    packed: &impl DeviceSlice<f64>,
    full: &mut impl DeviceSliceMut<f64>,
) -> Status {
    unpack_lower_batch(stream, packed, full, (1, n), [n * n, n, 1], 0)
}

/// `m` packed lower triangles of symmetric `d × d` matrices written out
/// on `stream` into a strided `m × d × d` block of `out`.
///
/// The triangles lie one after
/// another in `packed`; the block is at `offset` with the strides
/// `(s_r, s_p, s_q)`, one [`fb_unpack_lower`] launch:
///
/// ```text
/// out[offset + r s_r + p s_p + q s_q] ← packed[r d (d + 1) / 2 + p′ (p′ + 1) / 2 + q′]
/// ```
///
/// with `p′ = max(p, q)` and `q′ = min(p, q)`. A copy, every element of the
/// block one of `packed` bit for bit, written and none read; the rest of
/// `out` is left as it was, and an element two `(r, p, q)` reach gets one of
/// their values. An empty block enqueues nothing.
///
/// # Errors
/// The launch's failure, as [`launch_status`] maps it; a fault inside the
/// kernel surfaces at the next sync.
#[requires(fits_i32!(d), "fb_unpack_lower: d is an i32")]
#[requires(
    eq!(Some(packed.len()), checked_triangle_len(d).and_then(|t| t.checked_mul(m))),
    "fb_unpack_lower: packed is the m triangles of d (d + 1) / 2 doubles"
)]
#[requires(
    le!(block_reach(m, d, strides, offset).unwrap_or(usize::MAX), out.len()),
    "fb_unpack_lower: the block lies inside out"
)]
#[requires(
    eq!(device_of(packed, stream.physical()), Some(stream.physical()))
        && eq!(device_of(out, stream.physical()), Some(stream.physical())),
    "fb_unpack_lower: packed and out are on the stream's device"
)]
#[track_caller]
pub fn unpack_lower_batch(
    stream: &Stream,
    packed: &impl DeviceSlice<f64>,
    out: &mut impl DeviceSliceMut<f64>,
    (m, d): (usize, usize),
    strides: [usize; 3],
    offset: usize,
) -> Status {
    let _current = ScopedDevice::new(stream.physical());
    let target = write_address(out, stream).wrapping_add(offset);
    // A stride past i64 is one a dimension of 1 never multiplies (a used
    // one is under the block's reach, a slice's length), so it is clamped;
    // m is at most packed's length when d is positive, so the cast is exact
    // whenever the kernel runs.
    let [s_r, s_p, s_q] = strides.map(|s| i64::try_from(s).unwrap_or(i64::MAX));
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "unpack_lower_batch's contract on d"
    )]
    let (count, order) = (i64::try_from(m).unwrap_or(i64::MAX), d as i32);
    // SAFETY: packed is the m triangles of d (d + 1) / 2 doubles every read
    // indexes and every store lands in out's block, inside out (the
    // contracts, d an i32, so its cast is exact); out has no other user
    // until the enqueued work finishes (DeviceSliceMut's promise), so it is
    // apart from packed; the call only enqueues, on the stream whose device
    // is current.
    let launch = || unsafe {
        fb_unpack_lower(
            stream.raw(),
            count,
            order,
            packed.as_ptr().on(stream),
            s_r,
            s_p,
            s_q,
            target,
        )
    };
    launch_status("fb_unpack_lower", launch)
}

/// One past the last element of `out` the `m × d × d` block at `offset`
/// with `strides` reaches, 0 for an empty block; `None` past `usize`.
fn block_reach(m: usize, d: usize, [s_r, s_p, s_q]: [usize; 3], offset: usize) -> Option<usize> {
    if m == 0 || d == 0 {
        return Some(0);
    }
    [(m - 1, s_r), (d - 1, s_p), (d - 1, s_q)]
        .into_iter()
        .try_fold(offset, |at, (k, s)| at.checked_add(k.checked_mul(s)?))?
        .checked_add(1)
}
