//! Square matrices of short vectors transposed in place on the device:
//! [`fb_transpose_squares`] over `fb_core_gpu::device`'s stream and slices
//! ([`transpose_squares`]), what puts the Hessian's X, `(∇_k m n|P)`, with
//! its contracted index n outermost, so its cross terms contract it as one
//! gemm (`docs/hessian.md`, "The passes").

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32};
use fb_core_gpu::device::{DeviceSliceMut, ScopedDevice, Stream, launch_status, write_address};

use crate::fb_transpose_squares;

/// Transposes each of the `n_mat` squares of `x` in place on `stream`,
/// exchanging block `(r, c)` with block `(c, r)`.
///
/// Each square is `n × n` blocks of `nb` doubles, element `(k, r, c, p)` at
/// `((k n + r) n + c) nb + p`, every element moved and none computed. One
/// [`fb_transpose_squares`] launch; an empty extent enqueues nothing.
///
/// # Errors
/// The launch's failure, as [`fb_core_gpu::device::launch_status`] maps
/// it; a fault inside the kernel surfaces at the next sync.
#[requires(
    fits_i32!(n_mat) && fits_i32!(n) && fits_i32!(nb),
    "fb_transpose_squares: each extent is an i32"
)]
#[requires(
    eq!(Some(x.len()), n_mat.checked_mul(n).and_then(|t| t.checked_mul(n)).and_then(|t| t.checked_mul(nb))),
    "fb_transpose_squares: x is the n_mat n² nb doubles of the squares"
)]
#[track_caller]
pub fn transpose_squares(
    stream: &Stream,
    (n_mat, n, nb): (usize, usize, usize),
    x: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(stream.physical());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "transpose_squares' contracts: each count is an i32"
    )]
    // SAFETY: x is the n_mat n² nb doubles every read and store indexes (the
    // contracts, each extent an i32, so the casts are exact); x has no other
    // user until the enqueued work finishes (DeviceSliceMut's promise); the
    // call only enqueues, on the stream whose device is current.
    let launch = || unsafe {
        fb_transpose_squares(
            stream.raw(),
            n_mat as i32,
            n as i32,
            nb as i32,
            write_address(x, stream),
        )
    };
    launch_status("fb_transpose_squares", launch)
}
