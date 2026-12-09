//! The solver family's launches (`ci/kernels/solver/solver.h`): S² on a
//! block and the penalized diagonal. Each kernel skips a link outside its
//! set, the orbitals or its list, so what a launch trusts is the lengths of
//! the slices it is handed against the counts it is given, which its
//! contracts check.

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, ScopedDevice, launch_status, write_address,
};

use super::sigma::{MAX_ORBITALS, per, rows};
use crate::strings::DeviceStringSet;
use crate::{fb_ci_precondition, fb_ci_spin_diagonal, fb_ci_spin_square};

/// `y = (accumulate ? y : 0) + scale (S² − shift) x` for the `k` vectors
/// of `x` over `alpha` and `beta` in the layout, `constant` S²'s constant
/// part (`fb_ci_spin_square`). Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (a symmetric layout over two sets
/// of different counts); a fault inside the kernel surfaces at the next
/// sync.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    fits_i32!(rows(symmetric, alpha, beta).checked_mul(k)),
    "the block's rows fit a 32-bit index"
)]
#[requires(
    le!(rows(symmetric, alpha, beta) * k, x.len()) && le!(rows(symmetric, alpha, beta) * k, y.len()),
    "x and y hold the k vectors"
)]
#[allow(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub(crate) fn spin_square(
    gpu: &GpuResources,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    symmetric: bool,
    (constant, shift, scale): (f64, f64, f64),
    accumulate: bool,
    k: usize,
    x: &impl DeviceSlice<f64>,
    y: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let y = write_address(y);
    let (links_a, strings_b, links_b) = (alpha.replacements(), beta.strings(), beta.replacements());
    // SAFETY: `x` and `y` hold the k vectors' rows over the two sets'
    // counts (the contracts); each table holds its count's strings and
    // lists, and the kernel skips a link outside its set, the n orbitals or
    // its list, so no index passes those counts. `y` has no other user
    // until the work enqueued here finishes (DeviceSliceMut's promise), so
    // it is apart from what it reads, on the guard's live stream.
    let launch = || unsafe {
        fb_ci_spin_square(
            gpu.stream().raw(),
            symmetric,
            n as i32,
            alpha.strings().len() as i32,
            strings_b.len() as i32,
            links_a.as_ptr(),
            per(alpha),
            strings_b.as_ptr(),
            links_b.as_ptr(),
            per(beta),
            constant,
            shift,
            scale,
            accumulate,
            k as i32,
            x.as_ptr(),
            y,
        )
    };
    launch_status("fb_ci_spin_square", launch)
}

/// `shifted = diagonal + scale (diag(S²) − shift)` for every row of a
/// vector in the layout, `diagonal` the full layout's
/// (`fb_ci_spin_diagonal`). Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (a symmetric layout over two sets
/// of different counts); a fault inside the kernel surfaces at the next
/// sync.
#[requires(le!(1, n) && le!(n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(fits_i32!(rows(false, alpha, beta)), "the determinants fit a 32-bit index")]
#[requires(
    le!(rows(false, alpha, beta), diagonal.len())
        && le!(rows(symmetric, alpha, beta), shifted.len()),
    "diagonal holds every determinant and shifted the layout's rows"
)]
#[track_caller]
pub(crate) fn spin_diagonal(
    gpu: &GpuResources,
    n: usize,
    (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
    symmetric: bool,
    (constant, shift, scale): (f64, f64, f64),
    diagonal: &impl DeviceSlice<f64>,
    shifted: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let shifted = write_address(shifted);
    let (strings_a, strings_b) = (alpha.strings(), beta.strings());
    // SAFETY: `diagonal` holds every determinant of the two sets' counts
    // and `shifted` the layout's rows, each set's strings its count's
    // words (the contracts); `shifted` has no other user until the work
    // enqueued here finishes, so it is apart from what it reads.
    let launch = || unsafe {
        fb_ci_spin_diagonal(
            gpu.stream().raw(),
            symmetric,
            n as i32,
            strings_a.len() as i32,
            strings_b.len() as i32,
            strings_a.as_ptr(),
            strings_b.as_ptr(),
            constant,
            shift,
            scale,
            diagonal.as_ptr(),
            shifted,
        )
    };
    launch_status("fb_ci_spin_diagonal", launch)
}

/// `out_i = 1 / max(shifted_i − shift, floor)` for the `n` elements of
/// `shifted` (`fb_ci_precondition`). Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (a floor not above zero).
#[requires(fits_i32!(n), "the elements fit a 32-bit index")]
#[requires(le!(n, shifted.len()) && le!(n, out.len()), "shifted and out hold the elements")]
#[track_caller]
pub(crate) fn precondition(
    gpu: &GpuResources,
    n: usize,
    (shift, floor): (f64, f64),
    shifted: &impl DeviceSlice<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let out = write_address(out);
    // SAFETY: `shifted` and `out` hold the n elements (the contracts); `out`
    // has no other user until the work enqueued here finishes, so it is
    // apart from `shifted`.
    let launch = || unsafe {
        fb_ci_precondition(
            gpu.stream().raw(),
            n as i32,
            shift,
            floor,
            shifted.as_ptr(),
            out,
        )
    };
    launch_status("fb_ci_precondition", launch)
}
