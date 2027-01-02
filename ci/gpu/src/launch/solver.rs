//! The solver family's launches (`ci/kernels/solver/solver.h`): S² on a
//! block and the penalized diagonal. Each kernel skips a link outside its
//! set, the orbitals or its list, and over a restricted space a row or a
//! target its tables do not place, so what a launch trusts is the lengths of
//! the slices it is handed against the counts it is given, which its
//! contracts check.
//!
//! A launch with `restricted` runs over the space of the α copy's tables
//! ([`crate::strings::DeviceStringSet::upload_space`]), its rows and the
//! vector it reads both the space's own: S² maps the space into itself.

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, ScopedDevice, launch_status, write_address,
};

pub(crate) use super::sigma::Sector;
use super::sigma::{MAX_ORBITALS, per, rows_over, string_count};
use crate::{fb_ci_precondition, fb_ci_spin_diagonal, fb_ci_spin_square};

/// The operator `scale (S² − shift)` a solver launch applies, and what it
/// is over.
#[derive(Clone, Copy)]
pub(crate) struct SpinOperator<'a> {
    /// The orbitals, the two sets and the layout.
    pub(crate) sector: Sector<'a>,
    /// Whether the vectors are over the space of the α copy's tables.
    pub(crate) restricted: bool,
    /// S²'s constant part, `S_z (S_z + 1) + N_β`.
    pub(crate) constant: f64,
    /// What is taken from S².
    pub(crate) shift: f64,
    /// What the difference is scaled by.
    pub(crate) scale: f64,
}

impl SpinOperator<'_> {
    /// The rows of a vector the operator is over, in the layout with
    /// `symmetric`.
    fn rows(&self, symmetric: bool) -> usize {
        let Sector { alpha, beta, .. } = self.sector;
        rows_over(symmetric, alpha, beta, self.restricted.then_some(0))
    }
}

/// `y = (accumulate ? y : 0) + scale (S² − shift) x` for the `k` vectors
/// of `x` over `op`'s sets in the layout, or over the α set's space with
/// `op.restricted` (`fb_ci_spin_square`). Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (a symmetric layout over two sets
/// of different counts or over a space); a fault inside the kernel
/// surfaces at the next sync.
#[requires(le!(1, op.sector.n) && le!(op.sector.n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(
    fits_i32!(k) && fits_i32!(op.rows(op.sector.symmetric).checked_mul(k)),
    "the vectors and the block's rows fit a 32-bit index"
)]
#[requires(
    le!(op.rows(op.sector.symmetric) * k, x.len())
        && le!(op.rows(op.sector.symmetric) * k, y.len()),
    "x and y hold the k vectors"
)]
#[track_caller]
pub(crate) fn spin_square(
    gpu: &GpuResources,
    op: SpinOperator<'_>,
    accumulate: bool,
    k: usize,
    x: &impl DeviceSlice<f64>,
    y: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let y = write_address(y, gpu.stream());
    let Sector {
        n,
        alpha,
        beta,
        symmetric,
    } = op.sector;
    let SpinOperator {
        restricted,
        constant,
        shift,
        scale,
        ..
    } = op;
    let (links_a, strings_b, links_b) = (alpha.replacements(), beta.strings(), beta.replacements());
    let tables = restricted
        .then(|| alpha.space(gpu.stream(), beta, 0, 0))
        .flatten();
    let at = tables.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "spin_square's contracts"
    )]
    let (n, k) = (n as i32, k as i32);
    // SAFETY: `x` and `y` hold the k vectors' rows over the two sets'
    // counts, or over the space's dimension (the contracts); each table
    // holds its count's strings and lists, and the kernel skips a link
    // outside its set, the n orbitals or its list, and a row or a target
    // the space's tables do not place within its dimension, so no index
    // passes those counts. `tables` outlives the call, and its arrays are
    // the two copies' live device memory. `y` has no other user until the
    // work enqueued here finishes (DeviceSliceMut's promise), so it is
    // apart from what it reads, on the guard's live stream.
    let launch = || unsafe {
        fb_ci_spin_square(
            gpu.stream().raw(),
            symmetric,
            n,
            string_count(alpha),
            string_count(beta),
            links_a.as_ptr().on(gpu.stream()),
            per(alpha),
            strings_b.as_ptr().on(gpu.stream()),
            links_b.as_ptr().on(gpu.stream()),
            per(beta),
            at,
            constant,
            shift,
            scale,
            accumulate,
            k,
            x.as_ptr().on(gpu.stream()),
            y,
        )
    };
    launch_status("fb_ci_spin_square", launch)
}

/// `shifted = diagonal + scale (diag(S²) − shift)` for every row of a
/// vector in the layout, `diagonal` the full layout's, or with
/// `op.restricted` both over the α set's space (`fb_ci_spin_diagonal`).
/// Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (a symmetric layout over two sets
/// of different counts or over a space); a fault inside the kernel
/// surfaces at the next sync.
#[requires(le!(1, op.sector.n) && le!(op.sector.n, MAX_ORBITALS), "one to 64 orbitals")]
#[requires(fits_i32!(op.rows(false)), "the determinants fit a 32-bit index")]
#[requires(
    le!(op.rows(false), diagonal.len()) && le!(op.rows(op.sector.symmetric), shifted.len()),
    "diagonal holds every determinant and shifted the layout's rows"
)]
#[track_caller]
pub(crate) fn spin_diagonal(
    gpu: &GpuResources,
    op: SpinOperator<'_>,
    diagonal: &impl DeviceSlice<f64>,
    shifted: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let shifted = write_address(shifted, gpu.stream());
    let Sector {
        n,
        alpha,
        beta,
        symmetric,
    } = op.sector;
    let SpinOperator {
        restricted,
        constant,
        shift,
        scale,
        ..
    } = op;
    let (strings_a, strings_b) = (alpha.strings(), beta.strings());
    let tables = restricted
        .then(|| alpha.space(gpu.stream(), beta, 0, 0))
        .flatten();
    let at = tables.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "spin_diagonal's contracts"
    )]
    let n = n as i32;
    // SAFETY: `diagonal` holds every determinant of the two sets' counts,
    // or of the space, and `shifted` the layout's rows, each set's strings
    // its count's words (the contracts), and the kernel skips a row the
    // space's tables do not place among the strings; `tables` outlives the
    // call, its arrays the two copies' live device memory. `shifted` has no
    // other user until the work enqueued here finishes, so it is apart from
    // what it reads.
    let launch = || unsafe {
        fb_ci_spin_diagonal(
            gpu.stream().raw(),
            symmetric,
            n,
            string_count(alpha),
            string_count(beta),
            strings_a.as_ptr().on(gpu.stream()),
            strings_b.as_ptr().on(gpu.stream()),
            at,
            constant,
            shift,
            scale,
            diagonal.as_ptr().on(gpu.stream()),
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
    shift: f64,
    floor: f64,
    shifted: &impl DeviceSlice<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let out = write_address(out, gpu.stream());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "precondition's contracts"
    )]
    let n = n as i32;
    // SAFETY: `shifted` and `out` hold the n elements (the contracts); `out`
    // has no other user until the work enqueued here finishes, so it is
    // apart from `shifted`.
    let launch = || unsafe {
        fb_ci_precondition(
            gpu.stream().raw(),
            n,
            shift,
            floor,
            shifted.as_ptr().on(gpu.stream()),
            out,
        )
    };
    launch_status("fb_ci_precondition", launch)
}
