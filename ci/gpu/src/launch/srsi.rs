//! The srsi family's launches (`ci/kernels/srsi/srsi.h`): a batch's finish
//! and its multipliers' seed-free terms. Each kernel reads and writes every
//! tuple of the batch it is given the counts of, so what a launch trusts is
//! the lengths of the slices it is handed against those counts, which its
//! contracts check.

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, ScopedDevice, launch_status, write_address,
};

use crate::srsi::{FINISH_FIELDS, dots_len, sums_len};
use crate::{fb_ci_srsi_finish, fb_ci_srsi_finish_workspace_bytes, fb_ci_srsi_terms};

/// A batch's tuples, `(b1 − b0) nv nc`, saturating so a contract fails
/// rather than wraps.
fn tuples((nc, nv): (usize, usize), (b0, b1): (usize, usize)) -> usize {
    b1.saturating_sub(b0).saturating_mul(nv).saturating_mul(nc)
}

/// The doubles of [`finish`]'s partials over a batch of `nb` virtual
/// orbitals of `(nc, nv)`: [`fb_ci_srsi_finish_workspace_bytes`].
///
/// A row of
/// [`FINISH_FIELDS`] a block the launch picks. Pure in its counts, so a
/// plan asks it with no device; 0 for a count past a 32-bit int.
#[must_use]
pub fn finish_workspace_len((nc, nv): (usize, usize), nb: usize) -> usize {
    let at = |x: usize| i32::try_from(x).unwrap_or(-1);
    // SAFETY: a plain host function of its arguments: it reads no memory
    // and calls no runtime.
    let bytes = unsafe { fb_ci_srsi_finish_workspace_bytes(at(nb), at(nv), at(nc)) };
    bytes / size_of::<f64>()
}

/// The batch `[b0, b1)`'s finish over `y`, its direct then exchange rows
/// at `λ = lambda`, into `out`'s [`FINISH_FIELDS`] doubles
/// ([`fb_ci_srsi_finish`]).
///
/// With `dead`, a mode at round-off of its tuple is
/// skipped. Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (no core or virtual orbital); a
/// fault inside the kernel surfaces at the next sync.
#[requires(le!(b0, b1) && le!(b1, nv), "the batch is within the virtual orbitals")]
#[requires(
    fits_i32!(nv) && fits_i32!(nc) && fits_i32!(lambda.len()),
    "the counts fit a 32-bit int"
)]
#[requires(
    le!(tuples((nc, nv), (b0, b1)).saturating_mul(lambda.len()).saturating_mul(2), y.len()),
    "y holds the batch's direct and exchange rows"
)]
#[requires(le!(nv, ev.len()) && le!(nc, ec.len()), "ev and ec hold the orbitals")]
#[requires(
    le!(finish_workspace_len((nc, nv), b1 - b0), partials.len()) && le!(FINISH_FIELDS, out.len()),
    "partials hold the query's doubles and out the fields"
)]
#[expect(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub fn finish(
    gpu: &GpuResources,
    (nc, nv): (usize, usize),
    (b0, b1): (usize, usize),
    y: &impl DeviceSlice<f64>,
    lambda: &impl DeviceSlice<f64>,
    (ec, ev): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    dead: Option<f64>,
    partials: &mut impl DeviceSliceMut<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let partials_bytes = partials.len() * size_of::<f64>();
    let (partials, out) = (
        write_address(partials, gpu.stream()),
        write_address(out, gpu.stream()),
    );
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "finish's contracts"
    )]
    let (nb, m, nv, nc, b0) = (
        (b1 - b0) as i32,
        lambda.len() as i32,
        nv as i32,
        nc as i32,
        b0 as i32,
    );
    // SAFETY: `y` holds the batch's 2 (b1 − b0) nv nc m doubles, `ev` and
    // `ec` the orbitals' energies, λ its m, `partials` the workspace
    // query's doubles and `out` one row of fields (the contracts), and the kernel
    // reads and writes no index past those counts. `partials` and `out`
    // have no other user until the work enqueued here finishes
    // (DeviceSliceMut's promise), so they are apart from what it reads, on
    // the guard's live stream.
    let launch = || unsafe {
        fb_ci_srsi_finish(
            gpu.stream().raw(),
            nb,
            nv,
            nc,
            m,
            b0,
            y.as_ptr().on(gpu.stream()),
            lambda.as_ptr().on(gpu.stream()),
            ev.as_ptr().on(gpu.stream()),
            ec.as_ptr().on(gpu.stream()),
            dead.is_some(),
            dead.unwrap_or(0.0),
            partials,
            partials_bytes,
            out,
        )
    };
    launch_status("fb_ci_srsi_finish", launch)
}

/// The batch `[b0, b1)`'s seed-free terms over `y` and the `nbra` bras'
/// rows `ys` at `λ = lambda` ([`fb_ci_srsi_terms`]).
///
/// `a_terms`, `y_terms`,
/// `w` and `delta` are written, the bars and the couplings added onto `sums`,
/// [`sums_len`] doubles, through `dots`, [`dots_len`]'s. Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal (no core or virtual orbital); a
/// fault inside the kernel surfaces at the next sync.
#[requires(le!(b0, b1) && le!(b1, nv), "the batch is within the virtual orbitals")]
#[requires(
    fits_i32!(nv) && fits_i32!(nc) && fits_i32!(lambda.len()) && fits_i32!(nbra),
    "the counts fit a 32-bit int"
)]
#[requires(
    le!(tuples((nc, nv), (b0, b1)).saturating_mul(lambda.len()).saturating_mul(2), y.len())
        && le!(tuples((nc, nv), (b0, b1)).saturating_mul(lambda.len()).saturating_mul(nbra), ys.len()),
    "y holds the batch's direct and exchange rows, and ys each bra's"
)]
#[requires(le!(nv, ev.len()) && le!(nc, ec.len()), "ev and ec hold the orbitals")]
#[requires(
    le!(tuples((nc, nv), (b0, b1)).saturating_mul(lambda.len()).saturating_mul(1 + nbra), a_terms.len())
        && le!(tuples((nc, nv), (b0, b1)).saturating_mul(lambda.len()).saturating_mul(1 + nbra), y_terms.len())
        && le!(tuples((nc, nv), (b0, b1)).saturating_mul(lambda.len()), w.len())
        && le!(tuples((nc, nv), (b0, b1)), delta.len()),
    "the terms, w and delta hold the batch's rows"
)]
#[requires(
    le!(dots_len(tuples((nc, nv), (b0, b1)), nbra), dots.len())
        && le!(sums_len((nc, nv), nbra), sums.len()),
    "dots and sums hold theirs"
)]
#[expect(clippy::too_many_arguments, reason = "the launch wrapper's signature")]
#[track_caller]
pub fn terms(
    gpu: &GpuResources,
    (nc, nv): (usize, usize),
    (b0, b1): (usize, usize),
    nbra: usize,
    (y, ys): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    lambda: &impl DeviceSlice<f64>,
    (ec, ev): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    (a_terms, y_terms): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    (w, delta): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    dots: &mut impl DeviceSliceMut<f64>,
    sums: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let (a_terms, y_terms) = (
        write_address(a_terms, gpu.stream()),
        write_address(y_terms, gpu.stream()),
    );
    let (w, delta) = (
        write_address(w, gpu.stream()),
        write_address(delta, gpu.stream()),
    );
    let (dots, sums) = (
        write_address(dots, gpu.stream()),
        write_address(sums, gpu.stream()),
    );
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "terms' contracts"
    )]
    let (nb, m, nv, nc, b0, nbra) = (
        (b1 - b0) as i32,
        lambda.len() as i32,
        nv as i32,
        nc as i32,
        b0 as i32,
        nbra as i32,
    );
    // SAFETY: each slice holds the doubles its counts give (the
    // contracts), and the kernels read and write no index past them: y
    // the batch's two rows of every tuple, ys each bra's, the terms the
    // ket's and each bra's, w and delta the ket's, dots each tuple's and
    // sums each sum's with its absolute sum. The six outputs have no other
    // user until the work enqueued here finishes (DeviceSliceMut's
    // promise), so they are apart from each other and from what the
    // kernels read, on the guard's live stream.
    let launch = || unsafe {
        fb_ci_srsi_terms(
            gpu.stream().raw(),
            nb,
            nv,
            nc,
            m,
            b0,
            nbra,
            y.as_ptr().on(gpu.stream()),
            ys.as_ptr().on(gpu.stream()),
            lambda.as_ptr().on(gpu.stream()),
            ev.as_ptr().on(gpu.stream()),
            ec.as_ptr().on(gpu.stream()),
            a_terms,
            y_terms,
            w,
            delta,
            dots,
            sums,
        )
    };
    launch_status("fb_ci_srsi_terms", launch)
}
