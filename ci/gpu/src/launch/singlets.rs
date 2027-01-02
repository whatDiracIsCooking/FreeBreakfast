//! The singlets family's launch (`ci/kernels/singlets/singlets.h`). The
//! kernel skips an index outside its table, so what the launch trusts is the
//! lengths of the slices it is handed.

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, ScopedDevice, launch_status, write_address,
};

use crate::fb_ci_put_back;

/// [`crate::singlets::Singlets`]' tables on the device.
#[derive(Clone, Copy)]
pub(crate) struct Tables<'a> {
    pub(crate) rows: Part<'a, u64>,
    pub(crate) pivots: Part<'a, u64>,
    pub(crate) patterns: Part<'a, u64>,
    pub(crate) entries: Part<'a, u64>,
}

/// Each of the `k` vectors of `x` rewritten from its pivots by `of`
/// (`fb_ci_put_back`). Enqueue-only.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(
    fits_i32!(of.rows.len()) && fits_i32!(of.pivots.len()) && fits_i32!(of.patterns.len())
        && fits_i32!(of.entries.len()) && fits_i32!(k)
        && fits_i32!(of.rows.len().checked_mul(k)),
    "the tables, the vectors and the block's rows fit a 32-bit index"
)]
#[requires(le!(of.rows.len() * k, x.len()), "x holds the k vectors")]
#[track_caller]
pub(crate) fn put_back(
    gpu: &GpuResources,
    of: Tables<'_>,
    k: usize,
    x: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let x = write_address(x, gpu.stream());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "put_back's contracts"
    )]
    let [rows, pivots, patterns, entries, k] = [
        of.rows.len(),
        of.pivots.len(),
        of.patterns.len(),
        of.entries.len(),
        k,
    ]
    .map(|count| count as i32);
    // SAFETY: each table holds its count's words and `x` the k vectors' rows
    // (the contracts), and the kernel skips an index past those counts. `x`
    // has no other user until the work enqueued here finishes
    // (DeviceSliceMut's promise), so it is apart from the tables, on the
    // guard's live stream.
    let launch = || unsafe {
        fb_ci_put_back(
            gpu.stream().raw(),
            rows,
            of.rows.as_ptr().on(gpu.stream()),
            pivots,
            of.pivots.as_ptr().on(gpu.stream()),
            patterns,
            of.patterns.as_ptr().on(gpu.stream()),
            entries,
            of.entries.as_ptr().on(gpu.stream()),
            k,
            x,
        )
    };
    launch_status("fb_ci_put_back", launch)
}
