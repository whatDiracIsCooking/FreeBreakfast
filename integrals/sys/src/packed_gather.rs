//! Density fitting's packed gather on the step layer: a packed batch of
//! aux functions into square matrices through [`fb_packed_gather`], over
//! `fb_core_gpu::device`'s stream and slices ([`gather_tables`],
//! [`packed_gather`]).
//!
//! The kernel stores at the `(m, n)` each column's tables hold, which it
//! reads from device memory. They come in on the host, are checked inside
//! the matrix and uploaded by [`gather_tables`], which keeps the device
//! bytes, by value, in a [`GatherTables`] whose fields are private, with
//! the stream it uploaded them on; [`packed_gather`] reads them only
//! through it, and launches on that stream, behind the upload
//! (`docs/gpu_layer.md`, "The safe wrapper"). So no device table a caller
//! could fill reaches the launch, and a pass checks and uploads its tables
//! once, not once a batch.

use contracts::requires;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSlice, Pending, ScopedDevice, Stream, launch_status, part_mut,
    write_address,
};

use crate::{fb_launch_status, fb_packed_gather, fb_packed_gather_f32, wwr_stream};

/// The kernel's name, which every refusal here names.
const KERNEL: &str = "fb_packed_gather";

/// The elements [`packed_gather`] moves, `f64` and `f32`: B's rows and
/// its fp32 copy's. Sealed: each is a launch wrapper of the library, and
/// no other element has one.
pub trait Gathered: sealed::Launch {}

mod sealed {
    use super::{fb_launch_status, wwr_stream};

    /// The wrapper that gathers `Self`, and its name for a status.
    pub trait Launch: Sized {
        const NAME: &'static str;
        const LAUNCH: unsafe extern "C" fn(
            wwr_stream,
            i32,
            i32,
            i32,
            *const i32,
            *const i32,
            *const f64,
            *const Self,
            *mut Self,
        ) -> fb_launch_status;
    }
}

impl sealed::Launch for f64 {
    const NAME: &'static str = KERNEL;
    const LAUNCH: unsafe extern "C" fn(
        wwr_stream,
        i32,
        i32,
        i32,
        *const i32,
        *const i32,
        *const Self,
        *const Self,
        *mut Self,
    ) -> fb_launch_status = fb_packed_gather;
}
impl Gathered for f64 {}

impl sealed::Launch for f32 {
    const NAME: &'static str = "fb_packed_gather_f32";
    const LAUNCH: unsafe extern "C" fn(
        wwr_stream,
        i32,
        i32,
        i32,
        *const i32,
        *const i32,
        *const f64,
        *const Self,
        *mut Self,
    ) -> fb_launch_status = fb_packed_gather_f32;
}
impl Gathered for f32 {}

/// Holds the tables of a gather on the device, as [`gather_tables`] checked
/// and uploaded them.
///
/// The device slice is held here by value, so no one else writes it while
/// [`packed_gather`] trusts it, and so is the stream the upload went on, the
/// one every gather through it launches on.
///
/// Only [`gather_tables`] makes one, its fields private:
///
/// ```compile_fail,E0451
/// use fb_core_gpu::budget::DeviceTenant;
/// use fb_core_gpu::device::Stream;
/// use fb_integrals_sys::GatherTables;
///
/// fn forge<'s>(stream: &'s Stream, dev: DeviceTenant<i32>) -> GatherTables<'s, DeviceTenant<i32>> {
///     GatherTables { stream, dev, n_ao: 1, n_columns: 1 }
/// }
/// ```
pub struct GatherTables<'s, D> {
    stream: &'s Stream,
    dev: D,
    n_ao: usize,
    n_columns: usize,
}

impl<D> GatherTables<'_, D> {
    /// The order of the square matrices the tables stand in.
    #[must_use]
    pub fn n_ao(&self) -> usize {
        self.n_ao
    }

    /// The packed columns the tables place.
    #[must_use]
    pub fn n_columns(&self) -> usize {
        self.n_columns
    }
}

/// Checks the tables of a gather inside an `n_ao × n_ao` matrix and uploads
/// them into the head of `dev` on `stream`.
///
/// `tables` holds each column's row `m` (`n_columns` of them), then its
/// column `n` (as many), as the eri step's `pair_columns` writes them. The
/// [`GatherTables`] keeps `dev` and `stream`; the upload's [`Pending`] holds
/// `tables` until its wait.
///
/// # Errors
/// The upload's failure.
///
/// # Panics
/// If a column's `m` or `n` is outside `[0, n_ao)`, naming the kernel and
/// the column, before anything is enqueued.
#[requires(
    le!(1, n_ao) && fits_i32!(n_ao),
    "fb_packed_gather: n_ao is a positive i32"
)]
#[requires(
    le!(1, n_columns) && fits_i32!(n_columns),
    "fb_packed_gather: n_columns is a positive i32"
)]
#[requires(
    eq!(2 * n_columns, tables.len()),
    "fb_packed_gather: tables is the rows and the columns"
)]
#[requires(le!(tables.len(), dev.len()), "fb_packed_gather: dev holds tables")]
#[track_caller]
pub fn gather_tables<'s, H: HostSlice<i32>, D: DeviceSliceMut<i32>>(
    stream: &'s Stream,
    (n_ao, n_columns): (usize, usize),
    tables: H,
    mut dev: D,
) -> Result<(GatherTables<'s, D>, Pending<'s, H>)> {
    {
        // SAFETY: `len()` elements of host memory reached only through
        // `tables` (HostSlice's promise), borrowed shared for this block.
        let t = unsafe { std::slice::from_raw_parts(tables.as_ptr(), tables.len()) };
        let (rows, cols) = t.split_at(n_columns);
        check_indices(KERNEL, n_ao, rows, cols);
    }
    let len = tables.len();
    let uploaded = stream.upload(&mut part_mut(&mut dev, 0, len), tables)?;
    Ok((
        GatherTables {
            stream,
            dev,
            n_ao,
            n_columns,
        },
        uploaded,
    ))
}

/// Gathers the packed batch `packed` into the square matrices of `slab`, in
/// one launch.
///
/// It gathers `b` aux functions of `n_columns` each, pair-fastest (element
/// `(c, q)` at `c + n_columns q`), into `slab`, `b` matrices of `n_ao ×
/// n_ao` (element `(m, n)` of function `q` at `n + n_ao (m + n_ao q)`),
/// `n_ao` and `n_columns` the `tables`': one [`fb_packed_gather`] launch on
/// the stream `tables` were uploaded on, or [`fb_packed_gather_f32`]'s for
/// `f32` elements ([`Gathered`]). `(m, n)` and `(n, m)` are the same bits;
/// with `b = 1` it unpacks one packed vector.
///
/// **An element no column stands at is left as it was:** the slab is not
/// zeroed first (a zero of the squares was 2.7% of a J/K call). A
/// map of every shell pair `i <= j`, as `pair_columns` writes, stands on
/// every element, so its gather writes the whole slab: an off-diagonal
/// pair's block and its mirror from its columns, a diagonal pair's block
/// from its lower-triangle columns and their mirrors. A caller whose map
/// leaves an element out zeroes the slab itself.
///
/// `weights` is on the device: 1 on a diagonal shell pair's column, whose
/// upper-triangle twin is then not read, and 2 on any other.
///
/// # Errors
/// The launch's failure, as [`fb_core_gpu::device::launch_status`] maps it.
#[requires(le!(1, b) && fits_i32!(b), "fb_packed_gather: b is a positive i32")]
#[requires(
    eq!(tables.n_columns(), weights.len()),
    "fb_packed_gather: weights is a column each"
)]
#[requires(
    eq!(Some(packed.len()), b.checked_mul(tables.n_columns())),
    "fb_packed_gather: packed is b × n_columns elements"
)]
#[requires(
    eq!(
        Some(slab.len()),
        tables.n_ao().checked_mul(tables.n_ao()).and_then(|s| s.checked_mul(b))
    ),
    "fb_packed_gather: slab is b × n_ao² elements"
)]
#[track_caller]
pub fn packed_gather<D: DeviceSlice<i32>, T: Gathered>(
    tables: &GatherTables<'_, D>,
    b: usize,
    weights: &impl DeviceSlice<f64>,
    packed: &impl DeviceSlice<T>,
    slab: &mut impl DeviceSliceMut<T>,
) -> Status {
    let (stream, n_ao, n_columns) = (tables.stream, tables.n_ao, tables.n_columns);
    let rows = tables.dev.as_ptr().on(stream);
    let _current = ScopedDevice::new(stream.physical());
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "packed_gather's contracts: each count is an i32"
    )]
    // SAFETY: rows and cols are the n_columns integers each that
    // gather_tables checked inside [0, n_ao) (check_indices) and uploaded
    // on this stream into the device bytes the GatherTables alone holds,
    // so the launch, enqueued after the upload on the same stream, reads
    // them; every store at (m, n) and (n, m) of a matrix is then inside
    // its n_ao² elements and every matrix inside slab's b of them, as every
    // read of packed is inside its b × n_columns and of weights inside its
    // n_columns (the contracts, each count a positive i32, so the casts
    // are exact); slab has no other user until the enqueued work finishes
    // (DeviceSliceMut's promise), so apart from packed and weights; the
    // call only enqueues; the wrapper is the one T::LAUNCH names for T.
    let launch = || unsafe {
        T::LAUNCH(
            stream.raw(),
            n_ao as i32,
            n_columns as i32,
            b as i32,
            rows,
            rows.wrapping_add(n_columns),
            weights.as_ptr().on(stream),
            packed.as_ptr().on(stream),
            write_address(slab, stream),
        )
    };
    launch_status(T::NAME, launch)
}

/// Every `m` and `n` inside `[0, nao)`: what the kernel's stores rest on.
/// `what` names the caller in the message.
///
/// # Panics
/// At the first column outside, naming it and its `(m, n)`.
#[track_caller]
fn check_indices(what: &str, nao: usize, rows: &[i32], cols: &[i32]) {
    let inside = |i: i32| usize::try_from(i).is_ok_and(|i| i < nao);
    for (c, (&m, &n)) in rows.iter().zip(cols).enumerate() {
        assert!(
            inside(m) && inside(n),
            "{what}: column {c} stands at ({m}, {n}), outside a {nao} × {nao} matrix"
        );
    }
}
