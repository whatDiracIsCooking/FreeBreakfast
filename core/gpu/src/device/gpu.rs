//! One GPU's library resources, [`GpuResources`]: its stream, the BLAS and
//! dense-solver handles made on it, and the handle workspace, with the
//! checks its calls share. The checked BLAS calls are `blas`'s and the
//! solver calls `solver`'s; the recipes, the tree's `trsm` and Cholesky
//! among them, are `fb-recipes`' functions over the guard.

mod blas;
mod solver;

use std::ffi::c_void;
use std::panic::Location;
use std::sync::Mutex;

pub use blas::Blas;
use contracts::requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status, check_or_abort};
pub use solver::syevd_lwork;
use wwr_sys::{
    wwr_blas_diag_type, wwr_blas_fill_mode, wwr_blas_handle, wwr_blas_operation,
    wwr_blas_side_mode, wwr_blas_status, wwr_solver_handle, wwr_solver_status,
};

use crate::device::ccl::Rank;
use crate::device::slice::{DeviceSlice, DeviceSliceMut, device_of, write_address};
use crate::device::stream::Stream;
use crate::device::{ScopedDevice, fault, log_destroy};

/// The handle workspace's size: the device memory every BLAS call on a GPU
/// draws on, bound once (`GpuResources::bind_workspace`).
pub const HANDLE_WORKSPACE_BYTES: usize = 128 << 20;

/// An operand as it is.
pub const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
/// An operand transposed.
pub const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
/// The triangular or diagonal operand on the left.
pub const LEFT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
/// The triangular or diagonal operand on the right.
pub const RIGHT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_RIGHT;
/// The lower triangle read or written.
pub const LOWER: wwr_blas_fill_mode = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER;
/// The upper triangle read or written.
pub const UPPER: wwr_blas_fill_mode = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_UPPER;
/// A triangular operand's diagonal read from it, not taken as ones.
pub const NON_UNIT: wwr_blas_diag_type = wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT;

/// The extent `n` as the BLAS's `i32`, its error naming `what`
/// (`"n_act²"`) and `n`: a dimension, a leading dimension or a count of a
/// call this layer makes.
///
/// # Errors
/// `Unsupported` past `i32::MAX`: the BLAS dispatches in 32 bits, and no
/// 64-bit path is written.
#[track_caller]
pub fn blas_extent(what: &str, n: usize) -> Result<i32> {
    match i32::try_from(n) {
        Ok(n) => Ok(n),
        Err(_) => Err(Error::unsupported(format!(
            "{what} of {n} is past the BLAS's 32-bit dispatch"
        ))),
    }
}

/// The status of the BLAS call `what`, made by `make`, as a [`Status`]
/// naming it; in a test build a fault injected for `what` stands in for
/// it (`device::fault`).
#[track_caller]
fn blas_status(what: &str, make: impl FnOnce() -> wwr_blas_status) -> Status {
    match fault::status(what, make) {
        wwr_blas_status::WWR_BLAS_STATUS_SUCCESS => Ok(()),
        code => Err(Error::gpu(format!("{what}: {code:?}"))),
    }
}

/// The status of the dense-solver call `what`, made by `make`, as a
/// [`Status`] naming it, through the fault seam as [`blas_status`].
#[track_caller]
fn solver_status(what: &str, make: impl FnOnce() -> wwr_solver_status) -> Status {
    match fault::status(what, make) {
        wwr_solver_status::WWR_SOLVER_STATUS_SUCCESS => Ok(()),
        code => Err(Error::gpu(format!("{what}: {code:?}"))),
    }
}

/// The elements a column-major `rows × cols` matrix at leading dimension
/// `ld` spans, 0 for an empty one, widened so two `i32`s cannot overflow:
/// what a checked call holds its operand's slice to.
///
/// A negative `ld` under a matrix that is not empty spans `u64::MAX`, which
/// no slice holds.
#[must_use]
pub fn extent(rows: i32, cols: i32, ld: i32) -> u64 {
    if rows <= 0 || cols <= 0 {
        return 0;
    }
    let Ok(ld) = u64::try_from(ld) else {
        return u64::MAX;
    };
    ld * (u64::from(cols.unsigned_abs()) - 1) + u64::from(rows.unsigned_abs())
}

/// The order of a triangular solve's A: m on the left, n on the right.
fn order(side: wwr_blas_side_mode, m: i32, n: i32) -> i32 {
    match side {
        wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT => m,
        wwr_blas_side_mode::WWR_BLAS_SIDE_RIGHT => n,
    }
}

/// One GPU's library resources: its stream, a BLAS and a dense-solver
/// handle made on that stream, and the handle workspace.
///
/// Made inside a
/// [`Mutex`], and reached only through its guard, which a step holds for
/// its whole body and `write`; the step wrapper syncs the stream before
/// the guard drops, so no handle is ever handed on with work in flight
/// (`docs/gpu_layer.md`, "The runtime").
///
/// - **A handle keeps its stream.** `SetStream` is called once, in
///   [`GpuResources::new`], and the workspace is bound once
///   (`GpuResources::bind_workspace`), so no handle manages memory of its
///   own.
/// - **A call takes slices and checks them before it enqueues.** Each BLAS
///   and solver method holds its operands against the call's own extents
///   and the GPU's device,
///   and a solver call its work slice against the size query repeated at
///   the same arguments, panicking at the caller's line with nothing
///   enqueued.
/// - **The recipes take the guard.** `fb-recipes`' functions, `trsm` and
///   `cholesky` among them, take the guard first and put their kernels
///   and their BLAS calls on the one stream it has. A vendor `trsm`, `potrs` or
///   `getrs` is not bound: each takes workspace growing with its
///   right-hand sides, past the fixed one (`docs/gpu_layer.md`,
///   "Layering").
/// - **An enqueue takes `&self`.** The BLAS, solver and recipes calls
///   only enqueue, and the type is not `Sync`, so a shared borrow keeps a
///   handle to one thread as a mutable one would. A copy's
///   [`Pending`](crate::device::Pending) on the GPU's stream borrows it
///   shared, so it stays open across the calls that read the copy and is
///   read with their results in one wait (the example below). What changes
///   a handle's lasting state ([`GpuResources::emulate_fp64`], the
///   workspace's bind) takes `&mut`.
///
/// Every method makes the GPU's device current for the call, as a
/// [`Stream`]'s do.
///
/// ```no_run
/// use fb_core::error_handling::Result;
/// use fb_core_gpu::device::{
///     DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut,
///     wwr_blas_operation,
/// };
///
/// /// `c = a b` for an `n × n` b staged on the host, and c read back:
/// /// the upload ordered before the product by the stream, one wait.
/// fn product<H: HostSlice<f64> + HostSliceMut<f64>>(
///     gpu: &GpuResources,
///     n: i32,
///     a: &impl DeviceSlice<f64>,
///     (b, c): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
///     (staged, back): (H, H),
/// ) -> Result<(H, H)> {
///     let op = wwr_blas_operation::WWR_BLAS_OP_N;
///     let up = gpu.stream().upload(b, staged)?;
///     gpu.gemm(op, op, n, n, n, 1.0, a, n, &*b, n, 0.0, c, n)?;
///     gpu.stream().download(back, &*c)?.join(up)?.sync() // the one wait
/// }
/// ```
///
/// ```no_run
/// use fb_core_gpu::device::GpuResources;
///
/// let gpu0 = GpuResources::new(0, 0);
/// let mut held = gpu0.lock().unwrap();
/// let lwork = held.syevd_lwork(64).unwrap();
/// assert!(lwork >= 1);
/// ```
///
/// What the guard lends ends with it: nothing reached through it outlives
/// the lock.
///
/// ```compile_fail,E0597
/// use fb_core_gpu::device::{GpuResources, Stream};
///
/// let gpu0 = GpuResources::new(0, 0);
/// let stream: &Stream = {
///     let held = gpu0.lock().unwrap();
///     held.stream()
/// };
/// stream.sync().unwrap();
/// ```
pub struct GpuResources {
    gpu: usize,
    blas: wwr_blas_handle,
    solver: wwr_solver_handle,
    workspace: Option<Box<dyn DeviceSliceMut<u8> + Send>>,
    /// The mantissa bits K's products run emulated with, 0 native
    /// ([`GpuResources::emulate_fp64`]).
    fp64_emulation: u8,
    /// Its rank of the run's clique, on several devices.
    rank: Option<Rank>,
    stream: Stream,
}

// SAFETY: the handles are runtime objects not tied to the thread that made
// them; every call names its handle and makes the device current first, and
// the guard keeps them to one thread at a time: the type is not `Sync`, so
// no reference to it, `&` or `&mut`, is on two threads at once. The rank's communicator is such a handle too: the
// collectives library takes it on any thread, one call at a time, and
// `device::reduce` holds every GPU's guard for its calls. The workspace is `Send` by its bound. Not `Sync`:
// the raw handles keep it out.
unsafe impl Send for GpuResources {}

// The above, checked at every build: what a `Mutex` needs to be shared.
const _: () = {
    const fn shared_behind_a_mutex<T: Send + Sync>() {}
    shared_behind_a_mutex::<Mutex<GpuResources>>();
};

impl GpuResources {
    /// GPU `gpu` of the run, on device `physical`, inside its [`Mutex`]: a
    /// stream, and a BLAS and a dense-solver handle given that stream once,
    /// for their life. Aborts at the caller's line if the runtime or a
    /// library refuses, as every create does. It calls
    /// [`fb_hipblaslt_off`](crate::fb_hipblaslt_off) before the BLAS
    /// handle's create, so a binary that makes handles loads the library
    /// that turns rocBLAS's hipBLASLt routing off on HIP.
    #[track_caller]
    pub fn new(gpu: usize, physical: i32) -> Mutex<Self> {
        let stream = Stream::new(physical);
        let _current = ScopedDevice::new(physical);
        // On HIP, rocBLAS's hipBLASLt routing is off before the first
        // handle, since rocBLAS reads it at the create:
        // `libfb_core_kernels.so` sets `ROCBLAS_USE_HIPBLASLT=0` at load,
        // before `main`, unless the process already names a value. This
        // call is what makes every binary that creates handles need, and so
        // load, that library; its answer is the tests'.
        // SAFETY: a host function of no arguments that reads one static.
        let _ = unsafe { crate::fb_hipblaslt_off() };
        let mut blas: wwr_blas_handle = std::ptr::null_mut();
        // SAFETY: writes one handle through a valid local, with the device
        // current.
        check_or_abort(blas_status("blas create", || unsafe {
            wwr_sys::wwr_blas_create(&mut blas)
        }));
        // SAFETY: a live handle and a live stream of its device.
        check_or_abort(blas_status("blas set_stream", || unsafe {
            wwr_sys::wwr_blas_set_stream(blas, stream.raw())
        }));
        let mut solver: wwr_solver_handle = std::ptr::null_mut();
        // SAFETY: as the BLAS create.
        check_or_abort(solver_status("solver create", || unsafe {
            wwr_sys::wwr_solver_dn_create(&mut solver)
        }));
        // SAFETY: as the BLAS set_stream.
        check_or_abort(solver_status("solver set_stream", || unsafe {
            wwr_sys::wwr_solver_dn_set_stream(solver, stream.raw())
        }));
        Mutex::new(Self {
            gpu,
            blas,
            solver,
            workspace: None,
            fp64_emulation: 0,
            rank: None,
            stream,
        })
    }

    /// Whether the GPU has a rank of the run's clique, so that
    /// [`reduce`](crate::device::reduce) runs across the run's GPUs: on a
    /// run over two or more distinct devices. One GPU has no peer, and
    /// logical GPUs sharing a device, a test facility, form no clique.
    #[must_use]
    pub fn in_clique(&self) -> bool {
        self.rank.is_some()
    }

    /// Its rank of the run's clique.
    pub(crate) fn rank(&self) -> Option<&Rank> {
        self.rank.as_ref()
    }

    /// Take `rank`, for the GPU's life: `join_clique`'s.
    pub(crate) fn set_rank(&mut self, rank: Rank) {
        self.rank = Some(rank);
    }

    /// The GPU's index in the run.
    pub fn gpu(&self) -> usize {
        self.gpu
    }

    /// The device it is on.
    pub fn physical(&self) -> i32 {
        self.stream.physical()
    }

    /// The GPU's stream: the library calls go there, and the holder's
    /// kernels and copies when it wants one order with no event.
    pub fn stream(&self) -> &Stream {
        &self.stream
    }

    /// Run [`Self::syrk`]'s `f64` products, K's in a J/K call, emulated
    /// on the integer tensor cores with at most `bits` mantissa bits (53
    /// is fp64's own), or native again at 0. Each such syrk runs as a
    /// gemm, since the library emulates no syrk, with emulation switched
    /// on around that one call alone: the handle's math mode otherwise
    /// stays native, because the library's emulated mode also reaches its
    /// memory-bound `Dgemv`, which then runs ~100× slower. Every
    /// other routine, and every `f32` one, stays native. Returns whether
    /// the products are emulated: never at 0, nor on a backend with no
    /// emulation (HIP).
    ///
    /// # Errors
    /// The library's refusal, but for the backend's having no emulation.
    pub fn emulate_fp64(&mut self, bits: u8) -> Result<bool> {
        let supported = bits > 0 && self.set_fp64_emulation(bits)?;
        self.set_fp64_emulation(0)?;
        self.fp64_emulation = if supported { bits } else { 0 };
        Ok(supported)
    }

    /// The bits [`Self::emulate_fp64`] took, 0 when off.
    pub(super) fn fp64_emulation(&self) -> u8 {
        self.fp64_emulation
    }

    /// Set the handle's fp64 emulation to `bits`, 0 native; whether the
    /// backend has it.
    pub(super) fn set_fp64_emulation(&self, bits: u8) -> Result<bool> {
        let _current = self.current();
        // SAFETY: a live handle, no other call on it meanwhile (the type is
        // not `Sync`), and no mantissa-bit pointer for the library to keep.
        let code = fault::status("blas set_fp64_emulation", || unsafe {
            wwr_sys::wwr_blas_set_fp64_emulation(self.blas, i32::from(bits), std::ptr::null_mut())
        });
        match code {
            wwr_blas_status::WWR_BLAS_STATUS_NOT_SUPPORTED if bits > 0 => Ok(false),
            code => blas_status("blas set_fp64_emulation", || code).map(|()| true),
        }
    }

    /// Panic unless a column-major `rows × cols` operand at leading
    /// dimension `ld` fits its slice `of`, with `ld` at least
    /// `max(1, rows)`, and `of` is on this GPU's device.
    #[track_caller]
    fn check_matrix<T>(
        &self,
        routine: &str,
        name: &str,
        of: &impl DeviceSlice<T>,
        rows: i32,
        cols: i32,
        ld: i32,
    ) {
        self.check_device(routine, name, of);
        assert!(
            rows >= 0 && cols >= 0 && ld >= rows.max(1),
            "{routine}: {name} is {rows} × {cols} at leading dimension {ld}, which is no matrix"
        );
        let (need, len) = (extent(rows, cols, ld), of.len());
        assert!(
            need <= len as u64,
            "{routine}: {name} is {rows} × {cols} at leading dimension {ld}, {need} elements, \
             but its slice holds {len}"
        );
    }

    /// Panic unless the operand `of`, if not empty, is on this GPU's
    /// device.
    #[track_caller]
    fn check_device<T>(&self, routine: &str, name: &str, of: &impl DeviceSlice<T>) {
        let on = self.physical();
        let at = device_of(of, on);
        assert!(
            at == Some(on),
            "{routine}: {name} is on device {at:?}, not the stream's, {on}"
        );
    }

    fn current(&self) -> ScopedDevice {
        ScopedDevice::new(self.stream.physical())
    }

    /// Hand the BLAS handle its workspace, for the handle's life: the
    /// budget's [`HANDLE_WORKSPACE_BYTES`] on this GPU, kept here until the
    /// handle is destroyed, since the library keeps the pointer for every
    /// later call. Unbound, the library takes memory of its own, outside
    /// the budget.
    ///
    /// # Errors
    /// The library's refusal; the workspace is then dropped unbound.
    #[requires(self.workspace.is_none(), "the workspace is bound once")]
    #[requires(
        eq!(workspace.len(), HANDLE_WORKSPACE_BYTES),
        "the workspace is HANDLE_WORKSPACE_BYTES"
    )]
    #[requires(
        eq!(device_of(&workspace, self.physical()), Some(self.physical())),
        "the workspace is on this GPU's device"
    )]
    #[track_caller]
    pub(crate) fn bind_workspace(
        &mut self,
        mut workspace: impl DeviceSliceMut<u8> + Send + 'static,
    ) -> Status {
        let _current = self.current();
        let ptr = write_address(&mut workspace, self.stream()).cast::<c_void>();
        // SAFETY: `workspace` is its length of this GPU's device memory with
        // no other user for as long as it is borrowed, and it is kept below
        // until the drop, which syncs the stream and destroys the handle
        // before releasing it; nothing is in flight on the handle, which
        // `&mut self` holds.
        blas_status("blas set_workspace", || unsafe {
            wwr_sys::wwr_blas_set_workspace(self.blas, ptr, workspace.len())
        })?;
        self.workspace = Some(Box::new(workspace));
        Ok(())
    }
}

impl Drop for GpuResources {
    /// Drain the stream, destroy the handles and the clique's rank, then
    /// release the workspace and the stream; each failure logged, none
    /// stopping the rest.
    fn drop(&mut self) {
        let location = Location::caller();
        #[expect(
            clippy::disallowed_methods,
            reason = "a destroy drains its stream before its handles go: a drop, not a task"
        )]
        let drained = self.stream.sync();
        log_destroy("gpu resources drain", &drained, location);
        let current = ScopedDevice::try_new(self.stream.physical());
        log_destroy("gpu resources destroy", &current, location);
        // SAFETY: created in `new` and destroyed once, here, with nothing in
        // flight.
        let solver = solver_status("solver destroy", || unsafe {
            wwr_sys::wwr_solver_dn_destroy(self.solver)
        });
        log_destroy("solver destroy", &solver, location);
        // SAFETY: as above.
        let blas = blas_status("blas destroy", || unsafe {
            wwr_sys::wwr_blas_destroy(self.blas)
        });
        log_destroy("blas destroy", &blas, location);
        if let Some(rank) = self.rank.take() {
            rank.destroy(location);
        }
    }
}
