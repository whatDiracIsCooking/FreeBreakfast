//! `core::device`: the runtime half of the step layer, written over the
//! C ABI (`wwr-sys`) and nothing else of the workspace's wrapper layer
//! (`docs/gpu_layer.md`, "The runtime").
//!
//! - [`ScopedDevice`]: a device made current on this thread, the one
//!   before restored on drop; [`device_count`], [`memory`] and [`name`],
//!   the devices the runtime sees and a device's free and total memory and
//!   name;
//!   [`single_thread_host_blas`], a linked host OpenBLAS kept to one thread.
//! - [`Stream`]: a stream on one device, whose methods enqueue the copies
//!   (host to device, device to host, device to device) and the fills, and
//!   whose [`Stream::sync`] counts and times itself ([`sync_meter`]). A
//!   copy to or from the host returns a [`Pending`], which holds the host
//!   end and an event recorded after the copy until its wait; copies read
//!   together are one wait ([`Pending::join`], [`Pending::join_all`]); an
//!   upload's `Pending` sends the same host end to further streams with
//!   [`Pending::and_upload`], one `Pending` for every GPU, and
//!   [`upload_each`] is that chain over a list of streams and device ends.
//! - [`ForkStream`]: a stream with a fork and a join event, forked from a
//!   parent stream and joined back into one: the one way a stream is
//!   ordered against another.
//! - [`Ring`]: a ring of one, a pinned buffer's host end home or held by
//!   the copy that last used it, on a [`ForkStream`] of its own, and its
//!   one wait ([`Ring::home`]) before the host reads or rewrites it.
//! - [`Event`]: a point on a stream that the host waits for.
//! - [`DeviceSlice`] and [`DeviceSliceMut`]: device memory with its length,
//!   which every call here takes in place of a pointer, and [`Part`] and
//!   [`PartMut`], runs of one ([`part`], [`part_mut`]).
//!   [`HostSlice`] and [`HostSliceMut`] are the host end of a copy, handed
//!   to it by value.
//! - [`GpuResources`]: one GPU's stream with a BLAS and a dense-solver
//!   handle made on it and the handle workspace, made inside a `Mutex` and
//!   reached only through its guard; its checked BLAS and solver calls, on
//!   the guard's one stream, which the recipes, `fb-recipes`' functions,
//!   take the guard for; the BLAS's mode constants ([`OP_N`], [`LOWER`],
//!   …) and [`blas_extent`], a `usize` extent as its `i32` or an error.
//! - [`reduce`]: the sum of every GPU's buffer onto one GPU, through the
//!   collectives library, each rank's half on its GPU's stream, on a run
//!   over several devices ([`GpuResources::in_clique`]).
//! - [`Range`]: a profiler range on this thread, behind the crate's `tx`
//!   feature, the device view of a [`scope!`](crate::scope).
//! - `hold_the_card`, in a test build alone: the card held by one case of
//!   a test binary at a time. The gates' fast switch is `fb_core::testing`'s
//!   `fast_tests`.
//! - `fault`, in a test build alone (`cfg(test)`, or the crate's
//!   `test-support` feature): a named runtime, BLAS, solver or collective
//!   call, or kernel launch, made to return a chosen status without being
//!   made.
//!
//! **Each call makes its stream's device current.** A stream and an event
//! remember their device, and every method holds a [`ScopedDevice`] on it
//! for the call, so a caller on any thread, with any device current, enqueues
//! on the right one.
//!
//! **A create aborts; everything else is a value.** Making a stream, an
//! event, a GPU's handles or a device current aborts at the caller's line when the runtime
//! refuses, the C++ tree's rule for a create (`docs/diagnostics.md`,
//! "Allocation is a planning-time error"); an enqueue, a sync and a query
//! return the runtime's failure as a [`Status`] or a
//! [`Result`]. A failed destroy is logged at
//! error (`docs/diagnostics.md`, "`Drop` cannot fail").

mod ccl;
#[cfg(any(test, feature = "test-support"))]
pub mod fault;
mod fork;
mod gpu;
#[cfg(test)]
mod gpu_tests;
mod range;
mod ring;
mod slice;
mod stream;
#[cfg(test)]
mod tests;

use std::ffi::{CStr, c_int, c_void};
use std::marker::PhantomData;
use std::panic::Location;

pub(crate) use ccl::join_clique;
pub use ccl::reduce;
use fb_core::error_handling::{Error, Result, Status, check_or_abort};
use fb_core::log::{self, LogLevel};
use fb_kernel_abi::LaunchStatus;
pub use fork::{ForkStream, upload_each};
pub use gpu::{
    Blas, GpuResources, HANDLE_WORKSPACE_BYTES, LEFT, LOWER, NON_UNIT, OP_N, OP_T, RIGHT, UPPER,
    blas_extent, extent, syevd_lwork,
};
pub use range::Range;
pub use ring::Ring;
pub(crate) use slice::device_of;
pub use slice::{
    DevicePtr, DeviceSlice, DeviceSliceMut, HostSlice, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut, write_address,
};
#[cfg(feature = "test-support")]
pub use stream::{Capture, Launched};
pub use stream::{Event, Pending, Stream, sync_meter};
use wwr_sys::wwr_status;
/// The BLAS mode enums [`GpuResources`]' calls and the recipes take
/// (`gemm`'s operations, `dgmm`'s and `trsm`'s side, `trsm`'s fill and
/// diagonal), and the half the recipes' `cast` converts to and from,
/// re-exported so a caller names no `wwr-sys` of its own.
pub use wwr_sys::{
    wwr_blas_diag_type, wwr_blas_fill_mode, wwr_blas_operation, wwr_blas_side_mode, wwr_half,
};

/// Without a test build, no fault seam: every call is made.
#[cfg(not(any(test, feature = "test-support")))]
mod fault {
    /// `make`'s status.
    #[inline(always)]
    pub(crate) fn status<S>(_call: &str, make: impl FnOnce() -> S) -> S {
        make()
    }
}

/// The status of the runtime call `call`, made by `make`, as a
/// [`Status`] located at the caller: a `GpuRuntime` error naming the call
/// and the status. Out of memory is no exception: an `Allocation` error is
/// a value only at admission (`docs/diagnostics.md`, "Allocation is a
/// planning-time error"). In a test build a fault injected for `call`
/// stands in for it (`fault`).
#[track_caller]
pub(crate) fn runtime_status(call: &str, make: impl FnOnce() -> wwr_status) -> Status {
    match fault::status(call, make) {
        wwr_status::WWR_STATUS_SUCCESS => Ok(()),
        code => Err(Error::gpu(format!("{call}: {code:?}"))),
    }
}

/// The launch `launch` makes, its status as a [`Status`] naming `what`,
/// the wrapper and whatever the caller adds after it (`fb_ordered_pair_bound
/// (1, 2)`).
///
/// The one bridge from [`fb_kernel_abi::launch_status`]'s
/// positive range to the runtime's statuses, which every safe launch calls
/// (`docs/gpu_layer.md`, "Statuses"). A launch error is named as every
/// other runtime call's is, at the caller, and out of memory names the
/// kernel stack beside it. In a test build a fault injected for the
/// wrapper's name, `what` before its first `" ("`, stands in for the
/// launch's status, `launch` never called (`fault`).
///
/// # Errors
/// Every status but success, as [`fb_kernel_abi::launch_status`] maps it.
#[track_caller]
pub fn launch_status(what: &str, launch: impl FnOnce() -> LaunchStatus) -> Status {
    use wwr_status::{
        WWR_STATUS_INVALID_DEVICE, WWR_STATUS_INVALID_VALUE, WWR_STATUS_MEMORY_ALLOCATION,
        WWR_STATUS_NO_DEVICE, WWR_STATUS_NOT_READY, WWR_STATUS_NOT_SUPPORTED, WWR_STATUS_UNKNOWN,
    };
    const ERRORS: [wwr_status; 7] = [
        WWR_STATUS_INVALID_VALUE,
        WWR_STATUS_INVALID_DEVICE,
        WWR_STATUS_NO_DEVICE,
        WWR_STATUS_NOT_READY,
        WWR_STATUS_MEMORY_ALLOCATION,
        WWR_STATUS_NOT_SUPPORTED,
        WWR_STATUS_UNKNOWN,
    ];
    let out_of_memory = WWR_STATUS_MEMORY_ALLOCATION as i32;
    let wrapper = what.split_once(" (").map_or(what, |(name, _)| name);
    let status = fault::status(wrapper, launch);
    fb_kernel_abi::launch_status(what, status, out_of_memory, |code, at| {
        let known = ERRORS.into_iter().find(|s| *s as i32 == code)?;
        Some(Err(Error {
            origin: at,
            ..Error::gpu(format!("{known:?}"))
        }))
    })
}

/// Log a failed step of a destroy at error, at `location`, and carry on:
/// what a `Drop` does with one, the module's one error line.
fn log_destroy<T>(what: &str, result: &Result<T>, location: &Location<'_>) {
    if let Err(e) = result {
        log::log_at(LogLevel::Error, location, format_args!("{what}: {e}"));
    }
}

/// The devices the runtime sees.
///
/// # Errors
/// The runtime's failure, `WWR_STATUS_NO_DEVICE` on a host with none.
#[track_caller]
pub fn device_count() -> Result<i32> {
    let mut n = 0;
    // SAFETY: a plain runtime call writing one local.
    runtime_status("wwr_get_device_count", || unsafe {
        wwr_sys::wwr_get_device_count(&mut n)
    })?;
    Ok(n)
}

/// Device `physical`'s free and total memory, in bytes, read with it
/// current: what the budget's default device cap is taken from, before
/// anything runs.
///
/// # Errors
/// The runtime's failure.
#[track_caller]
pub fn memory(physical: i32) -> Result<(u64, u64)> {
    let _current = ScopedDevice::new(physical);
    let (mut free, mut total) = (0usize, 0usize);
    #[expect(
        clippy::disallowed_methods,
        reason = "free memory read for the budget's cap, before anything runs: admission, not a width at run time"
    )]
    // SAFETY: a plain runtime call writing two locals.
    runtime_status("wwr_mem_get_info", || unsafe {
        wwr_sys::wwr_mem_get_info(&mut free, &mut total)
    })?;
    Ok((free as u64, total as u64))
}

/// Device `physical`'s name, as its runtime reports it ("NVIDIA GeForce
/// RTX 3080", "AMD Radeon RX 9060 XT").
///
/// It names the card a run used, whatever vendor tool the host has, which
/// a generated reference records (`docs/testing.md`, "Finite-difference
/// references are generated, not recomputed").
///
/// # Errors
/// The runtime's failure, `WWR_STATUS_NO_DEVICE` on a host with none.
#[track_caller]
pub fn name(physical: i32) -> Result<String> {
    // Both vendors' property structs open with `char name[256]`:
    // `cudaDeviceProp` is 1008 bytes and `hipDeviceProp_tR0600` 1472, so
    // 4 KiB aligned to 8 holds either.
    let mut prop = [0u64; 512];
    // SAFETY: the runtime writes one property struct, smaller than the
    // 4 KiB local it is handed.
    runtime_status("wwr_get_device_properties", || unsafe {
        wwr_sys::wwr_get_device_properties(prop.as_mut_ptr().cast(), physical)
    })?;
    let bytes: Vec<u8> = prop[..32].iter().flat_map(|w| w.to_ne_bytes()).collect();
    let name = CStr::from_bytes_until_nul(&bytes)
        .map_or_else(|_| String::from_utf8_lossy(&bytes), |c| c.to_string_lossy());
    Ok(name.trim().to_owned())
}

/// Set a host OpenBLAS the process links to one thread, and join the pool
/// it started at load; nothing when none is linked.
///
/// Called once per
/// process, by the run's setup, before it starts a thread of its own
/// (`docs/programming_model.md`, "CPU workers").
///
/// A HIP build links ROCm's `librocm-openblas` through hipSOLVER, whose
/// load-time constructor starts one thread per core before `main` unless
/// `OPENBLAS_NUM_THREADS` says otherwise; no call of this tree runs on it.
/// `openblas_set_num_threads(1)` keeps any later call on its caller's
/// thread, but leaves the pool's threads parked, so the pool is shut down
/// too, with `blas_thread_shutdown_`, the call OpenBLAS's own fork
/// handler makes. Both are looked up by name in the loaded objects, so a
/// build that links no OpenBLAS (CUDA's) has nothing to find.
pub fn single_thread_host_blas() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if let Some(set) = loaded_symbol(c"openblas_set_num_threads") {
            // SAFETY: OpenBLAS's `void openblas_set_num_threads(int)`, a
            // pointer the loader resolved to that exported function.
            let set = unsafe { std::mem::transmute::<*mut c_void, extern "C" fn(c_int)>(set) };
            set(1);
        }
        if let Some(shutdown) = loaded_symbol(c"blas_thread_shutdown_") {
            // SAFETY: OpenBLAS's `int blas_thread_shutdown_(void)`, as above.
            let shutdown =
                unsafe { std::mem::transmute::<*mut c_void, extern "C" fn() -> c_int>(shutdown) };
            // Nothing runs on the pool: no call of this tree is OpenBLAS's,
            // and the run has started no thread yet. It always returns 0.
            shutdown();
        }
    });
}

/// The card, held by one case of a test binary at a time.
///
/// A device case
/// takes it first and keeps the guard to its end, so its plan has dropped
/// and given its memory back before a sibling's starts. Tier 4 runs a
/// binary on one test thread (`docs/testing.md`, "Running on a card: the
/// process model"), where this never waits; on libtest's default parallel
/// threads it is what keeps a case that reads this process's VRAM twice
/// (`fb-steps`' `eri_device.rs` dry budget, on an AMD card) from seeing a
/// sibling's handles and buffers in between: 32 MiB of them on a GH200.
/// No other process takes it, so no case reads the card's free
/// memory twice. A case that panicked holding it leaves nothing on the
/// card to guard, so the next one takes it anyway. A dependent's tests
/// alone (feature `test-support`).
///
/// The guard is the case's leak check too. It reads each device's budget
/// bytes, less those declared
/// [`planted`](crate::budget::planted), when taken and when dropped,
/// which a case that binds it first does last, after its run is torn
/// down. The two readings are equal, exactly, or the drop panics and
/// names the device and the bytes; libtest names the case. A buffer made
/// or dropped by a thread of another case in between moves the count
/// too: the reading is exact on tier 4's one test thread, and on
/// parallel threads in a binary whose device cases all take the hold.
///
/// # Panics
///
/// The guard's drop, on a thread that is not already panicking, when a
/// device's count is not the one it was taken at.
#[cfg(any(test, feature = "test-support"))]
#[must_use = "the card is held, and the case's leak check made, by the guard"]
pub fn hold_the_card() -> impl Sized {
    static CARD: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let card = CARD
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    CardHold {
        found: crate::budget::unplanted(),
        _card: card,
    }
}

/// [`hold_the_card`]'s guard: the card's lock and each device's count as
/// the case found it.
#[cfg(any(test, feature = "test-support"))]
struct CardHold {
    found: std::collections::BTreeMap<i32, i128>,
    _card: std::sync::MutexGuard<'static, ()>,
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CardHold {
    fn drop(&mut self) {
        // A failed case's own panic is its report: a second one here
        // would abort the binary and lose every other case's result.
        if std::thread::panicking() {
            return;
        }
        let left = crate::budget::unplanted();
        let at = |counts: &std::collections::BTreeMap<i32, i128>, device: &i32| {
            counts.get(device).copied().unwrap_or(0)
        };
        for device in self.found.keys().chain(left.keys()) {
            let (found, now) = (at(&self.found, device), at(&left, device));
            let (bytes, way) = if now > found {
                (now - found, "more")
            } else {
                (found - now, "fewer")
            };
            assert!(
                found == now,
                "leak: device {device} holds {bytes} budget bytes {way} than the case holding the card found"
            );
        }
    }
}

/// The address of `name` in the objects loaded into the process, by the
/// loader's default search order; `None` when none defines it.
fn loaded_symbol(name: &CStr) -> Option<*mut c_void> {
    // SAFETY: `RTLD_DEFAULT` and a NUL-terminated name; `dlsym` only reads.
    let ptr = unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) };
    (!ptr.is_null()).then_some(ptr)
}

/// A device made current on this thread, and the one before it restored
/// when it drops.
///
/// Launches and library calls run on the calling thread's
/// current device, and a step runs on whichever worker is free, so every
/// call of this module that enqueues holds one on its stream's device.
///
/// Not `Send`: restoring on another thread would set that thread's device
/// and leave this one's switched.
///
/// ```compile_fail,E0277
/// fn on_another_thread<T: Send>(_: T) {}
/// on_another_thread(fb_core_gpu::device::ScopedDevice::new(0));
/// ```
pub struct ScopedDevice {
    before: i32,
    not_send: PhantomData<*const ()>,
}

impl ScopedDevice {
    /// Make `physical` current, aborting at the caller's line if the
    /// runtime refuses: a device the run was not set up on.
    #[track_caller]
    pub fn new(physical: i32) -> Self {
        check_or_abort(Self::try_new(physical))
    }

    /// [`ScopedDevice::new`], the refusal as an `Err`; nothing was switched
    /// when it fails. A `Drop` uses it, which must not abort.
    #[track_caller]
    fn try_new(physical: i32) -> Result<Self> {
        let mut before = 0;
        // SAFETY: a plain runtime call writing one local.
        runtime_status("wwr_get_device", || unsafe {
            wwr_sys::wwr_get_device(&mut before)
        })?;
        // SAFETY: a plain runtime call; a bad index is a status.
        runtime_status("wwr_set_device", || unsafe {
            wwr_sys::wwr_set_device(physical)
        })?;
        Ok(Self {
            before,
            not_send: PhantomData,
        })
    }
}

impl Drop for ScopedDevice {
    /// Restore the device that was current, aborting if the runtime
    /// refuses: a thread left on the wrong device sends every later launch
    /// to the wrong card, which is worse than stopping.
    fn drop(&mut self) {
        // SAFETY: a plain runtime call, to a device that was current.
        check_or_abort(runtime_status("wwr_set_device", || unsafe {
            wwr_sys::wwr_set_device(self.before)
        }));
    }
}
