//! A profiler range over wwr's `tx` layer (NVTX under CUDA, rocTX under
//! HIP), pushed when made and popped when dropped, behind the crate's `tx`
//! feature (`docs/diagnostics.md`, "Scopes").

use std::ffi::CStr;
use std::marker::PhantomData;

/// A profiler range on this thread, open from [`Range::push`] to its drop:
/// with the crate's `tx` feature, a `wwr_tx_range_push` of its name and
/// the matching `wwr_tx_range_pop`, the device view of a scope under a
/// profiler; without it, zero-sized, and both calls compile away. A
/// [`scope!`](crate::scope) holds one; nothing else need.
///
/// Ranges are push/pop, so per thread: the guard is `!Send`, and a range
/// opened on one thread cannot be popped on another.
///
/// ```compile_fail,E0277
/// fn send<T: Send>(_: T) {}
/// send(fb_core_gpu::device::Range::push(c"j build"));
/// ```
#[must_use = "a range pops when it drops: bind it to a name"]
pub struct Range {
    /// `!Send` and `!Sync`: a push and its pop are one thread's.
    thread: PhantomData<*const ()>,
}

impl Range {
    /// Push a range named `name`, popped when the guard drops. Without the
    /// `tx` feature, nothing. The push's result is the nesting depth, which
    /// nothing reads: a run with no profiler attached returns a negative
    /// one, and that is not a failure.
    #[must_use = "a range pops when it drops: bind it to a name"]
    pub fn push(name: &'static CStr) -> Range {
        #[cfg(feature = "tx")]
        {
            // SAFETY: `name` is NUL-terminated and 'static, so it outlives
            // the call, which only reads it.
            let _depth = unsafe { wwr_sys::wwr_tx_range_push(name.as_ptr()) };
        }
        #[cfg(not(feature = "tx"))]
        let _ = name;
        Range {
            thread: PhantomData,
        }
    }
}

impl Drop for Range {
    fn drop(&mut self) {
        #[cfg(feature = "tx")]
        {
            // SAFETY: this thread pushed the range this pops (the guard is
            // !Send), and the guards drop innermost first, as they nest.
            let _depth = unsafe { wwr_sys::wwr_tx_range_pop() };
        }
    }
}
