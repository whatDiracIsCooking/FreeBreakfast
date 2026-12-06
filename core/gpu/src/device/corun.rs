//! SPIKE (subflow-spike, not for merge): the executor's runtime of the step
//! task running on this thread, for `flow::fan_out` to open a
//! `Runtime::scope` on without its signature naming one.
//!
//! Here rather than in `flow` because `flow` forbids `unsafe` and the slot
//! is a lifetime-erased pointer: a mergeable version owes it a home the
//! docs list (`docs/programming_model.md`, "Capabilities are enforced by
//! lints"), or a rustflow call that hands a worker its current runtime.

use std::cell::Cell;
use std::ptr::NonNull;

use rustflow::Runtime;

thread_local! {
    /// The runtime of the step task this thread is running, while its body
    /// runs and it is not already fanned out.
    static RUNTIME: Cell<Option<NonNull<Runtime<'static>>>> = const { Cell::new(None) };
}

/// Puts the thread's previous slot back when dropped, a panic included.
struct Restore(Option<NonNull<Runtime<'static>>>);

impl Drop for Restore {
    fn drop(&mut self) {
        RUNTIME.set(self.0);
    }
}

/// Run `f` with `rt` as this thread's current runtime, then put the
/// previous one back.
pub(crate) fn with_runtime<T>(rt: &mut Runtime<'_>, f: impl FnOnce() -> T) -> T {
    let erased = NonNull::from(rt).cast::<Runtime<'static>>();
    let _restore = Restore(RUNTIME.replace(Some(erased)));
    f()
}

/// Run `f` with no current runtime on this thread: a fan-out's child, which
/// must never reach its parent's runtime, borrowed by the parent's scope.
pub(crate) fn without_runtime<T>(f: impl FnOnce() -> T) -> T {
    let _restore = Restore(RUNTIME.replace(None));
    f()
}

/// Call `f` with this thread's current runtime, taken out of the slot for
/// the call, so that nothing else on this thread reaches it meanwhile; or
/// `None` on a thread with none (outside an execute, or inside a fan-out).
pub(crate) fn on_current<T>(f: impl FnOnce(&mut Runtime<'_>) -> T) -> Option<T> {
    let taken = RUNTIME.take()?;
    let restore = Restore(Some(taken));
    let mut ptr = taken;
    // SAFETY: the pointer was made by `with_runtime` on this thread from a
    // `&mut Runtime` whose frame is still on this thread's stack below this
    // call (the slot is restored as that frame unwinds), and it was taken
    // out of the slot above, so this is the one live reborrow of it until
    // `restore` puts it back.
    let rt = unsafe { ptr.as_mut() };
    let out = f(rt);
    drop(restore);
    Some(out)
}

/// Whether this thread has a current runtime.
pub(crate) fn has_current() -> bool {
    RUNTIME.get().is_some()
}
