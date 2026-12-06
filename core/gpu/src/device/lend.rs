//! SPIKE: a borrowed body lent to `'static` tasks for one call
//! ([`Lent`]), so a graph built once can run a call's borrowed work:
//! the ERI manager's J/K graph ([`crate::flow::GpuGraph`]). Here, in
//! `device`, because erasing the borrow's lifetime is `unsafe` and `flow`
//! forbids it.

use std::sync::{PoisonError, RwLock};

/// The lent body's pointer, its lifetime erased.
struct Erased<A: 'static>(*const (dyn Fn(A) + Sync + 'static));

// SAFETY: the pointee is `Sync`, so a shared reference to it may cross
// threads; the pointer is only dereferenced under `Lent`'s read lock.
unsafe impl<A> Send for Erased<A> {}
// SAFETY: as for `Send`: the pointee is `Sync`.
unsafe impl<A> Sync for Erased<A> {}

/// A cell a borrowed `Fn(A)` is lent through to tasks that must be
/// `'static`: [`Lent::lend`] puts it in for the span of a call and takes
/// it out before it returns, and [`Lent::call`] calls it from any thread
/// meanwhile.
///
/// ```
/// use fb_core_gpu::device::Lent;
///
/// let lent = std::sync::Arc::new(Lent::new());
/// let seen = std::sync::Mutex::new(Vec::new());
/// let record = |i: usize| seen.lock().unwrap().push(i);
/// let task = std::sync::Arc::clone(&lent);
/// assert!(lent.lend(&record, || task.call(7)));
/// assert!(!lent.call(8), "nothing is lent outside the call");
/// assert_eq!(*seen.lock().unwrap(), [7]);
/// ```
pub struct Lent<A: 'static> {
    body: RwLock<Option<Erased<A>>>,
}

impl<A: 'static> Default for Lent<A> {
    fn default() -> Self {
        Self::new()
    }
}

/// Takes the body back out when [`Lent::lend`] ends, an unwind included:
/// the write lock waits for every [`Lent::call`] in flight.
struct Return<'a, A: 'static>(&'a Lent<A>);

impl<A: 'static> Drop for Return<'_, A> {
    fn drop(&mut self) {
        *self.0.body.write().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

impl<A: 'static> Lent<A> {
    /// An empty cell.
    #[must_use]
    pub fn new() -> Self {
        Self {
            body: RwLock::new(None),
        }
    }

    /// Lend `body` for the span of `run`, and take it back before
    /// returning, once every [`Lent::call`] of it has returned.
    ///
    /// # Panics
    /// If a body is already lent: lends do not nest.
    pub fn lend<R>(&self, body: &(dyn Fn(A) + Sync + '_), run: impl FnOnce() -> R) -> R {
        let short: *const (dyn Fn(A) + Sync + '_) = body;
        // SAFETY: a change of the trait object's lifetime bound alone, the
        // same fat pointer. The erased pointer is dereferenced only by
        // `call`, under the read lock, and `Return` takes it out under the
        // write lock before this frame, which holds the borrow, returns.
        let erased: *const (dyn Fn(A) + Sync + 'static) = unsafe { std::mem::transmute(short) };
        {
            let mut slot = self.body.write().unwrap_or_else(PoisonError::into_inner);
            assert!(slot.is_none(), "a body is already lent");
            *slot = Some(Erased(erased));
        }
        let _back = Return(self);
        run()
    }

    /// Call the lent body with `arg`, holding it lent until it returns;
    /// `false`, calling nothing, when none is lent.
    pub fn call(&self, arg: A) -> bool {
        let slot = self.body.read().unwrap_or_else(PoisonError::into_inner);
        let Some(erased) = slot.as_ref() else {
            return false;
        };
        // SAFETY: `lend`'s frame keeps the borrow alive until `Return` takes
        // the write lock, which waits for this read guard.
        let body = unsafe { &*erased.0 };
        body(arg);
        true
    }
}
