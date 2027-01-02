//! The allocation record (`docs/memory.md`, "The budget"): a global
//! allocator over the system's that records, and never refuses, what
//! the plain heap is asked for. A test binary installs it; the step
//! wrapper watches each body and `write` and fails a step that made one
//! allocation past [`RECORD_THRESHOLD`], and an execute's peak heap growth
//! is the budget table's unbudgeted line. The `fbf` binary
//! installs it to measure alone ([`AllocationRecord::report_only`]).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

/// The size, 1 MiB, past which one allocation inside a watched body or
/// `write` is large host data.
///
/// Large host data belongs in a `HeapBuf` on the bus: small host scratch,
/// a `Vec` that lives within a body, stays under the threshold.
pub const RECORD_THRESHOLD: usize = 1 << 20;

/// Whether any allocation came through the record: a binary that does
/// not install it measures nothing.
static INSTALLED: AtomicBool = AtomicBool::new(false);
/// Whether the step wrapper fails a step past [`RECORD_THRESHOLD`]: so
/// until [`AllocationRecord::report_only`].
static FAILS: AtomicBool = AtomicBool::new(true);
/// The bytes the record has handed out and not had back.
static LIVE: Line = Line(AtomicUsize::new(0));
/// The least `LIVE` has been just before an allocation, since the last
/// [`growth`] began.
static LOW: Line = Line(AtomicUsize::new(0));
/// The largest rise of `LIVE` above `LOW` since the last [`growth`]
/// began: an allocation's rise is measured from the least `LIVE` was
/// before it, its own value just before it included, so it is always
/// at least that allocation's size.
static RISE: Line = Line(AtomicUsize::new(0));

/// A counter on a cache line of its own (128 bytes, two of x86's lines,
/// which its prefetcher pairs): `LIVE` is written by every allocation on
/// every thread, and `LOW` and `RISE`, read by every one and seldom
/// written, would otherwise share its line and miss on each of its
/// writes.
#[repr(align(128))]
struct Line(AtomicUsize);

thread_local! {
    /// Whether this thread is inside a [`AllocationRecord::watch`].
    static WATCHED: Cell<bool> = const { Cell::new(false) };
    /// The largest single allocation this thread made while watched.
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

/// The allocation record: the system allocator, with each allocation's
/// size noted.
///
/// It records and never panics, since unwinding out of a
/// global allocator is undefined behaviour, and it sees Rust's heap
/// alone, not a C library's `malloc`. Installed by a binary:
///
/// ```
/// #[global_allocator]
/// static RECORD: fb_core_gpu::budget::AllocationRecord = fb_core_gpu::budget::AllocationRecord;
///
/// let ((), largest) = fb_core_gpu::budget::AllocationRecord::watch(|| {
///     drop(std::hint::black_box(vec![0u8; 2 << 20]));
/// });
/// assert_eq!(largest, Some(2 << 20));
/// let ((), largest) = fb_core_gpu::budget::AllocationRecord::watch(|| {
///     drop(std::hint::black_box(vec![0u8; 1024]));
/// });
/// assert_eq!(largest, None);
/// ```
pub struct AllocationRecord;

impl AllocationRecord {
    /// Run `f` with this thread watched: `f`'s value, and the largest
    /// single allocation past [`RECORD_THRESHOLD`] it made on this thread,
    /// if any (a growing `Vec`'s reallocation is one allocation of its new
    /// size). A [`fan_out`](crate::flow::fan_out) inside `f` watches each
    /// thread it spawns and folds what each made into this watch, so its
    /// allocations on every GPU's thread are seen; another thread's, a
    /// pool's, are not, and without the record installed, nothing is.
    pub fn watch<R>(f: impl FnOnce() -> R) -> (R, Option<usize>) {
        /// Restores the thread's watch as it was, `f` returning or not.
        struct Restore(bool, usize);
        impl Drop for Restore {
            fn drop(&mut self) {
                WATCHED.set(self.0);
                LARGEST.set(self.1);
            }
        }
        let restore = Restore(WATCHED.replace(true), LARGEST.replace(0));
        let value = f();
        let largest = LARGEST.get();
        drop(restore);
        (value, (largest > RECORD_THRESHOLD).then_some(largest))
    }

    /// Measure and fail nothing, for the rest of the process: the step
    /// wrapper then fails no step whose body or `write` made one
    /// allocation past [`RECORD_THRESHOLD`], and an execute's peak heap
    /// growth is still the table's unbudgeted line
    /// ([`Ledger::measure_execute`](crate::budget::Ledger::measure_execute)).
    /// The `fbf` binary calls it first thing, so a run past the
    /// small-scratch policy the test tiers hold still finishes, its growth
    /// measured; [`watch`](Self::watch) reports all the same. A step that
    /// makes 2 MiB on the plain heap, which fails a test binary's execute
    /// (`steps/tests/host/steps_host.rs`), runs, and its growth is the line:
    ///
    /// ```
    /// use std::sync::Arc;
    /// use fb_core::error_handling::{Result, Status};
    /// use fb_core_gpu::budget::{AllocationRecord, Backing, Budget, Cap, Caps, Lease, Ledger};
    /// use fb_core_gpu::flow::{Bus, Dag, Executor, Held, Locks, Slot, Step, StepStreams, View, WriteScratch};
    ///
    /// #[global_allocator]
    /// static RECORD: AllocationRecord = AllocationRecord;
    ///
    /// struct Run { ledger: Ledger, locks: Locks, out: Slot<usize> }
    /// impl Bus for Run {
    ///     type Shared = ();
    ///     fn shared(&self) -> &() { &() }
    ///     fn ledger(&self) -> &Ledger { &self.ledger }
    ///     fn locks(&self) -> &Locks { &self.locks }
    /// }
    /// #[derive(Clone, Copy)]
    /// struct Large;
    /// impl Step<Run> for Large {
    ///     const NAME: &'static str = "large";
    ///     type Output = usize;
    ///     type Reads = ();
    ///     type Request = ();
    ///     fn slot(bus: &Run) -> &Slot<usize> { &bus.out }
    ///     fn mem_budget(_: &(), _: &Budget<'_>) -> Result<usize> { Ok(0) }
    ///     fn compute(out: &mut usize, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status {
    ///         *out = std::hint::black_box(vec![1u8; 2 << 20]).len();
    ///         Ok(())
    ///     }
    /// #     fn load(_: &mut usize, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &Lease<'_>) -> Status { unreachable!() }
    /// #     fn write(_: &usize, _: &View<'_, Run, Self>, _: &mut Held<'_>, _: &StepStreams, _: &WriteScratch<'_>) -> Status { Ok(()) }
    /// }
    ///
    /// AllocationRecord::report_only();
    /// let cap = Cap { written: None, used: 1 << 30, reading: None };
    /// let caps = Caps { device: vec![cap], host: cap };
    /// let bus = Arc::new(Run {
    ///     ledger: Ledger::new(caps, Backing::Host, vec![0], false),
    ///     locks: Locks::new(&[]),
    ///     out: Slot::new(),
    /// });
    /// let mut dag = Dag::new();
    /// dag.add(Large);
    /// let plan = dag.build(bus).unwrap();
    /// let executor = Executor::new(2);
    /// plan.budget(&executor).unwrap();
    /// plan.execute(&executor).unwrap();
    /// assert!(plan.bus().ledger().heap_growth().unwrap() >= 2 << 20);
    /// ```
    pub fn report_only() {
        FAILS.store(false, Ordering::Relaxed);
    }

    /// Whether the step wrapper fails a step past [`RECORD_THRESHOLD`]: so
    /// unless [`report_only`](Self::report_only) was called.
    pub(crate) fn fails() -> bool {
        FAILS.load(Ordering::Relaxed)
    }

    /// Note an allocation of `size` bytes the system made, which grew
    /// the heap by `grown` (`size` but for a reallocation's growth).
    fn note(size: usize, grown: usize) {
        if !INSTALLED.load(Ordering::Relaxed) {
            INSTALLED.store(true, Ordering::Relaxed);
        }
        // `before` is a value `LIVE` held, the read-modify-write's own,
        // so the low is at most it and the rise at least `grown`, whatever
        // another thread frees meanwhile.
        // `LOW` and `RISE` are read first and written only where this
        // allocation moves them, which few do: a read-modify-write on
        // every allocation of every thread contends for their line,
        // and a host pool's many small allocations (`hessian_shell`'s) run
        // half as long again.
        let before = LIVE.0.fetch_add(grown, Ordering::Relaxed);
        let mut low = LOW.0.load(Ordering::Relaxed);
        if before < low {
            low = LOW.0.fetch_min(before, Ordering::Relaxed).min(before);
        }
        let rise = before.wrapping_add(grown).saturating_sub(low);
        if rise > RISE.0.load(Ordering::Relaxed) {
            RISE.0.fetch_max(rise, Ordering::Relaxed);
        }
        // `try_with`: neither cell has a destructor, so neither is ever
        // gone, but nothing here may panic.
        #[expect(
            clippy::let_underscore_must_use,
            reason = "the allocator may not panic: a cell that is gone records nothing"
        )]
        let _ = WATCHED.try_with(|watched| {
            if watched.get() {
                #[expect(
                    clippy::let_underscore_must_use,
                    reason = "the allocator may not panic: a cell that is gone records nothing"
                )]
                let _ = LARGEST.try_with(|largest| largest.set(largest.get().max(size)));
            }
        });
    }
}

// SAFETY: every method hands the call to `System` unchanged and returns
// what it returned; the bookkeeping beside it touches only atomics and
// constant-initialised thread-locals, allocates nothing and cannot panic.
unsafe impl GlobalAlloc for AllocationRecord {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract for `layout`, passed on.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            Self::note(layout.size(), layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract for `layout`, passed on.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            Self::note(layout.size(), layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from this allocator, so from `System`, with
        // `layout`: the caller's contract.
        unsafe { System.dealloc(ptr, layout) };
        LIVE.0.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: `ptr` came from this allocator, so from `System`, with
        // `layout`, and `new_size` is the caller's to keep valid.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            // One step each way, so the rise is the growth alone and a
            // reallocation in place of what was there is no new peak.
            if let Some(grown) = new_size.checked_sub(layout.size()) {
                Self::note(new_size, grown);
            } else {
                LIVE.0
                    .fetch_sub(layout.size() - new_size, Ordering::Relaxed);
                Self::note(new_size, 0);
            }
        }
        p
    }
}

/// Whether this thread is inside a [`AllocationRecord::watch`]: a
/// fan-out asks on its caller's thread whether to watch the threads it
/// spawns.
pub(crate) fn watched() -> bool {
    WATCHED.get()
}

/// Fold into this thread's watch, when it is watched, an allocation of
/// `size` bytes another thread made for it: a fan-out's thread's largest,
/// on the caller's thread once that thread is joined.
pub(crate) fn fold(size: usize) {
    if WATCHED.get() {
        LARGEST.set(LARGEST.get().max(size));
    }
}

/// How many [`growth`] measures are running. The first of a run of
/// overlapping ones resets `LOW` and `RISE`, under this lock, and no
/// later one does until every one has ended, so no measure lowers the
/// rise another is reading.
static MEASURES: Mutex<usize> = Mutex::new(0);

/// Run `f` and return its value with the peak growth of the heap the
/// record saw during it, `None` without the record installed: the
/// largest rise of the heap above the least it was before that rise,
/// so at least the largest single allocation made during `f`, on any
/// thread. Process wide: another thread's allocations meanwhile, a
/// second plan's included, add to it, but its frees cannot pull an
/// allocation's rise under that allocation. A measure overlapping
/// another neither resets nor lowers the other's rise: each reads the
/// largest since the first of the overlapping ones began.
pub(crate) fn growth<R>(f: impl FnOnce() -> R) -> (R, Option<u64>) {
    /// Ends the measure, `f` returning or not.
    struct End;
    impl Drop for End {
        fn drop(&mut self) {
            *MEASURES.lock().unwrap_or_else(PoisonError::into_inner) -= 1;
        }
    }
    {
        let mut running = MEASURES.lock().unwrap_or_else(PoisonError::into_inner);
        if *running == 0 {
            LOW.0
                .store(LIVE.0.load(Ordering::Relaxed), Ordering::Relaxed);
            RISE.0.store(0, Ordering::Relaxed);
        }
        *running += 1;
    }
    let end = End;
    let value = f();
    let rise = RISE.0.load(Ordering::Relaxed);
    drop(end);
    let grown = INSTALLED.load(Ordering::Relaxed).then_some(rise as u64);
    (value, grown)
}
