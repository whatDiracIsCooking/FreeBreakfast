//! Scopes and their collector (`docs/diagnostics.md`, "Scopes"): a guard
//! [`scope!`](crate::scope) opens, which reads the clock when made and
//! records into the current step's tree when dropped, and pushes a
//! profiler range ([`Range`]) for its life. A scope ended as a stage
//! ([`Scope::end`]) syncs the streams it is given first, under the run's
//! [`Bus::sync_stages`](crate::flow::Bus::sync_stages) alone.
//!
//! The step wrapper sets a thread-local step context around `compute`
//! ([`collect`]), the run's executor in it; [`fan_out`](crate::flow::fan_out)
//! spawns its children on that executor and installs the caller's context
//! on each of them, tagged with the GPU's index ([`on_gpu`]). A scope on a
//! thread with no context records nothing and still pushes its range.

use std::cell::RefCell;
use std::ffi::CStr;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use log::Level;

use fb_core::error_handling::Status;

use crate::budget::locked;
use crate::device::{Range, Stream, sync_meter};

/// Open a scope: a guard that times from here to its drop into the current
/// step's tree, and pushes a profiler range for that span when the crate's
/// `tx` feature is on (`docs/diagnostics.md`, "Scopes"). Bind it to a name,
/// so it lives to the end of the block; `let _ = scope!(…)` drops it at once
/// and times nothing, which the guard's `#[must_use]` cannot see and
/// `fb-doc-check` fails.
///
/// An optional first argument is its level, `trace`, `debug` (when left
/// out) or `info`, which decides only which of the step-end lines prints
/// it ([`ScopeTime`]); it is recorded at every level. The name is a string
/// literal, and the same name under the same parent is one row, its count
/// and total. The level is named through [`Level`](crate::flow::Level), so
/// a caller needs no `log` edge of its own.
///
/// ```
/// use fb_core_gpu::scope;
///
/// let _scope = scope!(info, "response");
/// for _ in 0..3 {
///     let _batch = scope!(trace, "batch");
/// }
/// let _cphf = scope!("cphf");
/// ```
///
/// The guard holds a range, so it is `!Send`: a scope opened on one thread
/// closes on it.
///
/// ```compile_fail,E0277
/// fn send<T: Send>(_: T) {}
/// send(fb_core_gpu::scope!("j build"));
/// ```
#[macro_export]
macro_rules! scope {
    (trace, $name:literal) => {
        $crate::flow::Scope::new($crate::flow::Level::Trace, $name, $crate::scope!(@cstr $name))
    };
    (debug, $name:literal) => {
        $crate::flow::Scope::new($crate::flow::Level::Debug, $name, $crate::scope!(@cstr $name))
    };
    (info, $name:literal) => {
        $crate::flow::Scope::new($crate::flow::Level::Info, $name, $crate::scope!(@cstr $name))
    };
    (@cstr $name:literal) => {
        const {
            match ::std::ffi::CStr::from_bytes_with_nul(::core::concat!($name, "\0").as_bytes()) {
                ::core::result::Result::Ok(name) => name,
                ::core::result::Result::Err(_) => ::core::panic!("a scope's name holds a NUL"),
            }
        }
    };
    ($name:literal) => {
        $crate::scope!(debug, $name)
    };
}

/// One row of a step's scope tree: every scope of one name under one
/// parent, on one GPU's thread of a fan-out or on the step's own.
/// [`StepTime::scopes`](crate::flow::StepTime::scopes) holds a step's rows,
/// a parent before its children.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopeTime {
    /// The scope's name.
    pub name: &'static str,
    /// Its level: the step-end line that prints it.
    pub level: Level,
    /// Its parent's index in the step's rows; `None` at the top of `compute`.
    pub parent: Option<usize>,
    /// The GPU index of the fan-out thread it ran on, or of the thread its
    /// parent's did; `None` on the step's own thread.
    pub gpu: Option<usize>,
    /// How many times it closed.
    pub count: u64,
    /// Its time over all of them, host wall time: for GPU work, the
    /// enqueueing and the host waits the step makes, and for a stage
    /// under [`Bus::sync_stages`](crate::flow::Bus::sync_stages) the
    /// device's time to its end ([`Scope::end`]).
    pub total: Duration,
    /// The host waits over its life, summed over its closes: the
    /// difference of [`sync_meter`]'s count, which is the process's, so a
    /// concurrent step's waits count too.
    pub syncs: u64,
    /// The time blocked in them, [`sync_meter`]'s, summed alike.
    pub blocked: Duration,
}

/// A step's rows, shared by the threads of its fan-outs.
type Tree = Arc<Mutex<Vec<ScopeTime>>>;

/// A thread's step context: the step, the run's executor, its tree, the
/// open scope a new one nests under, the GPU index of a fan-out's child,
/// and whether a stage syncs at its end
/// ([`Bus::sync_stages`](crate::flow::Bus::sync_stages)).
#[derive(Clone)]
pub(crate) struct Context {
    step: &'static str,
    executor: Arc<rustflow::Executor>,
    tree: Tree,
    current: Option<usize>,
    gpu: Option<usize>,
    sync: bool,
}

thread_local! {
    static CONTEXT: RefCell<Option<Context>> = const { RefCell::new(None) };
}

/// The rows a step's tree is made with room for, before `compute`, so a step
/// with no more scopes than this grows nothing inside it.
const ROWS: usize = 64;

/// Restores a thread's previous context when dropped, a panic's unwind
/// included.
struct Installed(Option<Context>);

impl Drop for Installed {
    fn drop(&mut self) {
        let previous = self.0.take();
        CONTEXT.with(|c| *c.borrow_mut() = previous);
    }
}

/// Run `f` with `context` as this thread's, then put the previous back.
pub(crate) fn with_context<T>(context: Option<Context>, f: impl FnOnce() -> T) -> T {
    let _restore = Installed(CONTEXT.with(|c| c.replace(context)));
    f()
}

/// Run a step's `compute`, `f`, with a step context for `step` on this
/// thread, on `executor`, the run's, its stages synced at their ends with
/// `sync`, and its rows when it returns, a parent before its children; and
/// print them, a line per row at its level, indented under its parent.
pub(crate) fn collect<T>(
    step: &'static str,
    executor: &Arc<rustflow::Executor>,
    sync: bool,
    f: impl FnOnce() -> T,
) -> (T, Vec<ScopeTime>) {
    let tree: Tree = Arc::new(Mutex::new(Vec::with_capacity(ROWS)));
    let context = Context {
        step,
        executor: Arc::clone(executor),
        tree: Arc::clone(&tree),
        current: None,
        gpu: None,
        sync,
    };
    let out = with_context(Some(context), f);
    let rows = std::mem::take(&mut *locked(&tree));
    print(step, &rows, None, 0);
    (out, rows)
}

/// The children of `parent` in `rows`, a line each at its level, then
/// their own children, `depth` deeper.
fn print(step: &str, rows: &[ScopeTime], parent: Option<usize>, depth: usize) {
    for (i, row) in rows.iter().enumerate().filter(|(_, r)| r.parent == parent) {
        let gpu = row.gpu.map(|g| format!(" (gpu{g})")).unwrap_or_default();
        log::log!(
            row.level,
            "step '{step}': {:indent$}{}{gpu}: {} ×, {:.3?}; {} syncs, {:.3?} blocked",
            "",
            row.name,
            row.count,
            row.total,
            row.syncs,
            row.blocked,
            indent = 2 * depth
        );
        print(step, rows, Some(i), depth + 1);
    }
}

/// This thread's step context, for a fan-out to carry to its children.
pub(crate) fn current() -> Option<Context> {
    CONTEXT.with(|c| c.borrow().clone())
}

impl Context {
    /// The step's name.
    pub(crate) fn step(&self) -> &'static str {
        self.step
    }

    /// The run's executor, the one the step runs on.
    pub(crate) fn executor(&self) -> &rustflow::Executor {
        &self.executor
    }
}

/// Run `f` with `context` installed on this thread under the scope that was
/// current when it was taken, tagged with GPU index `gpu`; with no context,
/// `f` alone.
pub(crate) fn on_gpu<T>(context: Option<&Context>, gpu: usize, f: impl FnOnce() -> T) -> T {
    let tagged = context.map(|c| Context {
        gpu: Some(gpu),
        ..c.clone()
    });
    with_context(tagged, f)
}

/// The row `name` at `level` under `context`'s open scope, made the first
/// time: its index.
fn row_of(context: &Context, level: Level, name: &'static str) -> usize {
    let mut rows = locked(&context.tree);
    let (parent, gpu) = (context.current, context.gpu);
    rows.iter()
        .position(|r| r.parent == parent && r.name == name && r.gpu == gpu)
        .unwrap_or_else(|| {
            rows.push(ScopeTime {
                name,
                level,
                parent,
                gpu,
                count: 0,
                total: Duration::ZERO,
                syncs: 0,
                blocked: Duration::ZERO,
            });
            rows.len() - 1
        })
}

/// Close row `row` of `tree` after `elapsed`, its host waits those since
/// `waits` ([`sync_meter`]'s when it opened).
fn close_row(tree: &Tree, row: usize, elapsed: Duration, waits: (u64, Duration)) {
    let (syncs, blocked) = sync_meter();
    if let Some(row) = locked(tree).get_mut(row) {
        row.count += 1;
        row.total += elapsed;
        row.syncs += syncs.saturating_sub(waits.0);
        row.blocked += blocked.saturating_sub(waits.1);
    }
}

/// Under the run's `sync_stages` (`sync`), each of `streams` synced, where
/// a stage ends.
fn sync_stage<'s>(sync: bool, streams: impl IntoIterator<Item = &'s Stream>) -> Status {
    if sync {
        for stream in streams {
            #[allow(
                clippy::disallowed_methods,
                reason = "sync_stages, a measurement off by default, syncs the streams a stage ran on where it ends, so its time is the device's (docs/diagnostics.md, \"Scopes\")"
            )]
            stream.sync()?;
        }
    }
    Ok(())
}

/// SPIKE: a staged pass's middle stage ([`fan_out_staged`]): a scope's row
/// held open across the tasks of a graph, opened by one and ended by
/// another, so it is `Send` and pushes no profiler range (a range is a
/// thread's). Its row records as a scope's does, under the scope open at
/// the pass's call, and the GPUs' scopes nest under it.
///
/// [`fan_out_staged`]: crate::flow::fan_out_staged
pub struct Stage {
    /// The context nested under its row, and when it opened; `None` with
    /// no step context.
    open: Option<(Context, Instant, (u64, Duration))>,
}

impl Stage {
    /// The stage `name` under `context`'s open scope, at `debug`.
    pub(crate) fn open(context: Option<&Context>, name: &'static str) -> Stage {
        let open = context.map(|c| {
            let row = row_of(c, Level::Debug, name);
            let nested = Context {
                current: Some(row),
                gpu: None,
                ..c.clone()
            };
            (nested, Instant::now(), sync_meter())
        });
        Stage { open }
    }

    /// The context nested under its row, for a GPU's task.
    pub(crate) fn context(&self) -> Option<Context> {
        self.open.as_ref().map(|(c, _, _)| c.clone())
    }

    /// End the stage as [`Scope::end`] ends one: under the run's
    /// [`Bus::sync_stages`](crate::flow::Bus::sync_stages), each of
    /// `streams` synced first; then its row closed.
    ///
    /// # Errors
    /// A sync's: a fault of the enqueued work, surfaced here.
    pub fn end<'s>(self, streams: impl IntoIterator<Item = &'s Stream>) -> Status {
        sync_stage(self.open.as_ref().is_some_and(|o| o.0.sync), streams)
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        // The nested context's open scope is the stage's own row.
        if let Some((context, start, waits)) = self.open.take()
            && let Some(row) = context.current
        {
            close_row(&context.tree, row, start.elapsed(), waits);
        }
    }
}

/// Where a scope records when it drops, and whether a stage end syncs.
struct Record {
    step: &'static str,
    tree: Tree,
    row: usize,
    previous: Option<usize>,
    sync: bool,
}

/// A scope, open from [`scope!`](crate::scope) to its drop. It records
/// into the current step's tree when it drops, and holds a [`Range`] for
/// its life, so it is `!Send`.
#[must_use = "a scope records when it drops: bind it to a name"]
pub struct Scope {
    name: &'static str,
    record: Option<Record>,
    start: Instant,
    /// [`sync_meter`] when it opened.
    waits: (u64, Duration),
    _range: Range,
    /// `!Send` without `tx` too, where the range is zero-sized.
    thread: PhantomData<*const ()>,
}

impl Scope {
    /// What [`scope!`](crate::scope) expands to; call that instead, which
    /// spells the level and makes the range's name.
    #[doc(hidden)]
    pub fn new(level: Level, name: &'static str, range: &'static CStr) -> Scope {
        let range = Range::push(range);
        let record = CONTEXT.with(|c| {
            let mut c = c.borrow_mut();
            let context = c.as_mut()?;
            let parent = context.current;
            let row = row_of(context, level, name);
            context.current = Some(row);
            Some(Record {
                step: context.step,
                tree: Arc::clone(&context.tree),
                row,
                previous: parent,
                sync: context.sync,
            })
        });
        Scope {
            name,
            record,
            waits: sync_meter(),
            start: Instant::now(),
            _range: range,
            thread: PhantomData,
        }
    }

    /// Close the scope as a stage of its step: under the run's
    /// [`Bus::sync_stages`](crate::flow::Bus::sync_stages), each of
    /// `streams` synced first, so its row's time runs to the device's end
    /// of the work enqueued on them, not to its enqueueing; otherwise, and
    /// on a thread with no step context, closed as its drop closes it,
    /// with no sync. A stage closed by a drop instead (an early return)
    /// records its host time and syncs nothing.
    ///
    /// ```
    /// use fb_core_gpu::scope;
    ///
    /// // A test's thread has no step context: nothing to sync.
    /// let stage = scope!("fock");
    /// stage.end([]).unwrap();
    /// ```
    ///
    /// # Errors
    /// A sync's: a fault of the enqueued work, surfaced here.
    pub fn end<'s>(self, streams: impl IntoIterator<Item = &'s Stream>) -> Status {
        sync_stage(self.record.as_ref().is_some_and(|r| r.sync), streams)
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        let elapsed = self.start.elapsed();
        let Some(record) = self.record.take() else {
            return;
        };
        close_row(&record.tree, record.row, elapsed, self.waits);
        CONTEXT.with(|c| {
            if let Some(context) = c.borrow_mut().as_mut() {
                context.current = record.previous;
            }
        });
        log::trace!(
            "step '{}': scope '{}' closed after {elapsed:.3?}",
            record.step,
            self.name
        );
    }
}

#[cfg(test)]
mod tests {
    use super::current;
    use crate::device::Range;

    /// A scope on a thread with no step context (a test's own) records
    /// nothing, and its range still pushes and pops, with the `tx` feature
    /// or without it (`docs/diagnostics.md`, "Scopes").
    #[test]
    fn a_scope_with_no_step_context_records_nothing_and_still_pushes_its_range() {
        assert!(current().is_none(), "a test's thread has no step context");
        assert_eq!(Range::depth(), 0);
        {
            let scope = crate::scope!("no context");
            assert_eq!(Range::depth(), 1, "the scope pushed its range");
            assert!(scope.record.is_none(), "the scope recorded somewhere");
        }
        assert_eq!(Range::depth(), 0, "the scope's range popped");
        assert!(current().is_none(), "the scope made a step context");
    }
}
