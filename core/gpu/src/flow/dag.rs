//! The steps a config asks for ([`Dag`]), checked to close, and the plan
//! over them ([`Plan`]): one graph, built into a rustflow `Taskflow` once
//! per mode.

use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use fb_core::error_handling::{Error, Result, Status};
use rustflow::Semaphore;
use rustflow::prelude::{Executor, FlowBuilder, RunError, Task, Taskflow};

use crate::budget::{AllocationRecord, Demand, LockId, RECORD_THRESHOLD, bytes};
use crate::flow::scope::collect;
use crate::flow::wrapper::{acquire, make_streams, release};
use crate::flow::{
    Bus, Demands, Folded, MANAGERS, Read, ReadSet, ScopeTime, Step, View, WriteScratch,
    fold_request, locked, manager_index, request_of,
};

type BudgetFn<B> = Arc<dyn Fn(&B, Option<&Folded>) -> Status + Send + Sync>;
type DemandsFn<B> = fn(&B, &mut Vec<Folded>);
type RunFn<B> = Arc<dyn Fn(&B) -> Result<Ran> + Send + Sync>;

/// What one body inside the wrapper leaves for the execute's record.
struct Ran {
    /// The time inside `compute` or `load`.
    run: Duration,
    /// The time inside `write`, zero for a step that does not write.
    write: Duration,
    /// The time inside the wrapper's sync and release.
    sync: Duration,
    /// The locks taken, in the order taken.
    locks: Vec<LockId>,
    /// When the last was taken.
    held: Instant,
    /// When their release began.
    released: Instant,
    /// The scopes the body and the write closed.
    scopes: Vec<ScopeTime>,
}

struct Node<B> {
    name: &'static str,
    /// Each step read, and whether the read is optional.
    reads: Vec<(&'static str, bool)>,
    demands: DemandsFn<B>,
    budget: BudgetFn<B>,
    run: RunFn<B>,
}

/// The steps a config asks for, before the edges are checked.
pub struct Dag<B: Bus> {
    nodes: Vec<Node<B>>,
    /// The requests made by hand ([`Dag::request`]), folded first.
    requests: Vec<RequestFn>,
}

type RequestFn = Arc<dyn Fn(&mut Vec<Folded>) + Send + Sync>;

impl<B: Bus> Default for Dag<B> {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            requests: Vec::new(),
        }
    }
}

/// `S`'s demands and requests, folded into `fold`.
fn demands_body<B: Bus, S: Step<B>>(bus: &B, fold: &mut Vec<Folded>) {
    let mut on = Demands {
        fold,
        step: PhantomData::<(fn() -> B, S)>,
    };
    S::demands(bus.shared(), bus.ledger().gpus(), &mut on);
}

/// Budget mode's body of `S`: its `mem_budget` over a budget carrying the
/// planned readers' demand and request on it (`folded`, `None` where no
/// reader declared), then its streams, both into its slot.
fn budget_body<B: Bus, S: Step<B>>(bus: &B, folded: Option<&Folded>) -> Status {
    let request = request_of::<B, S>(folded);
    let demand = folded.map_or_else(Demand::default, |f| f.demand);
    let budget = (bus.ledger().budget(S::NAME))
        .with_demand(demand)
        .with_request(&request);
    let output = S::mem_budget(bus.shared(), &budget)?;
    let streams = make_streams(bus, S::NAME, S::placement(bus.shared()), S::STREAMS)?;
    S::slot(bus).fill(output, streams);
    Ok(())
}

/// Execute mode's body of `S`: inside the wrapper, its `load` where the
/// bus says it loads, else its `compute`, then, where that returned
/// without error and the bus says it writes, its `write` on a lease taken
/// again; the time inside the body, inside `write` and inside the
/// wrapper's sync and release, and the locks.
///
/// # Panics
/// If the step was not budgeted, which [`Plan::execute`]'s check of an
/// accepted budget rules out.
#[expect(
    clippy::panic_in_result_fn,
    reason = "a step run unbudgeted is a broken plan, which Plan::execute rules out, and no outcome of a run"
)]
fn run_body<B: Bus, S: Step<B>>(bus: &B) -> Result<Ran> {
    let slot = S::slot(bus);
    let streams = locked(&slot.streams);
    let streams = streams
        .as_ref()
        .unwrap_or_else(|| panic!("step '{}' runs before it was budgeted", S::NAME));
    let ledger = bus.ledger();
    // The body's lease, for the body alone.
    let mut first = ledger.lease(S::NAME);
    let placement = S::placement(bus.shared());
    let mut held = acquire(bus, S::NAME, placement, streams, &mut first)?;
    // The step-end sync's control: a host step's enqueues held back from
    // the device, when a test set the hold.
    #[cfg(feature = "test-support")]
    let hold = match crate::flow::controls::hold(streams, held.taken()) {
        Ok(hold) => hold,
        Err(e) => {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "the hold's error is the one returned; a failed release adds nothing to it"
            )]
            let _ = release(streams, held);
            return Err(e);
        }
    };
    let mut output = slot.output.write().unwrap_or_else(PoisonError::into_inner);
    let output = output
        .as_mut()
        .unwrap_or_else(|| panic!("step '{}' runs before it was budgeted", S::NAME));
    let view = View {
        bus,
        step: PhantomData::<S>,
    };
    let (loads, writes) = (bus.loads(S::NAME), bus.writes(S::NAME));
    let (mut run, mut write) = (Duration::ZERO, Duration::ZERO);
    // The write's lease: the step's region leased again, nothing carved.
    let mut lease = None;
    // Watched by the allocation record, when the binary installs it (the
    // test tiers fail on it, the `fbf` binary only measures):
    // one allocation past its threshold on the plain heap is large host
    // data, which belongs in a `HeapBuf`.
    // Inside a step context, so its scopes record into its rows.
    let ((ran, largest), scopes) = collect(S::NAME, bus.sync_stages(), || {
        AllocationRecord::watch(|| {
            let start = Instant::now();
            let body = if loads {
                S::load(output, &view, &mut held, streams, &first)
            } else {
                S::compute(output, &view, &mut held, streams, &first)
            };
            run = start.elapsed();
            drop(first);
            if body.is_err() || !writes {
                return body;
            }
            let scratch = WriteScratch {
                lease: lease.insert(ledger.lease(S::NAME)),
            };
            let start = Instant::now();
            let wrote = S::write(output, &view, &mut held, streams, &scratch);
            write = start.elapsed();
            wrote
        })
    });
    // The wrapper's sync, then the locks: a finished node is finished
    // device work, whether the body failed or not.
    let start = Instant::now();
    let (locks, held_at) = (held.taken().to_vec(), held.held_at);
    // The held work goes to the device before the sync when there is one,
    // so the hold changes nothing; without it, only after the release.
    #[cfg(feature = "test-support")]
    let (hold, launched) = if crate::flow::controls::skipping() {
        (Some(hold), Ok(()))
    } else {
        (None, hold.launch())
    };
    let (left, released) = release(streams, held);
    // The control with the sync skipped, in NaN mode: the step's host
    // scratch refilled at once, as the next holder of those bytes would
    // fill it, and only then the held copies that read it put on the
    // device, and waited for, so a reader finds their NaN and nothing of
    // them outlives the step.
    #[cfg(feature = "test-support")]
    let launched = {
        if crate::flow::controls::skipping() && ledger.nan_fill() {
            lease
                .get_or_insert_with(|| ledger.lease(S::NAME))
                .fill_host();
        }
        hold.map_or(launched, crate::flow::controls::Hold::launch)
    };
    drop(lease);
    ran?;
    left?;
    #[cfg(feature = "test-support")]
    launched?;
    if let Some(largest) = largest.filter(|_| AllocationRecord::fails()) {
        return Err(Error::config(format!(
            "step '{}' made one allocation of {} on the plain heap in its body or its write, \
             past the allocation record's {}: large host data is a HeapBuf its mem_budget \
             makes (docs/memory.md, \"The budget\")",
            S::NAME,
            bytes(largest as u64),
            bytes(RECORD_THRESHOLD as u64)
        )));
    }
    Ok(Ran {
        run,
        write,
        sync: start.elapsed(),
        locks,
        held: held_at,
        released,
        scopes,
    })
}

impl<B: Bus> Dag<B> {
    /// No step.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add `step`: its two bodies, each inside the wrapper, and the names
    /// it reads.
    pub fn add<S: Step<B>>(&mut self, _step: S) -> &mut Self {
        self.nodes.push(Node {
            name: S::NAME,
            reads: S::Reads::names(),
            demands: demands_body::<B, S>,
            budget: Arc::new(budget_body::<B, S>),
            run: Arc::new(run_body::<B, S>),
        });
        self
    }

    /// Ask `request` of `step` as a planned reader would, folded with its
    /// readers' requests ([`Plan::request`]): for a plan made by hand that
    /// holds the producer without the reader whose request it needs.
    pub fn request<S: Step<B>>(&mut self, _step: S, request: S::Request) -> &mut Self {
        self.requests.push(Arc::new(move |fold: &mut Vec<Folded>| {
            fold_request::<B, S>(fold, request.clone());
        }));
        self
    }

    /// Check the steps close and make the plan over `bus`.
    ///
    /// An optional read (`Option<S>` in `Reads`) is an edge where `S` is
    /// added and nothing where it is not.
    ///
    /// # Errors
    /// `InvalidConfig` for a step added twice, a step that reads itself, a
    /// step whose required read the config does not ask for (naming both),
    /// or a cycle.
    pub fn build(self, bus: Arc<B>) -> Result<Plan<B>> {
        let names: Vec<&'static str> = self.nodes.iter().map(|n| n.name).collect();
        for (i, name) in names.iter().enumerate() {
            if names[..i].contains(name) {
                return Err(Error::config(format!("step '{name}' is in the plan twice")));
            }
        }
        let mut preds = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let mut of_node = Vec::with_capacity(node.reads.len());
            for &(read, optional) in &node.reads {
                if read == node.name {
                    return Err(Error::config(format!("step '{read}' reads itself")));
                }
                match names.iter().position(|&n| n == read) {
                    Some(p) => of_node.push(p),
                    None if optional => {}
                    None => {
                        return Err(Error::config(format!(
                            "step '{}' reads step '{read}', which the config does not ask for",
                            node.name
                        )));
                    }
                }
            }
            of_node.sort_unstable();
            of_node.dedup();
            preds.push(of_node);
        }
        // Kahn's, the lowest ready index first: one topological order,
        // the same every run, which ranks the first error.
        let mut left: Vec<usize> = preds.iter().map(Vec::len).collect();
        let mut rank = vec![usize::MAX; names.len()];
        let mut ready: Vec<usize> = (0..left.len()).filter(|&i| left[i] == 0).collect();
        let mut seen = 0;
        while let Some(at) = ready
            .iter()
            .enumerate()
            .min_by_key(|&(_, &i)| i)
            .map(|(at, _)| at)
        {
            let done = ready.swap_remove(at);
            rank[done] = seen;
            seen += 1;
            for (i, of_node) in preds.iter().enumerate() {
                if of_node.contains(&done) {
                    left[i] -= 1;
                    if left[i] == 0 {
                        ready.push(i);
                    }
                }
            }
        }
        if seen != names.len() {
            let stuck: Vec<&str> = (0..left.len())
                .filter(|&i| left[i] > 0)
                .map(|i| names[i])
                .collect();
            return Err(Error::config(format!(
                "the steps' reads make a cycle through {}",
                stuck.join(", ")
            )));
        }
        Ok(Plan {
            bus,
            requests: self.requests,
            nodes: Arc::new(self.nodes),
            preds: Arc::new(preds),
            rank,
            #[cfg(test)]
            semaphores: true,
        })
    }
}

/// One step's time in an execute.
#[derive(Clone, Debug)]
pub struct StepTime {
    /// The step.
    pub name: &'static str,
    /// The time inside the body, `compute` or `load`.
    pub run: Duration,
    /// The time inside `write`, apart from the body's: zero for a step
    /// that does not write, or whose body failed.
    pub write: Duration,
    /// The time inside the wrapper's sync and release.
    pub sync: Duration,
    /// When the node's body began, from the start of the execute: after
    /// its task took the semaphores of its locks, before the wrapper took
    /// the locks themselves.
    pub began: Duration,
    /// When the wrapper's release returned.
    pub ended: Duration,
    /// The locks the wrapper took, in the order it took them: the rank.
    /// A step parked on one held by another step waits before its body,
    /// so an overlap, or a wait, is read off two steps' `began`, `held`,
    /// `released` and `ended`.
    pub locks: Vec<LockId>,
    /// When the wrapper held every one of them, from the start of the
    /// execute.
    pub held: Duration,
    /// When it began to release them, after the step-end sync: two holders
    /// of one lock hold it over disjoint `held..released` spans.
    pub released: Duration,
    /// The scopes the body and `write` closed ([`scope!`](crate::scope)), a
    /// parent before its children; host times inside [`Self::run`] and
    /// [`Self::write`], so the top-level
    /// rows of one thread sum to no more than it.
    pub scopes: Vec<ScopeTime>,
}

/// What one mode's run of the graph leaves behind: a failed flag per node,
/// each node's error, and the times.
struct RunState {
    start: Instant,
    failed: Vec<AtomicBool>,
    errors: Mutex<Vec<(usize, Error)>>,
    times: Mutex<Vec<StepTime>>,
}

impl RunState {
    fn new(names: impl Iterator<Item = &'static str>) -> Arc<Self> {
        let times: Vec<StepTime> = names
            .map(|name| StepTime {
                name,
                run: Duration::ZERO,
                write: Duration::ZERO,
                sync: Duration::ZERO,
                began: Duration::ZERO,
                ended: Duration::ZERO,
                locks: Vec::new(),
                held: Duration::ZERO,
                released: Duration::ZERO,
                scopes: Vec::new(),
            })
            .collect();
        Arc::new(Self {
            start: Instant::now(),
            failed: (0..times.len()).map(|_| AtomicBool::new(false)).collect(),
            errors: Mutex::new(Vec::new()),
            times: Mutex::new(times),
        })
    }

    /// Node `i` failed with `error`; `i` one past the steps is the budget
    /// DAG's final node, which has no flag: nothing reads it.
    fn fail(&self, i: usize, error: Error) {
        if let Some(failed) = self.failed.get(i) {
            failed.store(true, Ordering::Release);
        }
        locked(&self.errors).push((i, error));
    }

    /// The error of the first failed node in topological order, the others
    /// on its context in that order: the same report at every worker count
    /// (`docs/diagnostics.md`, "One worker fails").
    fn take_error(&self, rank: &[usize]) -> Option<Error> {
        let mut errors = std::mem::take(&mut *locked(&self.errors));
        errors.sort_by_key(|&(i, _)| rank.get(i).copied().unwrap_or(usize::MAX));
        let mut errors = errors.into_iter().map(|(_, e)| e);
        let first = errors.next()?;
        Some(errors.fold(first, |first, also| {
            first.with_context(format!("and also: {also}"))
        }))
    }
}

/// The checked step graph over a bus: built into a rustflow `Taskflow`
/// once per mode.
pub struct Plan<B: Bus> {
    bus: Arc<B>,
    requests: Vec<RequestFn>,
    nodes: Arc<Vec<Node<B>>>,
    preds: Arc<Vec<Vec<usize>>>,
    /// Each step's place in the one topological order.
    rank: Vec<usize>,
    /// Whether the execute's tasks take their locks' semaphores: off only
    /// in the unit tests' control ([`Plan::without_semaphores`]).
    #[cfg(test)]
    semaphores: bool,
}

impl<B: Bus> Plan<B> {
    /// The bus.
    #[must_use]
    pub fn bus(&self) -> &Arc<B> {
        &self.bus
    }

    /// The `Output` of `step`, for whoever holds the plan after a run.
    ///
    /// # Panics
    /// If budget mode has not filled `step`'s slot.
    pub fn output<S: Step<B>>(&self, _step: S) -> Read<'_, S::Output> {
        S::slot(&self.bus).read(S::NAME)
    }

    /// The negative control of the semaphores, for the unit tests: the
    /// plan's executes give no task a semaphore, so two steps on one lock
    /// may be ready and on workers at once, the second blocked in the
    /// wrapper's take.
    #[cfg(test)]
    pub(crate) fn without_semaphores(mut self) -> Self {
        self.semaphores = false;
        self
    }

    /// The steps and, for each, the steps it reads: the DAG's edges.
    #[must_use]
    pub fn edges(&self) -> Vec<(&'static str, Vec<&'static str>)> {
        self.nodes
            .iter()
            .zip(self.preds.iter())
            .map(|(n, p)| (n.name, p.iter().map(|&i| self.nodes[i].name).collect()))
            .collect()
    }

    /// One task per step, its body `body(i)`, each after the steps it reads.
    fn flow(
        &self,
        name: &str,
        body: impl Fn(usize) -> Box<dyn FnMut() + Send>,
    ) -> (Taskflow, Vec<Task>) {
        let mut flow = Taskflow::with_name(name);
        let mut tasks = Vec::with_capacity(self.nodes.len());
        for (i, node) in self.nodes.iter().enumerate() {
            let task = flow.emplace(body(i));
            flow.task(task).name(node.name);
            tasks.push(task);
        }
        for (i, of_node) in self.preds.iter().enumerate() {
            for &p in of_node {
                flow.task(tasks[p]).precede([tasks[i]]);
            }
        }
        (flow, tasks)
    }

    /// The planner's fold: every step's [`Step::demands`], readers before
    /// the steps they read (the one topological order reversed), folded
    /// per producer, one entry each producer a reader declared on.
    fn fold(&self) -> Vec<Folded> {
        let mut order: Vec<usize> = (0..self.nodes.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.rank[i]));
        let mut fold = Vec::new();
        for request in &self.requests {
            request(&mut fold);
        }
        for i in order {
            (self.nodes[i].demands)(&self.bus, &mut fold);
        }
        fold
    }

    /// The planner's fold of the demands ([`Demand::fold`]), each step's;
    /// a producer no reader declared on has `Demand::default()`.
    #[must_use]
    pub fn demands(&self) -> Vec<(&'static str, Demand)> {
        let fold = self.fold();
        self.nodes
            .iter()
            .map(|n| {
                let demand = fold.iter().find(|f| f.name == n.name);
                (n.name, demand.map_or_else(Demand::default, |f| f.demand))
            })
            .collect()
    }

    /// The planner's fold of the planned readers' requests of `step`
    /// ([`Request::fold`](crate::flow::Request::fold)), what its
    /// `mem_budget` reads from [`Budget::request`]: its `Default` where no
    /// reader asked.
    ///
    /// [`Budget::request`]: crate::budget::Budget::request
    #[must_use]
    pub fn request<S: Step<B>>(&self, _step: S) -> S::Request {
        request_of::<B, S>(self.fold().iter().find(|f| f.name == S::NAME))
    }

    /// Budget mode: first the planner's fold of the demands
    /// ([`Self::demands`]) and requests ([`Self::request`]), each step's
    /// handed to its `mem_budget` on its
    /// [`Budget::demand`](crate::budget::Budget::demand) and
    /// [`Budget::request`](crate::budget::Budget::request); then every
    /// step's `mem_budget` over the same edges, then, at
    /// the DAG's final node, the plan runs
    /// [`Ledger::finish`](crate::budget::Ledger::finish):
    /// the closure, the scratch packing and the handle workspace, accept
    /// or refuse. The totals are order-independent, so accept or refuse is
    /// the same every run, and so are the offsets and the table.
    ///
    /// # Errors
    /// The first failing `mem_budget`'s error in topological order; or the
    /// refusal, carrying the table.
    pub fn budget(&self, executor: &Executor) -> Status {
        let mut fold = self.fold();
        let folded: Arc<Vec<Option<Folded>>> = Arc::new(
            (self.nodes.iter())
                .map(|n| {
                    let at = fold.iter().position(|f| f.name == n.name);
                    at.map(|at| fold.swap_remove(at))
                })
                .collect(),
        );
        let state = RunState::new(self.nodes.iter().map(|n| n.name));
        let (mut flow, tasks) = self.flow("budget", |i| {
            let (bus, nodes, state, folded) = (
                Arc::clone(&self.bus),
                Arc::clone(&self.nodes),
                Arc::clone(&state),
                Arc::clone(&folded),
            );
            Box::new(move || {
                if let Err(e) = (nodes[i].budget)(&bus, folded[i].as_ref()) {
                    let name = nodes[i].name;
                    state.fail(i, e.with_context(format!("step '{name}', mem_budget")));
                }
            })
        });
        let (bus, nodes, preds, last) = (
            Arc::clone(&self.bus),
            Arc::clone(&self.nodes),
            Arc::clone(&self.preds),
            Arc::clone(&state),
        );
        let finish = flow.emplace(move || {
            if last.failed.iter().any(|f| f.load(Ordering::Acquire)) {
                return;
            }
            let names: Vec<&'static str> = nodes.iter().map(|n| n.name).collect();
            if let Err(e) = bus.ledger().finish(&names, &preds) {
                last.fail(names.len(), e);
            }
        });
        flow.task(finish).name("budget: pack, accept or refuse");
        flow.task(finish).succeed(tasks.iter().copied());
        wait(executor, &flow)?;
        state.take_error(&self.rank).map_or(Ok(()), Err)
    }

    /// Execute mode: every step's body (`compute`, or `load` where the bus
    /// says it loads) and `write` inside the wrapper, its task
    /// holding a semaphore of one for each lock the step declared, taken
    /// all or none in rank order before the body and given back after the
    /// wrapper's release, so two steps on one lock never run at once and
    /// the executor parks the second rather than block a worker; a step with a
    /// failed predecessor skipped and flagged failed in turn, so a failed
    /// step fails the steps that read it, directly or not, and nothing
    /// else. Allocates nothing budgeted. May be called again: a replay
    /// writes into the same buffers and the same scratch regions. In a
    /// binary that installs the [`AllocationRecord`], a step whose body
    /// made one allocation past [`RECORD_THRESHOLD`] on the thread running
    /// it, or on a thread of its [`fan_out`](crate::flow::fan_out), fails,
    /// unless the binary made the record report-only
    /// ([`AllocationRecord::report_only`]), and the execute's peak heap
    /// growth is kept for the ledger's table
    /// ([`crate::budget::Ledger::measure_execute`]).
    ///
    /// # Errors
    /// `InvalidConfig` if the plan was not budgeted and accepted with bytes
    /// behind it; otherwise the first failing step's error in topological
    /// order, any other failure on its context; `InvalidConfig` for a step
    /// past the allocation record's threshold, naming it, unless the
    /// record is report-only.
    pub fn execute(&self, executor: &Executor) -> Result<Vec<StepTime>> {
        let ledger = self.bus.ledger();
        if !ledger.sealed() || ledger.over() || !ledger.backing().allocates() {
            return Err(Error::config(
                "execute: the plan was not budgeted and accepted with real allocations",
            ));
        }
        let state = RunState::new(self.nodes.iter().map(|n| n.name));
        let (mut flow, tasks) = self.flow("execute", |i| {
            let (bus, nodes, preds, state) = (
                Arc::clone(&self.bus),
                Arc::clone(&self.nodes),
                Arc::clone(&self.preds),
                Arc::clone(&state),
            );
            Box::new(move || {
                let name = nodes[i].name;
                if preds[i]
                    .iter()
                    .any(|&p| state.failed[p].load(Ordering::Acquire))
                {
                    state.failed[i].store(true, Ordering::Release);
                    log::debug!("step '{name}' skipped: a step it reads failed");
                    return;
                }
                let began = state.start.elapsed();
                match (nodes[i].run)(&bus) {
                    Ok(ran) => {
                        let ended = state.start.elapsed();
                        let since = |at: Instant| at.saturating_duration_since(state.start);
                        let mut times = locked(&state.times);
                        times[i] = StepTime {
                            name,
                            run: ran.run,
                            write: ran.write,
                            sync: ran.sync,
                            began,
                            ended,
                            held: since(ran.held),
                            released: since(ran.released),
                            locks: ran.locks,
                            scopes: ran.scopes,
                        };
                    }
                    Err(e) => state.fail(i, e.with_context(format!("step '{name}'"))),
                }
            })
        });
        // Each lock a step declared is a semaphore of one its task takes,
        // all or none in rank order, before its body, and gives back after
        // it, so after the wrapper's step-end sync: the executor parks a
        // step whose lock is held, no worker waits on a lock, and the
        // wrapper's take of the lock is never contended. No step waits by
        // corun, so no worker runs a step below a lock its own stack holds.
        let one = || Arc::new(Semaphore::new(1));
        let gpus: Vec<Arc<Semaphore>> = (0..ledger.gpus()).map(|_| one()).collect();
        let managers: [Arc<Semaphore>; MANAGERS] = std::array::from_fn(|_| one());
        for (&task, node) in tasks.iter().zip(self.nodes.iter()) {
            // Budget mode refused a GPU lock outside the step's GPUs, which
            // are the ledger's (`make_streams`), so none is passed over.
            let semaphores: Vec<&Arc<Semaphore>> = ledger
                .locks_of(node.name)
                .into_iter()
                .filter_map(|lock| match lock {
                    LockId::Manager(id) => managers.get(manager_index(id)),
                    LockId::Gpu(g) => gpus.get(g),
                })
                .collect();
            #[cfg(test)]
            let semaphores = if self.semaphores {
                semaphores
            } else {
                Vec::new()
            };
            flow.task(task)
                .acquire_each(semaphores.iter().copied())
                .release_each(semaphores.iter().copied());
        }
        // The plain heap's peak growth over the execute: the budget
        // table's unbudgeted row.
        ledger.measure_execute(|| wait(executor, &flow))?;
        if let Some(error) = state.take_error(&self.rank) {
            return Err(error);
        }
        Ok(locked(&state.times).clone())
    }
}

/// Run `flow` and wait: a task's panic is this run's error.
fn wait(executor: &Executor, flow: &Taskflow) -> Status {
    executor.run(flow).wait().map_err(|e| match e {
        RunError::Panicked(payload) => {
            let what = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("a payload that is not a string");
            Error::config(format!("a task panicked: {what}"))
        }
        _ => Error::config("the run failed"),
    })
}
