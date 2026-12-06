//! SPIKE: a per-GPU graph, built once for a manager's GPUs
//! (`.temp/eri_manager_subflow.html`): `<name>.<before> → <name>.gpu0..N →
//! <name>.<after>`, each a named task, its work a body the call lends
//! ([`Lent`]). Shape A runs it by corun on the calling step's worker
//! ([`GpuGraph::run`]); shape B composes it into a caller's graph, as a
//! module ([`GpuGraph::module`], B2) or as tasks emplaced into the caller's
//! subflow ([`GpuGraph::emplace_into`], B1), the body lent around the
//! caller's run ([`GpuGraph::lend`]) and each pass bracketed by
//! [`Passes::fill`] and [`Passes::drain`].

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use fb_core::error_handling::Status;
use log::Level;
use rustflow::prelude::{Executor, FlowBuilder, Task, Taskflow};

use crate::device::Lent;
use crate::flow::scope::{Context, Row, current, on_gpu, open_row, with_context};

/// Which task of a [`GpuGraph`] a body is called for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// The first task, before every GPU's.
    Before,
    /// GPU `g`'s task, under the graph's middle scope, tagged `g`.
    Gpu(usize),
    /// The last task, after every GPU's.
    After,
}

/// A graph of one task before, one per GPU and one after, built once and
/// run again for each call ([`GpuGraph::run`]).
///
/// ```
/// use fb_core_gpu::flow::{Executor, GpuGraph, Stage};
///
/// let graph = GpuGraph::new("jk", 2, ["broadcast", "contract", "reduce"]);
/// // Off a worker of the executor, it declines and runs nothing.
/// assert!(graph.run(&Executor::new(2), &|_: Stage| Ok(())).is_none());
/// ```
pub struct GpuGraph {
    flow: Arc<Taskflow>,
    /// One corun of the graph at a time.
    running: Mutex<()>,
    lent: Arc<Lent<Stage>>,
    name: String,
    gpus: usize,
    stages: [&'static str; 3],
}

/// One lend's state, borrowed by the lent body.
struct Call<'a> {
    body: &'a (dyn Fn(Stage) -> Status + Sync),
    base: Option<Context>,
    middle: Mutex<Option<(Option<Context>, Option<Row>)>>,
    /// Before's, each GPU's, After's, of the pass in flight.
    statuses: Vec<Mutex<Option<Status>>>,
}

/// The passes of one [`GpuGraph::lend`]: each [`Passes::fill`]ed before the
/// graph's tasks run and [`Passes::drain`]ed after.
pub struct Passes<'c> {
    call: &'c Call<'c>,
}

impl Passes<'_> {
    /// Ready a pass: every task's status cleared.
    pub fn fill(&self) {
        for s in &self.call.statuses {
            *s.lock().unwrap_or_else(PoisonError::into_inner) = None;
        }
    }

    /// The pass's outcome: the first failure in order, Before, each GPU's,
    /// After.
    ///
    /// # Errors
    /// That failure.
    pub fn drain(&self) -> Status {
        for s in &self.call.statuses {
            if let Some(Err(e)) = s.lock().unwrap_or_else(PoisonError::into_inner).take() {
                return Err(e);
            }
        }
        Ok(())
    }
}

/// Emplace the graph's tasks into `into`, each calling `lent` with its
/// stage; its first and last.
fn build(
    into: &mut impl FlowBuilder,
    lent: &Arc<Lent<Stage>>,
    name: &str,
    gpus: usize,
    stages: [&'static str; 3],
) -> (Task, Task) {
    let mut task = |stage: Stage, label: String| {
        let lent = Arc::clone(lent);
        let t = into.emplace(move || {
            lent.call(stage);
        });
        into.task(t).name(label);
        t
    };
    let before = task(Stage::Before, format!("{name}.{}", stages[0]));
    let per_gpu: Vec<_> = (0..gpus)
        .map(|g| task(Stage::Gpu(g), format!("{name}.gpu{g}")))
        .collect();
    let after = task(Stage::After, format!("{name}.{}", stages[2]));
    into.task(before).precede(per_gpu.iter().copied());
    for &t in &per_gpu {
        into.task(t).precede([after]);
    }
    (before, after)
}

impl GpuGraph {
    /// The graph `name` over `gpus` GPUs, its tasks named
    /// `<name>.<stages[0]>`, `<name>.gpu<g>` and `<name>.<stages[2]>`, and
    /// the GPUs' tasks under a scope row `stages[1]`.
    #[must_use]
    pub fn new(name: &str, gpus: usize, stages: [&'static str; 3]) -> Self {
        let lent = Arc::new(Lent::new());
        let mut flow = Taskflow::with_name(name);
        build(&mut flow, &lent, name, gpus, stages);
        Self {
            flow: Arc::new(flow),
            running: Mutex::new(()),
            lent,
            name: name.to_owned(),
            gpus,
            stages,
        }
    }

    /// B2: the graph as a taskflow a caller composes as a module
    /// (`composed_of`), its tasks calling the body [`Self::lend`] lends.
    #[must_use]
    pub fn module(&self) -> Arc<Taskflow> {
        Arc::clone(&self.flow)
    }

    /// B1: the graph's tasks emplaced into `into`, a caller's subflow or
    /// taskflow, each calling the body [`Self::lend`] lends; its first and
    /// last task, for the caller's edges.
    pub fn emplace_into(&self, into: &mut impl FlowBuilder) -> (Task, Task) {
        build(into, &self.lent, &self.name, self.gpus, self.stages)
    }

    /// Lend `body` to the graph's tasks for the span of `run`, under the
    /// caller's step context: Before and After as the caller's own scopes,
    /// each GPU's under the middle row, tagged with its index. A GPU's task
    /// runs only once Before succeeded, After only once every task before
    /// it did. `run` is handed the [`Passes`] that bracket each pass.
    pub fn lend<R>(
        &self,
        body: &(dyn Fn(Stage) -> Status + Sync),
        run: impl FnOnce(&Passes<'_>) -> R,
    ) -> R {
        let call = Call {
            body,
            base: current(),
            middle: Mutex::new(None),
            statuses: (0..self.gpus + 2).map(|_| Mutex::new(None)).collect(),
        };
        let lent = |stage: Stage| self.task(&call, stage);
        self.lent.lend(&lent, || run(&Passes { call: &call }))
    }

    /// Hold the graph for one run: a module target is never run twice at
    /// once.
    pub fn running(&self) -> MutexGuard<'_, ()> {
        self.running.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Run the graph by corun on `executor`, from one of its workers, each
    /// task calling `body` with its [`Stage`] ([`Self::lend`]). The first
    /// failure in order, Before, each GPU's, After; `None`, with nothing
    /// run, off a worker of `executor`.
    pub fn run(
        &self,
        executor: &Executor,
        body: &(dyn Fn(Stage) -> Status + Sync),
    ) -> Option<Status> {
        let _one = self.running();
        self.lend(body, |passes| {
            passes.fill();
            executor.corun(&self.flow).ok()?;
            Some(passes.drain())
        })
    }

    /// One task's work.
    fn task(&self, call: &Call<'_>, stage: Stage) {
        let ok = |i: usize| {
            matches!(
                *call.statuses[i]
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner),
                Some(Ok(()))
            )
        };
        let (index, status) = match stage {
            Stage::Before => {
                let status = with_context(call.base.clone(), || (call.body)(stage));
                if status.is_ok() {
                    let opened = call
                        .base
                        .as_ref()
                        .map(|c| open_row(c, Level::Debug, self.stages[1]));
                    let (nested, row) = opened.map_or((None, None), |(c, r)| (Some(c), Some(r)));
                    *call.middle.lock().unwrap_or_else(PoisonError::into_inner) =
                        Some((nested, row));
                }
                (0, status)
            }
            Stage::Gpu(g) => {
                if !ok(0) {
                    return;
                }
                let nested = (call.middle.lock().unwrap_or_else(PoisonError::into_inner))
                    .as_ref()
                    .and_then(|(c, _)| c.clone());
                (g + 1, on_gpu(nested.as_ref(), g, || (call.body)(stage)))
            }
            Stage::After => {
                let middle = call
                    .middle
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take();
                if let Some((_, Some(row))) = middle {
                    row.close();
                }
                if !(0..=self.gpus).all(ok) {
                    return;
                }
                (
                    self.gpus + 1,
                    with_context(call.base.clone(), || (call.body)(stage)),
                )
            }
        };
        *call.statuses[index]
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(status);
    }
}
