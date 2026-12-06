//! SPIKE: a per-GPU graph, built once for a manager's GPUs and run by
//! corun on the calling step's worker (`.temp/eri_manager_subflow.html`,
//! "Shape A"): `<name>.<before> → <name>.gpu0..N → <name>.<after>`, each a
//! named task, its work a body the call lends ([`Lent`]).

use std::sync::{Arc, Mutex, PoisonError};

use fb_core::error_handling::Status;
use log::Level;
use rustflow::prelude::{Executor, FlowBuilder, Taskflow};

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
    flow: Mutex<Taskflow>,
    lent: Arc<Lent<Stage>>,
    gpus: usize,
    middle: &'static str,
}

/// One run's state, borrowed by the lent body.
struct Call<'a> {
    body: &'a (dyn Fn(Stage) -> Status + Sync),
    base: Option<Context>,
    middle: Mutex<Option<(Option<Context>, Option<Row>)>>,
    /// Before's, each GPU's, After's.
    statuses: Vec<Mutex<Option<Status>>>,
}

impl GpuGraph {
    /// The graph `name` over `gpus` GPUs, its tasks named
    /// `<name>.<stages[0]>`, `<name>.gpu<g>` and `<name>.<stages[2]>`, and
    /// the GPUs' tasks under a scope row `stages[1]`.
    #[must_use]
    pub fn new(name: &str, gpus: usize, stages: [&'static str; 3]) -> Self {
        let lent = Arc::new(Lent::new());
        let mut flow = Taskflow::with_name(name);
        let mut task = |stage: Stage, label: String| {
            let lent = Arc::clone(&lent);
            let t = flow.emplace(move || {
                lent.call(stage);
            });
            flow.task(t).name(label);
            t
        };
        let before = task(Stage::Before, format!("{name}.{}", stages[0]));
        let per_gpu: Vec<_> = (0..gpus)
            .map(|g| task(Stage::Gpu(g), format!("{name}.gpu{g}")))
            .collect();
        let after = task(Stage::After, format!("{name}.{}", stages[2]));
        flow.task(before).precede(per_gpu.iter().copied());
        for &t in &per_gpu {
            flow.task(t).precede([after]);
        }
        Self {
            flow: Mutex::new(flow),
            lent,
            gpus,
            middle: stages[1],
        }
    }

    /// Run the graph by corun on `executor`, from one of its workers, each
    /// task calling `body` with its [`Stage`] under the caller's step
    /// context: Before and After as the caller's own scopes, each GPU's
    /// under the middle row, tagged with its index. A GPU's task runs only
    /// once Before succeeded, After only once every task before it did.
    /// The first failure in order, Before, each GPU's, After; `None`, with
    /// nothing run, off a worker of `executor`.
    pub fn run(
        &self,
        executor: &Executor,
        body: &(dyn Fn(Stage) -> Status + Sync),
    ) -> Option<Status> {
        let call = Call {
            body,
            base: current(),
            middle: Mutex::new(None),
            statuses: (0..self.gpus + 2).map(|_| Mutex::new(None)).collect(),
        };
        let lent = |stage: Stage| self.task(&call, stage);
        let flow = self.flow.lock().unwrap_or_else(PoisonError::into_inner);
        let ran = self.lent.lend(&lent, || executor.corun(&flow));
        drop(flow);
        ran.ok()?;
        let mut first = Ok(());
        for status in call.statuses {
            if let Some(Err(e)) = status.into_inner().unwrap_or_else(PoisonError::into_inner) {
                first = Err(e);
                break;
            }
        }
        Some(first)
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
                        .map(|c| open_row(c, Level::Debug, self.middle));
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
