//! SPIKE: an all-GPU pass with stages, broadcast → per GPU → reduce, as a
//! rustflow scoped graph built on the step's executor each call
//! ([`fan_out_staged`]); the graph spike of the refactor's milestone 4.

use std::sync::Mutex;

use fb_core::error_handling::Status;
use rustflow::Task;

use crate::flow::locked;
use crate::flow::scope::{Stage, current, on_gpu, with_context};

/// Run a pass of three stages over `gpus` (one per GPU of the step, gpu0
/// first), each item behind a mutex of its own: `before` with every item,
/// then `per_gpu` once per item, then `after` with every item and the
/// middle stage, `middle`, still open, for it to end
/// ([`Stage::end`]). On a worker of the step's executor over two GPUs or
/// more it is a scoped graph built for the call, `<step>: <first>` →
/// `<step>: gpu<i>` → `<step>: <last>` by the names in `stages`, its
/// tasks borrowing the caller's frame, run by corun before it returns;
/// otherwise the stages run in that order on the caller. Each stage
/// runs under the caller's step context: `before`'s and `after`'s scopes
/// children of the scope open at the call, each GPU's children of the
/// middle stage's row, tagged with its index. A stage that failed skips
/// the ones after it.
///
/// ```
/// use fb_core_gpu::flow::fan_out_staged;
///
/// let mut seen = Vec::new();
/// fan_out_staged(
///     ["broadcast", "contract", "reduce"],
///     vec![1, 2, 3],
///     |all| {
///         all.iter_mut().for_each(|x| **x *= 10);
///         Ok(())
///     },
///     |x| {
///         *x += 1;
///         Ok(())
///     },
///     |all, middle| {
///         middle.end([])?;
///         seen.extend(all.iter().map(|x| **x));
///         Ok(())
///     },
/// )
/// .unwrap();
/// assert_eq!(seen, [11, 21, 31]);
/// ```
///
/// # Errors
/// `before`'s, else the first GPU's in GPU order, else `after`'s.
pub fn fan_out_staged<G: Send>(
    stages: [&'static str; 3],
    gpus: Vec<G>,
    mut before: impl FnMut(&mut [&mut G]) -> Status + Send,
    per_gpu: impl Fn(&mut G) -> Status + Sync,
    mut after: impl FnMut(&mut [&mut G], Stage) -> Status + Send,
) -> Status {
    let context = current();
    let context = context.as_ref();
    let n = gpus.len();
    let cells: Vec<Mutex<G>> = gpus.into_iter().map(Mutex::new).collect();
    let cells = &cells[..];
    // The middle stage, opened by `before`'s task once it succeeded: its
    // being there is what lets the GPUs' tasks and `after`'s run.
    let middle: Mutex<Option<Stage>> = Mutex::new(None);
    let middle = &middle;
    let outcomes: Vec<Mutex<Status>> = (0..n).map(|_| Mutex::new(Ok(()))).collect();
    let outcomes = &outcomes[..];
    let (mut first, mut last): (Status, Status) = (Ok(()), Ok(()));
    let per_gpu = &per_gpu;

    let mut before_task = || {
        let mut guards: Vec<_> = cells.iter().map(locked).collect();
        let mut all: Vec<&mut G> = guards.iter_mut().map(|g| &mut **g).collect();
        first = with_context(context.cloned(), || before(&mut all));
        if first.is_ok() {
            *locked(middle) = Some(Stage::open(context, stages[1]));
        }
    };
    let mut gpu_tasks: Vec<_> = (0..n)
        .map(|i| {
            move || {
                let Some(nested) = locked(middle).as_ref().map(Stage::context) else {
                    return;
                };
                let mut item = locked(&cells[i]);
                let done = on_gpu(nested.as_ref(), i, || per_gpu(&mut item));
                *locked(&outcomes[i]) = done;
            }
        })
        .collect();
    let mut after_task = || {
        let Some(stage) = locked(middle).take() else {
            return;
        };
        if outcomes.iter().any(|o| locked(o).is_err()) {
            return;
        }
        let mut guards: Vec<_> = cells.iter().map(locked).collect();
        let mut all: Vec<&mut G> = guards.iter_mut().map(|g| &mut **g).collect();
        last = with_context(context.cloned(), || after(&mut all, stage));
    };

    let graphed = context.filter(|_| n > 1).is_some_and(|c| {
        let step = c.step();
        c.executor()
            .scope_graph(|g| {
                let b = g.emplace(&mut before_task);
                g.name(b, format!("{step}: {}", stages[0]));
                let each: Vec<Task> = (gpu_tasks.iter_mut().enumerate())
                    .map(|(i, task)| {
                        let t = g.emplace(task);
                        g.name(t, format!("{step}: gpu{i}"));
                        t
                    })
                    .collect();
                let a = g.emplace(&mut after_task);
                g.name(a, format!("{step}: {}", stages[2]));
                g.precede(b, each.iter().copied());
                g.succeed(a, each.iter().copied());
            })
            .is_ok()
    });
    if !graphed {
        // Off a worker the graph declines before its builder runs, so
        // every stage is left for the caller, in order.
        before_task();
        gpu_tasks.iter_mut().for_each(|t| t());
        after_task();
    }
    drop(gpu_tasks);
    first?;
    for outcome in outcomes {
        std::mem::replace(&mut *locked(outcome), Ok(()))?;
    }
    last
}
