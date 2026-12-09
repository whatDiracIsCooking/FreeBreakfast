//! An all-GPU step's inner work: one named child of the run's executor per
//! GPU, joined before it returns (`docs/programming_model.md`, "CPU
//! workers").

use fb_core::error_handling::Result;

use crate::flow::scope::{current, on_gpu};

/// Run `per_gpu` once per item of `gpus` (one per GPU of the step, gpu0
/// first: its guards from [`Held::all_gpus`](crate::flow::Held::all_gpus), or
/// what the step pairs with them). When there is more than one, a scope is
/// opened on the step's executor, every GPU but gpu0 a child of it named
/// `<step>: gpu<i>` in its observers and its trace, and gpu0's call runs on
/// the caller once those are queued; then join: whoever fans out, joins.
/// While it waits for the rest the caller's worker coruns, so it may run
/// another ready task on its own stack. Each child makes its own device
/// current, as every
/// `GpuResources` and `Stream` call does for itself. The results in GPU
/// order, or the first error in GPU order; a child's panic is resumed on
/// the caller's thread once every child is joined.
///
/// Off a worker of the step's executor, or on a thread with no step context
/// (a test calling it directly), there is no scope to open: the GPUs run
/// one after another on the caller, in GPU order.
///
/// Each call of `per_gpu` runs under the caller's step context, its scopes
/// children of the scope open at the call, each tagged with its item's
/// index in `gpus` ([`ScopeTime::gpu`](crate::flow::ScopeTime::gpu)), on
/// one GPU as on several.
///
/// ```
/// let squares = fb_core_gpu::flow::fan_out(vec![1, 2, 3], |x| Ok(x * x)).unwrap();
/// assert_eq!(squares, [1, 4, 9]);
/// ```
///
/// # Errors
/// The first GPU's failure, in GPU order.
pub fn fan_out<C: Send, R: Send>(
    gpus: Vec<C>,
    per_gpu: impl Fn(C) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    let context = current();
    let context = context.as_ref();
    let n = gpus.len();
    let per_gpu = &per_gpu;
    let run = move |(i, gpu): (usize, C)| on_gpu(context, i, || per_gpu(gpu));
    let mut items = gpus.into_iter().enumerate();
    if let Some(context) = context.filter(|_| n > 1) {
        let mut results: Vec<Option<Result<R>>> = (0..n).map(|_| None).collect();
        let step = context.step();
        let spawned = context.executor().scope(|scope| {
            let mut pairs = items.by_ref().zip(results.iter_mut());
            // gpu0's body runs here, on the caller, after the other GPUs'
            // children are queued: the caller blocks in gpu0's device waits
            // rather than corunning, and the scope's join waits only for
            // what is left of the rest.
            let first = pairs.next();
            for (item, result) in pairs {
                let name = format!("{step}: gpu{}", item.0);
                scope.spawn_named(name, move || *result = Some(run(item)));
            }
            if let Some((item, result)) = first {
                *result = Some(run(item));
            }
        });
        // Off a worker the scope declines before its closure runs, so
        // every item is left for the caller below.
        if spawned.is_ok() {
            // INVARIANT: the scope returned, so every child ran to its end:
            // a child's panic would have been resumed above.
            return results.into_iter().flatten().collect();
        }
    }
    items.map(run).collect()
}
