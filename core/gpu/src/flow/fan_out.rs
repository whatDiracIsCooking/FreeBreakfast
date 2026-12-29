//! An all-GPU step's inner work: one scoped thread per GPU, joined before
//! it returns. The one place the step layer spawns
//! (`docs/programming_model.md`, "CPU workers").

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};

use crate::budget::{AllocationRecord, fold, watched};
use crate::flow::scope::{current, on_gpu};

/// Run `per_gpu` once per item of `gpus`, each on a scoped thread of its
/// own when there is more than one, and join: whoever fans out, joins.
///
/// The items are one per GPU of the step, gpu0
/// first: its guards from [`Held::all_gpus`](crate::flow::Held::all_gpus), or
/// what the step pairs with them. A thread is
/// named `gpu{i}` after its item's index, and makes its own device current,
/// as every `GpuResources` and `Stream` call does for itself. A thread's
/// panic is resumed on the caller's once every thread has finished.
///
/// Each call of `per_gpu` runs under the caller's step context, its scopes
/// children of the scope open at the call, each tagged with its item's
/// index in `gpus` ([`ScopeTime::gpu`](crate::flow::ScopeTime::gpu)), and,
/// when the caller is inside an [`AllocationRecord::watch`], watched by it,
/// on one GPU as on several.
///
/// ```
/// let squares = fb_core_gpu::flow::fan_out(vec![1, 2, 3], |x| Ok(x * x)).unwrap();
/// assert_eq!(squares, [1, 4, 9]);
/// ```
///
/// # Errors
/// The first GPU's failure, in GPU order; `Io` if a GPU's thread
/// could not be spawned, once the threads spawned before it have joined.
#[debug_requires(!gpus.is_empty(), "a step has at least one GPU")]
#[debug_ensures(
    ret.as_ref().ok().is_none_or(|r| r.len() == old(gpus.len())),
    "one result per GPU, in GPU order"
)]
pub fn fan_out<C: Send, R: Send>(
    gpus: Vec<C>,
    per_gpu: impl Fn(C) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    let context = current();
    let context = context.as_ref();
    if gpus.len() <= 1 {
        return gpus
            .into_iter()
            .enumerate()
            .map(|(i, gpu)| on_gpu(context, i, || per_gpu(gpu)))
            .collect();
    }
    // The caller's watch, carried to each thread: what a thread made is
    // folded into it once that thread is joined.
    let watch = watched();
    #[expect(
        clippy::disallowed_methods,
        reason = "an all-GPU step's fan-out: one scoped thread per GPU, joined before it returns (docs/programming_model.md, \"CPU workers\")"
    )]
    std::thread::scope(|scope| {
        let per_gpu = &per_gpu;
        let mut threads = Vec::with_capacity(gpus.len());
        let mut unspawned = None;
        for (i, gpu) in gpus.into_iter().enumerate() {
            let work = move || {
                on_gpu(context, i, || {
                    if watch {
                        AllocationRecord::watch(|| per_gpu(gpu))
                    } else {
                        (per_gpu(gpu), None)
                    }
                })
            };
            match std::thread::Builder::new()
                .name(format!("gpu{i}"))
                .spawn_scoped(scope, work)
            {
                Ok(thread) => threads.push(thread),
                Err(e) => {
                    unspawned = Some(Error::io(format!(
                        "gpu{i}'s fan-out thread could not be spawned: {e}"
                    )));
                    break;
                }
            }
        }
        let mut joined = Vec::with_capacity(threads.len());
        for thread in threads {
            let (result, largest) = thread
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            if let Some(largest) = largest {
                fold(largest);
            }
            joined.push(result);
        }
        let results: Result<Vec<R>> = joined.into_iter().collect();
        match unspawned {
            Some(error) => results.and(Err(error)),
            None => results,
        }
    })
}
