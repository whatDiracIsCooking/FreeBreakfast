//! An all-GPU step's inner work: one scoped thread per GPU, joined before
//! it returns. The one place the step layer spawns
//! (`docs/programming_model.md`, "CPU workers").

use fb_core::error_handling::Result;

use crate::flow::scope::{current, on_gpu};

/// Run `per_gpu` once per item of `gpus` (one per GPU of the step, gpu0
/// first: its guards from [`Held::all_gpus`](crate::flow::Held::all_gpus), or
/// what the step pairs with them), each on a scoped thread of its own when
/// there is more than one, and join: whoever fans out, joins. Each thread
/// makes its own device current, as every `GpuResources` and `Stream`
/// call does for itself. The results in GPU order, or the first error in
/// GPU order; a thread's panic is resumed on the caller's.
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
#[allow(
    clippy::missing_panics_doc,
    reason = "spike: the two expects are invariants of Runtime::scope's join"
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
    // SPIKE: on the executor, by corun, when this thread runs a step task;
    // otherwise (a test's own thread, budget mode, a fan-out's child) one
    // scoped thread per GPU, as before.
    let per_gpu = &per_gpu;
    if !crate::device::corun::has_current() {
        #[allow(
            clippy::disallowed_methods,
            reason = "an all-GPU step's fan-out off the executor: one scoped thread per GPU, joined before it returns (docs/programming_model.md, \"CPU workers\")"
        )]
        return std::thread::scope(|scope| {
            let threads: Vec<_> = gpus
                .into_iter()
                .enumerate()
                .map(|(i, gpu)| scope.spawn(move || on_gpu(context, i, || per_gpu(gpu))))
                .collect();
            let joined: Vec<Result<R>> = threads
                .into_iter()
                .map(|t| {
                    t.join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                })
                .collect();
            joined.into_iter().collect()
        });
    }
    let n = gpus.len();
    let slots = crate::device::corun::on_current(|rt| {
        let mut slots: Vec<Option<Result<R>>> = (0..n).map(|_| None).collect();
        rt.scope(|scope| {
            for ((i, gpu), slot) in gpus.into_iter().enumerate().zip(slots.iter_mut()) {
                scope.spawn(move || {
                    *slot = Some(crate::device::corun::without_runtime(|| {
                        on_gpu(context, i, || per_gpu(gpu))
                    }));
                });
            }
        });
        slots
    })
    // INVARIANT: `has_current` said this thread has one, and nothing
    // between took it.
    .expect("the thread's runtime");
    slots
        .into_iter()
        // INVARIANT: `Runtime::scope` joined every child, and a child
        // that panicked was resumed on this thread inside it.
        .map(|slot| slot.expect("every child of the scope ran"))
        .collect()
}
