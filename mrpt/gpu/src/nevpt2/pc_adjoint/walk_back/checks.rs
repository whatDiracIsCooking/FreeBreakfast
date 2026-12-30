//! Refuses a walk its arguments cannot run and sizes its batch.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::widest;
use fb_core_gpu::device::{GpuResources, syevd_lwork};

use super::super::held::{Held, HeldField};
use super::super::one_class::Ket;
use super::super::plan::{Plan, reverse_plan};
use crate::class::{Batch, Class, sizes, tuples};
use crate::integrals::Counts;

/// The refusal of seeds not matched by `bars` bar sets, `lambdas` Λ
/// targets and each bra's weights, of a `fixed` or reported walk at more
/// than one seed, and of rows a batch at a time (`batched`) at a walk
/// not fixed.
pub(super) fn refuse_walk(
    class: Class,
    ket: &Ket<'_, '_>,
    bars: usize,
    lambdas: usize,
    fixed: bool,
    report: bool,
    batched: bool,
) -> Status {
    let k = ket.weights.len();
    if k == 0
        || bars != k
        || lambdas != k
        || ket.bras.iter().any(|b| b.weights.len() != k)
        || (k > 1 && (fixed || report))
        || (batched && !fixed)
    {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} reverse: {k} seeds take as many bar sets, Λ targets and weights \
             a bra, and are given {bars} and {lambdas}; a fixed or reported walk is one seed's, \
             and rows a batch at a time a fixed walk's",
        )));
    }
    Ok(())
}

/// The refusal of a held set `h` that does not fit the class, its
/// matrices of `mats` doubles, or whose bras' ȳ is not `nbra` bras' rows
/// when they are not `given` a batch at a time.
pub(super) fn refuse_held<B: HeldField>(
    class: Class,
    counts: &Counts,
    h: &Held<B>,
    mats: Option<usize>,
    nbra: usize,
    given: bool,
) -> Status {
    let extent = sizes(class, counts).1;
    h.fits(class, counts, mats, (nbra, given))?;
    let rows = tuples(class, counts, extent) * h.lambda.len();
    if nbra > 0 && !given && h.ys_bar.host().len() != nbra * rows {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} fixed walk: the bras' ȳ is {} doubles, not {nbra} bras' {rows}",
            h.ys_bar.host().len()
        )));
    }
    Ok(())
}

/// The walk's plan at `batch`: its width given, or the widest whose plan
/// fits `scratch` doubles and `host_len` of the host end; refused where
/// the two are under what it takes.
pub(super) fn batch_plan(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    ket: &Ket<'_, '_>,
    batch: Batch,
    scratch: usize,
    host_len: usize,
) -> Result<Plan> {
    let (d, extent) = sizes(class, counts);
    let (nbra, k) = (ket.bras.len(), ket.weights.len());
    let lwork = syevd_lwork(1..=d, |k| gpu.syevd_lwork(k))?;
    // The widest batch whose plan fits the scratch and the host end.
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => {
            let least = reverse_plan(class, counts, 1, lwork, nbra, k)?;
            let widths: Vec<usize> = (1..=extent.max(1)).collect();
            let bytes = |x: usize| x.saturating_mul(size_of::<f64>());
            let room = (bytes(scratch) as u64, bytes(host_len) as u64);
            widest(&widths, room, |w| {
                reverse_plan(class, counts, w, lwork, nbra, k)
                    .map_or((usize::MAX, usize::MAX), |p| {
                        (bytes(p.device), bytes(p.pinned))
                    })
            })
            .ok_or_else(|| {
                Error::config(format!(
                    "nevpt2 PC {class:?} reverse: a batch of one row takes {} doubles of scratch \
                     and {} of its host end, and the budget holds {scratch} and {host_len}",
                    least.device, least.pinned,
                ))
            })?
        }
    };
    let plan = reverse_plan(class, counts, width, lwork, nbra, k)?;
    if scratch < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} reverse: its scratch is {scratch} doubles and its host end \
             {host_len}, under the {} and {} it takes",
            plan.device, plan.pinned
        )));
    }
    Ok(plan)
}
