//! Refuses a held set whose fields are not the uniform fixed walk's lengths, and plans the walk's step.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::widest;
use fb_core_gpu::device::{GpuResources, syevd_lwork};

use super::super::held::{Held, HeldField};
use super::super::uniform::uniform_adjoint_plan;
use crate::class::{Batch, Class, shares, sizes};
use crate::integrals::Counts;

/// Whether `held` is a fixed walk's of `roots` states stacked to `big`
/// over `total` tuples: its kept count and each field's length, ȳ's none
/// where the rows are `given`.
///
/// # Errors
/// A kept count of none or past `big`, and the first field of another
/// length, named.
pub(super) fn check_held<B: HeldField>(
    class: Class,
    counts: &Counts,
    roots: usize,
    big: usize,
    total: usize,
    held: &Held<B>,
    given: bool,
) -> Status {
    let m = held.lambda.len();
    let rows = if given {
        0
    } else {
        roots * shares(class) * total * m
    };
    let span = if m < big { (big * big, big) } else { (0, 0) };
    let want = [
        ("U", held.u.doubles(), big * m),
        ("V", held.v.doubles(), span.0),
        ("σ", held.sigma.len(), span.1),
        ("ȳ", held.y_bar.host().len(), rows),
        ("M", held.m.doubles(), m * m),
        ("M_Δ", held.m_delta.doubles(), m * m),
        ("the core bar", held.core_bar.len(), counts.core),
        ("the virtual bar", held.virt_bar.len(), counts.virt),
        ("H̄′", held.h_frame.len(), roots * roots),
    ];
    if m == 0 || m > big {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} uniform fixed walk: {m} kept modes of {big}"
        )));
    }
    if let Some((what, got, len)) = want.iter().find(|(_, got, len)| got != len) {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} uniform fixed walk: {what} is {got} doubles, not {len}"
        )));
    }
    Ok(())
}

/// The walk's step: the batch asked for, or the widest whose plan fits
/// `scratch` doubles on the device and `host_len` in the host end.
///
/// # Errors
/// The workspace query's failure, the plan's refusal, and a scratch or
/// a host end under the plan's.
pub(super) fn walk_plan(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    roots: usize,
    batch: Batch,
    scratch: usize,
    host_len: usize,
) -> Result<usize> {
    let (d, extent) = sizes(class, counts);
    let big = roots * d;
    let lwork = syevd_lwork(1..=big, |k| gpu.syevd_lwork(k))?;
    let plan_at = |w: usize| uniform_adjoint_plan(class, counts, roots, w, lwork);
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => {
            let widths: Vec<usize> = (1..=extent.max(1)).collect();
            let bytes = |x: usize| x.saturating_mul(size_of::<f64>());
            let room = (bytes(scratch) as u64, bytes(host_len) as u64);
            widest(&widths, room, |w| {
                plan_at(w).map_or((usize::MAX, usize::MAX), |p| {
                    (bytes(p.device), bytes(p.pinned))
                })
            })
            .unwrap_or(1)
        }
    };
    let plan = plan_at(width)?;
    if scratch < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 PC {class:?} uniform reverse: its scratch is {} doubles and its host end {}, \
             under the {} and {} it takes",
            scratch, host_len, plan.device, plan.pinned
        )));
    }
    Ok(plan.step)
}
