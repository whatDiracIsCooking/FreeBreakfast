//! The steps, each in its crudest form. They and the bus are one crate, so
//! the bus names every `Output` and a step's writes are private to its
//! module.

/// A loop's turn read: the downloads' joined `Pending` synced, after the
/// turn's last enqueue; the host copies, or the sync's failure.
macro_rules! turn_read {
    ($e:expr) => {{
        #[allow(
            clippy::disallowed_methods,
            reason = "a loop deciding on the host reads its turn's results through their downloads' joined `Pending`, after the turn's last enqueue (docs/gpu_layer.md, \"The v0.0.4 runtime\")"
        )]
        let host = $e.sync();
        host
    }};
}

/// A solver's flag read: its download's `Pending` (joined with the
/// results the flag vouches for) synced, after the step's last enqueue,
/// which waits for no part of the step still to come; the host copies, or
/// the sync's failure.
macro_rules! solver_flag {
    ($e:expr) => {{
        #[allow(
            clippy::disallowed_methods,
            reason = "a step reading a solver's flag after its last enqueue (docs/gpu_layer.md, \"The v0.0.4 runtime\")"
        )]
        let host = $e.sync();
        host
    }};
}

pub mod core_hamiltonian;
mod diis;
pub mod eri;
pub mod guess;
pub mod localization;
pub mod metric;
pub mod orthogonalizer;
pub mod overlap;
mod roothaan;
pub mod scf;
mod scf_open;

use std::path::Path;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::budget::{
    Budget, DeviceBuf, HeapSlab, Layout, LockId, ManagerId, PinnedScratch, Span,
};
use fb_core_gpu::device::{Pending, wwr_blas_operation, wwr_blas_side_mode};
use fb_core_gpu::flow::{Bus, Plan, Step, StepStreams};
use serde_json::Value;

use crate::bus::{Calculation, MainBus, Shared};

/// The privileged GPU.
pub(crate) const GPU0: usize = 0;

/// BLAS's untransposed operand.
pub(crate) const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
/// BLAS's transposed operand.
pub(crate) const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
/// `dgmm`'s diagonal on the left: `diag(x) A`.
pub(crate) const LEFT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
/// `dgmm`'s diagonal on the right: `A diag(x)`.
pub(crate) const RIGHT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_RIGHT;

/// Step `S`'s table of the config, named as the step is.
///
/// # Errors
/// `InvalidConfig` when the config has no such table.
pub(crate) fn table<S: Step<MainBus>, T>(table: Option<&T>) -> Result<&T> {
    table.ok_or_else(|| Error::config(format!("the {} step runs with [{}]", S::NAME, S::NAME)))
}

/// `[eri]`'s aux basis, which step `S` reads.
///
/// # Errors
/// `InvalidConfig` when the config has no `[eri]`.
pub(crate) fn aux_basis<S: Step<MainBus>>(shared: &Shared) -> Result<&BasisSet> {
    shared
        .aux
        .as_ref()
        .ok_or_else(|| Error::config(format!("the {} step runs with [eri]'s aux basis", S::NAME)))
}

/// What a step says about itself after execute mode and the products it
/// writes, beside its `Output`: each a function of the `Output` and
/// [`Shared`], reached through the step's row of [`REPORTS`]. The default
/// says nothing and writes nothing.
pub(crate) trait Report: Step<MainBus> {
    /// The step, for [`Plan::output`].
    const STEP: Self;

    /// Its lines, which the binary prints after the run's times.
    fn lines(_out: &Self::Output, _shared: &Shared) -> Vec<String> {
        Vec::new()
    }

    /// Its products, into `dir`.
    ///
    /// # Errors
    /// `Io`, naming the file that cannot be written.
    fn write(_out: &Self::Output, _shared: &Shared, _dir: &Path) -> Status {
        Ok(())
    }

    /// Its entries in `timing.json`'s object.
    fn timing(_out: &Self::Output, _shared: &Shared, _timing: &mut Value) {}
}

/// A row of [`REPORTS`]: a step's name and its [`Report`] over the plan.
pub(crate) struct Reporter {
    name: &'static str,
    /// [`Report::lines`].
    pub(crate) lines: fn(&Plan<MainBus>) -> Vec<String>,
    /// [`Report::write`].
    pub(crate) write: fn(&Plan<MainBus>, &Path) -> Status,
    /// [`Report::timing`].
    pub(crate) timing: fn(&Plan<MainBus>, &mut Value),
}

impl Reporter {
    /// The row of step `S`.
    const fn of<S: Report>() -> Reporter {
        Reporter {
            name: S::NAME,
            lines: lines_of::<S>,
            write: write_of::<S>,
            timing: timing_of::<S>,
        }
    }
}

/// [`Report::lines`] of `S`'s `Output` in `plan`.
fn lines_of<S: Report>(plan: &Plan<MainBus>) -> Vec<String> {
    S::lines(&plan.output(S::STEP), plan.bus().shared())
}

/// [`Report::write`] of `S`'s `Output` in `plan`.
fn write_of<S: Report>(plan: &Plan<MainBus>, dir: &Path) -> Status {
    S::write(&plan.output(S::STEP), plan.bus().shared(), dir)
}

/// [`Report::timing`] of `S`'s `Output` in `plan`.
fn timing_of<S: Report>(plan: &Plan<MainBus>, timing: &mut Value) {
    S::timing(&plan.output(S::STEP), plan.bus().shared(), timing);
}

/// The steps that say something or write something: a step's row here
/// is all [`Run::report`](crate::Run::report) and
/// [`Run::write`](crate::Run::write) know of it.
static REPORTS: [Reporter; 5] = [
    Reporter::of::<overlap::OverlapStep>(),
    Reporter::of::<guess::GuessStep>(),
    Reporter::of::<eri::EriStep>(),
    Reporter::of::<scf::ScfStep>(),
    Reporter::of::<localization::LocalizationStep>(),
];

/// The rows of [`REPORTS`] of the steps in `plan`, in the DAG's order.
pub(crate) fn reporters(plan: &Plan<MainBus>) -> impl Iterator<Item = &'static Reporter> {
    plan.edges()
        .into_iter()
        .filter_map(|(name, _)| REPORTS.iter().find(|r| r.name == name))
}

/// The host copy of a host step's product, `len` doubles on the heap, for
/// the calculation that is step `S` alone and writes that product
/// (`calculation = "overlap"` S, `"guess"` its density); `None` for any
/// other. The one place a host copy is decided: the step's
/// [`Report::write`] writes the copy when there is one.
pub(crate) fn host_copy<S: Step<MainBus>>(
    shared: &Shared,
    budget: &Budget<'_>,
    len: usize,
) -> Option<HeapSlab<f64>> {
    let alone = match shared.config.calculation {
        Some(Calculation::Overlap) => overlap::OverlapStep::NAME,
        Some(Calculation::Guess) => guess::GuessStep::NAME,
        _ => return None,
    };
    (alone == S::NAME).then(|| budget.heap(len))
}

/// The locks of a step that reaches the ERI manager on every GPU: the
/// manager's and every GPU's; the wrapper takes them in rank order.
pub(crate) fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

/// syevd's work buffer for a step's eigensolves at `orders`, in doubles:
/// the largest of `query` at each, asked in turn, so one work buffer
/// serves them all. `mem_budget` asks through
/// [`Shared::syevd_lwork`](crate::bus::Shared::syevd_lwork) and `run`
/// through gpu0's handle, at the same orders: the cards of a run are alike.
///
/// # Errors
/// A query's failure.
pub(crate) fn syevd_lwork(
    orders: impl IntoIterator<Item = usize>,
    mut query: impl FnMut(usize) -> Result<usize>,
) -> Result<usize> {
    orders
        .into_iter()
        .try_fold(0, |lwork, n| Ok(lwork.max(query(n)?)))
}

/// A host step's staging, one layout for `mem_budget`'s declaration and
/// `run`'s carving: `len` doubles, at least the `n × n` matrix it uploads,
/// whose packed triangle the host integrals write at its front.
pub(crate) fn staging(len: usize) -> (Layout, Span<f64>) {
    let mut l = Layout::new();
    let span = l.span(len);
    (l, span)
}

/// The packed lower triangle at the front of `full` (`(p, q)`, `q <= p`,
/// at `p (p + 1) / 2 + q`) written out over it as the full symmetric
/// `n × n` matrix, in place.
#[debug_requires(le!(n * n, full.len()), "full holds the n × n matrix")]
pub(crate) fn unpack_lower_in_place(n: usize, full: &mut [f64]) {
    // Row p of the triangle moves from p (p + 1) / 2 to n p, the last row
    // first: its new place is at or past its old one and past every
    // earlier row's old place, so each row moves before it is overwritten.
    for p in (0..n).rev() {
        let from = p * (p + 1) / 2;
        full.copy_within(from..=from + p, n * p);
    }
    for p in 0..n {
        for q in 0..p {
            full[q * n + p] = full[p * n + q];
        }
    }
}

/// A host step's copies: its staged bytes into `dsts[gpu]` on each `gpu`
/// in turn, on the step's stream there, under one [`Pending`]: the first is
/// an upload, each later one joins it ([`Pending::and_upload`]), so one
/// staging serves every GPU. The `Pending` is dropped: the staged bytes are a
/// tenant of the step's lease, carved until the lease drops after the
/// wrapper's step-end sync, so its leak costs nothing. On a host-backed
/// plan, with no device behind the GPUs, the bytes go straight into each
/// buffer's host memory.
///
/// # Errors
/// An enqueue's failure; `InvalidConfig` for a GPU the step has no stream
/// on whose buffer is not host-backed, or one with no stream after one
/// with a stream.
pub(crate) fn upload(
    streams: &StepStreams,
    dsts: &mut [DeviceBuf<f64>],
    staged: PinnedScratch<'_, f64>,
) -> Status {
    // The staged tenant while no copy holds it, then the copies' `Pending`.
    let mut held: std::result::Result<Pending<'_, PinnedScratch<'_, f64>>, PinnedScratch<'_, f64>> =
        Err(staged);
    for (gpu, dst) in dsts.iter_mut().enumerate() {
        let stream = streams
            .gpus()
            .iter()
            .find(|g| g.gpu() == gpu)
            .and_then(|g| g.streams().first());
        held = match (stream, held) {
            (Some(stream), Err(staged)) => Ok(stream.stream().upload(dst, staged)?),
            (Some(stream), Ok(copy)) => Ok(copy.and_upload(stream, dst)?),
            (None, Err(staged)) => match dst.host() {
                Some(host) => {
                    let n = host.len().min(staged.len());
                    host[..n].copy_from_slice(&staged[..n]);
                    Err(staged)
                }
                None => {
                    return Err(Error::config(format!(
                        "a host step uploads to gpu {gpu}, which it has no stream on"
                    )));
                }
            },
            (None, Ok(_)) => {
                return Err(Error::config(format!(
                    "a host step uploads to gpu {gpu}, which it has no stream on, after a GPU it has one on"
                )));
            }
        };
    }
    drop(held);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{REPORTS, unpack_lower_in_place};

    /// Every step that implements [`Report`](super::Report) has its row in
    /// [`REPORTS`], read off the sources: a step without one says nothing
    /// and writes nothing, and nothing else would notice.
    #[test]
    fn every_report_has_a_row() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/steps");
        let module = std::fs::read_to_string(dir.join("mod.rs")).expect("mod.rs reads");
        let rows = &module[module.find("static REPORTS").expect("REPORTS is in mod.rs")..];
        let rows = &rows[..rows.find("];").expect("REPORTS ends")];
        let mut impls = 0;
        for file in std::fs::read_dir(&dir).expect("the steps' directory reads") {
            let path = file.expect("an entry reads").path();
            let source = std::fs::read_to_string(&path).expect("a step's source reads");
            for step in source
                .lines()
                .filter_map(|l| l.strip_prefix("impl Report for "))
            {
                let step = step.trim_end_matches(" {");
                assert!(
                    rows.contains(&format!("::{step}>()")),
                    "{step} implements Report in {} but has no row in REPORTS",
                    path.display()
                );
                impls += 1;
            }
        }
        assert_eq!(impls, REPORTS.len(), "one row per Report");
    }

    /// The triangle at the front, written out in place, is the symmetric
    /// matrix element for element, for every order through 9, and with a
    /// tail past `n²`, which is left alone.
    #[test]
    #[allow(
        clippy::disallowed_macros,
        reason = "a test's matrices, outside any step's run"
    )]
    fn the_triangle_unpacks_in_place() {
        let entry = |p: usize, q: usize| (p.max(q) * 100 + p.min(q)) as f64;
        for n in 0..10 {
            let mut full = vec![-1.0; n * n + 3];
            let mut at = 0;
            for p in 0..n {
                for q in 0..=p {
                    full[at] = entry(p, q);
                    at += 1;
                }
            }
            unpack_lower_in_place(n, &mut full);
            for p in 0..n {
                for q in 0..n {
                    assert_eq!(full[p * n + q], entry(p, q), "n {n}, ({p}, {q})");
                }
            }
            assert_eq!(full[n * n..], [-1.0; 3], "n {n}: the tail");
        }
    }
}
