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

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::budget::{Budget, DeviceBuf, Layout, LockId, ManagerId, PinnedScratch, Span};
use fb_core_gpu::device::{Pending, wwr_blas_operation, wwr_blas_side_mode};
use fb_core_gpu::flow::{Step, StepStreams};

use crate::bus::MainBus;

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
    use super::unpack_lower_in_place;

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
