//! The conventional ERI's disk path (`docs/step_files.md`, "The
//! conventional slabs' layout"; `docs/conventional_eri.md`, "What it
//! holds"): with `[eri] write` or `load` each slab is whole on the host,
//! its resident rows too, so the step writes `g.npy` and `x.npy` from the
//! packed rows as they are, and a load reads them there and uploads each
//! GPU's resident rows from them.

use std::sync::{PoisonError, RwLockReadGuard};

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceBuf, HeapSlab, Lease};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{GpuStreams, StepStreams, fan_out};

use super::pidx;
use super::rows::{GpuRows, rectangle};
use super::{ConventionalManager, Slab};
use crate::df_eri::{GpuState, Regions};

impl ConventionalManager {
    /// `slab`'s packed rows on the host, behind the read half of its lock:
    /// `n_pp (n_pp + 1) / 2` doubles, row `r`'s `r + 1` elements at
    /// `r (r + 1) / 2`, the bytes `g.npy` or `x.npy` holds. `None` for a
    /// slab it does not hold, and whenever it was made without its slabs
    /// whole, whose host rows lack the resident ones.
    #[must_use]
    pub fn host(&self, slab: Slab) -> Option<RwLockReadGuard<'_, HeapSlab<f64>>> {
        let home = self.slabs.iter().find(|h| h.slab == slab)?;
        self.whole
            .then(|| home.host.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// Each slab it holds read by `read` into its packed rows on the host
    /// instead of built, then, with `[eri] mem_per_gpu` unset, each GPU's
    /// remainder taken from `scratch` for its resident rows as the first
    /// build takes it, and each GPU's resident rows of it uploaded from
    /// them into their rectangles, on the first stream of each GPU of
    /// `streams`, through the ERI buffer's pinned staging.
    ///
    /// # The whole slabs
    ///
    /// Made with its slabs whole ([`Self::new`]'s `whole`, for `[eri]
    /// write` or `load`), the manager holds every row of each slab on the
    /// host as well as the resident ones on the GPUs: the build downloads
    /// the resident rows into their places once it has built them, and a
    /// load uploads them from there. Both leave one state, each GPU's
    /// resident rows the same doubles as their places on the host, so a
    /// pass after a load reads what it read after the build that wrote the
    /// file, and gives the same J and K. Nothing is built, so
    /// [`Self::dropped`] stays zero.
    ///
    /// # Errors
    /// `read`'s; a copy's failure.
    #[debug_requires(self.whole, "the manager was made with its slabs whole")]
    #[debug_requires(eq!(streams.gpus().len(), self.rows.len()), "the GPUs it was made on")]
    pub fn load(
        &mut self,
        streams: &StepStreams,
        scratch: &Lease<'_>,
        mut read: impl FnMut(Slab, &mut [f64]) -> Status,
    ) -> Status {
        for home in &mut self.slabs {
            let host = home.host.get_mut().unwrap_or_else(PoisonError::into_inner);
            read(home.slab, &mut host[..])?;
        }
        if self.claimed {
            self.take_remainders(scratch);
        }
        self.copy_resident(streams, false)
    }

    /// Each GPU's resident rows of each slab and their places in the
    /// slab's packed rows on the host: downloaded into them when `down`,
    /// uploaded from them otherwise, every GPU at once.
    ///
    /// # Errors
    /// A copy's failure.
    pub(super) fn copy_resident(&mut self, streams: &StepStreams, down: bool) -> Status {
        // Each GPU's resident rows of each slab, and their packed rows on
        // the host: the first of its run, the runs in order.
        let mut parts: Vec<Vec<(&mut DeviceBuf<f64>, &mut [f64])>> =
            self.rows.iter().map(|_| Vec::new()).collect();
        for home in &mut self.slabs {
            let host = home.host.get_mut().unwrap_or_else(PoisonError::into_inner);
            let resident = (home.resident.get_mut()).unwrap_or_else(PoisonError::into_inner);
            let (mut rest, mut at): (&mut [f64], usize) = (host, 0);
            for ((r, resident), part) in self.rows.iter().zip(resident).zip(&mut parts) {
                let rows = r.resident_rows();
                if rows.is_empty() {
                    part.push((resident, &mut []));
                    continue;
                }
                let (start, end) = (pidx(rows.start, 0), pidx(rows.end, 0));
                let (_, after) = rest.split_at_mut(start - at);
                let (mine, after) = after.split_at_mut(end - start);
                (rest, at) = (after, end);
                part.push((resident, mine));
            }
        }
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        let most = self.most;
        let work: Vec<_> = (streams.gpus().iter())
            .zip(state.iter_mut())
            .zip(self.rows.iter().zip(parts))
            .collect();
        fan_out(work, |((streams, st), (rows, slabs))| {
            gpu_copy(streams, st, most, rows, slabs, down)
        })?;
        Ok(())
    }
}

/// One GPU's part of [`ConventionalManager::copy_resident`]: on its first
/// stream, joined behind every other of `streams` (the build's ring), each
/// resident batch of `rows` of each of `slabs`, its rectangle in the
/// GPU's resident rows and the packed rows from the batch's first on the
/// host, through the first `most` elements of `st`'s pinned staging, row
/// `r` at `(r − start) · end` there and the rest of an uploaded rectangle
/// zero, a batch at a time, the host waiting on each copy.
///
/// # Errors
/// A copy's failure.
fn gpu_copy(
    streams: &GpuStreams,
    st: &mut GpuState,
    most: usize,
    rows: &GpuRows,
    slabs: Vec<(&mut DeviceBuf<f64>, &mut [f64])>,
    down: bool,
) -> Status {
    let ring = streams.streams();
    for fork in &ring[1..] {
        // The build's batches on every ring stream are on the device
        // before a download reads them.
        ring[0].fork_from(fork.stream())?;
    }
    let stream = ring[0].stream();
    let mut p = Regions::default();
    let at = p.add::<f64>(most);
    let span = p.span::<f64>(at, most);
    let first = pidx(rows.run().start, 0);
    for (resident, host) in slabs {
        let mut at = 0;
        for b in &rows.batches[..rows.resident] {
            let n = rectangle(b);
            let mut h = st.pinned.tenant(&span);
            if down {
                h = ring_wait!(stream.download(h, &part(&*resident, at, n))?)?;
                for r in b.clone() {
                    let from = (r - b.start) * b.end;
                    host[pidx(r, 0) - first..=pidx(r, r) - first]
                        .copy_from_slice(&h[from..=from + r]);
                }
            } else {
                // The square's unread half zero, as the build leaves it.
                h[..n].fill(0.0);
                for r in b.clone() {
                    let to = (r - b.start) * b.end;
                    h[to..=to + r].copy_from_slice(&host[pidx(r, 0) - first..=pidx(r, r) - first]);
                }
                drop(ring_wait!(
                    stream.upload(&mut part_mut(&mut *resident, at, n), h)?
                )?);
            }
            at += n;
        }
    }
    Ok(())
}
