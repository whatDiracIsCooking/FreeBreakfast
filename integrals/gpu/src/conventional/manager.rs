//! The conventional ERI's manager: what it holds, its sizing, and a
//! slab's build across the GPUs.

use std::sync::{Mutex, PoisonError, RwLock};

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{Budget, HeapSlab, Kind, Lease};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut};
use fb_core_gpu::flow::{StepStreams, fan_out};
use fb_integrals_sys::FB_CONVENTIONAL_MAX_MOMENTUM;

use super::build::{build_layout, build_scratch, gpu_build};
use super::pass::{pass, pass_layout};
use super::pidx;
use super::rows::{GpuRows, cut_batches, largest_block, rectangle, runs_by_area, shell_rows};
use crate::df_eri::{DEFAULT_MEM_PER_GPU, EriDims, GPU0, GpuState, PASS_STAGING_BYTES, Regions};

/// The bytes of one GPU's ERI buffer and of its pinned staging,
/// `(device, pinned)`, at rectangles of `most` elements and a ring of
/// `depth`: the build's ring, or a pass of one packed vector over the same
/// ring (its vector and product beside the rectangles), whichever is
/// larger.
fn buffer_bytes(d: &EriDims, n_pp: usize, most: usize, depth: usize) -> (usize, usize) {
    let build = build_layout(d, most, depth);
    let mut pass = Regions::default();
    let _ = (pass.add::<f64>(n_pp), pass.add::<f64>(n_pp));
    for _ in 0..depth {
        let _ = pass.add::<f64>(most);
    }
    let pass = pass.bytes();
    (build.r.bytes().max(pass), build.p.bytes().max(pass))
}

/// The widest rectangle a ring buffer holds at `limit` bytes a GPU: the
/// largest whose buffer fits the limit, never under the largest shell
/// row block's (`least`), nor past the whole triangle's square, what one
/// pinned buffer of a pass holds, or an `i32`.
fn widest_rectangle(d: &EriDims, n_pp: usize, least: usize, depth: usize, limit: u64) -> usize {
    let most = (n_pp * n_pp)
        .min(PASS_STAGING_BYTES / size_of::<f64>())
        .min(i32::MAX as usize)
        .max(least);
    let fits = |m: usize| buffer_bytes(d, n_pp, m, depth).0 as u64 <= limit;
    let (mut lo, mut hi) = (least, most);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// The conventional ERI's slab and what builds it: `A[(mn),(ls)] =
/// (mn|ls)` over the packed spherical AO pairs `pidx(m, n) = m (m + 1) /
/// 2 + n`, `m >= n`, a symmetric `n_pp × n_pp` matrix held as its lower
/// triangle, allocated by [`Self::new`] and built by [`Self::build`]
/// (`docs/conventional_eri.md`, "The tensors", "The layout"). The first
/// pass of `G = A − ½ X`; the exchange passes and `X` come after it.
///
/// # What it holds
///
/// - **The slab, once, on the host heap**: its triangle in packed rows,
///   row `r`'s `r + 1` elements at `r (r + 1) / 2`, `n_pp (n_pp + 1) / 2`
///   doubles, a shape the basis alone fixes: neither the threshold, the
///   limit nor the GPU count moves it. The rows resident on a GPU are
///   never written there: on one GPU they are the slab's first rows, and
///   the budget charges and touches the slab past them alone
///   ([`Budget::heap_past`]); on several each GPU's are the first of its
///   run, no slab's first rows, so the slab is charged whole and the
///   build gives their pages back ([`Budget::give_back`],
///   [`HeapSlab::give_back`]).
/// - **Each GPU's run of rows**, contiguous whole shell row blocks, the
///   runs cut so each GPU's share of the triangle's elements is as near
///   equal as whole shells allow, a run cut into row batches. Each GPU
///   builds every column of its own rows, so nothing crosses between GPUs
///   and nothing is filled.
/// - **Each GPU's resident rows**: the first batches of its run, kept as
///   their rectangles back to back in one device buffer, as many as
///   `[eri] mem_per_gpu` leaves beside the ERI buffer. The rest are on
///   the host.
/// - **The ERI buffer on every GPU** and its pinned staging: per ring
///   buffer a batch's rectangle and its launches' tables, and on the host
///   the rectangle's end and the tables. It also holds a pass of one
///   packed vector at the same rectangles.
///
/// # Sizing
///
/// A batch `[start, end)` is the `(end − start) × end` rectangle on a
/// GPU, so at one limit the batches narrow along the triangle: the width
/// is a rectangle's elements, not rows. `[eri] mem_per_gpu` is the limit
/// of one GPU's ERI buffer and its resident rows together; the widest
/// rectangle whose buffer fits it is picked first, never past what one
/// pinned buffer of 128 MiB holds nor the whole triangle's square, then
/// the resident batches from what the buffer leaves. Unset, the limit is
/// [`DEFAULT_MEM_PER_GPU`] for both. The least is the ring with each
/// buffer holding the shell row block whose rectangle is largest
/// ([`Self::least_mem_per_gpu`]); under it [`Self::new`] refuses the plan,
/// naming the key, its value and the least.
///
/// # The screen
///
/// `[eri] schwarz_threshold` drops a task, a pair of shell pairs, whose
/// two pairs' bounds' product is under it, each pair's bound its records'
/// dressed Schwarz bounds summed as B's screen sums them. A dropped
/// task's block is left zero, its elements at most the product. The slab
/// stays at the unscreened size, and 0 is the unscreened build.
pub struct ConventionalManager {
    n_pp: usize,
    depth: usize,
    /// A ring buffer's rectangle, elements.
    most: usize,
    threshold: f64,
    /// Each GPU's batches and resident batches.
    rows: Vec<GpuRows>,
    /// The slab's packed rows on the host: written by the build, its
    /// resident rows never.
    host: RwLock<HeapSlab<f64>>,
    /// Each GPU's ERI buffer, staging and resident rows: behind a `Mutex`
    /// only ever `try_lock`ed under the manager's lock, as the
    /// density-fitted manager's.
    state: Mutex<Vec<GpuState>>,
    /// The tasks the screen dropped in the last build, and their bound.
    dropped: (usize, f64),
}

impl ConventionalManager {
    /// The least `[eri] mem_per_gpu` holds a batch at, bytes, at a ring of
    /// `ring`: the ERI buffer with each ring buffer holding the shell row
    /// block of `basis` whose rectangle is largest, near the triangle's
    /// end.
    #[debug_requires(eq!(dims.n_ao, basis.nao_sphe() as usize), "dims are the basis's")]
    #[must_use]
    pub fn least_mem_per_gpu(dims: &EriDims, basis: &BasisSet, ring: usize) -> u64 {
        let cuts = shell_rows(basis);
        let n_pp = pidx(dims.n_ao, 0);
        buffer_bytes(dims, n_pp, largest_block(&cuts), ring).0 as u64
    }

    /// The manager of `basis`, `dims` its counts, all of it allocated
    /// through `budget` on every GPU of it: the slab on the host heap, each
    /// GPU's ERI buffer, pinned staging and resident rows within
    /// `mem_per_gpu` bytes ([`DEFAULT_MEM_PER_GPU`] unset), and the build's
    /// step scratch declared ("Sizing", on [`ConventionalManager`]). `ring`
    /// is the depth of the build's ring, and `schwarz_threshold` its
    /// screen. It declares no lock: the step that owns it does.
    ///
    /// # Errors
    /// `Unsupported` for a basis with a shell past the kernels' angular
    /// momentum, naming the shell; `InvalidConfig` for a limit under
    /// [`Self::least_mem_per_gpu`], naming `[eri] mem_per_gpu`, its value
    /// and the least.
    #[debug_requires(le!(1, ring) && le!(ring, 2), "a ring of one or two")]
    #[debug_requires(eq!(dims.n_ao, basis.nao_sphe() as usize), "dims are the basis's")]
    #[debug_requires(
        schwarz_threshold >= 0.0 && schwarz_threshold.is_finite(),
        "the screen's threshold is a finite number at least 0"
    )]
    pub fn new(
        dims: &EriDims,
        basis: &BasisSet,
        ring: usize,
        mem_per_gpu: Option<u64>,
        schwarz_threshold: f64,
        budget: &Budget<'_>,
    ) -> Result<ConventionalManager> {
        if let Some((s, shell)) = (basis.shells().iter().enumerate())
            .find(|(_, shell)| shell.angular_momentum() > FB_CONVENTIONAL_MAX_MOMENTUM)
        {
            return Err(Error::unsupported(format!(
                "eri: the conventional ERI's kernels reach l = {FB_CONVENTIONAL_MAX_MOMENTUM}, and \
                 shell {s} has l = {}",
                shell.angular_momentum()
            )));
        }
        let (d, depth) = (dims, ring);
        let cuts = shell_rows(basis);
        let n_pp = pidx(d.n_ao, 0);
        let least = Self::least_mem_per_gpu(d, basis, depth);
        let limit = mem_per_gpu.unwrap_or(DEFAULT_MEM_PER_GPU);
        if limit < least {
            return Err(Error::config(format!(
                "[eri] mem_per_gpu = {limit} holds no row batch of the conventional ERI: its ring \
                 at the largest shell row block's rectangle needs {least} bytes"
            )));
        }
        let most = widest_rectangle(d, n_pp, largest_block(&cuts), depth, limit);
        let (buf_bytes, pinned_bytes) = buffer_bytes(d, n_pp, most, depth);
        // The resident rectangles' room: what the limit less the buffer
        // holds.
        let room = (limit as usize - buf_bytes) / size_of::<f64>();
        let n_gpus = budget.gpus();
        let rows: Vec<GpuRows> = runs_by_area(&cuts, n_gpus)
            .into_iter()
            .map(|run| {
                // INVARIANT: `most` is at least the largest block's
                // rectangle, so every block fits a batch.
                let batches = cut_batches(&cuts, run, most).expect("a block fits a batch");
                let mut held = 0;
                let resident = (batches.iter())
                    .take_while(|b| {
                        held += rectangle(b);
                        held <= room
                    })
                    .count();
                GpuRows { batches, resident }
            })
            .collect();
        let sl = build_scratch(d, most, depth);
        let mut gpus = Vec::new();
        for (gpu, r) in rows.iter().enumerate() {
            budget.scratch(gpu, Kind::Device, sl.device.bytes());
            budget.scratch(gpu, Kind::Pinned, sl.pinned.bytes());
            let (buf, pinned) = (
                budget.device(gpu, buf_bytes),
                budget.pinned(gpu, pinned_bytes),
            );
            let bytes = size_of::<f64>() * r.resident_len();
            let (resident, resident32) = budget.device::<u8>(gpu, bytes).split_at(bytes);
            gpus.push(GpuState {
                buf,
                pinned,
                resident,
                resident32,
                ring: Vec::new(),
            });
        }
        // The slab's home on the host heap: past the resident rows on one
        // GPU, whose are its first; whole on several, the resident rows'
        // bytes given back.
        let len = pidx(n_pp, 0);
        let host = if n_gpus == 1 {
            let placed = pidx(rows[GPU0].resident_rows().end, 0);
            budget.heap_past(len, (1, placed))
        } else {
            let host = budget.heap(len);
            let given: usize = rows.iter().map(resident_elements).sum();
            if given > 0 {
                budget.give_back(size_of::<f64>() * given);
            }
            host
        };
        Ok(ConventionalManager {
            n_pp,
            depth,
            most,
            threshold: schwarz_threshold,
            rows,
            host: RwLock::new(host),
            state: Mutex::new(gpus),
            dropped: (0, 0.0),
        })
    }

    /// Build the slab `A[(mn),(ls)] = (mn|ls)` of `basis`, `dims` its
    /// counts, on every GPU of `streams` (`docs/conventional_eri.md`, "The
    /// build"): each GPU its run of rows, a row batch at a time through a
    /// ring of the step's streams, `[eri] ring` deep, every batch
    /// zeroed and then each class pair's tasks launched into it, largest
    /// momentum first. A resident batch is built in its place among the
    /// GPU's resident rows and stays there; a streamed one is built in its
    /// ring buffer's rectangle, downloaded, and its rows landed in the
    /// host's packed rows when the buffer comes round. Nothing crosses
    /// between GPUs, and no GPU waits for another.
    ///
    /// `scratch` is the step's lease, declared by [`Self::new`]; the first
    /// build on one GPU takes the slab the final node made from it
    /// ([`Lease::heap`]). On several GPUs, where the budget gives the
    /// resident rows' host bytes back ([`Lease::given_back`]), their pages
    /// go once every GPU's batches are built. It takes no lock: the step
    /// that owns the manager declares its lock and every GPU's, and the
    /// build calls no library. Whoever fans out, joins: every GPU's batches
    /// are built before it returns.
    ///
    /// # Errors
    /// A launch's or a copy's failure.
    ///
    /// # Panics
    /// If the host bytes the budget gives back are not the resident rows'
    /// on several GPUs, or not zero on one: the ledger and the manager
    /// disagree on what is resident.
    #[debug_requires(eq!(streams.gpus().len(), self.rows.len()), "the GPUs it was made on")]
    #[debug_requires(
        streams.gpus().iter().all(|g| g.streams().len() >= self.depth),
        "a stream per ring buffer on every GPU"
    )]
    #[debug_requires(eq!(dims.n_ao, basis.nao_sphe() as usize), "dims are the basis's")]
    pub fn build(
        &mut self,
        dims: &EriDims,
        basis: &BasisSet,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let n_gpus = streams.gpus().len();
        let host = self.host.get_mut().unwrap_or_else(PoisonError::into_inner);
        if let Some(made) = scratch.heap::<f64>() {
            *host = made;
        }
        let given = scratch.given_back();
        let resident: Vec<usize> = self.rows.iter().map(resident_elements).collect();
        let expected = if n_gpus == 1 {
            0
        } else {
            size_of::<f64>() * resident.iter().sum::<usize>()
        };
        assert!(
            given == expected as u64,
            "the budget gives back {given} bytes of the slab, its resident rows on {n_gpus} GPUs \
             hold {expected}"
        );
        // Each GPU's packed rows, its run's.
        let mut runs = Vec::new();
        let mut rest: &mut [f64] = host;
        for r in &self.rows {
            let run = r.run();
            let len = if run.is_empty() {
                0
            } else {
                pidx(run.end, 0) - pidx(run.start, 0)
            };
            let (mine, after) = rest.split_at_mut(len);
            runs.push(mine);
            rest = after;
        }
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        let (threshold, most, depth) = (self.threshold, self.most, self.depth);
        let work: Vec<_> = (streams.gpus().iter())
            .zip(state.iter_mut())
            .zip(self.rows.iter().zip(runs))
            .collect();
        let dropped = fan_out(work, |((streams, st), (rows, host))| {
            gpu_build(
                dims,
                basis,
                threshold,
                streams,
                st,
                scratch,
                (most, depth),
                rows,
                host,
            )
        })?;
        self.dropped = dropped
            .into_iter()
            .fold((0, 0.0), |(n, b), (m, c)| (n + m, b + c));
        if given > 0 {
            // No GPU's resident rows were written to the host: their pages
            // go, a run per GPU.
            let host = self.host.get_mut().unwrap_or_else(PoisonError::into_inner);
            let mut freed = 0;
            for r in &self.rows {
                let rows = r.resident_rows();
                if !rows.is_empty() {
                    freed += host.give_back(pidx(rows.start, 0)..pidx(rows.end, 0));
                }
            }
            log::info!(
                "step 'eri': the conventional slab's resident rows {:?} on the GPUs; {freed} bytes \
                 of its host copy given back",
                self.resident_rows()
            );
        }
        Ok(())
    }

    /// `y = A x` over the built slab, `x` and `y` one packed vector of
    /// [`Self::n_pp`] each on gpu0: the triangle pass (`pass.rs`) over each
    /// GPU's rows, its resident rectangles where the build left them and
    /// the rest streamed from the host's packed rows, through the ERI
    /// buffer, which holds a pass of one vector at the build's rectangles.
    ///
    /// # Errors
    /// A copy's failure or the library's refusal.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "its callers are the products (#2329); its tests call it now"
        )
    )]
    #[debug_requires(eq!(gpus.len(), self.rows.len()), "the GPUs it was made on")]
    #[debug_requires(eq!(x.len(), self.n_pp), "x is one packed vector")]
    #[debug_requires(eq!(y.len(), self.n_pp), "y is one packed vector")]
    pub(crate) fn product(
        &self,
        gpus: &mut [&mut GpuResources],
        x: Part<'_, f64>,
        y: &mut PartMut<'_, f64>,
    ) -> Status {
        let l = pass_layout(self.n_pp, 1, self.most, self.depth);
        let host = self.host.read().unwrap_or_else(PoisonError::into_inner);
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        pass(gpus, &mut state, &host, &self.rows, &l, x, y)
    }

    /// The packed pairs, `n_ao (n_ao + 1) / 2`: the slab's rows.
    #[must_use]
    pub fn n_pp(&self) -> usize {
        self.n_pp
    }

    /// A ring buffer's rectangle, elements: the widest a batch is.
    #[must_use]
    pub fn width(&self) -> usize {
        self.most
    }

    /// Each GPU's row batches.
    #[must_use]
    pub fn batches(&self) -> Vec<usize> {
        self.rows.iter().map(|r| r.batches.len()).collect()
    }

    /// Each GPU's resident rows, the first of its run.
    #[must_use]
    pub fn resident_rows(&self) -> Vec<usize> {
        self.rows.iter().map(|r| r.resident_rows().len()).collect()
    }

    /// The tasks `[eri] schwarz_threshold` dropped from the last build:
    /// their blocks are zero.
    #[must_use]
    pub fn dropped_tasks(&self) -> usize {
        self.dropped.0
    }

    /// The dropped tasks' blocks, bounded: each task's two pairs' screen
    /// bounds' product, at least each of its elements' magnitude as B's
    /// screen bounds a pair, times its block's elements, summed over the
    /// tasks [`Self::dropped_tasks`] counts. A measurement, 0 when
    /// nothing is dropped.
    #[must_use]
    pub fn dropped_bound(&self) -> f64 {
        self.dropped.1
    }

    /// The slab's packed rows whole: the host's, with each GPU's resident
    /// rows downloaded into their places from their rectangles, through
    /// `budget`'s pinned memory on a stream of each GPU's device in
    /// `physical`. Tests alone.
    #[cfg(test)]
    #[allow(
        clippy::disallowed_methods,
        reason = "a test reads the slab back on the host: the harness waits, not a task"
    )]
    pub(crate) fn whole(&self, physical: &[i32], budget: &Budget<'_>) -> Vec<f64> {
        use fb_core_gpu::device::{Stream, part};
        let mut whole = self.host.read().unwrap().to_vec();
        let state = self.state.lock().unwrap();
        for (g, (r, st)) in self.rows.iter().zip(state.iter()).enumerate() {
            let stream = Stream::new(physical[g]);
            let mut at = 0;
            for b in &r.batches[..r.resident] {
                let n = rectangle(b);
                let h = budget.pinned::<f64>(g, n);
                let h = stream.download(h, &part(&st.resident, at, n)).unwrap();
                let h = h.sync().unwrap();
                for row in b.clone() {
                    let from = (row - b.start) * b.end;
                    whole[pidx(row, 0)..=pidx(row, row)].copy_from_slice(&h[from..=from + row]);
                }
                at += n;
            }
        }
        whole
    }
}

/// The packed elements of `r`'s resident rows.
fn resident_elements(r: &GpuRows) -> usize {
    let rows = r.resident_rows();
    pidx(rows.end, 0) - pidx(rows.start, 0)
}
