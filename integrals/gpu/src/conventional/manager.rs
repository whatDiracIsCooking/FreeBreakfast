//! The conventional ERI's manager: what it holds, its sizing, and its
//! slabs' build across the GPUs.

use std::sync::{Mutex, PoisonError, RwLock};

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapSlab, Kind, Lease};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, PartMut};
use fb_core_gpu::flow::{StepStreams, fan_out};
use fb_integrals_sys::{FB_CONVENTIONAL_MAX_MOMENTUM, G_PASSES, Pass, X_PASSES};

use super::build::{GpuSlab, PASSES, build_layout, build_scratch, gpu_build, spherical_factors};
use super::pass::{pass, pass_layout};
use super::pidx;
use super::rows::{GpuRows, cut_batches, largest_block, rectangle, runs_by_area, shell_rows};
use crate::df_eri::{DEFAULT_MEM_PER_GPU, EriDims, GPU0, GpuState, PASS_STAGING_BYTES, Regions};

/// A slab the manager holds (`docs/conventional_eri.md`, "The tensors",
/// "What a plan holds"), each a symmetric `n_pp × n_pp` matrix over the
/// packed pairs held as its lower triangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slab {
    /// `G = A − ½ X`, `G[(mn),(ls)] = (mn|ls) − ¼ (ml|ns) − ¼ (ms|nl)`,
    /// built by [`G_PASSES`]: every plan's.
    G,
    /// `X[(mn),(ls)] = ½ ((ml|ns) + (ms|nl))`, built by [`X_PASSES`]: an
    /// open shell's as well.
    X,
}

impl Slab {
    /// Its scatter passes, in order.
    #[must_use]
    pub fn passes(self) -> &'static [Pass] {
        match self {
            Slab::G => &G_PASSES,
            Slab::X => &X_PASSES,
        }
    }
}

/// A slab's home: its packed rows on the host and each GPU's resident
/// rows of it.
pub(super) struct Home {
    pub(super) slab: Slab,
    /// The packed rows on the host: written by the build, the resident
    /// rows never.
    pub(super) host: RwLock<HeapSlab<f64>>,
    /// Each GPU's resident rows, its resident batches' rectangles back to
    /// back: behind a `Mutex` only ever `try_lock`ed under the manager's
    /// lock, as the density-fitted manager's state.
    pub(super) resident: Mutex<Vec<DeviceBuf<f64>>>,
    /// Each pass's tasks the screen dropped in the last build, and their
    /// bound.
    dropped: [(usize, f64); PASSES],
}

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

/// The conventional ERI's slabs and what builds them: [`Slab::G`] always
/// and [`Slab::X`] when asked for, over the packed spherical AO pairs
/// `pidx(m, n) = m (m + 1) / 2 + n`, `m >= n`, each a symmetric `n_pp ×
/// n_pp` matrix held as its lower triangle, allocated by [`Self::new`] and
/// built by [`Self::build`] (`docs/conventional_eri.md`, "The tensors",
/// "The build", "The layout").
///
/// # What it holds
///
/// - **Each slab, once, on the host heap**: its triangle in packed rows,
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
/// - **Each GPU's resident rows of each slab**: the first batches of its
///   run, kept as their rectangles back to back in one device buffer a
///   slab, as many as `[eri] mem_per_gpu` leaves beside the ERI buffer,
///   split evenly between the slabs, so both hold the same rows. The rest
///   are on the host.
/// - **The ERI buffer on every GPU** and its pinned staging, which the
///   slabs share: per ring buffer a batch's rectangle and its launches'
///   tables, and on the host the rectangle's end and the tables of every
///   pass of a batch. It also holds a pass of one packed vector at the
///   same rectangles.
///
/// # Sizing
///
/// A batch `[start, end)` is the `(end − start) × end` rectangle on a
/// GPU, so at one limit the batches narrow along the triangle: the width
/// is a rectangle's elements, not rows. `[eri] mem_per_gpu` is the limit
/// of one GPU's ERI buffer and its resident rows together; the widest
/// rectangle whose buffer fits it is picked first, never past what one
/// pinned buffer of 128 MiB holds nor the whole triangle's square, then
/// the resident batches from what the buffer leaves, half of it a slab
/// when there are two. Unset, the limit is
/// [`DEFAULT_MEM_PER_GPU`] for both. The least is the ring with each
/// buffer holding the shell row block whose rectangle is largest
/// ([`Self::least_mem_per_gpu`]); under it [`Self::new`] refuses the plan,
/// naming the key, its value and the least.
///
/// # The screen
///
/// `[eri] schwarz_threshold` drops a task of a pass, a pair of shell
/// pairs and the target block it fills, whose two pairs' bounds' product
/// is under it: the pairs of the integral the pass places, so `Q_ml Q_ns`
/// for `(ml|ns)`. Each pair's bound is its records' dressed Schwarz
/// bounds summed as B's screen sums them, a bound for the Cartesian
/// functions, times its class's factor carrying it to the spherical ones,
/// so every integral of a dropped block is at most the product in
/// magnitude. A dropped term adds nothing, so an element of `G` is within
/// 1.5 times the threshold of the unscreened one and an element of `X`
/// within it, the sum of the passes' scales' magnitudes. The slabs stay at
/// the unscreened size, and 0 is the unscreened build.
pub struct ConventionalManager {
    n_pp: usize,
    depth: usize,
    /// A ring buffer's rectangle, elements.
    most: usize,
    threshold: f64,
    /// Each class's factor carrying a pair's bound to its spherical
    /// functions.
    factors: Vec<f64>,
    /// Each GPU's batches and resident batches, the same for every slab.
    rows: Vec<GpuRows>,
    /// Each slab's home, `G` first.
    pub(super) slabs: Vec<Home>,
    /// Each GPU's ERI buffer, staging and the pass's ring streams, which
    /// the slabs share (`df_eri`'s state, its resident rows empty: each
    /// slab's are its home's): behind a `Mutex` only ever `try_lock`ed
    /// under the manager's lock, as the density-fitted manager's.
    state: Mutex<Vec<GpuState>>,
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

    /// The manager of `basis`, `dims` its counts, holding [`Slab::G`] and,
    /// when `with_x`, [`Slab::X`], all of it allocated through `budget` on
    /// every GPU of it: each slab on the host heap, each GPU's ERI buffer
    /// and pinned staging and each slab's resident rows within
    /// `mem_per_gpu` bytes ([`DEFAULT_MEM_PER_GPU`] unset), and the
    /// build's step scratch declared ("Sizing", on
    /// [`ConventionalManager`]). `ring` is the depth of the build's ring,
    /// and `schwarz_threshold` its screen. It declares no lock: the step
    /// that owns it does.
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
        with_x: bool,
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
        let held: &[Slab] = if with_x {
            &[Slab::G, Slab::X]
        } else {
            &[Slab::G]
        };
        let most = widest_rectangle(d, n_pp, largest_block(&cuts), depth, limit);
        let (buf_bytes, pinned_bytes) = buffer_bytes(d, n_pp, most, depth);
        // Each slab's resident rectangles' room: what the limit less the
        // buffer holds, split evenly between the slabs.
        let room = (limit as usize - buf_bytes) / size_of::<f64>() / held.len();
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
        for gpu in 0..n_gpus {
            budget.scratch(gpu, Kind::Device, sl.device.bytes());
            budget.scratch(gpu, Kind::Pinned, sl.pinned.bytes());
            gpus.push(GpuState {
                buf: budget.device(gpu, buf_bytes),
                pinned: budget.pinned(gpu, pinned_bytes),
                resident: budget.device(gpu, 0),
                resident32: budget.device(gpu, 0),
                ring: Vec::new(),
            });
        }
        // Each slab's home on the host heap: past the resident rows on one
        // GPU, whose are its first; whole on several, the resident rows'
        // bytes given back.
        let len = pidx(n_pp, 0);
        let given: usize = rows.iter().map(resident_elements).sum();
        let slabs: Vec<Home> = (held.iter())
            .map(|&slab| {
                let resident = (rows.iter().enumerate())
                    .map(|(gpu, r)| budget.device::<f64>(gpu, r.resident_len()))
                    .collect();
                let host = if n_gpus == 1 {
                    let placed = pidx(rows[GPU0].resident_rows().end, 0);
                    budget.heap_past(len, (1, placed))
                } else {
                    budget.heap(len)
                };
                Home {
                    slab,
                    host: RwLock::new(host),
                    resident: Mutex::new(resident),
                    dropped: [(0, 0.0); PASSES],
                }
            })
            .collect();
        if n_gpus > 1 && given > 0 {
            budget.give_back(size_of::<f64>() * given * held.len());
        }
        Ok(ConventionalManager {
            n_pp,
            depth,
            most,
            threshold: schwarz_threshold,
            factors: spherical_factors(d),
            rows,
            slabs,
            state: Mutex::new(gpus),
        })
    }

    /// Build every slab it holds of `basis`, `dims` its counts, on every
    /// GPU of `streams` (`docs/conventional_eri.md`, "The build"): each GPU
    /// its run of rows, each slab's row batches in turn through a ring of
    /// the step's streams, `[eri] ring` deep, every batch zeroed and then
    /// its slab's scatter passes launched into it in order ([`Slab::passes`]),
    /// each pass's class pairs largest momentum first, its tasks screened
    /// ("The screen", on [`ConventionalManager`]). A resident batch is built
    /// in its place among the GPU's resident rows of its slab and stays
    /// there; a streamed one is built in its ring buffer's rectangle,
    /// downloaded, and its rows landed in its slab's packed rows on the
    /// host when the buffer comes round. Nothing crosses between GPUs, and
    /// no GPU waits for another.
    ///
    /// `scratch` is the step's lease, declared by [`Self::new`]; the first
    /// build on one GPU takes the slabs the final node made from it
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
    /// If the host bytes the budget gives back are not every slab's
    /// resident rows' on several GPUs, or not zero on one: the ledger and
    /// the manager disagree on what is resident.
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
        for home in &mut self.slabs {
            if let Some(made) = scratch.heap::<f64>() {
                *home.host.get_mut().unwrap_or_else(PoisonError::into_inner) = made;
            }
        }
        let given = scratch.given_back();
        let resident: usize = self.rows.iter().map(resident_elements).sum();
        let expected = if n_gpus == 1 {
            0
        } else {
            size_of::<f64>() * resident * self.slabs.len()
        };
        assert!(
            given == expected as u64,
            "the budget gives back {given} bytes of the slabs, their resident rows on {n_gpus} \
             GPUs hold {expected}"
        );
        // Each GPU's part of each slab: its resident rows, and the packed
        // rows of its run on the host.
        let mut parts: Vec<Vec<GpuSlab<'_>>> = self.rows.iter().map(|_| Vec::new()).collect();
        for home in &mut self.slabs {
            let passes = home.slab.passes();
            let host = home.host.get_mut().unwrap_or_else(PoisonError::into_inner);
            let resident = home
                .resident
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner);
            let mut rest: &mut [f64] = host;
            for ((r, resident), part) in self.rows.iter().zip(resident).zip(&mut parts) {
                let run = r.run();
                let len = if run.is_empty() {
                    0
                } else {
                    pidx(run.end, 0) - pidx(run.start, 0)
                };
                let (mine, after) = rest.split_at_mut(len);
                rest = after;
                part.push(GpuSlab {
                    passes,
                    resident,
                    host: mine,
                });
            }
        }
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        let (threshold, factors) = (self.threshold, &self.factors[..]);
        let (most, depth) = (self.most, self.depth);
        let work: Vec<_> = (streams.gpus().iter())
            .zip(state.iter_mut())
            .zip(self.rows.iter().zip(parts))
            .collect();
        let dropped = fan_out(work, |((streams, st), (rows, mut slabs))| {
            gpu_build(
                dims,
                basis,
                (threshold, factors),
                streams,
                st,
                scratch,
                (most, depth),
                rows,
                &mut slabs,
            )
        })?;
        for (k, home) in self.slabs.iter_mut().enumerate() {
            home.dropped = [(0, 0.0); PASSES];
            for gpu in &dropped {
                for (sum, (n, b)) in home.dropped.iter_mut().zip(gpu[k]) {
                    *sum = (sum.0 + n, sum.1 + b);
                }
            }
        }
        if given > 0 {
            // No GPU's resident rows were written to the host: their pages
            // go, a run per GPU of each slab.
            let mut freed = 0;
            for home in &mut self.slabs {
                let host = home.host.get_mut().unwrap_or_else(PoisonError::into_inner);
                for r in &self.rows {
                    let rows = r.resident_rows();
                    if !rows.is_empty() {
                        freed += host.give_back(pidx(rows.start, 0)..pidx(rows.end, 0));
                    }
                }
            }
            log::info!(
                "step 'eri': the conventional slabs' resident rows {:?} on the GPUs; {freed} bytes \
                 of their host copies given back",
                self.resident_rows()
            );
        }
        Ok(())
    }

    /// `y = S x` over the built slab `S`, `x` and `y` one packed vector of
    /// [`Self::n_pp`] each on gpu0: the triangle pass (`pass.rs`) over each
    /// GPU's rows, its resident rectangles of `slab` where the build left
    /// them and the rest streamed from the slab's packed rows on the host,
    /// through the ERI buffer, which holds a pass of one vector at the
    /// build's rectangles.
    ///
    /// # Errors
    /// A copy's failure or the library's refusal.
    ///
    /// # Panics
    /// If the manager's state or the slab's resident rows are held
    /// elsewhere.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "its callers are the products (#2329); its tests call it now"
        )
    )]
    #[debug_requires(self.holds(slab), "the manager holds the slab")]
    #[debug_requires(eq!(gpus.len(), self.rows.len()), "the GPUs it was made on")]
    #[debug_requires(eq!(x.len(), self.n_pp), "x is one packed vector")]
    #[debug_requires(eq!(y.len(), self.n_pp), "y is one packed vector")]
    pub(crate) fn product(
        &self,
        slab: Slab,
        gpus: &mut [&mut GpuResources],
        x: Part<'_, f64>,
        y: &mut PartMut<'_, f64>,
    ) -> Status {
        let l = pass_layout(self.n_pp, 1, self.most, self.depth);
        // INVARIANT: the contract holds the slab.
        let home = (self.slabs.iter().find(|h| h.slab == slab)).expect("the slab is held");
        let host = home.host.read().unwrap_or_else(PoisonError::into_inner);
        let resident = (home.resident.try_lock())
            .expect("a slab's resident rows are reached under the manager's lock alone");
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        pass(gpus, &mut state, (&resident, &host), &self.rows, &l, x, y)
    }

    /// The packed pairs, `n_ao (n_ao + 1) / 2`: a slab's rows.
    #[must_use]
    pub fn n_pp(&self) -> usize {
        self.n_pp
    }

    /// A ring buffer's rectangle, elements: the widest a batch is.
    #[must_use]
    pub fn width(&self) -> usize {
        self.most
    }

    /// Whether it holds `slab`: [`Slab::G`] always, [`Slab::X`] when made
    /// with it.
    #[must_use]
    pub fn holds(&self, slab: Slab) -> bool {
        self.slabs.iter().any(|h| h.slab == slab)
    }

    /// Each GPU's row batches, each slab's.
    #[must_use]
    pub fn batches(&self) -> Vec<usize> {
        self.rows.iter().map(|r| r.batches.len()).collect()
    }

    /// Each GPU's resident rows of each slab, the first of its run.
    #[must_use]
    pub fn resident_rows(&self) -> Vec<usize> {
        self.rows.iter().map(|r| r.resident_rows().len()).collect()
    }

    /// What `[eri] schwarz_threshold` dropped from `slab` in the last
    /// build, for each of its passes ([`Slab::passes`]) in order: the
    /// tasks, whose blocks the pass left as they were, and their bound,
    /// each task's two pairs' spherical bounds' product, at least each of
    /// its integrals' magnitude ("The screen", on [`ConventionalManager`]),
    /// times its block's elements and the pass's scale's magnitude, summed:
    /// at least the sum of the magnitudes the pass did not add over the
    /// slab's triangle. A measurement, `(0, 0.0)` when nothing is dropped;
    /// empty for a slab it does not hold.
    #[must_use]
    pub fn dropped(&self, slab: Slab) -> &[(usize, f64)] {
        (self.slabs.iter().find(|h| h.slab == slab))
            .map_or(&[], |h| &h.dropped[..slab.passes().len()])
    }

    /// `slab`'s packed rows whole: the host's, with each GPU's resident
    /// rows downloaded into their places from their rectangles, through
    /// `budget`'s pinned memory on a stream of each GPU's device in
    /// `physical`. Tests alone.
    #[cfg(test)]
    #[allow(
        clippy::disallowed_methods,
        reason = "a test reads the slab back on the host: the harness waits, not a task"
    )]
    pub(crate) fn whole(&self, slab: Slab, physical: &[i32], budget: &Budget<'_>) -> Vec<f64> {
        use fb_core_gpu::device::{Stream, part};
        let home = (self.slabs.iter().find(|h| h.slab == slab)).expect("the slab is held");
        let mut whole = home.host.read().unwrap().to_vec();
        let resident = home.resident.lock().unwrap();
        for (g, (r, res)) in self.rows.iter().zip(resident.iter()).enumerate() {
            let stream = Stream::new(physical[g]);
            let mut at = 0;
            for b in &r.batches[..r.resident] {
                let n = rectangle(b);
                let h = budget.pinned::<f64>(g, n);
                let h = stream.download(h, &part(res, at, n)).unwrap();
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
