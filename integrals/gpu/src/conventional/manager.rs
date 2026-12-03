//! The conventional ERI's manager: what it holds, its sizing, and its
//! slabs' build across the GPUs.

use std::sync::{Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant};

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapSlab, Kind, Lease, LockId, ManagerId};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Held, StepStreams, fan_out};
use fb_integrals_sys::{FB_CONVENTIONAL_MAX_MOMENTUM, G_PASSES, Pass, X_PASSES};

use super::build::{GpuSlab, PASSES, build_layout, build_scratch, gpu_build};
use super::pack::{combine, pack, unpack};
use super::pass::{Homes, pass, pass_layout};
use super::pidx;
use super::rows::{GpuRows, cut_batches, largest_block, rectangle, runs_by_area, shell_rows};
use crate::df_eri::{
    DEFAULT_MEM_PER_GPU, Density, EriDims, GPU0, GpuState, JkSum, PASS_STAGING_BYTES, PassTimes,
};
use crate::records::spherical_factors;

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
    /// rows only when the slabs are whole (`files.rs`).
    pub(super) host: RwLock<HeapSlab<f64>>,
    /// Each GPU's resident rows, its resident batches' rectangles back to
    /// back: behind a `Mutex` only ever `try_lock`ed under the manager's
    /// lock, as the density-fitted manager's state.
    pub(super) resident: Mutex<Vec<DeviceBuf<f64>>>,
    /// Each pass's tasks the screen dropped in the last build, and their
    /// bound.
    dropped: [(usize, f64); PASSES],
}

/// The widest product a plan asks for, `(with_x, sums)`, as its slabs and
/// sums: through both slabs with `X`, through `G` alone without it, and
/// into `sums` matrices.
fn widest_product((with_x, sums): (bool, usize)) -> (usize, usize) {
    (if with_x { 2 } else { 1 }, sums)
}

/// The bytes of one GPU's ERI buffer and of its pinned staging,
/// `(device, pinned)`, at rectangles of `most` elements and a ring of
/// `depth`: the build's ring, or the plan's widest product over the same
/// ring (`(slabs, sums)`: its vectors, products and gpu0's matrices beside
/// the rectangles), whichever is larger.
fn buffer_bytes(d: &EriDims, product: (usize, usize), most: usize, depth: usize) -> (usize, usize) {
    let build = build_layout(d, most, depth);
    let pass = pass_layout(d.n_ao, product, most, depth);
    (
        build.r.bytes().max(pass.r.bytes()),
        build.p.bytes().max(pass.p.bytes()),
    )
}

/// The widest rectangle a ring buffer holds at `limit` bytes a GPU: the
/// largest whose buffer fits the limit, never under the largest shell
/// row block's (`least`), nor past the whole triangle's square, what one
/// pinned buffer of a pass holds, or an `i32`.
fn widest_rectangle(
    d: &EriDims,
    product: (usize, usize),
    least: usize,
    depth: usize,
    limit: u64,
) -> usize {
    let n_pp = pidx(d.n_ao, 0);
    let most = (n_pp * n_pp)
        .min(PASS_STAGING_BYTES / size_of::<f64>())
        .min(i32::MAX as usize)
        .max(least);
    let fits = |m: usize| buffer_bytes(d, product, m, depth).0 as u64 <= limit;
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
///   split evenly between the slabs, so both hold the same rows; with the
///   key unset, as many as the GPU's remainder holds, which the final node
///   grants ([`Budget::remainder_steps`]) and the first build takes. The
///   rest are on the host.
/// - **The ERI buffer on every GPU** and its pinned staging, which the
///   slabs share: per ring buffer a batch's rectangle and its launches'
///   tables, and on the host the rectangle's end and the tables of every
///   pass of a batch. It also holds the plan's widest product at the same
///   rectangles ([`Self::new`]'s `products`): through each slab it holds,
///   a packed vector a matrix it fills, those matrices' packed products,
///   their copies' host ends, and on gpu0 the two `n_ao × n_ao` matrices a
///   density is combined and packed in ([`Self::build_jk`]).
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
/// when there are two. Unset, the batch widths are
/// [`DEFAULT_MEM_PER_GPU`]'s and the resident rows are not inside it:
/// each GPU claims its remainder in its batches, in order, a batch's unit
/// its rectangle in every slab on the device and home to its packed rows
/// on the host, and keeps the leading batches the grant holds. The least is the ring with each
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
    n_ao: usize,
    n_pp: usize,
    depth: usize,
    /// A ring buffer's rectangle, elements.
    pub(super) most: usize,
    /// Whether its resident rows are each GPU's remainder, `[eri]
    /// mem_per_gpu` unset: the first build takes them.
    pub(super) claimed: bool,
    /// Each GPU's ERI buffer and pinned staging, bytes.
    room: (usize, usize),
    threshold: f64,
    /// Each class's factor carrying a pair's bound to its spherical
    /// functions.
    factors: Vec<f64>,
    /// Each GPU's batches and resident batches, the same for every slab.
    pub(super) rows: Vec<GpuRows>,
    /// Whether the slabs are whole on the host, for `[eri] write` or
    /// `load` (`files.rs`).
    pub(super) whole: bool,
    /// Each slab's home, `G` first.
    pub(super) slabs: Vec<Home>,
    /// Each GPU's ERI buffer, staging and the pass's ring streams, which
    /// the slabs share (`df_eri`'s state, its resident rows empty: each
    /// slab's are its home's): behind a `Mutex` only ever `try_lock`ed
    /// under the manager's lock, as the density-fitted manager's.
    pub(super) state: Mutex<Vec<GpuState>>,
}

impl ConventionalManager {
    /// The least `[eri] mem_per_gpu` holds a batch at, bytes, at a ring of
    /// `ring` and the plan's `products` ([`Self::new`]): the ERI buffer
    /// with each ring buffer holding the shell row block of `basis` whose
    /// rectangle is largest, near the triangle's end.
    #[debug_requires(eq!(dims.n_ao, basis.nao_sphe() as usize), "dims are the basis's")]
    #[debug_requires(le!(1, products.1), "a product of a sum at least")]
    #[must_use]
    pub fn least_mem_per_gpu(
        dims: &EriDims,
        basis: &BasisSet,
        ring: usize,
        products: (bool, usize),
    ) -> u64 {
        let cuts = shell_rows(basis);
        buffer_bytes(dims, widest_product(products), largest_block(&cuts), ring).0 as u64
    }

    /// The manager of `basis`, `dims` its counts, holding [`Slab::G`] and,
    /// when `with_x`, [`Slab::X`], its ERI buffer holding products into at
    /// most `sums` matrices (`products` is `(with_x, sums)`: a closed
    /// shell's Fock matrix is one, an open shell's two, J and K apart two;
    /// [`Self::build_jk`]), all of it allocated through `budget` on
    /// every GPU of it: each slab on the host heap, each GPU's ERI buffer
    /// and pinned staging and each slab's resident rows within
    /// `mem_per_gpu` bytes, or unset the buffer within
    /// [`DEFAULT_MEM_PER_GPU`] and the resident rows each GPU's remainder,
    /// claimed here and taken by the first build, and the
    /// build's step scratch declared ("Sizing", on
    /// [`ConventionalManager`]). `ring` is the depth of the build's ring,
    /// and `schwarz_threshold` its screen. With `whole`, for `[eri] write`
    /// or `load`, each slab is charged whole on any GPU count and nothing
    /// is given back ("The whole slabs", on [`Self::load`]). It declares
    /// no lock: the step that owns it does.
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
    #[debug_requires(le!(1, products.1), "a product of a sum at least")]
    pub fn new(
        dims: &EriDims,
        basis: &BasisSet,
        ring: usize,
        mem_per_gpu: Option<u64>,
        (schwarz_threshold, whole): (f64, bool),
        products: (bool, usize),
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
        let least = Self::least_mem_per_gpu(d, basis, depth, products);
        let limit = mem_per_gpu.unwrap_or(DEFAULT_MEM_PER_GPU);
        if limit < least {
            return Err(Error::config(format!(
                "[eri] mem_per_gpu = {limit} holds no row batch of the conventional ERI: its ring \
                 at the largest shell row block's rectangle needs {least} bytes"
            )));
        }
        let held: &[Slab] = if products.0 {
            &[Slab::G, Slab::X]
        } else {
            &[Slab::G]
        };
        let widest = widest_product(products);
        let most = widest_rectangle(d, widest, largest_block(&cuts), depth, limit);
        let (buf_bytes, pinned_bytes) = buffer_bytes(d, widest, most, depth);
        // Each slab's resident rectangles' room: what the limit less the
        // buffer holds, split evenly between the slabs; none within a
        // limit with the key unset, whose rows are the remainder's.
        let room = match mem_per_gpu {
            Some(_) => (limit as usize - buf_bytes) / size_of::<f64>() / held.len(),
            None => 0,
        };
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
        // With the key unset each GPU claims its remainder in its batches,
        // in order: a batch's rectangle in every slab on the device, home
        // to its packed rows, as elements of each slab past its placed
        // rows on one GPU, as the bytes of every slab's given back on
        // several.
        if mem_per_gpu.is_none() {
            let f64s = size_of::<f64>();
            for (gpu, r) in rows.iter().enumerate() {
                let units: Vec<(usize, usize)> = (r.batches.iter())
                    .map(|b| {
                        let packed = pidx(b.end, 0) - pidx(b.start, 0);
                        // With the slabs whole the host holds every row,
                        // and a unit is home to nothing there.
                        let home = if whole {
                            0
                        } else if n_gpus == 1 {
                            packed
                        } else {
                            f64s * packed * held.len()
                        };
                        (f64s * rectangle(b) * held.len(), home)
                    })
                    .collect();
                if !units.is_empty() {
                    budget.remainder_steps(gpu, &units);
                }
            }
        }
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
        // The packed elements of every slab's resident rows: those within
        // the limit, or every row's, the most the remainders can hold.
        let given: usize = match mem_per_gpu {
            Some(_) => rows.iter().map(resident_elements).sum(),
            None => len,
        };
        let slabs: Vec<Home> = (held.iter())
            .map(|&slab| {
                let resident = (rows.iter().enumerate())
                    .map(|(gpu, r)| budget.device::<f64>(gpu, r.resident_len()))
                    .collect();
                let host = if n_gpus == 1 && !whole {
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
        if n_gpus > 1 && given > 0 && !whole {
            budget.give_back(size_of::<f64>() * given * held.len());
        }
        Ok(ConventionalManager {
            n_ao: d.n_ao,
            n_pp,
            depth,
            most,
            claimed: mem_per_gpu.is_none(),
            room: (buf_bytes, pinned_bytes),
            threshold: schwarz_threshold,
            factors: spherical_factors(d),
            rows,
            whole,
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
    /// no GPU waits for another. With the slabs whole, each GPU's resident
    /// rows are then downloaded into their places too ("The whole slabs",
    /// on [`Self::load`]).
    ///
    /// `scratch` is the step's lease, declared by [`Self::new`]; the first
    /// build on one GPU takes the slabs the final node made from it
    /// ([`Lease::heap`]), and, with `[eri] mem_per_gpu` unset, each GPU's
    /// resident rows from its remainder ([`Lease::remainder`]). On several GPUs, where the budget gives the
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
    /// resident rows' on several GPUs without the slabs whole, or not zero
    /// otherwise: the ledger and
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
        if self.claimed {
            self.take_remainders(scratch);
        }
        let given = scratch.given_back();
        let resident: usize = self.rows.iter().map(resident_elements).sum();
        let expected = if n_gpus == 1 || self.whole {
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
        if self.whole {
            self.copy_resident(streams, true)?;
        }
        Ok(())
    }

    /// Each GPU's resident rows from its remainder, on the first build of
    /// a manager made with `[eri] mem_per_gpu` unset: the leading batches
    /// whose rectangles in every slab the grant holds, the buffer cut
    /// between the slabs where they end ([`DeviceBuf::split_at`]). The
    /// remainder is taken once, so a later build keeps the rows it has.
    pub(super) fn take_remainders(&mut self, scratch: &Lease<'_>) {
        let n_slabs = self.slabs.len();
        for (gpu, r) in self.rows.iter_mut().enumerate() {
            let Some(buf) = scratch.remainder::<f64>(gpu) else {
                continue;
            };
            let mut held = 0;
            r.resident = (r.batches.iter())
                .take_while(|b| {
                    held += rectangle(b) * n_slabs;
                    held <= buf.len()
                })
                .count();
            let each = r.resident_len();
            let mut rest = Some(buf);
            for (k, home) in self.slabs.iter_mut().enumerate() {
                let resident = home
                    .resident
                    .get_mut()
                    .unwrap_or_else(PoisonError::into_inner);
                // INVARIANT: each slab but the last leaves the rest.
                let all = rest.take().expect("the rest of the grant");
                if k + 1 == n_slabs {
                    resident[gpu] = all;
                } else {
                    let (mine, after) = all.split_at::<f64, f64>(each * size_of::<f64>());
                    resident[gpu] = mine;
                    rest = Some(after);
                }
            }
        }
    }

    /// The density-fitted manager's J/K call over the slabs
    /// (`docs/conventional_eri.md`, "What a plan holds"): each of `sums`,
    /// `into = Σ_i j[i] J_i + k[i] K_i` over the densities `d` on gpu0
    /// ([`JkSum`], [`Density`]), through `J = (G + ½ X) Dp` and
    /// `K = X Dp`:
    ///
    /// ```text
    /// into = G Dp(Σ_i j[i] D_i) + X Dp(Σ_i (½ j[i] + k[i]) D_i)
    /// ```
    ///
    /// so a closed shell's `J − K/2` (`j = [1]`, `k = [−½]`) is `G Dp(D)`
    /// alone; an open shell's spin Fock matrices, `J(Da + Db) − K(Da)` and
    /// `J(Da + Db) − K(Db)`, are `G Dp(Dt) ∓ ½ X Dp(Ds)`; K apart is
    /// `X Dp(D)`. A slab no sum weighs is not passed.
    ///
    /// On gpu0's stream each sum's combination of the densities through
    /// each slab is formed, a factor's D by gemm, and packed; then one
    /// triangle pass over every GPU takes every sum's vectors through every
    /// slab weighed, `y = G x_G + X x_X` into one fragment a sum, each GPU
    /// over its rows, resident or streamed, the fragments summed onto gpu0
    /// (`pass.rs`); and each packed product is unpacked into its `into`,
    /// exactly symmetric. Its tenants are the ERI buffer's, which
    /// [`Self::new`] sized for the plan's widest product: it allocates
    /// nothing. `basis` is not read: the call is
    /// [`EriManager::build_jk`](crate::df_eri::EriManager::build_jk)'s, so a
    /// step calls either manager alike. Timed into `times`, every GPU's
    /// stream synced at its end, the call whole is its `contract`, the
    /// broadcast and the reduce inside it.
    ///
    /// # Errors
    /// `Unsupported` before anything is enqueued: for a sum that weighs `X`
    /// (K apart, J apart, or an open shell's spin term) on a manager made
    /// without it, naming `X` and that the plan holds `G` alone; for an
    /// fp32 pass, naming `[eri] fp32_copy`; and for more sums than the ERI
    /// buffer holds, naming `[eri] mem_per_gpu`. A copy's failure or the
    /// library's refusal.
    ///
    /// # Panics
    /// If the manager's state or a slab's resident rows are held
    /// elsewhere: the caller did not declare the manager's lock.
    #[debug_requires(le!(1, d.len()), "a density at least")]
    #[debug_requires(le!(1, sums.len()), "a sum at least")]
    #[debug_requires(
        sums.iter().all(|s| s.j.len() == d.len() && s.k.len() == d.len()),
        "a weight on each density's J and K"
    )]
    #[debug_requires(
        sums.iter().all(|s| s.j.iter().chain(s.k).any(|&w| w != 0.0)),
        "every sum weighs a J or a K"
    )]
    #[debug_requires(
        sums.iter().all(|s| s.into.len() == self.n_ao * self.n_ao),
        "every sum is an n_ao × n_ao matrix"
    )]
    #[debug_requires(eq!(dims.n_ao, self.n_ao), "dims are the manager's")]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[track_caller]
    pub fn build_jk(
        &self,
        dims: &EriDims,
        _basis: &BasisSet,
        held: &mut Held<'_>,
        (d, fp32): (&[Density<'_>], bool),
        sums: &mut [JkSum<'_, '_>],
        times: Option<&mut PassTimes>,
    ) -> Status {
        if fp32 {
            return Err(Error::unsupported(
                "[eri] fp32_copy: an fp32 pass reads the slabs' fp32 copies, which the \
                 conventional ERI does not keep",
            ));
        }
        let clock = times.is_some().then(Instant::now);
        // Each sum's weights on each density through each slab: `G` takes
        // J's, `X` half J's and all of K's.
        let through_g: Vec<Vec<f64>> = sums.iter().map(|s| s.j.to_vec()).collect();
        let through_x: Vec<Vec<f64>> = (sums.iter())
            .map(|s| s.j.iter().zip(s.k).map(|(j, k)| 0.5 * j + k).collect())
            .collect();
        let weighs = |w: &[Vec<f64>]| w.iter().flatten().any(|&w| w != 0.0);
        let mut slabs = Vec::new();
        if weighs(&through_g) {
            slabs.push((Slab::G, &through_g));
        }
        if weighs(&through_x) {
            if !self.holds(Slab::X) {
                return Err(Error::unsupported(
                    "eri: K, or J apart from it, or an open shell's spin term reads the \
                     conventional ERI's X, and the plan holds G alone: it builds X for an open \
                     shell",
                ));
            }
            slabs.push((Slab::X, &through_x));
        }
        let (n, n_pp, k) = (self.n_ao, self.n_pp, sums.len());
        let l = pass_layout(n, (slabs.len(), k), self.most, self.depth);
        if l.r.bytes() > self.room.0 || l.p.bytes() > self.room.1 {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu: a product into {k} matrices through {} slab(s) needs {} \
                 bytes of the conventional ERI's buffer and {} of its staging, which the plan \
                 sized at {} and {} for its widest product",
                slabs.len(),
                l.r.bytes(),
                l.p.bytes(),
                self.room.0,
                self.room.1
            )));
        }
        let mut gpus = held.all_gpus();
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let st0 = &mut state[GPU0];
        let mut m = st0.buf.tenant(&l.r.span::<f64>(l.dense[0], n * n));
        let mut t = st0.buf.tenant(&l.r.span::<f64>(l.dense[1], n * n));
        let mut x = st0.buf.tenant(&l.r.span::<f64>(l.xs, l.x_len()));
        let mut y = st0.buf.tenant(&l.r.span::<f64>(l.ys, l.y_len()));
        // Each slab's vector of each sum, slab by slab, on gpu0's stream.
        let gpu0 = &mut *gpus[GPU0];
        for (s, (_, weights)) in slabs.iter().enumerate() {
            for (i, w) in weights.iter().enumerate() {
                let mut col = part_mut(&mut x, (s * k + i) * n_pp, n_pp);
                if w.iter().all(|&w| w == 0.0) {
                    gpu0.stream().zero(&mut col)?;
                } else {
                    combine(gpu0, n, (d, w), &mut m, &mut t)?;
                    pack(gpu0, n, &m, &mut t, &mut col)?;
                }
            }
        }
        let guards: Vec<_> = (slabs.iter())
            .map(|&(slab, _)| {
                // INVARIANT: a slab is weighed only if held, `G` always.
                let home = (self.slabs.iter().find(|h| h.slab == slab)).expect("the slab is held");
                let resident = (home.resident.try_lock())
                    .expect("a slab's resident rows are reached under the manager's lock alone");
                let host = home.host.read().unwrap_or_else(PoisonError::into_inner);
                (resident, host)
            })
            .collect();
        let homes: Vec<Homes<'_>> = (guards.iter()).map(|(r, h)| (&r[..], &h[..])).collect();
        let (x_len, y_len) = (l.x_len(), l.y_len());
        let mut y_all = part_mut(&mut y, 0, y_len);
        pass(
            &mut gpus,
            &mut state,
            &homes,
            &self.rows,
            &l,
            part(&x, 0, x_len),
            &mut y_all,
        )?;
        drop((y_all, homes));
        drop(guards);
        let gpu0 = &mut *gpus[GPU0];
        for (i, sum) in sums.iter_mut().enumerate() {
            unpack(gpu0, n, &part(&y, i * n_pp, n_pp), &mut sum.into)?;
        }
        if let (Some(times), Some(start)) = (times, clock) {
            for gpu in &gpus {
                #[allow(
                    clippy::disallowed_methods,
                    reason = "[scf] stage_sync, a measurement off by default, syncs each GPU's stream where the pass ends, so its time is the device's (docs/gpu_layer.md, \"The runtime\")"
                )]
                gpu.stream().sync()?;
            }
            *times = PassTimes {
                broadcast: Duration::ZERO,
                contract: start.elapsed(),
                reduce: Duration::ZERO,
            };
        }
        Ok(())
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
