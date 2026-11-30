//! The manager: what it holds, its sizing, B's build across the GPUs and a
//! J/K pass across them.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError, RwLock, RwLockReadGuard};
use std::time::{Duration, Instant};

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core::{eq, le};
use fb_core_gpu::budget::{
    Budget, DeviceBuf, HeapSlab, Kind, Lease, LockId, ManagerId, PinnedBuf, PinnedTenant,
};
use fb_core_gpu::device::{DeviceSlice, ForkStream, PartMut, all_reduce, reduce};
use fb_core_gpu::flow::{Held, StepStreams, fan_out};

use super::builder::gpu_build;
use super::layout::{batches, jk_layout, ring_layout, scratch_layout, share, widest};
use super::pass::gpu_pass;
use super::{BUILD_STAGING_BYTES, DEFAULT_MEM_PER_GPU, Density, EriDims, GPU0, PASS_STAGING_BYTES};

/// One GPU's part of the manager's state.
pub(crate) struct GpuState {
    /// The ERI buffer.
    pub(crate) buf: DeviceBuf<u8>,
    /// Its pinned staging.
    pub(crate) pinned: PinnedBuf<u8>,
    /// Its resident rows of B: the first of its share, packed as on the
    /// host.
    pub(crate) resident: DeviceBuf<f64>,
    /// The manager's own streams, one per buffer of a pass's ring, each
    /// forked from and joined into the GPU's stream. Made on the first
    /// run.
    pub(crate) ring: Vec<ForkStream>,
}

/// What one J/K pass took, stage by stage: a measurement, filled by
/// [`EriManager::build_jk`] when it is handed one. The pass then syncs
/// every GPU's stream where a stage ends, so each time is the device's and
/// no stage overlaps the next. The three are consecutive, from the call's
/// first statement to its last sync.
#[derive(Clone, Copy, Debug, Default)]
pub struct PassTimes {
    /// The densities' crossing from gpu0 to the other GPUs through the
    /// host; next to nothing on one GPU, or when every GPU holds its own.
    pub broadcast: Duration,
    /// Every GPU's share of B, resident or through its ring, contracted
    /// into its fragments: to the slowest GPU's last contraction.
    pub contract: Duration,
    /// The fragments' sum onto gpu0 or onto every GPU, to the last GPU's
    /// part of it; on one GPU the fragments' copy.
    pub reduce: Duration,
}

/// The time since `clock`, and `clock` moved to now; zero with no clock.
fn lap(clock: &mut Option<Instant>) -> Duration {
    clock.as_mut().map_or(Duration::ZERO, |last| {
        let now = Instant::now();
        now.duration_since(std::mem::replace(last, now))
    })
}

/// The density-fitted integrals and what builds J and K from them: the
/// `eri` step's `Output` (`fb_steps::EriStep`), allocated by [`Self::new`],
/// built by [`Self::build`] and read through [`Self::build_jk`]
/// (`docs/programming_model.md`, "The EriManager", has the model's
/// contract: who declares what, and who owns which result).
///
/// # What it holds
///
#[doc = include_str!("figures/eri_holds.svg")]
///
/// - **B, once, on the host heap** ([`Self::b`]): the fitted tensor
///   `B[Q][μν] = Σ_P L⁻¹[Q][P] (P|μν)`, `n_aux` rows of the `n_col`
///   spherical pair columns, each shell pair's block once. When every row
///   is resident on the GPUs the host copy is the build's alone: the
///   first pass, having filled the rows, gives its pages back ("The host
///   copy", below).
/// - **Resident rows of B on every GPU** ([`Self::resident_rows`]): the
///   first rows of the GPU's share, as many as the GPU's device cap leaves
///   once every step is budgeted, or with `[eri] mem_per_gpu` set as many
///   as it leaves room for beside the ERI buffer, in one device buffer of
///   their own, packed as on the host. The first pass after a build fills them; every
///   later pass reads them where they are.
/// - **L on every GPU**: the metric's Cholesky factor, `n_aux × n_aux`.
///   Each GPU fits against its own.
/// - **The ERI buffer on every GPU**, one device buffer within `[eri]
///   mem_per_gpu`, and its pinned staging on the host, both carved into
///   tenants ([`DeviceBuf::tenant`], [`PinnedBuf::tenant`]).
/// - **Streams of its own on every GPU**, made on `eri`'s first run: one
///   [`ForkStream`] per buffer of a pass's ring, whose fork and join
///   events order the ring buffer's stream against the GPU's.
///
/// B and L are immutable after `eri`'s run, but for the host copy's pages
/// going back. The rest sits behind a `Mutex`
/// that is only ever `try_lock`ed, under the manager's lock, which a
/// reader that calls [`Self::build_jk`] declares beside every GPU's and
/// the wrapper takes. The manager itself takes no lock.
///
/// # The host copy
///
/// A plan in which **every GPU holds its whole share of B's rows** reads
/// the host copy once, in the pass that fills them, so that pass ends by
/// giving the slab's pages back to the system
/// ([`HeapSlab::give_back`]): the host holds B for the build and the
/// first pass, and the calculation's B is the GPUs'. The slab itself
/// stays, so a rebuild (a replay) writes B into the same addresses,
/// taking the pages again as it touches them and allocating nothing, and
/// the pass after it gives them back again.
///
/// - **It is the budget's decision, not the run's.** `mem_budget`
///   declares B's bytes as given back ([`Budget::give_back`]): with
///   `[eri] mem_per_gpu` set, when the limit holds every GPU's share;
///   unset, always, and the final node keeps them unless every GPU's
///   remainder was granted its whole share. The table prints the
///   decision and [`Self::build`] reads it from its lease, so a dry
///   budget held to the run's caps says what the run does.
/// - **The plan's peak is unchanged.** The build needs all of B on the
///   host, so the bytes stay in `eri`'s heap column and against the host
///   cap; what changes is the table's total once given back, and the
///   host's memory from the first pass on.
/// - **A GPU short of its share keeps the host copy whole**, on every
///   GPU count: each GPU's rows are its own share's, so the rows one
///   card lacks are streamed from the host on every pass, and the slab
///   is not cut down to them.
/// - **Nothing reads [`Self::b`] after the first pass** of such a plan:
///   it is `None` there. A reader before any pass has it.
///
/// # Built over pairs, contracted over aux functions
///
#[doc = include_str!("figures/eri_b_layout.svg")]
///
/// [`Self::build`] builds B a pair batch at a time: a pair column depends on
/// every aux function, so columns are what can be fitted alone, and each
/// GPU writes its own contiguous run of them. [`Self::build_jk`] contracts
/// B an aux batch at a time: J and K are sums over aux functions, so each
/// GPU takes a fixed, contiguous share of the rows, the `g`-th of `n`
/// ranges with the first `n_aux % n` one row longer. The share's resident
/// rows are gathered where they lie; the rest is uploaded through a ring
/// on every pass, and that host copy and upload are half of a streamed
/// pass's time (gly20 cc-pVDZ on two A100s, release: 2.28 s a pass
/// streamed, 1.07 s with every row resident;
/// `docs/programming_model.md`, "What the chain measured").
///
/// # The ERI buffer
///
/// `eri`'s build and every later J/K pass run in the same buffer, one
/// after the other, since the DAG orders `eri` before every reader. Each
/// carves it by its own layout, from the buffer's first byte:
///
#[doc = include_str!("figures/eri_buffer_tenants.svg")]
///
/// - **During `eri`'s run**, the build's ring: per ring buffer, its cells
///   and its pair batch on the device, and in pinned memory the fitted
///   batch on its way down and the cells of each aux momentum.
/// - **During a pass**: the gather weights (written once, at the end of
///   the build), a copy of each density for a GPU that is not gpu0, the J
///   and K fragments, one aux batch's work (every `B_Q C`, or `B_Q D`) and
///   its γ, and the pass's ring: per ring buffer, the gather tables, an
///   aux batch's packed rows and the squares gathered from them. Pinned
///   memory holds the ring's host ends and, on several GPUs, the host ends
///   of the densities and of the J and K fragments (the fragments' are
///   used only by logical GPUs sharing a device, whose reduction crosses
///   the host).
///
/// It is held for the whole calculation, and so are the resident rows, so
/// what they take is not available to later steps, and the budget table
/// shows both in `eri`'s row.
///
/// # Sizing
///
/// `[eri] mem_per_gpu`, set, is the limit of one GPU's ERI buffer and its
/// resident rows together. `eri`'s `mem_budget` picks the two batch widths
/// from it, then the resident rows from what the buffer leaves, and each
/// is charged at what it uses, the buffer at the wider of its two layouts,
/// never at the limit. Unset, the buffer's limit is
/// [`DEFAULT_MEM_PER_GPU`](super::DEFAULT_MEM_PER_GPU), 2 GiB, and the
/// resident rows are not inside it: the step claims the remainder of each
/// GPU's device cap ([`Budget::remainder`]), and the budget's final node
/// grants it the whole rows the cap leaves once every step is budgeted.
///
/// - **The pair batch width** ([`Self::width`]), in pair columns: the
///   widest whose build ring fits the limit and whose fitted batch fits
///   one pinned buffer of 64 MiB, and never under one pair of the widest
///   class.
/// - **The aux batch width** ([`Self::jk_width`]), in rows of B: the
///   widest whose pass fits the limit, never past a GPU's share nor past
///   what one pinned buffer of 128 MiB holds.
/// - **The resident rows** ([`Self::resident_rows`]), per GPU: as many
///   rows of B as the limit less the buffer holds, or, the key unset, as
///   the device cap less every step's budget holds; up to its whole share.
///
/// So pinned staging does not grow with the limit: a batch is one copy,
/// never wider than its staging buffer. Page-locking costs about 0.9 s per
/// GiB, and each ring page-locks a buffer for each of its depth, while the
/// build's time is flat in the width well below 64 MiB (`docs/memory.md`,
/// "Batched only").
///
/// | `mem_per_gpu` | Gives |
/// |---|---|
/// | Below [`Self::least_mem_per_gpu`] | A refusal naming `[eri]`'s key, its value and the least it needs |
/// | About that | Narrow pair batches and narrow aux batches, a width of one logged at `warn`: the tests' many-batch case on water |
/// | More | Wider batches, up to what a staging buffer holds; past that, resident rows, up to every GPU's whole share; past that, nothing |
/// | Unset | The batches of 2 GiB, a fixed constant, and every row of B the device cap then leaves: at least the rows 2 GiB would have held whenever that plan fits, and a plan is refused only if it is without a resident row |
///
/// **The unset key never costs a plan.** The claim charges nothing, so the
/// plan is accepted or refused on the buffer at 2 GiB's widths and no
/// resident row; and whenever the plan with 2 GiB's rows charged fits its
/// cap, the cap leaves those rows' bytes at least, so no fewer are
/// resident. The grant is a function of the cap and the plan, the same on
/// a dry budget held to the run's cap and in the budget table, its
/// `remainder` row; a dry budget with a defaulted cap has no card to read
/// and reports every row.
pub struct EriManager {
    n_aux: usize,
    n_col: usize,
    width: usize,
    batches: usize,
    depth: usize,
    jk_width: usize,
    /// The densities a pass's buffers are sized for.
    densities: usize,
    /// Each GPU's resident rows of B.
    resident: Vec<usize>,
    /// `[eri] schwarz_threshold`: the screen's.
    threshold: f64,
    l: Vec<DeviceBuf<f64>>,
    /// B's slab. Written by the build; read by a pass under the manager's
    /// lock; its pages given back under the write half by the pass that
    /// filled every row.
    b: RwLock<HeapSlab<f64>>,
    /// Whether the slab holds B: from a build until its pages are given
    /// back.
    on_host: AtomicBool,
    /// The budget's decision, read from the lease by the first build:
    /// whether the pass that fills the resident rows gives the host copy's
    /// pages back.
    gives_back: bool,
    state: Mutex<Vec<GpuState>>,
    /// The J/K passes made since B was built: zeroed by `eri`'s run,
    /// counted by [`Self::build_jk`] under the manager's lock.
    passes: AtomicUsize,
    /// The shell pairs the screen dropped in the last build.
    dropped: usize,
}

impl EriManager {
    /// The least `[eri] mem_per_gpu` holds a batch at, bytes, at a ring of
    /// `ring` and passes of at most `densities` densities: the build's
    /// ring at a width of one pair, or a J/K pass's ring at aux batches of
    /// one row, whichever is larger.
    #[must_use]
    pub fn least_mem_per_gpu(dims: &EriDims, densities: usize, ring: usize) -> u64 {
        let least = dims.classes.iter().map(|c| c.sph()).max().unwrap_or(1);
        (ring_layout(dims, least, ring).r.bytes())
            .max(jk_layout(dims, densities, 1, ring).r.bytes()) as u64
    }

    /// The manager of `dims`, all of it allocated through `budget`, on
    /// every GPU of it: L, B's slab on the host heap, each GPU's ERI
    /// buffer and resident rows of B within `mem_per_gpu` bytes, its pinned
    /// staging, and the build's scratch declared. With no `mem_per_gpu`
    /// (`[eri]`'s key unset) the buffer is within
    /// [`DEFAULT_MEM_PER_GPU`] and the resident rows are each GPU's claim
    /// on what its device cap leaves ([`Budget::remainder`]), up to its
    /// share, known at the budget's final node and taken by the first
    /// [`Self::build`]. `ring` is the depth of the build's ring
    /// and of a pass's, `densities` the most densities a pass takes (an
    /// open shell's two spin factors, a closed shell's one), and
    /// `schwarz_threshold` the build's screen. The two batch widths are
    /// picked here ("Sizing", on [`EriManager`]); a width of one is logged
    /// at `warn`. It declares no lock: the step that owns it does.
    #[debug_requires(le!(1, ring) && le!(ring, 2), "a ring of one or two")]
    #[debug_requires(
        le!(1, densities) && le!(densities, 2),
        "one density, or an open shell's two"
    )]
    #[debug_requires(
        le!(
            Self::least_mem_per_gpu(dims, densities, ring),
            mem_per_gpu.unwrap_or(DEFAULT_MEM_PER_GPU)
        ),
        "the limit holds a batch"
    )]
    #[debug_requires(
        schwarz_threshold >= 0.0 && schwarz_threshold.is_finite(),
        "the screen's threshold is a finite number at least 0"
    )]
    #[must_use]
    pub fn new(
        dims: &EriDims,
        densities: usize,
        ring: usize,
        mem_per_gpu: Option<u64>,
        schwarz_threshold: f64,
        budget: &Budget<'_>,
    ) -> EriManager {
        let (d, depth) = (dims, ring);
        let limit = mem_per_gpu.unwrap_or(DEFAULT_MEM_PER_GPU);
        let (q, n2) = (d.n_aux, d.n_ao * d.n_ao);
        let n_gpus = budget.gpus();
        // The pair batch width: the widest whose ring fits the limit and
        // whose fitted batch fits one pinned buffer.
        let least = d.classes.iter().map(|c| c.sph()).max().unwrap_or(1);
        let most = d
            .classes
            .iter()
            .map(|c| c.n_pair * c.sph())
            .max()
            .unwrap_or(1)
            .min(i32::MAX as usize / q.max(1))
            .min(BUILD_STAGING_BYTES / (8 * q.max(1)))
            .max(least);
        let width = widest(least, most, &|w| {
            ring_layout(d, w, depth).r.bytes() as u64 <= limit
        });
        // The aux batch width: the widest whose pass fits the limit; never
        // past a share, nor past what one pinned buffer holds.
        let longest = (0..n_gpus).map(|g| share(q, g, n_gpus).len()).max();
        let most_p = longest
            .unwrap_or(1)
            .min(i32::MAX as usize / n2.max(1))
            .min(PASS_STAGING_BYTES / (8 * d.n_col.max(1)))
            .max(1);
        let jk_width = widest(1, most_p, &|p| {
            jk_layout(d, densities, p, depth).r.bytes() as u64 <= limit
        });
        if (width == least && most > least) || (jk_width == 1 && most_p > 1) {
            log::warn!("step 'eri': [eri] mem_per_gpu = {limit} gives a batch width of one");
        }

        let sl = scratch_layout(d);
        let (ring, jk) = (
            ring_layout(d, width, depth),
            jk_layout(d, densities, jk_width, depth),
        );
        // The resident rows: what the limit less the buffer holds, up to
        // a GPU's whole share; with no limit set, none here, and the
        // GPU's remainder claimed for them below.
        let buf_bytes = ring.r.bytes().max(jk.r.bytes());
        let room = match mem_per_gpu {
            Some(limit) => (limit as usize).saturating_sub(buf_bytes) / (8 * d.n_col.max(1)),
            None => 0,
        };
        let resident: Vec<usize> = (0..n_gpus)
            .map(|g| room.min(share(q, g, n_gpus).len()))
            .collect();
        let mut l = Vec::new();
        let mut gpus = Vec::new();
        for (gpu, &rows) in resident.iter().enumerate() {
            budget.scratch(gpu, Kind::Device, sl.device.bytes());
            budget.scratch(gpu, Kind::Pinned, sl.pinned.bytes());
            l.push(budget.device(gpu, q * q));
            // What is charged is what is used, never the limit.
            gpus.push(GpuState {
                buf: budget.device(gpu, buf_bytes),
                pinned: budget.pinned(gpu, ring.p.bytes().max(jk.p.bytes())),
                resident: budget.device(gpu, rows * d.n_col),
                ring: Vec::new(),
            });
            let most = share(q, gpu, n_gpus).len();
            if mem_per_gpu.is_none() && most > 0 && d.n_col > 0 {
                budget.remainder(gpu, 8 * d.n_col, most);
            }
        }
        // B's home: one slab on the host heap, at the unscreened bound.
        let b = budget.heap(d.n_col * q);
        // With every row resident on its GPU the slab is the build's
        // alone. A limit says so here; with none the final node does, by
        // each GPU's grant.
        let whole =
            (resident.iter().enumerate()).all(|(g, &rows)| rows == share(q, g, n_gpus).len());
        if d.n_col * q > 0 && (mem_per_gpu.is_none() || whole) {
            budget.give_back(8 * d.n_col * q);
        }
        EriManager {
            n_aux: q,
            n_col: d.n_col,
            width,
            batches: batches(d, width).len(),
            depth,
            jk_width,
            densities,
            resident,
            threshold: schwarz_threshold,
            l,
            b: RwLock::new(b),
            on_host: AtomicBool::new(true),
            gives_back: false,
            state: Mutex::new(gpus),
            passes: AtomicUsize::new(0),
            dropped: 0,
        }
    }

    /// Build B: factor `metric`, the fitting metric (P|Q) on each GPU of
    /// `streams`, on every GPU, and build the fitted tensor,
    ///
    /// ```text
    /// B[Q][μν] = Σ_P L⁻¹[Q][P] (P|μν)
    /// ```
    ///
    /// with L the metric's Cholesky factor, into the manager's slab on the host
    /// heap. What the manager then holds, and how it is sized, is on
    /// [`EriManager`]; this section is the build.
    ///
    /// # B is built over pairs
    ///
    /// A pair column of B depends on every P, so a batch of P cannot be fitted
    /// alone; a batch of pairs can. A pair batch is a run of one class's shell
    /// pairs, at most the pair batch width in columns ([`EriManager::width`]),
    /// and the batches partition B's pair columns, which is checked when the
    /// list is made. Each GPU takes a contiguous run of batches, the `g`-th of
    /// `n` equal runs of the list, and so one contiguous range of columns in
    /// every row of B: the rows are cut at the GPUs' column boundaries by
    /// `split_at_mut`, and each GPU scatters into its own slices, safe code
    /// with no shared pointer. No GPU needs anything from another
    /// ([`EriManager`] draws the cut).
    ///
    /// **(μν|P) is spherical from the kernel.** `ssperi3<la, lb, lP>`
    /// ([`three_center_spherical_class`]) writes all three indices as real
    /// solid harmonics, each pair's block at its spherical pair column, the
    /// layout the fit reads. No bra transform runs, and the ring holds no
    /// Cartesian batch and no transform scratch. It is plain FP64.
    ///
    /// # The screen
    ///
    /// At a positive `[eri] schwarz_threshold`, each class's records' dressed
    /// Schwarz bounds are formed on the GPU ([`record_bound`]), read on the
    /// host once, before the first batch, and summed per shell pair. A pair
    /// whose sum is under the threshold has no cells: the ring buffer its
    /// batch is written into is zeroed first, and its columns of B are zero
    /// ([`EriManager::dropped_pairs`] counts them). The sum is at least
    /// `sqrt((mn|mn))` for every Cartesian `m`, `n` of the pair, and the fit is
    /// a projection, `Σ_Q B_Q,mn² <= (mn|mn)`, so a dropped column is that
    /// small. B and the ring stay at the unscreened bound `dims` gives, so the
    /// budget does not depend on the threshold, and 0 is the unscreened build.
    ///
    /// # The build's ring
    ///
    /// `[eri] ring` pair batches are in flight on each GPU, two or one. Each
    /// ring buffer has one of the step's streams to itself, and a batch goes
    /// round in four moves:
    ///
    /// 1. **Cells, on the host.** The batch's kept pairs crossed with every
    ///    aux shell of one momentum, written into the ring buffer's pinned
    ///    cells.
    /// 2. **Kernels, on the ring buffer's stream.** The cells' upload and the
    ///    three-centre kernels, one launch per aux momentum, into the buffer's
    ///    batch of `n_aux ×` its columns.
    /// 3. **The fit, on the GPU's stream.** `B ← L⁻¹ B` in place, a blocked
    ///    triangular solve, after the ring buffer's stream is joined into
    ///    the GPU's behind the kernels ([`ForkStream::join_into`]).
    /// 4. **The download, on the ring buffer's stream,** forked from the
    ///    GPU's behind the fit ([`ForkStream::fork_from`]). The host waits on the
    ///    download's `Pending`, joined with the batch's cell uploads, which
    ///    waits for that stream alone, then scatters the
    ///    batch, transposed, into its columns of B and writes the buffer's
    ///    pinned bytes again.
    ///
    #[doc = include_str!("figures/eri_build_ring.svg")]
    ///
    /// The metric's factorization goes on the GPU's stream before the loop and
    /// overlaps the first batch's kernels. Before the first batch each GPU
    /// also forms its shell table, aux records and each class's records on the
    /// first ring stream, in the step's scratch, each other ring stream
    /// forked from it, and after the last it writes
    /// the gather weights a J/K pass reads and checks the factorization's flag
    /// on the host: a metric that is not positive definite is a numerical
    /// error naming the GPU and the leading minor.
    ///
    /// **Largest kernel stack first.** A GPU launches its batches by their
    /// class's `(la + lb, la)`, descending, and each batch's aux momenta from
    /// the highest, so the first launch on each ring stream is the largest it
    /// makes and every later one fits the stack that launch took
    /// (`docs/memory.md`, "Caps and margins"). Each batch's columns are its
    /// own, so the order moves no element of B.
    ///
    /// It takes no lock: every GPU's guard and the manager's come in
    /// `held`, taken by the wrapper for the step that owns the manager;
    /// `streams` is that step's, a stream per ring buffer on every GPU, and
    /// `scratch` its lease, declared by [`Self::new`]. Whoever fans out,
    /// joins: every GPU's batches are in B before it returns. No pass has
    /// read the new B, so [`Self::passes`] is zero again, and the next
    /// pass fills the resident rows from it. The first build takes each
    /// GPU's granted remainder ([`Lease::remainder`]) as its resident
    /// rows, when `[eri] mem_per_gpu` is unset. Every build reads from the
    /// lease whether the budget gives B's host bytes back
    /// ([`Lease::given_back`]); where it does, the slab's pages are taken
    /// again here as the batches are written ("The host copy", on
    /// [`EriManager`]).
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure; `Numerical` for a
    /// metric that is not positive definite, naming the GPU and the
    /// leading minor.
    ///
    /// # Panics
    /// If the budget gives B's host bytes back while a GPU is short of
    /// its share of the rows: the ledger and the manager disagree on what
    /// is resident, and a pass would read rows nothing holds.
    #[debug_requires(
        le!(1, streams.gpus().len()) && le!(streams.gpus().len(), metric.len()),
        "the build runs on a device, the metric on every GPU of it"
    )]
    pub fn build(
        &mut self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        metric: &[DeviceBuf<f64>],
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let d = dims;
        let all = batches(d, self.width);
        let n_gpus = streams.gpus().len();
        // Each GPU's contiguous run of batches, and so of columns.
        let runs: Vec<Range<usize>> = (0..n_gpus).map(|g| share(all.len(), g, n_gpus)).collect();
        let col_of = |i: usize| all.get(i).map_or(d.n_col, |b| b.first_col);
        // B's rows cut at the GPUs' column boundaries: each GPU's slices
        // are its own columns of every row.
        let mut rows: Vec<Vec<&mut [f64]>> = (0..n_gpus).map(|_| Vec::new()).collect();
        // The slab is B's again from here; pages a pass gave back are
        // taken as they are written.
        *self.on_host.get_mut() = true;
        let b = self.b.get_mut().unwrap_or_else(PoisonError::into_inner);
        for row in b.chunks_mut(d.n_col.max(1)) {
            let mut rest = row;
            for (g, run) in runs.iter().enumerate() {
                let (mine, after) = rest.split_at_mut(col_of(run.end) - col_of(run.start));
                rows[g].push(mine);
                rest = after;
            }
        }
        let (width, depth, threshold) = (self.width, self.depth, self.threshold);
        // B is built again: no pass has read it yet.
        *self.passes.get_mut() = 0;
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        // The rows the final node granted from each GPU's remainder: this
        // manager's from its first build on.
        for (gpu, st) in state.iter_mut().enumerate() {
            if let Some(rows) = scratch.remainder::<f64>(gpu) {
                self.resident[gpu] = rows.len() / d.n_col;
                st.resident = rows;
            }
        }
        self.gives_back = scratch.given_back() > 0;
        let whole = (self.resident.iter().enumerate())
            .all(|(g, &rows)| rows == share(self.n_aux, g, n_gpus).len());
        assert!(
            whole || !self.gives_back,
            "the budget gives B's host copy back with resident rows {:?} of {}",
            self.resident,
            self.n_aux
        );
        let work: Vec<_> = held
            .all_gpus()
            .into_iter()
            .zip(streams.gpus())
            .zip(state.iter_mut())
            .zip(self.l.iter_mut())
            .zip(rows)
            .zip(&runs)
            .collect();
        // Whoever fans out, joins: every GPU's batches are in B, and its
        // streams joined, before this returns.
        let dropped = fan_out(work, |(((((gpu, streams), st), l), rows), run)| {
            let mine = &all[run.clone()];
            let first = col_of(run.start);
            gpu_build(
                d,
                bases,
                threshold,
                &metric[streams.gpu()],
                gpu,
                streams,
                st,
                l,
                scratch,
                (width, depth),
                mine,
                (rows, first),
            )
        })?;
        // Every GPU screens every pair alike; gpu0's count is the build's.
        self.dropped = dropped[GPU0];
        Ok(())
    }

    /// The aux functions: B's rows.
    #[must_use]
    pub fn n_aux(&self) -> usize {
        self.n_aux
    }

    /// The spherical pair columns: B's row length.
    #[must_use]
    pub fn n_col(&self) -> usize {
        self.n_col
    }

    /// B on the host, `n_aux` rows of `n_col`, pair-fastest, behind the
    /// read half of its lock; `None` once a pass has given the host
    /// copy's pages back, every row being resident on the GPUs ("The
    /// host copy", on [`EriManager`]), until the next build. The guard is
    /// not held across [`Self::build_jk`].
    #[must_use]
    pub fn b(&self) -> Option<RwLockReadGuard<'_, HeapSlab<f64>>> {
        let b = self.b.read().unwrap_or_else(PoisonError::into_inner);
        self.on_host.load(Ordering::Acquire).then_some(b)
    }

    /// The pair batch width `[eri] mem_per_gpu` gave, in pair columns.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// The pair batches B was built in.
    #[must_use]
    pub fn batches(&self) -> usize {
        self.batches
    }

    /// The aux batch width of a J/K pass, in rows of B.
    #[must_use]
    pub fn jk_width(&self) -> usize {
        self.jk_width
    }

    /// Each GPU's resident rows of B, the first of its share of the rows:
    /// what `[eri] mem_per_gpu` left room for beside the ERI buffer. With
    /// the key unset they are the GPU's granted remainder, zero here until
    /// the first [`Self::build`] takes it; before a run, or on a dry
    /// budget, the ledger has the grant's bytes
    /// ([`Ledger::remainder`](fb_core_gpu::budget::Ledger::remainder)).
    #[must_use]
    pub fn resident_rows(&self) -> &[usize] {
        &self.resident
    }

    /// The shell pairs `[eri] schwarz_threshold` dropped from B's build:
    /// their columns are zero.
    #[must_use]
    pub fn dropped_pairs(&self) -> usize {
        self.dropped
    }

    /// The J/K passes [`Self::build_jk`] has finished since B was last
    /// built: an SCF's iterations, when it is the one reader.
    #[must_use]
    pub fn passes(&self) -> usize {
        self.passes.load(Ordering::Relaxed)
    }

    /// J and K for each density of `d`, on gpu0, into the caller's `j` and
    /// `k`: one J/K pass,
    ///
    /// ```text
    /// J = Σ_Q B_Q (B_Q · D)        K = Σ_Q B_Q D B_Q
    /// ```
    ///
    /// with `B_Q` row `Q` of B as a square matrix. `d[i]` is density `i`,
    /// `j[i]` and `k[i]` its J and K: each one element, on gpu0, or one
    /// per GPU, gpu0 first, for a caller replicated on every GPU, which
    /// holds the same matrix on each and is left J and K on each. It takes
    /// no lock: the GPU
    /// guards and the manager's come in `held`, taken by the wrapper;
    /// `dims` and `basis` are the ones it was made and built for. It reads
    /// the densities and writes `j` and `k`, and keeps nothing of the
    /// caller's.
    ///
    /// # Across the GPUs
    ///
    #[doc = include_str!("figures/eri_pass_gpus.svg")]
    ///
    /// 1. **The densities cross through the host**, on several GPUs, when
    ///    they are given on gpu0 alone; given on every GPU, nothing
    ///    crosses and each GPU reads its own.
    ///    Each matrix given, D or the factor C, is downloaded from gpu0 on
    ///    the manager's first stream, forked from gpu0's stream behind the
    ///    caller's work, and its one host end is uploaded to
    ///    every other GPU in one `Pending`.
    /// 2. **Every GPU contracts its own share of B's rows**
    ///    ([`fan_out`]) into its fragments of J and K, its resident rows
    ///    where they lie and the rest through the pass's ring, below. gpu0 reads the caller's matrices, every other GPU
    ///    its copies.
    /// 3. **The fragments are reduced onto gpu0** by the collectives
    ///    library ([`reduce`]): each GPU's half of the sum goes on its
    ///    own stream, behind its contractions, gpu0's writing `j` and `k`,
    ///    and nothing crosses the host or waits on it. The sum's order is
    ///    the library's, so J and K differ from a sum in GPU order by
    ///    rounding, at most `n_gpus × ε × Σ_g |fragment_g|` an element. On
    ///    one GPU its fragments are the result, copied on the GPU's
    ///    stream. Logical GPUs sharing one device, a test facility, form
    ///    no clique: their fragments are downloaded on each GPU's
    ///    manager stream, summed on the host in gpu0's pinned staging in
    ///    GPU order, and uploaded into `j` and `k`. Given `j` and `k` on
    ///    every GPU, the sum goes onto each instead: the collectives'
    ///    all-reduce ([`all_reduce`]), every GPU handed the same bits, or
    ///    the logical GPUs' one host end uploaded to each.
    ///
    /// The pass joins the manager's streams before it returns: the wrapper
    /// does not know them.
    ///
    /// **Timed**, with `times` given (`[scf] stage_sync`, a measurement):
    /// each GPU's stream is synced behind its last contraction, in its
    /// thread of the fan-out, and every GPU's again behind the reduction,
    /// and `times` is left the three stages' wall times. Without it the
    /// pass adds no sync and reads no clock.
    ///
    /// # The pass's ring
    ///
    /// A GPU's share is contracted in aux batches of [`Self::jk_width`]
    /// rows, its resident rows' and then the rest's, each through one of
    /// the pass's ring buffers, `[eri] ring` of them, each with a pinned
    /// end and a stream of the manager's own. A batch of rows that are not
    /// resident is streamed:
    ///
    /// 1. **The host copy.** The batch's rows of B are copied into the
    ///    ring buffer's pinned end, once the upload that last read those
    ///    bytes has run: a wait on that upload's `Pending`, joined with the
    ///    gather tables' upload, its stream alone.
    /// 2. **The upload and the gather, on the ring buffer's stream.** The
    ///    packed rows go up and [`packed_gather`] spreads each into a
    ///    square `n_ao × n_ao` matrix, the stream forked from the GPU's
    ///    behind the contraction that last read the buffer.
    /// 3. **The contraction, on the GPU's stream,** the ring buffer's
    ///    stream joined into it behind the gather.
    ///
    #[doc = include_str!("figures/eri_pass_ring.svg")]
    ///
    /// So a batch's host copy and its upload both run while the batch
    /// before is contracted, and the GPU never waits for the host.
    ///
    /// **A batch of resident rows** ([`Self::resident_rows`], the first of
    /// the share) makes neither move 1 nor the upload: its gather reads the rows where they lie on the GPU, into
    /// the ring buffer's squares, and the host waits only on the gather
    /// tables' upload. The first pass after a build ([`Self::passes`] at
    /// zero) fills them: it streams those batches as above, uploading each
    /// into its place among the resident rows rather than into the ring
    /// buffer, so making the resident copy costs no pass of its own.
    /// Where the budget gives B's host bytes back, every row resident,
    /// that pass ends by giving the slab's pages back, its uploads done
    /// ("The host copy", on [`EriManager`]); a later pass reads no host
    /// row.
    ///
    /// A batch's rows are the same doubles on the GPU however they got
    /// there, so a pass's J and K depend on the resident rows only through
    /// where the batches are cut: with every row resident, or none, or
    /// whole batches of them, the batches are the streamed pass's and so
    /// are J and K; otherwise the resident rows' last batch is short and
    /// the aux sum is reassociated, rounding of at most
    /// `n_batches × ε × Σ_Q |term_Q|` an element.
    ///
    /// # The contractions
    ///
    /// An aux batch is uploaded and gathered once, and contracted with each
    /// density in turn. From [`Density::Occupied`], the factor C of
    /// `D = 2 C Cᵀ`:
    ///
    /// ```text
    /// M_Q = B_Q C              one batched gemm; the blocks side by side are M
    /// γ_Q = 2 M_Q · C          one gemv: γ_Q = B_Q · D
    /// J  += Σ_Q γ_Q B_Q        one gemv
    /// K  += 2 M Mᵀ             a syrk on CUDA, a gemm on HIP
    /// ```
    ///
    /// The syrk writes K's lower triangle alone, mirrored on the GPU's
    /// stream once the pass's batches are done; which of the two is used is
    /// whichever measured faster on the backend. From [`Density::Dense`]:
    ///
    /// ```text
    /// γ_Q = B_Q · D            one gemv
    /// J  += Σ_Q γ_Q B_Q        one gemv
    /// K  += Σ_Q (B_Q D) B_Qᵀ   one batched gemm for every B_Q D, then one gemm
    /// ```
    ///
    /// From D, K costs two `n_aux × n_ao³` products; from C, two
    /// `n_aux × n_ao² × n_occ` ones, and J comes from the same
    /// half-transformed B.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If a guard of [`Self::b`] is held across the
    /// pass that gives the host copy back.
    #[allow(
        clippy::too_many_arguments,
        reason = "a pass's operands, and the meter a timed one fills"
    )]
    #[debug_requires(
        le!(1, d.len()) && le!(d.len(), self.densities),
        "one density, or an open shell's two: the pass's buffers are sized for them"
    )]
    #[debug_requires(
        eq!(j.len(), d.len()) && eq!(k.len(), d.len()),
        "one J and one K per density"
    )]
    #[debug_requires(
        d.iter().zip(j.iter().zip(k.iter())).all(|(d, (j, k))| {
            let gpus = held.taken().iter().filter(|l| matches!(l, LockId::Gpu(_))).count();
            (d.len() == 1 || d.len() == gpus) && j.len() == d.len() && k.len() == d.len()
        }),
        "each density, its J and its K on gpu0 alone or on every GPU"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[track_caller]
    pub fn build_jk(
        &self,
        dims: &EriDims,
        basis: &BasisSet,
        held: &mut Held<'_>,
        d: &[Vec<Density<'_>>],
        j: &mut [Vec<PartMut<'_, f64>>],
        k: &mut [Vec<PartMut<'_, f64>>],
        times: Option<&mut PassTimes>,
    ) -> Status {
        let timed = times.is_some();
        let mut clock = timed.then(Instant::now);
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let n2 = dims.n_ao * dims.n_ao;
        let layout = jk_layout(dims, self.densities, self.jk_width, self.depth);
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        let shares: Vec<Range<usize>> = (0..n_gpus).map(|g| share(self.n_aux, g, n_gpus)).collect();

        // Whether every GPU holds the densities, and so takes J and K:
        // the caller's turn is replicated. On one GPU both are true.
        let replicated = d[0].len() == n_gpus;
        // Each density, or its factor, on gpu0 alone reaches the other
        // GPUs through the host: a download from gpu0 on the manager's
        // stream after the caller's work, then one host end uploaded to
        // every other GPU in one `Pending`.
        if !replicated {
            state[GPU0].ring[0].fork_from(gpus[GPU0].stream())?;
            for (i, density) in d.iter().enumerate() {
                let m = density[GPU0].matrix();
                let st0 = &mut state[GPU0];
                let h_d = st0
                    .pinned
                    .tenant(&layout.p.span::<f64>(layout.h_d[i], m.len()));
                let h_d = ring_wait!(st0.ring[0].stream().download(h_d, &m)?)?;
                let mut here: Vec<_> = state
                    .iter_mut()
                    .skip(1)
                    .map(|st| st.buf.tenant(&layout.r.span::<f64>(layout.d[i], m.len())))
                    .collect();
                let mut copies = state[1].ring[0].stream().upload(&mut here[0], h_d)?;
                for (st, dst) in state.iter().skip(2).zip(here.iter_mut().skip(1)) {
                    copies = copies.and_upload(&st.ring[0], dst)?;
                }
                drop(ring_wait!(copies)?);
            }
        }
        let broadcast = lap(&mut clock);
        // Each GPU's own densities, where it holds them.
        let on_gpu = |g: usize| -> Option<Vec<Density<'_>>> {
            (replicated || g == GPU0).then(|| d.iter().map(|each| each[g]).collect())
        };
        let shapes = on_gpu(GPU0).unwrap_or_default();
        // The host copy while it is B; given back, every row is resident
        // and filled, and no batch reads the host.
        let host = self.b.read().unwrap_or_else(PoisonError::into_inner);
        let b = if self.on_host.load(Ordering::Acquire) {
            &host[..]
        } else {
            &[]
        };
        let work: Vec<_> = gpus.iter_mut().zip(state.iter_mut()).zip(&shares).collect();
        let (jk_width, l) = (self.jk_width, &layout);
        // The first pass since B was built fills the resident rows.
        let fill = self.passes() == 0;
        let resident = &self.resident;
        fan_out(work, |((gpu, st), share)| {
            let source = on_gpu(gpu.gpu());
            gpu_pass(
                dims,
                basis,
                b,
                share.clone(),
                (resident[gpu.gpu()], fill),
                jk_width,
                gpu,
                st,
                l,
                source.as_deref(),
                &shapes,
            )?;
            if timed {
                stage_wait!(gpu)?;
            }
            Ok(())
        })?;
        let contract = lap(&mut clock);
        drop(host);

        // The reduction, onto every GPU that takes J and K. One GPU: its
        // fragments are the result, copied on its stream. A clique: the
        // collectives' sum, each GPU's half on its own stream, behind its
        // contractions. Logical GPUs on one device: downloaded on each
        // GPU's manager stream after its contractions, summed on the host
        // in gpu0's pinned staging, and uploaded.
        let clique = gpus[GPU0].in_clique();
        for (i, (j, k)) in j.iter_mut().zip(k.iter_mut()).enumerate() {
            if n_gpus == 1 {
                let st0 = &mut state[GPU0];
                let jj = st0.buf.tenant(&layout.r.span::<f64>(layout.j[i], n2));
                let kk = st0.buf.tenant(&layout.r.span::<f64>(layout.k[i], n2));
                gpus[GPU0].stream().copy_device(&mut j[GPU0], &jj)?;
                gpus[GPU0].stream().copy_device(&mut k[GPU0], &kk)?;
                continue;
            }
            if clique {
                let mut fragments = |at: usize| -> Vec<_> {
                    state
                        .iter_mut()
                        .map(|st| st.buf.tenant(&layout.r.span::<f64>(at, n2)))
                        .collect()
                };
                if replicated {
                    all_reduce(&mut gpus, &fragments(layout.j[i]), j)?;
                    all_reduce(&mut gpus, &fragments(layout.k[i]), k)?;
                } else {
                    reduce(&mut gpus, &fragments(layout.j[i]), &mut j[GPU0], GPU0)?;
                    reduce(&mut gpus, &fragments(layout.k[i]), &mut k[GPU0], GPU0)?;
                }
                continue;
            }
            let mut sums: Option<(PinnedTenant<f64>, PinnedTenant<f64>)> = None;
            for st in state.iter_mut() {
                let s = st.ring[0].stream();
                let (jj, kk) = (
                    st.buf.tenant(&layout.r.span::<f64>(layout.j[i], n2)),
                    st.buf.tenant(&layout.r.span::<f64>(layout.k[i], n2)),
                );
                let h_j = st.pinned.tenant(&layout.p.span::<f64>(layout.h_j[i], n2));
                let h_k = st.pinned.tenant(&layout.p.span::<f64>(layout.h_k[i], n2));
                let (h_j, h_k) = (s.download(h_j, &jj)?, s.download(h_k, &kk)?);
                let (h_j, h_k) = ring_wait!(h_j.join(h_k)?)?;
                match &mut sums {
                    None => sums = Some((h_j, h_k)),
                    Some((sj, sk)) => {
                        sj.iter_mut().zip(h_j.iter()).for_each(|(s, x)| *s += x);
                        sk.iter_mut().zip(h_k.iter()).for_each(|(s, x)| *s += x);
                    }
                }
            }
            let (sj, sk) = sums.expect("at least one GPU");
            // One host end, uploaded to every GPU that takes the sum.
            let s0 = state[GPU0].ring[0].stream();
            let (mut sj, mut sk) = (s0.upload(&mut j[GPU0], sj)?, s0.upload(&mut k[GPU0], sk)?);
            for (st, (j, k)) in (state.iter().zip(j.iter_mut().zip(k.iter_mut()))).skip(1) {
                sj = sj.and_upload(&st.ring[0], j)?;
                sk = sk.and_upload(&st.ring[0], k)?;
            }
            drop(ring_wait!(sj.join(sk)?)?);
        }
        if let Some(times) = times {
            for gpu in &gpus {
                stage_wait!(gpu)?;
            }
            *times = PassTimes {
                broadcast,
                contract,
                reduce: lap(&mut clock),
            };
        }
        if fill && self.gives_back {
            // Every row is on its GPU, each upload run from its pinned
            // end: nothing reads the host copy until the next build.
            let mut host = self
                .b
                .try_write()
                .expect("no guard of B's host copy is held across a pass");
            self.on_host.store(false, Ordering::Release);
            let given = host.give_back();
            log::info!(
                "step 'eri': every row of B is resident; {given} bytes of its host copy given back"
            );
        }
        self.passes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}
