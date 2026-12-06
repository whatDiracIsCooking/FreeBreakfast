//! The manager: what it holds, its sizing, B's build across the GPUs and a
//! J/K pass across them.

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard};

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core::le;
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapSlab, Kind, Lease, LockId, ManagerId, PinnedBuf};
use fb_core_gpu::device::{DeviceSlice, ForkStream, GpuResources};
use fb_core_gpu::flow::{
    Executor, GpuGraph, Held, Passes, Stage, StepStreams, Subflow, Task, Taskflow, end_stage,
    fan_out,
};
use fb_core_gpu::scope;

use super::builder::{gpu_build, gpu_load};
use super::fragments::{Fragment, broadcast, reduce};
use super::layout::{
    JkLayout, PassShape, batches, jk_layout, ring_layout, scratch_layout, share, staging_layout,
    widest,
};
use super::pass::gpu_pass;
use super::slab::{Slab, row_bytes};
use super::{
    BUILD_STAGING_BYTES, DEFAULT_MEM_PER_GPU, Density, EriDims, GPU0, JkSum, PASS_STAGING_BYTES,
};

/// The pair and aux batch widths at `limit` bytes a GPU over `n_gpus`
/// GPUs ("Sizing", on [`EriManager`]), and whether either is one where a
/// wider one was possible: the pair width the widest whose ring fits the
/// limit and whose fitted batch fits one pinned buffer, the aux width the
/// widest whose pass fits the limit, never past a share nor past what one
/// pinned buffer holds.
pub(super) fn batch_widths(
    d: &EriDims,
    densities: usize,
    depth: usize,
    limit: u64,
    n_gpus: usize,
) -> (usize, usize, bool) {
    let (q, n2) = (d.n_aux, d.n_ao * d.n_ao);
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
        ring_layout(d, w, depth, 0).r.bytes() as u64 <= limit
    });
    let longest = (0..n_gpus).map(|g| share(q, g, n_gpus).len()).max();
    let most_p = longest
        .unwrap_or(1)
        .min(i32::MAX as usize / n2.max(1))
        .min(PASS_STAGING_BYTES / (8 * d.n_col.max(1)))
        .max(1);
    let shape = sized(d, densities);
    let jk_width = widest(1, most_p, &|p| {
        jk_layout(d, &shape, p, depth, false).r.bytes() as u64 <= limit
    });
    let narrow = (width == least && most > least) || (jk_width == 1 && most_p > 1);
    (width, jk_width, narrow)
}

/// The bytes of one GPU's ERI buffer and of its pinned staging,
/// `(device, pinned)`, that [`EriManager::new`] allocates at a pass of
/// `densities` densities, a ring of `depth`, `limit` bytes a GPU over
/// `n_gpus` GPUs and a later call's `least`: the wider of the build's
/// ring and a pass's at their widths, never under `least`. With `fp32`
/// (`[eri] fp32_copy`), also an fp32 pass's at twice the aux width,
/// whenever the limit holds it ("The fp32 pass", on [`EriManager`]).
fn buffer_bytes(
    d: &EriDims,
    densities: usize,
    depth: usize,
    limit: u64,
    n_gpus: usize,
    least: (usize, usize),
    fp32: bool,
) -> (usize, usize) {
    let (width, jk_width, _) = batch_widths(d, densities, depth, limit, n_gpus);
    let shape = sized(d, densities);
    let (ring, jk) = (
        ring_layout(d, width, depth, 0),
        jk_layout(d, &shape, jk_width, depth, false),
    );
    let mut bytes = (
        ring.r.bytes().max(jk.r.bytes()).max(least.0),
        ring.p.bytes().max(jk.p.bytes()).max(least.1),
    );
    let jk32 = jk_layout(d, &shape, fp32_width(d, jk_width, n_gpus), depth, true);
    if fp32 && jk32.r.bytes() as u64 <= limit {
        bytes = (bytes.0.max(jk32.r.bytes()), bytes.1.max(jk32.p.bytes()));
    }
    bytes
}

/// The pass [`EriManager::new`] sizes the buffer for at `densities`: so
/// many D, each with its J and K apart.
pub(super) fn sized(d: &EriDims, densities: usize) -> PassShape {
    PassShape::uniform(d.n_ao, None, densities, 2)
}

/// The most rows an fp32 pass's batch has at an fp64 pass's
/// `jk_width` over `n_gpus` GPUs: twice it, never past a share, and its
/// squares counted in an `i32` as an fp64 batch's are.
fn fp32_width(d: &EriDims, jk_width: usize, n_gpus: usize) -> usize {
    let longest = share(d.n_aux, 0, n_gpus.max(1)).len().max(1);
    (2 * jk_width)
        .min(longest)
        .min(i32::MAX as usize / (d.n_ao * d.n_ao).max(1))
}

/// Whether a J/K pass of `shape` at aux batches of `w` rows and a ring of
/// `depth`, in fp32 with `fp32`, fits `buffer`, an ERI buffer's and its
/// pinned staging's bytes.
fn pass_fits(
    d: &EriDims,
    shape: &PassShape,
    (w, fp32): (usize, bool),
    depth: usize,
    buffer: (usize, usize),
) -> bool {
    let l = jk_layout(d, shape, w, depth, fp32);
    l.r.bytes() <= buffer.0 && l.p.bytes() <= buffer.1
}

/// One GPU's part of the manager's state.
pub(crate) struct GpuState {
    /// The ERI buffer.
    pub(crate) buf: DeviceBuf<u8>,
    /// Its pinned staging.
    pub(crate) pinned: PinnedBuf<u8>,
    /// Its resident rows of B: the first of its share, packed as on the
    /// host.
    pub(crate) resident: DeviceBuf<f64>,
    /// The same rows of B's fp32 copy, with `[eri] fp32_copy`; empty
    /// without it. One allocation with `resident`, split at its end
    /// ([`DeviceBuf::split_at`]).
    pub(crate) resident32: DeviceBuf<f32>,
    /// The manager's own streams, one per buffer of a pass's ring, each
    /// forked from and joined into the GPU's stream. Made on the first
    /// run.
    pub(crate) ring: Vec<ForkStream>,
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
///   spherical pair columns, each shell pair's block once. The resident
///   rows' part of it holds them only where the host carries them to the
///   GPUs: on one GPU never, its pages never touched; on several until
///   the first pass, which gives their pages back ("The host copy",
///   below).
/// - **Resident rows of B on every GPU** ([`Self::resident_rows`]): the
///   first rows of the GPU's share, as many as the GPU's device cap leaves
///   once every step is budgeted, or with `[eri] mem_per_gpu` set as many
///   as it leaves room for beside the ERI buffer, in one device buffer of
///   their own, packed as on the host. The build places each GPU's own
///   columns of them there as it fits each batch, so on one GPU they are
///   whole; on several the first reader after a build fills the other
///   GPUs' columns from the host. Every later pass reads them where they
///   are.
/// - **L on every GPU**: the metric's Cholesky factor, `n_aux × n_aux`.
///   Each GPU fits against its own.
/// - **The ERI buffer on every GPU**, one device buffer within `[eri]
///   mem_per_gpu`, and its pinned staging on the host, both carved into
///   tenants ([`DeviceBuf::tenant`], [`PinnedBuf::tenant`]).
/// - **Streams of its own on every GPU**, made on `eri`'s first run: one
///   [`ForkStream`] per buffer of a pass's ring, whose fork and join
///   events order the ring buffer's stream against the GPU's.
///
/// - **With `[eri] fp32_copy`, B's fp32 copy beside B** ([`Self::b32`]),
///   "The fp32 copy", below.
///
/// B and L are immutable after `eri`'s run, but for the host copy's pages
/// going back. The rest sits behind a `Mutex`
/// that is only ever `try_lock`ed, under the manager's lock, which a
/// reader that calls [`Self::build_jk`] declares beside every GPU's and
/// the wrapper takes. The manager itself takes no lock.
///
/// # The host copy
///
/// **No GPU's own columns of its resident rows cross the bus.** Each GPU
/// builds its own contiguous run of B's columns, and the build places
/// that run of each fitted batch's resident rows (the GPU's, the first of
/// its share) straight into its resident rows, a transposing `geam` on
/// the device, and downloads only the rest ("The build's ring", on
/// [`Self::build`]). Their part of the slab is never written.
///
/// **On one GPU** that is every column, so the host never holds a
/// resident row and nothing fills them. Their part of the slab, the first
/// rows, is never touched either: the budget's final node makes the slab
/// and touches only the rows that stream ([`Budget::heap_past`]), and the
/// first build takes it from its lease ([`Lease::heap`]); with every row
/// resident nothing of B is on the host and nothing of it is downloaded.
///
/// **On several GPUs** a GPU's resident rows also span the columns the
/// other GPUs built, which those GPUs download with the rows they stream,
/// so the slab is made whole. The first reader of the resident rows after
/// a build, a J/K pass, a gradient pass or a J/K derivative, fills them
/// first: on each GPU, from the host copy, each row's run of columns
/// before its own and its run after, through its pinned staging a tenant
/// a run, on its first manager stream, waited on before the reader goes
/// on. No peer copy is made. Then it gives their pages back
/// ([`HeapSlab::give_back`]): each GPU's resident rows are the first of
/// its share, so they are one run of the slab per GPU, and the whole
/// pages inside each run go. The pages stay until then, so the other
/// GPUs' columns are there to fill from. The slab itself stays, so a
/// rebuild (a replay) writes B into the same addresses, taking the pages
/// again as it touches them and allocating nothing, and the next fill
/// gives them back again.
///
/// Either way the host holds, once the resident rows are on the GPUs,
/// only the rows that stream.
///
/// - **It is the budget's decision, not the run's.** With `[eri]
///   mem_per_gpu` set the resident rows are the limit's, known in
///   `mem_budget`; unset, they are each GPU's grant, known at the final
///   node. On one GPU the final node charges `eri`'s heap the streamed
///   rows alone, both precisions; on several `mem_budget` declares the
///   resident rows' bytes as given back ([`Budget::give_back`]): the
///   limit's rows, or all of B, of which the final node keeps the rows no
///   GPU's remainder was granted. The table prints either, and
///   [`Self::build`] reads it from its lease, so a dry budget held to the
///   run's caps says what the run does.
/// - **The heap column is the host's peak.** On one GPU it is the rows
///   that stream, in both precisions with the fp32 copy, and the host cap
///   holds those alone. On several it stays all of B, as does the fp32
///   copy's, since the build lands the other GPUs' columns of the
///   resident rows on the host; what changes is the table's total once
///   given back, and the host's memory from the fill on.
/// - **[`Self::b`] is `None` whenever the slab is not all of B**: from a
///   build with a resident row, on one GPU or several. A plan that streams
///   every row has it throughout.
///
/// # The whole slab
///
/// When B touches the disk, `[eri] write` or `load` (`b.npy`,
/// `docs/step_files.md`, "B's layout"), [`Self::new`] is given `whole`
/// and the slab is all of B from the build on, on any GPU count: charged
/// whole ([`Budget::heap`], not [`Budget::heap_past`]) and none of it
/// given back. **The disk path is the same code on every GPU count.** The
/// build places nothing on the device: every row of each batch, the
/// resident ones too, goes down to the slab as the rows that stream do
/// (both precisions, the copy cast on the GPU in the staging), so
/// [`Self::b`] is never `None`, no GPU holds a column of its resident
/// rows, and the first reader's fill uploads every column of them from
/// the slab, on one GPU too. That is the state [`Self::load`] leaves, so
/// a build and a load share one state and one fill, the step writes
/// `b.npy` from the slab as it is, and a load reads it there. The cost is
/// the resident rows' own columns crossing the bus twice, down in the
/// build and up in the first fill. This is the one place the budget
/// depends on the step's files: such a plan's heap column is all of B
/// (both precisions with the fp32 copy) where one without the keys holds
/// the streamed rows alone (one GPU) or gives the resident rows back
/// (several). Without `whole` nothing here changes.
///
/// # The fp32 copy
///
/// With `[eri] fp32_copy` the manager keeps a second B, each element B's
/// cast to `f32`, for the calculation, for an fp32 J/K pass to read. It
/// is made once, in the build, on the GPU
/// ([`fb_recipes::cast`]): the
/// rows that stream are cast in each batch's staging behind their
/// transpose, both precisions are downloaded, and each lands in its own
/// slab on the host heap; the resident rows are cast once, after the
/// last batch, from B's resident rows into the copy's. No pass casts.
///
/// - **One residency decision.** A row resident on a GPU is resident in
///   both precisions, and a row that streams has both on the host: the
///   same shares and the same resident rows, sized at 12 bytes an element
///   where B alone is 8, so a limit or a cap holds fewer of them. Each
///   GPU's rows in both precisions are one allocation, the limit's or the
///   remainder's, split where the f64 rows end
///   ([`DeviceBuf::split_at`]), so they cost exactly 12 bytes an element.
/// - **Both are placed alike.** The build places both: B's own columns
///   by the `geam`, and the copy's by one cast of B's resident rows,
///   whole, after the last batch. On one GPU neither slab's resident rows
///   are touched; on several the fill uploads both precisions' other
///   columns, over the cast's, the f32 runs through the same pinned
///   staging once the f64 ones have run, and gives back both slabs'
///   resident rows' pages. The budget declares both.
/// - **The build's staging is step scratch**, a cast batch of the
///   streamed rows on the device and its host end per ring buffer, beside
///   the transposed batch, so the ERI buffer and the batch widths are
///   those without the copy.
///
/// Without the key there is no second slab, nothing is cast, and the plan
/// is the one without it.
///
/// # The fp32 pass
///
/// [`Self::build_jk`] given `fp32` runs an **fp32 pass**, which reads the
/// fp32 copy (`Unsupported` naming `[eri] fp32_copy` without it): its
/// resident rows where they lie and its streamed rows from its slab, both
/// gathered into `f32` squares. Every batch tenant (the packed rows, the
/// squares, the half-transforms and γ) is `f32`, so its layout holds
/// batches of twice the rows in the bytes of the fp64 pass's, and its
/// gemms, gemvs and syrks are fp32. Each density is cast to `f32` once a
/// pass, on each GPU's stream; each batch's J and K are formed once, at
/// unit weight, and folded into every fp64 sum that weighs them by the
/// mixed-precision axpy
/// ([`fb_recipes::axpy`]), so
/// an fp32 sum spans one batch at most and the rest is fp64. The sums,
/// the densities' crossing and the reduction are the fp64 pass's. No
/// pass casts B.
///
/// - **Twice the width.** With the key the buffer also holds an fp32 pass
///   of the densities [`Self::new`] is given at twice [`Self::jk_width`]
///   (never past a share) whenever the limit holds that, so such a pass
///   runs at twice the fp64 pass's width ([`Self::pass_width`]); the fp64
///   width is the one without the key.
/// - **The fill**, on several GPUs, fills both precisions, whichever
///   pass first reads the resident rows.
///
/// The fp64 pass is unchanged by the key, as is a plan without it.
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
///   the build), a copy of each density's matrix (D, or its factor, `n_ao`
///   by its columns) and of a shared right factor for a GPU that is not
///   gpu0, one matrix a sum, one aux batch's work (every `B_Q D`, `B_Q C`
///   or `B_Q L`, and every `B_Q R`) and its γ, and the pass's ring: per
///   ring buffer, the gather tables, an aux batch's packed rows and the
///   squares gathered from them. Pinned memory holds the ring's host ends
///   and, on several GPUs, the host ends of the copies and of the sums
///   (the sums' are used only by logical GPUs sharing a device, whose
///   reduction crosses the host).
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
/// [`DEFAULT_MEM_PER_GPU`], 2 GiB, and the
/// resident rows are not inside it: the step claims the remainder of each
/// GPU's device cap ([`Budget::remainder`]), and the budget's final node
/// grants it the whole rows the cap leaves once every step is budgeted.
///
/// - **The pair batch width** ([`Self::width`]), in pair columns: the
///   widest whose build ring fits the limit and whose fitted batch fits
///   one pinned buffer of 64 MiB, and never under one pair of the widest
///   class.
/// - **The aux batch width** ([`Self::jk_width`]), in rows of B: the
///   widest whose pass of the densities [`Self::new`] is given fits the
///   limit, never past a GPU's share nor past what one pinned buffer of
///   128 MiB holds. A pass of more densities runs at the widest that fits
///   the buffer beside them, never past it ([`Self::pass_width`]), and
///   [`Self::jk_densities`] is how many fit at one row.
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
/// | Unset | The batches of 2 GiB, a fixed constant, the buffer raised to `least` where a plan's least call needs more (a Hessian's, `docs/hessian.md`, "What it holds"), and every row of B the device cap then leaves: at least the rows 2 GiB would have held whenever that plan fits, and a plan is refused only if it is without a resident row |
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
    width: usize,
    batches: usize,
    pub(super) depth: usize,
    pub(super) jk_width: usize,
    /// The bytes of each GPU's ERI buffer and of its pinned staging,
    /// `(device, pinned)`: what a pass's layout must fit.
    buffer: (usize, usize),
    /// `[eri] schwarz_threshold`: the screen's.
    pub(super) threshold: f64,
    pub(super) l: Vec<DeviceBuf<f64>>,
    /// B, `n_aux` rows of the pair columns: its host copy, its fp32
    /// copy's, and each GPU's resident rows.
    pub(super) b: Slab,
    pub(super) state: Mutex<Vec<GpuState>>,
    /// The J/K passes made since B was built: zeroed by `eri`'s run,
    /// counted by [`Self::build_jk`] under the manager's lock.
    passes: AtomicUsize,
    /// The shell pairs the screen dropped in the last build, and their
    /// bound (`BraRecords::dropped_bound`).
    dropped: (usize, f64),
    /// The aux batch width the last gradient pass's second pass ran at, 0
    /// before one.
    pub(super) gradient_width: AtomicUsize,
    /// SPIKE: the J/K pass's graph over the GPUs and the executor it
    /// coruns on ([`Self::with_executor`]); `None` on one GPU or with no
    /// executor, where a pass fans out as before.
    jk_graph: Option<Box<(Arc<Executor>, GpuGraph)>>,
}

impl EriManager {
    /// The least `[eri] mem_per_gpu` holds a batch at, bytes, at a ring of
    /// `ring` and passes of at most `densities` densities: the build's
    /// ring at a width of one pair, or a J/K pass's ring at aux batches of
    /// one row, whichever is larger.
    #[must_use]
    pub fn least_mem_per_gpu(dims: &EriDims, densities: usize, ring: usize) -> u64 {
        let least = dims.classes.iter().map(|c| c.sph()).max().unwrap_or(1);
        (ring_layout(dims, least, ring, 0).r.bytes()).max(
            jk_layout(dims, &sized(dims, densities), 1, ring, false)
                .r
                .bytes(),
        ) as u64
    }

    /// The most densities a J/K pass holds at aux batches of one row, in
    /// the ERI buffer and pinned staging that [`Self::new`] sizes at
    /// `densities`, `ring`, `mem_per_gpu`, `least` and `n_gpus` GPUs: the
    /// plan's question, as [`Self::gradient_fits`] is the gradient's.
    /// `(factor, each)` is the pass's: each density D when `factor` is
    /// `None`, else a left factor of `factor` columns against a shared
    /// right factor ([`Density::Shared`]), and each with `each` sums of
    /// its own. [`Self::build_jk`] given more refuses `Unsupported`, and
    /// [`Self::pass_width`] answers the same of a made manager.
    #[must_use]
    pub fn jk_densities(
        dims: &EriDims,
        (factor, each): (Option<usize>, usize),
        (densities, ring): (usize, usize),
        mem_per_gpu: Option<u64>,
        least: (usize, usize),
        n_gpus: usize,
    ) -> usize {
        let limit = mem_per_gpu.unwrap_or(DEFAULT_MEM_PER_GPU);
        let buffer = buffer_bytes(dims, densities, ring, limit, n_gpus, least, false);
        let n = dims.n_ao;
        // Each density takes its copy and its sums, so no more fit than
        // the buffer holds of them.
        let most = buffer.0 / (8 * (n * factor.unwrap_or(n) + each * n * n).max(1));
        let fits = |k| {
            let shape = PassShape::uniform(n, factor, k, each);
            pass_fits(dims, &shape, (1, false), ring, buffer)
        };
        let k = widest(0, most, &fits);
        if fits(k) { k } else { 0 }
    }

    /// The `(device, pinned)` bytes of a J/K pass of `densities` densities
    /// at aux batches of one row and a ring of `ring`, `(factor, each)` as
    /// for [`Self::jk_densities`]: what a plan that calls such a pass hands
    /// [`Self::new`] as its `least`, so the ERI buffer and its staging hold
    /// it and [`Self::jk_densities`] is at least `densities`. A
    /// `hessian_response` batch's pass of its response densities is one
    /// (`docs/hessian.md`, "What it holds").
    #[must_use]
    pub fn jk_least(
        dims: &EriDims,
        (factor, each): (Option<usize>, usize),
        (densities, ring): (usize, usize),
    ) -> (usize, usize) {
        let shape = PassShape::uniform(dims.n_ao, factor, densities, each);
        let l = jk_layout(dims, &shape, 1, ring, false);
        (l.r.bytes(), l.p.bytes())
    }

    /// The manager of `dims`, all of it allocated through `budget`, on
    /// every GPU of it: L, B's slab on the host heap, each GPU's ERI
    /// buffer and resident rows of B within `mem_per_gpu` bytes, its pinned
    /// staging, and the build's scratch declared. With no `mem_per_gpu`
    /// (`[eri]`'s key unset) the buffer is within
    /// [`DEFAULT_MEM_PER_GPU`] and the resident rows are each GPU's claim
    /// on what its device cap leaves ([`Budget::remainder`]), up to its
    /// share, known at the budget's final node and taken by the first
    /// [`Self::build`]; on one GPU B's slab, and its fp32 copy's, are the
    /// final node's too, charged and touched past the resident rows
    /// ([`Budget::heap_past`]), and taken by the same build. `ring` is the depth of the build's ring
    /// and of a pass's, `densities` the densities a pass is sized for at
    /// [`Self::jk_width`], each D with its J and K apart (a closed shell's
    /// one, an open shell's two spin factors; a pass of more runs at a
    /// narrower width,
    /// [`Self::pass_width`]), and `(schwarz_threshold, fp32, whole)` the
    /// build's screen, whether it keeps an fp32 copy of B (`[eri]
    /// fp32_copy`, "The fp32 copy", on [`EriManager`]) and whether its
    /// slab is whole for B's file (`[eri] write` or `load`, "The whole
    /// slab", on [`EriManager`]). `least` is the
    /// `(device, pinned)` bytes a later call of the plan needs at its least
    /// (a derivative J/K run, [`Self::jk_derivative_least`], or a pass of
    /// more densities than `densities`, [`Self::jk_least`]), `(0, 0)` for
    /// none: the buffer and its staging are never smaller. The
    /// two batch widths are picked here ("Sizing", on [`EriManager`]); a
    /// width of one is logged at `warn`. It declares no lock: the step
    /// that owns it does.
    #[debug_requires(le!(1, ring) && le!(ring, 2), "a ring of one or two")]
    #[debug_requires(le!(1, densities), "a pass of a density at least")]
    #[debug_requires(
        le!(
            Self::least_mem_per_gpu(dims, densities, ring),
            mem_per_gpu.unwrap_or(DEFAULT_MEM_PER_GPU)
        ),
        "the limit holds a batch"
    )]
    #[debug_requires(
        le!(least.0 as u64, mem_per_gpu.unwrap_or(u64::MAX)),
        "a set limit holds the plan's least call; unset, the buffer is raised to it"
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
        (schwarz_threshold, fp32, whole): (f64, bool, bool),
        least: (usize, usize),
        budget: &Budget<'_>,
    ) -> EriManager {
        let (d, depth) = (dims, ring);
        let limit = mem_per_gpu.unwrap_or(DEFAULT_MEM_PER_GPU);
        let q = d.n_aux;
        let n_gpus = budget.gpus();
        let (width, jk_width, narrow) = batch_widths(d, densities, depth, limit, n_gpus);
        if narrow {
            log::warn!("step 'eri': [eri] mem_per_gpu = {limit} gives a batch width of one");
        }

        let buffer = buffer_bytes(d, densities, depth, limit, n_gpus, least, fp32);
        // A row of B's bytes, in both precisions with the fp32 copy.
        let row = row_bytes(fp32) * d.n_col;
        // The resident rows: what the limit less the buffer holds, up to
        // a GPU's whole share; with no limit set, none here, and the
        // GPU's remainder claimed for them below.
        let buf_bytes = buffer.0;
        let room = match mem_per_gpu {
            Some(limit) => (limit as usize).saturating_sub(buf_bytes) / row.max(1),
            None => 0,
        };
        let resident: Vec<usize> = (0..n_gpus)
            .map(|g| room.min(share(q, g, n_gpus).len()))
            .collect();
        // The build's staging holds a batch of every row, whichever
        // stream, so the scratch and the plan's device total do not move
        // with the resident rows.
        let mut sl = scratch_layout(d);
        let _ = staging_layout(&mut sl, d, (width, depth), fp32);
        let mut l = Vec::new();
        let mut gpus = Vec::new();
        for (gpu, &rows) in resident.iter().enumerate() {
            budget.scratch(gpu, Kind::Device, sl.device.bytes());
            budget.scratch(gpu, Kind::Pinned, sl.pinned.bytes());
            l.push(budget.device(gpu, q * q));
            // What is charged is what is used, never the limit; the rows
            // in both precisions are one allocation, cut where the f64
            // rows end.
            let (buf, pinned) = (budget.device(gpu, buf_bytes), budget.pinned(gpu, buffer.1));
            let (resident, resident32) = Slab::resident_on(
                budget,
                gpu,
                (q, d.n_col, n_gpus),
                rows,
                (fp32, mem_per_gpu.is_some()),
            );
            gpus.push(GpuState {
                buf,
                pinned,
                resident,
                resident32,
                ring: Vec::new(),
            });
        }
        // B's home: one slab on the host heap, and its fp32 copy's beside
        // it ("The host copy", on [`EriManager`]).
        let b = Slab::new(
            (q, d.n_col),
            resident,
            (fp32, whole, mem_per_gpu.is_some()),
            budget,
        );
        EriManager {
            width,
            batches: batches(d, width).len(),
            depth,
            jk_width,
            buffer,
            threshold: schwarz_threshold,
            l,
            b,
            state: Mutex::new(gpus),
            passes: AtomicUsize::new(0),
            dropped: (0, 0.0),
            gradient_width: AtomicUsize::new(0),
            jk_graph: None,
        }
    }

    /// SPIKE: the manager with its J/K graph, `jk.broadcast → jk.gpu0..N →
    /// jk.reduce`, built once for its GPUs, which [`Self::build_jk`] coruns
    /// on `executor` from a worker of it. On one GPU, or with no executor,
    /// it is the manager as it was, and a pass runs inline or fans out.
    #[must_use]
    pub fn with_executor(mut self, executor: Option<Arc<Executor>>) -> Self {
        let gpus = self.l.len();
        self.jk_graph = executor.filter(|_| gpus > 1).map(|e| {
            Box::new((
                e,
                GpuGraph::new("jk", gpus, ["broadcast", "contract", "reduce"]),
            ))
        });
        self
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
    /// `split_at_mut`, and each GPU lands its batches in its own slices, safe
    /// code with no shared pointer. No GPU needs anything from another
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
    /// host once, before the first batch, and summed per shell pair. The
    /// sum is at least `sqrt((mn|mn))` for every Cartesian `m`, `n` of the
    /// pair, and carried to the spherical functions by its class's factor
    /// (`records.rs`, `spherical_factor`: 1 through p, above 1 from d) for
    /// every spherical one. A pair whose carried sum is under the threshold
    /// has no cells: the ring buffer its batch is written into is zeroed
    /// first, and its columns of B are zero ([`EriManager::dropped_pairs`]
    /// counts them). The fit is a projection, `Σ_Q B_Q,mn² <= (mn|mn)`, so
    /// a dropped column's 2-norm is under the threshold. B and the ring
    /// stay at the unscreened bound `dims` gives, so the budget does not
    /// depend on the threshold, and 0 is the unscreened build.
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
    /// 4. **The placing, on the GPU's stream behind the fit, and the
    ///    download, on the ring buffer's stream** forked from the GPU's
    ///    behind them ([`ForkStream::fork_from`]). The batch's rows that
    ///    are the GPU's resident ones are transposed into their columns of
    ///    its resident rows, the batch's own columns; the rest, before
    ///    them and after, are transposed into the ring buffer's staging,
    ///    row-major in B's order, and downloaded. The host waits on the download's `Pending`, joined
    ///    with the batch's cell uploads, which waits for that stream
    ///    alone, then copies each row's run of the batch's columns into
    ///    its place in B and writes the buffer's pinned bytes again. With
    ///    every row resident nothing is downloaded and the host waits on
    ///    the cells alone. With the fp32 copy, the staged rows are cast
    ///    behind their transpose, their download follows B's, and they
    ///    land in the copy's rows; the resident rows are cast once after
    ///    the last batch ("The fp32 copy", on [`EriManager`]).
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
    /// read the new B, so [`Self::passes`] is zero again; on several GPUs
    /// the next reader fills the other GPUs' columns of the resident rows
    /// from it ("The host copy", on [`EriManager`]). The first build takes each
    /// GPU's granted remainder ([`Lease::remainder`]) as its resident
    /// rows, when `[eri] mem_per_gpu` is unset, and on one GPU the slabs
    /// the final node made ([`Lease::heap`]). Every build reads from the
    /// lease the resident rows' host bytes the budget gives back
    /// ([`Lease::given_back`]): none on one GPU, whose host never held
    /// them; on several, where a fill gave them back, the slab's pages are
    /// taken again here as the other GPUs' columns are written ("The host
    /// copy", on [`EriManager`]).
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure; `Numerical` for a
    /// metric that is not positive definite, naming the GPU and the
    /// leading minor.
    ///
    /// # Panics
    /// If the host bytes the budget gives back are not the resident rows'
    /// bytes on several GPUs, or not zero on one: the ledger and the
    /// manager disagree on what is resident, and
    /// a pass would read rows nothing holds, or the host would keep rows
    /// the table counts as given back.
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
        let (width, depth, threshold) = (self.width, self.depth, self.threshold);
        self.take_lease(n_gpus, scratch);
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        let b = &mut self.b;
        // Each GPU's resident rows, the first of its share, and its
        // columns: it places its columns of its resident rows on the
        // device as it fits them, and that part of the slab is never
        // written, so the slab is all of B only when no row is resident.
        // On several GPUs the rest of each GPU's resident rows, the other
        // GPUs' columns, land on the host and the fill uploads them
        // (`Slab::fill`); pages it gave back are taken as they are
        // written. With the slab whole it places nothing: every row lands
        // on the host and the state is a load's, no GPU's columns on it
        // ("The whole slab", on [`EriManager`]).
        let whole = b.whole;
        let placed: Vec<Range<usize>> = (0..n_gpus)
            .map(|g| {
                let start = b.share(g, n_gpus).start;
                start..start + if whole { 0 } else { b.resident[g] }
            })
            .collect();
        b.written(
            n_gpus,
            runs.iter()
                .map(|r| col_of(r.start)..col_of(r.end))
                .collect(),
        );
        let filled = if n_gpus == 1 && !whole {
            b.resident[GPU0]
        } else {
            0
        };
        if filled > 0 {
            log::info!(
                "step 'eri': {filled} of {} rows of B are resident, placed on the device by the \
                 build; the host holds none of them",
                b.n_row
            );
        }
        // B's rows cut at the GPUs' column boundaries.
        let widths: Vec<usize> = runs
            .iter()
            .map(|r| col_of(r.end) - col_of(r.start))
            .collect();
        let (rows, rows32) = b.cut(&widths);
        let work: Vec<_> = held
            .all_gpus()
            .into_iter()
            .zip(streams.gpus())
            .zip(state.iter_mut())
            .zip(self.l.iter_mut())
            .zip(rows.into_iter().zip(rows32))
            .zip(runs.iter().zip(placed))
            .collect();
        // Whoever fans out, joins: every GPU's batches are in B, and its
        // streams joined, before this returns.
        let dropped = fan_out(
            work,
            |(((((gpu, streams), st), l), (rows, rows32)), (run, placed))| {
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
                    (rows, rows32, first, placed),
                )
            },
        )?;
        // Every GPU screens every pair alike; gpu0's count is the build's.
        self.dropped = dropped[GPU0];
        Ok(())
    }

    /// What a build or a load takes from `scratch`, its lease, on `n_gpus`
    /// GPUs, as [`Self::build`] says ([`Slab::take_lease`]). No pass has
    /// read B since, so [`Self::passes`] is zero.
    fn take_lease(&mut self, n_gpus: usize, scratch: &Lease<'_>) {
        *self.passes.get_mut() = 0;
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        self.b.take_lease(state, n_gpus, scratch);
    }

    /// Load B: `read` fills its slab with all of B, `n_aux` rows of `n_col`
    /// pair-fastest, as [`Self::build`] leaves it (`b.npy`, read by the
    /// `eri` step); its fp32 copy, with `[eri] fp32_copy`, is cast from it
    /// on the host, element by element, as the build casts on the GPU.
    /// Then, on every GPU of `streams`, what the build does beside B: the
    /// metric's factor from `metric` and the gather weights from `basis`,
    /// the orbital basis
    /// ([`Self::build`] has both, and its lease). No GPU holds a resident
    /// row yet: the first reader fills each GPU's resident rows whole from
    /// the slab, on one GPU too ("The host copy", on [`EriManager`]). The
    /// slab stays whole: a manager made to load is made with it whole. The
    /// screen ran in the build that wrote the file, so
    /// [`Self::dropped_pairs`] is zero here.
    ///
    /// # Errors
    /// `read`'s; a copy's or the library's failure; `Numerical` for a
    /// metric that is not positive definite, as [`Self::build`]'s.
    ///
    /// # Panics
    /// As [`Self::build`]: the ledger and the manager disagree on the host
    /// bytes given back.
    #[debug_requires(self.b.whole, "the manager was made with its slab whole")]
    #[debug_requires(
        le!(1, streams.gpus().len()) && le!(streams.gpus().len(), metric.len()),
        "the load runs on a device, the metric on every GPU of it"
    )]
    pub fn load(
        &mut self,
        dims: &EriDims,
        (basis, metric): (&BasisSet, &[DeviceBuf<f64>]),
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
        read: impl FnOnce(&mut [f64]) -> Status,
    ) -> Status {
        let (d, depth) = (dims, self.depth);
        let n_gpus = streams.gpus().len();
        self.take_lease(n_gpus, scratch);
        let b = self
            .b
            .host
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        read(&mut b[..])?;
        if let Some(b32) = self.b.host32.as_mut() {
            let b32 = b32.get_mut().unwrap_or_else(PoisonError::into_inner);
            for (x, y) in b.iter().zip(b32.iter_mut()) {
                *y = *x as f32;
            }
        }
        // No GPU's columns are on it: every reader's fill uploads each
        // GPU's resident rows whole.
        self.b.written(n_gpus, Vec::new());
        self.dropped = (0, 0.0);
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        let work: Vec<_> = held
            .all_gpus()
            .into_iter()
            .zip(streams.gpus())
            .zip(state.iter_mut())
            .zip(self.l.iter_mut())
            .collect();
        fan_out(work, |(((gpu, streams), st), l)| {
            gpu_load(
                d,
                basis,
                &metric[streams.gpu()],
                gpu,
                streams,
                st,
                l,
                scratch,
                depth,
            )
        })?;
        Ok(())
    }

    /// The aux functions: B's rows.
    #[must_use]
    pub fn n_aux(&self) -> usize {
        self.b.n_row
    }

    /// The spherical pair columns: B's row length.
    #[must_use]
    pub fn n_col(&self) -> usize {
        self.b.n_col
    }

    /// B on the host, `n_aux` rows of `n_col`, pair-fastest, behind the
    /// read half of its lock; `None` whenever the slab is not all of B:
    /// from a build that placed a resident row on the device until the
    /// next build ("The host copy", on [`EriManager`]). The guard is
    /// not held across [`Self::build_jk`].
    #[must_use]
    pub fn b(&self) -> Option<RwLockReadGuard<'_, HeapSlab<f64>>> {
        self.b.on_host()
    }

    /// B's fp32 copy on the host, as [`Self::b`] hands out B: each element
    /// B's cast to `f32`, the same rows and columns, behind the read half
    /// of its own lock; `None` without `[eri] fp32_copy`, and whenever
    /// [`Self::b`] is `None` ("The fp32 copy", on [`EriManager`]).
    #[must_use]
    pub fn b32(&self) -> Option<RwLockReadGuard<'_, HeapSlab<f32>>> {
        self.b.on_host32()
    }

    /// B and its fp32 copy whole, as [`Self::b`] and [`Self::b32`] hand
    /// them out when the slab holds all of B, and otherwise with each
    /// GPU's resident rows downloaded from it in their place, through its
    /// pinned staging on the manager's first stream, only its own columns
    /// of each before the fill ("The host copy", on [`EriManager`]): tests alone (feature
    /// `test-support`), to read B after a build that placed rows on the
    /// device ("The host copy", on [`EriManager`]).
    ///
    /// # Errors
    /// A copy's failure.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere.
    #[cfg(feature = "test-support")]
    pub fn b_whole(&self) -> fb_core::error_handling::Result<(Vec<f64>, Option<Vec<f32>>)> {
        self.b.whole_copy(&self.state)
    }

    /// The bytes the fill uploaded to each GPU since the last build, and
    /// the GPU's own columns of B, which it never uploads ("The host copy", on [`EriManager`]);
    /// empty before a fill, and on one GPU after a build without the whole
    /// slab, which fills nothing: tests alone (feature `test-support`).
    #[cfg(feature = "test-support")]
    #[must_use]
    pub fn filled(&self) -> Vec<(usize, Range<usize>)> {
        self.b.filled()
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

    /// The aux batch width of a J/K pass over `densities` into `sums`
    /// sums, in rows of B: the widest whose layout fits the ERI buffer and
    /// its pinned staging beside them, never past [`Self::jk_width`], so a
    /// pass no larger than the one the manager was made for runs at that;
    /// `None` when a batch of one row does not fit
    /// ([`Self::jk_densities`]). An fp32 pass (`fp32`) runs at the widest
    /// of its own layout, never past twice [`Self::jk_width`] nor a GPU's
    /// share: that for the densities the manager was made for, whenever
    /// `[eri] mem_per_gpu` holds it ("The fp32 pass", on [`EriManager`]).
    /// `dims` is the one the manager was made for.
    #[must_use]
    pub fn pass_width(
        &self,
        dims: &EriDims,
        densities: &[Density<'_>],
        sums: usize,
        fp32: bool,
    ) -> Option<usize> {
        self.width_of(dims, &PassShape::of(dims.n_ao, densities, sums), fp32)
    }

    /// [`Self::pass_width`] of a pass of `shape`.
    fn width_of(&self, dims: &EriDims, shape: &PassShape, fp32: bool) -> Option<usize> {
        let fits = |w| pass_fits(dims, shape, (w, fp32), self.depth, self.buffer);
        let most = if fp32 {
            fp32_width(dims, self.jk_width, self.b.resident.len())
        } else {
            self.jk_width
        };
        let w = widest(1, most, &fits);
        fits(w).then_some(w)
    }

    /// The aux batch width the last [`Self::gradient`] pass ran its second
    /// pass at, in rows of B, which a first pass that streams no row runs
    /// at too: a measurement, 0 before the first.
    #[must_use]
    pub fn gradient_width(&self) -> usize {
        self.gradient_width.load(Ordering::Relaxed)
    }

    /// Each GPU's resident rows of B, the first of its share of the rows:
    /// what `[eri] mem_per_gpu` left room for beside the ERI buffer. With
    /// the key unset they are the GPU's granted remainder, zero here until
    /// the first [`Self::build`] takes it; before a run, or on a dry
    /// budget, the ledger has the grant's bytes
    /// ([`Ledger::remainder`](fb_core_gpu::budget::Ledger::remainder)).
    #[must_use]
    pub fn resident_rows(&self) -> &[usize] {
        &self.b.resident
    }

    /// The shell pairs `[eri] schwarz_threshold` dropped from B's build:
    /// their columns are zero.
    #[must_use]
    pub fn dropped_pairs(&self) -> usize {
        self.dropped.0
    }

    /// The dropped pairs' columns of B, bounded: each pair's screen bound,
    /// carried to the spherical functions and so at least `sqrt((mn|mn))`
    /// of each of its spherical functions, times its spherical columns,
    /// summed over the pairs [`Self::dropped_pairs`] counts. A fitted
    /// column's 2-norm is at most its `sqrt((mn|mn))`, so this is at least
    /// the zeroed columns' 2-norms summed: a measurement, 0 when nothing is
    /// dropped.
    #[must_use]
    pub fn dropped_bound(&self) -> f64 {
        self.dropped.1
    }

    /// The J/K passes [`Self::build_jk`] has finished since B was last
    /// built: an SCF's iterations, when it is the one reader.
    #[must_use]
    pub fn passes(&self) -> usize {
        self.passes.load(Ordering::Relaxed)
    }

    /// J and K for each density of `d`, summed as each of `sums` weighs
    /// them into its matrices: one J/K pass,
    ///
    /// ```text
    /// J = Σ_Q B_Q (B_Q · D)        K = Σ_Q B_Q D B_Q
    /// ```
    ///
    /// with `B_Q` row `Q` of B as a square matrix. `d[i]` is density `i`,
    /// on gpu0, and each sum is left on gpu0 ([`JkSum`]). It takes
    /// no lock: the GPU
    /// guards and the manager's come in `held`, taken by the wrapper;
    /// `dims` and `basis` are the ones it was made and built for. It reads
    /// the densities and writes the sums' matrices, and keeps nothing of the
    /// caller's.
    ///
    /// # Across the GPUs
    ///
    #[doc = include_str!("figures/eri_pass_gpus.svg")]
    ///
    /// 1. **The densities cross through the host**, on several GPUs.
    ///    Each matrix given, D or a factor, and a shared right factor
    ///    once, is downloaded from gpu0 on
    ///    the manager's first stream, forked from gpu0's stream behind the
    ///    caller's work, and its one host end is uploaded to
    ///    every other GPU in one `Pending`.
    /// 2. **Every GPU contracts its own share of B's rows**
    ///    ([`fan_out`]) into its fragment of each sum, its resident rows
    ///    where they lie and the rest through the pass's ring, below. gpu0
    ///    reads the caller's matrices, every other GPU its copies. Each
    ///    density's J and K go into the sums at their weights as they are
    ///    contracted, so a GPU holds one matrix a sum and none a J or a K,
    ///    and a closed shell's `J - K/2` crosses as one matrix, not two.
    /// 3. **The sums are reduced onto gpu0** by the collectives
    ///    library ([`reduce`]): each GPU's half of the sum goes on its
    ///    own stream, behind its contractions, gpu0's writing each sum's
    ///    matrix, and nothing crosses the host or waits on it. The sum's
    ///    order is the library's, so a sum differs from one in GPU order by
    ///    rounding, at most `n_gpus × ε × Σ_g |fragment_g|` an element. On
    ///    one GPU its fragments are the result, copied on the GPU's
    ///    stream. Logical GPUs sharing one device, a test facility, form
    ///    no clique: their fragments are downloaded on each GPU's
    ///    manager stream, summed on the host in gpu0's pinned staging in
    ///    GPU order, and uploaded into the sums' matrices.
    ///
    /// The pass joins the manager's streams before it returns: the wrapper
    /// does not know them.
    ///
    /// **Its stages** are three scopes of the caller's step, `broadcast`,
    /// `contract` and `reduce`, consecutive from the call's first
    /// statement to its last, each ended as a stage over every GPU's
    /// stream ([`Scope::end`](fb_core_gpu::flow::Scope::end)): under the
    /// run's `sync_stages`, a measurement, each runs to the slowest GPU's
    /// end of it; without it the pass adds no sync. `contract`'s own
    /// stages, `trace` scopes on each GPU's thread, are an aux batch's
    /// `rows of B` (its host copy, upload and gather, or its gather from
    /// the resident rows, ended on its ring buffer's stream) and, on the
    /// GPU's stream, the `shared half-transform` `X_Q = B_Q R`, each
    /// density's `half-transform` (`B_Q C`, `B_Q L` or `B_Q D`), its `J`
    /// (`γ_Q` and `Σ_Q γ_Q B_Q`) and its `K` products into the sums: under
    /// `sync_stages` each ends in a sync of its stream, which also ends a
    /// batch's overlap of its upload with the last one's contraction
    /// (`docs/hessian.md`, "One response pass by stage").
    ///
    /// # The pass's ring
    ///
    /// A GPU's share is contracted in aux batches of [`Self::pass_width`]
    /// rows, [`Self::jk_width`] for the densities the manager was made
    /// for, narrower for more, so their squares fit beside the batch, its resident rows' and then the rest's, each through one of
    /// the pass's ring buffers, `[eri] ring` of them, each with a pinned
    /// end and a stream of the manager's own. A batch of rows that are not
    /// resident is streamed:
    ///
    /// 1. **The host copy.** The batch's rows of B are copied into the
    ///    ring buffer's pinned end, once the upload that last read those
    ///    bytes has run: a wait on that upload's `Pending`, its stream
    ///    alone, joined at the ring buffer's first batch of the pass with
    ///    the upload of its gather tables, which [`gather_tables`](fb_integrals_sys::gather_tables) checks
    ///    and uploads once a pass on the ring buffer's stream, for every
    ///    gather on it to read.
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
    /// the ring buffer's squares, and the host waits for nothing, but at
    /// the ring buffer's first batch on its gather tables' upload. On one
    /// GPU the build placed them whole. On several the build placed each
    /// GPU's own columns of them, and the first pass after a build, unless
    /// a gradient pass or a J/K derivative came first, fills the other
    /// GPUs' columns from the host before its batches, and gives their
    /// pages of the slab back where the budget gives them back ("The host
    /// copy", on [`EriManager`]); a later pass reads only the streamed rows
    /// from the host, and with every row resident none.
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
    /// density in turn, its J and K added into each sum at that sum's
    /// weights (`J += …` below is `sum += j[i] …`, and likewise K; a
    /// product no sum weighs is skipped). From [`Density::Occupied`], the
    /// factor C of `D = 2 C Cᵀ`:
    ///
    /// ```text
    /// M_Q = B_Q C              one batched gemm; the blocks side by side are M
    /// γ_Q = 2 M_Q · C          one gemv: γ_Q = B_Q · D
    /// J  += Σ_Q γ_Q B_Q        one gemv
    /// K  += 2 M Mᵀ             a syrk on CUDA, a gemm on HIP
    /// ```
    ///
    /// The syrk writes K's lower triangle alone; a sum it went into is
    /// mirrored on the GPU's stream once the pass's batches are done, every
    /// other term of it being symmetric; which of the two is used is
    /// whichever measured faster on the backend. From [`Density::Shared`],
    /// `D = L Rᵀ + R Lᵀ` with R shared by every such density of the pass,
    /// `X_Q = B_Q R` once a batch for all of them, and for each:
    ///
    /// ```text
    /// X_Q = B_Q R              one batched gemm, once for every density
    /// γ_Q = 2 X_Q · L          one gemv: γ_Q = B_Q · D, B_Q symmetric
    /// J  += Σ_Q γ_Q B_Q        one gemv
    /// Y_Q = B_Q L              one batched gemm
    /// K  += Y Xᵀ               one gemm over the blocks side by side
    /// ```
    ///
    /// and, in a pass with no [`Density::Occupied`], every symmetric term
    /// (J, and K from D) at half its weight, so that once the batches are
    /// done each sum plus its transpose is the sum asked for: `Y Xᵀ + X
    /// Yᵀ` for one gemm, not two (#2665).
    ///
    /// From [`Density::Dense`]:
    ///
    /// ```text
    /// γ_Q = B_Q · D            one gemv
    /// J  += Σ_Q γ_Q B_Q        one gemv
    /// K  += Σ_Q (B_Q D) B_Qᵀ   one batched gemm for every B_Q D, then one gemm
    /// ```
    ///
    /// From D, K costs two `n_aux × n_ao³` products; from C, two
    /// `n_aux × n_ao² × n_occ` ones, and from a left factor of k columns
    /// two `n_aux × n_ao² × k` ones and its share of the third, `B_Q R`;
    /// J comes from the same half-transformed B.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported`, naming
    /// `[eri] mem_per_gpu`, for more densities and sums than a pass holds
    /// at one row ([`Self::pass_width`]),
    /// before anything is enqueued: [`Self::jk_densities`] asks the same of
    /// a plan.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If a guard of [`Self::b`] or [`Self::b32`] is
    /// held across the pass that fills the resident rows and gives the
    /// host copy back.
    #[debug_requires(le!(1, d.len()), "a density at least")]
    #[debug_requires(
        sums.iter().all(|s| s.j.len() == d.len() && s.k.len() == d.len()),
        "a weight on each density's J and K"
    )]
    #[debug_requires(
        sums.iter().all(|s| s.j.iter().chain(s.k).any(|&w| w != 0.0)),
        "every sum weighs a J or a K"
    )]
    #[debug_requires(
        d.iter().filter_map(|m| m.right().zip(m.cols())).all(|(r, k)| {
            d.iter()
                .find_map(|m| m.right().zip(m.cols()))
                .is_some_and(|(r0, k0)| r.as_ptr() == r0.as_ptr() && r.len() == r0.len() && k == k0)
        }),
        "every left factor of the pass is against the same right factor"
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
        (d, fp32): (&[Density<'_>], bool),
        sums: &mut [JkSum<'_, '_>],
    ) -> Status {
        // SPIKE: on a worker of the run's executor, the pass is the J/K
        // graph's ("Shape A"); elsewhere (a test's own plan, its thread)
        // it fans out as before.
        if let Some((executor, graph)) =
            (self.jk_graph.as_deref()).filter(|(e, _)| e.this_worker_id().is_some())
        {
            // The reduce's task counts the pass.
            return self.build_jk_graph(executor, graph, dims, basis, held, (d, fp32), sums);
        }
        let stage = scope!("broadcast");
        if fp32 && self.b.host32.is_none() {
            return Err(Error::unsupported(
                "[eri] fp32_copy: an fp32 J/K pass reads B's fp32 copy, which the plan does not \
                 keep; set it",
            ));
        }
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let n2 = dims.n_ao * dims.n_ao;
        let Some(jk_width) = self.pass_width(dims, d, sums.len(), fp32) else {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu: a J/K pass of {} densities into {} sums holds no aux batch \
                 of one row in the ERI buffer; raise it",
                d.len(),
                sums.len()
            )));
        };
        let layout = jk_layout(
            dims,
            &PassShape::of(dims.n_ao, d, sums.len()),
            jk_width,
            self.depth,
            fp32,
        );
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        let shares: Vec<Range<usize>> = (0..n_gpus).map(|g| self.b.share(g, n_gpus)).collect();
        // A pass's layout follows its densities and sums, so its tenants
        // can lie where the last call's did, which the GPU's stream may
        // still read (the last pass's sums on their way to the caller):
        // every manager stream is forked from its GPU's stream behind that
        // work before it writes the buffer.
        for (gpu, st) in gpus.iter().zip(state.iter()) {
            for fork in &st.ring {
                fork.fork_from(gpu.stream())?;
            }
        }
        // The resident rows whole on every GPU, the first pass since a
        // build on several GPUs.
        self.b.fill(&mut state)?;

        // Each density, or its factor, and the shared right factor reach
        // the other GPUs through the host: a download from gpu0 on the
        // manager's stream after the caller's work, then one host end
        // uploaded to every other GPU in one `Pending`.
        if n_gpus > 1 {
            let right = d.iter().find_map(|m| m.right());
            let copies = (d.iter().zip(layout.d.iter().zip(&layout.h_d)))
                .map(|(m, (&at, &h_at))| (m.matrix(), at, h_at))
                .chain(right.map(|r| (r, layout.right, layout.h_right)));
            for (m, at, h_at) in copies {
                let (device, host) = (
                    layout.r.span::<f64>(at, m.len()),
                    layout.p.span::<f64>(h_at, m.len()),
                );
                broadcast(&mut state, &m, &device, &host)?;
            }
        }
        stage.end(gpus.iter().map(|g| g.stream()))?;
        let stage = scope!("contract");
        // The host copy while it holds a row a batch reads, a streamed
        // one: with every row resident no batch reads the host.
        let host = self.b.host.read().unwrap_or_else(PoisonError::into_inner);
        let host32 =
            (self.b.host32.as_ref()).map(|h| h.read().unwrap_or_else(PoisonError::into_inner));
        let streams = self.b.streams(n_gpus);
        let b = if streams { &host[..] } else { &[] };
        let b32 = host32.as_ref().map(|h| if streams { &h[..] } else { &[] });
        let weights: Vec<(&[f64], &[f64])> = sums.iter().map(|s| (s.j, s.k)).collect();
        let work: Vec<_> = gpus.iter_mut().zip(state.iter_mut()).zip(&shares).collect();
        let l = &layout;
        let resident = &self.b.resident;
        fan_out(work, |((gpu, st), share)| {
            // gpu0 reads the caller's densities, every other GPU its copies.
            let source = (gpu.gpu() == GPU0).then_some(d);
            let pass = if fp32 {
                gpu_pass::<f32>
            } else {
                gpu_pass::<f64>
            };
            pass(
                dims,
                basis,
                (b, b32),
                share.clone(),
                resident[gpu.gpu()],
                jk_width,
                gpu,
                st,
                l,
                source,
                d,
                &weights,
            )
        })?;
        stage.end(gpus.iter().map(|g| g.stream()))?;
        drop((host, host32));
        let stage = scope!("reduce");

        // The reduction onto gpu0: every sum in one call, so the host
        // sum's waits are shared.
        let mut fragments: Vec<_> = (sums.iter_mut().zip(layout.sums.iter().zip(&layout.h_sums)))
            .map(|(s, (&at, &h_at))| {
                Fragment::new(layout.r.span(at, n2), layout.p.span(h_at, n2), &mut s.into)
            })
            .collect();
        reduce(&mut gpus, &mut state, &mut fragments)?;
        drop(fragments);
        stage.end(gpus.iter().map(|g| g.stream()))?;
        self.passes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// SPIKE: [`Self::build_jk`] as the J/K graph, shape A: the call's
    /// GPUs, densities and sums lent to the graph's tasks
    /// ([`Self::jk_stage`]) as a [`JkCaller`], and the graph run by corun on
    /// `executor` from the calling worker.
    #[allow(
        clippy::too_many_arguments,
        reason = "spike: build_jk's arguments, and the graph's"
    )]
    fn build_jk_graph(
        &self,
        executor: &Executor,
        graph: &GpuGraph,
        dims: &EriDims,
        basis: &BasisSet,
        held: &mut Held<'_>,
        (d, fp32): (&[Density<'_>], bool),
        sums: &mut [JkSum<'_, '_>],
    ) -> Status {
        let weights: Vec<(&[f64], &[f64])> = sums.iter().map(|s| (s.j, s.k)).collect();
        let direct = Direct {
            gpus: held.all_gpus().into_iter().map(Mutex::new).collect(),
            d,
            fp32,
            weights,
            sums: Mutex::new(sums),
        };
        let _one = graph.running();
        self.jk_lent(graph, &direct, dims, basis, |passes| {
            passes.fill();
            executor.corun(&graph.module()).ok()?;
            Some(passes.drain())
        })
        .unwrap_or_else(|| {
            Err(Error::unsupported(
                "the J/K graph: the calling thread is not a worker of the executor",
            ))
        })
    }

    /// SPIKE (shape B2): the manager's J/K taskflow, `jk.broadcast →
    /// jk.gpu0..N → jk.reduce`, the one shape A coruns, for a caller to
    /// compose as a module (`composed_of`) inside [`Self::jk_lend`]; `None`
    /// on one GPU or with no executor.
    #[must_use]
    pub fn jk_module(&self) -> Option<Arc<Taskflow>> {
        self.jk_graph.as_deref().map(|(_, g)| g.module())
    }

    /// SPIKE (shape B): the executor the J/K graph runs on, when the
    /// manager has a graph and this thread is a worker of it: the caller
    /// that is a graph coruns its own on it.
    #[must_use]
    pub fn jk_executor(&self) -> Option<&Arc<Executor>> {
        (self.jk_graph.as_deref())
            .filter(|(e, _)| e.this_worker_id().is_some())
            .map(|(e, _)| e)
    }

    /// SPIKE (shape B1): the J/K graph's tasks emplaced into the caller's
    /// subflow `sf`, `jk.broadcast → jk.gpu0..N → jk.reduce`, for the
    /// caller to wire to; they run the body [`Self::jk_lend`] lends, so the
    /// caller's run of the subflow is inside it. An `Arc` because a
    /// subflow's body is `'static`: it holds the manager to reach this, the
    /// tasks themselves the lent body alone. `None` on one GPU or with no
    /// executor.
    pub fn jk_into(self: &Arc<Self>, sf: &mut Subflow<'_>) -> Option<JkTasks> {
        let (_, graph) = self.jk_graph.as_deref()?;
        let (first, last) = graph.emplace_into(sf);
        Some(JkTasks { first, last })
    }

    /// SPIKE (shape B): lend `caller`'s J/K passes to the graph's tasks,
    /// the module's ([`Self::jk_module`]) or the emplaced ones
    /// ([`Self::jk_into`]), for the span of `run`, the manager's per-GPU
    /// state moved out of its lock for it; each pass inside bracketed by
    /// [`Passes::fill`] before the graph's tasks run and [`Passes::drain`]
    /// after, which returns the pass's first failure. `None`, running
    /// nothing, on one GPU or with no executor.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock.
    pub fn jk_lend<R>(
        &self,
        caller: &dyn JkCaller,
        dims: &EriDims,
        basis: &BasisSet,
        run: impl FnOnce(&Passes<'_>) -> R,
    ) -> Option<R> {
        let (_, graph) = self.jk_graph.as_deref()?;
        let _one = graph.running();
        Some(self.jk_lent(graph, caller, dims, basis, run))
    }

    /// The lend of [`Self::jk_lend`] on `graph`.
    fn jk_lent<R>(
        &self,
        graph: &GpuGraph,
        caller: &dyn JkCaller,
        dims: &EriDims,
        basis: &BasisSet,
        run: impl FnOnce(&Passes<'_>) -> R,
    ) -> R {
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let n_gpus = state.len();
        let lend = JkLend {
            caller,
            dims,
            basis,
            states: (std::mem::take(&mut *state).into_iter())
                .map(|s| Mutex::new(Some(s)))
                .collect(),
            plan: RwLock::new(None),
            shares: (0..n_gpus).map(|g| self.b.share(g, n_gpus)).collect(),
        };
        let body = |stage: Stage| self.jk_stage(&lend, stage);
        let out = graph.lend(&body, run);
        *state = (lend.states.into_iter())
            .map(|c| {
                (c.into_inner().unwrap_or_else(PoisonError::into_inner))
                    .expect("every GPU's state is put back")
            })
            .collect();
        out
    }

    /// One task of the J/K graph: the broadcast (and the pass's plan), one
    /// GPU's contraction, or the reduction, as [`Self::build_jk`]'s stages.
    #[allow(clippy::too_many_lines, reason = "spike: build_jk's three stages")]
    fn jk_stage(&self, l: &JkLend<'_>, stage: Stage) -> Status {
        let n_gpus = l.states.len();
        let n2 = l.dims.n_ao * l.dims.n_ao;
        let lock = |g: usize| l.states[g].lock().unwrap_or_else(PoisonError::into_inner);
        let take_all = || -> Vec<GpuState> {
            (0..n_gpus)
                .map(|g| lock(g).take().expect("a GPU's state is put back"))
                .collect()
        };
        let put_all = |ss: Vec<GpuState>| {
            for (g, s) in ss.into_iter().enumerate() {
                *lock(g) = Some(s);
            }
        };
        match stage {
            Stage::Before => {
                let _stage = scope!("broadcast");
                l.caller.inputs(&mut |d, fp32, weights| {
                    if fp32 && self.b.host32.is_none() {
                        return Err(Error::unsupported(
                            "[eri] fp32_copy: an fp32 J/K pass reads B's fp32 copy, which the \
                             plan does not keep; set it",
                        ));
                    }
                    let Some(jk_width) = self.pass_width(l.dims, d, weights.len(), fp32) else {
                        return Err(Error::unsupported(format!(
                            "[eri] mem_per_gpu: a J/K pass of {} densities into {} sums holds \
                             no aux batch of one row in the ERI buffer; raise it",
                            d.len(),
                            weights.len()
                        )));
                    };
                    let layout = jk_layout(
                        l.dims,
                        &PassShape::of(l.dims.n_ao, d, weights.len()),
                        jk_width,
                        self.depth,
                        fp32,
                    );
                    l.caller.gpus(None, &mut |gs| {
                        let mut ss = take_all();
                        let done = (|| {
                            // As build_jk's: every manager stream forked
                            // behind its GPU's work, the resident rows
                            // filled, and the densities across through the
                            // host.
                            for (gpu, st) in gs.iter().zip(ss.iter()) {
                                for fork in &st.ring {
                                    fork.fork_from(gpu.stream())?;
                                }
                            }
                            self.b.fill(&mut ss)?;
                            let right = d.iter().find_map(|m| m.right());
                            let copies = (d.iter().zip(layout.d.iter().zip(&layout.h_d)))
                                .map(|(m, (&at, &h_at))| (m.matrix(), at, h_at))
                                .chain(right.map(|r| (r, layout.right, layout.h_right)));
                            for (m, at, h_at) in copies {
                                let (device, host) = (
                                    layout.r.span::<f64>(at, m.len()),
                                    layout.p.span::<f64>(h_at, m.len()),
                                );
                                broadcast(&mut ss, &m, &device, &host)?;
                            }
                            end_stage(gs.iter().map(|g| g.stream()))
                        })();
                        put_all(ss);
                        done
                    })?;
                    *l.plan.write().unwrap_or_else(PoisonError::into_inner) =
                        Some((layout, jk_width, fp32));
                    Ok(())
                })
            }
            Stage::Gpu(g) => {
                let plan = l.plan.read().unwrap_or_else(PoisonError::into_inner);
                let (layout, jk_width, fp32) =
                    plan.as_ref().expect("the broadcast planned the pass");
                let mut st = lock(g).take().expect("a GPU's state is put back");
                let done = l.caller.inputs(&mut |d, _, weights| {
                    l.caller.gpus(Some(g), &mut |gs| {
                        let gpu = &mut *gs[0];
                        let host = self.b.host.read().unwrap_or_else(PoisonError::into_inner);
                        let host32 = (self.b.host32.as_ref())
                            .map(|h| h.read().unwrap_or_else(PoisonError::into_inner));
                        let streams = self.b.streams(n_gpus);
                        let b = if streams { &host[..] } else { &[] };
                        let b32 = host32.as_ref().map(|h| if streams { &h[..] } else { &[] });
                        let source = (gpu.gpu() == GPU0).then_some(d);
                        let pass = if *fp32 {
                            gpu_pass::<f32>
                        } else {
                            gpu_pass::<f64>
                        };
                        pass(
                            l.dims,
                            l.basis,
                            (b, b32),
                            l.shares[g].clone(),
                            self.b.resident[gpu.gpu()],
                            *jk_width,
                            gpu,
                            &mut st,
                            layout,
                            source,
                            d,
                            weights,
                        )?;
                        end_stage([gpu.stream()])
                    })
                });
                *lock(g) = Some(st);
                done
            }
            Stage::After => {
                let _stage = scope!("reduce");
                let plan = l.plan.read().unwrap_or_else(PoisonError::into_inner);
                let (layout, _, _) = plan.as_ref().expect("the broadcast planned the pass");
                l.caller.sums(&mut |sums| {
                    l.caller.gpus(None, &mut |gs| {
                        let mut ss = take_all();
                        let done = (|| {
                            let mut fragments: Vec<_> =
                                (sums.iter_mut().zip(layout.sums.iter().zip(&layout.h_sums)))
                                    .map(|(s, (&at, &h_at))| {
                                        Fragment::new(
                                            layout.r.span(at, n2),
                                            layout.p.span(h_at, n2),
                                            &mut s.into,
                                        )
                                    })
                                    .collect();
                            reduce(gs, &mut ss, &mut fragments)?;
                            drop(fragments);
                            end_stage(gs.iter().map(|g| g.stream()))
                        })();
                        put_all(ss);
                        done
                    })
                })?;
                self.passes.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        }
    }
}

/// SPIKE (shape B): what a J/K pass's caller lends the manager's graph's
/// tasks ([`EriManager::jk_lend`]): its GPUs' guards, its densities and
/// sums, each reached for the span of a closure, so that a caller that is
/// itself a graph keeps them between its own tasks.
pub trait JkCaller: Sync {
    /// Call `f` with GPU `gpu`'s guard alone, or with every GPU's in
    /// order (`None`).
    ///
    /// # Errors
    /// `f`'s.
    fn gpus(
        &self,
        gpu: Option<usize>,
        f: &mut dyn FnMut(&mut [&mut GpuResources]) -> Status,
    ) -> Status;
    /// Call `f` with the pass's densities, whether it is fp32, and each
    /// sum's weights on their J and K; several tasks may at once.
    ///
    /// # Errors
    /// `f`'s.
    #[allow(clippy::type_complexity, reason = "spike: build_jk's inputs, as given")]
    fn inputs(
        &self,
        f: &mut dyn FnMut(&[Density<'_>], bool, &[(&[f64], &[f64])]) -> Status,
    ) -> Status;
    /// Call `f` with the pass's sums.
    ///
    /// # Errors
    /// `f`'s.
    fn sums(&self, f: &mut dyn FnMut(&mut [JkSum<'_, '_>]) -> Status) -> Status;
}

/// SPIKE (shape B1): the first and last task of the J/K graph emplaced into
/// a caller's subflow ([`EriManager::jk_into`]).
#[derive(Clone, Copy, Debug)]
pub struct JkTasks {
    /// `jk.broadcast`.
    pub first: Task,
    /// `jk.reduce`.
    pub last: Task,
}

/// SPIKE: one lend of the J/K graph: the caller, the manager's per-GPU
/// state out of its lock, one cell a GPU, and the pass in flight's plan,
/// set by its broadcast.
struct JkLend<'c> {
    caller: &'c dyn JkCaller,
    dims: &'c EriDims,
    basis: &'c BasisSet,
    states: Vec<Mutex<Option<GpuState>>>,
    plan: RwLock<Option<(JkLayout, usize, bool)>>,
    shares: Vec<Range<usize>>,
}

/// SPIKE: [`EriManager::build_jk`]'s own arguments as a [`JkCaller`],
/// shape A's.
struct Direct<'a, 'd, 's, 'w> {
    gpus: Vec<Mutex<&'a mut GpuResources>>,
    d: &'a [Density<'d>],
    fp32: bool,
    weights: Vec<(&'w [f64], &'w [f64])>,
    sums: Mutex<&'a mut [JkSum<'s, 'w>]>,
}

impl JkCaller for Direct<'_, '_, '_, '_> {
    fn gpus(
        &self,
        gpu: Option<usize>,
        f: &mut dyn FnMut(&mut [&mut GpuResources]) -> Status,
    ) -> Status {
        let at = gpu.map_or(0..self.gpus.len(), |g| g..g + 1);
        let mut guards: Vec<_> = self.gpus[at].iter().map(locked_gpu).collect();
        let mut refs: Vec<&mut GpuResources> = guards.iter_mut().map(|g| &mut ***g).collect();
        f(&mut refs)
    }

    fn inputs(
        &self,
        f: &mut dyn FnMut(&[Density<'_>], bool, &[(&[f64], &[f64])]) -> Status,
    ) -> Status {
        f(self.d, self.fp32, &self.weights)
    }

    fn sums(&self, f: &mut dyn FnMut(&mut [JkSum<'_, '_>]) -> Status) -> Status {
        f(&mut self.sums.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

/// SPIKE: a GPU's guard out of its cell.
fn locked_gpu<'m, 'g>(m: &'m Mutex<&'g mut GpuResources>) -> MutexGuard<'m, &'g mut GpuResources> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    //! A J/K pass's densities against its ERI buffer (host arithmetic, a
    //! dry budget: no device).

    use fb_core_gpu::budget::{Backing, Caps, Ledger};

    use super::*;

    /// Water's dimensions in cc-pVDZ with cc-pVDZ-JKFIT.
    fn water() -> EriDims {
        let xyz = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/h2o.xyz");
        let molecule = fb_io::xyz::read_xyz(&xyz, 0, 1).unwrap();
        let basis = fb_io::basis::resolve_basis("cc-pvdz")
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap();
        let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap();
        EriDims::count(&basis, Some(&aux))
    }

    /// The plan's question and a made manager's answer agree, and a pass
    /// of one density more than the buffer holds is refused: for a manager
    /// made for one density and for two, at the default limit, at the
    /// least, and with a later call's `least` past the pass's own buffer,
    /// a pass of the densities it was made for runs at its J/K width (the
    /// SCF's passes keep theirs), one of [`EriManager::jk_densities`] runs
    /// at some width, and one more has none, which [`EriManager::build_jk`]
    /// refuses `Unsupported`.
    #[test]
    fn a_pass_holds_what_its_buffer_holds_and_refuses_one_density_more() {
        let d = &water();
        for densities in [1, 2] {
            let least = EriManager::least_mem_per_gpu(d, densities, 2);
            for (mem, later) in [
                (None, (0, 0)),
                (Some(least), (0, 0)),
                (None, (4 << 20, 1 << 20)),
            ] {
                let caps = Caps::read(&[0], &[None], None, Backing::Dry).unwrap();
                let ledger = Ledger::new(caps, Backing::Dry, Vec::from([0]), false);
                let eri = EriManager::new(
                    d,
                    densities,
                    2,
                    mem,
                    (0.0, false, false),
                    later,
                    &ledger.budget("eri"),
                );
                let what = format!("{densities} densities, mem_per_gpu {mem:?}, least {later:?}");
                let width = |shape: &PassShape| eri.width_of(d, shape, false);
                for k in 1..=densities {
                    let shape = PassShape::uniform(d.n_ao, None, k, 2);
                    assert_eq!(width(&shape), Some(eri.jk_width()), "{what}: {k}");
                }
                // D with its J and K apart, and left factors of five columns
                // (water's occupied) against a shared one, each with a sum.
                for (factor, each) in [(None, 2), (Some(5), 1)] {
                    let most =
                        EriManager::jk_densities(d, (factor, each), (densities, 2), mem, later, 1);
                    let what = format!("{what}, {factor:?} x {each}");
                    if factor.is_none() {
                        assert!(most >= densities, "{what}: {most}");
                    }
                    let shape = |k| PassShape::uniform(d.n_ao, factor, k, each);
                    assert!(width(&shape(most)).is_some(), "{what}: {most}");
                    assert_eq!(width(&shape(most + 1)), None, "{what}: {most} + 1");
                }
            }
        }
    }

    /// A manager given a pass's [`EriManager::jk_least`] as its `least`
    /// holds that pass at one row and no wider than its J/K width: water's
    /// left factors of five columns, each with a sum, at the least limit
    /// and unset, for passes of one density to past what the buffer holds
    /// without it.
    #[test]
    fn a_pass_s_least_makes_a_buffer_that_holds_it() {
        let d = &water();
        let least = EriManager::least_mem_per_gpu(d, 1, 2);
        for mem in [Some(least), None] {
            let alone = EriManager::jk_densities(d, (Some(5), 1), (1, 2), mem, (0, 0), 1);
            for k in [1, alone + 1, 4 * alone] {
                let later = EriManager::jk_least(d, (Some(5), 1), (k, 2));
                let most = EriManager::jk_densities(d, (Some(5), 1), (1, 2), mem, later, 1);
                assert!(most >= k, "mem_per_gpu {mem:?}: {k} densities, {most} held");
            }
        }
    }

    /// With `[eri] fp32_copy`, an fp32 pass of the densities a manager was
    /// made for runs at twice the fp64 pass's aux width at the same
    /// `[eri] mem_per_gpu`: water made for one density and for two, at
    /// four times the least limit (narrow batches, the width the limit's);
    /// unset (the batches of 2 GiB), where both are capped at the share,
    /// all of B's rows on one GPU. The fp64 pass's width is the one
    /// without the key.
    #[test]
    fn an_fp32_pass_runs_at_twice_the_fp64_width() {
        let d = &water();
        for densities in [1, 2] {
            let least = EriManager::least_mem_per_gpu(d, densities, 2);
            for mem in [Some(4 * least), None] {
                let made = |fp32| {
                    let caps = Caps::read(&[0], &[None], None, Backing::Dry).unwrap();
                    let ledger = Ledger::new(caps, Backing::Dry, Vec::from([0]), false);
                    let eri = EriManager::new(
                        d,
                        densities,
                        2,
                        mem,
                        (0.0, fp32, false),
                        (0, 0),
                        &ledger.budget("eri"),
                    );
                    let shape = sized(d, densities);
                    (
                        eri.width_of(d, &shape, false),
                        eri.width_of(d, &shape, true),
                        eri.jk_width(),
                        eri.buffer,
                    )
                };
                let (plain, copy) = (made(false), made(true));
                let what = format!("{densities} densities, mem_per_gpu {mem:?}");
                println!("{what}: fp64 width {:?}, fp32 width {:?}", copy.0, copy.1);
                assert_eq!(copy.2, plain.2, "{what}: the fp64 width is the plan's");
                assert_eq!(copy.0, Some(copy.2), "{what}");
                assert_eq!(copy.1, Some((2 * copy.2).min(d.n_aux)), "{what}: twice");
                if mem.is_some() {
                    assert!(copy.2 < d.n_aux, "{what}: the limit's width");
                    assert!(copy.3.0 as u64 <= 4 * least, "{what}: within the limit");
                }
            }
        }
    }
}
