//! The manager: what it holds, its sizing, B's build across the GPUs and a
//! J/K call across them.

#[cfg(feature = "test-support")]
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, RwLockReadGuard};

use contracts::debug_requires;
use fb_core::le;
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapResident, Kind, PinnedBuf, widest_in};
use fb_core_gpu::device::ForkStream;

use super::dims::{ClassDim, EriDims};
use super::layout::{
    PassShape, PassSize, batches, jk_layout, ring_layout, scratch_layout, share, staging_layout,
};
use super::slab::{Slab, row_bytes};
use super::{BUILD_STAGING_BYTES, DEFAULT_MEM_PER_GPU, Density, PASS_STAGING_BYTES};

mod build;
mod jk;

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
    let least = d.classes.iter().map(ClassDim::sph).max().unwrap_or(1);
    let most = d
        .classes
        .iter()
        .map(|c| c.n_pair * c.sph())
        .max()
        .unwrap_or(1)
        .min(i32::MAX as usize / q.max(1))
        .min(BUILD_STAGING_BYTES / (8 * q.max(1)))
        .max(least);
    let width = widest_in(least, most, |w| {
        ring_layout(d, w, depth, 0).r.bytes() as u64 <= limit
    })
    .unwrap_or(least);
    let longest = (0..n_gpus).map(|g| share(q, g, n_gpus).len()).max();
    let most_p = longest
        .unwrap_or(1)
        .min(i32::MAX as usize / n2.max(1))
        .min(PASS_STAGING_BYTES / (8 * d.n_col.max(1)))
        .max(1);
    let shape = sized(d, densities);
    let jk_width = widest_in(1, most_p, |p| {
        jk_layout(d, &shape, p, depth, false).r.bytes() as u64 <= limit
    })
    .unwrap_or(1);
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

/// Whether a J/K call of `shape` at aux batches of `w` rows and a ring of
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

/// Holds the density-fitted integrals and builds J and K from them: the
/// `Output` of the `eri` step (`fb_steps::EriStep`).
///
/// It is allocated by [`Self::new`], built by [`Self::build`] and read
/// through [`Self::build_jk`] (`docs/programming_model.md`, "The
/// EriManager", has the model's contract: who declares what, and who owns
/// which result).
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
/// rows, is never touched either: finish makes the slab
/// and touches only the rows that stream ([`Resident::Direct`](fb_core_gpu::budget::Resident::Direct)); with
/// every row resident nothing of B is on the host and nothing of it is
/// downloaded.
///
/// **On several GPUs** a GPU's resident rows also span the columns the
/// other GPUs built, which those GPUs download with the rows they stream,
/// so the slab is made whole. The first reader of the resident rows after
/// a build, a J/K call, a gradient pass or a J/K derivative, fills them
/// first: on each GPU, from the host copy, each row's run of columns
/// before its own and its run after, through its pinned staging a tenant
/// a run, on its first manager stream, waited on before the reader goes
/// on. No peer copy is made. Then it releases their pages
/// ([`Resident::ViaHost`](fb_core_gpu::budget::Resident::ViaHost), [`HeapResident::release_resident`]): each
/// GPU's resident rows are the first of its share, so they are one run of
/// the slab per GPU, and the whole pages inside each run go. The pages stay until then, so the other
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
///   `mem_budget`; unset, they are each GPU's grant, known at finish. Each GPU claims its share of rows ([`Budget::claim`]), the
///   limit's as units of no device bytes. On one GPU finish
///   charges `eri`'s heap the streamed rows alone, both precisions; on
///   several it charges all of B, and the resident rows the grants make
///   are given back by the fill. The table prints either, so a dry budget
///   held to the run's caps says what the run does.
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
/// whole, its claims making no row of it resident, and none of it given
/// back. **The disk path is the same code on every GPU count.** The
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
/// cast to `f32`, for the calculation, for an fp32 J/K call to read. It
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
/// pass's time (`docs/measured/df_rhf.md`, "Resident rows against a streamed
/// pass").
///
/// # The ERI buffer
///
/// `eri`'s build and every later J/K call run in the same buffer, one
/// after the other, since the DAG orders `eri` before every reader. Each
/// carves it by its own layout, from the buffer's first byte:
///
#[doc = include_str!("figures/eri_buffer_tenants.svg")]
///
/// - **During `eri`'s run**, the build's ring: per ring buffer, its cells
///   and its pair batch on the device, and in pinned memory the fitted
///   batch on its way down and the cells of each aux momentum.
/// - **During a pass**: the gather weights (written once, at the end of
///   the build), on several GPUs or in an fp32 pass a copy of each
///   density's matrix (D, or its factor, `n_ao` by its columns) and of a
///   shared right factor for a GPU that is not gpu0, one matrix a sum, one
///   aux batch's work (every `B_Q C`, and every `B_Q D` or `B_Q L` where a
///   sum weighs a K, and every `B_Q R`) and its γ, and the pass's ring: per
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
/// GPU's device cap ([`Budget::claim`]), and finish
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
    /// The `least` it was made at, `(device, pinned)`: the planner's fold
    /// of its readers' demands. Each call with a least-batch function
    /// holds its own least within it, a debug contract, so a reader that
    /// calls without declaring its demand fails on any molecule, where
    /// the default buffer would hold the batch.
    pub(super) least: (usize, usize),
    /// `[eri] schwarz_threshold`: the screen's.
    pub(super) threshold: f64,
    pub(super) l: Vec<DeviceBuf<f64>>,
    /// B, `n_aux` rows of the pair columns: its host copy, its fp32
    /// copy's, and each GPU's resident rows.
    pub(super) b: Slab,
    pub(super) state: Mutex<Vec<GpuState>>,
    /// The J/K calls made since B was built: zeroed by `eri`'s run,
    /// counted by [`Self::build_jk`] under the manager's lock.
    passes: AtomicUsize,
    /// The shell pairs the screen dropped in the last build, and their
    /// bound (`BraRecords::dropped_bound`).
    dropped: (usize, f64),
    /// The least and the greatest pivot `L_ii²` of gpu0's factor in the
    /// last build or load ([`Self::metric_pivots`]).
    pivots: (f64, f64),
    /// The aux batch width the last gradient pass's second pass ran at, 0
    /// before one.
    pub(super) gradient_width: AtomicUsize,
    /// The store columns a batch the last Hessian pass's cross terms ran
    /// at, 0 before one.
    pub(super) hessian_columns: AtomicUsize,
}

impl EriManager {
    /// The least `[eri] mem_per_gpu` holds a batch at, bytes, at a ring of
    /// `ring` and passes of at most `densities` densities: the build's
    /// ring at a width of one pair, or a J/K call's ring at aux batches of
    /// one row, whichever is larger.
    #[must_use]
    pub fn least_mem_per_gpu(dims: &EriDims, densities: usize, ring: usize) -> u64 {
        let least = dims.classes.iter().map(ClassDim::sph).max().unwrap_or(1);
        (ring_layout(dims, least, ring, 0).r.bytes()).max(
            jk_layout(dims, &sized(dims, densities), 1, ring, false)
                .r
                .bytes(),
        ) as u64
    }

    /// The most densities a J/K call holds at aux batches of one row, in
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
        PassSize { densities, ring }: PassSize,
        mem_per_gpu: Option<u64>,
        least: (usize, usize),
        n_gpus: usize,
    ) -> usize {
        let limit = mem_per_gpu.unwrap_or(DEFAULT_MEM_PER_GPU);
        let buffer = buffer_bytes(dims, densities, ring, limit, n_gpus, least, false);
        let n = dims.n_ao;
        // Each density takes its sums, and its copy on several GPUs, so no
        // more fit than the buffer holds of them.
        let copy = if n_gpus > 1 {
            n * factor.unwrap_or(n)
        } else {
            0
        };
        let most = buffer.0 / (8 * (copy + each * n * n).max(1));
        let fits = |k| {
            let shape = PassShape::uniform(n, factor, k, each).uncopied(n_gpus, false);
            pass_fits(dims, &shape, (1, false), ring, buffer)
        };
        let k = widest_in(0, most, &fits).unwrap_or(0);
        if fits(k) { k } else { 0 }
    }

    /// The `(device, pinned)` bytes of a J/K call of `densities` densities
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
        PassSize { densities, ring }: PassSize,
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
    /// on what its device cap leaves ([`Budget::claim`]), up to its
    /// share, known at finish and taken by the first
    /// [`Self::build`]; on one GPU B's slab, and its fp32 copy's, are
    /// charged and touched past the resident rows ([`Resident::Direct`](fb_core_gpu::budget::Resident::Direct)).
    /// `ring` is the depth of the build's ring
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
    ) -> Self {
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
            Some(limit) => {
                usize::try_from(limit)
                    .unwrap_or(usize::MAX)
                    .saturating_sub(buf_bytes)
                    / row.max(1)
            }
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
            let (resident, resident32) = Slab::resident_on(budget, gpu, d.n_col, rows, fp32);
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
        Self {
            width,
            batches: batches(d, width).len(),
            depth,
            jk_width,
            buffer,
            least,
            threshold: schwarz_threshold,
            l,
            b,
            state: Mutex::new(gpus),
            passes: AtomicUsize::new(0),
            dropped: (0, 0.0),
            pivots: (0.0, 0.0),
            gradient_width: AtomicUsize::new(0),
            hessian_columns: AtomicUsize::new(0),
        }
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
    pub fn b(&self) -> Option<RwLockReadGuard<'_, HeapResident<f64>>> {
        self.b.on_host()
    }

    /// B's fp32 copy on the host, as [`Self::b`] hands out B: each element
    /// B's cast to `f32`, the same rows and columns, behind the read half
    /// of its own lock; `None` without `[eri] fp32_copy`, and whenever
    /// [`Self::b`] is `None` ("The fp32 copy", on [`EriManager`]).
    #[must_use]
    pub fn b32(&self) -> Option<RwLockReadGuard<'_, HeapResident<f32>>> {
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

    /// The aux batch width of a J/K call, in rows of B.
    #[must_use]
    pub fn jk_width(&self) -> usize {
        self.jk_width
    }

    /// The aux batch width of a J/K call over `densities` into `sums`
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
        let shape = PassShape::of(dims.n_ao, densities, sums).uncopied(self.b.resident.len(), fp32);
        self.width_of(dims, &shape, fp32)
    }

    /// [`Self::pass_width`] of a pass of `shape`.
    fn width_of(&self, dims: &EriDims, shape: &PassShape, fp32: bool) -> Option<usize> {
        let fits = |w| pass_fits(dims, shape, (w, fp32), self.depth, self.buffer);
        let most = if fp32 {
            fp32_width(dims, self.jk_width, self.b.resident.len())
        } else {
            self.jk_width
        };
        let w = widest_in(1, most, &fits).unwrap_or(1);
        fits(w).then_some(w)
    }

    /// The aux batch width the last [`Self::gradient`] pass ran its second
    /// pass at, in rows of B, which a first pass that streams no row runs
    /// at too: a measurement, 0 before the first.
    #[must_use]
    pub fn gradient_width(&self) -> usize {
        self.gradient_width.load(Ordering::Relaxed)
    }

    /// The store columns a batch the last [`Self::hessian`] pass's cross
    /// terms ran at, each batch the next run of that many of the `k`: a
    /// measurement, 0 before the first.
    #[must_use]
    pub fn hessian_columns(&self) -> usize {
        self.hessian_columns.load(Ordering::Relaxed)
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

    /// The least and the greatest pivot `L_ii²` of the metric's Cholesky
    /// factor `M = L Lᵀ`, from the last build or load, read off L's
    /// diagonal on gpu0 with no second factorization. L is triangular, so
    /// its diagonal is its eigenvalues, each within its singular values,
    /// whose squares are M's eigenvalues: `λ_min(M) ≤ min L_ii²` and
    /// `max L_ii² ≤ λ_max(M)`. Their ratio is so a lower bound on the
    /// metric's 2-norm condition number, `max L_ii² / min L_ii² ≤ κ₂(M)`,
    /// not that number: it can be far under it, never over.
    #[must_use]
    pub fn metric_pivots(&self) -> (f64, f64) {
        self.pivots
    }

    /// The J/K calls [`Self::build_jk`] has finished since B was last
    /// built: an SCF's iterations, when it is the one reader.
    #[must_use]
    pub fn passes(&self) -> usize {
        self.passes.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    //! A J/K call's densities against its ERI buffer (host arithmetic, a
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
                    let most = EriManager::jk_densities(
                        d,
                        (factor, each),
                        PassSize::new(densities, 2),
                        mem,
                        later,
                        1,
                    );
                    let what = format!("{what}, {factor:?} x {each}");
                    if factor.is_none() {
                        assert!(most >= densities, "{what}: {most}");
                    }
                    // On one GPU a pass holds no copy of its densities.
                    let shape = |k| PassShape::uniform(d.n_ao, factor, k, each).uncopied(1, false);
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
            let alone =
                EriManager::jk_densities(d, (Some(5), 1), PassSize::new(1, 2), mem, (0, 0), 1);
            for k in [1, alone + 1, 4 * alone] {
                let later = EriManager::jk_least(d, (Some(5), 1), PassSize::new(k, 2));
                let most =
                    EriManager::jk_densities(d, (Some(5), 1), PassSize::new(1, 2), mem, later, 1);
                assert!(most >= k, "mem_per_gpu {mem:?}: {k} densities, {most} held");
            }
        }
    }

    /// With `[eri] fp32_copy`, an fp32 pass of the densities a manager was
    /// made for runs at twice the fp64 pass's aux width at the same
    /// `[eri] mem_per_gpu`: water made for one density and for two, at
    /// four times the least limit (narrow batches, the width the limit's);
    /// unset (batches of the 2 GiB default), where the share, all of B's
    /// rows on one GPU, caps both. The fp64 pass's width is the one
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
