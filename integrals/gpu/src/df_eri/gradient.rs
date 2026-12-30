//! The gradient pass across every GPU: its layouts, its aux batches, its
//! cells, and [`EriManager::gradient`], the port of
//! the DF-RHF gradient prototype's device half, one room on each GPU,
//! every GPU's resident rows of B read where they lie and the rest
//! streamed from its host copy. Its second pass ([`three_center`]) feeds
//! a batch's Γ to any of the three kernels ([`Kernel`]): the gradient's
//! here, the Hessian's explicit pass in `hessian.rs`, the cubic's in
//! `cubic.rs`.

use std::ops::Range;
use std::sync::atomic::Ordering;
use std::sync::{Mutex, PoisonError};

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::Result;
use fb_core::error_handling::{Error, Status};
use fb_core::primitives::{chunk_ranges, lower_index, triangle_len};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{
    DeviceBuf, DeviceScratch, DeviceTenant, Layout, Lease, LockId, ManagerId, PinnedBuf,
    PinnedScratch, PinnedTenant, Span, widest_in,
};
use fb_core_gpu::device::{
    DeviceSlice, ForkStream, GpuResources, LEFT, LOWER, NON_UNIT, OP_N, OP_T, Part, PartMut,
    Pending, blas_extent, part, part_mut,
};
use fb_core_gpu::flow::{Held, fan_out};
use fb_core_gpu::scope;
use fb_integrals_sys::{
    FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM, FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM,
    FB_THREE_CENTER_GRADIENT_CELL_FIELDS, FB_THREE_CENTER_GRADIENT_CELL_TARGET,
    FB_THREE_CENTER_GRADIENT_MAX_DENSITIES, FB_THREE_CENTER_HESSIAN_CELL_TARGET, gather_tables,
    packed_gather, three_center_cubic_class, three_center_cubic_stack, three_center_gradient_class,
    three_center_gradient_stack, three_center_hessian_class, three_center_hessian_stack,
};

use super::builder::upload_aux;
use super::fragments::broadcast;
use super::layout::{
    Regions, ScratchLayout, jk_layout, ring_layout, scratch_layout, scratch_layout_past, share,
};
use super::manager::{GpuState, batch_widths, sized};
use super::pass::pair_columns;
use super::split::{Split, histogram, sub_cells};
use super::{DEFAULT_MEM_PER_GPU, EriDims, EriManager, GPU0, for_each_pair};
use crate::records::{BraRecords, class_of};

/// The fields of one cell of `ssgeri3`.
const GRADIENT_CELL_FIELDS: usize = FB_THREE_CENTER_GRADIENT_CELL_FIELDS as usize;
/// The densities one `ssgeri3` launch takes at most.
const MAX_DENSITIES: usize = FB_THREE_CENTER_GRADIENT_MAX_DENSITIES as usize;

/// Where a gradient pass ([`EriManager::gradient`]) leaves its terms, on
/// the host: the caller's slices, which the pass only writes.
pub struct GradientInto<'a> {
    /// `Σ Γ d(mn|P)/dR`, `n_atom × 3` at `3 A + k`, hartree/bohr: over
    /// `Γᴶ + Γᴷ`, or over `Γᴶ` alone when `exchange` is given.
    pub three_center: &'a mut [f64],
    /// The metric's weight `W`, `n_aux × n_aux` column-major, which the
    /// host's `Σ W d(P|Q)/dR` contracts: `Wᴶ + Wᴷ`, or `Wᴶ` alone when
    /// `exchange` is given.
    pub w: &'a mut [f64],
    /// Exchange's three-center term and `Wᴷ` apart, as above: the split
    /// pass, a second `ssgeri3` launch per class over the same cells into
    /// a second accumulator.
    pub exchange: Option<(&'a mut [f64], &'a mut [f64])>,
}

/// One exchange factor of a gradient pass: `C`, `n_ao × k` column-major on
/// gpu0, `k`, and the scale `s` of its energy `s tr(P K(P))`, `P = C Cᵀ`.
pub type ExchangeFactor<'a> = (Part<'a, f64>, usize, f64);

/// One Coulomb pair of a second pass over a caller's store
/// ([`EriManager::three_center`]): a fitted vector d, `n_aux` on the host,
/// against a density D, `n_ao²` on gpu0, for `Γᴶ += d ⊗ vec D`.
pub type CoulombPair<'a> = (&'a [f64], Part<'a, f64>);

/// Holds one store of a second pass, the term `Γᴷ += 2 s Σ_ip S_P,ip L_mi
/// R_np` of its Γ.
///
/// The passes are [`EriManager::three_center`], [`EriManager::hessian`],
/// [`EriManager::cubic`] and [`EriManager::lambda_derivative`]. `slab` is S,
/// `n_aux × n_l × k` column-major, `(Q, i, p)` at `Q + n_aux (i + n_l p)`,
/// fitted by its caller ([`EriManager::fit`]);
/// [`EriManager::gradient_stores`] takes it unfitted, `&mut`, and fits it in
/// place. A pass reads the slab on the host. An exchange factor's store is
/// the factor on both sides (`stores_of`).
#[derive(Clone, Copy)]
pub struct Store<'a, S = &'a [f64]> {
    /// S, the host's `n_aux × n_l × k`, or several stores' one after the
    /// other where a call takes several densities.
    pub slab: S,
    /// L, the left factor, `n_ao × n_l` column-major on gpu0 (on another
    /// GPU, its copy there), its columns counted from its length.
    pub left: Part<'a, f64>,
    /// R, the right factor, `n_ao × k` column-major on gpu0 (or its copy),
    /// its columns counted from its length.
    pub right: Part<'a, f64>,
    /// s, the store's scale: −1 for the closed-shell exchange.
    pub scale: f64,
}

impl<'a, S> Store<'a, S> {
    /// The store of S, L, R and s, in the fields' order.
    pub const fn new(slab: S, left: Part<'a, f64>, right: Part<'a, f64>, scale: f64) -> Self {
        Store {
            slab,
            left,
            right,
            scale,
        }
    }
}

/// Each exchange factor's store: the factor on both sides, `k × k`, its
/// slab its fitted occupied pairs' run of `pairs` at its column `at`.
#[expect(
    clippy::type_complexity,
    reason = "a store of two parts, as the pass takes it"
)]
fn stores_of<'a>(
    exchange: &[ExchangeFactor<'a>],
    pairs: &'a [f64],
    (q, at_pair): (usize, &[usize]),
) -> Vec<Store<'a, (Option<Part<'a, f64>>, &'a [f64])>> {
    (exchange.iter().zip(at_pair))
        .map(|(&(c, k, scale), &at)| Store {
            slab: (None, &pairs[q * at..][..q * k * k]),
            left: c,
            right: c,
            scale,
        })
        .collect()
}

/// The pass's resident scratch on gpu0, in the caller's lease: the
/// records the build's scratch holds (`scratch_layout`), then the fit's
/// whole-aux arrays and the accumulators, each with its host end.
struct GradientScratch {
    base: ScratchLayout,
    wk: Span<f64>,
    d: Span<f64>,
    g: Span<f64>,
    h_wk: Span<f64>,
    h_d: Span<f64>,
    h_g: Span<f64>,
}

fn gradient_scratch(d: &EriDims, n_atom: usize) -> GradientScratch {
    let mut base = scratch_layout(d);
    let q = d.n_aux;
    let (wk, d_, g) = (
        base.device.span(q * q),
        base.device.span(q),
        base.device.span(6 * n_atom),
    );
    let (h_wk, h_d, h_g) = (
        base.pinned.span(q * q),
        base.pinned.span(q),
        base.pinned.span(6 * n_atom),
    );
    GradientScratch {
        base,
        wk,
        d: d_,
        g,
        h_wk,
        h_d,
        h_g,
    }
}

/// The aux shells in runs of at most `width` functions, a shell wider than
/// `width` on its own: each run's shells.
fn aux_batches(aux: &BasisSet, width: usize) -> Vec<Range<usize>> {
    let n_shell = aux.nshells() as usize;
    let off = |s: usize| {
        if s == n_shell {
            aux.nao_sphe() as usize
        } else {
            aux.ao_offset_sphe(u32::try_from(s).unwrap_or(u32::MAX)) as usize
        }
    };
    let mut out = Vec::new();
    let mut first = 0;
    while first < n_shell {
        let mut last = first + 1;
        while last < n_shell && off(last + 1) - off(first) <= width {
            last += 1;
        }
        out.push(first..last);
        first = last;
    }
    out
}

/// The aux functions of the aux shells `shells`: B's rows of their batch.
pub(super) fn aux_funcs(aux: &BasisSet, shells: &Range<usize>) -> Range<usize> {
    let off = |s: usize| {
        if s == aux.nshells() as usize {
            aux.nao_sphe() as usize
        } else {
            aux.ao_offset_sphe(u32::try_from(s).unwrap_or(u32::MAX)) as usize
        }
    };
    off(shells.start)..off(shells.end)
}

/// The cells' launches of one aux batch `shells`: `(class, lp, cells)`,
/// each class's kept pairs, `kept` of them, against the batch's shells of
/// momentum `lp`.
pub(super) fn launches(
    aux: &BasisSet,
    kept: &[usize],
    shells: &Range<usize>,
) -> Vec<(usize, i32, usize)> {
    let mut of_l = [0usize; FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM as usize + 1];
    for s in shells.clone() {
        of_l[aux.shells()[s].angular_momentum().unsigned_abs() as usize] += 1;
    }
    let mut out = Vec::new();
    for (c, &pairs) in kept.iter().enumerate() {
        for (lp, &n) in (0i32..).zip(&of_l) {
            if n > 0 && pairs > 0 {
                out.push((c, lp, pairs * n));
            }
        }
    }
    out
}

/// The most sub-cells of any launch of one aux batch `shells`: each
/// class's kept pairs, `bra` the histogram of their bra record counts,
/// against the batch's shells of one momentum, cut into sub-cells
/// (`split.rs`) by any of the three kernels ([`Kernel::target`]), since
/// a pass may launch two over one plan (the Hessian's with the
/// gradient's, the cubic's with the Hessian's).
fn most_sub_cells(aux: &BasisSet, bra: &[Vec<(usize, usize)>], shells: &Range<usize>) -> usize {
    let n: Vec<usize> = bra.iter().map(|h| h.iter().map(|x| x.1).sum()).collect();
    (launches(aux, &n, shells).into_iter())
        .flat_map(|(c, lp, _)| {
            let a = histogram(
                (shells.clone().map(|s| &aux.shells()[s]))
                    .filter(|sh| sh.angular_momentum() == lp)
                    .map(|sh| sh.nprimitives() as usize),
            );
            [Kernel::Gradient, Kernel::Hessian, Kernel::Cubic]
                .map(|k| sub_cells(&bra[c], &a, k.target()))
        })
        .max()
        .unwrap_or(0)
}

/// The ERI buffer and its staging during a gradient pass, at aux batches
/// of at most `rows` rows of which at most `staged` stream from B's host
/// copy: the gather weights (the J/K call's first region, written by the
/// build), the gather tables, the `staged` packed rows of one batch, a
/// batch's squares (then Γ, then a column chunk of the fit), X (then Y),
/// its occupied pairs of every factor (then their fitted rows, or a
/// caller's store's rows), one
/// launch's cells, and on several GPUs a GPU's copies of D and of each
/// factor; pinned, the tables, the `staged` packed rows (then a column
/// chunk), the occupied pairs, one launch's cells, and on several GPUs
/// gpu0's host end of the copies. A launch of more sub-cells than the
/// cells hold is made as several, one after the other (`launch_batch`).
pub(super) struct GradientLayout {
    r: Regions,
    p: Regions,
    weights: usize,
    tables: usize,
    staging: usize,
    squares: usize,
    xy: usize,
    ab: usize,
    cells: usize,
    /// D's copy, then each factor's, each with its length: none on one GPU.
    copies: Vec<(usize, usize)>,
    h_tables: usize,
    h_packed: usize,
    h_ab: usize,
    h_cells: usize,
    /// The copies' host end, the longest copy's length.
    h_copy: Option<usize>,
}

/// The layout at `staged` rows of B's packed staging and batches of
/// `rows` rows, `staged` at most `rows`, with `pairs` elements a row over
/// every store (a factor's `k²` occupied pairs, a caller's store's
/// `n_occ k`), the widest left factor `k` (Y is a row's `n_ao` by its
/// store's left columns), a launch's `cells` cells; with `copies` the
/// lengths of each density and factor on a GPU past gpu0, empty on one
/// GPU. A row of a batch takes `n_ao² + n_ao k + pairs` doubles of the
/// buffer and `pairs` of its staging, and a staged row `n_col` more of
/// each.
fn gradient_layout(
    d: &EriDims,
    (staged, rows): (usize, usize),
    (pairs, k, dens): (usize, usize, usize),
    cells: usize,
    copies: &[usize],
) -> GradientLayout {
    let (n2, n_col, q) = (d.n_ao * d.n_ao, d.n_col, d.n_aux);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    GradientLayout {
        weights: r.add::<f64>(n_col),
        tables: r.add::<i32>(2 * n_col),
        staging: r.add::<f64>(staged * n_col),
        squares: r.add::<f64>((rows * n2 * dens).max(q)),
        xy: r.add::<f64>(rows * d.n_ao * k),
        ab: r.add::<f64>(rows * pairs),
        cells: r.add::<i32>(GRADIENT_CELL_FIELDS * cells),
        copies: copies.iter().map(|&len| (r.add::<f64>(len), len)).collect(),
        h_tables: p.add::<i32>(2 * n_col),
        h_packed: p.add::<f64>((staged * n_col).max(q)),
        h_ab: p.add::<f64>(rows * pairs),
        h_cells: p.add::<i32>(GRADIENT_CELL_FIELDS * cells),
        h_copy: copies.iter().copied().max().map(|len| p.add::<f64>(len)),
        r,
        p,
    }
}

/// Each shell's atom.
fn shell_atoms(basis: &BasisSet) -> Vec<i32> {
    let mut atom_of: Vec<i32> = basis.shells().iter().map(|_| 0).collect();
    for (a, id) in (0..basis.natoms()).zip(0i32..) {
        let first = basis.atom_shell_offset(a) as usize;
        let count = basis.atom_shell_count(a) as usize;
        atom_of[first..first + count].fill(id);
    }
    atom_of
}

/// What every GPU of a three-center pass reads (a gradient pass's, or the
/// Hessian's explicit pass, [`EriManager::hessian`]): the cut made once,
/// from gpu0's records.
pub(super) struct Plan<'p> {
    pub(super) d: &'p EriDims,
    pub(super) bases: (&'p BasisSet, &'p BasisSet),
    pub(super) gl: GradientLayout,
    /// The aux batch width of the second pass, in rows of B, and the aux
    /// batches, whole aux shells, and each batch's launches.
    pub(super) width: usize,
    pub(super) batches: Vec<Range<usize>>,
    launches: Vec<Vec<(usize, i32, usize)>>,
    /// The cells one kernel launch holds: a launch of more sub-cells is
    /// made as several.
    slot: usize,
    /// Each class's kept pairs: record range, spherical offsets, atoms.
    kept: Vec<Vec<[i32; 6]>>,
    pub(super) aux_atom: Vec<i32>,
    /// Each store's left and right columns `(n_l, k)`, a factor's `(k, k)`,
    /// its first element of a row's `Σ n_l k`, that sum, and the widest
    /// left factor.
    shapes: Vec<(usize, usize)>,
    at_pair: Vec<usize>,
    all_pairs: usize,
    kmax: usize,
    /// The most rows of a batch that streams rows of B, the rows its
    /// packed staging holds, which cut the fit's column chunks too; and
    /// the most of a batch that streams none, never fewer.
    rows_max: usize,
    rows_wide: usize,
    /// Whether Coulomb's and exchange's terms go apart, into the two halves
    /// of the accumulator.
    pub(super) split: bool,
    /// The densities a batch's Γ holds, each store its own with every
    /// Coulomb pair added, and a launch takes (`ssgeri3`'s several-density
    /// form): 1 is one Γ over every store and pair.
    pub(super) dens: usize,
    /// The Coulomb pairs each density takes, its own run of them in
    /// order, past one density: 0 adds every pair to every density.
    pub(super) pairs_a_density: usize,
}

/// One GPU's part of a gradient pass: its records, formed again on its
/// stream, and its tenants of the caller's scratch, each carved once.
struct OnGpu<'s> {
    bra: BraRecords<'s>,
    aux_dev: DeviceScratch<'s, f64>,
    aux_rec: Vec<i32>,
    aux_sph: Vec<i32>,
    wk: DeviceScratch<'s, f64>,
    /// u, then d.
    fitted: DeviceScratch<'s, f64>,
    g: DeviceScratch<'s, f64>,
    h_wk: Option<PinnedScratch<'s, f64>>,
    h_d: Option<PinnedScratch<'s, f64>>,
    h_g: Option<PinnedScratch<'s, f64>>,
}

impl<'s> OnGpu<'s> {
    /// GPU `g`'s records and scratch, on its stream, in `scratch`'s
    /// regions of `g`, its accumulators zeroed.
    fn form(
        d: &EriDims,
        (basis, aux): (&BasisSet, &BasisSet),
        threshold: f64,
        gpu: &GpuResources,
        scratch: &'s Lease<'_>,
    ) -> Result<Self> {
        let g = gpu.gpu();
        let sl = gradient_scratch(d, basis.natoms() as usize);
        let (bra, (aux_dev, aux_rec, aux_sph)) =
            records(d, (basis, aux), threshold, gpu, scratch, sl.base)?;
        let mut on = OnGpu {
            bra,
            aux_dev,
            aux_rec,
            aux_sph,
            wk: scratch.device(g, sl.wk),
            fitted: scratch.device(g, sl.d),
            g: scratch.device(g, sl.g),
            h_wk: Some(scratch.pinned(g, sl.h_wk)),
            h_d: Some(scratch.pinned(g, sl.h_d)),
            h_g: Some(scratch.pinned(g, sl.h_g)),
        };
        gpu.stream().zero(&mut on.wk)?;
        gpu.stream().zero(&mut on.fitted)?;
        gpu.stream().zero(&mut on.g)?;
        Ok(on)
    }
}

/// Holds the tenants of a manager call in a step's lease, carved by the
/// first run of the call and reused by every later one.
///
/// So a step can make the call again within its body (a lease's carves last
/// the body: `docs/memory.md`, "Step scratch"). One serves one kind of call:
/// [`EriManager::three_center`], [`EriManager::hessian`],
/// [`EriManager::fit`] or [`EriManager::transform_derivative`]. Its tenants
/// lie in the step's region of each kind on every GPU of the run, starting
/// at the 64-byte boundary past `past`, the `(device, pinned)` bytes at the
/// region's start that are another tenant's, and end where the call's
/// `*_scratch` at the same `past` says. A step that makes several kinds of
/// call lays them one past another, a scratch of this kind for each.
///
/// What the first run carved stays: the records (formed once on the
/// GPUs' streams, the screen with them) and the accumulators and their
/// host ends, which every run zeroes or writes before it reads, so a call
/// made twice gives what it gives once.
///
/// ```no_run
/// # fn run(
/// #     eri: &fb_integrals::df_eri::EriManager,
/// #     dims: &fb_integrals::df_eri::EriDims,
/// #     held: &mut fb_core_gpu::flow::Held<'_>,
/// #     lease: &fb_core_gpu::budget::Lease<'_>,
/// #     batches: &mut [(Vec<f64>, Vec<f64>, Vec<f64>)],
/// # ) -> fb_core::error_handling::Status {
/// use fb_integrals::df_eri::{EriManager, ResidentScratch};
///
/// // The fit's tenants at the start of the region, carved by the first
/// // batch's fit and reused by every later one.
/// let mut fit = ResidentScratch::new(lease, (0, 0));
/// for (store, partner, w) in batches {
///     eri.fit(dims, held, &mut fit, usize::MAX, (None, store), (None, partner), w)?;
/// }
/// # Ok(())
/// # }
/// ```
pub struct ResidentScratch<'s> {
    lease: &'s Lease<'s>,
    past: (usize, usize),
    carved: Carved<'s>,
}

/// What a [`ResidentScratch`] holds: nothing before its first call, then
/// that call's tenants on every GPU (on gpu0 alone for the transform).
pub(super) enum Carved<'s> {
    Nothing,
    Store(Vec<StoreOnGpu<'s>>),
    Hessian(Vec<super::hessian::OnGpu<'s>>),
    Cubic(Vec<super::cubic::OnGpu<'s>>),
    Fit(Vec<FitOnGpu<'s>>),
    Transform(Box<GpuRecords<'s>>),
}

/// A GPU's bra and aux records, as [`records`] forms them.
pub(super) struct GpuRecords<'s> {
    pub(super) bra: BraRecords<'s>,
    pub(super) aux_dev: DeviceScratch<'s, f64>,
    pub(super) aux_rec: Vec<i32>,
    pub(super) aux_sph: Vec<i32>,
}

impl<'s> ResidentScratch<'s> {
    /// A scratch of nothing carved yet, in `lease`'s regions past `past`,
    /// `(device, pinned)` bytes, `(0, 0)` at their start.
    #[must_use]
    pub fn new(lease: &'s Lease<'_>, past: (usize, usize)) -> Self {
        ResidentScratch {
            lease,
            past,
            carved: Carved::Nothing,
        }
    }

    /// The lease, the offset and what is carved, for a call of
    /// `call`'s kind: `None` before the first.
    ///
    /// # Panics
    /// If another kind of call carved it.
    pub(super) fn parts(
        &mut self,
        call: &str,
        mine: fn(&Carved<'s>) -> bool,
    ) -> (&'s Lease<'s>, (usize, usize), &mut Carved<'s>) {
        assert!(
            matches!(self.carved, Carved::Nothing) || mine(&self.carved),
            "a resident scratch serves one kind of manager call, and another carved this one \
             before {call}: give each kind a scratch of its own"
        );
        (self.lease, self.past, &mut self.carved)
    }
}

/// One GPU's part of a pass over a caller's store
/// ([`EriManager::three_center`]): its records, formed once on its stream,
/// and its tenants of the caller's scratch, carved by the first pass.
pub(super) struct StoreOnGpu<'s> {
    bra: BraRecords<'s>,
    aux_dev: DeviceScratch<'s, f64>,
    aux_rec: Vec<i32>,
    aux_sph: Vec<i32>,
    /// Each Coulomb pair's fitted vector, `n_aux` each.
    fitted: DeviceScratch<'s, f64>,
    g: DeviceScratch<'s, f64>,
    h_d: Option<PinnedScratch<'s, f64>>,
    h_g: Option<PinnedScratch<'s, f64>>,
}

impl<'s> StoreOnGpu<'s> {
    /// GPU `g`'s records, on its stream, and its tenants, in `scratch`'s
    /// regions of `g` past `past`, at `pairs` Coulomb pairs.
    fn carve(
        d: &EriDims,
        (basis, aux): (&BasisSet, &BasisSet),
        threshold: f64,
        gpu: &GpuResources,
        (scratch, past): (&'s Lease<'_>, (usize, usize)),
        pairs: usize,
    ) -> Result<Self> {
        let g = gpu.gpu();
        let sl = store_scratch(d, basis.natoms() as usize, pairs, past);
        let (bra, (aux_dev, aux_rec, aux_sph)) =
            records(d, (basis, aux), threshold, gpu, scratch, sl.base)?;
        Ok(StoreOnGpu {
            bra,
            aux_dev,
            aux_rec,
            aux_sph,
            fitted: scratch.device(g, sl.d),
            g: scratch.device(g, sl.g),
            h_d: Some(scratch.pinned(g, sl.h_d)),
            h_g: Some(scratch.pinned(g, sl.h_g)),
        })
    }

    /// A pass's start on GPU `gpu`: its accumulators zeroed, and each of
    /// `coulomb`'s fitted vectors, `n_aux` each, in the host end they go
    /// up from.
    ///
    /// # Panics
    /// If the tenants were carved at another count of Coulomb pairs.
    fn prepare(&mut self, gpu: &GpuResources, coulomb: &[CoulombPair<'_>], q: usize) -> Status {
        let h_d = self
            .h_d
            .as_mut()
            .expect("the fitted vectors' host end is home");
        assert_eq!(
            h_d.len(),
            q * coulomb.len(),
            "the resident scratch was carved by a pass at another count of Coulomb pairs"
        );
        for (to, (from, _)) in h_d.chunks_mut(q).zip(coulomb) {
            to.copy_from_slice(from);
        }
        gpu.stream().zero(&mut self.g)
    }
}

/// GPU `gpu`'s bra and aux records, formed again on its stream in `base`'s
/// spans of the caller's `scratch`, the screen at `threshold` with them:
/// the bra records, then the aux records with each aux shell's record
/// prefix and first function.
#[expect(clippy::type_complexity, reason = "the records and the aux's three")]
pub(super) fn records<'s>(
    d: &EriDims,
    (basis, aux): (&BasisSet, &BasisSet),
    threshold: f64,
    gpu: &GpuResources,
    scratch: &'s Lease<'_>,
    base: ScratchLayout,
) -> Result<(BraRecords<'s>, (DeviceScratch<'s, f64>, Vec<i32>, Vec<i32>))> {
    let g = gpu.gpu();
    let (aux_dev, aux_rec, aux_sph, _) = upload_aux(
        d,
        aux,
        gpu.stream(),
        (scratch.device(g, base.aux), scratch.pinned(g, base.h_aux)),
    )?;
    let bra = BraRecords::form(
        basis,
        (d.n_shell, d.n_prim),
        &d.classes,
        threshold,
        gpu.stream(),
        scratch,
        g,
        base.records,
    )?;
    Ok((bra, (aux_dev, aux_rec, aux_sph)))
}

/// A GPU's D and factors: gpu0's the caller's, every other GPU's its
/// copies in `copies`, D's then each factor's.
fn inputs<'a>(
    copies: &'a [DeviceTenant<f64>],
    coulomb: Part<'a, f64>,
    exchange: &[ExchangeFactor<'a>],
) -> (Part<'a, f64>, Vec<ExchangeFactor<'a>>) {
    match copies.split_first() {
        None => (coulomb, exchange.to_vec()),
        Some((dc, cs)) => (
            part(dc, 0, coulomb.len()),
            (exchange.iter().zip(cs))
                .map(|(&(c, k, s), cc)| (part(cc, 0, c.len()), k, s))
                .collect(),
        ),
    }
}

/// On several GPUs, gpu0's D and each factor to every other GPU through
/// the host, into the copies of `gl`, behind the work on `gpu0`'s stream
/// so far; nothing on one GPU.
fn copy_out(
    state: &mut [GpuState],
    gpu0: &GpuResources,
    gl: &GradientLayout,
    coulomb: Part<'_, f64>,
    exchange: &[ExchangeFactor<'_>],
) -> Status {
    let srcs: Vec<_> = std::iter::once(coulomb)
        .chain(exchange.iter().map(|f| f.0))
        .collect();
    copy_parts(state, gpu0, gl, &srcs)
}

/// On several GPUs, gpu0's `srcs` to every other GPU through the host,
/// into the copies of `gl` in their order, behind the work on `gpu0`'s
/// stream so far; nothing on one GPU.
pub(super) fn copy_parts(
    state: &mut [GpuState],
    gpu0: &GpuResources,
    gl: &GradientLayout,
    srcs: &[Part<'_, f64>],
) -> Status {
    let Some(h_copy) = gl.h_copy else {
        return Ok(());
    };
    state[GPU0].ring[0].fork_from(gpu0.stream())?;
    for (src, &(at, len)) in srcs.iter().zip(&gl.copies) {
        broadcast(state, src, &gl.r.span(at, len), &gl.p.span(h_copy, len))?;
    }
    Ok(())
}

/// GPU `st`'s copies of D and the factors, tenants of its ERI buffer:
/// none on gpu0.
pub(super) fn copies_of(
    gpu: usize,
    st: &mut GpuState,
    gl: &GradientLayout,
) -> Vec<DeviceTenant<f64>> {
    if gpu == GPU0 {
        return Vec::new();
    }
    (gl.copies.iter())
        .map(|&(at, len)| st.buf.tenant(&gl.r.span::<f64>(at, len)))
        .collect()
}

/// The most rows of an aux batch at a width of `w` rows: `w`, or the
/// widest aux shell's where that is more.
fn batch_rows(aux: &BasisSet, w: usize) -> usize {
    (aux_batches(aux, w).iter())
        .map(|b| aux_funcs(aux, b).len())
        .max()
        .unwrap_or(0)
}

/// Whether a gradient pass's batches at a width of `w` rows, the staging
/// for B's rows at a width of `staged`, fit an ERI buffer of `buf` bytes
/// and a pinned staging of `pinned`, with `kept` the kept pairs of each
/// class, stores of `shapes` left and right columns, `copies` the
/// lengths a GPU past gpu0 holds copies of and `dens` the densities a
/// launch takes, each its own Γ.
fn batch_fits(
    d: &EriDims,
    aux: &BasisSet,
    kept: &[usize],
    stores: (&[(usize, usize)], &[usize], usize),
    (buf, pinned): (usize, usize),
    (staged, w): (usize, usize),
) -> bool {
    let l = batch_layout(d, aux, kept, stores, (staged, w));
    l.r.bytes() <= buf && l.p.bytes() <= pinned
}

/// The layout of a pass's batches at a width of `w` rows and a staging
/// for B's rows at a width of `staged`, as [`batch_fits`] asks of it.
fn batch_layout(
    d: &EriDims,
    aux: &BasisSet,
    kept: &[usize],
    (shapes, copies, dens): (&[(usize, usize)], &[usize], usize),
    (staged, w): (usize, usize),
) -> GradientLayout {
    let pairs: usize = shapes.iter().map(|(l, k)| l * k).sum();
    let kmax = shapes.iter().map(|s| s.0).max().unwrap_or(0);
    let cells = (aux_batches(aux, w).iter())
        .flat_map(|b| launches(aux, kept, b))
        .map(|l| l.2)
        .max()
        .unwrap_or(0);
    let rows = (batch_rows(aux, staged), batch_rows(aux, w));
    gradient_layout(d, rows, (pairs, kmax, dens), cells, copies)
}

/// The lengths a GPU past gpu0 holds copies of on `n_gpus` GPUs, D's
/// `n_ao²` then each factor's `n_ao × k`: none on one GPU.
fn copy_lens(n_ao: usize, ks: &[usize], n_gpus: usize) -> Vec<usize> {
    if n_gpus > 1 {
        std::iter::once(n_ao * n_ao)
            .chain(ks.iter().map(|k| n_ao * k))
            .collect()
    } else {
        Vec::new()
    }
}

/// Each exchange factor's shape as a store's, `(k, k)`.
fn square(ks: &[usize]) -> Vec<(usize, usize)> {
    ks.iter().map(|&k| (k, k)).collect()
}

/// The lengths a GPU past gpu0 holds copies of in a pass over a caller's
/// store on `n_gpus` GPUs: each Coulomb pair's density, `n_ao²`, then the
/// left factor, `n_ao × n_occ`, and the right one, `n_ao × k`; none on one
/// GPU.
fn store_copy_lens(
    n_ao: usize,
    (n_occ, k): (usize, usize),
    pairs: usize,
    n_gpus: usize,
) -> Vec<usize> {
    if n_gpus > 1 {
        (std::iter::repeat_n(n_ao * n_ao, pairs))
            .chain([n_ao * n_occ, n_ao * k])
            .collect()
    } else {
        Vec::new()
    }
}

/// The spans of a pass over a caller's store in the caller's scratch, on
/// each GPU, past its first `past` bytes, `(device, pinned)`, another
/// tenant's: the records the build's scratch holds, then each Coulomb
/// pair's fitted vector and the accumulators, each with its host end.
struct StoreScratch {
    base: ScratchLayout,
    d: Span<f64>,
    g: Span<f64>,
    h_d: Span<f64>,
    h_g: Span<f64>,
}

fn store_scratch(d: &EriDims, n_atom: usize, pairs: usize, past: (usize, usize)) -> StoreScratch {
    let mut base = scratch_layout_past(d, past);
    let (len, acc) = (pairs * d.n_aux, 6 * n_atom * MAX_DENSITIES);
    let (d_, g) = (base.device.span(len), base.device.span(acc));
    let (h_d, h_g) = (base.pinned.span(len), base.pinned.span(acc));
    StoreScratch {
        base,
        d: d_,
        g,
        h_d,
        h_g,
    }
}

impl EriManager {
    /// Refuse bases past the derivative kernels' tables, before any
    /// launch: an orbital shell past g or an aux shell past l = 8
    /// (`FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM`,
    /// `FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM`), the energy's reach,
    /// so every basis with an energy passes. [`Self::gradient`],
    /// [`Self::hessian`] and [`Self::jk_derivative`] each ask this first,
    /// and a step's `mem_budget` asks it too, so a plan refuses what the
    /// pass would after the SCF.
    ///
    /// ```
    /// use fb_integrals::df_eri::{EriDims, EriManager};
    ///
    /// let molecule = fb_io::xyz::parse_xyz("1\n\nZn 0 0 0\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// // Zn's shells: through g in cc-pVTZ, its acCD set's through l = 8.
    /// let tz = place(fb_io::basis::resolve_basis("cc-pvtz").unwrap());
    /// let accd = place(fb_io::basis::resolve_aux_basis("cc-pvtz-accd-6-6").unwrap());
    /// assert!(EriManager::derivatives_reach(&EriDims::count(&tz, Some(&accd))).is_ok());
    /// ```
    ///
    /// # Errors
    /// `Unsupported`, naming the momentum, for an orbital shell past g or
    /// an aux shell past l = 8.
    pub fn derivatives_reach(dims: &EriDims) -> Status {
        let lb = dims.classes.iter().map(|c| c.lb).max().unwrap_or(0);
        if lb > FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM {
            return Err(Error::unsupported(format!(
                "eri: the density-fitted gradient and Hessian have kernels for orbital shells \
                 up to l = {FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM}, and the basis has one of \
                 l = {lb}"
            )));
        }
        let lp = dims.aux_shells_of_l.len().saturating_sub(1);
        if lp > FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM as usize {
            return Err(Error::unsupported(format!(
                "eri: the density-fitted gradient and Hessian have kernels for aux shells up to \
                 l = {FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM}, and the aux basis has one of \
                 l = {lp}"
            )));
        }
        Ok(())
    }

    /// `least()`, a derivative call's least, for a basis the derivative
    /// kernels reach ([`Self::derivatives_reach`]); `(0, 0)` past them,
    /// where a reader declares no demand and the call refuses. What a
    /// derivative call's debug contract compares with the least the
    /// manager was made at.
    pub(super) fn reached(
        dims: &EriDims,
        least: impl FnOnce() -> (usize, usize),
    ) -> (usize, usize) {
        Self::derivatives_reach(dims).map_or((0, 0), |()| least())
    }

    /// The bytes of the gradient pass's resident scratch on each GPU,
    /// `(device, pinned)`, for a molecule of `n_atom` atoms: what the
    /// caller's `mem_budget` declares on every GPU of the run, at the start
    /// of its region of each kind, and hands [`Self::gradient`] the lease
    /// of. It holds what is whole on a GPU beside L: the bra and aux
    /// records (the build's scratch, formed again), `Wᴷ` (`n_aux²`), d, and
    /// the accumulators, each with its host end.
    #[must_use]
    pub fn gradient_scratch(dims: &EriDims, n_atom: usize) -> (usize, usize) {
        let s = gradient_scratch(dims, n_atom);
        (s.base.device.bytes(), s.base.pinned.bytes())
    }

    /// Whether a gradient pass holds a batch of one aux shell in the ERI
    /// buffer and pinned staging that [`Self::new`] sizes at `mem_per_gpu`,
    /// `densities` and `ring` on `n_gpus` GPUs, with exchange factors of
    /// `ks` columns and every shell pair of `dims` kept: the plan's
    /// question, which [`Self::gradient`] answers again at the pairs the
    /// build's screen kept, never fewer fitting. A caller's `mem_budget`
    /// that is given `false` refuses the plan, as [`Self::gradient`] would
    /// after everything before it had run.
    #[must_use]
    pub fn gradient_fits(
        dims: &EriDims,
        aux: &BasisSet,
        (densities, ring): (usize, usize),
        mem_per_gpu: Option<u64>,
        ks: &[usize],
        n_gpus: usize,
    ) -> bool {
        let d = dims;
        let limit = mem_per_gpu.unwrap_or(DEFAULT_MEM_PER_GPU);
        let (width, jk_width, _) = batch_widths(d, densities, ring, limit, n_gpus);
        let (pair, jk) = (
            ring_layout(d, width, ring, 0),
            jk_layout(d, &sized(d, densities), jk_width, ring, false),
        );
        let kept: Vec<usize> = d.classes.iter().map(|c| c.n_pair).collect();
        batch_fits(
            d,
            aux,
            &kept,
            (&square(ks), &copy_lens(d.n_ao, ks, n_gpus), 1),
            (
                pair.r.bytes().max(jk.r.bytes()),
                pair.p.bytes().max(jk.p.bytes()),
            ),
            (1, 1),
        )
    }

    /// The aux batch widths of a three-center pass on `n_gpus` GPUs, in
    /// rows of B, `(staged, width)`; `None` when no batch of one aux shell
    /// fits.
    ///
    /// - `staged`, the width of a batch that streams rows of B: the widest
    ///   whose batch, every row of it staged, fits the ERI buffer and its
    ///   pinned staging ([`batch_fits`]), never past [`Self::jk_width`].
    ///   The cap is the staging's: a J/K call's width is the widest whose
    ///   packed rows one pinned buffer of `PASS_STAGING_BYTES` holds, and a
    ///   batch's streamed rows go up through as many bytes.
    /// - `width`, the width of a batch that streams none (pass two's,
    ///   which reads no B, and pass one's on a GPU whose whole share is
    ///   resident): with `past_jk`, the widest at or past `staged` that
    ///   fits beside the staging of `staged` rows, never past a GPU's
    ///   share of the rows; without, `staged`.
    fn gradient_batch_width(
        &self,
        d: &EriDims,
        aux: &BasisSet,
        kept: &[usize],
        (shapes, copies, n_gpus, dens): (&[(usize, usize)], &[usize], usize, usize),
        (buf, pinned): (usize, usize),
        past_jk: bool,
    ) -> Option<(usize, usize)> {
        let fits = |w| batch_fits(d, aux, kept, (shapes, copies, dens), (buf, pinned), w);
        let index = i32::MAX as usize / (d.n_ao * d.n_ao * dens).max(1);
        let staged = widest_in(1, self.jk_width.min(index).max(1), |w| fits((w, w))).unwrap_or(1);
        if !fits((staged, staged)) {
            return None;
        }
        if !past_jk {
            return Some((staged, staged));
        }
        let longest = share(d.n_aux, 0, n_gpus.max(1)).len();
        let most = longest.min(index).max(staged);
        Some((
            staged,
            widest_in(staged, most, |w| fits((staged, w))).unwrap_or(staged),
        ))
    }

    /// The cut of the Hessian's explicit pass on `n_gpus` GPUs, from
    /// gpu0's records `bra`, over a store of `shape` left and right
    /// columns and `pairs` Coulomb pairs, as [`Self::three_center`]'s:
    /// each class's kept pairs, the aux batch width (the widest whose
    /// batch fits the ERI buffer and pinned staging of `room` bytes, never
    /// past [`Self::jk_width`]), the batches, their launches and the
    /// layout; `None` when no batch of one aux shell fits. `split` puts
    /// Coulomb's and exchange's terms apart.
    pub(super) fn plan<'p>(
        &self,
        d: &'p EriDims,
        bases: (&'p BasisSet, &'p BasisSet),
        bra: &BraRecords<'_>,
        (shape, pairs, n_gpus): ((usize, usize), usize, usize),
        room: (usize, usize),
        split: bool,
    ) -> Option<Plan<'p>> {
        let copies = store_copy_lens(d.n_ao, shape, pairs, n_gpus);
        self.cut(
            d,
            bases,
            bra,
            (&[shape], copies, n_gpus, 1),
            room,
            (split, false),
        )
    }

    /// [`Self::plan`] over stores of `shapes` left and right columns, a
    /// factor's `(k, k)`, with `copies` the lengths a GPU past gpu0 holds
    /// copies of; and with `past_jk` the batches that stream no row of B
    /// at a width of their own, past [`Self::jk_width`]
    /// ([`Self::gradient_batch_width`]).
    pub(super) fn cut<'p>(
        &self,
        d: &'p EriDims,
        bases: (&'p BasisSet, &'p BasisSet),
        bra: &BraRecords<'_>,
        (shapes, copies, n_gpus, dens): (&[(usize, usize)], Vec<usize>, usize, usize),
        room: (usize, usize),
        (split, past_jk): (bool, bool),
    ) -> Option<Plan<'p>> {
        let (basis, aux) = bases;
        // Each class's kept pairs, from gpu0's records: record range,
        // spherical offsets, atoms. Every GPU screens every pair alike.
        let atom_of = shell_atoms(basis);
        let mut kept: Vec<Vec<[i32; 6]>> = d.classes.iter().map(|_| Vec::new()).collect();
        let mut filled_c: Vec<usize> = d.classes.iter().map(|_| 0).collect();
        for_each_pair(basis, |la, lb, bra_s, ket_s| {
            let c = class_of(&d.classes, la, lb);
            let (k, first) = (filled_c[c], bra.first_pair[c]);
            filled_c[c] += 1;
            if bra.kept[first + k] {
                #[expect(
                    clippy::cast_possible_wrap,
                    reason = "BraRecords::form's check: an AO's offset is below the basis's functions, an i32"
                )]
                let (off_a, off_b) = (
                    basis.ao_offset_sphe(bra_s) as i32,
                    basis.ao_offset_sphe(ket_s) as i32,
                );
                kept[c].push([
                    bra.prefix[first + c + k],
                    bra.prefix[first + c + k + 1],
                    off_a,
                    off_b,
                    atom_of[bra_s as usize],
                    atom_of[ket_s as usize],
                ]);
            }
        });

        let n_kept: Vec<usize> = kept.iter().map(Vec::len).collect();
        let stores = (shapes, &copies[..], n_gpus, dens);
        let (staged, width) = self.gradient_batch_width(d, aux, &n_kept, stores, room, past_jk)?;
        let batches = aux_batches(aux, width);
        let (rows_max, rows_wide) = (
            batch_rows(aux, staged).max(1),
            batch_rows(aux, width).max(1),
        );
        let all_launches: Vec<_> = batches.iter().map(|s| launches(aux, &n_kept, s)).collect();
        let cells_max = (all_launches.iter().flatten())
            .map(|l| l.2)
            .max()
            .unwrap_or(0);
        let kmax = shapes.iter().map(|s| s.0).max().unwrap_or(0);
        let all_pairs: usize = shapes.iter().map(|(l, k)| l * k).sum();
        // The cells a launch is made of: the most sub-cells of any launch
        // (`docs/gpu_layer.md`, "Deep contractions"), or as many as the
        // room left at this width holds, never fewer than the whole cells
        // of the largest launch, which the width was cut to hold.
        let bra_recs: Vec<Vec<(usize, usize)>> = (kept.iter())
            .map(|ps| histogram(ps.iter().map(|p| usize::try_from(p[1] - p[0]).unwrap_or(0))))
            .collect();
        let most = (batches.iter())
            .map(|s| most_sub_cells(aux, &bra_recs, s))
            .max()
            .unwrap_or(0);
        let layout = |cells| {
            gradient_layout(
                d,
                (rows_max, rows_wide),
                (all_pairs, kmax, dens),
                cells,
                &copies,
            )
        };
        let slot = widest_in(cells_max, most, |cells| {
            let l = layout(cells);
            l.r.bytes() <= room.0 && l.p.bytes() <= room.1
        })
        .unwrap_or(cells_max);
        let gl = layout(slot);
        Some(Plan {
            d,
            bases,
            width,
            batches,
            launches: all_launches,
            slot,
            kept,
            aux_atom: shell_atoms(aux),
            at_pair: shapes
                .iter()
                .scan(0, |at, (l, k)| {
                    let first = *at;
                    *at += l * k;
                    Some(first)
                })
                .collect(),
            shapes: shapes.to_vec(),
            all_pairs,
            kmax,
            rows_max,
            rows_wide,
            split,
            dens,
            pairs_a_density: 0,
            gl,
        })
    }

    /// The gradient's three-center term and the metric's weight at a
    /// Coulomb density D and exchange factors C_f, one pass over every row
    /// of B spread over every GPU of the run, each GPU's resident rows read
    /// where they lie and the rest streamed from B's host copy: for the
    /// energy
    ///
    /// ```text
    /// E = ½ tr(D J(D)) + Σ_f s_f tr(P_f K(P_f)),    P_f = C_f C_fᵀ
    /// ```
    ///
    /// (a closed shell's `½ tr(D J) − ¼ tr(D K)` at `D = 2 C Cᵀ` is one
    /// factor, `s = −1`), its two-electron gradient is
    /// `Σ Γ d(mn|P)/dR + Σ W d(P|Q)/dR`, and the pass leaves the first sum
    /// and W in `into` (`docs/gradient.md`, "The equations"); the second
    /// sum is the host's (`fb_integrals_host`'s `metric_gradient`).
    /// `coulomb` is D, `n_ao²` on gpu0, and each of `exchange` a factor
    /// ([`ExchangeFactor`]). `occupied` is, where the caller has it, the
    /// MO store's occupied block `(ij|Q)` at the one factor's C
    /// ([`Self::mo_store`]'s first block, `n_aux × k (k + 1) / 2`): the
    /// pass then takes A from it and u from its trace and runs no pass one
    /// ("From the MO store" below), which holds only for a closed shell's
    /// one factor whose D is `2 C Cᵀ`. `pairs` is the host's store of the
    /// fitted occupied pairs, `n_aux × Σ_f k_f²`, the caller's, written and
    /// read back by the pass. `scratch` is the caller's lease, whose regions on
    /// every GPU start with [`Self::gradient_scratch`]'s bytes. It takes no
    /// lock: the GPU guards and the manager's come in `held`, as for
    /// [`Self::build_jk`]; `dims` and `bases` are the ones the manager was
    /// made and built for. It reads the densities and writes `into` and
    /// `pairs`, and keeps nothing of the caller's.
    ///
    /// # The passes
    ///
    /// A batch that streams rows of B is at most as wide as the ERI buffer
    /// and its staging hold with every row of it staged, never past
    /// [`Self::jk_width`], the width one pinned buffer of a J/K call's
    /// ring stages. Pass two reads no B: it runs in aux batches of whole
    /// aux shells at a width of its own ([`Self::gradient_width`]), the
    /// widest the buffer holds beside that staging, past
    /// [`Self::jk_width`] and never past a GPU's share of the rows. Pass
    /// one runs in batches of as many rows on a GPU whose whole share is
    /// resident, which stages none, and at the staged width on a GPU that
    /// streams (`docs/gradient.md`, "The batch's width"). One room on each
    /// GPU: a batch's copies wait for the compute before it.
    ///
    /// 0. **The records**, formed again on every GPU's stream in its
    ///    scratch, the screen with them; gpu0's cut the batches. On several
    ///    GPUs D and each factor cross from gpu0 through the host, as a J/K
    ///    call's densities do.
    /// 1. **Pass one,** every GPU over its share of B's rows, the J/K
    ///    call's: a batch's packed rows are spread into squares `B_Q` by the
    ///    J/K call's gather on the GPU's first ring stream, its rows
    ///    resident on that GPU ([`Self::resident_rows`], the first of its
    ///    share, made whole there first on several GPUs if no J/K call
    ///    has, "The host copy", on [`EriManager`]) where they lie, the rest
    ///    uploaded first from the host copy; then `u_Q = B_Q · D` (gemv),
    ///    and per factor `X_Q = B_Q C` and `A_Q = Cᵀ X_Q` (strided-batched
    ///    gemms), A down into `pairs` at the batch's rows. Each GPU's rows
    ///    of u come down and are summed on the host, the other rows zero.
    /// 2. **The fit.** u goes up to every GPU and each solves `d = L⁻ᵀ u`,
    ///    one trsm against its own L. A is symmetric in ij, so the fit
    ///    runs over the factors' `Σ k (k + 1) / 2` packed pairs `i ≤ j`,
    ///    shared out as B's rows are, and each GPU fits its own, per factor
    ///    `c = L⁻ᵀ A` a column chunk at a time (up, trsm, down, each pair's
    ///    column written to its mirror's too) and `Wᴷ += −s c cᵀ` over its
    ///    chunks by syrks, a pair `i < j` at twice the weight, so the same
    ///    sum over every column at half the trsm and half the product.
    ///    `Wᴶ = −½ d dᵀ` on the host.
    /// 3. **Pass two,** every GPU over its run of the aux batches, the
    ///    `g`-th of `n` equal runs. A batch's rows of each c go up, then
    ///    `Y = c Cᵀ` and `Γᴷ += 2 s Y C`, and `Γᴶ = d ⊗ vec D`, by gemms,
    ///    spherical as built; then `ssgeri3`, one launch per class and aux
    ///    momentum on the ring stream, the batch's row count its `n_aux`,
    ///    adding into the GPU's accumulator, or with `into.exchange` Γᴶ's
    ///    and Γᴷ's each into its own.
    /// 4. **The sums.** Every GPU's accumulators and `Wᴷ` come down on its
    ///    first ring stream and are summed on the host in GPU order: the
    ///    terms are the host's, so this moves what a reduction onto gpu0
    ///    and its download would, without a receive buffer of `n_aux²` on
    ///    gpu0. On one GPU they are its own.
    ///
    /// **Its stages** are scopes of the caller's step
    /// (`docs/diagnostics.md`, "Scopes"): `pass one`, `fit` and `pass two`,
    /// each ended as a stage over every GPU's stream
    /// ([`Scope::end`](fb_core_gpu::flow::Scope::end)), and under each, on
    /// every GPU's thread, its own stages at `trace`, consecutive in a
    /// batch or a column chunk and ended over that GPU's stream and its
    /// first ring stream. Pass one's, a batch each: `rows` (B's rows up
    /// and the gather), `gemv` (u), `gemms` (X and A) and `download` (A
    /// into `pairs`). The fit's: `d` (u up and its trsm), then a column
    /// chunk each `upload`, `trsm`, `product` (into `Wᴷ`) and `download`.
    /// Pass two's, a batch each (twice a batch when split): `rows` (c's
    /// rows up), `gamma` (the gemms that form Γ) and `launches` (the
    /// cells and `ssgeri3`), and under `launches` a plain scope `cells`,
    /// the host's write of one kernel launch's cells, so its count is the
    /// pass's kernel launches. Under the run's `sync_stages`, a
    /// measurement, each stage runs to the device's end of it, which ends
    /// the overlap of a batch's copies with the compute before it; without
    /// it the pass adds no sync. The Hessian's explicit pass
    /// ([`Self::hessian`]) runs the same second pass, so pass two's three
    /// rows are in its step's times too.
    ///
    /// **From the MO store** (`docs/gradient.md`, "The passes"). Pass one's
    /// `A_Q = Cᵀ B_Q C` is the MO store's `(ij|Q)` before the fit, and at
    /// `D = 2 C Cᵀ` its `u_Q = B_Q · D` is `2 Σ_i A_Q,ii`, the block's
    /// trace. With `occupied` the pass reads B not at all: u is that trace,
    /// summed on the host, and the fit reads each packed pair's column of
    /// A from the block's rows where pass one's would be in `pairs`, so the
    /// occupied block is held once, the store's. The fit and pass two are
    /// as above, and `pass one` is not among the stages. The terms are pass
    /// one's but for the order of A's and u's sums, the store's gemms
    /// against pass one's.
    ///
    /// **Resident rows.** A batch's rows are the same doubles on its GPU
    /// whether they lay there or went up, and pass one's work on a row is
    /// that row's alone, so the pass's terms do not depend on which rows
    /// are resident, nor on how many GPUs share the rows and the batches:
    /// the same arithmetic, but for the order of the kernels' atomic adds
    /// and of the sums over the GPUs. The pass fills the resident rows
    /// first (`fill`) when no reader has since the build, so it reads them
    /// where they lie from its first call.
    ///
    /// **The screen.** The cells skip the shell pairs B's build dropped
    /// (the records' screen formed again at `[eri] schwarz_threshold`), and
    /// a dropped pair's columns of B are zeros as the build left them.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported` when no
    /// batch of one aux shell fits the ERI buffer: raise `[eri]
    /// mem_per_gpu`. [`Self::gradient_fits`] asks the same of a plan.
    /// `Unsupported`, before anything is launched, for an orbital shell past
    /// g or an aux shell past l = 8 ([`Self::derivatives_reach`]).
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock.
    #[expect(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[expect(clippy::too_many_lines, reason = "the pass, step for step")]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(eq!(coulomb.len(), dims.n_ao * dims.n_ao), "D is n_ao × n_ao")]
    #[debug_requires(
        exchange.iter().all(|&(c, k, _)| 1 <= k && k <= dims.n_ao && c.len() == dims.n_ao * k),
        "each factor is n_ao × k, k at most n_ao"
    )]
    #[debug_requires(
        eq!(pairs.len(), dims.n_aux * exchange.iter().map(|f| f.1 * f.1).sum::<usize>()),
        "pairs holds n_aux rows of every factor's k² pairs"
    )]
    #[debug_requires(
        occupied.is_none_or(|oo| {
            exchange.len() == 1 && oo.len() == dims.n_aux * exchange[0].1 * (exchange[0].1 + 1) / 2
        }),
        "the MO store's occupied block is one factor's, n_aux × k (k + 1) / 2"
    )]
    #[debug_requires(
        eq!(into.three_center.len(), 3 * bases.0.natoms() as usize)
            && eq!(into.w.len(), dims.n_aux * dims.n_aux)
            && into.exchange.as_ref().is_none_or(|(g, w)| {
                g.len() == 3 * bases.0.natoms() as usize && w.len() == dims.n_aux * dims.n_aux
            }),
        "each term is n_atom × 3 and each W n_aux × n_aux"
    )]
    #[debug_requires(lt!(0, bases.0.natoms()), "a molecule of at least one atom")]
    #[track_caller]
    pub fn gradient(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &Lease<'_>,
        coulomb: Part<'_, f64>,
        exchange: &[ExchangeFactor<'_>],
        occupied: Option<&[f64]>,
        pairs: &mut [f64],
        into: GradientInto<'_>,
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let q = d.n_aux;
        let n_atom = bases.0.natoms() as usize;
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        // Pass one's resident rows, whole on each GPU once filled; from the
        // MO store the pass reads no row of B.
        if occupied.is_none() {
            self.b.fill(&mut state)?;
        }

        // The records on every GPU, and the accumulators zeroed.
        let threshold = self.threshold;
        let mut ons = fan_out(gpus.iter_mut().collect(), |gpu: &mut &mut GpuResources| {
            OnGpu::form(d, bases, threshold, gpu, scratch)
        })?;
        let ks: Vec<usize> = exchange.iter().map(|f| f.1).collect();
        let st0 = &state[GPU0];
        let Some(p) = self.cut(
            d,
            bases,
            &ons[GPU0].bra,
            (&square(&ks), copy_lens(d.n_ao, &ks, n_gpus), n_gpus, 1),
            (st0.buf.len(), st0.pinned.len()),
            (into.exchange.is_some(), true),
        ) else {
            return Err(Error::unsupported(
                "[eri] mem_per_gpu: no gradient batch of one aux shell fits the ERI buffer; \
                 raise it",
            ));
        };
        self.gradient_width.store(p.width, Ordering::Relaxed);

        // D and each factor to the other GPUs through the host, behind the
        // caller's work and the records.
        copy_out(&mut state, gpus[GPU0], &p.gl, coulomb, exchange)?;

        let store = Mutex::new(&mut *pairs);
        let mut u: Vec<PinnedScratch<'_, f64>> = match occupied {
            // From the MO store: u the occupied block's trace, twice, on
            // the host, and A read by the fit from the block.
            Some(oo) => {
                let mut u: Vec<PinnedScratch<'_, f64>> = (ons.iter_mut())
                    .map(|on| on.h_d.take().expect("u's host end is home"))
                    .collect();
                if let Some(first) = u.first_mut() {
                    trace_of(oo, exchange[0].1, first);
                }
                u
            }
            None => {
                // Pass one, every GPU over its share of B's rows, the J/K
                // call's, whose first rows are its resident ones; the rest
                // are in the host copy. A into `pairs`.
                let shares: Vec<Range<usize>> =
                    (0..n_gpus).map(|g| self.b.share(g, n_gpus)).collect();
                let host = self.b.host.read().unwrap_or_else(PoisonError::into_inner);
                let b: &[f64] = &host;
                let on_card = |g: usize| self.b.resident[g];
                let stage = scope!("pass one");
                let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
                    .zip(ons.iter_mut())
                    .zip(&shares)
                    .collect();
                fan_out(work, |(((gpu, st), on), share)| {
                    let g = gpu.gpu();
                    let copies = copies_of(g, st, &p.gl);
                    let mine = inputs(&copies, coulomb, exchange);
                    pass_one(
                        &p,
                        (b, share.clone(), on_card(g)),
                        gpu,
                        st,
                        on,
                        mine,
                        &store,
                    )
                })?;
                stage.end(gpus.iter().map(|g| g.stream()))?;
                drop(host);
                // u summed over the GPUs on the host, each GPU's rows its
                // own and the rest zero.
                let mut u: Vec<PinnedScratch<'_, f64>> = (ons.iter_mut())
                    .map(|on| on.h_d.take().expect("u's host end is home"))
                    .collect();
                if let Some((sum, rest)) = u.split_first_mut() {
                    for other in rest.iter() {
                        sum.iter_mut().zip(other.iter()).for_each(|(s, x)| *s += x);
                    }
                }
                u
            }
        };
        // u handed to every GPU.
        if let Some((sum, rest)) = u.split_first_mut() {
            for other in rest.iter_mut() {
                other.copy_from_slice(sum);
            }
        }
        for (on, u) in ons.iter_mut().zip(u) {
            on.h_d = Some(u);
        }

        // The fit, every GPU over its share of the packed occupied pairs,
        // each pair i ≤ j of a factor once.
        let stage = scope!("fit");
        let packed: usize = exchange.iter().map(|f| triangle_len(f.1)).sum();
        let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
            .zip(ons.iter_mut())
            .zip(self.l.iter())
            .collect();
        fan_out(work, |(((gpu, st), on), l)| {
            let mine = share(packed, gpu.gpu(), n_gpus);
            fit(&p, exchange, gpu, st, l, on, (mine, occupied, &store))
        })?;
        stage.end(gpus.iter().map(|g| g.stream()))?;

        // Pass two, every GPU over its run of the aux batches.
        let stage = scope!("pass two");
        let pairs: &[f64] = pairs;
        let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
            .zip(ons.iter_mut())
            .collect();
        fan_out(work, |((gpu, st), on)| {
            let g = gpu.gpu();
            let run = share(p.batches.len(), g, n_gpus);
            let copies = copies_of(g, st, &p.gl);
            let mine = inputs(&copies, coulomb, exchange);
            pass_two(&p, run, gpu, st, on, mine, pairs)
        })?;
        stage.end(gpus.iter().map(|g| g.stream()))?;

        // The sums over the GPUs in GPU order, on the host; Wᴶ from d.
        let (gj, gk) = (0..3 * n_atom, 3 * n_atom..6 * n_atom);
        let mut ons = ons.into_iter();
        let mut on0 = ons.next().expect("at least one GPU");
        let (mut h_wk, h_d, mut h_g) = (
            on0.h_wk.take().expect("Wᴷ's host end is home"),
            on0.h_d.take().expect("d's host end is home"),
            on0.h_g.take().expect("the accumulators' host end is home"),
        );
        for mut on in ons {
            let (wk, g) = (
                on.h_wk.take().expect("Wᴷ's host end is home"),
                on.h_g.take().expect("the accumulators' host end is home"),
            );
            h_wk.iter_mut().zip(wk.iter()).for_each(|(s, x)| *s += x);
            h_g.iter_mut().zip(g.iter()).for_each(|(s, x)| *s += x);
        }
        let GradientInto {
            three_center,
            w,
            exchange: apart,
        } = into;
        three_center.copy_from_slice(&h_g[gj.clone()]);
        for (col, out) in w.chunks_mut(q).enumerate() {
            for (row, v) in out.iter_mut().enumerate() {
                *v = -0.5 * h_d[row] * h_d[col];
            }
        }
        match apart {
            Some((g_k, w_k)) => {
                g_k.copy_from_slice(&h_g[gk]);
                w_k.copy_from_slice(&h_wk);
            }
            None => w.iter_mut().zip(h_wk.iter()).for_each(|(v, x)| *v += x),
        }
        Ok(())
    }

    /// The bytes of a step's scratch on each GPU, `(device, pinned)`, that
    /// ends with [`Self::three_center`]'s resident scratch, for a molecule
    /// of `n_atom` atoms and `pairs` Coulomb pairs: what the caller's
    /// `mem_budget` declares on every GPU of the run, and hands
    /// [`Self::three_center`] a [`ResidentScratch`] of at the same `past`,
    /// which the first pass carves and every later one reuses. `past` is the `(device,
    /// pinned)` bytes at the start of the step's region of each kind that
    /// are another tenant's, `(0, 0)` for a step that calls nothing else:
    /// the pass's scratch starts at the 64-byte boundary past them, and
    /// the bytes given are the whole region's, `past` included. It holds
    /// the bra and aux records (the build's scratch, formed again), each
    /// pair's fitted vector and the accumulators, each with its host end:
    /// nothing that grows with the store's k columns, whose rows are
    /// tenants of the ERI buffer ([`Self::three_center_least`]).
    ///
    /// A lease's carves last the step's body, so a step that calls
    /// [`Self::fit`] and the pass lays the fit's scratch first and the
    /// pass's past it, a [`ResidentScratch`] for each, the pass's at the
    /// same `past`; either call made again reuses its own:
    ///
    /// ```
    /// use fb_integrals::df_eri::{EriDims, EriManager};
    ///
    /// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = EriDims::count(&basis, Some(&aux));
    /// let fit = EriManager::fit_scratch(&dims, (0, 0));
    /// let alone = EriManager::three_center_scratch(&dims, 1, 2, (0, 0));
    /// // What the step declares: the fit's bytes, then the pass's.
    /// let both = EriManager::three_center_scratch(&dims, 1, 2, fit);
    /// assert!(both.0 >= fit.0 + alone.0 && both.0 < fit.0 + alone.0 + 64);
    /// assert!(both.1 >= fit.1 + alone.1 && both.1 < fit.1 + alone.1 + 64);
    /// ```
    #[must_use]
    pub fn three_center_scratch(
        dims: &EriDims,
        n_atom: usize,
        pairs: usize,
        past: (usize, usize),
    ) -> (usize, usize) {
        let s = store_scratch(dims, n_atom, pairs, past);
        (s.base.device.bytes(), s.base.pinned.bytes())
    }

    /// The `(device, pinned)` bytes of [`Self::three_center`] over a store
    /// of `n_occ` by `k` orbitals and `pairs` Coulomb pairs on `n_gpus`
    /// GPUs, at aux batches of one aux shell and every shell pair of
    /// `dims` kept: what a plan that calls it hands [`Self::new`] as its
    /// `least`, so the ERI buffer and its staging hold a batch. A batch of
    /// `r` rows, the widest aux shell's, takes `r (n_col + n_ao² + n_ao
    /// n_occ + n_occ k)` doubles of the buffer beside the gather's `2
    /// n_col`, its cells and, on several GPUs, the copies of the pairs'
    /// densities and the two factors: the DF-RHF pass's bytes with the
    /// store's `n_occ k` a row where the fitted pairs' `n_occ²` were
    /// (`docs/mp2_gradient.md`, "What it holds").
    ///
    /// ```
    /// use fb_integrals::df_eri::{EriDims, EriManager};
    ///
    /// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
    /// let place = |stamp: fb_basis::BasisStamp| {
    ///     stamp.primitive_normalized().place(&molecule).unwrap()
    /// };
    /// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
    /// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
    /// let dims = EriDims::count(&basis, Some(&aux));
    /// // Oxygen's five occupied orbitals against its fourteen, two pairs.
    /// let (n, k) = (dims.n_ao, dims.n_ao);
    /// let least = |k| EriManager::three_center_least(&dims, &aux, (5, k), 2, 1);
    /// // The widest aux shell's rows of the store, 8 bytes a double, each
    /// // region at its 64-byte boundary: nothing else moves with k.
    /// let rows = (0..aux.nshells())
    ///     .map(|s| 2 * aux.shells()[s as usize].angular_momentum() as usize + 1)
    ///     .max()
    ///     .unwrap();
    /// let more = 8 * rows * 5 * (k - 5);
    /// assert!(least(k).0.abs_diff(least(5).0 + more) < 64);
    /// assert!(least(k).1.abs_diff(least(5).1 + more) < 64);
    /// let at = |limit| EriManager::three_center_fits(&dims, &aux, (5, n), 2, 1, limit);
    /// assert!(at(Some(least(k).0 as u64)).is_ok());
    /// assert!(at(Some(least(k).0 as u64 - 1)).is_err());
    /// assert!(at(None).is_ok());
    /// ```
    #[must_use]
    pub fn three_center_least(
        dims: &EriDims,
        aux: &BasisSet,
        (n_occ, k): (usize, usize),
        pairs: usize,
        n_gpus: usize,
    ) -> (usize, usize) {
        let kept: Vec<usize> = dims.classes.iter().map(|c| c.n_pair).collect();
        let copies = store_copy_lens(dims.n_ao, (n_occ, k), pairs, n_gpus);
        let l = batch_layout(dims, aux, &kept, (&[(n_occ, k)], &copies, 1), (1, 1));
        (l.r.bytes(), l.p.bytes())
    }

    /// Refuse a plan whose `[eri] mem_per_gpu` is under what
    /// [`Self::three_center`] takes at aux batches of one aux shell
    /// ([`Self::three_center_least`], its arguments): the plan's question,
    /// which a caller's `mem_budget` asks before any device work, and
    /// before it hands that least to [`Self::new`], whose limit must hold
    /// it. With the key unset nothing is refused: the buffer is raised to
    /// the least ("Sizing", on [`EriManager`]).
    ///
    /// # Errors
    /// `Unsupported`, naming `[eri] mem_per_gpu`, its value and the bytes
    /// the pass's least batch takes of the ERI buffer.
    pub fn three_center_fits(
        dims: &EriDims,
        aux: &BasisSet,
        (n_occ, k): (usize, usize),
        pairs: usize,
        n_gpus: usize,
        mem_per_gpu: Option<u64>,
    ) -> Status {
        let least = Self::three_center_least(dims, aux, (n_occ, k), pairs, n_gpus).0;
        match mem_per_gpu {
            Some(limit) if limit < least as u64 => Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: the gradient's second pass over a store of \
                 {n_occ} × {k} orbitals takes {least} bytes of the ERI buffer at aux batches \
                 of one aux shell; raise it"
            ))),
            _ => Ok(()),
        }
    }

    /// The gradient's three-center term at a caller's three-index density:
    /// [`Self::gradient`]'s pass two alone, with no pass one and no fit,
    /// over a store of `n_occ` by `k` orbitals and a list of Coulomb pairs
    /// (`docs/mp2_gradient.md`, "The store"),
    ///
    /// ```text
    /// Γ_P,mn = 2 s Σ_ip S_P,ip L_mi R_np + Σ_pairs d_P D_mn
    /// ```
    ///
    /// and `Σ Γ d(mn|P)/dR` left in `three_center`, `n_atom × 3` at
    /// `3 A + k`, hartree/bohr: over the whole Γ, or with `exchange` the
    /// pairs' part there and the store's in `exchange`, a second `ssgeri3`
    /// launch per class over the same cells. `store` ([`Store`]) is S, L, R
    /// and s: S the host's `n_aux × n_occ × k`, element `(Q, i, p)` at
    /// `Q + n_aux (i + n_occ p)`, fitted by its caller
    /// ([`Self::fit`]); L the left factor, `n_ao × n_occ`, and R the right
    /// one, `n_ao × k`, both on gpu0, their columns counted from their
    /// lengths; and the scale s, −1 for the closed-shell exchange. Each of
    /// `coulomb` is a fitted vector d, `n_aux` on the host, against a
    /// density D, `n_ao²` on gpu0 ([`CoulombPair`]). The list may be
    /// empty: Γ is then the store's term alone, `Γᴷ`, with no `d ⊗ vec D`
    /// gemm, and with `exchange` the pairs' part is zero. The metric's
    /// weight is the caller's: the pass leaves none.
    ///
    /// **Several densities.** `store`'s S may be several stores' one after
    /// the other, each `n_aux × n_occ × k` against the same factors and
    /// scale, and `three_center` then holds as many terms, `n_atom × 3`
    /// each in their order, each over its own Γ: its store's Γᴷ and every
    /// pair's Γᴶ. Up to `FB_THREE_CENTER_GRADIENT_MAX_DENSITIES` of them
    /// share a batch's launches, `ssgeri3`'s several-density form forming
    /// the derivative integrals once for all of them, each density's Γ a
    /// slab of the ERI buffer's batch, so a batch is that many times
    /// narrower; fewer share one where a batch of one aux shell of more
    /// does not fit, one at the least, and more than the cap take a pass
    /// each cap's worth. `exchange` takes one density alone. The MP2
    /// Hessian's amplitudes contract each coordinate's fitted Γ^(x) so
    /// (`docs/mp2_hessian.md`, "What a run measured").
    ///
    /// The DF-RHF gradient is the case `k = n_occ`, `R = L = C_occ`, the
    /// store the fitted occupied pairs and one pair `(d, D)`, which
    /// [`Self::gradient`] runs through the same batches, gemms and
    /// launches; the MP2 gradient's is `k = n_mo`, `R = C`, and the pairs
    /// `(d, D_rel)` and `(d_rel − d, D)`.
    ///
    /// `scratch` holds the pass's tenants of the step's lease, carved by
    /// the first pass made with it: the step's regions on every GPU hold
    /// [`Self::three_center_scratch`]'s bytes at `coulomb`'s count (zero
    /// included) and at the scratch's `past`, so a step that fits its
    /// store too ([`Self::fit`]) makes the pass's scratch past
    /// [`Self::fit_scratch`]'s bytes. A later pass with the same scratch
    /// reuses them, at the same count of Coulomb pairs.
    /// The locks, `dims` and `bases` are as for [`Self::gradient`]. It
    /// reads the store, the factors and the densities, and keeps nothing
    /// of the caller's.
    ///
    /// # The pass
    ///
    /// The records are formed again on every GPU's stream, gpu0's cut the
    /// batches, and on several GPUs each density and the two factors
    /// cross from gpu0 through the host. Then every GPU runs over its run
    /// of the aux batches, the `g`-th of `n` equal runs, whole aux shells
    /// at the width [`Self::gradient`]'s pass two takes
    /// ([`Self::gradient_width`], `docs/gradient.md`, "The batch's
    /// width"): a batch's rows of S go up, `Y = S Rᵀ`, `r n_occ × n_ao`,
    /// and `Γᴷ = 2 s Y L`, then each pair's `d ⊗ vec D`, by gemms,
    /// spherical as built; then `ssgeri3`, one launch per class and aux
    /// momentum. A batch of `r` rows takes `r (n_ao² + n_ao n_occ + n_occ
    /// k)` doubles of the ERI buffer. Every GPU's accumulators come down
    /// and are summed on the host in GPU order. The term does not depend
    /// on the batches or the GPU count but for the order of the kernels'
    /// atomic adds and of the sums over the GPUs.
    ///
    /// **Its stages** are [`Self::gradient`]'s pass two's: the scope
    /// `pass two` of the caller's step, and under it on every GPU's
    /// thread, a batch each, `rows`, `gamma` and `launches`, with `cells`
    /// under the last.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported` when no
    /// batch of one aux shell fits the ERI buffer: raise `[eri]
    /// mem_per_gpu`; [`Self::three_center_fits`] asks the same of a plan.
    /// `Unsupported`, before anything is launched, for an orbital shell past
    /// g or an aux shell past l = 8 ([`Self::derivatives_reach`]).
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`, or a
    /// pass at another count of Coulomb pairs.
    #[expect(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        coulomb.iter().all(|(d, density)| {
            d.len() == dims.n_aux && density.len() == dims.n_ao * dims.n_ao
        }),
        "each pair is n_aux against n_ao × n_ao"
    )]
    #[debug_requires(
        [store.left.len(), store.right.len()].iter().all(|len| {
            len % dims.n_ao == 0 && dims.n_ao <= *len && *len <= dims.n_ao * dims.n_ao
        }),
        "each factor is whole columns of n_ao rows, one to n_ao of them"
    )]
    #[debug_requires(
        lt!(0, three_center.len()) && eq!(three_center.len() % (3 * bases.0.natoms() as usize), 0),
        "the term is n_atom × 3 a density, of one or more densities"
    )]
    #[debug_requires(
        eq!(
            store.slab.len() * dims.n_ao * dims.n_ao * 3 * bases.0.natoms() as usize,
            dims.n_aux * store.left.len() * store.right.len() * three_center.len()
        ),
        "the store is n_aux × n_occ × k a density"
    )]
    #[debug_requires(
        exchange.as_ref().is_none_or(|g| {
            g.len() == 3 * bases.0.natoms() as usize && three_center.len() == g.len()
        }),
        "exchange's term apart is one density's n_atom × 3"
    )]
    #[debug_requires(lt!(0, bases.0.natoms()), "a molecule of at least one atom")]
    #[debug_requires(
        le!(Self::reached(dims, || {
            let store = (store.left.len() / dims.n_ao, store.right.len() / dims.n_ao);
            Self::three_center_least(dims, bases.1, store, coulomb.len(), 1)
        }).0, self.least.0) && le!(Self::reached(dims, || {
            let store = (store.left.len() / dims.n_ao, store.right.len() / dims.n_ao);
            Self::three_center_least(dims, bases.1, store, coulomb.len(), 1)
        }).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn three_center(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        coulomb: &[CoulombPair<'_>],
        store: Store<'_>,
        three_center: &mut [f64],
        exchange: Option<&mut [f64]>,
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let n_atom = bases.0.natoms() as usize;
        let Store {
            slab,
            left,
            right,
            scale,
        } = store;
        let shape = (left.len() / d.n_ao, right.len() / d.n_ao);
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();

        // The records and tenants on every GPU, carved by the first pass;
        // then the accumulators zeroed and each pair's fitted vector in
        // its host end.
        let threshold = self.threshold;
        let (lease, past, carved) =
            scratch.parts("three_center", |c| matches!(c, Carved::Store(_)));
        if matches!(carved, Carved::Nothing) {
            let pairs = coulomb.len();
            *carved = Carved::Store(fan_out(
                gpus.iter_mut().collect(),
                |gpu: &mut &mut GpuResources| {
                    StoreOnGpu::carve(d, bases, threshold, gpu, (lease, past), pairs)
                },
            )?);
        }
        let Carved::Store(ons) = carved else {
            unreachable!("the scratch holds a pass's tenants")
        };
        let len = 3 * n_atom;
        let n_dens = three_center.len() / len;
        let per = shape.0 * shape.1 * d.n_aux;
        let mut exchange = exchange;
        let mut done = 0;
        let stage = scope!("pass two");
        while done < n_dens {
            let work: Vec<_> = gpus.iter_mut().zip(ons.iter_mut()).collect();
            fan_out(work, |(gpu, on)| on.prepare(gpu, coulomb, d.n_aux))?;
            let st0 = &state[GPU0];
            // The most of the densities left, up to a launch's, whose batch
            // of one aux shell fits; one density when none past it does.
            let room = (st0.buf.len(), st0.pinned.len());
            let most = (n_dens - done).min(MAX_DENSITIES);
            let Some(p) = (1..=most).rev().find_map(|dens| {
                let shapes = [shape; MAX_DENSITIES];
                let copies = store_copy_lens(d.n_ao, shape, coulomb.len(), n_gpus);
                self.cut(
                    d,
                    bases,
                    &ons[GPU0].bra,
                    (&shapes[..dens], copies, n_gpus, dens),
                    room,
                    (exchange.is_some(), true),
                )
            }) else {
                return Err(Error::unsupported(
                    "[eri] mem_per_gpu: no gradient batch of one aux shell fits the ERI buffer; \
                     raise it",
                ));
            };
            let dens = p.dens;
            self.gradient_width.store(p.width, Ordering::Relaxed);

            // Each density and the two factors to the other GPUs through
            // the host, behind the caller's work and the records.
            let srcs: Vec<Part<'_, f64>> = (coulomb.iter().map(|pair| pair.1))
                .chain([left, right])
                .collect();
            copy_parts(&mut state, gpus[GPU0], &p.gl, &srcs)?;

            // The pass, every GPU over its run of the aux batches, over
            // this chunk's slabs of the store.
            let slabs = &slab[per * done..][..per * dens];
            let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
                .zip(ons.iter_mut())
                .collect();
            fan_out(work, |((gpu, st), on)| {
                let g = gpu.gpu();
                let run = share(p.batches.len(), g, n_gpus);
                let copies = copies_of(g, st, &p.gl);
                let mine: Vec<Part<'_, f64>> = if copies.is_empty() {
                    srcs.clone()
                } else {
                    (copies.iter().zip(&srcs))
                        .map(|(copy, src)| part(copy, 0, src.len()))
                        .collect()
                };
                store_pass(&p, run, gpu, st, on, &mine, (shape, scale), slabs)
            })?;

            // The sums over the GPUs in GPU order, on the host, onto gpu0's
            // host end, which the next pass zeroes on the device first.
            let (on0, rest) = ons.split_first_mut().expect("at least one GPU");
            let h_g = on0
                .h_g
                .as_mut()
                .expect("the accumulators' host end is home");
            for on in rest {
                let g = on.h_g.as_ref().expect("the accumulators' host end is home");
                h_g.iter_mut().zip(g.iter()).for_each(|(s, x)| *s += x);
            }
            three_center[len * done..][..len * dens].copy_from_slice(&h_g[..len * dens]);
            if let Some(g_k) = exchange.as_deref_mut() {
                g_k.copy_from_slice(&h_g[len..2 * len]);
            }
            done += dens;
        }
        stage.end(gpus.iter().map(|g| g.stream()))?;
        Ok(())
    }

    /// [`Self::three_center`] over a run of densities, each its own store
    /// and Coulomb pairs: density z's term `Σ Γ^z d(mn|P)/dR`, Γ^z over
    /// `run[z]`'s store and pairs as [`Self::three_center`] forms one
    /// density's, goes to slice z of `three_center`, `n_atom × 3` each.
    /// The stores may differ in their factors, shape and scale; every
    /// density takes as many pairs as the first. Up to
    /// `FB_THREE_CENTER_GRADIENT_MAX_DENSITIES` densities share a batch's
    /// launches of `ssgeri3`'s several-density form, the derivative
    /// integrals formed once for all of them, each density's Γ a slab of
    /// the ERI buffer's batch; fewer where a batch of one aux shell of
    /// more does not fit, one at the least, so [`Self::three_center_least`]
    /// at the widest store and a density's pairs is its least. A density's
    /// slice is the one [`Self::three_center`] gives at its store and pairs
    /// alone, but for the order of the kernels' adds: the derivative pass
    /// of several adjoints at once (`docs/gradient.md`, "One pass for
    /// several adjoints"), each adjoint's store fitted beside the others'
    /// against their one partner ([`Self::fit`]).
    ///
    /// **A store's two parts.** Each slab is `(device, host)`: its leading
    /// rows of the outer orbital p on gpu0, whole `n_aux × n_l` rows, and
    /// the rest on the host, laid out as the whole's after them; `(None,
    /// host)` is the slab on the host. A batch's rows of the device part's
    /// columns come into its slot by one 2-D copy from the device part, the
    /// host columns gathered and up as for a host slab; the gemms and the
    /// launches are the same calls on the same batches, and a copy changes
    /// no double, so a density's slice is the same at any device part but
    /// for the order of the kernels' adds. On
    /// several GPUs with a device part, gpu0 runs its share first, reading
    /// the device part in place, then each other GPU in turn, every
    /// batch's rows of the device part copied on gpu0 by the same 2-D copy,
    /// down through gpu0's pinned end and up among the host columns: the
    /// GPUs then run one at a time.
    ///
    /// `scratch` is [`Self::three_center`]'s at the run's count of pairs,
    /// every density's, [`Self::three_center_scratch`] at that count and
    /// the scratch's `past`. The locks, `dims` and `bases` are as for
    /// [`Self::gradient`]; it writes the slices and keeps nothing of the
    /// caller's. Its stages are [`Self::three_center`]'s.
    ///
    /// # Errors
    /// [`Self::three_center`]'s.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`, or a
    /// pass at another count of Coulomb pairs.
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(lt!(0, run.len()), "the run is at least one density")]
    #[debug_requires(
        run.iter().all(|(store, pairs)| {
            [store.left.len(), store.right.len()].iter().all(|len| {
                len % dims.n_ao == 0 && dims.n_ao <= *len && *len <= dims.n_ao * dims.n_ao
            }) && (store.slab.0.as_ref().map_or(0, DeviceSlice::len) + store.slab.1.len())
                * dims.n_ao
                * dims.n_ao
                == dims.n_aux * store.left.len() * store.right.len()
                && (store.slab.0.as_ref().map_or(0, DeviceSlice::len) * dims.n_ao)
                    .is_multiple_of(dims.n_aux * store.left.len())
                && pairs.len() == run[0].1.len()
                && pairs.iter().all(|(d, density)| {
                    d.len() == dims.n_aux && density.len() == dims.n_ao * dims.n_ao
                })
        }),
        "each store is n_aux × n_l × k with whole factors, its device part whole rows p, and \
         each density takes as many pairs as the first, each n_aux against n_ao × n_ao"
    )]
    #[debug_requires(
        eq!(three_center.len(), run.len() * Kernel::Gradient.len(bases.0.natoms() as usize)),
        "the term is n_atom × 3 a density"
    )]
    #[debug_requires(lt!(0, bases.0.natoms()), "a molecule of at least one atom")]
    #[expect(
        clippy::type_complexity,
        reason = "each density's store of two parts and its pairs"
    )]
    #[track_caller]
    #[expect(
        clippy::too_many_lines,
        reason = "each launch's run of densities is carved, passed and summed over one set of tenants"
    )]
    pub fn three_center_run(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        run: &[(
            Store<'_, (Option<Part<'_, f64>>, &[f64])>,
            &[CoulombPair<'_>],
        )],
        three_center: &mut [f64],
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let len = Kernel::Gradient.len(bases.0.natoms() as usize);
        let (pairs, n2) = (run[0].1.len(), d.n_ao * d.n_ao);
        let shapes: Vec<(usize, usize)> = (run.iter())
            .map(|(s, _)| (s.left.len() / d.n_ao, s.right.len() / d.n_ao))
            .collect();
        let every: Vec<CoulombPair<'_>> = (run.iter())
            .flat_map(|(_, pairs)| pairs.iter().copied())
            .collect();
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        let threshold = self.threshold;
        let (lease, past, carved) =
            scratch.parts("three_center", |c| matches!(c, Carved::Store(_)));
        if matches!(carved, Carved::Nothing) {
            let count = every.len();
            *carved = Carved::Store(fan_out(
                gpus.iter_mut().collect(),
                |gpu: &mut &mut GpuResources| {
                    StoreOnGpu::carve(d, bases, threshold, gpu, (lease, past), count)
                },
            )?);
        }
        let Carved::Store(ons) = carved else {
            unreachable!("the scratch holds a pass's tenants")
        };
        let mut done = 0;
        let stage = scope!("pass two");
        while done < run.len() {
            let work: Vec<_> = gpus.iter_mut().zip(ons.iter_mut()).collect();
            fan_out(work, |(gpu, on)| on.prepare(gpu, &every, d.n_aux))?;
            // The most of the densities left, up to a launch's, whose batch
            // of one aux shell fits; one density when none past it does.
            let st0 = &state[GPU0];
            let room = (st0.buf.len(), st0.pinned.len());
            let most = (run.len() - done).min(MAX_DENSITIES);
            let Some(mut p) = (1..=most).rev().find_map(|dens| {
                let copies = if n_gpus > 1 {
                    (run[done..done + dens].iter())
                        .flat_map(|(s, _)| {
                            std::iter::repeat_n(n2, pairs).chain([s.left.len(), s.right.len()])
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                self.cut(
                    d,
                    bases,
                    &ons[GPU0].bra,
                    (&shapes[done..done + dens], copies, n_gpus, dens),
                    room,
                    (false, true),
                )
            }) else {
                return Err(Error::unsupported(
                    "[eri] mem_per_gpu: no gradient batch of one aux shell fits the ERI buffer; \
                     raise it",
                ));
            };
            p.pairs_a_density = pairs;
            let dens = p.dens;
            self.gradient_width.store(p.width, Ordering::Relaxed);
            let chunk = &run[done..done + dens];
            // Each density's pairs' densities and its two factors to the
            // other GPUs through the host.
            let srcs: Vec<Part<'_, f64>> = (chunk.iter())
                .flat_map(|(s, pairs)| (pairs.iter().map(|pair| pair.1)).chain([s.left, s.right]))
                .collect();
            copy_parts(&mut state, gpus[GPU0], &p.gl, &srcs)?;
            let slabs: Vec<_> = chunk.iter().map(|(s, _)| (s.slab, s.scale)).collect();
            let pass = |gpu: &GpuResources,
                        st: &mut GpuState,
                        on: &mut StoreOnGpu<'_>,
                        from0: Option<(&GpuResources, &mut GpuState)>|
             -> Status {
                let g = gpu.gpu();
                let share_of = share(p.batches.len(), g, n_gpus);
                let copies = copies_of(g, st, &p.gl);
                let mine: Vec<Part<'_, f64>> = if copies.is_empty() {
                    srcs.clone()
                } else {
                    (copies.iter().zip(&srcs))
                        .map(|(copy, src)| part(copy, 0, src.len()))
                        .collect()
                };
                run_pass(
                    &p,
                    (share_of, from0),
                    gpu,
                    st,
                    on,
                    &mine,
                    &slabs,
                    (pairs, pairs * done),
                )
            };
            if n_gpus > 1 && slabs.iter().any(|((device, _), _)| device.is_some()) {
                // A device part on several GPUs: gpu0's share first, then
                // each other GPU's, its device rows through gpu0.
                let (gpu0, others) = gpus.split_first_mut().expect("at least one GPU");
                let (st0, sts) = state.split_first_mut().expect("at least one GPU");
                let (on0, rest) = ons.split_first_mut().expect("at least one GPU");
                pass(gpu0, st0, on0, None)?;
                for ((gpu, st), on) in others.iter_mut().zip(sts).zip(rest) {
                    pass(gpu, st, on, Some((&**gpu0, &mut *st0)))?;
                }
            } else {
                let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
                    .zip(ons.iter_mut())
                    .collect();
                fan_out(work, |((gpu, st), on)| pass(gpu, st, on, None))?;
            }
            // The sums over the GPUs in GPU order, on the host, onto gpu0's
            // host end, which the next chunk zeroes on the device first.
            let (on0, rest) = ons.split_first_mut().expect("at least one GPU");
            let h_g = on0
                .h_g
                .as_mut()
                .expect("the accumulators' host end is home");
            for on in rest {
                let g = on.h_g.as_ref().expect("the accumulators' host end is home");
                h_g.iter_mut().zip(g.iter()).for_each(|(s, x)| *s += x);
            }
            three_center[len * done..][..len * dens].copy_from_slice(&h_g[..len * dens]);
            done += dens;
        }
        stage.end(gpus.iter().map(|g| g.stream()))?;
        Ok(())
    }

    /// The bytes of a step's scratch on each GPU, `(device, pinned)`, that
    /// ends with [`Self::fit`]'s resident scratch: what the caller's
    /// `mem_budget` declares on every GPU of the run, and hands
    /// [`Self::fit`] a [`ResidentScratch`] of, at the same `past`, the
    /// `(device, pinned)` bytes at the start of the region that are
    /// another tenant's, `(0, 0)` with none. It holds the weight's sum,
    /// `n_aux²`, and its host end; the column chunks are tenants of the ERI
    /// buffer. The first fit carves them and every later one reuses them,
    /// so a step fits as often as it likes; what it calls beside the fit
    /// carves past these bytes ([`Self::three_center_scratch`]).
    #[must_use]
    pub fn fit_scratch(dims: &EriDims, past: (usize, usize)) -> (usize, usize) {
        let s = fit_scratch(dims.n_aux, past);
        (s.device.bytes(), s.pinned.bytes())
    }

    /// The fit over a caller's store, with its metric weight
    /// (`docs/mp2_gradient.md`, "The store"): `store` is A, `n_aux × m`
    /// column-major, and `partner` is B, of the same shape. It leaves
    /// `L⁻ᵀ A` in `store`, B as it was, and in `w`, `n_aux × n_aux`
    /// column-major on the host, the weight the host's `Σ W d(P|Q)/dR`
    /// contracts,
    ///
    /// ```text
    /// W[A, B] = ½ L⁻ᵀ (A Bᵀ + B Aᵀ) L⁻¹
    /// ```
    ///
    /// with no other factor: a caller's scale is in A. `scratch` holds
    /// the call's tenants of the step's lease ([`Self::fit_scratch`]),
    /// carved by the first fit made with it. The DF-RHF
    /// gradient's `Wᴷ = c cᵀ` is `W[A, A]` over the occupied pairs, which
    /// [`Self::gradient`] fits itself; the MP2 gradient's is `W[S⁰, T]`.
    ///
    /// The `m` columns are shared out over the GPUs as B's rows are, and
    /// each GPU fits its own against its own L, a chunk of columns at a
    /// time in the ERI buffer: the chunk of A and of B up, one trsm each,
    /// `X += (L⁻ᵀ a)(L⁻ᵀ b)ᵀ` by one gemm, and the fitted chunk of A down.
    /// A chunk is the widest the ERI buffer and its staging hold twice,
    /// and at most `width` columns (`usize::MAX` for the widest). Every
    /// GPU's X comes down and is summed on the host in GPU order, and `w`
    /// is `½ (X + Xᵀ)`, symmetric to the last bit. The fitted store does
    /// not depend on the chunks or the GPU count; the weight does only by
    /// the order of its sum over the columns.
    ///
    /// **Two parts.** `store` and `partner` each come as `(device, host)`:
    /// the same leading columns of every store and of the partner on gpu0,
    /// the rest on the host, `(None, host)` all on the host. The store's
    /// device part holds each store's leading columns, store after store,
    /// as its host part holds the rest. gpu0 alone fits the device
    /// columns, in place and before its share of the host columns, in
    /// chunks of at most 16384 columns and of the host chunk's
    /// width: the partner's chunk copied into its room and solved there,
    /// each store's solved where it lies, and its product added to the
    /// same X_z the host columns add to. Only the order of X's sum moves.
    ///
    /// **Several stores, one partner.** `store` may be several stores'
    /// A one after the other, each of B's shape, and `w` then holds as
    /// many weights, `W[A_z, B]` at z: B's chunk goes up and is solved
    /// once for every store, the stores' chunks after it one at a time,
    /// each X_z but the first a tenant of the ERI buffer and its staging.
    /// Where those do not hold a chunk of one column beside them, each
    /// store is fitted in a call of its own, B again with each. A store's
    /// fit and weight are the ones its own call gives, but for the order
    /// of the weight's sum. Adjoints at the same orbitals share B, the
    /// transform their stores are formed against (`docs/gradient.md`,
    /// "One pass for several adjoints").
    ///
    /// **Its stages** are scopes of the caller's step: `fit`, ended over
    /// every GPU's stream, and under it at `trace`, on every GPU's thread,
    /// a column chunk each `upload`, `trsm`, `product` and `download`, as
    /// [`Self::gradient`]'s fit, then `weight`, X's download.
    ///
    /// # Errors
    /// A copy's or the library's failure. `Unsupported` when the ERI
    /// buffer does not hold one column of the store and of its partner,
    /// `2 n_aux` doubles: raise `[eri] mem_per_gpu`.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`.
    #[expect(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(lt!(0, width), "a chunk of at least one column")]
    #[debug_requires(
        lt!(0, w.len()) && eq!(w.len() % (dims.n_aux * dims.n_aux), 0),
        "W is n_aux × n_aux a store, of one or more stores"
    )]
    #[debug_requires(
        lt!(0, partner_dev.as_ref().map_or(0, DeviceSlice::len) + partner.len())
            && eq!(partner_dev.as_ref().map_or(0, DeviceSlice::len) % dims.n_aux, 0)
            && eq!(partner.len() % dims.n_aux, 0),
        "the partner is whole columns of n_aux rows, at least one"
    )]
    #[debug_requires(
        eq!(
            store_dev.as_ref().map_or(0, DeviceSlice::len) * dims.n_aux * dims.n_aux,
            partner_dev.as_ref().map_or(0, DeviceSlice::len) * w.len()
        ) && eq!(
            store.len() * dims.n_aux * dims.n_aux,
            partner.len() * w.len()
        ),
        "each part of the store is a store a weight, of its part of the partner's shape"
    )]
    #[track_caller]
    #[expect(
        clippy::too_many_lines,
        reason = "every store's columns and sums go through one set of tenants, in GPU order"
    )]
    pub fn fit(
        &self,
        dims: &EriDims,
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        width: usize,
        (store_dev, store): (Option<PartMut<'_, f64>>, &mut [f64]),
        (partner_dev, partner): (Option<Part<'_, f64>>, &[f64]),
        w: &mut [f64],
    ) -> Status {
        let q = dims.n_aux;
        let (m, n_stores) = (partner.len() / q, w.len() / (q * q));
        let mut store_dev = store_dev.filter(|part| part.len() > 0);
        let partner_dev = partner_dev.filter(|part| part.len() > 0);
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        // Stores whose weights the buffers do not hold beside a chunk:
        // a call each.
        if n_stores > 1
            && !(state.iter()).all(|st| fit_holds(q, n_stores, st.buf.len().min(st.pinned.len())))
        {
            drop(state);
            let (len, len_dev) = (
                partner.len(),
                partner_dev.as_ref().map_or(0, DeviceSlice::len),
            );
            let mut rest = store;
            for (z, w) in w.chunks_mut(q * q).enumerate() {
                let (a, after) = std::mem::take(&mut rest).split_at_mut(len);
                rest = after;
                let a_dev = store_dev
                    .as_mut()
                    .map(|s| part_mut(s, z * len_dev, len_dev));
                self.fit(
                    dims,
                    held,
                    scratch,
                    width,
                    (a_dev, a),
                    (partner_dev, partner),
                    w,
                )?;
            }
            return Ok(());
        }
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        let stage = scope!("fit");
        // Each GPU's host columns of every store, and of the partner.
        let mut cols: Vec<(Vec<&mut [f64]>, &[f64])> =
            (0..n_gpus).map(|_| (Vec::new(), &partner[..0])).collect();
        let mut rest = store;
        for _ in 0..n_stores {
            for (g, (mine, _)) in cols.iter_mut().enumerate() {
                let len = q * share(m, g, n_gpus).len();
                let (here, after) = std::mem::take(&mut rest).split_at_mut(len);
                mine.push(here);
                rest = after;
            }
        }
        for (g, (_, of)) in cols.iter_mut().enumerate() {
            *of = &partner[q * share(m, g, n_gpus).start..][..q * share(m, g, n_gpus).len()];
        }
        // The device columns, gpu0's alone.
        let device = match (store_dev, partner_dev) {
            (Some(a), Some(b)) => Some((a, b)),
            _ => None,
        };
        // Every GPU's tenants, carved by the first fit.
        let (lease, past, carved) = scratch.parts("fit", |c| matches!(c, Carved::Fit(_)));
        if matches!(carved, Carved::Nothing) {
            *carved = Carved::Fit(
                (0..n_gpus)
                    .map(|g| FitOnGpu::carve(q, g, (lease, past)))
                    .collect(),
            );
        }
        let Carved::Fit(ons) = carved else {
            unreachable!("the scratch holds a fit's tenants")
        };
        let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
            .zip(self.l.iter())
            .zip(ons.iter_mut())
            .zip(cols)
            .zip(std::iter::once(device).chain(std::iter::repeat_with(|| None)))
            .collect();
        let others = fan_out(work, |(((((gpu, st), l), on), cols), device)| {
            fit_store((q, width), gpu, st, l, on, cols, device)
        })?;
        stage.end(gpus.iter().map(|g| g.stream()))?;
        // Each store's X summed over the GPUs in GPU order, then W = ½ (X
        // + Xᵀ): the first's in the scratch's host ends, the others' in
        // the staging's.
        for (z, w) in w.chunks_mut(q * q).enumerate() {
            let mut tenants: Vec<PinnedTenant<f64>> = match z {
                0 => Vec::new(),
                _ => (state.iter_mut().zip(&others))
                    .map(|(st, others)| st.pinned.tenant(&others[z - 1]))
                    .collect(),
            };
            let (x, rest): (&mut [f64], Vec<&[f64]>) = match tenants.split_first_mut() {
                None => {
                    let (on0, ons) = ons.split_first_mut().expect("at least one GPU");
                    let x = on0
                        .h_weight
                        .as_mut()
                        .expect("the weight's host end is home");
                    let rest = (ons.iter())
                        .map(|on| &on.h_weight.as_ref().expect("the weight's host end is home")[..])
                        .collect();
                    (&mut x[..], rest)
                }
                Some((x0, xs)) => (&mut x0[..], xs.iter().map(|x| &x[..]).collect()),
            };
            for other in rest {
                x.iter_mut().zip(other).for_each(|(s, v)| *s += v);
            }
            for (col, out) in w.chunks_mut(q).enumerate() {
                for (row, v) in out.iter_mut().enumerate() {
                    *v = 0.5 * (x[row + q * col] + x[col + q * row]);
                }
            }
        }
        Ok(())
    }

    /// [`Self::gradient`]'s twin over a caller's unfitted store
    /// (`docs/mp2_gradient.md`, "The store"): the fit ([`Self::fit`]), the
    /// metric's weight, then pass two ([`Self::three_center`]), the
    /// sequence a caller would otherwise write by hand. `store`'s slab is
    /// the unfitted store S⁰, `n_aux × m` column-major on the host, left
    /// fitted, `S = L⁻ᵀ S⁰`, and its factors and scale are as
    /// [`Self::three_center`] takes them ([`Store`]); `partner` is S⁰'s
    /// partner B in the fit, of the same shape, left as it was. Each of
    /// `coulomb` is a pair `(d_i, D_i)` ([`CoulombPair`]) beside `e_i`,
    /// `n_aux` on the host, the fitted vector of `D_i` itself, which the
    /// caller holds: the call forms no Coulomb vector. Its terms land in
    /// `into` as [`Self::gradient`] leaves them,
    ///
    /// ```text
    /// Wᴷ = W[S⁰, B]       Wᴶ = −½ Σ_i sym(d_i ⊗ e_i),   sym(a ⊗ b) = ½ (a bᵀ + b aᵀ)
    /// Σ (Γᴷ + Γᴶ) d(mn|P)/dR   at   Γ_P,mn = 2 s Σ_ip S_P,ip L_mi R_np + Σ_i d_P D_mn
    /// ```
    ///
    /// `Wᴶ + Wᴷ` in `w`, or with `exchange` `Wᴶ` there and `Wᴷ` apart,
    /// beside the pairs' three-center term and the store's. The DF-RHF
    /// gradient's one pair `(d, D)` beside `d` gives its `Wᴶ = −½ d dᵀ`;
    /// the MP2 gradient's `(d, D_rel)` beside `d_rel` and `(d_rel − d, D)`
    /// beside `d` give `½ d dᵀ − ½ (d_rel dᵀ + d d_relᵀ)`.
    ///
    /// **Densities and the store's tail.** `three_center`, `n_atom × 3` a
    /// density, counts the densities, each a slab `n_aux × n_occ × k` of
    /// the store in order as [`Self::three_center`] takes several, and `w`
    /// holds as many weights, `n_aux²` each in their order. Each density's
    /// columns are fitted in a call of their own against the partner's same
    /// columns, its `Wᴷ` its own, and the Coulomb pairs' `Wᴶ` is added to
    /// every one, as every density's Γ carries every pair's Γᴶ. The store
    /// may run past the densities' slabs: the tail is fitted in the last
    /// density's call and read by no pass, so a tail against zeros in the
    /// partner adds nothing to its weight (the MP2 Hessian's T and Γ,
    /// fitted beside S⁰). The list of pairs may be empty: `Wᴶ` is then
    /// zero. `exchange` takes one density alone.
    ///
    /// `scratch` holds the call's tenants at the start of the step's
    /// regions on every GPU, the fit's then the pass's: the step declares
    /// [`Self::three_center_scratch`]'s bytes at `coulomb`'s count past
    /// [`Self::fit_scratch`]'s at `(0, 0)`, and calls this once a run, as
    /// it calls [`Self::gradient`]. The ERI buffer holds the fit's chunk of
    /// one column of the store and of its partner, `2 n_aux` doubles, and
    /// pass two's least ([`Self::three_center_fits`]). The locks, `dims`
    /// and `bases` are as for [`Self::gradient`].
    ///
    /// **Its stages** are [`Self::fit`]'s, a `fit` scope a density, then
    /// [`Self::three_center`]'s `pass two`.
    ///
    /// # Errors
    /// [`Self::fit`]'s and [`Self::three_center`]'s. `Unsupported`, before
    /// anything is launched, for an orbital shell past g or an aux shell
    /// past l = 8 ([`Self::derivatives_reach`]).
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock.
    #[expect(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        coulomb.iter().all(|((d, density), e)| {
            d.len() == dims.n_aux
                && density.len() == dims.n_ao * dims.n_ao
                && e.len() == dims.n_aux
        }),
        "each pair is n_aux against n_ao × n_ao, beside its density's n_aux"
    )]
    #[debug_requires(
        [store.left.len(), store.right.len()].iter().all(|len| {
            len % dims.n_ao == 0 && dims.n_ao <= *len && *len <= dims.n_ao * dims.n_ao
        }),
        "each factor is whole columns of n_ao rows, one to n_ao of them"
    )]
    #[debug_requires(
        eq!(store.slab.len() % dims.n_aux, 0) && eq!(partner.len(), store.slab.len()),
        "the store is whole columns of n_aux rows, and the partner has its shape"
    )]
    #[debug_requires(
        lt!(0, into.three_center.len())
            && eq!(into.three_center.len() % (3 * bases.0.natoms() as usize), 0),
        "the term is n_atom × 3 a density, of one or more densities"
    )]
    #[debug_requires(
        eq!(
            into.w.len() * 3 * bases.0.natoms() as usize,
            dims.n_aux * dims.n_aux * into.three_center.len()
        ),
        "W is n_aux × n_aux a density"
    )]
    #[debug_requires(
        le!(
            dims.n_aux * store.left.len() * store.right.len() * into.three_center.len(),
            store.slab.len() * dims.n_ao * dims.n_ao * 3 * bases.0.natoms() as usize
        ),
        "the store holds n_aux × n_occ × k a density"
    )]
    #[debug_requires(
        into.exchange.as_ref().is_none_or(|(g, w)| {
            g.len() == 3 * bases.0.natoms() as usize
                && into.three_center.len() == g.len()
                && w.len() == dims.n_aux * dims.n_aux
        }),
        "exchange's terms apart are one density's n_atom × 3 and n_aux × n_aux"
    )]
    #[debug_requires(lt!(0, bases.0.natoms()), "a molecule of at least one atom")]
    #[track_caller]
    pub fn gradient_stores(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &Lease<'_>,
        coulomb: &[(CoulombPair<'_>, &[f64])],
        store: Store<'_, &mut [f64]>,
        partner: &[f64],
        into: GradientInto<'_>,
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let q = d.n_aux;
        let Store {
            slab,
            left,
            right,
            scale,
        } = store;
        let per = q * (left.len() / d.n_ao) * (right.len() / d.n_ao);
        let GradientInto {
            three_center,
            w,
            exchange,
        } = into;
        let n_dens = w.len() / (q * q);
        let (g_k, mut w_k) = exchange.map_or((None, None), |(g, w)| (Some(g), Some(w)));

        // The fit, a call a density over its own columns and the last's
        // with the store's tail: S = L⁻ᵀ S⁰ in place, and each Wᴷ.
        let mut fit = ResidentScratch::new(scratch, (0, 0));
        let mut rest: (&mut [f64], &[f64]) = (&mut *slab, partner);
        for (k, w) in w.chunks_mut(q * q).enumerate() {
            let len = if k + 1 == n_dens { rest.0.len() } else { per };
            let (here, after) = std::mem::take(&mut rest.0).split_at_mut(len);
            let (its, after_of) = rest.1.split_at(len);
            let w = match w_k.as_deref_mut() {
                Some(w_k) => w_k,
                None => w,
            };
            self.fit(d, held, &mut fit, usize::MAX, (None, here), (None, its), w)?;
            rest = (after, after_of);
        }

        // Wᴶ = −½ Σ_i sym(d_i ⊗ e_i), onto each density's Wᴷ, or alone
        // with Wᴷ apart.
        let apart = w_k.is_some();
        for w in w.chunks_mut(q * q) {
            for (col, out) in w.chunks_mut(q).enumerate() {
                for (row, v) in out.iter_mut().enumerate() {
                    let w_j: f64 = (coulomb.iter())
                        .map(|((d, _), e)| -0.25 * (d[row] * e[col] + e[row] * d[col]))
                        .sum();
                    *v = if apart { w_j } else { *v + w_j };
                }
            }
        }

        // Pass two over the densities' slabs of the fitted store, its
        // scratch past the fit's.
        let pairs: Vec<CoulombPair<'_>> = coulomb.iter().map(|&(pair, _)| pair).collect();
        self.three_center(
            d,
            bases,
            held,
            &mut ResidentScratch::new(scratch, Self::fit_scratch(d, (0, 0))),
            &pairs,
            Store {
                slab: &slab[..per * n_dens],
                left,
                right,
                scale,
            },
            three_center,
            g_k,
        )
    }
}

/// Pass one on one GPU, over its `share` of B's rows, the first `on_card`
/// of them resident on it and the rest read from `b`, the host copy:
/// batches of `p.rows_max` rows, or of `p.rows_wide` where the whole share
/// is resident, each gathered into squares, its resident
/// rows where they lie and the rest up first, then u into `on.fitted` at
/// its rows and each factor's A, down into `pairs` at its rows;
/// `on.fitted` down into `on.h_d` at the end.
#[expect(clippy::too_many_lines, reason = "the pass, step for step")]
fn pass_one(
    p: &Plan<'_>,
    (b, share, on_card): (&[f64], Range<usize>, usize),
    gpu: &GpuResources,
    st: &mut GpuState,
    on: &mut OnGpu<'_>,
    (coulomb, exchange): (Part<'_, f64>, Vec<ExchangeFactor<'_>>),
    pairs: &Mutex<&mut [f64]>,
) -> Status {
    let (d, gl, all_pairs) = (p.d, &p.gl, p.all_pairs);
    let (n, q, n_col) = (d.n_ao, d.n_aux, d.n_col);
    let n2 = n * n;
    // A share that streams no row needs no staging: its batches are the
    // second pass's, as wide.
    let (staged, wide) = (p.rows_max, p.rows_wide);
    let rows_max = if on_card >= share.len() { wide } else { staged };
    let ring: &ForkStream = &st.ring[0];
    let up = ring.stream();
    let (buf, pinned, resident) = (&mut st.buf, &mut st.pinned, &st.resident);
    let weights = buf.tenant(&gl.r.span::<f64>(gl.weights, n_col));
    let mut staging = buf.tenant(&gl.r.span::<f64>(gl.staging, staged * n_col));
    let mut squares = buf.tenant(&gl.r.span::<f64>(gl.squares, (wide * n2).max(q)));
    let mut xy = buf.tenant(&gl.r.span::<f64>(gl.xy, wide * n * p.kmax));
    let mut ab = buf.tenant(&gl.r.span::<f64>(gl.ab, wide * all_pairs));
    let t_dev = buf.tenant(&gl.r.span::<i32>(gl.tables, 2 * n_col));

    // The gather tables, checked and uploaded once on the ring stream,
    // which every gather launches on, behind the caller's work and the
    // records.
    ring.fork_from(gpu.stream())?;
    let mut h_t = pinned.tenant(&gl.p.span::<i32>(gl.h_tables, 2 * n_col));
    pair_columns(d, p.bases.0, |c, m, nn, _| {
        h_t[c] = m;
        h_t[n_col + c] = nn;
    });
    let (gather, tables_up) = gather_tables(up, (n, n_col), h_t, t_dev)?;
    drop(ring_wait!(tables_up)?);
    let mut h_packed = Some(pinned.tenant(&gl.p.span::<f64>(gl.h_packed, (staged * n_col).max(q))));
    let mut h_ab = Some(pinned.tenant(&gl.p.span::<f64>(gl.h_ab, wide * all_pairs)));

    // A batch of the share's rows at a time: its resident rows gathered
    // where they lie, the rest up and gathered after them, then u and
    // every factor's A, A down into `pairs`.
    for cut in chunk_ranges(share.start..share.end, rows_max) {
        let (p0, rows) = (cut.start, cut.len());
        let r = blas_extent("rows", rows)?;
        let stage = scope!(trace, "rows");
        let here = (share.start + on_card).saturating_sub(p0).min(rows);
        if here > 0 {
            packed_gather(
                &gather,
                here,
                &weights,
                &part(resident, n_col * (p0 - share.start), n_col * here),
                &mut part_mut(&mut squares, 0, here * n2),
            )?;
        }
        let (first, len) = (p0 + here, (rows - here) * n_col);
        let packed_up = if len > 0 {
            let mut packed = h_packed.take().expect("the packed rows' host end is home");
            packed[..len].copy_from_slice(&b[n_col * first..][..len]);
            let packed_up = up.upload(&mut part_mut(&mut staging, 0, len), packed)?;
            packed_gather(
                &gather,
                rows - here,
                &weights,
                &part(&staging, 0, len),
                &mut part_mut(&mut squares, here * n2, (rows - here) * n2),
            )?;
            Some(packed_up)
        } else {
            None
        };
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        stage.end([gpu.stream(), up])?;
        let stage = scope!(trace, "gemv");
        let sq = part(&squares, 0, rows * n2);
        let (ni, n2i) = (blas_extent("n", n)?, blas_extent("n2", n2)?);
        gpu.gemv(
            OP_T,
            n2i,
            r,
            1.0,
            &sq,
            n2i,
            &coulomb,
            0.0,
            &mut part_mut(&mut on.fitted, p0, rows),
        )?;
        stage.end([gpu.stream()])?;
        let stage = scope!(trace, "gemms");
        for (&(c, k, _), &at) in exchange.iter().zip(&p.at_pair) {
            let ki = blas_extent("k", k)?;
            // X_Q = B_Q C, n × k per Q.
            gpu.gemm_strided_batched(
                OP_N,
                OP_N,
                ni,
                ki,
                ni,
                1.0,
                &sq,
                ni,
                i64::from(n2i),
                &c,
                ni,
                0,
                0.0,
                &mut part_mut(&mut xy, 0, rows * n * k),
                ni,
                i64::from(ni) * i64::from(ki),
                r,
            )?;
            // A_(Q i),j = Σ_m X_Q(m, j) C_mi, at Q + rows (i + k j).
            gpu.gemm_strided_batched(
                OP_T,
                OP_N,
                r,
                ki,
                ni,
                1.0,
                &part(&xy, 0, rows * n * k),
                blas_extent("n * k", n * k)?,
                i64::from(ni),
                &c,
                ni,
                0,
                0.0,
                &mut part_mut(&mut ab, rows * at, rows * k * k),
                r,
                i64::from(r) * i64::from(ki),
                ki,
            )?;
        }
        stage.end([gpu.stream()])?;
        // A down on the ring stream behind the compute; the next batch's
        // upload and gather after it too, so the room is free.
        let stage = scope!(trace, "download");
        ring.fork_from(gpu.stream())?;
        let a_host = h_ab.take().expect("the occupied pairs' host end is home");
        let a_down = up.download(a_host, &part(&ab, 0, rows * all_pairs))?;
        let a_host = match packed_up {
            Some(packed_up) => {
                let (a_host, packed) = ring_wait!(a_down.join(packed_up)?)?;
                h_packed = Some(packed);
                a_host
            }
            None => ring_wait!(a_down)?,
        };
        {
            let mut pairs = pairs.lock().unwrap_or_else(PoisonError::into_inner);
            for (&(l, k), &at) in p.shapes.iter().zip(&p.at_pair) {
                for col in 0..l * k {
                    let from = &a_host[rows * (at + col)..][..rows];
                    pairs[q * (at + col) + p0..][..rows].copy_from_slice(from);
                }
            }
        }
        h_ab = Some(a_host);
        stage.end([up])?;
    }
    drop(gather);
    // This GPU's rows of u down, the rest zero as formed.
    ring.fork_from(gpu.stream())?;
    let h_d = on.h_d.take().expect("u's host end is home");
    on.h_d = Some(ring_wait!(up.download(h_d, &on.fitted)?)?);
    ring.record_join()?;
    ring.join_into(gpu.stream())
}

/// The fit on one GPU: `d = L⁻ᵀ u` from u in `on.h_d`, then over its share
/// `mine` of the factors' packed pairs ([`packed_column`]) in `pairs`, per
/// factor `c = L⁻ᵀ A` a column chunk at a time, the diagonal pairs and
/// then the pairs `i < j`, and `Wᴷ += −s c cᵀ` over the chunks, the
/// latter's at `−2 s` since each stands for its mirror too: A is
/// symmetric in ij, so half the trsm and half the product of every
/// column, and the same sum. A chunk comes down packed and is written to
/// its pair's column and its mirror's, so `pairs` is whole once every GPU
/// has fitted. `Wᴷ`'s lower triangle is the syrks' and mirrored at the end.
/// With `occupied`, the MO store's occupied block of the one factor, a
/// chunk's columns of A go up from the block's rows ([`occupied_column`])
/// rather than from `pairs`, which pass one did not fill.
fn fit(
    p: &Plan<'_>,
    exchange: &[ExchangeFactor<'_>],
    gpu: &GpuResources,
    st: &mut GpuState,
    l: &DeviceBuf<f64>,
    on: &mut OnGpu<'_>,
    (mine, occupied, pairs): (Range<usize>, Option<&[f64]>, &Mutex<&mut [f64]>),
) -> Status {
    let (d, gl) = (p.d, &p.gl);
    let (n2, q, n_col) = (d.n_ao * d.n_ao, d.n_aux, d.n_col);
    let ring: &ForkStream = &st.ring[0];
    let up = ring.stream();
    let sq_len = (p.rows_max * n2).max(q);
    let mut squares = st.buf.tenant(&gl.r.span::<f64>(gl.squares, sq_len));
    let mut h_packed = Some(
        st.pinned
            .tenant(&gl.p.span::<f64>(gl.h_packed, (p.rows_max * n_col).max(q))),
    );
    let (left, lower, non_unit) = (LEFT, LOWER, NON_UNIT);
    let qi = blas_extent("q", q)?;
    // u up, then d = L⁻ᵀ u on the GPU's stream.
    let stage = scope!(trace, "d");
    ring.fork_from(gpu.stream())?;
    let h_d = on.h_d.take().expect("u's host end is home");
    let u_up = up.upload(&mut on.fitted, h_d)?;
    ring.record_join()?;
    ring.join_into(gpu.stream())?;
    fb_recipes::trsm(
        gpu,
        left,
        lower,
        OP_T,
        non_unit,
        qi,
        1,
        1.0,
        l,
        qi,
        &mut on.fitted,
        qi,
    )?;
    on.h_d = Some(ring_wait!(u_up)?);
    stage.end([gpu.stream()])?;
    let chunk = (sq_len / q).min((p.rows_max * n_col).max(q) / q).max(1);
    let mut base = 0;
    for (&(_, k, scale), &at) in exchange.iter().zip(&p.at_pair) {
        // The diagonal pairs at the factor's weight, then the pairs i < j
        // at twice it.
        for (diagonal, count, alpha) in [(true, k, -scale), (false, k * (k - 1) / 2, -2.0 * scale)]
        {
            let (lo, hi) = (base.max(mine.start), (base + count).min(mine.end));
            if lo < hi {
                let from = lo - base;
                let copy = |_: usize, cols: Range<usize>, staged: &mut [f64], down: bool| {
                    if !down && let Some(oo) = occupied {
                        for (t, col) in cols.zip(staged.chunks_mut(q)) {
                            let (c, _) = packed_column(diagonal, k, from + t);
                            occupied_column(oo, k, c, col);
                        }
                        return;
                    }
                    let mut pairs = pairs.lock().unwrap_or_else(PoisonError::into_inner);
                    for (t, col) in cols.zip(staged.chunks_mut(q)) {
                        let (c, mirror) = packed_column(diagonal, k, from + t);
                        let (c, mirror) = (at + c, at + mirror);
                        if down {
                            pairs[q * c..][..q].copy_from_slice(col);
                            if mirror != c {
                                pairs[q * mirror..][..q].copy_from_slice(col);
                            }
                        } else {
                            col.copy_from_slice(&pairs[q * c..][..q]);
                        }
                    }
                };
                fit_chunks(
                    gpu,
                    ring,
                    l,
                    (q, chunk),
                    (hi - lo, copy),
                    ((&mut squares, &mut h_packed), None),
                    (alpha, &mut [part_mut(&mut on.wk, 0, q * q)]),
                )?;
            }
            base += count;
        }
    }
    // Wᴷ whole: its upper triangle from the syrks' lower, one q² copy
    // in the fit's own time, no stage of its own.
    fb_recipes::mirror_triangle(gpu, lower, qi, &mut on.wk, qi)
}

/// A factor of k columns' `t`-th packed pair, as its column in the
/// factor's `k × k` block of the pairs and its mirror's: of the diagonal
/// pairs `(t, t)`, its own mirror; of the pairs `i < j`, in the order of
/// j then i, `(i, j)` and `(j, i)`.
fn packed_column(diagonal: bool, k: usize, t: usize) -> (usize, usize) {
    if diagonal {
        return (t * (k + 1), t * (k + 1));
    }
    // The j whose pairs j (j − 1) / 2 ≤ t < j (j + 1) / 2 hold t.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a positive root's floor, which the two loops below correct"
    )]
    let mut j = ((1.0 + (1.0 + 8.0 * t as f64).sqrt()) / 2.0) as usize;
    while j * (j - 1) / 2 > t {
        j -= 1;
    }
    while (j + 1) * j / 2 <= t {
        j += 1;
    }
    let i = t - j * (j - 1) / 2;
    (i + k * j, j + k * i)
}

/// Column `c = i + k j` of a factor's A, `n_aux` rows into `col`, from the
/// MO store's occupied block `oo`: row `Q` is a run of the lower triangle
/// `i ≥ j` packed by rows, `(i, j)` at `i (i + 1) / 2 + j`, and A is
/// symmetric, so `(i, j)` and `(j, i)` are one element.
fn occupied_column(oo: &[f64], k: usize, c: usize, col: &mut [f64]) {
    let (i, j) = (c % k, c / k);
    let (hi, lo) = (i.max(j), i.min(j));
    let (at, run) = (lower_index(hi, lo), triangle_len(k));
    for (row, x) in col.iter_mut().enumerate() {
        *x = oo[run * row + at];
    }
}

/// `u_Q = 2 Σ_i A_Q,ii` into `u`, a row of the MO store's occupied block
/// `oo` of k orbitals each: pass one's `B_Q · D` at `D = 2 C Cᵀ`.
fn trace_of(oo: &[f64], k: usize, u: &mut [f64]) {
    let run = triangle_len(k);
    for (v, row) in u.iter_mut().zip(oo.chunks_exact(run)) {
        *v = 2.0 * (0..k).map(|i| row[lower_index(i, i)]).sum::<f64>();
    }
}

/// A column chunk's room in the ERI buffer and its staging on the host.
type Room<'r> = (&'r mut DeviceTenant<f64>, &'r mut Option<PinnedTenant<f64>>);

/// The chunk loop the two fits share, on one GPU: `cols` columns of `q`
/// rows of each of `weights.len()` stores, with `L⁻ᵀ` applied in place,
/// at most `chunk` columns at a time through their room (up, trsm, down),
/// store after store. `copy(store, cols, staged, down)` moves a run of
/// a store's columns between the caller's store and the staging, into the
/// staging before the chunk goes up and back out of it once it is down.
/// Per chunk store z's `weights[z] += alpha c pᵀ`: with a `partner`, p is
/// the partner's same columns, fitted once a chunk in a room of their own
/// for every store and not brought down, by a gemm; without, p is c and
/// the product a syrk into the weight's lower triangle alone (all of it
/// under fp64 emulation, [`GpuResources::syrk`]), which the caller
/// mirrors. Its stages are the fit's, a chunk of a store each (`upload`,
/// `trsm`, `product`, `download`), a partner's copy and solve inside the
/// first store's two.
fn fit_chunks(
    gpu: &GpuResources,
    ring: &ForkStream,
    l: &DeviceBuf<f64>,
    (q, chunk): (usize, usize),
    (cols, mut copy): (usize, impl FnMut(usize, Range<usize>, &mut [f64], bool)),
    ((room, staging), mut partner): (Room<'_>, Option<(&[f64], Room<'_>)>),
    (alpha, weights): (f64, &mut [PartMut<'_, f64>]),
) -> Status {
    let up = ring.stream();
    let (left, lower, non_unit) = (LEFT, LOWER, NON_UNIT);
    let qi = blas_extent("q", q)?;
    for cut in chunk_ranges(0..cols, chunk) {
        let (c0, count) = (cut.start, cut.len());
        let ci = blas_extent("count", count)?;
        let len = q * count;
        let mut partner_up = None;
        for (z, weight) in weights.iter_mut().enumerate() {
            let stage = scope!(trace, "upload");
            let mut staged = staging.take().expect("the staging's host end is home");
            copy(z, c0..c0 + count, &mut staged[..len], false);
            ring.fork_from(gpu.stream())?;
            let chunk_up = up.upload(&mut part_mut(room, 0, len), staged)?;
            if z == 0
                && let Some((from, (room, staging))) = partner.as_mut()
            {
                let mut staged = staging.take().expect("the partner's host end is home");
                staged[..len].copy_from_slice(&from[q * c0..][..len]);
                partner_up = Some(up.upload(&mut part_mut(&mut **room, 0, len), staged)?);
            }
            ring.record_join()?;
            ring.join_into(gpu.stream())?;
            stage.end([gpu.stream(), up])?;
            let stage = scope!(trace, "trsm");
            let mut cs = part_mut(room, 0, len);
            fb_recipes::trsm(
                gpu, left, lower, OP_T, non_unit, qi, ci, 1.0, l, qi, &mut cs, qi,
            )?;
            if z == 0
                && let Some((_, (room, _))) = partner.as_mut()
            {
                let mut ps = part_mut(&mut **room, 0, len);
                fb_recipes::trsm(
                    gpu, left, lower, OP_T, non_unit, qi, ci, 1.0, l, qi, &mut ps, qi,
                )?;
            }
            stage.end([gpu.stream()])?;
            let stage = scope!(trace, "product");
            let cs = part(room, 0, len);
            match partner.as_ref() {
                Some((_, (room, _))) => gpu.gemm(
                    OP_N,
                    OP_T,
                    qi,
                    qi,
                    ci,
                    alpha,
                    &cs,
                    qi,
                    &part(&**room, 0, len),
                    qi,
                    1.0,
                    weight,
                    qi,
                )?,
                None => gpu.syrk(lower, OP_N, qi, ci, alpha, &cs, qi, 1.0, weight, qi)?,
            }
            stage.end([gpu.stream()])?;
            let stage = scope!(trace, "download");
            ring.fork_from(gpu.stream())?;
            let staged = ring_wait!(chunk_up)?;
            let down = up.download(staged, &part(room, 0, len))?;
            let mut staged = ring_wait!(down)?;
            copy(z, c0..c0 + count, &mut staged[..len], true);
            *staging = Some(staged);
            if let (Some(partner_up), Some((_, (_, staging)))) =
                (partner_up.take(), partner.as_mut())
            {
                **staging = Some(ring_wait!(partner_up)?);
            }
            stage.end([up])?;
        }
    }
    Ok(())
}

/// The spans of the fit over a caller's store in the caller's scratch, on
/// each GPU: the weight's sum `n_aux × n_aux` and its host end.
struct FitScratch {
    device: Layout,
    pinned: Layout,
    weight: Span<f64>,
    h_weight: Span<f64>,
}

fn fit_scratch(q: usize, past: (usize, usize)) -> FitScratch {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    // Another tenant's bytes first: the weight opens at the boundary past
    // them, and none moves nothing.
    let _ = (device.span::<u8>(past.0), pinned.span::<u8>(past.1));
    let (weight, h_weight) = (device.span(q * q), pinned.span(q * q));
    FitScratch {
        device,
        pinned,
        weight,
        h_weight,
    }
}

/// The two rooms of `chunk` columns of `q` rows, the store's and the
/// partner's, then the weights of the `extra` stores past the first,
/// `q²` each, in a buffer's layout.
fn fit_rooms(q: usize, chunk: usize, extra: usize) -> (Layout, [Span<f64>; 2], Vec<Span<f64>>) {
    let mut layout = Layout::new();
    let (store, partner) = (layout.span(q * chunk), layout.span(q * chunk));
    let weights = (0..extra).map(|_| layout.span(q * q)).collect();
    (layout, [store, partner], weights)
}

/// Whether a fit of `stores` stores against one partner fits an ERI
/// buffer and staging of `room` bytes each at a chunk of one column.
fn fit_holds(q: usize, stores: usize, room: usize) -> bool {
    fit_rooms(q, 1, stores - 1).0.bytes() <= room
}

/// A GPU's tenants of a fit ([`EriManager::fit`]): the weight's sum and
/// its host end, carved by the first fit.
pub(super) struct FitOnGpu<'s> {
    weight: DeviceScratch<'s, f64>,
    h_weight: Option<PinnedScratch<'s, f64>>,
}

impl<'s> FitOnGpu<'s> {
    /// GPU `g`'s tenants in `scratch`'s regions of `g` past `past`.
    fn carve(q: usize, g: usize, (scratch, past): (&'s Lease<'_>, (usize, usize))) -> Self {
        let sl = fit_scratch(q, past);
        FitOnGpu {
            weight: scratch.device(g, sl.weight),
            h_weight: Some(scratch.pinned(g, sl.h_weight)),
        }
    }
}

/// The fit over a caller's stores on one GPU ([`EriManager::fit`]): each
/// of the stores' columns `store`, one store after the other, fitted in
/// place against `partner`'s same columns, a chunk of at most `width`
/// columns at a time in the ERI buffer, the partner's chunk once for
/// every store, and the GPU's share of each store's `Σ (L⁻ᵀ a)(L⁻ᵀ b)ᵀ`
/// down into its host end: the first store's in `on`, the others' in the
/// returned span of the ERI buffer's staging, `q²` each. On gpu0,
/// `device` is the stores' and the partner's device columns, fitted first
/// ([`fit_device`]).
fn fit_store(
    (q, width): (usize, usize),
    gpu: &GpuResources,
    st: &mut GpuState,
    l: &DeviceBuf<f64>,
    on: &mut FitOnGpu<'_>,
    (mut stores, partner): (Vec<&mut [f64]>, &[f64]),
    device: Option<(PartMut<'_, f64>, Part<'_, f64>)>,
) -> Result<Vec<Span<f64>>> {
    let n_stores = stores.len();
    gpu.stream().zero(&mut on.weight)?;
    // The widest chunk whose two rooms and the other stores' weights the
    // ERI buffer and its staging hold, within the caller's width and a
    // 32-bit column count.
    let room = st.buf.len().min(st.pinned.len());
    let fits = |c: usize| fit_rooms(q, c, n_stores - 1).0.bytes() <= room;
    let most = width.min(i32::MAX as usize / q.max(1)).max(1);
    let chunk = widest_in(1, most, &fits).unwrap_or(1);
    if !fits(chunk) {
        return Err(Error::unsupported(
            "[eri] mem_per_gpu: no chunk of one column of the store and its partner fits the \
             ERI buffer; raise it",
        ));
    }
    let (_, [a, b], others) = fit_rooms(q, chunk, n_stores - 1);
    let (mut a_dev, mut b_dev) = (st.buf.tenant(&a), st.buf.tenant(&b));
    let (mut h_a, mut h_b) = (Some(st.pinned.tenant(&a)), Some(st.pinned.tenant(&b)));
    let mut others_dev: Vec<_> = others.iter().map(|w| st.buf.tenant(w)).collect();
    for w in &mut others_dev {
        gpu.stream().zero(w)?;
    }
    let ring: &ForkStream = &st.ring[0];
    let m = partner.len() / q.max(1);
    let copy = |z: usize, cols: Range<usize>, staged: &mut [f64], down: bool| {
        let at = &mut stores[z][q * cols.start..q * cols.end];
        if down {
            at.copy_from_slice(staged);
        } else {
            staged.copy_from_slice(at);
        }
    };
    let mut weights: Vec<PartMut<'_, f64>> = std::iter::once(part_mut(&mut on.weight, 0, q * q))
        .chain(others_dev.iter_mut().map(|w| part_mut(w, 0, q * q)))
        .collect();
    if let Some((mut a, b)) = device {
        fit_device(gpu, l, (q, chunk), (&mut a, b), &mut b_dev, &mut weights)?;
    }
    fit_chunks(
        gpu,
        ring,
        l,
        (q, chunk),
        (m, copy),
        (
            (&mut a_dev, &mut h_a),
            Some((partner, (&mut b_dev, &mut h_b))),
        ),
        (1.0, &mut weights),
    )?;
    drop(weights);
    // The sums down on the ring stream behind every chunk.
    let stage = scope!(trace, "weight");
    ring.fork_from(gpu.stream())?;
    let home = on.h_weight.take().expect("the weight's host end is home");
    on.h_weight = Some(ring_wait!(ring.stream().download(home, &on.weight)?)?);
    for (w, dev) in others.iter().zip(&others_dev) {
        let home = st.pinned.tenant(w);
        drop(ring_wait!(ring.stream().download(home, dev)?)?);
    }
    ring.record_join()?;
    ring.join_into(gpu.stream())?;
    stage.end([ring.stream()])?;
    Ok(others)
}

/// The most columns of a chunk of the stores' device part
/// ([`EriManager::fit`]): every count a 32-bit integer, and the product's
/// gemms cut along k, which at L-RSB's stores beats one gemm over every
/// column (`experimental/derivative_pass_share/`, `fit`).
const DEVICE_CHUNK: usize = 16384;

/// The fit of the stores' device columns `a`, each store's after the
/// other, against the partner's same columns `b`, on gpu0's stream: at
/// most `chunk` columns at a time, the partner's chunk copied into its
/// `room` and solved there, each store's solved in place, and
/// `weights[z] += (L⁻ᵀ a_z)(L⁻ᵀ b)ᵀ` by one gemm a chunk; its stages
/// `trsm` and `product`.
fn fit_device(
    gpu: &GpuResources,
    l: &DeviceBuf<f64>,
    (q, chunk): (usize, usize),
    (a, b): (&mut PartMut<'_, f64>, Part<'_, f64>),
    room: &mut DeviceTenant<f64>,
    weights: &mut [PartMut<'_, f64>],
) -> Status {
    let (left, lower, non_unit) = (LEFT, LOWER, NON_UNIT);
    let (qi, cols) = (blas_extent("q", q)?, b.len() / q);
    let chunk = chunk.min(DEVICE_CHUNK);
    for cut in chunk_ranges(0..cols, chunk) {
        let (c0, count) = (cut.start, cut.len());
        let (ci, len) = (blas_extent("count", count)?, q * count);
        let stage = scope!(trace, "trsm");
        let mut ps = part_mut(room, 0, len);
        gpu.stream().copy_device(&mut ps, &part(&b, q * c0, len))?;
        fb_recipes::trsm(
            gpu, left, lower, OP_T, non_unit, qi, ci, 1.0, l, qi, &mut ps, qi,
        )?;
        for z in 0..weights.len() {
            let mut cs = part_mut(a, q * (z * cols + c0), len);
            fb_recipes::trsm(
                gpu, left, lower, OP_T, non_unit, qi, ci, 1.0, l, qi, &mut cs, qi,
            )?;
        }
        stage.end([gpu.stream()])?;
        let stage = scope!(trace, "product");
        for (z, weight) in weights.iter_mut().enumerate() {
            let cs = part(a, q * (z * cols + c0), len);
            let ps = part(room, 0, len);
            gpu.gemm(
                OP_N, OP_T, qi, qi, ci, 1.0, &cs, qi, &ps, qi, 1.0, weight, qi,
            )?;
        }
        stage.end([gpu.stream()])?;
    }
    Ok(())
}

/// Pass two on one GPU, over its `run` of the aux batches: the gradient's
/// [`three_center`] into `on.g`; at the end `Wᴷ`, d and the accumulators
/// down into their host ends.
fn pass_two(
    p: &Plan<'_>,
    run: Range<usize>,
    gpu: &GpuResources,
    st: &mut GpuState,
    on: &mut OnGpu<'_>,
    inputs: (Part<'_, f64>, Vec<ExchangeFactor<'_>>),
    pairs: &[f64],
) -> Status {
    let OnGpu {
        bra,
        aux_dev,
        aux_rec,
        aux_sph,
        wk,
        fitted,
        g,
        h_wk,
        h_d,
        h_g,
    } = on;
    three_center(
        p,
        (run, None),
        gpu,
        st,
        (&*bra, (&*aux_dev, &aux_rec[..], &aux_sph[..])),
        (
            &[(part(&*fitted, 0, p.d.n_aux), inputs.0)],
            &stores_of(&inputs.1, pairs, (p.d.n_aux, &p.at_pair)),
        ),
        (Kernel::Gradient, g),
    )?;
    // The results down on the ring stream behind every launch, one wait.
    let ring: &ForkStream = &st.ring[0];
    let up = ring.stream();
    ring.fork_from(gpu.stream())?;
    let downs = up
        .download(h_wk.take().expect("Wᴷ's host end is home"), &*wk)?
        .join(up.download(h_d.take().expect("d's host end is home"), &*fitted)?)?
        .join(up.download(h_g.take().expect("the accumulators' host end is home"), &*g)?)?;
    let ((wk_home, d_home), g_home) = ring_wait!(downs)?;
    (*h_wk, *h_d, *h_g) = (Some(wk_home), Some(d_home), Some(g_home));
    ring.record_join()?;
    ring.join_into(gpu.stream())
}

/// A pass over a caller's store on one GPU ([`EriManager::three_center`]),
/// over its `run` of the aux batches: the pairs' fitted vectors up from
/// their host end, then the gradient's [`three_center`] into `on.g` at
/// `mine`, the GPU's densities, one a pair, then its left and right
/// factors, of `shape` columns at `scale`; at the end the accumulators
/// down into their host end.
#[expect(clippy::too_many_arguments, reason = "a GPU's share of the call")]
fn store_pass(
    p: &Plan<'_>,
    run: Range<usize>,
    gpu: &GpuResources,
    st: &mut GpuState,
    on: &mut StoreOnGpu<'_>,
    mine: &[Part<'_, f64>],
    (shape, scale): ((usize, usize), f64),
    slab: &[f64],
) -> Status {
    let StoreOnGpu {
        bra,
        aux_dev,
        aux_rec,
        aux_sph,
        fitted,
        g,
        h_d,
        h_g,
    } = on;
    let q = p.d.n_aux;
    // The fitted vectors up on the ring stream, behind the records.
    {
        let ring: &ForkStream = &st.ring[0];
        ring.fork_from(gpu.stream())?;
        let home = h_d.take().expect("the fitted vectors' host end is home");
        let d_up = ring.stream().upload(&mut *fitted, home)?;
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        *h_d = Some(ring_wait!(d_up)?);
    }
    let (densities, factors) = mine.split_at(mine.len() - 2);
    let coulomb: Vec<_> = (densities.iter().enumerate())
        .map(|(i, &density)| (part(&*fitted, q * i, q), density))
        .collect();
    // One store a density, each its own slab against the same factors.
    let per = q * shape.0 * shape.1;
    let stores: Vec<_> = (slab.chunks(per).take(p.dens))
        .map(|slab| Store {
            slab: (None, slab),
            left: factors[0],
            right: factors[1],
            scale,
        })
        .collect();
    three_center(
        p,
        (run, None),
        gpu,
        st,
        (&*bra, (&*aux_dev, &aux_rec[..], &aux_sph[..])),
        (&coulomb, &stores),
        (Kernel::Gradient, g),
    )?;
    // The accumulators down on the ring stream behind every launch.
    let ring: &ForkStream = &st.ring[0];
    ring.fork_from(gpu.stream())?;
    let home = h_g.take().expect("the accumulators' host end is home");
    *h_g = Some(ring_wait!(ring.stream().download(home, &*g)?)?);
    ring.record_join()?;
    ring.join_into(gpu.stream())
}

/// A pass over a chunk of a run on one GPU
/// ([`EriManager::three_center_run`]), over its `run` of the aux batches:
/// the run's fitted vectors up from their host end, then the gradient's
/// [`three_center`] into `on.g`, density i of the chunk its own store,
/// `slabs[i]` at its scale against its own factors, and its own `pairs`
/// Coulomb pairs, the run's `first + pairs i` onward; `mine` holds the
/// chunk's parts, a density's pairs' densities then its left and right
/// factors. A slab's device part is on gpu0, which `from0` is on another
/// GPU ([`three_center`]). At the end the accumulators down into their
/// host end.
#[expect(clippy::too_many_arguments, reason = "a GPU's share of the call")]
#[expect(clippy::type_complexity, reason = "a private pass's inputs, grouped")]
fn run_pass(
    p: &Plan<'_>,
    (run, from0): (Range<usize>, Option<(&GpuResources, &mut GpuState)>),
    gpu: &GpuResources,
    st: &mut GpuState,
    on: &mut StoreOnGpu<'_>,
    mine: &[Part<'_, f64>],
    slabs: &[((Option<Part<'_, f64>>, &[f64]), f64)],
    (pairs, first): (usize, usize),
) -> Status {
    let StoreOnGpu {
        bra,
        aux_dev,
        aux_rec,
        aux_sph,
        fitted,
        g,
        h_d,
        h_g,
    } = on;
    let q = p.d.n_aux;
    {
        let ring: &ForkStream = &st.ring[0];
        ring.fork_from(gpu.stream())?;
        let home = h_d.take().expect("the fitted vectors' host end is home");
        let d_up = ring.stream().upload(&mut *fitted, home)?;
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        *h_d = Some(ring_wait!(d_up)?);
    }
    let per = pairs + 2;
    let mut coulomb = Vec::new();
    let mut stores = Vec::new();
    for (i, (&(slab, scale), parts)) in slabs.iter().zip(mine.chunks_exact(per)).enumerate() {
        for (j, &density) in parts[..pairs].iter().enumerate() {
            coulomb.push((part(&*fitted, q * (first + pairs * i + j), q), density));
        }
        stores.push(Store::new(slab, parts[pairs], parts[pairs + 1], scale));
    }
    three_center(
        p,
        (run, from0),
        gpu,
        st,
        (&*bra, (&*aux_dev, &aux_rec[..], &aux_sph[..])),
        (&coulomb, &stores),
        (Kernel::Gradient, g),
    )?;
    let ring: &ForkStream = &st.ring[0];
    ring.fork_from(gpu.stream())?;
    let home = h_g.take().expect("the accumulators' host end is home");
    *h_g = Some(ring_wait!(ring.stream().download(home, &*g)?)?);
    ring.record_join()?;
    ring.join_into(gpu.stream())
}

/// The kernel a three-center pass launches over its cells: the gradient's
/// `ssgeri3`, `Σ Γ d(mn|P)/dR` into `n_atom × 3`, the Hessian's
/// `ssd2eri3`, `Σ Γ d²(mn|P)/dR_x dR_y` into `3 n_atom × 3 n_atom`, or the
/// cubic's `ssd3eri3`, `Σ Γ d³(mn|P)/dR_x dR_y dR_z` into `(3 n_atom)³`.
/// All three read the same cells and the same Γ.
#[derive(Clone, Copy)]
pub(super) enum Kernel {
    Gradient,
    Hessian,
    Cubic,
}

impl Kernel {
    /// The sub-cells one launch is cut toward, the launcher header's
    /// (`FB_THREE_CENTER_GRADIENT_CELL_TARGET`,
    /// `FB_THREE_CENTER_HESSIAN_CELL_TARGET`): the cubic's cells are the
    /// Hessian's, one warp a cell, cut toward its target.
    fn target(self) -> usize {
        match self {
            Kernel::Gradient => FB_THREE_CENTER_GRADIENT_CELL_TARGET as usize,
            Kernel::Hessian | Kernel::Cubic => FB_THREE_CENTER_HESSIAN_CELL_TARGET as usize,
        }
    }

    /// The per-lane stack of the kernel this launches for `class` at
    /// `n_dens` densities on device `physical`, which [`launch_batch`]
    /// orders a batch's launches by.
    fn stack(self, physical: i32, class: (i32, i32, i32), n_dens: usize) -> Result<usize> {
        match self {
            Kernel::Gradient => three_center_gradient_stack(physical, class, n_dens),
            Kernel::Hessian => three_center_hessian_stack(physical, class, n_dens),
            Kernel::Cubic => three_center_cubic_stack(physical, class),
        }
    }

    /// The length of one term's accumulator at `n_atom` atoms.
    pub(super) fn len(self, n_atom: usize) -> usize {
        match self {
            Kernel::Gradient => 3 * n_atom,
            Kernel::Hessian => 9 * n_atom * n_atom,
            Kernel::Cubic => 27 * n_atom * n_atom * n_atom,
        }
    }
}

/// A three-center pass's second pass on one GPU, over its `run` of the aux
/// batches: a batch's rows of each store up from `pairs`, then per store
/// `Y = S Rᵀ` and `Γᴷ += 2 s Y L`, its right and left factors, and per
/// Coulomb pair `Γᴶ += d ⊗ vec D` at d's rows of the batch, by gemms,
/// spherical as built; then `kernel`, one launch per class and
/// aux momentum on the ring stream, the batch's row count its `n_aux`,
/// adding into `acc`: its first term over Γᴶ + Γᴷ, or with `p.split` Γᴶ's
/// into its first term and Γᴷ's into its second, each
/// [`Kernel::len`] long; with no pair, Γᴶ is zero and its launch is not
/// made. With `p.dens > 1` each store is a density of its own, its Γᴷ
/// plus every pair's Γᴶ (or, with `p.pairs_a_density`, its own run of
/// that many pairs) in a slab of the squares, and one launch takes them
/// all, each density's term at its own [`Kernel::len`] of `acc`; with
/// `p.split` too, the densities' Γᴶ terms first, `n_dens` of them, then
/// their Γᴷ terms. The bra and aux records are `records`.
///
/// A store's slab is `(device, host)`, its leading rows p on gpu0 and the
/// rest on the host ([`EriManager::three_center_run`]): on gpu0 a batch's
/// rows of the device columns come by one 2-D copy into its slot behind the
/// host columns' upload; on another GPU, which `from0` is then, gpu0
/// copies them by the same 2-D copy into its own slot, down through its
/// pinned end, and they go up with the host columns, gpu0 idle.
#[expect(clippy::too_many_lines, reason = "the pass, step for step")]
#[expect(clippy::type_complexity, reason = "a private pass's inputs, grouped")]
pub(super) fn three_center(
    p: &Plan<'_>,
    (run, from0): (Range<usize>, Option<(&GpuResources, &mut GpuState)>),
    gpu: &GpuResources,
    st: &mut GpuState,
    (bra, (aux_dev, aux_rec, aux_sph)): (
        &BraRecords<'_>,
        (&DeviceScratch<'_, f64>, &[i32], &[i32]),
    ),
    (coulomb, stores): (
        &[(Part<'_, f64>, Part<'_, f64>)],
        &[Store<'_, (Option<Part<'_, f64>>, &[f64])>],
    ),
    (kernel, acc): (Kernel, &mut DeviceScratch<'_, f64>),
) -> Status {
    let (d, gl, rows_max, all_pairs) = (p.d, &p.gl, p.rows_wide, p.all_pairs);
    let (n, q) = (d.n_ao, d.n_aux);
    let n2 = n * n;
    let len = kernel.len(p.bases.0.natoms() as usize);
    // The densities a launch takes: each store's own Γ, or one over all.
    let n_dens = if p.dens > 1 { stores.len() } else { 1 };
    // Density i's stores and Coulomb pairs.
    let stores_of = |i: usize| {
        if n_dens > 1 {
            i..i + 1
        } else {
            0..stores.len()
        }
    };
    let pairs_of = |i: usize| match p.pairs_a_density {
        m if n_dens > 1 && m > 0 => i * m..(i + 1) * m,
        _ => 0..coulomb.len(),
    };
    let ring: &ForkStream = &st.ring[0];
    let up = ring.stream();
    let (buf, pinned) = (&mut st.buf, &mut st.pinned);
    let mut squares = buf.tenant(
        &gl.r
            .span::<f64>(gl.squares, (rows_max * n2 * p.dens).max(q)),
    );
    let mut xy = buf.tenant(&gl.r.span::<f64>(gl.xy, rows_max * n * p.kmax));
    let mut ab = buf.tenant(&gl.r.span::<f64>(gl.ab, rows_max * all_pairs));
    let mut cells_dev = buf.tenant(&gl.r.span::<i32>(gl.cells, GRADIENT_CELL_FIELDS * p.slot));
    let mut h_ab = Some(pinned.tenant(&gl.p.span::<f64>(gl.h_ab, rows_max * all_pairs)));
    // Each store's device columns, `n_aux` doubles each, whole rows p of
    // `l` columns.
    let dev_cols: Vec<usize> = (stores.iter())
        .map(|store| store.slab.0.as_ref().map_or(0, DeviceSlice::len) / q)
        .collect();
    // On another GPU, gpu0's slot and pinned end the device columns cross
    // through: both idle once gpu0's share is done.
    let mut via0 = from0.map(|(gpu0, st0)| {
        let ab0 = st0
            .buf
            .tenant(&gl.r.span::<f64>(gl.ab, rows_max * all_pairs));
        let h0 = st0
            .pinned
            .tenant(&gl.p.span::<f64>(gl.h_ab, rows_max * all_pairs));
        (gpu0, ab0, Some(h0))
    });
    // INVARIANT: `EriManager::three_center_run` runs a GPU past gpu0 with
    // `from0` whenever a store has a device part, which lies on gpu0.
    debug_assert!(
        via0.is_some() || gpu.gpu() == GPU0 || dev_cols.iter().all(|&m| m == 0),
        "a device part is read on gpu0 alone"
    );
    // The device columns' rows of a batch from its stores' device parts
    // into `to`, at each store's slot, by one 2-D copy a store, on `on`.
    let device_rows =
        |on: &GpuResources, to: &mut DeviceTenant<f64>, (p0, rows): (usize, usize)| -> Status {
            for ((store, &at), &m) in stores.iter().zip(&p.at_pair).zip(&dev_cols) {
                let Some(dev) = store.slab.0.as_ref().filter(|_| m > 0) else {
                    continue;
                };
                let src = part(dev, p0, q * (m - 1) + rows);
                let rows_i = blas_extent("rows", rows)?;
                on.stream().copy_2d(
                    &mut part_mut(to, rows * at, rows * m),
                    rows_i,
                    &src,
                    blas_extent("q", q)?,
                    rows_i,
                    blas_extent("m", m)?,
                )?;
            }
            Ok(())
        };
    let records = (
        d,
        p.bases,
        bra,
        (aux_dev, aux_rec, aux_sph, &p.aux_atom[..]),
    );
    for (s, ls) in p.batches[run.clone()].iter().zip(&p.launches[run]) {
        let rows_of = aux_funcs(p.bases.1, s);
        let (p0, rows) = (rows_of.start, rows_of.len());
        let r = blas_extent("rows", rows)?;
        let (ni, n2i) = (blas_extent("n", n)?, blas_extent("n2", n2)?);
        let stage = scope!(trace, "rows");
        let mut c_host = h_ab.take().expect("the occupied pairs' host end is home");
        for (((&(l, k), &at), store), &m) in
            (p.shapes.iter().zip(&p.at_pair).zip(stores)).zip(&dev_cols)
        {
            let host = store.slab.1;
            for col in m..l * k {
                c_host[rows * (at + col)..][..rows]
                    .copy_from_slice(&host[q * (col - m) + p0..][..rows]);
            }
        }
        // On another GPU, the device columns' rows by gpu0, down through its
        // pinned end into their places among the host columns.
        if let Some((gpu0, ab0, h0)) = via0.as_mut() {
            device_rows(gpu0, ab0, (p0, rows))?;
            let home = h0.take().expect("gpu0's pinned end is home");
            let home = ring_wait!(
                gpu0.stream()
                    .download(home, &part(&*ab0, 0, rows * all_pairs))?
            )?;
            for (&at, &m) in p.at_pair.iter().zip(&dev_cols) {
                c_host[rows * at..][..rows * m].copy_from_slice(&home[rows * at..][..rows * m]);
            }
            *h0 = Some(home);
        }
        ring.fork_from(gpu.stream())?;
        let c_up = up.upload(&mut part_mut(&mut ab, 0, rows * all_pairs), c_host)?;
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        // On gpu0, the device columns' rows over their slots, behind the
        // upload.
        if via0.is_none() {
            device_rows(gpu, &mut ab, (p0, rows))?;
        }
        stage.end([gpu.stream(), up])?;
        let mut gamma = part_mut(&mut squares, 0, rows * n2);
        // Γᴷ: per store of `which` Y_(Q i),n = Σ_p S_Q,ip R_np, then for
        // each n the rows × n_ao block 2 s Σ_i Y_(Q i),n L_mi, at Q + rows
        // (m + n_ao n).
        let mut exchange_terms = |gpu: &GpuResources,
                                  gamma: &mut PartMut<'_, f64>,
                                  beta: f64,
                                  which: Range<usize>|
         -> Status {
            let first = which.start;
            for (i, (store, &at)) in (stores.iter().zip(&p.at_pair).enumerate())
                .skip(first)
                .take(which.len())
            {
                let (l, k) = (store.left.len() / n, store.right.len() / n);
                let (li, ki) = (blas_extent("l", l)?, blas_extent("k", k)?);
                let rl = blas_extent("rows * l", rows * l)?;
                gpu.gemm(
                    OP_N,
                    OP_T,
                    rl,
                    ni,
                    ki,
                    1.0,
                    &part(&ab, rows * at, rows * l * k),
                    rl,
                    &store.right,
                    ni,
                    0.0,
                    &mut part_mut(&mut xy, 0, rows * n * l),
                    rl,
                )?;
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_T,
                    r,
                    ni,
                    li,
                    2.0 * store.scale,
                    &part(&xy, 0, rows * n * l),
                    r,
                    i64::from(rl),
                    &store.left,
                    ni,
                    0,
                    if i == first { beta } else { 1.0 },
                    gamma,
                    r,
                    i64::from(r) * i64::from(ni),
                    ni,
                )?;
            }
            Ok(())
        };
        // Γᴶ = Σ d ⊗ vec D over the batch's rows, each of `which` pairs'
        // d and D, added at `beta`.
        let coulomb_term = |gpu: &GpuResources,
                            gamma: &mut PartMut<'_, f64>,
                            beta: f64,
                            which: Range<usize>|
         -> Status {
            for (i, (fitted, density)) in coulomb[which].iter().enumerate() {
                let d_rows = part(fitted, p0, rows);
                let beta = if i == 0 { beta } else { 1.0 };
                gpu.gemm(
                    OP_N, OP_N, r, n2i, 1, 1.0, &d_rows, r, density, 1, beta, gamma, r,
                )?;
            }
            Ok(())
        };
        let mut uploads = Vec::new();
        let stage = scope!(trace, "gamma");
        let stage = if p.split {
            // With no pair Γᴶ is zero and its term adds nothing: no gemm
            // and no launch.
            let stage = if coulomb.is_empty() {
                stage
            } else {
                for i in 0..n_dens {
                    let mut gamma = part_mut(&mut squares, i * rows * n2, rows * n2);
                    coulomb_term(gpu, &mut gamma, 0.0, pairs_of(i))?;
                }
                stage.end([gpu.stream()])?;
                // The launches read Γ: the ring stream forked behind it.
                let stage = scope!(trace, "launches");
                ring.fork_from(gpu.stream())?;
                uploads.extend(launch_batch(
                    kernel,
                    records,
                    (ring, pinned, (gl, p.slot), ls, s, &p.kept),
                    (
                        &mut cells_dev,
                        &part(&squares, 0, n_dens * rows * n2),
                        (rows, n_dens),
                        &mut part_mut(acc, 0, n_dens * len),
                    ),
                )?);
                // Γᴷ overwrites the squares the launches read: the GPU's
                // stream joined behind them first.
                for flight in uploads.drain(..) {
                    drop(ring_wait!(flight)?);
                }
                ring.record_join()?;
                ring.join_into(gpu.stream())?;
                stage.end([gpu.stream(), up])?;
                scope!(trace, "gamma")
            };
            for i in 0..n_dens {
                let mut gamma = part_mut(&mut squares, i * rows * n2, rows * n2);
                exchange_terms(gpu, &mut gamma, 0.0, stores_of(i))?;
            }
            stage.end([gpu.stream()])?;
            // The launches read Γ: the ring stream forked behind it.
            let stage = scope!(trace, "launches");
            ring.fork_from(gpu.stream())?;
            uploads.extend(launch_batch(
                kernel,
                records,
                (ring, pinned, (gl, p.slot), ls, s, &p.kept),
                (
                    &mut cells_dev,
                    &part(&squares, 0, n_dens * rows * n2),
                    (rows, n_dens),
                    &mut part_mut(acc, n_dens * len, n_dens * len),
                ),
            )?);
            stage
        } else if n_dens > 1 {
            // Each store its own density: its Γᴷ, then its pairs' Γᴶ.
            for i in 0..n_dens {
                let mut gamma = part_mut(&mut squares, i * rows * n2, rows * n2);
                exchange_terms(gpu, &mut gamma, 0.0, stores_of(i))?;
                coulomb_term(gpu, &mut gamma, 1.0, pairs_of(i))?;
            }
            stage.end([gpu.stream()])?;
            // The launches read Γ: the ring stream forked behind it.
            let stage = scope!(trace, "launches");
            ring.fork_from(gpu.stream())?;
            uploads.extend(launch_batch(
                kernel,
                records,
                (ring, pinned, (gl, p.slot), ls, s, &p.kept),
                (
                    &mut cells_dev,
                    &part(&squares, 0, n_dens * rows * n2),
                    (rows, n_dens),
                    &mut part_mut(acc, 0, n_dens * len),
                ),
            )?);
            stage
        } else {
            // Both kernels are linear in Γ: one pass over Γᴶ + Γᴷ.
            exchange_terms(gpu, &mut gamma, 0.0, 0..stores.len())?;
            let beta = if stores.is_empty() { 0.0 } else { 1.0 };
            coulomb_term(gpu, &mut gamma, beta, pairs_of(0))?;
            stage.end([gpu.stream()])?;
            // The launches read Γ: the ring stream forked behind it.
            let stage = scope!(trace, "launches");
            ring.fork_from(gpu.stream())?;
            uploads.extend(launch_batch(
                kernel,
                records,
                (ring, pinned, (gl, p.slot), ls, s, &p.kept),
                (
                    &mut cells_dev,
                    &part(&squares, 0, rows * n2),
                    (rows, 1),
                    &mut part_mut(acc, 0, len),
                ),
            )?);
            stage
        };
        // The batch's cells and rows of c home: every copy into the room
        // has run, so the next batch may write it.
        let c_host = ring_wait!(c_up)?;
        for flight in uploads {
            drop(ring_wait!(flight)?);
        }
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        h_ab = Some(c_host);
        stage.end([gpu.stream(), up])?;
    }
    Ok(())
}

/// What every batch's launches read: the dimensions, the orbital and aux
/// bases, the bra records, and the aux records with each aux shell's
/// record prefix, first function and atom.
type Records<'r, 'a> = (
    &'r EriDims,
    (&'r BasisSet, &'r BasisSet),
    &'r BraRecords<'a>,
    (&'r DeviceScratch<'a, f64>, &'r [i32], &'r [i32], &'r [i32]),
);

/// One batch's launches of `kernel` on `ring`'s stream: each launch of
/// `ls`, largest kernel stack first, a class's kept pairs against the
/// batch's aux shells `shells` of one momentum, adding its sum over the batch's `rows` of `gamma` into
/// `acc`, for each of `n_dens` densities (the gradient's and the
/// Hessian's past one):
/// `gamma`'s slabs of `rows × n_ao²` into `acc`'s of [`Kernel::len`]. Each launch's cells are cut into sub-cells at the kernel's
/// target ([`Split`], `docs/gpu_layer.md`, "Deep contractions"), and made
/// as kernel launches of at most `slot` sub-cells each, one after the
/// other on the stream: each written into the pinned staging (`gl`'s
/// `h_cells`) once the one before it has gone up, and uploaded by the
/// binding into `cells`. The kernels add, so a cell's sub-cells, in any
/// launches, sum to it. Returns the upload still in flight.
#[expect(clippy::type_complexity, reason = "a private helper's inputs, grouped")]
fn launch_batch<'s>(
    kernel: Kernel,
    (d, (basis, aux), bra, (aux_dev, aux_rec, aux_sph, aux_atom)): Records<'_, '_>,
    (ring, pinned, (gl, slot), ls, shells, kept): (
        &'s ForkStream,
        &mut PinnedBuf<u8>,
        (&GradientLayout, usize),
        &[(usize, i32, usize)],
        &Range<usize>,
        &[Vec<[i32; 6]>],
    ),
    (cells, gamma, (rows, n_dens), acc): (
        &mut DeviceTenant<i32>,
        &Part<'_, f64>,
        (usize, usize),
        &mut PartMut<'_, f64>,
    ),
) -> Result<Option<Pending<'s, PinnedTenant<i32>>>> {
    let p0 = blas_extent("aux_funcs(aux, shells).start", aux_funcs(aux, shells).start)?;
    let n_atom = basis.natoms() as usize;
    let mut flight: Option<Pending<'s, PinnedTenant<i32>>> = None;
    let physical = ring.stream().physical();
    let mut order = (ls.iter())
        .map(|&(c, lp, _)| {
            let class = &d.classes[c];
            let stack = kernel.stack(physical, (class.la, class.lb, lp), n_dens)?;
            Ok((stack, c, lp))
        })
        .collect::<Result<Vec<_>>>()?;
    order.sort_by_key(|&(stack, ..)| std::cmp::Reverse(stack));
    for (_, c, lp) in order {
        let class = &d.classes[c];
        let of_l: Vec<usize> = shells
            .clone()
            .filter(|&s| aux.shells()[s].angular_momentum() == lp)
            .collect();
        let n_bra = |p: &[i32; 6]| usize::try_from(p[1] - p[0]).unwrap_or(0);
        let n_aux = |s: usize| usize::try_from(aux_rec[s + 1] - aux_rec[s]).unwrap_or(0);
        let work = kept[c].iter().map(n_bra).sum::<usize>()
            * of_l.iter().map(|&s| n_aux(s)).sum::<usize>();
        let split = Split::over(work, kernel.target());
        let mut left: usize = (kept[c].iter())
            .map(|p| {
                of_l.iter()
                    .map(|&s| split.count(n_bra(p), n_aux(s)))
                    .sum::<usize>()
            })
            .sum();
        let mut sub = CellRun::new(&kept[c], &of_l, (aux_rec, aux_sph, aux_atom, p0), split);
        while left > 0 {
            let n_cell = left.min(slot);
            left -= n_cell;
            // The staging is written once its last upload has run.
            if let Some(up) = flight.take() {
                drop(ring_wait!(up)?);
            }
            let cells_scope = scope!(trace, "cells");
            let mut h = pinned.tenant(&gl.p.span::<i32>(gl.h_cells, GRADIENT_CELL_FIELDS * n_cell));
            sub.write(&mut h, n_cell);
            drop(cells_scope);
            let class_l = (class.la, class.lb, lp);
            let dims = (d.n_ao, rows, n_atom);
            let (n_rec, rec, n_aux_rec) = (class.n_rec, &bra.rec_f[c], d.n_aux_prim);
            let stream = ring.stream();
            flight = Some(match kernel {
                Kernel::Gradient => three_center_gradient_class(
                    stream,
                    class_l,
                    n_rec,
                    rec,
                    n_aux_rec,
                    aux_dev,
                    n_cell,
                    h,
                    cells,
                    (dims.0, dims.1, dims.2, n_dens),
                    gamma,
                    acc,
                )?,
                Kernel::Hessian => three_center_hessian_class(
                    stream,
                    class_l,
                    n_rec,
                    rec,
                    n_aux_rec,
                    aux_dev,
                    n_cell,
                    h,
                    cells,
                    (dims.0, dims.1, dims.2, n_dens),
                    gamma,
                    acc,
                )?,
                Kernel::Cubic => three_center_cubic_class(
                    stream, class_l, n_rec, rec, n_aux_rec, aux_dev, n_cell, h, cells, dims, gamma,
                    acc,
                )?,
            });
        }
    }
    Ok(flight)
}

/// One launch's sub-cells in order, pair by pair, shell by shell, each
/// cell's sub-cells by [`Split::cut`], written a kernel launch's worth at
/// a time into the staging's ten field columns. A pair none of whose
/// cells is cut is one run over the launch's aux shells, written a field
/// at a time as fills of the pair's fields and copies of the shells': the
/// host's write was most of an A100's pass two (`docs/gradient.md`, "What
/// the landed pass measures").
struct CellRun<'a> {
    /// The class's kept pairs: record range, spherical offsets, atoms.
    pairs: &'a [[i32; 6]],
    /// The launch's aux shells' fields, a column each: first and last
    /// record, spherical offset in the batch, atom.
    shells: [Vec<i32>; 4],
    /// The most aux records of any of the launch's shells.
    most_aux: usize,
    split: Split,
    /// The next sub-cell: its pair and its place in the pair's run.
    pair: usize,
    at: usize,
    /// The current pair's sub-cells, when its cells are cut.
    cut: Vec<[i32; GRADIENT_CELL_FIELDS]>,
}

impl<'a> CellRun<'a> {
    /// The sub-cells of `pairs` against the aux shells `of_l`, each
    /// shell's fields read from the aux records' prefix, spherical offset
    /// (less the batch's first function `p0`) and atom.
    fn new(
        pairs: &'a [[i32; 6]],
        of_l: &[usize],
        (aux_rec, aux_sph, aux_atom, p0): (&[i32], &[i32], &[i32], i32),
        split: Split,
    ) -> Self {
        let shells = [
            of_l.iter().map(|&s| aux_rec[s]).collect(),
            of_l.iter().map(|&s| aux_rec[s + 1]).collect(),
            of_l.iter().map(|&s| aux_sph[s] - p0).collect(),
            of_l.iter().map(|&s| aux_atom[s]).collect(),
        ];
        let most_aux = (of_l.iter())
            .map(|&s| usize::try_from(aux_rec[s + 1] - aux_rec[s]).unwrap_or(0))
            .max()
            .unwrap_or(0);
        CellRun {
            pairs,
            shells,
            most_aux,
            split,
            pair: 0,
            at: 0,
            cut: Vec::new(),
        }
    }

    /// The next `n_cell` sub-cells into `h`, field `f` of the `k`-th at
    /// `f n_cell + k`.
    ///
    /// # Panics
    ///
    /// If `h` is shorter than ten fields of `n_cell`, or fewer than
    /// `n_cell` sub-cells are left.
    fn write(&mut self, h: &mut [i32], n_cell: usize) {
        let n_s = self.shells[0].len();
        let mut k = 0;
        while k < n_cell {
            let pair = self.pairs[self.pair];
            let n_bra = usize::try_from(pair[1] - pair[0]).unwrap_or(0);
            // A cell is whole when its record products are at most the
            // split's, so a pair is when its widest aux shell's is.
            let len = if self.split.count(n_bra, self.most_aux) == 1 {
                let len = (n_s - self.at).min(n_cell - k);
                let run = self.at..self.at + len;
                let [first, last, sph, atom] = &self.shells;
                for (f, fill) in [(0, pair[0]), (1, pair[1]), (4, pair[2]), (5, pair[3])]
                    .into_iter()
                    .chain([(7, pair[4]), (8, pair[5])])
                {
                    h[f * n_cell + k..][..len].fill(fill);
                }
                for (f, column) in [(2, first), (3, last), (6, sph), (9, atom)] {
                    h[f * n_cell + k..][..len].copy_from_slice(&column[run.clone()]);
                }
                if self.at + len == n_s {
                    (self.pair, self.at) = (self.pair + 1, 0);
                } else {
                    self.at += len;
                }
                len
            } else {
                if self.at == 0 {
                    self.cut_pair(pair);
                }
                let len = (self.cut.len() - self.at).min(n_cell - k);
                for (i, fields) in self.cut[self.at..][..len].iter().enumerate() {
                    for (f, &v) in fields.iter().enumerate() {
                        h[f * n_cell + k + i] = v;
                    }
                }
                if self.at + len == self.cut.len() {
                    (self.pair, self.at) = (self.pair + 1, 0);
                } else {
                    self.at += len;
                }
                len
            };
            k += len;
        }
    }

    /// Every sub-cell of `pair`, shell by shell, into `self.cut`.
    fn cut_pair(&mut self, pair: [i32; 6]) {
        let [first, last, sph, atom] = &self.shells;
        self.cut.clear();
        for j in 0..first.len() {
            for (b, a) in self.split.cut(pair[0]..pair[1], first[j]..last[j]) {
                self.cut.push([
                    b.start, b.end, a.start, a.end, pair[2], pair[3], sph[j], pair[4], pair[5],
                    atom[j],
                ]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    //! The pass over a caller's store against its ERI buffer and its
    //! scratch, and the plan's refusal (host arithmetic, no device).
    #![expect(clippy::cast_sign_loss, reason = "test sizes are literals")]

    use fb_core::error_handling::ErrorKind;

    use super::*;

    /// Water's dimensions and aux basis in cc-pVDZ with cc-pVDZ-JKFIT.
    fn water() -> (EriDims, BasisSet) {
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
        (EriDims::count(&basis, Some(&aux)), aux)
    }

    /// The dry plan's bytes at k = `n_mo`, water's five occupied orbitals
    /// against its 24, on one GPU and on two.
    ///
    /// - At k = `n_occ`, one Coulomb pair and one GPU the least is the
    ///   DF-RHF pass's layout at a batch of one aux shell, to the byte:
    ///   the same regions.
    /// - At k = `n_mo` a batch of r rows, the widest aux shell's, takes
    ///   `r n_occ (k − n_occ)` doubles more of the buffer and of its
    ///   staging, the store's rows, and nothing else moves: Y is `r n_ao
    ///   n_occ` at either k. To a region's 64-byte boundary.
    /// - On two GPUs the buffer also holds a copy of each pair's density
    ///   and of the two factors, and the staging the longest of them.
    /// - The scratch is the DF-RHF pass's less `Wᴷ`, `n_aux²` of each
    ///   kind, plus a fitted vector a pair past the first and accumulators
    ///   for a launch's densities; no k is in it.
    /// - A plan at the least limit is taken, one with the key unset too,
    ///   and one a byte under it is refused `Unsupported`, naming `[eri]
    ///   mem_per_gpu`, its value and the bytes the least takes.
    #[test]
    fn the_stores_least_at_every_orbital_is_the_hf_batch_and_its_wider_rows() {
        let (d, aux) = &water();
        let (n, q, o) = (d.n_ao, d.n_aux, 5);
        let kept: Vec<usize> = d.classes.iter().map(|c| c.n_pair).collect();
        let rows = batch_rows(aux, 1);
        assert_eq!((n, rows), (24, 7), "water's orbitals and widest aux shell");
        let hf = batch_layout(d, aux, &kept, (&square(&[o]), &[], 1), (1, 1));
        let at = |k, pairs, gpus| EriManager::three_center_least(d, aux, (o, k), pairs, gpus);
        assert_eq!(at(o, 1, 1), (hf.r.bytes(), hf.p.bytes()));
        let more = 8 * rows * o * (n - o);
        for (kind, narrow, wide) in [
            ("device", at(o, 2, 1).0, at(n, 2, 1).0),
            ("pinned", at(o, 2, 1).1, at(n, 2, 1).1),
        ] {
            assert!(
                wide.abs_diff(narrow + more) < 64,
                "{kind}: {wide} bytes at k = n_mo against {narrow} and {more} more"
            );
        }
        // Two densities and the two factors on a GPU past gpu0, each at
        // its 64-byte boundary; the staging holds the longest, a density.
        let copies = 8 * (2 * n * n + n * o + n * n);
        let (one, two) = (at(n, 2, 1), at(n, 2, 2));
        assert!(two.0.abs_diff(one.0 + copies) < 4 * 64);
        assert!(two.1.abs_diff(one.1 + 8 * n * n) < 64);

        let n_atom = aux.natoms() as usize;
        let hf = EriManager::gradient_scratch(d, n_atom);
        let one = EriManager::three_center_scratch(d, n_atom, 1, (0, 0));
        let two = EriManager::three_center_scratch(d, n_atom, 2, (0, 0));
        // Past the fit's scratch, a step's region of both: the fit's
        // bytes to their 64-byte boundary, then the pass's as they are.
        let fit = EriManager::fit_scratch(d, (0, 0));
        let both = EriManager::three_center_scratch(d, n_atom, 2, fit);
        assert_eq!(fit, (8 * q * q, 8 * q * q));
        assert_eq!(
            both,
            (
                two.0 + fit.0.next_multiple_of(64),
                two.1 + fit.1.next_multiple_of(64)
            )
        );
        assert_eq!((q * q) % 8, 0, "Wᴷ ends at a 64-byte boundary");
        // The accumulators hold a launch's densities' terms, the DF-RHF
        // pass's one.
        let acc = 8 * 6 * n_atom * (MAX_DENSITIES - 1);
        assert!((hf.0 + acc).abs_diff(one.0 + 8 * q * q) < 64);
        assert!((hf.1 + acc).abs_diff(one.1 + 8 * q * q) < 64);
        assert!(two.0.abs_diff(one.0 + 8 * q) < 64 && two.1.abs_diff(one.1 + 8 * q) < 64);

        let least = at(n, 2, 1).0 as u64;
        let plan = |limit| EriManager::three_center_fits(d, aux, (o, n), 2, 1, limit);
        assert!(plan(Some(least)).is_ok() && plan(None).is_ok());
        let refused = plan(Some(least - 1)).unwrap_err();
        assert_eq!(refused.kind, ErrorKind::Unsupported);
        let said = refused.to_string();
        for part in [
            "[eri] mem_per_gpu".to_owned(),
            (least - 1).to_string(),
            least.to_string(),
        ] {
            assert!(said.contains(&part), "{said}: no {part}");
        }
    }

    /// A launch's sub-cells as [`CellRun`] writes them, a kernel launch of
    /// `slot` at a time, are the cells pair by pair and shell by shell,
    /// each cut by [`Split::cut`]: the order, the ten fields and the
    /// columns of the staging, with pairs whole and cut and runs ended
    /// inside a pair.
    #[test]
    fn a_launchs_cells_are_written_in_order_a_slot_at_a_time() {
        // Bra records [lo, hi), offsets, atoms; aux shells of 2 to 40 records.
        let pairs: Vec<[i32; 6]> = (0..9)
            .map(|i| [10 * i, 10 * i + 1 + 7 * (i % 4), 3 * i, 5 * i, i % 3, i % 2])
            .collect();
        let aux_rec = [0, 2, 5, 45, 49, 60, 61, 63];
        let aux_sph = [7, 9, 12, 20, 29, 40, 41];
        let aux_atom = [0, 0, 1, 1, 2, 2, 3];
        let of_l = [1usize, 2, 4, 6];
        let p0 = 7;
        let work = pairs.iter().map(|p| (p[1] - p[0]) as usize).sum::<usize>()
            * of_l
                .iter()
                .map(|&s| (aux_rec[s + 1] - aux_rec[s]) as usize)
                .sum::<usize>();
        for target in [1, 3, 40, 100_000] {
            let split = Split::over(work, target);
            let want: Vec<[i32; GRADIENT_CELL_FIELDS]> = (pairs.iter())
                .flat_map(|pair| {
                    of_l.iter().flat_map(move |&s| {
                        (split.cut(pair[0]..pair[1], aux_rec[s]..aux_rec[s + 1])).map(
                            move |(b, a)| {
                                [
                                    b.start,
                                    b.end,
                                    a.start,
                                    a.end,
                                    pair[2],
                                    pair[3],
                                    aux_sph[s] - p0,
                                    pair[4],
                                    pair[5],
                                    aux_atom[s],
                                ]
                            },
                        )
                    })
                })
                .collect();
            for slot in [1, 3, 4, 7, want.len()] {
                let mut run =
                    CellRun::new(&pairs, &of_l, (&aux_rec, &aux_sph, &aux_atom, p0), split);
                let mut got = Vec::new();
                let mut left = want.len();
                while left > 0 {
                    let n_cell = left.min(slot);
                    left -= n_cell;
                    let mut h: Vec<i32> =
                        std::iter::repeat_n(-1, GRADIENT_CELL_FIELDS * n_cell).collect();
                    run.write(&mut h, n_cell);
                    got.extend((0..n_cell).map(|k| std::array::from_fn(|f| h[f * n_cell + k])));
                }
                assert_eq!(got, want, "target {target}, slot {slot}");
            }
        }
    }
}
