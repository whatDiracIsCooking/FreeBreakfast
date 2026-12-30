//! Cuts a three-center pass before it runs: the kernels' reach, the aux
//! batches, the layouts and the [`Plan`] every GPU reads.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::{Span, widest_in};
use fb_core_gpu::device::DeviceSlice;
use fb_integrals_sys::{
    FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM, FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM,
};

use super::second_pass::Kernel;
use super::{GRADIENT_CELL_FIELDS, MAX_DENSITIES};
use crate::df_eri::layout::{
    Regions, ScratchLayout, jk_layout, ring_layout, scratch_layout, scratch_layout_past, share,
};
use crate::df_eri::manager::{GpuState, batch_widths, sized};
use crate::df_eri::split::{histogram, sub_cells};
use crate::df_eri::{DEFAULT_MEM_PER_GPU, EriDims, EriManager, for_each_pair};
use crate::records::{BraRecords, class_of};

/// The orbital basis and the aux basis of a pass.
#[derive(Clone, Copy)]
pub struct Bases<'a> {
    /// The orbital basis.
    pub basis: &'a BasisSet,
    /// The aux basis that fits it.
    pub aux: &'a BasisSet,
}

impl<'a> Bases<'a> {
    /// `basis` fitted by `aux`.
    #[must_use]
    pub const fn new(basis: &'a BasisSet, aux: &'a BasisSet) -> Self {
        Self { basis, aux }
    }
}

impl<'a> From<(&'a BasisSet, &'a BasisSet)> for Bases<'a> {
    fn from((basis, aux): (&'a BasisSet, &'a BasisSet)) -> Self {
        Self { basis, aux }
    }
}

/// A count for each of a pass's two kinds of aux batch: the batches'
/// widths in rows of B, or the most rows of a batch at those widths.
#[derive(Clone, Copy)]
pub(super) struct Widths {
    /// Of a batch that streams rows of B from its host copy, the rows its
    /// packed staging holds.
    pub(super) staged: usize,
    /// Of a batch that streams none, never fewer.
    pub(super) wide: usize,
}

/// What a row of a batch takes of the ERI buffer past its staging.
#[derive(Clone, Copy)]
struct Row {
    /// Its elements over every store, a factor's `k²` occupied pairs or
    /// a caller's store's `n_occ k`.
    pairs: usize,
    /// The widest left factor's columns: Y is a row's `n_ao` by them.
    kmax: usize,
    /// The densities a batch's Γ holds.
    dens: usize,
}

/// The stores a pass's batches hold rows of.
#[derive(Clone, Copy)]
pub(in crate::df_eri) struct Stores<'a> {
    /// Each store's left and right columns, a factor's `(k, k)`.
    pub(in crate::df_eri) shapes: &'a [(usize, usize)],
    /// The lengths a GPU past gpu0 holds copies of, none on one GPU.
    pub(in crate::df_eri) copies: &'a [usize],
    pub(in crate::df_eri) n_gpus: usize,
    /// The densities a launch takes, each its own Γ.
    pub(in crate::df_eri) dens: usize,
}

/// Bytes of one GPU's ERI buffer and of its pinned staging.
#[derive(Clone, Copy)]
pub(in crate::df_eri) struct Space {
    pub(in crate::df_eri) buffer: usize,
    pub(in crate::df_eri) pinned: usize,
}

impl Space {
    /// The whole of `st`'s ERI buffer and of its staging.
    pub(in crate::df_eri) fn of(st: &GpuState) -> Self {
        Self {
            buffer: st.buf.len(),
            pinned: st.pinned.len(),
        }
    }
}

/// A caller's store's left and right columns, `n_occ` and `k`.
#[derive(Clone, Copy)]
pub struct Columns {
    /// The left factor's, the store's `n_occ`.
    pub left: usize,
    /// The right factor's, the store's `k`.
    pub right: usize,
}

impl Columns {
    /// A store of `left` by `right` orbitals.
    #[must_use]
    pub const fn new(left: usize, right: usize) -> Self {
        Self { left, right }
    }
}

/// The one store of the Hessian's or the cubic's explicit pass.
#[derive(Clone, Copy)]
pub(in crate::df_eri) struct OneStore {
    pub(in crate::df_eri) shape: Columns,
    /// Its Coulomb pairs.
    pub(in crate::df_eri) pairs: usize,
    pub(in crate::df_eri) n_gpus: usize,
}

/// How a cut lays its terms and its batches.
#[derive(Clone, Copy)]
pub(in crate::df_eri) struct CutOptions {
    /// Whether Coulomb's and exchange's terms go apart.
    pub(in crate::df_eri) split: bool,
    /// Whether the batches that stream no row of B take a width of
    /// their own, past [`EriManager::jk_width`].
    pub(in crate::df_eri) past_jk: bool,
}

/// The pass's resident scratch on gpu0, in the caller's lease: the
/// records the build's scratch holds (`scratch_layout`), then the fit's
/// whole-aux arrays and the accumulators, each with its host end.
pub(super) struct GradientScratch {
    pub(super) base: ScratchLayout,
    pub(super) wk: Span<f64>,
    pub(super) d: Span<f64>,
    pub(super) g: Span<f64>,
    pub(super) h_wk: Span<f64>,
    pub(super) h_d: Span<f64>,
    pub(super) h_g: Span<f64>,
}

pub(super) fn gradient_scratch(d: &EriDims, n_atom: usize) -> GradientScratch {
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
pub(in crate::df_eri) fn aux_funcs(aux: &BasisSet, shells: &Range<usize>) -> Range<usize> {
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
pub(in crate::df_eri) fn launches(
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
pub(in crate::df_eri) struct GradientLayout {
    pub(super) r: Regions,
    pub(super) p: Regions,
    pub(super) weights: usize,
    pub(super) tables: usize,
    pub(super) staging: usize,
    pub(super) squares: usize,
    pub(super) xy: usize,
    pub(super) ab: usize,
    pub(super) cells: usize,
    /// D's copy, then each factor's, each with its length: none on one GPU.
    pub(super) copies: Vec<(usize, usize)>,
    pub(super) h_tables: usize,
    pub(super) h_packed: usize,
    pub(super) h_ab: usize,
    pub(super) h_cells: usize,
    /// The copies' host end, the longest copy's length.
    pub(super) h_copy: Option<usize>,
}

/// The layout at `rows.staged` rows of B's packed staging and batches of
/// `rows.wide` rows, never fewer, each row taking `row` of the buffer, a
/// launch's `cells` cells; with `copies` the lengths of each density and
/// factor on a GPU past gpu0, empty on one GPU. A row of a batch takes
/// `n_ao² + n_ao k + pairs` doubles of the buffer and `pairs` of its
/// staging, and a staged row `n_col` more of each.
fn gradient_layout(
    d: &EriDims,
    rows: Widths,
    row: Row,
    cells: usize,
    copies: &[usize],
) -> GradientLayout {
    let (staged, rows) = (rows.staged, rows.wide);
    let (pairs, k, dens) = (row.pairs, row.kmax, row.dens);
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
pub(in crate::df_eri) struct Plan<'p> {
    pub(in crate::df_eri) d: &'p EriDims,
    pub(in crate::df_eri) bases: Bases<'p>,
    pub(in crate::df_eri) gl: GradientLayout,
    /// The aux batch width of the second pass, in rows of B, and the aux
    /// batches, whole aux shells, and each batch's launches.
    pub(in crate::df_eri) width: usize,
    pub(in crate::df_eri) batches: Vec<Range<usize>>,
    pub(super) launches: Vec<Vec<(usize, i32, usize)>>,
    /// The cells one kernel launch holds: a launch of more sub-cells is
    /// made as several.
    pub(super) slot: usize,
    /// Each class's kept pairs: record range, spherical offsets, atoms.
    pub(super) kept: Vec<Vec<[i32; 6]>>,
    pub(in crate::df_eri) aux_atom: Vec<i32>,
    /// Each store's left and right columns `(n_l, k)`, a factor's `(k, k)`,
    /// its first element of a row's `Σ n_l k`, that sum, and the widest
    /// left factor.
    pub(super) shapes: Vec<(usize, usize)>,
    pub(super) at_pair: Vec<usize>,
    pub(super) all_pairs: usize,
    pub(super) kmax: usize,
    /// The most rows of a batch that streams rows of B, the rows its
    /// packed staging holds, which cut the fit's column chunks too; and
    /// the most of a batch that streams none, never fewer.
    pub(super) rows_max: usize,
    pub(super) rows_wide: usize,
    /// Whether Coulomb's and exchange's terms go apart, into the two halves
    /// of the accumulator.
    pub(in crate::df_eri) split: bool,
    /// The densities a batch's Γ holds, each store its own with every
    /// Coulomb pair added, and a launch takes (`ssgeri3`'s several-density
    /// form): 1 is one Γ over every store and pair.
    pub(in crate::df_eri) dens: usize,
    /// The Coulomb pairs each density takes, its own run of them in
    /// order, past one density: 0 adds every pair to every density.
    pub(in crate::df_eri) pairs_a_density: usize,
}

/// The most rows of an aux batch at a width of `w` rows: `w`, or the
/// widest aux shell's where that is more.
pub(super) fn batch_rows(aux: &BasisSet, w: usize) -> usize {
    (aux_batches(aux, w).iter())
        .map(|b| aux_funcs(aux, b).len())
        .max()
        .unwrap_or(0)
}

/// Whether a gradient pass's batches at a width of `widths.wide` rows,
/// the staging for B's rows at a width of `widths.staged`, fit `room`,
/// with `kept` the kept pairs of each class, over `stores`.
fn batch_fits(
    d: &EriDims,
    aux: &BasisSet,
    kept: &[usize],
    stores: Stores<'_>,
    room: Space,
    widths: Widths,
) -> bool {
    let l = batch_layout(d, aux, kept, stores, widths);
    l.r.bytes() <= room.buffer && l.p.bytes() <= room.pinned
}

/// The layout of a pass's batches at a width of `widths.wide` rows and a
/// staging for B's rows at a width of `widths.staged`, as [`batch_fits`]
/// asks of it.
pub(super) fn batch_layout(
    d: &EriDims,
    aux: &BasisSet,
    kept: &[usize],
    stores: Stores<'_>,
    widths: Widths,
) -> GradientLayout {
    let Stores {
        shapes,
        copies,
        dens,
        ..
    } = stores;
    let pairs: usize = shapes.iter().map(|(l, k)| l * k).sum();
    let kmax = shapes.iter().map(|s| s.0).max().unwrap_or(0);
    let cells = (aux_batches(aux, widths.wide).iter())
        .flat_map(|b| launches(aux, kept, b))
        .map(|l| l.2)
        .max()
        .unwrap_or(0);
    let rows = Widths {
        staged: batch_rows(aux, widths.staged),
        wide: batch_rows(aux, widths.wide),
    };
    gradient_layout(d, rows, Row { pairs, kmax, dens }, cells, copies)
}

/// The lengths a GPU past gpu0 holds copies of on `n_gpus` GPUs, D's
/// `n_ao²` then each factor's `n_ao × k`: none on one GPU.
pub(super) fn copy_lens(n_ao: usize, ks: &[usize], n_gpus: usize) -> Vec<usize> {
    if n_gpus > 1 {
        std::iter::once(n_ao * n_ao)
            .chain(ks.iter().map(|k| n_ao * k))
            .collect()
    } else {
        Vec::new()
    }
}

/// Each exchange factor's shape as a store's, `(k, k)`.
pub(super) fn square(ks: &[usize]) -> Vec<(usize, usize)> {
    ks.iter().map(|&k| (k, k)).collect()
}

/// The lengths a GPU past gpu0 holds copies of in a pass over a caller's
/// store on `n_gpus` GPUs: each Coulomb pair's density, `n_ao²`, then the
/// left factor, `n_ao × n_occ`, and the right one, `n_ao × k`; none on one
/// GPU.
pub(super) fn store_copy_lens(
    n_ao: usize,
    shape: Columns,
    pairs: usize,
    n_gpus: usize,
) -> Vec<usize> {
    if n_gpus > 1 {
        (std::iter::repeat_n(n_ao * n_ao, pairs))
            .chain([n_ao * shape.left, n_ao * shape.right])
            .collect()
    } else {
        Vec::new()
    }
}

/// The spans of a pass over a caller's store in the caller's scratch, on
/// each GPU, past its first `past` bytes, `(device, pinned)`, another
/// tenant's: the records the build's scratch holds, then each Coulomb
/// pair's fitted vector and the accumulators, each with its host end.
pub(super) struct StoreScratch {
    pub(super) base: ScratchLayout,
    pub(super) d: Span<f64>,
    pub(super) g: Span<f64>,
    pub(super) h_d: Span<f64>,
    pub(super) h_g: Span<f64>,
}

pub(super) fn store_scratch(
    d: &EriDims,
    n_atom: usize,
    pairs: usize,
    past: (usize, usize),
) -> StoreScratch {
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

/// Each class's kept pairs, from gpu0's records `bra`: record range,
/// spherical offsets, atoms. Every GPU screens every pair alike.
fn kept_with_atoms(d: &EriDims, basis: &BasisSet, bra: &BraRecords<'_>) -> Vec<Vec<[i32; 6]>> {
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
    kept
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
    pub(in crate::df_eri) fn reached(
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
        let stores = Stores {
            shapes: &square(ks),
            copies: &copy_lens(d.n_ao, ks, n_gpus),
            n_gpus,
            dens: 1,
        };
        let room = Space {
            buffer: pair.r.bytes().max(jk.r.bytes()),
            pinned: pair.p.bytes().max(jk.p.bytes()),
        };
        let one = Widths { staged: 1, wide: 1 };
        batch_fits(d, aux, &kept, stores, room, one)
    }

    /// The aux batch widths of a three-center pass on `stores.n_gpus`
    /// GPUs, in rows of B; `None` when no batch of one aux shell fits
    /// `room`.
    ///
    /// - `staged`, the width of a batch that streams rows of B: the widest
    ///   whose batch, every row of it staged, fits the ERI buffer and its
    ///   pinned staging ([`batch_fits`]), never past [`Self::jk_width`].
    ///   The cap is the staging's: a J/K call's width is the widest whose
    ///   packed rows one pinned buffer of `PASS_STAGING_BYTES` holds, and a
    ///   batch's streamed rows go up through as many bytes.
    /// - `wide`, the width of a batch that streams none (pass two's,
    ///   which reads no B, and pass one's on a GPU whose whole share is
    ///   resident): with `past_jk`, the widest at or past `staged` that
    ///   fits beside the staging of `staged` rows, never past a GPU's
    ///   share of the rows; without, `staged`.
    fn gradient_batch_width(
        &self,
        d: &EriDims,
        aux: &BasisSet,
        kept: &[usize],
        stores: Stores<'_>,
        room: Space,
        past_jk: bool,
    ) -> Option<Widths> {
        let fits = |staged, wide| batch_fits(d, aux, kept, stores, room, Widths { staged, wide });
        let index = i32::MAX as usize / (d.n_ao * d.n_ao * stores.dens).max(1);
        let staged = widest_in(1, self.jk_width.min(index).max(1), |w| fits(w, w)).unwrap_or(1);
        if !fits(staged, staged) {
            return None;
        }
        if !past_jk {
            return Some(Widths {
                staged,
                wide: staged,
            });
        }
        let longest = share(d.n_aux, 0, stores.n_gpus.max(1)).len();
        let most = longest.min(index).max(staged);
        Some(Widths {
            staged,
            wide: widest_in(staged, most, |w| fits(staged, w)).unwrap_or(staged),
        })
    }

    /// The cut of the Hessian's explicit pass, from gpu0's records `bra`,
    /// over `store`, as [`Self::three_center`]'s: each class's kept pairs,
    /// the aux batch width (the widest whose batch fits `room`, never
    /// past [`Self::jk_width`]), the batches, their launches and the
    /// layout; `None` when no batch of one aux shell fits. `split` puts
    /// Coulomb's and exchange's terms apart.
    pub(in crate::df_eri) fn plan<'p>(
        &self,
        d: &'p EriDims,
        bases: Bases<'p>,
        bra: &BraRecords<'_>,
        store: OneStore,
        room: Space,
        split: bool,
    ) -> Option<Plan<'p>> {
        let OneStore {
            shape,
            pairs,
            n_gpus,
        } = store;
        let stores = Stores {
            shapes: &[(shape.left, shape.right)],
            copies: &store_copy_lens(d.n_ao, shape, pairs, n_gpus),
            n_gpus,
            dens: 1,
        };
        let options = CutOptions {
            split,
            past_jk: false,
        };
        self.cut(d, bases, bra, stores, room, options)
    }

    /// [`Self::plan`] over `stores`, several or of exchange factors; and
    /// with `options.past_jk` the batches that stream no row of B at a
    /// width of their own ([`Self::gradient_batch_width`]).
    pub(in crate::df_eri) fn cut<'p>(
        &self,
        d: &'p EriDims,
        bases: Bases<'p>,
        bra: &BraRecords<'_>,
        stores: Stores<'_>,
        room: Space,
        options: CutOptions,
    ) -> Option<Plan<'p>> {
        let Bases { basis, aux } = bases;
        let Stores {
            shapes,
            copies,
            dens,
            ..
        } = stores;
        let CutOptions { split, past_jk } = options;
        let kept = kept_with_atoms(d, basis, bra);
        let n_kept: Vec<usize> = kept.iter().map(Vec::len).collect();
        let Widths {
            staged,
            wide: width,
        } = self.gradient_batch_width(d, aux, &n_kept, stores, room, past_jk)?;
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
            let rows = Widths {
                staged: rows_max,
                wide: rows_wide,
            };
            let row = Row {
                pairs: all_pairs,
                kmax,
                dens,
            };
            gradient_layout(d, rows, row, cells, copies)
        };
        let slot = widest_in(cells_max, most, |cells| {
            let l = layout(cells);
            l.r.bytes() <= room.buffer && l.p.bytes() <= room.pinned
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
}
