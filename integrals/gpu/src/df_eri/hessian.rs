//! The Hessian's passes across every GPU: [`EriManager::hessian`], the
//! explicit pass, `Σ Γ d²(mn|P)/dR_x dR_y` at the Γ of a caller's store
//! and Coulomb pairs, the gradient's, and the cross terms over the fit,
//! Gram matrices of `L⁻¹ R^x` (`docs/hessian.md`, "The passes", items 1
//! and 2).

use std::ops::Range;
use std::sync::atomic::Ordering;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{
    DeviceBuf, DeviceScratch, Lease, LockId, ManagerId, PinnedBuf, PinnedScratch, Span,
};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, ForkStream, GpuResources, Part, part, part_mut, split_at_mut,
    wwr_blas_diag_type, wwr_blas_fill_mode, wwr_blas_operation, wwr_blas_side_mode,
};
use fb_core_gpu::flow::{Held, fan_out};
use fb_integrals_sys::{FB_THREE_CENTER_HESSIAN_MAX_DENSITIES, transpose_squares};

use super::fragments::{Fragment, broadcast, reduce};
use super::gradient::{
    Carved, CoulombPair, Kernel, Plan, ResidentScratch, Store, copies_of, copy_parts, records,
    three_center,
};
use super::jk_derivative::{
    CELL_FIELDS, Sizing, atom_blocks, block_sizes, bra_work, derivative_block, kept_pairs,
};
use super::layout::{Regions, ScratchLayout, scratch_layout_past, share, widest};
use super::manager::GpuState;
use super::{EriDims, EriManager, GPU0};
use crate::records::BraRecords;

/// The densities one `ssd2eri3` launch takes at most, the launcher's cap.
const MAX_DENSITIES: usize = FB_THREE_CENTER_HESSIAN_MAX_DENSITIES as usize;

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// Where the explicit pass ([`EriManager::hessian`]) leaves its terms, on
/// the host: the caller's slices, which the pass only writes.
pub struct HessianInto<'a> {
    /// `Σ Γ d²(mn|P)/dR_x dR_y`, `3 n_atom × 3 n_atom` at `x 3 n_atom + y`
    /// with `x = 3 A + k`, hartree/bohr²: over `Γᴶ + Γᴷ`, or over `Γᴶ`
    /// alone when `exchange` is given.
    pub three_center: &'a mut [f64],
    /// Exchange's term apart, as above: the split pass, a second
    /// `ssd2eri3` launch per class over the same cells into a second
    /// accumulator.
    pub exchange: Option<&'a mut [f64]>,
    /// The gradient's three-center term at the same Γ, `Σ Γ d(mn|P)/dR`
    /// over `Γᴶ + Γᴷ`, `n_atom × 3` at `3 A + k`, hartree/bohr: the pass
    /// again at `ssgeri3`, over the same cells. It is what the explicit
    /// term is the derivative of at fixed Γ.
    pub gradient: Option<&'a mut [f64]>,
    /// The cross terms over the fit, `(M¹, pairs, [coulomb, exchange])`:
    /// given `M¹` on gpu0, `3 n_aux²`, `∂(P|Q)/∂A_k` with A the centre of
    /// P at `k n_aux² + P + n_aux Q` (`fb_integrals_host`'s
    /// `metric_derivative_into`), and one or two pairs
    /// of a store and its partner, each a [`CrossSide`]
    /// (`EriManager::hessian`'s step 3), every side of one shape: Coulomb's
    /// `½ (t_Sᵀ t_T + t_Tᵀ t_S)` and exchange's `−Σ_ip (r_S,ipᵀ r_T,ip +
    /// r_T,ipᵀ r_S,ip)`, each summed over the pairs, in that order, each
    /// laid out as `three_center`. Two pairs are two Gram contractions over
    /// the one walk's derivative integrals: the sum of two one-pair passes
    /// in a single pass.
    #[allow(
        clippy::type_complexity,
        reason = "M¹, the pairs of sides and the two terms, spelled out"
    )]
    pub cross: Option<(Part<'a, f64>, &'a [[CrossSide<'a>; 2]], [&'a mut [f64]; 2])>,
    /// The cross terms' exchange over localized occupied pairs, distant
    /// ones dropped ([`Localized`]): given with `cross` whose store is
    /// its own partner at `k = n_occ` and whose factors are `C U`.
    pub localized: Option<Localized<'a>>,
}

/// The pairs of sides [`HessianInto::cross`] takes in one pass at most.
const MAX_PAIRS: usize = 2;

/// One side of the Hessian's cross terms ([`HessianInto::cross`]), a store
/// and its one Coulomb pair (`EriManager::hessian`'s step 3), each side of
/// one shape `n_aux × n_occ × k`. The cross terms take no scale: their
/// exchange is the closed-shell one's.
#[derive(Clone, Copy)]
pub struct CrossSide<'a> {
    /// S, fitted, `M⁻¹` times its unfitted slab, laid out as a [`Store`]'s.
    pub slab: &'a [f64],
    /// L, the left factor, `n_ao × n_occ` column-major on gpu0.
    pub left: Part<'a, f64>,
    /// R, the right factor, `n_ao × k` column-major on gpu0.
    pub right: Part<'a, f64>,
    /// `(d, D)`: D a symmetric density, `n_ao²` on gpu0, and d its own fit
    /// `M⁻¹ (P|mn) D_mn`, `n_aux` on the host.
    pub coulomb: CoulombPair<'a>,
}

impl<'a> CrossSide<'a> {
    /// The side of S, L, R and `(d, D)`, in the fields' order.
    pub const fn new(
        slab: &'a [f64],
        left: Part<'a, f64>,
        right: Part<'a, f64>,
        coulomb: CoulombPair<'a>,
    ) -> Self {
        CrossSide {
            slab,
            left,
            right,
            coulomb,
        }
    }
}

/// The cross terms' exchange over the occupied pairs of localized orbitals,
/// a batch's rows past a fitted pair norm dropped (`docs/hessian.md`,
/// "The passes", item 2). Exchange's Gram matrix `−2 Σ_ij r^xᵀ_ij r^y_ij`
/// is invariant under an orthogonal U of the occupied orbitals, as are
/// Coulomb's t, which reads only `d = 2 Σ_i c_ii` and `D = 2 C Cᵀ`; what
/// turns is the factors, `C U`, the caller's, and the store's two indices,
/// `S′_ab = Σ_ij U_ia S_ij U_jb`, formed here a batch at a time from the
/// store at C. Each batch of columns b keeps the rows a that have
/// `‖L⁻¹ (ab|P)‖ = ‖Lᵀ S′_ab‖ ≥ τ` for some b of the batch, b's own rows
/// always, gathered into a contiguous block: the factor's columns and the
/// rotated store's rows packed by the same list, a held U read through
/// it. So the rows dropped are a subset of the pairs under τ, and Y, Z,
/// `X L`, `M^x c`, the trsm and the Gram product scale with the gathered
/// rows. The orbitals' order is the caller's; sorted along the molecule,
/// a batch's rows fall in few runs, and a held U is read a run at a time.
pub struct Localized<'a> {
    /// U, `n_occ × n_occ` column-major on the host, orthogonal.
    pub rotation: &'a [f64],
    /// τ, the fitted pair norm a row is kept at; 0 keeps every row.
    pub threshold: f64,
    /// Written: the pairs `(a, b)` the exchange term was built over,
    /// summed over the batches and GPUs, `n_occ²` with nothing dropped.
    pub kept: &'a mut usize,
}

/// The explicit pass's resident scratch on each GPU, in the caller's
/// lease past another tenant's bytes: the records the build's scratch
/// holds (`scratch_layout_past`), then
/// each Coulomb pair's fitted vector for each of a launch's densities, the
/// accumulators, the Hessian's two terms for each of them and the
/// gradient's two, and the cross terms' two Gram matrices,
/// each with its host end, and their Coulomb vectors, the store's and the
/// partner's, summed over the GPUs (read on gpu0 alone).
struct HessianScratch {
    base: ScratchLayout,
    dv: Span<f64>,
    h: Span<f64>,
    g: Span<f64>,
    gram: Span<f64>,
    t: Span<f64>,
    h_dv: Span<f64>,
    h_h: Span<f64>,
    h_g: Span<f64>,
    h_gram: Span<f64>,
}

fn hessian_scratch(
    d: &EriDims,
    n_atom: usize,
    pairs: usize,
    past: (usize, usize),
) -> HessianScratch {
    let mut base = scratch_layout_past(d, past);
    let q = d.n_aux;
    let (hl, gl) = (
        2 * Kernel::Hessian.len(n_atom),
        2 * Kernel::Gradient.len(n_atom),
    );
    let (dv, h, g, gram, t) = (
        base.device.span(pairs * q * MAX_DENSITIES),
        base.device.span(hl * MAX_DENSITIES),
        base.device.span(gl),
        base.device.span(hl),
        base.device.span(2 * 3 * n_atom * q),
    );
    let (h_dv, h_h, h_g, h_gram) = (
        base.pinned.span(pairs * q * MAX_DENSITIES),
        base.pinned.span(hl * MAX_DENSITIES),
        base.pinned.span(gl),
        base.pinned.span(hl),
    );
    HessianScratch {
        base,
        dv,
        h,
        g,
        gram,
        t,
        h_dv,
        h_h,
        h_g,
        h_gram,
    }
}

/// One GPU's part of the explicit pass: its records, formed once on its
/// stream, and its tenants of the caller's scratch, carved by the first
/// pass.
pub(super) struct OnGpu<'s> {
    /// The Coulomb pairs a density takes, the count the tenants were
    /// carved at.
    pairs: usize,
    bra: BraRecords<'s>,
    aux_dev: DeviceScratch<'s, f64>,
    aux_rec: Vec<i32>,
    aux_sph: Vec<i32>,
    dv: DeviceScratch<'s, f64>,
    h: DeviceScratch<'s, f64>,
    g: DeviceScratch<'s, f64>,
    gram: DeviceScratch<'s, f64>,
    t: DeviceScratch<'s, f64>,
    h_dv: Option<PinnedScratch<'s, f64>>,
    h_h: Option<PinnedScratch<'s, f64>>,
    h_g: Option<PinnedScratch<'s, f64>>,
    h_gram: Option<PinnedScratch<'s, f64>>,
}

impl<'s> OnGpu<'s> {
    /// GPU `g`'s records, on its stream, and its tenants, in `scratch`'s
    /// regions of `g` past `past`, at `pairs` Coulomb pairs.
    fn carve(
        d: &EriDims,
        bases: (&BasisSet, &BasisSet),
        threshold: f64,
        gpu: &GpuResources,
        (scratch, past): (&'s Lease<'_>, (usize, usize)),
        pairs: usize,
    ) -> fb_core::error_handling::Result<Self> {
        let g = gpu.gpu();
        let sl = hessian_scratch(d, bases.0.natoms() as usize, pairs, past);
        let (bra, (aux_dev, aux_rec, aux_sph)) =
            records(d, bases, threshold, gpu, scratch, sl.base)?;
        Ok(OnGpu {
            pairs,
            bra,
            aux_dev,
            aux_rec,
            aux_sph,
            dv: scratch.device(g, sl.dv),
            h: scratch.device(g, sl.h),
            g: scratch.device(g, sl.g),
            gram: scratch.device(g, sl.gram),
            t: scratch.device(g, sl.t),
            h_dv: Some(scratch.pinned(g, sl.h_dv)),
            h_h: Some(scratch.pinned(g, sl.h_h)),
            h_g: Some(scratch.pinned(g, sl.h_g)),
            h_gram: Some(scratch.pinned(g, sl.h_gram)),
        })
    }

    /// A pass's start on GPU `gpu`: its accumulators zeroed, and each of
    /// `coulomb`'s fitted vectors, `n_aux` each, in the host end they go
    /// up from: the carved count of pairs for each of up to
    /// `MAX_DENSITIES` densities.
    ///
    /// # Panics
    /// If the tenants were carved at another count of Coulomb pairs.
    fn prepare(&mut self, gpu: &GpuResources, coulomb: &[CoulombPair<'_>], q: usize) -> Status {
        let pairs = self.pairs;
        let h_dv = self
            .h_dv
            .as_mut()
            .expect("the fitted vectors' host end is home");
        assert!(
            coulomb.len().is_multiple_of(pairs) && coulomb.len() <= pairs * MAX_DENSITIES,
            "the resident scratch was carved by a pass at another count of Coulomb pairs"
        );
        for (to, (from, _)) in h_dv.chunks_mut(q).zip(coulomb) {
            to.copy_from_slice(from);
        }
        gpu.stream().zero(&mut self.h)?;
        gpu.stream().zero(&mut self.g)
    }
}

impl EriManager {
    /// The bytes of a step's scratch on each GPU, `(device, pinned)`, that
    /// ends with the explicit pass's resident scratch, for a molecule of
    /// `n_atom` atoms and `pairs` Coulomb pairs: what the caller's
    /// `mem_budget` declares on every GPU of the run, and hands
    /// [`Self::hessian`] a [`ResidentScratch`] of at the same `past`, the
    /// `(device, pinned)` bytes at the start of the region that are
    /// another tenant's (`(0, 0)` with none; a step that fits too lays
    /// [`Self::fit_scratch`]'s first), as [`Self::three_center_scratch`]
    /// takes it. The first pass carves it and every later one reuses it.
    /// It holds the bra and aux records
    /// (the build's scratch, formed again), each pair's fitted vector and
    /// the accumulators, `2 (3 n_atom)²`, for each of the densities an
    /// `ssd2eri3` launch takes (`FB_THREE_CENTER_HESSIAN_MAX_DENSITIES`,
    /// which [`Self::hessian_run`] shares a launch
    /// among), the gradient's `6 n_atom`, and the cross terms'
    /// Gram matrices, `2 (3 n_atom)²`, each with its host end, and their
    /// Coulomb vectors summed, the store's and the partner's, `2 · 3 n_atom
    /// n_aux`: nothing that grows with the store's k columns, whose rows
    /// are tenants of the ERI buffer, as [`Self::three_center_scratch`]'s
    /// are.
    #[must_use]
    pub fn hessian_scratch(
        dims: &EriDims,
        n_atom: usize,
        pairs: usize,
        past: (usize, usize),
    ) -> (usize, usize) {
        let s = hessian_scratch(dims, n_atom, pairs, past);
        (s.base.device.bytes(), s.base.pinned.bytes())
    }

    /// The `(device, pinned)` bytes of [`Self::hessian`]'s cross terms at
    /// `columns` store columns a batch, a store of `n_occ` left columns
    /// that is its own partner, the atoms of `aux` and every shell pair of
    /// `dims` kept: what a plan that asks for them hands [`Self::new`] as
    /// its `least`, so the ERI buffer and its staging hold them. One column
    /// is the least a call runs with (k walks); k columns take every block
    /// in one walk. A store with a partner of its own takes twice a
    /// column's blocks, so its batch of c columns is held at `2 c`. It
    /// holds them on any number of GPUs and any k: with room for both
    /// sides' factors at k up to `n_ao` and for `M¹`, which a GPU past gpu0
    /// holds copies of.
    #[must_use]
    pub fn hessian_least(
        dims: &EriDims,
        aux: &BasisSet,
        n_occ: usize,
        columns: usize,
    ) -> (usize, usize) {
        let (nb, cells, h_cells) = block_sizes(aux, &Sizing::Plan(dims));
        let n_atom = aux.natoms() as usize;
        let l = cross_layout(
            dims,
            (n_occ, n_atom, columns, nb),
            (cells, h_cells),
            (1, 1, false),
        );
        (l.r.bytes(), l.p.bytes())
    }

    /// [`Self::hessian_least`] for a pass of two pairs of sides
    /// ([`HessianInto::cross`]), four sides of `n_occ` left columns at
    /// `columns` store columns a batch: each side's columns and blocks,
    /// the second pair's two Coulomb vectors and fitted vectors, and on a
    /// GPU past gpu0 its copies of the second pair's factors, past one
    /// pair's at four sides. What a plan whose pass takes two pairs hands
    /// [`Self::new`] as its `least`.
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
    /// let one = EriManager::hessian_least(&dims, &aux, 5, 1);
    /// let two = EriManager::hessian_two_pairs_least(&dims, &aux, 5, 1);
    /// assert!(two.0 > one.0 && two.1 >= one.1);
    /// ```
    #[must_use]
    pub fn hessian_two_pairs_least(
        dims: &EriDims,
        aux: &BasisSet,
        n_occ: usize,
        columns: usize,
    ) -> (usize, usize) {
        let (nb, cells, h_cells) = block_sizes(aux, &Sizing::Plan(dims));
        let n_atom = aux.natoms() as usize;
        let l = cross_layout(
            dims,
            (n_occ, n_atom, columns, nb),
            (cells, h_cells),
            (2 * MAX_PAIRS, MAX_PAIRS, false),
        );
        (l.r.bytes(), l.p.bytes())
    }

    /// The cross terms' least of `into` at one column a batch, at the
    /// explicit store's `n_occ`: [`Self::hessian_least`]'s for one pair,
    /// [`Self::hessian_two_pairs_least`]'s for two, none without them.
    fn cross_least(
        dims: &EriDims,
        aux: &BasisSet,
        store: &Store<'_>,
        into: &HessianInto<'_>,
    ) -> (usize, usize) {
        let n_occ = store.left.len() / dims.n_ao;
        match into.cross.as_ref().map(|(_, pairs, _)| pairs.len()) {
            None => (0, 0),
            Some(1) => Self::hessian_least(dims, aux, n_occ, 1),
            Some(_) => Self::hessian_two_pairs_least(dims, aux, n_occ, 1),
        }
    }

    /// [`Self::hessian_least`] with U, the swapped half's `X L`
    /// (`docs/hessian.md`, "The passes", item 2), held over the walks: an
    /// ERI buffer of these bytes at `columns = n_occ` takes one walk with
    /// U held, where [`Self::hessian_least`]'s forms it every walk.
    #[must_use]
    pub fn hessian_held_least(
        dims: &EriDims,
        aux: &BasisSet,
        n_occ: usize,
        columns: usize,
    ) -> (usize, usize) {
        let (nb, cells, h_cells) = block_sizes(aux, &Sizing::Plan(dims));
        let n_atom = aux.natoms() as usize;
        let l = cross_layout(
            dims,
            (n_occ, n_atom, columns, nb),
            (cells, h_cells),
            (1, 1, true),
        );
        (l.r.bytes(), l.p.bytes())
    }

    /// The explicit pass: the three-center part of the Hessian's explicit
    /// term, the gradient's three-center weight at the second-derivative
    /// integrals (`docs/hessian.md`, "The equations"), over a caller's store
    /// of `n_occ` by `k` orbitals and a list of Coulomb pairs, the Γ
    /// [`Self::three_center`] takes (`docs/mp2_gradient.md`, "The store"),
    ///
    /// ```text
    /// Σ Γ d²(mn|P)/dR_x dR_y,    Γ_P,mn = 2 s Σ_ip S_P,ip L_mi R_np + Σ_pairs d_P D_mn
    /// ```
    ///
    /// `store` ([`Store`]) is S, L, R and s: S the host's `n_aux × n_occ × k`,
    /// element `(Q, i, p)` at `Q + n_aux (i + n_occ p)`, fitted by its
    /// caller; L the left factor, `n_ao × n_occ`, and R the right one,
    /// `n_ao × k`, both on gpu0, their columns counted from their lengths;
    /// and the scale s. Each of `coulomb` is a fitted vector d, `n_aux` on
    /// the host, against a density D, `n_ao²` on gpu0 ([`CoulombPair`]).
    /// The list may be empty: Γ is then the store's term alone, `Γᴷ`, with
    /// no `d ⊗ vec D` gemm, and with `into.exchange` the pairs' part is
    /// zero. The cross terms take their own pairs, in `into.cross`.
    /// The DF-RHF Hessian is the case `k = n_occ`, `L = R = C`, S the
    /// fitted occupied pairs [`Self::gradient`] leaves at one factor, s =
    /// −1 and one pair `(d, D)`, `D = 2 C Cᵀ` and `d = 2 Σ_i c_ii`; the MP2
    /// Hessian's is the MP2 gradient's store at `k = n_mo` and its two
    /// pairs. It has no first pass and no fit: it reads the store, not B,
    /// and L only for the cross terms, which read the store as the DF-RHF
    /// pairs and L as C. `scratch` holds the pass's tenants of the step's
    /// lease, carved by the first pass made with it: the step's regions on
    /// every GPU hold [`Self::hessian_scratch`]'s bytes at `coulomb`'s
    /// count (zero included) and at the scratch's `past`. It takes no
    /// lock: the GPU guards and the manager's come in `held`, as for [`Self::build_jk`]; `dims` and
    /// `bases` are the ones the manager was made and built for. It writes
    /// `into` and keeps nothing of the caller's.
    ///
    /// # The pass
    ///
    /// The gradient pass's second pass at the second-derivative kernel,
    /// cut as [`Self::three_center`] cuts it, but at the J/K width: aux
    /// batches of whole aux shells, at most the width the ERI buffer and
    /// its staging hold, never past [`Self::jk_width`], every GPU over its
    /// run of them, the `g`-th of `n` equal runs. A batch of `r` rows takes
    /// what [`Self::three_center`]'s does, `r (n_ao² + n_ao n_occ + n_occ
    /// k)` doubles of the ERI buffer, so [`Self::three_center_least`] and
    /// [`Self::three_center_fits`] at the same store and pairs are its
    /// least and the plan's question.
    ///
    /// 0. **The records**, formed again on every GPU's stream in its
    ///    scratch, the screen with them; gpu0's cut the batches. On
    ///    several GPUs each density and the two factors cross from gpu0
    ///    through the host, as the gradient pass's do; the fitted vectors
    ///    go up to every GPU from its host end.
    /// 1. **Each batch**: its rows of S up, Γ by gemms, spherical as built,
    ///    then `ssd2eri3`, one launch per class and aux momentum, adding
    ///    into the GPU's accumulator, or with `into.exchange` the pairs'
    ///    Γᴶ and the store's Γᴷ each into its own. With `into.gradient`,
    ///    the same again at `ssgeri3`.
    /// 2. **The sums.** Every GPU's accumulators come down and are summed
    ///    on the host in GPU order.
    /// 3. **The cross terms**, with `into.cross` (`docs/hessian.md`, "The
    ///    passes", item 2; `docs/mp2_hessian.md`, "The Hessian"): bilinear
    ///    forms of `r^x = L⁻¹ R^x` between a store and its partner, each
    ///    a [`CrossSide`] `(S, L, R, (d, D))` of the same shape `n_aux × n_occ × k`: S
    ///    fitted, `M⁻¹` times its unfitted slab, laid out as the explicit
    ///    pass's, its left factor L (`n_ao × n_occ`) and right R (`n_ao ×
    ///    k`) on gpu0, and a Coulomb pair, D a symmetric density `n_ao²` on
    ///    gpu0 and d its own fit `M⁻¹ (P|mn) D_mn`, `n_aux` on the host.
    ///    With `R^x_ip = T^x_ip − M^x S_ip` and `T^x_ip = L_iᵀ (∂(mn|P)/∂x)
    ///    R_p`, exchange's is `−Σ_ip (r^x_S,ip · r^y_T,ip + r^x_T,ip ·
    ///    r^y_S,ip)`; with `t^x = L⁻¹ (g^x − M^x d)`, `g^x = Σ_mn
    ///    ∂(mn|P)/∂x D_mn`, Coulomb's is `½ (t^x_S · t^y_T + t^x_T ·
    ///    t^y_S)`. The DF-RHF Hessian's is the store its own partner, the
    ///    fitted occupied pairs against C on both sides at `k = n_occ` with
    ///    `(d, D)`: `−2 Σ_ij r^xᵀ_ij r^y_ij` and `t^xᵀ t^y`. The MP2
    ///    Hessian's are its separable density's (`docs/mp2_hessian.md`, "The
    ///    Hessian"). A partner that is the store, the same slab and factors,
    ///    is built once. **Two pairs** are four sides of one shape over the
    ///    same walk, each pair's products added into the one Gram matrix
    ///    of each term: the sum of two one-pair passes, the derivative
    ///    integrals formed once. Their least is
    ///    [`Self::hessian_two_pairs_least`].
    ///    Exchange's sum is over the columns (i, p), and L⁻¹ and `M^x` act
    ///    on each column alone, so a **batch** is a run of right columns p:
    ///    r for every coordinate x at the columns (i, p) of its p, `3 n_atom
    ///    n_aux n_occ` doubles a column and a side. A walk over the aux
    ///    atoms builds it: for aux atom B, `ssxeri3`'s block `X = (∇_k m
    ///    n|P)` of B's functions, formed once a batch for both sides, and on
    ///    B's rows, for each atom A, with `Y_ip = Σ_{m on A, n} L_mi R_np
    ///    X_mn,P`, `Y′_ip` the same with m and n swapped in the factors and
    ///    Z, Z′ the same over every m, `T^x_ip = −(Y_ip + Y′_ip) + [P on A]
    ///    (Z_ip + Z′_ip)`. Y′ goes through `U[m](P, i) = Σ_n X_mn,P L_ni`,
    ///    formed once a block whatever A, each atom's Y′ then R's rows on A
    ///    against it; U is held over the walks, formed on each GPU's first
    ///    batch, where the ERI buffer holds it at no more walks than
    ///    without it. After the walk `M^x S` is subtracted through `M¹`,
    ///    one trsm by L covers the batch, and its products add into
    ///    exchange's Gram matrix. gpu0's first batch's walk also contracts
    ///    X with each side's D into g, and `M^x d` is subtracted and L⁻¹
    ///    applied. A batch is the widest run of columns the ERI buffer
    ///    holds, evened over the walks, so the walks are k over that width,
    ///    never fewer than the GPUs (or k); [`Self::hessian_least`] is the
    ///    `least` a plan hands [`Self::new`] for a width. The batches are
    ///    independent, so every GPU takes its run of them, building against
    ///    its own L, with the factors and `M¹` crossing from gpu0 through
    ///    the host on several GPUs. Every GPU's Gram matrix and t are summed
    ///    onto gpu0 (as a J/K call's sums are), Coulomb's Gram matrix is
    ///    formed there, and both come down. With `into.localized` the
    ///    factors are `C U` and each batch first rotates its columns of the
    ///    store and gathers its rows ([`Localized`]); the walk's `X` and
    ///    `X C` stay whole, and everything after them runs over the
    ///    gathered rows.
    ///
    /// The cross terms read the manager's L, their two stores, factors and
    /// pairs, not B nor the explicit pass's store; with the three-center term `Σ Γ d²(mn|P)` and the host's
    /// `Σ W d²(P|Q)` at the gradient's W they are the explicit part's
    /// two-electron terms.
    ///
    /// **The screen.** The cells skip the shell pairs B's build dropped
    /// (the records' screen formed again at `[eri] schwarz_threshold`), as
    /// the gradient pass's do.
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure. `Unsupported` when no
    /// batch of one aux shell fits the ERI buffer, or with `into.cross`
    /// when it holds no batch of one occupied column: raise `[eri]
    /// mem_per_gpu`.
    /// `Unsupported`, before anything is launched, for an orbital shell past
    /// g or an aux shell past l = 8 ([`Self::derivatives_reach`]).
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`, or a
    /// pass at another count of Coulomb pairs.
    #[allow(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[allow(clippy::too_many_lines, reason = "the pass, step for step")]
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
        eq!(store.slab.len() * dims.n_ao * dims.n_ao, dims.n_aux * store.left.len() * store.right.len()),
        "the store is n_aux × n_occ × k"
    )]
    #[debug_requires(
        eq!(into.three_center.len(), Kernel::Hessian.len(bases.0.natoms() as usize))
            && into.exchange.as_ref().is_none_or(|h| {
                h.len() == Kernel::Hessian.len(bases.0.natoms() as usize)
            })
            && into.gradient.as_ref().is_none_or(|g| {
                g.len() == Kernel::Gradient.len(bases.0.natoms() as usize)
            })
            && into.cross.as_ref().is_none_or(|(_, _, [j, k])| {
                j.len() == Kernel::Hessian.len(bases.0.natoms() as usize)
                    && k.len() == Kernel::Hessian.len(bases.0.natoms() as usize)
            }),
        "each term is 3 n_atom × 3 n_atom, the gradient n_atom × 3"
    )]
    #[debug_requires(
        into.cross.as_ref().is_none_or(|(m1, _, _)| m1.len() == 3 * dims.n_aux * dims.n_aux),
        "M¹ is 3 n_aux²"
    )]
    #[debug_requires(
        into.cross.as_ref().is_none_or(|(_, pairs, _)| {
            let first = pairs.first().map(|[a, _]| (a.left.len(), a.right.len()));
            (1..=MAX_PAIRS).contains(&pairs.len())
                && pairs.iter().flatten().all(|side| {
                    let (l, r, (dv, density)) = (side.left, side.right, side.coulomb);
                    [l.len(), r.len()].iter().all(|len| {
                        len % dims.n_ao == 0 && dims.n_ao <= *len && *len <= dims.n_ao * dims.n_ao
                    }) && side.slab.len() * dims.n_ao * dims.n_ao == dims.n_aux * l.len() * r.len()
                        && dv.len() == dims.n_aux
                        && density.len() == dims.n_ao * dims.n_ao
                        && first == Some((l.len(), r.len()))
                })
        }),
        "the cross terms are one or two pairs of a store and its partner, every side \
         n_aux × n_occ × k with whole factors, of one shape, each pair n_aux against n_ao × n_ao"
    )]
    #[debug_requires(
        into.localized.as_ref().is_none_or(|loc| {
            into.cross.as_ref().is_some_and(|(_, pairs, _)| {
                let [a, b] = &pairs[0];
                pairs.len() == 1
                    && std::ptr::eq(a.slab, b.slab)
                    && a.left.as_ptr() == b.left.as_ptr()
                    && a.right.as_ptr() == b.right.as_ptr()
                    && a.left.len() == a.right.len()
                    && loc.rotation.len() * dims.n_ao * dims.n_ao == a.left.len() * a.left.len()
            }) && loc.threshold >= 0.0
        }),
        "localized cross terms are one pair, a store that is its own partner at k = n_occ, \
         U n_occ × n_occ, τ not negative"
    )]
    #[debug_requires(lt!(0, bases.0.natoms()), "a molecule of at least one atom")]
    #[debug_requires(
        le!(Self::reached(dims, || Self::cross_least(dims, bases.1, &store, &into)).0, self.least.0)
            && le!(Self::reached(dims, || Self::cross_least(dims, bases.1, &store, &into)).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn hessian(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        coulomb: &[CoulombPair<'_>],
        store: Store<'_>,
        into: HessianInto<'_>,
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let Store {
            slab,
            left,
            right,
            scale,
        } = store;
        let shape = (left.len() / d.n_ao, right.len() / d.n_ao);
        let n_atom = bases.0.natoms() as usize;
        let (hl, gl) = (Kernel::Hessian.len(n_atom), Kernel::Gradient.len(n_atom));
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
        let stage = fb_core_gpu::scope!("records");
        let (lease, past, carved) = scratch.parts("hessian", |c| matches!(c, Carved::Hessian(_)));
        if matches!(carved, Carved::Nothing) {
            let pairs = coulomb.len();
            *carved = Carved::Hessian(fan_out(
                gpus.iter_mut().collect(),
                |gpu: &mut &mut GpuResources| {
                    OnGpu::carve(d, bases, threshold, gpu, (lease, past), pairs)
                },
            )?);
        }
        let Carved::Hessian(ons) = carved else {
            unreachable!("the scratch holds a pass's tenants")
        };
        let work: Vec<_> = gpus.iter_mut().zip(ons.iter_mut()).collect();
        fan_out(work, |(gpu, on)| on.prepare(gpu, coulomb, d.n_aux))?;
        stage.end(gpus.iter().map(|gpu| gpu.stream()))?;
        let st0 = &state[GPU0];
        let Some(p) = self.plan(
            d,
            bases,
            &ons[GPU0].bra,
            (shape, coulomb.len(), n_gpus),
            (st0.buf.len(), st0.pinned.len()),
            into.exchange.is_some(),
        ) else {
            return Err(Error::unsupported(
                "[eri] mem_per_gpu: no Hessian batch of one aux shell fits the ERI buffer; \
                 raise it",
            ));
        };

        // Each density and the two factors to the other GPUs through the
        // host, behind the caller's work and the records.
        let srcs: Vec<Part<'_, f64>> = (coulomb.iter().map(|pair| pair.1))
            .chain([left, right])
            .collect();
        copy_parts(&mut state, gpus[GPU0], &p.gl, &srcs)?;

        // The pass, every GPU over its run of the aux batches.
        let gradient_too = into.gradient.is_some();
        let stage = fb_core_gpu::scope!("explicit pass");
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
            explicit(&p, run, gpu, st, on, &mine, &[(slab, scale)], gradient_too)
        })?;
        stage.end(gpus.iter().map(|gpu| gpu.stream()))?;
        drop(p);

        // The cross terms, every GPU over its share of the pairs of batches.
        let HessianInto {
            three_center,
            exchange: apart,
            gradient,
            cross,
            localized,
        } = into;
        if let Some((m1, pairs, terms)) = cross {
            let stage = fb_core_gpu::scope!("cross terms");
            let (kept, columns) = cross_terms(
                d,
                bases,
                (&mut gpus, &mut state, &self.l),
                ons,
                (pairs, m1),
                localized.as_ref().map(|loc| (loc.rotation, loc.threshold)),
                terms,
            )?;
            self.hessian_columns.store(columns, Ordering::Relaxed);
            if let Some(loc) = localized {
                *loc.kept = kept;
            }
            stage.end(gpus.iter().map(|gpu| gpu.stream()))?;
        }

        // The sums over the GPUs in GPU order, on the host, onto gpu0's
        // host ends, which the next pass zeroes on the device first.
        let (on0, ons) = ons.split_first_mut().expect("at least one GPU");
        let (h_h, h_g) = (
            on0.h_h
                .as_mut()
                .expect("the accumulators' host end is home"),
            on0.h_g
                .as_mut()
                .expect("the accumulators' host end is home"),
        );
        for on in ons {
            let (h, g) = (
                on.h_h.as_ref().expect("the accumulators' host end is home"),
                on.h_g.as_ref().expect("the accumulators' host end is home"),
            );
            h_h.iter_mut().zip(h.iter()).for_each(|(s, x)| *s += x);
            h_g.iter_mut().zip(g.iter()).for_each(|(s, x)| *s += x);
        }
        three_center.copy_from_slice(&h_h[..hl]);
        if let Some(h_k) = apart {
            h_k.copy_from_slice(&h_h[hl..2 * hl]);
        }
        if let Some(gradient) = gradient {
            for (k, v) in gradient.iter_mut().enumerate() {
                *v = h_g[k] + h_g[gl + k];
            }
        }
        Ok(())
    }
}

/// The explicit pass on one GPU, over its `run` of the aux batches: the
/// pairs' fitted vectors up from their host end, then [`three_center`] at
/// `ssd2eri3` into `on.h`, and with `gradient_too` at `ssgeri3` into
/// `on.g`, at `mine`, the GPU's parts in groups, one a density of the
/// launch: its pairs' densities, one a pair (`on.pairs` of them), then its
/// left and right factors, the group's store's slab and scale in
/// `slabs`; at the end the accumulators down into their host ends. One
/// group is one Γ over its store and pairs; several are
/// [`EriManager::hessian_run`]'s densities, each its own store and pairs,
/// `p.dens` a launch.
#[allow(clippy::too_many_arguments, reason = "a GPU's share of the call")]
fn explicit(
    p: &Plan<'_>,
    run: Range<usize>,
    gpu: &GpuResources,
    st: &mut GpuState,
    on: &mut OnGpu<'_>,
    mine: &[Part<'_, f64>],
    slabs: &[(&[f64], f64)],
    gradient_too: bool,
) -> Status {
    let OnGpu {
        pairs,
        bra,
        aux_dev,
        aux_rec,
        aux_sph,
        dv,
        h,
        g,
        h_dv,
        h_h,
        h_g,
        ..
    } = on;
    let (q, pairs) = (p.d.n_aux, *pairs);
    // The fitted vectors up on the ring stream, behind the records.
    {
        let ring: &ForkStream = &st.ring[0];
        ring.fork_from(gpu.stream())?;
        let home = h_dv.take().expect("the fitted vectors' host end is home");
        let d_up = (ring.stream()).upload(&mut *dv, home)?;
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        *h_dv = Some(ring_wait!(d_up)?);
    }
    let records = (&*bra, (&*aux_dev, &aux_rec[..], &aux_sph[..]));
    let groups: Vec<_> = mine.chunks(pairs + 2).collect();
    let dv = &*dv;
    let coulomb: Vec<_> = (groups.iter().enumerate())
        .flat_map(|(i, group)| {
            (group[..pairs].iter().enumerate())
                .map(move |(j, &density)| (part(dv, q * (pairs * i + j), q), density))
        })
        .collect();
    let stores: Vec<_> = (groups.iter().zip(slabs))
        .map(|(group, &(slab, scale))| Store {
            slab: (None, slab),
            left: group[pairs],
            right: group[pairs + 1],
            scale,
        })
        .collect();
    three_center(
        p,
        (run.clone(), None),
        gpu,
        st,
        records,
        (&coulomb, &stores),
        (Kernel::Hessian, h),
    )?;
    if gradient_too {
        three_center(
            p,
            (run, None),
            gpu,
            st,
            records,
            (&coulomb, &stores),
            (Kernel::Gradient, g),
        )?;
    }
    // The accumulators down on the ring stream behind every launch, one
    // wait.
    let ring: &ForkStream = &st.ring[0];
    let up = ring.stream();
    ring.fork_from(gpu.stream())?;
    let downs = up
        .download(h_h.take().expect("the accumulators' host end is home"), &*h)?
        .join(up.download(h_g.take().expect("the accumulators' host end is home"), &*g)?)?;
    let (h_home, g_home) = ring_wait!(downs)?;
    (*h_h, *h_g) = (Some(h_home), Some(g_home));
    ring.record_join()?;
    ring.join_into(gpu.stream())
}

/// The ERI buffer and its staging during the cross terms, at `columns`
/// store columns a batch of `sides` sides (one for a store that is its
/// own partner, else two), `n_occ` left columns over `n_atom` atoms, the
/// largest aux atom `nb` functions, the largest launch `cells` cells and a
/// block's cells `h_cells` bytes, U held over the walks or not: a vector
/// of twos (`n_ao`), each side's fitted columns (`n_aux n_occ` a column),
/// one aux atom's X (`3 n_ao² nb`), its half-transform W (`n_ao nb` a
/// column, also a density's contraction), `U = X L` (`n_ao nb n_occ`, or
/// held, `3 n_ao n_aux n_occ` a side), each side's T^x on an aux atom's
/// rows (`3 n_atom nb n_occ` a column), the cells of the largest launch,
/// then each
/// side's blocks, r for every coordinate (`3 n_atom n_aux n_occ` a
/// column), the two Coulomb vectors t (`3 n_atom n_aux` each) and
/// exchange's Gram matrix (`(3 n_atom)²`), both summed over the GPU's
/// batches, the two pairs' fitted vectors; on a GPU past gpu0, its copies
/// of both sides' factors (at k up to `n_ao`) and M¹, the second side's
/// left region, on one side, a localized batch's gathered left factor on
/// every GPU; a localized run's U (`n_occ²`); with a second pair of sides
/// ([`SecondPair`]), past them, its two Coulomb vectors and fitted vectors
/// and on a GPU past gpu0 its copies of its factors. Pinned: the twos,
/// one column of a slab (`n_aux n_occ`), a block's cells, the host end of
/// a factor or M¹ crossing from gpu0, of the Gram matrix and t summed onto
/// gpu0, and of the fitted vectors.
struct CrossLayout {
    r: Regions,
    p: Regions,
    twos: usize,
    cf: usize,
    x: usize,
    w: usize,
    u: usize,
    v: usize,
    cells: usize,
    blocks: usize,
    t: usize,
    gram: usize,
    dd: usize,
    lc: [usize; 2],
    rc: [usize; 2],
    m1: usize,
    rot: usize,
    second: Option<SecondPair>,
    h_twos: usize,
    h_pairs: usize,
    h_cells: usize,
    h_x: usize,
    h_gram: usize,
    h_t: usize,
    h_dd: usize,
}

/// A second pair of sides' own regions in [`CrossLayout`], laid out after
/// every one-pair region, so that a pass of one pair is laid out as before:
/// its two Coulomb vectors t (`3 n_atom n_aux` each), its fitted vectors
/// (`n_aux` each), and its factors' copies on a GPU past gpu0.
struct SecondPair {
    t: usize,
    dd: usize,
    lc: [usize; 2],
    rc: [usize; 2],
}

/// [`CrossLayout`] at `sides` sides of `pairs` pairs (two pairs are four
/// sides; one pair one side when the partner is the store, else two).
fn cross_layout(
    d: &EriDims,
    (n_occ, n_atom, columns, nb): (usize, usize, usize, usize),
    (cells, h_cells): (usize, usize),
    (sides, pairs, held): (usize, usize, bool),
) -> CrossLayout {
    let (n, q, n3) = (d.n_ao, d.n_aux, 3 * n_atom);
    let (mut r, mut p) = (Regions::default(), Regions::default());
    let mut layout = CrossLayout {
        twos: r.add::<f64>(n),
        cf: r.add::<f64>(sides * q * n_occ * columns),
        x: r.add::<f64>(3 * n * n * nb),
        w: r.add::<f64>(n * nb * columns),
        u: r.add::<f64>(if held { sides * 3 * n * q } else { n * nb } * n_occ),
        v: r.add::<f64>(sides * 3 * n_atom * nb * n_occ * columns),
        cells: r.add::<i32>(CELL_FIELDS * cells),
        blocks: r.add::<f64>(sides * n3 * q * n_occ * columns),
        t: r.add::<f64>(2 * n3 * q),
        gram: r.add::<f64>(n3 * n3),
        dd: r.add::<f64>(2 * q),
        lc: [r.add::<f64>(n * n_occ), r.add::<f64>(n * n_occ)],
        rc: [r.add::<f64>(n * n), r.add::<f64>(n * n)],
        m1: r.add::<f64>(3 * q * q),
        rot: r.add::<f64>(n_occ * n_occ),
        second: None,
        h_twos: p.add::<f64>(n),
        h_pairs: p.add::<f64>(q * n_occ),
        h_cells: p.add::<u8>(h_cells),
        h_x: p.add::<f64>((n * n).max(3 * q * q)),
        h_gram: p.add::<f64>(n3 * n3),
        h_t: p.add::<f64>(2 * n3 * q),
        h_dd: p.add::<f64>(q),
        r,
        p,
    };
    if pairs > 1 {
        let r = &mut layout.r;
        layout.second = Some(SecondPair {
            t: r.add::<f64>(2 * n3 * q),
            dd: r.add::<f64>(2 * q),
            lc: [r.add::<f64>(n * n_occ), r.add::<f64>(n * n_occ)],
            rc: [r.add::<f64>(n * n), r.add::<f64>(n * n)],
        });
    }
    layout
}

/// The store columns a batch of the cross terms in an ERI buffer of
/// `room` `(device, pinned)` bytes, at `n_occ` left and `k` right columns
/// over `n_atom` atoms and `sizes` ([`block_sizes`]), `sides` sides of
/// `pairs` pairs, on
/// `n_gpus` GPUs, and whether U is held over the walks: the widest that
/// fits, evened over the walks it gives, the walks at least one a GPU (at
/// most k), U held when that costs no walk; `None` when no column fits,
/// or a BLAS or kernel extent of one passes an i32.
fn cross_batches(
    d: &EriDims,
    (n_occ, k, n_atom, sizes): (usize, usize, usize, (usize, usize, usize)),
    room: (usize, usize),
    (sides, pairs, n_gpus): (usize, usize, usize),
) -> Option<(usize, bool)> {
    let (nb, cells, h_cells) = sizes;
    let (q, max) = (d.n_aux, i32::MAX as usize);
    let fits = |columns: usize, held: bool| {
        let l = cross_layout(
            d,
            (n_occ, n_atom, columns, nb),
            (cells, h_cells),
            (sides, pairs, held),
        );
        [
            3 * q * n_occ * columns,
            sides * 3 * n_atom * n_occ * columns,
            3 * d.n_ao * d.n_ao * nb,
        ]
        .iter()
        .all(|&e| e <= max)
            && l.r.bytes() <= room.0
            && l.p.bytes() <= room.1
    };
    let walks = |held: bool| {
        let at = |columns| fits(columns, held);
        at(1).then(|| k.div_ceil(widest(1, k, &at)).max(n_gpus.min(k)))
    };
    let free = walks(false)?;
    let held = walks(true).is_some_and(|w| w <= free);
    Some((k.div_ceil(free), held))
}

/// The cross terms ([`EriManager::hessian`]'s step 3), into `[coulomb,
/// exchange]` on the host, summed over `pairs`: one pair is one side when
/// the partner is the store (the same slab and factors), else two; two
/// pairs are four sides, each pair's products added into the one Gram
/// matrix of each term. The batches cut from gpu0's ERI
/// buffer, on several GPUs the factors and M¹ to the others through the
/// host, every GPU over its run of the batches ([`cross_columns`]), then
/// the Gram matrix and both t summed onto gpu0, Coulomb's Gram matrix
/// there, and both down. Localized, `(U, τ)` ([`Localized`]); it returns
/// the pairs exchange was built over and the store columns a batch.
#[allow(clippy::too_many_arguments, reason = "the cross terms' inputs")]
#[allow(clippy::too_many_lines, reason = "the cross terms, step for step")]
fn cross_terms(
    d: &EriDims,
    (basis, aux): (&BasisSet, &BasisSet),
    (gpus, state, ls): (&mut [&mut GpuResources], &mut [GpuState], &[DeviceBuf<f64>]),
    ons: &mut [OnGpu<'_>],
    (pairs_of, m1): (&[[CrossSide<'_>; 2]], Part<'_, f64>),
    localized: Option<(&[f64], f64)>,
    [coulomb, exchange]: [&mut [f64]; 2],
) -> Result<(usize, usize)> {
    let (n, q, n_atom) = (d.n_ao, d.n_aux, basis.natoms() as usize);
    let (n3, n_gpus) = (3 * n_atom, gpus.len());
    let n_pairs = pairs_of.len();
    let [a, b] = pairs_of[0];
    // Every pair's sides in order, a pair's partner after its store; a
    // pair of one side's partner is never read but by its Coulomb vector.
    let sides: [CrossSide<'_>; 2 * MAX_PAIRS] =
        std::array::from_fn(|s| pairs_of[(s / 2).min(n_pairs - 1)][s % 2]);
    let one_side = n_pairs == 1
        && std::ptr::eq(a.slab, b.slab)
        && a.left.as_ptr() == b.left.as_ptr()
        && a.right.as_ptr() == b.right.as_ptr();
    let n_sides = if one_side { 1 } else { 2 * n_pairs };
    let (o, k) = (a.left.len() / n, a.right.len() / n);
    let kept = kept_pairs(d, basis, &ons[GPU0].bra);
    let bra_recs = bra_work(&kept);
    let sizes = block_sizes(aux, &Sizing::Kept(&kept, &bra_recs));
    let room = (state[GPU0].buf.len(), state[GPU0].pinned.len());
    let Some((columns, held)) =
        cross_batches(d, (o, k, n_atom, sizes), room, (n_sides, n_pairs, n_gpus))
    else {
        return Err(Error::unsupported(
            "[eri] mem_per_gpu: no batch of one store column of the Hessian's cross terms \
             fits the ERI buffer; raise it, and make the manager with EriManager::hessian_least",
        ));
    };
    let l = cross_layout(
        d,
        (o, n_atom, columns, sizes.0),
        (sizes.1, sizes.2),
        (n_sides, n_pairs, held),
    );
    if n_gpus > 1 {
        for (gpu, st) in gpus.iter().zip(state.iter()) {
            st.ring[0].fork_from(gpu.stream())?;
        }
        for (s, side) in sides[..n_sides].iter().enumerate() {
            let (lo, ro) = (n * o, n * k);
            let (lc, rc) = copies(&l, s);
            broadcast(state, &side.left, &l.r.span(lc, lo), &l.p.span(l.h_x, lo))?;
            broadcast(state, &side.right, &l.r.span(rc, ro), &l.p.span(l.h_x, ro))?;
        }
        let m = 3 * q * q;
        broadcast(state, &m1, &l.r.span(l.m1, m), &l.p.span(l.h_x, m))?;
    }
    let batches: Vec<Range<usize>> = (0..k)
        .step_by(columns)
        .map(|j0| j0..k.min(j0 + columns))
        .collect();
    let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
        .zip(ls.iter())
        .zip(ons.iter_mut())
        .collect();
    let plan = CrossPlan {
        l: &l,
        shape: (o, k),
        n_sides,
        n_pairs,
        columns,
        held,
        sizes,
        kept: &kept,
        bra_recs: &bra_recs,
        localized,
    };
    let pairs = fan_out(work, |(((gpu, st), l_fac), on)| {
        let mine = &batches[share(batches.len(), gpu.gpu(), n_gpus)];
        cross_columns(
            d,
            (basis, aux),
            (gpu, st, l_fac),
            on,
            &sides[..2 * n_pairs],
            m1,
            &plan,
            mine,
        )
    })?
    .into_iter()
    .sum();

    // Exchange's Gram matrix and both t summed onto gpu0's scratch, behind
    // every GPU's walks; Coulomb's Gram matrix beside it.
    let stage = fb_core_gpu::scope!(trace, "sums");
    for (gpu, st) in gpus.iter().zip(state.iter()) {
        st.ring[0].fork_from(gpu.stream())?;
    }
    let (hl, tl) = (n3 * n3, n3 * q);
    let (n3i, qi) = (n3 as i32, q as i32);
    let OnGpu {
        gram, t, h_gram, ..
    } = &mut ons[GPU0];
    // ½ (t_Sᵀ t_T + t_Tᵀ t_S) of the second pair first, from gpu0's own
    // t: gpu0's first batch alone builds t, so its sum over the GPUs is
    // gpu0's. The first pair's then adds onto it after the sums.
    let first_beta = if let Some(second) = &l.second {
        let t2 = state[GPU0].buf.tenant(&l.r.span::<f64>(second.t, 2 * tl));
        for (first, other, beta) in [(0, tl, 0.0), (tl, 0, 1.0)] {
            gpus[GPU0].gemm(
                OP_T,
                OP_N,
                n3i,
                n3i,
                qi,
                0.5,
                &part(&t2, first, tl),
                qi,
                &part(&t2, other, tl),
                qi,
                beta,
                &mut part_mut(&mut *gram, hl, hl),
                n3i,
            )?;
        }
        1.0
    } else {
        0.0
    };
    {
        let (mut exchange_sum, mut t_sum) =
            (part_mut(&mut *gram, 0, hl), part_mut(&mut *t, 0, 2 * tl));
        let mut fragments = [
            Fragment::new(
                l.r.span(l.gram, hl),
                l.p.span(l.h_gram, hl),
                &mut exchange_sum,
            ),
            Fragment::new(l.r.span(l.t, 2 * tl), l.p.span(l.h_t, 2 * tl), &mut t_sum),
        ];
        reduce(gpus, state, &mut fragments)?;
    }
    // ½ (t_Sᵀ t_T + t_Tᵀ t_S).
    let gpu0 = &mut *gpus[GPU0];
    for (first, second, beta) in [(0, tl, first_beta), (tl, 0, 1.0)] {
        gpu0.gemm(
            OP_T,
            OP_N,
            n3i,
            n3i,
            qi,
            0.5,
            &part(&*t, first, tl),
            qi,
            &part(&*t, second, tl),
            qi,
            beta,
            &mut part_mut(&mut *gram, hl, hl),
            n3i,
        )?;
    }
    let ring: &ForkStream = &state[GPU0].ring[0];
    ring.fork_from(gpu0.stream())?;
    let home = h_gram.take().expect("the Gram matrices' host end is home");
    let down = ring.stream().download(home, &part(&*gram, 0, 2 * hl))?;
    let home = ring_wait!(down)?;
    ring.record_join()?;
    ring.join_into(gpu0.stream())?;
    // Element (x, y) of each, column-major, at x 3 n_atom + y.
    for y in 0..n3 {
        for x in 0..n3 {
            exchange[x * n3 + y] = home[x + n3 * y];
            coulomb[x * n3 + y] = home[hl + x + n3 * y];
        }
    }
    *h_gram = Some(home);
    stage.end([gpu0.stream()])?;
    Ok((pairs, columns))
}

/// Side `s`'s left and right copy regions of `l` on a GPU past gpu0: the
/// first pair's, then the second's.
fn copies(l: &CrossLayout, s: usize) -> (usize, usize) {
    match (&l.second, s) {
        (Some(second), 2..) => (second.lc[s - 2], second.rc[s - 2]),
        _ => (l.lc[s], l.rc[s]),
    }
}

/// What every GPU's share of the cross terms reads of their cut: the
/// layout, the store's `(n_occ, k)`, its sides and pairs, the store columns a
/// batch, whether U is held over the walks, [`block_sizes`], the kept
/// pairs and each class's bra records over them ([`bra_work`]), and a
/// localized run's `(U, τ)`.
struct CrossPlan<'p> {
    l: &'p CrossLayout,
    shape: (usize, usize),
    n_sides: usize,
    n_pairs: usize,
    columns: usize,
    held: bool,
    sizes: (usize, usize, usize),
    kept: &'p [Vec<[i32; 4]>],
    bra_recs: &'p [usize],
    localized: Option<(&'p [f64], f64)>,
}

/// One GPU's batches `mine`, each a run of store columns p, its factors
/// and M¹ gpu0's or its copies: its Gram matrix and t zeroed and the twos
/// up, then for each batch each side's columns up, a walk over the aux
/// atoms building `T^x` for every coordinate at the batch's columns of
/// each side, `− M^x S`, the trsm, and the batch's products added into the
/// Gram matrix. gpu0's first batch also builds both sides' t: its walk
/// contracts X with each pair's density, then `− M^x d` and the trsm.
/// Localized, each batch's columns are rotated and its rows gathered first
/// ([`gather`]), and everything after the walk's X and `X C` runs over
/// them. It returns the pairs `(a, b)` its batches kept.
#[allow(clippy::too_many_arguments, reason = "the cross terms' inputs")]
#[allow(clippy::too_many_lines, reason = "the walk, step for step")]
fn cross_columns(
    d: &EriDims,
    (basis, aux): (&BasisSet, &BasisSet),
    (gpu, st, l_fac): (&GpuResources, &mut GpuState, &DeviceBuf<f64>),
    on: &mut OnGpu<'_>,
    sides: &[CrossSide<'_>],
    m1: Part<'_, f64>,
    plan: &CrossPlan<'_>,
    mine: &[Range<usize>],
) -> Result<usize> {
    let (n, q) = (d.n_ao, d.n_aux);
    let (n2, n_atom) = (n * n, basis.natoms() as usize);
    let n3 = 3 * n_atom;
    let CrossPlan {
        l,
        shape: (o, k),
        n_sides,
        n_pairs,
        columns,
        held,
        sizes,
        kept,
        bra_recs,
        localized,
    } = *plan;
    let ring: &ForkStream = &st.ring[0];
    let (buf, pinned) = (&mut st.buf, &mut st.pinned);
    // Each side's copies of its factors, the first pair's two regions
    // always laid out.
    let copies_of = |s: usize| (s < n_sides.max(2)).then(|| copies(l, s));
    let lcs: [_; 2 * MAX_PAIRS] = std::array::from_fn(|s| {
        copies_of(s).map(|(lc, _)| buf.tenant(&l.r.span::<f64>(lc, n * o)))
    });
    let rcs: [_; 2 * MAX_PAIRS] = std::array::from_fn(|s| {
        copies_of(s).map(|(_, rc)| buf.tenant(&l.r.span::<f64>(rc, n * k)))
    });
    let m1c = buf.tenant(&l.r.span::<f64>(l.m1, 3 * q * q));
    let on0 = gpu.gpu() == GPU0;
    // On one side (as every localized run is) the partner's copy region
    // is free, and holds the left factor's columns gathered a batch.
    let [lc0, lc1, lc2, lc3] = lcs;
    let (lc1, mut gathered) = if n_sides >= 2 {
        (lc1, None)
    } else {
        (None, lc1)
    };
    let lcs = [lc0, lc1, lc2, lc3];
    let factors: [(Part<'_, f64>, Part<'_, f64>); 2 * MAX_PAIRS] = std::array::from_fn(|s| {
        match (on0, &lcs[s], &rcs[s]) {
            (false, Some(lc), Some(rc)) if s < n_sides => (part(lc, 0, n * o), part(rc, 0, n * k)),
            // gpu0's, or a side that is never read.
            _ => sides
                .get(s)
                .map_or((sides[0].left, sides[0].right), |side| {
                    (side.left, side.right)
                }),
        }
    });
    let m1 = if on0 { m1 } else { part(&m1c, 0, 3 * q * q) };
    let mut twos = buf.tenant(&l.r.span::<f64>(l.twos, n));
    let mut cf = buf.tenant(&l.r.span::<f64>(l.cf, n_sides * q * o * columns));
    let mut x = buf.tenant(&l.r.span::<f64>(l.x, 3 * n2 * sizes.0));
    let mut w = buf.tenant(&l.r.span::<f64>(l.w, n * sizes.0 * columns));
    let u_len = if held {
        n_sides * 3 * n * q
    } else {
        n * sizes.0
    } * o;
    let mut u = buf.tenant(&l.r.span::<f64>(l.u, u_len));
    let mut v = buf.tenant(&l.r.span::<f64>(l.v, n_sides * n3 * sizes.0 * o * columns));
    let mut cells_dev = buf.tenant(&l.r.span::<i32>(l.cells, CELL_FIELDS * sizes.1));
    let mut r = buf.tenant(&l.r.span::<f64>(l.blocks, n_sides * n3 * q * o * columns));
    // Each pair's two Coulomb vectors t and fitted vectors, the second's
    // in its own regions.
    let mut ts: [_; MAX_PAIRS] = std::array::from_fn(|p| match (p, &l.second) {
        (0, _) => Some(buf.tenant(&l.r.span::<f64>(l.t, 2 * n3 * q))),
        (_, Some(second)) => Some(buf.tenant(&l.r.span::<f64>(second.t, 2 * n3 * q))),
        _ => None,
    });
    let mut dds: [_; MAX_PAIRS] = std::array::from_fn(|p| match (p, &l.second) {
        (0, _) => Some(buf.tenant(&l.r.span::<f64>(l.dd, 2 * q))),
        (_, Some(second)) => Some(buf.tenant(&l.r.span::<f64>(second.dd, 2 * q))),
        _ => None,
    });
    let mut gram = buf.tenant(&l.r.span::<f64>(l.gram, n3 * n3));
    let mut rot = buf.tenant(&l.r.span::<f64>(l.rot, o * o));
    let (left, lower, non_unit) = (
        wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT,
        wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER,
        wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT,
    );
    let (ni, qi, n3i) = (n as i32, q as i32, n3 as i32);
    for t in ts.iter_mut().flatten() {
        gpu.stream().zero(t)?;
    }
    gpu.stream().zero(&mut gram)?;

    // The twos up on the ring stream, behind the GPU's work so far.
    ring.fork_from(gpu.stream())?;
    let mut h_twos = pinned.tenant(&l.p.span::<f64>(l.h_twos, n));
    h_twos.fill(2.0);
    drop(ring_wait!(ring.stream().upload(&mut twos, h_twos)?)?);
    if let Some((u_host, _)) = localized {
        let mut h_rot = pinned.tenant(&l.p.span::<f64>(l.h_x, o * o));
        h_rot.copy_from_slice(u_host);
        drop(ring_wait!(ring.stream().upload(&mut rot, h_rot)?)?);
    }
    ring.record_join()?;
    ring.join_into(gpu.stream())?;
    let mut pairs = 0;

    let blocks = atom_blocks(aux);
    let orbital: Vec<Range<usize>> = atom_blocks(basis).into_iter().map(|(_, f)| f).collect();
    for (at, js) in mine.iter().enumerate() {
        // gpu0's first batch is the first of all: its walk builds t.
        let coulomb = on0 && at == 0;
        let batch = fb_core_gpu::scope!("batch");
        let stage = fb_core_gpu::scope!(trace, "columns up");
        let (j0, jb) = (js.start, js.len());
        let jbi = jb as i32;
        // Each side's columns up, a column at a time, behind the GPU's
        // work so far (the last batch's reads of them), and on the first
        // batch the pairs' fitted vectors; localized, the rotated columns
        // over the batch's gathered rows in their place.
        ring.fork_from(gpu.stream())?;
        if localized.is_none() {
            let qoj = q * o * jb;
            let mut h_col = pinned.tenant(&l.p.span::<f64>(l.h_pairs, q * o));
            for (s, side) in sides[..n_sides].iter().enumerate() {
                for jl in 0..jb {
                    h_col.copy_from_slice(&side.slab[q * o * (j0 + jl)..][..q * o]);
                    let col_up = (ring.stream())
                        .upload(&mut part_mut(&mut cf, s * qoj + q * o * jl, q * o), h_col)?;
                    h_col = ring_wait!(col_up)?;
                }
            }
        }
        if coulomb {
            let mut h_d = pinned.tenant(&l.p.span::<f64>(l.h_dd, q));
            for (s, side) in sides.iter().enumerate() {
                h_d.copy_from_slice(side.coulomb.0);
                let dd = dds[s / 2]
                    .as_mut()
                    .expect("a pair's fitted vectors' region");
                let d_up = (ring.stream()).upload(&mut part_mut(dd, (s % 2) * q, q), h_d)?;
                h_d = ring_wait!(d_up)?;
            }
        }
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        // The batch's rows, runs (g, a, len) of rows a..a + len at gathered
        // rows g..g + len, and their count ob; localized, the factor's
        // columns gathered by the same runs into the free side's region.
        #[allow(
            clippy::disallowed_macros,
            reason = "small scratch: a batch's runs of rows, at most n_occ triples"
        )]
        let (runs, ob) = match localized {
            Some((_, tau)) => {
                let (runs, ob) = gather(
                    gpu,
                    ring,
                    (pinned, &l.p, l.h_pairs, l.h_x),
                    (sides[0].slab, tau),
                    (&mut cf, &mut r, &mut x),
                    (&rot, l_fac),
                    (q, o, columns),
                    js,
                )?;
                let into = gathered.as_mut().expect("a localized run is over one side");
                for &(g, a, len) in &runs {
                    gpu.stream().copy_device(
                        &mut part_mut(into, n * g, n * len),
                        &part(&factors[0].0, n * a, n * len),
                    )?;
                }
                (runs, ob)
            }
            None => (vec![(0, 0, o)], o),
        };
        pairs += ob * jb;
        // A coordinate's block of a side: n_aux × ob jb, column (i, j0 +
        // jl) at g + ob jl, the batch's gathered row g of i.
        let (obi, qoj) = (ob as i32, q * ob * jb);
        gpu.stream()
            .zero(&mut part_mut(&mut r, 0, n_sides * n3 * qoj))?;
        stage.end([gpu.stream()])?;

        // T^x over the walk, and on the first batch g^x.
        for (block_atom, (shells, funcs)) in blocks.iter().enumerate() {
            let nb = funcs.len();
            if nb == 0 {
                continue;
            }
            let (p0, nbi) = (funcs.start, nb as i32);
            let stage = fb_core_gpu::scope!(trace, "X");
            derivative_block(
                gpu,
                ring,
                (d, aux, kept, bra_recs),
                (&on.bra, &on.aux_dev, &on.aux_rec, &on.aux_sph),
                (shells, funcs, 0..d.n_ao, false),
                (pinned, &l.p, l.h_cells),
                &mut cells_dev,
                &mut x,
            )?;
            stage.end([gpu.stream(), ring.stream()])?;
            // Each coordinate's X with its contracted index outermost,
            // X[n][m][P] at P + nb (m + n_ao n), so that `X C` is one gemm.
            let stage = fb_core_gpu::scope!(trace, "X^T");
            transpose_squares(
                gpu.stream(),
                (3, n, nb),
                &mut part_mut(&mut x, 0, 3 * n2 * nb),
            )?;
            stage.end([gpu.stream()])?;
            let nni = (nb * n) as i32;
            gpu.stream()
                .zero(&mut part_mut(&mut v, 0, n_sides * n3 * nb * ob * jb))?;
            for kx in 0..3 {
                let xk = part(&x, kx * n2 * nb, n2 * nb);
                if coulomb {
                    let stage = fb_core_gpu::scope!(trace, "g^x");
                    for (s, side) in sides.iter().enumerate() {
                        // E(P, m) = Σ_n X[m][n][P] D_nm into W, at P + nb m.
                        gpu.gemm_strided_batched(
                            OP_N,
                            OP_N,
                            nbi,
                            1,
                            ni,
                            1.0,
                            &xk,
                            nni,
                            nb as i64,
                            &side.coulomb.1,
                            ni,
                            n as i64,
                            0.0,
                            &mut w,
                            nbi,
                            nb as i64,
                            ni,
                        )?;
                        let t = ts[s / 2]
                            .as_mut()
                            .expect("a pair's Coulomb vectors' region");
                        for (a, ma) in orbital.iter().enumerate() {
                            let at = (s % 2) * n3 * q + (3 * a + kx) * q + p0;
                            let mut out = part_mut(t, at, nb);
                            // g^x = −2 Σ_{m on A} E(P, m) + [P on A] 2 Σ_m E(P, m).
                            if !ma.is_empty() {
                                gpu.gemv(
                                    OP_N,
                                    nbi,
                                    ma.len() as i32,
                                    -1.0,
                                    &part(&w, nb * ma.start, nb * ma.len()),
                                    nbi,
                                    &part(&twos, 0, ma.len()),
                                    1.0,
                                    &mut out,
                                )?;
                            }
                            if a == block_atom {
                                gpu.gemv(
                                    OP_N,
                                    nbi,
                                    ni,
                                    1.0,
                                    &part(&w, 0, nb * n),
                                    nbi,
                                    &part(&twos, 0, n),
                                    1.0,
                                    &mut out,
                                )?;
                            }
                        }
                    }
                    stage.end([gpu.stream()])?;
                }
                for (s, &(lf, rf)) in factors[..n_sides].iter().enumerate() {
                    // The left factor over the batch's rows.
                    let lr = match (localized, &gathered) {
                        (Some(_), Some(g)) => part(g, 0, n * ob),
                        _ => lf,
                    };
                    let stage = fb_core_gpu::scope!(trace, "X C");
                    let cj = part(&rf, n * j0, n * (k - j0));
                    // W[m](P, jl) = Σ_n X[m][n][P] R_n,j0+jl, at P + nb (m + n_ao jl).
                    gpu.gemm(
                        OP_N, OP_N, nni, jbi, ni, 1.0, &xk, nni, &cj, ni, 0.0, &mut w, nni,
                    )?;
                    stage.end([gpu.stream()])?;
                    // U[m](P, i) = Σ_n X[m][n][P] L_ni at P + nb (i + uo m):
                    // a block's own over the batch's gathered rows (uo =
                    // ob) or, held, its slot of every block's over every
                    // row (uo = n_occ), formed on the GPU's first batch
                    // and read a run of the rows at a time.
                    let uo = if held { o } else { ob };
                    let u0 = if held {
                        (s * q + p0) * 3 * n * o + kx * n * nb * o
                    } else {
                        0
                    };
                    if !held || at == 0 {
                        let stage = fb_core_gpu::scope!(trace, "X L");
                        let (lu, cols) = if held { (lf, o) } else { (lr, ob) };
                        gpu.gemm_strided_batched(
                            OP_N,
                            OP_N,
                            nbi,
                            cols as i32,
                            ni,
                            1.0,
                            &xk,
                            nni,
                            nb as i64,
                            &part(&lu, 0, n * cols),
                            ni,
                            0,
                            0.0,
                            &mut part_mut(&mut u, u0, n * nb * cols),
                            nbi,
                            (nb * cols) as i64,
                            ni,
                        )?;
                        stage.end([gpu.stream()])?;
                    }
                    let ub = part(&u, u0, n * nb * uo);
                    let stage = fb_core_gpu::scope!(trace, "Y and Z");
                    // T^x on B's rows at A into V, column (s, A, k, i, p)
                    // at P + nb (i + ob (p + jb (3 (n_atom s + A) + k))):
                    // −Y and the swapped half on A's m. The atoms' m cover
                    // every m, so B's own, [P on A]'s Z and swapped half
                    // on every m less B's m, is the others' negated sum,
                    // formed after the coordinates.
                    for (a, ma) in orbital.iter().enumerate() {
                        if a == block_atom || ma.is_empty() {
                            continue;
                        }
                        let (m0, wa) = (ma.start, ma.len());
                        let va = nb * ob * jb * (s * n3 + 3 * a + kx);
                        // −Y_ip: −Σ_m L_mi W[m](P, p), a batch over p.
                        gpu.gemm_strided_batched(
                            OP_N,
                            OP_N,
                            nbi,
                            obi,
                            wa as i32,
                            -1.0,
                            &part(&w, nb * m0, nb * (n * jb - m0)),
                            nbi,
                            nni as i64,
                            &part(&lr, m0, n * ob - m0),
                            ni,
                            0,
                            0.0,
                            &mut part_mut(&mut v, va, nb * ob * jb),
                            nbi,
                            (nb * ob) as i64,
                            jbi,
                        )?;
                        // The swapped half: −Σ_m U[m](P, i) R_mp, a run of
                        // rows at a time when U is held, else at once.
                        let whole = [(0, 0, ob)];
                        let reads: &[(usize, usize, usize)] = if held { &runs } else { &whole };
                        for &(g, row, len) in reads {
                            let us = nb * (uo * m0 + row);
                            let vg = va + nb * g;
                            gpu.gemm(
                                OP_N,
                                OP_N,
                                (nb * len) as i32,
                                jbi,
                                wa as i32,
                                -1.0,
                                &part(&ub, us, nb * uo * n - us),
                                nbi * uo as i32,
                                &part(&cj, m0, n * jb - m0),
                                ni,
                                1.0,
                                &mut part_mut(&mut v, vg, nb * ob * jb - nb * g),
                                nbi * obi,
                            )?;
                        }
                    }
                    stage.end([gpu.stream()])?;
                }
            }
            // V into r's blocks on B's rows, every side's coordinates in
            // one copy, then B's own: −Σ_A of every atom's block (B's own
            // zero in V), a batch over its columns of each coordinate.
            let stage = fb_core_gpu::scope!(trace, "Y and Z");
            let cols = n_sides * n3 * ob * jb;
            gpu.stream().copy_2d(
                &mut part_mut(&mut r, p0, n_sides * n3 * qoj - p0),
                qi,
                &part(&v, 0, nb * cols),
                nbi,
                nbi,
                cols as i32,
            )?;
            for s in 0..n_sides {
                let own = s * n3 * qoj + 3 * block_atom * qoj + p0;
                gpu.gemm_strided_batched(
                    OP_N,
                    OP_N,
                    nbi,
                    1,
                    n_atom as i32,
                    -0.5,
                    &part(&v, nb * ob * jb * s * n3, nb * ob * jb * n3),
                    (3 * nb * ob * jb) as i32,
                    nb as i64,
                    &part(&twos, 0, n_atom),
                    n_atom as i32,
                    0,
                    0.0,
                    &mut part_mut(&mut r, own, n_sides * n3 * qoj - own),
                    qi,
                    q as i64,
                    3 * obi * jbi,
                )?;
            }
            stage.end([gpu.stream()])?;
        }
        // − M^x S and on the first batch − M^x d: M¹[k]'s rows on A against
        // the columns, and their transpose against the columns' rows on A.
        let stage = fb_core_gpu::scope!(trace, "M^x");
        let (qoji, owide) = (qoj as i32, obi * jbi);
        for (a, (_, pa)) in blocks.iter().enumerate() {
            if pa.is_empty() {
                continue;
            }
            let qai = pa.len() as i32;
            for kx in 0..3 {
                let m1k = part(&m1, kx * q * q + pa.start, q * q - pa.start);
                for s in 0..n_sides {
                    let (cs, slab) = (part(&cf, s * qoj, qoj), s * n3 * qoj + (3 * a + kx) * qoj);
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        qai,
                        owide,
                        qi,
                        -1.0,
                        &m1k,
                        qi,
                        &cs,
                        qi,
                        1.0,
                        &mut part_mut(&mut r, slab + pa.start, qoj - pa.start),
                        qi,
                    )?;
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        qi,
                        owide,
                        qai,
                        -1.0,
                        &m1k,
                        qi,
                        &part(&cs, pa.start, qoj - pa.start),
                        qi,
                        1.0,
                        &mut part_mut(&mut r, slab, qoj),
                        qi,
                    )?;
                }
                if coulomb {
                    for s in 0..2 * n_pairs {
                        let (t, dd) = (
                            ts[s / 2]
                                .as_mut()
                                .expect("a pair's Coulomb vectors' region"),
                            dds[s / 2]
                                .as_ref()
                                .expect("a pair's fitted vectors' region"),
                        );
                        let slab = (s % 2) * n3 * q + (3 * a + kx) * q;
                        let ds = part(dd, (s % 2) * q, q);
                        gpu.gemm(
                            OP_N,
                            OP_N,
                            qai,
                            1,
                            qi,
                            -1.0,
                            &m1k,
                            qi,
                            &ds,
                            qi,
                            1.0,
                            &mut part_mut(t, slab + pa.start, q - pa.start),
                            qi,
                        )?;
                        gpu.gemm(
                            OP_T,
                            OP_N,
                            qi,
                            1,
                            qai,
                            -1.0,
                            &m1k,
                            qi,
                            &part(&ds, pa.start, q - pa.start),
                            qi,
                            1.0,
                            &mut part_mut(t, slab, q),
                            qi,
                        )?;
                    }
                }
            }
        }
        stage.end([gpu.stream()])?;
        let stage = fb_core_gpu::scope!(trace, "trsm");
        fb_recipes::trsm(
            gpu,
            left,
            lower,
            OP_N,
            non_unit,
            qi,
            n_sides as i32 * n3i * owide,
            1.0,
            l_fac,
            qi,
            &mut part_mut(&mut r, 0, n_sides * n3 * qoj),
            qi,
        )?;
        if coulomb {
            for t in ts.iter_mut().flatten() {
                fb_recipes::trsm(
                    gpu,
                    left,
                    lower,
                    OP_N,
                    non_unit,
                    qi,
                    2 * n3i,
                    1.0,
                    l_fac,
                    qi,
                    t,
                    qi,
                )?;
            }
        }
        stage.end([gpu.stream()])?;
        let stage = fb_core_gpu::scope!(trace, "Gram");
        // Exchange's Gram matrix += −(r_Sᵀ r_T + r_Tᵀ r_S) a pair, −2 r_Sᵀ
        // r_S on one side.
        let products: &[(usize, usize, f64)] = match n_sides {
            1 => &[(0, 0, -2.0)],
            2 => &[(0, 1, -1.0), (1, 0, -1.0)],
            _ => &[(0, 1, -1.0), (1, 0, -1.0), (2, 3, -1.0), (3, 2, -1.0)],
        };
        for &(first, second, alpha) in products {
            gpu.gemm(
                OP_T,
                OP_N,
                n3i,
                n3i,
                qoji,
                alpha,
                &part(&r, first * n3 * qoj, n3 * qoj),
                qoji,
                &part(&r, second * n3 * qoj, n3 * qoj),
                qoji,
                1.0,
                &mut gram,
                n3i,
            )?;
        }
        stage.end([gpu.stream()])?;
        batch.end([gpu.stream()])?;
    }
    Ok(pairs)
}

/// A localized batch's columns `js` of `store` (`n_aux × n_occ × n_occ` at
/// C, [`EriManager::hessian`]'s layout), rotated by `rot` (U on the
/// device, `n_occ²`), and its gathered rows ([`Localized`]): returns the
/// rows as runs `(g, a, len)`, rows `a..a + len` at gathered rows `g..g +
/// len` in increasing order, and their count `ob`, and leaves in `cf` the
/// rotated columns over the gathered rows, `S′_ab` at `Q + n_aux (g + ob
/// jl)` for `b = j0 + jl` and row a gathered at g. `r`, `x` and the
/// pinned `h_pairs` (a column) and `h_x` are its scratch, which the walk
/// rewrites after it:
///
/// 1. `Ŝ = S U[:, js]`, `(n_aux n_occ) × jb`, through `cf` a run of at
///    most `columns` store columns at a time, then `S′_b = Ŝ_b U`, a
///    batch over b, at `r`'s second block of `n_aux n_occ jb`;
/// 2. `N = Lᵀ S′` at its third block, a panel of L's columns at a time
///    copied into `x` with their upper rows zeroed (the factor's buffer
///    keeps the metric's upper triangle), and `‖N_ab‖²` at its first;
/// 3. those down, the rows on the host, and `cf` packed from `S′` a run
///    at a time.
#[allow(clippy::too_many_arguments, reason = "a localized batch's inputs")]
#[allow(clippy::too_many_lines, reason = "the gathered rows, step for step")]
#[allow(clippy::type_complexity, reason = "the runs and their count, as above")]
fn gather(
    gpu: &GpuResources,
    ring: &ForkStream,
    (pinned, lp, h_pairs, h_x): (&mut PinnedBuf<u8>, &Regions, usize, usize),
    (store, tau): (&[f64], f64),
    (cf, r, x): (
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
        &mut impl DeviceSliceMut<f64>,
    ),
    (rot, l_fac): (&impl DeviceSlice<f64>, &DeviceBuf<f64>),
    (q, o, columns): (usize, usize, usize),
    js: &Range<usize>,
) -> Result<(Vec<(usize, usize, usize)>, usize)> {
    let (j0, jb) = (js.start, js.len());
    let whole = q * o * jb;
    let (qi, oi, jbi, qoi) = (q as i32, o as i32, jb as i32, (q * o) as i32);
    // Ŝ = S U[:, js], a run of store columns at a time through cf.
    for c0 in (0..o).step_by(columns) {
        let nc = columns.min(o - c0);
        ring.fork_from(gpu.stream())?;
        let mut h_col = pinned.tenant(&lp.span::<f64>(h_pairs, q * o));
        for c in 0..nc {
            h_col.copy_from_slice(&store[q * o * (c0 + c)..][..q * o]);
            let up = ring
                .stream()
                .upload(&mut part_mut(&mut *cf, q * o * c, q * o), h_col)?;
            h_col = ring_wait!(up)?;
        }
        drop(h_col);
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        gpu.gemm(
            OP_N,
            OP_N,
            qoi,
            jbi,
            nc as i32,
            1.0,
            &part(&*cf, 0, q * o * nc),
            qoi,
            &part(rot, c0 + o * j0, o * jb - c0),
            oi,
            if c0 == 0 { 0.0 } else { 1.0 },
            &mut part_mut(&mut *r, 0, whole),
            qoi,
        )?;
    }
    // S′_b = Ŝ_b U into the second block.
    {
        let (hat, mut turned) = split_at_mut(&mut *r, whole);
        gpu.gemm_strided_batched(
            OP_N,
            OP_N,
            qi,
            oi,
            oi,
            1.0,
            &hat,
            qi,
            (q * o) as i64,
            rot,
            oi,
            0,
            0.0,
            &mut part_mut(&mut turned, 0, whole),
            qi,
            (q * o) as i64,
            jbi,
        )?;
    }
    // N = Lᵀ S′ into the third block, a panel of L's lower columns at a
    // time, then ‖N_ab‖² into the first.
    let pw = q.min(x.len() / q);
    for p0 in (0..q).step_by(pw) {
        let pn = pw.min(q - p0);
        let mut panel = part_mut(&mut *x, 0, q * pn);
        gpu.stream().zero(&mut panel)?;
        for c in 0..pn {
            let col = p0 + c;
            gpu.stream().copy_device(
                &mut part_mut(&mut panel, q * c + col, q - col),
                &part(l_fac, col + q * col, q - col),
            )?;
        }
        let (turned, mut below) = split_at_mut(&mut *r, 2 * whole);
        gpu.gemm(
            OP_T,
            OP_N,
            pn as i32,
            oi * jbi,
            qi,
            1.0,
            &part(&*x, 0, q * pn),
            qi,
            &part(&turned, whole, whole),
            qi,
            0.0,
            &mut part_mut(&mut below, p0, whole - p0),
            qi,
        )?;
    }
    {
        let (mut first, rest) = split_at_mut(&mut *r, 2 * whole);
        let norms = part(&rest, 0, whole);
        gpu.gemm_strided_batched(
            OP_T,
            OP_N,
            1,
            1,
            qi,
            1.0,
            &norms,
            qi,
            q as i64,
            &norms,
            qi,
            q as i64,
            0.0,
            &mut part_mut(&mut first, 0, o * jb),
            1,
            1,
            oi * jbi,
        )?;
    }
    ring.fork_from(gpu.stream())?;
    let home = pinned.tenant(&lp.span::<f64>(h_x, o * jb));
    let home = ring_wait!(ring.stream().download(home, &part(&*r, 0, o * jb))?)?;
    ring.record_join()?;
    ring.join_into(gpu.stream())?;
    // Row a is kept when some b of the batch has a pair at or past τ, and
    // the batch's own rows always.
    let keep: Vec<bool> = (0..o)
        .map(|a| js.contains(&a) || (0..jb).any(|jl| home[a + o * jl] >= tau * tau))
        .collect();
    drop(home);
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    let mut ob = 0;
    for a in (0..o).filter(|&a| keep[a]) {
        match runs.last_mut() {
            Some((_, a0, len)) if *a0 + *len == a => *len += 1,
            _ => runs.push((ob, a, 1)),
        }
        ob += 1;
    }
    // cf packed from S′ a run at a time.
    let obi = (q * ob) as i32;
    for &(g, a, len) in &runs {
        let turned = part(&*r, whole + q * a, whole - q * a);
        gpu.geam(
            OP_N,
            OP_N,
            (q * len) as i32,
            jbi,
            1.0,
            &turned,
            qoi,
            0.0,
            &turned,
            qoi,
            &mut part_mut(&mut *cf, q * g, q * ob * jb - q * g),
            obi,
        )?;
    }
    Ok((runs, ob))
}

/// The ERI buffer and its staging while a coordinate's store is formed:
/// the fitted pairs c, `M^z c` and then `L⁻¹ M^z c`, and the two parts
/// solved together, `L⁻ᵀ X` and `L⁻ᵀ (B^[z] − ½ L⁻¹ M^z c)`, each
/// `n_aux n_occ²`; pinned, one column of them, `n_aux n_occ`.
struct StoreLayout {
    r: Regions,
    p: Regions,
    c: usize,
    t: usize,
    yw: usize,
    h_col: usize,
}

fn store_layout(d: &EriDims, o: usize) -> StoreLayout {
    let blk = d.n_aux * o * o;
    let (mut r, mut p) = (Regions::default(), Regions::default());
    StoreLayout {
        c: r.add::<f64>(blk),
        t: r.add::<f64>(blk),
        yw: r.add::<f64>(2 * blk),
        h_col: p.add::<f64>(d.n_aux * o),
        r,
        p,
    }
}

/// The atoms whose coordinates `coordinates` lie on.
fn atoms_of(coordinates: &Range<usize>) -> Range<usize> {
    coordinates.start / 3..(coordinates.end - 1) / 3 + 1
}

impl EriManager {
    /// The explicit pass of [`Self::hessian`] over a run of densities, each
    /// its own store and Coulomb pairs: density z's term `Σ Γ^z
    /// d²(mn|P)/dR_x dR_y`, Γ^z over `run[z]` as [`Self::hessian`] forms it,
    /// goes to slice z of `three_center`, `(3 n_atom)²` each at `x 3
    /// n_atom + y`, over its whole Γ^z or, with `exchange`, over its pairs'
    /// part there and its store's in `exchange`'s slice z, as
    /// [`HessianInto::exchange`]. The stores may differ in their factors,
    /// shape and scale; every density takes as many Coulomb pairs as the
    /// scratch was carved at. Up to `FB_THREE_CENTER_HESSIAN_MAX_DENSITIES`
    /// densities share a batch's launches of `ssd2eri3`'s several-density
    /// form, the second-derivative integrals formed once for all of them,
    /// each density's Γ a slab of the ERI buffer's batch; fewer where a
    /// batch of one aux shell of more does not fit, one at the least, so
    /// [`Self::three_center_least`] at the widest store is its least. A
    /// density's slice is the one [`Self::hessian`] gives at its store and
    /// pairs, but for the order of the kernels' adds. `scratch` is the
    /// Hessian's ([`Self::hessian_scratch`] at the pairs' count). It takes
    /// no lock: the GPU guards and the manager's come in `held`. It writes
    /// the slices and keeps nothing of the caller's. The cubics call it at
    /// their first-order stores ([`Self::cubic_first_order`]).
    ///
    /// # Errors
    /// A launch's, a copy's or the library's failure; `Unsupported` past
    /// the derivative kernels' reach ([`Self::derivatives_reach`]), or when
    /// no batch of one aux shell fits the ERI buffer.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved `scratch`, or a
    /// pass at another count of Coulomb pairs.
    #[allow(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(lt!(0, run.len()), "the run is at least one density")]
    #[debug_requires(
        run.iter().all(|(store, pairs)| {
            [store.left.len(), store.right.len()].iter().all(|len| {
                len % dims.n_ao == 0 && dims.n_ao <= *len && *len <= dims.n_ao * dims.n_ao
            }) && store.slab.len() * dims.n_ao * dims.n_ao
                == dims.n_aux * store.left.len() * store.right.len()
                && pairs.len() == run[0].1.len()
                && pairs.iter().all(|(d, density)| {
                    d.len() == dims.n_aux && density.len() == dims.n_ao * dims.n_ao
                })
        }),
        "each store is n_aux × n_l × k with whole factors, and each density takes as many \
         pairs as the first, each n_aux against n_ao × n_ao"
    )]
    #[debug_requires(
        eq!(three_center.0.len(), run.len() * Kernel::Hessian.len(bases.0.natoms() as usize))
            && three_center.1.as_ref().is_none_or(|h| h.len() == three_center.0.len()),
        "each term is a (3 n_atom)² slice a density"
    )]
    #[debug_requires(lt!(0, bases.0.natoms()), "a molecule of at least one atom")]
    #[track_caller]
    pub fn hessian_run(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: &mut ResidentScratch<'_>,
        run: &[(Store<'_>, &[CoulombPair<'_>])],
        three_center: (&mut [f64], Option<&mut [f64]>),
    ) -> Status {
        let d = dims;
        Self::derivatives_reach(d)?;
        let (three_center, mut exchange) = three_center;
        let n_atom = bases.0.natoms() as usize;
        let (hl, n2) = (Kernel::Hessian.len(n_atom), d.n_ao * d.n_ao);
        let pairs = run[0].1.len();
        let shapes: Vec<(usize, usize)> = (run.iter())
            .map(|(s, _)| (s.left.len() / d.n_ao, s.right.len() / d.n_ao))
            .collect();
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let mut gpus = held.all_gpus();
        let n_gpus = gpus.len();
        let threshold = self.threshold;
        let stage = fb_core_gpu::scope!("records");
        let (lease, past, carved) = scratch.parts("hessian", |c| matches!(c, Carved::Hessian(_)));
        if matches!(carved, Carved::Nothing) {
            *carved = Carved::Hessian(fan_out(
                gpus.iter_mut().collect(),
                |gpu: &mut &mut GpuResources| {
                    OnGpu::carve(d, bases, threshold, gpu, (lease, past), pairs)
                },
            )?);
        }
        let Carved::Hessian(ons) = carved else {
            unreachable!("the scratch holds a pass's tenants")
        };
        stage.end(gpus.iter().map(|gpu| gpu.stream()))?;
        let split = exchange.is_some();
        let mut done = 0;
        while done < run.len() {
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
                    (split, false),
                )
            }) else {
                return Err(Error::unsupported(
                    "[eri] mem_per_gpu: no Hessian batch of one aux shell fits the ERI buffer; \
                     raise it",
                ));
            };
            p.pairs_a_density = pairs;
            let dens = p.dens;
            let chunk = &run[done..done + dens];
            let coulomb: Vec<CoulombPair<'_>> = chunk
                .iter()
                .flat_map(|(_, pairs)| pairs.iter().copied())
                .collect();
            let work: Vec<_> = gpus.iter_mut().zip(ons.iter_mut()).collect();
            fan_out(work, |(gpu, on)| on.prepare(gpu, &coulomb, d.n_aux))?;
            // Each density's pairs' densities and its two factors to the
            // other GPUs through the host.
            let srcs: Vec<Part<'_, f64>> = (chunk.iter())
                .flat_map(|(s, pairs)| (pairs.iter().map(|pair| pair.1)).chain([s.left, s.right]))
                .collect();
            copy_parts(&mut state, gpus[GPU0], &p.gl, &srcs)?;
            let slabs: Vec<(&[f64], f64)> = chunk.iter().map(|(s, _)| (s.slab, s.scale)).collect();
            let stage = fb_core_gpu::scope!("explicit pass");
            let work: Vec<_> = (gpus.iter_mut().zip(state.iter_mut()))
                .zip(ons.iter_mut())
                .collect();
            fan_out(work, |((gpu, st), on)| {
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
                explicit(&p, share_of, gpu, st, on, &mine, &slabs, false)
            })?;
            stage.end(gpus.iter().map(|gpu| gpu.stream()))?;
            drop(p);
            // The sums over the GPUs in GPU order, on the host, onto gpu0's
            // host end, which the next pass zeroes on the device first.
            let (on0, rest) = ons.split_first_mut().expect("at least one GPU");
            let h_h = on0
                .h_h
                .as_mut()
                .expect("the accumulators' host end is home");
            for on in rest {
                let h = on.h_h.as_ref().expect("the accumulators' host end is home");
                h_h.iter_mut().zip(h.iter()).for_each(|(s, x)| *s += x);
            }
            let len = hl * dens;
            three_center[hl * done..][..len].copy_from_slice(&h_h[..len]);
            if let Some(h_k) = exchange.as_deref_mut() {
                h_k[hl * done..][..len].copy_from_slice(&h_h[len..2 * len]);
            }
            done += dens;
        }
        Ok(())
    }

    /// The `(device, pinned)` bytes of [`Self::cubic_first_order`] at
    /// `n_occ` occupied orbitals on `n_gpus` GPUs, at a run of one
    /// coordinate: the most any of its passes takes, the explicit pass at
    /// a store of `n_occ × 2 n_occ` and two Coulomb pairs
    /// ([`Self::three_center_least`]), the cross terms with a partner of
    /// their own ([`Self::hessian_least`] at two columns), the zeroth-order
    /// transform and the fitted derivative transform between the occupied
    /// orbitals, and a coordinate's store formed on gpu0, `4 n_aux n_occ²`
    /// doubles and one column pinned. What a plan that calls it hands
    /// [`Self::new`] as its `least`; a wider run takes nothing more of the
    /// ERI buffer, since its blocks are the caller's
    /// ([`Self::cubic_first_order_work`]).
    #[must_use]
    pub fn cubic_first_order_least(
        dims: &EriDims,
        aux: &BasisSet,
        n_occ: usize,
        n_gpus: usize,
    ) -> (usize, usize) {
        let o = n_occ;
        let s = store_layout(dims, o);
        [
            Self::three_center_least(dims, aux, (o, 2 * o), 2, n_gpus),
            Self::hessian_least(dims, aux, o, 2),
            Self::transform_least(dims, (o, o)),
            Self::transform_derivative_least(dims, aux, (o, o)),
            (s.r.bytes(), s.p.bytes()),
        ]
        .into_iter()
        .fold((0, 0), |(a, b), (x, y)| (a.max(x), b.max(y)))
    }

    /// Refuse a plan whose `[eri] mem_per_gpu` is under
    /// [`Self::cubic_first_order_least`], or whose store passes a BLAS
    /// call's 32-bit extent: the plan's question at a run of one
    /// coordinate, which a caller's `mem_budget` asks before any device
    /// work. With the key unset only the extent is asked: the buffer is
    /// raised to the least ("Sizing", on [`EriManager`]).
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
    /// let least = EriManager::cubic_first_order_least(&dims, &aux, 4, 1).0 as u64;
    /// let fits = |limit| EriManager::cubic_first_order_fits(&dims, &aux, 4, 1, limit);
    /// assert!(fits(Some(least)).is_ok());
    /// assert!(fits(Some(least - 1)).is_err());
    /// assert!(fits(None).is_ok());
    /// ```
    ///
    /// # Errors
    /// `Unsupported`, naming `[eri] mem_per_gpu`, its value and the bytes
    /// of the least; or naming the extent past 32 bits.
    pub fn cubic_first_order_fits(
        dims: &EriDims,
        aux: &BasisSet,
        n_occ: usize,
        n_gpus: usize,
        mem_per_gpu: Option<u64>,
    ) -> Status {
        let least = Self::cubic_first_order_least(dims, aux, n_occ, n_gpus).0;
        if let Some(limit) = mem_per_gpu
            && limit < least as u64
        {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu = {limit}: the cubic's first-order explicit pass and cross \
                 terms over {n_occ} occupied orbitals take {least} bytes of the ERI buffer at a \
                 run of one coordinate; raise it"
            )));
        }
        let wide = (2 * dims.n_aux)
            .checked_mul(n_occ * n_occ)
            .is_some_and(|e| e <= i32::MAX as usize);
        if !wide {
            return Err(Error::unsupported(format!(
                "eri: the cubic's first-order store over {n_occ} occupied orbitals has an extent \
                 past the 32-bit indices of its BLAS calls"
            )));
        }
        Ok(())
    }

    /// The caller's buffers of [`Self::cubic_first_order`] at runs of at
    /// most `width` coordinates of `n_atom` atoms and `n_occ` occupied
    /// orbitals, `(device, host)` doubles: on gpu0, the fitted derivative
    /// blocks of the atoms such a run lies on (three a atom, `n_aux n_occ²`
    /// each), two right factors `n_ao × 2 n_occ` and, for each of `m`
    /// coordinates whose explicit passes share a launch, its own `n_ao × 2
    /// n_occ` and `D^z`, `n_ao²`; on the host, five blocks of `n_aux n_occ²`,
    /// the zeroth-order transform's and two stores of two blocks each, and
    /// each of the `m` coordinates' explicit store of two. `m` is the width,
    /// at most `FB_THREE_CENTER_HESSIAN_MAX_DENSITIES`.
    #[must_use]
    pub fn cubic_first_order_work(
        dims: &EriDims,
        n_atom: usize,
        n_occ: usize,
        width: usize,
    ) -> (usize, usize) {
        let (n, blk) = (dims.n_ao, dims.n_aux * n_occ * n_occ);
        // A run of w coordinates lies on at most ⌊(w + 4) / 3⌋ atoms.
        let atoms = ((width + 4) / 3).min(n_atom);
        let m = width.clamp(1, MAX_DENSITIES);
        (
            3 * atoms * blk + 4 * n * n_occ + m * (2 * n * n_occ + n * n),
            (5 + 2 * m) * blk,
        )
    }

    /// The cubic's first-order explicit pass and cross terms over a run of
    /// coordinates z (`docs/cubic.md`, "The passes", items 2 and 3): the
    /// derivative along z, at fixed integrals, of [`Self::hessian`]'s
    /// explicit term and cross terms at the DF-RHF Hessian's stores, slice z
    /// of each `(3 n_atom)³` accumulator. With C the occupied orbitals,
    /// `C^z = C U^z_o` their first order, and the fit's d and c,
    ///
    /// ```text
    /// Γ^z_P  = d^z_P D + d_P D^z − 2 (c_P(C^z, C) + c_P(C, C^z) + c^z_P(C, C))
    /// D^z    = 2 (C^z Cᵀ + C C^zᵀ),   d^z = 2 Σ_i c^z_ii
    /// c^z    = c^z_U + c^z_Uᵀ + c^z_R
    /// c^z_U  = M⁻¹ (C | ·P | C^z)                              the orbitals' part
    /// c^z_R  = L⁻ᵀ r^z = M⁻¹ (T^z − M^z c)                     the integrals' part
    /// ```
    ///
    /// `docs/cubic.md`'s `c^x_ij = M⁻¹ (R^x_ij + (U^xᵀ T + Tᵀ U^x)_ij)`.
    /// Slice z of `into.three_center` is `Σ Γ^z d²(mn|P)/dR_x dR_y`, and of
    /// `into.cross` the derivative of the cross terms' Coulomb `t^xᵀ t^y`
    /// and exchange `−2 Σ_ij r^xᵀ_ij r^y_ij`, `t^x` and `r^x` at
    /// `(C(δ), c(δ), d(δ))`: `t'^xᵀ t^y + t^xᵀ t'^y` and `−2 Σ (r'^x · r^y +
    /// r^x · r'^y)`, `t' = L⁻¹ (g^x(D^z) − M^x d^z)` and `r' = L⁻¹
    /// (T^x[C^z, C] + T^x[C, C^z] − M^x c^z)`.
    ///
    /// `fit` is `((c, d), C, D)`: c the fitted occupied pairs on the host,
    /// `n_aux × n_occ × n_occ` as [`Self::hessian`]'s store, d `2 Σ_i c_ii`,
    /// C `n_ao × n_occ` and `D = 2 C Cᵀ` on gpu0. `m1` is `M¹` on gpu0, as
    /// [`HessianInto::cross`] takes it. `first_order` is the run's `C^z`,
    /// `n_ao × n_occ` a coordinate in the run's order on gpu0: the caller's
    /// `C U^z_o`, U^z's occupied columns, `−½ S^z` on the occupied rows
    /// and the CPHF's solution on the virtual. `scratch` is the Hessian's
    /// resident scratch, carved at two Coulomb pairs
    /// ([`Self::hessian_scratch`]), then the fitted derivative transform's
    /// ([`Self::transform_derivative_scratch`]) past it on gpu0. `work` is
    /// the caller's `(device, host)` buffers of
    /// [`Self::cubic_first_order_work`] at the run's width, the device one
    /// on gpu0: the run's derivative blocks, the factors and `D^z`, and on
    /// the host each coordinate's stores, which the explicit pass reads
    /// from there as it reads the Hessian's. It takes no lock: the GPU
    /// guards and the manager's come in `held`. It writes `into` and the
    /// work, and keeps nothing of the caller's.
    ///
    /// `into` is the caller's accumulators on the host, `((three_center,
    /// exchange), [coulomb, exchange], d^z, c^z)`, of which the call writes
    /// its run's slices alone: `Σ Γ^z d²(mn|P)/dR_x dR_y`, `(3 n_atom)³`
    /// hartree/bohr³, slice z at `z (3 n_atom)²` and its element `(x, y)`
    /// at `x 3 n_atom + y`, over the whole Γ^z or, with the second given,
    /// over the Coulomb pairs' part there and the stores' in the second, as
    /// [`HessianInto::exchange`]; the cross terms' derivative, Coulomb's
    /// and exchange's, each laid out as the first; `d^z`, `n_aux × 3
    /// n_atom`, column z at `z n_aux`; and the run's fitted first-order
    /// pairs `c^z`, `n_aux × n_occ²` a coordinate in the run's order, pair
    /// `(i, j)` at column `i + n_occ j` as c's, which the caller's metric
    /// weight `Σ_ij (c^z_ij c_ijᵀ + c_ij c^zᵀ_ij)` reads. The first two
    /// are each the caller's to ask: without the cross terms their walk is
    /// not made, and without the explicit pass too the call is the run's
    /// fit alone, `d^z` and `c^z`, its derivative blocks, transforms and
    /// stores.
    ///
    /// # The call
    ///
    /// 1. **The run's derivative blocks**: [`Self::transform_derivative`]
    ///    between C and C over the atoms the run lies on, one run of them,
    ///    `B^[z] = r^z + ½ m^z B` in the work.
    /// 2. **Each coordinate z**, in order:
    ///    - [`Self::transform`] between `C^z` and C, `X = (C | B | C^z)`;
    ///    - on gpu0 in the ERI buffer, `M^z c` by two gemms from `M¹`'s rows
    ///      on z's atom, `L⁻¹` on it, then `L⁻ᵀ` over `[X, B^[z] − ½ L⁻¹ M^z
    ///      c]` at once: `c^z_U` and `c^z_R`, down to the host, where `c^z`
    ///      and `d^z` are summed;
    ///    - with the explicit pass asked, `D^z` by two gemms, the right
    ///      factors, and one [`Self::hessian`] call: the explicit pass over
    ///      the store `[2 c | c^z]` between C and `[C^z | C]` at s = −1 and
    ///      the pairs `(d^z, D)` and `(d, D^z)`, which is Γ^z since `(mn|P)`
    ///      is symmetric in m and n; and, asked, the cross terms of the
    ///      store `[c | c]` between C and `[C | C]` with `(d, D)` against the
    ///      partner
    ///      `[2 c^z_U | c^z_R]` between C and `[2 C^z | 0]` with
    ///      `(d^z, D^z)`, half the derivative: the partner's r is `r'` (its
    ///      second block's zero factor leaves `−L⁻¹ M^x c^z_R`), paired with
    ///      `r` twice. Its cross slices are doubled.
    /// 3. **Without the cross terms**, the explicit passes share launches:
    ///    each coordinate's store, right factor and `D^z` fill a
    ///    slot of the work, and once `FB_THREE_CENTER_HESSIAN_MAX_DENSITIES`
    ///    slots are full, or the run ends, one [`Self::hessian_run`] takes
    ///    their Γ^z as the densities of `ssd2eri3`'s several-density form, the
    ///    second-derivative integrals formed once for all of them; each
    ///    coordinate's slice is the one its own [`Self::hessian`] call
    ///    gives, but for the order of the kernels' adds.
    ///
    /// Every pass is the Hessian's or a transform's, dealt across the GPUs
    /// as theirs are, so no sum depends on the device count, and a
    /// coordinate's slices do not depend on the run it is in but by the
    /// order of the derivative kernels' atomic adds. A coordinate costs a
    /// transform, an explicit pass at twice the Hessian's store (a share of
    /// one, without the cross terms), and a cross
    /// walk at twice its columns on two sides, each pass as asked; the
    /// run's derivative transform is paid once.
    ///
    /// # Errors
    /// What each pass returns: a launch's, a copy's or the library's
    /// failure, `Unsupported` past the derivative kernels' reach
    /// ([`Self::derivatives_reach`]), or when the ERI buffer holds no batch
    /// of one of them; and `Unsupported` when it does not hold a
    /// coordinate's store: make the manager with
    /// [`Self::cubic_first_order_least`].
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If another kind of call carved either scratch,
    /// or the Hessian's at another count of Coulomb pairs.
    #[allow(
        clippy::too_many_arguments,
        reason = "a manager's call, its inputs spelled out"
    )]
    #[allow(clippy::too_many_lines, reason = "the call, step for step")]
    #[allow(
        clippy::type_complexity,
        reason = "a manager call's inputs spelled out, as the Hessian's store"
    )]
    #[debug_requires(
        held.taken().contains(&LockId::Manager(ManagerId::Eri)),
        "the caller declared the manager's lock"
    )]
    #[debug_requires(
        fit.1.len().is_multiple_of(dims.n_ao)
            && lt!(0, fit.1.len())
            && 2 * fit.1.len() <= dims.n_ao * dims.n_ao,
        "C is n_ao × n_occ, n_occ at least 1 and 2 n_occ at most n_ao"
    )]
    #[debug_requires(
        fit.0.0.len() * dims.n_ao * dims.n_ao == dims.n_aux * fit.1.len() * fit.1.len()
            && fit.0.1.len() == dims.n_aux
            && fit.2.len() == dims.n_ao * dims.n_ao,
        "c is n_aux × n_occ × n_occ, d n_aux and D n_ao²"
    )]
    #[debug_requires(eq!(m1.len(), 3 * dims.n_aux * dims.n_aux), "M¹ is 3 n_aux²")]
    #[debug_requires(
        lt!(run.0.start, run.0.end) && le!(run.0.end, 3 * bases.0.natoms() as usize),
        "the run is at least one of the molecule's coordinates"
    )]
    #[debug_requires(
        eq!(run.1.len(), fit.1.len() * run.0.len()),
        "the first order is n_ao × n_occ a coordinate of the run"
    )]
    #[debug_requires(
        le!(
            3 * atoms_of(&run.0).len() * dims.n_aux * (fit.1.len() / dims.n_ao).pow(2)
                + 4 * fit.1.len()
                + run.0.len().min(MAX_DENSITIES) * (2 * fit.1.len() + dims.n_ao * dims.n_ao),
            work.0.len()
        ) && le!(
            (5 + 2 * run.0.len().min(MAX_DENSITIES))
                * dims.n_aux
                * (fit.1.len() / dims.n_ao).pow(2),
            work.1.len()
        ),
        "the work holds the run's blocks, factors and D^z, and its store blocks"
    )]
    #[debug_requires(
        into.0.as_ref().is_none_or(|(t, e)| {
            t.len() == (3 * bases.0.natoms() as usize).pow(3)
                && e.as_ref().is_none_or(|e| e.len() == t.len())
        }) && into.1.as_ref().is_none_or(|[j, k]| {
            j.len() == (3 * bases.0.natoms() as usize).pow(3) && k.len() == j.len()
        }) && into.2.len() == 3 * bases.0.natoms() as usize * dims.n_aux,
        "each term asked is (3 n_atom)³ and d^z n_aux × 3 n_atom"
    )]
    #[debug_requires(
        into.0.is_some() || into.1.is_none(),
        "the cross terms are asked with the explicit pass"
    )]
    #[debug_requires(
        into.3.len() * dims.n_ao * dims.n_ao
            == dims.n_aux * fit.1.len() * fit.1.len() * run.0.len(),
        "c^z is n_aux × n_occ² a coordinate of the run"
    )]
    #[debug_requires(
        le!(Self::reached(dims, || {
            Self::cubic_first_order_least(dims, bases.1, fit.1.len() / dims.n_ao, 1)
        }).0, self.least.0) && le!(Self::reached(dims, || {
            Self::cubic_first_order_least(dims, bases.1, fit.1.len() / dims.n_ao, 1)
        }).1, self.least.1),
        "the manager was made at this call's least: its caller declared its demand"
    )]
    #[track_caller]
    pub fn cubic_first_order(
        &self,
        dims: &EriDims,
        bases: (&BasisSet, &BasisSet),
        held: &mut Held<'_>,
        scratch: [&mut ResidentScratch<'_>; 2],
        fit: ((&[f64], &[f64]), Part<'_, f64>, Part<'_, f64>),
        m1: Part<'_, f64>,
        run: (Range<usize>, Part<'_, f64>),
        work: (&mut impl DeviceSliceMut<f64>, &mut [f64]),
        into: (
            Option<(&mut [f64], Option<&mut [f64]>)>,
            Option<[&mut [f64]; 2]>,
            &mut [f64],
            &mut [f64],
        ),
    ) -> Status {
        let d = dims;
        let ((c, dv), c_o, density) = fit;
        let (coordinates, first_order) = run;
        let (dev, host) = work;
        let [h_scratch, t_scratch] = scratch;
        let (n, q) = (d.n_ao, d.n_aux);
        let o = c_o.len() / n;
        let (no, blk) = (n * o, q * o * o);
        let n3 = 3 * bases.0.natoms() as usize;
        let slice = n3 * n3;
        let atoms = atoms_of(&coordinates);

        // The explicit passes share launches, a slot a coordinate, unless the
        // cross terms are asked, which go a coordinate a Hessian call.
        let (explicit, mut cross, fitted, stores) = into;
        let slots = if cross.is_some() {
            1
        } else {
            coordinates.len().min(MAX_DENSITIES)
        };

        // The work: the run's derivative blocks, then the cross store's and
        // the partner's right factors, and each slot's explicit right factor
        // and D^z.
        let blocks_len = 3 * atoms.len() * blk;
        let (mut blocks, mut rest) = split_at_mut(&mut *dev, blocks_len);
        let (mut r_a, mut rest) = split_at_mut(&mut rest, 2 * no);
        let (mut r_x, mut rest) = split_at_mut(&mut rest, 2 * no);
        let (mut r_e, mut d_z) = split_at_mut(&mut rest, 2 * no * slots);
        let mut d_z = part_mut(&mut d_z, 0, n * n * slots);
        // The host's: X, the partner [2 c^z_U | c^z_R] and the cross store
        // [c | c], then each slot's explicit store [2 c | c^z].
        let (x, rest) = host.split_at_mut(blk);
        let (s_x, rest) = rest.split_at_mut(2 * blk);
        let (s_a, rest) = rest.split_at_mut(2 * blk);
        let s_e = &mut rest[..2 * blk * slots];

        // 1. The run's derivative blocks.
        self.transform_derivative(
            d,
            bases,
            held,
            t_scratch,
            atoms.clone(),
            (c_o, o),
            (c_o, o),
            m1,
            (&mut blocks, atoms.len()),
            |_, _, _| Ok(()),
        )?;
        let (mut three_center, mut exchange) = explicit.map_or((None, None), |(t, e)| (Some(t), e));
        // Each slot's explicit store's 2 c for the explicit pass, and the
        // cross store [c | c] and its factors [C | C] for the cross terms.
        if three_center.is_some() {
            for slot in s_e.chunks_mut(2 * blk) {
                slot[..blk]
                    .iter_mut()
                    .zip(c)
                    .for_each(|(t, v)| *t = 2.0 * v);
            }
        }
        if cross.is_some() {
            s_a.chunks_mut(blk).for_each(|to| to.copy_from_slice(c));
            let gpu = held.gpu(GPU0);
            for half in 0..2 {
                gpu.stream()
                    .copy_device(&mut part_mut(&mut r_a, half * no, no), &c_o)?;
            }
        }

        let aux_blocks = atom_blocks(bases.1);
        let last = coordinates.end - 1;
        for (zl, z) in coordinates.clone().enumerate() {
            let stage = fb_core_gpu::scope!("first-order store");
            let slot = zl % slots;
            let cz = part(&first_order, no * zl, no);
            // X_Q,ij = (C_i | Q | C^z_j), the store's layout at left C.
            self.transform(d, bases.0, held, (cz, o), (c_o, o), (None, &mut *x))?;
            // c^z_U and c^z_R on gpu0, into the partner's two blocks.
            let bz = part(&blocks, (z - 3 * atoms.start) * blk, blk);
            self.first_order_store(
                d,
                held.gpu(GPU0),
                (z, &aux_blocks[z / 3].1),
                (c, &*x, o),
                (bz, m1),
                &mut *s_x,
            )?;
            let (u, rz) = s_x.split_at_mut(blk);
            let fz = &mut fitted[q * z..q * (z + 1)];
            fz.fill(0.0);
            let s_z = &mut s_e[2 * blk * slot + blk..2 * blk * (slot + 1)];
            for b in 0..o {
                for a in 0..o {
                    let (ab, ba) = (q * (a + o * b), q * (b + o * a));
                    for p in 0..q {
                        s_z[ab + p] = u[ab + p] + u[ba + p] + rz[ab + p];
                    }
                }
            }
            for i in 0..o {
                let ii = q * (i + o * i);
                for p in 0..q {
                    fz[p] += 2.0 * s_z[ii + p];
                }
            }
            stores[blk * zl..blk * (zl + 1)].copy_from_slice(s_z);
            let Some(three_center) = three_center.as_deref_mut() else {
                // Neither the explicit pass nor the cross terms: the run's
                // fit alone.
                stage.end([held.gpu(GPU0).stream()])?;
                continue;
            };
            // D^z = 2 (C^z Cᵀ + C C^zᵀ), and the factors [C^z | C] and, for
            // the cross terms, [2 C^z | 0], beside the partner's 2 c^z_U.
            {
                let gpu = held.gpu(GPU0);
                let (ni, oi) = (n as i32, o as i32);
                let mut d_zs = part_mut(&mut d_z, n * n * slot, n * n);
                for (first, second, beta) in [(&cz, &c_o, 0.0), (&c_o, &cz, 1.0)] {
                    gpu.gemm(
                        OP_N, OP_T, ni, ni, oi, 2.0, first, ni, second, ni, beta, &mut d_zs, ni,
                    )?;
                }
                let at = 2 * no * slot;
                gpu.stream()
                    .copy_device(&mut part_mut(&mut r_e, at, no), &cz)?;
                gpu.stream()
                    .copy_device(&mut part_mut(&mut r_e, at + no, no), &c_o)?;
                if cross.is_some() {
                    u.iter_mut().for_each(|v| *v *= 2.0);
                    gpu.geam(
                        OP_N,
                        OP_N,
                        ni,
                        oi,
                        2.0,
                        &cz,
                        ni,
                        0.0,
                        &cz,
                        ni,
                        &mut part_mut(&mut r_x, 0, no),
                        ni,
                    )?;
                    gpu.stream().zero(&mut part_mut(&mut r_x, no, no))?;
                }
                stage.end([gpu.stream()])?;
            }

            let Some([j, k]) = cross.as_mut() else {
                // The explicit passes of the slots filled so far, once the
                // slots are full or the run ends: a launch over their Γ^z.
                if slot + 1 < slots && z < last {
                    continue;
                }
                let z0 = z - slot;
                let filled = z0..z + 1;
                let densities: Vec<_> = filled
                    .clone()
                    .enumerate()
                    .map(|(i, zi)| {
                        let pairs: [CoulombPair<'_>; 2] = [
                            (&fitted[q * zi..q * (zi + 1)], density),
                            (dv, part(&d_z, n * n * i, n * n)),
                        ];
                        (pairs, part(&r_e, 2 * no * i, 2 * no))
                    })
                    .collect();
                let range = slice * z0..slice * (z + 1);
                let run: Vec<_> = (densities.iter().zip(s_e.chunks(2 * blk)))
                    .map(|((pairs, right), slab)| (Store::new(slab, c_o, *right, -1.0), &pairs[..]))
                    .collect();
                self.hessian_run(
                    d,
                    bases,
                    held,
                    h_scratch,
                    &run,
                    (
                        &mut three_center[range.clone()],
                        exchange.as_mut().map(|h| &mut h[range]),
                    ),
                )?;
                continue;
            };

            // The explicit pass at Γ^z and the cross terms' derivative.
            let at = z * slice;
            let (dz_host, dz_dev) = (&fitted[q * z..q * (z + 1)], part(&d_z, 0, n * n));
            let (r_a, r_e, r_x) = (
                part(&r_a, 0, 2 * no),
                part(&r_e, 0, 2 * no),
                part(&r_x, 0, 2 * no),
            );
            let side_a = CrossSide {
                slab: s_a,
                left: c_o,
                right: r_a,
                coulomb: (dv, density),
            };
            let side_x = CrossSide {
                slab: s_x,
                left: c_o,
                right: r_x,
                coulomb: (dz_host, dz_dev),
            };
            let (j, k) = (&mut j[at..at + slice], &mut k[at..at + slice]);
            self.hessian(
                d,
                bases,
                held,
                h_scratch,
                &[(dz_host, density), (dv, dz_dev)],
                Store {
                    slab: &s_e[..2 * blk],
                    left: c_o,
                    right: r_e,
                    scale: -1.0,
                },
                HessianInto {
                    three_center: &mut three_center[at..at + slice],
                    exchange: exchange.as_mut().map(|h| &mut h[at..at + slice]),
                    gradient: None,
                    cross: Some((m1, &[[side_a, side_x]], [&mut *j, &mut *k])),
                    localized: None,
                },
            )?;
            j.iter_mut().chain(k.iter_mut()).for_each(|v| *v *= 2.0);
        }
        Ok(())
    }

    /// A coordinate z's two parts of `c^z` on gpu0, in the ERI buffer
    /// ([`store_layout`]): c and `X` up a column at a time, `t = M^z c`
    /// from `M¹[k]`'s rows on z's atom's aux functions `pa` and their
    /// transpose, `t = L⁻¹ t`, then `w = B^[z] − ½ t` beside `y = X`, and
    /// `L⁻ᵀ` over both; `[y, w]` down into `out`, `2 n_aux n_occ²`.
    #[allow(clippy::too_many_lines, reason = "the store, step for step")]
    fn first_order_store(
        &self,
        d: &EriDims,
        gpu: &GpuResources,
        (z, pa): (usize, &Range<usize>),
        (c, x, o): (&[f64], &[f64], usize),
        (bz, m1): (Part<'_, f64>, Part<'_, f64>),
        out: &mut [f64],
    ) -> Status {
        let q = d.n_aux;
        let blk = c.len();
        let col = q * o;
        let l = store_layout(d, o);
        let mut state = self
            .state
            .try_lock()
            .expect("the manager's state is reached under the manager's lock alone");
        let st = &mut state[GPU0];
        if l.r.bytes() > st.buf.len() || l.p.bytes() > st.pinned.len() {
            return Err(Error::unsupported(format!(
                "[eri] mem_per_gpu: the cubic's first-order store takes {} bytes of the ERI \
                 buffer and {} of its pinned staging, and they hold {} and {}; raise it, and make \
                 the manager with EriManager::cubic_first_order_least",
                l.r.bytes(),
                l.p.bytes(),
                st.buf.len(),
                st.pinned.len()
            )));
        }
        let ring: &ForkStream = &st.ring[0];
        let (buf, pinned) = (&mut st.buf, &mut st.pinned);
        let mut cd = buf.tenant(&l.r.span::<f64>(l.c, blk));
        let mut t = buf.tenant(&l.r.span::<f64>(l.t, blk));
        let mut yw = buf.tenant(&l.r.span::<f64>(l.yw, 2 * blk));
        // c and X up, a column at a time, behind the GPU's work so far.
        ring.fork_from(gpu.stream())?;
        let mut h_col = pinned.tenant(&l.p.span::<f64>(l.h_col, col));
        for (from, to) in [(c, &mut cd), (x, &mut yw)] {
            for j in 0..o {
                h_col.copy_from_slice(&from[col * j..col * (j + 1)]);
                let up = ring
                    .stream()
                    .upload(&mut part_mut(&mut *to, col * j, col), h_col)?;
                h_col = ring_wait!(up)?;
            }
        }
        ring.record_join()?;
        ring.join_into(gpu.stream())?;
        // t = M^z c: M¹[k]'s rows on the atom against c, and their
        // transpose against c's rows on the atom.
        let (qi, oo) = (q as i32, (o * o) as i32);
        let (qa, k) = (pa.len() as i32, z % 3);
        let m1k = part(&m1, k * q * q, q * q);
        gpu.gemm(
            OP_T,
            OP_N,
            qi,
            oo,
            qa,
            1.0,
            &part(&m1k, pa.start, q * q - pa.start),
            qi,
            &part(&cd, pa.start, blk - pa.start),
            qi,
            0.0,
            &mut t,
            qi,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            qa,
            oo,
            qi,
            1.0,
            &part(&m1k, pa.start, q * q - pa.start),
            qi,
            &cd,
            qi,
            1.0,
            &mut part_mut(&mut t, pa.start, blk - pa.start),
            qi,
        )?;
        let (left, lower, non_unit) = (
            wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT,
            wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER,
            wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT,
        );
        let l_fac = &self.l[GPU0];
        fb_recipes::trsm(
            gpu, left, lower, OP_N, non_unit, qi, oo, 1.0, l_fac, qi, &mut t, qi,
        )?;
        // w = B^[z] − ½ L⁻¹ M^z c, then L⁻ᵀ over [X, w].
        gpu.geam(
            OP_N,
            OP_N,
            qi,
            oo,
            1.0,
            &bz,
            qi,
            -0.5,
            &t,
            qi,
            &mut part_mut(&mut yw, blk, blk),
            qi,
        )?;
        fb_recipes::trsm(
            gpu,
            left,
            lower,
            OP_T,
            non_unit,
            qi,
            2 * oo,
            1.0,
            l_fac,
            qi,
            &mut yw,
            qi,
        )?;
        // Both down, a column at a time.
        ring.fork_from(gpu.stream())?;
        for j in 0..2 * o {
            let down = ring.stream().download(h_col, &part(&yw, col * j, col))?;
            h_col = ring_wait!(down)?;
            out[col * j..col * (j + 1)].copy_from_slice(&h_col);
        }
        ring.record_join()?;
        ring.join_into(gpu.stream())
    }
}

#[cfg(test)]
mod tests {
    //! The cross terms' batches against their ERI buffer (host arithmetic,
    //! no device).

    use super::*;

    /// Water in cc-pVDZ with cc-pVDZ-JKFIT: its dimensions and aux basis.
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

    /// [`EriManager::hessian_least`] at one column gives a batch of one
    /// column, at every column one walk, evened over the walks between
    /// (three columns of five fit: two walks, three columns a batch), at
    /// least one walk a GPU, and a byte less than one column, of either
    /// kind, is refused (the call's `Unsupported`). A store with a partner
    /// of its own at `k = n_mo` columns takes one column a batch at the
    /// least of two, and none at the least of one. U is held over the
    /// walks only in a room that holds it at no more walks.
    #[test]
    fn the_least_holds_one_column_and_a_byte_less_is_refused() {
        let (d, aux) = &water();
        let (o, n_atom) = (5, 3);
        let sizes = block_sizes(aux, &Sizing::Plan(d));
        let least = |columns| EriManager::hessian_least(d, aux, o, columns);
        let batches = |room, n_gpus| {
            cross_batches(d, (o, o, n_atom, sizes), room, (1, 1, n_gpus)).map(|(c, _)| c)
        };
        let one = least(1);
        assert_eq!(batches(one, 1), Some(1));
        assert_eq!(batches(least(3), 1), Some(3));
        assert_eq!(batches(least(o), 1), Some(o));
        assert_eq!(batches(least(o), 2), Some(3));
        assert_eq!(batches(least(o), 9), Some(1));
        assert_eq!(batches((one.0 - 1, one.1), 1), None);
        assert_eq!(batches((one.0, one.1 - 1), 1), None);
        let partnered = |room| cross_batches(d, (o, d.n_ao, n_atom, sizes), room, (2, 1, 1));
        assert_eq!(partnered(least(2)), Some((1, false)));
        assert_eq!(partnered(one), None);
        let held = EriManager::hessian_held_least(d, aux, o, o);
        let walks = |room| cross_batches(d, (o, o, n_atom, sizes), room, (1, 1, 1));
        assert_eq!(walks(least(o)), Some((o, false)));
        assert_eq!(walks(held), Some((o, true)));
    }

    /// A second pair of sides is charged past one pair's layout, which it
    /// leaves as it was: one pair's regions are its own at two sides, the
    /// second's four regions (its t, fitted vectors and factors' copies)
    /// are laid out after them, the first pair's at four sides, and
    /// [`EriManager::hessian_two_pairs_least`] is that layout. Its least
    /// takes one column a batch of two pairs, a byte less of either kind
    /// none, and one pair's least at two sides holds no batch of two.
    #[test]
    fn a_second_pair_is_charged_past_one_pairs_layout() {
        let (d, aux) = &water();
        let (o, n_atom, k) = (5, 3, 7);
        let sizes = block_sizes(aux, &Sizing::Plan(d));
        let layout = |columns, sides, pairs| {
            cross_layout(
                d,
                (o, n_atom, columns, sizes.0),
                (sizes.1, sizes.2),
                (sides, pairs, false),
            )
        };
        let (one, two) = (layout(1, 2, 1), layout(1, 4, 2));
        assert!(one.second.is_none());
        let second = two.second.as_ref().expect("the second pair's regions");
        let (n, q) = (d.n_ao, d.n_aux);
        let laid = one.r.0.len();
        assert_eq!(two.r.0.len(), laid + 6);
        assert_eq!(
            [
                second.t,
                second.dd,
                second.lc[0],
                second.lc[1],
                second.rc[0],
                second.rc[1]
            ],
            [laid, laid + 1, laid + 2, laid + 3, laid + 4, laid + 5]
        );
        let bytes = |n: usize| n * size_of::<f64>();
        assert_eq!(
            two.r.0[laid..],
            [
                bytes(2 * 3 * n_atom * q),
                bytes(2 * q),
                bytes(n * o),
                bytes(n * o),
                bytes(n * n),
                bytes(n * n)
            ]
        );
        // The first pair's regions but the sides' columns, blocks and V.
        for (at, (a, b)) in one.r.0.iter().zip(&two.r.0).enumerate() {
            let doubled = at == one.cf || at == one.blocks || at == one.v;
            assert_eq!(*b, if doubled { 2 * a } else { *a }, "region {at}");
        }
        assert_eq!(one.p.0, two.p.0);
        let least = EriManager::hessian_two_pairs_least(d, aux, o, 1);
        assert_eq!(least, (two.r.bytes(), two.p.bytes()));
        let batches = |room| cross_batches(d, (o, k, n_atom, sizes), room, (4, 2, 1));
        assert_eq!(batches(least), Some((1, false)));
        assert_eq!(batches((least.0 - 1, least.1)), None);
        assert_eq!(batches(EriManager::hessian_least(d, aux, o, 2)), None);
    }
}
