//! The CASSCF Hessian's explicit two-electron part at fixed orbitals and
//! any active (γ, Γ): the port of
//! `cpp-final:src/hessian/df_casscf_two_electron.cpp` in the store form of
//! `docs/casscf_hessian.md` ("E_xy"), over the SCF's `EriManager` and no
//! kernel of its own. For the functional `E_ω(γ, Γ) = ω E_cc + E_act(γ, Γ)`
//! of [`crate::gradient`] at converged orbitals C,
//!
//! ```text
//! E₂^xy = Σ Γ_P,mn (mn|P)^xy + Σ W_PQ (P|Q)^xy + Σ r^x Γ^AO r^y
//! r^x   = L⁻¹ (T^x − M^x c)          the fit's whole response, M = L Lᵀ
//! ```
//!
//! and [`Tenants::build`] leaves the five pieces apart in the caller's [`Pieces`]:
//!
//! | Piece | Form | Through |
//! |---|---|---|
//! | [`Pieces::three_center`] | `Σ Γ_P,mn (mn\|P)^xy`, Γ the gradient's `Γᴷ + Γᴶ` | [`gradient::store`]'s store and partner, fitted by [`EriManager::fit`], and the gradient's two Coulomb pairs, then one [`EriManager::hessian`] pass at scale −1 |
//! | [`Pieces::w`] | W_PQ, which the host's `Σ W_PQ (P\|Q)^xy` contracts (`metric_hessian`) | the fit's `Wᴷ` and the two pairs' `Wᴶ`, as [`gradient::build`] leaves them |
//! | [`Pieces::cross_coulomb`] | `ω t_c^x t_c^y + t_c^x t_a^y + t_a^x t_c^y`, t the fitted response of D_c and D_a | the pass's [`HessianInto::cross`]: Coulomb sides `ω D_c + 2 D_a` and D_c |
//! | [`Pieces::cross_exchange`] | `−2 Σ_i Σ_pq G_pq r^x_ip r^y_iq`, `G = diag(ω 1_core, γ)` | the same cross: sides (C_core, C_occ) at the fitted c and (C_core, C_occ G) at the fitted store's core rows |
//! | [`Pieces::cross_active`] | `Σ_tuvw Γ_tuvw r^x_tu r^y_vw` | [`EriManager::transform_derivative`]'s active block (C_act, C_act), a run of atoms at a time, moved to the r gauge, every coordinate kept on gpu0; `Z^y = r^y Γ` by one strided-batched gemm and the Gram matrix by one gemm a run of coordinates |
//!
//! Each is `3 n_atom × 3 n_atom`, element `(x, y)` at `x · 3 n_atom + y`,
//! `x = 3 A + k`, hartree/bohr². The J piece's active–active part
//! `t_a t_a` and the active exchange are in the active piece, whose Γ is
//! the whole active 2-RDM: the three cross pieces sum to `Σ r^x Γ^AO r^y`
//! at the functional's densities.
//!
//! **The gauges.** [`EriManager::transform_derivative`] leaves the half
//! gauge, `B^[x] = r^x + ½ m^x B`, `m^x = L⁻¹ M^x L⁻ᵀ`; the active block
//! is moved to the r gauge here, `r^x = B^[x] − ½ L⁻¹ M^x c_aa`, c_aa the
//! active pairs fitted, `L⁻ᵀ` times the partner's active block, M^x from
//! M¹'s rows on the coordinate's atom by two gemms (the call's own step
//! 2), and one trsm against L, the caller's metric factored on gpu0 by
//! [`fb_recipes::cholesky`]. The cross sides' exchange slabs are fitted
//! the same way: c over (C_core, C_occ) is `L⁻ᵀ` times the partner's core
//! rows, and the store's core rows are fitted already
//! (`Σ_p c_ip G_pq`), so the second side is the first's contracted with G.
//!
//! **The core's own part** is [`crate::gradient`]'s switch ω: D_c in the
//! first Coulomb side and the pairs, the store's core–core block, and G's
//! core diagonal. With no core there is no cross side: the J and
//! exchange pieces are zero.
//!
//! **The rotation**, [`Tenants::rotated`]: the same five pieces'
//! derivative along C → C (1 + ε K) at fixed MO-basis RDMs, L_xy's z_o
//! part (`docs/casscf_hessian.md`, "The state-averaged Hessian"), with
//! [`Tenants::build`]'s at a base functional folded into its two passes:
//! a state-averaged root's one explicit pass, root I's and z's densities
//! with z_o.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, Part, PartMut, part, part_mut, wwr_blas_diag_type,
    wwr_blas_fill_mode, wwr_blas_side_mode,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{CrossSide, EriDims, EriManager, HessianInto, ResidentScratch, Store};

use crate::gradient::{self, whole};
use crate::{OP_N, OP_T, home};

/// The GPU everything past the manager's passes runs on.
const GPU0: usize = 0;
/// The explicit pass's Coulomb pairs: the gradient's two.
const PAIRS: usize = 2;
/// The cross terms' sides: a store and its partner.
const SIDES: usize = 2;
/// The triangular solves' side, triangle and diagonal: `L⁻¹ X` and `L⁻ᵀ X`
/// against the metric's lower factor.
const LEFT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
const LOWER: wwr_blas_fill_mode = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER;
const NON_UNIT: wwr_blas_diag_type = wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT;

/// The `(device, pinned)` bytes of the ERI buffer [`Tenants::build`]'s manager calls
/// take at their least, at `n_core` core and `n_act` active orbitals over
/// `n_gpus` GPUs: the largest of [`gradient::least`]'s, the cross terms' at
/// a batch of one column ([`EriManager::hessian_least`]: the explicit
/// store's own at `n_occ`, which the pass asks of its manager, and two
/// sides at `n_core`) and the active block's
/// ([`EriManager::transform_derivative_least`] over `(n_act, n_act)`). What
/// the `eri` step makes the buffer at for a plan that calls it.
#[must_use]
pub fn least(
    dims: &EriDims,
    aux: &BasisSet,
    (n_core, n_act): (usize, usize),
    n_gpus: usize,
) -> (usize, usize) {
    let o = n_core + n_act;
    let reach = EriManager::derivatives_reach(dims).is_ok();
    let cross = |n_left, columns| {
        if reach && n_left > 0 {
            EriManager::hessian_least(dims, aux, n_left, columns)
        } else {
            (0, 0)
        }
    };
    [
        gradient::least(dims, aux, o, n_gpus),
        cross(o, 1),
        cross(n_core, SIDES),
        EriManager::transform_derivative_least(dims, aux, (n_act, n_act)),
    ]
    .into_iter()
    .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)))
}

/// The `(device, pinned)` bytes of the ERI buffer [`Tenants::rotated`]'s
/// manager calls take at their least, at `n_mo` orbitals, `n_core` core and
/// `n_act` active over `n_gpus` GPUs: [`least`]'s, the Lagrangian
/// gradient's at `(n_occ, n_mo)` ([`gradient::lagrangian_least`]: the
/// transform of C by C_occ and the passes over the widened store), and the
/// first pass's with a base, two pairs of cross sides
/// ([`EriManager::hessian_two_pairs_least`], at the explicit store's
/// `n_occ` and at two sides of `n_core`). What the `eri` step makes the
/// buffer at for a plan that calls it.
///
/// ```
/// use fb_integrals::df_eri::EriDims;
/// use fb_mcscf::hessian_explicit::{least, rotated_least};
///
/// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
/// let place = |stamp: fb_basis::BasisStamp| {
///     stamp.primitive_normalized().place(&molecule).unwrap()
/// };
/// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
/// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
/// let dims = EriDims::count(&basis, Some(&aux));
/// // Oxygen's one core and four active orbitals of 14.
/// assert!(rotated_least(&dims, &aux, (14, 1, 4), 1).0 > least(&dims, &aux, (1, 4), 1).0);
/// ```
#[must_use]
pub fn rotated_least(
    dims: &EriDims,
    aux: &BasisSet,
    (n_mo, n_core, n_act): (usize, usize, usize),
    n_gpus: usize,
) -> (usize, usize) {
    let o = n_core + n_act;
    let reach = EriManager::derivatives_reach(dims).is_ok();
    let cross = |n_left, columns| {
        if reach && n_left > 0 && n_core > 0 {
            EriManager::hessian_two_pairs_least(dims, aux, n_left, columns)
        } else {
            (0, 0)
        }
    };
    [
        least(dims, aux, (n_core, n_act), n_gpus),
        gradient::lagrangian_least(dims, aux, (o, n_mo), n_gpus),
        cross(o, 1),
        cross(n_core, SIDES),
    ]
    .into_iter()
    .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)))
}

/// Refuse a plan [`Tenants::build`] cannot run: a basis past the derivative
/// kernels, or a set `[eri] mem_per_gpu` under any of [`least`]'s calls,
/// the step's `mem_budget` question before any device work.
///
/// ```
/// use fb_integrals::df_eri::EriDims;
/// use fb_mcscf::hessian_explicit::{fits, least};
///
/// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
/// let place = |stamp: fb_basis::BasisStamp| {
///     stamp.primitive_normalized().place(&molecule).unwrap()
/// };
/// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
/// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
/// let dims = EriDims::count(&basis, Some(&aux));
/// // Oxygen's one core and four active orbitals.
/// let most = least(&dims, &aux, (1, 4), 1).0 as u64;
/// assert!(fits(&dims, &aux, (1, 4), 1, Some(most)).is_ok());
/// assert!(fits(&dims, &aux, (1, 4), 1, Some(most - 1)).is_err());
/// assert!(fits(&dims, &aux, (1, 4), 1, None).is_ok());
/// ```
///
/// # Errors
/// `Unsupported`: [`gradient::fits`]'s and
/// [`EriManager::transform_derivative_fits`]'s, and naming `[eri]
/// mem_per_gpu` and the bytes the least call takes.
pub fn fits(
    dims: &EriDims,
    aux: &BasisSet,
    (n_core, n_act): (usize, usize),
    n_gpus: usize,
    mem_per_gpu: Option<u64>,
) -> Status {
    gradient::fits(dims, aux, n_core + n_act, n_gpus, mem_per_gpu)?;
    EriManager::transform_derivative_fits(dims, aux, (n_act, n_act), mem_per_gpu)?;
    let need = least(dims, aux, (n_core, n_act), n_gpus).0;
    match mem_per_gpu {
        Some(limit) if limit < need as u64 => Err(Error::unsupported(format!(
            "[eri] mem_per_gpu = {limit}: the CASSCF Hessian's explicit pass and cross terms \
             take {need} bytes of the ERI buffer; raise it"
        ))),
        _ => Ok(()),
    }
}

/// The dimensions a layout is for: `(n_ao, n_mo, n_core, n_act, n_aux)`,
/// the atoms and a run's atoms at most.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    n: usize,
    m: usize,
    nc: usize,
    a: usize,
    q: usize,
    atoms: usize,
    most: usize,
}

/// [`Tenants::build`]'s tenants of the caller's step scratch: on every GPU
/// first the fit's resident scratch ([`EriManager::fit_scratch`]), then the
/// explicit pass's past it ([`EriManager::hessian_scratch`] at two pairs);
/// on gpu0 then the active block's records
/// ([`EriManager::transform_derivative_scratch`]) and past them its own:
/// D, D_c, D_a, `C_act γ` and C_occ G, the metric's factor and its tile and
/// flag, the exchange side's fitted c, the active pairs fitted, Γ, the
/// run's derivative slab and its metric term, the r-gauge block of every
/// coordinate and the Gram matrix on the device; γ, Γ, the two exchange
/// slabs, the active pairs, the five fitted vectors and the Gram matrix's
/// host end pinned. [`Spans::with_rotation`] lays [`Tenants::rotated`]'s
/// own past them.
pub struct Spans {
    shape: Shape,
    /// The `(device, pinned)` bytes before the fit's, the pass's and the
    /// records'.
    fit_past: (usize, usize),
    hessian_past: (usize, usize),
    records_past: (usize, usize),
    gpu0: (usize, usize),
    others: (usize, usize),
    d: Span<f64>,
    d_core: Span<f64>,
    d_act: Span<f64>,
    gamma: Span<f64>,
    half: Span<f64>,
    right: Span<f64>,
    factor: Span<f64>,
    tile: Span<f64>,
    flag: Span<i32>,
    core: Span<f64>,
    c_act: Span<f64>,
    gamma2: Span<f64>,
    slab: Span<f64>,
    metric_term: Span<f64>,
    blocks: Span<f64>,
    gram: Span<f64>,
    h_gamma: Span<f64>,
    h_gamma2: Span<f64>,
    h_sides: [Span<f64>; SIDES],
    h_act: Span<f64>,
    h_vectors: Span<f64>,
    h_gram: Span<f64>,
    rotation: Option<RotationSpans>,
}

/// [`Tenants::rotated`]'s own spans past [`Spans::new`]'s on gpu0.
struct RotationSpans {
    c_tilde: Span<f64>,
    plus: Span<f64>,
    minus: Span<f64>,
    d_core: Span<f64>,
    d_act: Span<f64>,
    d_side: Span<f64>,
    d_base: Span<f64>,
    right_base: Span<f64>,
    c_x: Span<f64>,
    blocks: Span<f64>,
    h_kappa: Span<f64>,
    h_base_sides: [Span<f64>; SIDES],
    h_tmp: Span<f64>,
    h_zero: Span<f64>,
    h_vectors: Span<f64>,
    h_minus: Span<f64>,
}

/// [`RotationSpans`] carved.
struct Rotation<'a> {
    c_tilde: DeviceScratch<'a, f64>,
    plus: DeviceScratch<'a, f64>,
    minus: DeviceScratch<'a, f64>,
    d_core: DeviceScratch<'a, f64>,
    d_act: DeviceScratch<'a, f64>,
    d_side: DeviceScratch<'a, f64>,
    d_base: DeviceScratch<'a, f64>,
    right_base: DeviceScratch<'a, f64>,
    c_x: DeviceScratch<'a, f64>,
    blocks: DeviceScratch<'a, f64>,
    h_kappa: Option<PinnedScratch<'a, f64>>,
    h_base_side: Option<PinnedScratch<'a, f64>>,
    h_base_partner_side: Option<PinnedScratch<'a, f64>>,
    h_tmp: PinnedScratch<'a, f64>,
    h_zero: PinnedScratch<'a, f64>,
    h_vectors: PinnedScratch<'a, f64>,
    h_minus: PinnedScratch<'a, f64>,
}

impl Spans {
    /// The layout for `n_atom` atoms at `(n_mo, n_core, n_act)` orbitals of
    /// the manager of `dims`, the active block taken in runs of at most
    /// `most` atoms.
    #[debug_requires(
        le!(1, most) && le!(most, n_atom),
        "a run is at least one atom and at most every atom"
    )]
    #[must_use]
    pub fn new(
        dims: &EriDims,
        n_atom: usize,
        orbitals: (usize, usize, usize),
        most: usize,
    ) -> Spans {
        Spans::past((0, 0), dims, n_atom, orbitals, most)
    }

    /// [`Self::new`]'s layout past the `(device, pinned)` bytes `past` of
    /// the step's region, which a caller's own tenants hold: the
    /// manager's passes start there on every GPU.
    #[debug_requires(
        le!(1, most) && le!(most, n_atom),
        "a run is at least one atom and at most every atom"
    )]
    #[must_use]
    pub(crate) fn past(
        past: (usize, usize),
        dims: &EriDims,
        n_atom: usize,
        (n_mo, n_core, n_act): (usize, usize, usize),
        most: usize,
    ) -> Spans {
        let (n, q) = (dims.n_ao, dims.n_aux);
        let (m, nc, a) = (n_mo, n_core, n_act);
        let o = nc + a;
        let (blk, n3) = (q * a * a, 3 * n_atom);
        let hessian_past = EriManager::fit_scratch(dims, past);
        let pass = EriManager::hessian_scratch(dims, n_atom, PAIRS, hessian_past);
        let records = EriManager::transform_derivative_scratch(dims, pass);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(records.0);
        let _: Span<u8> = pinned.span(records.1);
        let mut spans = Spans {
            shape: Shape {
                n,
                m,
                nc,
                a,
                q,
                atoms: n_atom,
                most,
            },
            fit_past: past,
            hessian_past,
            records_past: pass,
            gpu0: (0, 0),
            others: pass,
            d: device.span(n * n),
            d_core: device.span(n * n),
            d_act: device.span(n * n),
            gamma: device.span(a * a),
            half: device.span(n * a),
            right: device.span(n * o),
            factor: device.span(q * q),
            tile: device.span(fb_recipes::CHOLESKY_TILE * fb_recipes::CHOLESKY_TILE),
            flag: device.span(1),
            core: device.span(q * nc * o),
            c_act: device.span(blk),
            gamma2: device.span(a.pow(4)),
            slab: device.span(3 * most * blk),
            metric_term: device.span(3 * most * blk),
            blocks: device.span(n3 * blk),
            gram: device.span(n3 * n3),
            h_gamma: pinned.span(a * a),
            h_gamma2: pinned.span(a.pow(4)),
            h_sides: std::array::from_fn(|_| pinned.span(q * nc * o)),
            h_act: pinned.span(blk),
            h_vectors: pinned.span(5 * q),
            h_gram: pinned.span(n3 * n3),
            rotation: None,
        };
        spans.gpu0 = (device.bytes(), pinned.bytes());
        spans
    }

    /// These spans with [`Tenants::rotated`]'s own laid out past them on
    /// gpu0: on the device C̃_occ = C K_occ and C_occ ± C̃_occ (`n_ao
    /// n_occ` each), the rotated densities D_cL, D_aL and the first
    /// Coulomb side's `D_cL + 2 D_aL` (`n_ao²` each), the base's D_b and
    /// then its first Coulomb side `D_c + 2 D_b` (`n_ao²`) and C_occ G_b
    /// (`n_ao n_occ`), the rotated active pairs fitted (`n_aux n_act²`)
    /// and their r-gauge block of every coordinate (`3 n_atom n_aux
    /// n_act²`); pinned K's host end (`n_mo²`), the base's two exchange
    /// slabs (`n_aux n_core n_occ` each), the store's work (`n_aux
    /// n_occ²`), the functional's zero RDMs, ten fitted vectors and the
    /// second pass's three pieces. The base's `C_act γ_b`, γ_b and Γ_b
    /// take the tenants of [`Spans::new`] that hold `C_act γ̄`, γ̄ and Γ̄
    /// once those are spent. [`Tenants::build`] is the same in either.
    #[must_use]
    pub fn with_rotation(mut self) -> Spans {
        let Shape {
            n,
            m,
            nc,
            a,
            q,
            atoms,
            ..
        } = self.shape;
        let (o, n3, blk) = (nc + a, 3 * atoms, q * a * a);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(self.gpu0.0);
        let _: Span<u8> = pinned.span(self.gpu0.1);
        self.rotation = Some(RotationSpans {
            c_tilde: device.span(n * o),
            plus: device.span(n * o),
            minus: device.span(n * o),
            d_core: device.span(n * n),
            d_act: device.span(n * n),
            d_side: device.span(n * n),
            d_base: device.span(n * n),
            right_base: device.span(n * o),
            c_x: device.span(blk),
            blocks: device.span(n3 * blk),
            h_kappa: pinned.span(m * m),
            h_base_sides: std::array::from_fn(|_| pinned.span(q * nc * o)),
            h_tmp: pinned.span(q * o * o),
            h_zero: pinned.span(a * a + a.pow(4)),
            h_vectors: pinned.span(10 * q),
            h_minus: pinned.span(3 * n3 * n3),
        });
        self.gpu0 = (device.bytes(), pinned.bytes());
        self
    }

    /// The `(device, pinned)` bytes the step declares on gpu0, the
    /// manager's tenants included.
    #[must_use]
    pub fn gpu0(&self) -> (usize, usize) {
        self.gpu0
    }

    /// The `(device, pinned)` bytes on every other GPU: the fit's resident
    /// scratch, then the explicit pass's.
    #[must_use]
    pub fn others(&self) -> (usize, usize) {
        self.others
    }

    /// The tenants carved from `scratch`, once for the body:
    /// [`Tenants::build`] runs in them as often as it is called, a root
    /// after a root.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        let pin = |span| Some(scratch.pinned(GPU0, span));
        let [side, partner_side] = self.h_sides;
        Tenants {
            shape: self.shape,
            d: dev(self.d),
            d_core: dev(self.d_core),
            d_act: dev(self.d_act),
            gamma: dev(self.gamma),
            half: dev(self.half),
            right: dev(self.right),
            factor: dev(self.factor),
            tile: dev(self.tile),
            flag: scratch.device(GPU0, self.flag),
            core: dev(self.core),
            c_act: dev(self.c_act),
            gamma2: dev(self.gamma2),
            slab: dev(self.slab),
            metric_term: dev(self.metric_term),
            blocks: dev(self.blocks),
            gram: dev(self.gram),
            h_gamma: pin(self.h_gamma),
            h_gamma2: pin(self.h_gamma2),
            h_side: pin(side),
            h_partner_side: pin(partner_side),
            h_act: pin(self.h_act),
            h_vectors: scratch.pinned(GPU0, self.h_vectors),
            h_gram: pin(self.h_gram),
            fit: ResidentScratch::new(scratch, self.fit_past),
            pass: ResidentScratch::new(scratch, self.hessian_past),
            records: ResidentScratch::new(scratch, self.records_past),
            rotation: self.rotation.map(|r| {
                let [base_side, base_partner_side] = r.h_base_sides;
                Rotation {
                    c_tilde: dev(r.c_tilde),
                    plus: dev(r.plus),
                    minus: dev(r.minus),
                    d_core: dev(r.d_core),
                    d_act: dev(r.d_act),
                    d_side: dev(r.d_side),
                    d_base: dev(r.d_base),
                    right_base: dev(r.right_base),
                    c_x: dev(r.c_x),
                    blocks: dev(r.blocks),
                    h_kappa: pin(r.h_kappa),
                    h_base_side: pin(base_side),
                    h_base_partner_side: pin(base_partner_side),
                    h_tmp: scratch.pinned(GPU0, r.h_tmp),
                    h_zero: scratch.pinned(GPU0, r.h_zero),
                    h_vectors: scratch.pinned(GPU0, r.h_vectors),
                    h_minus: scratch.pinned(GPU0, r.h_minus),
                }
            }),
        }
    }
}

/// [`Spans::new`]'s tenants carved for one body ([`Spans::carve`]):
/// [`Tenants::build`] runs in them, root after root or mix after mix.
pub struct Tenants<'a> {
    shape: Shape,
    d: DeviceScratch<'a, f64>,
    d_core: DeviceScratch<'a, f64>,
    d_act: DeviceScratch<'a, f64>,
    gamma: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    right: DeviceScratch<'a, f64>,
    factor: DeviceScratch<'a, f64>,
    tile: DeviceScratch<'a, f64>,
    flag: DeviceScratch<'a, i32>,
    core: DeviceScratch<'a, f64>,
    c_act: DeviceScratch<'a, f64>,
    gamma2: DeviceScratch<'a, f64>,
    slab: DeviceScratch<'a, f64>,
    metric_term: DeviceScratch<'a, f64>,
    blocks: DeviceScratch<'a, f64>,
    gram: DeviceScratch<'a, f64>,
    /// The host ends a copy takes and gives back.
    h_gamma: Option<PinnedScratch<'a, f64>>,
    h_gamma2: Option<PinnedScratch<'a, f64>>,
    h_side: Option<PinnedScratch<'a, f64>>,
    h_partner_side: Option<PinnedScratch<'a, f64>>,
    h_act: Option<PinnedScratch<'a, f64>>,
    h_vectors: PinnedScratch<'a, f64>,
    h_gram: Option<PinnedScratch<'a, f64>>,
    /// The manager's fit's, pass's and transform's tenants, carved by the
    /// first call and reused by every later one.
    fit: ResidentScratch<'a>,
    pass: ResidentScratch<'a>,
    records: ResidentScratch<'a>,
    rotation: Option<Rotation<'a>>,
}

/// Where [`Tenants::build`] leaves its pieces, on the host: the caller's slices,
/// which it only writes. Each Hessian piece is `3 n_atom × 3 n_atom` at
/// `x · 3 n_atom + y`, hartree/bohr² (the module's table).
pub struct Pieces<'a> {
    /// `Σ Γ_P,mn (mn|P)^xy` over the gradient's store and pairs.
    pub three_center: &'a mut [f64],
    /// The cross term's J piece.
    pub cross_coulomb: &'a mut [f64],
    /// The cross term's core-exchange piece.
    pub cross_exchange: &'a mut [f64],
    /// The cross term's active piece, `Σ Γ_tuvw r^x_tu r^y_vw`.
    pub cross_active: &'a mut [f64],
    /// W_PQ, `n_aux × n_aux` column-major: the metric's second-derivative
    /// term is the host's `Σ W_PQ (P|Q)^xy`.
    pub w: &'a mut [f64],
}

/// Each atom's aux functions, in order.
pub(crate) fn atom_functions(aux: &BasisSet) -> Vec<Range<usize>> {
    let end = |shell: u32| {
        if shell < aux.nshells() {
            aux.ao_offset_sphe(shell) as usize
        } else {
            aux.nao_sphe() as usize
        }
    };
    (0..aux.natoms())
        .map(|atom| {
            let first = aux.atom_shell_offset(atom);
            end(first)..end(first + aux.atom_shell_count(atom))
        })
        .collect()
}

impl Tenants<'_> {
    /// The explicit two-electron part's five pieces into `into` (the
    /// module's table), for the functional `E_ω(γ, Γ)` at the orbitals `c`,
    /// `n_ao × n_mo` on gpu0: columns `[0, n_core)` the core, then `n_act`
    /// active, then the virtuals. γ, Γ and ω are [`gradient::build`]'s, on
    /// the host in `make_rdm12`'s spin-summed convention: one root's, or a
    /// mix's. `metric` is the fit's metric `(P|Q)`, `n_aux²` on gpu0,
    /// factored here, and `m1` M¹ on gpu0, `3 n_aux²`, `∂(P|Q)/∂A_k` with A
    /// the centre of P at `k n_aux² + P + n_aux Q` (`fb_integrals_host`'s
    /// `metric_derivative_into`). `store` and `partner` are the host's
    /// `n_aux × n_occ × n_occ`: on return [`gradient::store`]'s partner T
    /// and its store, fitted by [`EriManager::fit`].
    ///
    /// The tenants run as often as the body calls them, a root after a
    /// root, and no gradient pass runs: the store is [`gradient::store`]'s
    /// and the pairs the module's own. The manager is the SCF's, made at a
    /// least holding [`least`]'s, its passes over every GPU with the GPU
    /// guards and the manager's in `held`; `bases` are the orbital and aux
    /// sets it was built for.
    ///
    /// # Errors
    /// `Unsupported` for a basis past the derivative kernels
    /// ([`EriManager::derivatives_reach`]), before anything is enqueued; an
    /// enqueue's, a launch's or a read's failure, and the manager calls'.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier call failed partway, which took a
    /// host end of the tenants with it.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
        "n_act at least 1, the core and the active space within C's n_mo columns, at most n_ao"
    )]
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao)
            && eq!(self.shape.q, dims.n_aux)
            && eq!(self.shape.m, n_mo)
            && eq!(self.shape.nc, n_core)
            && eq!(self.shape.a, n_act)
            && eq!(self.shape.atoms, bases.0.natoms() as usize),
        "the tenants were laid out for these dimensions"
    )]
    #[debug_requires(
        fits_i32!((3 * self.shape.atoms * dims.n_aux).checked_mul(n_act * n_act)),
        "every coordinate's active block, 3 n_atom n_aux n_act², is a 32-bit extent"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_ao² is a 32-bit extent"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * n_mo)
            && eq!(metric.len(), dims.n_aux * dims.n_aux)
            && eq!(m1.len(), 3 * dims.n_aux * dims.n_aux),
        "C is n_ao × n_mo, the metric n_aux² and M¹ 3 n_aux²"
    )]
    #[debug_requires(
        eq!(gamma.len(), n_act * n_act) && eq!(gamma2.len(), n_act * n_act * n_act * n_act),
        "γ is n_act² and Γ n_act⁴"
    )]
    #[debug_requires(
        eq!(store.len(), dims.n_aux * (n_core + n_act) * (n_core + n_act))
            && eq!(partner.len(), store.len()),
        "the store and its partner are n_aux × n_occ × n_occ"
    )]
    #[debug_requires(
        [
            into.three_center.len(),
            into.cross_coulomb.len(),
            into.cross_exchange.len(),
            into.cross_active.len(),
        ]
        .iter()
        .all(|&len| len == 9 * self.shape.atoms * self.shape.atoms)
            && eq!(into.w.len(), dims.n_aux * dims.n_aux),
        "each piece is 3 n_atom × 3 n_atom and W n_aux²"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's passes, the orbitals, the functional, the fit and where each piece goes"
    )]
    #[allow(clippy::too_many_lines, reason = "the call, piece by piece")]
    #[track_caller]
    pub fn build(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (gamma, gamma2, omega): (&[f64], &[f64], f64),
        (metric, m1): (Part<'_, f64>, Part<'_, f64>),
        (store, partner): (&mut [f64], &mut [f64]),
        into: Pieces<'_>,
    ) -> Status {
        EriManager::derivatives_reach(dims)?;
        let _ = n_mo;
        let Shape {
            n, q, atoms, most, ..
        } = self.shape;
        let (nc, a, o) = (n_core, n_act, n_core + n_act);
        let (a2, n3) = (a * a, 3 * atoms);
        let blk = q * a2;
        let Pieces {
            three_center,
            cross_coulomb,
            cross_exchange,
            cross_active,
            w,
        } = into;
        let Tenants {
            d,
            d_core,
            d_act,
            gamma: gamma_device,
            half,
            right,
            factor,
            tile,
            flag,
            core,
            c_act,
            gamma2: gamma2_device,
            slab,
            metric_term,
            blocks,
            gram,
            h_gamma,
            h_gamma2,
            h_side,
            h_partner_side,
            h_act,
            h_vectors,
            h_gram,
            fit,
            pass,
            records,
            ..
        } = self;
        let (mut d, mut d_core, mut d_act) = (whole(d), whole(d_core), whole(d_act));
        let (mut gamma_device, mut half, mut right) =
            (whole(gamma_device), whole(half), whole(right));
        let (mut factor, mut tile) = (whole(factor), whole(tile));
        let (mut core, mut c_act, mut gamma2_device) =
            (whole(core), whole(c_act), whole(gamma2_device));
        let (mut slab, mut metric_term) = (whole(slab), whole(metric_term));
        let (mut blocks, mut gram) = (whole(blocks), whole(gram));
        // The extents the BLAS takes, each within the contracts' i32.
        let (ni, qi, ai, a2i, ci, oi) =
            (n as i32, q as i32, a as i32, a2 as i32, nc as i32, o as i32);
        let c_core = part(&c, 0, n * nc.max(1));
        let c_act_orbitals = part(&c, n * nc, n * a);
        let c_occ = part(&c, 0, n * o);

        // 1. On gpu0: D_c, D_a, the first Coulomb side's ω D_c + 2 D_a into
        //    D, C_occ G and the metric's factor.
        {
            let gpu = held.gpu(GPU0);
            let mut up = home(h_gamma, "γ");
            up.copy_from_slice(gamma);
            *h_gamma = Some(turn_read!(gpu.stream().upload(&mut gamma_device, up)?)?);
            if nc > 0 {
                gpu.gemm(
                    OP_N,
                    OP_T,
                    ni,
                    ni,
                    ci,
                    2.0,
                    &c_core,
                    ni,
                    &c_core,
                    ni,
                    0.0,
                    &mut d_core,
                    ni,
                )?;
                // C_occ G's core columns, ω C_core.
                gpu.geam(
                    OP_N,
                    OP_N,
                    ni,
                    ci,
                    omega,
                    &c_core,
                    ni,
                    0.0,
                    &c_core,
                    ni,
                    &mut part_mut(&mut right, 0, n * nc),
                    ni,
                )?;
            } else {
                gpu.stream().zero(&mut d_core)?;
            }
            // C_act γ, C_occ G's active columns, and D_a = (C_act γ) C_actᵀ.
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                ai,
                ai,
                1.0,
                &c_act_orbitals,
                ni,
                &gamma_device,
                ai,
                0.0,
                &mut half,
                ni,
            )?;
            gpu.stream()
                .copy_device(&mut part_mut(&mut right, n * nc, n * a), &half)?;
            gpu.gemm(
                OP_N,
                OP_T,
                ni,
                ni,
                ai,
                1.0,
                &half,
                ni,
                &c_act_orbitals,
                ni,
                0.0,
                &mut d_act,
                ni,
            )?;
            gpu.geam(
                OP_N, OP_N, ni, ni, omega, &d_core, ni, 2.0, &d_act, ni, &mut d, ni,
            )?;
            gpu.stream().copy_device(&mut factor, &metric)?;
            // The manager factored this metric at its build and refused one
            // not positive definite: the flag is not read.
            fb_recipes::cholesky(gpu, q, &mut factor, &mut tile, flag)?;
        }

        // 2. The fitted vectors: d_c, d_a, the explicit pass's first pair's
        //    ω d_c + d_a and the first Coulomb side's ω d_c + 2 d_a.
        let (d_c, rest) = h_vectors.split_at_mut(q);
        let (d_a, rest) = rest.split_at_mut(q);
        let (v, v_side) = rest.split_at_mut(q);
        let v_side = &mut v_side[..q];
        manager.coulomb_vector(dims, bases.0, held, part(&d_core, 0, n * n), d_c)?;
        manager.coulomb_vector(dims, bases.0, held, part(&d_act, 0, n * n), d_a)?;
        for (((v, s), c), a) in v.iter_mut().zip(v_side.iter_mut()).zip(&*d_c).zip(&*d_a) {
            *v = omega * c + a;
            *s = omega * c + 2.0 * a;
        }
        let (d_c, d_a, v, v_side) = (&*d_c, &*d_a, &*v, &*v_side);

        // 3. The gradient's store and partner, the store fitted in place
        //    with its Wᴷ, then the two pairs' Wᴶ onto it: what the gradient's
        //    pass leaves, without the pass.
        gradient::store(
            manager,
            (dims, bases.0),
            held,
            c_occ,
            (nc, a),
            (gamma, gamma2, omega),
            (store, partner),
        )?;
        manager.fit(
            dims,
            held,
            fit,
            usize::MAX,
            (None, store),
            (None, partner),
            w,
        )?;
        gradient::add_coulomb_weight(w, q, &[(v, d_c), (d_c, d_a)]);

        // 4. The exchange sides' slabs, `(Q, i, p)` at `Q + n_aux (i +
        //    n_core p)`: c over (C_core, C_occ), L⁻ᵀ times the partner's
        //    core rows, and the fitted store's core rows.
        let (mut side, mut partner_side) = (home(h_side, "side"), home(h_partner_side, "side"));
        if nc > 0 {
            for p in 0..o {
                for i in 0..nc {
                    let (from, to) = (q * (i + o * p), q * (i + nc * p));
                    side[to..to + q].copy_from_slice(&partner[from..from + q]);
                    partner_side[to..to + q].copy_from_slice(&store[from..from + q]);
                }
            }
            let gpu = held.gpu(GPU0);
            side = turn_read!(gpu.stream().upload(&mut core, side)?)?;
            fb_recipes::trsm(
                gpu,
                LEFT,
                LOWER,
                OP_T,
                NON_UNIT,
                qi,
                ci * oi,
                1.0,
                &factor,
                qi,
                &mut core,
                qi,
            )?;
            side = turn_read!(gpu.stream().download(side, &core)?)?;
        }

        // 5. The explicit pass over the gradient's store and pairs, with the
        //    J and core-exchange cross sides.
        {
            let sides = (nc > 0).then(|| {
                let first = CrossSide::new(
                    &side[..q * nc * o],
                    c_core,
                    c_occ,
                    (v_side, part(&d, 0, n * n)),
                );
                let second = CrossSide::new(
                    &partner_side[..q * nc * o],
                    c_core,
                    part(&right, 0, n * o),
                    (d_c, part(&d_core, 0, n * n)),
                );
                [[first, second]]
            });
            if sides.is_none() {
                cross_coulomb.fill(0.0);
                cross_exchange.fill(0.0);
            }
            let cross = sides
                .as_ref()
                .map(|sides| (m1, &sides[..], [&mut *cross_coulomb, &mut *cross_exchange]));
            manager.hessian(
                dims,
                bases,
                held,
                pass,
                &[(v, part(&d_core, 0, n * n)), (d_c, part(&d_act, 0, n * n))],
                Store::new(&*store, c_occ, c_occ, -1.0),
                HessianInto {
                    three_center,
                    exchange: None,
                    gradient: None,
                    cross,
                    localized: None,
                },
            )?;
        }
        *h_side = Some(side);
        *h_partner_side = Some(partner_side);

        // 6. The active pairs fitted, c_aa = L⁻ᵀ T_aa, `(Q, u, t)` at
        //    `Q + n_aux (u + n_act t)` as the derivative's blocks.
        {
            let mut up = home(h_act, "active pairs");
            for t in 0..a {
                for u in 0..a {
                    let (from, to) = (q * (nc + u + o * (nc + t)), q * (u + a * t));
                    up[to..to + q].copy_from_slice(&partner[from..from + q]);
                }
            }
            let gpu = held.gpu(GPU0);
            *h_act = Some(turn_read!(gpu.stream().upload(&mut c_act, up)?)?);
            fb_recipes::trsm(
                gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, a2i, 1.0, &factor, qi, &mut c_act, qi,
            )?;
        }

        // 7. Every coordinate's active block in the r gauge.
        r_gauge(
            manager,
            (dims, bases),
            held,
            records,
            (c_act_orbitals, c_act_orbitals, a),
            (m1, part(&factor, 0, q * q), part(&c_act, 0, blk)),
            (&mut slab, &mut metric_term, &mut blocks),
            most,
        )?;

        // 8. The Gram matrix `Σ Γ r^x r^y`, and down.
        let gpu = held.gpu(GPU0);
        let mut up = home(h_gamma2, "Γ");
        up.copy_from_slice(gamma2);
        *h_gamma2 = Some(turn_read!(gpu.stream().upload(&mut gamma2_device, up)?)?);
        gram_of(
            gpu,
            (part(&blocks, 0, n3 * blk), part(&blocks, 0, n3 * blk)),
            part(&gamma2_device, 0, a2 * a2),
            (&mut metric_term, &mut gram),
            (q, a2, n3, most),
        )?;
        let back = turn_read!(gpu.stream().download(home(h_gram, "Gram matrix"), &gram)?)?;
        cross_active.copy_from_slice(&back[..n3 * n3]);
        *h_gram = Some(back);
        Ok(())
    }
}

impl Tenants<'_> {
    /// The five pieces' derivative along the orbital rotation
    /// C → C (1 + ε K) at fixed MO-basis RDMs into `into`, each where
    /// [`Self::build`] leaves it (`docs/casscf_hessian.md`, "The
    /// state-averaged Hessian": L_xy's z_o part), for the functional at
    /// ω = 1 and the averaged `(γ̄, Γ̄)`. `kappa` is the generator K, any
    /// `n_mo × n_mo` on gpu0 (column-major, C's columns): antisymmetric
    /// for a rotation, symmetric for a one-index transformation
    /// ([`crate::cubic::densities`]); C̃ = C K;
    /// `store` and `partner` are the host's `n_aux × n_occ × n_mo`: on
    /// return T^w, [`EriManager::transform`] of C by C_occ, and the
    /// widened store with K folded into its slab, fitted. Every other
    /// argument is [`Self::build`]'s.
    ///
    /// | Piece | Its derivative |
    /// |---|---|
    /// | [`Pieces::three_center`], [`Pieces::w`] | the gradient's widened store at a zero functional and `(γ̄, Γ̄)` (the Lagrangian's z_o part, `docs/casscf_gradient.md`), fitted against T^w, and the four Coulomb pairs of `½ (D_c\|D_c) + (D_c\|D̄_a)`'s derivative, `(d_aL + d_cL, D_c)`, `(d_c, D_aL)`, `(d_c + d̄_a, D_cL)`, `(d_cL, D̄_a)`; two [`EriManager::hessian`] passes, the store's columns cut between them at `n_occ` |
    /// | [`Pieces::cross_coulomb`] | by linearity in one side: the sides `(D_cL + 2 D_aL, D_c)` in the first pass and `(D_c + 2 D̄_a, D_cL)` in the second, every density symmetric |
    /// | [`Pieces::cross_exchange`] | `2 Q(r′, r)`, Q the unrotated cross's symmetric form and r′ the derivative of r over (C_core, C_occ), by exact polarization: `r′ = ½ (r[P₊] − r[P₋])`, P± = C_occ ± C̃_occ on both factors, each side of the unrotated call's shape, its slab `±c′`, `c′` the fitted pairs' derivative from T^w; the two passes' exchange differenced |
    /// | [`Pieces::cross_active`] | `2 (G + Gᵀ)`, `G_xy = Σ_tuvw Γ̄_tuvw X^x_tu r^y_vw`, X the r-gauge block of [`EriManager::transform_derivative`] over (C̃_act, C_act), its fitted pairs from T^w |
    ///
    /// **The base** `Some((γ_b, Γ_b))` folds [`Self::build`]'s pieces at the
    /// functional ω = 1 and `(γ_b, Γ_b)` into these, from the same two
    /// passes and no third (`docs/casscf_hessian.md`, "The state-averaged
    /// Hessian": root I's densities and z's, `(γ_I + γ_T, Γ_I + Γ_T)`, in
    /// the one explicit pass with z_o folded), each piece the sum of
    /// [`Self::build`]'s at the base and this call's at `None`:
    ///
    /// | Piece | The base's part |
    /// |---|---|
    /// | [`Pieces::three_center`], [`Pieces::w`] | its store, the widened store's first functional in the occupied columns `[0, n_occ)`, fitted with the rest; its pairs `(d_c + d_b, D_c)` and `(d_c, D_b)` merged into the first pass's `(d_aL + d_cL, D_c)` and `(d_c, D_aL)`, so the pass keeps two |
    /// | [`Pieces::cross_coulomb`], [`Pieces::cross_exchange`] | its pair of sides, (C_core, C_occ) at the fitted c and (C_core, C_occ G_b) at c G_b, G_b = `diag(1_core, γ_b)`, the Coulomb sides `D_c + 2 D_b` and D_c, the first pass's second pair ([`HessianInto::cross`]) |
    /// | [`Pieces::cross_active`] | `Σ Γ_b r^x r^y` over the r-gauge blocks the rotation forms, one more Gram matrix |
    ///
    /// `None` is the rotation alone, one pair of sides a pass.
    ///
    /// The manager is made at a least holding [`rotated_least`]'s: the
    /// transform of C by C_occ and the passes over the widened store are
    /// the Lagrangian gradient's shapes, and the base's pass takes two
    /// pairs of sides. Its scopes, under the caller's, its pieces in order:
    /// `densities`, `vectors`, `store` (holding the fit's), `sides`, the
    /// passes' own, `active pairs`, `r gauge` and `gram`, each but the
    /// last a stage over gpu0's stream.
    ///
    /// # Errors
    /// [`Self::build`]'s.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_rotation`]. As
    /// [`Self::build`]'s.
    #[debug_requires(
        le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao) && le!(2, n_mo),
        "n_act at least 1, the core and the active space within C's n_mo columns, at most \
         n_ao, and two orbitals for a rotation"
    )]
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao)
            && eq!(self.shape.q, dims.n_aux)
            && eq!(self.shape.m, n_mo)
            && eq!(self.shape.nc, n_core)
            && eq!(self.shape.a, n_act)
            && eq!(self.shape.atoms, bases.0.natoms() as usize),
        "the tenants were laid out for these dimensions"
    )]
    #[debug_requires(
        fits_i32!((3 * self.shape.atoms * dims.n_aux).checked_mul(n_act * n_act)),
        "every coordinate's active block, 3 n_atom n_aux n_act², is a 32-bit extent"
    )]
    #[debug_requires(
        fits_i32!(dims.n_ao.checked_mul(dims.n_ao)),
        "n_ao² is a 32-bit extent"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * n_mo)
            && eq!(metric.len(), dims.n_aux * dims.n_aux)
            && eq!(m1.len(), 3 * dims.n_aux * dims.n_aux)
            && eq!(kappa.len(), n_mo * n_mo),
        "C is n_ao × n_mo, the metric n_aux², M¹ 3 n_aux² and K n_mo²"
    )]
    #[debug_requires(
        eq!(gamma.len(), n_act * n_act) && eq!(gamma2.len(), n_act * n_act * n_act * n_act),
        "γ is n_act² and Γ n_act⁴"
    )]
    #[debug_requires(
        base.is_none_or(|(g, g2)| g.len() == n_act * n_act && g2.len() == n_act.pow(4)),
        "the base's γ is n_act² and its Γ n_act⁴"
    )]
    #[debug_requires(
        eq!(store.len(), dims.n_aux * (n_core + n_act) * n_mo) && eq!(partner.len(), store.len()),
        "the store and its partner are n_aux × n_occ × n_mo"
    )]
    #[debug_requires(
        [
            into.three_center.len(),
            into.cross_coulomb.len(),
            into.cross_exchange.len(),
            into.cross_active.len(),
        ]
        .iter()
        .all(|&len| len == 9 * self.shape.atoms * self.shape.atoms)
            && eq!(into.w.len(), dims.n_aux * dims.n_aux),
        "each piece is 3 n_atom × 3 n_atom and W n_aux²"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's passes, the orbitals, the RDMs, the fit, the rotation and where each piece goes"
    )]
    #[allow(clippy::too_many_lines, reason = "the call, piece by piece")]
    #[track_caller]
    pub fn rotated(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (c, n_mo): (Part<'_, f64>, usize),
        (n_core, n_act): (usize, usize),
        (gamma, gamma2): (&[f64], &[f64]),
        base: Option<(&[f64], &[f64])>,
        (metric, m1): (Part<'_, f64>, Part<'_, f64>),
        kappa: Part<'_, f64>,
        (store, partner): (&mut [f64], &mut [f64]),
        into: Pieces<'_>,
    ) -> Status {
        EriManager::derivatives_reach(dims)?;
        let Shape {
            n,
            m,
            q,
            atoms,
            most,
            ..
        } = self.shape;
        let (nc, a, o) = (n_core, n_act, n_core + n_act);
        let (a2, n3) = (a * a, 3 * atoms);
        let blk = q * a2;
        let Pieces {
            three_center,
            cross_coulomb,
            cross_exchange,
            cross_active,
            w,
        } = into;
        let Tenants {
            d,
            d_core,
            d_act,
            gamma: gamma_device,
            half,
            right,
            factor,
            tile,
            flag,
            core,
            c_act,
            gamma2: gamma2_device,
            slab,
            metric_term,
            blocks,
            gram,
            h_gamma,
            h_gamma2,
            h_side,
            h_partner_side,
            h_act,
            h_gram,
            fit,
            pass,
            records,
            rotation,
            ..
        } = self;
        let Rotation {
            c_tilde,
            plus,
            minus,
            d_core: d_core_l,
            d_act: d_act_l,
            d_side,
            d_base,
            right_base,
            c_x,
            blocks: x_blocks,
            h_kappa,
            h_base_side,
            h_base_partner_side,
            h_tmp,
            h_zero,
            h_vectors,
            h_minus,
        } = rotation
            .as_mut()
            .expect("the spans were laid out with the rotation");
        let (mut d, mut d_core, mut d_act) = (whole(d), whole(d_core), whole(d_act));
        let (mut gamma_device, mut half, mut right) =
            (whole(gamma_device), whole(half), whole(right));
        let (mut factor, mut tile) = (whole(factor), whole(tile));
        let (mut core, mut c_act, mut gamma2_device) =
            (whole(core), whole(c_act), whole(gamma2_device));
        let (mut slab, mut metric_term) = (whole(slab), whole(metric_term));
        let (mut blocks, mut gram) = (whole(blocks), whole(gram));
        let (mut c_tilde, mut plus, mut minus) = (whole(c_tilde), whole(plus), whole(minus));
        let (mut d_core_l, mut d_act_l, mut d_side) =
            (whole(d_core_l), whole(d_act_l), whole(d_side));
        let (mut c_x, mut x_blocks) = (whole(c_x), whole(x_blocks));
        let (mut d_base, mut right_base) = (whole(d_base), whole(right_base));
        // The extents the BLAS takes, each within the contracts' i32.
        let (ni, mi, qi, ai, ci, oi) =
            (n as i32, m as i32, q as i32, a as i32, nc as i32, o as i32);
        let c_core = part(&c, 0, n * nc.max(1));
        let c_act_orbitals = part(&c, n * nc, n * a);
        let c_occ = part(&c, 0, n * o);

        let stage = scope!("densities");
        // 1. On gpu0: K's host end, C̃_occ = C K_occ and P± = C_occ ±
        //    C̃_occ; D_c, D̄_a and the side D_c + 2 D̄_a; D_cL, D_aL and the
        //    side D_cL + 2 D_aL; C_occ G at ω = 1; the metric's factor.
        let k = {
            let gpu = held.gpu(GPU0);
            let mut up = home(h_gamma, "γ");
            up.copy_from_slice(gamma);
            *h_gamma = Some(turn_read!(gpu.stream().upload(&mut gamma_device, up)?)?);
            let k = turn_read!(gpu.stream().download(home(h_kappa, "K"), &kappa)?)?;
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                oi,
                mi,
                1.0,
                &c,
                ni,
                &part(&kappa, 0, m * o),
                mi,
                0.0,
                &mut c_tilde,
                ni,
            )?;
            for (sign, into) in [(1.0, &mut plus), (-1.0, &mut minus)] {
                gpu.geam(
                    OP_N, OP_N, ni, oi, 1.0, &c_occ, ni, sign, &c_tilde, ni, into, ni,
                )?;
            }
            let c_tilde_core = part(&c_tilde, 0, n * nc.max(1));
            let c_tilde_act = part(&c_tilde, n * nc, n * a);
            if nc > 0 {
                gpu.gemm(
                    OP_N,
                    OP_T,
                    ni,
                    ni,
                    ci,
                    2.0,
                    &c_core,
                    ni,
                    &c_core,
                    ni,
                    0.0,
                    &mut d_core,
                    ni,
                )?;
                for (left, right_factor, beta) in
                    [(&c_tilde_core, &c_core, 0.0), (&c_core, &c_tilde_core, 1.0)]
                {
                    gpu.gemm(
                        OP_N,
                        OP_T,
                        ni,
                        ni,
                        ci,
                        2.0,
                        left,
                        ni,
                        right_factor,
                        ni,
                        beta,
                        &mut d_core_l,
                        ni,
                    )?;
                }
                gpu.stream()
                    .copy_device(&mut part_mut(&mut right, 0, n * nc), &c_core)?;
            } else {
                gpu.stream().zero(&mut d_core)?;
                gpu.stream().zero(&mut d_core_l)?;
            }
            // C_act γ̄, C_occ G's active columns, D̄_a = (C_act γ̄) C_actᵀ
            // and D_aL = C̃_act (C_act γ̄)ᵀ + (C_act γ̄) C̃_actᵀ.
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                ai,
                ai,
                1.0,
                &c_act_orbitals,
                ni,
                &gamma_device,
                ai,
                0.0,
                &mut half,
                ni,
            )?;
            gpu.stream()
                .copy_device(&mut part_mut(&mut right, n * nc, n * a), &half)?;
            gpu.gemm(
                OP_N,
                OP_T,
                ni,
                ni,
                ai,
                1.0,
                &half,
                ni,
                &c_act_orbitals,
                ni,
                0.0,
                &mut d_act,
                ni,
            )?;
            let half_part = part(&half, 0, n * a);
            for (left, right_factor, beta) in [
                (&c_tilde_act, &half_part, 0.0),
                (&half_part, &c_tilde_act, 1.0),
            ] {
                gpu.gemm(
                    OP_N,
                    OP_T,
                    ni,
                    ni,
                    ai,
                    1.0,
                    left,
                    ni,
                    right_factor,
                    ni,
                    beta,
                    &mut d_act_l,
                    ni,
                )?;
            }
            gpu.geam(
                OP_N, OP_N, ni, ni, 1.0, &d_core, ni, 2.0, &d_act, ni, &mut d, ni,
            )?;
            gpu.geam(
                OP_N,
                OP_N,
                ni,
                ni,
                1.0,
                &d_core_l,
                ni,
                2.0,
                &d_act_l,
                ni,
                &mut d_side,
                ni,
            )?;
            // The base's C_act γ_b in C_act γ̄'s tenant, spent: C_occ G_b
            // and D_b = (C_act γ_b) C_actᵀ.
            if let Some((gamma_b, _)) = base {
                let mut up = home(h_gamma, "γ");
                up.copy_from_slice(gamma_b);
                *h_gamma = Some(turn_read!(gpu.stream().upload(&mut gamma_device, up)?)?);
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    ai,
                    ai,
                    1.0,
                    &c_act_orbitals,
                    ni,
                    &gamma_device,
                    ai,
                    0.0,
                    &mut half,
                    ni,
                )?;
                if nc > 0 {
                    gpu.stream()
                        .copy_device(&mut part_mut(&mut right_base, 0, n * nc), &c_core)?;
                }
                gpu.stream()
                    .copy_device(&mut part_mut(&mut right_base, n * nc, n * a), &half)?;
                gpu.gemm(
                    OP_N,
                    OP_T,
                    ni,
                    ni,
                    ai,
                    1.0,
                    &half,
                    ni,
                    &c_act_orbitals,
                    ni,
                    0.0,
                    &mut d_base,
                    ni,
                )?;
            }
            gpu.stream().copy_device(&mut factor, &metric)?;
            // The manager factored this metric at its build and refused one
            // not positive definite: the flag is not read.
            fb_recipes::cholesky(gpu, q, &mut factor, &mut tile, flag)?;
            k
        };

        stage.end([held.gpu(GPU0).stream()])?;
        let stage = scope!("vectors");
        // 2. The fitted vectors: d_c, d̄_a, d_cL, d_aL, then the pairs'
        //    d_aL + d_cL and d_c + d̄_a, and the sides' d_c + 2 d̄_a and
        //    d_cL + 2 d_aL; with a base, d_b, its pair's d_c + d_b merged
        //    into the first, D_b into D_aL's tenant for the second, and its
        //    first side's D_c + 2 D_b in D_b's and d_c + 2 d_b.
        let (d_c, rest) = h_vectors.split_at_mut(q);
        let (d_sa, rest) = rest.split_at_mut(q);
        let (d_cl, rest) = rest.split_at_mut(q);
        let (d_al, rest) = rest.split_at_mut(q);
        let (v1, rest) = rest.split_at_mut(q);
        let (v3, rest) = rest.split_at_mut(q);
        let (v_side, rest) = rest.split_at_mut(q);
        let (v_side_l, rest) = rest.split_at_mut(q);
        let (d_b, v_side_b) = rest.split_at_mut(q);
        let v_side_b = &mut v_side_b[..q];
        for (density, into) in [
            (&d_core, &mut *d_c),
            (&d_act, &mut *d_sa),
            (&d_core_l, &mut *d_cl),
            (&d_act_l, &mut *d_al),
        ] {
            manager.coulomb_vector(dims, bases.0, held, part(density, 0, n * n), into)?;
        }
        if base.is_some() {
            manager.coulomb_vector(dims, bases.0, held, part(&d_base, 0, n * n), d_b)?;
            let gpu = held.gpu(GPU0);
            gpu.gemm(
                OP_N,
                OP_T,
                ni,
                ni,
                ai,
                1.0,
                &half,
                ni,
                &c_act_orbitals,
                ni,
                1.0,
                &mut d_act_l,
                ni,
            )?;
            gpu.stream().copy_device(&mut d_base, &d_core)?;
            gpu.gemm(
                OP_N,
                OP_T,
                ni,
                ni,
                ai,
                2.0,
                &half,
                ni,
                &c_act_orbitals,
                ni,
                1.0,
                &mut d_base,
                ni,
            )?;
        }
        for i in 0..q {
            v1[i] = d_al[i] + d_cl[i];
            v3[i] = d_c[i] + d_sa[i];
            v_side[i] = d_c[i] + 2.0 * d_sa[i];
            v_side_l[i] = d_cl[i] + 2.0 * d_al[i];
            if base.is_some() {
                v1[i] += d_c[i] + d_b[i];
                v_side_b[i] = d_c[i] + 2.0 * d_b[i];
            }
        }
        let (d_c, d_sa, d_cl, d_al, d_b) = (&*d_c, &*d_sa, &*d_cl, &*d_al, &*d_b);
        let (v1, v3, v_side, v_side_l, v_side_b) = (&*v1, &*v3, &*v_side, &*v_side_l, &*v_side_b);

        stage.end([held.gpu(GPU0).stream()])?;
        let stage = scope!("store");
        // 3. T^w, the widened store at the base's functional (a zero one
        //    without) and (γ̄, Γ̄) with K folded in, fitted in place with
        //    its Wᴷ, then the pairs' Wᴶ onto it, the base's (d_c + d_b,
        //    d_c) in the first's merged vector.
        manager.transform(dims, bases.0, held, (c, m), (c_occ, o), (None, partner))?;
        store.fill(0.0);
        h_zero.fill(0.0);
        let (zero, zero2) = h_zero.split_at(a2);
        let functional = match base {
            Some((gamma_b, gamma2_b)) => (gamma_b, gamma2_b, 1.0),
            None => (zero, &zero2[..a2 * a2], 0.0),
        };
        gradient::widened_store(
            partner,
            store,
            &mut h_tmp[..q * o * o],
            (q, nc, a, m),
            &k[..m * m],
            (functional, (gamma, gamma2)),
        );
        manager.fit(
            dims,
            held,
            fit,
            usize::MAX,
            (None, store),
            (None, partner),
            w,
        )?;
        gradient::add_coulomb_weight(w, q, &[(v1, d_c), (d_c, d_al), (v3, d_cl), (d_cl, d_sa)]);
        if base.is_some() {
            gradient::add_coulomb_weight(w, q, &[(d_c, d_b)]);
        }

        stage.end([held.gpu(GPU0).stream()])?;
        let stage = scope!("sides");
        // 4. The exchange sides' slabs, `(Q, i, p)` at `Q + n_aux (i +
        //    n_core p)`, fitted by L⁻ᵀ: c′ of (C_core, C_occ)'s pairs,
        //    `T′_ip = Σ_r K_ri T_pr + K_rp T_ir`, and c G, `(T G)_ip`, from
        //    T^w's `T_xr` at `Q + n_aux (x + n_occ r)`.
        let (mut side, mut partner_side) = (home(h_side, "side"), home(h_partner_side, "side"));
        if nc > 0 {
            let t = |x: usize, r: usize| q * (x + o * r);
            side[..q * nc * o].fill(0.0);
            partner_side[..q * nc * o].fill(0.0);
            for p in 0..o {
                for i in 0..nc {
                    let to = q * (i + nc * p);
                    for r in 0..m {
                        let (ki, kp) = (k[r + m * i], k[r + m * p]);
                        let (from_p, from_i) = (t(p, r), t(i, r));
                        for j in 0..q {
                            side[to + j] += ki * partner[from_p + j] + kp * partner[from_i + j];
                        }
                    }
                    if p < nc {
                        partner_side[to..to + q].copy_from_slice(&partner[t(i, p)..t(i, p) + q]);
                    } else {
                        for u in 0..a {
                            let g = gamma[u + a * (p - nc)];
                            let from = t(i, nc + u);
                            for j in 0..q {
                                partner_side[to + j] += g * partner[from + j];
                            }
                        }
                    }
                }
            }
            let gpu = held.gpu(GPU0);
            side = fitted(gpu, &factor, &mut core, side, (qi, ci * oi))?;
            side = turn_read!(gpu.stream().download(side, &core)?)?;
            partner_side = fitted(gpu, &factor, &mut core, partner_side, (qi, ci * oi))?;
            partner_side = turn_read!(gpu.stream().download(partner_side, &core)?)?;
        }
        // The base's: c, `T_ip` over (C_core, C_occ), and c G_b, as
        // [`Self::build`]'s at ω = 1, from T^w's occupied block.
        let (mut base_side, mut base_partner_side) = (
            home(h_base_side, "base side"),
            home(h_base_partner_side, "base side"),
        );
        if let (Some((gamma_b, _)), true) = (base, nc > 0) {
            let t = |x: usize, r: usize| q * (x + o * r);
            base_partner_side[..q * nc * o].fill(0.0);
            for p in 0..o {
                for i in 0..nc {
                    let to = q * (i + nc * p);
                    base_side[to..to + q].copy_from_slice(&partner[t(i, p)..t(i, p) + q]);
                    if p < nc {
                        base_partner_side[to..to + q]
                            .copy_from_slice(&partner[t(i, p)..t(i, p) + q]);
                    } else {
                        for u in 0..a {
                            let g = gamma_b[u + a * (p - nc)];
                            let from = t(i, nc + u);
                            for j in 0..q {
                                base_partner_side[to + j] += g * partner[from + j];
                            }
                        }
                    }
                }
            }
            let gpu = held.gpu(GPU0);
            base_side = fitted(gpu, &factor, &mut core, base_side, (qi, ci * oi))?;
            base_side = turn_read!(gpu.stream().download(base_side, &core)?)?;
            base_partner_side = fitted(gpu, &factor, &mut core, base_partner_side, (qi, ci * oi))?;
            base_partner_side = turn_read!(gpu.stream().download(base_partner_side, &core)?)?;
        }

        stage.end([held.gpu(GPU0).stream()])?;
        // 5. The two passes: the widened store's columns `[0, cut)` with
        //    the first two pairs and P₊'s cross, the base's pair of sides
        //    beside it, `[cut, n_mo)` with the other two and P₋'s, the
        //    slab of P₋'s side −c′; the second's pieces into the rotation's
        //    own host end, then added, its exchange subtracted.
        let cut = if o < m { o } else { m - 1 };
        let (three_minus, rest) = h_minus.split_at_mut(n3 * n3);
        let (coulomb_minus, exchange_minus) = rest.split_at_mut(n3 * n3);
        let exchange_minus = &mut exchange_minus[..n3 * n3];
        let sides = q * nc * o;
        let pairs = [
            [
                (v1, part(&d_core, 0, n * n)),
                (d_c, part(&d_act_l, 0, n * n)),
            ],
            [
                (v3, part(&d_core_l, 0, n * n)),
                (d_cl, part(&d_act, 0, n * n)),
            ],
        ];
        let [first_pairs, second_pairs] = pairs;
        for (sign, outputs, (columns, pass_pairs)) in [
            (1.0, 0, (0..cut, first_pairs)),
            (-1.0, 1, (cut..m, second_pairs)),
        ] {
            let (three, coulomb, exchange) = if outputs == 0 {
                (
                    &mut *three_center,
                    &mut *cross_coulomb,
                    &mut *cross_exchange,
                )
            } else {
                (&mut *three_minus, &mut *coulomb_minus, &mut *exchange_minus)
            };
            let pair = (nc > 0).then(|| {
                let factors = if sign > 0.0 { &plus } else { &minus };
                let (vector, density) = if sign > 0.0 {
                    (v_side_l, part(&d_side, 0, n * n))
                } else {
                    (v_side, part(&d, 0, n * n))
                };
                let (t_vector, t_density) = if sign > 0.0 {
                    (d_c, part(&d_core, 0, n * n))
                } else {
                    (d_cl, part(&d_core_l, 0, n * n))
                };
                let first = CrossSide::new(
                    &side[..sides],
                    part(factors, 0, n * nc),
                    part(factors, 0, n * o),
                    (vector, density),
                );
                let second = CrossSide::new(
                    &partner_side[..sides],
                    c_core,
                    part(&right, 0, n * o),
                    (t_vector, t_density),
                );
                let base_pair = (sign > 0.0 && base.is_some()).then(|| {
                    [
                        CrossSide::new(
                            &base_side[..sides],
                            c_core,
                            c_occ,
                            (v_side_b, part(&d_base, 0, n * n)),
                        ),
                        CrossSide::new(
                            &base_partner_side[..sides],
                            c_core,
                            part(&right_base, 0, n * o),
                            (d_c, part(&d_core, 0, n * n)),
                        ),
                    ]
                });
                match base_pair {
                    Some(base_pair) => ([[first, second], base_pair], 2),
                    None => ([[first, second]; 2], 1),
                }
            });
            if pair.is_none() {
                coulomb.fill(0.0);
                exchange.fill(0.0);
            }
            let cross = pair
                .as_ref()
                .map(|(pairs, count)| (m1, &pairs[..*count], [coulomb, exchange]));
            manager.hessian(
                dims,
                bases,
                held,
                pass,
                &pass_pairs,
                Store::new(
                    &store[q * o * columns.start..q * o * columns.end],
                    c_occ,
                    part(&c, n * columns.start, n * columns.len()),
                    -1.0,
                ),
                HessianInto {
                    three_center: three,
                    exchange: None,
                    gradient: None,
                    cross,
                    localized: None,
                },
            )?;
            // P₋'s side takes −c′: r[P₊] − r[P₋] = 2 r′ to the last term.
            side[..sides].iter_mut().for_each(|v| *v = -*v);
        }
        for (into, minus_piece, sign) in [
            (&mut *three_center, &*three_minus, 1.0),
            (&mut *cross_coulomb, &*coulomb_minus, 1.0),
            (&mut *cross_exchange, &*exchange_minus, -1.0),
        ] {
            for (x, y) in into.iter_mut().zip(minus_piece) {
                *x += sign * y;
            }
        }
        *h_side = Some(side);
        *h_partner_side = Some(partner_side);
        *h_base_side = Some(base_side);
        *h_base_partner_side = Some(base_partner_side);

        let stage = scope!("active pairs");
        // 6. The active pairs fitted, c_aa = L⁻ᵀ T_aa, and the rotated
        //    ones, `c_X = L⁻ᵀ T_X`, `(T_X)_ut = Σ_r K_r,t T_ur`, both
        //    `(Q, u, t)` at `Q + n_aux (u + n_act t)` as the derivative's
        //    blocks over (C_act, C_act) and (C̃_act, C_act).
        {
            let t = |x: usize, r: usize| q * (x + o * r);
            let gpu = held.gpu(GPU0);
            let mut up = home(h_act, "active pairs");
            for tt in 0..a {
                for u in 0..a {
                    let (from, to) = (t(nc + u, nc + tt), q * (u + a * tt));
                    up[to..to + q].copy_from_slice(&partner[from..from + q]);
                }
            }
            up = fitted(gpu, &factor, &mut c_act, up, (qi, (a * a) as i32))?;
            up[..blk].fill(0.0);
            for tt in 0..a {
                for u in 0..a {
                    let to = q * (u + a * tt);
                    for r in 0..m {
                        let kr = k[r + m * (nc + tt)];
                        if kr == 0.0 {
                            continue;
                        }
                        let from = t(nc + u, r);
                        for j in 0..q {
                            up[to + j] += kr * partner[from + j];
                        }
                    }
                }
            }
            *h_act = Some(fitted(gpu, &factor, &mut c_x, up, (qi, (a * a) as i32))?);
        }
        *h_kappa = Some(k);

        stage.end([held.gpu(GPU0).stream()])?;
        let stage = scope!("r gauge");
        // 7. Every coordinate's r-gauge block over (C_act, C_act) and X's
        //    over (C̃_act, C_act).
        let c_tilde_act = part(&c_tilde, n * nc, n * a);
        for (left, fitted_pairs, into) in [
            (c_act_orbitals, part(&c_act, 0, blk), &mut blocks),
            (c_tilde_act, part(&c_x, 0, blk), &mut x_blocks),
        ] {
            r_gauge(
                manager,
                (dims, bases),
                held,
                records,
                (left, c_act_orbitals, a),
                (m1, part(&factor, 0, q * q), fitted_pairs),
                (&mut slab, &mut metric_term, into),
                most,
            )?;
        }

        stage.end([held.gpu(GPU0).stream()])?;
        let _gram = scope!("gram");
        // 8. G = ⟨X^x, r^y Γ̄⟩, and the piece 2 (G + Gᵀ).
        let gpu = held.gpu(GPU0);
        let mut up = home(h_gamma2, "Γ");
        up.copy_from_slice(gamma2);
        *h_gamma2 = Some(turn_read!(gpu.stream().upload(&mut gamma2_device, up)?)?);
        gram_of(
            gpu,
            (part(&blocks, 0, n3 * blk), part(&x_blocks, 0, n3 * blk)),
            part(&gamma2_device, 0, a2 * a2),
            (&mut metric_term, &mut gram),
            (q, a2, n3, most),
        )?;
        let back = turn_read!(gpu.stream().download(home(h_gram, "Gram matrix"), &gram)?)?;
        for x in 0..n3 {
            for y in 0..n3 {
                cross_active[x * n3 + y] = 2.0 * (back[y + n3 * x] + back[x + n3 * y]);
            }
        }
        *h_gram = Some(back);

        // 9. The base's `Σ Γ_b r^x r^y`, Γ_b in Γ̄'s tenant, spent.
        if let Some((_, gamma2_b)) = base {
            let mut up = home(h_gamma2, "Γ");
            up.copy_from_slice(gamma2_b);
            *h_gamma2 = Some(turn_read!(gpu.stream().upload(&mut gamma2_device, up)?)?);
            gram_of(
                gpu,
                (part(&blocks, 0, n3 * blk), part(&blocks, 0, n3 * blk)),
                part(&gamma2_device, 0, a2 * a2),
                (&mut metric_term, &mut gram),
                (q, a2, n3, most),
            )?;
            let back = turn_read!(gpu.stream().download(home(h_gram, "Gram matrix"), &gram)?)?;
            for (piece, b) in cross_active.iter_mut().zip(&back[..n3 * n3]) {
                *piece += b;
            }
            *h_gram = Some(back);
        }
        Ok(())
    }
}

/// `end` uploaded into `into` and fitted there, `L⁻ᵀ` against the metric's
/// lower factor over `columns` columns of `n_aux` rows: the end back.
fn fitted<'a>(
    gpu: &GpuResources,
    factor: &PartMut<'_, f64>,
    into: &mut PartMut<'_, f64>,
    end: PinnedScratch<'a, f64>,
    (qi, columns): (i32, i32),
) -> Result<PinnedScratch<'a, f64>> {
    let end = turn_read!(gpu.stream().upload(&mut *into, end)?)?;
    fb_recipes::trsm(
        gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, columns, 1.0, factor, qi, into, qi,
    )?;
    Ok(end)
}

/// Every coordinate's block over `(left, right)`, `n_act` columns each,
/// moved to the r gauge into `blocks` a run of atoms at a time: `r^x =
/// B^[x] − ½ L⁻¹ M^x c`, c the same factors' pairs fitted on gpu0, M^x
/// from M¹'s rows on the coordinate's atom by two gemms, and one trsm
/// against `factor`, the metric's lower factor.
#[allow(
    clippy::too_many_arguments,
    reason = "the manager's walk, its factors, the fit and the tenants it runs in"
)]
fn r_gauge(
    manager: &EriManager,
    (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
    held: &mut Held<'_>,
    records: &mut ResidentScratch<'_>,
    (left, right, a): (Part<'_, f64>, Part<'_, f64>, usize),
    (m1, factor, fitted_pairs): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (slab, metric_term, blocks): (
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
        &mut PartMut<'_, f64>,
    ),
    most: usize,
) -> Status {
    let q = dims.n_aux;
    let (a2, atoms) = (a * a, bases.0.natoms() as usize);
    let blk = q * a2;
    let (qi, a2i) = (q as i32, a2 as i32);
    let functions = atom_functions(bases.1);
    manager.transform_derivative(
        dims,
        bases,
        held,
        records,
        0..atoms,
        (left, a),
        (right, a),
        m1,
        (slab, most),
        |gpu, run, derivative| {
            let s = run.len();
            let cols = 3 * s * a2;
            let mut term = part_mut(&mut *metric_term, 0, 3 * s * blk);
            gpu.stream().zero(&mut term)?;
            // M^x c: [P on A] M¹_PQ c_Q into A's rows, and
            // Σ_(Q on A) M¹_QP c_Q into every row.
            for atom in run.clone() {
                let pa = &functions[atom];
                if pa.is_empty() {
                    continue;
                }
                let qai = pa.len() as i32;
                for k in 0..3 {
                    let at = (3 * (atom - run.start) + k) * blk;
                    let m1k = part(&m1, k * q * q + pa.start, q * q - pa.start);
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        qai,
                        a2i,
                        qi,
                        1.0,
                        &m1k,
                        qi,
                        &fitted_pairs,
                        qi,
                        1.0,
                        &mut part_mut(&mut term, at + pa.start, blk - pa.start),
                        qi,
                    )?;
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        qi,
                        a2i,
                        qai,
                        1.0,
                        &m1k,
                        qi,
                        &part(&fitted_pairs, pa.start, blk - pa.start),
                        qi,
                        1.0,
                        &mut part_mut(&mut term, at, blk),
                        qi,
                    )?;
                }
            }
            fb_recipes::trsm(
                gpu,
                LEFT,
                LOWER,
                OP_N,
                NON_UNIT,
                qi,
                cols as i32,
                1.0,
                &factor,
                qi,
                &mut term,
                qi,
            )?;
            gpu.geam(
                OP_N,
                OP_N,
                qi,
                cols as i32,
                1.0,
                &derivative,
                qi,
                -0.5,
                &term,
                qi,
                &mut part_mut(&mut *blocks, 3 * run.start * blk, 3 * s * blk),
                qi,
            )
        },
    )
}

/// The Gram matrix `gram[y + 3 n_atom x] = ⟨X^x, r^y Γ⟩`, `Σ_tuvw Γ_tuvw
/// X^x_tu r^y_vw`, of the blocks `(r, x)` (one `n_aux n_act²` block a
/// coordinate), a run of `3 most` coordinates y at a time: `Z^y = r^y Γᵀ`
/// into `z` by one strided-batched gemm, then `Z^yᵀ X` into rows y.
fn gram_of(
    gpu: &GpuResources,
    (r, x): (Part<'_, f64>, Part<'_, f64>),
    gamma2: Part<'_, f64>,
    (z, gram): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>),
    (q, a2, n3, most): (usize, usize, usize, usize),
) -> Status {
    let blk = q * a2;
    let (qi, a2i, blki, n3i) = (q as i32, a2 as i32, blk as i32, n3 as i32);
    for y0 in (0..n3).step_by(3 * most) {
        let width = (3 * most).min(n3 - y0);
        let wi = width as i32;
        gpu.gemm_strided_batched(
            OP_N,
            OP_T,
            qi,
            a2i,
            a2i,
            1.0,
            &part(&r, y0 * blk, width * blk),
            qi,
            i64::from(blki),
            &gamma2,
            a2i,
            0,
            0.0,
            &mut part_mut(&mut *z, 0, width * blk),
            qi,
            i64::from(blki),
            wi,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            wi,
            n3i,
            blki,
            1.0,
            &part(&*z, 0, width * blk),
            blki,
            &x,
            blki,
            0.0,
            &mut part_mut(&mut *gram, y0, n3 * n3 - y0),
            n3i,
        )?;
    }
    Ok(())
}
