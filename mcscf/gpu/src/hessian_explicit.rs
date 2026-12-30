//! Computes the CASSCF Hessian's explicit two-electron part at fixed
//! orbitals and any active (γ, Γ), over the SCF's `EriManager` and no kernel
//! of its own.
//!
//! It is the port of `cpp-final:src/hessian/df_casscf_two_electron.cpp` in
//! the store form of `docs/casscf_hessian.md` ("E_xy"). For the functional
//! `E_ω(γ, Γ) = ω E_cc + E_act(γ, Γ)` of [`crate::gradient`] at converged
//! orbitals C,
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
//! **The core's own part** is [`crate::gradient`]'s switch ω: D_c in the
//! first Coulomb side and the pairs, the store's core–core block, and G's
//! core diagonal. With no core there is no cross side: the J and
//! exchange pieces are zero.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core::le;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::Part;
use fb_core_gpu::flow::Held;
#[cfg(doc)]
use fb_integrals::df_eri::HessianInto;
use fb_integrals::df_eri::{EriDims, EriManager, ResidentScratch};

use crate::gradient;

mod build;
mod gauge;
mod rotated;

/// The GPU everything past the manager's passes runs on.
const GPU0: usize = 0;
/// The explicit pass's Coulomb pairs: the gradient's two.
const PAIRS: usize = 2;
/// The cross terms' sides: a store and its partner.
const SIDES: usize = 2;

/// Returns the `(device, pinned)` bytes of the ERI buffer that the manager
/// calls of [`Tenants::build`] need at the least, at `n_core` core and
/// `n_act` active orbitals over `n_gpus` GPUs.
///
/// It is the largest of [`gradient::least`]'s, the cross terms' at a batch
/// of one column ([`EriManager::hessian_least`]: the explicit store's own at
/// `n_occ`, which the pass asks of its manager, and two sides at `n_core`)
/// and the active block's ([`EriManager::transform_derivative_least`] over
/// `(n_act, n_act)`). What the `eri` step makes the buffer at for a plan
/// that calls it.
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

/// Returns the `(device, pinned)` bytes of the ERI buffer that the manager
/// calls of [`Tenants::rotated`] need at the least, at `n_mo` orbitals,
/// `n_core` core and `n_act` active over `n_gpus` GPUs.
///
/// They are [`least`]'s, the Lagrangian gradient's at `(n_occ, n_mo)`
/// ([`gradient::lagrangian_least`]: the transform of C by C_occ and the
/// passes over the widened store), and the first pass's with a base, two
/// pairs of cross sides ([`EriManager::hessian_two_pairs_least`], at the
/// explicit store's `n_occ` and at two sides of `n_core`). What the `eri`
/// step makes the buffer at for a plan that calls it.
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

/// Holds the layout of the tenants [`Tenants::build`] lays in the caller's
/// step scratch.
///
/// On every GPU first the fit's resident scratch
/// ([`EriManager::fit_scratch`]), then the explicit pass's past it
/// ([`EriManager::hessian_scratch`] at two pairs); on gpu0 then the active
/// block's records ([`EriManager::transform_derivative_scratch`]) and past
/// them its own: D, D_c, D_a, `C_act γ` and C_occ G, the metric's factor and
/// its tile and flag, the exchange side's fitted c, the active pairs fitted,
/// Γ, the run's derivative slab and its metric term, the r-gauge block of
/// every coordinate and the Gram matrix on the device; γ, Γ, the two
/// exchange slabs, the active pairs, the five fitted vectors and the Gram
/// matrix's host end pinned. [`Spans::with_rotation`] lays
/// [`Tenants::rotated`]'s own past them.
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
    ) -> Self {
        Self::past((0, 0), dims, n_atom, orbitals, most)
    }

    /// [`Self::new`]'s layout past the `(device, pinned)` bytes `past` of
    /// the step's region, which a caller's own tenants hold: the
    /// manager's passes start there on every GPU.
    #[debug_requires(
        le!(1, most) && le!(most, n_atom),
        "a run is at least one atom and at most every atom"
    )]
    #[must_use]
    pub fn past(
        past: (usize, usize),
        dims: &EriDims,
        n_atom: usize,
        (n_mo, n_core, n_act): (usize, usize, usize),
        most: usize,
    ) -> Self {
        let (n, q) = (dims.n_ao, dims.n_aux);
        let (m, nc, a) = (n_mo, n_core, n_act);
        let o = nc + a;
        let (blk, n3) = (q * a * a, 3 * n_atom);
        let hessian_past = EriManager::fit_scratch(dims, past.into());
        let pass = EriManager::hessian_scratch(dims, n_atom, PAIRS, hessian_past.into());
        let records = EriManager::transform_derivative_scratch(dims, pass.into());
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let _: Span<u8> = device.span(records.0);
        let _: Span<u8> = pinned.span(records.1);
        let mut spans = Self {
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
    pub fn with_rotation(mut self) -> Self {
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
            fit: ResidentScratch::new(scratch, self.fit_past.into()),
            pass: ResidentScratch::new(scratch, self.hessian_past.into()),
            records: ResidentScratch::new(scratch, self.records_past.into()),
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

/// The manager's passes as a stage runs them: the manager, its dimensions,
/// the orbital and aux sets it was built for, and the guards.
struct Passes<'p, 'h> {
    manager: &'p EriManager,
    dims: &'p EriDims,
    basis: &'p BasisSet,
    aux: &'p BasisSet,
    held: &'p mut Held<'h>,
}

/// The orbitals on gpu0: C whole, its core (one column at the least),
/// active and occupied columns, and the counts of core and active.
#[derive(Clone, Copy)]
struct Orbitals<'c> {
    c: Part<'c, f64>,
    core: Part<'c, f64>,
    act: Part<'c, f64>,
    occ: Part<'c, f64>,
    nc: usize,
    a: usize,
}

/// The host's store and its partner.
struct Stores<'s> {
    store: &'s mut [f64],
    partner: &'s mut [f64],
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
