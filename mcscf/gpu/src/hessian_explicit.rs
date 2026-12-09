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
//! and [`build`] leaves the five pieces apart in the caller's [`Pieces`]:
//!
//! | Piece | Form | Through |
//! |---|---|---|
//! | [`Pieces::three_center`] | `Σ Γ_P,mn (mn\|P)^xy`, Γ the gradient's `Γᴷ + Γᴶ` | [`gradient::build`]'s store, partner and two Coulomb pairs, then one [`EriManager::hessian`] pass at scale −1 |
//! | [`Pieces::w`] | W_PQ, which the host's `Σ W_PQ (P\|Q)^xy` contracts (`metric_hessian`) | [`gradient::build`]'s `Wᴷ + Wᴶ` |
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
//! | C++ (`cpp-final:src/hessian/df_casscf_two_electron.cpp`) | Rust |
//! |---|---|
//! | `df_casscf_two_electron` at one root's RDMs | [`build`], at any (γ, Γ, ω) |
//! | its J, K and active cross pieces, an occupied atom block a walk | [`HessianInto::cross`]'s two sides, and the active block's Gram matrix |
//! | `df_casscf_two_electron_footprint` | [`Spans`], [`least`] |
//! | the rotation K's derivative | not ported here: L_xy's z_o part (#3106) |

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::{
    DeviceSlice, Part, part, part_mut, wwr_blas_diag_type, wwr_blas_fill_mode, wwr_blas_side_mode,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{
    CrossSide, EriDims, EriManager, GradientInto, HessianInto, ResidentScratch, Store,
};

use crate::gradient;
use crate::{OP_N, OP_T};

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

/// The `(device, pinned)` bytes of the ERI buffer [`build`]'s manager calls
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

/// Refuse a plan [`build`] cannot run: a basis past the derivative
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

/// [`build`]'s tenants of the caller's step scratch: on every GPU first
/// [`gradient::Spans`]' layout, then the explicit pass's resident scratch
/// past it ([`EriManager::hessian_scratch`] at two pairs); on gpu0 then the
/// active block's records ([`EriManager::transform_derivative_scratch`])
/// and past them its own: the zero Fock, D and W [`gradient::build`]
/// writes, D_c, D_a, `C_act γ` and C_occ G, the metric's factor and its
/// tile and flag, the exchange side's fitted c, the active pairs fitted,
/// Γ, the run's derivative slab and its metric term, the r-gauge block of
/// every coordinate and the Gram matrix on the device; γ, Γ, the two
/// exchange slabs, the active pairs, the four fitted vectors, the
/// gradient's discarded three-center term and the Gram matrix's host end
/// pinned.
pub struct Spans {
    shape: Shape,
    gradient: gradient::Spans,
    /// The `(device, pinned)` bytes before the pass's and the records'.
    hessian_past: (usize, usize),
    records_past: (usize, usize),
    gpu0: (usize, usize),
    others: (usize, usize),
    fock: Span<f64>,
    d: Span<f64>,
    w: Span<f64>,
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
    h_gradient: Span<f64>,
    h_gram: Span<f64>,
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
        (n_mo, n_core, n_act): (usize, usize, usize),
        most: usize,
    ) -> Spans {
        let (n, q) = (dims.n_ao, dims.n_aux);
        let (m, nc, a) = (n_mo, n_core, n_act);
        let o = nc + a;
        let (blk, n3) = (q * a * a, 3 * n_atom);
        let gradient = gradient::Spans::new(dims, n_atom, (m, a));
        let hessian_past = gradient.gpu0();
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
            gradient,
            hessian_past,
            records_past: pass,
            gpu0: (0, 0),
            others: pass,
            fock: device.span(m * m),
            d: device.span(n * n),
            w: device.span(n * n),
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
            h_vectors: pinned.span(4 * q),
            h_gradient: pinned.span(n3),
            h_gram: pinned.span(n3 * n3),
        };
        spans.gpu0 = (device.bytes(), pinned.bytes());
        spans
    }

    /// The `(device, pinned)` bytes the step declares on gpu0, the
    /// manager's tenants included.
    #[must_use]
    pub fn gpu0(&self) -> (usize, usize) {
        self.gpu0
    }

    /// The `(device, pinned)` bytes on every other GPU: the gradient's
    /// layout's bytes before the explicit pass's resident scratch, then
    /// that scratch.
    #[must_use]
    pub fn others(&self) -> (usize, usize) {
        self.others
    }
}

/// Where [`build`] leaves its pieces, on the host: the caller's slices,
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
fn atom_functions(aux: &BasisSet) -> Vec<Range<usize>> {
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

/// The explicit two-electron part's five pieces into `into` (the module's
/// table), for the functional `E_ω(γ, Γ)` at the orbitals `c`, `n_ao ×
/// n_mo` on gpu0: columns `[0, n_core)` the core, then `n_act` active,
/// then the virtuals. γ, Γ and ω are [`gradient::build`]'s, on the host
/// in `make_rdm12`'s spin-summed convention: one root's, or a mix's.
/// `metric` is the fit's metric `(P|Q)`, `n_aux²` on gpu0, factored here,
/// and `m1` M¹ on gpu0, `3 n_aux²`, `∂(P|Q)/∂A_k` with A the centre of P at
/// `k n_aux² + P + n_aux Q` (`fb_integrals_host`'s
/// `metric_derivative_into`). `store` and `partner` are the host's `n_aux ×
/// n_occ × n_occ`: on return the fitted store and T, as
/// [`gradient::build`] leaves them.
///
/// `spans` is the layout the step declared ([`Spans::new`] at these
/// dimensions), carved here from `scratch`, so `build` runs once a body,
/// as [`gradient::build`] does. The manager is the SCF's, made at a least
/// holding [`least`]'s, its passes over every GPU with the GPU guards and
/// the manager's in `held`; `bases` are the orbital and aux sets it was
/// built for.
///
/// # Errors
/// `Unsupported` for a basis past the derivative kernels
/// ([`EriManager::derivatives_reach`]), before anything is enqueued; an
/// enqueue's, a launch's or a read's failure, and the manager calls'.
///
/// # Panics
/// If the manager's state is held elsewhere: the caller did not declare
/// the manager's lock. If a span meets a tenant already carved from
/// `scratch`: `build` is called twice in one body.
#[debug_requires(
    le!(1, n_act) && le!(n_core + n_act, n_mo) && le!(n_mo, dims.n_ao),
    "n_act at least 1, the core and the active space within C's n_mo columns, at most n_ao"
)]
#[debug_requires(
    eq!(spans.shape.n, dims.n_ao)
        && eq!(spans.shape.q, dims.n_aux)
        && eq!(spans.shape.m, n_mo)
        && eq!(spans.shape.nc, n_core)
        && eq!(spans.shape.a, n_act)
        && eq!(spans.shape.atoms, bases.0.natoms() as usize),
    "the spans were laid out for these dimensions"
)]
#[debug_requires(
    fits_i32!((3 * spans.shape.atoms * dims.n_aux).checked_mul(n_act * n_act)),
    "every coordinate's active block, 3 n_atom n_aux n_act², is a 32-bit extent"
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
    .all(|&len| len == 9 * spans.shape.atoms * spans.shape.atoms)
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
    manager: &EriManager,
    (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
    held: &mut Held<'_>,
    (scratch, spans): (&Lease<'_>, Spans),
    (c, n_mo): (Part<'_, f64>, usize),
    (n_core, n_act): (usize, usize),
    (gamma, gamma2, omega): (&[f64], &[f64], f64),
    (metric, m1): (Part<'_, f64>, Part<'_, f64>),
    (store, partner): (&mut [f64], &mut [f64]),
    into: Pieces<'_>,
) -> Status {
    EriManager::derivatives_reach(dims)?;
    let Shape {
        n, q, atoms, most, ..
    } = spans.shape;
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
    let dev = |span| scratch.device(GPU0, span);
    let pin = |span| scratch.pinned(GPU0, span);
    let (mut fock, mut d, mut w_ao) = (dev(spans.fock), dev(spans.d), dev(spans.w));
    let (mut d_core, mut d_act) = (dev(spans.d_core), dev(spans.d_act));
    let (mut gamma_device, mut half, mut right) =
        (dev(spans.gamma), dev(spans.half), dev(spans.right));
    let (mut factor, mut tile) = (dev(spans.factor), dev(spans.tile));
    let mut flag = scratch.device(GPU0, spans.flag);
    let (mut core, mut c_act, mut gamma2_device) =
        (dev(spans.core), dev(spans.c_act), dev(spans.gamma2));
    let (mut slab, mut metric_term) = (dev(spans.slab), dev(spans.metric_term));
    let (mut blocks, mut gram) = (dev(spans.blocks), dev(spans.gram));
    let (h_gamma, h_gamma2, h_act) = (pin(spans.h_gamma), pin(spans.h_gamma2), pin(spans.h_act));
    let [h_side, h_partner_side] = spans.h_sides.map(pin);
    let (mut h_vectors, mut h_gradient) = (pin(spans.h_vectors), pin(spans.h_gradient));
    let h_gram = pin(spans.h_gram);
    // The extents the BLAS takes, each within the contracts' i32.
    let (ni, qi, ai, a2i, ci, oi) = (n as i32, q as i32, a as i32, a2 as i32, nc as i32, o as i32);
    let c_core = part(&c, 0, n * nc.max(1));
    let c_act_orbitals = part(&c, n * nc, n * a);
    let c_occ = part(&c, 0, n * o);

    // 1. The gradient's store, partner, pairs and W_PQ, at a zero Fock:
    //    the overlap's weight W it also forms is not read.
    held.gpu(GPU0).stream().zero(&mut fock)?;
    gradient::build(
        manager,
        (dims, bases),
        held,
        (scratch, spans.gradient),
        (c, n_mo),
        (nc, a),
        (gamma, gamma2, omega),
        part(&fock, 0, n_mo * n_mo),
        (store, partner),
        (&mut d, &mut w_ao),
        GradientInto {
            three_center: &mut h_gradient,
            w,
            exchange: None,
        },
    )?;

    // 2. On gpu0: D_c, D_a, the first Coulomb side's ω D_c + 2 D_a into D,
    //    C_occ G and the metric's factor.
    {
        let gpu = held.gpu(GPU0);
        let mut h_gamma = h_gamma;
        h_gamma.copy_from_slice(gamma);
        // Nothing rewrites γ's host end: the `Pending` is dropped, the bytes
        // carved to the body's end.
        drop(gpu.stream().upload(&mut gamma_device, h_gamma)?);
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
        // The manager factored this metric at its build and refused one not
        // positive definite: the flag is not read.
        fb_recipes::cholesky(gpu, q, &mut factor, &mut tile, &mut flag)?;
    }

    // 3. The fitted vectors: d_c, d_a, the explicit pass's first pair's
    //    ω d_c + d_a and the first Coulomb side's ω d_c + 2 d_a.
    let (d_c, rest) = h_vectors.split_at_mut(q);
    let (d_a, rest) = rest.split_at_mut(q);
    let (v, v_side) = rest.split_at_mut(q);
    manager.coulomb_vector(dims, bases.0, held, part(&d_core, 0, n * n), d_c)?;
    manager.coulomb_vector(dims, bases.0, held, part(&d_act, 0, n * n), d_a)?;
    for (((v, s), c), a) in v.iter_mut().zip(v_side.iter_mut()).zip(&*d_c).zip(&*d_a) {
        *v = omega * c + a;
        *s = omega * c + 2.0 * a;
    }
    let (d_c, v, v_side) = (&*d_c, &*v, &*v_side);

    // 4. The exchange sides' slabs, `(Q, i, p)` at `Q + n_aux (i + n_core
    //    p)`: c over (C_core, C_occ), L⁻ᵀ times the partner's core rows,
    //    and the fitted store's core rows.
    let (mut h_side, mut h_partner_side) = (h_side, h_partner_side);
    if nc > 0 {
        for p in 0..o {
            for i in 0..nc {
                let (from, to) = (q * (i + o * p), q * (i + nc * p));
                h_side[to..to + q].copy_from_slice(&partner[from..from + q]);
                h_partner_side[to..to + q].copy_from_slice(&store[from..from + q]);
            }
        }
        let gpu = held.gpu(GPU0);
        h_side = turn_read!(gpu.stream().upload(&mut core, h_side)?)?;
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
        h_side = turn_read!(gpu.stream().download(h_side, &core)?)?;
    }

    // 5. The explicit pass over the gradient's store and pairs, with the J
    //    and core-exchange cross sides.
    let cross = if nc > 0 {
        let first = CrossSide::new(
            &h_side[..q * nc * o],
            c_core,
            c_occ,
            (v_side, part(&d, 0, n * n)),
        );
        let second = CrossSide::new(
            &h_partner_side[..q * nc * o],
            c_core,
            part(&right, 0, n * o),
            (d_c, part(&d_core, 0, n * n)),
        );
        Some((m1, [first, second], [cross_coulomb, cross_exchange]))
    } else {
        cross_coulomb.fill(0.0);
        cross_exchange.fill(0.0);
        None
    };
    manager.hessian(
        dims,
        bases,
        held,
        &mut ResidentScratch::new(scratch, spans.hessian_past),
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

    // 6. The active pairs fitted, c_aa = L⁻ᵀ T_aa, `(Q, u, t)` at
    //    `Q + n_aux (u + n_act t)` as the derivative's blocks.
    {
        let mut h_act = h_act;
        for t in 0..a {
            for u in 0..a {
                let (from, to) = (q * (nc + u + o * (nc + t)), q * (u + a * t));
                h_act[to..to + q].copy_from_slice(&partner[from..from + q]);
            }
        }
        let gpu = held.gpu(GPU0);
        // Nothing rewrites the pairs' host end: the `Pending` is dropped.
        drop(gpu.stream().upload(&mut c_act, h_act)?);
        fb_recipes::trsm(
            gpu, LEFT, LOWER, OP_T, NON_UNIT, qi, a2i, 1.0, &factor, qi, &mut c_act, qi,
        )?;
    }

    // 7. Every coordinate's active block in the r gauge, a run of atoms at
    //    a time: r^x = B^[x] − ½ L⁻¹ M^x c_aa.
    let functions = atom_functions(bases.1);
    let mut records = ResidentScratch::new(scratch, spans.records_past);
    manager.transform_derivative(
        dims,
        bases,
        held,
        &mut records,
        0..atoms,
        (c_act_orbitals, a),
        (c_act_orbitals, a),
        m1,
        (&mut slab, most),
        |gpu, run, derivative| {
            let s = run.len();
            let cols = 3 * s * a2;
            let mut term = part_mut(&mut metric_term, 0, 3 * s * blk);
            gpu.stream().zero(&mut term)?;
            // M^x c_aa: [P on A] M¹_PQ c_Q into A's rows, and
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
                        &c_act,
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
                        &part(&c_act, pa.start, blk - pa.start),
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
                &mut part_mut(&mut blocks, 3 * run.start * blk, 3 * s * blk),
                qi,
            )
        },
    )?;
    drop(records);

    // 8. The Gram matrix, a run of coordinates y at a time: Z^y = r^y Γᵀ
    //    into the metric term's room, then `Z^yᵀ r^x` into rows y.
    {
        let gpu = held.gpu(GPU0);
        let mut h_gamma2 = h_gamma2;
        h_gamma2.copy_from_slice(gamma2);
        // Nothing rewrites Γ's host end: the `Pending` is dropped.
        drop(gpu.stream().upload(&mut gamma2_device, h_gamma2)?);
        let (blki, n3i) = (blk as i32, n3 as i32);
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
                &part(&blocks, y0 * blk, width * blk),
                qi,
                i64::from(blki),
                &gamma2_device,
                a2i,
                0,
                0.0,
                &mut part_mut(&mut metric_term, 0, width * blk),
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
                &part(&metric_term, 0, width * blk),
                blki,
                &blocks,
                blki,
                0.0,
                &mut part_mut(&mut gram, y0, n3 * n3 - y0),
                n3i,
            )?;
        }
        let h_gram = turn_read!(gpu.stream().download(h_gram, &gram)?)?;
        cross_active.copy_from_slice(&h_gram[..n3 * n3]);
    }
    Ok(())
}
