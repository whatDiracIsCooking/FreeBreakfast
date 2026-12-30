//! `casscf_hessian_response`'s body (`docs/casscf_hessian.md`, "Steps",
//! "The state-specific Hessian"), the step's `compute`
//! ([`cp_response`]): the CP columns in batches, λ^x by the block solve
//! (with dynamic weights its Woodbury path, [`Woodbury`]), and one root's
//! response or a state average's four terms ([`Sa`]) with the field's
//! columns and block. Its layout is beside it ([`cp_layout`],
//! [`CpTenants`]), which the step declares in its `mem_budget` and whose
//! lease it hands over.

use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{StringSet, StringSpans};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};
use fb_integrals_host::pool::HostPool;

use super::sa::FIELD_TERMS;
use super::{GPU0, MixSpans, Sa, SaSpans, WoodburySpans, g_lambda, stack_columns};
use crate::derivative::Point;
use crate::dynamic_hessian::{moved_weights, right_hand_side};
use crate::dynamic_weights::DynamicWeights;
use crate::fock::{self, Matrices};
use crate::hessian::{self, Hessian};
use crate::hessian_response::{Columns, DIPOLE, RESPONSE_TERMS};
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::{RelaxedHessian, Response};
use crate::root_rotation;
use crate::sa_terms::Rhs;
use crate::third_derivative::Rotations;
use crate::zvector::{BlockSpans, Lambda, response_tolerance_for, rotating_pairs};

/// Holds what the solve reads, which `fb-steps`' `casscf_hessian_response`
/// reads off the bus.
///
/// That is the orbital and fitting sets, the fit and its manager, the
/// nuclei's repulsion, the host pool, the field's origin and the atoms, the
/// orbitals and their strings, the converged CASSCF, its weights and root,
/// the response's tolerance and the dynamic weights, the stacks of the
/// CASSCF's `df_hessian` and, past one root, `casscf_response`'s z.
pub struct CpInputs<'a> {
    /// The orbital set.
    pub basis: &'a BasisSet,
    /// The fitting set.
    pub aux: &'a BasisSet,
    /// The fit's dimensions.
    pub dims: &'a EriDims,
    /// The fitted manager.
    pub manager: &'a EriManager,
    /// The nuclei's repulsion, hartree.
    pub e_nuc: f64,
    /// The host pool S^x's and h^F's integrals run on.
    pub pool: &'a HostPool,
    /// The dipole's origin, bohr.
    pub origin: [f64; 3],
    /// The atoms.
    pub n_atom: usize,
    /// `(n_ao, n_core, n_act)`.
    pub orbitals: (usize, usize, usize),
    /// The α and β strings.
    pub sets: &'a (StringSet, StringSet),
    /// The core Hamiltonian, `n_ao²`, on gpu0.
    pub h: Part<'a, f64>,
    /// The converged orbitals, `n_ao × n_mo`, on gpu0.
    pub c: Part<'a, f64>,
    /// The converged CI roots, `dim × nroots`, on gpu0.
    pub vectors: Part<'a, f64>,
    /// The roots' energies.
    pub energies: &'a [f64],
    /// The average's weights, one root's `[1.0]`.
    pub weights: &'a [f64],
    /// Root I's one-hot weights.
    pub one_hot: &'a [f64],
    /// The CP solve's tolerance.
    pub tolerance: f64,
    /// The dynamic weights, none at fixed.
    pub dynamic: Option<DynamicWeights>,
    /// Whether the dynamic weights' corrections are on (off only in a
    /// test build's control).
    pub corrections: bool,
    /// The CASSCF's `df_hessian`'s stacks.
    pub stacks: CpStacks<'a>,
    /// `casscf_response`'s z, past one root.
    pub z: Option<CpZ<'a>>,
}

/// The CASSCF's `df_hessian`'s stacks the response reads.
pub struct CpStacks<'a> {
    /// The right-hand sides' orbital, CI and Θ rows.
    pub rhs: [&'a [f64]; 3],
    /// A state average's root's own right-hand sides.
    pub root_rhs: [&'a [f64]; 3],
    /// H̃^x, `nroots²` a column.
    pub hamiltonian: &'a [f64],
    /// With dynamic weights E_s^(x) + V_nn^x.
    pub energy_x: &'a [f64],
    /// With dynamic weights z·g_r^(x).
    pub z_g_x: &'a [f64],
}

/// `casscf_response`'s z: z_o and z_c on gpu0, every pair's Θ, and with
/// dynamic weights the mix v and the roots' `[z_o, z_c, z_θ, g]`.
pub struct CpZ<'a> {
    /// z's orbital part on gpu0.
    pub z_o: Part<'a, f64>,
    /// z's CI part on gpu0.
    pub z_c: Part<'a, f64>,
    /// Every pair's Θ.
    pub theta: &'a [f64],
    /// The mix v.
    pub mix: &'a [f64],
    /// The roots' slabs.
    pub roots: [&'a [f64]; 4],
}

/// What the solve writes: `casscf_hessian_response`'s `Output`'s slabs,
/// and the CP batch's columns it was laid out for.
pub struct CpOutput<'a> {
    /// λ_o, `count` a column.
    pub lambda_orbital: &'a mut [f64],
    /// λ_c, the CI rows a column.
    pub lambda_ci: &'a mut [f64],
    /// Θ's λ, the rotating pairs a column.
    pub lambda_theta: &'a mut [f64],
    /// The response, `(3 n_atom)²`.
    pub response: &'a mut [f64],
    /// The field's block, `3 n_atom × 3`.
    pub field: &'a mut [f64],
    /// A state average's field terms ([`FIELD_TERMS`], then the dynamic ones).
    pub field_terms: &'a mut [f64],
    /// A state average's terms ([`RESPONSE_TERMS`], then the dynamic ones).
    pub terms: &'a mut [f64],
    /// Each column's products.
    pub products: &'a mut [usize],
    /// Each column's residual.
    pub residuals: &'a mut [f64],
    /// With dynamic weights g_s·λ^x.
    pub g_lambda: &'a mut [f64],
    /// Beside a QD `[nevpt2]` with dynamic weights ([`cp_columns`]) each
    /// root's D_x a_r = z·g_r^(x) + z·H_r·λ^x, `nroots × n_x` like
    /// `g_lambda`; empty otherwise, and not written.
    pub d_a: &'a mut [f64],
    /// The block solve's ρ.
    pub rho: &'a mut f64,
    /// The CP batch's columns.
    pub columns: usize,
}

/// Holds the layout of the scratch of `casscf_hessian_response` on gpu0, one
/// layout for `mem_budget`'s declaration and the body's carving.
///
/// In order: the active-space integrals, γ and Γ, the four Fock matrices,
/// the Fock's and the RDMs' scratch, H's store and its block of `k` columns
/// ([`hessian::Block`]), then H̃'s response for a batch of `k` columns
/// ([`Response::new`]) and the block solve's ([`BlockSpans::new`]), both
/// strings, the two sigmas' tables (H₀'s and the response's H′) and the
/// active-space call's scratch; pinned, the strings' staging, the
/// half-transform's slab, the energy's two sums, h_eff's and (tu|vw)'s host
/// ends, the sigma's staging and H's host (its diagonal at its head), then
/// theirs; at a state average's root, [`SaSpans`] past them, and with
/// dynamic weights the Woodbury step's ([`WoodburySpans`]) and the mix's
/// ([`MixSpans`]).
pub struct CpTenants {
    /// Every device tenant, past what the caller's layout held.
    pub device: Layout,
    /// Every pinned tenant, past what the caller's layout held.
    pub pinned: Layout,
    h_eff: Span<f64>,
    eri: Span<f64>,
    ppaa: Span<f64>,
    papa: Span<f64>,
    gamma: Span<f64>,
    gamma2: Span<f64>,
    matrices: [Span<f64>; 4],
    fock: Span<f64>,
    rdm: Span<f64>,
    store: Span<f64>,
    /// H's block of `k` columns ([`hessian::Block`]): one J/K call a
    /// block of a product of H̃.
    hessian: hessian::Block,
    strings: StringSpans,
    sigmas: (SigmaSpans, SigmaSpans),
    active_space: ActiveSpaceScratch<Span<f64>>,
    h_slab: Span<f64>,
    h_energy: Span<f64>,
    h_h_eff: Span<f64>,
    h_eri: Span<f64>,
    h_sigma: Span<f64>,
    h_hessian: Span<f64>,
    response: Response,
    block: BlockSpans,
    /// A state average's root's own; none for one root.
    root: Option<SaSpans>,
    /// The Woodbury step's, with dynamic weights; none at fixed.
    dynamic: Option<WoodburySpans>,
    /// The mix's, with dynamic weights; none at fixed.
    mix: Option<MixSpans>,
}

impl CpTenants {
    /// With dynamic weights the mix laid again past every tenant of
    /// [`Self::pinned`] for [`cp_pair_columns`]' `pairs` further
    /// multipliers and the state's z past them; at fixed weights or no
    /// pairs `self` unchanged.
    #[must_use]
    pub fn with_pair_columns(mut self, pairs: usize) -> Self {
        if pairs > 0 {
            self.mix = (self.mix.as_ref()).map(|mix| mix.wider(&mut self.pinned, pairs + 1));
        }
        self
    }
}

/// Lays out [`CpTenants`] in `layouts` on gpu0.
///
/// The layout is over `n_ao = n` orbitals of which `n_core` core and `n_act`
/// active, `dims`' fit and the strings `sets`, at the average's `weights`
/// (one root's `[1.0]`), for batches of `k` CP columns; past one root
/// [`SaSpans`], its walk in runs of at most `most` atoms of `n_atom` and
/// L_xλ in runs of `own` (at most `most`), and with `dynamic` weights
/// [`WoodburySpans`] and [`MixSpans`]. They are the next tenants of `device`
/// and `pinned` on gpu0, which then hold the tenants' [`CpTenants::device`]
/// and [`CpTenants::pinned`].
///
/// # Errors
/// [`Pairs::new`]'s, for a space that does not fit the orbitals, and
/// [`SigmaSpans::new`]'s.
pub fn cp_layout(
    layouts: (&mut Layout, &mut Layout),
    dims: &EriDims,
    (n, nc, a): (usize, usize, usize),
    sets: &(StringSet, StringSet),
    (weights, dynamic): (&[f64], bool),
    (k, (most, own), n_atom): (usize, (usize, usize), usize),
) -> Result<CpTenants> {
    let q = dims.n_aux;
    let m = n;
    let roots = weights.len();
    let dim = sets.0.count() * sets.1.count();
    let count = Pairs::new(m, nc, a)?.count();
    let (mut device, mut pinned) = (std::mem::take(layouts.0), std::mem::take(layouts.1));
    let (m2a2, a4) = (m * m * a * a, a.pow(4));
    let h_eff = device.span(a * a);
    let eri = device.span(a4);
    let ppaa = device.span(m2a2);
    let papa = device.span(m2a2);
    let gamma = device.span(a * a);
    let gamma2 = device.span(a4);
    let matrices = [m * m, m * m, m * m, count].map(|len| device.span(len));
    let fock = device.span(fock::scratch_len(n, m, a));
    let rdm = device.span(rdm::scratch_len(a, dim));
    let store = device.span(hessian::store_len(n, m, nc, a));
    let blocked = hessian::Block::new(&mut device, (n, m, nc, a), k);
    let strings = StringSpans::new(&mut device, &mut pinned, sets, true);
    let sigma = |device: &mut Layout| SigmaSpans::new(device, &sets.0, &sets.1);
    let sigmas = (sigma(&mut device)?, sigma(&mut device)?);
    let active_space = EriManager::active_space_scratch(&mut device, dims, (m, a));
    let response = Response::new(
        &mut device,
        &mut pinned,
        &sigmas.0,
        (&sets.0, &sets.1),
        (m, nc, a),
        (roots, k),
    )
    .deflating(&mut device, &mut pinned);
    let block = BlockSpans::new(&mut device, &mut pinned, (count, roots, dim), k);
    let mix = dynamic.then(|| {
        let pairs = rotating_pairs(weights).filter(|&p| p).count();
        MixSpans::new(
            &mut pinned,
            (count, roots * dim, pairs),
            (stack_columns(n_atom), roots),
        )
    });
    let dynamic =
        dynamic.then(|| WoodburySpans::new(&mut device, &mut pinned, (count, roots, roots * dim)));
    let root = if roots > 1 {
        Some(SaSpans::new(
            (&mut device, &mut pinned),
            dims,
            (n, (m, nc, a)),
            (sets, &sigmas.0),
            (dim, weights),
            (k, (most, own), n_atom),
            count,
        )?)
    } else {
        None
    };
    let t = CpTenants {
        h_slab: pinned.span(q * a * m),
        h_energy: pinned.span(2),
        h_h_eff: pinned.span(a * a),
        h_eri: pinned.span(a4),
        h_sigma: pinned.span(sigmas.0.staging_len()),
        h_hessian: pinned.span(hessian::host_len(m, nc, a)),
        device,
        pinned,
        h_eff,
        eri,
        ppaa,
        papa,
        gamma,
        gamma2,
        matrices,
        fock,
        rdm,
        store,
        hessian: blocked,
        strings,
        sigmas,
        active_space,
        response,
        block,
        root,
        dynamic,
        mix,
    };
    let _: Span<u8> = layouts.0.span(t.device.bytes());
    let _: Span<u8> = layouts.1.span(t.pinned.bytes());
    Ok(t)
}

/// Runs the step's `compute` (the module doc), from the layout `t` carved
/// from `scratch`, every GPU under `held`, into `out`.
///
/// `t` is [`cp_layout`] at `x`'s orbitals, strings, weights and
/// `out.columns`; `first` fills a state average's M¹, S^x, h^x and V^x host
/// ends ([`Sa::first_derivatives`]) before its operator's terms.
///
/// # Errors
/// The manager's, a phase's, a copy's or the solve's failures;
/// `InvalidConfig` at a state average with no z.
pub fn cp_response(
    x: CpInputs<'_>,
    held: &mut Held<'_>,
    t: (CpTenants, &Lease<'_>),
    first: impl FnOnce((&mut [f64], &mut [f64], &mut [f64], &mut [f64])),
    out: &mut CpOutput<'_>,
) -> Status {
    cp_response_with(x, held, t, first, out, None)
}

/// Solves the CP columns alone (`docs/nevpt2_hessian.md`, "Steps": beside
/// `[nevpt2]` `casscf_hessian_response` solves them and stops).
///
/// They are λ^x, Θ's among them, each column's products and residual and the
/// block solve's ρ, from [`cp_response`]'s solve over the same layout `t`,
/// the eliminated pairs' mixing refusal ([`root_rotation::mixing`]) after
/// it; then no root's terms and no response, so `out`'s `response`, `field`,
/// `terms` and `field_terms` are left as they came and `x.one_hot` is not
/// read. With dynamic weights z is read by Woodbury's term, g_s·λ^x, and
/// each root's one-hot product over Λ and z (`docs/nevpt2_hessian.md`,
/// "Dynamic weights": z NEVPT2's), whose z·H_r·λ^x with the CASSCF's
/// `df_hessian`'s z·g_r^(x) gives each root's D_x a_r into `out.d_a`. Its
/// columns are [`cp_response`]'s, the same calls in the same order.
///
/// # Errors
/// [`cp_response`]'s through the solve.
pub fn cp_columns(
    x: CpInputs<'_>,
    held: &mut Held<'_>,
    t: (CpTenants, &Lease<'_>),
    out: &mut CpOutput<'_>,
) -> Status {
    cp_pass(
        x,
        held,
        t,
        |_| {},
        out,
        Mode::Hessian(None, Some((&[], &mut []))),
    )
}

/// Runs [`cp_columns`] with dynamic weights at further multipliers (Z, z, Θ)
/// `pairs`, each one's parts on the host in z's layouts.
///
/// They go past z in each root's one-hot product, over the layout `t` laid
/// [`CpTenants::with_pair_columns`] at their count: each's z·H_r·λ^x into
/// `into`, `nroots × n_x` a multiplier at `r + nroots x` (as `out.d_a`'s),
/// and after them z's again through the same columns. λ^x and `out.d_a` are
/// [`cp_columns`]'.
///
/// # Errors
/// [`cp_columns`]'; `InvalidConfig` for a layout not laid at `pairs`
/// or an `into` of another length.
pub fn cp_pair_columns(
    x: CpInputs<'_>,
    held: &mut Held<'_>,
    t: (CpTenants, &Lease<'_>),
    (pairs, into): (&[[&[f64]; 3]], &mut [f64]),
    out: &mut CpOutput<'_>,
) -> Status {
    cp_pass(
        x,
        held,
        t,
        |_| {},
        out,
        Mode::Hessian(None, Some((pairs, into))),
    )
}

/// Runs [`cp_response`] with `share` called at a state average's root once
/// its parameter Hessian over Λ is taken.
///
/// `share` is called with the GPUs, the operator at the root's RDMs and Fock
/// moved to its weights (H at E_I's Fock, H̃ at the one-hot or mixture
/// weights `x.one_hot`), and Λ's orbital, CI and Θ parts as [`CpOutput`]
/// lays them out: a caller's further product over the same operator, as the
/// QD-NEVPT2 Hessian's E_ρ share takes it (`docs/nevpt2_hessian.md`, "The QD
/// Hessian"; `fb_mrpt::nevpt2::hessian_share`). Not called with dynamic
/// weights.
///
/// # Errors
/// [`cp_response`]'s, and `share`'s.
pub fn cp_response_with(
    x: CpInputs<'_>,
    held: &mut Held<'_>,
    t: (CpTenants, &Lease<'_>),
    first: impl FnOnce((&mut [f64], &mut [f64], &mut [f64], &mut [f64])),
    out: &mut CpOutput<'_>,
    share: Option<&mut Share<'_>>,
) -> Status {
    cp_pass(x, held, t, first, out, Mode::Hessian(share, None))
}

/// A caller's product over a state average's root's operator
/// ([`cp_response_with`]'s `share`).
type Share<'s> =
    dyn FnMut(&mut Held<'_>, &mut RelaxedHessian<'_, '_>, (&[f64], &[f64], &[f64])) -> Status + 's;

/// What [`cp_pass`] is asked for: the Hessian's, with a caller's `share`
/// or the CP columns alone; or the cubic's z^x
/// (`crate::cubic::response::solve`); or one root's terms along given
/// columns (`super::root_path`).
/// [`cp_pair_columns`]' further multipliers' parts and their slab.
pub(crate) type Further<'m, 's> = (&'m [[&'s [f64]; 3]], &'m mut [f64]);

pub(crate) enum Mode<'m, 's> {
    /// The CP columns, then with no further multipliers a root's terms;
    /// with them (any number, none among them) the columns alone and each
    /// further multiplier's z·H_r·λ^x into the slab ([`cp_pair_columns`]).
    Hessian(Option<&'m mut Share<'s>>, Option<Further<'m, 's>>),
    /// At fixed λ^x, b^x into its stacks, then z^x by the block solve
    /// into `out`'s λ slabs.
    Cubic(&'m mut Cubic<'s>),
    /// No solve: at the one-hot weights, Θ over every pair (the
    /// average's at dynamic weights), the root's terms along given
    /// columns.
    Path(&'m mut Path<'s>),
}

/// The given columns Y, the first `3 n_atom` the path's Λ, and the root's
/// terms along them: L_xλ Λ and λ^x · T(·, λ^y, z) (`3 n_atom` squared,
/// `(x, y)` at `x 3 n_atom + y`, x a coordinate), and Yᵀ ∇²E Y (`(i, j)` at
/// `i n_y + j`), every root-weighted piece at the one-hot weights.
pub(crate) struct Path<'s> {
    /// Y's orbital, CI and Θ parts, a column each.
    pub columns: [&'s [f64]; 3],
    /// L_xλ Λ, λ^x · T(·, λ^y, z) and Yᵀ ∇²E Y.
    pub into: [&'s mut [f64]; 3],
}

/// The cubic's λ^x in (λ_o, λ_c, Θ) and b^x's three stacks, the energy's
/// rows, every coordinate's column, the equal-weight block's ℍ^x and
/// φ^x ([`root_rotation::Block`]), and with dynamic weights each root's
/// g_s·λ^x and D_x a_s, `s + R x`.
pub(crate) struct Cubic<'s> {
    /// λ^x's parts, a coordinate a column.
    pub lambda: [&'s [f64]; 3],
    /// b^x over the pairs, the CI rows and the rotating pairs.
    pub b: [&'s mut [f64]; 3],
    /// ℍ^x and φ^x, `R²` a coordinate each.
    pub block: [&'s mut [f64]; 2],
    /// g_s·λ^x and D_x a_s.
    pub scalars: [&'s mut [f64]; 2],
}

/// [`cp_response_with`]'s body, or with `columns_only` [`cp_columns`]' or [`cp_pair_columns`]':
/// the solve's pass, then of a state average its root's pass and terms
/// unless the columns alone are asked for. In [`Mode::Cubic`], a state
/// average's root at fixed weights: its pass first, b^x's covectors
/// there with an equal pair's eq. bphi source and block
/// ([`root_rotation::Tenants::block`]), then the average's pass and z^x's
/// solve on b^x. With dynamic weights (eq. bdw) one pass a root at its
/// one-hot weights, A_s over Λ and z (z·H_s·λ^x kept) and then over
/// v_s λ^x + w_s^x z, which sums the mix's A_v λ^x and Σ_s w_s^x h_s;
/// the operator's terms at the mix's right-hand sides on the first, and
/// u_s^x g_s on the host after the last ([`moved_weights`]); then the
/// average's pass and z^x by the gradient's Woodbury step on Jᵀ
/// ([`BlockTenants::solve_transposed`]), or with the corrections off
/// (the control, W′ = W″ = 0) by the fixed-weight solve.
///
/// [`BlockTenants::solve_transposed`]: crate::zvector::BlockTenants::solve_transposed
#[expect(
    clippy::too_many_lines,
    reason = "the point's pieces, the solve, then a state average's root's terms"
)]
#[expect(clippy::float_cmp, reason = "a one-hot weight is the literal 1.0")]
pub(crate) fn cp_pass(
    x: CpInputs<'_>,
    held: &mut Held<'_>,
    (mut t, scratch): (CpTenants, &Lease<'_>),
    first: impl FnOnce((&mut [f64], &mut [f64], &mut [f64], &mut [f64])),
    out: &mut CpOutput<'_>,
    mode: Mode<'_, '_>,
) -> Status {
    let (mut share, mut columns_only, mut cubic, mut path) = match mode {
        Mode::Hessian(share, columns_only) => (share, columns_only, None, None),
        Mode::Cubic(cubic) => (None, None, Some(cubic), None),
        Mode::Path(path) => (None, None, None, Some(path)),
    };
    let further = columns_only.as_ref().map_or(&[][..], |(pairs, _)| *pairs);
    let mut first = Some(first);
    let CpInputs {
        basis,
        aux,
        dims,
        manager,
        e_nuc,
        pool,
        origin,
        n_atom,
        orbitals: (n, nc, a),
        sets,
        h,
        c,
        vectors,
        energies,
        weights,
        one_hot,
        tolerance,
        dynamic,
        corrections,
        stacks,
        z,
    } = x;
    let r = one_hot.len();
    let averaged = r > 1;
    let dynamic = dynamic.filter(|_| averaged);
    let m = n;
    let dim = sets.0.count() * sets.1.count();
    let count = Pairs::new(m, nc, a)?.count();
    let (h, c) = (part(&h, 0, n * n), part(&c, 0, n * m));
    let vectors = part(&vectors, 0, dim * r);
    // The stacks' columns, the field's three past the 3 n_atom.
    let (n3, nx) = (3 * n_atom, out.products.len());
    // The cubic at dynamic weights: a pass a root, then the solve.
    let swept = cubic.is_some() && dynamic.is_some();
    if swept && t.mix.is_none() {
        return Err(Error::config(
            "the casscf_cubic_response step: dynamic weights read the mix's \
             tenants, which its layout did not lay out",
        ));
    }
    let point = scope!(info, "hessian");
    let strings = (t.strings).carve(held.gpu(GPU0).stream(), sets, scratch)?;
    let strings = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
    let (mut sigma, mut response) = (
        t.sigmas.0.carve(scratch, GPU0),
        t.sigmas.1.carve(scratch, GPU0),
    );
    let (mut h_eff, mut eri_act) = (scratch.device(GPU0, t.h_eff), scratch.device(GPU0, t.eri));
    let (mut ppaa, mut papa) = (scratch.device(GPU0, t.ppaa), scratch.device(GPU0, t.papa));
    let mut into = ActiveSpaceInto {
        h_eff: part_mut(&mut h_eff, 0, a * a),
        eri: part_mut(&mut eri_act, 0, a.pow(4)),
        ppaa: part_mut(&mut ppaa, 0, m * m * a * a),
        papa: part_mut(&mut papa, 0, m * m * a * a),
    };
    let mut slab = scratch.pinned(GPU0, t.h_slab);
    let e_core = manager.active_space(
        dims,
        basis,
        held,
        (h, c, m),
        (nc, a),
        e_nuc,
        (&mut t.active_space.carve(scratch), &mut slab),
        &mut into,
    )?;
    // H₀ into the sigma: (tu|vw) column-major is its row-major order,
    // by its 8-fold symmetry, and h_eff is symmetric.
    let on = held.gpu(GPU0).stream();
    let reads = on
        .download(scratch.pinned(GPU0, t.h_h_eff), &into.h_eff)?
        .join(on.download(scratch.pinned(GPU0, t.h_eri), &into.eri)?)?;
    let (h_h_eff, h_eri) = turn_read!(reads)?;
    let staging = scratch.pinned(GPU0, t.h_sigma);
    drop(sigma.set_integrals(on, e_core, &h_h_eff[..a * a], &h_eri[..a.pow(4)], staging)?);

    let (mut gamma, mut gamma2) = (
        scratch.device(GPU0, t.gamma),
        scratch.device(GPU0, t.gamma2),
    );
    let [inactive, active, generalized, g_packed] =
        t.matrices.map(|span| scratch.device(GPU0, span));
    let (mut inactive, mut active, mut generalized, mut g_packed) =
        (inactive, active, generalized, g_packed);
    let mut rdm_scratch = scratch.device(GPU0, t.rdm);
    let mut fock_scratch = scratch.device(GPU0, t.fock);
    let mut h_energy = scratch.pinned(GPU0, t.h_energy);
    let mut h_hessian = scratch.pinned(GPU0, t.h_hessian);
    let (mut store, mut blocking) = (scratch.device(GPU0, t.store), t.hessian.carve(scratch));
    let mut responding = t.response.carve(scratch);
    let mut sa = t.root.take().map(|spans| spans.carve(scratch));
    // The terms over every column of Λ, the field's last (`sa_field`).
    let mut squares = sa.as_mut().and_then(|sa| sa.h_squares.take());
    let mut block = t.block.carve(scratch);
    // With dynamic weights the roots' g_r and z_r up for Woodbury's term.
    let woodbury = match (t.dynamic.take(), dynamic, &z) {
        (Some(spans), Some(weights), Some(z)) => {
            Some(spans.carve(scratch, held, z.roots, weights)?)
        }
        _ => None,
    };
    let woodbury = woodbury
        .as_ref()
        .zip(z.as_ref())
        .map(|(tenants, z)| tenants.dynamic(energies, z.roots[2]));
    let [rhs_orbital, rhs_ci, rhs_theta] = stacks.rhs;
    drop(point);

    // The average's point and the solve; at a state average's root then
    // root I's RDMs and Fock, and its own parameter Hessian over Λ; with
    // dynamic weights each root's in turn, over Λ and z, at the mix.
    let x2 = out.response.len();
    let (mut mix, hots) = t.mix.take().map(|spans| spans.carve(scratch)).unzip();
    let passes = match (&mix, averaged) {
        _ if path.is_some() => 1,
        (None, _) if columns_only.is_some() => 1,
        _ if swept => 1 + r,
        _ if cubic.is_some() => 2,
        (Some(_), _) => 1 + r,
        (None, true) => 2,
        (None, false) => 1,
    };
    // With dynamic weights the cubic's dE_s/dx and w^x, once.
    let mut along: Option<(Vec<f64>, Vec<f64>)> = None;
    for pass in 0..passes {
        // The cubic's root passes are first, its solve last.
        let solving = match (&cubic, &path) {
            (Some(_), _) => pass + 1 == passes,
            (None, Some(_)) => false,
            (None, None) => pass == 0,
        };
        let at: &[f64] = match (&hots, pass) {
            _ if solving => weights,
            (Some(hots), s) if swept => &hots[s * r..(s + 1) * r],
            (Some(hots), s) => &hots[(s - 1) * r..s * r],
            (None, _) => one_hot,
        };
        let pass_scope = if solving {
            scope!(info, "solve")
        } else {
            scope!(info, "root_hessian")
        };
        rdm::rdm12(
            held.gpu(GPU0),
            strings,
            CiLayout::Full,
            at,
            &vectors,
            &mut gamma,
            &mut gamma2,
            &mut rdm_scratch,
        )?;
        let mut matrices = Matrices {
            inactive: part_mut(&mut inactive, 0, m * m),
            active: part_mut(&mut active, 0, m * m),
            generalized: part_mut(&mut generalized, 0, m * m),
            gradient: part_mut(&mut g_packed, 0, count),
        };
        (_, h_energy) = fock::build(
            manager,
            (dims, basis),
            held,
            (h, c, m),
            (nc, a),
            (e_core, &into),
            (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
            (&mut fock_scratch, h_energy),
            &mut matrices,
        )?;
        let (hessian, host) = Hessian::new(
            manager,
            (dims, basis),
            held,
            (h, c, m),
            (nc, a),
            &into,
            (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
            &matrices,
            (&mut store, h_hessian),
        )?;
        let mut relaxed = RelaxedHessian::new(
            hessian.block(&mut blocking),
            held,
            (&sigma, &mut response),
            strings,
            (energies, weights, part(&vectors, 0, dim * r)),
            (
                part(&matrices.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(response_tolerance_for(tolerance));
        if let Some(path) = path.as_mut() {
            let (Some(sa), Some(z)) = (sa.as_mut(), z.as_ref()) else {
                return Err(Error::config(
                    "a root's path terms are a state average's, at casscf_response's z",
                ));
            };
            // Yᵀ ∇²E Y at the one-hot weights, H at its RDMs and Fock.
            let [y_o, y_c, y_t] = path.columns;
            let n_y = y_o.len() / count;
            let every = Columns::new((y_o, y_c, y_t), (count, dim * r), n_y);
            let [lxl, third, square] = &mut path.into;
            let mut relaxed = relaxed.at_weights(one_hot);
            let named = (weights, one_hot);
            sa.root_hessian(
                held,
                &mut relaxed,
                (&every, out.columns),
                named,
                square,
                None,
            )?;
            drop(relaxed);
            // L_xλ Λ and Λᵀ T(·, Λ, z), the operator at the one-hot weights.
            let pairs = y_t.len() / n_y;
            let lambda = (&y_o[..n3 * count], &y_c[..n3 * dim * r], &y_t[..n3 * pairs]);
            let lambda = Columns::new(lambda, (count, dim * r), n3);
            // Root s's stacks at e_s over the average's pairs, every pair
            // (`root_path`'s), and the operator at e_s with Θ at every pair.
            let [orbital, ci, theta] = stacks.root_rhs;
            let rhs = Rhs {
                orbital: &orbital[..n3 * count],
                ci: &ci[..n3 * dim * r],
                theta: &theta[..n3 * pairs],
                weights,
            };
            if let Some(first) = first.take() {
                first(sa.first_derivatives());
            }
            sa.operator_terms(
                manager,
                (dims, (basis, aux)),
                (pool, origin, n_atom),
                held,
                (&z.z_o, &z.z_c, z.theta),
                (
                    c,
                    h,
                    strings,
                    part(&vectors, 0, dim * r),
                    (one_hot, Rotations::Every),
                ),
                (&lambda, out.columns),
                &rhs,
                (lxl, third, &mut []),
                None,
            )?;
        } else if let (Some(cubic), Some(sa), false) = (cubic.as_mut(), sa.as_mut(), solving) {
            // b^x = (G_I^x + I^x z) + (∇²E_I λ^x + T(z, λ^x, ·)), as covectors.
            let [l_o, l_c, l_t] = cubic.lambda;
            let lambda = Columns::new((l_o, l_c, l_t), (count, dim * r), nx);
            let z = z.as_ref().ok_or_else(|| {
                Error::config(
                    "the casscf_cubic_response step: a state average's root reads \
                     casscf_response's z, which the plan does not hold",
                )
            })?;
            if pass == 0 {
                cubic.b.iter_mut().for_each(|stack| stack.fill(0.0));
            }
            let mut relaxed = relaxed.at_weights(at);
            match (&mut mix, dynamic) {
                (Some(mix), Some(beta)) if swept => {
                    let [g_x, moved] = &mut cubic.scalars;
                    let g = z.roots[3];
                    if pass == 0 {
                        // dE_s/dx = E_s^(x) + V_nn^x + g_s·λ^x, and w^x.
                        mix.fill(held, &lambda, ((&z.z_o, &z.z_c), z.theta), &[])?;
                        g_lambda(g, l_o, count, g_x);
                        let total: Vec<f64> = (g_x.iter())
                            .zip(stacks.energy_x)
                            .map(|(l, e)| l + e)
                            .collect();
                        // R × 3 n_atom each, as the Hessian's corrections hold theirs.
                        let mut w_x = right_hand_side(beta, &energies[..r], &total);
                        if !corrections {
                            w_x.fill(0.0);
                        }
                        along = Some((total, w_x));
                    }
                    let (total, w_x) = along.as_ref().expect("the first pass's");
                    let s = pass;
                    // A_s over Λ and z: z·H_s·λ^x, the row of z, into D_x a_s.
                    let (both, product) = mix.split();
                    sa.root_hessian(
                        held,
                        &mut relaxed,
                        (&both, out.columns),
                        (weights, at),
                        product,
                        None,
                    )?;
                    for x in 0..nx {
                        moved[s + r * x] = stacks.z_g_x[s + r * x] + product[nx * (nx + 1) + x];
                    }
                    // v_s λ^x + w_s^x z in z^x's slabs, which the solve writes last.
                    let v_s = if corrections { z.mix[s] } else { one_hot[s] };
                    let parts = [
                        (&mut *out.lambda_orbital, l_o, both.orbital, count),
                        (&mut *out.lambda_ci, l_c, both.ci, dim * r),
                        (&mut *out.lambda_theta, l_t, both.theta, both.pairs),
                    ];
                    for (to, from, with, len) in parts {
                        let z_part = &with[nx * len..(nx + 1) * len];
                        for x in 0..nx {
                            let w = w_x[s + r * x];
                            for (i, e) in to[x * len..(x + 1) * len].iter_mut().enumerate() {
                                *e = v_s * from[x * len + i] + w * z_part[i];
                            }
                        }
                    }
                    let y = Columns::new(
                        (&*out.lambda_orbital, &*out.lambda_ci, &*out.lambda_theta),
                        (count, dim * r),
                        nx,
                    );
                    sa.root_hessian(
                        held,
                        &mut relaxed,
                        (&y, out.columns),
                        (weights, at),
                        &mut [],
                        Some(&mut cubic.b),
                    )?;
                    if s + 1 == r && corrections {
                        // u_s^x g_s over the pairs, a_r = z·g_r.
                        let (both, _) = mix.split();
                        let z_o = &both.orbital[nx * count..(nx + 1) * count];
                        let dot = |a: &[f64], b: &[f64]| -> f64 {
                            a.iter().zip(b).map(|(u, v)| u * v).sum::<f64>()
                        };
                        let a_r: Vec<f64> =
                            (0..r).map(|t| dot(z_o, &g[t * count..][..count])).collect();
                        let u_x = moved_weights(beta, &energies[..r], (total, &a_r, moved)).u_x;
                        for x in 0..nx {
                            let column = &mut cubic.b[0][x * count..(x + 1) * count];
                            for t in 0..r {
                                let u = u_x[t + r * x];
                                let g_t = &g[t * count..][..count];
                                for (e, v) in column.iter_mut().zip(g_t) {
                                    *e += u * v;
                                }
                            }
                        }
                    }
                }
                _ => sa.root_hessian(
                    held,
                    &mut relaxed,
                    (&lambda, out.columns),
                    (weights, at),
                    &mut [],
                    Some(&mut cubic.b),
                )?,
            }
            drop(relaxed);
            // The operator's terms once, on the first pass.
            if pass == 0 {
                let [orbital, ci, theta] = stacks.root_rhs;
                // Root I's own stacks, its Θ over the one-hot's rotating pairs;
                // with dynamic weights the mix v's over every pair.
                let named = if swept { weights } else { one_hot };
                let rhs = Rhs {
                    orbital: &orbital[..n3 * count],
                    ci: &ci[..n3 * dim * r],
                    theta: &theta[..n3 * rotating_pairs(named).filter(|&p| p).count()],
                    weights: named,
                };
                if let Some(first) = first.take() {
                    first(sa.first_derivatives());
                }
                sa.operator_terms(
                    manager,
                    (dims, (basis, aux)),
                    (pool, origin, n_atom),
                    held,
                    (&z.z_o, &z.z_c, z.theta),
                    (
                        c,
                        h,
                        strings,
                        part(&vectors, 0, dim * r),
                        (weights, Rotations::Unequal),
                    ),
                    (&lambda, out.columns),
                    &rhs,
                    (&mut [], &mut [], &mut []),
                    Some(&mut cubic.b),
                )?;
            }
            // Eq. bphi at an equal pair holding root I, from F^I, ppaa, papa
            // and the roots at the average's weights, which name the pairs.
            let point = Point {
                c,
                h,
                fock: &matrices,
                integrals: (
                    part(&into.ppaa, 0, m * m * a * a),
                    part(&into.papa, 0, m * m * a * a),
                ),
                rdms: (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
                roots: part(&vectors, 0, dim * r),
                weights,
            };
            let root = one_hot.iter().position(|w| *w == 1.0).unwrap_or(0);
            let [coupling, phi] = &mut cubic.block;
            // No pair is eliminated at dynamic weights.
            if !swept {
                sa.rotation.block(
                    held,
                    strings,
                    &point,
                    (&energies[..r], root),
                    (&stacks.hamiltonian[..n3 * r * r], l_o),
                    &mut root_rotation::Block {
                        coupling,
                        phi,
                        source: &mut cubic.b[0][..],
                    },
                )?;
            }
        } else if let (Some(cubic), true) = (cubic.as_ref(), solving) {
            let [orbital, ci, theta] = &cubic.b;
            let rhs = (&orbital[..], &ci[..], &theta[..]);
            let mut into = Lambda {
                orbital: out.lambda_orbital,
                ci: out.lambda_ci,
                theta: out.lambda_theta,
                products: out.products,
                residuals: out.residuals,
            };
            // Jᵀ z^x = −b^x, by Woodbury on z^x_0 = −A⁻¹ b^x.
            *out.rho = match woodbury.as_ref().filter(|_| swept && corrections) {
                Some(d) => block.solve_transposed(
                    held,
                    &mut relaxed,
                    rhs,
                    &host[..count],
                    tolerance,
                    d,
                    None,
                    &mut into,
                )?,
                None => block.solve(
                    held,
                    &mut relaxed,
                    rhs,
                    &host[..count],
                    tolerance,
                    None,
                    None,
                    &mut into,
                )?,
            };
        } else if solving {
            *out.rho = block.solve(
                held,
                &mut relaxed,
                (rhs_orbital, rhs_ci, rhs_theta),
                &host[..count],
                tolerance,
                woodbury.as_ref().filter(|_| corrections),
                None,
                &mut Lambda {
                    orbital: out.lambda_orbital,
                    ci: out.lambda_ci,
                    theta: out.lambda_theta,
                    products: out.products,
                    residuals: out.residuals,
                },
            )?;
            // The coordinates' Θ; the field's mix by the field, not by a bohr.
            let pairs = out.lambda_theta.len() / nx;
            root_rotation::mixing(weights, &out.lambda_theta[..n3 * pairs])?;
            if let Some(z) = &z {
                let g = z.roots[3];
                g_lambda(g, out.lambda_orbital, count, out.g_lambda);
            }
        } else if let Some(sa) = &mut sa {
            let mut relaxed = relaxed.at_weights(at);
            let lambda = (
                &out.lambda_orbital[..],
                &out.lambda_ci[..],
                &out.lambda_theta[..],
            );
            let columns = Columns::new(lambda, (count, dim * r), nx);
            let into = match &mut squares {
                Some(squares) => &mut squares[..nx * nx],
                None => &mut out.terms[x2..2 * x2],
            };
            if let (Some(mix), Some(z)) = (&mut mix, &z) {
                // Root s's ∇²E_s over Λ and z, weighted into the mix's.
                if pass == 1 {
                    into.fill(0.0);
                    mix.fill(held, &columns, ((&z.z_o, &z.z_c), z.theta), further)?;
                }
                let (both, product) = mix.split();
                sa.root_hessian(
                    held,
                    &mut relaxed,
                    (&both, out.columns),
                    (weights, at),
                    product,
                    None,
                )?;
                mix.add(pass - 1, z.mix[pass - 1], into);
            } else {
                sa.root_hessian(
                    held,
                    &mut relaxed,
                    (&columns, out.columns),
                    (weights, at),
                    into,
                    None,
                )?;
                if let Some(share) = share.as_mut() {
                    share(held, &mut relaxed, lambda)?;
                }
            }
        }
        h_hessian = host;
        drop(pass_scope);
    }
    if cubic.is_some() || path.is_some() {
        return Ok(());
    }
    if let Some((_, into)) = &mut columns_only {
        match &mix {
            Some(mix) => {
                mix.moved(stacks.z_g_x, out.d_a);
                if !into.is_empty() {
                    mix.extra_moved(into)?;
                }
            }
            None if !into.is_empty() => {
                return Err(Error::config(
                    "the casscf_hessian_response step: further multipliers' z·H_r·λ^x \
                     are a dynamic weights' mix's, and the weights are fixed",
                ));
            }
            None => {}
        }
        return Ok(());
    }

    let Some(sa) = &mut sa else {
        let _response = scope!("response");
        one_root(out, (rhs_orbital, rhs_ci), (count, dim, n3));
        return Ok(());
    };

    // A state average's root: L_xλ Λ and Λᵀ T(·, Λ, z) over the operator
    // at casscf_response's z.
    let z = z.ok_or_else(|| {
        Error::config(
            "the casscf_hessian_response step: a state average's root reads \
             casscf_response's z, which the plan does not hold",
        )
    })?;
    // The root's own right-hand sides, with dynamic weights the mix v's
    // over every pair, which the converged weights name as they do Λ's.
    let [orbital, ci, theta] = stacks.root_rhs;
    let rhs = Rhs {
        orbital,
        ci,
        theta,
        weights: if mix.is_some() { weights } else { one_hot },
    };
    let lambda = (
        &out.lambda_orbital[..],
        &out.lambda_ci[..],
        &out.lambda_theta[..],
    );
    let columns = Columns::new(lambda, (count, dim * r), nx);
    let (lxl, rest) = out.terms.split_at_mut(x2);
    let (rest, rotation) = rest.split_at_mut(2 * x2);
    let rotation = &mut rotation[..x2];
    let (f2, xn) = (n3 * DIPOLE, n3 * nx);
    let (lxl, third, lxf): (&mut [f64], &mut [f64], &mut [f64]) = match &mut squares {
        Some(squares) => {
            let (lxl, third) = squares[nx * nx..].split_at_mut(xn);
            (lxl, &mut third[..xn], &mut out.field_terms[f2..2 * f2])
        }
        None => (lxl, &mut rest[x2..], &mut []),
    };
    if let Some(first) = first.take() {
        first(sa.first_derivatives());
    }
    sa.operator_terms(
        manager,
        (dims, (basis, aux)),
        (pool, origin, n_atom),
        held,
        (&z.z_o, &z.z_c, z.theta),
        (
            c,
            h,
            strings,
            part(&vectors, 0, dim * r),
            (weights, Rotations::Unequal),
        ),
        (&columns, out.columns),
        &rhs,
        (lxl, third, lxf),
        None,
    )?;
    // The eliminated pairs' term ("Root rotations"), root I's read out,
    // from F^I, ppaa, papa and the roots at the average's weights, which
    // name the pairs; zero when none holding I is equal; the field's too.
    let _rotation = scope!(info, "rotation");
    let matrices = Matrices {
        inactive: part_mut(&mut inactive, 0, m * m),
        active: part_mut(&mut active, 0, m * m),
        generalized: part_mut(&mut generalized, 0, m * m),
        gradient: part_mut(&mut g_packed, 0, count),
    };
    let point = Point {
        c,
        h,
        fock: &matrices,
        integrals: (
            part(&into.ppaa, 0, m * m * a * a),
            part(&into.papa, 0, m * m * a * a),
        ),
        rdms: (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
        roots: part(&vectors, 0, dim * r),
        weights,
    };
    let root = one_hot.iter().position(|w| *w == 1.0).unwrap_or(0);
    let at = (energies, root, n3);
    let from = (stacks.hamiltonian, &out.lambda_orbital[..]);
    sa.rotation_term(held, (strings, &point), at, from, rotation)?;
    // With dynamic weights H′ and H″ (`mix`'s), the field's before its block
    // sums its terms; none in the control with the corrections off.
    if let (Some(mix), Some(beta)) = (&mut mix, dynamic) {
        let terms = &mut out.terms[RESPONSE_TERMS.len() * x2..];
        let fields = &mut out.field_terms[FIELD_TERMS.len() * f2..];
        let on = corrections.then_some(beta);
        let (energies, g) = ((on, energies), z.roots[3]);
        let stacks = (stacks.energy_x, stacks.z_g_x);
        mix.corrections(energies, g, stacks, out.g_lambda, (terms, fields));
    }
    if let Some(squares) = &squares {
        let into = (
            stacks.hamiltonian,
            &out.lambda_orbital[..],
            &mut out.field_terms[..],
        );
        sa.rotation_field(held, (strings, &point), (energies, root, n3), into)?;
        let into = (
            &mut out.terms[..],
            &mut out.field_terms[..],
            &mut out.field[..],
        );
        Sa::split(squares, (n3, nx), into);
    }
    // The response: L_xλ Λ, its transpose, and every other term.
    for (at, e) in out.response.iter_mut().enumerate() {
        let (x, y) = (at / n3, at % n3);
        *e = out.terms[y * n3 + x]
            + (out.terms.chunks_exact(x2))
                .map(|term| term[at])
                .sum::<f64>();
    }
    Ok(())
}

/// One root's response into `out` (`docs/casscf_hessian.md`, "The
/// state-specific Hessian", "The dipole derivative"): `E_xλ λ^y = G^x_o ·
/// λ^y_o + G^x_c · λ^y_c` of the right-hand sides `(G_o, G_c)`, `count`
/// and `dim` a column, over the `n3` coordinates, and the field's E_xλ
/// λ^F, the same at y = F_c, the stacks' last three columns.
fn one_root(
    out: &mut CpOutput<'_>,
    (rhs_orbital, rhs_ci): (&[f64], &[f64]),
    (count, dim, n3): (usize, usize, usize),
) {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(u, v)| u * v).sum::<f64>();
    let (lambda_o, lambda_c) = (&*out.lambda_orbital, &*out.lambda_ci);
    let product = |x: usize, y: usize| {
        dot(
            &rhs_orbital[x * count..][..count],
            &lambda_o[y * count..][..count],
        ) + dot(&rhs_ci[x * dim..][..dim], &lambda_c[y * dim..][..dim])
    };
    for (at, e) in out.response.iter_mut().enumerate() {
        *e = product(at / n3, at % n3);
    }
    for (at, e) in out.field.iter_mut().enumerate() {
        *e = product(at / DIPOLE, n3 + at % DIPOLE);
    }
}
