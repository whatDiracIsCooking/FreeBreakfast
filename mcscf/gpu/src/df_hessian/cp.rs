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
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{StringSet, StringSpans};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::Part;
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{ActiveSpaceScratch, EriDims, EriManager};
use fb_integrals_host::pool::HostPool;

#[cfg(doc)]
use super::sa::FIELD_TERMS;
use super::sa::SaShape;
use super::{ColumnBlockSpans, MixSpans, SaSpans, WoodburySpans, stack_columns};
#[cfg(doc)]
use super::{Sa, Woodbury};
use crate::dynamic_weights::DynamicWeights;
#[cfg(doc)]
use crate::hessian_response::RESPONSE_TERMS;
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::{RelaxedHessian, Response};
#[cfg(doc)]
use crate::root_rotation;
use crate::zvector::{BlockSpans, rotating_pairs};
use crate::{fock, hessian};

mod pass;

pub(crate) use pass::cp_pass;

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
/// theirs; past them what [`CpRun`] asks for at a state average, [`SaSpans`]
/// and the block of columns ([`ColumnBlockSpans`]), and with dynamic
/// weights the Woodbury step's ([`WoodburySpans`]) and the mix's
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
    /// What the passes past the solve run on.
    root: RootTenants<ColumnBlockSpans, SaSpans>,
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

/// Names what a layout is laid for ([`cp_layout`]): which entry points may
/// follow it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpRun {
    /// [`cp_columns`] and [`cp_pair_columns`]: the solve, and with dynamic
    /// weights each root's one-hot product over Λ and z.
    Columns,
    /// Every entry point: a state average's root's terms too, which
    /// [`cp_response`], the cubic's z^x and a root's path run.
    Terms,
}

/// What the passes past the solve run on, laid out (`B` a
/// [`ColumnBlockSpans`], `S` a [`SaSpans`]) or carved.
///
/// A pass takes its tenants by [`Self::block`] or [`Self::terms`], so one
/// whose layout left them out is refused, never skipped.
enum RootTenants<B, S> {
    /// One root, or the columns alone at fixed weights.
    None,
    /// The columns alone at dynamic weights.
    Block(B),
    /// A state average's root's terms.
    Terms(B, S),
}

impl<B, S> RootTenants<B, S> {
    /// The block a root's product goes through.
    ///
    /// # Errors
    /// `InvalidConfig` where the layout holds none.
    fn block(&mut self) -> Result<&mut B> {
        match self {
            Self::Block(block) | Self::Terms(block, _) => Ok(block),
            Self::None => Err(unlaid("a root's product over the columns")),
        }
    }

    /// The block and a root's terms' tenants.
    ///
    /// # Errors
    /// `InvalidConfig` where the layout holds no terms.
    fn terms(&mut self) -> Result<(&mut B, &mut S)> {
        match self {
            Self::Terms(block, sa) => Ok((block, sa)),
            Self::None | Self::Block(_) => Err(unlaid("a state average's root's terms")),
        }
    }
}

/// The refusal of `pass` over a layout without its tenants.
fn unlaid(pass: &str) -> Error {
    Error::config(format!(
        "the CP-CASSCF pass: {pass} without its tenants, which the layout's CpRun left out"
    ))
}

/// Lays out [`CpTenants`] in `layouts` on gpu0.
///
/// The layout is over `n_ao = n` orbitals of which `n_core` core and
/// `n_act` active, `dims`' fit and the strings `sets`, at the average's
/// `weights` (one root's `[1.0]`), for batches of `k` CP columns; past one
/// root what `run` takes: for [`CpRun::Terms`] [`ColumnBlockSpans`] and
/// [`SaSpans`], for [`CpRun::Columns`] with `dynamic` weights the block
/// alone and at fixed ones neither. [`SaSpans`]' walk is in runs of at most
/// `most` atoms of `n_atom` and L_xλ in runs of `own` (at most `most`),
/// which [`CpRun::Columns`] does not read; and with `dynamic` weights
/// [`WoodburySpans`] and [`MixSpans`]. They are the next tenants of
/// `device` and `pinned` on gpu0, which then hold the tenants'
/// [`CpTenants::device`] and [`CpTenants::pinned`].
///
/// # Errors
/// [`Pairs::new`]'s, for a space that does not fit the orbitals, and
/// [`SigmaSpans::new`]'s.
pub fn cp_layout(
    layouts: (&mut Layout, &mut Layout),
    dims: &EriDims,
    (n, nc, a): (usize, usize, usize),
    sets: &(StringSet, StringSet),
    (weights, dynamic, run): (&[f64], bool, CpRun),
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
    let pairs = rotating_pairs(weights).filter(|&p| p).count();
    let mix = dynamic.then(|| {
        MixSpans::new(
            &mut pinned,
            (count, roots * dim, pairs),
            (stack_columns(n_atom), roots),
        )
    });
    let dynamic =
        dynamic.then(|| WoodburySpans::new(&mut device, &mut pinned, (count, roots, roots * dim)));
    let sa = (roots > 1 && run == CpRun::Terms).then(|| {
        let shape = SaShape {
            n,
            orbitals: (m, nc, a),
            dim,
            weights,
            most,
            own,
            n_atom,
            count,
        };
        let layouts = (&mut device, &mut pinned);
        SaSpans::new(layouts.0, layouts.1, dims, sets, &sigmas.0, &shape)
    });
    let size = count + roots * dim + pairs;
    let mut columns = || ColumnBlockSpans::new(&mut device, &mut pinned, k, size);
    let root = match sa.transpose()? {
        Some(sa) => RootTenants::Terms(columns(), sa),
        None if roots > 1 && dynamic.is_some() => RootTenants::Block(columns()),
        None => RootTenants::None,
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
/// `t` is [`cp_layout`] for [`CpRun::Terms`] at `x`'s orbitals, strings,
/// weights and `out.columns`; `first` fills a state average's M¹, S^x, h^x
/// and V^x host ends ([`Sa::first_derivatives`]) before its operator's
/// terms.
///
/// # Errors
/// The manager's, a phase's, a copy's or the solve's failures;
/// `InvalidConfig` at a state average with no z or a `t` for
/// [`CpRun::Columns`].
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
/// They are λ^x, Θ's among them, each column's products and residual and
/// the block solve's ρ, from [`cp_response`]'s solve over `t`,
/// [`cp_layout`] for either [`CpRun`], the eliminated pairs' mixing refusal
/// ([`root_rotation::mixing`]) after it; then no root's terms and no
/// response, so `out`'s `response`, `field`, `terms` and `field_terms` are
/// left as they came and `x.one_hot` is not read. With dynamic weights z is
/// read by Woodbury's term, g_s·λ^x, and each root's one-hot product over Λ
/// and z (`docs/nevpt2_hessian.md`, "Dynamic weights": z NEVPT2's), whose
/// z·H_r·λ^x with the CASSCF's `df_hessian`'s z·g_r^(x) gives each root's
/// D_x a_r into `out.d_a`. Its columns are [`cp_response`]'s, the same
/// calls in the same order.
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

#[cfg(test)]
mod tests {
    use fb_core::error_handling::{Error, ErrorKind};

    use super::RootTenants;

    /// A pass over a layout without its tenants is refused, and one whose
    /// layout holds them takes them.
    #[test]
    fn a_pass_without_its_tenants_is_refused() {
        let kind = |e: Error| e.kind;
        let none = &mut RootTenants::<u8, u8>::None;
        assert_eq!(none.block().map_err(kind), Err(ErrorKind::InvalidConfig));
        assert_eq!(none.terms().map_err(kind), Err(ErrorKind::InvalidConfig));
        let block = &mut RootTenants::<u8, u8>::Block(1);
        assert_eq!(block.block().map_err(kind), Ok(&mut 1));
        assert_eq!(block.terms().map_err(kind), Err(ErrorKind::InvalidConfig));
        let terms = &mut RootTenants::Terms(1_u8, 2_u8);
        assert_eq!(terms.block().map_err(kind), Ok(&mut 1));
        assert_eq!(terms.terms().map_err(kind), Ok((&mut 1, &mut 2)));
    }
}
