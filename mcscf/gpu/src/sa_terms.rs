//! Assembles the Hessian terms of a state-averaged root that carry the
//! gradient's multipliers z, L_xλ and L_xy's z part, on gpu0.
//!
//! It is the port of `cpp-final:src/hessian/df_sacasscf_z.cpp`
//! (`docs/casscf_hessian.md`, "The state-averaged Hessian"), assembled from
//! its parts' results and solving nothing:
//!
//! ```text
//! L_xλ = ∂_x ∂_λ E_v + Σ_r w_r ∂_x (∇²E_r) z = G_v^x + I^x z
//! L_λF = G_v^F + I^F z
//! ```
//!
//! **The right-hand side G_v^x** is the caller's: [`derivative`]'s
//! [`Stacks`] at the weights v, one-hot on a
//! root I for E_I, a mix for dynamic weights, the step's `derivative` run
//! at those weights. Nothing here runs it again. It is linear in v, and
//! none at all leaves the multipliers' term I^x z alone. **The layout is
//! the operator's** ([`ThirdDerivative::size`]): the packed pairs, each
//! root's CI rows as they are (the energy's convention), then a Θ for
//! each pair that rotates at the average's weights w ([`rotating_pairs`]),
//! or with [`Spans::with_rotations`] at [`Rotations::Every`] for every
//! pair, the equal pairs' too (`docs/nevpt2_hessian.md`, "The Z terms"):
//! the operator's own choice ([`ThirdDerivative::with_rotations`]), which
//! [`Tenants::z_c`]'s dc_r and the right-hand side's Θ rule then follow.
//! Nothing is inferred from the weights. A pair with a slot takes v's Θ
//! row where v rotates it too, and 0 where v's weights on it are equal (an
//! equal pair's rows of E_SA's right-hand side are zero, its third
//! derivatives along them are not); at [`Rotations::Unequal`] a pair that
//! rotates under v alone (equal average weights) has no slot and is
//! dropped, the eliminated pairs' term
//! ([`root_rotation`](crate::root_rotation)) carrying it.
//!
//! **At one root**, a one-root reference's multipliers Z = (z_o, z_c) of a
//! caller's Lagrangian (a NEVPT2 gradient's E_cas + Z·g;
//! `docs/nevpt2_hessian.md`, "The Z terms"), the same functions take one
//! root of weight 1 with no right-hand side: Z·∂²g/∂R∂λ is [`Tenants::lxl`]
//! with `rhs` `None` (∂_x ∂_λ E is the energy's own term, not Z's), the
//! operator built at Z, and Λᵀ (Z·∂²g/∂λ∂λ) Λ over a caller's columns is
//! that operator's [`ThirdDerivative::apply`], then Λᵀ Y. The operator has
//! no rotations among one root, so Z is the packed pairs and z_c, `dim`
//! doubles off the root. Z·∂²g/∂R∂R is [`Tenants::lxy`] at the root's
//! point; every pair's rotation as a parameter is [`Rotations::Every`]'s.

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch, Span};
use fb_integrals::df_eri::{ActiveSpaceScratch, EriDims, EriManager};

#[cfg(doc)]
use crate::derivative::{self, Stacks};
use crate::third_derivative::Rotations;
#[cfg(doc)]
use crate::third_derivative::ThirdDerivative;
#[cfg(doc)]
use crate::zvector::rotating_pairs;

mod lxl;
mod lxy;
mod spans;
mod transition;
mod z;

/// The GPU the operator and the walk's outputs live on.
const GPU0: usize = 0;

/// Returns the `(device, pinned)` bytes of the ERI buffer that the manager
/// calls of [`Tenants::lxl`] need at the least, at `n_mo` orbitals.
///
/// It is the larger of the operator's transform of C by C (its
/// [`ThirdDerivative::new`], which the caller makes) and the walk's
/// derivative transform, both over `(n_mo, n_mo)`.
///
/// ```
/// use fb_integrals::df_eri::{EriDims, EriManager};
/// use fb_mcscf::sa_terms::least;
///
/// let molecule = fb_io::xyz::parse_xyz("1\n\nO 0 0 0\n", 0, 1).unwrap();
/// let place = |stamp: fb_basis::BasisStamp| {
///     stamp.primitive_normalized().place(&molecule).unwrap()
/// };
/// let basis = place(fb_io::basis::resolve_basis("cc-pvdz").unwrap());
/// let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit").unwrap());
/// let dims = EriDims::count(&basis, Some(&aux));
/// let walk = EriManager::transform_derivative_least(&dims, &aux, (14, 14));
/// assert!(least(&dims, &aux, 14).0 >= walk.0);
/// ```
#[must_use]
pub fn least(dims: &EriDims, aux: &BasisSet, n_mo: usize) -> (usize, usize) {
    let operator = EriManager::transform_least(dims, (n_mo, n_mo));
    let walk = EriManager::transform_derivative_least(dims, aux, (n_mo, n_mo));
    (operator.0.max(walk.0), operator.1.max(walk.1))
}

/// Refuse a plan [`Tenants::lxl`] cannot run: a basis past the derivative
/// kernels, or a set `[eri] mem_per_gpu` under either of [`least`]'s
/// calls, the step's `mem_budget` question before any device work.
///
/// # Errors
/// `Unsupported`: [`EriManager::derivatives_reach`]'s, and
/// [`EriManager::transform_fits`]' and
/// [`EriManager::transform_derivative_fits`]', each naming `[eri]
/// mem_per_gpu`.
pub fn fits(dims: &EriDims, aux: &BasisSet, n_mo: usize, mem_per_gpu: Option<u64>) -> Status {
    EriManager::derivatives_reach(dims)?;
    EriManager::transform_fits(dims, (n_mo, n_mo), mem_per_gpu)?;
    EriManager::transform_derivative_fits(dims, aux, (n_mo, n_mo), mem_per_gpu)
}

/// What a layout is for: `(n_ao, n_mo, n_core, n_act, n_aux)`, the packed
/// pairs, a CI vector's length in the full layout, the roots, the pairs
/// rotating at the average's weights, a column's doubles, the atoms of
/// the derivative's run at most, and of L_xλ's own.
#[derive(Clone, Copy)]
struct Shape {
    n: usize,
    m: usize,
    nc: usize,
    a: usize,
    q: usize,
    count: usize,
    dim: usize,
    roots: usize,
    theta: usize,
    size: usize,
    atoms: usize,
    own: usize,
    /// Which pairs carry Θ in the layout.
    rotations: Rotations,
}

/// [`Tenants::lxl`]'s tenants of the caller's step scratch on gpu0: the
/// one layout `mem_budget` declares and the body carves.
pub struct Spans {
    shape: Shape,
    h: Span<f64>,
    tau: Span<f64>,
    w: Span<f64>,
    y: Span<f64>,
    h_io: Span<f64>,
    z: Option<ZSpans>,
    lxy: Option<LxySpans>,
    orbitals: Option<OrbitalSpans>,
    terms: Option<TermsSpans>,
}

/// [`Spans::with_terms`]' tenants of [`Tenants::z_terms`]: on gpu0 the
/// columns packed and their covectors, `3 n_atom` columns each; pinned,
/// their upload's and read's end and I^x z, as many.
struct TermsSpans {
    v: Span<f64>,
    y: Span<f64>,
    h_io: Span<f64>,
    h_lxl: Span<f64>,
}

/// [`TermsSpans`] carved.
struct Terms<'a> {
    v: DeviceScratch<'a, f64>,
    y: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
    h_lxl: Option<PinnedScratch<'a, f64>>,
}

/// [`Spans::with_orbitals`]' tenants: on gpu0 [`EriManager::active_space`]'s
/// scratch and outputs at the caller's orbitals and the vectors; pinned its
/// slab.
struct OrbitalSpans {
    work: ActiveSpaceScratch<Span<f64>>,
    integrals: [Span<f64>; 4],
    vectors: Span<f64>,
    h_slab: Span<f64>,
}

/// [`OrbitalSpans`] carved.
struct Orbitals<'a> {
    work: ActiveSpaceScratch<DeviceScratch<'a, f64>>,
    integrals: [DeviceScratch<'a, f64>; 4],
    vectors: DeviceScratch<'a, f64>,
    h_slab: PinnedScratch<'a, f64>,
}

/// [`Spans::with_lxy`]'s host ends of [`Tenants::lxy`], one pinned span:
/// z_c's γ_T, Γ_T and F^\[x\]_T, then two sets of `exy`'s five pieces
/// and two of `hessian_explicit`'s, for `n_atom` atoms.
struct LxySpans {
    n_atom: usize,
    host: Span<f64>,
}

/// [`LxySpans`] carved.
struct Lxy<'a> {
    n_atom: usize,
    host: PinnedScratch<'a, f64>,
}

/// [`Spans::with_z`]'s tenants: on gpu0 z's packed pairs, K, the roots at
/// `c ± dc`, their RDMs, Fock matrices and the scratch of [`fock::build`]
/// and [`rdm::rdm12`]; pinned the reads' and uploads' end, the roots and
/// dc, the averaged and `c − dc`'s RDMs, a F^\[x\] stack, the stacks
/// [`derivative::Tenants::run`] writes beside it, and the explicit pass's
/// store and partner.
struct ZSpans {
    pairs: Span<f64>,
    kappa: Span<f64>,
    roots: Span<f64>,
    rdms: Span<f64>,
    matrices: [Span<f64>; 4],
    fock_scratch: Span<f64>,
    rdm_scratch: Span<f64>,
    h_io: Span<f64>,
    h_roots: Span<f64>,
    h_dc: Span<f64>,
    h_rdms: Span<f64>,
    h_fock: Span<f64>,
    h_stacks: Span<f64>,
    h_store: Span<f64>,
    h_partner: Span<f64>,
}

/// [`ZSpans`] carved.
struct Z<'a> {
    pairs: DeviceScratch<'a, f64>,
    kappa: DeviceScratch<'a, f64>,
    roots: DeviceScratch<'a, f64>,
    rdms: DeviceScratch<'a, f64>,
    matrices: [DeviceScratch<'a, f64>; 4],
    fock_scratch: DeviceScratch<'a, f64>,
    rdm_scratch: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
    /// The roots and dc, then `c ± ½ dc`, z_c's vectors.
    h_vectors: Option<(PinnedScratch<'a, f64>, PinnedScratch<'a, f64>)>,
    h_rdms: PinnedScratch<'a, f64>,
    h_fock: PinnedScratch<'a, f64>,
    h_stacks: PinnedScratch<'a, f64>,
    h_store: PinnedScratch<'a, f64>,
    h_partner: PinnedScratch<'a, f64>,
}

/// Holds where [`Tenants::z_c`] leaves z_c's densities, on the host.
///
/// They are the transition RDMs `Σ_r w_r (⟨dc_r|E|c_r⟩ + ⟨c_r|E|dc_r⟩)`, γ_T
/// (`n_act²`) and Γ_T (`n_act⁴`), and F^\[x\] at them with no core, `3
/// n_atom n_mo²` (the module's "L_xy's z part").
pub struct Transition<'a> {
    /// γ_T, `γ_tu` at `t + n_act u`.
    pub gamma: &'a mut [f64],
    /// Γ_T, `Γ_tuvw` at `t + n_act (u + n_act (v + n_act w))`.
    pub gamma2: &'a mut [f64],
    /// F^\[x\]_T, an `n_mo²` block a coordinate.
    pub fock: &'a mut [f64],
}

/// [`Spans`]' tenants carved for one body ([`Spans::carve`]).
pub struct Tenants<'a> {
    shape: Shape,
    h: DeviceScratch<'a, f64>,
    tau: DeviceScratch<'a, f64>,
    w: DeviceScratch<'a, f64>,
    y: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
    z: Option<Z<'a>>,
    lxy: Option<Lxy<'a>>,
    orbitals: Option<Orbitals<'a>>,
    terms: Option<Terms<'a>>,
}

/// Holds the caller's right-hand side at the weights v.
///
/// It is [`derivative`]'s [`Stacks`] `rhs_orbital`, `rhs_ci` and `rhs_theta`
/// over every coordinate, in order, from a run at the point's weights
/// `weights`, one-hot on a root or a mix.
pub struct Rhs<'s> {
    /// The orbital right-hand side, the packed pairs a coordinate.
    pub orbital: &'s [f64],
    /// The CI right-hand side, `dim × n_roots` a coordinate.
    pub ci: &'s [f64],
    /// The Θ right-hand side, one a pair that rotates at `weights` a
    /// coordinate.
    pub theta: &'s [f64],
    /// v, a weight a root.
    pub weights: &'s [f64],
}
