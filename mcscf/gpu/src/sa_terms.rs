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
//! **I^x z** is [`ThirdDerivative::apply_integrals`] (the caller's
//! operator, built at z) over the derivative integrals of
//! [`derivative::Tenants::integrals`], the atoms walked a run at a time,
//! each run's h^x, τ^x and B^x handed to the operator and its covectors
//! read back before the next, in runs of the caller's `own` atoms, no
//! wider than the derivative's run. A caller that takes neither L_xλ nor
//! L_λF lays out none of their scratch, the B^x being `n_aux` times a
//! run's h^x.
//!
//! **L_λF** ([`Tenants::lxf`]), a field component F_c's column, is the same
//! function at other integrals (`docs/casscf_hessian.md`, "The dipole
//! derivative"): I^F = (h^F, 0), h^F = Cᵀ r_c C the caller's, with no τ
//! and no B, so no walk and no manager pass; [`ThirdDerivative::apply_integrals`]
//! at `(h^F, 0, 0)`, read back as L_xλ's runs are, then G_v^F, the field's
//! [`Rhs`] (`derivative`'s [`field`](derivative::Tenants::field) stacks at
//! v), added by the same rule.
//!
//! **L_xy's z part** is E_xy at the derivative of the averaged densities
//! along z, E_xy being affine in them at a fixed core:
//!
//! - **z_o's** ([`Tenants::z_o`]) is E_xy's pieces along C → C (1 + ε K),
//!   K z's orbital part, at the average's RDMs: `derivative`'s
//!   [`fock_rotated`](derivative::Tenants::fock_rotated), then `exy`'s and
//!   `hessian_explicit`'s `rotated`, handed out as their
//!   [`Connection`] and [`Pieces`]. With a base, root I's and z_c's
//!   `(γ_I + γ_T, Γ_I + Γ_T)`, the explicit pieces are the root's one
//!   explicit pass: `rotated`'s two passes with root I's and z's densities
//!   folded in, no `hessian_explicit::Tenants::build` beside them.
//! - **z_c's** ([`Tenants::z_c`]) is E_xy at the transition RDMs
//!   `Σ_r w_r (⟨dc_r|E|c_r⟩ + ⟨c_r|E|dc_r⟩)`, `dc_r = d_r + Σ_s Θ_sr c_s`
//!   with no core weight, and at F^\[x\] there. Both are formed by exact
//!   polarization ([`Tenants::transition`]), the difference of `rdm12` and
//!   of `derivative`'s F^\[x\] at `c_r + ½ dc_r` and `c_r − ½ dc_r`, and
//!   handed out as densities
//!   ([`Transition`]): the step's one explicit pass, [`Tenants::z_o`]'s
//!   with its base, takes them beside root I's at `(γ_I + γ_T, Γ_I +
//!   Γ_T)`, and its connection `F^[x]_I + F^[x]_T`, the core once. So the
//!   step calls `z_c` first.
//! - **At a caller's orbitals and vectors** ([`Tenants::transition`]), the
//!   same polarization: `rdm12` at a caller's average v over its vectors
//!   `p_i` less over `m_i`, `Σ_i v_i (⟨p_i|E|p_i⟩ − ⟨m_i|E|m_i⟩)`, and
//!   F^\[x\] there at a caller's C′, the active-space integrals and the Fock
//!   matrices formed at C′. z_c is it at the point's C with `c_r ± ½ dc_r`;
//!   `cubic::densities`' second-order parts take it at C (1 + s K_λ) and at
//!   [`ci_rows`](crate::cubic::densities::ci_rows)' `2 R` vectors.
//!
//! The host's one-electron, overlap and metric terms are the caller's,
//! but for **the whole z part** ([`Tenants::lxy`]), the block a caller
//! that folds nothing takes: z_c's densities first, E_xy at them with no
//! core weight (`exy`'s and `hessian_explicit`'s `build` at ω = 0, which is
//! E_xy(γ + γ_T, F + F_T) − E_xy(γ, F) exactly), then z_o's pieces with no
//! base, so its explicit pass is the multipliers' own, then the host's
//! terms at the two's summed D^AO, W and W_PQ.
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
//!
//! **Its scratch is the caller's step scratch**, laid out by
//! [`Spans::new`] in `mem_budget` and carved once a body
//! ([`Spans::carve`]): on gpu0 a run's h^x and τ^x (`3 s n_mo²` each), its
//! B^x (`3 s n_aux n_mo²`) and its covectors (`3 s` columns); pinned,
//! their read; with [`Spans::with_z`], L_xy's z part's own; with
//! [`Spans::with_lxy`], those and [`Tenants::lxy`]'s host ends; and with
//! [`Spans::with_orbitals`], the active space at a caller's orbitals and
//! its vectors, which [`Tenants::transition`] takes beside `with_z`'s. The
//! walk's, the operator's, `exy`'s and `hessian_explicit`'s tenants are
//! their own modules'. [`least`] and [`fits`] are the ERI buffer's
//! question for L_xλ's two manager calls, the operator's transform and the
//! walk's derivative transform, both over `(n_mo, n_mo)`. L_xy's z part
//! adds none of its own: its calls are its parts', at `derivative`'s,
//! `exy`'s and [`hessian_explicit::rotated_least`] (the rotated explicit
//! pass's shapes, the Lagrangian gradient's, and its base's second pair of
//! sides), which a plan that holds the step declares for them;
//! [`Tenants::transition`] at the caller's orbitals adds
//! [`EriManager::active_space_least`]'s.

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};
use fb_integrals_host::df_metric_hessian::metric_hessian;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::PointCharge;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;

use crate::derivative::{self, Point, Stacks};
use crate::exy::{self, Connection};
use crate::fock::{self, Matrices};
use crate::hessian_explicit::{self, Pieces};
use crate::hessian_response::Columns;
use crate::home;
use crate::orbital_pairs::Pairs;
use crate::third_derivative::{Rotations, ThirdDerivative};
use crate::zvector::rotating_pairs;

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

impl Spans {
    /// The layout at `(n_mo, n_core, n_act)` orbitals of the manager of
    /// `dims`, for `n_roots = weights.len()` roots of `dim` determinants
    /// each in the full layout at the average's `weights`, and runs of at
    /// most `atoms` atoms, L_xλ's of `own`, after what `device` and
    /// `pinned` already hold. On gpu0 L_xλ's run's h^x and τ^x (`3 own
    /// n_mo²` each), B^x (`3 own n_aux n_mo²`) and covectors (`3 own`
    /// columns of [`ThirdDerivative::size`]); pinned, the covectors' read.
    /// [`Tenants::z_o`] and [`Tenants::z_c`] walk runs of `atoms`, holding
    /// none of these: `own` is 0, and the four are empty, for a caller
    /// that takes neither [`Tenants::lxl`] nor [`Tenants::lxf`].
    ///
    /// # Errors
    /// [`Pairs::new`]'s, for spaces past `n_mo` or pairs past a 32-bit
    /// index.
    #[debug_requires(
        le!(1, atoms) && le!(own, atoms) && le!(1, weights.len()),
        "a run's atom, L_xλ's run within it, and a root"
    )]
    pub fn new(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        (n_mo, n_core, n_act): (usize, usize, usize),
        (dim, weights): (usize, &[f64]),
        (atoms, own): (usize, usize),
    ) -> Result<Self> {
        Self::with_rotations(
            (device, pinned),
            dims,
            (n_mo, n_core, n_act),
            (dim, weights),
            (atoms, own),
            Rotations::Unequal,
        )
    }

    /// [`Self::new`] with Θ at `rotations`' pairs ([`Rotations`]): the
    /// operator's layout at [`ThirdDerivative::with_rotations`]'s same choice,
    /// which [`Tenants::lxl`]'s and [`Tenants::lxf`]'s operator, [`Tenants::z_c`]'s
    /// dc_r and [`Tenants::lxy`] then take. The layout at `(n_mo, n_core, n_act)` orbitals of the manager of
    /// `dims`, for `n_roots = weights.len()` roots of `dim` determinants
    /// each in the full layout at the average's `weights`, and runs of at
    /// most `atoms` atoms, L_xλ's of `own`, after what `device` and
    /// `pinned` already hold. On gpu0 L_xλ's run's h^x and τ^x (`3 own
    /// n_mo²` each), B^x (`3 own n_aux n_mo²`) and covectors (`3 own`
    /// columns of [`ThirdDerivative::size`]); pinned, the covectors' read.
    /// [`Tenants::z_o`] and [`Tenants::z_c`] walk runs of `atoms`, holding
    /// none of these: `own` is 0, and the four are empty, for a caller
    /// that takes neither [`Tenants::lxl`] nor [`Tenants::lxf`].
    ///
    /// # Errors
    /// [`Pairs::new`]'s, for spaces past `n_mo` or pairs past a 32-bit
    /// index.
    #[debug_requires(
        le!(1, atoms) && le!(own, atoms) && le!(1, weights.len()),
        "a run's atom, L_xλ's run within it, and a root"
    )]
    pub fn with_rotations(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        (n_mo, n_core, n_act): (usize, usize, usize),
        (dim, weights): (usize, &[f64]),
        (atoms, own): (usize, usize),
        rotations: Rotations,
    ) -> Result<Self> {
        let count = Pairs::new(n_mo, n_core, n_act)?.count();
        let roots = weights.len();
        let theta = rotations.slots(weights);
        let size = count + dim * roots + theta;
        let (m, q, s) = (n_mo, dims.n_aux, 3 * own);
        Ok(Self {
            shape: Shape {
                n: dims.n_ao,
                m,
                nc: n_core,
                a: n_act,
                q,
                count,
                dim,
                roots,
                theta,
                size,
                atoms,
                own,
                rotations,
            },
            h: device.span(s * m * m),
            tau: device.span(s * m * m),
            w: device.span(s * q * m * m),
            y: device.span(s * size),
            h_io: pinned.span(s * size),
            z: None,
            lxy: None,
            orbitals: None,
            terms: None,
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one body.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        Tenants {
            shape: self.shape,
            h: scratch.device(GPU0, self.h),
            tau: scratch.device(GPU0, self.tau),
            w: scratch.device(GPU0, self.w),
            y: scratch.device(GPU0, self.y),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
            z: self.z.map(|z| Z {
                pairs: scratch.device(GPU0, z.pairs),
                kappa: scratch.device(GPU0, z.kappa),
                roots: scratch.device(GPU0, z.roots),
                rdms: scratch.device(GPU0, z.rdms),
                matrices: z.matrices.map(|span| scratch.device(GPU0, span)),
                fock_scratch: scratch.device(GPU0, z.fock_scratch),
                rdm_scratch: scratch.device(GPU0, z.rdm_scratch),
                h_io: Some(scratch.pinned(GPU0, z.h_io)),
                h_vectors: Some((
                    scratch.pinned(GPU0, z.h_roots),
                    scratch.pinned(GPU0, z.h_dc),
                )),
                h_rdms: scratch.pinned(GPU0, z.h_rdms),
                h_fock: scratch.pinned(GPU0, z.h_fock),
                h_stacks: scratch.pinned(GPU0, z.h_stacks),
                h_store: scratch.pinned(GPU0, z.h_store),
                h_partner: scratch.pinned(GPU0, z.h_partner),
            }),
            lxy: self.lxy.map(|l| Lxy {
                n_atom: l.n_atom,
                host: scratch.pinned(GPU0, l.host),
            }),
            orbitals: self.orbitals.map(|o| Orbitals {
                work: o.work.carve(scratch),
                integrals: o.integrals.map(|span| scratch.device(GPU0, span)),
                vectors: scratch.device(GPU0, o.vectors),
                h_slab: scratch.pinned(GPU0, o.h_slab),
            }),
            terms: self.terms.map(|t| Terms {
                v: scratch.device(GPU0, t.v),
                y: scratch.device(GPU0, t.y),
                h_io: Some(scratch.pinned(GPU0, t.h_io)),
                h_lxl: Some(scratch.pinned(GPU0, t.h_lxl)),
            }),
        }
    }

    /// These spans with [`Tenants::z_o`]'s and [`Tenants::z_c`]'s own laid
    /// out past them, the next tenants of `device` and `pinned`, for
    /// `n_atom` atoms. On gpu0, with L R the roots' doubles: z's pairs, K
    /// (`n_mo²`), the roots at `c ± dc` (`L R`), their γ and Γ, F^I, F^A, F
    /// and g, [`fock::scratch_len`]'s and [`rdm::scratch_len`]'s. Pinned:
    /// the reads' end, the roots and dc (`L R` each), two pairs of RDMs, a
    /// F^\[x\] stack (`3 n_atom n_mo²`), the stacks a `derivative` run
    /// writes beside it, and the explicit pass's store and partner (`n_aux
    /// n_occ n_mo` each).
    #[must_use]
    pub fn with_z(mut self, (device, pinned): (&mut Layout, &mut Layout), n_atom: usize) -> Self {
        let Shape {
            n,
            m,
            nc,
            a,
            q,
            count,
            dim,
            roots,
            theta,
            ..
        } = self.shape;
        let (lr, a2, a4, n3, o) = (dim * roots, a * a, a.pow(4), 3 * n_atom, nc + a);
        self.z = Some(ZSpans {
            pairs: device.span(count),
            kappa: device.span(m * m),
            roots: device.span(lr),
            rdms: device.span(a2 + a4),
            matrices: [m * m, m * m, m * m, count].map(|len| device.span(len)),
            fock_scratch: device.span(fock::scratch_len(n, m, a)),
            rdm_scratch: device.span(rdm::scratch_len(a, dim)),
            h_io: pinned.span([lr, count, a2 + a4, 2].into_iter().max().unwrap_or(2)),
            h_roots: pinned.span(lr),
            h_dc: pinned.span(lr),
            h_rdms: pinned.span(2 * (a2 + a4)),
            h_fock: pinned.span(n3 * m * m),
            h_stacks: pinned.span(n3 * (count + lr + theta + roots * roots)),
            h_store: pinned.span(q * o * m),
            h_partner: pinned.span(q * o * m),
        });
        self
    }

    /// These spans with [`Self::with_z`]'s laid out past them, then
    /// [`Tenants::lxy`]'s own, for `n_atom` atoms: pinned, z_c's γ_T
    /// (`n_act²`), Γ_T (`n_act⁴`) and F^\[x\]_T (`3 n_atom n_mo²`), and two
    /// sets each of `exy`'s connection pieces (three `(3 n_atom)²` and two
    /// `n_ao²`) and of `hessian_explicit`'s (four `(3 n_atom)²` and
    /// `n_aux²`), z_o's and z_c's.
    #[must_use]
    pub fn with_lxy(self, (device, pinned): (&mut Layout, &mut Layout), n_atom: usize) -> Self {
        let mut spans = self.with_z((device, &mut *pinned), n_atom);
        let Shape { n, m, a, q, .. } = spans.shape;
        let n3 = 3 * n_atom;
        let len = a * a
            + a.pow(4)
            + n3 * m * m
            + 2 * (3 * n3 * n3 + 2 * n * n)
            + 2 * (4 * n3 * n3 + q * q);
        spans.lxy = Some(LxySpans {
            n_atom,
            host: pinned.span(len),
        });
        spans
    }

    /// These spans with [`Self::with_lxy`]'s laid out past them, then
    /// [`Tenants::z_terms`]' own, for `n_atom` atoms: on gpu0 the caller's
    /// columns packed and their covectors (`3 n_atom` columns of
    /// [`ThirdDerivative::size`] each); pinned, their end and I^x z, as
    /// many.
    #[must_use]
    pub fn with_terms(self, (device, pinned): (&mut Layout, &mut Layout), n_atom: usize) -> Self {
        let mut spans = self.with_lxy((&mut *device, &mut *pinned), n_atom);
        let len = 3 * n_atom * spans.shape.size;
        spans.terms = Some(TermsSpans {
            v: device.span(len),
            y: device.span(len),
            h_io: pinned.span(len),
            h_lxl: pinned.span(len),
        });
        spans
    }

    /// These spans with [`Tenants::transition`]'s own at a caller's
    /// orbitals laid out past them, the next tenants of `device` and
    /// `pinned`, for `vectors` vectors a sign: on gpu0
    /// [`EriManager::active_space_scratch`]'s of the manager of `dims`, the
    /// active space's h_eff (`n_act²`), (tu|vw) (`n_act⁴`), ppaa and papa
    /// (`n_mo² n_act²` each), and the vectors (`vectors` CI vectors, which
    /// [`Tenants::z_c`]'s roots then take too, so at least the roots);
    /// pinned, the active space's slab (`n_aux n_act n_mo`).
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux),
        "the spans were laid out for this manager"
    )]
    #[must_use]
    pub fn with_orbitals(
        mut self,
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        vectors: usize,
    ) -> Self {
        let Shape { m, a, q, dim, .. } = self.shape;
        let work = EriManager::active_space_scratch(device, dims, (m, a));
        self.orbitals = Some(OrbitalSpans {
            work,
            integrals: [a * a, a.pow(4), m * m * a * a, m * m * a * a].map(|len| device.span(len)),
            vectors: device.span(dim * vectors),
            h_slab: pinned.span(q * a * m),
        });
        self
    }
}

impl Tenants<'_> {
    /// L_xλ (the module's equation) into `out`, a column of
    /// [`ThirdDerivative::size`] a coordinate over every coordinate of the
    /// molecule, `3 A + k` at that column: I^x z by `op`, the operator at
    /// the average and z, over `walk`'s derivative integrals at C (`c`,
    /// `n_ao × n_mo` on gpu0), the atoms a run of the [`Spans`]' `own`
    /// at a time; then `rhs`, the caller's right-hand side at v, added in
    /// the operator's layout (the module's "The layout"), or nothing with
    /// `None`. `ao` are S^x and h^x over every coordinate (`3 n_atom
    /// n_ao²` each, `hessian_shell`'s first derivatives) and `m1` the
    /// metric's derivative, as [`derivative::Tenants::integrals`] takes
    /// them; `walk` is laid out for runs of at least the [`Spans`]'
    /// `atoms`. The manager is made at a least holding [`least`]'s; the
    /// walk's pass is over every GPU with the GPU guards and the manager's
    /// in `held`, the rest on gpu0's stream with a read a run.
    ///
    /// # Errors
    /// The walk's and the operator's (`Unsupported` for a basis past the
    /// derivative kernels, before anything is launched), and a read's.
    ///
    /// # Panics
    /// If the manager's state is held elsewhere: the caller did not declare
    /// the manager's lock. If an earlier read through the tenants failed,
    /// which took its host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux),
        "the spans were laid out for this manager"
    )]
    #[debug_requires(
        eq!(walk_op.1.size(), self.shape.size)
            && eq!(walk_op.1.weights().len(), self.shape.roots),
        "the operator is at the spans' roots and layout"
    )]
    #[debug_requires(le!(1, self.shape.own), "the spans were laid out with L_xλ's run")]
    #[debug_requires(
        eq!(ao.0.len(), 3 * bases.0.natoms() as usize * dims.n_ao * dims.n_ao)
            && eq!(ao.1.len(), ao.0.len()),
        "S^x and h^x are every coordinate's AO blocks"
    )]
    #[debug_requires(
        eq!(c.len(), dims.n_ao * self.shape.m),
        "C is n_ao × n_mo"
    )]
    #[debug_requires(
        eq!(out.len(), 3 * bases.0.natoms() as usize * self.shape.size),
        "out is a column a coordinate"
    )]
    #[debug_requires(
        rhs.as_ref().is_none_or(|v| {
            let n3 = 3 * bases.0.natoms() as usize;
            let roots = v.weights.len();
            roots == self.shape.roots
                && v.orbital.len() == n3 * self.shape.count
                && v.ci.len() == n3 * self.shape.dim * roots
                && v.theta.len() == n3 * rotating_pairs(v.weights).filter(|&p| p).count()
        }),
        "the right-hand side is every coordinate's stacks at v, a weight a root"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's walk, the operator, the integrals, C, the right-hand side and out"
    )]
    #[track_caller]
    pub fn lxl(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        walk_op: (&mut derivative::Tenants<'_>, &mut ThirdDerivative<'_, '_>),
        ao: (&[f64], &[f64]),
        m1: Part<'_, f64>,
        c: Part<'_, f64>,
        rhs: Option<&Rhs<'_>>,
        out: &mut [f64],
    ) -> Status {
        let (walk, op) = walk_op;
        let Shape {
            n, m, q, size, own, ..
        } = self.shape;
        let n_atom = bases.0.natoms() as usize;
        let (n2, m2) = (n * n, m * m);
        let mut start = 0;
        while start < n_atom {
            let run: Range<usize> = start..(start + own).min(n_atom);
            let s = 3 * run.len();
            let block = 3 * start * n2..3 * run.end * n2;
            walk.integrals(
                manager,
                (dims, bases),
                held,
                run.clone(),
                (&ao.0[block.clone()], &ao.1[block]),
                m1,
                c,
                (
                    &mut part_mut(&mut self.h, 0, s * m2),
                    &mut part_mut(&mut self.tau, 0, s * m2),
                    &mut part_mut(&mut self.w, 0, s * q * m2),
                ),
            )?;
            self.apply(held, op, &mut out[3 * start * size..3 * run.end * size])?;
            start = run.end;
        }
        if let Some(rhs) = rhs {
            self.add(rhs, (op.rotations(), op.weights()), out);
        }
        Ok(())
    }

    /// L_λF (the module's "L_λF") into `out`, a column of
    /// [`ThirdDerivative::size`] a field component, `c` at column `c`: I^F z
    /// by `op`, the operator at the average and z, at `h_f`, the three
    /// components' h^F = Cᵀ r_c C (`n_mo²` each, on the host), with τ and
    /// B zero; then `rhs`, the field's right-hand side at v over its three
    /// columns, added as [`Self::lxl`] adds a coordinate's, or nothing
    /// with `None`. On gpu0's stream: h^F's upload a piece of the pinned
    /// read's length at a time, the operator, and the covectors' read.
    ///
    /// # Errors
    /// The operator's, an enqueue's or a read's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took its host
    /// end with it.
    #[debug_requires(
        eq!(op.size(), self.shape.size) && eq!(op.weights().len(), self.shape.roots),
        "the operator is at the spans' roots and layout"
    )]
    #[debug_requires(le!(1, self.shape.own), "the spans were laid out with L_xλ's run")]
    #[debug_requires(
        eq!(h_f.len(), 3 * self.shape.m * self.shape.m) && eq!(out.len(), 3 * self.shape.size),
        "h^F and out are the three components'"
    )]
    #[debug_requires(
        rhs.as_ref().is_none_or(|v| {
            let roots = v.weights.len();
            roots == self.shape.roots
                && v.orbital.len() == 3 * self.shape.count
                && v.ci.len() == 3 * self.shape.dim * roots
                && v.theta.len() == 3 * rotating_pairs(v.weights).filter(|&p| p).count()
        }),
        "the right-hand side is the three components' stacks at v, a weight a root"
    )]
    #[track_caller]
    pub fn lxf(
        &mut self,
        held: &mut Held<'_>,
        op: &mut ThirdDerivative<'_, '_>,
        h_f: &[f64],
        rhs: Option<&Rhs<'_>>,
        out: &mut [f64],
    ) -> Status {
        let Shape { m, q, .. } = self.shape;
        let (m2, s) = (m * m, 3);
        {
            let stream = held.gpu(GPU0).stream();
            let mut io = home(&mut self.h_io, "h^F's upload");
            let mut start = 0;
            while start < h_f.len() {
                let len = io.len().min(h_f.len() - start);
                io[..len].copy_from_slice(&h_f[start..start + len]);
                io = turn_read!(stream.upload(&mut part_mut(&mut self.h, start, len), io)?)?;
                start += len;
            }
            self.h_io = Some(io);
            stream.zero(&mut part_mut(&mut self.tau, 0, s * m2))?;
            stream.zero(&mut part_mut(&mut self.w, 0, s * q * m2))?;
        }
        self.apply(held, op, out)?;
        if let Some(rhs) = rhs {
            self.add(rhs, (op.rotations(), op.weights()), out);
        }
        Ok(())
    }

    /// `op`'s [`ThirdDerivative::apply_integrals`] over the tenants' first
    /// `out.len() / size` columns of h, τ and W, read back into `out`.
    fn apply(
        &mut self,
        held: &mut Held<'_>,
        op: &mut ThirdDerivative<'_, '_>,
        out: &mut [f64],
    ) -> Status {
        let Shape { m, q, size, .. } = self.shape;
        let (m2, s) = (m * m, out.len() / size);
        op.apply_integrals(
            held,
            s,
            (
                &part(&self.h, 0, s * m2),
                &part(&self.tau, 0, s * m2),
                &part(&self.w, 0, s * q * m2),
            ),
            &mut part_mut(&mut self.y, 0, s * size),
        )?;
        let io = home(&mut self.h_io, "covectors' read");
        let io = turn_read!(
            held.gpu(GPU0)
                .stream()
                .download(io, &part(&self.y, 0, s * size))?
        )?;
        out.copy_from_slice(&io[..s * size]);
        self.h_io = Some(io);
        Ok(())
    }

    /// `rhs` added to every coordinate's column of `out` in the operator's
    /// layout, Θ at the pairs `rotations` makes parameters at its
    /// `weights`, the module's Θ rule.
    fn add(&self, rhs: &Rhs<'_>, (rotations, weights): (Rotations, &[f64]), out: &mut [f64]) {
        let Shape {
            count,
            dim,
            roots,
            size,
            ..
        } = self.shape;
        let ci = dim * roots;
        let own = rotating_pairs(rhs.weights).filter(|&p| p).count();
        for (x, column) in out.chunks_exact_mut(size).enumerate() {
            let (orbital, rest) = column.split_at_mut(count);
            let (ci_rows, theta_rows) = rest.split_at_mut(ci);
            for (to, from) in orbital.iter_mut().zip(&rhs.orbital[x * count..][..count]) {
                *to += from;
            }
            for (to, from) in ci_rows.iter_mut().zip(&rhs.ci[x * ci..][..ci]) {
                *to += from;
            }
            let from = &rhs.theta[x * own..][..own];
            let (mut slot, mut at) = (0, 0);
            let slots = rotations.pairs(weights);
            for (average, mix) in slots.zip(rotating_pairs(rhs.weights)) {
                if average && mix {
                    theta_rows[slot] += from[at];
                }
                slot += usize::from(average);
                at += usize::from(mix);
            }
        }
    }
}

impl Tenants<'_> {
    /// L_xy's z_o part (the module's "L_xy's z part") into `into`: E_xy's
    /// pieces along C → C (1 + ε K), K z's orbital part unpacked, at the
    /// average's RDMs and functional ω = 1. `point` is the average's
    /// ([`derivative::Point`] at its weights), `z` one column in the
    /// operator's layout ([`Spans::new`]'s), on the host. The rotated
    /// F^\[x\] is `walk`'s [`derivative::Tenants::fock_rotated`] a run of the
    /// [`Spans`]' `atoms` at a time, then `connection`'s
    /// [`exy::Tenants::rotated`] and `explicit`'s
    /// [`hessian_explicit::Tenants::rotated`] take it, each laid out with
    /// its rotation for these orbitals and every atom; `(s_x, h_x)` are
    /// every coordinate's first derivatives of S and h, `(metric, m1)` the
    /// fit's metric and its derivative on gpu0. `base` is
    /// [`hessian_explicit::Tenants::rotated`]'s, on the host: at a state
    /// average's root I, `(γ_I + γ_T, Γ_I + Γ_T)` with [`Self::z_c`]'s
    /// transition RDMs, and the explicit pieces are then the root's whole
    /// explicit pass at those densities and along K. The manager is made
    /// at a least holding the three calls'; its passes are over every GPU
    /// with the GPU guards and the manager's in `held`, the rest on gpu0's
    /// stream and the host. The host's one-electron, overlap and metric
    /// terms at the pieces' D^AO, W and W_PQ are the caller's. Its scopes,
    /// under the caller's: `kappa`, `rotated fock` holding the runs', then
    /// `rotated connection` and `rotated explicit`.
    ///
    /// # Errors
    /// The parts' (`Unsupported` for a basis past the derivative kernels,
    /// before anything is launched), an enqueue's and a read's.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_z`]. If the
    /// manager's state is held elsewhere: the caller did not declare the
    /// manager's lock. If an earlier read through the tenants failed,
    /// which took its host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux),
        "the spans were laid out for this manager"
    )]
    #[debug_requires(
        eq!(z.len(), self.shape.size) && eq!(point.weights.len(), self.shape.roots),
        "z is one column of the spans' layout, at the spans' roots"
    )]
    #[debug_requires(
        eq!(s_x.len(), 3 * bases.0.natoms() as usize * dims.n_ao * dims.n_ao)
            && eq!(h_x.len(), s_x.len()),
        "S^x and h^x are every coordinate's AO blocks"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's passes, the three parts, the integrals, the fit, the point, z, the base and where the pieces go"
    )]
    #[track_caller]
    pub fn z_o(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (walk, connection, explicit): (
            &mut derivative::Tenants<'_>,
            &mut exy::Tenants<'_>,
            &mut hessian_explicit::Tenants<'_>,
        ),
        (s_x, h_x): (&[f64], &[f64]),
        (metric, m1): (Part<'_, f64>, Part<'_, f64>),
        point: &Point<'_>,
        z: &[f64],
        base: Option<(&[f64], &[f64])>,
        (into_connection, into_explicit): (Connection<'_>, Pieces<'_>),
    ) -> Status {
        let Shape {
            n,
            m,
            nc,
            a,
            q,
            count,
            atoms,
            ..
        } = self.shape;
        let (n2, m2, a2, a4, o) = (n * n, m * m, a * a, a.pow(4), nc + a);
        let n_atom = bases.0.natoms() as usize;
        let Z {
            pairs: packed,
            kappa,
            h_io,
            h_rdms,
            h_fock,
            h_store,
            h_partner,
            ..
        } = self
            .z
            .as_mut()
            .expect("the spans were laid out with Spans::with_z");
        let kappa_scope = scope!("kappa");
        {
            // K from z's pairs; γ̄ and Γ̄ read back.
            let gpu = held.gpu(GPU0);
            let mut io = home(h_io, "uploads'");
            io[..count].copy_from_slice(&z[..count]);
            let io = turn_read!(gpu.stream().upload(&mut part_mut(packed, 0, count), io)?)?;
            Pairs::new(m, nc, a)?.unpack(gpu, &*packed, kappa)?;
            let io = turn_read!(gpu.stream().download(io, &point.rdms.0)?)?;
            h_rdms[..a2].copy_from_slice(&io[..a2]);
            let io = turn_read!(gpu.stream().download(io, &point.rdms.1)?)?;
            h_rdms[a2..a2 + a4].copy_from_slice(&io[..a4]);
            *h_io = Some(io);
        }
        drop(kappa_scope);
        let k = part(&*kappa, 0, m2);
        let rotated = scope!("rotated fock");
        let mut start = 0;
        while start < n_atom {
            let run = start..(start + atoms).min(n_atom);
            walk.fock_rotated(
                manager,
                (dims, bases),
                held,
                run.clone(),
                &h_x[3 * start * n2..3 * run.end * n2],
                m1,
                point,
                k,
                &mut h_fock[3 * start * m2..3 * run.end * m2],
            )?;
            start = run.end;
        }
        drop(rotated);
        let (gamma, gamma2) = h_rdms[..a2 + a4].split_at(a2);
        let stage = scope!("rotated connection");
        connection.rotated(
            manager,
            (dims, bases.0),
            held,
            (point.c, m),
            (nc, a),
            (gamma, gamma2, 1.0),
            point.h,
            (s_x, &h_fock[..3 * n_atom * m2]),
            k,
            into_connection,
        )?;
        drop(stage);
        let _stage = scope!("rotated explicit");
        explicit.rotated(
            manager,
            (dims, bases),
            held,
            (point.c, m),
            (nc, a),
            (gamma, gamma2),
            base,
            (metric, m1),
            k,
            (&mut h_store[..q * o * m], &mut h_partner[..q * o * m]),
            into_explicit,
        )
    }

    /// L_xy's z_c part's densities (the module's "L_xy's z part") into
    /// `into`: the roots' change `dc_r = d_r + Σ_s Θ_sr c_s`, d_r z's CI
    /// rows taken off every root and Θ its rotating pairs', then
    /// [`Self::transition`] at the point's C and the average's weights over
    /// `c_r + ½ dc_r` less `c_r − ½ dc_r`, which is
    /// `Σ_r w_r (⟨dc_r|E|c_r⟩ + ⟨c_r|E|dc_r⟩)` and F^\[x\] there. `point` is
    /// the average's, `active` the `(e_core, integrals)`
    /// [`EriManager::active_space`] gave at its C, `sigma` and `sets` the
    /// CI's for `walk`'s run, `z` one column in the operator's layout on the
    /// host, and `(s_x, h_x)` and `m1` as [`Self::z_o`]'s. The step folds
    /// them into its one explicit pass beside root I's densities
    /// (`docs/casscf_hessian.md`, "The state-averaged Hessian").
    ///
    /// # Errors
    /// [`Self::transition`]'s, and the roots' read's.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_z`]. If the
    /// manager's state is held elsewhere: the caller did not declare the
    /// manager's lock. If an earlier read through the tenants failed,
    /// which took its host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux),
        "the spans were laid out for this manager"
    )]
    #[debug_requires(
        eq!(z.len(), self.shape.size)
            && eq!(point.weights.len(), self.shape.roots)
            && eq!(point.roots.len(), self.shape.dim * self.shape.roots),
        "z is one column of the spans' layout, at the spans' roots"
    )]
    #[debug_requires(
        eq!(s_x.len(), 3 * bases.0.natoms() as usize * dims.n_ao * dims.n_ao)
            && eq!(h_x.len(), s_x.len()),
        "S^x and h^x are every coordinate's AO blocks"
    )]
    #[debug_requires(
        eq!(into.gamma.len(), self.shape.a * self.shape.a)
            && eq!(into.gamma2.len(), self.shape.a.pow(4))
            && eq!(
                into.fock.len(),
                3 * bases.0.natoms() as usize * self.shape.m * self.shape.m
            ),
        "γ_T is n_act², Γ_T n_act⁴ and F^[x]_T 3 n_atom n_mo²"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's passes, the walk and the CI, the integrals, the point, the active space, z and where the densities go"
    )]
    #[track_caller]
    pub fn z_c(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (walk, sigma, sets): (
            &mut derivative::Tenants<'_>,
            &mut Sigma<'_>,
            (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        ),
        (s_x, h_x): (&[f64], &[f64]),
        m1: Part<'_, f64>,
        point: &Point<'_>,
        active: (f64, &ActiveSpaceInto<'_>),
        z: &[f64],
        into: Transition<'_>,
    ) -> Status {
        let Shape {
            count,
            dim,
            roots: nr,
            theta,
            ..
        } = self.shape;
        let lr = dim * nr;
        let rotations = self.shape.rotations;
        let zs = self
            .z
            .as_mut()
            .expect("the spans were laid out with Spans::with_z");
        let (mut plus, mut minus) = zs
            .h_vectors
            .take()
            .expect("the vectors' host ends are home: no earlier call failed");
        {
            let gpu = held.gpu(GPU0);
            let io = home(&mut zs.h_io, "roots' read");
            let io = turn_read!(gpu.stream().download(io, &point.roots)?)?;
            plus[..lr].copy_from_slice(&io[..lr]);
            zs.h_io = Some(io);
        }
        // dc_r = d_r − Σ_s c_s (c_s · d_r) + Σ_s Θ_sr c_s.
        let c = &plus[..lr];
        let dc = &mut minus[..lr];
        dc.copy_from_slice(&z[count..count + lr]);
        for r in 0..nr {
            for s in 0..nr {
                let cs = &c[s * dim..][..dim];
                let overlap: f64 = cs
                    .iter()
                    .zip(&dc[r * dim..][..dim])
                    .map(|(x, y)| x * y)
                    .sum();
                for (d, x) in dc[r * dim..][..dim].iter_mut().zip(cs) {
                    *d -= overlap * x;
                }
            }
        }
        let rotating = (0..nr)
            .flat_map(|low| (low + 1..nr).map(move |high| (low, high)))
            .zip(rotations.pairs(point.weights))
            .filter_map(|(pair, rotates)| rotates.then_some(pair));
        for ((low, high), value) in rotating.zip(&z[count + lr..count + lr + theta]) {
            for i in 0..dim {
                dc[low * dim + i] += value * c[high * dim + i];
                dc[high * dim + i] -= value * c[low * dim + i];
            }
        }
        // c ± ½ dc, whose RDMs' difference is Σ_r w_r {c_r, dc_r}.
        for (p, m) in plus[..lr].iter_mut().zip(minus[..lr].iter_mut()) {
            (*p, *m) = (*p + 0.5 * *m, *p - 0.5 * *m);
        }
        let done = self.transition(
            manager,
            (dims, bases),
            held,
            (walk, sigma, sets),
            (s_x, h_x),
            m1,
            point,
            (point.c, Some(active)),
            (point.weights, &plus[..lr], &minus[..lr]),
            into,
        );
        if let Some(zs) = self.z.as_mut() {
            zs.h_vectors = Some((plus, minus));
        }
        done
    }

    /// A transition's densities by exact polarization into `into`: `rdm12`
    /// at the average `weights` over `plus`, less over `minus`, each `R`
    /// vectors of the full layout side by side, `R = weights.len()`, and
    /// F^\[x\] there, the difference of `walk`'s [`derivative::Tenants::run`]
    /// at the two, each over [`fock::build`] at its RDMs, at the orbitals
    /// C′ = `orbitals` (`n_ao × n_mo` on gpu0), a run of the [`Spans`]'
    /// `atoms` at a time. Both are exact: the RDMs are quadratic in the
    /// vectors and F^\[x\] affine in the RDMs at a fixed core, so the core's
    /// part cancels. `active` is the `(e_core, integrals)`
    /// [`EriManager::active_space`] gave at C′, or `None` to form them
    /// there in [`Spans::with_orbitals`]' tenants. `point` gives h and the
    /// walk's roots and weights, whose CI stacks the walk writes and this
    /// drops; its C, Fock matrices, integrals and RDMs are not read.
    /// `sigma`, `sets`, `(s_x, h_x)` and `m1` are [`Self::z_c`]'s. The
    /// vectors go up through [`Spans::with_orbitals`]' device span when it
    /// is laid out, else [`Spans::with_z`]'s roots. Its scopes, under the
    /// caller's: `active space` when it forms them, then each sign's `rdms`
    /// and `fock` and its runs' own.
    ///
    /// # Errors
    /// The parts' (`Unsupported` for a basis past the derivative kernels,
    /// before anything is launched), an enqueue's and a read's.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_z`], or `active`
    /// is `None` and without [`Spans::with_orbitals`]. If the manager's
    /// state is held elsewhere: the caller did not declare the manager's
    /// lock. If an earlier read through the tenants failed, which took its
    /// host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux),
        "the spans were laid out for this manager"
    )]
    #[debug_requires(
        eq!(point.weights.len(), self.shape.roots)
            && eq!(point.roots.len(), self.shape.dim * self.shape.roots)
            && eq!(orbitals.0.len(), dims.n_ao * self.shape.m),
        "the point is at the spans' roots and C′ n_ao × n_mo"
    )]
    #[debug_requires(
        le!(1, vectors.0.len())
            && eq!(vectors.1.len(), self.shape.dim * vectors.0.len())
            && eq!(vectors.2.len(), vectors.1.len())
            && le!(vectors.1.len(), self.vectors_len()),
        "plus and minus are a vector a weight, within the spans' vectors"
    )]
    #[debug_requires(
        eq!(s_x.len(), 3 * bases.0.natoms() as usize * dims.n_ao * dims.n_ao)
            && eq!(h_x.len(), s_x.len()),
        "S^x and h^x are every coordinate's AO blocks"
    )]
    #[debug_requires(
        eq!(into.gamma.len(), self.shape.a * self.shape.a)
            && eq!(into.gamma2.len(), self.shape.a.pow(4))
            && eq!(
                into.fock.len(),
                3 * bases.0.natoms() as usize * self.shape.m * self.shape.m
            ),
        "γ_T is n_act², Γ_T n_act⁴ and F^[x]_T 3 n_atom n_mo²"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's passes, the walk and the CI, the integrals, the point, the orbitals, the vectors and where the densities go"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "the active space, then each sign's RDMs, Fock and walk"
    )]
    #[track_caller]
    #[expect(
        clippy::panic_in_result_fn,
        reason = "spans laid out without the orbitals are a caller's bug, and no outcome of the pass"
    )]
    pub fn transition(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (walk, sigma, sets): (
            &mut derivative::Tenants<'_>,
            &mut Sigma<'_>,
            (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        ),
        (s_x, h_x): (&[f64], &[f64]),
        m1: Part<'_, f64>,
        point: &Point<'_>,
        orbitals: (Part<'_, f64>, Option<(f64, &ActiveSpaceInto<'_>)>),
        vectors: (&[f64], &[f64], &[f64]),
        into: Transition<'_>,
    ) -> Status {
        let Shape {
            n,
            m,
            nc,
            a,
            count,
            dim,
            roots: nr,
            atoms,
            ..
        } = self.shape;
        let (n2, m2, a2, a4, lr) = (n * n, m * m, a * a, a.pow(4), dim * nr);
        let n_atom = bases.0.natoms() as usize;
        let (c, given) = orbitals;
        let (weights, plus, minus) = vectors;
        let len = plus.len();
        let Tenants {
            z, orbitals: at, ..
        } = self;
        let Z {
            roots,
            rdms,
            matrices,
            fock_scratch,
            rdm_scratch,
            h_io,
            h_rdms,
            h_fock,
            h_stacks,
            ..
        } = z
            .as_mut()
            .expect("the spans were laid out with Spans::with_z");
        let (vectors, mut formed) = match at.as_mut() {
            Some(o) => {
                let [h_eff, eri, ppaa, papa] = &mut o.integrals;
                let into = ActiveSpaceInto {
                    h_eff: part_mut(h_eff, 0, a2),
                    eri: part_mut(eri, 0, a4),
                    ppaa: part_mut(ppaa, 0, m2 * a2),
                    papa: part_mut(papa, 0, m2 * a2),
                };
                (&mut o.vectors, Some((&mut o.work, &mut o.h_slab[..], into)))
            }
            None => (roots, None),
        };
        let formed_core;
        let active: (f64, &ActiveSpaceInto<'_>) = match (given, formed.as_mut()) {
            (Some(active), _) => active,
            (None, Some((work, slab, into))) => {
                let _stage = scope!("active space");
                formed_core = manager.active_space(
                    dims,
                    bases.0,
                    held,
                    (point.h, c, m),
                    (nc, a),
                    0.0,
                    (work, slab),
                    into,
                )?;
                (formed_core, &*into)
            }
            (None, None) => panic!("the spans were laid out with Spans::with_orbitals"),
        };
        for (k, from) in [plus, minus].into_iter().enumerate() {
            {
                let _stage = scope!("rdms");
                let gpu = held.gpu(GPU0);
                let mut io = home(h_io, "uploads'");
                let mut start = 0;
                while start < len {
                    let piece = io.len().min(len - start);
                    io[..piece].copy_from_slice(&from[start..start + piece]);
                    io = turn_read!(
                        gpu.stream()
                            .upload(&mut part_mut(vectors, start, piece), io)?
                    )?;
                    start += piece;
                }
                {
                    let (mut g1, mut g2) = split_at_mut(rdms, a2);
                    rdm::rdm12(
                        gpu,
                        sets,
                        CiLayout::Full,
                        weights,
                        &part(&*vectors, 0, len),
                        &mut g1,
                        &mut part_mut(&mut g2, 0, a4),
                        rdm_scratch,
                    )?;
                }
                let io = turn_read!(gpu.stream().download(io, &part(&*rdms, 0, a2 + a4))?)?;
                h_rdms[k * (a2 + a4)..][..a2 + a4].copy_from_slice(&io[..a2 + a4]);
                *h_io = Some(io);
            }
            let [inactive, active_fock, generalized, gradient] = &mut *matrices;
            let mut fock_at = Matrices {
                inactive: part_mut(inactive, 0, m2),
                active: part_mut(active_fock, 0, m2),
                generalized: part_mut(generalized, 0, m2),
                gradient: part_mut(gradient, 0, count),
            };
            let stage = scope!("fock");
            let io = home(h_io, "Fock's read");
            let (_, io) = fock::build(
                manager,
                (dims, bases.0),
                held,
                (point.h, c, m),
                (nc, a),
                active,
                (part(&*rdms, 0, a2), part(&*rdms, a2, a4)),
                (fock_scratch, io),
                &mut fock_at,
            )?;
            *h_io = Some(io);
            drop(stage);
            let at = Point {
                c,
                h: point.h,
                fock: &fock_at,
                integrals: (
                    part(&active.1.ppaa, 0, m2 * a2),
                    part(&active.1.papa, 0, m2 * a2),
                ),
                rdms: (part(&*rdms, 0, a2), part(&*rdms, a2, a4)),
                roots: part(&point.roots, 0, lr),
                weights: point.weights,
            };
            let target: &mut [f64] = if k == 0 {
                &mut *into.fock
            } else {
                &mut h_fock[..]
            };
            // The walk's Θ rows are the pairs that rotate at the point's
            // weights, which the layout's slots hold and may exceed (Every).
            let rows = rotating_pairs(point.weights).filter(|&p| p).count();
            let mut start = 0;
            while start < n_atom {
                let run = start..(start + atoms).min(n_atom);
                let w = 3 * run.len();
                let (orbital, rest) = h_stacks.split_at_mut(w * count);
                let (ci, rest) = rest.split_at_mut(w * lr);
                let (theta_rows, rest) = rest.split_at_mut(w * rows);
                let mut stacks = Stacks {
                    fock: &mut target[3 * start * m2..3 * run.end * m2],
                    rhs_orbital: orbital,
                    rhs_ci: ci,
                    rhs_theta: theta_rows,
                    hamiltonian: &mut rest[..w * nr * nr],
                };
                walk.run(
                    manager,
                    (dims, bases),
                    held,
                    (&mut *sigma, sets),
                    run.clone(),
                    (
                        &s_x[3 * start * n2..3 * run.end * n2],
                        &h_x[3 * start * n2..3 * run.end * n2],
                    ),
                    m1,
                    &at,
                    &mut stacks,
                )?;
                start = run.end;
            }
        }
        for (f, minus) in into.fock.iter_mut().zip(h_fock.iter()) {
            *f -= minus;
        }
        let (plus, minus) = h_rdms[..2 * (a2 + a4)].split_at(a2 + a4);
        for (i, to) in into
            .gamma
            .iter_mut()
            .chain(into.gamma2.iter_mut())
            .enumerate()
        {
            *to = plus[i] - minus[i];
        }
        Ok(())
    }

    /// The doubles [`Self::transition`]'s vectors may take a sign:
    /// [`Spans::with_orbitals`]' when laid out, else [`Spans::with_z`]'s
    /// roots, else none.
    fn vectors_len(&self) -> usize {
        match (&self.orbitals, &self.z) {
            (Some(o), _) => o.vectors.len(),
            (None, Some(z)) => z.roots.len(),
            (None, None) => 0,
        }
    }
}

impl Tenants<'_> {
    /// L_xy's whole z part into `out`, `3 n_atom × 3 n_atom` at `x · 3
    /// n_atom + y`, hartree/bohr²: Z·∂²g/∂R∂R at the caller's multipliers z
    /// (one column in the operator's layout, on the host), the module's
    /// "L_xy's z part" taken with no base, so no right-hand side's
    /// densities. [`Self::z_c`]'s transition densities first, E_xy at them
    /// with no core weight (`exy`'s and `hessian_explicit`'s `build` at ω =
    /// 0, E_xy being affine in the densities at a fixed core, so E_xy(γ +
    /// γ_T, F + F_T) − E_xy(γ, F) exactly); then [`Self::z_o`] without a
    /// base, its one explicit pass the multipliers' own; then the host's
    /// one-electron, overlap and metric terms at the two's summed D^AO, W
    /// and W_PQ (`kinetic_hessian` and `potential_en_hessian` at the
    /// nuclei `charges`, `−overlap_hessian`, `metric_hessian`), and their
    /// pieces. At one root of weight 1 it is a one-root Lagrangian's L_AB
    /// (`docs/nevpt2_hessian.md`, "The Z terms"); at a state average's
    /// weights, (Z, {z_r}, Θ) with Θ at the pairs that rotate, as the
    /// operator lays them out. `point`, `active`, `(walk, sigma, sets)`,
    /// `(s_x, h_x)` and `(metric, m1)` are [`Self::z_c`]'s and
    /// [`Self::z_o`]'s; `connection` and `explicit` are laid out with their
    /// rotation for these orbitals and every atom. Its host ends are the
    /// [`Spans::with_lxy`]'s.
    ///
    /// # Errors
    /// The parts' (`Unsupported` for a basis past the derivative kernels,
    /// before anything is launched), an enqueue's and a read's.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_lxy`]. If the
    /// manager's state is held elsewhere: the caller did not declare the
    /// manager's lock. If an earlier read through the tenants failed,
    /// which took its host end with it.
    #[debug_requires(
        eq!(self.shape.n, dims.n_ao) && eq!(self.shape.q, dims.n_aux),
        "the spans were laid out for this manager"
    )]
    #[debug_requires(
        eq!(z.len(), self.shape.size) && eq!(point.weights.len(), self.shape.roots),
        "z is one column of the spans' layout, at the spans' roots"
    )]
    #[debug_requires(
        eq!(s_x.len(), 3 * bases.0.natoms() as usize * dims.n_ao * dims.n_ao)
            && eq!(h_x.len(), s_x.len())
            && eq!(charges.len(), bases.0.natoms() as usize),
        "S^x and h^x are every coordinate's AO blocks, a charge an atom"
    )]
    #[debug_requires(
        eq!(out.len(), 9 * bases.0.natoms() as usize * bases.0.natoms() as usize),
        "out is 3 n_atom × 3 n_atom"
    )]
    #[debug_requires(
        self.lxy
            .as_ref()
            .is_none_or(|l| l.n_atom == bases.0.natoms() as usize),
        "the spans' L_xy host ends are for every atom"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the manager's passes, the walk and the CI, the two parts, the integrals, the fit, the point, the active space, z and out"
    )]
    #[track_caller]
    #[expect(
        clippy::too_many_lines,
        reason = "the pieces of L_xy added into one matrix, each reusing the tenants of the piece before"
    )]
    pub fn lxy(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (walk, sigma, sets): (
            &mut derivative::Tenants<'_>,
            &mut Sigma<'_>,
            (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        ),
        (connection, explicit): (&mut exy::Tenants<'_>, &mut hessian_explicit::Tenants<'_>),
        (s_x, h_x, charges): (&[f64], &[f64], &[PointCharge]),
        fit: (Part<'_, f64>, Part<'_, f64>),
        point: &Point<'_>,
        active: (f64, &ActiveSpaceInto<'_>),
        z: &[f64],
        out: &mut [f64],
    ) -> Status {
        let Shape { n, m, nc, a, q, .. } = self.shape;
        let mut lxy = self
            .lxy
            .take()
            .expect("the spans were laid out with Spans::with_lxy");
        let n_atom = bases.0.natoms() as usize;
        let (n3, a2, a4, o) = (3 * n_atom, a * a, a.pow(4), nc + a);
        let (nn, n2) = (n3 * n3, n * n);
        let (gamma, rest) = lxy.host.split_at_mut(a2);
        let (gamma2, rest) = rest.split_at_mut(a4);
        let (fock, rest) = rest.split_at_mut(n3 * m * m);
        let (pieces_c, rest) = rest.split_at_mut(2 * (3 * nn + 2 * n2));
        let (explicit_c, _) = rest.split_at_mut(2 * (4 * nn + q * q));
        let (pieces_c, pieces_o) = pieces_c.split_at_mut(3 * nn + 2 * n2);
        let (explicit_c, explicit_o) = explicit_c.split_at_mut(4 * nn + q * q);
        let done = (|| -> Status {
            self.z_c(
                manager,
                (dims, bases),
                held,
                (&mut *walk, &mut *sigma, sets),
                (s_x, h_x),
                fit.1,
                point,
                active,
                z,
                Transition {
                    gamma: &mut *gamma,
                    gamma2: &mut *gamma2,
                    fock: &mut *fock,
                },
            )?;
            // E_xy at the transition densities, no core weight.
            connection.build(
                manager,
                (dims, bases.0),
                held,
                (point.c, m),
                (nc, a),
                (&*gamma, &*gamma2, 0.0),
                point.h,
                (s_x, &*fock),
                connection_into(pieces_c, nn, n2),
            )?;
            {
                let side = q * o * o;
                let zs = self
                    .z
                    .as_mut()
                    .expect("the spans were laid out with Spans::with_z");
                explicit.build(
                    manager,
                    (dims, bases),
                    held,
                    (point.c, m),
                    (nc, a),
                    (&*gamma, &*gamma2, 0.0),
                    fit,
                    (&mut zs.h_store[..side], &mut zs.h_partner[..side]),
                    explicit_into(explicit_c, nn, q * q),
                )?;
            }
            // z_o's pieces, its explicit pass the multipliers' own.
            self.z_o(
                manager,
                (dims, bases),
                held,
                (&mut *walk, &mut *connection, &mut *explicit),
                (s_x, h_x),
                fit,
                point,
                z,
                None,
                (
                    connection_into(pieces_o, nn, n2),
                    explicit_into(explicit_o, nn, q * q),
                ),
            )
        })();
        if done.is_ok() {
            for (to, from) in pieces_c
                .iter_mut()
                .zip(&*pieces_o)
                .chain(explicit_c.iter_mut().zip(&*explicit_o))
            {
                *to += from;
            }
            let (terms, ao) = pieces_c.split_at(3 * nn);
            let (density, weight) = ao.split_at(n2);
            let (blocks, w) = explicit_c.split_at(4 * nn);
            let host = [
                kinetic_hessian(bases.0, density),
                potential_en_hessian(bases.0, charges, density),
                overlap_hessian(bases.0, weight)
                    .into_iter()
                    .map(|x| -x)
                    .collect(),
                metric_hessian(bases.1, w),
            ];
            for (i, to) in out.iter_mut().enumerate() {
                *to = (0..3).map(|k| terms[k * nn + i]).sum::<f64>()
                    + (0..4).map(|k| blocks[k * nn + i]).sum::<f64>()
                    + host.iter().map(|h| h[i]).sum::<f64>();
            }
        }
        self.lxy = Some(lxy);
        done
    }
}

impl Tenants<'_> {
    /// The Z terms at the caller's multipliers z (one column in the
    /// operator's layout, on the host) over the caller's `columns` x^A
    /// into `out`, `3 n_atom × 3 n_atom` at `x · 3 n_atom + y`,
    /// hartree/bohr² (`docs/nevpt2_hessian.md`, "The Z terms"): L_AB by
    /// [`Self::lxy`], then I^x z by [`Self::lxl`] against x^y and x^x, and
    /// x^xᵀ T(·, ·, z) x^y by `op`'s [`ThirdDerivative::apply`], `op` the
    /// operator built at z. At a NEVPT2 cubic's first-order multipliers
    /// (Z, z)^C it is λ^C·D_AB g_cas along (κ_nr, c)
    /// (the NEVPT2 cubic's `multiplier_z`). The rest of
    /// the arguments are [`Self::lxy`]'s and [`Self::lxl`]'s.
    ///
    /// # Errors
    /// [`Self::lxy`]'s and [`Self::lxl`]'s, the operator's, an upload's and
    /// a read's.
    ///
    /// # Panics
    /// If the spans were laid out without [`Spans::with_terms`]. If an
    /// earlier read through the tenants failed, which took its host end
    /// with it. [`Self::lxy`]'s.
    #[debug_requires(
        eq!(columns.size(), self.shape.size) && eq!(op.size(), self.shape.size),
        "the columns and the operator are in the spans' layout"
    )]
    #[debug_requires(
        eq!(columns.orbital.len(), 3 * bases.0.natoms() as usize * columns.count),
        "a column a coordinate"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "lxy's and lxl's: the manager's passes, the walk and the CI, the parts, the operator, the integrals, the fit, the point, the active space, the columns, z and out"
    )]
    #[track_caller]
    pub fn z_terms(
        &mut self,
        manager: &EriManager,
        (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
        held: &mut Held<'_>,
        (walk, sigma, sets): (
            &mut derivative::Tenants<'_>,
            &mut Sigma<'_>,
            (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        ),
        (connection, explicit): (&mut exy::Tenants<'_>, &mut hessian_explicit::Tenants<'_>),
        op: &mut ThirdDerivative<'_, '_>,
        (s_x, h_x, charges): (&[f64], &[f64], &[PointCharge]),
        fit: (Part<'_, f64>, Part<'_, f64>),
        point: &Point<'_>,
        active: (f64, &ActiveSpaceInto<'_>),
        (columns, z): (&Columns<'_>, &[f64]),
        out: &mut [f64],
    ) -> Status {
        let size = self.shape.size;
        let x = 3 * bases.0.natoms() as usize;
        let len = x * size;
        let terms = self
            .terms
            .as_mut()
            .expect("the spans were laid out with Spans::with_terms");
        let mut io = home(&mut terms.h_io, "the columns'");
        for i in 0..x {
            columns.pack(i, &mut io[i * size..(i + 1) * size]);
        }
        let stream = held.gpu(GPU0).stream();
        let io = turn_read!(stream.upload(&mut part_mut(&mut terms.v, 0, len), io)?)?;
        op.apply(
            held,
            x,
            &part(&terms.v, 0, len),
            &mut part_mut(&mut terms.y, 0, len),
        )?;
        let y = turn_read!(
            held.gpu(GPU0)
                .stream()
                .download(io, &part(&terms.y, 0, len))?
        )?;
        let mut lxl = home(&mut terms.h_lxl, "I^x z's");
        let done = self
            .lxl(
                manager,
                (dims, bases),
                held,
                (&mut *walk, &mut *op),
                (s_x, h_x),
                fit.1,
                point.c,
                None,
                &mut lxl[..len],
            )
            .and_then(|()| {
                self.lxy(
                    manager,
                    (dims, bases),
                    held,
                    (walk, sigma, sets),
                    (connection, explicit),
                    (s_x, h_x, charges),
                    fit,
                    point,
                    active,
                    z,
                    out,
                )
            });
        if done.is_ok() {
            for i in 0..x {
                for j in 0..x {
                    let (lxl_i, lxl_j) = (&lxl[i * size..][..size], &lxl[j * size..][..size]);
                    out[i * x + j] += columns.dot(j, lxl_i)
                        + columns.dot(i, lxl_j)
                        + columns.dot(i, &y[j * size..][..size]);
                }
            }
        }
        if let Some(terms) = self.terms.as_mut() {
            terms.h_lxl = Some(lxl);
            terms.h_io = Some(y);
        }
        done
    }
}

/// `exy`'s five pieces over `buf`: three `nn` blocks, then two of `n2`.
fn connection_into(buf: &mut [f64], nn: usize, n2: usize) -> Connection<'_> {
    let (second, rest) = buf.split_at_mut(nn);
    let (fock, rest) = rest.split_at_mut(nn);
    let (twice, rest) = rest.split_at_mut(nn);
    let (density, weight) = rest.split_at_mut(n2);
    Connection {
        second,
        fock,
        twice,
        density,
        weight,
    }
}

/// `hessian_explicit`'s five pieces over `buf`: four `nn` blocks, then W's
/// `q2`.
fn explicit_into(buf: &mut [f64], nn: usize, q2: usize) -> Pieces<'_> {
    let (three_center, rest) = buf.split_at_mut(nn);
    let (cross_coulomb, rest) = rest.split_at_mut(nn);
    let (cross_exchange, rest) = rest.split_at_mut(nn);
    let (cross_active, w) = rest.split_at_mut(nn);
    Pieces {
        three_center,
        cross_coulomb,
        cross_exchange,
        cross_active,
        w: &mut w[..q2],
    }
}
