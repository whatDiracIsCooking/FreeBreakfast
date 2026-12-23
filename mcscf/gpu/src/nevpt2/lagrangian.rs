//! The single-state NEVPT2 Lagrangian of a one-root DF-CASSCF and its
//! Z-vector (`docs/nevpt2_gradient.md`, "The single-state Lagrangian",
//! "The Z-vector's right-hand sides"): the port of the Lagrangian half of
//! `cpp-final:src/nevpt2/gradient/lagrangian.cpp`'s `lagrangian_gradient`,
//! as `sc_gradient` and `pc_gradient` call it, up to the gate (its README's
//! "The nuclear gradient", "The Z-vector's floor", "PC-NEVPT2").
//!
//! ```text
//! L = E_cas + E_corr + Z · g_orb + z · g_ci + ⟨z^c, f⟩        g_ci = 2 (H₀ − E) c
//! ```
//!
//! [`Tenants::lagrangian`] runs, on gpu0, one code path for SC and PC, the
//! class walk the caller's (SC's
//! [`class_energies_adjoint`](super::sc_adjoint::class_energies_adjoint), or
//! PC's through [`super::pc_adjoint`]):
//!
//! 1. **E_corr backwards**, [`sc_adjoint`](super::adjoint::sc_adjoint) over the walk: h̄, Λ and y, raw,
//!    and ε.
//! 2. **A^corr**, [`orbital_source`] over E_corr's h̄ and Λ, and **z^c**,
//!    [`zc::multipliers`] of A^corr and ε.
//! 3. **Φ = ⟨z^c, f⟩ backwards**, [`zc::adjoint_batched`] at the root's weight 1,
//!    added onto E_corr's h̄, Λ and y: corr + Φ field by field.
//! 4. **X and A of E_corr + Φ**, [`orbital_source`] over the sums.
//! 5. **The right-hand sides** in the energy's rows: over the packed pairs
//!    `b_o = g + pack(A)`, g the CASSCF's own orbital gradient (below its
//!    convergence, kept), and the root's CI rows `b_c = Q (y + y^c)`,
//!    `Q = 1 − c cᵀ`; no rotation rows at one root.
//! 6. **The Z-vector**, [`BlockTenants::solve`] at one column on the
//!    caller's H̃ ([`RelaxedHessian`]), to `[casscf] response_tolerance`;
//!    its unreduced residual held to that tolerance. (Z, z) come back in
//!    the solve's coordinates, z unweighted in PySCF's `gen_g_hop`'s,
//!    which is what `fb_mcscf::gradient`'s Lagrangian takes.
//!
//! 7. **The gate** ([`Tenants::gate`]): X^L's antisymmetric part block by
//!    block, refused past 1e-8 (the module's "The symmetry gate").
//!
//! The caller's h̄, Λ and X are left the sums' (the extra MO adjoint of the
//! derivative pass, `docs/nevpt2_gradient.md`, "The derivative pass"); A and
//! y + y^c stay in the tenants ([`Tenants::a`], [`Tenants::y`]).
//!
//! **Its scratch is the caller's step scratch**: laid out by [`Spans::new`]
//! (B whole on gpu0 or on its host end) or [`Spans::streamed`] (B on its
//! host end, B_cv, B_vc and B_cc never on gpu0, the rows forms') in
//! `mem_budget` and carved once a body ([`Spans::carve`]). It holds the
//! builders' arrays and their bars, y, A, z^c, 𝒲, the packed A, one
//! scratch the walk, the orbital source, Φ's adjoint and the gate's Fock
//! builds reuse in turn, Φ's
//! own sigma tables (H̃ holds the caller's two), the block solve's tenants
//! at one column, and a host end. H̃ and its tenants are the caller's, built
//! at the root's RDMs as `casscf_response` builds them.
//!
//! # The QD Lagrangian in the W form
//!
//! [`Tenants::qd_lagrangian`] is the same at a caller's symmetric W over a
//! state average's roots (`docs/nevpt2_gradient.md`, "The QD functional
//! and its Lagrangian", "The Z-vector's right-hand sides"; `nevpt2.tex`
//! eq. `qdL`):
//!
//! ```text
//! L = E[W] + Z · g_SA + Σ_r 2 w_r z_r · (H − E_r) c_r
//!     + Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr) ⟨c_s|H|c_r⟩ + ⟨z^c, f^SA⟩
//! ```
//!
//! 1. **W refused or taken** ([`Tenants::qd_lagrangian`]'s errors): ω =
//!    tr W, the mix ρ = diag W.
//! 2. **E\[W\] backwards**, `qd_adjoint` over the caller's QD walk at W: h̄,
//!    Λ, every root's raw ȳ_r, and ε_SA. [`Tenants::qd_backwards_rows`]
//!    runs it once over two W, one walk, and [`Tenants::qd_rest_rows`]
//!    each one's steps 3 to 7 after it.
//! 3. **z^c** over A^corr and ε_SA, and **Φ^SA**'s adjoint at the weights,
//!    added field by field; X and A over the sums.
//! 4. **τ and ζ**: the overlaps `M_ij = c_i · ȳ_j` (one gemm), τ_sr =
//!    c_s · ȳ_r − c_r · ȳ_s every pair, ζ_sr = −τ_sr / (E_s − E_r) at a pair
//!    of equal weights (0 at a rotating one), `fb_mcscf::gradient`'s
//!    `root_pairs` split.
//! 5. **The right-hand sides**, the energy's rows: b_o = pack(A) +
//!    g^ρ + Σ ζ_sr g^(sr), one [`fock::build`] at γ_ρ + Σ ζ_sr γ^(sr) (the pairs'
//!    symmetrized transition RDMs, ¼ (γ(c_r + c_s) − γ(c_r − c_s)), Γ alike),
//!    the Fock's gradient affine in the RDMs, so its core part is taken
//!    ω times by subtracting (1 − ω) times the gradient at zero RDMs;
//!    b_c,r = Q ȳ_r, Q = 1 − Σ_s c_s c_sᵀ, every root; b_Θ,sr = τ_sr on
//!    each rotating pair, in [`rotating_pairs`]' order. A caller's extra
//!    orbital right-hand side e at a scale s joins last, b_o += s e: the
//!    **folded solve** (`docs/nevpt2_gradient.md`, "The coupling").
//! 6. **The Z-vector**, [`BlockTenants::solve`] at one column on the
//!    caller's H̃ at the weights, its unreduced residual held to the
//!    tolerance: (Z, z, Θ) in the solve's coordinates, folded the sum of
//!    the functional's and s times e's, the solve being linear. Tenants
//!    laid out with `coupled` ([`Spans::qd`]) take
//!    [`coupled::Tenants::solve`] at one column instead, diag(H₀) its CI
//!    rows' preconditioner, the same multipliers by another route; it
//!    takes no rotation rows, dynamic weights or start.
//! 7. **The gate** (the module's "The symmetry gate") at the mix's and
//!    ζ's RDMs plus z's transition RDMs at the weights, Θ folded into z
//!    (z_r += Θ_sr c_s, z_s −= Θ_sr c_r), its core ω times, A^Z at the
//!    weighted RDMs; its residues are [`QdLagrangian::asymmetry`]. A
//!    folded solve skips it: its (Z, z, Θ) are not this Lagrangian's.
//!
//! # Dynamic weights
//!
//! [`Tenants::qd_lagrangian_dynamic`] is the W form at a dynamically
//! weighted average (`docs/nevpt2_gradient.md`, "Dynamic weights"), the
//! weights the converged w(E) and W′ = ∂w/∂E at the roots' energies
//! ([`DynamicWeights::jacobian`](crate::dynamic_weights::DynamicWeights::jacobian)).
//! Its steps are the fixed-weight ones at those weights, with three more:
//!
//! - **q** after step 4: p_r = ∂(E\[W\] + Φ^SA)/∂w_r = ⟨γ̄_SA, γ_r⟩ +
//!   ⟨𝒲, γ_r⟩, `qd_adjoint`'s weight bars and Φ's off ⟨c_r, y^c_r⟩ =
//!   2 w_r ⟨𝒲, γ_r⟩ (the roots' overlaps with ȳ before and after
//!   [`zc::adjoint_batched`] adds y^c), then **q = W′ᵀ p**. Σ_s q_s E_s joins the
//!   functional: b_o's CAS part is taken at the mix ρ + q, g^ρ + Σ_s q_s
//!   g_s since q sums to 0 and the core is ω's. The CI and rotation rows
//!   and z^c are the fixed-weight ones. A folded solve's s e takes no q.
//! - **The solve** in the gradient's orientation,
//!   [`BlockTenants::solve_transposed`] over the caller's G and the roots'
//!   Z-vectors: `(J + G W′ᵀ Gᵀ) z = −b̃`.
//! - **u = W′ᵀ a**, a = Gᵀ Z (one gemv), and the mix **ρ + q + u**, which
//!   the gate is taken at and the derivative pass takes. q and u each sum
//!   to 0, so the mix sums to tr W. u is linear in Z, so a folded solve's
//!   is the functional's plus s times e's.
//!
//! With W′ = 0 every step is the fixed weights'.
//!
//! **The state form** is [`state`]'s W. H_eff is the functional's own:
//! [`Tenants::qd_forward`] runs E\[W\]'s builders and the caller's forward
//! QD walk on the same tenants first (`cpp-final`'s `qd_sc_lagrangian`,
//! its step 1).
//!
//! At one root of weight 1 and W = \[1\] it is [`Tenants::lagrangian`]'s
//! arithmetic: `qd_adjoint` is `sc_adjoint`'s, no pair, and g^ρ the
//! CASSCF's own gradient.
//!
//! # The symmetry gate
//!
//! X^L's antisymmetric part (`docs/nevpt2_gradient.md`, "The symmetry
//! gate"), for p > q,
//!
//! ```text
//! A^L_pq = 2 (F − Fᵀ)_pq + 2 (F′ − F′ᵀ)_pq + A_pq + ½ [κ(Z), G]_pq
//! ```
//!
//! - **F** is the generalized Fock ([`fock::build`]) at the root's RDMs
//!   plus z's transition RDMs, γ + ½ (γ(c + z) − γ(c − z)) and Γ alike,
//!   which `rdm12`'s being quadratic makes ⟨z∣E∣c⟩ + ⟨c∣E∣z⟩ exactly: E_cas's
//!   and z · g_ci's terms.
//! - **F′** is the derivative of the root's own F along C (1 + ε κ(Z)), κ(Z)
//!   unpacked over the non-redundant pairs: Z · g_orb's term, by the
//!   orbital Hessian's symmetry at a stationary point, by the page's
//!   stencil. Each point is `EriManager::active_space` and [`fock::build`]
//!   at the moved C.
//! - **A** is the summed E_corr + Φ's.
//! - **½ [κ(Z), G]**, on the non-redundant pairs alone, is the frame
//!   term, G = 2 (F − Fᵀ) at the weighted RDMs at C, the orbital gradient
//!   H̃ is the Hessian of. F′ is the gradient's derivative in the moved
//!   frame, J Z; the Z-vector solves the symmetric H̃ on the non-redundant
//!   pairs, and the two differ there by
//!   exactly this term, `exp(εκ) exp(λ) = exp(εκ + λ + ½ ε [κ, λ] + …)`.
//!   It is first order in G, so it vanishes only at a stationary point:
//!   at the CASSCF's own |g| under its `conv_tol_grad` it is bounded by
//!   ‖κ(Z)‖_F ‖G‖_F, 1e-8 at |g| 1e-8 and |Z| of order 1, and so of the
//!   bar itself (9.2e-9 on the virtual–core block at |g_SA| 1.8e-8
//!   and max |Z| 12, a coupling's). Added, the blocks fall to the solve's
//!   own residues (5.0e-12 there, 2.2e-11 at most over the water's eight
//!   gates). On the redundant blocks no multiplier is solved with H̃:
//!   their identities, z^c's and the gauge one, hold in the moved frame,
//!   and F′ alone is theirs.
//!
//! Each of the six blocks, core–core, active–active, virtual–virtual,
//! active–core, virtual–core and virtual–active in that order, reports its
//! largest |A^L_pq|; **a block past 1e-8 is refused**, `Numerical`, naming
//! it, the first in that order.
//!
//! **The gate is off** in a layout laid without it ([`Spans::streamed`]'s
//! `gate`, `[nevpt2_response] symmetry_gate`): no block is checked, each
//! Lagrangian reports six zeros, [`Tenants::gate`] returns them at once,
//! and [`Spans::carve`] warns once. The layout then plans none of the
//! gate's own tenants: of the QD layout it keeps those ρ's orbital
//! gradient shares, the RDM sums and a Fock build.
//!
//! **A folded solve skips the gate** (the W form's step 5): the gate
//! checks one Lagrangian's stationarity from its own A and multipliers,
//! and the folded multipliers are another functional's too. Its six
//! blocks are zeros, the first folded solve of the tenants warns, and its
//! non-redundant block, the Z-vector's residual, is still held (step 6).
//!
//! The bar is the residues' own, with no term in the point's gradient
//! left: the Z-vector's unreduced residual under `response_tolerance`
//! (1e-10) through H̃'s rows, z^c's division to round-off, and F′'s
//! stencil rounding, ε |F| Σ |w_k| / (12 s) ≈ 1.5 ε |F| max |Z| / 0.1, under
//! 1e-11 at |F| 40 hartree and max |Z| 10. The water's gates sit at
//! 2.2e-11 and under, more than two decades inside it.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm::{self, Parity};
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};
use fb_recipes::einsum::{Block, permute};

use super::adjoint::{
    BAt, BMo, Built, Functional, LambdaAt, WalkOnto, lent, orbital_source, other_target, reverse,
    sc_adjoint_streamed, source,
};
use super::integrals::{BHost, Streamed, StreamedBars};
use super::qd_adjoint::{self, Handoff, QdAdjoint, QdBuilt, SeedHandoff, Seeded};
use super::sc::{ClassEnergies, EnergyInputs};
use super::sc_adjoint::EnergyBars;
use super::zc;
use crate::coupled;
use crate::fock::{self, Matrices};
use crate::gradient::split_pairs;
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::{RelaxedHessian, ResponseCounts};
use crate::zvector::{
    BlockSpans, BlockTenants, Dynamic, Lambda, ROTATION_WEIGHT_TOLERANCE, rotating_pairs,
};
use crate::{OP_N, OP_T, home};

/// The GPU the Lagrangian runs on: the privileged one.
const GPU0: usize = 0;

/// What one Z-vector cost H̃'s CI response, at info: its column's
/// products, every column of H̃ the solve applied (the probe's among
/// them), and the response's block solves, sweeps and sigmas over them,
/// the difference of `relaxed`'s counts `before` and `after` the solve.
fn log_zvector(what: &str, products: usize, before: ResponseCounts, after: ResponseCounts) {
    let solves = after.solves - before.solves;
    let sweeps = after.sweeps - before.sweeps;
    #[allow(clippy::cast_precision_loss, reason = "counts")]
    let mean = sweeps as f64 / solves.max(1) as f64;
    log::info!(
        "{what}: the Z-vector: {products} products, {} columns of H̃; CI response: solves {solves}  \
         sweeps {sweeps} (mean {mean:.1}, most {})  sigmas {} in the solves + {} for H'c",
        after.columns - before.columns,
        after.most_sweeps,
        after.solve_sigmas - before.solve_sigmas,
        after.derivative_sigmas - before.derivative_sigmas,
    );
}

/// Past this a block of X^L's antisymmetric part is refused: the Z-vector's
/// 1e-10 through ‖∂g‖, z^c's division to round-off, the CI response's
/// tolerance times y, the stencil's rounding (`cpp-final`'s
/// `kAsymmetryTolerance`); the frame term taken out exactly, nothing of the
/// point's own gradient (the module's "The symmetry gate").
const ASYMMETRY: f64 = 1e-8;
/// W's symmetry, and its trace's distance from 1 or 0, is held to this.
const W_SYMMETRY: f64 = 1e-12;
/// The five-point stencil's offsets and weights, d/dε F = Σ_k w_k F(o_k s)
/// / (12 s), exact for a polynomial of degree 4.
const STENCIL: [(f64, f64); 4] = [(-2.0, 1.0), (-1.0, -8.0), (1.0, 8.0), (2.0, -1.0)];
/// The stencil's step: max |s κ| this.
const REACH: f64 = 0.1;
/// The gate's six blocks, (rows, columns) of the spaces 0 core, 1 active
/// and 2 virtual, and their names.
const BLOCKS: [(usize, usize, &str); 6] = [
    (0, 0, "core–core"),
    (1, 1, "active–active"),
    (2, 2, "virtual–virtual"),
    (1, 0, "active–core"),
    (2, 0, "virtual–core"),
    (2, 1, "virtual–active"),
];

/// What [`Tenants::lagrangian`] returns beside the sums it leaves.
#[derive(Clone, Debug)]
pub struct Lagrangian {
    /// The walk's class energies.
    pub energies: ClassEnergies,
    /// ε over every orbital, the builders'.
    pub epsilon: Vec<f64>,
    /// max |z^c| and the smallest inactive gap.
    pub multipliers: zc::Multipliers,
    /// Φ = ⟨z^c, f⟩ at the point.
    pub phi: f64,
    /// The products of H̃ the solve took.
    pub products: usize,
    /// Its unreduced residual, at or under the tolerance.
    pub residual: f64,
    /// The gate's largest |A^L_pq| a block: core–core, active–active,
    /// virtual–virtual, active–core, virtual–core and virtual–active;
    /// zeros with the gate off.
    pub asymmetry: [f64; 6],
}

/// What [`Tenants::qd_lagrangian`] returns beside the sums and the
/// multipliers it leaves.
#[derive(Clone, Debug)]
pub struct QdLagrangian<T> {
    /// The QD walk's, as `qd_adjoint` returns it.
    pub walked: T,
    /// ε_SA over every orbital.
    pub epsilon: Vec<f64>,
    /// The mix the derivative pass takes, at ω: ρ = diag W, plus q + u
    /// with dynamic weights.
    pub mix: Vec<f64>,
    /// p_r = ∂(E\[W\] + Φ^SA)/∂w_r = ⟨γ̄_SA + 𝒲, γ_r⟩, the explicit
    /// derivative in each root's weight.
    pub p: Vec<f64>,
    /// a = Gᵀ Z, the solve's Z against each root's orbital gradient;
    /// empty at fixed weights.
    pub a: Vec<f64>,
    /// q = W′ᵀ p, the explicit weights' share of the mix, summing to 0;
    /// zero at fixed weights.
    pub q: Vec<f64>,
    /// u = W′ᵀ Gᵀ Z, the CASSCF condition's share of the mix, summing to
    /// 0; zero at fixed weights.
    pub u: Vec<f64>,
    /// ω = tr W, 1 or 0: the core's weight in the mix.
    pub omega: f64,
    /// max |z^c| and the smallest inactive gap.
    pub multipliers: zc::Multipliers,
    /// Φ^SA = ⟨z^c, f^SA⟩ at the point.
    pub phi: f64,
    /// The products of H̃ the solve took.
    pub products: usize,
    /// Its unreduced residual, at or under the tolerance.
    pub residual: f64,
    /// The gate's largest |A^L_pq| a block, [`Lagrangian::asymmetry`]'s
    /// order.
    pub asymmetry: [f64; 6],
    /// Under the uniform perturber space at a state's W, max |τ_sr| over
    /// the equal-weight pairs, which take no multiplier of their own, of
    /// the largest |ȳ| element; 0 otherwise, a coupling's W^PQ among them.
    pub tau: f64,
}

/// The Lagrangian's tenants of the caller's scratch: the one layout
/// `mem_budget` declares and the body carves ([`Spans::carve`]).
pub struct Spans {
    f: Functional,
    roots: usize,
    seeds: usize,
    dim: usize,
    count: usize,
    /// The roots' overlaps M = Cᵀ ȳ, the QD layout's alone.
    overlaps: Option<Span<f64>>,
    arrays: Span<f64>,
    bars: Span<f64>,
    y: Span<f64>,
    a: Span<f64>,
    z: Span<f64>,
    w_act: Span<f64>,
    packed: Span<f64>,
    /// The second seed's h̄ until its rest, [`Spans::streamed`]' at two.
    h_held: Option<Span<f64>>,
    scratch: Span<f64>,
    /// What `scratch` is the most of, [`Spans::parts`]' last five.
    users: [usize; 5],
    sigma: SigmaSpans,
    block: BlockSpans,
    /// The coupled solve's tenants at one column and diag(H₀)'s on gpu0,
    /// [`Spans::qd`]'s and [`Spans::streamed`]'s with `coupled`.
    coupled: Option<(coupled::Spans, Span<f64>)>,
    host: Span<f64>,
    work: Span<f64>,
    /// Whether the gate is checked ([`Spans::streamed`]'s `gate`).
    gated: bool,
    /// The gate's tenants; none of a single state's layout without it.
    gate: Option<GateSpans>,
    /// The streamed walk's four stage slots on gpu0 and their two pinned
    /// ends, [`Spans::streamed`]' alone.
    stage: Option<(Span<f64>, [Span<f64>; 2])>,
}

/// The gate's tenants (the module's "The symmetry gate"): on gpu0 Z and z,
/// the shifted root, κ and the moved C, the root's RDMs, the Lagrangian's
/// and one more pair, `rdm12`'s scratch, and a Fock build's matrices and
/// active-space scratch (none in the streamed layout, whose caller lends
/// its own, [`Spans::carve_lent`]), its integrals and [`fock::build`]'s
/// scratch in the front of the Lagrangian's one scratch ([`fock_at_len`]);
/// pinned the
/// active space's slab, a host end, and F, F′, one point's F and A on the
/// host.
struct GateSpans {
    device: [Span<f64>; 12],
    matrices: [Span<f64>; 4],
    active: Option<ActiveSpaceScratch<Span<f64>>>,
    slab: Span<f64>,
    end: Span<f64>,
    host: Span<f64>,
}

/// [`GateSpans`] carved.
struct Gate<'a> {
    device: [DeviceScratch<'a, f64>; 12],
    fock: FockAt<'a>,
    host: PinnedScratch<'a, f64>,
}

/// The tenants of one generalized Fock at given orbitals and RDMs:
/// [`fock::build`]'s matrices, the active space's scratch (the layout's
/// own, or the caller's lent) and slab, and the gate's host end; the
/// active-space integrals and [`fock::build`]'s
/// scratch are the front of the Lagrangian's one scratch, lent to each
/// [`FockAt::run`].
struct FockAt<'a> {
    matrices: [DeviceScratch<'a, f64>; 4],
    active: ActiveSpaceScratch<DeviceScratch<'a, f64>>,
    slab: PinnedScratch<'a, f64>,
    end: Option<PinnedScratch<'a, f64>>,
}

/// Where the gate reads A from.
enum Source<'s> {
    Host(&'s [f64]),
    Device(Part<'s, f64>),
}

/// The streamed walk's four stage slots on gpu0, the source's two then
/// the bars' two, and their two pinned ends, the source's then the bars'.
struct Stage<'a> {
    slots: DeviceScratch<'a, f64>,
    ends: [Option<PinnedScratch<'a, f64>>; 2],
}

/// The Lagrangian's tenants carved from a lease for one body
/// ([`Spans::carve`]).
pub struct Tenants<'a> {
    f: Functional,
    roots: usize,
    /// The seeds E\[W\] backwards takes at once ([`Spans::streamed`]'s), a
    /// set of bars and a ȳ each.
    seeds: usize,
    dim: usize,
    count: usize,
    overlaps: Option<DeviceScratch<'a, f64>>,
    arrays: DeviceScratch<'a, f64>,
    bars: DeviceScratch<'a, f64>,
    y: DeviceScratch<'a, f64>,
    a: DeviceScratch<'a, f64>,
    z: DeviceScratch<'a, f64>,
    w_act: DeviceScratch<'a, f64>,
    packed: DeviceScratch<'a, f64>,
    /// The second seed's h̄ from [`Self::qd_backwards_rows`] until its
    /// [`Self::qd_rest_rows`], [`Spans::streamed`]' at two seeds.
    h_held: Option<DeviceScratch<'a, f64>>,
    scratch: DeviceScratch<'a, f64>,
    sigma: Sigma<'a>,
    block: BlockTenants<'a>,
    /// [`Spans`]' `coupled`, carved: step 6 takes the coupled solve.
    coupled: Option<(coupled::Tenants<'a>, DeviceScratch<'a, f64>)>,
    host: Option<PinnedScratch<'a, f64>>,
    work: PinnedScratch<'a, f64>,
    /// [`Spans`]' `gated`.
    gated: bool,
    /// Whether a folded solve has said it skips the gate.
    folded: bool,
    gate: Option<Gate<'a>>,
    /// The streamed walk's stage slots and their host ends, the streamed
    /// layout's alone.
    stage: Option<Stage<'a>>,
    /// What the last QD forward left in `arrays`, until a QD Lagrangian
    /// reads it (unless held, [`Tenants::hold_forward`]) or another build
    /// writes them.
    forward: Option<Forward>,
    /// A control for the steps' tests, false when carved: true takes
    /// W′ = 0 in [`Tenants::qd_lagrangian_dynamic`], q and u zero and the
    /// Z-vector the fixed-weight solve's (no `Dynamic` term in H̃; p and a
    /// still reported), the fixed-weight Lagrangian at the converged
    /// weights, which misses a dynamically weighted reference
    /// (`docs/nevpt2_gradient.md`, "The bars"); its gate's blocks are
    /// returned, not refused.
    #[doc(hidden)]
    pub without_q_and_u: bool,
}

impl Spans {
    /// The single-state Lagrangian's tenants after what `device` and
    /// `pinned` already hold, for the functional `f` over the strings
    /// `alpha` and `beta`, the manager's `dims`, and a class walk taking
    /// `walk`'s `(device, pinned)` doubles; at `roots` past 1 the QD
    /// layout, [`Self::qd`]'s. On gpu0: the builders' arrays and their bars
    /// ([`Functional::arrays_len`] each), y (the CI dimension), A, z^c
    /// (`n_mo²` each), 𝒲 (`n_act²`), the packed pairs, one scratch the most
    /// of [`Functional::adjoint_scratch`]'s, unfolded as the Hessian's builders over it
    /// declare no parity, beside the walk's,
    /// [`Functional::source_scratch`]'s, [`zc::adjoint_batched_scratch`]'s and,
    /// where the gate's tenants are laid, its Fock builds' (the active-space
    /// integrals at the moved C and [`fock::build`]'s scratch), Φ's
    /// sigma tables, and [`BlockSpans::new`]'s at one root and one column.
    /// Pinned: a host end the most of theirs and of A's and y's reads, and
    /// a host work the more of Φ's and the right-hand sides'. Then the
    /// gate's: on gpu0 Z, z and the shifted root, κ (`n_mo²`), the moved C
    /// (`n_ao n_mo`), three pairs of RDMs (`n_act²` and `n_act⁴`),
    /// `rdm12`'s scratch, [`fock::build`]'s matrices and
    /// `EriManager::active_space_scratch`'s;
    /// pinned the active space's slab (`n_aux n_act n_mo`), a host end and
    /// four `n_mo²` host arrays.
    ///
    /// # Errors
    /// `InvalidConfig` for an einsum or its adjoint the lowering refuses,
    /// or orbitals the pairs refuse; the sigma's layout's.
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        strings: (&StringSet, &StringSet),
        (dims, roots): (&EriDims, usize),
        walk: (usize, usize),
    ) -> Result<Spans> {
        Self::layout(
            device,
            pinned,
            f,
            (strings, Parity::None),
            (dims, roots),
            walk,
            (roots > 1, false, 1, true),
            false,
        )
    }

    /// The QD Lagrangian's tenants ([`Tenants::qd_lagrangian`]) over
    /// `roots`, one included, `walk` the most of the walks they will be
    /// handed, a QD walk's at `roots` or one root's: [`Self::new`]'s, the
    /// builders' arrays and bars and the scratch holding one root's layout
    /// and the QD one's ([`qd_adjoint::arrays_len`],
    /// [`qd_adjoint::adjoint_scratch`]), ȳ, Φ's scratch and the block solve
    /// over `roots`, the right-hand sides' host work every root's CI rows
    /// and two doubles a pair, and the roots' overlaps, `roots²`, last.
    /// With `coupled`, the Z-vector is the coupled solve's (the module's
    /// step 6): [`coupled::Spans::new`]'s at one column and diag(H₀) (the
    /// CI dimension) beside the block solve's.
    ///
    /// # Errors
    /// [`Self::new`]'s.
    pub fn qd(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        strings: (&StringSet, &StringSet),
        (dims, roots): (&EriDims, usize),
        walk: (usize, usize),
        coupled: bool,
    ) -> Result<Spans> {
        Self::layout(
            device,
            pinned,
            f,
            (strings, Parity::None),
            (dims, roots),
            walk,
            (true, false, 1, true),
            coupled,
        )
    }

    /// The tenants of the streamed forms, [`Tenants::lagrangian_rows`]',
    /// [`Tenants::qd_lagrangian_rows`]' and [`Tenants::qd_forward_rows`]'
    /// (`docs/nevpt2_gradient.md`, "What it holds"): [`Self::new`]'s, at
    /// `roots` past 1 [`Self::qd`]'s, with B_cv, B_vc and B_cc never on
    /// gpu0. The builders' arrays and bars are the streamed layout's
    /// ([`Functional::streamed_lens`], with QD
    /// [`qd_adjoint::streamed_lens`]), the adjoint's share of the scratch
    /// [`Functional::streamed_scratch`]'s (with QD
    /// [`qd_adjoint::streamed_scratch`]'s) at the `parity` the roots will
    /// declare to the builders, without Λ's device
    /// symmetrization copy, and the walk's stage is laid beside them: four
    /// slots of `fb_mcscf::nevpt2::integrals::streamed_scratch`'s doubles
    /// on gpu0 and two pinned, the walk's B_cv and B_vc coming up through
    /// the first two and the first end from B's host end, and its bars on
    /// them going down through the last two and the second onto Λ's host
    /// rows ([`StreamedBars`]). Over two `seeds`, the QD layout at once
    /// over both ([`Tenants::qd_backwards_rows`]): a set of bars
    /// and a ȳ a seed, the second's h̄ (`n_mo²`), slots of at least a row
    /// of B_cv's and B_vc's a seed, and the adjoint's share of the scratch
    /// [`qd_adjoint::streamed_scratch`]'s at `seeds`; `walk` is then the
    /// walk's at `seeds`. Without `gate` the symmetry gate is off (the
    /// module's "The symmetry gate") and its own tenants are not laid. The
    /// gate's active-space scratch is not laid either: the caller lends
    /// its own at the same shape, dead by then, at [`Self::carve_lent`].
    /// `coupled` at `roots` past 1 is [`Self::qd`]'s.
    ///
    /// # Errors
    /// [`Self::new`]'s.
    #[debug_requires(seeds == 1 || seeds == 2, "one seed or two, a state's and a coupling's")]
    #[allow(clippy::too_many_arguments, reason = "new's, the seeds and the solve")]
    pub fn streamed(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        (strings, parity): ((&StringSet, &StringSet), Parity),
        (dims, roots): (&EriDims, usize),
        walk: (usize, usize),
        (seeds, gate): (usize, bool),
        coupled: bool,
    ) -> Result<Spans> {
        Self::layout(
            device,
            pinned,
            f,
            (strings, parity),
            (dims, roots),
            walk,
            (roots > 1, true, seeds, gate),
            coupled,
        )
    }

    /// [`Self::new`]'s, [`Self::qd`]'s and [`Self::streamed`]'s layout, the
    /// QD tenants with `qd`, the streamed builders' with `streamed` at the
    /// roots' declared `parity`, a set of bars and a ȳ a seed of `seeds`,
    /// the gate's with `gate`, the coupled solve's with `coupled` and `qd`.
    #[allow(
        clippy::too_many_arguments,
        reason = "new's, the four switches and the solve"
    )]
    fn layout(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        ((alpha, beta), parity): ((&StringSet, &StringSet), Parity),
        (dims, roots): (&EriDims, usize),
        walk: (usize, usize),
        (qd, streamed, seeds, gate): (bool, bool, usize, bool),
        coupled: bool,
    ) -> Result<Spans> {
        let n_ao = dims.n_ao;
        let (m, act) = (f.n_mo(), f.counts.act);
        let dim = alpha.count() * beta.count();
        let count = Pairs::new(m, f.frozen + f.counts.core, act)?.count();
        let sigma = SigmaSpans::new(device, alpha, beta)?;
        let (sd, sp) = f.source_scratch(n_ao);
        let (zd, zp, zw) = zc::adjoint_batched_scratch(f, roots, &sigma);
        let ((ad, ap), (mut len, mut bars_len)) = match streamed {
            true => (f.streamed_scratch(dim, parity)?, f.streamed_lens()),
            false => (f.adjoint_scratch(dim)?, (f.arrays_len(), f.arrays_len())),
        };
        let (mut ad, mut ap) = (ad, ap);
        // Φ's host work, then the right-hand sides b_o and b_c.
        let mut work = zw.max(count + roots * dim);
        if qd {
            // The QD layout, which at one root is larger; b_Θ and τ.
            let pairs = roots * roots.saturating_sub(1) / 2;
            let ((qa, qb), (qd_d, qd_p)) = match streamed {
                true => (
                    qd_adjoint::streamed_lens(f, roots),
                    qd_adjoint::streamed_scratch(f, roots, seeds, (dim, parity), walk)?,
                ),
                false => (
                    qd_adjoint::arrays_len(f, roots),
                    qd_adjoint::adjoint_scratch(f, dim, walk)?,
                ),
            };
            (len, bars_len) = (len.max(qa), bars_len.max(qb));
            (ad, ap) = (ad.max(qd_d), ap.max(qd_p));
            work = work.max(count + roots * dim + 2 * pairs);
        }
        // The builders' batch of B's orbital rows from B's host end, in the
        // adjoint's share (the builders run inside it); its host end is
        // the source's batch's size, in `sp`.
        let ad = ad.max(f.b_rows());
        let gd = usize::from(gate || qd) * fock_at_len(f, n_ao);
        let scratch = ad.max(walk.0).max(sd).max(zd).max(gd);
        let host = [ap, walk.1, sp, zp, m * m, roots * dim, count, roots * roots]
            .into_iter()
            .max()
            .unwrap_or(1);
        Ok(Spans {
            f: *f,
            roots,
            seeds,
            dim,
            count,
            arrays: device.span(len),
            bars: device.span(seeds * bars_len),
            y: device.span(seeds * roots * dim),
            a: device.span(m * m),
            z: device.span(m * m),
            w_act: device.span(act * act),
            packed: device.span(count),
            h_held: (seeds > 1).then(|| device.span(m * m)),
            scratch: device.span(scratch),
            users: [ad, walk.0, sd, zd, gd],
            sigma,
            block: BlockSpans::new(device, pinned, (count, roots, dim), 1),
            coupled: (coupled && qd).then(|| {
                (
                    coupled::Spans::new(device, pinned, (count, roots, dim), 1),
                    device.span(dim),
                )
            }),
            host: pinned.span(host),
            work: pinned.span(work),
            gated: gate,
            gate: (gate || qd).then(|| {
                GateSpans::new(
                    device,
                    pinned,
                    f,
                    dims,
                    (dim, count),
                    (qd.then_some(roots), gate, streamed),
                )
            }),
            overlaps: qd.then(|| device.span(roots * roots)),
            stage: streamed.then(|| {
                // Each seed's bar sub-slot holds a row of B_cv's and B_vc's.
                let c = &f.counts;
                let row = seeds * c.aux * c.core.max(c.virt);
                let slot = super::integrals::streamed_scratch(c, f.tile_bytes).max(row);
                (
                    device.span(4 * slot),
                    [pinned.span(slot), pinned.span(slot)],
                )
            }),
        })
    }

    /// The device doubles of the layout's largest tenants, each named, for
    /// a breakdown of the caller's scratch: the builders' arrays and their
    /// bars (dm3's, f3ca's and f3ac's, `n_act⁶` each, among them), the
    /// streamed walk's stage slots ([`Self::streamed`]'s, else 0), then the
    /// five users of the one scratch, which is the most of them: the
    /// adjoint's ([`Functional::adjoint_scratch`]'s, with QD
    /// [`qd_adjoint::adjoint_scratch`]'s; streamed, their
    /// `streamed_scratch` twins'), the class walk's, the orbital source's,
    /// z^c's ([`zc::adjoint_batched_scratch`]'s) and the gate's Fock
    /// builds' (0 where its tenants are not laid).
    #[must_use]
    pub fn parts(&self) -> [(&'static str, usize); 8] {
        let [adjoint, walk, source, zc, gate] = self.users;
        [
            ("the builders' arrays", self.arrays.len()),
            ("their bars", self.bars.len()),
            (
                "the walk's stage",
                self.stage.as_ref().map_or(0, |s| s.0.len()),
            ),
            ("the adjoint's", adjoint),
            ("the walk's", walk),
            ("the source's", source),
            ("z^c's", zc),
            ("the gate's", gate),
        ]
    }

    /// The tenants carved from `scratch` on gpu0, once for the body; with
    /// the gate off, one `warn` line saying so.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run. If the layout is [`Self::streamed`]'s
    /// with the gate's tenants, whose active-space scratch is the caller's
    /// to lend ([`Self::carve_lent`]).
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        self.carved(scratch, None)
    }

    /// [`Self::carve`]'s, the gate's active-space scratch `active`, the
    /// caller's at the layout's `(n_ao, n_aux, n_mo, n_act)` and idle while
    /// a Lagrangian runs, in place of one of its own: [`Self::streamed`]'s,
    /// which lays none. A layout that lays its own keeps it.
    ///
    /// # Panics
    /// [`Self::carve`]'s, but for the lent scratch.
    #[must_use]
    pub fn carve_lent<'a>(
        self,
        scratch: &'a Lease<'_>,
        active: ActiveSpaceScratch<DeviceScratch<'a, f64>>,
    ) -> Tenants<'a> {
        self.carved(scratch, Some(active))
    }

    /// [`Self::carve`]'s and [`Self::carve_lent`]'s.
    fn carved<'a>(
        self,
        scratch: &'a Lease<'_>,
        lent: Option<ActiveSpaceScratch<DeviceScratch<'a, f64>>>,
    ) -> Tenants<'a> {
        if !self.gated {
            log::warn!(
                "nevpt2 Lagrangian: the symmetry gate is off ([nevpt2_response] symmetry_gate = \
                 false): X^L's symmetry is not checked"
            );
        }
        let dev = |span| scratch.device(GPU0, span);
        Tenants {
            f: self.f,
            roots: self.roots,
            seeds: self.seeds,
            dim: self.dim,
            count: self.count,
            overlaps: self.overlaps.map(dev),
            arrays: dev(self.arrays),
            bars: dev(self.bars),
            y: dev(self.y),
            a: dev(self.a),
            z: dev(self.z),
            w_act: dev(self.w_act),
            packed: dev(self.packed),
            h_held: self.h_held.map(dev),
            scratch: dev(self.scratch),
            sigma: self.sigma.carve(scratch, GPU0),
            block: self.block.carve(scratch),
            coupled: (self.coupled).map(|(spans, d)| (spans.carve(scratch), dev(d))),
            host: Some(scratch.pinned(GPU0, self.host)),
            work: scratch.pinned(GPU0, self.work),
            gated: self.gated,
            folded: false,
            gate: self.gate.map(|g| g.carve(scratch, lent)),
            stage: self.stage.map(|(slots, ends)| Stage {
                slots: dev(slots),
                ends: ends.map(|end| Some(scratch.pinned(GPU0, end))),
            }),
            without_q_and_u: false,
            forward: None,
        }
    }
}

/// A QD forward's build in the tenants' arrays ([`Tenants::qd_forward`]):
/// where its inputs lay, h, B, both string sets and the roots, each its
/// address and length, its weights, the ε_SA it came down with, and
/// whether the caller holds it ([`Tenants::hold_forward`]).
struct Forward {
    at: [(usize, usize); 5],
    weights: Vec<f64>,
    epsilon: Vec<f64>,
    held: bool,
}

/// Where a QD build's inputs lie, [`Forward::at`]'s.
fn inputs_at(
    (h_mo, b_mo): (Part<'_, f64>, BMo<'_>),
    strings: (&DeviceStringSet, &DeviceStringSet),
    roots: Part<'_, f64>,
) -> [(usize, usize); 5] {
    let b = match b_mo {
        BMo::Device(b) => b.as_ptr().addr(),
        BMo::Host(b) => b.as_ptr().addr(),
    };
    [
        (h_mo.as_ptr().addr(), h_mo.len()),
        (b, b_mo.len()),
        (std::ptr::from_ref(strings.0).addr(), 0),
        (std::ptr::from_ref(strings.1).addr(), 0),
        (roots.as_ptr().addr(), roots.len()),
    ]
}

impl<'a> Tenants<'a> {
    /// A of E_corr + Φ, `n_mo²` column-major on gpu0, A_pq at
    /// `p + n_mo q`, after [`Self::lagrangian`].
    #[must_use]
    pub fn a(&self) -> Part<'_, f64> {
        part(&self.a, 0, self.a.len())
    }

    /// y + y^c, raw, the root's CI vector's layout on gpu0, after
    /// [`Self::lagrangian`]; of a QD Lagrangian every root's, the first
    /// seed's.
    #[must_use]
    pub fn y(&self) -> Part<'_, f64> {
        part(&self.y, 0, self.roots * self.dim)
    }

    /// The symmetry gate (the module's "The symmetry gate") at the orbitals
    /// `c` (`n_ao × n_mo`) and the core Hamiltonian `h_ao` (`n_ao²`), both
    /// on gpu0, the root `vector` over `strings`, A on the host (`n_mo²`
    /// column-major, A_pq at `p + n_mo q`) and the multipliers Z over the
    /// packed pairs (`z_o`) and z in the root's full layout (`z_c`), as
    /// [`Self::lagrangian`] leaves them: the six blocks' largest |A^L_pq|,
    /// core–core, active–active, virtual–virtual, active–core, virtual–core
    /// and virtual–active. [`Self::lagrangian`] runs it on its own A; a
    /// caller passes another A to check one. The manager holds
    /// `EriManager::active_space_least` and a J/K call of one density, as
    /// [`fock::build`] takes them. With the gate off, six zeros, nothing
    /// checked.
    ///
    /// # Errors
    /// `Numerical` for a block past 1e-8, naming it, the first in that
    /// order; `EriManager::active_space`'s, [`fock::build`]'s, `rdm12`'s, a
    /// read's or an enqueue's failure.
    ///
    /// # Panics
    /// If an earlier read through the gate's tenants failed, which took its
    /// host end; `EriManager::active_space`'s and [`fock::build`]'s.
    #[debug_requires(
        eq!(c.len(), dims.n_ao * self.f.n_mo()) && eq!(h_ao.len(), dims.n_ao * dims.n_ao),
        "C is n_ao × n_mo and h n_ao²"
    )]
    #[debug_requires(
        eq!(vector.len(), self.dim) && eq!(z_c.len(), self.dim) && eq!(z_o.len(), self.count),
        "the root and z are the CI dimension long, Z over the pairs"
    )]
    #[debug_requires(eq!(a.len(), self.f.n_mo() * self.f.n_mo()), "A is n_mo²")]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, A and the multipliers"
    )]
    #[track_caller]
    pub fn gate(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao): (Part<'_, f64>, Part<'_, f64>),
        (strings, vector): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
        a: &[f64],
        (z_o, z_c): (&[f64], &[f64]),
    ) -> Result<[f64; 6]> {
        let (true, Some(gate)) = (self.gated, self.gate.as_mut()) else {
            return Ok([0.0; 6]);
        };
        let over = Over {
            roots: vector,
            dim: self.dim,
            weights: &[1.0],
            mix: &[1.0],
            omega: 1.0,
            zeta: &[],
            theta: &[],
        };
        let worst = gate.residues(
            manager,
            (dims, basis),
            held,
            &self.f,
            (c, h_ao),
            strings,
            &over,
            Source::Host(a),
            (z_o, z_c),
            &mut self.scratch,
        )?;
        refuse(&worst)
    }

    /// Holds the note the last QD forward left ([`Self::qd_forward`]), if
    /// any: a QD Lagrangian reading its arrays no longer ends it, and a QD
    /// forward over the same places and weights walks over them without
    /// building again, until a build into the arrays at other inputs ends
    /// it. The caller leaves what lies at the forward's inputs, h, B, the
    /// strings and the roots, as it is while it holds: the note knows
    /// where they lie, not what.
    pub fn hold_forward(&mut self) {
        if let Some(was) = self.forward.as_mut() {
            was.held = true;
        }
    }

    /// E\[W\]'s elements forward (the module's "The state form"): `qd_adjoint`'s
    /// builders over `h_mo`, `b_mo` and the state average's `roots` at
    /// `weights`, as [`Self::qd_lagrangian`] takes them, into the tenants'
    /// arrays, then the caller's forward QD walk `walk`
    /// (`sc_effective_hamiltonian` or `pc_effective_hamiltonian` over
    /// [`QdBuilt::pairs`]), handed `gpu` first, with the tenants' host end
    /// and scratch. The
    /// elements it returns give H_eff = E δ + ½ (C + Cᵀ), whose eigenvectors
    /// [`state`] turns into the W [`Self::qd_lagrangian`] is then called at:
    /// the same functional at the same orbitals, so H_eff is the one the
    /// Lagrangian differentiates. The tenants keep where `h_mo`, `b_mo`,
    /// `strings` and `roots` lie, `weights` and ε_SA, and the next QD
    /// Lagrangian over the same places and weights reads these arrays
    /// rather than building them again: between the two calls the caller
    /// leaves what lies there as it is. Any other build into the arrays,
    /// and that Lagrangian, end the note, unless the caller holds it
    /// ([`Self::hold_forward`]): then every QD Lagrangian, and every QD
    /// forward, over the same places and weights reads these arrays, the
    /// forward walking over them without building.
    ///
    /// # Errors
    /// `qd_adjoint`'s builders' and the walk's.
    ///
    /// # Panics
    /// `qd_adjoint`'s builders'.
    #[debug_requires(eq!(weights.len(), self.roots), "a weight a root")]
    #[debug_requires(self.overlaps.is_some(), "the tenants are the QD layout, Spans::qd's")]
    #[debug_requires(
        eq!(roots.len(), self.roots * self.dim)
            && eq!(h_mo.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(Into::<BMo<'_>>::into(b_mo).len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo()),
        "the roots a CI vector each, h n_mo² and B n_aux n_mo²"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    #[track_caller]
    pub fn qd_forward<'b, T>(
        &mut self,
        gpu: &GpuResources,
        (h_mo, b_mo): (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
        (strings, (roots, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        weights: &[f64],
        walk: impl FnOnce(
            &GpuResources,
            &QdBuilt<'_>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
    ) -> Result<T> {
        let at = inputs_at((h_mo, b_mo.into()), strings, roots);
        let held = (self.forward.as_ref())
            .filter(|was| was.held && was.at == at && was.weights == weights)
            .map(|was| was.epsilon.clone());
        let qd = match held {
            Some(epsilon) => {
                qd_adjoint::held(&self.f, false, weights.len(), &self.arrays, epsilon)?
            }
            None => {
                let _builders = scope!("builders forward");
                self.forward = None;
                let qd = qd_adjoint::builders(
                    gpu,
                    &self.f,
                    weights,
                    (h_mo, b_mo),
                    strings,
                    (&roots, parity),
                    &mut self.arrays,
                    &mut self.host,
                    &mut self.scratch,
                )?;
                self.forward = Some(Forward {
                    at,
                    weights: weights.to_vec(),
                    epsilon: qd.epsilon().to_vec(),
                    held: false,
                });
                qd
            }
        };
        let _walk = scope!("walk forward");
        let len = self.scratch.len();
        walk(
            gpu,
            &qd,
            &mut self.host,
            &mut part_mut(&mut self.scratch, 0, len),
        )
    }

    /// [`Self::qd_forward`] over the streamed tenants ([`Spans::streamed`]'s):
    /// [`qd_adjoint::builders_streamed`] over B on its host end (`b_mo`,
    /// `[p][q][Q]` over every orbital), then the walk, handed the
    /// [`Streamed`] source it reads the blocks through: B_aa, B_ca and B_va
    /// in the arrays, B_cv and B_vc from `b_mo` through the tenants' stage.
    ///
    /// # Errors
    /// `InvalidConfig` for tenants not the streamed layout;
    /// [`qd_adjoint::builders_streamed`]' and the walk's.
    ///
    /// # Panics
    /// [`qd_adjoint::builders_streamed`]'.
    #[debug_requires(eq!(weights.len(), self.roots), "a weight a root")]
    #[debug_requires(self.overlaps.is_some(), "the tenants are the QD layout, Spans::qd's")]
    #[debug_requires(
        eq!(roots.len(), self.roots * self.dim)
            && eq!(h_mo.len(), self.f.n_mo() * self.f.n_mo())
            && le!(self.f.counts.aux * self.f.n_mo() * self.f.n_mo(), b.as_ref().map_or(0, |h| h.len())),
        "the roots a CI vector each, h n_mo², and B's host end holds B, n_aux n_mo²"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    #[track_caller]
    pub fn qd_forward_rows<T>(
        &mut self,
        gpu: &GpuResources,
        (h_mo, b): (Part<'_, f64>, &mut Option<PinnedScratch<'a, f64>>),
        (strings, (roots, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        weights: &[f64],
        walk: impl FnOnce(
            &GpuResources,
            &QdBuilt<'_>,
            &Streamed<'_, PinnedScratch<'a, f64>>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
    ) -> Result<T> {
        let Some(stage) = self.stage.as_mut() else {
            return Err(not_streamed());
        };
        let b_len = self.f.counts.aux * self.f.n_mo() * self.f.n_mo();
        let at = inputs_at((h_mo, BMo::Host(lent(b, b_len)?)), strings, roots);
        let held = (self.forward.as_ref())
            .filter(|was| was.held && was.at == at && was.weights == weights)
            .map(|was| was.epsilon.clone());
        let qd = match held {
            Some(epsilon) => qd_adjoint::held(&self.f, true, weights.len(), &self.arrays, epsilon)?,
            None => {
                let _builders = scope!("builders forward");
                self.forward = None;
                let qd = qd_adjoint::builders_streamed(
                    gpu,
                    &self.f,
                    weights,
                    (h_mo, lent(b, b_len)?),
                    strings,
                    (&roots, parity),
                    &mut self.arrays,
                    &mut self.host,
                    &mut self.scratch,
                )?;
                self.forward = Some(Forward {
                    at,
                    weights: weights.to_vec(),
                    epsilon: qd.epsilon().to_vec(),
                    held: false,
                });
                qd
            }
        };
        // The source's two slots, the stage's first half.
        let len = stage.slots.len() / 2;
        let mut slots = part_mut(&mut stage.slots, 0, len);
        let [end, _] = &mut stage.ends;
        let source = source(&qd.built.shape, &qd.built, BHost::Owned(b), &mut slots, end);
        let _walk = scope!("walk forward");
        let len = self.scratch.len();
        walk(
            gpu,
            &qd,
            &source,
            &mut self.host,
            &mut part_mut(&mut self.scratch, 0, len),
        )
    }

    /// The QD Lagrangian in the W form (the module's "The QD Lagrangian in
    /// the W form") at the orbitals `c` (`n_ao × n_mo`), the core
    /// Hamiltonian `h_ao`, `h_mo` and `b_mo` as [`Self::lagrangian`] takes
    /// them, the state average's `roots`, unit vectors side by side in the
    /// full layout over `strings`, at `weights` with their `energies`, and
    /// the caller's symmetric `w` (`n²`, `W_MN` at `M + n N`), with the QD
    /// walk `walk` (`qd_adjoint`'s, handed gpu0 first). `relaxed` is H̃ at
    /// the weights, `diagonal` H's diagonal over the pairs; `tolerance` is
    /// `[casscf] response_tolerance`. The sums' h̄, Λ and X go into
    /// `h_bar`, `lambda` and `x`; A and ȳ + y^c (every root's) stay in the
    /// tenants. z^c into `inactive` (`n_mo²`), Z into `z_o` (the pairs), z
    /// into `z_c` (every root's, the full layout), Θ into `theta` (a
    /// rotating pair each) and ζ into `zeta` (every pair r < s, 0 at a
    /// rotating one). The manager holds [`Self::lagrangian`]'s and
    /// [`Self::gate`]'s leasts. E\[W\]'s builders are not run again after a
    /// [`Self::qd_forward`] over the same inputs ([`Self::qd_forward`]'s
    /// note). With `extra`, (e, s), e over the packed pairs, the solve is
    /// the folded one (the module's step 5): s e joins b_o, and the gate's
    /// blocks are zeros, the first such call on the tenants warning. From
    /// `start`, an earlier call's (Z, z, Θ) handed back, the solve starts
    /// at that λ₀ ([`BlockTenants::solve`]'s start; with `extra`, the
    /// folded column's); `None` starts it from zero.
    ///
    /// # Errors
    /// `InvalidConfig`, before anything is enqueued, for a W not n², not
    /// finite, not symmetric to 1e-12 or of a trace other than 1 or 0, or
    /// a weight under 1e-8; `Numerical` for two equal-weight roots under
    /// 1e-8 hartree apart, or a Z-vector whose unreduced residual is past
    /// `tolerance`; `InvalidConfig` naming the coupled solve, before
    /// anything is enqueued, on tenants laid out with it for weights that
    /// rotate a pair, a `start`, or [`Self::qd_lagrangian_dynamic`]'s
    /// weights; [`coupled::Tenants::solve`]'s; `qd_adjoint`'s, the walk's, [`orbital_source`]'s,
    /// [`zc::multipliers`]', [`zc::adjoint_batched`]'s, [`fock::build`]'s and
    /// [`BlockTenants::solve`]'s; a read's or an enqueue's failure.
    ///
    /// # Panics
    /// If the tenants are not the QD layout ([`Spans::qd`]'s, or
    /// [`Spans::new`]'s over several roots). If an earlier read through the
    /// tenants failed, which took a host end with it; `qd_adjoint`'s, [`orbital_source`]'s and
    /// [`BlockTenants::solve`]'s.
    #[debug_requires(
        eq!(weights.len(), self.roots) && eq!(energies.len(), self.roots),
        "the tenants are laid out for the state average's roots, an energy a root"
    )]
    #[debug_requires(self.overlaps.is_some(), "the tenants are the QD layout, Spans::qd's")]
    #[debug_requires(
        eq!(roots.len(), self.roots * self.dim)
            && eq!(c.len(), dims.n_ao * self.f.n_mo())
            && eq!(h_ao.len(), dims.n_ao * dims.n_ao)
            && eq!(h_mo.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(Into::<BMo<'_>>::into(b_mo).len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo()),
        "the roots a CI vector each, C n_ao × n_mo, h_AO n_ao², h n_mo² and B n_aux n_mo²"
    )]
    #[debug_requires(eq!(relaxed.weights, weights), "H̃ is at the weights")]
    #[debug_requires(eq!(diagonal.len(), self.count), "diag(H) is over the packed pairs")]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(h_bar.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(lambda.len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo())
            && eq!(x.len(), self.f.n_mo() * self.f.n_mo()),
        "h̄ and X are n_mo², Λ n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(inactive.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(z_o.len(), self.count)
            && eq!(z_c.len(), self.roots * self.dim)
            && eq!(theta.len(), rotating_pairs(weights).filter(|&r| r).count())
            && eq!(zeta.len(), self.roots * (self.roots - 1) / 2),
        "z^c n_mo², Z over the pairs, z every root's, Θ a rotating pair and ζ a pair each"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, W, the walk, the solve and the outputs"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    #[debug_requires(
        extra.is_none_or(|(e, _)| e.len() == self.count),
        "the extra right-hand side is over the packed pairs"
    )]
    #[debug_requires(
        start.is_none_or(|(o, c, t)| o.len() == z_o.len()
            && c.len() == z_c.len()
            && t.len() == theta.len()),
        "a start is laid out as Z, z and Θ"
    )]
    #[track_caller]
    pub fn qd_lagrangian<'b, T>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, b_mo): (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            impl Into<BMo<'b>> + Copy,
        ),
        (strings, (roots, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        (weights, energies, w): (&[f64], &[f64], &[f64]),
        walk: impl FnOnce(
            &GpuResources,
            &QdBuilt<'_>,
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
        (h_bar, lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
        ),
        (inactive, z_o, z_c, theta, zeta): (
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
        ),
        extra: Option<(&[f64], f64)>,
        start: Option<(&[f64], &[f64], &[f64])>,
    ) -> Result<QdLagrangian<T>> {
        let len = lambda.len();
        self.qd_body(
            manager,
            (dims, basis),
            held,
            (c, h_ao, h_mo, BAt::Lent(b_mo.into())),
            (strings, (roots, parity)),
            (weights, energies, w),
            |gpu, built, _, bars, onto, handoff, host, scratch| match onto {
                WalkOnto::Whole(lambda, frozen) => {
                    walk(gpu, built, bars, (lambda, frozen), handoff, host, scratch)
                }
                WalkOnto::Bars(_) | WalkOnto::Streamed(_) => Err(other_target()),
            },
            (relaxed, diagonal, tolerance),
            (h_bar, LambdaAt::Device(part_mut(lambda, 0, len)), x),
            (inactive, z_o, z_c, theta, zeta),
            (None, extra, start),
        )
    }

    /// [`Self::qd_lagrangian`] at a dynamically weighted average
    /// (`docs/nevpt2_gradient.md`, "Dynamic weights"; the module's "Dynamic
    /// weights"): `weights` the converged ones at `energies`, and `dynamic`
    /// the weight function, G and the roots' Z-vectors as
    /// [`BlockTenants::solve_transposed`] takes them. q, the solve in the
    /// gradient's orientation and u join the fixed-weight steps, and the
    /// derivative pass's mix is ρ + q + u ([`QdLagrangian::mix`]).
    ///
    /// # Errors
    /// [`Self::qd_lagrangian`]'s, and [`BlockTenants::solve_transposed`]'s
    /// `Numerical` naming β for a singular `1 + M W′ᵀ`.
    ///
    /// # Panics
    /// [`Self::qd_lagrangian`]'s.
    #[debug_requires(
        eq!(weights.len(), self.roots) && eq!(energies.len(), self.roots),
        "the tenants are laid out for the state average's roots, an energy a root"
    )]
    #[debug_requires(self.overlaps.is_some(), "the tenants are the QD layout, Spans::qd's")]
    #[debug_requires(
        eq!(roots.len(), self.roots * self.dim)
            && eq!(c.len(), dims.n_ao * self.f.n_mo())
            && eq!(h_ao.len(), dims.n_ao * dims.n_ao)
            && eq!(h_mo.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(Into::<BMo<'_>>::into(b_mo).len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo()),
        "the roots a CI vector each, C n_ao × n_mo, h_AO n_ao², h n_mo² and B n_aux n_mo²"
    )]
    #[debug_requires(eq!(relaxed.weights, weights), "H̃ is at the weights")]
    #[debug_requires(eq!(diagonal.len(), self.count), "diag(H) is over the packed pairs")]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(h_bar.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(lambda.len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo())
            && eq!(x.len(), self.f.n_mo() * self.f.n_mo()),
        "h̄ and X are n_mo², Λ n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(inactive.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(z_o.len(), self.count)
            && eq!(z_c.len(), self.roots * self.dim)
            && eq!(theta.len(), rotating_pairs(weights).filter(|&r| r).count())
            && eq!(zeta.len(), self.roots * (self.roots - 1) / 2),
        "z^c n_mo², Z over the pairs, z every root's, Θ a rotating pair and ζ a pair each"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, W, the walk, the solve and the outputs"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    #[debug_requires(
        eq!(dynamic.weights.1, energies)
            && eq!(dynamic.gradients.len(), self.count * self.roots),
        "W′ at the roots' energies, and G a gradient over the pairs a root"
    )]
    #[debug_requires(
        extra.is_none_or(|(e, _)| e.len() == self.count),
        "the extra right-hand side is over the packed pairs"
    )]
    #[debug_requires(
        start.is_none_or(|(o, c, t)| o.len() == z_o.len()
            && c.len() == z_c.len()
            && t.len() == theta.len()),
        "a start is laid out as Z, z and Θ"
    )]
    #[track_caller]
    pub fn qd_lagrangian_dynamic<'b, T>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, b_mo): (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            impl Into<BMo<'b>> + Copy,
        ),
        (strings, (roots, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        (weights, energies, w): (&[f64], &[f64], &[f64]),
        walk: impl FnOnce(
            &GpuResources,
            &QdBuilt<'_>,
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
        (h_bar, lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
        ),
        (inactive, z_o, z_c, theta, zeta): (
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
        ),
        dynamic: &Dynamic<'_>,
        extra: Option<(&[f64], f64)>,
        start: Option<(&[f64], &[f64], &[f64])>,
    ) -> Result<QdLagrangian<T>> {
        let len = lambda.len();
        self.qd_body(
            manager,
            (dims, basis),
            held,
            (c, h_ao, h_mo, BAt::Lent(b_mo.into())),
            (strings, (roots, parity)),
            (weights, energies, w),
            |gpu, built, _, bars, onto, handoff, host, scratch| match onto {
                WalkOnto::Whole(lambda, frozen) => {
                    walk(gpu, built, bars, (lambda, frozen), handoff, host, scratch)
                }
                WalkOnto::Bars(_) | WalkOnto::Streamed(_) => Err(other_target()),
            },
            (relaxed, diagonal, tolerance),
            (h_bar, LambdaAt::Device(part_mut(lambda, 0, len)), x),
            (inactive, z_o, z_c, theta, zeta),
            (Some(dynamic), extra, start),
        )
    }

    /// [`Self::qd_lagrangian`], or with `dynamic` weights
    /// [`Self::qd_lagrangian_dynamic`], with Λ on the host and B_cv, B_vc
    /// and B_cc never on gpu0, as [`Self::lagrangian_rows`] is
    /// [`Self::lagrangian`], over the streamed tenants
    /// ([`Spans::streamed`]'s): E\[W\] backwards by
    /// [`qd_adjoint::qd_adjoint_streamed`] over B on its host end, the walk
    /// handed the [`Streamed`] source and the [`StreamedBars`] target, Λ
    /// into `lambda` (`n_aux n_mo²` on the host) a run of its rows at a
    /// time, z^c's Λ^Φ onto it a batch of aux rows at a time, and the
    /// orbital source reading it where it lies.
    ///
    /// # Errors
    /// `InvalidConfig` for tenants not the streamed layout or B whole on
    /// gpu0; [`Self::qd_lagrangian`]'s and
    /// [`Self::qd_lagrangian_dynamic`]'s,
    /// [`qd_adjoint::qd_adjoint_streamed`]' in place of `qd_adjoint`'s.
    ///
    /// # Panics
    /// [`Self::qd_lagrangian`]'s.
    #[debug_requires(
        eq!(weights.len(), self.roots) && eq!(energies.len(), self.roots),
        "the tenants are laid out for the state average's roots, an energy a root"
    )]
    #[debug_requires(self.overlaps.is_some(), "the tenants are the QD layout, Spans::qd's")]
    #[debug_requires(
        eq!(roots.len(), self.roots * self.dim)
            && eq!(c.len(), dims.n_ao * self.f.n_mo())
            && eq!(h_ao.len(), dims.n_ao * dims.n_ao)
            && eq!(h_mo.len(), self.f.n_mo() * self.f.n_mo())
            && le!(self.f.counts.aux * self.f.n_mo() * self.f.n_mo(), b.as_ref().map_or(0, |h| h.len())),
        "the roots a CI vector each, C n_ao × n_mo, h_AO n_ao², h n_mo², and B's host end holds B, n_aux n_mo²"
    )]
    #[debug_requires(eq!(relaxed.weights, weights), "H̃ is at the weights")]
    #[debug_requires(eq!(diagonal.len(), self.count), "diag(H) is over the packed pairs")]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(h_bar.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(lambda.len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo())
            && eq!(x.len(), self.f.n_mo() * self.f.n_mo()),
        "h̄ and X are n_mo², Λ n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(inactive.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(z_o.len(), self.count)
            && eq!(z_c.len(), self.roots * self.dim)
            && eq!(theta.len(), rotating_pairs(weights).filter(|&r| r).count())
            && eq!(zeta.len(), self.roots * (self.roots - 1) / 2),
        "z^c n_mo², Z over the pairs, z every root's, Θ a rotating pair and ζ a pair each"
    )]
    #[debug_requires(
        dynamic.is_none_or(|d| d.weights.1 == energies
            && d.gradients.len() == self.count * self.roots),
        "W′ at the roots' energies, and G a gradient over the pairs a root"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, W, the walk, the solve, the outputs and the weights"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    #[debug_requires(
        extra.is_none_or(|(e, _)| e.len() == self.count),
        "the extra right-hand side is over the packed pairs"
    )]
    #[debug_requires(
        start.is_none_or(|(o, c, t)| o.len() == z_o.len()
            && c.len() == z_c.len()
            && t.len() == theta.len()),
        "a start is laid out as Z, z and Θ"
    )]
    #[track_caller]
    pub fn qd_lagrangian_rows<T>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, b): (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            &mut Option<PinnedScratch<'a, f64>>,
        ),
        (strings, (roots, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        (weights, energies, w): (&[f64], &[f64], &[f64]),
        walk: impl FnOnce(
            &GpuResources,
            &QdBuilt<'_>,
            &Streamed<'_, PinnedScratch<'a, f64>>,
            &mut [EnergyBars<'_>],
            &mut StreamedBars<'_, PinnedScratch<'a, f64>>,
            &mut Handoff<'_>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
        (h_bar, lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            &mut [f64],
            &mut impl DeviceSliceMut<f64>,
        ),
        (inactive, z_o, z_c, theta, zeta): (
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
        ),
        dynamic: Option<&Dynamic<'_>>,
        extra: Option<(&[f64], f64)>,
        start: Option<(&[f64], &[f64], &[f64])>,
    ) -> Result<QdLagrangian<T>> {
        if self.stage.is_none() {
            return Err(not_streamed());
        }
        self.qd_body(
            manager,
            (dims, basis),
            held,
            (c, h_ao, h_mo, BAt::Owned(b)),
            (strings, (roots, parity)),
            (weights, energies, w),
            |gpu, built, source, bars, onto, handoff, host, scratch| match (onto, source) {
                (WalkOnto::Streamed(target), Some(source)) => {
                    walk(gpu, built, source, bars, target, handoff, host, scratch)
                }
                _ => Err(other_target()),
            },
            (relaxed, diagonal, tolerance),
            (h_bar, LambdaAt::Host(lambda), x),
            (inactive, z_o, z_c, theta, zeta),
            (dynamic, extra, start),
        )
    }

    /// [`Self::qd_lagrangian_rows`] under the uniform perturber space
    /// (`docs/nevpt2_gradient.md`, "The uniform perturber space"), over
    /// [`Spans::streamed`]'s tenants at one seed, their walk's room
    /// [`qd_adjoint::uniform_streamed_scratch`]'s: E\[W\] backwards is
    /// [`qd_adjoint::qd_adjoint_uniform_streamed`], `walk` its walk handed
    /// gpu0 first: E\[W\]'s reference block taken whole and every pair's
    /// ζ_sr 2 W_rs. At a state's W the equal-weight pairs take no
    /// multiplier of their own, their max |τ| reported
    /// ([`QdLagrangian::tau`]) and their CASSCF gap divided by nothing; at
    /// a coupling's W^PQ (trace 0, the core off) an equal-weight pair's
    /// ζ_sr is 2 W_rs − τ_sr / (E_s − E_r).
    /// Every other argument and the answer are
    /// [`Self::qd_lagrangian_rows`]', `extra` its folded solve.
    ///
    /// # Errors
    /// `InvalidConfig`, before anything is enqueued, for a W neither a
    /// state's (trace 1, W² = W within 1e-12) nor a coupling's (trace 0);
    /// at a coupling's, `Numerical` naming both roots for an equal-weight
    /// pair under 1e-8 hartree apart; [`Self::qd_lagrangian_rows`]', and
    /// [`qd_adjoint::qd_adjoint_uniform_streamed`]'s in place of the
    /// state-specific adjoint's.
    ///
    /// # Panics
    /// [`Self::qd_lagrangian`]'s.
    #[debug_requires(
        eq!(weights.len(), self.roots) && eq!(energies.len(), self.roots),
        "the tenants are laid out for the state average's roots, an energy a root"
    )]
    #[debug_requires(self.overlaps.is_some(), "the tenants are the QD layout, Spans::qd's")]
    #[debug_requires(
        eq!(roots.len(), self.roots * self.dim)
            && eq!(c.len(), dims.n_ao * self.f.n_mo())
            && eq!(h_ao.len(), dims.n_ao * dims.n_ao)
            && eq!(h_mo.len(), self.f.n_mo() * self.f.n_mo())
            && le!(self.f.counts.aux * self.f.n_mo() * self.f.n_mo(), b.as_ref().map_or(0, |h| h.len())),
        "the roots a CI vector each, C n_ao × n_mo, h_AO n_ao², h n_mo², and B's host end holds B, n_aux n_mo²"
    )]
    #[debug_requires(eq!(relaxed.weights, weights), "H̃ is at the weights")]
    #[debug_requires(eq!(diagonal.len(), self.count), "diag(H) is over the packed pairs")]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(h_bar.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(lambda.len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo())
            && eq!(x.len(), self.f.n_mo() * self.f.n_mo()),
        "h̄ and X are n_mo², Λ n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(inactive.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(z_o.len(), self.count)
            && eq!(z_c.len(), self.roots * self.dim)
            && eq!(theta.len(), rotating_pairs(weights).filter(|&r| r).count())
            && eq!(zeta.len(), self.roots * (self.roots - 1) / 2),
        "z^c n_mo², Z over the pairs, z every root's, Θ a rotating pair and ζ a pair each"
    )]
    #[debug_requires(
        dynamic.is_none_or(|d| d.weights.1 == energies
            && d.gradients.len() == self.count * self.roots),
        "W′ at the roots' energies, and G a gradient over the pairs a root"
    )]
    #[debug_requires(
        start.is_none_or(|(o, c, t)| o.len() == z_o.len()
            && c.len() == z_c.len()
            && t.len() == theta.len()),
        "a start is laid out as Z, z and Θ"
    )]
    #[debug_requires(
        extra.is_none_or(|(e, _)| e.len() == self.count),
        "the extra right-hand side is over the packed pairs"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, W, the walk, the solve, the outputs and the weights"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    #[track_caller]
    pub fn qd_lagrangian_uniform_rows<T>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, b): (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            &mut Option<PinnedScratch<'a, f64>>,
        ),
        (strings, (roots, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        (weights, energies, w): (&[f64], &[f64], &[f64]),
        walk: impl FnOnce(
            &GpuResources,
            &QdBuilt<'_>,
            &[EnergyInputs<'_>],
            &Streamed<'_, PinnedScratch<'a, f64>>,
            &mut [EnergyBars<'_>],
            &mut StreamedBars<'_, PinnedScratch<'a, f64>>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
        (h_bar, lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            &mut [f64],
            &mut impl DeviceSliceMut<f64>,
        ),
        (inactive, z_o, z_c, theta, zeta): (
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
        ),
        dynamic: Option<&Dynamic<'_>>,
        extra: Option<(&[f64], f64)>,
        start: Option<(&[f64], &[f64], &[f64])>,
    ) -> Result<QdLagrangian<T>> {
        self.refuse_coupled(weights, dynamic.is_some(), start.is_some())?;
        let omega = uniform_w(w, weights)?;
        let f = self.f;
        let b_len = f.counts.aux * f.n_mo() * f.n_mo();
        let at = inputs_at((h_mo, BMo::Host(lent(b, b_len)?)), strings, roots);
        // The uniform adjoint builds the arrays again: at a held forward's
        // inputs to the same values, which keeps its note.
        let note = (self.forward.take()).filter(|was| was.held && was.at == at);
        let stage = self.stage.as_mut().ok_or_else(not_streamed)?;
        let slot = super::integrals::streamed_scratch(&f.counts, f.tile_bytes);
        let mut slots = part_mut(&mut stage.slots, 0, 4 * slot);
        let [first, second] = &mut stage.ends;
        let len = weights.len() * self.dim;
        let backwards = {
            let _backwards = scope!("E[W] backwards");
            let gpu: &GpuResources = held.gpu(GPU0);
            qd_adjoint::qd_adjoint_uniform_streamed(
                gpu,
                &f,
                weights,
                (h_mo, &mut *b),
                strings,
                (&roots, parity),
                |built, pairs, source, bars, target, host, scratch| {
                    walk(gpu, built, pairs, source, bars, target, host, scratch)
                },
                (&mut self.arrays, &mut self.bars),
                (
                    &mut *h_bar,
                    &mut *lambda,
                    &mut part_mut(&mut self.y, 0, len),
                ),
                &mut self.host,
                (&mut slots, [first, second]),
                &mut self.scratch,
            )?
        };
        self.forward = note;
        self.rest(
            manager,
            (dims, basis),
            held,
            (c, h_ao, h_mo, BMo::Host(lent(b, b_len)?)),
            (strings, roots),
            (weights, energies, w, omega),
            (0, backwards, true),
            (relaxed, diagonal, tolerance),
            (h_bar, LambdaAt::Host(lambda), x),
            (inactive, z_o, z_c, theta, zeta),
            (dynamic, extra, start),
        )
    }

    /// E\[W\] backwards over several seeds W^s at once, the first part of
    /// [`Self::qd_lagrangian_rows`] (the module's "The QD Lagrangian in the
    /// W form", steps 1 and 2) over the streamed tenants
    /// ([`Spans::streamed`]'s at as many seeds or more): each `ws[s]`
    /// refused as the Lagrangian refuses W, then
    /// [`qd_adjoint::qd_adjoint_streamed_seeds`]' builders and one walk
    /// `walk` over every seed (`sc_effective_hamiltonian_adjoint_seeds` or
    /// `pc_effective_hamiltonian_adjoint_seeds` at the `ws`, handed gpu0
    /// first), seed s's Λ into `lambdas[s]`, the first seed's h̄ into
    /// `h_bar` and the second's, and each seed's ȳ, into the tenants. Each
    /// seed's [`Self::qd_rest_rows`] then reads its answer, the first's
    /// first, before another backwards or Lagrangian writes the tenants.
    /// The forward's note is [`Self::qd_lagrangian`]'s.
    ///
    /// # Errors
    /// `InvalidConfig`, before anything is enqueued, for tenants not the
    /// streamed layout or laid out for fewer seeds, B whole on gpu0, or a
    /// W [`Self::qd_lagrangian`] refuses; the builders' and the walk's.
    ///
    /// # Panics
    /// [`Self::qd_lagrangian`]'s.
    #[debug_requires(eq!(weights.len(), self.roots), "a weight a root")]
    #[debug_requires(self.overlaps.is_some(), "the tenants are the QD layout, Spans::qd's")]
    #[debug_requires(eq!(ws.len(), lambdas.len()), "a Λ a seed")]
    #[debug_requires(
        eq!(roots.len(), self.roots * self.dim)
            && eq!(h_mo.len(), self.f.n_mo() * self.f.n_mo())
            && le!(self.f.counts.aux * self.f.n_mo() * self.f.n_mo(), b.as_ref().map_or(0, |h| h.len())),
        "the roots a CI vector each, h n_mo², and B's host end holds B, n_aux n_mo²"
    )]
    #[debug_requires(
        h_bar.len() == self.f.n_mo() * self.f.n_mo() && lambdas.iter().all(|l| l.len() == self.f.counts.aux * self.f.n_mo() * self.f.n_mo()),
        "h̄ is n_mo² and each seed's Λ n_aux n_mo²"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    #[track_caller]
    pub fn qd_backwards_rows<T: Clone>(
        &mut self,
        held: &mut Held<'_>,
        (h_mo, b): (Part<'_, f64>, &mut Option<PinnedScratch<'a, f64>>),
        (strings, (roots, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        (weights, ws): (&[f64], &[&[f64]]),
        walk: impl FnOnce(
            &GpuResources,
            &QdBuilt<'_>,
            &Streamed<'_, PinnedScratch<'a, f64>>,
            &mut [&mut [EnergyBars<'_>]],
            &mut [&mut StreamedBars<'_, PinnedScratch<'a, f64>>],
            &mut SeedHandoff<'_>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        (h_bar, lambdas): (&mut impl DeviceSliceMut<f64>, &mut [&mut [f64]]),
    ) -> Result<Vec<QdAdjoint<T>>> {
        if self.stage.is_none() {
            return Err(not_streamed());
        }
        for w in ws {
            check_w(w, weights)?;
        }
        let mut h_held = self.h_held.take();
        let mm = h_bar.len();
        let hs = std::iter::once(part_mut(h_bar, 0, mm));
        let mut outs: Vec<(PartMut<'_, f64>, LambdaAt<'_>)> = (hs
            .chain(h_held.as_mut().map(|h| part_mut(h, 0, mm))))
        .zip(lambdas.iter_mut())
        .map(|(h, l)| (h, LambdaAt::Host(l)))
        .collect();
        if outs.len() < ws.len() {
            self.h_held = h_held;
            return Err(Error::config(format!(
                "nevpt2 QD Lagrangian: {} seeds over tenants laid out for {}",
                ws.len(),
                self.seeds
            )));
        }
        let got = self.backwards(
            held,
            (h_mo, BAt::Owned(b)),
            (strings, (roots, parity)),
            weights,
            |gpu, built, source, sets, ontos, handoff, host, scratch| {
                let source = source.ok_or_else(other_target)?;
                let mut targets = Vec::new();
                for onto in ontos {
                    match onto {
                        WalkOnto::Streamed(target) => targets.push(target),
                        WalkOnto::Whole(..) | WalkOnto::Bars(_) => return Err(other_target()),
                    }
                }
                walk(
                    gpu,
                    built,
                    source,
                    sets,
                    &mut targets,
                    handoff,
                    host,
                    scratch,
                )
            },
            &mut outs,
        );
        drop(outs);
        self.h_held = h_held;
        let (walked, epsilon, each) = got?;
        Ok(each
            .into_iter()
            .map(|(gamma_bar, weight_bars)| QdAdjoint {
                walked: walked.clone(),
                epsilon: epsilon.clone(),
                gamma_bar,
                weight_bars,
            })
            .collect())
    }

    /// The rest of [`Self::qd_lagrangian_rows`] at one seed `w` after
    /// [`Self::qd_backwards_rows`] (the module's "The QD Lagrangian in the
    /// W form", steps 3 to 7): `(seed, backwards)` the seed's place among
    /// that call's `ws` and its answer, `lambda` the seed's Λ it left and
    /// `h_bar` the first seed's h̄ (the second's copied into it from the
    /// tenants first); every other argument and the answer
    /// [`Self::qd_lagrangian_rows`]'. Over one seed the two calls are
    /// [`Self::qd_lagrangian_rows`].
    ///
    /// # Errors
    /// [`Self::qd_lagrangian_rows`]' past E\[W\] backwards.
    ///
    /// # Panics
    /// [`Self::qd_lagrangian`]'s.
    #[debug_requires(
        eq!(weights.len(), self.roots) && eq!(energies.len(), self.roots),
        "the tenants are laid out for the state average's roots, an energy a root"
    )]
    #[debug_requires(self.overlaps.is_some(), "the tenants are the QD layout, Spans::qd's")]
    #[debug_requires(lt!(seed, self.seeds), "the seed is among the tenants'")]
    #[debug_requires(
        eq!(roots.len(), self.roots * self.dim)
            && eq!(c.len(), dims.n_ao * self.f.n_mo())
            && eq!(h_ao.len(), dims.n_ao * dims.n_ao)
            && eq!(h_mo.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(b_mo.len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo()),
        "the roots a CI vector each, C n_ao × n_mo, h_AO n_ao², h n_mo² and B n_aux n_mo²"
    )]
    #[debug_requires(eq!(relaxed.weights, weights), "H̃ is at the weights")]
    #[debug_requires(eq!(diagonal.len(), self.count), "diag(H) is over the packed pairs")]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(h_bar.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(lambda.len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo())
            && eq!(x.len(), self.f.n_mo() * self.f.n_mo()),
        "h̄ and X are n_mo², Λ n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(inactive.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(z_o.len(), self.count)
            && eq!(z_c.len(), self.roots * self.dim)
            && eq!(theta.len(), rotating_pairs(weights).filter(|&r| r).count())
            && eq!(zeta.len(), self.roots * (self.roots - 1) / 2),
        "z^c n_mo², Z over the pairs, z every root's, Θ a rotating pair and ζ a pair each"
    )]
    #[debug_requires(
        dynamic.is_none_or(|d| d.weights.1 == energies
            && d.gradients.len() == self.count * self.roots),
        "W′ at the roots' energies, and G a gradient over the pairs a root"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, W, the seed, the solve, the outputs and the weights"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the point's fields, as the Lagrangian takes them"
    )]
    #[debug_requires(
        extra.is_none_or(|(e, _)| e.len() == self.count),
        "the extra right-hand side is over the packed pairs"
    )]
    #[debug_requires(
        start.is_none_or(|(o, c, t)| o.len() == z_o.len()
            && c.len() == z_c.len()
            && t.len() == theta.len()),
        "a start is laid out as Z, z and Θ"
    )]
    #[track_caller]
    pub fn qd_rest_rows<T>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, &[f64]),
        (strings, roots): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
        (weights, energies, w): (&[f64], &[f64], &[f64]),
        (seed, backwards): (usize, QdAdjoint<T>),
        (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
        (h_bar, lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            &mut [f64],
            &mut impl DeviceSliceMut<f64>,
        ),
        (inactive, z_o, z_c, theta, zeta): (
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
        ),
        dynamic: Option<&Dynamic<'_>>,
        extra: Option<(&[f64], f64)>,
        start: Option<(&[f64], &[f64], &[f64])>,
    ) -> Result<QdLagrangian<T>> {
        self.refuse_coupled(weights, dynamic.is_some(), start.is_some())?;
        let omega = check_w(w, weights)?;
        if let Some(h_held) = self.h_held.as_ref().filter(|_| seed > 0) {
            let len = h_bar.len();
            (held.gpu(GPU0).stream()).copy_device(&mut part_mut(h_bar, 0, len), h_held)?;
        }
        self.rest(
            manager,
            (dims, basis),
            held,
            (c, h_ao, h_mo, BMo::Host(b_mo)),
            (strings, roots),
            (weights, energies, w, omega),
            (seed, backwards, false),
            (relaxed, diagonal, tolerance),
            (h_bar, LambdaAt::Host(lambda), x),
            (inactive, z_o, z_c, theta, zeta),
            (dynamic, extra, start),
        )
    }

    /// [`Self::qd_lagrangian`]'s and [`Self::qd_lagrangian_dynamic`]'s
    /// body, the dynamic weights' steps with `dynamic`: E\[W\] backwards at
    /// one seed, then its rest.
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, W, the walk, the solve, the outputs and the weights"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    #[track_caller]
    fn qd_body<T>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, mut b): (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            BAt<'_, '_, PinnedScratch<'a, f64>>,
        ),
        (strings, (roots, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        (weights, energies, w): (&[f64], &[f64], &[f64]),
        walk: impl FnOnce(
            &GpuResources,
            &QdBuilt<'_>,
            Option<&Streamed<'_, PinnedScratch<'a, f64>>>,
            &mut [EnergyBars<'_>],
            WalkOnto<'_, '_, PinnedScratch<'a, f64>>,
            &mut Handoff<'_>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        solve: (&mut RelaxedHessian<'_, '_>, &[f64], f64),
        (h_bar, mut lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            LambdaAt<'_>,
            &mut impl DeviceSliceMut<f64>,
        ),
        into: (&mut [f64], &mut [f64], &mut [f64], &mut [f64], &mut [f64]),
        (dynamic, extra, start): (
            Option<&Dynamic<'_>>,
            Option<(&[f64], f64)>,
            Option<(&[f64], &[f64], &[f64])>,
        ),
    ) -> Result<QdLagrangian<T>> {
        self.refuse_coupled(weights, dynamic.is_some(), start.is_some())?;
        let omega = check_w(w, weights)?;
        let len = h_bar.len();
        let mut outs = [(part_mut(h_bar, 0, len), lambda.reborrow())];
        let (walked, epsilon, mut each) = self.backwards(
            held,
            (h_mo, b.reborrow()),
            (strings, (roots, parity)),
            weights,
            |gpu, built, source, sets, ontos, handoff, host, scratch| {
                let onto = ontos.into_iter().next().ok_or_else(other_target)?;
                let bars = sets.first_mut().ok_or_else(other_target)?;
                let mut one =
                    |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| handoff(0, bra, ket, got);
                walk(gpu, built, source, bars, onto, &mut one, host, scratch)
            },
            &mut outs,
        )?;
        let (gamma_bar, weight_bars) = each.swap_remove(0);
        let backwards = QdAdjoint {
            walked,
            epsilon,
            gamma_bar,
            weight_bars,
        };
        let b_mo = b.lent(self.f.counts.aux * self.f.n_mo() * self.f.n_mo())?;
        self.rest(
            manager,
            (dims, basis),
            held,
            (c, h_ao, h_mo, b_mo),
            (strings, roots),
            (weights, energies, w, omega),
            (0, backwards, false),
            solve,
            (h_bar, lambda, x),
            into,
            (dynamic, extra, start),
        )
    }

    /// Step 2, E\[W\] backwards over `outs.len()` seeds, one walk: h̄, Λ,
    /// every root's ȳ (into the seed's run of the tenants' ȳ) and ε_SA,
    /// over the forward's arrays where they are this point's
    /// ([`qd_adjoint::adjoint_in_seeds`]).
    #[allow(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    fn backwards<T>(
        &mut self,
        held: &mut Held<'_>,
        (h_mo, b): (Part<'_, f64>, BAt<'_, '_, PinnedScratch<'a, f64>>),
        (strings, (roots, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        weights: &[f64],
        walk: impl FnOnce(
            &GpuResources,
            &QdBuilt<'_>,
            Option<&Streamed<'_, PinnedScratch<'a, f64>>>,
            &mut [&mut [EnergyBars<'_>]],
            Vec<WalkOnto<'_, '_, PinnedScratch<'a, f64>>>,
            &mut SeedHandoff<'_>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        outs: &mut [(PartMut<'_, f64>, LambdaAt<'_>)],
    ) -> Result<Seeded<T>> {
        let f = self.f;
        let (k, len) = (outs.len(), weights.len() * self.dim);
        if k > self.seeds {
            return Err(Error::config(format!(
                "nevpt2 QD Lagrangian: {k} seeds over tenants laid out for {}",
                self.seeds
            )));
        }
        let host = |o: &(PartMut<'_, f64>, LambdaAt<'_>)| matches!(o.1, LambdaAt::Host(_));
        if self.stage.is_some() != matches!(b, BAt::Owned(_))
            || (self.stage.is_some() && !outs.iter().all(host))
        {
            return Err(on_the_host());
        }
        let inputs = inputs_at(
            (h_mo, b.lent(f.counts.aux * f.n_mo() * f.n_mo())?),
            strings,
            roots,
        );
        let note = (self.forward.take()).filter(|was| was.at == inputs && was.weights == weights);
        let forward = note.as_ref().map(|was| was.epsilon.clone());
        // The walk backwards reads the arrays and writes none: a held note
        // outlives this read.
        self.forward = note.filter(|was| was.held);
        let _backwards = scope!("E[W] backwards");
        // Each seed's ȳ, a run of the tenants', the first's then the
        // second's.
        let (first, second) = split_at_mut(&mut self.y, len);
        let ys = [first, second];
        let mut seats: Vec<qd_adjoint::Out<'_>> = outs
            .iter_mut()
            .zip(ys)
            .map(|((h, l), y)| {
                let len = h.len();
                (part_mut(h, 0, len), l.reborrow(), y)
            })
            .collect();
        let gpu: &GpuResources = held.gpu(GPU0);
        let (mut slots, ends) = match self.stage.as_mut() {
            Some(stage) => {
                let len = stage.slots.len();
                (
                    Some(part_mut(&mut stage.slots, 0, len)),
                    Some(stage.ends.each_mut()),
                )
            }
            None => (None, None),
        };
        let (b_mo, owner) = match b {
            BAt::Lent(b_mo) => (Some(b_mo), None),
            BAt::Owned(owner) => (None, Some(owner)),
        };
        let stage = slots
            .as_mut()
            .zip(ends)
            .zip(owner)
            .map(|((s, e), b)| (s, e, b));
        qd_adjoint::adjoint_in_seeds(
            gpu,
            &f,
            weights,
            (h_mo, b_mo),
            strings,
            (&roots, parity),
            |built, source, sets, ontos, handoff, host, scratch| {
                walk(gpu, built, source, sets, ontos, handoff, host, scratch)
            },
            (&mut self.arrays, &mut self.bars),
            &mut seats,
            &mut self.host,
            stage,
            &mut self.scratch,
            forward,
        )
    }

    /// Steps 3 to 7 at seed `seed` of the last [`Self::backwards`], its
    /// answer `qd`: z^c, Φ^SA, X and A, τ and ζ, the right-hand sides, the
    /// Z-vector and the gate, over the seed's h̄, Λ and ȳ; with `extra`'s
    /// (e, s) the folded solve, s e added to b_o and no gate; from `start`,
    /// (Z, z, Θ), the solve's own layout; with `uniform` the uniform
    /// perturber space's pairs.
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, W, the seed, the solve, the outputs and the weights"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the point's fields, as the Lagrangian takes them"
    )]
    #[allow(clippy::too_many_lines, reason = "the module's steps, in order")]
    #[track_caller]
    fn rest<'b, T>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, b_mo): (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            impl Into<BMo<'b>> + Copy,
        ),
        (strings, roots): ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
        (weights, energies, w, omega): (&[f64], &[f64], &[f64], f64),
        (seed, qd, uniform): (usize, QdAdjoint<T>, bool),
        (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
        (h_bar, mut lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            LambdaAt<'_>,
            &mut impl DeviceSliceMut<f64>,
        ),
        (inactive, z_o, z_c, theta, zeta): (
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
            &mut [f64],
        ),
        (dynamic, extra, start): (
            Option<&Dynamic<'_>>,
            Option<(&[f64], f64)>,
            Option<(&[f64], &[f64], &[f64])>,
        ),
    ) -> Result<QdLagrangian<T>> {
        let f = self.f;
        let n = weights.len();
        let (m, nc) = (f.n_mo(), f.frozen + f.counts.core);
        let (mm, dim, count) = (m * m, self.dim, self.count);
        let (len, pairs) = (n * dim, n * (n - 1) / 2);
        let y_at = seed * len;
        let mix: Vec<f64> = (0..n).map(|r| w[r + n * r]).collect();

        // 3. A^corr, z^c over it and ε_SA, Φ^SA added, X and A of the sums.
        let source_scope = scope!("orbital source");
        orbital_source(
            manager,
            (dims, basis),
            held,
            &f,
            c,
            (h_mo, part(h_bar, 0, mm), lambda.read()),
            (&mut part_mut(x, 0, mm), &mut self.a),
            &mut self.host,
            &mut self.scratch,
        )?;
        drop(source_scope);
        let zc_scope = scope!("z^c");
        let stream = held.gpu(GPU0).stream();
        let end = home(&mut self.host, "nevpt2 QD Lagrangian's");
        let mut end = turn_read!(stream.download(end, &part(&self.a, 0, mm))?)?;
        let multipliers = zc::multipliers(&f, &end[..mm], &qd.epsilon, inactive)?;
        end[..mm].copy_from_slice(inactive);
        self.host = Some(turn_read!(stream.upload(&mut self.z, end)?)?);
        // With dynamic weights, E[W]'s own c_r · ȳ_r, before y^c joins ȳ.
        let before = match dynamic {
            Some(_) => self.overlaps(held, &roots, seed)?,
            None => Vec::new(),
        };
        drop(zc_scope);
        let zc_adjoint = scope!("z^c adjoint");
        let phi = zc::adjoint_batched(
            held.gpu(GPU0),
            &f,
            (h_mo, b_mo),
            (&mut self.sigma, strings),
            (weights, roots),
            part(&self.z, 0, mm),
            (
                h_bar,
                lambda.reborrow(),
                &mut part_mut(&mut self.y, y_at, len),
                &mut self.w_act,
            ),
            (&mut self.host, &mut self.work[..]),
            &mut self.scratch,
        )?;
        drop(zc_adjoint);
        let source_scope = scope!("orbital source");
        orbital_source(
            manager,
            (dims, basis),
            held,
            &f,
            c,
            (h_mo, part(h_bar, 0, mm), lambda.read()),
            (&mut part_mut(x, 0, mm), &mut self.a),
            &mut self.host,
            &mut self.scratch,
        )?;

        drop(source_scope);
        // 4. τ and ζ from M_ij = c_i · ȳ_j.
        let b_scope = scope!("right-hand side");
        let along = self.overlaps(held, &roots, seed)?;
        let (b_o, rest) = self.work.split_at_mut(count);
        let (b_c, rest) = rest.split_at_mut(len);
        let (b_theta, rest) = rest.split_at_mut(pairs);
        let tau = &mut rest[..pairs];
        // The uniform space: E[W]'s reference block whole, its pairs' τ
        // vanishing analytically at a state's W.
        let dropped = match uniform {
            true => uniform_pairs(&along, (weights, energies, w, omega), (tau, zeta))?,
            false => {
                split_pairs(&along, (weights, energies), (tau, zeta))?;
                0.0
            }
        };

        // With dynamic weights, q = W′ᵀ p, p_r = ⟨γ̄_SA, γ_r⟩ + ⟨𝒲, γ_r⟩,
        // Φ's from ⟨c_r, y^c_r⟩ = 2 w_r ⟨𝒲, γ_r⟩; b_o's CAS part at ρ + q.
        let jacobian = dynamic.map(|d| d.weights.0.jacobian(energies));
        // W′ᵀ v over the roots, zero at fixed weights.
        let transposed = |v: &[f64]| -> Vec<f64> {
            (0..n)
                .map(|s_| {
                    jacobian.as_ref().map_or(0.0, |w_prime| {
                        (0..n).map(|r| w_prime[r + n * s_] * v[r]).sum()
                    })
                })
                .collect()
        };
        let p: Vec<f64> = before
            .iter()
            .step_by(n + 1)
            .enumerate()
            .map(|(r, before)| {
                let phi_r = (along[r + n * r] - before) / (2.0 * weights[r]);
                qd.weight_bars[r] + phi_r
            })
            .collect();
        let mut q = transposed(&p);
        if self.without_q_and_u {
            q.fill(0.0);
        }
        let explicit: Vec<f64> = mix.iter().zip(&q).map(|(m, q)| m + q).collect();

        // 5. b_c,r = ȳ_r − Σ_s (c_s · ȳ_r) c_s, then b_Θ, then b_o.
        let mut rotations = 0;
        for (at, rotates) in rotating_pairs(weights).enumerate() {
            if rotates {
                b_theta[rotations] = tau[at];
                rotations += 1;
            }
        }
        let stream = held.gpu(GPU0).stream();
        let end = home(&mut self.host, "nevpt2 QD Lagrangian's");
        let end = turn_read!(stream.download(end, &part(&self.y, y_at, len))?)?;
        b_c.copy_from_slice(&end[..len]);
        let scale = b_c.iter().fold(0.0_f64, |m, y| m.max(y.abs()));
        let tau_scaled = if dropped > 0.0 { dropped / scale } else { 0.0 };
        let end = turn_read!(stream.download(end, &roots)?)?;
        for r in 0..n {
            for s_ in 0..n {
                let dot = along[s_ + n * r];
                for (b, cs) in b_c[r * dim..(r + 1) * dim]
                    .iter_mut()
                    .zip(&end[s_ * dim..(s_ + 1) * dim])
                {
                    *b -= dot * cs;
                }
            }
        }
        self.host = Some(end);
        let gate = (self.gate.as_mut()).expect("the tenants are the QD layout, Spans::qd's");
        gate.rho_gradient(
            manager,
            (dims, basis),
            held,
            &f,
            (c, h_ao),
            strings,
            &Over {
                roots,
                dim,
                weights,
                mix: &explicit,
                omega,
                zeta: &*zeta,
                theta: &[],
            },
            b_o,
            &mut self.scratch,
        )?;
        let gpu = held.gpu(GPU0);
        Pairs::new(m, nc, f.counts.act)?.pack(gpu, &self.a, &mut self.packed)?;
        let end = home(&mut self.host, "nevpt2 QD Lagrangian's");
        let end = turn_read!(gpu.stream().download(end, &part(&self.packed, 0, count))?)?;
        for (b, a) in b_o.iter_mut().zip(&end[..count]) {
            *b += a;
        }
        self.host = Some(end);
        if let Some((extra, scale)) = extra {
            for (b, e) in b_o.iter_mut().zip(extra) {
                *b += scale * e;
            }
        }

        drop(b_scope);
        // 6. The Z-vector, one column, its unreduced residual held; with
        // dynamic weights in the gradient's orientation.
        let solve_scope = scope!("Z-vector");
        let before = relaxed.counts();
        let (mut products, mut residuals) = ([0], [0.0]);
        let mut into = Lambda {
            orbital: z_o,
            ci: z_c,
            theta,
            products: &mut products,
            residuals: &mut residuals,
        };
        let rhs = (&b_o[..], &b_c[..], &b_theta[..rotations]);
        // The control solves the fixed-weight system: W′ = 0 drops the
        // weights' term from H̃.
        match (dynamic.filter(|_| !self.without_q_and_u), &mut self.coupled) {
            (Some(d), _) => self
                .block
                .solve_transposed(held, relaxed, rhs, diagonal, tolerance, d, start, &mut into)?,
            (None, Some((solve, h0))) => {
                // diag(H₀) over the full layout, the CI rows' preconditioner.
                let gpu = held.gpu(GPU0);
                relaxed.ci_diagonal(gpu, &mut part_mut(h0, 0, dim))?;
                let end = home(&mut self.host, "nevpt2 QD Lagrangian's");
                let end = turn_read!(gpu.stream().download(end, &part(h0, 0, dim))?)?;
                let ci_diagonal = end[..dim].to_vec();
                self.host = Some(end);
                solve.solve(
                    held,
                    relaxed,
                    (rhs.0, rhs.1),
                    (&roots, energies),
                    (diagonal, &ci_diagonal),
                    &[tolerance],
                    &mut into,
                )?
            }
            (None, None) => self.block.solve(
                held, relaxed, rhs, diagonal, tolerance, None, start, &mut into,
            )?,
        };
        drop(solve_scope);
        log_zvector(
            "nevpt2 QD Lagrangian",
            products[0],
            before,
            relaxed.counts(),
        );
        let residual = residuals[0];
        if residual.is_nan() || residual > tolerance {
            return Err(Error::numerical(format!(
                "nevpt2 QD Lagrangian: the Z-vector's unreduced residual is {residual:.3e} after \
                 {} products, above the response tolerance {tolerance:e}",
                products[0]
            )));
        }

        // u = W′ᵀ a, a = Gᵀ Z (the solve's), and the mix ρ + q + u.
        let a = match dynamic {
            Some(d) => self.along_gradients(held, d, z_o)?,
            None => Vec::new(),
        };
        let mut u = transposed(&a);
        if self.without_q_and_u {
            u.fill(0.0);
        }
        let mix: Vec<f64> = (0..n).map(|r| mix[r] + q[r] + u[r]).collect();

        // 7. The gate, on the summed A, at the mix's and ζ's RDMs; not of
        // a folded solve's multipliers.
        if extra.is_some() && self.gated && !self.folded {
            log::warn!(
                "nevpt2 QD Lagrangian: a folded solve's multipliers are not its Lagrangian's: \
                 its symmetry gate is skipped, its six blocks reported as zeros"
            );
            self.folded = true;
        }
        let gate_scope = scope!("gate");
        let worst = match (self.gated && extra.is_none(), self.gate.as_mut()) {
            (true, Some(gate)) => gate.residues(
                manager,
                (dims, basis),
                held,
                &f,
                (c, h_ao),
                strings,
                &Over {
                    roots,
                    dim,
                    weights,
                    mix: &mix,
                    omega,
                    zeta: &*zeta,
                    theta: &*theta,
                },
                Source::Device(part(&self.a, 0, mm)),
                (&*z_o, &*z_c),
                &mut self.scratch,
            )?,
            _ => [0.0; 6],
        };
        drop(gate_scope);
        // The control's Lagrangian is not stationary: its gate is reported.
        let asymmetry = match self.without_q_and_u {
            true => worst,
            false => refuse(&worst)?,
        };
        Ok(QdLagrangian {
            asymmetry,
            walked: qd.walked,
            epsilon: qd.epsilon,
            mix,
            p,
            a,
            q,
            u,
            omega,
            multipliers,
            phi,
            products: products[0],
            residual,
            tau: tau_scaled,
        })
    }

    /// The coupled solve's refusals, before anything is enqueued, on
    /// tenants laid out with it ([`Spans::qd`]'s `coupled`): `weights`
    /// that rotate a pair, `dynamic` weights or a `start`, none of which
    /// it takes (`crate::coupled`, "Not taken").
    fn refuse_coupled(&self, weights: &[f64], dynamic: bool, start: bool) -> Result<()> {
        if self.coupled.is_none() {
            return Ok(());
        }
        let what = if rotating_pairs(weights).any(|r| r) {
            format!("rotation rows, and the weights {weights:?} rotate a pair")
        } else if dynamic {
            "dynamic weights' term".to_owned()
        } else if start {
            "start λ₀".to_owned()
        } else {
            return Ok(());
        };
        Err(Error::config(format!(
            "nevpt2 QD Lagrangian: the coupled solve takes no {what}: lay the tenants out for \
             the block solve"
        )))
    }

    /// M = Cᵀ ȳ over the roots, seed `seed`'s ȳ, `n × n` column-major on
    /// the host, M_ij = c_i · ȳ_j: one gemm on gpu0 and one read.
    fn overlaps(
        &mut self,
        held: &mut Held<'_>,
        roots: &Part<'_, f64>,
        seed: usize,
    ) -> Result<Vec<f64>> {
        let (n, dim) = (self.roots, self.dim);
        let overlaps = self
            .overlaps
            .as_mut()
            .expect("the tenants are the QD layout, Spans::qd's");
        // `Pairs::new` and the sigma's layout held n_mo² and the roots'
        // block within the BLAS's i32.
        let (ni, di) = (n as i32, dim as i32);
        let gpu = held.gpu(GPU0);
        gpu.gemm(
            OP_T,
            OP_N,
            ni,
            ni,
            di,
            1.0,
            roots,
            di,
            &part(&self.y, seed * n * dim, n * dim),
            di,
            0.0,
            overlaps,
            ni,
        )?;
        let end = home(&mut self.host, "nevpt2 QD Lagrangian's");
        let end = turn_read!(gpu.stream().download(end, &part(overlaps, 0, n * n))?)?;
        let got = end[..n * n].to_vec();
        self.host = Some(end);
        Ok(got)
    }

    /// Gᵀ Z over the roots on the host, `dynamic`'s G against the solve's Z
    /// (`z_o`, over the pairs): Z up into the packed pairs, one gemv on
    /// gpu0 and one read.
    fn along_gradients(
        &mut self,
        held: &mut Held<'_>,
        dynamic: &Dynamic<'_>,
        z_o: &[f64],
    ) -> Result<Vec<f64>> {
        let (n, count) = (self.roots, self.count);
        // `Pairs::new` held the pairs within the BLAS's i32, and n is the
        // roots'.
        let (ni, ci) = (n as i32, count as i32);
        let gpu = held.gpu(GPU0);
        let mut end = home(&mut self.host, "nevpt2 QD Lagrangian's");
        end[..count].copy_from_slice(z_o);
        end = turn_read!(gpu.stream().upload(&mut self.packed, end)?)?;
        let overlaps = self
            .overlaps
            .as_mut()
            .expect("the tenants are the QD layout, Spans::qd's");
        gpu.gemv(
            OP_T,
            ci,
            ni,
            1.0,
            &dynamic.gradients,
            ci,
            &part(&self.packed, 0, count),
            0.0,
            &mut part_mut(overlaps, 0, n),
        )?;
        let end = turn_read!(gpu.stream().download(end, &part(overlaps, 0, n))?)?;
        let got = end[..n].to_vec();
        self.host = Some(end);
        Ok(got)
    }

    /// The single-state Lagrangian (the module's steps) at the orbitals `c`
    /// (`n_ao × n_mo` column-major), the core Hamiltonian `h_ao` (`n_ao²`),
    /// `h_mo` = Cᵀ h C (`n_mo²`), all on gpu0, and `b_mo`, B over every
    /// orbital in `[p][q][Q]` ([`BMo`]: whole on gpu0, or on its host end,
    /// which the builders and z^c read a batch at a time), and the root
    /// `vector`, unit, in the full layout over `strings`, with the class
    /// walk `walk` ([`sc_adjoint`](super::adjoint::sc_adjoint)'s, handed gpu0 first). `relaxed` is H̃
    /// at one root of weight 1, `gradient` the CASSCF's orbital gradient
    /// and `diagonal` H's diagonal, each over the packed pairs on the host;
    /// `tolerance` is `[casscf] response_tolerance`. The sums' h̄, Λ and X
    /// go into `h_bar` (`n_mo²`), `lambda` (`n_aux n_mo²`, B's layout) and
    /// `x` (`n_mo²`, column-major), A and y + y^c into the tenants; z^c
    /// into `inactive` (`n_mo²` column-major, symmetric, on the core–core and the
    /// virtual–virtual pairs), and the multipliers, the solve's λ_o and λ_c,
    /// into `z_o` over the packed pairs and `z_c` in the root's full layout,
    /// unweighted in `gen_g_hop`'s coordinates. The
    /// manager is the one B was transformed from, made at a least holding
    /// `EriManager::lambda_least(dims, (n_mo, n_mo))` and the gate's
    /// ([`Self::gate`]). The gate's residues come back in [`Lagrangian`].
    ///
    /// # Errors
    /// [`sc_adjoint`](super::adjoint::sc_adjoint)'s, the walk's, [`orbital_source`]'s,
    /// [`zc::multipliers`]' (`Numerical` for a near-degenerate inactive
    /// pair A resolves), [`zc::adjoint_batched`]'s and [`BlockTenants::solve`]'s;
    /// `Numerical` for a Z-vector whose unreduced residual is past
    /// `tolerance`; [`Self::gate`]'s, `Numerical` naming the block past
    /// 1e-8; a read's, a pack's or an enqueue's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took the host
    /// end with it; [`sc_adjoint`](super::adjoint::sc_adjoint)'s, [`orbital_source`]'s,
    /// [`BlockTenants::solve`]'s and [`Self::gate`]'s.
    #[debug_requires(
        eq!(c.len(), dims.n_ao * self.f.n_mo())
            && eq!(h_ao.len(), dims.n_ao * dims.n_ao)
            && eq!(h_mo.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(Into::<BMo<'_>>::into(b_mo).len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo()),
        "C is n_ao × n_mo, h_AO n_ao², h n_mo² and B n_aux n_mo²"
    )]
    #[debug_requires(eq!(vector.len(), self.dim), "the root is the CI dimension long")]
    #[debug_requires(eq!(self.roots, 1), "the tenants are laid out for one root")]
    #[debug_requires(
        eq!(relaxed.weights.len(), 1) && relaxed.weights[0] == 1.0,
        "H̃ is one root's, at weight 1"
    )]
    #[debug_requires(
        eq!(gradient.len(), self.count) && eq!(diagonal.len(), self.count),
        "g and diag(H) are over the packed pairs"
    )]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(h_bar.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(lambda.len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo())
            && eq!(x.len(), self.f.n_mo() * self.f.n_mo()),
        "h̄ and X are n_mo², Λ n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(inactive.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(z_o.len(), self.count)
            && eq!(z_c.len(), self.dim),
        "z^c is n_mo², Z over the pairs and z the CI dimension"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, the walk, the solve and the sums"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    #[allow(clippy::too_many_lines, reason = "the module's steps, in order")]
    #[track_caller]
    pub fn lagrangian<'b>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, b_mo): (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            impl Into<BMo<'b>> + Copy,
        ),
        (strings, (vector, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        walk: impl FnOnce(
            &GpuResources,
            &Built<'_>,
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<ClassEnergies>,
        (relaxed, gradient, diagonal, tolerance): (
            &mut RelaxedHessian<'_, '_>,
            &[f64],
            &[f64],
            f64,
        ),
        (h_bar, lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
            &mut impl DeviceSliceMut<f64>,
        ),
        (inactive, z_o, z_c): (&mut [f64], &mut [f64], &mut [f64]),
    ) -> Result<Lagrangian> {
        let len = lambda.len();
        self.single(
            manager,
            (dims, basis),
            held,
            (c, h_ao, h_mo, (Some(b_mo.into()), None)),
            (strings, (vector, parity)),
            |gpu, built, _, bars, onto, host, scratch| match onto {
                WalkOnto::Whole(lambda, frozen) => {
                    walk(gpu, built, bars, (lambda, frozen), host, scratch)
                }
                WalkOnto::Bars(_) | WalkOnto::Streamed(_) => Err(other_target()),
            },
            (relaxed, gradient, diagonal, tolerance),
            (h_bar, LambdaAt::Device(part_mut(lambda, 0, len)), x),
            (inactive, z_o, z_c),
        )
    }

    /// [`Self::lagrangian`] with Λ on the host, never whole on gpu0, and
    /// B_cv, B_vc and B_cc never there either (`docs/nevpt2_gradient.md`,
    /// "What it holds"), over the streamed tenants ([`Spans::streamed`]'s):
    /// E_corr backwards by [`sc_adjoint_streamed`] over B on its host end
    /// (`b_mo`'s [`BMo::Host`]), the walk handed the [`Streamed`] source
    /// it reads the blocks through and the [`StreamedBars`] target, Λ
    /// into `lambda` (`n_aux n_mo²` on the host, B's layout) a run of its
    /// rows at a time; z^c's Λ^Φ added onto it a batch of aux rows at a
    /// time; and [`orbital_source`] reading it a batch of columns at a time
    /// where it lies. Everything else is [`Self::lagrangian`]'s.
    ///
    /// # Errors
    /// `InvalidConfig` for tenants not the streamed layout or B whole on
    /// gpu0; [`Self::lagrangian`]'s, [`sc_adjoint_streamed`]'s in place of
    /// [`sc_adjoint`](super::adjoint::sc_adjoint)'s.
    ///
    /// # Panics
    /// [`Self::lagrangian`]'s.
    #[debug_requires(
        eq!(c.len(), dims.n_ao * self.f.n_mo())
            && eq!(h_ao.len(), dims.n_ao * dims.n_ao)
            && eq!(h_mo.len(), self.f.n_mo() * self.f.n_mo())
            && le!(self.f.counts.aux * self.f.n_mo() * self.f.n_mo(), b.as_ref().map_or(0, |h| h.len())),
        "C is n_ao × n_mo, h_AO n_ao², h n_mo², and B's host end holds B, n_aux n_mo²"
    )]
    #[debug_requires(eq!(vector.len(), self.dim), "the root is the CI dimension long")]
    #[debug_requires(eq!(self.roots, 1), "the tenants are laid out for one root")]
    #[debug_requires(
        eq!(relaxed.weights.len(), 1) && relaxed.weights[0] == 1.0,
        "H̃ is one root's, at weight 1"
    )]
    #[debug_requires(
        eq!(gradient.len(), self.count) && eq!(diagonal.len(), self.count),
        "g and diag(H) are over the packed pairs"
    )]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        eq!(h_bar.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(lambda.len(), self.f.counts.aux * self.f.n_mo() * self.f.n_mo())
            && eq!(x.len(), self.f.n_mo() * self.f.n_mo()),
        "h̄ and X are n_mo², Λ n_aux n_mo²"
    )]
    #[debug_requires(
        eq!(inactive.len(), self.f.n_mo() * self.f.n_mo())
            && eq!(z_o.len(), self.count)
            && eq!(z_c.len(), self.dim),
        "z^c is n_mo², Z over the pairs and z the CI dimension"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, the walk, the solve and the sums"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    #[track_caller]
    pub fn lagrangian_rows(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, b): (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            &mut Option<PinnedScratch<'a, f64>>,
        ),
        (strings, (vector, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        walk: impl FnOnce(
            &GpuResources,
            &Built<'_>,
            &Streamed<'_, PinnedScratch<'a, f64>>,
            &mut EnergyBars<'_>,
            &mut StreamedBars<'_, PinnedScratch<'a, f64>>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<ClassEnergies>,
        (relaxed, gradient, diagonal, tolerance): (
            &mut RelaxedHessian<'_, '_>,
            &[f64],
            &[f64],
            f64,
        ),
        (h_bar, lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            &mut [f64],
            &mut impl DeviceSliceMut<f64>,
        ),
        (inactive, z_o, z_c): (&mut [f64], &mut [f64], &mut [f64]),
    ) -> Result<Lagrangian> {
        if self.stage.is_none() {
            return Err(not_streamed());
        }
        self.single(
            manager,
            (dims, basis),
            held,
            (c, h_ao, h_mo, (None, Some(b))),
            (strings, (vector, parity)),
            |gpu, built, source, bars, onto, host, scratch| match (onto, source) {
                (WalkOnto::Streamed(target), Some(source)) => {
                    walk(gpu, built, source, bars, target, host, scratch)
                }
                _ => Err(other_target()),
            },
            (relaxed, gradient, diagonal, tolerance),
            (h_bar, LambdaAt::Host(lambda), x),
            (inactive, z_o, z_c),
        )
    }

    /// [`Self::lagrangian`]'s and [`Self::lagrangian_rows`]' body.
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, the walk, the solve and the sums"
    )]
    #[allow(
        clippy::type_complexity,
        reason = "the walk's closure, its arguments spelled out once"
    )]
    #[allow(clippy::too_many_lines, reason = "the module's steps, in order")]
    #[track_caller]
    fn single<'b>(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (c, h_ao, h_mo, (b_mo, mut b_host)): (
            Part<'_, f64>,
            Part<'_, f64>,
            Part<'_, f64>,
            (Option<BMo<'b>>, Option<&mut Option<PinnedScratch<'a, f64>>>),
        ),
        (strings, (vector, parity)): (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        walk: impl FnOnce(
            &GpuResources,
            &Built<'_>,
            Option<&Streamed<'_, PinnedScratch<'a, f64>>>,
            &mut EnergyBars<'_>,
            WalkOnto<'_, '_, PinnedScratch<'a, f64>>,
            &mut Option<PinnedScratch<'a, f64>>,
            &mut PartMut<'_, f64>,
        ) -> Result<ClassEnergies>,
        (relaxed, gradient, diagonal, tolerance): (
            &mut RelaxedHessian<'_, '_>,
            &[f64],
            &[f64],
            f64,
        ),
        (h_bar, mut lambda, x): (
            &mut impl DeviceSliceMut<f64>,
            LambdaAt<'_>,
            &mut impl DeviceSliceMut<f64>,
        ),
        (inactive, z_o, z_c): (&mut [f64], &mut [f64], &mut [f64]),
    ) -> Result<Lagrangian> {
        let f = self.f;
        let (m, nc) = (f.n_mo(), f.frozen + f.counts.core);
        let (mm, dim, count) = (m * m, self.dim, self.count);

        // 1. E_corr backwards: h̄, Λ and y, its builders over the arrays.
        self.forward = None;
        let (energies, epsilon) = {
            let gpu: &GpuResources = held.gpu(GPU0);
            match self.stage.as_mut() {
                None => reverse(
                    gpu,
                    &f,
                    (h_mo, b_mo.ok_or_else(on_the_host)?),
                    strings,
                    (&vector, parity),
                    |built, bars, onto, host, scratch| {
                        walk(gpu, built, None, bars, onto, host, scratch)
                    },
                    (&mut self.arrays, &mut self.bars),
                    (h_bar, lambda.reborrow(), &mut part_mut(&mut self.y, 0, dim)),
                    &mut self.host,
                    &mut self.scratch,
                )?,
                Some(stage) => {
                    let (Some(b), LambdaAt::Host(at)) = (b_host.as_deref_mut(), lambda.reborrow())
                    else {
                        return Err(on_the_host());
                    };
                    let slots = stage.slots.len();
                    sc_adjoint_streamed(
                        gpu,
                        &f,
                        (h_mo, b),
                        strings,
                        (&vector, parity),
                        |built, source, bars, target, host, scratch| {
                            let onto = WalkOnto::Streamed(target);
                            walk(gpu, built, Some(source), bars, onto, host, scratch)
                        },
                        (&mut self.arrays, &mut self.bars),
                        (h_bar, at, &mut part_mut(&mut self.y, 0, dim)),
                        &mut self.host,
                        (
                            &mut part_mut(&mut stage.slots, 0, slots),
                            stage.ends.each_mut(),
                        ),
                        &mut self.scratch,
                    )?
                }
            }
        };

        // 2. A^corr, and z^c from it and ε.
        orbital_source(
            manager,
            (dims, basis),
            held,
            &f,
            c,
            (h_mo, part(h_bar, 0, mm), lambda.read()),
            (&mut part_mut(x, 0, mm), &mut self.a),
            &mut self.host,
            &mut self.scratch,
        )?;
        let stream = held.gpu(GPU0).stream();
        let end = home(&mut self.host, "nevpt2 Lagrangian's");
        let mut end = turn_read!(stream.download(end, &part(&self.a, 0, mm))?)?;
        let multipliers = zc::multipliers(&f, &end[..mm], &epsilon, inactive)?;
        end[..mm].copy_from_slice(inactive);
        self.host = Some(turn_read!(stream.upload(&mut self.z, end)?)?);

        // 3. Φ backwards, added onto E_corr's: corr + Φ field by field.
        let b_len = f.counts.aux * mm;
        let b_mo = match (b_mo, &b_host) {
            (Some(b_mo), _) => b_mo,
            (None, Some(b)) => BMo::Host(&b.as_deref().ok_or_else(on_the_host)?[..b_len]),
            (None, None) => return Err(on_the_host()),
        };
        let phi = zc::adjoint_batched(
            held.gpu(GPU0),
            &f,
            (h_mo, b_mo),
            (&mut self.sigma, strings),
            (&[1.0], vector),
            part(&self.z, 0, mm),
            (
                h_bar,
                lambda.reborrow(),
                &mut part_mut(&mut self.y, 0, dim),
                &mut self.w_act,
            ),
            (&mut self.host, &mut self.work[..]),
            &mut self.scratch,
        )?;

        // 4. X and A of E_corr + Φ.
        orbital_source(
            manager,
            (dims, basis),
            held,
            &f,
            c,
            (h_mo, part(h_bar, 0, mm), lambda.read()),
            (&mut part_mut(x, 0, mm), &mut self.a),
            &mut self.host,
            &mut self.scratch,
        )?;

        // 5. b_o = g + pack(A) and b_c = Q (y + y^c).
        let gpu = held.gpu(GPU0);
        Pairs::new(m, nc, f.counts.act)?.pack(gpu, &self.a, &mut self.packed)?;
        let stream = gpu.stream();
        let end = home(&mut self.host, "nevpt2 Lagrangian's");
        let (b_o, rest) = self.work.split_at_mut(count);
        let b_c = &mut rest[..dim];
        let end = turn_read!(stream.download(end, &part(&self.packed, 0, count))?)?;
        for ((b, g), a) in b_o.iter_mut().zip(gradient).zip(&end[..count]) {
            *b = g + a;
        }
        let end = turn_read!(stream.download(end, &part(&self.y, 0, dim))?)?;
        b_c.copy_from_slice(&end[..dim]);
        let end = turn_read!(stream.download(end, &vector)?)?;
        let along: f64 = end[..dim].iter().zip(&*b_c).map(|(c, y)| c * y).sum();
        for (b, c) in b_c.iter_mut().zip(&end[..dim]) {
            *b -= along * c;
        }
        self.host = Some(end);

        // 6. The Z-vector, one column, its unreduced residual held.
        let before = relaxed.counts();
        let (mut products, mut residuals) = ([0], [0.0]);
        self.block.solve(
            held,
            relaxed,
            (b_o, b_c, &[]),
            diagonal,
            tolerance,
            None,
            None,
            &mut Lambda {
                orbital: z_o,
                ci: z_c,
                theta: &mut [],
                products: &mut products,
                residuals: &mut residuals,
            },
        )?;
        log_zvector("nevpt2 Lagrangian", products[0], before, relaxed.counts());
        let residual = residuals[0];
        if residual.is_nan() || residual > tolerance {
            return Err(Error::numerical(format!(
                "nevpt2 Lagrangian: the Z-vector's unreduced residual is {residual:.3e} after {} \
                 products, above the response tolerance {tolerance:e}",
                products[0]
            )));
        }

        // 7. The gate, on the summed A.
        let over = Over {
            roots: vector,
            dim,
            weights: &[1.0],
            mix: &[1.0],
            omega: 1.0,
            zeta: &[],
            theta: &[],
        };
        let worst = match (self.gated, self.gate.as_mut()) {
            (true, Some(gate)) => gate.residues(
                manager,
                (dims, basis),
                held,
                &f,
                (c, h_ao),
                strings,
                &over,
                Source::Device(part(&self.a, 0, mm)),
                (z_o, z_c),
                &mut self.scratch,
            )?,
            _ => [0.0; 6],
        };
        let asymmetry = refuse(&worst)?;
        Ok(Lagrangian {
            energies,
            epsilon,
            multipliers,
            phi,
            products: products[0],
            residual,
            asymmetry,
        })
    }
}

impl GateSpans {
    /// The gate's tenants at `f`'s shape over `dims`, the CI's `dim` and
    /// `count` pairs ([`Spans::new`]'s); with `qd`'s roots z every root's
    /// and a host end holding the roots and z, the QD layout's. Without
    /// `gate`, those ρ's orbital gradient takes alone: Z, z, κ, the moved C
    /// and the root's RDMs empty, and two `n_mo²` host arrays. With `lent`
    /// no active-space scratch, the caller's lent at the carve.
    fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        f: &Functional,
        dims: &EriDims,
        (dim, count): (usize, usize),
        (qd, gate, lent): (Option<usize>, bool, bool),
    ) -> GateSpans {
        let (z_len, end) = match qd {
            Some(roots) => (roots * dim, 2 * roots * dim),
            None => (dim, dim),
        };
        let (n, m, a, q) = (dims.n_ao, f.n_mo(), f.counts.act, f.counts.aux);
        let (aa, a4) = (a * a, a.pow(4));
        let own = usize::from(gate);
        let lens = [
            own * count,
            own * z_len,
            dim,
            own * m * m,
            own * n * m,
            own * aa,
            own * a4,
            aa,
            a4,
            aa,
            a4,
            rdm::scratch_len(a, dim),
        ];
        GateSpans {
            device: lens.map(|len| device.span(len)),
            matrices: [m * m, m * m, m * m, count].map(|len| device.span(len)),
            active: (!lent).then(|| EriManager::active_space_scratch(device, dims, (m, a))),
            slab: pinned.span(q * a * m),
            end: pinned.span((m * m).max(count).max(own * end).max(2)),
            host: pinned.span((2 + 2 * own) * m * m),
        }
    }

    /// The tenants carved from `scratch`, the active-space scratch the
    /// layout's own or else `lent`.
    ///
    /// # Panics
    /// If the layout lays none and none is lent.
    fn carve<'a>(
        self,
        scratch: &'a Lease<'_>,
        lent: Option<ActiveSpaceScratch<DeviceScratch<'a, f64>>>,
    ) -> Gate<'a> {
        let dev = |span| scratch.device(GPU0, span);
        let own = self.active.map(|a| a.carve(scratch));
        let active = own.or(lent).expect(
            "nevpt2 Lagrangian: the streamed layout's gate is lent its active-space scratch \
             (Spans::carve_lent)",
        );
        Gate {
            device: self.device.map(dev),
            fock: FockAt {
                matrices: self.matrices.map(dev),
                active,
                slab: scratch.pinned(GPU0, self.slab),
                end: Some(scratch.pinned(GPU0, self.end)),
            },
            host: scratch.pinned(GPU0, self.host),
        }
    }
}

/// The doubles of the Lagrangian's one scratch each [`FockAt::run`]
/// takes at `f`'s shape over `n_ao` AO functions: the active-space
/// integrals at the moved C (`n_act²`, `n_act⁴` and two `n_mo² n_act²`)
/// and [`fock::build`]'s scratch.
fn fock_at_len(f: &Functional, n_ao: usize) -> usize {
    let (m, a) = (f.n_mo(), f.counts.act);
    a * a + a.pow(4) + 2 * m * m * a * a + fock::scratch_len(n_ao, m, a)
}

impl FockAt<'_> {
    /// The generalized Fock at the orbitals `c` and the RDMs `rdms`, into
    /// `into` (`n_mo²`, column-major), and with `gradient_into` its orbital
    /// gradient over the packed pairs: the active space at `c` and
    /// [`fock::build`] over it, its integrals and the build's scratch in
    /// the front of `room`, the Lagrangian's one scratch, idle while the
    /// gate runs ([`fock_at_len`]).
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the orbitals, the RDMs, the output and the room"
    )]
    fn run(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (h_ao, c, m): (Part<'_, f64>, Part<'_, f64>, usize),
        (nc, act): (usize, usize),
        (gamma, gamma2): (Part<'_, f64>, Part<'_, f64>),
        (into, gradient_into): (&mut [f64], Option<&mut [f64]>),
        room: &mut impl DeviceSliceMut<f64>,
    ) -> Result<()> {
        let FockAt {
            matrices,
            active,
            slab,
            end,
        } = self;
        let (aa, a4, ma) = (act * act, act.pow(4), m * m * act * act);
        let (h_eff, mut rest) = split_at_mut(room, aa);
        let (eri, mut rest) = split_at_mut(&mut rest, a4);
        let (ppaa, mut rest) = split_at_mut(&mut rest, ma);
        let (papa, mut rest) = split_at_mut(&mut rest, ma);
        let scratch = &mut part_mut(&mut rest, 0, fock::scratch_len(dims.n_ao, m, act));
        let mut out = ActiveSpaceInto {
            h_eff,
            eri,
            ppaa,
            papa,
        };
        let e_core = manager.active_space(
            dims,
            basis,
            held,
            (h_ao, c, m),
            (nc, act),
            0.0,
            (active, &mut slab[..]),
            &mut out,
        )?;
        let [inactive, active_f, generalized, gradient] = matrices;
        let count = gradient.len();
        let mut fock = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active_f, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let host = home(end, "nevpt2 gate's");
        let (_, host) = fock::build(
            manager,
            (dims, basis),
            held,
            (h_ao, c, m),
            (nc, act),
            (e_core, &out),
            (gamma, gamma2),
            (scratch, host),
            &mut fock,
        )?;
        let stream = held.gpu(GPU0).stream();
        let host = turn_read!(stream.download(host, &part(&fock.generalized, 0, m * m))?)?;
        into.copy_from_slice(&host[..m * m]);
        let host = match gradient_into {
            Some(g) => {
                let host = turn_read!(stream.download(host, &part(&fock.gradient, 0, count))?)?;
                g.copy_from_slice(&host[..count]);
                host
            }
            None => host,
        };
        *end = Some(host);
        Ok(())
    }
}

/// The Lagrangian the gate checks over the roots: their vectors, side by
/// side and `dim` long, the weights, the mix ρ at ω, ζ (a pair each, in
/// `root_pairs`' order) and Θ (a rotating pair each). One root is
/// weights, mix and ω all 1, no pair.
struct Over<'s> {
    roots: Part<'s, f64>,
    dim: usize,
    weights: &'s [f64],
    mix: &'s [f64],
    omega: f64,
    zeta: &'s [f64],
    theta: &'s [f64],
}

/// The gate's RDM tenants: one vector, one pair of RDMs and `rdm12`'s
/// scratch, onto which [`add_rdms`] adds into a sum.
type RdmTenants<'x, 'a> = (
    &'x mut DeviceScratch<'a, f64>,
    &'x mut DeviceScratch<'a, f64>,
    &'x mut DeviceScratch<'a, f64>,
    &'x mut DeviceScratch<'a, f64>,
);

/// `scale` times the RDMs of the vector `set` writes into the tenants'
/// vector, added onto `gamma_l` and `gamma2_l`.
#[allow(
    clippy::too_many_arguments,
    reason = "the strings, the tenants, the sums and the vector"
)]
fn add_rdms(
    gpu: &GpuResources,
    strings: (&DeviceStringSet, &DeviceStringSet),
    (shifted, tmp, tmp2, rdm_scratch): RdmTenants<'_, '_>,
    (gamma_l, gamma2_l): (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    (dim, aa, a4): (usize, usize, usize),
    set: impl FnOnce(&mut DeviceScratch<'_, f64>) -> Status,
    scale: f64,
) -> Status {
    set(shifted)?;
    rdm::rdm12(
        gpu,
        strings,
        CiLayout::Full,
        &[1.0],
        &part(shifted, 0, dim),
        tmp,
        tmp2,
        rdm_scratch,
    )?;
    let (two, four) = (Block::whole(&[aa]), Block::whole(&[a4]));
    permute(gpu, scale, (&part(tmp, 0, aa), &two), 1.0, (gamma_l, &two))?;
    permute(
        gpu,
        scale,
        (&part(tmp2, 0, a4), &four),
        1.0,
        (gamma2_l, &four),
    )
}

/// The mix's and ζ's RDMs, Σ ρ_r γ_r + Σ ζ_sr γ^(sr) and Γ alike, the pair's
/// symmetrized transition RDMs ¼ (γ(c_r + c_s) − γ(c_r − c_s)), into
/// `gamma_l` and `gamma2_l`, zeroed first.
fn mix_rdms(
    gpu: &GpuResources,
    strings: (&DeviceStringSet, &DeviceStringSet),
    rdms: RdmTenants<'_, '_>,
    (gamma_l, gamma2_l): (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    over: &Over<'_>,
    (aa, a4): (usize, usize),
) -> Status {
    let (shifted, tmp, tmp2, rdm_scratch) = rdms;
    let (dim, n) = (over.dim, over.mix.len());
    let stream = gpu.stream();
    stream.zero(&mut part_mut(gamma_l, 0, aa))?;
    stream.zero(&mut part_mut(gamma2_l, 0, a4))?;
    let one = Block::whole(&[dim]);
    for (r, &rho) in over.mix.iter().enumerate() {
        if rho != 0.0 {
            let root = part(&over.roots, r * dim, dim);
            add_rdms(
                gpu,
                strings,
                (&mut *shifted, &mut *tmp, &mut *tmp2, &mut *rdm_scratch),
                (&mut *gamma_l, &mut *gamma2_l),
                (dim, aa, a4),
                |v| stream.copy_device(v, &root),
                rho,
            )?;
        }
    }
    let root_pairs = (0..n).flat_map(|r| (r + 1..n).map(move |s| (r, s)));
    for ((r, s_), &z) in root_pairs.zip(over.zeta) {
        if z == 0.0 {
            continue;
        }
        let (cr, cs) = (
            part(&over.roots, r * dim, dim),
            part(&over.roots, s_ * dim, dim),
        );
        for sign in [1.0, -1.0] {
            add_rdms(
                gpu,
                strings,
                (&mut *shifted, &mut *tmp, &mut *tmp2, &mut *rdm_scratch),
                (&mut *gamma_l, &mut *gamma2_l),
                (dim, aa, a4),
                |v| {
                    stream.copy_device(v, &cr)?;
                    permute(gpu, sign, (&cs, &one), 1.0, (v, &one))
                },
                0.25 * sign * z,
            )?;
        }
    }
    Ok(())
}

impl Gate<'_> {
    /// The six blocks' largest |A^L_pq| (the module's "The symmetry gate")
    /// at the orbitals `c`, the core Hamiltonian `h_ao`, the Lagrangian
    /// `over` its roots over `strings`, A from `a` and the multipliers Z
    /// (`z_o`) and z (`z_c`, every root's), unrefused: F at the mix's and
    /// ζ's RDMs plus z's transition RDMs at the weights, Θ folded into z,
    /// its core ω times; F′ at the weighted RDMs. Each Fock in `room`
    /// ([`FockAt::run`]'s).
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, the Lagrangian, A, the multipliers and the room"
    )]
    #[allow(clippy::too_many_lines, reason = "the gate, term by term")]
    fn residues(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        f: &Functional,
        (c, h_ao): (Part<'_, f64>, Part<'_, f64>),
        strings: (&DeviceStringSet, &DeviceStringSet),
        over: &Over<'_>,
        a: Source<'_>,
        (z_o, z_c): (&[f64], &[f64]),
        room: &mut impl DeviceSliceMut<f64>,
    ) -> Result<[f64; 6]> {
        let (n, m, nc, act) = (dims.n_ao, f.n_mo(), f.frozen + f.counts.core, f.counts.act);
        let (mm, aa, a4, count) = (m * m, act * act, act.pow(4), z_o.len());
        let (dim, roots) = (over.dim, over.weights.len());
        let len = roots * dim;
        let Gate { device, fock, host } = self;
        let [
            dz_o,
            dz_c,
            shifted,
            kappa,
            moved,
            gamma,
            gamma2,
            gamma_l,
            gamma2_l,
            tmp,
            tmp2,
            rdm_scratch,
        ] = device;
        let (f_l, rest) = host.split_at_mut(mm);
        let (f_prime, rest) = rest.split_at_mut(mm);
        let (f_k, a_host) = rest.split_at_mut(mm);
        let a_host = &mut a_host[..mm];

        // A down; Z up; z up, Θ folded in: z_r += Θ_sr c_s, z_s −= Θ_sr c_r.
        let gpu = held.gpu(GPU0);
        let stream = gpu.stream();
        let mut up = home(&mut fock.end, "nevpt2 gate's");
        if let Source::Device(a) = &a {
            up = turn_read!(stream.download(up, a)?)?;
            a_host.copy_from_slice(&up[..mm]);
        }
        up[..count].copy_from_slice(z_o);
        up = turn_read!(stream.upload(&mut part_mut(dz_o, 0, count), up)?)?;
        if over.theta.is_empty() {
            up[..len].copy_from_slice(z_c);
        } else {
            up = turn_read!(stream.download(up, &over.roots)?)?;
            let (c_host, z) = up.split_at_mut(len);
            z[..len].copy_from_slice(z_c);
            let rotating = (0..roots)
                .flat_map(|r| (r + 1..roots).map(move |s| (r, s)))
                .zip(rotating_pairs(over.weights))
                .filter_map(|(pair, rotates)| rotates.then_some(pair));
            for ((r, s_), &t) in rotating.zip(over.theta) {
                for i in 0..dim {
                    z[r * dim + i] += t * c_host[s_ * dim + i];
                    z[s_ * dim + i] -= t * c_host[r * dim + i];
                }
            }
            up.copy_within(len..2 * len, 0);
        }
        fock.end = Some(turn_read!(stream.upload(&mut part_mut(dz_c, 0, len), up)?)?);
        let a = match a {
            Source::Host(a) => a,
            Source::Device(_) => &*a_host,
        };

        // The weighted RDMs, A^Z's; the Lagrangian's: the mix's and ζ's,
        // plus Σ_r w_r ½ (γ(c_r + z_r) − γ(c_r − z_r)).
        rdm::rdm12(
            gpu,
            strings,
            CiLayout::Full,
            over.weights,
            &over.roots,
            gamma,
            gamma2,
            rdm_scratch,
        )?;
        mix_rdms(
            gpu,
            strings,
            (&mut *shifted, &mut *tmp, &mut *tmp2, &mut *rdm_scratch),
            (&mut *gamma_l, &mut *gamma2_l),
            over,
            (aa, a4),
        )?;
        let one = Block::whole(&[dim]);
        for (r, &w) in over.weights.iter().enumerate() {
            let (cr, zr) = (part(&over.roots, r * dim, dim), part(dz_c, r * dim, dim));
            for sign in [1.0, -1.0] {
                add_rdms(
                    gpu,
                    strings,
                    (&mut *shifted, &mut *tmp, &mut *tmp2, &mut *rdm_scratch),
                    (&mut *gamma_l, &mut *gamma2_l),
                    (dim, aa, a4),
                    |v| {
                        stream.copy_device(v, &cr)?;
                        permute(gpu, sign, (&zr, &one), 1.0, (v, &one))
                    },
                    0.5 * sign * w,
                )?;
            }
        }
        fock.run(
            manager,
            (dims, basis),
            held,
            (h_ao, c, m),
            (nc, act),
            (part(gamma_l, 0, aa), part(gamma2_l, 0, a4)),
            (f_l, None),
            room,
        )?;
        // The core ω times: F is affine in the RDMs, F(0) the core's.
        if over.omega != 1.0 {
            let stream = held.gpu(GPU0).stream();
            stream.zero(&mut part_mut(tmp, 0, aa))?;
            stream.zero(&mut part_mut(tmp2, 0, a4))?;
            fock.run(
                manager,
                (dims, basis),
                held,
                (h_ao, c, m),
                (nc, act),
                (part(tmp, 0, aa), part(tmp2, 0, a4)),
                (f_k, None),
                room,
            )?;
            for (l, z) in f_l.iter_mut().zip(&*f_k) {
                *l += (over.omega - 1.0) * z;
            }
        }

        // F′ along C (1 + ε κ(Z)) at the weighted RDMs, by the stencil.
        f_prime.fill(0.0);
        let largest = z_o.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let pairs = Pairs::new(m, nc, act)?;
        if largest > 0.0 {
            pairs.unpack(held.gpu(GPU0), &part(dz_o, 0, count), kappa)?;
            let step = REACH / largest;
            // `Pairs::new` held n_mo² within an i32, and n_ao ≤ n_mo² here.
            let blas = |what: &str, extent: usize| {
                i32::try_from(extent).map_err(|_| {
                    Error::config(format!(
                        "nevpt2 gate: {what} of {extent} is past the BLAS's 32-bit dispatch"
                    ))
                })
            };
            let (ni, mi) = (blas("n_ao", n)?, blas("n_mo", m)?);
            for (offset, weight) in STENCIL {
                let e = offset * step;
                let gpu = held.gpu(GPU0);
                gpu.stream().copy_device(moved, &c)?;
                gpu.gemm(
                    OP_N, OP_N, ni, mi, mi, e, &c, ni, &*kappa, mi, 1.0, moved, ni,
                )?;
                fock.run(
                    manager,
                    (dims, basis),
                    held,
                    (h_ao, part(moved, 0, n * m), m),
                    (nc, act),
                    (part(gamma, 0, aa), part(gamma2, 0, a4)),
                    (f_k, None),
                    room,
                )?;
                for (p, v) in f_prime.iter_mut().zip(&*f_k) {
                    *p += weight * v / (12.0 * step);
                }
            }
            // The frame term's G = 2 (F − Fᵀ) at the weighted RDMs at C,
            // into F_k.
            fock.run(
                manager,
                (dims, basis),
                held,
                (h_ao, c, m),
                (nc, act),
                (part(gamma, 0, aa), part(gamma2, 0, a4)),
                (f_k, None),
                room,
            )?;
        }

        // Each block's largest |A^L_pq|, p > q; on the non-redundant blocks
        // with the frame term ½ [κ(Z), G]_pq.
        let g = |p: usize, q: usize| 2.0 * (f_k[p + m * q] - f_k[q + m * p]);
        // κ(Z)_pq from the packed Z, as `Pairs::unpack` lays it: Z_pq at
        // p > q, −Z_qp at p < q, 0 within a space.
        let kappa_at = |p: usize, q: usize| {
            if p > q {
                pairs.position(p, q).map_or(0.0, |at| z_o[at])
            } else {
                pairs.position(q, p).map_or(0.0, |at| -z_o[at])
            }
        };
        let first = [0, nc, nc + act, m];
        let mut worst = [0.0_f64; 6];
        for (k, &(row, col, _)) in BLOCKS.iter().enumerate() {
            for q in first[col]..first[col + 1] {
                for p in first[row].max(q + 1)..first[row + 1] {
                    let (pq, qp) = (p + m * q, q + m * p);
                    let mut value =
                        2.0 * (f_l[pq] - f_l[qp]) + 2.0 * (f_prime[pq] - f_prime[qp]) + a[pq];
                    if row != col && largest > 0.0 {
                        value += 0.5
                            * (0..m)
                                .map(|r| kappa_at(p, r) * g(r, q) - g(p, r) * kappa_at(r, q))
                                .sum::<f64>();
                    }
                    worst[k] = worst[k].max(value.abs());
                }
            }
        }
        Ok(worst)
    }

    /// b_o's Fock part, g^ρ + Σ ζ_sr g^(sr), into `into` over the packed
    /// pairs (the module's "The QD Lagrangian in the W form", step 5): one
    /// [`FockAt::run`] at γ_ρ + Σ ζ_sr γ^(sr) and Γ alike, less (1 − ω)
    /// times one at zero RDMs, each in `room` ([`FockAt::run`]'s).
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager's call, the point, the Lagrangian, the output and the room"
    )]
    fn rho_gradient(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        f: &Functional,
        (c, h_ao): (Part<'_, f64>, Part<'_, f64>),
        strings: (&DeviceStringSet, &DeviceStringSet),
        over: &Over<'_>,
        into: &mut [f64],
        room: &mut impl DeviceSliceMut<f64>,
    ) -> Result<()> {
        let (m, nc, act) = (f.n_mo(), f.frozen + f.counts.core, f.counts.act);
        let (mm, aa, a4) = (m * m, act * act, act.pow(4));
        let Gate { device, fock, host } = self;
        let [
            _,
            _,
            shifted,
            _,
            _,
            _,
            _,
            gamma_l,
            gamma2_l,
            tmp,
            tmp2,
            rdm_scratch,
        ] = device;
        let (f_host, rest) = host.split_at_mut(mm);
        let g0 = &mut rest[..into.len()];
        mix_rdms(
            held.gpu(GPU0),
            strings,
            (&mut *shifted, &mut *tmp, &mut *tmp2, &mut *rdm_scratch),
            (&mut *gamma_l, &mut *gamma2_l),
            over,
            (aa, a4),
        )?;
        fock.run(
            manager,
            (dims, basis),
            held,
            (h_ao, c, m),
            (nc, act),
            (part(gamma_l, 0, aa), part(gamma2_l, 0, a4)),
            (f_host, Some(into)),
            room,
        )?;
        if over.omega != 1.0 {
            let stream = held.gpu(GPU0).stream();
            stream.zero(&mut part_mut(tmp, 0, aa))?;
            stream.zero(&mut part_mut(tmp2, 0, a4))?;
            fock.run(
                manager,
                (dims, basis),
                held,
                (h_ao, c, m),
                (nc, act),
                (part(tmp, 0, aa), part(tmp2, 0, a4)),
                (f_host, Some(g0)),
                room,
            )?;
            for (g, z) in into.iter_mut().zip(&*g0) {
                *g -= (1.0 - over.omega) * z;
            }
        }
        Ok(())
    }
}

/// Below this two QD states are one: u_K has no derivative there.
const STATE_GAP: f64 = 1e-8;

/// QD state `k`'s W = u_k u_kᵀ (`n²`, `W_MN` at `M + n N`), the state form
/// [`Tenants::qd_lagrangian`] takes (`docs/nevpt2_gradient.md`, "The QD
/// functional and its Lagrangian"), from H_eff's `eigenvalues` and
/// `eigenvectors` (column k at `k n`), as `nevpt2::state`'s
/// quasi-degenerate step leaves them; and H_eff's smallest gap, the
/// `heff_gap` beside it. A sign of u_k drops out of W.
///
/// ```
/// use fb_mcscf::nevpt2::lagrangian::state;
///
/// let (s, c) = (0.6_f64, 0.8_f64);
/// let (w, gap) = state(&[-1.0, -0.5], &[c, s, -s, c], 1).unwrap();
/// assert!((w[0] - s * s).abs() < 1e-15 && (w[1] + s * c).abs() < 1e-15);
/// assert_eq!(gap, 0.5);
/// ```
///
/// # Errors
/// `Numerical` naming both states for a state within 1e-8 hartree of
/// another, or an eigenvalue not finite.
#[debug_requires(
    le!(1, eigenvalues.len()) && lt!(k, eigenvalues.len()),
    "a state, and k one of them"
)]
#[debug_requires(
    eq!(eigenvectors.len(), eigenvalues.len() * eigenvalues.len()),
    "an eigenvector a state"
)]
pub fn state(eigenvalues: &[f64], eigenvectors: &[f64], k: usize) -> Result<(Vec<f64>, f64)> {
    let n = eigenvalues.len();
    let mut gap = f64::INFINITY;
    for i in 0..n {
        for j in i + 1..n {
            let d = (eigenvalues[j] - eigenvalues[i]).abs();
            let near = !d.is_finite() || d < STATE_GAP;
            if near && (i == k || j == k) {
                return Err(Error::numerical(format!(
                    "nevpt2 QD state: states {i} and {j} of H_eff are {d:.3e} hartree apart, \
                     under {STATE_GAP:e}: the state's eigenvector has no derivative there"
                )));
            }
            gap = gap.min(d);
        }
    }
    let u = &eigenvectors[k * n..(k + 1) * n];
    let w = (0..n * n).map(|at| u[at % n] * u[at / n]).collect();
    Ok((w, gap))
}

/// The refusal of the streamed layout handed B or Λ whole on gpu0.
fn on_the_host() -> Error {
    Error::config("nevpt2 Lagrangian: the streamed layout takes B and Λ on the host")
}

/// The refusal of a streamed form called on tenants laid out resident.
fn not_streamed() -> Error {
    Error::config(
        "nevpt2 Lagrangian: a streamed form over tenants not the streamed layout, \
         Spans::streamed's",
    )
}

/// W's and the weights' refusal before a QD Lagrangian (the module's "The
/// QD Lagrangian in the W form", step 1): ω = tr W, 1 or 0.
fn check_w(w: &[f64], weights: &[f64]) -> Result<f64> {
    let n = weights.len();
    let refuse = |why: String| Err(Error::config(format!("nevpt2 QD Lagrangian: {why}")));
    if w.len() != n * n {
        return refuse(format!(
            "W holds {} elements, not the {n} × {n} of the roots",
            w.len()
        ));
    }
    if let Some(v) = w.iter().find(|v| !v.is_finite()) {
        return refuse(format!("W holds {v}, not finite"));
    }
    for r in 0..n {
        for s in 0..r {
            let gap = (w[r + n * s] - w[s + n * r]).abs();
            if gap > W_SYMMETRY {
                return refuse(format!(
                    "W is not symmetric: W_{r}{s} and W_{s}{r} differ by {gap:.3e}, past \
                     {W_SYMMETRY:e}"
                ));
            }
        }
    }
    if let Some(r) = weights
        .iter()
        .position(|&x| x.is_nan() || x < ROTATION_WEIGHT_TOLERANCE)
    {
        return refuse(format!(
            "the weights {weights:?} hold root {r}'s under {ROTATION_WEIGHT_TOLERANCE:e}: it \
             has no CI row to divide into"
        ));
    }
    let trace: f64 = (0..n).map(|r| w[r + n * r]).sum();
    if (trace - 1.0).abs() <= W_SYMMETRY {
        return Ok(1.0);
    }
    if trace.abs() <= W_SYMMETRY {
        return Ok(0.0);
    }
    refuse(format!(
        "tr W is {trace}, neither 1 (a state) nor 0 (a coupling) within {W_SYMMETRY:e}"
    ))
}

/// Whether the symmetric `n × n` `w` is a state's, W² = W within
/// [`W_SYMMETRY`] an element: at trace 1, u uᵀ for a unit u.
fn is_state(w: &[f64], n: usize) -> bool {
    (0..n * n).all(|at| {
        let (i, j) = (at % n, at / n);
        let square: f64 = (0..n).map(|k| w[i + n * k] * w[k + n * j]).sum();
        (square - w[at]).abs() <= W_SYMMETRY
    })
}

/// The uniform Lagrangian's W ([`check_w`]'s ω): a state's, trace 1 and
/// W² = W within [`W_SYMMETRY`], or a coupling's, trace 0.
fn uniform_w(w: &[f64], weights: &[f64]) -> Result<f64> {
    let omega = check_w(w, weights)?;
    if omega == 1.0 && !is_state(w, weights.len()) {
        return Err(Error::config(
            "nevpt2 QD Lagrangian: the uniform perturber space's takes a state's W, u uᵀ, or \
             a coupling's, of trace 0",
        ));
    }
    Ok(omega)
}

/// The uniform space's pairs at `w` of trace `omega`
/// (`docs/nevpt2_gradient.md`, "The uniform perturber space"), every pair
/// r < s from `overlaps` (M_ij = c_i · ȳ_j at `i + n j`, ȳ without the
/// reference block's): into `tau` the whole functional's τ_sr = c_s · ȳ_r
/// − c_r · ȳ_s + 2 W_rs (E_s − E_r), a rotation row's, and into `zeta`
/// E\[W\]'s reference block whole, Σ W_rs ⟨c_r|H|c_s⟩'s ζ_sr = 2 W_rs. At
/// a state's W an equal-weight pair takes no ζ of its own, max |τ_sr|
/// over them returned; at a coupling's, after [`split_pairs`]' refusal,
/// its ζ_sr is 2 W_rs − τ_sr / (E_s − E_r), and 0 is returned.
fn uniform_pairs(
    overlaps: &[f64],
    (weights, energies, w, omega): (&[f64], &[f64], &[f64], f64),
    (tau, zeta): (&mut [f64], &mut [f64]),
) -> Result<f64> {
    let coupling = omega == 0.0;
    if coupling {
        split_pairs(overlaps, (weights, energies), (tau, zeta))?;
    }
    let n = weights.len();
    let pairs = (0..n).flat_map(|r| (r + 1..n).map(move |s| (r, s)));
    let mut worst = 0.0_f64;
    for (at, ((r, s), rotates)) in pairs.zip(rotating_pairs(weights)).enumerate() {
        let (w_rs, gap) = (2.0 * w[r + n * s], energies[s] - energies[r]);
        tau[at] = overlaps[s + n * r] - overlaps[r + n * s] + w_rs * gap;
        zeta[at] = match (rotates, coupling) {
            (false, true) => w_rs - tau[at] / gap,
            _ => w_rs,
        };
        if !rotates && !coupling {
            worst = worst.max(tau[at].abs());
        }
    }
    Ok(worst)
}

/// The gate's refusal of `worst`, the first block past the bar in
/// [`BLOCKS`]' order.
fn refuse(worst: &[f64; 6]) -> Result<[f64; 6]> {
    for (k, &(_, _, name)) in BLOCKS.iter().enumerate() {
        if worst[k].is_nan() || worst[k] > ASYMMETRY {
            return Err(Error::numerical(format!(
                "nevpt2 Lagrangian's gate: X^L is not symmetric on its {name} block, max \
                 |X^L − X^Lᵀ| {:.3e} past {ASYMMETRY:e}",
                worst[k]
            )));
        }
    }
    Ok(*worst)
}

#[cfg(test)]
mod tests {
    use super::check_w;
    use fb_core::error_handling::ErrorKind;

    /// The W form's refusals (`docs/nevpt2_gradient.md`, "The QD
    /// functional and its Lagrangian", its rules row's check): each constructed W or weight is
    /// `InvalidConfig`, naming what is wrong; a W of trace 1 and one of
    /// trace 0 are taken at ω 1 and 0.
    /// A QD state within 1e-8 hartree of another is refused, naming both
    /// (`docs/nevpt2_gradient.md`, "The QD functional and its
    /// Lagrangian"): a constructed H_eff spectrum 5e-9 apart.
    #[test]
    fn a_qd_state_within_the_floor_of_another_is_refused_naming_both() {
        let u = [1.0, 0.0, 0.0, 1.0];
        for k in [0, 1] {
            let e = super::state(&[-1.0, -1.0 + 5e-9], &u, k).expect_err("a degenerate pair");
            assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
            assert!(e.to_string().contains("states 0 and 1"), "{e}");
        }
        let (w, gap) = super::state(&[-1.0, -1.0 + 2e-8], &u, 0).unwrap();
        assert_eq!(
            (w.as_slice(), gap > 1e-8),
            (&[1.0, 0.0, 0.0, 0.0][..], true)
        );
    }

    #[test]
    fn a_wrong_w_or_weight_is_refused() {
        let weights = [0.5, 0.5];
        let good = [0.6, 0.2, 0.2, 0.4];
        assert_eq!(check_w(&good, &weights).unwrap(), 1.0);
        assert_eq!(check_w(&[0.3, 0.1, 0.1, -0.3], &weights).unwrap(), 0.0);
        let cases: [(&[f64], &[f64], &str); 5] = [
            (&[1.2, 0.2, 0.2, 0.8], &weights, "tr W is 2"),
            (&good[..3], &weights, "W holds 3 elements"),
            (&[0.6, 0.2, 0.2 + 1e-11, 0.4], &weights, "not symmetric"),
            (&[0.6, f64::NAN, f64::NAN, 0.4], &weights, "not finite"),
            (&good, &[1.0 - 1e-9, 1e-9], "under 1e-8"),
        ];
        for (w, weights, why) in cases {
            let e = check_w(w, weights).expect_err(why);
            assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}");
            assert!(e.to_string().contains(why), "{why}: {e}");
        }
    }

    /// The uniform Lagrangian's W and pairs (`docs/nevpt2_gradient.md`,
    /// "The uniform perturber space", its rules row's check): a W of
    /// trace ½, and one of trace 1 not a state's, are `InvalidConfig`; at
    /// a coupling's W^PQ an equal-weight pair 5e-9 hartree apart is
    /// `Numerical`, naming both roots, which a state's W takes, and a pair
    /// 0.25 apart's ζ is 2 W_rs − τ_sr / (E_s − E_r).
    #[test]
    fn a_uniform_w_of_neither_kind_and_a_degenerate_pair_at_a_coupling_are_refused() {
        let weights = [0.5, 0.5];
        // u = (0.8, 0.6) and v = (−0.6, 0.8): u uᵀ and ½ (u vᵀ + v uᵀ).
        let (state, coupling) = ([0.64, 0.48, 0.48, 0.36], [-0.48, 0.14, 0.14, 0.48]);
        assert_eq!(super::uniform_w(&state, &weights).unwrap(), 1.0);
        assert_eq!(super::uniform_w(&coupling, &weights).unwrap(), 0.0);
        for (w, why) in [
            ([0.25, 0.1, 0.1, 0.25], "tr W is 0.5"),
            ([0.6, 0.2, 0.2, 0.4], "a state's W"),
        ] {
            let e = super::uniform_w(&w, &weights).expect_err(why);
            assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}");
            assert!(e.to_string().contains(why), "{why}: {e}");
        }
        // M_10 − M_01 = τ^C = 0.2.
        let overlaps = [0.0, 0.3, 0.1, 0.0];
        let (mut tau, mut zeta) = ([0.0], [0.0]);
        let close = [-1.0, -1.0 + 5e-9];
        let at = (&weights[..], &close[..], &coupling[..], 0.0);
        let e = super::uniform_pairs(&overlaps, at, (&mut tau, &mut zeta))
            .expect_err("a degenerate pair at W^PQ");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(e.to_string().contains("roots 0 and 1"), "{e}");
        let at = (&weights[..], &close[..], &state[..], 1.0);
        let worst = super::uniform_pairs(&overlaps, at, (&mut tau, &mut zeta)).unwrap();
        assert!(
            (worst - 0.2).abs() < 1e-8 && zeta[0] == 0.96,
            "{worst} {zeta:?}"
        );
        // τ = 0.2 + 0.28 · 0.25, ζ = 0.28 − τ / 0.25 = −τ^C / 0.25.
        let at = (&weights[..], &[-1.0, -0.75][..], &coupling[..], 0.0);
        let worst = super::uniform_pairs(&overlaps, at, (&mut tau, &mut zeta)).unwrap();
        assert_eq!(worst, 0.0);
        assert!((tau[0] - 0.27).abs() < 1e-15, "{tau:?}");
        assert!((zeta[0] + 0.8).abs() < 1e-14, "{zeta:?}");
    }
}
