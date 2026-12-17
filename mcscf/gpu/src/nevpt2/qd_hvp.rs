//! QD-NEVPT2's second order, SC-QD's and PC-QD's: the Hessian-vector product of the
//! couplings' adjoint, the tangent of
//! [`sc_effective_hamiltonian_adjoint`](super::sc_adjoint::sc_effective_hamiltonian_adjoint)'s
//! bars along directions of every pair's inputs, forward over that reverse
//! pass at fixed multipliers. The port of `sc_effective_hamiltonian_hvp`
//! (`cpp-final:src/nevpt2/energy/reverse.cpp`; the energy README's "The
//! SC-QD Hessian-vector product"), for the QD Hessian (`docs/nevpt2_hessian.md`, "The Hessian-vector product"):
//! [`sc_effective_hamiltonian_hvp_partnered`], with each direction's
//! [`QdEmptyReport`], and [`sc_effective_hamiltonian_hvp`], its no-partner
//! call, over the scratch [`sc_effective_hamiltonian_hvp_scratch`] sizes.
//! At one root and W = 1 they are
//! [`class_energies_hvp_partnered`](super::sc_hvp::class_energies_hvp_partnered)
//! and [`class_energies_hvp`](super::sc_hvp::class_energies_hvp). PC-QD's
//! is [`pc_effective_hamiltonian_hvp`], over
//! [`pc_effective_hamiltonian_hvp_scratch`]'s ("PC-QD" below).
//!
//! # One finish for every coupling
//!
//! L = Σ_IN W_IN C_IN. Per perturber t of a finished class, the coupling
//! with ket N is g = −T N / d, d = N Δ + H over ket N's own tables (N, H,
//! Δ), T the mean T̄_IN of the two ordered pairs' packed norms, and the
//! diagonal is the same g at T = N. g is linear in T, so with τ = Σ_I W_IN
//! T̄_IN (T̄_NN = N) and c = −N / d ket N's amplitude, the reverse pass's
//! multipliers are
//!
//! ```text
//! P = −τ H / d² + W_NN c     Q = τ N / d²     R = τ N² / d²      on N's own N, H, Δ
//! B_MN = ½ (W_MN c^N + W_NM c^M)                                  on each ordered norm of {M, N}
//! ```
//!
//! exactly what [`sc_effective_hamiltonian_adjoint`](super::sc_adjoint::sc_effective_hamiltonian_adjoint)
//! seeds (its own walk's Park Eqs. 36–38 at W_NN plus the couplings' share
//! A = Σ_{I≠N} W_IN T̄ c² through D). A one-function class has
//! c = −1 / (Δ + η) whatever the ket's norm, so P = W_NN c, Q = 0, R = τ c² and η̄ = Σ R
//! onto its blocks as `a Y ∂X + (a X + b Y) ∂Y`, a = η̄ / S and b = −2 η a.
//! A perturber the energy's guard drops (|N| ≤ 1e-14) has c = 0 and no
//! multiplier, as the energy leaves it.
//!
//! # The two terms
//!
//! The bars are Σ over the tables of a multiplier times the table's
//! derivative, so their tangent along a direction ẋ is two terms:
//!
//! - **the multipliers' tangent**, written analytically from (Ṫ, Ṅ, Ḣ, Δ̇),
//!   ḋ = Ṅ Δ + N Δ̇ + Ḣ and τ̇ = Σ_I W_IN Ṫ̄_IN (Ṫ̄_NN = Ṅ):
//!
//!   ```text
//!   Ṗ = −(τ̇ H + τ Ḣ) / d² + 2 τ H ḋ / d³ + W_NN ċ,   ċ = −Ṅ / d + N ḋ / d²
//!   Q̇ = (τ̇ N + τ Ṅ) / d² − 2 τ N ḋ / d³
//!   Ṙ = (τ̇ N² + 2 τ N Ṅ) / d² − 2 τ N² ḋ / d³
//!   Ḃ_MN = ½ (W_MN ċ^N + W_NM ċ^M)
//!   ```
//!
//!   (a one-function class's ċ = c² (Δ̇ + η̇), Ṗ = W_NN ċ, Ṙ = τ̇ c² + 2 τ c
//!   ċ, and (ȧ, ḃ) from η̄̇ = Σ Ṙ, η̇ and Ṡ), and one reverse pass at those
//!   multipliers takes them onto every bar: each ket's own walk under
//!   [`Seed::Fixed`](super::sc_adjoint), each ordered pair's norm walk
//!   under `Seed::Transition`;
//! - **the bars at fixed multipliers, differentiated**: the six shifted
//!   passes of each walk at its base multipliers, by
//!   [`super::sc_hvp`]'s weights, which also give Ṫ, Ṅ, Ḣ, Δ̇, ⟨X, Y⟩˙ and
//!   Ṡ from what each pass read.
//!
//! # Exact by degree, not a difference
//!
//! Along a line of a walk's inputs ([`EnergyInputs`] and the five B blocks)
//! at fixed multipliers, every N, H and T table is a polynomial of degree at
//! most six and the bars of degree at most five ([`super::sc_hvp`], "Exact
//! by degree, not a difference"); a transition entry's norm walk reads the
//! same slabs and blocks as an own walk's norm. So the seven-point weights
//! are the derivative exactly, the step chosen for rounding alone, each
//! entry its own (each ordered pair moves its own transition RDMs, and each
//! norm's derivative is exact at any step), and no generated reference
//! holds them. It does not hold for the multipliers, which recompute from
//! the tables, nor for Sijrs along ε̇: those are analytic.
//!
//! # The walk
//!
//! Once a call: each ket's own reads and each ordered pair's norms, at zero
//! multipliers. Then per direction: each ket's six shifted own passes at
//! its base multipliers; each ordered pair's six shifted norm passes at its
//! base B and one at Ḃ, its transition dm1, dm2 and dm3 bars' tangent, which
//! the pair's passes alone write, handed to the callback before the next
//! pair; each ket's own pass at the multipliers' tangent; and Sijrs's,
//! which reads no RDM, as [`super::sc_hvp`]'s at weight tr W (the bars are
//! linear in it). The shared fields' bars land on the direction's first
//! state's set, each state's own RDMs' on its own, as the reverse pass
//! lays them.
//!
//! # Empty perturbers
//!
//! **Empty** is the energy's guard, |N| ≤ 1e-14 on ket N's own tables
//! (`docs/nevpt2_hessian.md`, "SC": a null-norm perturber the guard keeps,
//! #3430, is not empty). A direction u **populates** one
//! by [`super::sc_hvp`]'s rule over ket N's tables: its N^uu, the seven-point
//! second difference of the ket's six shifted own passes, above
//! [`POPULATED`] of the ket's population scale ([`EmptyReport::scale`]
//! over the ket's finished classes). Such a perturber takes the ray's limit
//! (`cpp-final`'s K6) in every coupling with ket N, whatever W weighs it,
//! at T̄ = −1 / (Δ + η), η = H^uu / N^uu:
//!
//! - **on the diagonal**, [`super::sc_hvp`]'s P̄ = 2T̄ + ΔT̄² and Q̄ = T̄² at
//!   W_NN;
//! - **in coupling (M, N)**, T̄ on T, in the ordered pairs' shifted passes;
//!   and where the bra's tuple is empty too, T, N and H are all of second
//!   order along u and the coupling is the quadratic form T̄ T^uu, its N's
//!   and H's multipliers −ρ η T̄² and ρ T̄² at W_MN, ρ = T^uu / N^uu. T^uu is
//!   the mean of the two ordered pairs' T second tables, the seven-point
//!   second difference of their six shifted norm passes: exact by degree,
//!   as N^uu is, so no generated reference holds it;
//! - **where the bra's tuple is populated**, T is of first order along u
//!   (Eq. `qd-scfail`), T / N grows as 1/s and N's and H's multipliers have
//!   no limit: only T̄ on T is formed.
//!
//! The ket's own multipliers at the limit go through six more shifted own
//! passes along u at those multipliers alone, as [`super::sc_hvp`]'s; no
//! multipliers' tangent is taken on them. The couplings' share of ⟨u, HVP
//! u⟩ is [`QdEmptyReport::coupling_k6`]. An empty perturber the direction
//! leaves empty keeps zero multipliers.
//!
//! **Partners** ([`sc_effective_hamiltonian_hvp_partnered`]): along a pair
//! (u, v), u a direction and v its partner, a tuple both populate on ket
//! N's tables takes the mean of η_u and η_v in every ray's limit above,
//! and every ket is scored twice, whatever W weighs it (a state W does not
//! weigh still enters through h_PQ):
//!
//! - **the diagonal**, [`super::sc_hvp`]'s weighted defect over ket N's own
//!   tables, ρ_τ = max(|η_u − η_v|, 2 |κ − c η|) / |Δ + η| at unit
//!   populations by the tuple's share of the pair's Hessian over S, by the
//!   same scoring ([`EmptyReport::defects`]);
//! - **the coupling** (M, N), per bra M: the same ρ_τ by the tuple's share of
//!   the coupling's first order, max(|Ṫ_u|, |Ṫ_v|) / |Δ + η|, Ṫ the mean of
//!   the two ordered pairs' T tangents, over the largest such share over
//!   ket N's tuples (a kept one's η its own), so a tuple with a zero
//!   transition tangent scores zero ([`QdEmptyReport::coupling_defects`]).
//!   Where the bra's tuple is populated, the coupling is of first order along
//!   the pair (Eq. `qd-scfail`) and has a Hessian there only where H is
//!   proportional to N.
//!
//! Past 1e-6 (`cpp-final`'s `kEmptyDefectTolerance`) the call fails
//! `Numerical`, every refused pair of the call named in one error, the
//! couplings' first. Deciding which coordinates break the symmetry and
//! taking them as each other's partners is the assembly's.
//!
//! # The rounding report
//!
//! Each ket's [`EmptyReport`] carries the largest [`Rounding`], ρ_t =
//! σ_t / |N_t|, over its own tables' kept perturbers, Sijrs and the
//! one-function classes skipped, where W weighs the ket (Σ_I |W_IJ| > 0),
//! none where it does not: the conditioning of the walks its couplings
//! read (`docs/nevpt2_hessian.md`, "SC"). The tables are the point's, so
//! every direction reports the same; refusing past the bar is the
//! assembly's.
//!
//! # PC-QD
//!
//! PC-QD's couplings run backwards in each ket's walk
//! ([`super::pc_adjoint`], "PC-QD"), so their tangent is each ket's class
//! product with its bras beside it,
//! [`class_couplings_hvp_at`] (the
//! one body whose n = 1, weight-1 case is the one-root product), per
//! direction, ket J and class with a solve: J at W_JJ, each bra I's pair
//! (J, I) at W_IJ, every entry along its own direction, always with the
//! kept span's rotation ([`super::pc_hvp`], "PC-QD"). Ket J's row of pairs'
//! transition bars' tangent is handed over after its classes, as the
//! reverse hands them, and Sijrs, which reads no RDM, is SC-QD's at tr W
//! above. Each ket's base walk is the caller's: the walk backwards that
//! gives the bars at the point keeps them (`class_couplings_walk` with its
//! report on and its matrices kept), as the one-root product's base walks
//! are its caller's, so no walk runs twice. PC has no empty perturbers. A
//! ket kept below [`KEPT`](super::pc_lift::KEPT) in a class with a solve is refused before the
//! walk, naming the state and the class.
//!
//! **The Schur lift on every model state** is
//! [`pc_effective_hamiltonian_lifts`] (the gradient README's "The Schur
//! lift on every model state"), per direction, ket N and class with a
//! solve: [`class_couplings_lift`] along N's own path on the root set,
//! c_N(t) = e^{tK} c_N, K the generator of the raw {ċ_r} as the QD
//! products take it (u_r = ċ_r − ½ Σ_s c_s (c_s·ċ_r + c_r·ċ_s)). Its RDMs'
//! first derivative is the QD builders' tangent's own pair (N, N), and its
//! second
//!
//! ```text
//! Γ″ = Γ(K u_N, c_N) + Γ(c_N, K u_N) + 2 Γ(u_N, u_N),
//! K u_N = Σ_r [u_r (c_r·u_N) − c_r (ξ_r·u_N)],   ξ_r = u_r − Σ_s c_s (c_s·u_r),
//! ```
//!
//! which at n = 1 is the sphere's 2 Γ(u, u) − 2 |u|² Γ(c, c). Each ket is
//! lifted whatever W weighs it but one the direction moves only at round-off
//! (|u_N|² at most `dim ε²` of the largest |u_r|², reported as no lift), its ℓ reported per |u_N|² and t* in the
//! direction's own units, and its null modes' first-order overlap with
//! every other state's rows beside it ([`PcQdLifts`]).
//! [`PcQdLifts::refused`] gives the first (bra, ket, class) block past
//! [`LIFT_OVERLAP`] along a direction and its partner, the direction itself
//! without one, ket-major then bra then class as `cpp-final`'s product
//! stops at it (#4216); the error that names it is the caller's. The lifts are in
//! the point's sign gauge (#1203): within one run they repeat, and nothing
//! committed reads them.
//!
//! | C++ (`free_breakfast::nevpt2`) | Here |
//! |---|---|
//! | `pc_effective_hamiltonian_hvp`, `pc_couplings_hvp` at n states | [`pc_effective_hamiltonian_hvp`] over the caller's base walks |
//! | `pc_effective_hamiltonian_hvp_footprint` | [`pc_effective_hamiltonian_hvp_scratch`] |
//! | `qd_pc_hessian_product`'s `lifts`, `lift_steps` and `overlaps` | [`pc_effective_hamiltonian_lifts`], [`PcQdLifts`], over [`pc_effective_hamiltonian_lifts_scratch`] |
//! | the lift's block refusal | [`PcQdLifts::refused`], [`LiftBlock`] |
//! | `sc_effective_hamiltonian_hvp` without partners | [`sc_effective_hamiltonian_hvp`] |
//! | `ScEffectiveHamiltonianHvp`'s `rounding`, `rounding_at` and `rounding_norm`, `norm_rounding` | each ket's [`EmptyReport::rounding`], [`Rounding`] |
//! | `sc_effective_hamiltonian_hvp` with `partners`, `ScEffectiveHamiltonianHvp`'s `populated`, `defect`, `coupling_defect` and `coupling_k6` | [`sc_effective_hamiltonian_hvp_partnered`], [`QdEmptyReport`] |
//! | `empty_defect`, the coupling's first-order scale, `kEmptyDefectTolerance` | [`super::sc_hvp`]'s partner scores, the coupling's share of its first order, 1e-6 |
//! | `pair_second_tables` | the ordered pairs' shifted norm passes' reads by the seven-point second difference |
//! | `sc_effective_hamiltonian_hvp_footprint` | [`sc_effective_hamiltonian_hvp_scratch`] |
//! | `sc_effective_hamiltonian_tangent`'s Ṫ, Ṅ, Ḣ, Δ̇ | the shifted passes' reads, by the exact weights |
//! | `fixed_adjoint`, `pair_fixed_adjoint` | `Seed::Fixed` and `Seed::Transition` through the reverse's own walks |
//! | Eq. qd-scfinish's ten second derivatives | the multipliers' tangent above |
//! | `sijrs_hvp` at Σ_J H̄_JJ | Sijrs's shifted passes at tr W and its analytic walk along tr W ε̇ |

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::scope;

use fb_ci::rdm::{Parity, rdm3_scratch_len, trans_rdm3};
use fb_ci::strings::DeviceStringSet;
use fb_recipes::einsum::{Block, permute};

use super::adjoint::{put, read};
use super::integrals::{Counts, MoBlocks};
use super::pc_adjoint::{Held, HeldField, matrices_len, transition_matrices_len};
use super::pc_hvp::{Rotation, class_couplings_hvp_at, couplings_hvp_scratch};
use super::pc_lift::{LIFT_OVERLAP, Lift, class_couplings_lift, kept_refusal, lift_scratch};
use super::qd::{eight, states};
use super::qd_adjoint::off_diagonal;
use super::sc::{Batch, Class, ClassEnergies, ClassEnergy, EnergyInputs, NUMERICAL_ZERO, walked};
use super::sc_adjoint::{
    EnergyBars, Report, Seed, fixed, joined, reverse, sijrs_along, transition_len, whole_mut,
};
use super::sc_hvp::{
    DEFECT, EmptyReport, LINE, Line, POPULATED, Rounding, Score, class_energies_hvp_scratch,
    line_step, moved, partner_scores, rungs, shift, shifted_lens,
};
use crate::{OP_N, OP_T};

const WHO: &str = "nevpt2::sc_effective_hamiltonian_hvp";

/// The `(device, pinned)` doubles of scratch
/// [`sc_effective_hamiltonian_hvp`] takes over `counts` at `batch`: one
/// ordered pair's transition dm1, dm2 and dm3 bars' tangent, `n_act² +
/// n_act⁴ + n_act⁶`, beside
/// [`class_energies_hvp_scratch`]'s, whose shifted inputs and reverse
/// every walk of the call takes in turn.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::qd_hvp::sc_effective_hamiltonian_hvp_scratch;
/// use fb_mcscf::nevpt2::sc::Batch;
/// use fb_mcscf::nevpt2::sc_hvp::class_energies_hvp_scratch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let one = class_energies_hvp_scratch(&counts, Batch::Budget).unwrap();
/// let qd = sc_effective_hamiltonian_hvp_scratch(&counts, Batch::Budget).unwrap();
/// assert_eq!(qd, (one.0 + 9 + 81 + 729, one.1));
/// ```
///
/// # Errors
/// [`class_energies_hvp_scratch`]'s.
pub fn sc_effective_hamiltonian_hvp_scratch(
    counts: &Counts,
    batch: Batch,
) -> Result<(usize, usize)> {
    let (device, pinned) = class_energies_hvp_scratch(counts, batch)?;
    Ok((transition_len(counts.act) + device, pinned))
}

/// The tangent of SC-QD-NEVPT2's couplings' bars along each of
/// `directions` (the module's two terms): of every bar
/// [`sc_effective_hamiltonian_adjoint`](super::sc_adjoint::sc_effective_hamiltonian_adjoint)
/// gives for `L = Σ_MN W_MN C_MN` at `w` (n × n row-major) over `pairs`
/// (n × n row-major over the MO blocks `blocks` on gpu0, every entry given),
/// each added onto, as that reverse pass lays them. Direction u is its
/// blocks' tangent and n² entries' tangents in `pairs`' layout (δ's
/// unread, every entry's shared fields the same, a transition's f3ca and
/// f3ac unread); its bars are `bars[u n..(u + 1) n]` (the shared fields'
/// onto the first's, state J's own RDMs' onto the J-th's), its Λ's
/// `lambdas.0[u]` (Λ's layout, the `lambdas.1` frozen orbitals before the
/// correlated frame), and each ordered pair's transition dm1, dm2 and dm3
/// bars' tangent is handed to `transition(u, bra, ket, [dm1, dm2, dm3])`,
/// in `scratch` and queued on `gpu`'s stream, overwritten by the next
/// pair. `scratch` and `host` hold
/// [`sc_effective_hamiltonian_hvp_scratch`]'s doubles. It returns the
/// forward's n² elements, as
/// [`sc_effective_hamiltonian`](super::qd::sc_effective_hamiltonian)
/// gives them, from the base reads.
///
/// Per direction it walks each finished class eight times a ket and eight
/// times an ordered pair, and Sijrs seven, synchronizing a few times a
/// slab.
///
/// ```no_run
/// use fb_core::error_handling::Result;
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::GpuResources;
/// use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
/// use fb_mcscf::nevpt2::qd_hvp::sc_effective_hamiltonian_hvp;
/// use fb_mcscf::nevpt2::sc::{Batch, ClassEnergies, EnergyInputs};
/// use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;
///
/// // Two states' product at W = u uᵀ along one direction, each pair's
/// // transition bars' tangent kept as it comes.
/// #[allow(clippy::too_many_arguments)]
/// fn product(
///     gpu: &GpuResources,
///     counts: &Counts,
///     blocks: &MoBlocks<DeviceBuf<f64>>,
///     pairs: &[EnergyInputs<'_>],
///     direction: (&MoBlocks<DeviceBuf<f64>>, &[EnergyInputs<'_>]),
///     u: [f64; 2],
///     bars: &mut [EnergyBars<'_>],
///     lambda: &mut [DeviceBuf<f64>],
///     kept: &mut [DeviceBuf<f64>],
///     host: &mut Option<PinnedBuf<f64>>,
///     scratch: &mut DeviceBuf<f64>,
/// ) -> Result<Vec<ClassEnergies>> {
///     let w = [u[0] * u[0], u[0] * u[1], u[1] * u[0], u[1] * u[1]];
///     sc_effective_hamiltonian_hvp(
///         gpu,
///         counts,
///         blocks,
///         pairs,
///         &w,
///         Batch::Budget,
///         &[direction],
///         bars,
///         (lambda, 0),
///         |_, bra, ket, [_dm1, _dm2, dm3]| gpu.stream().copy_device(&mut kept[bra * 2 + ket], &dm3),
///         host,
///         scratch,
///     )
/// }
/// ```
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `pairs` not n × n for
/// any n ≥ 1 or an entry not sharing the first's integrals, δ and orbital
/// energies, `w` not n² long, no direction, a direction not n² entries,
/// `bars` not n a direction, `lambdas` not one a direction, or a `scratch`
/// under one pair's transition bars; `InvalidConfig` naming the class and
/// the state when a ket's tables are not its transitions' perturbers;
/// `Numerical` when a one-function class is one at some rung and not at
/// another; the reverse's errors, the first walk's to fail, and
/// `transition`'s.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[allow(
    clippy::too_many_arguments,
    reason = "sc_effective_hamiltonian_adjoint's and the directions"
)]
#[allow(
    clippy::type_complexity,
    reason = "each direction's blocks and entries, as the walks take them"
)]
#[track_caller]
pub fn sc_effective_hamiltonian_hvp<
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    pairs: &[EnergyInputs<'_>],
    w: &[f64],
    batch: Batch,
    directions: &[(&MoBlocks<D>, &[EnergyInputs<'_>])],
    bars: &mut [EnergyBars<'_>],
    (lambdas, frozen): (&mut [impl DeviceSliceMut<f64>], usize),
    transition: impl FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<ClassEnergies>> {
    sc_effective_hamiltonian_hvp_partnered(
        gpu,
        counts,
        blocks,
        pairs,
        w,
        batch,
        directions,
        &[],
        bars,
        (lambdas, frozen),
        transition,
        host,
        scratch,
    )
    .map(|(elements, _)| elements)
}

/// What one direction's product did with the empty perturbers (the
/// module's "Empty perturbers"), [`sc_effective_hamiltonian_hvp_partnered`]'s
/// per-direction report.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QdEmptyReport {
    /// Per ket, in the states' order, its own tables' report: the empty
    /// perturbers the direction populated by class, the population and the
    /// ket's population scale, and its diagonal defect against the
    /// direction's partner (one, none with no partners).
    pub kets: Vec<EmptyReport>,
    /// The ray's limit's share of ⟨u, HVP u⟩ through the couplings: Σ
    /// W_MN T̄ T^uu over each coupling (M, N), M ≠ N, whose bra's and ket's
    /// tuple are both empty, the ket's populated.
    pub coupling_k6: f64,
    /// The largest coupling defect against the direction's partner over
    /// every coupling (M, N), M ≠ N (one, none with no partners; the
    /// module's "Empty perturbers").
    pub coupling_defects: Vec<f64>,
}

/// [`sc_effective_hamiltonian_hvp`] with `partners` (the module's "Empty
/// perturbers"): the same products, and per direction its
/// [`QdEmptyReport`]. `partners` is none or one a direction, each of n²
/// entries in `directions`' layout, direction u's partner the u-th, each
/// pair scored on the tuples both populate.
///
/// A partner costs, per direction, twelve shifted walks of each finished
/// class per ket whose tables the direction populates an empty tuple on
/// (six along the partner, six along their sum), and six for each ordered
/// pair whose bra or ket has a tuple both populate (along the partner);
/// none with no empty tuple.
///
/// # Errors
/// [`sc_effective_hamiltonian_hvp`]'s; `InvalidConfig`, before anything is
/// enqueued, for a partner count other than none or one a direction or a
/// partner not n² entries; `Numerical` naming every pair of the call whose
/// weighted defect is past 1e-6, in one error, the couplings' first: a
/// coupling's with the coupling (bra, ket), the class, the tuple, the
/// direction and ρ_τ, a ket's with the state, the class, the perturber, the
/// direction and ρ_τ.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(
    pairs.iter().enumerate().all(|(at, p)| {
        let n = counts.act;
        let own = at % (pairs.len().isqrt() + 1) == 0;
        p.e_core.len() == counts.core
            && p.e_virt.len() == counts.virt
            && p.dm1.len() == n.pow(2)
            && p.dm2.len() == n.pow(4)
            && p.dm3.len() == n.pow(6)
            && (!own || (p.f3ca.len() == n.pow(6) && p.f3ac.len() == n.pow(6)))
    }),
    "every entry's orbital energies are n_core and n_virt long, its dm1, dm2 and dm3 n_act², \
     n_act⁴ and n_act⁶, and a state's own f3ca and f3ac n_act⁶"
)]
#[debug_requires(
    directions.iter().all(|(b, d)| {
        b.aa.len() == blocks.aa.len()
            && b.ca.len() == blocks.ca.len()
            && b.va.len() == blocks.va.len()
            && b.cv.len() == blocks.cv.len()
            && b.vc.len() == blocks.vc.len()
            && d.iter().zip(pairs).all(|(d, p)| {
                d.h1e.len() == p.h1e.len()
                    && d.h2e.len() == p.h2e.len()
                    && d.h1e_v_sr.len() == p.h1e_v_sr.len()
                    && d.h1e_v_si.len() == p.h1e_v_si.len()
                    && d.h1e_v_sir.len() == p.h1e_v_sir.len()
                    && d.dm1.len() == p.dm1.len()
                    && d.dm2.len() == p.dm2.len()
                    && d.dm3.len() == p.dm3.len()
                    && d.f3ca.len() == p.f3ca.len()
                    && d.f3ac.len() == p.f3ac.len()
                    && d.e_core.len() == p.e_core.len()
                    && d.e_virt.len() == p.e_virt.len()
            })
    }),
    "each direction's blocks and entries are the point's lengths"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "sc_effective_hamiltonian_adjoint's and the directions"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the base reads, then per direction the kets, the pairs, the kets' tangents and Sijrs, in order"
)]
#[allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "the host's tables, multipliers and their tangents, a double a perturber, as the reverse's own finish"
)]
#[allow(
    clippy::type_complexity,
    reason = "each direction's blocks and entries, as the walks take them"
)]
#[track_caller]
pub fn sc_effective_hamiltonian_hvp_partnered<
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    pairs: &[EnergyInputs<'_>],
    w: &[f64],
    batch: Batch,
    directions: &[(&MoBlocks<D>, &[EnergyInputs<'_>])],
    partners: &[(&MoBlocks<D>, &[EnergyInputs<'_>])],
    bars: &mut [EnergyBars<'_>],
    (lambdas, frozen): (&mut [impl DeviceSliceMut<f64>], usize),
    mut transition: impl FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(Vec<ClassEnergies>, Vec<QdEmptyReport>)> {
    let given: Vec<Option<EnergyInputs<'_>>> = pairs.iter().copied().map(Some).collect();
    let n = states(WHO, &given)?;
    let m = directions.len();
    if w.len() != n * n
        || m == 0
        || bars.len() != m * n
        || lambdas.len() != m
        || directions.iter().any(|(_, d)| d.len() != n * n)
    {
        return Err(Error::config(format!(
            "{WHO}: {n} states take W of {} and, per direction, {} entries, {n} bar sets and one \
             Λ, at least one direction; given W of {}, {m} directions, {} bar sets and {} Λs",
            n * n,
            n * n,
            w.len(),
            bars.len(),
            lambdas.len()
        )));
    }
    if !(partners.is_empty() || partners.len() == m)
        || partners.iter().any(|(_, d)| d.len() != n * n)
    {
        return Err(Error::config(format!(
            "{WHO}: partners are none or one a direction, each of {} entries; given {} partners \
             for {m} directions",
            n * n,
            partners.len()
        )));
    }
    // Each direction's report holds one defect, its partner's, when
    // partners are given.
    let slots = usize::from(!partners.is_empty());
    let (mut couplings_refused, mut kets_refused) = (Vec::new(), Vec::new());
    let act = counts.act;
    let (n2, n4) = (act * act, act.pow(4));
    let pair_len = transition_len(act);
    if scratch.len() < pair_len {
        return Err(Error::config(format!(
            "{WHO}: the scratch is {} doubles, under one pair's {pair_len} transition bars",
            scratch.len()
        )));
    }
    let (mut pair_bars, mut work) = split_at_mut(scratch, pair_len);
    let lens = shifted_lens(counts);
    let at = |i: usize, j: usize| i * n + j;
    let finished: Vec<Class> = Class::ALL
        .iter()
        .copied()
        .filter(|&c| c != Class::Sijrs && walked(c, counts))
        .collect();

    // The base reads, once: each ket's own tables and each ordered pair's
    // norms, at zero multipliers (onto the first direction's bars, nothing).
    let mut own: Vec<Vec<Report>> = Vec::new();
    {
        let (first, rest) = bars[..n].split_at_mut(1);
        for j in 0..n {
            let _ket = scope!("ket reads");
            let mut on = joined(&mut first[0], j.checked_sub(1).map(|r| &mut rest[r]));
            let mut reads = Vec::new();
            for &class in &finished {
                reads.push(fixed(
                    gpu,
                    class,
                    counts,
                    blocks,
                    &pairs[at(j, j)],
                    batch,
                    ZERO,
                    &mut on,
                    (&mut lambdas[0], frozen),
                    host,
                    &mut work,
                )?);
            }
            own.push(reads);
        }
    }
    let mut norms: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n * n];
    for (bra, ket) in off_diagonal(n) {
        let _pair = scope!("pair reads");
        let got = with_pair(&mut bars[0], &mut pair_bars, act, |on| {
            let mut out = Vec::new();
            for &class in &finished {
                let e = reverse(
                    gpu,
                    class,
                    counts,
                    blocks,
                    &pairs[at(bra, ket)],
                    batch,
                    Seed::Transition(&[]),
                    on,
                    (&mut lambdas[0], frozen),
                    host,
                    &mut work,
                )?;
                out.push(e.amplitudes);
            }
            Ok(out)
        })?;
        for (x, (t, class)) in got.iter().zip(&finished).enumerate() {
            for state in [ket, bra] {
                if t.len() != own[state][x].norm.len() {
                    return Err(Error::config(format!(
                        "{WHO}: state {state}'s {class:?} ket has {} perturbers, and the \
                         transition ({bra}, {ket}) {}",
                        own[state][x].norm.len(),
                        t.len()
                    )));
                }
            }
        }
        norms[at(bra, ket)] = got;
    }

    // The base multipliers: c per ket, τ, (P, Q, a, b) per ket, B per
    // ordered pair.
    let c: Vec<Vec<Vec<f64>>> = own
        .iter()
        .map(|reads| reads.iter().map(amplitudes).collect())
        .collect();
    let mean = |i: usize, j: usize, x: usize, of: &[Vec<Vec<f64>>]| -> Vec<f64> {
        of[at(i, j)][x]
            .iter()
            .zip(&of[at(j, i)][x])
            .map(|(a, b)| 0.5 * (a + b))
            .collect()
    };
    let weighted = |j: usize, x: usize, diagonal: &[f64], of: &[Vec<Vec<f64>>]| -> Vec<f64> {
        let mut tau: Vec<f64> = diagonal.iter().map(|v| w[at(j, j)] * v).collect();
        for i in (0..n).filter(|&i| i != j) {
            for (t, v) in tau.iter_mut().zip(mean(i, j, x, of)) {
                *t += w[at(i, j)] * v;
            }
        }
        tau
    };
    let tau: Vec<Vec<Vec<f64>>> = (0..n)
        .map(|j| {
            (0..finished.len())
                .map(|x| weighted(j, x, &own[j][x].norm, &norms))
                .collect()
        })
        .collect();
    let base: Vec<Vec<Fixed>> = (0..n)
        .map(|j| {
            (0..finished.len())
                .map(|x| Fixed::at(&own[j][x], &c[j][x], &tau[j][x], w[at(j, j)]))
                .collect()
        })
        .collect();
    let pair_bar = |bra: usize, ket: usize, x: usize, of: &[Vec<Vec<f64>>]| -> Vec<f64> {
        of[ket][x]
            .iter()
            .zip(&of[bra][x])
            .map(|(ck, cb)| 0.5 * (w[at(bra, ket)] * ck + w[at(ket, bra)] * cb))
            .collect()
    };

    // Each ket's largest rounding bound over its kept perturbers, where W
    // weighs it (Σ_I |W_IJ| > 0; the module's "The rounding report").
    let rounding: Vec<Option<Rounding>> = (0..n)
        .map(|j| {
            let weighed = (0..n).any(|i| w[at(i, j)] != 0.0);
            (finished.iter().zip(&own[j]))
                .filter(|_| weighed)
                .fold(None, |m, (&class, read)| {
                    Rounding::larger(m, Rounding::largest(class, read))
                })
        })
        .collect();

    let mut sijrs = ClassEnergy::none();
    let mut reports = Vec::with_capacity(m);
    for (u, &(dot_blocks, dot_entries)) in directions.iter().enumerate() {
        let set = &mut bars[u * n..(u + 1) * n];
        let lambda = &mut lambdas[u];
        let partner = partners.get(u).copied();
        let mut report = QdEmptyReport {
            coupling_defects: vec![0.0; slots],
            ..QdEmptyReport::default()
        };

        // Each ket's shifted own passes at its base multipliers, the reads'
        // derivatives, and the empty perturbers u populates.
        let mut dots: Vec<Vec<Report>> = Vec::new();
        let mut steps = Vec::with_capacity(n);
        let mut both: Vec<Option<Vec<Vec<Option<Score>>>>> = Vec::with_capacity(n);
        let mut limits: Vec<Vec<Vec<Option<Ray>>>> = Vec::with_capacity(n);
        for j in 0..n {
            let _ket = scope!("ket shifted");
            let point = (blocks, &pairs[at(j, j)]);
            let along = (dot_blocks, &dot_entries[at(j, j)]);
            let step = line_step(gpu, point, along, false, host, &mut work)?;
            let (first, rest) = set.split_at_mut(1);
            let mut on = joined(&mut first[0], j.checked_sub(1).map(|r| &mut rest[r]));
            let mut ket = Vec::new();
            let mut seconds = Vec::new();
            let mut lines = Vec::new();
            for (x, &class) in finished.iter().enumerate() {
                let read = &own[j][x];
                let Some(s) = step else {
                    ket.push(still(read));
                    continue;
                };
                let b = &base[j][x];
                let rungs = rungs(
                    gpu,
                    class,
                    counts,
                    point,
                    &[(along, 1.0)],
                    (batch, s),
                    Some((&b.p, &b.q, b.eta)),
                    &mut on,
                    (&mut *lambda, frozen),
                    host,
                    &mut work,
                )?;
                ket.push(derivative(class, read, &rungs, s)?);
                let line = Line {
                    base: copied(read),
                    rungs,
                    step: s,
                };
                seconds.push(line.second());
                lines.push((class, line));
            }
            let (got, mut rays) = match step {
                Some(s) => populated(&own[j], &seconds, s, &finished),
                None => (
                    EmptyReport::default(),
                    own[j].iter().map(|r| vec![None; r.norm.len()]).collect(),
                ),
            };
            // The partner's score on the tuples both populate, and the mean
            // η there in the ray's limit.
            let mut defects = vec![0.0_f64; slots];
            let mut scored = None;
            if let Some((v_blocks, v_entries)) = partner.filter(|_| got.population > 0.0) {
                let (n_u, h_u): (Vec<Vec<f64>>, Vec<Vec<f64>>) = seconds.iter().cloned().unzip();
                scored = partner_scores(
                    gpu,
                    counts,
                    point,
                    (along, (v_blocks, &v_entries[at(j, j)])),
                    batch,
                    (&lines, &n_u, &h_u, got.scale),
                    &mut on,
                    (&mut *lambda, frozen),
                    host,
                    &mut work,
                )?;
            }
            for (((class, line), rays), scores) in
                lines.iter().zip(&mut rays).zip(scored.iter().flatten())
            {
                for (t, (ray, score)) in rays.iter_mut().zip(scores).enumerate() {
                    let (Some(ray), Some(score)) = (ray, score) else {
                        continue;
                    };
                    defects[0] = defects[0].max(score.weighted);
                    if score.weighted > DEFECT {
                        kets_refused.push(format!(
                            "state {j}, {class:?} perturber {t}, direction {u} and its partner: \
                             rho_tau {:.3e}, weighted {:.3e}",
                            score.rho, score.weighted
                        ));
                    }
                    ray.eta = score.eta;
                    ray.tbar = -1.0 / (line.base.delta[t] + score.eta);
                }
            }
            report.kets.push(EmptyReport {
                defects,
                rounding: rounding[j],
                ..got
            });
            both.push(scored);
            steps.push(step);
            limits.push(rays);
            dots.push(ket);
        }
        // The amplitudes the fixed-multiplier term takes along u: c, and
        // T̄ on each perturber u populates.
        let c_ray: Vec<Vec<Vec<f64>>> = c
            .iter()
            .zip(&limits)
            .map(|(cs, rays)| {
                cs.iter()
                    .zip(rays)
                    .map(|(c, r)| {
                        c.iter()
                            .zip(r)
                            .map(|(&c, r)| r.map_or(c, |r| r.tbar))
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let c_dot: Vec<Vec<Vec<f64>>> = own
            .iter()
            .zip(&dots)
            .map(|(reads, ds)| {
                reads
                    .iter()
                    .zip(ds)
                    .map(|(r, d)| amplitudes_dot(r, d))
                    .collect()
            })
            .collect();

        // Each ordered pair's shifted norm passes at its base B (T̄ on the
        // perturbers u populates), and one at Ḃ; its transition bars'
        // tangent handed over, and its T second tables kept.
        let mut norm_dots: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n * n];
        let mut norm_seconds: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n * n];
        // And, where its bra or ket has a tuple u and the partner both
        // populate, its six shifted norm passes along the partner: Ṫ_v.
        let mut partner_dots: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n * n];
        let scored = |j: usize| both[j].iter().flatten().flatten().any(Option::is_some);
        for (bra, ket) in off_diagonal(n) {
            let _pair = scope!("pair shifted");
            let entry = &pairs[at(bra, ket)];
            if let Some((v_blocks, v_entries)) = partner.filter(|_| scored(bra) || scored(ket)) {
                let along = (v_blocks, &v_entries[at(bra, ket)]);
                let step = line_step(gpu, (blocks, entry), along, false, host, &mut work)?;
                partner_dots[at(bra, ket)] = with_pair(&mut set[0], &mut pair_bars, act, |on| {
                    let mut out = Vec::new();
                    for (x, &class) in finished.iter().enumerate() {
                        let count = norms[at(bra, ket)][x].len();
                        out.push(match step {
                            Some(s) => {
                                pair_rungs(
                                    gpu,
                                    (class, counts, batch, &lens),
                                    (blocks, entry, (bra, ket)),
                                    (along, s),
                                    (&[], count),
                                    on,
                                    (&mut *lambda, frozen),
                                    host,
                                    &mut work,
                                )?
                                .0
                            }
                            None => vec![0.0; count],
                        });
                    }
                    Ok(out)
                })?;
            }
            gpu.stream().zero(&mut pair_bars)?;
            let along = (dot_blocks, &dot_entries[at(bra, ket)]);
            let step = line_step(gpu, (blocks, entry), along, false, host, &mut work)?;
            let got = with_pair(&mut set[0], &mut pair_bars, act, |on| {
                let mut out = Vec::new();
                for (x, &class) in finished.iter().enumerate() {
                    let bar = pair_bar(bra, ket, x, &c_ray);
                    let (t_dot, t_uu) = match step {
                        Some(s) => {
                            let (t_dot, t_rungs) = pair_rungs(
                                gpu,
                                (class, counts, batch, &lens),
                                (blocks, entry, (bra, ket)),
                                (along, s),
                                (&bar, bar.len()),
                                on,
                                (&mut *lambda, frozen),
                                host,
                                &mut work,
                            )?;
                            let t_uu =
                                second(&norms[at(bra, ket)][x], t_rungs.iter().map(|r| &r[..]), s);
                            (t_dot, t_uu)
                        }
                        None => (vec![0.0; bar.len()], vec![0.0; bar.len()]),
                    };
                    let bar_dot = pair_bar(bra, ket, x, &c_dot);
                    reverse(
                        gpu,
                        class,
                        counts,
                        blocks,
                        entry,
                        batch,
                        Seed::Transition(&bar_dot),
                        on,
                        (&mut *lambda, frozen),
                        host,
                        &mut work,
                    )?;
                    out.push((t_dot, t_uu));
                }
                Ok(out)
            })?;
            (norm_dots[at(bra, ket)], norm_seconds[at(bra, ket)]) = got.into_iter().unzip();
            transition(
                u,
                bra,
                ket,
                [
                    part(&pair_bars, 0, n2),
                    part(&pair_bars, n2, n4),
                    part(&pair_bars, n2 + n4, pair_len - n2 - n4),
                ],
            )?;
        }

        // The coupling defects: per ket with a tuple both populate and per
        // bra, ρ_τ by the tuple's share of the coupling's first order.
        for j in (0..n).filter(|&j| scored(j)) {
            for i in (0..n).filter(|&i| i != j) {
                let mut tuples = Vec::new();
                let mut named = Vec::new();
                for (x, &class) in finished.iter().enumerate() {
                    let read = &own[j][x];
                    let scores = both[j].as_ref().map(|s| &s[x]);
                    for t in 0..read.norm.len() {
                        let score = scores.and_then(|s| s[t]);
                        let eta = match (read.eta, score) {
                            (Some((xy, s)), _) => xy / s,
                            (None, _) if !guarded(read, t) => read.h[t] / read.norm[t],
                            (None, Some(score)) => score.eta,
                            (None, None) => continue,
                        };
                        let dot = |of: &[Vec<Vec<f64>>]| -> f64 {
                            let get = |p: usize| of[p].get(x).map_or(0.0, |d| d[t]);
                            0.5 * (get(at(i, j)) + get(at(j, i)))
                        };
                        tuples.push(Tuple {
                            t_u: dot(&norm_dots),
                            t_v: dot(&partner_dots),
                            gap: read.delta[t] + eta,
                            rho: score.map(|s| s.rho),
                        });
                        named.push((class, t));
                    }
                }
                for ((weighted, tuple), (class, t)) in
                    coupling_scores(&tuples).into_iter().zip(&tuples).zip(named)
                {
                    report.coupling_defects[0] = report.coupling_defects[0].max(weighted);
                    if weighted > DEFECT {
                        couplings_refused.push(format!(
                            "coupling ({i}, {j}), {class:?} tuple {t}, direction {u} and its \
                             partner: rho_tau {:.3e}, weighted {weighted:.3e}",
                            tuple.rho.unwrap_or(0.0)
                        ));
                    }
                }
            }
        }

        // Each ket's own pass at the multipliers' tangent.
        for j in 0..n {
            let _ket = scope!("ket tangent");
            let (first, rest) = set.split_at_mut(1);
            let mut on = joined(&mut first[0], j.checked_sub(1).map(|r| &mut rest[r]));
            for (x, &class) in finished.iter().enumerate() {
                let tau_dot = weighted(j, x, &dots[j][x].norm, &norm_dots);
                let t = Fixed::tangent(
                    (&own[j][x], &dots[j][x]),
                    (&c[j][x], &c_dot[j][x]),
                    (&tau[j][x], &tau_dot),
                    w[at(j, j)],
                );
                let seed = Seed::Fixed {
                    p: &t.p,
                    q: &t.q,
                    r: &t.r,
                    eta: t.eta,
                };
                fixed(
                    gpu,
                    class,
                    counts,
                    blocks,
                    &pairs[at(j, j)],
                    batch,
                    seed,
                    &mut on,
                    (&mut *lambda, frozen),
                    host,
                    &mut work,
                )?;
            }
            // The ray's limit on ket j's own tables, in six more shifted
            // passes along u at its multipliers alone.
            let Some(s) = steps[j] else { continue };
            let _ray = scope!("ket ray");
            let point = (blocks, &pairs[at(j, j)]);
            let along = (dot_blocks, &dot_entries[at(j, j)]);
            for (x, &class) in finished.iter().enumerate() {
                let rays = &limits[j][x];
                if rays.iter().all(Option::is_none) {
                    continue;
                }
                let read = &own[j][x];
                let (mut p, mut q) = (vec![0.0; rays.len()], vec![0.0; rays.len()]);
                for (t, ray) in rays.iter().enumerate() {
                    let Some(r) = ray else { continue };
                    let delta = read.delta[t];
                    let tbar2 = r.tbar * r.tbar;
                    p[t] = w[at(j, j)] * (2.0 * r.tbar + delta * tbar2);
                    q[t] = w[at(j, j)] * tbar2;
                    for i in (0..n).filter(|&i| i != j && guarded(&own[i][x], t)) {
                        let wij = w[at(i, j)];
                        let t_uu =
                            0.5 * (norm_seconds[at(i, j)][x][t] + norm_seconds[at(j, i)][x][t]);
                        let rho = t_uu / r.nuu;
                        p[t] -= wij * rho * r.eta * tbar2;
                        q[t] += wij * rho * tbar2;
                        report.coupling_k6 +=
                            wij * (r.tbar * t_uu + rho * tbar2 * (r.huu - r.eta * r.nuu));
                    }
                }
                rungs(
                    gpu,
                    class,
                    counts,
                    point,
                    &[(along, 1.0)],
                    (batch, s),
                    Some((&p, &q, (0.0, 0.0))),
                    &mut on,
                    (&mut *lambda, frozen),
                    host,
                    &mut work,
                )?;
            }
        }

        // Sijrs at tr W.
        if walked(Class::Sijrs, counts) {
            let trace: f64 = (0..n).map(|j| w[at(j, j)]).sum();
            sijrs = sijrs_at_trace(
                gpu,
                counts,
                (blocks, &pairs[0]),
                (dot_blocks, &dot_entries[0]),
                (batch, trace),
                &mut joined(&mut set[0], None),
                (&mut *lambda, frozen),
                host,
                &mut work,
            )?;
        }
        reports.push(report);
    }
    if let Some(e) = refusal(&couplings_refused, &kets_refused) {
        return Err(e);
    }

    // The elements, from the base reads: the diagonal's Σ N c, the
    // couplings' Σ T̄ c of their ket.
    let mut out = Vec::new();
    for i in 0..n {
        for j in 0..n {
            let mut classes = Vec::new();
            let mut x = 0;
            for &class in &Class::ALL {
                if class == Class::Sijrs {
                    classes.push(if i == j {
                        sijrs.clone()
                    } else {
                        ClassEnergy::none()
                    });
                    continue;
                }
                if !finished.contains(&class) {
                    classes.push(ClassEnergy::none());
                    continue;
                }
                let t = if i == j {
                    own[j][x].norm.clone()
                } else {
                    mean(i, j, x, &norms)
                };
                classes.push(ClassEnergy {
                    norm: t.iter().sum(),
                    energy: t.iter().zip(&c[j][x]).map(|(t, c)| t * c).sum(),
                    amplitudes: if i == j { c[j][x].clone() } else { Vec::new() },
                });
                x += 1;
            }
            out.push(eight(classes)?);
        }
    }
    Ok((out, reports))
}

/// The `(device, pinned)` doubles of scratch
/// [`pc_effective_hamiltonian_hvp`] takes over `counts` for `states`
/// states at `batch`, `lwork` as
/// [`couplings_hvp_scratch`]'s:
/// every other state's pair's transition dm1, dm2 and dm3 bars' tangent,
/// `(n − 1) (n_act² + n_act⁴ + n_act⁶)`, held across a ket's classes,
/// beside the most of each class's product of a ket with its `n − 1` bras
/// and Sijrs's ([`super::sc_hvp::hvp_scratch`]'s).
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::pc_hvp::couplings_hvp_scratch;
/// use fb_mcscf::nevpt2::qd_hvp::pc_effective_hamiltonian_hvp_scratch;
/// use fb_mcscf::nevpt2::sc::{Batch, Class};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (two, _) = pc_effective_hamiltonian_hvp_scratch(&counts, 2, Batch::Budget, 64).unwrap();
/// let (sr, _) = couplings_hvp_scratch(Class::Sr, &counts, Batch::Budget, 64, 1).unwrap();
/// assert!(two >= sr + 9 + 81 + 729);
/// ```
///
/// # Errors
/// [`couplings_hvp_scratch`]'s and
/// [`super::sc_hvp::hvp_scratch`]'s.
pub fn pc_effective_hamiltonian_hvp_scratch(
    counts: &Counts,
    states: usize,
    batch: Batch,
    lwork: usize,
) -> Result<(usize, usize)> {
    let bras = states.saturating_sub(1);
    let sijrs = super::sc_hvp::hvp_scratch(Class::Sijrs, counts, batch)?;
    let (device, pinned) =
        Class::ALL
            .iter()
            .filter(|&&c| c != Class::Sijrs)
            .try_fold(sijrs, |(d, p), &class| {
                let (cd, cp) = couplings_hvp_scratch(class, counts, batch, lwork, bras)?;
                Ok::<_, Error>((d.max(cd), p.max(cp)))
            })?;
    Ok((bras * transition_len(counts.act) + device, pinned))
}

/// The tangent of PC-QD-NEVPT2's couplings' bars along each of
/// `directions` (the module's "PC-QD"): of every bar
/// [`pc_effective_hamiltonian_adjoint`](super::pc_adjoint::pc_effective_hamiltonian_adjoint)
/// gives for `L = Σ_MN W_MN C_MN` at `w` (n × n row-major, symmetric or
/// not) over `pairs` (n × n row-major over the MO blocks `blocks` on gpu0,
/// every entry given) at `floor`, each added onto, as that reverse pass
/// lays them. Directions, `bars`, `lambdas` and `transition` are
/// [`sc_effective_hamiltonian_hvp`]'s: direction u's bars are
/// `bars[u n..(u + 1) n]` (the shared fields' onto the first's, state J's
/// own RDMs' onto the J-th's), its Λ's `lambdas.0[u]`, and each ordered
/// pair's transition dm1, dm2 and dm3 bars' tangent is handed to
/// `transition(u, J, I, [dm1, dm2, dm3])` after ket J's classes, the pair
/// (J, I)'s entry's, in row-major order, in `scratch` and queued on `gpu`'s
/// stream, overwritten by the next ket.
///
/// `bases` is each ket's base walks: per ket J and class in
/// [`Class::ALL`]'s order, the [`Held`] that
/// [`class_couplings_walk`](super::pc_adjoint::class_couplings_walk) reports
/// of ket J at `W_JJ` with its bras, the pairs (J, I) at `W_IJ` in the
/// states' order, at `floor` and `pairs`' point (Sijrs's and a class with
/// no perturber's unread, [`Held::default`] say), and `store` the S, K and
/// S₁ each walk kept with its n − 1 bras' S^(J,I) and S₁^(J,I) after
/// them, ket after ket and class after class, [`matrices_len`] and n − 1
/// [`transition_matrices_len`] doubles each but Sijrs's: every walk at the
/// base inputs reads them (#4218). `scratch` and `host` hold
/// [`pc_effective_hamiltonian_hvp_scratch`]'s doubles at syevd's work over
/// the classes' orders, `info` and `host_info` one `i32` each.
///
/// Per direction and ket it is
/// [`class_couplings_hvp_at`] of
/// each class with a solve, its bras beside it and the kept span's
/// rotation taken ([`Rotation::In`]), then Sijrs's at tr W. **A ket kept
/// below [`KEPT`](super::pc_lift::KEPT)** of its metric's largest eigenvalue in a class with a
/// solve is refused before anything is enqueued, naming the state, the
/// class, its kept and the floor that would cut it.
///
/// ```no_run
/// use fb_core::error_handling::Result;
/// use fb_core_gpu::budget::{DeviceBuf, PinnedBuf};
/// use fb_core_gpu::device::{GpuResources, Part};
/// use fb_mcscf::nevpt2::integrals::{Counts, MoBlocks};
/// use fb_mcscf::nevpt2::pc_adjoint::Held;
/// use fb_mcscf::nevpt2::qd_hvp::pc_effective_hamiltonian_hvp;
/// use fb_mcscf::nevpt2::sc::{Batch, EnergyInputs};
/// use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;
///
/// // Two states' product at W = u uᵀ and the default floor along one
/// // direction, each pair's transition bars' tangent kept as it comes.
/// #[allow(clippy::too_many_arguments)]
/// fn product(
///     gpu: &GpuResources,
///     counts: &Counts,
///     blocks: &MoBlocks<DeviceBuf<f64>>,
///     pairs: &[EnergyInputs<'_>],
///     bases: (&[Held], Part<'_, f64>),
///     direction: (&MoBlocks<DeviceBuf<f64>>, &[EnergyInputs<'_>]),
///     u: [f64; 2],
///     bars: &mut [EnergyBars<'_>],
///     lambda: &mut [DeviceBuf<f64>],
///     kept: &mut [DeviceBuf<f64>],
///     host: (&mut Option<PinnedBuf<f64>>, &mut Option<PinnedBuf<i32>>),
///     scratch: (&mut DeviceBuf<f64>, &mut DeviceBuf<i32>),
/// ) -> Result<()> {
///     let w = [u[0] * u[0], u[0] * u[1], u[1] * u[0], u[1] * u[1]];
///     pc_effective_hamiltonian_hvp(
///         gpu,
///         counts,
///         blocks,
///         pairs,
///         &w,
///         (Batch::Budget, 1e-10),
///         bases,
///         &[direction],
///         bars,
///         (lambda, 0),
///         |_, ket, bra, [_dm1, _dm2, dm3]| gpu.stream().copy_device(&mut kept[ket * 2 + bra], &dm3),
///         host,
///         scratch,
///     )
/// }
/// ```
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `pairs` not n × n for
/// any n ≥ 1 or an entry not sharing the first's integrals, δ and orbital
/// energies, `w` not n² long, no direction, a direction not n² entries,
/// `bars` not n a direction, `lambdas` not one a direction, `bases` not
/// eight a ket, `store` not n kets' matrices, or a `scratch` under the
/// `n − 1` pairs' transition bars; `Numerical`, before anything is
/// enqueued, for a ket kept below [`KEPT`](super::pc_lift::KEPT);
/// [`class_couplings_hvp_at`]'s,
/// with the ket's state in its context, the first to fail; Sijrs's walks'
/// and `transition`'s.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(
    directions.iter().all(|(b, d)| {
        b.aa.len() == blocks.aa.len()
            && b.ca.len() == blocks.ca.len()
            && b.va.len() == blocks.va.len()
            && b.cv.len() == blocks.cv.len()
            && b.vc.len() == blocks.vc.len()
            && d.iter().zip(pairs).all(|(d, p)| {
                d.h1e.len() == p.h1e.len()
                    && d.h2e.len() == p.h2e.len()
                    && d.h1e_v_sr.len() == p.h1e_v_sr.len()
                    && d.h1e_v_si.len() == p.h1e_v_si.len()
                    && d.h1e_v_sir.len() == p.h1e_v_sir.len()
                    && d.dm1.len() == p.dm1.len()
                    && d.dm2.len() == p.dm2.len()
                    && d.dm3.len() == p.dm3.len()
                    && d.f3ca.len() == p.f3ca.len()
                    && d.f3ac.len() == p.f3ac.len()
                    && d.e_core.len() == p.e_core.len()
                    && d.e_virt.len() == p.e_virt.len()
            })
    }),
    "each direction's blocks and entries are the point's lengths"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "pc_effective_hamiltonian_adjoint's, the base walks and the directions"
)]
#[allow(
    clippy::type_complexity,
    reason = "each direction's blocks and entries, as the walks take them"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the checks, then per direction each ket's classes and its row's hand-off, and Sijrs"
)]
#[track_caller]
pub fn pc_effective_hamiltonian_hvp<B, D, H, I>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    pairs: &[EnergyInputs<'_>],
    w: &[f64],
    (batch, floor): (Batch, f64),
    (bases, store): (&[Held<B>], Part<'_, f64>),
    directions: &[(&MoBlocks<D>, &[EnergyInputs<'_>])],
    bars: &mut [EnergyBars<'_>],
    (lambdas, frozen): (&mut [impl DeviceSliceMut<f64>], usize),
    mut transition: impl FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    (scratch, info): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<i32>),
) -> Status
where
    B: HeldField,
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let given: Vec<Option<EnergyInputs<'_>>> = pairs.iter().copied().map(Some).collect();
    let n = states(PC_WHO, &given)?;
    let m = directions.len();
    let mats: Vec<usize> = Class::ALL
        .iter()
        .map(|&c| {
            if c == Class::Sijrs {
                0
            } else {
                matrices_len(c, counts) + (n - 1) * transition_matrices_len(c, counts)
            }
        })
        .collect();
    let per_ket: usize = mats.iter().sum();
    if w.len() != n * n
        || m == 0
        || bars.len() != m * n
        || lambdas.len() != m
        || directions.iter().any(|(_, d)| d.len() != n * n)
        || bases.len() != n * Class::ALL.len()
        || store.len() != n * per_ket
    {
        return Err(Error::config(format!(
            "{PC_WHO}: {n} states take W of {} and, per direction, {} entries, {n} bar sets and \
             one Λ, at least one direction, {} base walks and a store of {}; given W of {}, {m} \
             directions, {} bar sets, {} Λs, {} base walks and a store of {}",
            n * n,
            n * n,
            n * Class::ALL.len(),
            n * per_ket,
            w.len(),
            bars.len(),
            lambdas.len(),
            bases.len(),
            store.len()
        )));
    }
    // A ket kept below 1e-10 has no second derivative: refused before
    // anything is enqueued.
    for j in 0..n {
        for (x, &class) in Class::ALL.iter().enumerate() {
            if class != Class::Sijrs && walked(class, counts) {
                kept_refusal(class, &bases[j * Class::ALL.len() + x], Some(j))
                    .map_err(|e| e.with_context(PC_WHO))?;
            }
        }
    }
    let act = counts.act;
    let (n2, n4) = (act * act, act.pow(4));
    let plen = transition_len(act);
    let held = (n - 1) * plen;
    if scratch.len() < held {
        return Err(Error::config(format!(
            "{PC_WHO}: the scratch is {} doubles, under the {} pairs' {held} transition bars",
            scratch.len(),
            n - 1
        )));
    }
    let (mut pair_bars, mut work) = split_at_mut(scratch, held);
    let at = |i: usize, j: usize| i * n + j;
    let of_state = |j: usize| move |e: Error| e.with_context(format!("{PC_WHO}: state {j}"));
    let trace: f64 = (0..n).map(|j| w[at(j, j)]).sum();
    for (u, &(dot_blocks, dot_entries)) in directions.iter().enumerate() {
        let set = &mut bars[u * n..(u + 1) * n];
        let lambda = &mut lambdas[u];
        for j in 0..n {
            let _ket = scope!("ket product");
            gpu.stream().zero(&mut pair_bars)?;
            let others: Vec<usize> = (0..n).filter(|&i| i != j).collect();
            // C_IJ reads the pair (J, I) and ket J.
            let bras: Vec<(&EnergyInputs<'_>, f64)> = others
                .iter()
                .map(|&i| (&pairs[at(j, i)], w[at(i, j)]))
                .collect();
            let dot_bras: Vec<&EnergyInputs<'_>> =
                others.iter().map(|&i| &dot_entries[at(j, i)]).collect();
            let (first, rest) = set.split_at_mut(1);
            let mut on = joined(&mut first[0], j.checked_sub(1).map(|r| &mut rest[r]));
            let mut offset = j * per_ket;
            for (x, &class) in Class::ALL.iter().enumerate() {
                let len = mats[x];
                if class == Class::Sijrs || !walked(class, counts) {
                    offset += len;
                    continue;
                }
                class_couplings_hvp_at(
                    gpu,
                    class,
                    counts,
                    blocks,
                    ((&pairs[at(j, j)], w[at(j, j)]), &bras),
                    (dot_blocks, &dot_entries[at(j, j)], &dot_bras),
                    (batch, floor, Rotation::In),
                    (&bases[j * Class::ALL.len() + x], part(&store, offset, len)),
                    &mut on,
                    &mut pair_bars,
                    (&mut *lambda, frozen),
                    (&mut *host, &mut *host_info),
                    &mut work,
                    &mut *info,
                )
                .map_err(of_state(j))?;
                offset += len;
            }
            for (b, &i) in others.iter().enumerate() {
                let base = b * plen;
                transition(
                    u,
                    j,
                    i,
                    [
                        part(&pair_bars, base, n2),
                        part(&pair_bars, base + n2, n4),
                        part(&pair_bars, base + n2 + n4, plen - n2 - n4),
                    ],
                )?;
            }
        }
        if walked(Class::Sijrs, counts) {
            sijrs_at_trace(
                gpu,
                counts,
                (blocks, &pairs[0]),
                (dot_blocks, &dot_entries[0]),
                (batch, trace),
                &mut joined(&mut set[0], None),
                (&mut *lambda, frozen),
                host,
                &mut work,
            )?;
        }
    }
    Ok(())
}

/// One direction's Schur lifts on every model state (the module's "PC-QD"),
/// each class at its index in [`Class::ALL`]: Sijrs's, a class with no
/// solve's and a ket with no null mode's [`Lift`] are no lift, and their
/// overlaps 0.
#[derive(Clone, Debug, PartialEq)]
pub struct PcQdLifts {
    /// `[N][class]`: ket N's lift along its own path, [`Lift::lift`] per
    /// |u_N|² (0 where u_N is) and [`Lift::step`] in the direction's own
    /// units.
    pub lifts: Vec<[Lift; 8]>,
    /// `[N][M][class]`: ket N's null modes' first-order overlap with bra
    /// M's rows, in units of its round-off ([`class_couplings_lift`]); 0 at
    /// M = N.
    pub overlaps: Vec<Vec<[f64; 8]>>,
}

/// A block a direction and its partner refuse ([`PcQdLifts::refused`]):
/// the coupling (bra, ket)'s first class past [`LIFT_OVERLAP`] along both.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiftBlock {
    /// The bra M.
    pub bra: usize,
    /// The ket N, whose null modes lift.
    pub ket: usize,
    /// The class.
    pub class: Class,
    /// The ket's t* in the class along the direction and along its
    /// partner.
    pub steps: [f64; 2],
}

impl PcQdLifts {
    /// The block this direction and `partner`'s refuse, if any: the first
    /// (bra, ket, class) whose overlap is past [`LIFT_OVERLAP`] along both,
    /// ket-major, then bra, then class in [`Class::ALL`]'s order, with both
    /// t* (the gradient README's "The refusal"; `cpp-final`'s
    /// `qd_pc_hessian_product` stops at it). One class past the bar is the
    /// block's refusal; the other classes' overlaps stay in the lifts, so
    /// the refusal names one, as `cpp-final`'s does (#4216). A direction
    /// with no partner is its own: pass `self`. At most one block.
    ///
    /// ```
    /// use fb_mcscf::nevpt2::pc_lift::{LIFT_OVERLAP, Lift};
    /// use fb_mcscf::nevpt2::qd_hvp::PcQdLifts;
    /// use fb_mcscf::nevpt2::sc::Class;
    ///
    /// let none = Lift { null: 0, lift: 0.0, step: f64::INFINITY };
    /// let mut lifts = PcQdLifts { lifts: vec![[none; 8]; 2], overlaps: vec![vec![[0.0; 8]; 2]; 2] };
    /// lifts.overlaps[1][0][7] = 2.0 * LIFT_OVERLAP;
    /// lifts.overlaps[1][0][3] = 2.0 * LIFT_OVERLAP;
    /// let blocks = lifts.refused(&lifts);
    /// assert_eq!(blocks.len(), 1);
    /// assert_eq!((blocks[0].bra, blocks[0].ket, blocks[0].class), (0, 1, Class::Sijr));
    /// ```
    #[must_use]
    pub fn refused(&self, partner: &PcQdLifts) -> Vec<LiftBlock> {
        let n = self.overlaps.len();
        for ket in 0..n {
            for bra in (0..n).filter(|&b| b != ket) {
                for (x, &class) in Class::ALL.iter().enumerate() {
                    let along = |l: &PcQdLifts| {
                        l.overlaps
                            .get(ket)
                            .and_then(|o| o.get(bra))
                            .is_some_and(|o| o[x] > LIFT_OVERLAP)
                    };
                    if along(self) && along(partner) {
                        let step =
                            |l: &PcQdLifts| l.lifts.get(ket).map_or(f64::INFINITY, |s| s[x].step);
                        return Vec::from([LiftBlock {
                            bra,
                            ket,
                            class,
                            steps: [step(self), step(partner)],
                        }]);
                    }
                }
            }
        }
        Vec::new()
    }
}

/// The `(device, pinned)` doubles of scratch
/// [`pc_effective_hamiltonian_lifts`] takes over `counts` for `states`
/// roots of `dim` determinants, `lwork` syevd's work over the classes'
/// orders: the path's second derivative's dm1, dm2 and dm3 and one more
/// set, the generators' U and K u_N, four `n × n` coefficient blocks and
/// a ket's two coefficient columns of `n`, then
/// the larger of `trans_rdm3`'s one-determinant tile and the largest
/// [`lift_scratch`].
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::pc_lift::lift_scratch;
/// use fb_mcscf::nevpt2::qd_hvp::pc_effective_hamiltonian_lifts_scratch;
/// use fb_mcscf::nevpt2::sc::Class;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (device, _) = pc_effective_hamiltonian_lifts_scratch(&counts, 9, 2, 64).unwrap();
/// assert!(device > lift_scratch(Class::Sr, &counts, 64).unwrap().0);
/// ```
///
/// # Errors
/// [`lift_scratch`]'s.
pub fn pc_effective_hamiltonian_lifts_scratch(
    counts: &Counts,
    dim: usize,
    states: usize,
    lwork: usize,
) -> Result<(usize, usize)> {
    let n = counts.act;
    let (mut lift, mut pinned) = (rdm3_scratch_len(n, dim, 1), 5 * states * states);
    for &class in Class::ALL.iter().filter(|&&c| c != Class::Sijrs) {
        let (d, p) = lift_scratch(class, counts, lwork)?;
        lift = lift.max(d);
        pinned = pinned.max(p);
    }
    let rdms = n.pow(2) + n.pow(4) + n.pow(6);
    Ok((
        2 * rdms + dim * (states + 1) + 4 * states * states + 2 * states + lift,
        pinned,
    ))
}

/// Each direction's Schur lifts on every model state (the module's
/// "PC-QD"): per direction, ket N and class with a solve,
/// [`class_couplings_lift`] of N at its own entry of `pairs` (n × n
/// row-major, as [`pc_effective_hamiltonian_hvp`]'s) along N's own path on
/// the root set, its bras every other state's pairs (N, M), over `bases`,
/// [`pc_effective_hamiltonian_hvp`]'s base walks, at `floor`. `roots` is
/// the model states c_r, `dim × n` column-major and orthonormal, and
/// direction u is its n² entries' tangents in `pairs`' layout (dm1, dm2 and
/// dm3 alone read) and its raw ċ, laid as `roots`. `strings` are the CI's
/// α and β strings. `scratch` and `host` hold
/// [`pc_effective_hamiltonian_lifts_scratch`]'s doubles at syevd's work
/// over the classes' orders, `info` and `host_info` one `i32` each. It
/// synchronizes at each read back.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for `pairs` not n × n,
/// `bases` not eight a ket, `roots` not n vectors, a direction not n²
/// entries or its ċ not `roots`' length, or a `scratch` or `host` under its
/// size; `Numerical` for a ket kept below [`KEPT`](super::pc_lift::KEPT), naming the state and
/// the class; [`class_couplings_lift`]'s, with the ket's state in its
/// context; `trans_rdm3`'s.
///
/// # Panics
/// If `host` or `host_info` is not home: an earlier read failed and took
/// it.
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[allow(
    clippy::too_many_arguments,
    reason = "the point, its base walks, the roots, the directions and the tenants"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the generators, then per ket its path and its classes"
)]
#[allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "small scratch: the report, a lift and an overlap per state, class and direction"
)]
#[track_caller]
pub fn pc_effective_hamiltonian_lifts<B, H, I>(
    gpu: &GpuResources,
    (counts, strings): (&Counts, (&DeviceStringSet, &DeviceStringSet)),
    pairs: &[EnergyInputs<'_>],
    (bases, floor): (&[Held<B>], f64),
    roots: Part<'_, f64>,
    directions: &[(&[EnergyInputs<'_>], Part<'_, f64>)],
    (host, host_info): (&mut Option<H>, &mut Option<I>),
    (scratch, info): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<i32>),
) -> Result<Vec<PcQdLifts>>
where
    B: Deref<Target = [f64]>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let given: Vec<Option<EnergyInputs<'_>>> = pairs.iter().copied().map(Some).collect();
    let n = states(LIFT_WHO, &given)?;
    let dim = roots.len() / n;
    let mut lwork = 0;
    for &class in Class::ALL.iter().filter(|&&c| c != Class::Sijrs) {
        lwork = lwork.max(gpu.syevd_lwork(super::pc::sizes(class, counts).0)?);
    }
    let (need, pinned) = pc_effective_hamiltonian_lifts_scratch(counts, dim, n, lwork)?;
    let room = host.as_ref().map_or(0, |h| h.len());
    if dim * n != roots.len()
        || dim == 0
        || bases.len() != n * Class::ALL.len()
        || directions
            .iter()
            .any(|(e, c)| e.len() != n * n || c.len() != roots.len())
        || scratch.len() < need
        || room < pinned
        || info.is_empty()
    {
        return Err(Error::config(format!(
            "{LIFT_WHO}: {n} states take {} roots' doubles, {} base walks and, per direction, {} \
             entries and a ċ of the roots' length, a scratch of {need} and a host end of {pinned}; \
             given {} roots' doubles, {} base walks, a scratch of {} and a host end of {room}",
            n * dim.max(1),
            n * Class::ALL.len(),
            n * n,
            roots.len(),
            bases.len(),
            scratch.len()
        )));
    }
    for j in 0..n {
        for (x, &class) in Class::ALL.iter().enumerate() {
            if class != Class::Sijrs && walked(class, counts) {
                kept_refusal(class, &bases[j * Class::ALL.len() + x], Some(j))
                    .map_err(|e| e.with_context(LIFT_WHO))?;
            }
        }
    }
    let act = counts.act;
    let lens = [act * act, act.pow(4), act.pow(6)];
    let rdms: usize = lens.iter().sum();
    let at = |i: usize, j: usize| i * n + j;
    let fits = |x: usize| {
        i32::try_from(x).map_err(|_| {
            Error::config(format!(
                "{LIFT_WHO}: {x} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (di, ni) = (fits(dim)?, fits(n)?);
    let (mut second, mut rest) = split_at_mut(scratch, rdms);
    let (mut other, mut rest) = split_at_mut(&mut rest, rdms);
    let (mut gens, mut rest) = split_at_mut(&mut rest, dim * n);
    let (mut ku, mut rest) = split_at_mut(&mut rest, dim);
    let (mut gram, mut rest) = split_at_mut(&mut rest, n * n);
    let (mut cu, mut rest) = split_at_mut(&mut rest, n * n);
    let (mut uu, mut rest) = split_at_mut(&mut rest, n * n);
    // sym(Cᵀ Ċ)'s n², then a ket's a and b, n each: n² + 2n, which is
    // past 2 n² at one root.
    let (mut coef, mut work) = split_at_mut(&mut rest, n * n + 2 * n);
    let mut out = Vec::with_capacity(directions.len());
    for &(entries, c_dot) in directions {
        // U = Ċ − C sym(Cᵀ Ċ): the generators' u_r.
        gpu.gemm(
            OP_T, OP_N, ni, ni, di, 1.0, &roots, di, &c_dot, di, 0.0, &mut gram, ni,
        )?;
        let g = read(gpu, host, &gram)?;
        let sym = (0..n * n).map(|k| 0.5 * (g[k] + g[(k % n) * n + k / n]));
        put(gpu, host, &mut part_mut(&mut coef, 0, n * n), sym)?;
        gpu.stream().copy_device(&mut gens, &c_dot)?;
        let sym = part(&coef, 0, n * n);
        gpu.gemm(
            OP_N, OP_N, di, ni, ni, -1.0, &roots, di, &sym, ni, 1.0, &mut gens, di,
        )?;
        gpu.gemm(
            OP_T, OP_N, ni, ni, di, 1.0, &roots, di, &gens, di, 0.0, &mut cu, ni,
        )?;
        gpu.gemm(
            OP_T, OP_N, ni, ni, di, 1.0, &gens, di, &gens, di, 0.0, &mut uu, ni,
        )?;
        let (cu_h, uu_h) = (read(gpu, host, &cu)?, read(gpu, host, &uu)?);
        let mut lifts = vec![[NO_LIFT; 8]; n];
        let mut overlaps = vec![vec![[0.0; 8]; n]; n];
        // A ket the direction moves only at its round-off has no path.
        let moved = (0..n).map(|r| uu_h[r + r * n]).fold(0.0, f64::max);
        let still = f64::EPSILON.powi(2) * dim as f64 * moved;
        for ket in 0..n {
            if uu_h[ket + ket * n] <= still {
                continue;
            }
            let _ket = scope!("ket lift");
            // K u_N = U a − C b: a_r = c_r·u_N, b_r = ξ_r·u_N.
            let a = (0..n).map(|r| cu_h[r + ket * n]);
            let b = (0..n).map(|r| {
                uu_h[r + ket * n]
                    - (0..n)
                        .map(|s| cu_h[s + r * n] * cu_h[s + ket * n])
                        .sum::<f64>()
            });
            put(
                gpu,
                host,
                &mut part_mut(&mut coef, n * n, 2 * n),
                a.chain(b),
            )?;
            let (a, b) = (part(&coef, n * n, n), part(&coef, n * n + n, n));
            gpu.gemv(OP_N, di, ni, 1.0, &gens, di, &a, 0.0, &mut ku)?;
            gpu.gemv(OP_N, di, ni, -1.0, &roots, di, &b, 1.0, &mut ku)?;
            let c_n = part(&roots, ket * dim, dim);
            let u_n = part(&gens, ket * dim, dim);
            let ku_n = part(&ku, 0, dim);
            // Γ″ = Γ(K u_N, c_N) + Γ(c_N, K u_N) + 2 Γ(u_N, u_N).
            for (k, (bra, side, alpha)) in
                [(&ku_n, &c_n, 0.0), (&c_n, &ku_n, 1.0), (&u_n, &u_n, 2.0)]
                    .into_iter()
                    .enumerate()
            {
                let into = if k == 0 { &mut second } else { &mut other };
                let (mut g1, mut rest) = split_at_mut(into, lens[0]);
                let (mut g2, mut g3) = split_at_mut(&mut rest, lens[1]);
                trans_rdm3(
                    gpu,
                    strings,
                    (bra, side),
                    (Parity::None, Parity::None),
                    (&mut g1, &mut g2, &mut g3),
                    &mut work,
                )?;
                if k > 0 {
                    let whole = Block::whole(&[rdms]);
                    permute(gpu, alpha, (&other, &whole), 1.0, (&mut second, &whole))?;
                }
            }
            let norm2 = uu_h[ket + ket * n];
            let own = &entries[at(ket, ket)];
            let others: Vec<usize> = (0..n).filter(|&m| m != ket).collect();
            let bras: Vec<(&EnergyInputs<'_>, &EnergyInputs<'_>)> = others
                .iter()
                .map(|&m| (&pairs[at(ket, m)], &entries[at(ket, m)]))
                .collect();
            let path = (
                (own.dm1, own.dm2, own.dm3),
                (
                    part(&second, 0, lens[0]),
                    part(&second, lens[0], lens[1]),
                    part(&second, lens[0] + lens[1], lens[2]),
                ),
            );
            for (x, &class) in Class::ALL.iter().enumerate() {
                if class == Class::Sijrs || !walked(class, counts) {
                    continue;
                }
                let (lift, by_bra) = class_couplings_lift(
                    gpu,
                    (class, counts),
                    (&pairs[at(ket, ket)], &bras),
                    path,
                    (&bases[ket * Class::ALL.len() + x], floor, ket),
                    (&mut *host, &mut *host_info),
                    &mut work,
                    &mut *info,
                )
                .map_err(|e| e.with_context(format!("{LIFT_WHO}: state {ket}")))?;
                lifts[ket][x] = Lift {
                    lift: if norm2 > 0.0 { lift.lift / norm2 } else { 0.0 },
                    ..lift
                };
                for (&m, o) in others.iter().zip(by_bra) {
                    overlaps[ket][m][x] = o;
                }
            }
        }
        out.push(PcQdLifts { lifts, overlaps });
    }
    Ok(out)
}

/// [`pc_effective_hamiltonian_lifts`]' name in its errors.
const LIFT_WHO: &str = "nevpt2::pc_effective_hamiltonian_lifts";

/// No null mode, so no lift.
const NO_LIFT: Lift = Lift {
    null: 0,
    lift: 0.0,
    step: f64::INFINITY,
};

/// [`pc_effective_hamiltonian_hvp`]'s name in its errors.
const PC_WHO: &str = "nevpt2::pc_effective_hamiltonian_hvp";

/// The fixed seed at no multiplier: the walk's reads alone.
const ZERO: Seed<'static> = Seed::Fixed {
    p: &[],
    q: &[],
    r: &[],
    eta: (0.0, 0.0),
};

/// `f` over the bars a pair's norm walk adds onto: `shared`'s shared
/// fields and the transition dm1, dm2 and dm3 laid in `dms`. No norm term
/// reads h1e, h2e, f3ca or f3ac, so those are never written.
fn with_pair<R>(
    shared: &mut EnergyBars<'_>,
    dms: &mut PartMut<'_, f64>,
    act: usize,
    f: impl FnOnce(&mut EnergyBars<'_>) -> Result<R>,
) -> Result<R> {
    let (mut dm1, mut rest) = split_at_mut(dms, act * act);
    let (mut dm2, mut dm3) = split_at_mut(&mut rest, act.pow(4));
    let mut on = EnergyBars {
        h1e: whole_mut(&mut shared.h1e),
        h2e: whole_mut(&mut shared.h2e),
        h1e_v_sr: whole_mut(&mut shared.h1e_v_sr),
        h1e_v_si: whole_mut(&mut shared.h1e_v_si),
        h1e_v_sir: whole_mut(&mut shared.h1e_v_sir),
        dm1: whole_mut(&mut dm1),
        dm2: whole_mut(&mut dm2),
        dm3: whole_mut(&mut dm3),
        f3ca: whole_mut(&mut shared.f3ca),
        f3ac: whole_mut(&mut shared.f3ac),
        e_core: &mut *shared.e_core,
        e_virt: &mut *shared.e_virt,
    };
    f(&mut on)
}

/// A copy of what a walk read.
fn copied(read: &Report) -> Report {
    Report {
        norm: read.norm.clone(),
        h: read.h.clone(),
        delta: read.delta.clone(),
        eta: read.eta,
    }
}

/// One ordered pair's six shifted norm passes of `class` along `along` at
/// the step `s`, each seeded with `bar` at its rung's weight (`bar` empty:
/// the reads alone), over the pair's `entry` at `blocks`: T's derivative
/// along the line by the exact weights, `count` perturbers, and each rung's
/// T in [`LINE`]'s order, + then −; `Numerical` when a rung read another
/// count.
#[allow(
    clippy::too_many_arguments,
    reason = "the walk, the pair, the line, the seed and the reverse's"
)]
#[allow(
    clippy::type_complexity,
    reason = "the pair's point and its name, as the message takes it"
)]
#[allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "six reads and their weighted sum, a double a perturber, as the reverse's own finish"
)]
#[track_caller]
fn pair_rungs<D: DeviceSlice<f64>, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (class, counts, batch, lens): (Class, &Counts, Batch, &[usize; 15]),
    (blocks, entry, (bra, ket)): (
        &MoBlocks<impl DeviceSlice<f64>>,
        &EnergyInputs<'_>,
        (usize, usize),
    ),
    (along, s): ((&MoBlocks<D>, &EnergyInputs<'_>), f64),
    (bar, count): (&[f64], usize),
    on: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let mut t_dot = vec![0.0; count];
    let mut t_rungs = Vec::new();
    let (mut held, mut rest) = split_at_mut(work, lens.iter().sum());
    for (k, weight) in LINE {
        for sign in [1.0, -1.0] {
            let t = sign * k * s;
            let coefficient = sign * weight / (2.0 * k * s);
            let scaled: Vec<f64> = bar.iter().map(|b| coefficient * b).collect();
            let line = [(along, 1.0)];
            let e_core = moved(entry.e_core, &line, t, |d| d.e_core);
            let e_virt = moved(entry.e_virt, &line, t, |d| d.e_virt);
            let (at_inputs, at_blocks) = shift(
                gpu,
                lens,
                (blocks, entry),
                &line,
                t,
                &mut held,
                (&e_core, &e_virt),
            )?;
            let read = reverse(
                gpu,
                class,
                counts,
                &at_blocks,
                &at_inputs,
                batch,
                Seed::Transition(&scaled),
                on,
                (&mut *lambda, frozen),
                host,
                &mut rest,
            )?;
            if read.amplitudes.len() != count {
                return Err(Error::numerical(format!(
                    "{WHO}: the transition ({bra}, {ket})'s {class:?} walk at the rung {t:e} \
                     read {} perturbers where the base point read {count}",
                    read.amplitudes.len(),
                )));
            }
            for (d, v) in t_dot.iter_mut().zip(&read.amplitudes) {
                *d += coefficient * v;
            }
            t_rungs.push(read.amplitudes);
        }
    }
    Ok((t_dot, t_rungs))
}

/// One tuple of ket N in a coupling (M, N), as its defect is scored: the
/// coupling's transition tangent along the direction and along its
/// partner, Δ + η at the ket's η (a kept tuple's own, an empty one's mean
/// over the pair), and ρ_τ where the pair both populate it.
#[derive(Clone, Copy)]
struct Tuple {
    t_u: f64,
    t_v: f64,
    gap: f64,
    rho: Option<f64>,
}

/// The coupling defect of each of a coupling's `tuples` on its ket (the
/// module's "Empty perturbers"): ρ_τ weighted by the tuple's share of the
/// coupling's first order, max(|Ṫ_u|, |Ṫ_v|) / |Δ + η|, over the largest
/// such share; zero where no pair populates the tuple, where its
/// transition tangent is zero, and when every share is.
#[allow(
    clippy::disallowed_methods,
    reason = "a score a tuple, as the reverse's own finish"
)]
fn coupling_scores(tuples: &[Tuple]) -> Vec<f64> {
    let share = |t: &Tuple| t.t_u.abs().max(t.t_v.abs()) / t.gap.abs();
    let largest = tuples.iter().map(share).fold(0.0_f64, f64::max);
    tuples
        .iter()
        .map(|t| match t.rho {
            Some(rho) if largest > 0.0 => rho * share(t) / largest,
            _ => 0.0,
        })
        .collect()
}

/// Every refused pair of the call in one `Numerical` error, the couplings'
/// first, or none.
fn refusal(couplings: &[String], kets: &[String]) -> Option<Error> {
    if couplings.is_empty() && kets.is_empty() {
        return None;
    }
    let all: Vec<&str> = couplings.iter().chain(kets).map(String::as_str).collect();
    Some(Error::numerical(format!(
        "{WHO}: {} empty tuple(s) (|N| <= 1e-14) a direction and its partner both populate have \
         H not proportional to N on the pair, their weighted defect past {DEFECT:e} ({} in a \
         coupling, {} on a ket's own tables); the couplings have no Hessian on those pairs: {}",
        all.len(),
        couplings.len(),
        kets.len(),
        all.join("; ")
    )))
}

/// Sijrs's share of a pair walk's product along `along`, its blocks' and
/// the first entry's tangents (the module's "The walk"): Sijrs reads no
/// RDM, so its bars are the one-state product's at weight `trace`, tr W,
/// onto `on` and Λ. Along Ḃ at fixed ε by the shifted passes, exact by
/// degree; along ε̇ analytically, at `trace` ε̇. `work` holds
/// [`super::sc_hvp::hvp_scratch`]'s for Sijrs. It returns Sijrs's energy at
/// `inputs`, as the forward's.
#[allow(
    clippy::too_many_arguments,
    reason = "the point, the line, the weight and the reverse's"
)]
#[allow(
    clippy::disallowed_methods,
    reason = "the orbital energies' tangent at tr W, a double an orbital"
)]
#[track_caller]
fn sijrs_at_trace<D: DeviceSlice<f64>, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    along: (&MoBlocks<D>, &EnergyInputs<'_>),
    (batch, trace): (Batch, f64),
    on: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Result<ClassEnergy> {
    let _sijrs = scope!("sijrs");
    let lens = shifted_lens(counts);
    if let Some(s) = line_step(gpu, (blocks, inputs), along, true, host, work)? {
        let (mut held, mut rest) = split_at_mut(work, lens.iter().sum());
        for (k, weight) in LINE {
            for sign in [1.0, -1.0] {
                let t = sign * k * s;
                let (at_inputs, at_blocks) = shift(
                    gpu,
                    &lens,
                    (blocks, inputs),
                    &[(along, 1.0)],
                    t,
                    &mut held,
                    (inputs.e_core, inputs.e_virt),
                )?;
                let seed = Seed::Own {
                    weight: trace * sign * weight / (2.0 * k * s),
                    a: &[],
                };
                reverse(
                    gpu,
                    Class::Sijrs,
                    counts,
                    &at_blocks,
                    &at_inputs,
                    batch,
                    seed,
                    on,
                    (&mut *lambda, frozen),
                    host,
                    &mut rest,
                )?;
            }
        }
    }
    let scaled = |x: &[f64]| -> Vec<f64> { x.iter().map(|v| trace * v).collect() };
    let (e_core, e_virt) = (scaled(along.1.e_core), scaled(along.1.e_virt));
    sijrs_along(
        gpu,
        counts,
        blocks,
        inputs,
        batch,
        (&e_core, &e_virt),
        on,
        (&mut *lambda, frozen),
        host,
        work,
    )
}

/// Whether a ket's perturber `t` is one the energy's guard drops: |N| ≤
/// 1e-14, never a one-function class's.
fn guarded(read: &Report, t: usize) -> bool {
    read.eta.is_none() && read.norm[t].abs() <= NUMERICAL_ZERO
}

/// A ket's amplitudes c at what its walk read: −N / d, d = N Δ + H, or a
/// one-function class's −1 / (Δ + η); 0 on a guarded perturber.
#[allow(
    clippy::disallowed_methods,
    reason = "a double a perturber, as the reverse's own finish"
)]
fn amplitudes(read: &Report) -> Vec<f64> {
    (0..read.norm.len())
        .map(|t| match read.eta {
            Some((xy, s)) => -1.0 / (read.delta[t] + xy / s),
            None if guarded(read, t) => 0.0,
            None => {
                let n = read.norm[t];
                -n / (n * read.delta[t] + read.h[t])
            }
        })
        .collect()
}

/// The amplitudes' tangent at `read` along the reads' derivatives `dot`:
/// ċ = −Ṅ / d + N ḋ / d², or a one-function class's c² (Δ̇ + η̇).
#[allow(
    clippy::disallowed_methods,
    reason = "a double a perturber, as the reverse's own finish"
)]
fn amplitudes_dot(read: &Report, dot: &Report) -> Vec<f64> {
    (0..read.norm.len())
        .map(|t| match (read.eta, dot.eta) {
            (Some((xy, s)), Some((xy_dot, s_dot))) => {
                let eta = xy / s;
                let c = -1.0 / (read.delta[t] + eta);
                c * c * (dot.delta[t] + (xy_dot - eta * s_dot) / s)
            }
            _ if guarded(read, t) => 0.0,
            _ => {
                let (n, h, delta) = (read.norm[t], read.h[t], read.delta[t]);
                let d = n * delta + h;
                let d_dot = dot.norm[t] * delta + n * dot.delta[t] + dot.h[t];
                -dot.norm[t] / d + n * d_dot / (d * d)
            }
        })
        .collect()
}

/// A walk's reads that do not move: every derivative zero.
#[allow(
    clippy::disallowed_macros,
    reason = "a double a perturber, as the reverse's own finish"
)]
fn still(read: &Report) -> Report {
    let count = read.norm.len();
    Report {
        norm: vec![0.0; count],
        h: vec![0.0; count],
        delta: vec![0.0; count],
        eta: read.eta.map(|_| (0.0, 0.0)),
    }
}

/// The reads' derivatives along the line, from the shifted passes' reads
/// `rungs` ([`LINE`]'s order, + then −) at the step `s`, by the exact
/// weights; `Numerical` when a rung read another count or form.
#[allow(
    clippy::disallowed_macros,
    reason = "a double a perturber, as the reverse's own finish"
)]
fn derivative(class: Class, read: &Report, rungs: &[Report], s: f64) -> Result<Report> {
    let count = read.norm.len();
    let mut dot = still(read);
    for ((k, weight), pair) in LINE.iter().zip(rungs.chunks(2)) {
        for (sign, r) in [1.0, -1.0].iter().zip(pair) {
            let coefficient = sign * weight / (2.0 * k * s);
            if r.norm.len() != count || r.eta.is_some() != read.eta.is_some() {
                return Err(Error::numerical(format!(
                    "{WHO}: the {class:?} walk at the rung {:e} read {} perturbers{} where the \
                     base point read {count}{}",
                    sign * k * s,
                    r.norm.len(),
                    if r.eta.is_some() {
                        " as one function"
                    } else {
                        ""
                    },
                    if read.eta.is_some() {
                        " as one function"
                    } else {
                        ""
                    },
                )));
            }
            for (to, from) in [
                (&mut dot.norm, &r.norm),
                (&mut dot.h, &r.h),
                (&mut dot.delta, &r.delta),
            ] {
                for (d, x) in to.iter_mut().zip(from) {
                    *d += coefficient * x;
                }
            }
            if let (Some(d), Some(x)) = (dot.eta.as_mut(), r.eta) {
                d.0 += coefficient * x.0;
                d.1 += coefficient * x.1;
            }
        }
    }
    Ok(dot)
}

/// A transition's T second table along the line, the seven-point second
/// difference `(Σ_k w_k (A(k s) + A(−k s)) − 490 A(0)) / 180 s²`, `w =
/// (270, −27, 2)`, of its reads `at` at the point and `rungs` at the six
/// shifted ones ([`LINE`]'s order, + then −): exact for A of degree at
/// most seven, as a ket's N and H second tables, which are
/// [`super::sc_hvp`]'s lines' ("Empty perturbers").
#[allow(
    clippy::disallowed_methods,
    reason = "a double a perturber, as the reverse's own finish"
)]
fn second<'a>(at: &[f64], rungs: impl IntoIterator<Item = &'a [f64]>, s: f64) -> Vec<f64> {
    const W: [f64; 3] = [270.0, -27.0, 2.0];
    let mut out: Vec<f64> = at.iter().map(|x| -490.0 * x).collect();
    for (r, rung) in rungs.into_iter().enumerate() {
        for (o, x) in out.iter_mut().zip(rung) {
            *o += W[r / 2] * x;
        }
    }
    out.iter_mut().for_each(|o| *o /= 180.0 * s * s);
    out
}

/// A perturber's ray's limit along a direction: T̄ = −1 / (Δ + η) at η =
/// H^uu / N^uu, and its second tables.
#[derive(Clone, Copy)]
struct Ray {
    tbar: f64,
    eta: f64,
    nuu: f64,
    huu: f64,
}

/// The empty perturbers a direction populates on one ket (the module's
/// "Empty perturbers"): N^uu above [`POPULATED`] of the ket's population
/// scale, the larger of its largest |N^uu| and its largest |N| over (8
/// s)², over the ket's finished classes `finished`, their reads `reads`
/// and second tables `seconds` (N's, H's) at the step `s`. It returns the
/// ket's report, its scale 0 when nothing is empty, and per class each
/// perturber's ray's limit, `None` where it is not populated.
#[allow(
    clippy::disallowed_macros,
    reason = "a limit a perturber, as the reverse's own finish"
)]
fn populated(
    reads: &[Report],
    seconds: &[(Vec<f64>, Vec<f64>)],
    s: f64,
    finished: &[Class],
) -> (EmptyReport, Vec<Vec<Option<Ray>>>) {
    let mut report = EmptyReport::default();
    let mut rays: Vec<Vec<Option<Ray>>> = reads.iter().map(|r| vec![None; r.norm.len()]).collect();
    if !reads
        .iter()
        .any(|r| (0..r.norm.len()).any(|t| guarded(r, t)))
    {
        return (report, rays);
    }
    let largest = reads
        .iter()
        .flat_map(|r| &r.norm)
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    report.scale = seconds
        .iter()
        .flat_map(|(n, _)| n)
        .fold(largest / (64.0 * s * s), |m, x| m.max(x.abs()));
    for (((read, (nuu, huu)), class), rays) in
        reads.iter().zip(seconds).zip(finished).zip(&mut rays)
    {
        let at = Class::ALL.iter().position(|c| c == class).unwrap_or(0);
        for (t, ray) in rays.iter_mut().enumerate() {
            if guarded(read, t) && nuu[t] > POPULATED * report.scale {
                report.populated[at].push(t);
                report.population = report.population.max(nuu[t]);
                let eta = huu[t] / nuu[t];
                *ray = Some(Ray {
                    tbar: -1.0 / (read.delta[t] + eta),
                    eta,
                    nuu: nuu[t],
                    huu: huu[t],
                });
            }
        }
    }
    (report, rays)
}

/// A ket's multipliers on its own tables, in the amplitudes' order, and a
/// one-function class's block coefficients (a, b), as [`Seed::Fixed`]
/// takes them.
struct Fixed {
    p: Vec<f64>,
    q: Vec<f64>,
    r: Vec<f64>,
    eta: (f64, f64),
}

impl Fixed {
    /// At what the ket's walk read, its amplitudes `c`, τ and its own
    /// weight `w` (the module's "One finish for every coupling"); zero on a
    /// guarded perturber.
    #[allow(
        clippy::disallowed_macros,
        reason = "a double a perturber, as the reverse's own finish"
    )]
    fn at(read: &Report, c: &[f64], tau: &[f64], w: f64) -> Fixed {
        let count = read.norm.len();
        let mut f = Fixed {
            p: vec![0.0; count],
            q: vec![0.0; count],
            r: vec![0.0; count],
            eta: (0.0, 0.0),
        };
        if let Some((xy, s)) = read.eta {
            let mut eta_bar = 0.0;
            for t in 0..count {
                f.p[t] = w * c[t];
                f.r[t] = tau[t] * c[t] * c[t];
                eta_bar += f.r[t];
            }
            let a = eta_bar / s;
            f.eta = (a, -2.0 * (xy / s) * a);
            return f;
        }
        for t in (0..count).filter(|&t| !guarded(read, t)) {
            let (n, h, delta) = (read.norm[t], read.h[t], read.delta[t]);
            let d2 = (n * delta + h).powi(2);
            f.p[t] = -tau[t] * h / d2 + w * c[t];
            f.q[t] = tau[t] * n / d2;
            f.r[t] = tau[t] * n * n / d2;
        }
        f
    }

    /// The multipliers' tangent at the reads `read` along their
    /// derivatives `dot`, the amplitudes and their tangent `c`, τ and τ̇ and
    /// the ket's own weight `w` (the module's "The two terms").
    #[allow(
        clippy::disallowed_macros,
        reason = "a double a perturber, as the reverse's own finish"
    )]
    fn tangent(
        (read, dot): (&Report, &Report),
        (c, c_dot): (&[f64], &[f64]),
        (tau, tau_dot): (&[f64], &[f64]),
        w: f64,
    ) -> Fixed {
        let count = read.norm.len();
        let mut f = Fixed {
            p: vec![0.0; count],
            q: vec![0.0; count],
            r: vec![0.0; count],
            eta: (0.0, 0.0),
        };
        if let (Some((xy, s)), Some((xy_dot, s_dot))) = (read.eta, dot.eta) {
            let eta = xy / s;
            let eta_dot = (xy_dot - eta * s_dot) / s;
            let (mut eta_bar, mut eta_bar_dot) = (0.0, 0.0);
            for t in 0..count {
                f.p[t] = w * c_dot[t];
                f.r[t] = tau_dot[t] * c[t] * c[t] + 2.0 * tau[t] * c[t] * c_dot[t];
                eta_bar += tau[t] * c[t] * c[t];
                eta_bar_dot += f.r[t];
            }
            let a = eta_bar / s;
            let a_dot = eta_bar_dot / s - eta_bar * s_dot / (s * s);
            f.eta = (a_dot, -2.0 * (eta_dot * a + eta * a_dot));
            return f;
        }
        for t in (0..count).filter(|&t| !guarded(read, t)) {
            let (n, h, delta) = (read.norm[t], read.h[t], read.delta[t]);
            let (n_dot, h_dot) = (dot.norm[t], dot.h[t]);
            let d = n * delta + h;
            let d_dot = n_dot * delta + n * dot.delta[t] + h_dot;
            let (d2, d3) = (d * d, d * d * d);
            let (tau, tau_dot) = (tau[t], tau_dot[t]);
            f.p[t] = -(tau_dot * h + tau * h_dot) / d2 + 2.0 * tau * h * d_dot / d3 + w * c_dot[t];
            f.q[t] = (tau_dot * n + tau * n_dot) / d2 - 2.0 * tau * n * d_dot / d3;
            f.r[t] =
                (tau_dot * n * n + 2.0 * tau * n * n_dot) / d2 - 2.0 * tau * n * n * d_dot / d3;
        }
        f
    }
}

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::{Tuple, coupling_scores, refusal};
    use crate::nevpt2::sc_hvp::Pair;

    const DELTA: f64 = 0.75;

    /// A kept tuple of the coupling, its η its own: it sets the scale and
    /// scores nothing.
    const KEPT: Tuple = Tuple {
        t_u: 0.4,
        t_v: -0.2,
        gap: 1.1,
        rho: None,
    };

    /// The empty tuple a pair populates, its tables `pair`, at transition
    /// tangents (t_u, t_v).
    fn empty(pair: &Pair, (t_u, t_v): (f64, f64)) -> Tuple {
        let eta = 0.5 * (pair.huu / pair.nuu + pair.hvv / pair.nvv);
        Tuple {
            t_u,
            t_v,
            gap: DELTA + eta,
            rho: Some(pair.defect(DELTA)),
        }
    }

    /// The coupling score is zero on a proportional pair (u, 2u) and on a
    /// tuple with a zero transition tangent, and positive on a generic pair
    /// (the module's "Empty perturbers", Partners).
    #[test]
    fn the_coupling_score_is_zero_on_a_proportional_pair_and_a_zero_tangent() {
        let (nuu, huu) = (0.5, -0.125);
        let proportional = Pair {
            nuu,
            huu,
            nvv: 4.0 * nuu,
            hvv: 4.0 * huu,
            nuv: 2.0 * nuu,
            huv: 2.0 * huu,
        };
        let generic = Pair {
            nuu,
            huu,
            nvv: 0.3,
            hvv: 0.2,
            nuv: 0.1,
            huv: 0.05,
        };
        let scores = coupling_scores(&[
            KEPT,
            empty(&proportional, (0.3, 0.6)),
            empty(&generic, (0.0, 0.0)),
            empty(&generic, (0.25, -0.1)),
        ]);
        assert_eq!(scores[..3], [0.0; 3], "{scores:?}");
        assert!(scores[3] > 0.1, "{scores:?}");
        assert_eq!(
            coupling_scores(&[empty(&generic, (0.0, 0.0))]),
            [0.0],
            "a coupling with no first order scores nothing"
        );
    }

    /// A refused set of two pairs is named in one `Numerical` error, the
    /// coupling's first.
    #[test]
    fn a_refused_set_is_named_in_one_error_couplings_first() {
        assert!(refusal(&[], &[]).is_none());
        let coupling = "coupling (1, 0), Si tuple 3, direction 0 and its partner: rho_tau 2e-1";
        let ket = "state 0, Si perturber 3, direction 0 and its partner: rho_tau 2e-1";
        let e = refusal(&[coupling.to_owned()], &[ket.to_owned()]).expect("two refused pairs");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        let message = e.to_string();
        let (at_coupling, at_ket) = (message.find(coupling), message.find(ket));
        assert!(
            at_coupling.is_some() && at_ket.is_some() && at_coupling < at_ket,
            "{message}"
        );
    }
}
