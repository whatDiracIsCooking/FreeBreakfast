//! The two-step, state-averaged CASSCF loop on gpu0, over the SCF's
//! `EriManager`: the port of `cpp-final:src/mcscf/solve` over
//! `fb-orbital-opt`'s generalized TRAH in place of the C++ tree's own
//! subspace code (`docs/casscf.md`, "The loop", "The step"). Each macro
//! iteration, at the current C:
//!
//! 1. **The integrals**, [`EriManager::active_space`]: E_core, h_eff,
//!    (tu|vw), ppaa and papa; h_eff and (tu|vw) read once into the sigma.
//! 2. **The CI**, `fb_ci::solver`'s, warm-started from the last
//!    iteration's roots, accepted or rejected (the first from the caller's
//!    guess, or the solver's own), to the relative residual
//!    `min(1e-8, 1e-4 ‖g‖²)`, ‖g‖ the last iteration's or, when larger,
//!    the last step's model gradient at its trial, `|μ| ‖x‖`, held at or
//!    above [`ci_tolerance_for`]'s floor.
//! 3. **The RDMs, the energy and the gradient** at the weights,
//!    `fb_ci::rdm::rdm12` and [`fock::build`]. With dynamic weights
//!    ([`DynamicWeights`], `docs/casscf.md`, "Dynamic weights") the
//!    first iteration's are set from its CI's energies before them.
//! 4. **Convergence**: |ΔE| < `conv_tol` over the last accepted iteration
//!    and ‖g‖ < `conv_tol_grad`, so at least two iterations, and with
//!    dynamic weights the largest change of a weight the roots' energies
//!    give over the held ones under 1e-8. Converged on a
//!    CI looser than the floor, the CI is solved again at the same orbitals
//!    to the floor, warm from its own roots, and the RDMs, the energy and
//!    the gradient rebuilt over it ("The final CI"); still converged, the
//!    loop returns, and otherwise goes on, the schedule at its floor.
//! 5. **Rejection**: a rise of the weighted energy past 1e-11 hartree
//!    over the last accepted iteration rejects the trial: C returns to the
//!    accepted orbitals and the step is searched again in the same
//!    subspace at [`SHRINK`] of its length ([`Trah::within`]), with no new
//!    product.
//! 6. **The step**: [`Trah::solve`] over [`RelaxedHessian`], H̃, its CI
//!    response solved to 1e-8, or [`response_tolerance_for`] of the point's
//!    ‖g‖ at a share [`Tenants::response_per_gradient`] sets, and
//!    deflated as a Z-vector's is (`crate::zvector`, "Deflation"): the
//!    step's first product harvests each root's few lowest Ritz vectors
//!    of the preconditioned response, at H₀ and the roots of this macro
//!    iteration, and every later product of the step is deflated by them,
//!    to the same stop (#3998); the
//!    gradient g and H's diagonal, the Davidson's preconditioner
//!    `(diag − θ)⁻¹` at each iteration's Ritz value θ, its denominator held
//!    off zero at 1e-8, to a tenth of ‖g‖, or with fixed weights under
//!    ‖g‖ 1e-3 a tenth of `1e3 ‖g‖²` held at or above `conv_tol_grad`
//!    ([`Tenants::micro_per_gradient`]), so the loop's tail converges
//!    quadratically; [`Trah::within`] at the trust radius, and the trial
//!    `C exp(κ(x))` ([`rotation::exp`]). An accepted trial sets the radius
//!    by [`updated`] from the ratio of the actual change to the model's
//!    `q`, which carries no factor: g and H̃ are the energy's own
//!    derivatives in the packed pairs. A trial whose |q| is under the
//!    rejection's 1e-11 leaves the radius as it is: its actual change is
//!    the energy's noise (a few ulps of E, 1.4e-14 at E −76), so the ratio
//!    says nothing of the model, and read anyway it collapsed the radius
//!    from 1 to 3e-6 on the equal-weight SA3 water near |g| 1e-7, which
//!    then stalled near 1e-8 (#3744).
//!
//! **Dynamic weights are held through a macro iteration**: a trial is
//! judged at the weights its step was taken at, and an accepted one sets
//! them from its roots' energies, its RDMs, energy and gradient evaluated
//! again at them (its CI kept) before the step from it. The step is over
//! H̃ at the held weights, the weights' own dependence on the energies
//! left out of it, so the last iterations are a fixed-point iteration in
//! the weights. At convergence the solution is the fixed-weight state
//! average at the held weights, which the third condition holds to the
//! function of its energies.
//!
//! The C++ loop's negative-curvature cut is an option, off by default
//! ([`Tenants::negative_curvature_cut`]); its level shift and its
//! persistent subspace are not ported (`docs/casscf.md`, "The step").
//! Each stage is a scope of the caller's step (`integrals`, `ci`, `fock`,
//! `step`, `rotation`). At the solution, [`Tenants::canonicalize`] puts
//! the core and the virtuals in the state-averaged Fock's eigenvectors,
//! the port of `cpp-final:src/pipeline/casscf`'s canonicalization.
//!
//! **Over a restricted space** ([`Spans::restricted`], `docs/rasscf.md`,
//! "The loop") the loop is this one, state-specific or state-averaged at
//! fixed weights, with two changes the layout carries: the pairs are
//! [`Pairs::with_subspaces`]' over the spec's RAS1, RAS2 and RAS3, the
//! active–active ones across two subspaces among them, so g, H's diagonal,
//! H̃ and the rotation run over them ([`fock::build_with_subspaces`],
//! [`Hessian::with_subspaces`], [`Response::restricted`]); and the CI, its
//! RDMs and the response are over the restricted sets the caller uploaded,
//! in the full layout. [`Tenants::canonicalize`] is unchanged: the active
//! orbitals stay as the loop left them, since a rotation across subspaces
//! changes the energy. A CAS is the one-subspace case, its layout and its
//! numbers unchanged.
//!
//! **Its scratch is the caller's step scratch**, laid out by
//! [`Spans::new`] in `mem_budget` and carved once a body
//! ([`Spans::carve`]), the CI solver's, the CI response's and TRAH's among
//! it; C, the CI vectors, the manager's scratch buffer, the two sigmas and
//! the strings are the caller's.
//!
//! | C++ (`cpp-final:src/mcscf/solve`) | Rust |
//! |---|---|
//! | `solve` | [`Tenants::solve`], over [`Spans::carve`]'s tenants |
//! | `solve_footprint` | [`Spans::new`], the layout `mem_budget` declares |
//! | `Options`' `conv_tol`, `conv_tol_grad`, `max_cycle` | [`Options`], the C++ defaults |
//! | `Options`' tuning (`energy_rise_tolerance`, `ci_loosest`, `ci_per_gradient`) | fixed at the C++ defaults |
//! | `Options`' trust radius, `max_micro` and augmented-Hessian keys | `trah`'s own (`docs/casscf.md`, "The step") |
//! | `Options`' `negative_curvature_fraction`, `curvature_dominance`, `trust_agreement` | [`Tenants::negative_curvature_cut`], off by default, at the C++ defaults |
//! | `ci_tolerance_for` | [`ci_tolerance_for`] |
//! | `Iteration`, `Solution` | [`Iteration`], [`Solution`]; C and the CI vectors in the caller's buffers |
//! | `DensityFitting`, the integral-direct and approximate-Hessian modes | not ported: the SCF's fitted manager alone (`docs/casscf.md`, "The decisions") |

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::solver::{Roots, Solver, Solving};
use fb_ci::strings::{DeviceStringSet, Space, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};
use fb_orbital_opt::trah::{INITIAL_RADIUS, Newton, SHRINK, Scaled, Trah, TrahSpans, updated};
use fb_recipes::LinearOperator;
use fb_recipes::davidson::Preconditioner;
use std::time::Instant;

use crate::canonical;
use crate::dynamic_weights::DynamicWeights;
use crate::fock::{self, Matrices};
use crate::hessian::{self, Hessian};
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::{RelaxedHessian, Responding, Response, ResponseCounts};
use crate::{OP_N, home};
use crate::{ras, rotation};

/// The GPU the loop runs on: the privileged one.
const GPU0: usize = 0;

/// A rise of the weighted energy past this, in hartree, rejects a trial:
/// not 0, since near convergence the energy's own noise (the CI's
/// residual, the fit's rounding) is about 1e-12. A trial the model
/// changes by less leaves the trust radius, its ratio being that noise's.
const ENERGY_RISE: f64 = 1e-11;

/// The CI's loosest relative tolerance, and its share of the last ‖g‖².
const CI_LOOSEST: f64 = 1e-8;
const CI_PER_GRADIENT: f64 = 1e-4;

/// The CI's own floor, its relative tolerance near convergence, which
/// [`ci_tolerance_for`] tightens when `conv_tol_grad` asks.
const CI_FLOOR: f64 = 1e-12;

/// [`ci_tolerance_for`]: the CI's absolute residual held to this share of
/// `conv_tol_grad`, and its relative tolerance never below the roundoff
/// floor, where the Davidson still converges.
const CI_PER_GRADIENT_BAR: f64 = 1e-2;
const CI_ROUNDOFF: f64 = 1e-14;

/// The CI's most Davidson iterations a solve, the C++ tree's.
const CI_ITERATIONS: usize = 100;

/// The preconditioner's denominator, |diag(H) − θ| at the Davidson's Ritz
/// value θ, held off zero at this.
const DIAGONAL_FLOOR: f64 = 1e-8;

/// The CI response's relative stop at a step ([`response_tolerance_for`]):
/// a share of ‖g‖, 0 by default, held between the C++ tree's fixed 1e-8
/// and the loosest.
const RESPONSE_TIGHTEST: f64 = 1e-8;
const RESPONSE_LOOSEST: f64 = 1e-4;

/// The negative-curvature cut ([`Tenants::negative_curvature_cut`]), the
/// C++ loop's: a step along negative curvature, `xᵀH̃x < 0`, is cut to
/// `CUT_FRACTION` of the radius unless the last accepted step's change
/// was within `TRUST_AGREEMENT` of its model's and the gradient drives
/// this one, `|gᵀx|` at least `1 / CURVATURE_DOMINANCE` of `|xᵀH̃x| / 2`.
const CUT_FRACTION: f64 = 0.25;
const TRUST_AGREEMENT: f64 = 0.25;
const CURVATURE_DOMINANCE: f64 = 10.0;

/// The ‖g‖ under which a step's micro-iterations tighten, by default with
/// fixed weights ([`Tenants::micro_per_gradient`], `docs/measured/casscf.md`,
/// "Measured").
const MICRO_TAIL: f64 = 1e-3;

/// With dynamic weights, the largest change of a weight over the last
/// accepted iteration at convergence: the held weights against the
/// function of the roots' energies.
const WEIGHTS_TOL: f64 = 1e-8;

/// What a solve stops at (`docs/casscf.md`, "Config"): the C++ tree's
/// defaults.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// |ΔE| of the weighted energy over the last accepted iteration at
    /// convergence, hartree.
    pub conv_tol: f64,
    /// ‖g‖ at convergence.
    pub conv_tol_grad: f64,
    /// Macro iterations, rejected ones included, before
    /// `MaxIterationsExceeded`.
    pub max_cycle: usize,
    /// The weights set from the roots' energies at β, in place of fixed
    /// ones; `None`, the default, fixed weights.
    pub dynamic_weights: Option<DynamicWeights>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            conv_tol: 1e-10,
            conv_tol_grad: 1e-6,
            max_cycle: 50,
            dynamic_weights: None,
        }
    }
}

/// What one macro iteration did.
#[derive(Clone, Copy, Debug)]
pub struct Iteration {
    /// The weighted energy at this iteration's orbitals, hartree.
    pub energy: f64,
    /// `energy` less the last accepted iteration's; 0 for the first.
    pub energy_change: f64,
    /// ‖g‖ at this iteration's orbitals.
    pub gradient_norm: f64,
    /// With dynamic weights, the largest change of a weight the roots'
    /// energies give over the held ones `energy` is at; 0 with fixed ones.
    pub weights_change: f64,
    /// The trust radius the step from here was taken in, or, rejected,
    /// the one it was searched again in.
    pub trust_radius: f64,
    /// The CI's Davidson iterations, the final CI's added when it took
    /// one.
    pub ci_iterations: usize,
    /// TRAH's micro-iterations of the step taken from here: 0 when
    /// converged or rejected.
    pub micro_iterations: usize,
    /// The columns of H̃ applied for that step, each one J/K pass when
    /// there is a core.
    pub hessian_products: usize,
    /// The manager's J/K passes in this iteration: the integrals', the
    /// Fock's, H's diagonal's and the products'.
    pub jk_passes: usize,
    /// Of those, the step's: H's diagonal's and the products'.
    pub step_jk_passes: usize,
    /// What the step's products cost the CI response (#3751): its block
    /// solves, their sweeps and the sigmas they and H′ took. Zero when
    /// converged or rejected.
    pub response: ResponseCounts,
    /// The CI response's relative stop in that step
    /// ([`response_tolerance_for`]); 0 when converged or rejected.
    pub response_tolerance: f64,
    /// The iteration's wall seconds on the host, the step's among them.
    pub seconds: f64,
    /// The step's wall seconds: H̃'s setup and TRAH's solve.
    pub step_seconds: f64,
    /// False when the energy rose past 1e-11 hartree over the last
    /// accepted iteration and these orbitals were dropped.
    pub accepted: bool,
}

/// A converged solve, on the host; C and the CI vectors are in the
/// caller's buffers ([`Tenants::solve`]).
#[derive(Clone, Debug)]
pub struct Solution {
    /// The roots at C: each energy, ⟨S²⟩, and the last solve's Davidson
    /// iterations.
    pub roots: Roots,
    /// `Σ_r w_r E_r`, hartree.
    pub energy: f64,
    /// ‖g‖ at C, over the final CI.
    pub gradient_norm: f64,
    /// The weighted γ, `n_act × n_act`, `γ_tu` at `t + n_act u`.
    pub gamma: Vec<f64>,
    /// The weighted Γ, `n_act⁴`, `Γ_tuvw` at `t + n_act (u + n_act (v +
    /// n_act w))`.
    pub gamma2: Vec<f64>,
    /// Each root's γ, root r at `[r n_act², (r + 1) n_act²)`.
    pub root_gammas: Vec<f64>,
    /// The weights the average was solved at, equal ones `1 / nroots`
    /// exactly; with dynamic weights the held ones of the last iteration,
    /// within 1e-8 of the function of `roots`' energies.
    pub weights: Vec<f64>,
    /// One record per macro iteration run.
    pub iterations: Vec<Iteration>,
}

/// The floor of the CI's relative residual tolerance near convergence
/// (`docs/casscf.md`, "The loop"): `tolerance`, the CI's
/// own floor, tightened until the absolute residual it allows, about
/// that times `max(1, |energy|)`, is 1e-2 of `conv_tol_grad`, and never
/// below 1e-14 relative.
///
/// ```
/// use fb_mcscf::solve::ci_tolerance_for;
/// // The default conv_tol_grad leaves the CI's own floor.
/// assert_eq!(ci_tolerance_for(1e-6, -76.0, 1e-12), 1e-12);
/// // A tight one tightens it, to 1e-2 conv_tol_grad / |E|.
/// let floor = ci_tolerance_for(1e-9, -100.0, 1e-12);
/// assert!((floor - 1e-13).abs() < 1e-25);
/// // And never below the roundoff floor.
/// assert_eq!(ci_tolerance_for(1e-14, -100.0, 1e-12), 1e-14);
/// ```
#[must_use]
pub fn ci_tolerance_for(conv_tol_grad: f64, energy: f64, tolerance: f64) -> f64 {
    let scale = energy.abs().max(1.0);
    tolerance.min(CI_ROUNDOFF.max(CI_PER_GRADIENT_BAR * conv_tol_grad / scale))
}

/// The trust radius after an accepted trial `step` from `radius` whose
/// weighted energy changed by `change` (`docs/casscf.md`, "The step"):
/// [`updated`] by the ratio to the model's `q`, unless |q| is within
/// [`ENERGY_RISE`], where the radius stays. There the actual change is the
/// energy's noise and the ratio says nothing of the model (#3744).
fn radius_after(radius: f64, step: &Scaled, change: f64) -> f64 {
    if step.predicted.abs() > ENERGY_RISE {
        updated(radius, step, change / step.predicted)
    } else {
        radius
    }
}

/// The CI's relative tolerance at a macro iteration (`docs/casscf.md`,
/// "The loop"): `min(1e-8, 1e-4 ‖g‖²)`, ‖g‖ the larger of the last
/// iteration's `last` and the last step's model gradient at its trial,
/// `trial` (`|μ| ‖x‖`), held at or above `floor`.
fn scheduled(floor: f64, last: f64, trial: f64) -> f64 {
    let expected = last.max(trial);
    floor.max(CI_LOOSEST.min(CI_PER_GRADIENT * expected * expected))
}

/// The CI response's relative stop in the step at a point of gradient
/// norm `norm` (`docs/casscf.md`, "The response's stop"): `share ‖g‖`,
/// held between 1e-8, the C++ tree's fixed stop, and 1e-4. A `share` of 0
/// is that fixed stop at every step.
///
/// ```
/// use fb_mcscf::solve::response_tolerance_for;
/// assert_eq!(response_tolerance_for(0.0, 1e-2), 1e-8);
/// assert_eq!(response_tolerance_for(1e-2, 1e-1), 1e-4);
/// assert!((response_tolerance_for(1e-2, 3e-3) - 3e-5).abs() < 1e-20);
/// assert_eq!(response_tolerance_for(1e-2, 1e-7), 1e-8);
/// ```
#[must_use]
pub fn response_tolerance_for(share: f64, norm: f64) -> f64 {
    RESPONSE_TIGHTEST.max((share * norm).min(RESPONSE_LOOSEST))
}

/// The norm TRAH's micro-iterations stop at a tenth of
/// ([`Tenants::micro_per_gradient`]): ‖g‖ `norm` at or above `tail`, and
/// under it `‖g‖² / tail`, so the step's residual falls as ‖g‖² and the
/// tail converges quadratically, held at or above `conv_tol_grad` (or
/// ‖g‖, where it is under that and no step is taken); `norm` itself with
/// `tail` 0.
fn micro_norm(tail: f64, norm: f64, conv_tol_grad: f64) -> f64 {
    if norm < tail {
        (norm * norm / tail).max(conv_tol_grad).min(norm)
    } else {
        norm
    }
}

/// The weights of `n_roots` roots: `weights` when they are `n_roots`
/// non-negative numbers summing to 1 within 1e-12, equal ones `1 /
/// n_roots` when it is empty; what [`Tenants::solve`] starts at, and what
/// a step's setup refuses by before anything is allocated. With `dynamic`
/// weights `weights` must be empty, and the equal ones stand until the
/// first CI's energies set them.
///
/// ```
/// use fb_mcscf::dynamic_weights::DynamicWeights;
/// use fb_mcscf::solve::resolved;
/// assert_eq!(resolved(&[], 2, None).unwrap(), [0.5, 0.5]);
/// assert!(resolved(&[0.7, 0.2], 2, None).is_err());
/// let dynamic = DynamicWeights::new(3.0).ok();
/// assert!(resolved(&[0.7, 0.3], 2, dynamic).is_err());
/// ```
///
/// # Errors
/// `InvalidConfig` for any other `weights`, naming them, and for any
/// `weights` beside `dynamic` ones, naming both keys.
pub fn resolved(
    weights: &[f64],
    n_roots: usize,
    dynamic: Option<DynamicWeights>,
) -> Result<Vec<f64>> {
    if let (false, Some(d)) = (weights.is_empty(), dynamic) {
        return Err(Error::config(format!(
            "mcscf: the weights {weights:?} beside dynamic_weights_beta = {}: the dynamic \
             weights are set from the roots' energies; give one of weights and \
             dynamic_weights_beta",
            d.beta()
        )));
    }
    if weights.is_empty() {
        #[allow(clippy::cast_precision_loss, reason = "a root count")]
        let equal = 1.0 / n_roots as f64;
        return Ok(std::iter::repeat_n(equal, n_roots).collect());
    }
    let sum: f64 = weights.iter().sum();
    if weights.len() != n_roots
        || weights.iter().any(|w| w.is_nan() || *w < 0.0)
        || sum.is_nan()
        || (sum - 1.0).abs() > 1e-12
    {
        return Err(Error::config(format!(
            "mcscf: the weights {weights:?} are not {n_roots} non-negative numbers summing to 1 \
             within 1e-12 (their sum is {sum})"
        )));
    }
    Ok(weights.to_vec())
}

/// The step's cost at macro iteration `cycle` (#3751): TRAH's micro
/// iterations and H̃'s columns, the CI response's stop and block solves, their
/// sweeps (in all, a solve on average, and the most), the sigma vectors
/// they and H′ took, the step's J/K passes, and the seconds.
fn log_step(cycle: usize, record: &Iteration) {
    let r = record.response;
    #[allow(clippy::cast_precision_loss, reason = "counts")]
    let mean = r.sweeps as f64 / r.solves.max(1) as f64;
    log::info!(
        "mcscf: macro {cycle:3}  step: micro {}  Hx {}  response to {:.1e}: solves {}  sweeps {} \
         (mean {mean:.1}, most {})  sigmas {} in the solves + {} for H'c  J/K {} of {}  step {:.3} \
         s of {:.3} s",
        record.micro_iterations,
        record.hessian_products,
        record.response_tolerance,
        r.solves,
        r.sweeps,
        r.most_sweeps,
        r.solve_sigmas,
        r.derivative_sigmas,
        record.step_jk_passes,
        record.jk_passes,
        record.step_seconds,
        record.seconds
    );
}

/// What a solve is over.
#[derive(Clone, Copy)]
struct Shape {
    n_ao: usize,
    n_mo: usize,
    n_core: usize,
    n_act: usize,
    /// The active subspaces' sizes in order, as [`Pairs::with_subspaces`]
    /// takes them: `[n_act, 0, 0]` for a CAS.
    active: [usize; 3],
    roots: usize,
    /// A CI vector's length in the full layout.
    dim: usize,
    /// The packed pairs.
    count: usize,
}

/// The loop's tenants of the caller's scratch, for `n_roots` roots over
/// one sector: the one layout `mem_budget` declares and the body carves.
pub struct Spans {
    shape: Shape,
    solver: Solver,
    response: Response,
    trah: TrahSpans,
    c_accepted: Span<f64>,
    start: Span<f64>,
    integrals: Span<f64>,
    ppaa: Span<f64>,
    papa: Span<f64>,
    gammas: Span<f64>,
    fock_matrices: [Span<f64>; 4],
    fock: Span<f64>,
    store: Span<f64>,
    kappa: Span<f64>,
    exp: Span<f64>,
    rotation: Span<f64>,
    info: Span<i32>,
    rdm: Span<f64>,
    rdm1: Span<f64>,
    root_gammas: Span<f64>,
    active_space: ActiveSpaceScratch<Span<f64>>,
    h_slab: Span<f64>,
    h_integrals: Span<f64>,
    h_staging: Span<f64>,
    h_hessian: Span<f64>,
    h_fock: Span<f64>,
    h_gradient: Span<f64>,
    h_rotation: Span<f64>,
    h_info: Span<i32>,
    h_out: Span<f64>,
    h_roots: Span<f64>,
    canonical: Canonical<Span<f64>, Span<i32>, Span<f64>, Span<i32>>,
}

/// [`Tenants::canonicalize`]'s tenants: [`canonical::canonicalize`]'s
/// scratch and its two flags, and on the host the energies (`n_mo`) and
/// the flags.
struct Canonical<D, I, H, J> {
    scratch: D,
    info: I,
    h_w: H,
    h_info: J,
}

impl Spans {
    /// The loop's tenants after what `device` and `pinned` already hold,
    /// for the `n_roots` lowest roots over `alpha` and `beta` through
    /// `sigma`, at `n_mo` orbitals of which `n_core` core and `n_act`
    /// active, over the manager of `dims`; `lwork` is `syevd`'s work at an
    /// order. On gpu0, with L the full layout's length and P the pairs:
    /// the accepted C (`n_ao n_mo`), the CI's start (`L n_roots`), the
    /// active-space integrals (`n_act² + n_act⁴ + 2 n_mo² n_act²`), γ and
    /// Γ, the Fock matrices and g (`3 n_mo² + P`) and [`fock::build`]'s
    /// scratch, H's store ([`hessian::store_len`]), the preconditioner
    /// (P), κ, exp(κ) and [`rotation::exp`]'s scratch and flag,
    /// `rdm12`'s and the sigma's 1-RDM's scratch, each root's γ and the
    /// manager call's scratch ([`EriManager::active_space_scratch`]), then
    /// [`Solver::new`]'s, [`Response::new`]'s for one column, deflating
    /// ([`Response::deflating`]), and
    /// [`TrahSpans::new`]'s over P, and [`Tenants::canonicalize`]'s:
    /// [`canonical::scratch_len`]'s and two flags. Pinned: the manager call's slab
    /// (`n_aux n_act n_mo`), the integrals' host end, the sigma's staging,
    /// H's host ([`hessian::host_len`]), the energy's two sums, g, the
    /// rotation's diagonals and flag, the solution's read, and the
    /// energies and the flags of the canonicalization.
    ///
    /// # Errors
    /// `InvalidConfig` for no orbital pair to rotate, and
    /// [`Pairs::new`]'s, [`Solver::new`]'s, [`TrahSpans::new`]'s and
    /// `lwork`'s.
    #[debug_requires(
        le!(1, n_act) && eq!(alpha.n_orbitals(), n_act) && eq!(beta.n_orbitals(), n_act),
        "an active orbital, which the strings span"
    )]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        dims: &EriDims,
        (sigma, alpha, beta): (&SigmaSpans, &StringSet, &StringSet),
        (n_mo, n_core, n_act): (usize, usize, usize),
        n_roots: usize,
        lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Spans> {
        Spans::over(
            (device, pinned),
            dims,
            (sigma, alpha, beta),
            (n_mo, n_core, [n_act, 0, 0]),
            None,
            n_roots,
            lwork,
        )
    }

    /// [`Spans::new`]'s tenants over the restricted space of `spec`
    /// (`docs/rasscf.md`, "The loop"): `alpha` and `beta` its sets, at one
    /// more hole and one more electron than its limits
    /// ([`casci::determinants`](crate::casci::determinants)'), and `sigma`
    /// a [`SigmaSpans::restricted`] over them, the `n_act` active orbitals
    /// split in order into the spec's RAS1, RAS2 and RAS3. The pairs are
    /// [`Pairs::with_subspaces`]' over those subspaces, the active–active
    /// ones across two of them among them: g, H's host end
    /// ([`hessian::host_len_with_subspaces`]), the preconditioner and TRAH
    /// are over their count. The CI solver and the response are over the
    /// space in the full layout ([`Response::restricted`]), and `rdm12`'s
    /// scratch takes D over the extended space's rows. Everything else is
    /// as for [`Spans::new`].
    ///
    /// # Errors
    /// [`Spans::new`]'s, and [`Space::new`]'s refusal of the spec's
    /// limits over `alpha` and `beta`.
    #[debug_requires(
        eq!(alpha.n_orbitals(), spec.ras().iter().sum::<usize>())
            && eq!(beta.n_orbitals(), spec.ras().iter().sum::<usize>())
            && spec.nelec() == (alpha.n_electrons(), beta.n_electrons()),
        "the strings span the spec's active orbitals and hold its electrons"
    )]
    pub fn restricted(
        device: &mut Layout,
        pinned: &mut Layout,
        dims: &EriDims,
        (sigma, alpha, beta): (&SigmaSpans, &StringSet, &StringSet),
        (n_mo, n_core, spec): (usize, usize, &ras::Spec),
        n_roots: usize,
        lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Spans> {
        let (holes, electrons) = (spec.max_holes(), spec.max_electrons());
        let space = Space::new(alpha, beta, holes, electrons)?;
        let extended = Space::new(alpha, beta, holes + 1, electrons + 1)?;
        Spans::over(
            (device, pinned),
            dims,
            (sigma, alpha, beta),
            (n_mo, n_core, spec.ras()),
            Some((&space, &extended)),
            n_roots,
            lwork,
        )
    }

    /// The tenants of [`Spans::new`] and [`Spans::restricted`]: `spaces`,
    /// the space and its extended space, `None` for a CAS.
    fn over(
        (device, pinned): (&mut Layout, &mut Layout),
        dims: &EriDims,
        (sigma, alpha, beta): (&SigmaSpans, &StringSet, &StringSet),
        (n_mo, n_core, active): (usize, usize, [usize; 3]),
        spaces: Option<(&Space, &Space)>,
        n_roots: usize,
        mut lwork: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Spans> {
        let n_act: usize = active.iter().sum();
        let count = Pairs::with_subspaces(n_mo, n_core, &active)?.count();
        if count == 0 {
            return Err(Error::config(format!(
                "mcscf: {n_core} core and {n_act} active orbitals of {n_mo} leave no orbital \
                 pair to rotate"
            )));
        }
        let (n, m, a, r) = (dims.n_ao, n_mo, n_act, n_roots);
        let dim = sigma.dim(CiLayout::Full);
        let (a2, a4) = (a * a, a.pow(4));
        let shape = Shape {
            n_ao: n,
            n_mo: m,
            n_core,
            n_act: a,
            active,
            roots: r,
            dim,
            count,
        };
        let solver = Solver::new(device, pinned, sigma, (alpha, beta), r, &mut lwork)?;
        let response = match spaces {
            None => Response::new(device, pinned, sigma, (alpha, beta), (m, n_core, a), (r, 1)),
            Some(spaces) => Response::restricted(
                device,
                pinned,
                sigma,
                (alpha, beta),
                spaces,
                (m, n_core, &active),
                (r, 1),
            ),
        }
        .deflating(device, pinned);
        // D's rows: a vector's, or over a space its extended space's.
        let rows = spaces.map_or(dim, |(_, extended)| extended.dimension());
        let rotation = rotation::scratch_len(m, &mut lwork)?;
        let trah = TrahSpans::new(device, pinned, count, &mut lwork)?.shifted(device, pinned);
        let canonical = canonical::scratch_len(n, (m, n_core, a), &mut lwork)?;
        Ok(Spans {
            shape,
            solver,
            response,
            trah,
            c_accepted: device.span(n * m),
            start: device.span(dim * r),
            integrals: device.span(a2 + a4),
            ppaa: device.span(m * m * a2),
            papa: device.span(m * m * a2),
            gammas: device.span(a2 + a4),
            fock_matrices: [m * m, m * m, m * m, count].map(|len| device.span(len)),
            fock: device.span(fock::scratch_len(n, m, a)),
            store: device.span(hessian::store_len(n, m, n_core, a)),
            kappa: device.span(m * m),
            exp: device.span(m * m),
            rotation: device.span(rotation),
            info: device.span(1),
            rdm: device.span(rdm::scratch_len(a, rows)),
            rdm1: device.span(sigma.scratch_len(CiLayout::Full)),
            root_gammas: device.span(r * a2),
            active_space: EriManager::active_space_scratch(device, dims, (m, a)),
            h_slab: pinned.span(dims.n_aux * a * m),
            h_integrals: pinned.span(a2 + a4),
            h_staging: pinned.span(sigma.staging_len()),
            h_hessian: pinned.span(hessian::host_len_with_subspaces(m, n_core, &active)),
            h_fock: pinned.span(2),
            h_gradient: pinned.span(count),
            h_rotation: pinned.span(2 * m),
            h_info: pinned.span(1),
            h_out: pinned.span(a2 + a4),
            h_roots: pinned.span(r * a2),
            canonical: Canonical {
                scratch: device.span(canonical),
                info: device.span(2),
                h_w: pinned.span(m),
                h_info: pinned.span(2),
            },
        })
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        let pin = |span| Some(scratch.pinned(GPU0, span));
        Tenants {
            shape: self.shape,
            response_share: 0.0,
            curvature_cut: false,
            micro_tail: MICRO_TAIL,
            solving: self.solver.carve(scratch),
            responding: self.response.carve(scratch),
            trah: self.trah.carve(scratch),
            c_accepted: dev(self.c_accepted),
            start: dev(self.start),
            integrals: dev(self.integrals),
            ppaa: dev(self.ppaa),
            papa: dev(self.papa),
            gammas: dev(self.gammas),
            fock_matrices: self.fock_matrices.map(dev),
            fock: dev(self.fock),
            store: dev(self.store),
            kappa: dev(self.kappa),
            exp: dev(self.exp),
            rotation: dev(self.rotation),
            info: scratch.device(GPU0, self.info),
            rdm: dev(self.rdm),
            rdm1: dev(self.rdm1),
            root_gammas: dev(self.root_gammas),
            active_space: self.active_space.carve(scratch),
            h_slab: scratch.pinned(GPU0, self.h_slab),
            h_integrals: pin(self.h_integrals),
            h_staging: pin(self.h_staging),
            h_hessian: pin(self.h_hessian),
            h_fock: pin(self.h_fock),
            h_gradient: pin(self.h_gradient),
            h_rotation: pin(self.h_rotation),
            h_info: Some(scratch.pinned(GPU0, self.h_info)),
            h_out: pin(self.h_out),
            h_roots: pin(self.h_roots),
            canonical: Canonical {
                scratch: dev(self.canonical.scratch),
                info: scratch.device(GPU0, self.canonical.info),
                h_w: pin(self.canonical.h_w),
                h_info: Some(scratch.pinned(GPU0, self.canonical.h_info)),
            },
        }
    }
}

/// The loop's tenants for one body ([`Spans::carve`]): it solves as often
/// as asked in them.
pub struct Tenants<'a> {
    shape: Shape,
    /// The CI response's share of ‖g‖ ([`Tenants::response_per_gradient`]).
    response_share: f64,
    /// The negative-curvature cut ([`Tenants::negative_curvature_cut`]).
    curvature_cut: bool,
    /// ‖g‖ under which the micro-iterations tighten with fixed weights
    /// ([`Tenants::micro_per_gradient`]); 0, off.
    micro_tail: f64,
    solving: Solving<'a>,
    responding: Responding<'a>,
    trah: Trah<'a>,
    c_accepted: DeviceScratch<'a, f64>,
    start: DeviceScratch<'a, f64>,
    integrals: DeviceScratch<'a, f64>,
    ppaa: DeviceScratch<'a, f64>,
    papa: DeviceScratch<'a, f64>,
    /// γ, then Γ.
    gammas: DeviceScratch<'a, f64>,
    /// F^I, F^A, F and g.
    fock_matrices: [DeviceScratch<'a, f64>; 4],
    fock: DeviceScratch<'a, f64>,
    store: DeviceScratch<'a, f64>,
    kappa: DeviceScratch<'a, f64>,
    exp: DeviceScratch<'a, f64>,
    rotation: DeviceScratch<'a, f64>,
    info: DeviceScratch<'a, i32>,
    rdm: DeviceScratch<'a, f64>,
    rdm1: DeviceScratch<'a, f64>,
    root_gammas: DeviceScratch<'a, f64>,
    active_space: ActiveSpaceScratch<DeviceScratch<'a, f64>>,
    h_slab: PinnedScratch<'a, f64>,
    /// The host ends, home between reads; `None` once a read has failed,
    /// which ends the tenants.
    h_integrals: Option<PinnedScratch<'a, f64>>,
    h_staging: Option<PinnedScratch<'a, f64>>,
    h_hessian: Option<PinnedScratch<'a, f64>>,
    h_fock: Option<PinnedScratch<'a, f64>>,
    h_gradient: Option<PinnedScratch<'a, f64>>,
    h_rotation: Option<PinnedScratch<'a, f64>>,
    h_info: Option<PinnedScratch<'a, i32>>,
    h_out: Option<PinnedScratch<'a, f64>>,
    h_roots: Option<PinnedScratch<'a, f64>>,
    canonical: CanonicalTenants<'a>,
}

/// [`Canonical`] carved: the host ends home between reads.
type CanonicalTenants<'a> = Canonical<
    DeviceScratch<'a, f64>,
    DeviceScratch<'a, i32>,
    Option<PinnedScratch<'a, f64>>,
    Option<PinnedScratch<'a, i32>>,
>;

/// What the manager and the CI a solve runs over are: the caller's, for
/// the whole solve.
struct Over<'o> {
    manager: &'o EriManager,
    dims: &'o EriDims,
    basis: &'o BasisSet,
    h: Part<'o, f64>,
    e_nuc: f64,
    sets: (&'o DeviceStringSet<'o>, &'o DeviceStringSet<'o>),
    /// The held weights, which dynamic ones reset.
    weights: Vec<f64>,
    dynamic: Option<DynamicWeights>,
}

impl Over<'_> {
    /// The largest change of a weight `energies` give over the held ones:
    /// 0 with fixed weights.
    fn weights_change(&self, energies: &[f64]) -> f64 {
        self.dynamic.map_or(0.0, |d| {
            (d.weights(energies).iter().zip(&self.weights))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max)
        })
    }
}

/// A point's evaluation: the weighted energy, ‖g‖, the roots and the
/// CI's iterations.
struct Point {
    energy: f64,
    norm: f64,
    roots: Roots,
}

/// Where a point's CI starts.
enum Start<'g> {
    /// The caller's guess, or the solver's own: the first point, whose
    /// CI's energies set dynamic weights.
    Guess(Option<Part<'g, f64>>),
    /// The last roots.
    Last,
}

impl<'t> Tenants<'t> {
    /// The CI response's stop in each step from here on: `share` of the
    /// point's ‖g‖ ([`response_tolerance_for`]) in place of the C++ tree's
    /// fixed 1e-8, which a share of 0, the default, is (`docs/casscf.md`,
    /// "The response's stop", has 1e-2 measured).
    #[debug_requires(le!(0.0, share) && share.is_finite(), "a finite share of ‖g‖, 0 or more")]
    pub fn response_per_gradient(&mut self, share: f64) {
        self.response_share = share;
    }

    /// The C++ loop's negative-curvature cut in each step from here on, off
    /// by default (`docs/measured/casscf.md`, "Measured", has it measured): a step
    /// along negative curvature, `xᵀH̃x < 0`, is searched again in its
    /// subspace at a quarter of the trust radius unless the last accepted
    /// step's change was within a quarter of its model's and `|gᵀx|` is at
    /// least a tenth of `|xᵀH̃x| / 2`. `gᵀx` is read from the step's Ritz
    /// vector against g, and `xᵀH̃x` is twice the model's change less it,
    /// so the cut takes no product.
    pub fn negative_curvature_cut(&mut self, on: bool) {
        self.curvature_cut = on;
    }

    /// The micro-iterations' stop in each step from here on with fixed
    /// weights: under ‖g‖ `tail`, a tenth of `‖g‖² / tail` in place of
    /// TRAH's tenth of ‖g‖, held at or above `conv_tol_grad`, so the loop's
    /// tail converges quadratically; 1e-3 by default, and 0 is TRAH's own
    /// stop at every step. With dynamic weights the stop is TRAH's own
    /// whatever `tail` is: their tail is the weights' fixed point
    /// (`docs/measured/casscf.md`, "Measured", has both measured).
    #[debug_requires(le!(0.0, tail) && tail.is_finite(), "a finite ‖g‖, 0 or more")]
    pub fn micro_per_gradient(&mut self, tail: f64) {
        self.micro_tail = tail;
    }

    /// The state-averaged CASSCF of the roots the tenants were laid out
    /// for, over the manager `manager` of `dims` and `basis` (the SCF's,
    /// its J/K passes over every GPU, with the GPU guards and the
    /// manager's in `held`, as for [`EriManager::build_jk`], made at a
    /// least holding [`EriManager::active_space_least`]'s and
    /// `EriManager::jk_least(dims, (Some(n_core + n_act), 1), (2, ring))`),
    /// from the orbitals in `c` (`n_ao × n_mo`, the core, the active space
    /// and the virtuals), by the module's loop. `h` is the core
    /// Hamiltonian on gpu0, `e_nuc` the nuclear repulsion; `sigma` holds each iteration's H₀ and `response` each product's H′,
    /// both over `alpha` and `beta`, the device copies of the sets the
    /// tenants were laid out for. `weights` are the roots' (empty for
    /// equal ones); `ci_guess`, the roots' block in the full layout,
    /// starts the first CI in place of the solver's own guesses.
    ///
    /// On return `c` holds the solution's orbitals and `vectors` its CI
    /// vectors, root r at `[r L, (r + 1) L)` in the full layout.
    ///
    /// # Errors
    /// `InvalidConfig` for weights that are not `n_roots` non-negative
    /// numbers summing to 1 within 1e-12, or any beside
    /// `options.dynamic_weights` ([`resolved`]); `MaxIterationsExceeded` once
    /// `options.max_cycle` macro iterations have run; and the first error
    /// of the integrals, the CI, the Fock, the Hessians, TRAH or the
    /// rotation, or of an enqueue or a read.
    ///
    /// # Panics
    /// If an earlier solve's read failed, which took a host end with it;
    /// and as [`EriManager::build_jk`], if the manager's state is held
    /// elsewhere.
    #[debug_requires(
        eq!(h.len(), dims.n_ao * dims.n_ao) && eq!(dims.n_ao, self.shape.n_ao),
        "h is n_ao × n_ao over the AOs the tenants were laid out for"
    )]
    #[debug_requires(
        eq!(c.len(), self.shape.n_ao * self.shape.n_mo)
            && eq!(vectors.len(), self.shape.dim * self.shape.roots)
            && ci_guess.as_ref().is_none_or(|g| g.len() == vectors.len()),
        "C is n_ao × n_mo, and the vectors and a guess the roots' block"
    )]
    #[debug_requires(
        fits_i32!(self.shape.n_ao.checked_mul(self.shape.n_mo)),
        "C is a 32-bit extent"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the manager, the orbitals, the CI's sigmas and sets, the weights and the outputs"
    )]
    #[allow(clippy::too_many_lines, reason = "the loop, step by step")]
    pub fn solve(
        &mut self,
        manager: &EriManager,
        (dims, basis): (&EriDims, &BasisSet),
        held: &mut Held<'_>,
        (h, e_nuc): (Part<'_, f64>, f64),
        (sigma, response): (&mut Sigma, &mut Sigma<'t>),
        (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
        (weights, options): (&[f64], &Options),
        ci_guess: Option<Part<'_, f64>>,
        (c, vectors): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    ) -> Result<Solution> {
        let s = self.shape;
        let dynamic = options.dynamic_weights;
        let mut over = Over {
            manager,
            dims,
            basis,
            h,
            e_nuc,
            sets: (alpha, beta),
            weights: resolved(weights, s.roots, dynamic)?,
            dynamic,
        };
        let pairs = Pairs::with_subspaces(s.n_mo, s.n_core, &s.active)?;
        let (n, m) = (s.n_ao, s.n_mo);

        #[allow(clippy::disallowed_macros, reason = "one record a macro iteration")]
        let mut iterations: Vec<Iteration> = vec![];
        // The last accepted iteration's energy, and the step from it with
        // the Davidson's eigenpair, which a rejection searches again.
        let mut accepted: Option<f64> = None;
        let mut step: Option<(Scaled, Newton)> = None;
        let mut radius = INITIAL_RADIUS;
        // The schedule's inputs: the last iteration's ‖g‖ and energy (0
        // before the first, whose schedule is CI_LOOSEST anyway).
        let (mut last_norm, mut last_energy) = (f64::INFINITY, 0.0);
        // The last step's model gradient at its trial, |μ| ‖x‖: a step
        // along negative curvature lands where ‖g‖ is far above the last
        // (`docs/casscf.md`, "The loop").
        let mut trial_norm = 0.0_f64;
        // Whether the last accepted step's change agreed with its model,
        // the negative-curvature cut's ([`Tenants::negative_curvature_cut`]):
        // so before the first, and not after a rejection.
        let mut agreed = true;
        let mut guess = ci_guess;
        for cycle in 1..=options.max_cycle {
            let started = Instant::now();
            let passes = manager.passes();
            // 1. The integrals at C, H₀ into the sigma.
            let e_core = self.integrals(&over, held, &*c, sigma)?;

            // 2.–3. The CI from the last roots, or the guess, then the RDMs,
            // the energy and g.
            let floor = |energy: f64| ci_tolerance_for(options.conv_tol_grad, energy, CI_FLOOR);
            let tolerance = scheduled(floor(last_energy), last_norm, trial_norm);
            let start = match cycle {
                1 => Start::Guess(guess.take()),
                _ => Start::Last,
            };
            let mut point = self.point(
                &mut over,
                held,
                sigma,
                (&*c, e_core),
                tolerance,
                start,
                vectors,
            )?;
            let mut ci_iterations = point.roots.iterations;
            let ci_floor = floor(if cycle == 1 {
                point.energy
            } else {
                last_energy
            });
            let mut change = accepted.map_or(0.0, |e| point.energy - e);
            let converged = |p: &Point, change: f64, moved: f64| {
                accepted.is_some()
                    && change.abs() < options.conv_tol
                    && p.norm < options.conv_tol_grad
                    && moved < WEIGHTS_TOL
            };
            let mut moved = over.weights_change(&point.roots.energies);
            let mut done = converged(&point, change, moved);
            // The final CI: converged on a looser CI than the floor, the CI
            // again at these orbitals to the floor, warm from these roots.
            if done && tolerance > ci_floor {
                let start = Start::Last;
                point = self.point(
                    &mut over,
                    held,
                    sigma,
                    (&*c, e_core),
                    ci_floor,
                    start,
                    vectors,
                )?;
                ci_iterations += point.roots.iterations;
                change = accepted.map_or(0.0, |e| point.energy - e);
                moved = over.weights_change(&point.roots.energies);
                done = converged(&point, change, moved);
                log::debug!(
                    "mcscf: macro {cycle}: the final CI from {tolerance:.1e} to {ci_floor:.1e}: \
                     E {:.12} |g| {:.3e}",
                    point.energy,
                    point.norm
                );
            }
            (last_norm, last_energy) = (point.norm, point.energy);
            let mut record = Iteration {
                energy: point.energy,
                energy_change: change,
                gradient_norm: point.norm,
                weights_change: moved,
                trust_radius: radius,
                ci_iterations,
                micro_iterations: 0,
                hessian_products: 0,
                jk_passes: 0,
                step_jk_passes: 0,
                response: ResponseCounts::default(),
                response_tolerance: 0.0,
                seconds: 0.0,
                step_seconds: 0.0,
                accepted: true,
            };

            // 5. A rise rejects the trial: the same subspace, shorter.
            if let (false, Some(_), Some((s_last, newton))) = (done, accepted, step)
                && change > ENERGY_RISE
            {
                radius = SHRINK * s_last.length;
                let s_new = self.trah.within(held.gpu(GPU0), &newton, radius)?;
                step = Some((s_new, newton));
                trial_norm = newton.mu.abs() * s_new.length;
                record.accepted = false;
                agreed = false;
                record.trust_radius = radius;
                record.jk_passes = manager.passes() - passes;
                record.seconds = started.elapsed().as_secs_f64();
                iterations.push(record);
                log::info!(
                    "mcscf: macro {cycle:3}  E = {:.12}  dE = {change:+.3e}  |g| = {:.3e}  \
                     rejected; the step searched again in the trust radius {radius:.3e}",
                    point.energy,
                    point.norm
                );
                self.rotate(held, &pairs, (n, m), s_new.t, c)?;
                continue;
            }
            if let (Some(_), Some((s_last, _))) = (accepted, step) {
                radius = radius_after(radius, &s_last, change);
                record.trust_radius = radius;
                agreed = s_last.predicted < 0.0
                    && (change / s_last.predicted - 1.0).abs() < TRUST_AGREEMENT;
            }
            if done {
                record.jk_passes = manager.passes() - passes;
                record.seconds = started.elapsed().as_secs_f64();
                iterations.push(record);
                log::info!(
                    "mcscf: converged in {cycle} macro iterations: E = {:.12}  |g| = {:.3e}",
                    point.energy,
                    point.norm
                );
                return self.solution(
                    held,
                    sigma,
                    (alpha, beta),
                    point,
                    over.weights,
                    iterations,
                    vectors,
                );
            }
            // Dynamic weights set from the accepted roots, and the point
            // at them: the step from here, and the next trial, are at them.
            if let Some(d) = over.dynamic {
                over.weights = d.weights(&point.roots.energies);
                point = self.evaluate(&over, held, (&*c, e_core), point.roots, vectors)?;
                log::debug!(
                    "mcscf: macro {cycle}: the weights {:?}, moved {moved:.3e}: E {:.12} |g| {:.3e}",
                    over.weights,
                    point.energy,
                    point.norm
                );
            }
            accepted = Some(point.energy);
            held.gpu(GPU0)
                .stream()
                .copy_device(&mut self.c_accepted, &part(&*c, 0, n * m))?;

            // 6. The step over H̃ at C, and the trial C exp(κ(x)).
            let (stepping, step_passes) = (Instant::now(), manager.passes());
            let (newton, products, response_counts, response_tolerance) = self.newton(
                &over,
                held,
                (&*sigma, response),
                (&*c, &point),
                &*vectors,
                options.conv_tol_grad,
            )?;
            record.step_seconds = stepping.elapsed().as_secs_f64();
            record.step_jk_passes = manager.passes() - step_passes;
            let mut s_new = self.trah.within(held.gpu(GPU0), &newton, radius)?;
            if self.curvature_cut {
                s_new = self.cut(held, cycle, &newton, s_new, radius, agreed)?;
            }
            step = Some((s_new, newton));
            trial_norm = newton.mu.abs() * s_new.length;
            record.micro_iterations = newton.micro;
            record.hessian_products = products;
            record.response = response_counts;
            record.response_tolerance = response_tolerance;
            record.jk_passes = manager.passes() - passes;
            record.seconds = started.elapsed().as_secs_f64();
            iterations.push(record);
            log_step(cycle, &record);
            log::info!(
                "mcscf: macro {cycle:3}  E = {:.12}  dE = {change:+.3e}  |g| = {:.3e}  dw = \
                 {moved:.1e}  ci {}  micro {}  Hx {products}  step {:.3e} in {radius:.3e}, \
                 predicting {:+.3e}",
                point.energy,
                point.norm,
                ci_iterations,
                newton.micro,
                s_new.length,
                s_new.predicted
            );
            self.rotate(held, &pairs, (n, m), s_new.t, c)?;
        }
        Err(Error::max_iterations_exceeded(format!(
            "mcscf: not converged in {} macro iterations (the last |g| {last_norm:.3e})",
            options.max_cycle
        )))
    }

    /// The active-space integrals at `c` into the tenants, and h_eff and
    /// (tu|vw) read once into `sigma`; E_core.
    fn integrals(
        &mut self,
        over: &Over<'_>,
        held: &mut Held<'_>,
        c: &impl DeviceSlice<f64>,
        sigma: &mut Sigma,
    ) -> Result<f64> {
        let _scope = scope!("integrals");
        let s = self.shape;
        let (n, m, a) = (s.n_ao, s.n_mo, s.n_act);
        let (a2, a4) = (a * a, a.pow(4));
        let e_core = {
            let (h_eff, eri) = split_at_mut(&mut self.integrals, a2);
            let mut into = ActiveSpaceInto {
                h_eff,
                eri,
                ppaa: part_mut(&mut self.ppaa, 0, m * m * a2),
                papa: part_mut(&mut self.papa, 0, m * m * a2),
            };
            over.manager.active_space(
                over.dims,
                over.basis,
                held,
                (over.h, part(c, 0, n * m), m),
                (s.n_core, a),
                over.e_nuc,
                (&mut self.active_space, &mut self.h_slab),
                &mut into,
            )?
        };
        // (tu|vw) column-major is its row-major (wv|ut), the same element
        // by the 8-fold symmetry, and h_eff is symmetric.
        let stream = held.gpu(GPU0).stream();
        let host = home(&mut self.h_integrals, "integrals");
        let host = turn_read!(stream.download(host, &part(&self.integrals, 0, a2 + a4))?)?;
        let (h_eff, eri) = host.split_at(a2);
        let staging = home(&mut self.h_staging, "staging");
        let staging = turn_read!(sigma.set_integrals(stream, e_core, h_eff, eri, staging)?)?;
        self.h_staging = Some(staging);
        self.h_integrals = Some(host);
        Ok(e_core)
    }

    /// The CI at `c` to `tolerance` from `start` into `vectors`, then
    /// [`Self::evaluate`]. [`Start::Last`] copies the roots in `vectors`
    /// into the start's tenant first; [`Start::Guess`] sets dynamic
    /// weights from the CI's energies.
    #[allow(clippy::too_many_arguments, reason = "the point and its CI")]
    fn point(
        &mut self,
        over: &mut Over<'_>,
        held: &mut Held<'_>,
        sigma: &Sigma,
        (c, e_core): (&impl DeviceSlice<f64>, f64),
        tolerance: f64,
        start: Start<'_>,
        vectors: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Point> {
        let block = self.shape.dim * self.shape.roots;
        let first = matches!(start, Start::Guess(_));
        let start = match start {
            Start::Guess(guess) => guess,
            Start::Last => {
                let last = &mut self.start;
                (held.gpu(GPU0).stream()).copy_device(last, &part(&*vectors, 0, block))?;
                Some(part(&*last, 0, block))
            }
        };
        let ci = scope!("ci");
        let roots = self.solving.solve(
            held,
            sigma,
            over.sets,
            (tolerance, CI_ITERATIONS),
            start,
            &mut part_mut(vectors, 0, block),
        )?;
        drop(ci);
        if let (true, Some(d)) = (first, over.dynamic) {
            over.weights = d.weights(&roots.energies);
        }
        self.evaluate(over, held, (c, e_core), roots, vectors)
    }

    /// The weighted RDMs of `roots`, in `vectors`, at the held weights,
    /// the Fock matrices, the energy and g at `c`, and ‖g‖ read.
    fn evaluate(
        &mut self,
        over: &Over<'_>,
        held: &mut Held<'_>,
        (c, e_core): (&impl DeviceSlice<f64>, f64),
        roots: Roots,
        vectors: &impl DeviceSlice<f64>,
    ) -> Result<Point> {
        let s = self.shape;
        let (n, m, a) = (s.n_ao, s.n_mo, s.n_act);
        let block = s.dim * s.roots;
        let Tenants {
            integrals,
            ppaa,
            papa,
            gammas,
            fock_matrices,
            fock,
            rdm,
            h_fock,
            h_gradient,
            ..
        } = self;
        let _scope = scope!("fock");
        let (mut gamma, mut gamma2) = split_at_mut(gammas, a * a);
        rdm::rdm12(
            held.gpu(GPU0),
            over.sets,
            CiLayout::Full,
            &over.weights,
            &part(vectors, 0, block),
            &mut gamma,
            &mut gamma2,
            rdm,
        )?;
        let into = active_space_into((integrals, ppaa, papa), m, a);
        let mut matrices = matrices(fock_matrices, m, s.count);
        let (energy, host) = fock::build_with_subspaces(
            over.manager,
            (over.dims, over.basis),
            held,
            (over.h, part(c, 0, n * m), m),
            (s.n_core, &s.active),
            (e_core, &into),
            (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
            (fock, home(h_fock, "energy")),
            &mut matrices,
        )?;
        *h_fock = Some(host);
        let g = home(h_gradient, "gradient");
        let g = turn_read!(held.gpu(GPU0).stream().download(g, &matrices.gradient)?)?;
        let norm = g.iter().map(|x| x * x).sum::<f64>().sqrt();
        *h_gradient = Some(g);
        Ok(Point {
            energy,
            norm,
            roots,
        })
    }

    /// TRAH's macro-iteration at `c`: H at the point and its diagonal, the
    /// preconditioner uploaded, H̃ over the roots in `vectors`, its
    /// response to [`response_tolerance_for`] of the point's ‖g‖, and the
    /// Davidson over its augmented Hessian; the eigenpair, the columns of
    /// H̃ applied, the response's counts and its stop.
    fn newton(
        &mut self,
        over: &Over<'_>,
        held: &mut Held<'_>,
        (sigma, response): (&Sigma, &mut Sigma<'t>),
        (c, point): (&impl DeviceSlice<f64>, &Point),
        vectors: &impl DeviceSlice<f64>,
        conv_tol_grad: f64,
    ) -> Result<(Newton, usize, ResponseCounts, f64)> {
        let _scope = scope!("step");
        let s = self.shape;
        let tolerance = response_tolerance_for(self.response_share, point.norm);
        // Dynamic weights' tail is their fixed point's, which a tighter step
        // does not speed up: TRAH's own stop there.
        let tail = match over.dynamic {
            Some(_) => 0.0,
            None => self.micro_tail,
        };
        let micro = micro_norm(tail, point.norm, conv_tol_grad);
        let (n, m, a) = (s.n_ao, s.n_mo, s.n_act);
        let (a2, a4) = (a * a, a.pow(4));
        let block = s.dim * s.roots;
        let Tenants {
            responding,
            trah,
            integrals,
            ppaa,
            papa,
            gammas,
            fock_matrices,
            store,
            h_hessian,
            ..
        } = self;
        let into = active_space_into((integrals, ppaa, papa), m, a);
        let fock = matrices(fock_matrices, m, s.count);
        let (hessian, host) = Hessian::with_subspaces(
            over.manager,
            (over.dims, over.basis),
            held,
            (over.h, part(c, 0, n * m), m),
            (s.n_core, &s.active),
            &into,
            (part(&*gammas, 0, a2), part(&*gammas, a2, a4)),
            &fock,
            (store, home(h_hessian, "Hessian")),
        )?;
        // H's diagonal on the host, the Davidson's shifted
        // preconditioner's: kept here until the solve, then home.
        let diagonal = host;
        let mut relaxed = RelaxedHessian::new(
            hessian,
            held,
            (sigma, response),
            over.sets,
            (
                &point.roots.energies,
                &over.weights,
                part(vectors, 0, block),
            ),
            (
                part(&fock.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a2),
                part(&into.papa, 0, m * m * a2),
            ),
            responding,
        )?
        .response_tolerance(tolerance);
        // The step's first product harvests its response's deflation, and
        // every later one is deflated (the module's 6.).
        relaxed.deflate();
        let mut products = 0;
        let mut counted = |held: &mut Held<'_>,
                           columns: &[usize],
                           input: &Part<'_, f64>,
                           output: &mut PartMut<'_, f64>,
                           fp32: bool| {
            products += columns.len();
            relaxed.apply(held, columns, input, output, fp32)
        };
        let gradient = part(&fock.gradient, 0, s.count);
        let newton = trah.solve(
            held,
            "mcscf: TRAH",
            &mut counted,
            (
                &gradient,
                Preconditioner::Shifted(&diagonal[..s.count], DIAGONAL_FLOOR),
            ),
            micro,
        );
        *h_hessian = Some(diagonal);
        let newton = newton?;
        Ok((newton, products, relaxed.counts(), tolerance))
    }

    /// The negative-curvature cut of `step`, TRAH's at `radius` from
    /// `newton`'s subspace ([`Tenants::negative_curvature_cut`]); `agreed`,
    /// whether the last accepted step's change was within
    /// `TRUST_AGREEMENT` of its model's.
    fn cut(
        &mut self,
        held: &mut Held<'_>,
        cycle: usize,
        newton: &Newton,
        step: Scaled,
        radius: f64,
        agreed: bool,
    ) -> Result<Scaled> {
        let short = CUT_FRACTION * radius;
        if step.length <= short {
            return Ok(step);
        }
        let count = self.shape.count;
        // u, the Ritz vector's tail, into H's diagonal's host end, free
        // until the next step's Hessian; gᵀx = t gᵀu against the point's g.
        let u = home(&mut self.h_hessian, "step");
        let u = turn_read!(
            held.gpu(GPU0)
                .stream()
                .download(u, &part(&self.trah.vectors, 1, count))?
        )?;
        let g = home(&mut self.h_gradient, "gradient");
        let slope = step.t
            * g[..count]
                .iter()
                .zip(&u[..count])
                .map(|(a, b)| a * b)
                .sum::<f64>();
        self.h_hessian = Some(u);
        self.h_gradient = Some(g);
        let curvature = 2.0 * (step.predicted - slope);
        if curvature < 0.0 && (!agreed || -0.5 * curvature > CURVATURE_DOMINANCE * slope.abs()) {
            let cut = self.trah.within(held.gpu(GPU0), newton, short)?;
            log::debug!(
                "mcscf: macro {cycle}: negative curvature {curvature:.3e} against g.x \
                 {slope:.3e}, the step {:.3e} cut to {:.3e}",
                step.length,
                cut.length
            );
            return Ok(cut);
        }
        Ok(step)
    }

    /// `c = C_accepted exp(κ(t u))`, u the tail of TRAH's Ritz vector.
    fn rotate(
        &mut self,
        held: &mut Held<'_>,
        pairs: &Pairs,
        (n, m): (usize, usize),
        t: f64,
        c: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let _scope = scope!("rotation");
        let gpu = held.gpu(GPU0);
        // In range: `Pairs::new`'s n_mo² and C's contract.
        let (ni, mi) = (n as i32, m as i32);
        let Tenants {
            trah,
            c_accepted,
            kappa,
            exp,
            rotation: scratch,
            info,
            h_rotation,
            h_info,
            ..
        } = self;
        // κ(u) into exp's tenant, then t κ(u) into κ's.
        pairs.unpack(gpu, &part(&trah.vectors, 1, pairs.count()), exp)?;
        gpu.geam(OP_N, OP_N, mi, mi, t, &*exp, mi, 0.0, &*exp, mi, kappa, mi)?;
        let (up, flag) = rotation::exp(
            gpu,
            m,
            &*kappa,
            scratch,
            info,
            home(h_rotation, "rotation"),
            home(h_info, "rotation flag"),
            exp,
        )?;
        *h_info = Some(flag);
        gpu.gemm(
            OP_N,
            OP_N,
            ni,
            mi,
            mi,
            1.0,
            &*c_accepted,
            ni,
            &*exp,
            mi,
            0.0,
            &mut part_mut(c, 0, n * m),
            ni,
        )?;
        *h_rotation = Some(turn_read!(up)?);
        Ok(())
    }

    /// The solution at a converged point: each root's γ, and the weighted
    /// γ and Γ, read in one wait.
    #[allow(clippy::too_many_arguments, reason = "the point and its record")]
    fn solution(
        &mut self,
        held: &mut Held<'_>,
        sigma: &Sigma,
        (alpha, beta): (&DeviceStringSet, &DeviceStringSet),
        point: Point,
        weights: Vec<f64>,
        iterations: Vec<Iteration>,
        vectors: &impl DeviceSlice<f64>,
    ) -> Result<Solution> {
        let s = self.shape;
        let (a, r, dim) = (s.n_act, s.roots, s.dim);
        let (a2, a4) = (a * a, a.pow(4));
        let gpu = held.gpu(GPU0);
        for root in 0..r {
            sigma.rdm1(
                gpu,
                alpha,
                beta,
                CiLayout::Full,
                &part(vectors, root * dim, dim),
                &mut part_mut(&mut self.root_gammas, root * a2, a2),
                &mut self.rdm1,
            )?;
        }
        let on = gpu.stream();
        let out = home(&mut self.h_out, "solution");
        let roots = home(&mut self.h_roots, "roots' γ");
        let read = on
            .download(out, &part(&self.gammas, 0, a2 + a4))?
            .join(on.download(roots, &part(&self.root_gammas, 0, r * a2))?)?;
        let (out, roots) = turn_read!(read)?;
        let solution = Solution {
            roots: point.roots,
            energy: point.energy,
            gradient_norm: point.norm,
            gamma: out[..a2].to_vec(),
            gamma2: out[a2..a2 + a4].to_vec(),
            root_gammas: roots[..r * a2].to_vec(),
            weights,
            iterations,
        };
        self.h_out = Some(out);
        self.h_roots = Some(roots);
        Ok(solution)
    }
}

impl Tenants<'_> {
    /// The core and the virtual orbitals of a converged solve's `c`
    /// canonicalized in the state-averaged Fock F = F^I + F^A at it,
    /// PySCF's default (`canonicalization = True`, `natorb = False`), by
    /// [`canonical::canonicalize`] on gpu0: each space's columns rotated
    /// to the eigenvectors of F's block over it, by ascending eigenvalue.
    /// The active orbitals are left as optimized, so the CI vectors and
    /// the RDMs stay over them, and the energy with them. `energies` takes
    /// the orbital energies: the eigenvalues for the core and the
    /// virtuals, F's diagonal for the active orbitals. F is the last
    /// point's, which after [`Self::solve`] returns its solution is the
    /// solution's.
    ///
    /// # Errors
    /// A launch's or a read's failure; `Numerical` for a `syevd` flag.
    ///
    /// # Panics
    /// If an earlier read failed, which took a host end with it.
    #[debug_requires(
        eq!(c.len(), self.shape.n_ao * self.shape.n_mo) && eq!(energies.len(), self.shape.n_mo),
        "C is n_ao × n_mo, and an energy an orbital"
    )]
    pub fn canonicalize(
        &mut self,
        held: &mut Held<'_>,
        c: &mut impl DeviceSliceMut<f64>,
        energies: &mut [f64],
    ) -> Status {
        let s = self.shape;
        let m = s.n_mo;
        let gpu = held.gpu(GPU0);
        // In range: `Pairs::new`'s n_mo².
        let mi = m as i32;
        let Tenants {
            fock_matrices,
            kappa: fock,
            exp: rotation,
            canonical,
            ..
        } = self;
        let [inactive, active, _, _] = &*fock_matrices;
        gpu.geam(
            OP_N,
            OP_N,
            mi,
            mi,
            1.0,
            &part(inactive, 0, m * m),
            mi,
            1.0,
            &part(active, 0, m * m),
            mi,
            fock,
            mi,
        )?;
        let (up, flags) = canonical::canonicalize(
            gpu,
            s.n_ao,
            (m, s.n_core, s.n_act),
            &*fock,
            c,
            rotation,
            &mut canonical.scratch,
            &mut canonical.info,
            home(&mut canonical.h_w, "eigenvalues"),
            home(&mut canonical.h_info, "flags"),
            energies,
        )?;
        canonical.h_info = Some(flags);
        canonical.h_w = Some(turn_read!(up)?);
        Ok(())
    }
}

/// The integrals' tenants as [`EriManager::active_space`] takes and
/// leaves them.
fn active_space_into<'t>(
    (integrals, ppaa, papa): (
        &'t mut DeviceScratch<'_, f64>,
        &'t mut DeviceScratch<'_, f64>,
        &'t mut DeviceScratch<'_, f64>,
    ),
    m: usize,
    a: usize,
) -> ActiveSpaceInto<'t> {
    let (h_eff, rest) = split_at_mut(integrals, a * a);
    ActiveSpaceInto {
        h_eff,
        eri: rest,
        ppaa: part_mut(ppaa, 0, m * m * a * a),
        papa: part_mut(papa, 0, m * m * a * a),
    }
}

/// F^I, F^A, F and g over their tenants.
fn matrices<'t>(t: &'t mut [DeviceScratch<'_, f64>; 4], m: usize, count: usize) -> Matrices<'t> {
    let [inactive, active, generalized, gradient] = t;
    Matrices {
        inactive: part_mut(inactive, 0, m * m),
        active: part_mut(active, 0, m * m),
        generalized: part_mut(generalized, 0, m * m),
        gradient: part_mut(gradient, 0, count),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fb_core::error_handling::ErrorKind;

    /// Weights are refused unless `n_roots` non-negative numbers summing to
    /// 1 within 1e-12, each refusal `InvalidConfig` naming them; empty is
    /// equal ones, `1 / n_roots` exactly.
    #[test]
    fn the_weights_are_refused_unless_an_average() {
        assert_eq!(resolved(&[], 3, None).unwrap(), [1.0 / 3.0; 3]);
        assert_eq!(resolved(&[0.7, 0.3], 2, None).unwrap(), [0.7, 0.3]);
        assert_eq!(resolved(&[1.0, 0.0], 2, None).unwrap(), [1.0, 0.0]);
        assert!(resolved(&[0.5, 0.5 + 0.5e-12], 2, None).is_ok());
        for (weights, roots) in [
            (&[0.5, 0.5][..], 3),
            (&[1.0][..], 2),
            (&[1.2, -0.2][..], 2),
            (&[0.5, 0.5 + 2e-12][..], 2),
            (&[f64::NAN, 1.0][..], 2),
        ] {
            let e = resolved(weights, roots, None).expect_err("refused");
            assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}");
            assert!(e.message.contains("weights"), "{e}");
        }
    }

    /// Dynamic weights start equal, and any `weights` beside them is
    /// refused, naming both keys.
    #[test]
    fn weights_beside_dynamic_ones_are_refused() {
        let dynamic = DynamicWeights::new(10.0).ok();
        assert_eq!(resolved(&[], 2, dynamic).unwrap(), [0.5, 0.5]);
        let e = resolved(&[0.5, 0.5], 2, dynamic).expect_err("refused");
        assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}");
        assert!(
            e.message.contains("weights") && e.message.contains("dynamic_weights_beta"),
            "{e}"
        );
    }

    /// The CI's floor: the CI's own at the default `conv_tol_grad`,
    /// tightened to 1e-2 `conv_tol_grad` over max(1, |E|) under it, and
    /// never below 1e-14.
    #[test]
    fn the_ci_floor_follows_conv_tol_grad() {
        assert_eq!(ci_tolerance_for(1e-6, -76.0, CI_FLOOR), CI_FLOOR);
        let floor = ci_tolerance_for(1e-9, -100.0, CI_FLOOR);
        assert!((floor - 1e-13).abs() <= 1e-28, "{floor:e}");
        assert!((ci_tolerance_for(1e-9, 0.5, CI_FLOOR) - 1e-11_f64.min(CI_FLOOR)).abs() <= 0.0);
        assert_eq!(ci_tolerance_for(1e-14, -100.0, CI_FLOOR), CI_ROUNDOFF);
    }

    /// The response's stop: `share ‖g‖` between 1e-8 and 1e-4, and a share
    /// of 0 the fixed 1e-8.
    #[test]
    fn the_response_stop_follows_the_gradient() {
        let at = |norm| response_tolerance_for(1e-2, norm);
        assert_eq!(at(1.0), RESPONSE_LOOSEST);
        assert_eq!(at(1e-2), RESPONSE_LOOSEST);
        assert!((at(2.5e-3) - 2.5e-5).abs() <= 1e-20, "{:e}", at(2.5e-3));
        assert_eq!(at(1e-6), RESPONSE_TIGHTEST);
        for norm in [1.0, 1e-3, 1e-9] {
            assert_eq!(response_tolerance_for(0.0, norm), RESPONSE_TIGHTEST);
        }
    }

    /// The micro-iterations' norm is ‖g‖ at or above the tail and with no
    /// tail, ‖g‖² / tail under it, and never under `conv_tol_grad` but
    /// where ‖g‖ itself is.
    #[test]
    fn the_micro_stop_tightens_under_the_tail() {
        for norm in [1.0, 1e-5, 1e-11] {
            assert_eq!(micro_norm(0.0, norm, 1e-9), norm);
        }
        assert_eq!(micro_norm(1e-3, 1e-2, 1e-9), 1e-2);
        let at = micro_norm(1e-3, 1e-5, 1e-9);
        assert!((at - 1e-7).abs() <= 1e-20, "{at:e}");
        assert_eq!(micro_norm(1e-3, 1e-7, 1e-9), 1e-9);
        assert_eq!(micro_norm(1e-3, 1e-10, 1e-9), 1e-10);
    }

    /// The check of `docs/rules/mcscf.md`'s step row's radius (#3744,
    /// #3749): a trial whose model change is within [`ENERGY_RISE`] leaves
    /// the radius, whatever its actual change; past it the ratio moves the
    /// radius as [`updated`] does.
    #[test]
    fn a_trial_within_the_energys_noise_leaves_the_radius() {
        let tiny = Scaled {
            t: 1.0,
            length: 1e-7,
            predicted: -5e-14,
        };
        for change in [0.0, 1.4e-14, -2.8e-14, 5e-12] {
            assert_eq!(radius_after(1.0, &tiny, change), 1.0, "{change}");
        }
        let large = Scaled {
            t: 1.0,
            length: 1e-3,
            predicted: -1e-6,
        };
        assert_eq!(radius_after(0.5, &large, 1e-7), updated(0.5, &large, -0.1));
        assert_eq!(radius_after(0.5, &large, -1e-6), updated(0.5, &large, 1.0));
        assert!(
            radius_after(0.5, &large, 1e-7) < 0.5,
            "a poor ratio shrinks it"
        );
    }

    /// The schedule: 1e-4 ‖g‖² between the floor and 1e-8, ‖g‖ the last
    /// one unless the last step's model gradient at its trial is larger,
    /// as a step along negative curvature from a near-converged point's
    /// is (#3235: ‖g‖ 1.0e-6, |μ| ‖x‖ 2.6e-3).
    #[test]
    fn the_ci_schedule_takes_the_larger_gradient() {
        let floor = 1.44e-13;
        assert_eq!(scheduled(floor, f64::INFINITY, 0.0), CI_LOOSEST);
        assert_eq!(scheduled(floor, 1e-6, 0.0), floor);
        assert_eq!(scheduled(floor, 1e-6, 1e-7), floor);
        let at = scheduled(floor, 1e-6, 2.6e-3);
        assert!((at - 1e-4 * 2.6e-3 * 2.6e-3).abs() <= 1e-24, "{at:e}");
        assert_eq!(scheduled(floor, 1e-3, 2.6e-3), at);
        assert_eq!(scheduled(floor, 1.0, 2.6e-3), CI_LOOSEST);
    }
}
