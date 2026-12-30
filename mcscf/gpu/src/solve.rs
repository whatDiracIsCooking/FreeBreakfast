//! Runs the two-step, state-averaged CASSCF loop on gpu0, over the SCF's
//! `EriManager`.
//!
//! It is the port of `cpp-final:src/mcscf/solve` over `fb-orbital-opt`'s
//! generalized TRAH in place of the C++ tree's own subspace code
//! (`docs/casscf.md`, "The loop", "The step"). Each macro iteration, at the
//! current C:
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
//!    to the same stop; the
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
//!    then stalled near 1e-8.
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
//! in the full layout. A held RAS1 leaves its pairs out of all of it.
//! [`Tenants::canonicalize`] is unchanged: the active
//! orbitals stay as the loop left them, since a rotation across subspaces
//! changes the energy. A CAS is the one-subspace case, its layout and its
//! numbers unchanged.
//!
//! **Its scratch is the caller's step scratch**, laid out by
//! [`Spans::new`] in `mem_budget` and carved once a body
//! ([`Spans::carve`]), the CI solver's, the CI response's and TRAH's among
//! it; C, the CI vectors, the manager's scratch buffer, the two sigmas and
//! the strings are the caller's.

use fb_ci::solver::Roots;
use fb_core::error_handling::{Error, Result};
#[cfg(doc)]
use fb_integrals::df_eri::EriManager;
#[cfg(doc)]
use fb_orbital_opt::trah::{SHRINK, Trah};
use fb_orbital_opt::trah::{Scaled, updated};

use crate::dynamic_weights::DynamicWeights;
#[cfg(doc)]
use crate::hessian::Hessian;
#[cfg(doc)]
use crate::orbital_pairs::Pairs;
use crate::relaxed_hessian::ResponseCounts;
#[cfg(doc)]
use crate::relaxed_hessian::{RelaxedHessian, Response};
#[cfg(doc)]
use crate::{fock, rotation};

mod tenants;

pub use tenants::{Spans, Tenants};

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
        Self {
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
    /// The columns of H̃ applied for that step, each one J/K call when
    /// there is a core.
    pub hessian_products: usize,
    /// The manager's J/K calls in this iteration: the integrals', the
    /// Fock's, H's diagonal's and the products'.
    pub jk_passes: usize,
    /// Of those, the step's: H's diagonal's and the products'.
    pub step_jk_passes: usize,
    /// What the step's products cost the CI response: its block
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

/// Returns the floor of the CI's relative residual tolerance near
/// convergence (`docs/casscf.md`, "The loop").
///
/// It is `tolerance`, the CI's own floor, tightened until the absolute
/// residual it allows, about that times `max(1, |energy|)`, is 1e-2 of
/// `conv_tol_grad`, and never below 1e-14 relative.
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
/// energy's noise and the ratio says nothing of the model.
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

/// Returns the CI response's relative stop in the step at a point of
/// gradient norm `norm` (`docs/casscf.md`, "The response's stop").
///
/// It is `share ‖g‖`, held between 1e-8, the C++ tree's fixed stop, and
/// 1e-4. A `share` of 0 is that fixed stop at every step.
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

/// Resolves the weights of `n_roots` roots from the caller's `weights`.
///
/// They are `weights` when they are `n_roots` non-negative numbers summing
/// to 1 within 1e-12, equal ones `1 / n_roots` when it is empty; what
/// [`Tenants::solve`] starts at, and what a step's setup refuses by before
/// anything is allocated. With `dynamic` weights `weights` must be empty,
/// and the equal ones stand until the first CI's energies set them.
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
        #[expect(clippy::cast_precision_loss, reason = "a root count")]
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

/// The step's cost at macro iteration `cycle`: TRAH's micro
/// iterations and H̃'s columns, the CI response's stop and block solves, their
/// sweeps (in all, a solve on average, and the most), the sigma vectors
/// they and H′ took, the step's J/K calls, and the seconds.
fn log_step(cycle: usize, record: &Iteration) {
    let r = record.response;
    #[expect(clippy::cast_precision_loss, reason = "counts")]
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

#[cfg(test)]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::*;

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

    /// The check of `docs/rules/mcscf.md`'s step row's radius:
    /// a trial whose model change is within [`ENERGY_RISE`] leaves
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
    /// is (‖g‖ 1.0e-6, |μ| ‖x‖ 2.6e-3).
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
