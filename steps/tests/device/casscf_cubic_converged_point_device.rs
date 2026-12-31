//! What the converged point leaves in the cubic (tier 4,
//! `docs/casscf_cubic.md`, "The residuals"): one point run from the config
//! at two `[casscf] conv_tol_grad`, the solves at one tolerance, the two
//! totals within the two runs' summed S, `CubicOutput::residuals`'. Skew
//! H₃⁺ (`nevpt2_hessian_light/h3p_skew_631g_sa2.toml`), 6-31G /
//! cc-pVDZ-JKFIT CAS(2,2), at two averages:
//!
//! - three roots at (0.5, 0.3, 0.2), root 2: the difference is ‖g‖'s;
//! - two roots at β = 3, root 1: the difference is the held weights',
//!   which the loose run leaves off the energies' own by more than its ‖g‖.
//!
//! Each loose run's ‖g‖ is a hundred times its τ and more, and the solves'
//! share of S, its max|H| term, is short of each difference
//! (`docs/measured/casscf_cubic.md`, "The converged point's share").
//!
//! Slow, the nightly's (`docs/testing.md`, "Slow cases"): four chains with
//! z^x's solve. `casscf_cubic_device.rs`' case is the cubic chain's fast
//! representative.

use std::marker::PhantomData;

use fb_core::primitives::max_abs;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::Backing;
use fb_steps::{Casscf, CasscfStep, Config, Cubic, run};

use crate::common;

/// The tight run's `[casscf]` keys.
pub(crate) const TIGHT: &str = "conv_tol = 1e-12\nconv_tol_grad = 1e-11\n";

/// The cubic of `root` of `average`, `[casscf]`'s roots and weights, at the
/// `[casscf]` keys `converged`, beside the tables `method`: its total, τ, S
/// and the ‖g‖ the CASSCF stopped at.
// FULL CHAIN: the CASSCF's own convergence is the case's subject.
pub(crate) fn at(
    root: usize,
    average: &str,
    converged: &str,
    method: &str,
) -> (Vec<f64>, f64, f64, f64) {
    let data = common::data("nevpt2_hessian_light");
    let text = std::fs::read_to_string(data.join("h3p_skew_631g_sa2.toml")).unwrap();
    let (scf, _) = text.split_once("[casscf]\n").expect("the fixture's tables");
    let text = format!(
        "{scf}[casscf]\nncas = 2\nnelecas = 2\n{average}response_tolerance = 1e-11\n\
         {converged}{method}[cubic]\nroot = {root}\nwrite = false\n"
    );
    let mut config = Config::parse(&text, &data).unwrap();
    config.output = None;
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).unwrap();
    let cubic = ran.plan.output(Cubic::<Casscf>(PhantomData));
    let [tau, s] = cubic.residuals().expect("the run's residuals");
    let g = ran.plan.output(CasscfStep).gradient_norm();
    println!(
        "‖g‖ {g:.2e}, τ {tau:.2e}, S {s:.2e}: the chain in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    (cubic.total().to_vec(), tau, s, g)
}

/// The module doc's case.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_cubic_moves_within_its_estimate_between_two_converged_points() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    for (root, average) in [
        (2, "nroots = 3\nweights = [0.5, 0.3, 0.2]\n"),
        (1, "nroots = 2\ndynamic_weights_beta = 3.0\n"),
    ] {
        let (tight, _, s_tight, _) = at(root, average, TIGHT, "");
        let (loose, tau, s_loose, g) =
            at(root, average, "conv_tol = 1e-6\nconv_tol_grad = 1e-6\n", "");
        assert!(
            g >= 100.0 * tau,
            "the loose run's point moves it, ‖g‖ {g:e}, not τ {tau:e}"
        );
        let (off, bar) = (max_abs_diff(&loose, &tight), s_loose + s_tight);
        println!(
            "root {root} of {average:?}: {off:.2e} apart of {:.3e} (bar {bar:.2e})",
            max_abs(&tight)
        );
        assert!(off > 0.0 && off <= bar, "off by {off:e} (bar {bar:e})");
    }
}
