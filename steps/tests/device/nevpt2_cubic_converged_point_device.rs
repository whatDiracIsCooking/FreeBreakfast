//! What the CASSCF's held dynamic weights leave in the QD-NEVPT2 cubic
//! (tier 4, `docs/nevpt2_cubic.md`, "The residuals"):
//! `casscf_cubic_converged_point_device.rs`' check beside `[nevpt2]`, SC's,
//! at skew H₃⁺'s two roots at β = 3, state 1. One run stops at the default
//! `[casscf] conv_tol_grad`, the other at 1e-11, and the two totals are
//! within the two runs' summed S. The default run's held weights leave a
//! gradient past its ‖g‖, and S at ‖g‖ alone is short of the difference
//! (`docs/measured/nevpt2_cubic.md`, "The converged point's share").
//!
//! Slow, the nightly's (`docs/testing.md`, "Slow cases"): two chains.

use fb_core::primitives::max_abs;
use fb_core::testing::max_abs_diff;

use super::casscf_cubic_converged_point_device::{TIGHT, at};
use crate::common;

/// SC's QD states.
const METHOD: &str = "\
[nevpt2]
quasi_degenerate = true
contraction = \"sc\"
";

/// The module doc's case.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dynamic_cubic_moves_within_its_estimate_between_two_converged_points() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let average = "nroots = 2\ndynamic_weights_beta = 3.0\n";
    let (tight, _, s_tight, _) = at(1, average, TIGHT, METHOD);
    let (default, tau, s_default, g) = at(1, average, "", METHOD);
    assert!(
        g >= 100.0 * tau,
        "the default run's point moves it, ‖g‖ {g:e}, not τ {tau:e}"
    );
    let (off, bar) = (max_abs_diff(&default, &tight), s_default + s_tight);
    println!("{off:.2e} apart of {:.3e} (bar {bar:.2e})", max_abs(&tight));
    assert!(off > 0.0 && off <= bar, "off by {off:e} (bar {bar:e})");
}
