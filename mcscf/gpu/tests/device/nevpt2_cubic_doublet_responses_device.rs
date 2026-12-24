//! `common::nevpt2_cubic::responses` at its doublet (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eqs. zx and zcx, "The
//! residuals", "The bars"): (Z, z)^A by the dense solve at
//! `point::DOUBLET`'s point, SC and PC, and ‖A⁻¹‖, by the water's checks
//! (`nevpt2_cubic_responses_device`'s module doc), its own set
//! `doublet_responses` over `doublet_point.json`, `doublet_b.json` and
//! `doublet_zc.json`: the solve's space the root's S = ½ states off the
//! root, under SC κ_nr's in-irrep pairs and the root's own irrep's
//! determinants alone (`b::cross_irrep`).
//!
//! Slow: `the_doublets_committed_responses_hold_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common;
use crate::nevpt2_cubic_responses_device::{
    generator, the_committed_responses_hold_and_the_guard_fails_on_a_changed_input_of,
    the_operator_is_the_hessian_and_the_solve_holds_at,
};

use common::nevpt2_cubic::point::DOUBLET;

/// The set's files' prefix.
const PREFIX: &str = "doublet_";

/// The committed arrays: the first line against z^c,A, (Z, z)^A visible
/// over its bar; the guard against a changed input.
#[test]
fn the_doublets_committed_responses_hold_and_the_guard_fails_on_a_changed_input() {
    the_committed_responses_hold_and_the_guard_fails_on_a_changed_input_of(PREFIX);
}

/// Check (c), the solve from the committed arrays, and the guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_operator_is_the_hessian_and_the_solve_holds() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_operator_is_the_hessian_and_the_solve_holds_at(PREFIX, &DOUBLET);
}

/// The generator: the water's at the doublet's points.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !common::fd::writing() {
        return;
    }
    generator::writes_the_difference_references(PREFIX, &DOUBLET);
}
