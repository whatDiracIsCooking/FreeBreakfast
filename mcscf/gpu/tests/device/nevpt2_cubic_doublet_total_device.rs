//! `common::nevpt2_cubic::total` at its doublet (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", "The residuals", "Open
//! shells", "The bars"): the NEVPT2 cubic harness's check (a) at
//! `point::DOUBLET`'s point, its total E^abv along the doublet's one-root
//! directional reference's v (`directional.json`'s `doublet_<sc|pc>`)
//! against aᵀ R(v) b, SC and PC, by the water's checks
//! (`nevpt2_cubic_total_device`'s module doc), its own set `doublet_total`
//! (`DOUBLET_TOTAL`) over `doublet_point.json`, `doublet_responses.json`
//! and `doublet_zc.json`: λ^d from `doublet_responses_zx_<sc|pc>.npy` and
//! `doublet_zcx_<sc|pc>.npy`, the pairs over the straight set's directions
//! (under SC in the molecule's plane) and v under SC its in-plane part,
//! with x^d's κ across the irreps asserted zero; and the guard against a
//! changed input.
//!
//! Slow: `the_doublets_committed_totals_meet_the_reference_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

use crate::nevpt2_cubic_total_device::{
    DOUBLET_TOTAL,
    the_committed_totals_meet_the_reference_and_the_guard_fails_on_a_changed_input_of,
    the_totals_guard_holds_of, writes_the_difference_references_of,
};

/// The committed rows meet the reference, L's part alone does not, and
/// the guard fails on a changed input.
#[test]
fn the_doublets_committed_totals_meet_the_reference_and_the_guard_fails_on_a_changed_input() {
    the_committed_totals_meet_the_reference_and_the_guard_fails_on_a_changed_input_of(
        &DOUBLET_TOTAL,
    );
}

/// The guard: the doublet's points rebuilt and L at each against the
/// recorded one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_totals_guard_holds() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_totals_guard_holds_of(&DOUBLET_TOTAL);
}

/// The generator: the water's at the doublet's points.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    writes_the_difference_references_of(&DOUBLET_TOTAL);
}
