//! `common::nevpt2_cubic::third` at its doublet (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", "The one parametrization at
//! third order", "Open shells", "The bars"): L's third derivative at fixed
//! multipliers along the one parametrization at `point::DOUBLET`'s point,
//! each term apart, SC and PC, by the water's checks
//! (`nevpt2_cubic_third_device`'s module doc), its own set `doublet_third`
//! over `doublet_point.json` (`DOUBLET_THIRD`): the straight set's
//! directions and triples, under SC in the molecule's plane with x^d's κ
//! across the irreps asserted zero; check (a) against the doublet's NEVPT2
//! nuclear gradient; each row's ratio checked wherever its spread resolves
//! (`skeleton::Ladder::ratios`' rule); and the guard against a changed
//! `doublet_point.json`.
//!
//! Slow: `the_doublets_committed_ladders_hold_and_the_guard_fails_on_a_changed_point`
//! is its fast representative.

use crate::common::nevpt2_cubic::third::DOUBLET_THIRD;
use crate::nevpt2_cubic_third_device::{
    the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point_of,
    the_terms_at_the_points_hold_the_guard_of, writes_the_difference_references_of,
};

/// L's terms at the doublet's two points hold the guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_terms_at_the_points_hold_the_guard() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_terms_at_the_points_hold_the_guard_of(&DOUBLET_THIRD);
}

/// The committed rows are their ladders', every resolved row's ratio
/// holds, and the guard fails on a changed `doublet_point.json` or term.
#[test]
fn the_doublets_committed_ladders_hold_and_the_guard_fails_on_a_changed_point() {
    the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point_of(&DOUBLET_THIRD);
}

/// The generator: the water's at the doublet's points.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    writes_the_difference_references_of(&DOUBLET_THIRD);
}
