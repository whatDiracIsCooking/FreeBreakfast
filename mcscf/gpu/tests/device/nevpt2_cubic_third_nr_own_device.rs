//! `common::nevpt2_cubic::third` along κ_nr alone in the own frame (tier
//! 4; `docs/nevpt2_cubic.md`, "The κ_oo rows at third order"): the set
//! `third_nr_own`, `nevpt2_cubic_third_nr_device`'s `third_nr` with the
//! multipliers' terms in the moved orbitals' own frame
//! (`third::terms_at_nr_own`), the same step, directions, triples, rows,
//! layout and checks. Its rows less `third_nr`'s are Ψ^nr's own frame
//! less the global form, at the same evaluations
//! (`nevpt2_cubic_cas_parts_device`'s frame check).
//!
//! Slow: `the_own_ladders_hold_and_the_guard_fails_on_a_changed_point` is
//! its fast representative.

use crate::common::nevpt2_cubic::third::THIRD_NR_OWN;
use crate::nevpt2_cubic_third_device::{
    the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point_of,
    the_terms_at_the_points_hold_the_guard_of, writes_the_difference_references_of,
};

/// L's terms at the two points along κ_nr in the own frame hold the
/// guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_own_terms_at_the_points_hold_the_guard() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_terms_at_the_points_hold_the_guard_of(&THIRD_NR_OWN);
}

/// The committed rows are their ladders' R, error and ratio, every
/// resolved row's ratio holds, and the guard fails on a changed
/// `point.json` or term.
#[test]
fn the_own_ladders_hold_and_the_guard_fails_on_a_changed_point() {
    the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point_of(&THIRD_NR_OWN);
}

/// The generator: `third_nr`'s in the own frame.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    writes_the_difference_references_of(&THIRD_NR_OWN);
}
