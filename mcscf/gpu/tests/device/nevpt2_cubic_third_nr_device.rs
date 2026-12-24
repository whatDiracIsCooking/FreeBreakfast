//! `common::nevpt2_cubic::third` along κ_nr alone (tier 4;
//! `docs/nevpt2_cubic.md`, "The κ_oo rows at third order", "The bars"):
//! L's third derivative at fixed multipliers along x^d's κ_nr and root
//! parts, κ_oo dropped, the multipliers' terms in the CASSCF cubic's
//! global form (`third::terms_at_nr`), SC and PC, by the water's checks
//! (`nevpt2_cubic_third_device`'s module doc), its own set `third_nr` over
//! `point.json`: the array `third_nr_<sc|pc>.npy` in `third`'s layout and
//! step, check (a) of the first difference against the point's gradient,
//! the ladder, and the guard. The ladder's ratio is held where a row's
//! spread D(h) − D(2h) is past ten times its rounding, the skeleton
//! set's rule (`skeleton::Ladder::ratios`): along κ_nr alone E_cas's and
//! L's mixed rows carry a truncation under the rounding bound, so their
//! ratio is noise while their bar, which carries the rounding, holds. The generator first holds L's terms at the
//! point to the own frame's, which the global form is at K = 0. The path
//! is the one `fb_mcscf::nevpt2::cubic::cas_parts::groups`' parts are
//! along (`nevpt2_cubic_cas_parts_device`).
//!
//! Slow: `the_nr_ladders_hold_and_the_guard_fails_on_a_changed_point` is
//! its fast representative.

use crate::common::nevpt2_cubic::third::THIRD_NR;
use crate::nevpt2_cubic_third_device::{
    the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point_of,
    the_terms_at_the_points_hold_the_guard_of, writes_the_difference_references_of,
};

/// L's terms at the two points along κ_nr hold the guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_nr_terms_at_the_points_hold_the_guard() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_terms_at_the_points_hold_the_guard_of(&THIRD_NR);
}

/// The committed rows are their ladders' R, error and ratio, every visible
/// row's ratio holds, and the guard fails on a changed `point.json` or
/// term.
#[test]
fn the_nr_ladders_hold_and_the_guard_fails_on_a_changed_point() {
    the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point_of(&THIRD_NR);
}

/// The generator: the water's along κ_nr alone.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    writes_the_difference_references_of(&THIRD_NR);
}
