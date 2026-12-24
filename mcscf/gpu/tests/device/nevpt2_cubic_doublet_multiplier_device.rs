//! `common::nevpt2_cubic::multiplier` at its doublet (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eq. cubic's second sum, "Open
//! shells", "The bars"): the multiplier term Σ_(AB|C) λ^C·D_AB g at
//! `point::DOUBLET`'s point, SC and PC, its g_cas and f shares apart, by
//! the water's checks (`nevpt2_cubic_multiplier_device`'s module doc), its
//! own set `doublet_multiplier` (`DOUBLET_MULTIPLIER`) over
//! `doublet_point.json`, `doublet_responses.json` and `doublet_zc.json`:
//! λ^C from `doublet_responses_zx_<sc|pc>.npy` and
//! `doublet_zcx_<sc|pc>.npy`, along the straight set's directions and
//! triples (under SC in the molecule's plane); the path the CP path along
//! each direction; and the guard against a changed `doublet_point.json` or
//! `doublet_responses.json`.
//!
//! Slow: `the_doublets_committed_terms_hold_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

use crate::nevpt2_cubic_multiplier_device::{
    DOUBLET_MULTIPLIER, the_committed_terms_hold_and_the_guard_fails_on_a_changed_input_of,
    the_terms_hold_their_guard_of, writes_the_difference_references_of,
};

/// The committed arrays hold and the guard fails on a changed input.
#[test]
fn the_doublets_committed_terms_hold_and_the_guard_fails_on_a_changed_input() {
    the_committed_terms_hold_and_the_guard_fails_on_a_changed_input_of(&DOUBLET_MULTIPLIER);
}

/// The guard: the doublet's points rebuilt and their own term along (0, 1)
/// against the recorded one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_terms_hold_their_guard() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_terms_hold_their_guard_of(&DOUBLET_MULTIPLIER);
}

/// The generator: the water's at the doublet's points.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    writes_the_difference_references_of(&DOUBLET_MULTIPLIER);
}
