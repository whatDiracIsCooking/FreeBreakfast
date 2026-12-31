//! The set `qd_equal_multiplier_term`, D_ab g at the NEVPT2 cubic
//! harness's equal-weight QD point along the whole path and with κ_oo out
//! of it (`common::nevpt2_cubic::qd::second`; `docs/nevpt2_cubic.md`, "A
//! QD state"): its generator, and the committed set's fast check. Its
//! reader is `nevpt2_cubic_qd_body_casscf_device`'s equal-weight case.

use common::fd;
use common::nevpt2_cubic::qd::second;

use crate::common;

/// The committed D_ab g: its inputs are unchanged, and its guard fails on
/// a ten-thousandth's change of any share of g.
#[test]
fn the_committed_second_is_the_points_and_its_guard_fails_on_a_changed_share() {
    second::the_guard_fails_on_a_changed_share();
}

/// The generator: D_ab g along each path and the guard (`second::write`).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        eprintln!("skipped: writes its references only under {}=1", fd::WRITE);
        return;
    }
    second::write();
}
