//! `fb_mrpt::nevpt2::cubic::qd_body` at the harness's unequal-weight QD
//! point under PC (tier 4; `docs/nevpt2_cubic.md`, "A QD state", "One
//! root, assembled", "The bars"): `qd::body`'s check (a) and reordering
//! identity (`tests/common/nevpt2_cubic/qd/body.rs`), whose doc states
//! them.
//!
//! Slow (`docs/testing.md`, "Slow cases"): the harness's fixtures' fast
//! cases are this set's.

use common::nevpt2_cubic::qd::body::check;
use common::nevpt2_cubic::qd::point::Point;

use crate::common;

/// `qd::body`'s checks at the unequal-weight point, PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_body_is_the_energies_term_i_and_its_sides_sum_at_unequal_weights_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check(&Point::unequal(), "qd_unequal", 1);
}
