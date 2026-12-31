//! `cubic` beside `[nevpt2]` under PC on a card (tier 4,
//! `docs/nevpt2_cubic.md`, "Steps", "The bars"): the PC-NEVPT2 cubic of
//! one root, the chain from the config, at `fb-mrpt`'s cubic harness
//! point, `nevpt2_cubic_device.rs`' under SC.
//!
//! - **Check (a)**, `common/nevpt2_cubic.rs`' `the_one_root_total`: the
//!   cubic's total against the harness's directional one over the nine
//!   Cartesians at `[hessian] pc_floor`'s 1e-10, the harness's, its bar
//!   with the record's ε / kept of R(v)'s largest.

use crate::common;
use crate::common::nevpt2_cubic::the_one_root_total;

/// Check (a) (the module's doc). Heavy (`docs/testing.md`, "Heavy
/// cases"): a second whole chain at the harness point beside SC's, where
/// every night `examples.rs`' `nevpt2_pc_cubic_example` holds a PC chain
/// to its committed total, and `nevpt2_cubic_response_device.rs`'
/// `the_responses_and_the_parts_at_the_harness_point_are_its_arrays_sc_and_pc`
/// PC's parts to this directional one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pc_cubic_at_the_harness_point_is_its_directional_total() {
    if fb_core::testing::fast_tests() || !fb_core::testing::heavy_tests() {
        return;
    }
    let _card = common::hold_the_card();
    the_one_root_total(None, "pc");
}
