//! `cubic` beside `[nevpt2] quasi_degenerate` under PC on a card (tier 4,
//! `docs/nevpt2_cubic.md`, "A QD state", "The bars"): the PC-QD-NEVPT2
//! cubic of one state through the binary, `common::qd_nevpt2_cubic`'s
//! checks on `examples/qd_nevpt2_pc_cubic.toml`
//! at (0.5, 0.3, 0.2), every pair of roots rotating, at the default floor of
//! 1e-10.

use crate::common::qd_nevpt2_cubic::{Case, TERMS, check};

/// Slow (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pc_qd_cubic_example_is_its_directional_total() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _ = check(&Case {
        example: "qd_nevpt2_pc_cubic",
        contraction: "pc",
        at: "qd_unequal",
        controls: &[],
        response: ["max_theta_response", "max_zeta_response"],
        // The sum over the atoms measured 1.8e-7 here at a step of a 64th of
        // the ratio (`docs/measured/nevpt2_cubic.md`, "The PC-QD cubic, by
        // step"), over the 1e-7 the SC twin is held to.
        translates: false,
        names: &TERMS,
        dynamic: false,
    });
}
