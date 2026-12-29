//! `cubic` beside `[nevpt2] quasi_degenerate` under PC on a card (tier 4,
//! `docs/nevpt2_cubic.md`, "A QD state", "The bars"): the PC-QD-NEVPT2
//! cubic of one state through the binary, `common::qd_nevpt2_cubic`'s
//! checks on `examples/qd_nevpt2_pc_equal_cubic.toml`
//! at equal weights, every pair with a ζ, at the default floor of
//! 1e-10.

use crate::common::qd_nevpt2_cubic::{Case, TERMS, check};

/// Slow (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_equal_weight_pc_qd_cubic_example_is_its_directional_total() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _ = check(&Case {
        example: "qd_nevpt2_pc_equal_cubic",
        contraction: "pc",
        at: "qd_equal",
        controls: &["term_eigen", "zeta_third", "zeta_hessian"],
        response: ["max_zeta_response", "max_theta_response"],
        translates: true,
        names: &TERMS,
        dynamic: false,
    });
}
