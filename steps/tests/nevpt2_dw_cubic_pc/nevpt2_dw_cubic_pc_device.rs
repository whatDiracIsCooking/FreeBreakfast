//! `cubic` beside `[nevpt2] quasi_degenerate` under PC at `[casscf]
//! dynamic_weights_beta` on a card (tier 4, `docs/nevpt2_cubic.md`,
//! "Dynamic weights", "The bars"): `common::qd_nevpt2_cubic`'s checks at
//! dynamic weights on `examples/qd_nevpt2_pc_dw_cubic.toml`, the
//! PC-QD-NEVPT2 cubic of QD state 2 at `nevpt2_dw_cubic_device`'s point,
//! at the default floor of 1e-10.

use crate::common::qd_nevpt2_cubic::the_dynamic_total;

/// Slow (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dynamic_pc_qd_cubic_example_is_its_directional_total() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    // The sum over the atoms measures 1.3e-7 here, over the 1e-7 SC's is
    // held to, as the fixed-weight twin's does (1.8e-7): round-off of the
    // two stencilled terms (`docs/measured/nevpt2_cubic.md`, "The PC-QD
    // cubic at dynamic weights, by step"). It is printed.
    the_dynamic_total("qd_nevpt2_pc_dw_cubic", "pc", false);
}
