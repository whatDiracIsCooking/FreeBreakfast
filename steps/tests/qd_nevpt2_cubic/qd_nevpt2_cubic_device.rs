//! `cubic` beside `[nevpt2] quasi_degenerate` on a card (tier 4,
//! `docs/nevpt2_cubic.md`, "A QD state", "The bars", "Where there is no
//! cubic"): the SC-QD-NEVPT2 cubic of one state through the binary, and
//! PC's refusals in a cubic's run.
//!
//! - **`common::qd_nevpt2_cubic`'s checks** on
//!   `examples/qd_nevpt2_cubic.toml` at (0.5, 0.3, 0.2), every pair of
//!   roots rotating, and on `examples/qd_nevpt2_equal_cubic.toml` at equal
//!   weights, every pair with a ζ. Their PC twins are binaries of their
//!   own, `qd_nevpt2_cubic_pc` and `qd_nevpt2_cubic_pc_equal`: a chain of
//!   either is most of what a binary's nightly deadline leaves the slower
//!   card.
//! - **PC's refusals in a cubic's run**, on the Hessian's fixtures at
//!   `pc_floor = 0`: a ket kept under 1e-10 and the blocks a lift within a
//!   millibohr refuses, each naming the state, and no `cubic.json`.

use crate::common;
use crate::common::nevpt2_hessian::{key, reference, rows};
use crate::common::qd_nevpt2_cubic::{Case, TERMS, check, refused, the_kept_refusal};

/// Slow (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_cubic_example_is_its_directional_total() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _ = check(&Case {
        example: "qd_nevpt2_cubic",
        contraction: "sc",
        at: "qd_unequal",
        controls: &["term_eigen"],
        response: ["max_theta_response", "max_zeta_response"],
        translates: true,
        names: &TERMS,
        dynamic: false,
    });
}

/// Slow (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_equal_weight_qd_cubic_example_is_its_directional_total() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _ = check(&Case {
        example: "qd_nevpt2_equal_cubic",
        contraction: "sc",
        at: "qd_equal",
        controls: &["term_eigen", "zeta_third", "zeta_hessian"],
        response: ["max_zeta_response", "max_theta_response"],
        // The sum over the atoms measures 5.5e-7 here, over the 1e-7 it is
        // held to at the unequal weights: round-off of the seven-point
        // stencil in the state's own diagonal block, W(2, 2), at the step
        // that leaves the least of it.
        translates: false,
        names: &TERMS,
        dynamic: false,
    });
}

/// The kept refusal at a QD state: `h2co_c2v_sto3g` over two roots, whose
/// ket's Sr keeps under 1e-10 at `pc_floor = 0`, refused by the Hessian's
/// product before its walk and every cubic step, naming the state.
/// Slow:
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative, the product whose walks refuse it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_pc_qd_ket_kept_under_1e_10_is_refused_in_a_cubics_run() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_kept_refusal("", "qd_nevpt2_cubic_pc_kept");
}

/// The Schur-lift refusal at a QD state: `h2nb_sto3g_sa2` in its golden's
/// symmetry-adapted coordinates, states 0 and 1 each refused naming the
/// three blocks of (B2 1, B2 2), a diagonal one among them, as the Hessian
/// alone refuses them, the ket among each: no partner is taken.
/// Slow:
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_lifted_pc_qd_blocks_of_h2nb_are_refused_in_a_cubics_run() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let name = "h2nb_sto3g_sa2";
    let golden = reference(name);
    let at = |label: &str| {
        (golden["coordinates"]["labels"].as_array().unwrap().iter())
            .position(|l| l == label)
            .expect("the golden's label")
    };
    let mut lifted = [at("B2 1"), at("B2 2")];
    lifted.sort_unstable();
    let [i, j] = lifted;
    let q = rows(&golden["coordinates"]["vectors"]);
    let text = std::fs::read_to_string(common::data("nevpt2_hessian").join(format!("{name}.toml")))
        .unwrap();
    for state in 0..2 {
        let text = format!(
            "{text}contraction = \"pc\"\n[hessian]\nroot = {state}\npc_floor = 0\n{}[cubic]\n\
             root = {state}\n",
            key(&q)
        );
        let config = common::loaded(name, common::from_casscf(&text));
        let m = refused(config, &format!("qd_nevpt2_cubic_pc_lift_state{state}"));
        for (a, b) in [(i, i), (i, j), (j, j)] {
            let block = [format!("({a}, {b})"), format!("({b}, {a})")];
            assert!(block.iter().any(|b| m.contains(b)), "({a}, {b}): {m}");
        }
        assert_eq!(m.matches("with t* ").count(), 3, "a block a pair: {m}");
        assert!(m.contains("ket 1's"), "the state: {m}");
    }
}
