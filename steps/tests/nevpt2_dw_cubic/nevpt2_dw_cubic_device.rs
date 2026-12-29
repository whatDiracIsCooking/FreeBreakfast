//! `cubic` beside `[nevpt2] quasi_degenerate` at `[casscf]
//! dynamic_weights_beta` on a card (tier 4, `docs/nevpt2_cubic.md`,
//! "Dynamic weights", "The bars"): the SC-QD-NEVPT2 cubic of QD state 2 at
//! `fb-mcscf`'s dynamic harness point (`qd_dynamic_*`), the skew H₂CO in
//! cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,3) at β = 3,
//! `examples/qd_nevpt2_dw_cubic.toml`, and PC's refusals there.
//!
//! - **`common::qd_nevpt2_cubic`'s checks at dynamic weights**, its
//!   `the_dynamic_total`, on the example. PC's, on
//!   `examples/qd_nevpt2_pc_dw_cubic.toml`, is a binary of its own,
//!   `nevpt2_dw_cubic_pc`, and so is the control at W′ = W″ = W‴ = 0,
//!   `nevpt2_dw_cubic_control`.
//! - **PC's refusals at the converged weights**, `qd_nevpt2_cubic_device`'s
//!   two on the same fixtures at β = 3, the lift's over the Cartesians.

use fb_core::primitives::triangle_len;
use fb_steps::Config;

use crate::common;
use crate::common::nevpt2_hessian::{reference, rows};
use crate::common::qd_nevpt2_cubic::{refused, the_dynamic_total, the_kept_refusal};

/// Slow (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dynamic_qd_cubic_example_is_its_directional_total() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_dynamic_total("qd_nevpt2_dw_cubic", "sc", true);
}

/// `[casscf]`'s β in the refusals' runs.
const BETA: &str = "dynamic_weights_beta = 3.0\n";

/// The kept refusal at dynamic weights.
/// Slow (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn at_dynamic_weights_a_pc_qd_ket_kept_under_1e_10_is_refused_in_a_cubics_run() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_kept_refusal(BETA, "nevpt2_dw_cubic_pc_kept");
}

/// The Schur-lift refusal at dynamic weights: `h2nb_sto3g_sa2` over its
/// Cartesians, states 0 and 1 each refused. The coordinates named are
/// among those with a part along the golden's B2 1 or B2 2, which alone
/// lift, each with itself and with every other: no partner is taken.
/// The Cartesians and not the golden's own frame, whose B2 rows make ẇ a
/// sum of round-off that the Hessian product's ẇ contract refuses in debug.
/// Slow (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the fixture's CASSCF at dynamic weights, which no run
// directory holds.
fn at_dynamic_weights_the_lifted_pc_qd_blocks_are_refused_in_a_cubics_run() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let name = "h2nb_sto3g_sa2";
    let golden = &reference(name)["coordinates"];
    let labels = golden["labels"].as_array().unwrap();
    let q = rows(&golden["vectors"]);
    let x = q[0].len();
    let lifts: Vec<&Vec<f64>> = (labels.iter().zip(&q))
        .filter(|(label, _)| *label == "B2 1" || *label == "B2 2")
        .map(|(_, row)| row)
        .collect();
    assert_eq!(lifts.len(), 2, "{labels:?}");
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join(format!("{name}.toml"))).unwrap();
    let roots = "nroots = 2\n";
    assert_eq!(text.matches(roots).count(), 1, "the fixture's two roots");
    let text = text.replace(roots, &format!("{roots}{BETA}"));
    for state in 0..2 {
        let text = format!(
            "{text}contraction = \"pc\"\n[hessian]\nroot = {state}\npc_floor = 0\n[cubic]\n\
             root = {state}\n"
        );
        let config = Config::parse(&text, &dir).unwrap();
        let m = refused(config, &format!("nevpt2_dw_cubic_pc_lift_state{state}"));
        let (_, named) = m.split_once("on the coordinate pairs ").expect("the pairs");
        let (named, _) = named.split_once(": a ket's").expect("the pairs' end");
        let alone: Vec<usize> = (0..x)
            .filter(|i| named.contains(&format!("({i}, {i})")))
            .collect();
        assert!(!alone.is_empty(), "a coordinate alone: {m}");
        for &i in &alone {
            let along = lifts.iter().fold(0.0_f64, |l, row| l.max(row[i].abs()));
            assert!(along > 1e-6, "coordinate {i} has no B2 part: {m}");
        }
        for (at, i) in alone.iter().enumerate() {
            for j in &alone[at..] {
                assert!(named.contains(&format!("({i}, {j})")), "({i}, {j}): {m}");
            }
        }
        let pairs = triangle_len(alone.len());
        assert_eq!(m.matches("with t* ").count(), pairs, "a block a pair: {m}");
        assert!(m.contains("ket 1's"), "the state: {m}");
    }
}
