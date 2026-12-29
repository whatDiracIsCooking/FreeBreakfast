//! `cubic` beside `[nevpt2] quasi_degenerate` at `[casscf]
//! dynamic_weights_beta` on a card (tier 4, `docs/nevpt2_cubic.md`,
//! "Dynamic weights", "The bars"): the SC- and PC-QD-NEVPT2 cubics of QD
//! state 2 at `fb-mcscf`'s dynamic harness point (`qd_dynamic_*`), the skew
//! H₂CO in cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,3) at β = 3,
//! `examples/qd_nevpt2_dw_cubic.toml` and, at the default floor of 1e-10,
//! `examples/qd_nevpt2_pc_dw_cubic.toml`, a chain each.
//!
//! - **`qd_nevpt2_cubic_device`'s checks** at that point but its two of
//!   `df_cubic`'s: the total along `qd_dynamic_total`'s three rows, without
//!   eq. qd3's terms, and without the W‴ term, which the third row sees.
//! - **`cubic.json`** with β, the converged weights, the mix and max |μ^A|.
//! - **PC's refusals at the converged weights**, `qd_nevpt2_cubic_device`'s
//!   two on the same fixtures at β = 3, the lift's over the Cartesians.
//! - **At W′ = W″ = W‴ = 0**, SC's (`fb_steps::DYNAMIC_CORRECTIONS_OFF`): the
//!   total, and each term the dynamic path forms by its own code, is the
//!   fixed-weight cubic's at the control's converged weights, its chain
//!   started from the control's CASSCF, within the two runs' summed
//!   `residual_estimate`, each under 1e-7; the dynamic-only terms are zero.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own host checks, outside any step's body"
)]

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use fb_core::primitives::{max_abs, triangle_len};
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, DYNAMIC_CORRECTIONS_OFF, run};

use crate::common;
use crate::nevpt2_cubic_device::point;
use crate::nevpt2_hessian_device::{reference, rows};
use crate::qd_nevpt2_cubic_device::{Case, check, json, refused, the_kept_refusal, vector};

/// The run's terms, `cubic.json`'s keys at dynamic weights.
const TERMS: [&str; 15] = [
    "e3",
    "skeleton",
    "e_rho_2",
    "e_rho_1",
    "e_rho_0",
    "z_terms",
    "koo_rows",
    "multiplier_z",
    "dynamic_cross",
    "dynamic_third",
    "skeleton_second",
    "rotation",
    "product",
    "multiplier_zc",
    "term_eigen",
];
/// The terms the dynamic path forms by its own code and a fixed-weight
/// QD state has too.
const OWN: [&str; 7] = [
    "e_rho_2",
    "e_rho_1",
    "e_rho_0",
    "z_terms",
    "multiplier_z",
    "multiplier_zc",
    "term_eigen",
];
/// The most a chain's `residual_estimate` may be, hartree/bohr³: a check
/// on its solves, not a part of the bar they set.
const SOLVES: f64 = 1e-7;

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

/// `qd_nevpt2_cubic_device`'s checks at the dynamic point on `example`
/// under `contraction`, its sum over the atoms held to 1e-7 where it
/// `translates`, and `cubic.json`'s keys of dynamic weights.
fn the_dynamic_total(example: &'static str, contraction: &'static str, translates: bool) {
    let record = check(&Case {
        example,
        contraction,
        at: "qd_dynamic",
        controls: &["term_eigen"],
        response: ["max_theta_response", "max_zeta_response"],
        translates,
        names: &TERMS,
        dynamic: true,
    });
    let want = json(&point("qd_dynamic_point.json"));
    assert_eq!(record["dynamic_weights_beta"], want["record"]["beta"]);
    let (weights, mix) = (vector(&record["weights"]), vector(&record["mix"]));
    // The harness's converged weights, its CASSCF's own.
    let off = max_abs_diff(&weights, &vector(&want["record"]["weights"]));
    assert!(off <= 1e-8, "the converged weights are {off:e} off");
    let sum: f64 = mix.iter().sum();
    assert!((sum - 1.0).abs() <= 1e-10, "the mix sums to {sum}");
    assert!(max_abs_diff(&mix, &vector(&record["rho"])) > 1e-6, "v is ρ");
    assert!(record["max_mu_response"].as_f64().is_some_and(|m| m > 0.0));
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

/// The example at `average` in place of its β, or as written: the converged
/// weights and the run's files, in a directory `name`.
fn chain(average: Option<(&[f64], &Path)>, name: &str) -> (Vec<f64>, PathBuf) {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples");
    let text = std::fs::read_to_string(examples.join("qd_nevpt2_dw_cubic.toml")).unwrap();
    let text: String = (text.lines())
        .map(|line| match average {
            Some((weights, _)) if line.starts_with("dynamic_weights_beta") => {
                format!("weights = {weights:?}\nstart = \"input\"\n")
            }
            _ => format!("{line}\n"),
        })
        .collect();
    let mut config = Config::parse(&text, &examples).unwrap();
    config.input = average.map(|(_, start)| start.to_path_buf());
    let dir = common::fresh_output(name);
    config.output = Some(dir.clone());
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).expect("the cubic's run");
    println!("{name}: {:.1} s", started.elapsed().as_secs_f64());
    let weights = ran.plan.output(CasscfStep).weights().to_vec();
    (weights, dir)
}

/// Slow (`docs/testing.md`, "Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn without_the_corrections_the_dynamic_cubic_is_the_fixed_weight_one() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let (weights, dir) = {
        struct Off;
        impl Drop for Off {
            fn drop(&mut self) {
                DYNAMIC_CORRECTIONS_OFF.store(false, Ordering::Relaxed);
            }
        }
        let _off = Off;
        DYNAMIC_CORRECTIONS_OFF.store(true, Ordering::Relaxed);
        chain(None, "nevpt2_dw_cubic_control")
    };
    let (_, fixed) = chain(Some((&weights, &dir)), "nevpt2_dw_cubic_fixed");
    println!("the converged weights {weights:?}");
    the_fixed_weight_cubics(&dir, &fixed);
}

/// The control's cubic, its files in `control`, is the fixed-weight run's
/// in `fixed`: the total and each of [`OWN`] within the two runs' summed
/// `residual_estimate`, each under [`SOLVES`], and the dynamic-only terms
/// zero.
fn the_fixed_weight_cubics(control: &Path, fixed: &Path) {
    let cube = |dir: &Path, name: &str| {
        fb_io::npy::read_npy(&dir.join(format!("{name}.npy")))
            .unwrap()
            .data
    };
    let estimates = [control, fixed].map(|dir| {
        json(&dir.join("cubic.json"))["residual_estimate"]
            .as_f64()
            .expect("the solves' estimate")
    });
    for s in estimates {
        assert!(
            s > 0.0 && s <= SOLVES,
            "a chain's residual estimate is {s:e}"
        );
    }
    let bar: f64 = estimates.iter().sum();
    let names = std::iter::once("cubic".to_owned()).chain(OWN.map(|t| format!("cubic_{t}")));
    let mut past = Vec::new();
    for name in names {
        let (a, b) = (cube(control, &name), cube(fixed, &name));
        let off = max_abs_diff(&a, &b);
        println!("{name}: {off:.3e} of {:.3e}, bar {bar:.3e}", max_abs(&b));
        if !(max_abs(&b) > 0.0 && off <= bar) {
            past.push(format!("{name}: {off:e} past {bar:e}"));
        }
    }
    for name in ["cubic_dynamic_cross", "cubic_dynamic_third"] {
        let largest = max_abs(&cube(control, name));
        if largest != 0.0 {
            past.push(format!("{name}: {largest:e} at W′ = W″ = W‴ = 0"));
        }
    }
    assert!(past.is_empty(), "from the fixed-weight cubic: {past:#?}");
}
