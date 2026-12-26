//! `cubic` beside `[nevpt2] quasi_degenerate` at `[casscf]
//! dynamic_weights_beta` on a card (tier 4, `docs/nevpt2_cubic.md`,
//! "Dynamic weights", "The bars"): the SC-QD-NEVPT2 cubic of QD state 2 at
//! `fb-mcscf`'s dynamic harness point (`qd_dynamic_*`), the skew H₂CO in
//! cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,3) at β = 3,
//! `examples/qd_nevpt2_dw_cubic.toml`.
//!
//! - **`qd_nevpt2_cubic_device`'s checks** at that point but its two of
//!   `df_cubic`'s: the total along `qd_dynamic_total`'s three rows, without
//!   eq. qd3's terms, and without the W‴ term, which the third row sees.
//! - **`cubic.json`** with β, the converged weights, the mix and max |μ^A|.
//! - **At W′ = W″ = W‴ = 0** (`fb_steps::DYNAMIC_CORRECTIONS_OFF`): the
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

use fb_core::primitives::max_abs;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, DYNAMIC_CORRECTIONS_OFF, run};

use crate::common;
use crate::nevpt2_cubic_device::point;
use crate::qd_nevpt2_cubic_device::{Case, check, json, vector};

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
    let record = check(&Case {
        example: "qd_nevpt2_dw_cubic",
        contraction: "sc",
        at: "qd_dynamic",
        controls: &["term_eigen"],
        response: ["max_theta_response", "max_zeta_response"],
        translates: true,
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
