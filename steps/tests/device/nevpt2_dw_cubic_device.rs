//! `cubic` beside `[nevpt2] quasi_degenerate` at `[casscf]
//! dynamic_weights_beta` on a card (tier 4, `docs/nevpt2_cubic.md`,
//! "Dynamic weights", "The bars"): the SC-QD-NEVPT2 cubic of QD state 2 at
//! `fb-mcscf`'s dynamic harness point (`qd_dynamic_*`), the skew H₂CO in
//! cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,3) at β = 3,
//! `examples/qd_nevpt2_dw_cubic.toml`.
//!
//! - **`qd_nevpt2_cubic_device`'s checks** at that point but its two of
//!   `df_cubic`'s: the total along
//!   `qd_dynamic_total`'s three rows, without eq. qd3's terms, and without
//!   the W‴ term, which the third row sees.
//! - **`cubic.json`** with β, the converged weights, the mix and max |μ^A|.
//! - **At W′ = W″ = W‴ = 0** (`fb_steps::DYNAMIC_CORRECTIONS_OFF`): the
//!   total is the fixed-weight cubic's at the control's converged weights,
//!   its chain started from the control's CASSCF, within 1e-8.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own host checks, outside any step's body"
)]

use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use fb_core::primitives::max_abs;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::Backing;
use fb_steps::{Casscf, CasscfStep, Config, Cubic, DYNAMIC_CORRECTIONS_OFF, run};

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
/// The control against the fixed-weight chain, the total, hartree/bohr³.
const FIXED_WEIGHT: f64 = 1e-8;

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
        translates: false,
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

/// The example at `average` in place of its β, or as written, `[cubic]`'s
/// total and the converged weights, its files in a directory `name`.
fn chain(average: Option<(&[f64], &Path)>, name: &str) -> (Vec<f64>, Vec<f64>, PathBuf) {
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
    let total = ran
        .plan
        .output(Cubic::<Casscf>(PhantomData))
        .total()
        .to_vec();
    let weights = ran.plan.output(CasscfStep).weights().to_vec();
    (total, weights, dir)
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
    let (control, weights, dir) = {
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
    let (fixed, _, _) = chain(Some((&weights, &dir)), "nevpt2_dw_cubic_fixed");
    let off = max_abs_diff(&control, &fixed);
    println!(
        "the control against the fixed-weight cubic at {weights:?}: {off:.3e} of {:.3e}",
        max_abs(&fixed)
    );
    assert!(off <= FIXED_WEIGHT, "{off:e} from the fixed-weight cubic");
}
