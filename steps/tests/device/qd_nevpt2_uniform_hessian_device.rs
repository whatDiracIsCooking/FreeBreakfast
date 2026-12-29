//! The uniform PC-QD-NEVPT2 Hessian's chain on a card (tier 4,
//! `docs/nevpt2_hessian.md`, "The QD Hessian", "The bars"): `[hessian]`
//! beside `[nevpt2] perturbers = "uniform"` at every QD state, from a
//! config, each CASSCF converged from its SCF as the reference's was, on
//! **`h2co_skew_ccpvdz_sa3`** (the skew H₂CO SA-3, CAS(4,3), cc-pVDZ /
//! cc-pVDZ-JKFIT) at equal weights and at `[casscf] dynamic_weights_beta =
//! 3`, and on **`h2o_skew_cation_sto3g_sa3`** (the skew water cation's
//! three lowest doublets, CAS(5,4), STO-3G / cc-pVDZ-JKFIT).
//!
//! **The references** are committed and never recomputed:
//! `fb-mcscf`'s `tests/data/nevpt2_hessian_uniform/`, each QD state's H·v
//! along six seeded orthonormal directions, a fourth-order central stencil
//! of this tree's analytic uniform gradient at h, h/2 and h/4, each element
//! with the ladder's error estimate.
//!
//! **The bars, by analysis, one run** (the page's):
//! - **Each element of H·v within twice its recorded estimate plus 1e-7
//!   Eh/bohr²**, the difference's error and the solves', **plus the kept
//!   span's repeatability** ([`repeatability`]): a run's metrics differ
//!   from another's by η, the GPU sums' order, which turns a mode of the
//!   stacked metric kept at σ of its largest by η / σ in every part the
//!   point's multipliers feed.
//! - **The asymmetry before symmetrizing under 1e-9 of max |H| plus ε /
//!   kept of it** (a thin kept span's amplification of rounding), **the sum
//!   over the atoms per axis under 1e-7 Eh/bohr²**.
//! - **The CASSCF's roots the reference's within 1e-7 hartree**: the guard
//!   that the run's stationary point is the reference's.
//! - **Every class's t\* reported along each coordinate's own direction,
//!   none under `LIFT_BOUND`** (1e-3 bohr): the step refuses a coordinate
//!   under it, and `hessian.json`'s `lift_step` is each class's least.
//!
//! Every case is a chain to the Hessian a state, slow (`docs/testing.md`,
//! "Slow cases").

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use fb_core::primitives::max_abs;
use fb_core_gpu::budget::Backing;
use fb_steps::{Casscf, CasscfStep, Config, Hessian, Nevpt2EigenvectorResponseStep, Run, run};

/// The references, under `fb-mcscf`'s test data.
const H2CO: &str = "../mcscf/gpu/tests/data/nevpt2_hessian_uniform/h2co_skew_ccpvdz_sa3.json";
const CATION: &str =
    "../mcscf/gpu/tests/data/nevpt2_hessian_uniform/h2o_skew_cation_sto3g_sa3.json";
/// The roots' energies against the reference's, hartree.
const ENERGY_GUARD: f64 = 1e-7;
/// The asymmetry, of max |H|, and the sum rule, Eh/bohr².
const ASYMMETRY: f64 = 1e-9;
const SUM_RULE: f64 = 1e-7;
/// The relative change of a metric's entries between two runs, the GPU
/// sums' order, a few u (`docs/nevpt2_gradient.md`, "The bars").
const SUMS: f64 = 1e-15;
/// The Schur lift's refusal, bohr (`docs/nevpt2_hessian.md`, "PC").
const LIFT_BOUND: f64 = 1e-3;

fn reference(file: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(file);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The reference's case `variant`.
fn case<'f>(file: &'f serde_json::Value, variant: &str) -> &'f serde_json::Value {
    (file["cases"].as_array().unwrap().iter())
        .find(|c| c["variant"] == variant)
        .expect("the case")
}

fn doubles(v: &serde_json::Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// The reference's chain of `variant` at `state`, its tolerances and β,
/// the CASSCF from the SCF, `[hessian] terms` on.
fn config(file: &serde_json::Value, variant: &str, state: usize) -> Config {
    let atoms: Vec<serde_json::Value> = (file["atoms"].as_array().unwrap().iter())
        .map(|a| serde_json::json!({"symbol": a[0], "coord": a[1]}))
        .collect();
    let molecule = serde_json::json!({
        "name": file["molecule"], "atoms": atoms,
        "charge": file.get("charge").cloned().unwrap_or(0.into()),
        "multiplicity": file.get("multiplicity").cloned().unwrap_or(1.into()),
        "basis": file["basis"], "aux_basis": file["aux_basis"],
    });
    let mut config = common::reference_config(&molecule, "qd_nevpt2_uniform_hessian_");
    let mut set = |table: &str, keys: &str| config.set_table(table, keys).unwrap();
    set(
        "eri",
        &format!(
            "aux_basis = {}\nschwarz_threshold = 0.0\n",
            file["aux_basis"]
        ),
    );
    set(
        "scf",
        "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
    );
    let c = case(file, variant);
    let electrons = match &file["nelecas"] {
        serde_json::Value::Array(_) => doubles(&file["nelecas"]).iter().sum::<f64>(),
        n => n.as_f64().unwrap(),
    };
    let beta =
        (c["beta"].as_f64()).map_or(String::new(), |b| format!("dynamic_weights_beta = {b:?}\n"));
    set(
        "casscf",
        &format!(
            "ncas = {}\nnelecas = {electrons}\nnroots = 3\n{beta}conv_tol = 1e-13\n\
             conv_tol_grad = {:e}\nresponse_tolerance = {:e}\nmax_cycle = 200\n",
            file["ncas"],
            file["conv_tol_grad"].as_f64().unwrap(),
            file["response_tolerance"].as_f64().unwrap(),
        ),
    );
    set(
        "nevpt2",
        "quasi_degenerate = true\ncontraction = \"pc\"\nperturbers = \"uniform\"\n",
    );
    set("hessian", &format!("root = {state}\nterms = true\n"));
    // The eigenvector response's record, which names the perturber space.
    set("nevpt2_eigenvector_response", "write = true\n");
    config
}

/// One chain, its roots guarded against the reference's.
fn chain(file: &serde_json::Value, variant: &str, state: usize) -> (Run, PathBuf) {
    let mut config = config(file, variant, state);
    let output = format!(
        "qd_nevpt2_uniform_hessian_{}_{variant}_{state}",
        file["molecule"].as_str().unwrap()
    );
    let dir = common::fresh_output(&output);
    config.output = Some(dir.clone());
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).expect("the Hessian's run");
    let casscf = ran.plan.output(CasscfStep);
    let want = doubles(&case(file, variant)["casscf_energies"]);
    println!(
        "{output}: ran in {:.1} s; E {:?}, weights {:?}",
        started.elapsed().as_secs_f64(),
        casscf.energies(),
        casscf.weights()
    );
    for (r, (e, w)) in casscf.energies().iter().zip(&want).enumerate() {
        assert!((e - w).abs() <= ENERGY_GUARD, "root {r}: E {e} against {w}");
    }
    drop(casscf);
    (ran, dir)
}

/// The least positive of a `kept` row, none without one.
fn least_kept(kept: &serde_json::Value) -> Option<f64> {
    let least = (kept.as_array()?.iter())
        .filter_map(serde_json::Value::as_f64)
        .filter(|&x| x > 0.0)
        .fold(f64::INFINITY, f64::min);
    least.is_finite().then_some(least)
}

/// The run-to-run repeatability, Eh/bohr², per element: [`SUMS`] over the
/// least kept eigenvalue of the stacked metric (`hessian.json`'s `kept`),
/// times `largest`, the largest element of the Hessian's parts: every
/// state reads the one stack, so a mode kept at σ turns by η / σ in each
/// part the multipliers feed.
fn repeatability(record: &serde_json::Value, largest: f64) -> f64 {
    least_kept(&record["kept"]).map_or(0.0, |kept| SUMS / kept * largest)
}

/// The largest ratio of |H·v − the reference's| to its bar, twice the
/// estimate plus 1e-7 plus `repeat`, over `state`'s six directions, with
/// where.
fn worst_ratio(
    case: &serde_json::Value,
    total: &[f64],
    state: usize,
    repeat: f64,
) -> (f64, String) {
    let quantity = (case["quantities"].as_array().unwrap().iter())
        .find(|q| q["state"].as_u64() == Some(state as u64))
        .expect("the state's quantity");
    let k = total.len().isqrt();
    let mut worst = (0.0_f64, String::new());
    for got in quantity["directions"].as_array().unwrap() {
        let at = got["direction"].as_u64().unwrap() as usize;
        let d = doubles(&case["directions"][at]);
        let (want, estimate) = (
            doubles(&got["hessian_direction"]),
            doubles(&got["error_estimate"]),
        );
        for x in 0..k {
            let hd: f64 = (0..k).map(|y| total[x * k + y] * d[y]).sum();
            let bar = 2.0 * estimate[x] + 1e-7 + repeat;
            let ratio = (hd - want[x]).abs() / bar;
            if ratio > worst.0 {
                worst = (
                    ratio,
                    format!(
                        "direction {at} row {x}: {hd:.10} against {:.10}, bar {bar:.2e}",
                        want[x]
                    ),
                );
            }
        }
    }
    worst
}

/// Every state of `variant` in `file` within the bars, its asymmetry, sum
/// rule and lift steps, and the eigenvector response's record naming the
/// uniform space.
fn every_state_matches(file: &str, variant: &str) {
    let file = reference(file);
    for state in 0..3 {
        let (ran, path) = chain(&file, variant, state);
        let out = ran.plan.output(Hessian::<Casscf>(PhantomData));
        let mut largest = 0.0_f64;
        for (name, part) in out.terms() {
            println!("{name}: max |part| {:.6e}", max_abs(part));
            largest = largest.max(max_abs(part));
        }
        let read = |name: &str| -> serde_json::Value {
            serde_json::from_str(&std::fs::read_to_string(path.join(name)).unwrap()).unwrap()
        };
        let record = read("hessian.json");
        let repeat = repeatability(&record, largest);
        let (ratio, at) = worst_ratio(case(&file, variant), out.total(), state, repeat);
        let top = max_abs(out.total());
        let bar = ASYMMETRY + least_kept(&record["kept"]).map_or(0.0, |k| f64::EPSILON / k);
        println!(
            "{variant} state {state}: worst {ratio:.3} of its bar at {at} (repeatability \
             {repeat:.2e}); asymmetry {:.2e} ({:.2e} of max |H|, bar {bar:.2e}), sum rule {:.2e}; \
             kept {}, lift_step {}, max |ζ| {}, term (ii) share {}",
            out.asymmetry(),
            out.asymmetry() / top,
            out.sum_rule(),
            record["kept"],
            record["lift_step"],
            record["max_zeta"],
            record["term_ii_share"]
        );
        let steps = record["lift_step"].as_array().expect("lift_step by class");
        for (class, step) in steps.iter().enumerate() {
            if let Some(step) = step.as_f64() {
                assert!(step >= LIFT_BOUND, "class {class}'s t* {step} bohr");
            }
        }
        let eigenvector = read("nevpt2_eigenvector_response.json");
        assert_eq!(eigenvector["perturbers"], "uniform", "{eigenvector}");
        let term = ran.plan.output(Nevpt2EigenvectorResponseStep);
        assert_eq!(term.report().0, state, "term (ii)'s state");
        drop(term);
        assert!(
            ratio <= 1.0,
            "{variant} state {state}: {at}, {ratio} of its bar"
        );
        assert!(
            out.asymmetry() <= bar * top,
            "asymmetry {:e}, {:e} of max |H| against {bar:e}",
            out.asymmetry(),
            out.asymmetry() / top
        );
        assert!(out.sum_rule() <= SUM_RULE, "sum rule {:e}", out.sum_rule());
    }
}

/// The module's doc: the skew H₂CO SA-3 at equal weights, every state.
///
/// Slow: `nevpt2_hessian_device.rs`'
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative (the chain's), and `fb-mcscf`'s
/// `nevpt2_qd_pc_uniform_hessian_product_device` the uniform product's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_uniform_states_hessians_match_the_differences_at_equal_weights() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    every_state_matches(H2CO, "equal");
}

/// The module's doc: the skew H₂CO SA-3 at β = 3, every state.
///
/// Slow: as at equal weights.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_uniform_states_hessians_match_the_differences_at_dynamic_weights() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    every_state_matches(H2CO, "beta3");
}

/// The module's doc: the skew water cation's three doublets, every state.
///
/// Slow: as at equal weights.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_uniform_doublets_hessians_match_the_differences() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    every_state_matches(CATION, "uniform");
}
