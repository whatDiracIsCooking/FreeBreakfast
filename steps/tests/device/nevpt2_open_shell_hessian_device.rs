//! A doublet's NEVPT2 Hessian through the steps on a card (tier 4,
//! `docs/nevpt2_hessian.md`, "Open shells", "The bars"), on
//! **`h2o_skew_cation_sto3g`**: the skew water cation, CAS(5,4) at
//! N_α = 3, N_β = 2, STO-3G / cc-pVDZ-JKFIT, `[hessian]` beside `[nevpt2]`,
//! the CASSCF converged from its ROHF as the reference's was.
//!
//! **The reference** is committed and never recomputed:
//! `fb-mcscf`'s `tests/data/nevpt2_hessian_open_shell/h2o_skew_cation_sto3g.json`,
//! fourth-order central differences of this tree's analytic open-shell
//! gradient at h, h/2 and h/4, each element with the ladder's error
//! estimate: its `ss` case the one-root SC and PC Hessians whole, column by
//! column along e_j, and its `qd` case every state of the SA-3's QD, SC
//! and PC, as H·v along six seeded orthonormal directions.
//!
//! **The bars, by analysis, one run** (the page's):
//! - **Each element within twice its recorded estimate plus 1e-7
//!   Eh/bohr²**, the difference's error and the solves'.
//! - **The asymmetry before symmetrizing under 1e-9 of max |H|, the sum
//!   over the atoms per axis under 1e-7 Eh/bohr²**.
//! - **The CASSCF's roots the reference's within 1e-7 hartree**: the guard
//!   that the run's stationary point is the reference's.
//! - **PC's Schur lift does not fire on the spin-null modes**: Sr's and
//!   Si's quintet modes (S_int = 2) stay null along the doublet's CP
//!   responses, so a PC run is not refused: Sr and Si each report a lift
//!   step, none under the refusal's millibohr.
//!
//! Every case is a chain to the Hessian, slow (`docs/testing.md`, "Slow
//! cases"): the one-root SC takes about 9 s on the RTX 3080, past the push
//! gate's ~1.5 s for a case of its own, and each case names its fast
//! representative in `nevpt2_hessian_device.rs`.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use std::marker::PhantomData;

use fb_core::primitives::max_abs;
use fb_steps::{Casscf, CasscfStep, Config, Hessian, Run, run};

/// The reference, under `fb-mcscf`'s test data.
const REFERENCE: &str =
    "../mcscf/gpu/tests/data/nevpt2_hessian_open_shell/h2o_skew_cation_sto3g.json";
/// The roots' energies against the reference's, hartree.
const ENERGY_GUARD: f64 = 1e-7;
/// The asymmetry, of max |H|, and the sum rule, Eh/bohr².
const ASYMMETRY: f64 = 1e-9;
const SUM_RULE: f64 = 1e-7;
/// The Schur lift's refusal, a lift step under a millibohr
/// (`docs/nevpt2_hessian.md`, "PC").
const LIFT_REFUSAL: f64 = 1e-3;

fn reference() -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(REFERENCE);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The reference's case `variant`, `ss` or `qd`.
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

/// The reference's chain of `variant` at `scheme` (`"sc"` or `"pc"`) and
/// `state`, the reference's tolerances, `[hessian] terms` on.
fn config(file: &serde_json::Value, variant: &str, scheme: &str, state: usize) -> Config {
    let atoms: Vec<serde_json::Value> = (file["atoms"].as_array().unwrap().iter())
        .map(|a| serde_json::json!({"symbol": a[0], "coord": a[1]}))
        .collect();
    let molecule = serde_json::json!({
        "name": file["molecule"], "atoms": atoms,
        "charge": file["charge"], "multiplicity": file["multiplicity"],
        "basis": file["basis"], "aux_basis": file["aux_basis"],
    });
    let mut config = common::reference_config(&molecule, "nevpt2_open_shell_hessian_");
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
    set(
        "casscf",
        &format!(
            "ncas = {}\nnelecas = {}\nnroots = {}\nconv_tol = 1e-13\nconv_tol_grad = {:e}\n\
             response_tolerance = {:e}\nmax_cycle = 200\n",
            file["ncas"],
            doubles(&file["nelecas"]).iter().sum::<f64>(),
            c["nroots"],
            file["conv_tol_grad"].as_f64().unwrap(),
            file["response_tolerance"].as_f64().unwrap(),
        ),
    );
    set(
        "nevpt2",
        &format!(
            "quasi_degenerate = {}\ncontraction = \"{scheme}\"\n",
            c["quasi_degenerate"]
        ),
    );
    set("hessian", &format!("root = {state}\nterms = true\n"));
    config
}

/// One chain, its roots guarded against the reference's.
fn chain(variant: &str, scheme: &str, state: usize) -> (Run, PathBuf) {
    let file = reference();
    let mut config = config(&file, variant, scheme, state);
    let output = format!("nevpt2_open_shell_hessian_{variant}_{scheme}{state}");
    let dir = common::fresh_output(&output);
    config.output = Some(dir.clone());
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).expect("the Hessian's run");
    let casscf = ran.plan.output(CasscfStep);
    let want = doubles(&case(&file, variant)["casscf_energies"]);
    println!(
        "{output}: ran in {:.1} s; E {:?}",
        started.elapsed().as_secs_f64(),
        casscf.energies()
    );
    for (r, (e, w)) in casscf.energies().iter().zip(&want).enumerate() {
        assert!((e - w).abs() <= ENERGY_GUARD, "root {r}: E {e} against {w}");
    }
    drop(casscf);
    (ran, dir)
}

/// The largest ratio of |H·d − the reference's| to its bar over every
/// direction the reference records for `scheme`'s `state`, with where.
fn worst_ratio(total: &[f64], variant: &str, scheme: &str, state: usize) -> (f64, String) {
    let file = reference();
    let case = case(&file, variant);
    let quantity = (case["quantities"].as_array().unwrap().iter())
        .find(|q| q["scheme"] == scheme && q["state"].as_u64() == Some(state as u64))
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
            let bar = 2.0 * estimate[x] + 1e-7;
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

/// `variant`'s `scheme` at `state` within the bars, its asymmetry and sum
/// rule; under PC at one root, Sr's and Si's lift steps past the refusal.
fn the_state_matches(variant: &str, scheme: &str, state: usize) {
    let (ran, path) = chain(variant, scheme, state);
    let out = ran.plan.output(Hessian::<Casscf>(PhantomData));
    for (name, part) in out.terms() {
        println!("{name}: max |part| {:.6e}", max_abs(part));
    }
    let (ratio, at) = worst_ratio(out.total(), variant, scheme, state);
    let top = max_abs(out.total());
    println!(
        "{variant} {scheme} state {state}: worst {ratio:.3} of its bar at {at}; asymmetry \
         {:.2e} ({:.2e} of max |H|), sum rule {:.2e}",
        out.asymmetry(),
        out.asymmetry() / top,
        out.sum_rule()
    );
    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path.join("hessian.json")).unwrap()).unwrap();
    if scheme == "pc" && variant == "ss" {
        println!("kept {}, lift_step {}", record["kept"], record["lift_step"]);
        // Sr's and Si's, the classes' first two in `Class`'s order: their
        // quintet modes are dropped and read by σ, so each reports a step,
        // and none is under the refusal's millibohr.
        let steps = record["lift_step"].as_array().expect("lift_step by class");
        for (class, step) in ["Sr", "Si"].into_iter().zip(steps) {
            let step = step
                .as_f64()
                .unwrap_or_else(|| panic!("{class} reports no lift"));
            assert!(step >= LIFT_REFUSAL, "{class}'s lift step {step} bohr");
        }
    }
    assert!(
        ratio <= 1.0,
        "{variant} {scheme} {state}: {at}, {ratio} of its bar"
    );
    assert!(
        out.asymmetry() <= ASYMMETRY * top,
        "asymmetry {:e}",
        out.asymmetry()
    );
    assert!(out.sum_rule() <= SUM_RULE, "sum rule {:e}", out.sum_rule());
}

/// The module's doc: the one-root SC Hessian, every element.
///
/// Slow: `nevpt2_hessian_device.rs`'
/// `the_sc_hessian_of_skew_formaldehyde_in_turned_coordinates_matches_the_reference`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_sc_hessian_matches_the_differences() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    the_state_matches("ss", "sc", 0);
}

/// The module's doc: the one-root PC Hessian, every element, the lift not
/// refused on the spin-null modes.
///
/// Slow: `nevpt2_hessian_device.rs`'
/// `the_pc_hessian_of_cs_ammonia_matches_the_reference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_pc_hessian_matches_the_differences() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    the_state_matches("ss", "pc", 0);
}

/// The module's doc: each SC-QD state's H·v along the six directions.
///
/// Slow: `nevpt2_hessian_device.rs`'
/// `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_sc_qd_states_match_the_differences() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    for state in 0..3 {
        the_state_matches("qd", "sc", state);
    }
}

/// The module's doc: each PC-QD state's H·v along the six directions.
///
/// Slow: `nevpt2_hessian_device.rs`'
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_pc_qd_states_match_the_differences() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    for state in 0..3 {
        the_state_matches("qd", "pc", state);
    }
}
