//! The dynamically weighted SC-QD-NEVPT2 Hessian's chain on a card (tier
//! 4, `docs/nevpt2_hessian.md`, "Dynamic weights", "The bars"; #4158), on
//! **`h2co_skew_ccpvdz_sa3_dw`**: the skew H₂CO SA-3, CAS(4,3), cc-pVDZ /
//! cc-pVDZ-JKFIT, at `[casscf] dynamic_weights_beta = 3`, `[hessian]`
//! beside `[nevpt2] quasi_degenerate` at `contraction = "sc"`, the CASSCF
//! converged from its SCF as the reference's was.
//!
//! **The reference** is #3343's, committed and never recomputed:
//! `fb-mcscf`'s `tests/data/nevpt2_hessian_dw/h2co_skew_ccpvdz_sa3_dw.json`,
//! each SC state's H·d along six seeded unit directions d, a fourth-order
//! central stencil of this tree's analytic dynamically weighted gradient at
//! h, h/2 and h/4, each element with the ladder's error estimate.
//!
//! **The bars, by analysis, one run** (the page's):
//! - **Each element of H·d within twice its recorded estimate plus 1e-7
//!   Eh/bohr²**, the difference's error and the solves'; the 2n+1 form is
//!   first order in the solves' residuals, at `response_tolerance` 3e-12
//!   far under it.
//! - **The asymmetry before symmetrizing under 1e-9 of max |H|, the sum
//!   over the atoms per axis under 1e-7 Eh/bohr²** (the page's rows).
//! - **The CASSCF's roots the reference's within 1e-7 hartree**: the
//!   guard that the run's stationary point is the reference's (a state
//!   average has more than one).
//! - **The two corrections and the weight slot are what the case tests**:
//!   state 0 again with `fb_steps::DYNAMIC_CORRECTIONS_OFF` (W′ = W″ = 0
//!   through the chain: q, u, the Woodbury term, ẇ, H′ and H″ all zero,
//!   both corrections' parts exactly zero), and with
//!   `fb_steps::WEIGHT_SLOT_OFF` (ẇ dropped from the product's directions
//!   and partners, the corrections kept), each missing the reference by
//!   more than ten times its bar somewhere.
//!
//! The page refuses two converged weights within the rotation tolerance
//! (`docs/nevpt2_hessian.md`, "Dynamic weights"), so the reference's
//! β = 1e-9 `zero` case, whose weights are equal to 1e-16, is refused by
//! `casscf_df_hessian` and is not run. The page's W′ = W″ = 0 identity
//! with the fixed-weight Hessian is #4251's to check: the control does
//! not yet reach `nevpt2_response`'s multipliers nor term (ii)'s
//! couplings.
//!
//! Every case is a cc-pVDZ chain to the Hessian, slow
//! (`docs/testing.md`, "Slow cases").

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use fb_core_gpu::budget::Backing;
use fb_steps::{
    CasscfStep, Config, DYNAMIC_CORRECTIONS_OFF, Nevpt2HessianStep, Run, WEIGHT_SLOT_OFF, run,
};

/// The reference, under `fb-mcscf`'s test data.
const REFERENCE: &str = "../mcscf/gpu/tests/data/nevpt2_hessian_dw/h2co_skew_ccpvdz_sa3_dw.json";
/// The reference's case.
const CASE: &str = "h2co_skew_ccpvdz_sa3_dw";
/// `[casscf] dynamic_weights_beta`.
const BETA: f64 = 3.0;
/// The roots' energies against the reference's, hartree.
const ENERGY_GUARD: f64 = 1e-7;
/// The asymmetry, of max |H|, and the sum rule, Eh/bohr².
const ASYMMETRY: f64 = 1e-9;
const SUM_RULE: f64 = 1e-7;
/// A control misses by more than this many bars.
const TEN: f64 = 10.0;

fn reference() -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(REFERENCE);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The reference's `dw` case.
fn dw(file: &serde_json::Value) -> &serde_json::Value {
    (file["cases"].as_array().unwrap().iter())
        .find(|c| c["variant"] == "dw")
        .expect("the dw case")
}

fn doubles(v: &serde_json::Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// The reference's chain at `state`, `[casscf]` at β or, given, at fixed
/// `weights`, `[hessian] terms` on.
fn config(file: &serde_json::Value, state: usize, weights: Option<&[f64]>) -> Config {
    let atoms: Vec<serde_json::Value> = (file["atoms"].as_array().unwrap().iter())
        .map(|a| serde_json::json!({"symbol": a[0], "coord": a[1]}))
        .collect();
    let case = serde_json::json!({
        "name": CASE, "atoms": atoms, "charge": 0, "multiplicity": 1,
        "basis": file["basis"], "aux_basis": file["aux_basis"],
    });
    let mut config = common::reference_config(&case, "nevpt2_dw_hessian_");
    let set = |config: &mut Config, table: &str, keys: &str| {
        config.set_table(table, keys).unwrap();
    };
    set(
        &mut config,
        "eri",
        "aux_basis = \"cc-pvdz-jkfit\"\nschwarz_threshold = 0.0\n",
    );
    set(
        &mut config,
        "scf",
        "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
    );
    let at = match weights {
        Some(w) => format!("weights = {w:?}\n"),
        None => format!("dynamic_weights_beta = {BETA:?}\n"),
    };
    let casscf = format!(
        "ncas = {}\nnelecas = {}\nnroots = {}\n{at}conv_tol = 1e-13\nconv_tol_grad = 1e-11\n\
         response_tolerance = 3e-12\nmax_cycle = 200\n",
        file["ncas"], file["nelecas"], file["nroots"]
    );
    set(&mut config, "casscf", &casscf);
    set(
        &mut config,
        "nevpt2",
        "quasi_degenerate = true\ncontraction = \"sc\"\n",
    );
    set(
        &mut config,
        "hessian",
        &format!("root = {state}\nterms = true\n"),
    );
    config
}

/// Sets a control while it lives, and clears it when dropped, a panic's
/// unwinding included.
struct Control(&'static AtomicBool);

impl Control {
    fn on(flag: &'static AtomicBool) -> Control {
        flag.store(true, Ordering::Relaxed);
        Control(flag)
    }
}

impl Drop for Control {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Relaxed);
    }
}

/// One chain at `state` (`weights` as [`config`]'s), its roots guarded
/// against the reference's.
fn chain(state: usize, weights: Option<&[f64]>, output: &str) -> (Run, PathBuf) {
    let file = reference();
    let mut config = config(&file, state, weights);
    let dir = common::fresh_output(output);
    config.output = Some(dir.clone());
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).expect("the Hessian's run");
    let casscf = ran.plan.output(CasscfStep);
    let want = doubles(&dw(&file)["casscf_energies"]);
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

/// The largest ratio of |H·d − the reference's| to its bar over `state`'s
/// six directions, with where.
fn worst_ratio(total: &[f64], state: usize) -> (f64, String) {
    let file = reference();
    let case = dw(&file);
    let quantity = (case["quantities"].as_array().unwrap().iter())
        .find(|q| q["scheme"] == "sc" && q["state"].as_u64() == Some(state as u64))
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

/// State `state`'s H·d along its six directions within the bars, its
/// asymmetry and sum rule, and `hessian.json`'s dynamic keys.
fn the_state_matches(state: usize) {
    let output = format!("nevpt2_dw_hessian_{state}");
    let (ran, path) = chain(state, None, &output);
    let out = ran.plan.output(Nevpt2HessianStep);
    for (name, part) in out.terms() {
        println!("{name}: max |part| {:.6e}", common::max_abs(part));
    }
    let (ratio, at) = worst_ratio(out.total(), state);
    let top = common::max_abs(out.total());
    println!(
        "state {state}: worst {ratio:.3} of its bar at {at}; asymmetry {:.2e} ({:.2e} of max \
         |H|), sum rule {:.2e}",
        out.asymmetry(),
        out.asymmetry() / top,
        out.sum_rule()
    );
    assert!(ratio <= 1.0, "state {state}: {at}, {ratio} of its bar");
    assert!(
        out.asymmetry() <= ASYMMETRY * top,
        "asymmetry {:e}",
        out.asymmetry()
    );
    assert!(out.sum_rule() <= SUM_RULE, "sum rule {:e}", out.sum_rule());
    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path.join("hessian.json")).unwrap()).unwrap();
    assert_eq!(record["dynamic_weights_beta"].as_f64(), Some(BETA));
    let casscf = ran.plan.output(CasscfStep);
    assert_eq!(doubles(&record["weights"]), casscf.weights(), "the weights");
    let mix = doubles(&record["mix"]);
    println!("hessian.json: weights {}, mix {mix:?}", record["weights"]);
    assert_eq!(mix.len(), casscf.weights().len(), "the mix");
    for key in ["dynamic_first", "dynamic_second"] {
        assert!(record["terms"].get(key).is_some(), "terms holds {key}");
    }
}

/// The module's doc: state 0's H·d against the reference.
///
/// Slow (#4158): one cc-pVDZ chain to the dynamically weighted Hessian;
/// `nevpt2_hessian_device.rs`'s
/// `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dw_sc_qd_hessian_matches_the_differences_at_state_zero() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    the_state_matches(0);
}

/// The module's doc: state 1's.
///
/// Slow (#4158): as state 0's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dw_sc_qd_hessian_matches_the_differences_at_state_one() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    the_state_matches(1);
}

/// The module's doc: state 2's.
///
/// Slow (#4158): as state 0's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dw_sc_qd_hessian_matches_the_differences_at_state_two() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    the_state_matches(2);
}

/// The module's doc: without the corrections (W′ = W″ = 0) state 0
/// misses by more than ten bars, both corrections' parts zero.
///
/// Slow (#4158): as state 0's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn without_the_corrections_it_misses() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let _off = Control::on(&DYNAMIC_CORRECTIONS_OFF);
    let (ran, _) = chain(0, None, "nevpt2_dw_hessian_corrections_off");
    let out = ran.plan.output(Nevpt2HessianStep);
    for (name, part) in out.terms() {
        if name.starts_with("dynamic_") {
            assert_eq!(common::max_abs(part), 0.0, "{name} is zero in the control");
        }
    }
    let (ratio, at) = worst_ratio(out.total(), 0);
    println!("corrections off: worst {ratio:.3e} bars at {at}");
    assert!(
        ratio > TEN,
        "the corrections off miss by {ratio} bars alone"
    );
}

/// The module's doc: with ẇ dropped from the product's directions and
/// the corrections kept, state 0 misses by more than ten bars.
///
/// Slow (#4158): as state 0's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn without_the_weight_slot_it_misses() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let _off = Control::on(&WEIGHT_SLOT_OFF);
    let (ran, _) = chain(0, None, "nevpt2_dw_hessian_slot_off");
    let (ratio, at) = worst_ratio(ran.plan.output(Nevpt2HessianStep).total(), 0);
    println!("weight slot off: worst {ratio:.3e} bars at {at}");
    assert!(
        ratio > TEN,
        "the weight slot off misses by {ratio} bars alone"
    );
}
