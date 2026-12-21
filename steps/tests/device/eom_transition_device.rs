//! `eom_transition` on a card (tier 4, `docs/eom_ccsd.md`, "The bars"):
//! the chain run under `[eom] properties = true`, `scf ─ mo_store ─ ccsd
//! ─ eom ─ ccsd_lambda ─ eom_left ─ eom_transition`, on `fb-cc`'s
//! `tests/data/eom_ccsd_transition.json` (written by its
//! `eom_ccsd_transition_reference.py` from the dense `H̄ = e^{−T} H e^{T}`
//! over the reference, singles and doubles of the determinant space, over
//! the tree's own basis documents and the same fit): its water in STO-3G
//! with the core frozen and its H2 in cc-pVDZ, where EOM-CCSD is the FCI,
//! both over cc-pVDZ-JKFIT. Each runs the SCF at the reference's
//! convergence and the `[ccsd]`, `[eom]` and `[ccsd_lambda]` keys the case
//! records: `amplitude_tolerance` 1e-10, `tolerance` 1e-9, 4 roots, Λ's
//! `tolerance` 1e-10. The densities' numbers against the dense script are
//! `fb-cc`'s `tests/eom_transition_device.rs`.
//!
//! **The bars, by analysis, one run.**
//!
//! - **ω, 1e-8 Eh**: a converged ω is within its residual times the
//!   root's condition of the operator's, 1e-9 times a condition under 10,
//!   and the reference stopped its amplitudes at 1e-10.
//! - **f, 1e-6 absolute**, each degenerate group's summed (the record's
//!   `groups`, all of one root in both cases): f is first order in each of
//!   the four residuals, the amplitudes', Λ's and the two vectors', each
//!   at most 1e-9 times a condition under 100.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs and host reads, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_steps::{EomTransitionStep, run};
use serde_json::Value;

/// The bar on ω, hartree.
const OMEGA: f64 = 1e-8;
/// The bar on a group's f, absolute.
const STRENGTH: f64 = 1e-6;

/// `fb-cc`'s `eom_ccsd_transition.json`, from this test's data (a steps
/// test reads a method crate's data, never the reverse).
const REFERENCE: &str = "../../../cc/gpu/tests/data/eom_ccsd_transition.json";

/// The reference case `name`: the chain run at its config, each root's ω
/// at [`OMEGA`] and each group's summed f at [`STRENGTH`].
fn check(name: &str) {
    let _card = common::hold_the_card();
    let text = std::fs::read_to_string(common::data(REFERENCE)).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    let mut case = (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
        .clone();
    case["multiplicity"] = Value::from(1);
    let mut config = common::reference_config(&case, "eom_transition_");
    config
        .set_table(
            "scf",
            "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10",
        )
        .unwrap();
    for table in ["ccsd", "eom", "ccsd_lambda"] {
        let keys: Vec<String> = (case["config"][table].as_object().unwrap().iter())
            .map(|(key, value)| format!("{key} = {value}"))
            .collect();
        config.set_table(table, &keys.join("\n")).unwrap();
    }
    let start = std::time::Instant::now();
    let run = run(config, Backing::Real).expect("the EOM-CCSD properties run");
    println!("{name}: the chain in {:.1?}", start.elapsed());
    let out = run.plan.output(EomTransitionStep);
    let roots = case["roots"].as_array().unwrap();
    assert_eq!(out.omega().len(), roots.len());
    for (k, root) in roots.iter().enumerate() {
        let want = root["omega"].as_f64().unwrap();
        let got = out.omega()[k];
        println!(
            "{name} root {}: ω {got:.12} against {want:.12}, {:.1e}; f {:.10} against {:.10}; \
             M_0k {:?}, M_k0 {:?}, r0 {:.1e}",
            k + 1,
            (got - want).abs(),
            out.oscillator_strengths()[k],
            root["strength"].as_f64().unwrap(),
            &out.m0k()[3 * k..3 * k + 3],
            &out.mk0()[3 * k..3 * k + 3],
            out.r0()[k]
        );
        assert!(
            (got - want).abs() <= OMEGA,
            "{name} root {}: ω {got}",
            k + 1
        );
    }
    for group in case["groups"].as_array().unwrap() {
        let members: Vec<usize> = (group["roots"].as_array().unwrap().iter())
            .map(|k| k.as_u64().unwrap() as usize)
            .collect();
        let got: f64 = members.iter().map(|&k| out.oscillator_strengths()[k]).sum();
        let want = group["strength"].as_f64().unwrap();
        println!(
            "{name} group {members:?}: f off by {:.1e}",
            (got - want).abs()
        );
        assert!(
            (got - want).abs() <= STRENGTH,
            "{name} group {members:?}: f {got} against {want}"
        );
    }
}

/// Water in STO-3G with its core frozen, against the dense H̄.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_strengths_match_the_dense_hbar() {
    check("h2o_sto3g_fc");
}

/// H2 in cc-pVDZ, against the FCI.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2_strengths_match_the_fci() {
    check("h2_ccpvdz");
}
