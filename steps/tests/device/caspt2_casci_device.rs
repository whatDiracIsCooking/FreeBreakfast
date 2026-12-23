//! `[caspt2]` over a `[casci]` on a card (tier 4), the step as a wrapper
//! (`docs/step.md`, "What the steps crate tests"): one chain run through
//! [`fb_steps::run`], from the run's own DF-RHF through `[casci]` to the
//! oracle's `caspt2/h2o_631g_cas44_casci` (water at the oracle's geometry
//! in 6-31G, CAS(4,4) over its DF-RHF, fitted in cc-pVDZ-JKFIT; README
//! "`caspt2/`" in `mcscf/gpu/tests/data/README.md`), whose energies
//! `fb-mcscf`'s `caspt2_state_device.rs` reproduces from its committed
//! `(h, B)` and CI. The step reads `caspt2_cases.json` as committed: a
//! step test computes nothing of the crate's.
//!
//! **The bar, by analysis, one run** (`docs/caspt2.md`, "The bars": a
//! step from a config, the wrapper adds nothing): **1e-10 hartree** on
//! the reference energy, E2 and the total. A CASCI over the RHF's
//! orbitals is not stationary in them, so each is linear in their error:
//! at `[scf] commutator_tolerance = 1e-11` the orbitals are off the
//! converged RHF's by that over the HOMO–LUMO gap, ~1e-11; the CI is
//! solved to the CASCI's 1e-12 relative residual, which moves E2 by
//! ~1e-12; and the coupled solve's 1e-8 residual moves the Hylleraas
//! value by its square over the kept range's conditioning, far under.
//!
//! E0 is printed, not held: it is Σ f D, some 47 hartree of core and
//! active Fock elements, each first order in the orbitals' error with a
//! coefficient of the core's |f_ii|, ~20 hartree, so ~1e-11 of rotation
//! moves it by ~1e-10, beside the oracle's own SCF's. Its bar is the
//! crate's, from the oracle's committed orbitals.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::{CasciStep, Caspt2Step, run};

/// The bar on each energy, hartree (the module doc).
const BAR: f64 = 1e-10;
/// The oracle's case over the DF-RHF's orbitals.
const CASE: &str = "h2o_631g_cas44_casci";

/// The chain over `[casci]` reaches the oracle's CASCI-orbital case: the
/// CASCI's energy, and the one root's E2 and total, each within [`BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the case is the chain's own DF-RHF reaching the oracle's
// reference; its SCF and CASCI in 6-31G are under 0.4 s a run, less than a
// run directory's guard would cost.
fn over_the_casci_the_chain_is_the_oracles() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/caspt2/caspt2_cases.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = &json["cases"][CASE];
    assert_eq!(case["orbitals"], "rhf");
    assert_eq!(
        (case["basis"].as_str(), case["aux_basis"].as_str()),
        (Some("6-31g"), Some("cc-pVDZ-JKFIT"))
    );
    let counts = ["ncore", "nfrozen", "nact"].map(|k| case[k].as_u64());
    assert_eq!(counts, [Some(3), Some(0), Some(4)]);
    let atoms: Vec<serde_json::Value> = (json["geometry_bohr"]["water"].as_array().unwrap().iter())
        .map(|a| serde_json::json!({"symbol": a[0], "coord": a[1]}))
        .collect();
    let reference = serde_json::json!({
        "name": "h2o", "atoms": atoms, "charge": 0, "multiplicity": 1,
        "basis": "6-31g", "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config = common::reference_config(&reference, "caspt2_casci_");
    let scf = "energy_tolerance = 1e-13\ncommutator_tolerance = 1e-11\nmax_iterations = 200\n";
    config.set_table("scf", scf).unwrap();
    config
        .set_table("casci", "ncas = 4\nnelecas = 4\n")
        .unwrap();
    config.set_table("caspt2", "").unwrap();
    let ran = run(config, Backing::Real).expect("the chain runs");
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    let (e_ref, e0) = (number(&case["e_ref"]), number(&case["e0"]));
    let e2 = number(&case["energies"]["none"]["total"]);
    let reference = ran.plan.output(CasciStep).energies()[0];
    let out = ran.plan.output(Caspt2Step);
    let results = out.results();
    assert_eq!(results.len(), 1);
    let r = &results[0];
    println!("{CASE}: E0 {:.12} against {e0:.12}", r.e0);
    for (what, got, want) in [
        ("the CASCI energy", reference, e_ref),
        ("E2", r.e2, e2),
        ("the total", r.total, e_ref + e2),
    ] {
        let miss = (got - want).abs();
        println!("{CASE}: {what} {got:.12} against {want:.12}, |d| {miss:.1e}");
        assert!(miss <= BAR, "{CASE}: {what}: |d| = {miss:e}");
    }
}
