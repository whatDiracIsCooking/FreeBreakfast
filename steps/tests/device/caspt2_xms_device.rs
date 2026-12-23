//! `[caspt2] multistate = "xms"` on a card (tier 4), the step as a
//! wrapper (`docs/step.md`, "What the steps crate tests"): one chain run
//! through [`fb_steps::run`], from the run's own DF-RHF through an SA-2
//! `[casscf]` at equal weights to the oracle's
//! `caspt2/h2o_skew_631g_cas44_sa2`, XMS, `xms_caspt2.toml`'s form
//! ([`chain_is_the_oracles`], which `caspt2_xdw_device.rs` runs at XDW
//! over the dynamic weights, `xdw_caspt2_dw.toml`'s): the
//! skewed water in 6-31G, CAS(4,4), fitted in cc-pVDZ-JKFIT (README
//! "`caspt2/`" in `mcscf/gpu/tests/data/README.md`), whose H_eff
//! `fb-mcscf`'s `caspt2_multistate_device.rs` reproduces from its
//! committed `(h, B)` and CI through the entry this step calls, within
//! 1e-12 hartree. The step reads `caspt2_multistate.json` as committed:
//! a step test computes nothing of the crate's.
//!
//! **The bar, by analysis, one run** (`docs/caspt2.md`, "The bars": a
//! step from a config, the wrapper adds nothing): **1e-10 hartree** on
//! the CASSCF's root energies and H_eff's eigenvalues. Each eigenvalue is
//! H_eff's, whose elements are CASPT2's, first order in the reference's
//! error: at `conv_tol_grad = 1e-11` the orbitals and the CI are off the
//! oracle's (polished to ‖g‖ < 1e-10) by ~1e-11 over the orbital
//! Hessian's least eigenvalue, which moves an element by that times an
//! O(1) derivative; the root energies are themselves quadratic in it. The
//! eigenvalues are invariant to each root's CI phase, which is the
//! solver's, so no vector is held.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::{Caspt2Step, CasscfStep, run};

/// The bar on each energy, hartree (the module doc).
const BAR: f64 = 1e-10;

/// The chain over an SA-2 `[casscf]` at `weights` (its keys) reaches the
/// oracle's case `name` at `form` (`[caspt2]`'s keys): the CASSCF's
/// energies and H_eff's eigenvalues, each within [`BAR`].
// FULL CHAIN: the case is the chain's own DF-RHF and SA-CASSCF reaching
// the oracle's reference; in 6-31G they are under a second a run, less
// than a run directory's guard would cost.
pub(crate) fn chain_is_the_oracles(name: &str, weights: &str, (form, keys): (&str, &str)) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/caspt2/caspt2_multistate.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = &json["cases"][name];
    assert_eq!(
        (case["basis"].as_str(), case["aux_basis"].as_str()),
        (Some("6-31g"), Some("cc-pVDZ-JKFIT"))
    );
    let counts = ["ncore", "nfrozen", "nact", "nroots"].map(|k| case[k].as_u64());
    assert_eq!(counts, [Some(3), Some(0), Some(4), Some(2)]);
    let atoms: Vec<serde_json::Value> = (json["geometry_bohr"]["water_skew"]
        .as_array()
        .unwrap()
        .iter())
    .map(|a| serde_json::json!({"symbol": a[0], "coord": a[1]}))
    .collect();
    let reference = serde_json::json!({
        "name": "h2o_skew", "atoms": atoms, "charge": 0, "multiplicity": 1,
        "basis": "6-31g", "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config = common::reference_config(&reference, "caspt2_multistate_");
    let scf = "energy_tolerance = 1e-13\ncommutator_tolerance = 1e-11\nmax_iterations = 200\n";
    config.set_table("scf", scf).unwrap();
    let casscf = format!(
        "ncas = 4\nnelecas = 4\nnroots = 2\n{weights}conv_tol = 1e-13\nconv_tol_grad = 1e-11\n\
         max_cycle = 200\n"
    );
    config.set_table("casscf", &casscf).unwrap();
    config.set_table("caspt2", keys).unwrap();
    let ran = run(config, Backing::Real).expect("the chain runs");
    let numbers = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().unwrap().iter())
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let energies = ran.plan.output(CasscfStep).energies().to_vec();
    let out = ran.plan.output(Caspt2Step);
    let heff = out.multistate_energies().expect("a multistate answer");
    let want = numbers(&case["forms"][form]["shifts"]["none"]["energies"]);
    for (what, got, want) in [
        (
            "the CASSCF's energies",
            &energies[..],
            &numbers(&case["casscf_energies"])[..],
        ),
        ("H_eff's eigenvalues", heff, &want[..]),
    ] {
        for (k, (got, want)) in got.iter().zip(want).enumerate() {
            let miss = (got - want).abs();
            println!("{name} {form}: {what} {k}: {got:.12} against {want:.12}, |d| {miss:.1e}");
            assert!(miss <= BAR, "{name} {form}: {what} {k}: |d| = {miss:e}");
        }
    }
}

/// `xms_caspt2.toml`'s form: XMS over the equal weights.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the case is the chain's own DF-RHF and SA-CASSCF reaching
// the oracle's reference; in 6-31G they are under a second a run.
fn xms_over_the_casscf_is_the_oracles() {
    chain_is_the_oracles(
        "h2o_skew_631g_cas44_sa2",
        "",
        ("xms", "multistate = \"xms\"\n"),
    );
}
