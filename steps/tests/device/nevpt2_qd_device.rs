//! `[nevpt2] quasi_degenerate` on a card (tier 4), the step as a wrapper
//! (`docs/step.tmp.md`, "What the steps crate tests"): one chain run
//! through [`fb_steps::run`], from the run's own DF-RHF to the SA-CASSCF
//! and the step, on `fb-mcscf`'s `qd_nevpt2/h8_ring_sto3g_sa3_polished`
//! (SC- and PC-QD-NEVPT2 over a polished DF SA-CASSCF, cc-pVDZ-JKFIT and
//! the tree's basis JSON). The rest, the skew formaldehyde's at fixed and
//! dynamic weights and its frozen core, are `fb-mcscf`'s
//! `nevpt2_qd_device.rs`, over committed orbitals (#3606).
//!
//! **The bars, by analysis, one run** (`docs/nevpt2.md`, "The bars"):
//! - **The QD energies at 1e-7 hartree**: each is H_eff's eigenvalue, and
//!   H_eff's elements are NEVPT2's, linear in the reference's error. At
//!   `[casscf] conv_tol_grad = 1e-9` the orbitals and the CI are off the
//!   goldens' (polished to ‖g‖ < 1e-10) by ~1e-8 over the orbital
//!   Hessian's least eigenvalue, which moves an element by that times an
//!   O(0.1) derivative, ~1e-9, under the goldens' own 1e-7 agreement with
//!   the fitted reference.
//! - **The eigenvectors at 1e-6, component by magnitude**: first order in
//!   H_eff's error over the smallest gap of the ring's spectrum, 4.7e-3
//!   hartree, so ~2e-7 at the elements' ~1e-9. Their components are over
//!   the reference's roots, whose CI phases are each the solver's: a
//!   root's phase flips its row of H_eff's off-diagonal and so its
//!   components' signs off each vector's largest, and the goldens' phases
//!   are PySCF's. So a component is held by its magnitude, which no root's
//!   phase moves.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use fb_steps::{Config, Nevpt2Step, run};

/// A QD energy's bar, hartree.
const ENERGY_BAR: f64 = 1e-7;
/// An eigenvector component's bar.
const VECTOR_BAR: f64 = 1e-6;

/// `fb-mcscf`'s QD-NEVPT2 data.
fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data/qd_nevpt2")
}

/// The case `name` of `qd_nevpt2.json`.
fn case(name: &str) -> serde_json::Value {
    let text = std::fs::read_to_string(data().join("qd_nevpt2.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let cases = json["cases"].as_array().unwrap();
    (cases.iter().find(|c| c["name"] == name))
        .expect("the case")
        .clone()
}

/// The golden array `array` of case `name`, in Fortran order.
fn golden(name: &str, array: &str) -> Vec<f64> {
    let path = data().join(name).join(format!("{array}.npy"));
    fb_io::npy::read_npy(&path).unwrap().data
}

/// The config of case `name`: its geometry and basis, cc-pVDZ-JKFIT,
/// `[casscf]` over its frontier space and roots at its weights, at
/// `conv_tol_grad = 1e-9` (the module's bars), and `[nevpt2]
/// quasi_degenerate` at `contraction`.
// FULL CHAIN: the case's geometry has no committed run directory, and the
// SA-CASSCF it reads is the step's reference, which none holds.
fn config(name: &str, contraction: &str) -> Config {
    let c = case(name);
    let atoms: Vec<serde_json::Value> = (c["atoms_bohr"].as_array().unwrap().iter())
        .map(|a| serde_json::json!({"symbol": a[0], "coord": a[1]}))
        .collect();
    let reference = serde_json::json!({
        "name": name, "atoms": atoms, "charge": 0, "multiplicity": 1,
        "basis": c["basis"], "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config = common::reference_config(&reference, "qd_nevpt2_");
    let w: Vec<String> = (c["weights"].as_array().unwrap().iter())
        .map(ToString::to_string)
        .collect();
    let casscf = format!(
        "ncas = {}\nnelecas = {}\nnroots = {}\nweights = [{}]\nconv_tol = 1e-12\n\
         conv_tol_grad = 1e-9\nmax_cycle = 200\n",
        c["ncas"],
        c["nelecas"],
        c["nroots"],
        w.join(", ")
    );
    config.set_table("casscf", &casscf).unwrap();
    let nevpt2 = format!("contraction = \"{contraction}\"\nquasi_degenerate = true\n");
    config.set_table("nevpt2", &nevpt2).unwrap();
    config
}

/// Case `name` at `contraction`: its QD energies against the golden's
/// `eigenvalues` (PC's `pc_eigenvalues`) at [`ENERGY_BAR`] and its
/// eigenvectors at [`VECTOR_BAR`].
fn reaches_the_goldens(name: &str, contraction: &str) {
    let prefix = if contraction == "pc" { "pc_" } else { "" };
    let ran = run(config(name, contraction), Backing::Real).expect("the chain runs");
    let out = ran.plan.output(Nevpt2Step);
    let energies = out.qd_energies().expect("QD's energies");
    let want = golden(name, &format!("{prefix}eigenvalues"));
    for (k, (got, want)) in energies.iter().zip(&want).enumerate() {
        let miss = (got - want).abs();
        println!("{name} {contraction} state {k}: {got:.10} against {want:.10}, |d| {miss:.1e}");
        assert!(
            miss <= ENERGY_BAR,
            "{name} {contraction} state {k}: |d| = {miss:e}"
        );
    }
    let vectors = out.qd_vectors().expect("QD's vectors");
    let want = golden(name, &format!("{prefix}eigenvectors"));
    let miss = (vectors.iter().zip(&want))
        .map(|(g, w)| (g.abs() - w.abs()).abs())
        .fold(0.0, f64::max);
    println!("{name} {contraction} vectors: |d| {miss:.1e}");
    assert!(
        miss <= VECTOR_BAR,
        "{name} {contraction} vectors: |d| = {miss:e}"
    );
}

/// The H₈ ring's SA3 in STO-3G, SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_h8_rings_qd_energies_and_states_are_the_goldens() {
    for contraction in ["sc", "pc"] {
        reaches_the_goldens("h8_ring_sto3g_sa3_polished", contraction);
    }
}
