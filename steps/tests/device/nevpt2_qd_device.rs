//! `[nevpt2] quasi_degenerate` on a card (tier 4), the step as a wrapper
//! (`docs/step.md`, "What the steps crate tests"): one run through
//! [`fb_steps::run`], the DF-RHF and the SA-CASSCF loaded from the run
//! directory `h8_ring_sto3g_sa3` (`common::loaded`), on `fb-mcscf`'s
//! `qd_nevpt2/h8_ring_sto3g_sa3_polished`, the same ring (SC- and
//! PC-QD-NEVPT2 over a polished DF SA-CASSCF, cc-pVDZ-JKFIT and the
//! tree's basis JSON). The rest, the skew formaldehyde's at fixed and
//! dynamic weights and its frozen core, are `fb-mcscf`'s
//! `nevpt2_qd_device.rs`, over committed orbitals (#3606).
//!
//! **The bars, by analysis, one run** (`docs/nevpt2.md`, "The bars"):
//! - **The QD energies at 1e-7 hartree**: each is H_eff's eigenvalue, and
//!   H_eff's elements are NEVPT2's, linear in the reference's error. At
//!   `[casscf] conv_tol_grad = 1e-9`, which the loaded CASSCF's 1e-10
//!   meets, the orbitals and the CI are off the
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

/// The config of case `name` over the run directory `fixture`, its
/// geometry and sets (`common::loaded`, the SCF and the CASSCF loaded):
/// `[casscf]` over its frontier space and roots at its weights, at
/// `conv_tol_grad = 1e-9` (the module's bars), and `[nevpt2]
/// quasi_degenerate` at `contraction`.
fn config((name, fixture): (&str, &str), contraction: &str) -> Config {
    let c = case(name);
    let w: Vec<String> = (c["weights"].as_array().unwrap().iter())
        .map(ToString::to_string)
        .collect();
    let tables = format!(
        "[casscf]\nncas = {}\nnelecas = {}\nnroots = {}\nweights = [{}]\nconv_tol = 1e-12\n\
         conv_tol_grad = 1e-9\nmax_cycle = 200\n\
         [nevpt2]\ncontraction = \"{contraction}\"\nquasi_degenerate = true\n",
        c["ncas"],
        c["nelecas"],
        c["nroots"],
        w.join(", ")
    );
    common::loaded(fixture, &tables)
}

/// Case `name` at `contraction`: its QD energies against the golden's
/// `eigenvalues` (PC's `pc_eigenvalues`) at [`ENERGY_BAR`] and its
/// eigenvectors at [`VECTOR_BAR`].
fn reaches_the_goldens((name, fixture): (&str, &str), contraction: &str) {
    let prefix = if contraction == "pc" { "pc_" } else { "" };
    let ran = run(config((name, fixture), contraction), Backing::Real).expect("the chain runs");
    assert!(
        ran.loaded("scf") && ran.loaded("casscf"),
        "the SCF and the CASSCF loaded"
    );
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
        let case = ("h8_ring_sto3g_sa3_polished", "h8_ring_sto3g_sa3");
        reaches_the_goldens(case, contraction);
    }
}
