//! `[nevpt2] quasi_degenerate` on a card (tier 4): `fb-mcscf`'s
//! `qd_nevpt2/` cases (SC- and PC-QD-NEVPT2 over polished DF SA-CASSCFs,
//! cc-pVDZ-JKFIT and the tree's basis JSON) through [`fb_steps::run`], the
//! chain from the run's own DF-RHF to the SA-CASSCF and the step.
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
//!   H_eff's error over the smallest gap of these cases' spectra, 4.7e-3
//!   hartree on the H₈ ring, so ~2e-7 at the elements' ~1e-9. Their
//!   components are over the reference's roots, whose CI phases are each
//!   the solver's: a root's phase flips its row of H_eff's off-diagonal
//!   and so its components' signs off each vector's largest, and the
//!   goldens' phases are PySCF's. So a component is held by its magnitude,
//!   which no root's phase moves.
//! - **The converged dynamic weights at 1e-8**, the CASSCF's own loop
//!   tolerance on them.
//! - **The diagonal's Sr and Srs under a frozen core at 1e-12**, against
//!   the run unfrozen over the same CASSCF, loaded: they carry no core
//!   index, so freezing changes none of their arithmetic.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

mod common;

use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, Nevpt2Step, run};

/// A QD energy's bar, hartree.
const ENERGY_BAR: f64 = 1e-7;
/// An eigenvector component's bar.
const VECTOR_BAR: f64 = 1e-6;
/// The converged weights' bar.
const WEIGHTS_BAR: f64 = 1e-8;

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
/// `[casscf]` over its frontier space and roots at its weights, or at
/// `dynamic_weights_beta` where it has one, at `conv_tol_grad = 1e-9` (the
/// module's bars), and `[nevpt2] quasi_degenerate` at `contraction` and
/// `frozen`; writing into `output`, with `input` the CASSCF loaded from
/// it.
// FULL CHAIN: the cases' geometries have no committed run directory, and
// the SA-CASSCF they read is the step's reference, which none holds.
fn config(
    name: &str,
    (contraction, frozen): (&str, &str),
    (input, output): (Option<&Path>, Option<&Path>),
) -> Config {
    let c = case(name);
    let atoms: Vec<serde_json::Value> = (c["atoms_bohr"].as_array().unwrap().iter())
        .map(|a| serde_json::json!({"symbol": a[0], "coord": a[1]}))
        .collect();
    let reference = serde_json::json!({
        "name": name, "atoms": atoms, "charge": 0, "multiplicity": 1,
        "basis": c["basis"], "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config = common::reference_config(&reference, "qd_nevpt2_");
    let weights = match c["dynamic_weights_beta"].as_f64() {
        Some(beta) => format!("dynamic_weights_beta = {beta}\n"),
        None => {
            let w: Vec<String> = (c["weights"].as_array().unwrap().iter())
                .map(ToString::to_string)
                .collect();
            format!("weights = [{}]\n", w.join(", "))
        }
    };
    let casscf = format!(
        "ncas = {}\nnelecas = {}\nnroots = {}\n{weights}conv_tol = 1e-12\n\
         conv_tol_grad = 1e-9\nmax_cycle = 200\nload = {}\n",
        c["ncas"],
        c["nelecas"],
        c["nroots"],
        input.is_some()
    );
    config.set_table("casscf", &casscf).unwrap();
    let nevpt2 = format!(
        "contraction = \"{contraction}\"\nquasi_degenerate = true\nfrozen_core = {frozen}\n"
    );
    config.set_table("nevpt2", &nevpt2).unwrap();
    config.input = input.map(Path::to_path_buf);
    config.output = output.map(Path::to_path_buf);
    config
}

/// Case `name` at `contraction`: its QD energies against the golden's
/// `eigenvalues` (PC's `pc_eigenvalues`) at [`ENERGY_BAR`] and its
/// eigenvectors at [`VECTOR_BAR`]; of a dynamically weighted case, the
/// converged weights against its `weights` at [`WEIGHTS_BAR`].
fn reaches_the_goldens(name: &str, contraction: &str) {
    let prefix = if contraction == "pc" { "pc_" } else { "" };
    let ran = run(
        config(name, (contraction, "false"), (None, None)),
        Backing::Real,
    )
    .expect("the chain runs");
    let c = case(name);
    let casscf = ran.plan.output(CasscfStep);
    if c["dynamic_weights_beta"].is_number() {
        for (got, want) in casscf
            .weights()
            .iter()
            .zip(c["weights"].as_array().unwrap())
        {
            let miss = (got - want.as_f64().unwrap()).abs();
            assert!(miss <= WEIGHTS_BAR, "{name}: a weight off by {miss:e}");
        }
    }
    drop(casscf);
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

/// The skew formaldehyde's SA3 in cc-pVDZ, SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_formaldehydes_qd_energies_and_states_are_the_goldens() {
    for contraction in ["sc", "pc"] {
        reaches_the_goldens("h2co_skew_ccpvdz_sa3", contraction);
    }
}

/// The skew formaldehyde's SA3 at `dynamic_weights_beta = 3`: its weights
/// and its QD energies and states, SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_dynamically_weighted_qd_energies_and_states_are_the_goldens() {
    for contraction in ["sc", "pc"] {
        reaches_the_goldens("h2co_skew_ccpvdz_sa3_dw", contraction);
    }
}

/// The skew formaldehyde's SA3 with its chemical core frozen: each root's
/// diagonal Sr and Srs the unfrozen run's at 1e-12 over the same CASSCF,
/// loaded, SC and PC; the run reports the two 1s frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_frozen_core_leaves_the_diagonals_sr_and_srs() {
    let name = "h2co_skew_ccpvdz_sa3";
    for contraction in ["sc", "pc"] {
        let base = common::fresh_output(&format!("qd_nevpt2_frozen_{contraction}"));
        let unfrozen = base.join("false");
        let first = config(name, (contraction, "false"), (None, Some(&unfrozen)));
        let first = run(first, Backing::Real).expect("the unfrozen run");
        let frozen = config(
            name,
            (contraction, "true"),
            (Some(&unfrozen), Some(&base.join("true"))),
        );
        let frozen = run(frozen, Backing::Real).expect("the frozen run");
        let (a, b) = (
            first.plan.output(Nevpt2Step),
            frozen.plan.output(Nevpt2Step),
        );
        assert_eq!(b.frozen_core(), 2, "H₂CO's two 1s");
        for r in 0..3 {
            // Sr and Srs, Class::ALL's 0 and 5.
            for k in [0, 5] {
                let miss = (a.class_energies(r)[k] - b.class_energies(r)[k]).abs();
                println!("{contraction} root {r} class {k}: |d| {miss:.1e}");
                assert!(
                    miss <= 1e-12,
                    "{contraction} root {r} class {k}: |d| = {miss:e}"
                );
            }
        }
    }
}
