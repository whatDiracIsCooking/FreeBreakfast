//! Open-shell NEVPT2 from an SCF's orbitals (tier 4, #3710):
//! `fb_mcscf::nevpt2::state` over a DF-CASSCF converged in the test from
//! the tree's own DF-ROHF (`scf.json`'s rows, no SCF in the plan;
//! `nevpt2_reference/`), at N_α ≠ N_β, so F^I's J/K pass over the
//! spin-summed γ, F^A, the canonicalization and the RDMs from the CI
//! vectors are the open shell's. Each against #3275's goldens, PySCF's SC
//! and block2's PC over cc-pVDZ-JKFIT and the tree's basis JSON:
//!
//! - `nevpt2/nevpt2_open_shell.json`'s state-specific
//!   `h2o_cation_ccpvdz_cas54` (the water cation's doublet, CAS(5,4)) from
//!   `water_cation_ccpvdz`, and `ch2_triplet_ccpvdz_cas65` (methylene's
//!   triplet, CAS(6,5)) from `ch2_ccpvdz`: SC and PC, every class and the
//!   total.
//! - `qd_nevpt2/qd_nevpt2_open_shell.json`'s SA-3 `h2o_skew_cation_sto3g_sa3`
//!   from `water_cation_skew_sto3g` and `ch2_triplet_sto3g_sa3` from
//!   `ch2_sto3g`: SC's and PC's QD energies and eigenvectors.
//!
//! Each space is the row's frontier one, as the goldens' are.
//!
//! **The bars, by analysis, one run** (`docs/nevpt2.md`, "The bars"),
//! the closed shells' unchanged, for the same reasons as
//! `nevpt2_device.rs`' and `nevpt2_qd_device.rs`': **1e-7 hartree** a
//! class, a total and a QD energy, NEVPT2 linear in the reference's
//! error, its orbitals within ~1e-8 of the goldens' polished ones at
//! `conv_tol_grad = 1e-9`; the eigenvectors **1e-6** a component by
//! magnitude, first order in H_eff's error (~1e-9) over these spectra's
//! smallest gap (2.4e-2 hartree, the triplet's PC), each root's CI phase
//! the solver's; and each root's CASSCF energy the golden's at 1e-8,
//! `casscf_device.rs`' bar.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

mod common;
mod nevpt2_reference;

use nevpt2_reference::{Ask, Reference, System, Variant, json, npy};

/// A class energy's, a total's and a QD energy's bar, hartree.
const BAR: f64 = 1e-7;
/// A QD eigenvector's component, by magnitude.
const VECTOR_BAR: f64 = 1e-6;
/// The reference's energy against the golden's, hartree.
const CASSCF_BAR: f64 = 1e-8;
/// SC and PC, unfrozen.
const BOTH: [Variant; 2] = [
    Variant {
        pc: false,
        frozen: 0,
    },
    Variant {
        pc: true,
        frozen: 0,
    },
];

/// `nevpt2_open_shell.json`'s case `name` over `scf.json`'s row `row`:
/// its CASSCF energy, then SC's and PC's classes and totals against the
/// goldens at [`BAR`].
fn state_specific(name: &str, row: &str) {
    let doc = json("nevpt2/nevpt2_open_shell.json");
    let case = &doc["cases"][name];
    let size = |key: &str| case[key].as_u64().unwrap() as usize;
    let nelecas = (case["nelecas"].as_array().unwrap().iter())
        .map(|n| n.as_u64().unwrap() as usize)
        .sum();
    let system = System::scf(row, (size("ncas"), nelecas));
    let answer = nevpt2_reference::run(Ask {
        system,
        reference: Reference::Casscf {
            roots: 1,
            weights: vec![1.0],
            beta: None,
        },
        variants: BOTH.to_vec(),
        qd: false,
    });
    let want = case["e_casci"].as_f64().unwrap();
    let miss = (answer.energies[0] - want).abs();
    println!(
        "{name}: E_CASSCF {:.12}, |dE| {miss:.1e}",
        answer.energies[0]
    );
    assert!(miss <= CASSCF_BAR, "{name}'s CASSCF: |dE| = {miss:e}");
    let dir = format!("nevpt2/{name}");
    for (got, (contraction, classes, total)) in answer.got.iter().zip([
        ("sc", "class_energies", "e_nevpt2_total"),
        ("pc", "pc_class_energies", "e_pc_total"),
    ]) {
        let want = npy(&dir, classes);
        for (k, (g, w)) in got.classes[..8].iter().zip(&want).enumerate() {
            let miss = (g - w).abs();
            println!("{name} {contraction} class {k}: {g:.12} against {w:.12}, |d| {miss:.1e}");
            assert!(
                miss <= BAR,
                "{name} {contraction} class {k}: |d| = {miss:e}"
            );
        }
        let want = npy(&dir, total)[0];
        let miss = (got.correlation[0] - want).abs();
        println!("{name} {contraction} total: |d| {miss:.1e}");
        assert!(miss <= BAR, "{name} {contraction} total: |d| = {miss:e}");
    }
}

/// The water cation's doublet, CAS(5,4) in cc-pVDZ: SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_sc_and_pc_are_pyscfs_and_block2s() {
    state_specific("h2o_cation_ccpvdz_cas54", "water_cation_ccpvdz");
}

/// Methylene's triplet, CAS(6,5) in cc-pVDZ: SC and PC.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_triplets_sc_and_pc_are_pyscfs_and_block2s() {
    state_specific("ch2_triplet_ccpvdz_cas65", "ch2_ccpvdz");
}

/// `qd_nevpt2_open_shell.json`'s case `name` over `scf.json`'s row `row`:
/// its SA-CASSCF's roots at 1e-8, then SC's and PC's QD energies at
/// [`BAR`] and eigenvectors by magnitude at [`VECTOR_BAR`].
fn quasi_degenerate(name: &str, row: &str) {
    let doc = json("qd_nevpt2/qd_nevpt2_open_shell.json");
    let case = (doc["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .expect("the case");
    let size = |key: &str| case[key].as_u64().unwrap() as usize;
    let floats = |key: &str| -> Vec<f64> {
        (case[key].as_array().unwrap().iter())
            .map(|w| w.as_f64().unwrap())
            .collect()
    };
    let answer = nevpt2_reference::run(Ask {
        system: System::scf(row, (size("ncas"), size("nelecas"))),
        reference: Reference::Casscf {
            roots: size("nroots"),
            weights: floats("weights"),
            beta: None,
        },
        variants: BOTH.to_vec(),
        qd: true,
    });
    for (r, want) in floats("casscf_energies").iter().enumerate() {
        let miss = (answer.energies[r] - want).abs();
        println!("{name} root {r}: |dE| {miss:.1e}");
        assert!(
            miss <= CASSCF_BAR,
            "{name}'s CASSCF root {r}: |dE| = {miss:e}"
        );
    }
    let dir = format!("qd_nevpt2/{name}");
    for (got, (contraction, prefix)) in answer.got.iter().zip([("sc", ""), ("pc", "pc_")]) {
        let (energies, vectors) = got.qd.as_ref().expect("QD's spectrum");
        let want = npy(&dir, &format!("{prefix}eigenvalues"));
        for (k, (g, w)) in energies.iter().zip(&want).enumerate() {
            let miss = (g - w).abs();
            println!("{name} {contraction} state {k}: {g:.10} against {w:.10}, |d| {miss:.1e}");
            assert!(
                miss <= BAR,
                "{name} {contraction} state {k}: |d| = {miss:e}"
            );
        }
        let want = npy(&dir, &format!("{prefix}eigenvectors"));
        assert_eq!(vectors.len(), want.len(), "{name}: n² components");
        let miss = (vectors.iter().zip(&want))
            .map(|(g, w)| (g.abs() - w.abs()).abs())
            .fold(0.0, f64::max);
        println!("{name} {contraction} vectors: |d| {miss:.1e}");
        assert!(
            miss <= VECTOR_BAR,
            "{name} {contraction} vectors: |d| = {miss:e}"
        );
    }
}

/// The skew water cation's SA-3 doublets in STO-3G: SC's and PC's QD.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_qd_energies_and_states_are_the_goldens() {
    quasi_degenerate("h2o_skew_cation_sto3g_sa3", "water_cation_skew_sto3g");
}

/// Methylene's SA-3 triplets in STO-3G: SC's and PC's QD.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_triplets_qd_energies_and_states_are_the_goldens() {
    quasi_degenerate("ch2_triplet_sto3g_sa3", "ch2_sto3g");
}
