//! `[nevpt2]` on a card (tier 4), the step as a wrapper (`docs/step.md`,
//! "What the steps crate tests"): one chain run through [`fb_steps::run`],
//! from the run's own DF-RHF through `[casci]` to `fb-mcscf`'s
//! `nevpt2/n2_ccpvdz_cas44_df` (N₂ at 1.1 Å in cc-pVDZ, CAS(4,4) over its
//! DF-RHF; PySCF's SC and block2's PC over cc-pVDZ-JKFIT and the tree's
//! basis JSON), each class and the total against the goldens; and the
//! step's file's round trip over a `[casscf]` (`docs/step_files.md`, "The
//! round-trip tests"); and one chain run through `[casscf]` at an open
//! shell (#3710), the water cation's doublet's PC against `fb-mcscf`'s
//! `nevpt2/h2o_cation_ccpvdz_cas54`. The rest of the numerics, N₂ over its DF-CASSCF,
//! water's and formaldehyde's SC and PC and their frozen cores, are
//! `fb-mcscf`'s `nevpt2_device.rs`, over committed orbitals (#3606).
//!
//! **The bar, by analysis, one run** (`docs/nevpt2.md`, "The bars"):
//! **1e-7 hartree** a class and the total. NEVPT2 is linear in the
//! reference's error, in its CI and in its orbitals. Over a `[casci]`
//! the orbitals are the DF-RHF's: at `[scf] commutator_tolerance = 1e-11`
//! they are off the converged RHF's by that over the HOMO–LUMO gap, ~1e-11,
//! and the CI is solved to the CASCI's 1e-12 relative residual, so a class
//! moves by ~1e-12, the CASCI energy held to the golden's at the same 1e-8.
//!
//! **SC's Srs on N₂ is not a number at that bar.** N₂'s degenerate π
//! virtuals are split arbitrarily by the canonicalization (by `syevd`
//! over a Fock whose rounding moves from run to run), where the golden's
//! are split by irrep. PC is invariant to the split (each class's pencil
//! is congruent under it), and so is every SC class but Srs, which is
//! contracted per virtual pair: it moves with the split, 2.6e-8 to 7.4e-8
//! hartree over seven runs on an A6000. So SC's Srs and total are not
//! held.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use fb_steps::{CasciStep, CasscfStep, Config, Nevpt2Step, run};

/// A class energy's and a total's bar, hartree.
const BAR: f64 = 1e-7;
/// The CASCI energy's bar, hartree (`casscf_device.rs`'s).
const CASSCF_BAR: f64 = 1e-8;
/// The case over the DF-RHF's orbitals, through `[casci]`.
const CASCI_CASE: &str = "n2_ccpvdz_cas44_df";

/// `fb-mcscf`'s NEVPT2 data.
fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data/nevpt2")
}

/// The golden array `name` of the case.
fn golden(name: &str) -> Vec<f64> {
    let path = data().join(CASCI_CASE).join(format!("{name}.npy"));
    fb_io::npy::read_npy(&path).unwrap().data
}

/// The case's config: its geometry, cc-pVDZ and cc-pVDZ-JKFIT, the
/// frontier CAS(4,4) as `[casci]` over a DF-RHF at `commutator_tolerance
/// = 1e-11` (the module's "The bar"), and `[nevpt2]` at `contraction`.
// FULL CHAIN: the N2's SCF is this one push case's, under 0.1 s a run; a
// run directory's guard would set up and iterate it again, costing the
// push gate more than the load saves.
fn config(contraction: &str) -> Config {
    let text = std::fs::read_to_string(data().join("nevpt2_cases.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let case = &json["cases"][CASCI_CASE];
    assert_eq!(case["aux_basis"], "cc-pVDZ-JKFIT");
    assert_eq!(
        (case["ncore"].as_u64(), case["ncas"].as_u64()),
        (Some(5), Some(4))
    );
    let atoms: Vec<serde_json::Value> = (json["geometry_bohr"].as_array().unwrap().iter())
        .map(|a| serde_json::json!({"symbol": a[0], "coord": a[1]}))
        .collect();
    let reference = serde_json::json!({
        "name": "n2", "atoms": atoms, "charge": 0, "multiplicity": 1,
        "basis": "cc-pvdz", "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config = common::reference_config(&reference, "nevpt2_");
    let scf = "energy_tolerance = 1e-13\ncommutator_tolerance = 1e-11\nmax_iterations = 200\n";
    config.set_table("scf", scf).unwrap();
    config
        .set_table("casci", "ncas = 4\nnelecas = 4\n")
        .unwrap();
    let nevpt2 = format!("contraction = \"{contraction}\"\n");
    config.set_table("nevpt2", &nevpt2).unwrap();
    config
}

/// The case at `contraction` against `classes` and `total`, the goldens'
/// arrays, every class but `skip` (the module doc's Srs), and the total
/// and the step's energy where none is skipped; the CASCI's energy the
/// golden's at [`CASSCF_BAR`].
fn reaches_the_goldens(contraction: &str, (classes, total): (&str, &str), skip: Option<usize>) {
    let ran = run(config(contraction), Backing::Real).expect("the chain runs");
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(data().join("nevpt2_cases.json")).unwrap())
            .unwrap();
    let e_casci = reference["cases"][CASCI_CASE]["e_casci"].as_f64().unwrap();
    let got = ran.plan.output(CasciStep).energies()[0];
    let miss = (got - e_casci).abs();
    println!("{CASCI_CASE}: E_reference {got:.12}, |dE| {miss:.1e}");
    assert!(
        miss <= CASSCF_BAR,
        "{CASCI_CASE}'s reference: |dE| = {miss:e}"
    );
    let out = ran.plan.output(Nevpt2Step);
    let (want, got) = (golden(classes), out.class_energies(0));
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        let miss = (g - w).abs();
        println!("{contraction} class {k}: {g:.12} against {w:.12}, |d| {miss:.1e}");
        if skip != Some(k) {
            assert!(miss <= BAR, "{contraction} class {k}: |d| = {miss:e}");
        }
    }
    let total = golden(total)[0];
    let miss = (out.correlation_energies()[0] - total).abs();
    println!("{contraction} total: |d| {miss:.1e}");
    if skip.is_none() {
        assert!(miss <= BAR, "{contraction} total: |d| = {miss:e}");
        let energy = out.energies()[0];
        assert!((energy - e_casci - total).abs() <= BAR + CASSCF_BAR);
    }
}

/// Over a `[casci]` of the run's DF-RHF: SC's class energies, every one but
/// Srs, which the split of N₂'s degenerate π virtuals moves (the module
/// doc's), and PC's every class and total.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn over_the_casci_sc_is_pyscfs_and_pc_block2s() {
    reaches_the_goldens("sc", ("class_energies", "e_nevpt2_total"), Some(5));
    reaches_the_goldens("pc", ("pc_class_energies", "e_pc_total"), None);
}

/// `fb-mcscf`'s open-shell case, the water cation's doublet.
const OPEN_SHELL_CASE: &str = "h2o_cation_ccpvdz_cas54";

/// An open shell through `[casscf]` (#3710): the water cation's doublet,
/// the run's own DF-ROHF to the frontier CAS(5,4)'s DF-CASSCF at
/// `conv_tol_grad = 1e-9` (`fb-mcscf`'s `nevpt2_device.rs`' bar
/// analysis) and `[nevpt2]` at its defaults, the state-specific PC, every
/// class and the total against `nevpt2_open_shell.json`'s golden at
/// [`BAR`], the CASSCF energy at [`CASSCF_BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the open shell's ROHF and CASSCF are this one push case's;
// a run directory's guard would set up and iterate them again, costing the
// push gate about what the load saves.
/// Slow (#4103): `fb-mcscf`'s `the_doublets_sc_and_pc_are_pyscfs_and_block2s` is its fast representative.
fn an_open_shells_pc_over_the_casscf_is_block2s() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let text = std::fs::read_to_string(data().join("nevpt2_open_shell.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let case = &json["cases"][OPEN_SHELL_CASE];
    assert_eq!(case["aux_basis"], "cc-pVDZ-JKFIT");
    let atoms: Vec<serde_json::Value> = (case["geometry_bohr"].as_array().unwrap().iter())
        .map(|a| serde_json::json!({"symbol": a[0], "coord": a[1]}))
        .collect();
    let reference = serde_json::json!({
        "name": "water_cation", "atoms": atoms, "charge": 1, "multiplicity": 2,
        "basis": "cc-pvdz", "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config = common::reference_config(&reference, "nevpt2_open_shell_");
    let scf = "energy_tolerance = 1e-13\ncommutator_tolerance = 1e-11\nmax_iterations = 200\n";
    config.set_table("scf", scf).unwrap();
    let casscf = "ncas = 4\nnelecas = 5\nconv_tol = 1e-12\nconv_tol_grad = 1e-9\n";
    config.set_table("casscf", casscf).unwrap();
    config.set_table("nevpt2", "").unwrap();
    let ran = run(config, Backing::Real).expect("the chain runs");
    let e_casscf = case["e_casci"].as_f64().unwrap();
    let got = ran.plan.output(CasscfStep).energy();
    let miss = (got - e_casscf).abs();
    println!("{OPEN_SHELL_CASE}: E_CASSCF {got:.12}, |dE| {miss:.1e}");
    assert!(miss <= CASSCF_BAR, "the CASSCF: |dE| = {miss:e}");
    let out = ran.plan.output(Nevpt2Step);
    let dir = data().join(OPEN_SHELL_CASE);
    let golden = |name: &str| {
        fb_io::npy::read_npy(&dir.join(format!("{name}.npy")))
            .unwrap()
            .data
    };
    for (k, (g, w)) in (out.class_energies(0).iter())
        .zip(&golden("pc_class_energies"))
        .enumerate()
    {
        let miss = (g - w).abs();
        println!("pc class {k}: {g:.12} against {w:.12}, |d| {miss:.1e}");
        assert!(miss <= BAR, "pc class {k}: |d| = {miss:e}");
    }
    let total = golden("e_pc_total")[0];
    let miss = (out.correlation_energies()[0] - total).abs();
    println!("pc total: |d| {miss:.1e}");
    assert!(miss <= BAR, "pc total: |d| = {miss:e}");
}

/// `nevpt2.json` through [`common::round_trip`] on water's CAS(4,4):
/// the loading run's energies the writing run's, bitwise, since the
/// record holds each in its shortest round-trip form.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, its first run writing what the second reads.
fn nevpt2_json_round_trips() {
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                [casscf]\nncas = 4\nnelecas = 4\nactive = [2, 3, 5, 6]\n\
                [nevpt2]\ncontraction = \"sc\"\n";
    let (ran, loaded) =
        common::round_trip::<Nevpt2Step>(text, Backing::Real, "nevpt2", &["nevpt2.json"]);
    let (a, b) = (ran.plan.output(Nevpt2Step), loaded.plan.output(Nevpt2Step));
    assert_eq!(a.energies(), b.energies());
    assert_eq!(a.norms(0), b.norms(0));
    assert_eq!(a.class_energies(0), b.class_energies(0));
}
