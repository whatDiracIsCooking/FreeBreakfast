//! `[nevpt2]` on a card (tier 4): `fb-mcscf`'s
//! `nevpt2/n2_ccpvdz_cas44_casscf_df` (N₂ at 1.1 Å in cc-pVDZ, CAS(4,4)
//! over its DF-CASSCF, PySCF's SC and block2's PC over cc-pVDZ-JKFIT and
//! the tree's basis JSON) through [`fb_steps::run`], the chain from the
//! run's own DF-RHF to the CASSCF and the step, SC and PC, each class and
//! the total against the goldens; and the step's file's round trip
//! (`docs/step_files.md`, "The round-trip tests").
//!
//! **The bar, by analysis, one run** (`docs/nevpt2.md`, "The bars"):
//! **1e-7 hartree** a class and the total. NEVPT2 is linear in the
//! reference's error, in its CI and in its orbitals, where the CASSCF
//! energy is quadratic: at `[casscf] conv_tol_grad = 1e-9` the orbitals
//! are off the golden's (polished to ‖g‖ < 1e-10) by about ‖g‖ over the
//! orbital Hessian's least eigenvalue, ~1e-8 here, and the CI, solved to
//! a residual scaled to it, by as little; each moves a class energy by
//! that times an O(0.1) derivative, ~1e-9, under the goldens' own 1e-7
//! agreement with the fitted reference. The CASSCF energy itself is held
//! to the golden's at 1e-8, `casscf_device.rs`'s bar.
//!
//! **SC's Srs on N₂ is not a number at that bar.** N₂'s degenerate π
//! virtuals are split arbitrarily by the canonicalization (by `syevd`
//! over a Fock whose rounding moves from run to run), where the golden's
//! are split by irrep. PC is invariant to the split (each class's pencil
//! is congruent under it), and so is every SC class but Srs, which is
//! contracted per virtual pair: it moves with the split, 2.6e-8 to 7.4e-8
//! hartree over seven runs on an A6000, with the irrep split at the end of
//! its range. So on N₂ SC's Srs and total are not held, and SC is held
//! whole, every class and the total at 1e-7, on water
//! (`nevpt2_df_frozen_core.json`'s `h2o_ccpvdz` at `frozen_core` 0: C₂ᵥ,
//! no degenerate orbital), PC beside it.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

mod common;

use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, Nevpt2Step, run};

/// A class energy's and a total's bar, hartree.
const BAR: f64 = 1e-7;
/// The CASSCF energy's bar, hartree (`casscf_device.rs`'s).
const CASSCF_BAR: f64 = 1e-8;
/// The case.
const CASE: &str = "n2_ccpvdz_cas44_casscf_df";

/// `fb-mcscf`'s NEVPT2 data.
fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data/nevpt2")
}

/// The golden array `name` of the case.
fn golden(name: &str) -> Vec<f64> {
    let path = data().join(CASE).join(format!("{name}.npy"));
    fb_io::npy::read_npy(&path).unwrap().data
}

/// The case's config: its geometry, cc-pVDZ and cc-pVDZ-JKFIT, `[casscf]`
/// over the frontier CAS(4,4) at `conv_tol_grad = 1e-9`, and `[nevpt2]`
/// at `contraction`.
// FULL CHAIN: the case's N2 has no committed run directory, and the
// CASSCF it reads is the step's reference, which none holds.
fn config(contraction: &str) -> Config {
    let text = std::fs::read_to_string(data().join("nevpt2_cases.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let case = &json["cases"][CASE];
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
    let casscf = "ncas = 4\nnelecas = 4\nconv_tol = 1e-12\nconv_tol_grad = 1e-9\nmax_cycle = 100\n";
    config.set_table("casscf", casscf).unwrap();
    let nevpt2 = format!("contraction = \"{contraction}\"\n");
    config.set_table("nevpt2", &nevpt2).unwrap();
    config
}

/// The case at `contraction` against `classes` and `total`, the goldens'
/// arrays, every class but `skip` (the module doc's Srs), and the total
/// where none is skipped.
fn reaches_the_goldens(contraction: &str, classes: &str, total: &str, skip: Option<usize>) {
    let ran = run(config(contraction), Backing::Real).expect("the chain runs");
    let casscf = ran.plan.output(CasscfStep);
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(data().join("nevpt2_cases.json")).unwrap())
            .unwrap();
    let e_casscf = reference["cases"][CASE]["e_casci"].as_f64().unwrap();
    let miss = (casscf.energies()[0] - e_casscf).abs();
    println!(
        "{CASE}: E_CASSCF {:.12}, |dE| {miss:.1e}",
        casscf.energies()[0]
    );
    assert!(miss <= CASSCF_BAR, "the CASSCF: |dE| = {miss:e}");
    drop(casscf);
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
        assert!((energy - e_casscf - total).abs() <= BAR + CASSCF_BAR);
    }
}

/// SC: PySCF's class energies, every one but Srs (the module doc's).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn sc_over_the_casscf_is_pyscfs() {
    reaches_the_goldens("sc", "class_energies", "e_nevpt2_total", Some(5));
}

/// PC: block2's eight class energies and total.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pc_over_the_casscf_is_block2s() {
    reaches_the_goldens("pc", "pc_class_energies", "e_pc_total", None);
}

/// Water's SC and PC, every class and the total against
/// `nevpt2_df_frozen_core.json`'s `h2o_ccpvdz` at `frozen_core` 0, from
/// a config over `casscf_df.json`'s geometry and space; its CASSCF energy
/// the document's at 1e-8.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the case's geometry has no committed run directory, and the
// CASSCF it reads is the step's reference, which none holds.
fn water_sc_and_pc_are_pyscfs_and_block2s() {
    let read = |path: PathBuf| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    };
    let frozen = read(data().join("nevpt2_df_frozen_core.json"));
    let want = (frozen["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == "h2o_ccpvdz")
        .expect("water");
    let variant = &want["variants"][0];
    assert_eq!(variant["frozen_core"], 0);
    let root = &variant["roots"][0];
    let geometry = read(data().join("../casscf_df.json"));
    let mut case = (geometry["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == "h2o_ccpvdz")
        .expect("water's geometry")
        .clone();
    case["aux_basis"] = "cc-pvdz-jkfit".into();
    case["multiplicity"] = 1.into();
    let active: Vec<String> = (case["active"].as_array().unwrap().iter())
        .map(ToString::to_string)
        .collect();
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    for (contraction, classes, key) in [
        ("sc", "classes", "e_corr"),
        ("pc", "pc_class_energies", "e_pc_total"),
    ] {
        let mut config = common::reference_config(&case, "nevpt2_");
        let casscf = format!(
            "ncas = 4\nnelecas = 4\nactive = [{}]\nconv_tol = 1e-12\nconv_tol_grad = 1e-9\n",
            active.join(", ")
        );
        config.set_table("casscf", &casscf).unwrap();
        let nevpt2 = format!("contraction = \"{contraction}\"\n");
        config.set_table("nevpt2", &nevpt2).unwrap();
        let ran = run(config, Backing::Real).expect("the chain runs");
        let e_casscf = ran.plan.output(CasscfStep).energies()[0];
        let miss = (e_casscf - number(&want["casscf_energies"][0])).abs();
        assert!(miss <= CASSCF_BAR, "water's CASSCF: |dE| = {miss:e}");
        let out = ran.plan.output(Nevpt2Step);
        let classes = root[classes].as_array().unwrap();
        for (k, (got, class)) in out.class_energies(0).iter().zip(classes).enumerate() {
            let miss = (got - number(&class["energy"])).abs();
            println!("water {contraction} {}: |d| {miss:.1e}", class["name"]);
            assert!(miss <= BAR, "water {contraction} class {k}: |d| = {miss:e}");
        }
        let miss = (out.correlation_energies()[0] - number(&root[key])).abs();
        println!("water {contraction} total: |d| {miss:.1e}");
        assert!(miss <= BAR, "water {contraction} total: |d| = {miss:e}");
    }
}

/// `nevpt2.json` through [`common::round_trip`] on water's CAS(4,4):
/// the loading run's energies the writing run's, bitwise, since the
/// record holds each in its shortest round-trip form.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the committed run directories hold the SCF alone, and the
// step reads the CASSCF's solution, which none holds.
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
