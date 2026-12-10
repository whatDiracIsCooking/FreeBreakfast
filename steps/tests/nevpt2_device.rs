//! `[nevpt2]` on a card (tier 4): `fb-mcscf`'s
//! `nevpt2/n2_ccpvdz_cas44_casscf_df` (N₂ at 1.1 Å in cc-pVDZ, CAS(4,4)
//! over its DF-CASSCF, and `n2_ccpvdz_cas44_df`, over its DF-RHF through
//! `[casci]`, PySCF's SC and block2's PC over cc-pVDZ-JKFIT and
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
//! to the golden's at 1e-8, `casscf_device.rs`'s bar. Over a `[casci]`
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
use fb_steps::{CasciStep, CasscfStep, Config, Nevpt2Step, run};

/// A class energy's and a total's bar, hartree.
const BAR: f64 = 1e-7;
/// The CASSCF energy's bar, hartree (`casscf_device.rs`'s).
const CASSCF_BAR: f64 = 1e-8;
/// The case.
const CASE: &str = "n2_ccpvdz_cas44_casscf_df";
/// The case over the DF-RHF's orbitals, through `[casci]`.
const CASCI_CASE: &str = "n2_ccpvdz_cas44_df";

/// `fb-mcscf`'s NEVPT2 data.
fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data/nevpt2")
}

/// The golden array `name` of the case.
fn golden(case: &str, name: &str) -> Vec<f64> {
    let path = data().join(case).join(format!("{name}.npy"));
    fb_io::npy::read_npy(&path).unwrap().data
}

/// Case `name`'s config: its geometry, cc-pVDZ and cc-pVDZ-JKFIT, the
/// frontier CAS(4,4) as `[casscf]` at `conv_tol_grad = 1e-9`, or for
/// [`CASCI_CASE`] as `[casci]` over a DF-RHF at `commutator_tolerance =
/// 1e-11` (the module's "The bar"), and `[nevpt2]` at `contraction`.
// FULL CHAIN: the case's N2 has no committed run directory, and the
// CASSCF or CASCI it reads is the step's reference, which none holds.
fn config(name: &str, contraction: &str) -> Config {
    let text = std::fs::read_to_string(data().join("nevpt2_cases.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let case = &json["cases"][name];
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
    if name == CASCI_CASE {
        let scf = "energy_tolerance = 1e-13\ncommutator_tolerance = 1e-11\nmax_iterations = 200\n";
        config.set_table("scf", scf).unwrap();
        config
            .set_table("casci", "ncas = 4\nnelecas = 4\n")
            .unwrap();
    } else {
        let casscf =
            "ncas = 4\nnelecas = 4\nconv_tol = 1e-12\nconv_tol_grad = 1e-9\nmax_cycle = 100\n";
        config.set_table("casscf", casscf).unwrap();
    }
    let nevpt2 = format!("contraction = \"{contraction}\"\n");
    config.set_table("nevpt2", &nevpt2).unwrap();
    config
}

/// Case `name` at `contraction` against `classes` and `total`, the
/// goldens' arrays, every class but `skip` (the module doc's Srs), and the
/// total where none is skipped; its reference's energy, the CASSCF's or
/// the CASCI's, the golden's at [`CASSCF_BAR`].
fn reaches_the_goldens(
    name: &str,
    contraction: &str,
    (classes, total): (&str, &str),
    skip: Option<usize>,
) {
    let ran = run(config(name, contraction), Backing::Real).expect("the chain runs");
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(data().join("nevpt2_cases.json")).unwrap())
            .unwrap();
    let e_casscf = reference["cases"][name]["e_casci"].as_f64().unwrap();
    let got = match name {
        CASCI_CASE => ran.plan.output(CasciStep).energies()[0],
        _ => ran.plan.output(CasscfStep).energies()[0],
    };
    let miss = (got - e_casscf).abs();
    println!("{name}: E_reference {got:.12}, |dE| {miss:.1e}");
    assert!(miss <= CASSCF_BAR, "{name}'s reference: |dE| = {miss:e}");
    let out = ran.plan.output(Nevpt2Step);
    let (want, got) = (golden(name, classes), out.class_energies(0));
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        let miss = (g - w).abs();
        println!("{contraction} class {k}: {g:.12} against {w:.12}, |d| {miss:.1e}");
        if skip != Some(k) {
            assert!(miss <= BAR, "{contraction} class {k}: |d| = {miss:e}");
        }
    }
    let total = golden(name, total)[0];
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
    let goldens = ("class_energies", "e_nevpt2_total");
    reaches_the_goldens(CASE, "sc", goldens, Some(5));
}

/// PC: block2's eight class energies and total.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn pc_over_the_casscf_is_block2s() {
    reaches_the_goldens(CASE, "pc", ("pc_class_energies", "e_pc_total"), None);
}

/// Over a `[casci]` of the run's DF-RHF: SC's class energies, every one but
/// Srs, which the split of N₂'s degenerate π virtuals moves as over the
/// CASSCF (the module doc's), and PC's every class and total.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn over_the_casci_sc_is_pyscfs_and_pc_block2s() {
    let goldens = ("class_energies", "e_nevpt2_total");
    reaches_the_goldens(CASCI_CASE, "sc", goldens, Some(5));
    let goldens = ("pc_class_energies", "e_pc_total");
    reaches_the_goldens(CASCI_CASE, "pc", goldens, None);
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

/// `nevpt2_df_frozen_core.json`'s case `name`, and its geometry's and
/// space's case of `casscf_df.json`.
fn frozen_case(name: &str) -> (serde_json::Value, serde_json::Value) {
    let read = |path: PathBuf| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    };
    let find = |doc: &serde_json::Value, name: &str| {
        (doc["cases"].as_array().unwrap().iter())
            .find(|c| c["name"] == name)
            .expect("the case")
            .clone()
    };
    let want = find(&read(data().join("nevpt2_df_frozen_core.json")), name);
    let mut case = find(&read(data().join("../casscf_df.json")), name);
    case["aux_basis"] = "cc-pvdz-jkfit".into();
    case["multiplicity"] = 1.into();
    (want, case)
}

/// The frozen-core case `case`'s config, `[casscf]` over its space and
/// weights at `conv_tol_grad = 1e-9` (the module doc's bar), `[nevpt2]`
/// at `contraction` and `frozen_core = <frozen>`; writing into `output`,
/// and with `input` the CASSCF loaded from it.
// FULL CHAIN: the cases' geometries have no committed run directory, and
// the CASSCF they read is the step's reference, which none holds.
fn frozen_config(
    case: &serde_json::Value,
    (contraction, frozen): (&str, &str),
    (input, output): (Option<&Path>, &Path),
) -> Config {
    let list = |key: &str| -> String {
        let values: Vec<String> = case[key]
            .as_array()
            .map_or_else(Vec::new, |a| a.iter().map(ToString::to_string).collect());
        values.join(", ")
    };
    let weights = case["weights"].as_array().unwrap().len();
    let mut config = common::reference_config(case, "nevpt2_");
    let casscf = format!(
        "ncas = {}\nnelecas = {}\nactive = [{}]\nnroots = {weights}\nweights = [{}]\n\
         conv_tol = 1e-12\nconv_tol_grad = 1e-9\nload = {}\n",
        case["ncas"],
        case["nelecas"],
        list("active"),
        list("weights"),
        input.is_some()
    );
    config.set_table("casscf", &casscf).unwrap();
    let nevpt2 = format!("contraction = \"{contraction}\"\nfrozen_core = {frozen}\n");
    config.set_table("nevpt2", &nevpt2).unwrap();
    config.input = input.map(Path::to_path_buf);
    config.output = Some(output.to_path_buf());
    config
}

/// The frozen-core document's case `name` at `contraction`: the run
/// unfrozen, then each of its frozen variants over that run's CASSCF,
/// loaded, so the reference is the same bits. Each root's classes and
/// total against the document at 1e-7 hartree (its `classes` for SC, its
/// `pc_class_energies` for PC), `frozen_core` resolved to the variant's
/// count, and Sr and Srs, which carry no core index, the unfrozen run's at
/// 1e-12 hartree: the same arithmetic over the same correlated frame but
/// the core's slices, which neither reads.
fn frozen_core_case(name: &str, contraction: &str) {
    let (want, case) = frozen_case(name);
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    let (classes, total) = match contraction {
        "sc" => ("classes", "e_corr"),
        _ => ("pc_class_energies", "e_pc_total"),
    };
    let base = common::fresh_output(&format!("nevpt2_frozen_{name}_{contraction}"));
    let mut unfrozen = Vec::new();
    for variant in want["variants"].as_array().unwrap() {
        let spelled = match variant["frozen_core"].as_str() {
            Some("auto") => "true".to_owned(),
            _ => variant["frozen_core"].to_string(),
        };
        let first = unfrozen.is_empty();
        assert!(!first || spelled == "0", "the unfrozen variant first");
        let spelled = if spelled == "0" {
            "false".to_owned()
        } else {
            spelled
        };
        let output = base.join(&spelled);
        let input = (!first).then(|| base.join("false"));
        let config = frozen_config(&case, (contraction, &spelled), (input.as_deref(), &output));
        let ran = run(config, Backing::Real).expect("the chain runs");
        let out = ran.plan.output(Nevpt2Step);
        let n_frozen = variant["n_frozen"].as_u64().unwrap() as usize;
        assert_eq!(out.frozen_core(), n_frozen, "{name} {spelled}");
        for (r, root) in variant["roots"].as_array().unwrap().iter().enumerate() {
            let got = out.class_energies(r);
            for (k, class) in root[classes].as_array().unwrap().iter().enumerate() {
                let miss = (got[k] - number(&class["energy"])).abs();
                println!(
                    "{name} {contraction} {spelled} root {r} {}: |d| {miss:.1e}",
                    class["name"]
                );
                assert!(
                    miss <= BAR,
                    "{name} {spelled} root {r} class {k}: |d| = {miss:e}"
                );
            }
            let miss = (out.correlation_energies()[r] - number(&root[total])).abs();
            assert!(
                miss <= BAR,
                "{name} {spelled} root {r} total: |d| = {miss:e}"
            );
            if first {
                unfrozen.push(got.to_vec());
            }
            // Sr and Srs, Class::ALL's 0 and 5.
            for k in [0, 5] {
                let miss = (got[k] - unfrozen[r][k]).abs();
                assert!(
                    miss <= 1e-12,
                    "{name} {spelled} root {r} class {k}: |d| = {miss:e}"
                );
            }
        }
    }
}

/// Water's SC and PC, unfrozen and with its chemical core frozen
/// (`frozen_core = true`, the 1s).
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the case's geometry has no committed run directory, and the
// CASSCF it reads is the step's reference, which none holds; the frozen
// runs load the unfrozen run's CASSCF.
fn water_frozen_core_is_pyscfs_and_block2s() {
    for contraction in ["sc", "pc"] {
        frozen_core_case("h2o_ccpvdz", contraction);
    }
}

/// Formaldehyde's SA2 CASSCF, both roots, SC and PC, unfrozen, with its
/// chemical core frozen (`true`, two 1s) and with one orbital frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the case's geometry has no committed run directory, and the
// CASSCF it reads is the step's reference, which none holds; the frozen
// runs load the unfrozen run's CASSCF.
fn formaldehyde_frozen_core_is_pyscfs_and_block2s() {
    for contraction in ["sc", "pc"] {
        frozen_core_case("h2co_ccpvdz_sa2", contraction);
    }
}
