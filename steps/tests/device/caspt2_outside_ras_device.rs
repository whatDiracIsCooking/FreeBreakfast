//! `[caspt2]` beside a `[rasscf]` against OpenMolcas's RASPT2 (tier 4,
//! nightly; `docs/caspt2.md`, "The bars"): the IPEA-0 cases of
//! `tests/data/caspt2_outside/ras_energies.json`, OpenMolcas v26.10 over
//! conventional integrals, each run here through [`fb_steps::run`] from
//! its own DF-(RO)HF and DF-RASSCF at the same geometry, 6-31G and space,
//! fitted over cc-pVDZ-JKFIT (`tests/data/README.md`, "caspt2_outside",
//! "The RAS rows"). The stretched ammonia's [1, 2, 1] singlet unshifted,
//! at the real and the imaginary shift of 0.2 and with one core orbital
//! frozen, and XMS over its two singlets' equal-weight average; the
//! cation's [1, 1, 2] doublet, an open shell through the step; and the
//! control, the same four orbitals as one CAS, which
//! OpenMolcas ran as a RASSCF with RAS1 and RAS3 empty and the step takes
//! as the `[casscf]` it is. The IPEA case is `fb-mcscf`'s
//! `caspt2_outside_device.rs`, in OpenMolcas's frame, which no step makes.
//!
//! **The bar, by analysis, one run: 2e-4 hartree** on each E2 (the
//! Hylleraas value, OpenMolcas's "E2 (Variational)") and each XMS
//! eigenvalue's correlation part, λ_k less the k-th RASSCF energy, each
//! program's own, the CAS rows': E2 is a correlation energy over the
//! same orbital space, fitted where
//! OpenMolcas's is exact, and the fit's error in it is DF-MP2's against
//! conventional MP2 at the molecule, which
//! `tools/emit/caspt2_outside_reference.py` records (`ras_references`, at
//! most 2.2e-5 hartree) and this file holds under 1e-4. At IPEA 0 E2 is
//! invariant to a rotation within each RAS subspace, so the step's own
//! active orbitals serve. Each reference is held to OpenMolcas's energy
//! within 1e-4 hartree, the same solution: the fit moves it by about
//! 1e-5, and the cation's other RASSCF solution lies 7.8e-4 above.
//!
//! Nightly ("Slow cases"): seven chains from the SCF up.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use fb_steps::{Caspt2Step, CasscfStep, Config, RasscfStep, run};

/// Each E2 against OpenMolcas's, hartree.
const BAR: f64 = 2e-4;
/// The fit's measured error in a correlation energy the bar rests on, and
/// each reference energy's distance from OpenMolcas's: the same solution.
const FIT_ERROR: f64 = 1e-4;

/// The workspace root.
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// The JSON document at `path` under the workspace root.
fn read(path: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(root().join(path)).unwrap()).unwrap()
}

/// One OpenMolcas reference as a config: the `[molecule]` table, and the
/// reference's, a `[rasscf]` or a `[casscf]`, past `[basis]`, `[eri]` and
/// `[scf]`; `fit` its molecule's record in `caspt2_outside.json`, the
/// fit's error at its SCF.
struct Reference {
    name: &'static str,
    fit: &'static str,
    molecule: String,
    tables: &'static str,
}

/// The stretched ammonia's tables past the molecule, OpenMolcas's
/// `nh3_str2_ras121` (and its control's and its average's molecule).
fn stretched(name: &'static str, tables: &'static str) -> Reference {
    let xyz = root().join("examples/ammonia_stretched.xyz");
    Reference {
        name,
        fit: "nh3_str2_ras121",
        molecule: format!("[molecule]\nxyz = {:?}\n", xyz.display().to_string()),
        tables,
    }
}

const SINGLET: &str = "[rasscf]\nras = [1, 2, 1]\nnelecas = 4\nmax_holes = 1\n\
                       max_electrons = 1\nconv_tol_grad = 1e-9\n";
/// The same space's two singlets at equal weights, OpenMolcas's
/// `nh3_str2_ras121_sa2`.
const AVERAGE: &str = "[rasscf]\nras = [1, 2, 1]\nnelecas = 4\nmax_holes = 1\n\
                       max_electrons = 1\nnroots = 2\nweights = [0.5, 0.5]\n\
                       conv_tol_grad = 1e-9\nmax_cycle = 200\n";

/// Every IPEA-0 case of `reference` run through the step, against
/// OpenMolcas's E2.
fn matches_openmolcas(reference: &Reference) {
    let name = reference.name;
    let fit = read("mcscf/gpu/tests/data/caspt2_outside/caspt2_outside.json")["ras_references"]
        [reference.fit]["mp2_fit_error"]["error"]
        .as_f64()
        .expect("the fit's error");
    println!("{name}: DF-MP2 off conventional MP2 by {fit:+.2e}");
    assert!(
        fit.abs() <= FIT_ERROR,
        "{name}: the fit's error {fit:e} passes {FIT_ERROR:e}: move to a larger aux set"
    );
    let outside = read("tests/data/caspt2_outside/ras_energies.json");
    let numbers = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().expect("numbers").iter())
            .map(|x| x.as_f64().expect("a number"))
            .collect()
    };
    let theirs_references = numbers(&outside["references"][name]["rasscf_energies"]);
    let cases = outside["cases"].as_object().expect("the cases");
    let mut over = Vec::new();
    let mut ran = 0;
    for (case_name, case) in cases.iter().filter(|(_, c)| c["reference"] == name) {
        let value = |key: &str| case[key].as_f64().expect(key);
        if value("ipea") != 0.0 {
            continue;
        }
        let frozen = case["frozen"].as_u64().expect("frozen");
        let xms = case["type"] == "XMS-CASPT2";
        let text = format!(
            "{}[basis]\nname = \"6-31g\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
             [scf]\nenergy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n\
             max_iterations = 200\n{}[caspt2]\nshift = {:?}\nimaginary_shift = {:?}\n\
             frozen_core = {frozen}\nmultistate = {:?}\nwrite = false\n",
            reference.molecule,
            reference.tables,
            value("real_shift"),
            value("imaginary_shift"),
            if xms { "xms" } else { "none" },
        );
        let mut config = Config::parse(&text, &root()).unwrap();
        config.output = None;
        let started = std::time::Instant::now();
        let run = run(config, Backing::Real).expect("the chain runs");
        let ours_references = if reference.tables.starts_with("[rasscf]") {
            run.plan.output(RasscfStep).energies().to_vec()
        } else {
            run.plan.output(CasscfStep).energies().to_vec()
        };
        assert_eq!(
            ours_references.len(),
            theirs_references.len(),
            "{case_name}"
        );
        for (k, (ours, theirs)) in ours_references.iter().zip(&theirs_references).enumerate() {
            let miss = ours - theirs;
            println!("{case_name}: root {k}'s reference off OpenMolcas's by {miss:+.2e}");
            assert!(
                miss.abs() <= FIT_ERROR,
                "{case_name}: root {k}'s reference {ours} is {miss:e} off OpenMolcas's: another \
                 solution"
            );
        }
        let out = run.plan.output(Caspt2Step);
        // The state-specific E2; under XMS each eigenvalue's correlation
        // part, λ_k less the k-th reference energy, each program's own.
        let (ours, theirs): (Vec<f64>, Vec<f64>) = match out.multistate_energies() {
            Some(heff) => (
                (heff.iter().zip(&ours_references))
                    .map(|(l, e)| l - e)
                    .collect(),
                (numbers(&case["energies"]).iter().zip(&theirs_references))
                    .map(|(l, e)| l - e)
                    .collect(),
            ),
            None => (
                out.results().iter().map(|r| r.e2).collect(),
                (case["states"].as_array().expect("the states").iter())
                    .map(|s| s["e2_variational"].as_f64().expect("an E2"))
                    .collect(),
            ),
        };
        assert_eq!(out.multistate_energies().is_some(), xms, "{case_name}");
        assert_eq!(ours.len(), theirs.len(), "{case_name}: the states");
        for (k, (ours, theirs)) in ours.iter().zip(&theirs).enumerate() {
            let miss = ours - theirs;
            let what = if xms { "λ - E_ref" } else { "E2" };
            println!(
                "{case_name}: state {k}'s {what} {ours:.10} against {theirs:.10}, off by \
                 {miss:+.2e}; {:.2} s",
                started.elapsed().as_secs_f64()
            );
            if miss.abs() > BAR {
                over.push(format!("{case_name}: state {k}'s {what} off by {miss:e}"));
            }
        }
        ran += 1;
    }
    assert!(ran > 0, "{name}: no IPEA-0 case");
    assert!(
        over.is_empty(),
        "past {BAR:e} hartree:\n{}",
        over.join("\n")
    );
}

/// The RAS rows: the stretched ammonia's [1, 2, 1] singlet, unshifted,
/// shifted and frozen, and its two singlets' XMS over their average; the
/// cation's [1, 1, 2] doublet over its DF-ROHF; and the control, the
/// singlet's four orbitals as one CAS.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: OpenMolcas's numbers are of its own RASSCF, which the step's
// DF-(RO)HF and DF-RASSCF reach from the config; the comparison of the
// whole chain against an outside program is the case's subject.
fn the_ras_rows_match_openmolcas() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let cation = common::geometry("caspt2_outside/nh3.xyz");
    for reference in [
        stretched("nh3_str2_ras121", SINGLET),
        stretched("nh3_str2_ras121_sa2", AVERAGE),
        Reference {
            name: "nh3_cation_ras112",
            fit: "nh3_cation_ras112",
            molecule: format!(
                "[molecule]\nxyz = {:?}\ncharge = 1\nmultiplicity = 2\n",
                cation.display().to_string()
            ),
            tables: "[rasscf]\nras = [1, 1, 2]\nnelecas = 3\nmax_holes = 1\n\
                     max_electrons = 1\nconv_tol_grad = 1e-9\nmax_cycle = 200\n",
        },
        stretched(
            "nh3_str2_cas44_ras",
            "[casscf]\nncas = 4\nnelecas = 4\nconv_tol_grad = 1e-9\n",
        ),
    ] {
        matches_openmolcas(&reference);
    }
}
