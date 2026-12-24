//! `[caspt2]` beside a `[rasscf]` against OpenMolcas's RASPT2 (tier 4,
//! nightly; `docs/caspt2.md`, "The bars"): the IPEA-0 cases of
//! `tests/data/caspt2_outside/ras_energies.json`, OpenMolcas v26.10 over
//! conventional integrals, each run here through [`fb_steps::run`] from
//! its own DF-(RO)HF and DF-RASSCF at the same geometry, 6-31G and space,
//! fitted over cc-pVDZ-JKFIT (`tests/data/README.md`, "caspt2_outside",
//! "The RAS rows"). The stretched ammonia's [1, 2, 1] singlet unshifted,
//! at the real and the imaginary shift of 0.2 and with one core orbital
//! frozen; the cation's [1, 1, 2] doublet, an open shell through the
//! step; and the control, the same four orbitals as one CAS, which
//! OpenMolcas ran as a RASSCF with RAS1 and RAS3 empty and the step takes
//! as the `[casscf]` it is. The IPEA case is `fb-mcscf`'s
//! `caspt2_outside_device.rs`, in OpenMolcas's frame, which no step makes.
//!
//! **The bar, by analysis, one run: 2e-4 hartree** on each E2 (the
//! Hylleraas value, OpenMolcas's "E2 (Variational)"), the CAS rows': E2 is
//! a correlation energy over the same orbital space, fitted where
//! OpenMolcas's is exact, and the fit's error in it is DF-MP2's against
//! conventional MP2 at the molecule, which
//! `tools/emit/caspt2_outside_reference.py` records (`ras_references`, at
//! most 2.2e-5 hartree) and this file holds under 1e-4. At IPEA 0 E2 is
//! invariant to a rotation within each RAS subspace, so the step's own
//! active orbitals serve. Each reference is held to OpenMolcas's energy
//! within 1e-4 hartree, the same solution: the fit moves it by about
//! 1e-5, and the cation's other RASSCF solution lies 7.8e-4 above.
//!
//! Nightly ("Slow cases"): six chains from the SCF up, about 5 s.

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
/// `[scf]`.
struct Reference {
    name: &'static str,
    molecule: String,
    tables: &'static str,
}

/// The stretched ammonia's tables past the molecule, OpenMolcas's
/// `nh3_str2_ras121` (and its control's molecule).
fn stretched(name: &'static str, tables: &'static str) -> Reference {
    let xyz = root().join("examples/ammonia_stretched.xyz");
    Reference {
        name,
        molecule: format!("[molecule]\nxyz = {:?}\n", xyz.display().to_string()),
        tables,
    }
}

const SINGLET: &str = "[rasscf]\nras = [1, 2, 1]\nnelecas = 4\nmax_holes = 1\n\
                       max_electrons = 1\nconv_tol_grad = 1e-9\n";

/// Every IPEA-0 case of `reference` run through the step, against
/// OpenMolcas's E2.
fn matches_openmolcas(reference: &Reference) {
    let name = reference.name;
    let fit = read("mcscf/gpu/tests/data/caspt2_outside/caspt2_outside.json")["ras_references"]
        [name]["mp2_fit_error"]["error"]
        .as_f64()
        .expect("the fit's error");
    println!("{name}: DF-MP2 off conventional MP2 by {fit:+.2e}");
    assert!(
        fit.abs() <= FIT_ERROR,
        "{name}: the fit's error {fit:e} passes {FIT_ERROR:e}: move to a larger aux set"
    );
    let outside = read("tests/data/caspt2_outside/ras_energies.json");
    let theirs_reference = outside["references"][name]["rasscf_energies"][0]
        .as_f64()
        .expect("OpenMolcas's reference energy");
    let cases = outside["cases"].as_object().expect("the cases");
    let mut over = Vec::new();
    let mut ran = 0;
    for (case_name, case) in cases.iter().filter(|(_, c)| c["reference"] == name) {
        let value = |key: &str| case[key].as_f64().expect(key);
        if value("ipea") != 0.0 {
            continue;
        }
        let frozen = case["frozen"].as_u64().expect("frozen");
        let text = format!(
            "{}[basis]\nname = \"6-31g\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
             [scf]\nenergy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n\
             max_iterations = 200\n{}[caspt2]\nshift = {:?}\nimaginary_shift = {:?}\n\
             frozen_core = {frozen}\nwrite = false\n",
            reference.molecule,
            reference.tables,
            value("real_shift"),
            value("imaginary_shift"),
        );
        let mut config = Config::parse(&text, &root()).unwrap();
        config.output = None;
        let started = std::time::Instant::now();
        let run = run(config, Backing::Real).expect("the chain runs");
        let ours_reference = if reference.tables.starts_with("[rasscf]") {
            run.plan.output(RasscfStep).energies()[0]
        } else {
            run.plan.output(CasscfStep).energies()[0]
        };
        let out = run.plan.output(Caspt2Step);
        assert_eq!(out.results().len(), 1, "{case_name}: one root");
        let ours = out.results()[0].e2;
        let theirs = case["states"][0]["e2_variational"].as_f64().expect("an E2");
        let (miss, reference_miss) = (ours - theirs, ours_reference - theirs_reference);
        println!(
            "{case_name}: E2 {ours:.10} against {theirs:.10}, off by {miss:+.2e}; the reference \
             off OpenMolcas's by {reference_miss:+.2e}; {:.2} s",
            started.elapsed().as_secs_f64()
        );
        assert!(
            reference_miss.abs() <= FIT_ERROR,
            "{case_name}: the reference {ours_reference} is {reference_miss:e} off OpenMolcas's: \
             another solution"
        );
        if miss.abs() > BAR {
            over.push(format!("{case_name}: E2 off by {miss:e}"));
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
/// shifted and frozen; the cation's [1, 1, 2] doublet over its DF-ROHF;
/// and the control, the singlet's four orbitals as one CAS.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: OpenMolcas's numbers are of its own RASSCF, which the step's
// DF-(RO)HF and DF-RASSCF reach from the config; the comparison of the
// whole chain against an outside program is the case's subject.
fn the_ras_rows_match_openmolcas() {
    if common::fast_tests() {
        return;
    }
    let cation = common::geometry("caspt2_outside/nh3.xyz");
    for reference in [
        stretched("nh3_str2_ras121", SINGLET),
        Reference {
            name: "nh3_cation_ras112",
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
