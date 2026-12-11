//! The DF-CCSD energy's generated references, read with no device (tier
//! 3): `fb-cc`'s `tests/data/ccsd.json`, PySCF's `RCCSD` over the SCF's
//! own fit, written by `ccsd_reference.py` beside it, whose docstring says
//! what each number is. The CCSD energies themselves are the iteration's
//! cases' to meet (`fb-cc`'s `tests/ccsd_device.rs` and the step's); this test ties the file's inputs to what those cases load, per
//! case of `mp2.json`'s first four:
//!
//! - its E_scf within 1e-9 Eh of the committed run directory's
//!   `scf.json`, the SCF the step's case loads, and of `mp2.json`'s;
//! - its MP2 correlation energy, the starting amplitudes' over the same
//!   integrals and frozen count, within 1e-9 Eh of `mp2.json`'s `e_corr`.
//!
//! 1e-9 Eh is `mp2.json`'s own bar (`docs/mp2.md`, "The bars"): both SCFs
//! stop at 1e-12 Eh and a commutator of 1e-10, which puts the orbitals'
//! error, and the first-order MP2 error with it, near 1e-10 Eh; the bar is
//! ten times that.

use std::path::{Path, PathBuf};

use serde_json::Value;

/// fb-mp2's `mp2.json`, the DF-MP2 energy's PySCF references, from this
/// test's data (a steps test reads a method crate's data, never the
/// reverse).
const MP2: &str = "../../../mp2/gpu/tests/data/mp2.json";

/// fb-cc's `ccsd.json`, the DF-CCSD energy's PySCF references, the same
/// way.
const CCSD: &str = "../../../cc/gpu/tests/data/ccsd.json";

/// `mp2.json`'s bar on an energy, Eh.
const ENERGY_BAR: f64 = 1e-9;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn document(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap();
    serde_json::from_str(&text).unwrap()
}

/// The cases of `file`, a reference document beside this test's data.
fn cases(file: &str) -> Vec<Value> {
    document(&data().join(file))["cases"]
        .as_array()
        .unwrap()
        .clone()
}

fn energy(value: &Value, key: &str) -> f64 {
    value[key].as_f64().unwrap()
}

#[test]
fn the_ccsd_references_start_from_the_committed_scf_and_mp2() {
    let mp2 = cases(MP2);
    let ccsd = cases(CCSD);
    let names: Vec<_> = ccsd.iter().map(|c| c["name"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        ["h2o_ccpvdz", "h2o_ccpvdz_fc", "nh4_ccpvdz", "co_ccpvtz"]
    );
    for case in &ccsd {
        let name = case["name"].as_str().unwrap();
        let theirs = mp2.iter().find(|c| c["name"] == case["name"]).unwrap();
        for key in ["atoms", "basis", "aux_basis", "charge", "frozen", "naux"] {
            assert_eq!(case[key], theirs[key], "{name}: {key}");
        }
        let run = case["run"].as_str().unwrap();
        let record = document(&data().join("runs").join(run).join("scf.json"));

        let e_scf = energy(case, "scf_energy");
        let to_run = (e_scf - energy(&record, "energy")).abs();
        let to_mp2 = (e_scf - energy(theirs, "scf_energy")).abs();
        let mp2_gap = (energy(case, "e_mp2") - energy(theirs, "e_corr")).abs();
        println!(
            "{name}: E_scf {to_run:.1e} Eh from runs/{run}, {to_mp2:.1e} from mp2.json; \
             E_mp2 {mp2_gap:.1e} from mp2.json"
        );
        assert!(
            to_run < ENERGY_BAR,
            "{name}: E_scf {to_run:e} Eh from runs/{run}"
        );
        assert!(
            to_mp2 < ENERGY_BAR,
            "{name}: E_scf {to_mp2:e} Eh from mp2.json"
        );
        assert!(
            mp2_gap < ENERGY_BAR,
            "{name}: E_mp2 {mp2_gap:e} Eh from mp2.json"
        );
    }
}
