//! The excited-state goldens (`tests/data/ks_excited.json`, written by
//! `tools/grid/reference_ks_excited.py`; `tests/data/README.md`,
//! "`ks_excited`"), as values. A test takes this file by path:
//!
//! ```ignore
//! #[path = "common/ks_excited.rs"]
//! mod golden;
//! for state in golden::excited("water", "b3lyp", 1).tda { ... }
//! ```
//!
//! The molecule of a `name` is `fb_host_scf::molecules::load(name)`, and the
//! converged point `common/ks_scf.rs`'s `scf(name, functional, level)`.

// Each test binary that takes this file reads the part it needs.
#![allow(dead_code)]

use std::path::PathBuf;

use serde_json::Value;

/// The molecules, in the header's order.
pub const MOLECULES: [&str; 3] = ["water", "formaldehyde", "h2s"];
/// The functionals' keys and the grid levels, the order of a case's rows.
pub const FUNCTIONALS: [&str; 3] = ["lda_vwn", "pbe", "b3lyp"];
pub const LEVELS: [usize; 2] = [1, 3];

/// The two lowest singlets of one molecule, functional and grid, but for
/// those the header drops.
pub struct Excited {
    /// The ground state's energy at `ks_scf`'s stored D, hartree.
    pub energy: f64,
    pub tda: Vec<State>,
    pub tddft: Vec<State>,
}

/// One excited state.
pub struct State {
    /// Its place among the singlets, from 0.
    pub state: usize,
    /// Hartree.
    pub excitation_energy: f64,
    /// The gradient of its total energy along each of [`directions`], the
    /// five-point difference, hartree/bohr.
    pub difference: Vec<f64>,
    /// Each one's distance from the three-point difference.
    pub error: Vec<f64>,
    /// The excited state's dipole less the ground state's, the orbitals
    /// relaxed, a.u.
    pub relaxed_dipole: [f64; 3],
    /// The largest distance of PySCF's analytic gradient, projected, from
    /// `difference`: the grid held and exact derivative integrals for the
    /// fitted ones, together.
    pub analytic_gap: f64,
}

/// `ks_excited.json`.
pub fn header() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/ks_excited.json");
    let text = std::fs::read_to_string(path).expect("the header reads");
    serde_json::from_str(&text).expect("the header is JSON")
}

fn list(v: &Value) -> &[Value] {
    v.as_array().expect("a list")
}

fn numbers(v: &Value) -> Vec<f64> {
    let number = |x: &Value| x.as_f64().expect("a number");
    list(v).iter().map(number).collect()
}

fn case<'a>(h: &'a Value, name: &str) -> &'a Value {
    let found = list(&h["cases"]).iter().find(|c| c["name"] == name);
    found.expect("the header has it")
}

/// The unit directions of the molecule `name`, each `3N`, coordinate
/// `3 A + k`.
pub fn directions(name: &str) -> Vec<Vec<f64>> {
    let h = header();
    let table = &case(&h, name)["directions"];
    list(table).iter().map(numbers).collect()
}

/// The states of the molecule `name` under `functional` on the grid of
/// `level`.
pub fn excited(name: &str, functional: &str, level: usize) -> Excited {
    let h = header();
    let row = (list(&case(&h, name)["excited"]).iter())
        .find(|r| r["functional"] == functional && r["level"] == level)
        .expect("the case has it");
    let state = |s: &Value| State {
        state: s["state"].as_u64().expect("a place") as usize,
        excitation_energy: s["excitation_energy"].as_f64().expect("an energy"),
        difference: numbers(&s["difference"]),
        error: numbers(&s["error"]),
        relaxed_dipole: numbers(&s["relaxed_dipole"]).try_into().expect("three"),
        analytic_gap: s["analytic_gap"].as_f64().expect("a gap"),
    };
    let states = |kind: &str| list(&row[kind]["states"]).iter().map(state).collect();
    Excited {
        energy: row["energy"].as_f64().expect("an energy"),
        tda: states("tda"),
        tddft: states("tddft"),
    }
}
