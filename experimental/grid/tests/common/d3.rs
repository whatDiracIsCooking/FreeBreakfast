//! The D3(BJ) golden (`tests/data/d3.json`, written by
//! `tools/grid/reference_ks_breadth.py`; `tests/data/README.md`, "`d3`"), as
//! values. A test takes this file by path:
//!
//! ```ignore
//! #[path = "common/d3.rs"]
//! mod d3;
//! for case in d3::cases() { ... }
//! ```

// Each test binary that takes this file reads the part it needs.
#![allow(dead_code)]

use std::path::PathBuf;

use serde_json::Value;

/// The systems, in the file's order: `fb_host_scf::molecules`' three, and the
/// seeded cluster.
pub const SYSTEMS: [&str; 4] = ["water", "formaldehyde", "h2s", "cluster"];
/// Whose damping parameters, in the order of a case's rows.
pub const METHODS: [&str; 2] = ["b3lyp", "pbe"];

/// One system.
pub struct Case {
    pub name: String,
    pub charges: Vec<u32>,
    /// Bohr.
    pub nuclei: Vec<[f64; 3]>,
    pub coordination_numbers: Vec<f64>,
    /// `natm × natm`, a.u., with each atom's own on the diagonal.
    pub c6: Vec<f64>,
    /// One for each of [`METHODS`].
    pub dispersion: Vec<Dispersion>,
}

/// One system's energy and gradient under one method's parameters.
pub struct Dispersion {
    pub method: String,
    /// Hartree.
    pub energy: f64,
    /// Hartree/bohr.
    pub gradient: Vec<[f64; 3]>,
}

/// `d3.json`.
pub fn header() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/d3.json");
    let text = std::fs::read_to_string(path).expect("the golden reads");
    serde_json::from_str(&text).expect("the golden is JSON")
}

fn list(v: &Value) -> &[Value] {
    v.as_array().expect("a list")
}

fn numbers(v: &Value) -> Vec<f64> {
    let number = |x: &Value| x.as_f64().expect("a number");
    list(v).iter().map(number).collect()
}

fn vectors(v: &Value) -> Vec<[f64; 3]> {
    let three = |r: &Value| <[f64; 3]>::try_from(numbers(r)).expect("three numbers");
    list(v).iter().map(three).collect()
}

/// Every system of the golden.
pub fn cases() -> Vec<Case> {
    let case = |c: &Value| Case {
        name: c["name"].as_str().expect("a name").to_owned(),
        charges: (list(&c["z"]).iter())
            .map(|z| z.as_u64().expect("a charge") as u32)
            .collect(),
        nuclei: vectors(&c["coords_bohr"]),
        coordination_numbers: numbers(&c["coordination_numbers"]),
        c6: list(&c["c6"]).iter().flat_map(numbers).collect(),
        dispersion: (list(&c["dispersion"]).iter())
            .map(|row| Dispersion {
                method: row["method"].as_str().expect("a method").to_owned(),
                energy: row["energy"].as_f64().expect("an energy"),
                gradient: vectors(&row["gradient"]),
            })
            .collect(),
    };
    list(&header()["cases"]).iter().map(case).collect()
}
