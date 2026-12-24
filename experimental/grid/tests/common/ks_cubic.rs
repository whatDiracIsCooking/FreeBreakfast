//! The references of the cubic contraction (`tests/data/ks_cubic.json` and,
//! with no functional, `host_scf`'s `reference/data/rhf_cubic/`, both
//! written by `cargo run --release --bin grid_ks_cubic_reference`;
//! `tests/data/README.md`, "`ks_cubic`"), as values. A test takes this file
//! by path:
//!
//! ```ignore
//! #[path = "common/ks_cubic.rs"]
//! mod golden;
//! for pair in golden::cubic("water", "b3lyp") { ... }
//! ```
//!
//! The molecule of a `name` is `fb_host_scf::molecules::load(name)`, the
//! grid the SSF one of [`LEVEL`].

// Each test binary that takes this file reads the part it needs.
#![allow(dead_code)]

use std::path::PathBuf;

use serde_json::Value;

/// The molecules, in the header's order.
pub const MOLECULES: [&str; 3] = ["water", "formaldehyde", "h2s"];
/// The functionals' keys, in the order of a case's rows.
pub const FUNCTIONALS: [&str; 3] = ["lda_vwn", "pbe", "b3lyp"];
/// The exchange fractions of `host_scf`'s, in the order of its rows.
pub const FRACTIONS: [f64; 3] = [1.0, 0.2, 0.0];
/// The grid level.
pub const LEVEL: usize = 1;

/// `∂³E/∂R³` contracted with two directions, each `3N`, coordinate
/// `3 A + k`.
pub struct Pair {
    /// The seed both directions were drawn from.
    pub seed: u64,
    /// The unit direction the Hessian was differenced along.
    pub a: Vec<f64>,
    /// The unit direction it was multiplied with.
    pub b: Vec<f64>,
    /// The five-point difference along `a` of `H b`, hartree/bohr³.
    pub difference: Vec<f64>,
    /// Its largest distance from the three-point one.
    pub error: f64,
    /// Its largest distance from the five-point one at twice the step.
    pub step_error: f64,
    /// Its largest sum over the atoms, zero but for rounding.
    pub translation: f64,
}

/// `ks_cubic.json`.
pub fn header() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/ks_cubic.json");
    let text = std::fs::read_to_string(path).expect("the header reads");
    serde_json::from_str(&text).expect("the header is JSON")
}

/// The pairs of the molecule `name` under `functional`.
pub fn cubic(name: &str, functional: &str) -> Vec<Pair> {
    let h = header();
    let case = find(&h["cases"], |c| c["name"] == name);
    pairs(&find(&case["cubics"], |r| r["functional"] == functional))
}

/// The pairs of the molecule `name` at the exchange fraction `x`, with no
/// functional: `fb_host_scf::rhf`'s energy.
pub fn exchange_cubic(name: &str, x: f64) -> Vec<Pair> {
    let h = exchange_header(name);
    pairs(&find(&h["fractions"], |r| r["exchange"] == x))
}

/// `host_scf`'s `rhf_cubic/<name>.json`.
pub fn exchange_header(name: &str) -> Value {
    fb_host_scf::molecules::read_json(&format!("rhf_cubic/{name}.json")).expect("the header reads")
}

fn find(list: &Value, is: impl Fn(&Value) -> bool) -> Value {
    let list = list.as_array().expect("a list");
    let mut found = list.iter().filter(|v| is(v));
    let one = found.next().expect("the header has it").clone();
    assert!(found.next().is_none(), "and has it once");
    one
}

fn number(v: &Value) -> f64 {
    v.as_f64().expect("a number")
}

fn pairs(row: &Value) -> Vec<Pair> {
    let vector = |v: &Value| v.as_array().expect("a vector").iter().map(number).collect();
    let one = |p: &Value| Pair {
        seed: p["seed"].as_u64().expect("a seed"),
        a: vector(&p["a"]),
        b: vector(&p["b"]),
        difference: vector(&p["difference"]),
        error: number(&p["error"]),
        step_error: number(&p["step_error"]),
        translation: number(&p["translation"]),
    };
    let rows = row["pairs"].as_array().expect("pairs");
    rows.iter().map(one).collect()
}
