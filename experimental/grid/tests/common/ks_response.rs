//! The Kohn-Sham response goldens (`tests/data/ks_response*`, written by
//! `tools/grid/reference_ks_response.py`; `tests/data/README.md`,
//! "`ks_response`"), as values. A test takes this file by path:
//!
//! ```ignore
//! #[path = "common/ks_response.rs"]
//! mod ks_response;
//! let golden = ks_response::response("water", "b3lyp");
//! ```
//!
//! The molecule of a `name` is `fb_host_scf::molecules::load(name)`, and the
//! converged point `common/ks_scf.rs`'s `scf(name, functional, LEVEL)`.

// Each test binary that takes this file reads the part it needs.
#![allow(dead_code)]

use std::path::PathBuf;

use fb_io::npy::read_npy;
use serde_json::Value;

/// The molecules, in the header's order.
pub const MOLECULES: [&str; 3] = ["water", "formaldehyde", "h2s"];
/// The functionals' keys, in the order of a case's rows.
pub const FUNCTIONALS: [&str; 3] = ["lda_vwn", "pbe", "b3lyp"];
/// The grid level of every response.
pub const LEVEL: usize = 1;

/// One molecule's response under one functional.
pub struct Response {
    /// The total energy at the SCF's stored D, hartree.
    pub energy: f64,
    /// The static dipole polarizability, a.u., symmetric.
    pub polarizability: [[f64; 3]; 3],
    /// The lowest singlet TDA excitation energies, ascending, hartree: at
    /// least ten, no multiplet cut.
    pub tda: Vec<f64>,
    /// The lowest singlet TDDFT ones, likewise.
    pub tddft: Vec<f64>,
    /// `∂²E/∂R_i∂R_j`, `3N × 3N` column-major, coordinate `3 A + k`,
    /// hartree/bohr², the grid's response included: the difference of the
    /// gradient, so symmetric only to the header's `bars.hessian`.
    pub hessian: Vec<f64>,
    /// PySCF's analytic one, which holds the grid's points and weights fixed
    /// in the semilocal part: not the derivative of the gradient.
    pub fixed_grid_hessian: Vec<f64>,
}

fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

/// `ks_response.json`.
pub fn header() -> Value {
    let text = std::fs::read_to_string(data("ks_response.json")).expect("the header reads");
    serde_json::from_str(&text).expect("the header is JSON")
}

/// The one entry of `list` whose `key` is `value`.
pub fn find<'a>(list: &'a Value, key: &str, value: &str) -> &'a Value {
    let mut found = list
        .as_array()
        .expect("a list")
        .iter()
        .filter(|v| v[key] == value);
    let one = found.next().expect("the header has it");
    assert!(found.next().is_none(), "and has it once");
    one
}

fn number(v: &Value) -> f64 {
    v.as_f64().expect("a number")
}

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().expect("a list").iter().map(number).collect()
}

/// The response of the molecule `name` under `functional`.
pub fn response(name: &str, functional: &str) -> Response {
    let h = header();
    let case = find(&h["cases"], "name", name);
    let row = find(&case["responses"], "functional", functional);
    let n = 3 * case["z"].as_array().expect("charges").len();
    assert_eq!(numbers(&row["hessian_shape"]), [n as f64; 2]);
    let hessian = |key: &str| {
        let file = row[key].as_str().expect("a file name");
        let array = read_npy(&data(file)).expect("the golden reads");
        assert_eq!(array.shape, [n, n], "{file}");
        array.data
    };
    let alpha = &row["polarizability"];
    Response {
        energy: number(&row["energy"]),
        polarizability: [0, 1, 2].map(|k| [0, 1, 2].map(|l| number(&alpha[k][l]))),
        tda: numbers(&row["tda"]),
        tddft: numbers(&row["tddft"]),
        hessian: hessian("hessian_file"),
        fixed_grid_hessian: hessian("fixed_grid_hessian_file"),
    }
}
