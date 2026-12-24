//! The self-consistent Kohn-Sham goldens (`tests/data/ks_scf*`, written by
//! `tools/grid/reference_ks_scf.py`; `tests/data/README.md`, "`ks_scf`"), as
//! values. A test takes this file by path:
//!
//! ```ignore
//! #[path = "common/ks_scf.rs"]
//! mod ks_scf;
//! let golden = ks_scf::scf("water", "b3lyp", 1);
//! ```
//!
//! The molecule of a `name` is `fb_host_scf::molecules::load(name)`: the
//! goldens are at its geometries, in its two bases.

// Each test binary that takes this file reads the part it needs.
#![allow(dead_code)]

use std::path::PathBuf;

use fb_io::npy::{NpyArray, read_npy};
use serde_json::Value;

/// The molecules, in the header's order.
pub const MOLECULES: [&str; 3] = ["water", "formaldehyde", "h2s"];
/// The functionals' keys, in the order of a case's rows.
pub const FUNCTIONALS: [&str; 3] = ["lda_vwn", "pbe", "b3lyp"];
/// The grid levels of the SCFs.
pub const LEVELS: [usize; 2] = [1, 3];
/// The grid level of the gradients.
pub const GRAD_LEVEL: usize = 1;

/// One converged SCF.
pub struct Scf {
    /// The fraction x of `F = h + J − (x/2) K + V_xc`.
    pub exact_exchange: f64,
    /// The grid's point count.
    pub n_points: usize,
    /// The total energy, nuclear repulsion included, hartree.
    pub energy: f64,
    /// The semilocal E_xc, with no exact exchange in it, hartree.
    pub exc: f64,
    /// `−(x/4) tr(D K)`, hartree.
    pub exact_exchange_energy: f64,
    /// ∫ρ on the grid.
    pub electrons: f64,
    /// PySCF's iteration count: a record, not a golden.
    pub cycles: usize,
    /// D, column-major `nao × nao`, symmetric, over the tree's AOs.
    pub density: Vec<f64>,
}

/// One nuclear gradient at [`GRAD_LEVEL`], hartree/bohr, per atom.
pub struct Gradient {
    /// dE/dR with the grid's and the fitting set's responses.
    pub total: Vec<[f64; 3]>,
    /// Its semilocal xc part, the grid's response included.
    pub xc: Vec<[f64; 3]>,
}

fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

/// `ks_scf.json`.
pub fn header() -> Value {
    header_of("ks_scf")
}

/// `<prefix>.json`: `ks_scf`'s, or `ks_breadth`'s (`common/ks_breadth.rs`),
/// one layout.
pub fn header_of(prefix: &str) -> Value {
    let path = data(&format!("{prefix}.json"));
    let text = std::fs::read_to_string(path).expect("the header reads");
    serde_json::from_str(&text).expect("the header is JSON")
}

/// The header's case of the molecule `name`.
pub fn case(header: &Value, name: &str) -> Value {
    find(&header["cases"], |c| c["name"] == name)
}

fn find(list: &Value, is: impl Fn(&Value) -> bool) -> Value {
    let list = list.as_array().expect("a list");
    let mut found = list.iter().filter(|v| is(v));
    let one = found.next().expect("the header has it").clone();
    assert!(found.next().is_none(), "and has it once");
    one
}

fn count(v: &Value) -> usize {
    v.as_u64().expect("a count") as usize
}

fn number(v: &Value) -> f64 {
    v.as_f64().expect("a number")
}

/// The array `row[file]` names, its shape the one `row[shape]` states.
fn array(row: &Value, file: &str, shape: &str) -> NpyArray {
    let a = read_npy(&data(row[file].as_str().expect("a file name"))).expect("the golden reads");
    let stated: Vec<usize> = row[shape]
        .as_array()
        .expect("a shape")
        .iter()
        .map(count)
        .collect();
    assert_eq!(a.shape, stated, "{}", row[file]);
    a
}

/// The SCF of the molecule `name` under `functional` on the grid of `level`.
pub fn scf(name: &str, functional: &str, level: usize) -> Scf {
    scf_of(&header(), name, functional, level)
}

/// [`scf`] of the header `h`.
pub fn scf_of(h: &Value, name: &str, functional: &str, level: usize) -> Scf {
    let c = case(h, name);
    let row = find(&c["scf"], |r| {
        r["functional"] == functional && r["level"] == level
    });
    let density = array(&row, "dm_file", "dm_shape");
    let nao = count(&c["nao"]);
    assert_eq!(density.shape, [nao, nao], "{name} {functional} {level}");
    Scf {
        exact_exchange: number(&h["exact_exchange"][functional]),
        n_points: count(&row["n_points"]),
        energy: number(&row["energy"]),
        exc: number(&row["exc"]),
        exact_exchange_energy: number(&row["exact_exchange_energy"]),
        electrons: number(&row["electrons"]),
        cycles: count(&row["cycles"]),
        density: density.data,
    }
}

/// The gradient of the molecule `name` under `functional`.
pub fn gradient(name: &str, functional: &str) -> Gradient {
    gradient_of(&header(), name, functional)
}

/// [`gradient`] of the header `h`.
pub fn gradient_of(h: &Value, name: &str, functional: &str) -> Gradient {
    let c = case(h, name);
    let row = find(&c["gradients"], |r| r["functional"] == functional);
    assert_eq!(count(&row["level"]), GRAD_LEVEL);
    let table = array(&row, "file", "shape");
    let natm = c["z"].as_array().expect("charges").len();
    assert_eq!(table.shape, [natm, 6], "{name} {functional}");
    let columns = |first: usize| {
        (0..natm)
            .map(|a| [0, 1, 2].map(|k| table.data[a + natm * (first + k)]))
            .collect()
    };
    Gradient {
        total: columns(0),
        xc: columns(3),
    }
}
