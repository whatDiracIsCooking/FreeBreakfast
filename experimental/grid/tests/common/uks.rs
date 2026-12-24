//! The open-shell Kohn-Sham goldens (`tests/data/uks*`, written by
//! `tools/grid/reference_uks.py`; `tests/data/README.md`, "`uks`"), as
//! values. A test takes this file by path:
//!
//! ```ignore
//! #[path = "common/uks.rs"]
//! mod golden;
//! let scf = golden::scf("nh2", "b3lyp", 1);
//! let response = golden::response("nh2", "b3lyp");
//! let triplets = golden::triplets("water", "b3lyp");
//! ```
//!
//! The molecule of a `name`, a radical or a closed shell, is
//! `fb_host_scf::molecules::load(name)`, its multiplicity in it: the goldens
//! are at its geometries, in its two bases. A closed shell's converged point
//! is `common/ks_scf.rs`'s `scf(name, functional, RESPONSE_LEVEL)`. Each
//! per-spin pair is alpha, then beta.

// Each test binary that takes this file reads the part it needs.
#![allow(dead_code)]

use std::path::PathBuf;

use fb_io::npy::{NpyArray, read_npy};
use serde_json::Value;

/// The radicals, `molecules.json`'s `open_shell_ks`, in the header's order.
pub const RADICALS: [&str; 2] = ["methylene", "nh2"];
/// The closed shells that have [`triplets`], in the header's order.
pub const CLOSED_SHELLS: [&str; 3] = ["water", "formaldehyde", "h2s"];
/// The functionals' keys, in the order of a case's rows.
pub const FUNCTIONALS: [&str; 3] = ["lda_vwn", "pbe", "b3lyp"];
/// The grid levels of the SCFs.
pub const LEVELS: [usize; 2] = [1, 3];
/// The grid level of the gradients, the responses and the triplets.
pub const RESPONSE_LEVEL: usize = 1;

/// One radical's converged SCF.
pub struct Scf {
    /// The fraction x of `F_s = h + J − x K_s + V_xc,s`.
    pub exact_exchange: f64,
    /// The grid's point count.
    pub n_points: usize,
    /// The total energy, nuclear repulsion included, hartree.
    pub energy: f64,
    /// The semilocal E_xc, with no exact exchange in it, hartree.
    pub exc: f64,
    /// `−(x/2) Σ_s tr(D_s K_s)`, hartree.
    pub exact_exchange_energy: f64,
    /// ∫ρ_s on the grid.
    pub electrons: [f64; 2],
    /// `⟨S²⟩` of the determinant.
    pub s_squared: f64,
    /// The lowest eigenvalue of `A + B`, positive: the SCF is a minimum.
    pub a_plus_b_min: f64,
    /// That of `A − B`.
    pub a_minus_b_min: f64,
    /// PySCF's iteration count: a record, not a golden.
    pub cycles: usize,
    /// `[D_a, D_b]`, each column-major `nao × nao`, symmetric, over the
    /// tree's AOs.
    pub densities: [Vec<f64>; 2],
}

/// One nuclear gradient at [`RESPONSE_LEVEL`], hartree/bohr, per atom.
pub struct Gradient {
    /// dE/dR with the grid's and the fitting set's responses.
    pub total: Vec<[f64; 3]>,
    /// Its semilocal xc part, the grid's response included.
    pub xc: Vec<[f64; 3]>,
}

/// One radical's response under one functional at [`RESPONSE_LEVEL`].
pub struct Response {
    /// The alpha and the beta occupied-virtual pairs.
    pub pairs: [usize; 2],
    /// The static dipole polarizability, a.u., symmetric.
    pub polarizability: [[f64; 3]; 3],
    /// The lowest spin-conserving excitation energies.
    pub excitations: Excitations,
    /// `∂²E/∂R_i∂R_j`, `3N × 3N` column-major, coordinate `3 A + k`,
    /// hartree/bohr², the grid's response included: the difference of the
    /// gradient, so symmetric only to the header's `bars.hessian`.
    pub hessian: Vec<f64>,
    /// PySCF's analytic one, which holds the grid's points and weights fixed
    /// in the semilocal part: not the derivative of the gradient.
    pub fixed_grid_hessian: Vec<f64>,
}

/// The lowest excitation energies of one kind of state, ascending, hartree:
/// at least ten each, no multiplet cut.
pub struct Excitations {
    /// Tamm-Dancoff.
    pub tda: Vec<f64>,
    /// Full TDDFT.
    pub tddft: Vec<f64>,
}

fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

/// `uks.json`.
pub fn header() -> Value {
    let text = std::fs::read_to_string(data("uks.json")).expect("the header reads");
    serde_json::from_str(&text).expect("the header is JSON")
}

/// The one entry of `list` that `is`.
pub fn find(list: &Value, is: impl Fn(&Value) -> bool) -> &Value {
    let mut found = list.as_array().expect("a list").iter().filter(|v| is(v));
    let one = found.next().expect("the header has it");
    assert!(found.next().is_none(), "and has it once");
    one
}

/// The entry of the molecule `name` in `cases` or `closed_shells`.
pub fn case<'a>(header: &'a Value, list: &str, name: &str) -> &'a Value {
    find(&header[list], |c| c["name"] == name)
}

fn count(v: &Value) -> usize {
    v.as_u64().expect("a count") as usize
}

fn number(v: &Value) -> f64 {
    v.as_f64().expect("a number")
}

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().expect("a list").iter().map(number).collect()
}

/// The array `row[<key>_file]` names, its shape `row[<key>_shape]` and
/// `want`.
fn array(row: &Value, key: &str, want: &[usize]) -> NpyArray {
    let file = row[format!("{key}_file")].as_str().expect("a file name");
    let a = read_npy(&data(file)).expect("the golden reads");
    let stated = &row[format!("{key}_shape")];
    let stated: Vec<usize> = stated
        .as_array()
        .expect("a shape")
        .iter()
        .map(count)
        .collect();
    assert_eq!(a.shape, stated, "{file}");
    assert_eq!(a.shape, want, "{file}");
    a
}

fn excitations(row: &Value) -> Excitations {
    Excitations {
        tda: numbers(&row["tda"]),
        tddft: numbers(&row["tddft"]),
    }
}

/// The SCF of the radical `name` under `functional` on the grid of `level`.
pub fn scf(name: &str, functional: &str, level: usize) -> Scf {
    let h = header();
    let c = case(&h, "cases", name);
    let row = find(&c["scf"], |r| {
        r["functional"] == functional && r["level"] == level
    });
    let nao = count(&c["nao"]);
    // The spin is the first axis, so the fastest.
    let both = array(row, "dm", &[2, nao, nao]).data;
    Scf {
        exact_exchange: number(&h["exact_exchange"][functional]),
        n_points: count(&row["n_points"]),
        energy: number(&row["energy"]),
        exc: number(&row["exc"]),
        exact_exchange_energy: number(&row["exact_exchange_energy"]),
        electrons: [0, 1].map(|s| number(&row["electrons"][s])),
        s_squared: number(&row["s_squared"]),
        a_plus_b_min: number(&row["a_plus_b_min"]),
        a_minus_b_min: number(&row["a_minus_b_min"]),
        cycles: count(&row["cycles"]),
        densities: [0, 1].map(|s| both.iter().skip(s).step_by(2).copied().collect()),
    }
}

/// The gradient of the radical `name` under `functional`.
pub fn gradient(name: &str, functional: &str) -> Gradient {
    let h = header();
    let c = case(&h, "cases", name);
    let row = find(&c["responses"], |r| r["functional"] == functional);
    let natm = c["z"].as_array().expect("charges").len();
    let table = array(row, "gradient", &[natm, 6]).data;
    let columns = |first: usize| {
        (0..natm)
            .map(|a| [0, 1, 2].map(|k| table[a + natm * (first + k)]))
            .collect()
    };
    Gradient {
        total: columns(0),
        xc: columns(3),
    }
}

/// The response of the radical `name` under `functional`.
pub fn response(name: &str, functional: &str) -> Response {
    let h = header();
    let c = case(&h, "cases", name);
    let row = find(&c["responses"], |r| r["functional"] == functional);
    let n = 3 * c["z"].as_array().expect("charges").len();
    let alpha = &row["polarizability"];
    Response {
        pairs: [0, 1].map(|s| count(&row["pairs"][s])),
        polarizability: [0, 1, 2].map(|k| [0, 1, 2].map(|l| number(&alpha[k][l]))),
        excitations: excitations(row),
        hessian: array(row, "hessian", &[n, n]).data,
        fixed_grid_hessian: array(row, "fixed_grid_hessian", &[n, n]).data,
    }
}

/// The lowest triplets of the closed shell `name` under `functional`, at
/// `common/ks_scf.rs`'s converged point of [`RESPONSE_LEVEL`].
pub fn triplets(name: &str, functional: &str) -> Excitations {
    let h = header();
    let c = case(&h, "closed_shells", name);
    excitations(find(&c["triplets"], |r| r["functional"] == functional))
}
