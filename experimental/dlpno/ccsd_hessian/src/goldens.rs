//! The canonical frozen-core DF-CCSD Hessians and frequencies (#6574): the
//! Rust half of `reference/hessian.py`, whose files
//! `reference/data/README.md` lays out.
//!
//! - [`canonical_hessian`]: the nuclear Hessian of the correlation energy, by
//!   differences of its analytic gradient: what the DLPNO Hessian is at zero
//!   thresholds.
//! - [`canonical_frequencies`]: the harmonic frequencies of the DF-RHF
//!   Hessian, alone and with that one added.
//!
//! `notes/goldens.md` is the account.

use std::path::{Path, PathBuf};

use fb_core::error_handling::{Error, Result};
use fb_dlpno_mp2::molecules;
use serde_json::Value;

/// The molecules that have a golden. Butane's files, by hand once and no
/// gate (`reference/symmetric.py`), are read the same way.
pub const NAMES: [&str; 2] = ["h2o", "h2o_dimer"];

/// One molecule's canonical DF-CCSD correlation Hessian.
#[derive(Clone, Debug)]
pub struct CanonicalHessian {
    /// The two steps of the four-point difference, bohr.
    pub steps: [f64; 2],
    /// `max |H − Hᵀ|`: the matrix is as differenced, not symmetrized.
    pub asymmetry: f64,
    /// The largest element of either index summed over the atoms.
    pub sum_rule: f64,
    /// `∂E_corr/∂x` at the molecule's own geometry, hartree per bohr, at
    /// `3 A + k`: the analytic gradient that is differenced.
    pub gradient: Vec<f64>,
    /// `∂²E_corr/∂x∂y`, hartree/bohr², at `x + 3N y`, y the differenced
    /// coordinate.
    pub hessian: Vec<f64>,
}

/// One molecule's harmonic frequencies, the translations and rotations
/// projected out: cm⁻¹, ascending, an imaginary one negative.
#[derive(Clone, Debug)]
pub struct CanonicalFrequencies {
    /// Each atom's mass, daltons.
    pub masses: Vec<f64>,
    /// The DF-RHF Hessian's.
    pub rhf: Vec<f64>,
    /// The same with the symmetrized [`CanonicalHessian::hessian`] added.
    pub total: Vec<f64>,
}

/// `reference/data/`, under the manifest.
#[must_use]
pub fn reference_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("reference")
        .join("data")
}

/// The canonical correlation Hessian of `name`, one of [`NAMES`] or butane.
///
/// # Errors
///
/// The file cannot be read or parsed, lacks a field, or holds a matrix that
/// is not `3N × 3N` or a gradient that is not `3N`.
pub fn canonical_hessian(name: &str) -> Result<CanonicalHessian> {
    let file = File::read("hessian", name)?;
    let n = 3 * atoms(name)?;
    let rows: Vec<Vec<f64>> = file.json["hessian"]
        .as_array()
        .and_then(|rows| rows.iter().map(numbers).collect())
        .filter(|rows: &Vec<Vec<f64>>| rows.len() == n && rows.iter().all(|r| r.len() == n))
        .ok_or_else(|| file.bad("hessian"))?;
    let steps = file.list("steps", 2)?;
    Ok(CanonicalHessian {
        steps: [steps[0], steps[1]],
        asymmetry: file.number("asymmetry")?,
        sum_rule: file.number("sum_rule")?,
        gradient: file.list("gradient", n)?,
        hessian: (0..n * n).map(|at| rows[at % n][at / n]).collect(),
    })
}

/// The canonical harmonic frequencies of `name`, one of [`NAMES`] or butane.
///
/// # Errors
///
/// The file cannot be read or parsed, or holds other than one mass an atom
/// and `3N − 6` frequencies of each kind.
pub fn canonical_frequencies(name: &str) -> Result<CanonicalFrequencies> {
    let file = File::read("frequencies", name)?;
    let natoms = atoms(name)?;
    let modes = 3 * natoms - 6;
    Ok(CanonicalFrequencies {
        masses: file.list("masses", natoms)?,
        rhf: file.list("rhf", modes)?,
        total: file.list("total", modes)?,
    })
}

fn atoms(name: &str) -> Result<usize> {
    Ok(molecules::load(name)?.molecule.natoms() as usize)
}

/// One golden, parsed.
struct File {
    path: PathBuf,
    json: Value,
}

impl File {
    fn read(kind: &str, name: &str) -> Result<File> {
        let path = reference_dir().join(kind).join(format!("{name}.json"));
        let text = std::fs::read_to_string(&path)
            .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
        let json = serde_json::from_str(&text)
            .map_err(|e| Error::io(format!("'{}': {e}", path.display())))?;
        Ok(File { path, json })
    }

    fn bad(&self, what: &str) -> Error {
        Error::config(format!("'{}': bad {what}", self.path.display()))
    }

    fn number(&self, key: &str) -> Result<f64> {
        self.json[key].as_f64().ok_or_else(|| self.bad(key))
    }

    /// The `n` numbers at `key`.
    fn list(&self, key: &str, n: usize) -> Result<Vec<f64>> {
        numbers(&self.json[key])
            .filter(|x| x.len() == n)
            .ok_or_else(|| self.bad(key))
    }
}

/// `value` as a list of numbers, if every entry is one.
fn numbers(value: &Value) -> Option<Vec<f64>> {
    value.as_array()?.iter().map(Value::as_f64).collect()
}
