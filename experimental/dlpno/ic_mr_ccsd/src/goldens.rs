//! The DF-CASSCF references, the Rust half of `reference/references.py`:
//! `reference/data/molecules.json` holds each case's geometry and basis, and
//! `reference/data/<case>/` its orbitals, its CI vector and its energy.
//!
//! [`load`] reads a committed case, [`load_in`] one that the generator wrote
//! elsewhere (`--out`). [`dense`] reads what `reference/dense.py` wrote of a
//! committed one.

use std::path::{Path, PathBuf};

use fb_core::error_handling::{Error, Result};
use fb_dlpno_mp2::molecules::{TestMolecule, names_in};
use fb_io::npy::read_npy;
use serde_json::Value;

/// One case: the lowest singlet's state-specific DF-CASSCF over
/// cc-pVDZ-JKFIT, or its DF-RHF without active orbitals. Arrays are
/// column-major, the AO rows in the tree's order and normalization.
#[derive(Clone, Debug)]
pub struct Reference {
    /// The geometry and the two carried sets.
    pub molecule: TestMolecule,
    /// AOs.
    pub nao: usize,
    /// Molecular orbitals.
    pub nmo: usize,
    /// Fitting functions.
    pub naux: usize,
    /// Frozen orbitals, one for each C and O.
    pub n_frozen: usize,
    /// Correlated doubly occupied orbitals.
    pub n_core: usize,
    /// Active orbitals.
    pub n_active: usize,
    /// Virtual orbitals.
    pub n_virtual: usize,
    /// Active electrons, half of each spin.
    pub n_active_electrons: usize,
    /// `⟨0|H|0⟩`, the nuclear repulsion in it, hartree.
    pub e_ref: f64,
    /// The nuclear repulsion, hartree.
    pub e_nuc: f64,
    /// The orbitals, `nao × nmo`: frozen, core, active, virtual.
    pub c: Vec<f64>,
    /// The normalised CI vector over PySCF's (alpha, beta) strings of the
    /// active orbitals, `n_strings × n_strings`, symmetric; a single 1
    /// without active orbitals.
    pub ci: Vec<f64>,
}

impl Reference {
    /// The orbitals `first..first + count`.
    fn columns(&self, first: usize, count: usize) -> &[f64] {
        &self.c[self.nao * first..self.nao * (first + count)]
    }

    /// The frozen orbitals, `nao × n_frozen`.
    #[must_use]
    pub fn frozen(&self) -> &[f64] {
        self.columns(0, self.n_frozen)
    }

    /// The correlated doubly occupied orbitals, `nao × n_core`.
    #[must_use]
    pub fn core(&self) -> &[f64] {
        self.columns(self.n_frozen, self.n_core)
    }

    /// The active orbitals, `nao × n_active`.
    #[must_use]
    pub fn active(&self) -> &[f64] {
        self.columns(self.n_frozen + self.n_core, self.n_active)
    }

    /// Every orbital that is not virtual, frozen, core, active: `nao ×
    /// (n_frozen + n_core + n_active)`.
    #[must_use]
    pub fn internal(&self) -> &[f64] {
        self.columns(0, self.nmo - self.n_virtual)
    }

    /// The virtual orbitals, `nao × n_virtual`.
    #[must_use]
    pub fn virtuals(&self) -> &[f64] {
        self.columns(self.nmo - self.n_virtual, self.n_virtual)
    }

    /// The strings of one spin, C(`n_active`, `n_active_electrons` / 2).
    #[must_use]
    pub fn n_strings(&self) -> usize {
        strings(self.n_active, self.n_active_electrons / 2)
    }
}

/// The ways to put `electrons` in `orbitals`; 0 when there are too many.
fn strings(orbitals: usize, electrons: usize) -> usize {
    (0..electrons).fold(1, |n, k| n * orbitals.saturating_sub(k) / (k + 1))
}

/// `reference/data/`, under the manifest.
#[must_use]
pub fn reference_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("reference")
        .join("data")
}

/// Every committed case's name, in the table's order.
///
/// # Errors
///
/// The table cannot be read.
pub fn names() -> Result<Vec<String>> {
    names_in(&reference_dir())
}

/// The committed case `name`.
///
/// # Errors
///
/// [`load_in`]'s.
pub fn load(name: &str) -> Result<Reference> {
    load_in(&reference_dir(), name)
}

/// The dense method's numbers for the committed case `name`, its
/// `dense.json` (`reference/dense.py`).
///
/// # Errors
///
/// The case has none, or it is not JSON.
pub fn dense(name: &str) -> Result<Value> {
    read_json(&reference_dir().join(name).join("dense.json"))
}

/// `path`, parsed as JSON.
fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| Error::io(format!("'{}': {e}", path.display())))
}

/// The case `name` under `dir`.
///
/// # Errors
///
/// A file cannot be read or parsed, the table or the header lacks a field,
/// the header's counts disagree, or an array's shape is not the header's.
pub fn load_in(dir: &Path, name: &str) -> Result<Reference> {
    let molecule = fb_dlpno_mp2::molecules::load_in(dir, name)?;
    let folder = dir.join(name);
    let path = folder.join("reference.json");
    let header = read_json(&path)?;
    let bad = |what: &str| Error::config(format!("{}: {what}", path.display()));
    let count = |key: &str| {
        header[key]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| bad(&format!("no {key}")))
    };
    let energy = |key: &str| {
        header[key]
            .as_f64()
            .ok_or_else(|| bad(&format!("no {key}")))
    };
    let mut reference = Reference {
        molecule,
        nao: count("nao")?,
        nmo: count("nmo")?,
        naux: count("naux")?,
        n_frozen: count("n_frozen")?,
        n_core: count("n_core")?,
        n_active: count("n_active")?,
        n_virtual: count("n_virtual")?,
        n_active_electrons: count("n_active_electrons")?,
        e_ref: energy("e_ref")?,
        e_nuc: energy("e_nuc")?,
        c: Vec::new(),
        ci: Vec::new(),
    };
    let r = &reference;
    if r.n_frozen + r.n_core + r.n_active + r.n_virtual != r.nmo {
        return Err(bad("the orbital classes do not add up to nmo"));
    }
    if !r.n_active_electrons.is_multiple_of(2) || r.n_active_electrons > 2 * r.n_active {
        return Err(bad("the active electrons are no singlet's"));
    }
    let n_strings = r.n_strings();
    let array = |key: &str, want: [usize; 2]| -> Result<Vec<f64>> {
        let stated: Option<Vec<usize>> = header["shapes"][key].as_array().map(|list| {
            list.iter()
                .filter_map(Value::as_u64)
                .filter_map(|n| usize::try_from(n).ok())
                .collect()
        });
        let got = read_npy(&folder.join(format!("{key}.npy")))?;
        if got.shape != want || stated.as_deref() != Some(&want) {
            return Err(bad(&format!(
                "{key}.npy has shape {:?}, the header states {stated:?} and its counts give {want:?}",
                got.shape
            )));
        }
        Ok(got.data)
    };
    let c = array("c", [r.nao, r.nmo])?;
    let ci = array("ci", [n_strings, n_strings])?;
    reference.c = c;
    reference.ci = ci;
    Ok(reference)
}
