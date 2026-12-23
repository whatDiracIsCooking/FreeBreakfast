//! The milestone's fixed molecules and the reference files the tests read:
//! the Rust half of `reference/common.py`.
//!
//! `reference/data/molecules.json`, written by `reference/harness.py`, is
//! the one table both sides read: water, formaldehyde and H2S, closed-shell
//! singlets, and triplet methylene and the OH radical, at `experimental/relativistic`'s geometries (turned off every
//! axis and shifted), in bohr, with the orbital set's and the fitting set's
//! names. [`load`] gives one as an [`fb_basis::molecule::Molecule`];
//! [`TestMolecule::basis`] places it in the carried cc-pVDZ and
//! [`TestMolecule::aux`] in the carried cc-pVDZ-JKFIT, each
//! primitive-normalized, as `fb-integrals-host` takes a set.
//!
//! A reference array is a column-major `.npy` under `reference/data/`, in
//! the tree's AO order and normalization (`common.py`'s `to_tree`), read by
//! [`read_reference`]; [`read_json`] reads a module's JSON beside it. The
//! paths are the manifest's, so a test runs from any directory.

use std::path::{Path, PathBuf};

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::error_handling::{Error, Result};
use fb_core::types::Double3;
use fb_io::npy::{NpyArray, read_npy};
use serde_json::Value;

/// One entry of `molecules.json`.
#[derive(Clone, Debug)]
pub struct TestMolecule {
    /// Its key (`water`, `formaldehyde`, `h2s`).
    pub name: String,
    /// The atoms in bohr, the charge and the multiplicity.
    pub molecule: Molecule,
    /// The orbital set's name, as `fb_io::basis::resolve_basis` takes it.
    pub basis_name: String,
    /// The fitting set's name, as `fb_io::basis::resolve_aux_basis` takes
    /// it.
    pub aux_name: String,
}

impl TestMolecule {
    /// The molecule in its orbital set, placed and primitive-normalized.
    ///
    /// # Errors
    ///
    /// The set is not carried, or lacks one of the molecule's elements.
    pub fn basis(&self) -> Result<BasisSet> {
        fb_io::basis::resolve_basis(&self.basis_name)?
            .primitive_normalized()
            .place(&self.molecule)
    }

    /// The molecule in its fitting set, placed and primitive-normalized:
    /// the `aux` of the metric and the three-centre integrals.
    ///
    /// # Errors
    ///
    /// The set is not carried, or lacks one of the molecule's elements.
    pub fn aux(&self) -> Result<BasisSet> {
        fb_io::basis::resolve_aux_basis(&self.aux_name)?
            .primitive_normalized()
            .place(&self.molecule)
    }
}

/// `reference/data/`, under the manifest.
#[must_use]
pub fn reference_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("reference")
        .join("data")
}

/// `reference/data/<relative>`, parsed as JSON.
///
/// # Errors
///
/// The file cannot be read or is not JSON.
pub fn read_json(relative: &str) -> Result<Value> {
    let path = reference_dir().join(relative);
    let text = std::fs::read_to_string(&path)
        .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| Error::io(format!("'{}': {e}", path.display())))
}

/// The array `reference/data/<relative>.npy`, its data column-major (first
/// axis fastest) whatever the file's order.
///
/// # Errors
///
/// The file cannot be read or is not a float64 `.npy`.
pub fn read_reference(relative: &str) -> Result<NpyArray> {
    read_npy(&reference_dir().join(format!("{relative}.npy")))
}

/// Every closed-shell molecule's name, in `molecules.json`'s `order`.
///
/// # Errors
///
/// `molecules.json` cannot be read or has no `order`.
pub fn names() -> Result<Vec<String>> {
    listed("order")
}

/// The names under `key` of `molecules.json`.
fn listed(key: &str) -> Result<Vec<String>> {
    let table = read_json("molecules.json")?;
    let list = table
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| Error::config(format!("molecules.json has no {key}")))?;
    list.iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| Error::config(format!("an entry of {key} is not a string")))
        })
        .collect()
}

/// The molecule `name` of `molecules.json`.
///
/// # Errors
///
/// `molecules.json` cannot be read, has no such entry, or the entry is
/// malformed (an unknown element, a position not three numbers).
pub fn load(name: &str) -> Result<TestMolecule> {
    let table = read_json("molecules.json")?;
    let bad = |what: &str| Error::config(format!("molecules.json: {name}: {what}"));
    let string = |key: &str| {
        table
            .get(key)
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| Error::config(format!("molecules.json has no {key}")))
    };
    let (basis_name, aux_name) = (string("basis")?, string("aux_basis")?);
    let entry = table
        .get("molecules")
        .and_then(|m| m.get(name))
        .ok_or_else(|| bad("no such molecule"))?;
    let integer = |key: &str| {
        entry
            .get(key)
            .and_then(Value::as_i64)
            .and_then(|v| i32::try_from(v).ok())
            .ok_or_else(|| bad(key))
    };
    let atoms = entry
        .get("atoms")
        .and_then(Value::as_array)
        .ok_or_else(|| bad("no atoms"))?
        .iter()
        .map(|atom| {
            let symbol = atom
                .get(0)
                .and_then(Value::as_str)
                .ok_or_else(|| bad("an atom's symbol"))?;
            let element = Element::from_symbol(symbol);
            if element == Element::Sentinel {
                return Err(bad(&format!("unknown element {symbol}")));
            }
            let r: Vec<f64> = atom
                .get(1)
                .and_then(Value::as_array)
                .map(|xyz| xyz.iter().filter_map(Value::as_f64).collect())
                .unwrap_or_default();
            let [x, y, z] = r[..] else {
                return Err(bad(&format!("{symbol}'s position")));
            };
            Ok(Atom {
                position: Double3 { x, y, z },
                element,
            })
        })
        .collect::<Result<Vec<Atom>>>()?;
    Ok(TestMolecule {
        name: name.to_owned(),
        molecule: Molecule::new(atoms, integer("charge")?, integer("multiplicity")?),
        basis_name,
        aux_name,
    })
}

/// Every closed-shell molecule of `molecules.json`, in its `order`.
///
/// # Errors
///
/// [`names`]' or [`load`]'s.
pub fn all() -> Result<Vec<TestMolecule>> {
    names()?.iter().map(|name| load(name)).collect()
}

/// Every open-shell molecule of `molecules.json`, in its `open_shell` order:
/// triplet methylene and the OH radical, for [`crate::uhf`]. A list of its
/// own, so [`all`] stays what a closed-shell SCF takes.
///
/// # Errors
///
/// `molecules.json` cannot be read or has no `open_shell`, or [`load`]'s.
pub fn open_shell() -> Result<Vec<TestMolecule>> {
    listed("open_shell")?
        .iter()
        .map(|name| load(name))
        .collect()
}
