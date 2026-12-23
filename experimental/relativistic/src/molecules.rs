//! The milestone's fixed molecules and the reference files the tests read:
//! the Rust half of `reference/common.py`.
//!
//! `reference/data/molecules.json`, written by `reference/molecules.py`, is
//! the one table both sides read: water, H2S, HBr, formaldehyde and
//! thioformaldehyde, turned off every axis, and the atoms O, S and Br, in
//! bohr, each with its charge and multiplicity. [`load`] gives one as an
//! [`fb_basis::molecule::Molecule`]; [`TestMolecule::basis`] places it in
//! the carried cc-pVDZ, [`Contraction::Contracted`] as `fb_io::basis`
//! reads it or [`Contraction::Uncontracted`] ([`uncontracted`]), ready for
//! the integrals (primitive-normalized).
//!
//! A reference array is a column-major `.npy` under `reference/data/`, in
//! the tree's AO order and normalization (`common.py`'s `to_tree`), read by
//! [`read_reference`]; [`light_speed`] is PySCF's c, from
//! `reference/data/constants.json`, so both sides use one. The paths are
//! the manifest's, so a test runs from any directory.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::{BasisSet, BasisStamp, Primitive, ShellStamp};
use fb_core::error_handling::{Error, Result};
use fb_core::types::Double3;
use fb_io::npy::{NpyArray, read_npy};
use serde_json::Value;

/// Which form of the carried set a molecule is placed in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Contraction {
    /// The document's contractions, one shell per coefficient column.
    Contracted,
    /// Every distinct exponent of each l its own shell ([`uncontracted`]).
    Uncontracted,
}

impl Contraction {
    /// Both, contracted first.
    pub const ALL: [Contraction; 2] = [Contraction::Contracted, Contraction::Uncontracted];

    /// The spelling in reference file names, `common.py`'s
    /// `CONTRACTIONS`: `contracted`, `uncontracted`.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Contraction::Contracted => "contracted",
            Contraction::Uncontracted => "uncontracted",
        }
    }
}

/// One entry of `molecules.json`.
#[derive(Clone, Debug)]
pub struct TestMolecule {
    /// Its key (`water`, `hbr`, `o`, ...).
    pub name: String,
    /// The atoms in bohr, the charge and the multiplicity.
    pub molecule: Molecule,
    /// The carried basis's name, as `fb_io::basis::resolve_basis` takes it.
    pub basis_name: String,
}

impl TestMolecule {
    /// The molecule in its basis in `contraction`, placed and
    /// primitive-normalized, as `fb-integrals-host` takes it.
    ///
    /// # Errors
    ///
    /// The basis is not carried, or lacks one of the molecule's elements.
    pub fn basis(&self, contraction: Contraction) -> Result<BasisSet> {
        let stamp = fb_io::basis::resolve_basis(&self.basis_name)?;
        let stamp = match contraction {
            Contraction::Contracted => stamp,
            Contraction::Uncontracted => uncontracted(&stamp),
        };
        stamp.primitive_normalized().place(&self.molecule)
    }
}

/// `stamp` uncontracted: for each element, every distinct `(l, exponent)`
/// of its shells a one-primitive shell of coefficient 1 (over the
/// normalized primitive, as a basis file's are), l ascending, tightest
/// first. Duplicates are exact, as `fb_stamps::accd`'s primitives are.
#[must_use]
pub fn uncontracted(stamp: &BasisStamp) -> BasisStamp {
    let table: BTreeMap<i32, Vec<ShellStamp>> = stamp
        .element_shells()
        .iter()
        .map(|(&z, shells)| {
            let mut primitives: Vec<(i32, f64)> = shells
                .iter()
                .flat_map(|s| {
                    s.primitives()
                        .iter()
                        .map(move |p| (s.angular_momentum(), p.exponent))
                })
                .collect();
            primitives.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
            primitives.dedup();
            let shells = primitives
                .into_iter()
                .map(|(l, exponent)| {
                    ShellStamp::new(
                        l,
                        vec![Primitive {
                            exponent,
                            coefficient: 1.0,
                        }],
                    )
                })
                .collect();
            (z, shells)
        })
        .collect();
    BasisStamp::new(table, format!("{} uncontracted", stamp.name()))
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

/// PySCF's speed of light, `pyscf.lib.param.LIGHT_SPEED`, from
/// `reference/data/constants.json`.
///
/// # Errors
///
/// The file cannot be read or carries no `LIGHT_SPEED`.
pub fn light_speed() -> Result<f64> {
    read_json("constants.json")?
        .get("LIGHT_SPEED")
        .and_then(Value::as_f64)
        .ok_or_else(|| Error::config("constants.json carries no LIGHT_SPEED"))
}

/// Every molecule's name, in `molecules.json`'s `order`.
///
/// # Errors
///
/// `molecules.json` cannot be read or has no `order`.
pub fn names() -> Result<Vec<String>> {
    let table = read_json("molecules.json")?;
    let order = table
        .get("order")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::config("molecules.json has no order"))?;
    order
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| Error::config("an order entry is not a string"))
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
    let basis_name = table
        .get("basis")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::config("molecules.json has no basis"))?
        .to_owned();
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
    })
}

/// Every molecule of `molecules.json`, in its order.
///
/// # Errors
///
/// [`names`]' or [`load`]'s.
pub fn all() -> Result<Vec<TestMolecule>> {
    names()?.iter().map(|name| load(name)).collect()
}
