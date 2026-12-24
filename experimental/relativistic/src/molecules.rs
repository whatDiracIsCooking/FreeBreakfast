//! The milestone's fixed molecules and the reference files the tests read:
//! the Rust half of `reference/common.py`.
//!
//! `reference/data/molecules.json`, written by `reference/molecules.py`, is
//! the one table both sides read: water, H2S, HBr, HI, TlH, AuH,
//! formaldehyde and thioformaldehyde, turned off every axis, and the atoms
//! O, S, Br, I, Tl and Au, in bohr, each with its charge and multiplicity.
//! [`load`] gives one as an [`fb_basis::molecule::Molecule`].
//!
//! A case has two axes. The set, [`BasisName`]: the carried cc-pVDZ
//! (milestone 103's one set, which stops at Kr), or x2c-SVPall and
//! x2c-SVPall-2c (H, Br, I, Au and Tl; the first contracted for a spin-free
//! Hamiltonian, the second for one with spin-orbit coupling), read by path
//! from `reference/data/basis/`. [`names_in`] says which molecules a set
//! runs. The form,
//! [`Contraction`]: [`Contraction::Contracted`] as `fb_io::basis` reads
//! the document, or [`Contraction::Uncontracted`] ([`uncontracted`]).
//! [`TestMolecule::basis_in`] places a molecule in both, ready for the
//! integrals (primitive-normalized); [`TestMolecule::basis`] is its
//! cc-pVDZ. [`TestMolecule::case`] is the case's reference-file stem,
//! `common.py`'s `TreeMole.case`. [`TestMolecule::aux_in`] places it in the
//! set's fitting set, one per orbital set ([`BasisName::aux_stamp`]).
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

/// Which set a molecule is placed in: the second axis beside
/// [`Contraction`], `common.py`'s `basis=`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BasisName {
    /// cc-pVDZ as the binary carries it (`data/basis/cc-pVDZ.json`):
    /// H through Kr.
    CcPvdz,
    /// x2c-SVPall, the Basis Set Exchange's document for H, Br, I, Au and
    /// Tl, `reference/data/basis/x2c-SVPall.json`, read by path.
    X2cSvpAll,
    /// x2c-SVPall-2c, x2c-SVPall with more p and d primitives and
    /// functions, contracted for two-component use, the same elements,
    /// `reference/data/basis/x2c-SVPall-2c.json`, read by path.
    X2cSvpAll2c,
}

impl BasisName {
    /// All three, cc-pVDZ first, `common.py`'s `BASES`.
    pub const ALL: [BasisName; 3] = [
        BasisName::CcPvdz,
        BasisName::X2cSvpAll,
        BasisName::X2cSvpAll2c,
    ];

    /// The set's name, `common.py`'s `basis=` and a key of
    /// `molecules.json`'s `sets`: `cc-pVDZ`, `x2c-SVPall`,
    /// `x2c-SVPall-2c`.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            BasisName::CcPvdz => "cc-pVDZ",
            BasisName::X2cSvpAll => "x2c-SVPall",
            BasisName::X2cSvpAll2c => "x2c-SVPall-2c",
        }
    }

    /// The set as `fb_io::basis::resolve_basis` reads it, contracted: by
    /// name from the compiled-in table (cc-pVDZ), or by path (the two x2c
    /// sets, which come back unnamed, as every path-read set does).
    ///
    /// # Errors
    ///
    /// The document cannot be read or parsed.
    pub fn stamp(self) -> Result<BasisStamp> {
        match self {
            BasisName::CcPvdz => fb_io::basis::resolve_basis(self.label()),
            BasisName::X2cSvpAll | BasisName::X2cSvpAll2c => read_document(self.label()),
        }
    }

    /// The set's fitting set, `common.py`'s `AUX_FILES`, for both of its
    /// contractions: the carried cc-pVDZ-JKFIT for cc-pVDZ, and for the two
    /// x2c sets the generated acCD document beside them,
    /// `reference/data/basis/<label>-acCD.json`
    /// (`fb_stamps::accd::contracted_shells` of the contracted set, written
    /// by `tests/harness.rs`' `write_fitting_sets`).
    ///
    /// # Errors
    ///
    /// The document cannot be read or parsed.
    pub fn aux_stamp(self) -> Result<BasisStamp> {
        match self {
            BasisName::CcPvdz => fb_io::basis::resolve_aux_basis("cc-pVDZ-JKFIT"),
            BasisName::X2cSvpAll | BasisName::X2cSvpAll2c => {
                read_document(&format!("{}-acCD", self.label()))
            }
        }
    }
}

/// `reference/data/basis/<name>.json` as a contracted stamp.
fn read_document(name: &str) -> Result<BasisStamp> {
    fb_io::basis::read_basis(&reference_dir().join("basis").join(format!("{name}.json")))
}

/// One entry of `molecules.json`.
#[derive(Clone, Debug)]
pub struct TestMolecule {
    /// Its key (`water`, `hbr`, `o`, ...).
    pub name: String,
    /// The atoms in bohr, the charge and the multiplicity.
    pub molecule: Molecule,
    /// The default set's name, `molecules.json`'s `basis`
    /// ([`BasisName::CcPvdz`]'s label), as `fb_io::basis::resolve_basis`
    /// takes it.
    pub basis_name: String,
}

impl TestMolecule {
    /// The molecule in its default set, cc-pVDZ, in `contraction`: placed
    /// and primitive-normalized, as `fb-integrals-host` takes it.
    ///
    /// # Errors
    ///
    /// The basis is not carried, or lacks one of the molecule's elements.
    pub fn basis(&self, contraction: Contraction) -> Result<BasisSet> {
        place(
            fb_io::basis::resolve_basis(&self.basis_name)?,
            contraction,
            &self.molecule,
        )
    }

    /// The molecule in `set`, in `contraction`: placed and
    /// primitive-normalized, as `fb-integrals-host` takes it.
    /// `basis_in(BasisName::CcPvdz, c)` is `basis(c)`.
    ///
    /// # Errors
    ///
    /// The set cannot be read, or lacks one of the molecule's elements
    /// (cc-pVDZ has no I; the x2c sets carry H, Br, I, Au and Tl only).
    pub fn basis_in(&self, set: BasisName, contraction: Contraction) -> Result<BasisSet> {
        place(set.stamp()?, contraction, &self.molecule)
    }

    /// The molecule in `set`'s fitting set ([`BasisName::aux_stamp`]),
    /// placed and primitive-normalized: the `aux` of the metric `(P|Q)` and
    /// of `fb_host_scf`'s three-centre integrals, `common.py`'s `aux`.
    ///
    /// # Errors
    ///
    /// The set cannot be read, or lacks one of the molecule's elements.
    pub fn aux_in(&self, set: BasisName) -> Result<BasisSet> {
        place(set.aux_stamp()?, Contraction::Contracted, &self.molecule)
    }

    /// The stem of this case's reference files: `<name>_<contraction>` in
    /// cc-pVDZ (milestone 103's names), `<name>_<set>_<contraction>` in
    /// another set, the set's label lowercased (`hi_x2c-svpall_contracted`);
    /// `common.py`'s `TreeMole.case`.
    #[must_use]
    pub fn case(&self, set: BasisName, contraction: Contraction) -> String {
        self.stem(set, contraction.label())
    }

    /// The stem of the reference files over the case's fitting set
    /// ([`TestMolecule::aux_in`]), `aux` in the contraction's place:
    /// `hi_x2c-svpall_aux`, `common.py`'s `aux(...).case`.
    #[must_use]
    pub fn aux_case(&self, set: BasisName) -> String {
        self.stem(set, "aux")
    }

    fn stem(&self, set: BasisName, form: &str) -> String {
        match set {
            BasisName::CcPvdz => format!("{}_{form}", self.name),
            BasisName::X2cSvpAll | BasisName::X2cSvpAll2c => {
                format!("{}_{}_{form}", self.name, set.label().to_lowercase())
            }
        }
    }
}

/// `stamp` in `contraction`, primitive-normalized, placed on `molecule`.
fn place(stamp: BasisStamp, contraction: Contraction, molecule: &Molecule) -> Result<BasisSet> {
    let stamp = match contraction {
        Contraction::Contracted => stamp,
        Contraction::Uncontracted => uncontracted(&stamp),
    };
    stamp.primitive_normalized().place(molecule)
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

/// The molecules `set` runs, in `molecules.json`'s `sets` (cc-pVDZ
/// milestone 103's eight, the x2c sets the heavy ones), in that list's order.
///
/// # Errors
///
/// `molecules.json` cannot be read or has no list for `set`.
pub fn names_in(set: BasisName) -> Result<Vec<String>> {
    let table = read_json("molecules.json")?;
    let list = table
        .get("sets")
        .and_then(|sets| sets.get(set.label()))
        .and_then(Value::as_array)
        .ok_or_else(|| Error::config(format!("molecules.json has no sets.{}", set.label())))?;
    list.iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| Error::config("a sets entry is not a string"))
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

/// Every molecule of `molecules.json`, in its order. Not every one is in
/// every set: [`names_in`] says which a set runs.
///
/// # Errors
///
/// [`names`]' or [`load`]'s.
pub fn all() -> Result<Vec<TestMolecule>> {
    names()?.iter().map(|name| load(name)).collect()
}
