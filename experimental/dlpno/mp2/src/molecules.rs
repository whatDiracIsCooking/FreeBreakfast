//! The milestone's fixed molecules, their SCF and their SCF goldens: the
//! Rust half of `reference/common.py`.
//!
//! `reference/data/molecules.json`, written by `reference/molecules.py`, is
//! the one table both sides read: water, the water dimer at equilibrium
//! and at an O–O distance of 30 and 60 bohr, n-butane and n-octane, in
//! bohr, each with its charge and multiplicity, and the two carried sets'
//! names. [`load`] gives one as a [`TestMolecule`]: its
//! [`fb_basis::molecule::Molecule`], and through [`TestMolecule::basis`]
//! and [`TestMolecule::aux_basis`] the carried cc-pVDZ and cc-pVDZ-JKFIT
//! placed on it, primitive-normalized, as `fb-integrals-host` takes them.
//!
//! [`TestMolecule::golden`] reads `reference/data/molecules/<name>/`: the
//! DF-RHF orbitals and their energies, the overlap, the frozen-core and
//! occupied counts, E(RHF) and the canonical frozen-core DF-MP2
//! correlation energy over cc-pVDZ-JKFIT ([`Golden`]). Every array is
//! column-major in the tree's AO order and normalization (`common.py`).
//!
//! [`TestMolecule::computed`] gives the same struct without a golden: the
//! DF-RHF of `fb-host-scf` over the same two sets, which is what
//! [`crate::energy::orbitals`] starts from. The golden is the reference it
//! is held to (`tests/reference.rs`) and the source of the canonical
//! correlation energy, which an SCF does not have.
//!
//! The `_in` functions read the same layout from another directory (the
//! scaling run's untracked alkanes); the rest read `reference/data/` under
//! the manifest, so a test runs from any directory.

use std::path::{Path, PathBuf};

use fb_basis::BasisSet;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_core::error_handling::{Error, Result};
use fb_core::types::Double3;
use fb_host_scf::rhf::{Options, core_hamiltonian, rhf};
use fb_integrals_host::s_overlap::overlap;
use fb_io::npy::{NpyArray, read_npy};
use serde_json::Value;

use crate::linalg::unpack_lower;

/// One entry of a `molecules.json`.
#[derive(Clone, Debug)]
pub struct TestMolecule {
    /// Its key (`h2o`, `h2o_dimer_30`, `octane`, ...).
    pub name: String,
    /// The atoms in bohr, the charge and the multiplicity.
    pub molecule: Molecule,
    /// The orbital basis's name, as `fb_io::basis::resolve_basis` takes it.
    pub basis_name: String,
    /// The fitting set's name, as `fb_io::basis::resolve_aux_basis` takes
    /// it.
    pub aux_basis_name: String,
    /// The directory holding `molecules.json` and `molecules/<name>/`.
    pub dir: PathBuf,
}

impl TestMolecule {
    /// The molecule in its orbital basis, placed and primitive-normalized.
    ///
    /// # Errors
    ///
    /// The basis is not carried, or lacks one of the molecule's elements.
    pub fn basis(&self) -> Result<BasisSet> {
        fb_io::basis::resolve_basis(&self.basis_name)?
            .primitive_normalized()
            .place(&self.molecule)
    }

    /// The molecule in its fitting set, placed and primitive-normalized.
    ///
    /// # Errors
    ///
    /// The set is not carried, or lacks one of the molecule's elements.
    pub fn aux_basis(&self) -> Result<BasisSet> {
        fb_io::basis::resolve_aux_basis(&self.aux_basis_name)?
            .primitive_normalized()
            .place(&self.molecule)
    }

    /// The molecule's golden, `molecules/<name>/` under its directory.
    ///
    /// # Errors
    ///
    /// [`Golden::read`]'s.
    pub fn golden(&self) -> Result<Golden> {
        Golden::read(&self.dir.join("molecules").join(&self.name))
    }

    /// The molecule's own DF-RHF (`fb_host_scf::rhf` at its default
    /// tolerance, the SCF residual's largest element under 1e-9), in the
    /// golden's conventions: the orbitals run core, valence, virtual, and
    /// each column's largest element is positive. `e_corr_df_mp2` is
    /// `None`. Nothing under `molecules/<name>/` is read.
    ///
    /// # Errors
    ///
    /// The bases', an element past Ne (its frozen core is not decided
    /// here), and `fb_host_scf::rhf`'s: not a closed-shell singlet, or an
    /// SCF that does not converge.
    pub fn computed(&self) -> Result<Golden> {
        let n_frozen = self
            .molecule
            .atoms()
            .iter()
            .map(|atom| match atom.element.z() {
                1..=2 => Ok(0),
                3..=10 => Ok(1),
                _ => Err(Error::config(format!(
                    "{}: no frozen core is decided for {}",
                    self.name,
                    atom.element.symbol()
                ))),
            })
            .sum::<Result<usize>>()?;
        let (basis, aux) = (self.basis()?, self.aux_basis()?);
        let core = core_hamiltonian(&basis, &self.molecule);
        let scf = rhf(
            &self.molecule,
            &basis,
            &aux,
            &core,
            None,
            &Options::default(),
        )?;
        let nao = basis.nao_sphe() as usize;
        let nmo = scf.nmo();
        let mut c = scf.c;
        for column in c.chunks_exact_mut(nao) {
            let largest = column
                .iter()
                .fold(0.0_f64, |m, &x| if x.abs() > m.abs() { x } else { m });
            if largest < 0.0 {
                column.iter_mut().for_each(|x| *x = -*x);
            }
        }
        Ok(Golden {
            nao,
            nmo,
            naux: aux.nao_sphe() as usize,
            n_frozen,
            n_occupied: scf.occupied,
            e_rhf: scf.energy,
            e_nuc: nuclear_repulsion_energy(&self.molecule),
            e_corr_df_mp2: None,
            s: unpack_lower(nao, &overlap(&basis)),
            c,
            mo_energy: scf.orbital_energies,
        })
    }
}

/// One molecule's SCF reference: what `reference/molecules.py` writes into
/// `molecules/<name>/`, or the same computed here
/// ([`TestMolecule::computed`]). Arrays are column-major; AO rows in the
/// tree's order and normalization. The orbitals run core, valence, virtual.
#[derive(Clone, Debug)]
pub struct Golden {
    /// AOs (cc-pVDZ, spherical).
    pub nao: usize,
    /// Molecular orbitals.
    pub nmo: usize,
    /// Fitting functions (cc-pVDZ-JKFIT, spherical).
    pub naux: usize,
    /// Frozen core orbitals, the first `n_frozen` (1s of C and O).
    pub n_frozen: usize,
    /// Doubly occupied orbitals, core included.
    pub n_occupied: usize,
    /// The DF-RHF energy, hartree.
    pub e_rhf: f64,
    /// The nuclear repulsion, hartree.
    pub e_nuc: f64,
    /// The canonical frozen-core DF-MP2 correlation energy over the same
    /// fitting set, hartree: the golden's; `None` if computed.
    pub e_corr_df_mp2: Option<f64>,
    /// The AO overlap, `nao × nao`.
    pub s: Vec<f64>,
    /// The orbital coefficients, `nao × nmo`.
    pub c: Vec<f64>,
    /// The orbital energies, ascending, `nmo`.
    pub mo_energy: Vec<f64>,
}

impl Golden {
    /// The golden in `folder`: `golden.json` (the header) and `s.npy`,
    /// `c.npy`, `mo_energy.npy`, each checked against the header's shape.
    ///
    /// # Errors
    ///
    /// A file cannot be read or parsed, the header lacks a field, or an
    /// array's shape is not the header's.
    pub fn read(folder: &Path) -> Result<Golden> {
        let header = read_json_file(&folder.join("golden.json"))?;
        let where_ = folder.display().to_string();
        let count = |key: &str| {
            header
                .get(key)
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| Error::config(format!("{where_}: golden.json has no {key}")))
        };
        let energy = |key: &str| {
            header
                .get(key)
                .and_then(Value::as_f64)
                .ok_or_else(|| Error::config(format!("{where_}: golden.json has no {key}")))
        };
        let array = |key: &str| -> Result<Vec<f64>> {
            let want = header_shape(&header, key).ok_or_else(|| {
                Error::config(format!("{where_}: golden.json has no shape {key}"))
            })?;
            let got = read_npy(&folder.join(format!("{key}.npy")))?;
            if got.shape != want {
                return Err(Error::config(format!(
                    "{where_}/{key}.npy: shape {:?}, header {want:?}",
                    got.shape
                )));
            }
            Ok(got.data)
        };
        Ok(Golden {
            nao: count("nao")?,
            nmo: count("nmo")?,
            naux: count("naux")?,
            n_frozen: count("n_frozen")?,
            n_occupied: count("n_occupied")?,
            e_rhf: energy("e_rhf")?,
            e_nuc: energy("e_nuc")?,
            e_corr_df_mp2: Some(energy("e_corr_df_mp2")?),
            s: array("s")?,
            c: array("c")?,
            mo_energy: array("mo_energy")?,
        })
    }

    /// The correlated occupied orbitals: `n_occupied - n_frozen`.
    #[must_use]
    pub fn n_valence(&self) -> usize {
        self.n_occupied - self.n_frozen
    }

    /// The virtual orbitals: `nmo - n_occupied`.
    #[must_use]
    pub fn n_virtual(&self) -> usize {
        self.nmo - self.n_occupied
    }

    /// Every occupied orbital's coefficients, core included, `nao ×
    /// n_occupied` (the PAOs are projected against these).
    #[must_use]
    pub fn occupied(&self) -> &[f64] {
        &self.c[..self.nao * self.n_occupied]
    }

    /// The valence occupied orbitals' coefficients, `nao × n_valence`
    /// (what is localized).
    #[must_use]
    pub fn valence(&self) -> &[f64] {
        &self.c[self.nao * self.n_frozen..self.nao * self.n_occupied]
    }

    /// The virtual orbitals' coefficients, `nao × n_virtual`.
    #[must_use]
    pub fn virtuals(&self) -> &[f64] {
        &self.c[self.nao * self.n_occupied..]
    }

    /// The valence occupied orbitals' energies.
    #[must_use]
    pub fn valence_energies(&self) -> &[f64] {
        &self.mo_energy[self.n_frozen..self.n_occupied]
    }

    /// The virtual orbitals' energies.
    #[must_use]
    pub fn virtual_energies(&self) -> &[f64] {
        &self.mo_energy[self.n_occupied..]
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
    read_json_file(&reference_dir().join(relative))
}

/// The array `reference/data/<relative>.npy`, its data column-major (first
/// axis fastest) whatever the file's order: a later module's own golden.
///
/// # Errors
///
/// The file cannot be read or is not a float64 `.npy`.
pub fn read_reference(relative: &str) -> Result<NpyArray> {
    read_npy(&reference_dir().join(format!("{relative}.npy")))
}

/// Every molecule's name, in `reference/data/molecules.json`'s `order`.
///
/// # Errors
///
/// [`names_in`]'s.
pub fn names() -> Result<Vec<String>> {
    names_in(&reference_dir())
}

/// The molecule `name` of `reference/data/molecules.json`.
///
/// # Errors
///
/// [`load_in`]'s.
pub fn load(name: &str) -> Result<TestMolecule> {
    load_in(&reference_dir(), name)
}

/// Every molecule of `reference/data/molecules.json`, in its order.
///
/// # Errors
///
/// [`names`]' or [`load`]'s.
pub fn all() -> Result<Vec<TestMolecule>> {
    names()?.iter().map(|name| load(name)).collect()
}

/// Every molecule's name, in `<dir>/molecules.json`'s `order`.
///
/// # Errors
///
/// The file cannot be read or has no `order` of strings.
pub fn names_in(dir: &Path) -> Result<Vec<String>> {
    let table = read_json_file(&dir.join("molecules.json"))?;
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

/// The molecule `name` of `<dir>/molecules.json`. Its orbital basis is its
/// entry's own `basis`, or without one the table's.
///
/// # Errors
///
/// The file cannot be read, has no such entry or no basis names, or the
/// entry is malformed (an unknown element, a position not three numbers).
pub fn load_in(dir: &Path, name: &str) -> Result<TestMolecule> {
    let table = read_json_file(&dir.join("molecules.json"))?;
    let bad = |what: &str| Error::config(format!("molecules.json: {name}: {what}"));
    let text = |key: &str| {
        table
            .get(key)
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| Error::config(format!("molecules.json has no {key}")))
    };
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
        basis_name: match entry.get("basis").and_then(Value::as_str) {
            Some(own) => own.to_owned(),
            None => text("basis")?,
        },
        aux_basis_name: text("aux_basis")?,
        dir: dir.to_owned(),
    })
}

/// `path`, parsed as JSON.
fn read_json_file(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| Error::io(format!("'{}': {e}", path.display())))
}

/// The header's `shapes.<key>`, if it is a list of counts.
fn header_shape(header: &Value, key: &str) -> Option<Vec<usize>> {
    header
        .get("shapes")?
        .get(key)?
        .as_array()?
        .iter()
        .map(|v| v.as_u64().and_then(|v| usize::try_from(v).ok()))
        .collect()
}
