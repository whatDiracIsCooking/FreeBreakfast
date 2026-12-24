//! What SMD changes in the electrostatics (#5921), the README's "SMD": its
//! own sphere radii, unscaled, and its table of solvents. The model is
//! IEF-PCM on that surface, so a caller builds an [`crate::energy::Pcm`]
//! with [`Method::IefPcm`](crate::matrices::Method::IefPcm), the solvent's
//! `epsilon` and [`options`]; SMD's other term is [`crate::cds`]'s.

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Element;
use fb_core::error_handling::{Error, Result};
use serde_json::Value;

use crate::reference;
use crate::surface::{Options, PYSCF_BOHR, van_der_waals};

/// The points of each of SMD's spheres, `SMD.sasa_ng`; PCM's are 302.
const POINTS_PER_SPHERE: usize = 590;

/// The acidity at and past which oxygen's radius no longer grows.
const ACIDIC: f64 = 0.43;

/// A solvent of `smd_solvents.json`, PySCF's `solvent_db` row of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Solvent {
    /// Its key (`water`, `toluene`).
    pub name: String,
    /// The static dielectric constant; water's is 78.355, not
    /// `solvents.json`'s 78.3553.
    pub epsilon: f64,
    /// The refractive index `n`.
    pub refraction: f64,
    /// Abraham's hydrogen-bond acidity `α`.
    pub acidity: f64,
    /// Abraham's hydrogen-bond basicity `β`.
    pub basicity: f64,
    /// The macroscopic surface tension `γ`, cal/(mol Å²). This and the two
    /// below are −1, a placeholder, for water, whose tensions read none.
    pub tension: f64,
    /// The fraction `φ` of the heavy atoms that are aromatic carbons.
    pub aromaticity: f64,
    /// The fraction `ψ` of the heavy atoms that are F, Cl or Br.
    pub halogenicity: f64,
}

/// Every solvent of `smd_solvents.json`, in its order.
///
/// # Errors
///
/// The file cannot be read, or an entry lacks its name or a descriptor.
pub fn solvents() -> Result<Vec<Solvent>> {
    let table = reference::read_json("smd_solvents.json")?;
    let entries = table
        .get("solvents")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::config("smd_solvents.json has no solvents"))?;
    entries
        .iter()
        .map(|entry| {
            let missing = |key| Error::config(format!("no {key} in the solvent {entry}"));
            let number = |key| {
                let value = entry.get(key).and_then(Value::as_f64);
                value.ok_or_else(|| missing(key))
            };
            let name = entry.get("name").and_then(Value::as_str);
            Ok(Solvent {
                name: name.ok_or_else(|| missing("name"))?.to_owned(),
                epsilon: number("epsilon")?,
                refraction: number("n")?,
                acidity: number("alpha")?,
                basicity: number("beta")?,
                tension: number("gamma")?,
                aromaticity: number("phi")?,
                halogenicity: number("psi")?,
            })
        })
        .collect()
}

/// SMD's intrinsic Coulomb radius of `element` in a solvent of acidity
/// `acidity`, bohr: its own for eleven elements, else the van der Waals
/// radius (hydrogen's 1.20 Å).
///
/// # Errors
///
/// An element with neither.
pub fn radius(element: Element, acidity: f64) -> Result<f64> {
    let angstrom = match element {
        Element::H => 1.20,
        Element::C => 1.85,
        Element::N => 1.89,
        Element::O => 1.52 + 1.8 * (ACIDIC - acidity).max(0.0),
        Element::F => 1.73,
        Element::Si => 2.47,
        Element::P => 2.12,
        Element::S => 2.49,
        Element::Cl => 2.38,
        Element::Br => 2.60,
        Element::I => 2.74,
        _ => return van_der_waals(element),
    };
    Ok(angstrom / PYSCF_BOHR)
}

/// The cavity of `molecule` in `solvent`: [`radius`] of each atom, 590
/// points a sphere, and otherwise [`Options`]' defaults.
///
/// # Errors
///
/// [`radius`]'s.
pub fn options(molecule: &Molecule, solvent: &Solvent) -> Result<Options> {
    let atoms = molecule.atoms().iter();
    let radii: Result<Vec<f64>> = atoms
        .map(|atom| radius(atom.element, solvent.acidity))
        .collect();
    Ok(Options {
        points_per_sphere: POINTS_PER_SPHERE,
        radii: Some(radii?),
        ..Options::default()
    })
}
