//! The finite-difference gradient goldens and the displaced SCF goldens
//! (#5752): the Rust half of `reference/gradients.py`, whose files
//! `reference/data/README.md` lays out.
//!
//! - [`canonical_gradient`]: the nuclear gradient of PySCF's canonical
//!   frozen-core DF-MP2 correlation energy, what the DLPNO gradient is at
//!   zero thresholds.
//! - [`converged`]: the SCF at the reference geometry, converged as the
//!   displaced ones are. `../mp2`'s golden of the same molecule ([`load`])
//!   stops where its Fock matrix is up to 4e-7 off self-consistency, which
//!   a correlation gradient sees.
//! - [`displaced`]: along seeded unit directions, the converged SCF at the
//!   stencil's four points, what a central difference of the frozen DLPNO
//!   energy is evaluated on. A point is a [`TestMolecule`], as the
//!   reference is, so its sets and its golden are read the same way.
//!
//! Both are the four-point central difference at [`OFFSETS`]
//! ([`central_difference`]). A displaced golden's orbitals are matched to
//! the reference's in neither sign nor order: only the spans of
//! [`Golden::occupied`]'s core and valence blocks carry over.

use std::path::{Path, PathBuf};

use fb_core::error_handling::{Error, Result};
use serde_json::Value;

pub use fb_dlpno_mp2::molecules::{Golden, TestMolecule, load};
use fb_dlpno_mp2::molecules::{load_in, names_in};

/// The stencil's points, in steps, in the order of every group of four
/// here and in the files.
pub const OFFSETS: [i32; 4] = [-2, -1, 1, 2];

/// The derivative at 0 from the values at [`OFFSETS`] `× step`:
/// `(f(−2h) − 8 f(−h) + 8 f(h) − f(2h)) / 12h`, in error by h⁴.
#[must_use]
pub fn central_difference(values: [f64; 4], step: f64) -> f64 {
    let [m2, m1, p1, p2] = values;
    ((m2 - p2) + 8.0 * (p1 - m1)) / (12.0 * step)
}

/// One molecule's canonical correlation gradient.
#[derive(Clone, Debug)]
pub struct CanonicalGradient {
    /// The stencil's step, bohr.
    pub step: f64,
    /// Per coordinate `3 A + k`, `E_corr` at [`OFFSETS`], hartree.
    pub energies: Vec<[f64; 4]>,
    /// `∂E_corr/∂x`, hartree per bohr, at `3 A + k`.
    pub gradient: Vec<f64>,
}

/// One direction in the `3N` coordinates and the SCF goldens along it.
#[derive(Clone, Debug)]
pub struct Direction {
    /// The unit vector, at `3 A + k`.
    pub vector: Vec<f64>,
    /// The molecule at `reference + offset × step × vector`, per
    /// [`OFFSETS`].
    pub points: [TestMolecule; 4],
}

/// One molecule's displaced goldens.
#[derive(Clone, Debug)]
pub struct Displaced {
    /// The stencil's step, bohr.
    pub step: f64,
    /// The seed the directions were drawn from.
    pub seed: u64,
    /// The directions, each with its four points.
    pub directions: Vec<Direction>,
}

/// `reference/data/`, under the manifest.
#[must_use]
pub fn reference_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("reference")
        .join("data")
}

/// The canonical correlation gradient of `name` (h2o, h2o_dimer or
/// butane).
///
/// # Errors
///
/// The file cannot be read or parsed, lacks a field, or holds other than
/// one gradient element and four energies a coordinate.
pub fn canonical_gradient(name: &str) -> Result<CanonicalGradient> {
    let relative = format!("gradient/{name}.json");
    let file = read(&relative)?;
    let bad = |what: &str| Error::config(format!("{relative}: {what}"));
    let gradient = numbers(&file["gradient"]).ok_or_else(|| bad("no gradient"))?;
    let energies: Vec<[f64; 4]> = file["e_corr_df_mp2"]
        .as_array()
        .and_then(|rows| rows.iter().map(|r| numbers(r)?.try_into().ok()).collect())
        .ok_or_else(|| bad("e_corr_df_mp2 is not four energies a coordinate"))?;
    if gradient.len() != energies.len()
        || gradient.len() != 3 * load(name)?.molecule.natoms() as usize
    {
        return Err(bad("not one entry a coordinate"));
    }
    Ok(CanonicalGradient {
        step: file["step"].as_f64().ok_or_else(|| bad("no step"))?,
        energies,
        gradient,
    })
}

/// The displaced goldens of `name` (h2o_dimer or butane). Each point's
/// arrays are read by its [`TestMolecule::golden`], not here.
///
/// # Errors
///
/// A file cannot be read or parsed, the molecule has no directions, a
/// direction is not `3N` numbers, or a point is missing.
pub fn displaced(name: &str) -> Result<Displaced> {
    let relative = "scf/directions.json";
    let file = read(relative)?;
    let bad = |what: &str| Error::config(format!("{relative}: {name}: {what}"));
    let vectors: Vec<Vec<f64>> = file["molecules"][name]
        .as_array()
        .and_then(|rows| rows.iter().map(numbers).collect())
        .ok_or_else(|| bad("no directions"))?;
    let coordinates = 3 * load(name)?.molecule.natoms() as usize;
    let dir = reference_dir().join("scf");
    let directions = vectors
        .into_iter()
        .enumerate()
        .map(|(k, vector)| {
            if vector.len() != coordinates {
                return Err(bad("a direction is not 3N numbers"));
            }
            let point = |offset| load_in(&dir, &point_name(name, k, offset));
            let [a, b, c, d] = OFFSETS;
            Ok(Direction {
                vector,
                points: [point(a)?, point(b)?, point(c)?, point(d)?],
            })
        })
        .collect::<Result<_>>()?;
    Ok(Displaced {
        step: file["step"].as_f64().ok_or_else(|| bad("no step"))?,
        seed: file["seed"].as_u64().ok_or_else(|| bad("no seed"))?,
        directions,
    })
}

/// The molecule `name` (h2o, h2o_dimer or butane) at its own geometry, its
/// [`TestMolecule::golden`] this harness's converged SCF and its name
/// `<name>_ref`.
///
/// # Errors
///
/// `scf/molecules.json` cannot be read or has no such point.
pub fn converged(name: &str) -> Result<TestMolecule> {
    load_in(&reference_dir().join("scf"), &format!("{name}_ref"))
}

/// Every SCF golden's name, in the generator's order.
///
/// # Errors
///
/// `scf/molecules.json` cannot be read.
pub fn scf_names() -> Result<Vec<String>> {
    names_in(&reference_dir().join("scf"))
}

/// `<name>_d<direction>_<m|p><steps>`, as `gradients.py`'s `point_name`.
#[must_use]
pub fn point_name(name: &str, direction: usize, offset: i32) -> String {
    let side = if offset < 0 { 'm' } else { 'p' };
    format!("{name}_d{direction}_{side}{}", offset.abs())
}

/// `reference/data/<relative>`, parsed.
fn read(relative: &str) -> Result<Value> {
    let path = reference_dir().join(relative);
    let text = std::fs::read_to_string(&path)
        .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| Error::io(format!("'{}': {e}", path.display())))
}

/// `value` as a list of numbers, if every entry is one.
fn numbers(value: &Value) -> Option<Vec<f64>> {
    value.as_array()?.iter().map(Value::as_f64).collect()
}
