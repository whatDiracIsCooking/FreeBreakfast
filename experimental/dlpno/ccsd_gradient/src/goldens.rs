//! The canonical frozen-core DF-CCSD correlation gradient, by differences
//! of the energy (#6198): the Rust half of `reference/gradients.py`, whose
//! files `reference/data/README.md` lays out.
//!
//! It is what the DLPNO gradient is at zero thresholds, and what its
//! truncation error is measured against. The stencil is
//! [`fb_dlpno_mp2_gradient::harness`]'s, [`OFFSETS`] and
//! [`central_difference`], over PySCF's energies.

use std::path::{Path, PathBuf};

use fb_core::error_handling::{Error, Result};
use fb_dlpno_mp2::molecules;
pub use fb_dlpno_mp2_gradient::harness::{OFFSETS, central_difference};
use serde_json::Value;

/// The molecules that have a golden.
pub const NAMES: [&str; 3] = ["h2o", "h2o_dimer", "butane"];

/// One molecule's canonical DF-CCSD correlation gradient.
#[derive(Clone, Debug)]
pub struct CanonicalGradient {
    /// Correlated occupied orbitals.
    pub n_valence: usize,
    /// Virtual orbitals.
    pub n_virtual: usize,
    /// Fitting functions.
    pub naux: usize,
    /// `E_corr` at the molecule's own geometry, hartree.
    pub e_corr: f64,
    /// The stencil's step, bohr.
    pub step: f64,
    /// Per coordinate `3 A + k`, `E_corr` at [`OFFSETS`], hartree.
    pub energies: Vec<[f64; 4]>,
    /// `∂E_corr/∂x`, hartree per bohr, at `3 A + k`.
    pub gradient: Vec<f64>,
    /// The same gradient by the analytic equations of the dense script,
    /// where the golden stores it: h2o's.
    pub analytic: Option<Vec<f64>>,
}

/// `reference/data/`, under the manifest.
#[must_use]
pub fn reference_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("reference")
        .join("data")
}

/// The canonical correlation gradient of `name`, one of [`NAMES`].
///
/// # Errors
///
/// The file cannot be read or parsed, lacks a field, or holds other than
/// one gradient element and four energies a coordinate.
pub fn canonical_gradient(name: &str) -> Result<CanonicalGradient> {
    let path = reference_dir()
        .join("gradient")
        .join(format!("{name}.json"));
    let text = std::fs::read_to_string(&path)
        .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
    let file: Value =
        serde_json::from_str(&text).map_err(|e| Error::io(format!("'{}': {e}", path.display())))?;
    let bad = |what: &str| Error::config(format!("'{}': bad {what}", path.display()));
    let count = |key: &str| {
        file[key]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| bad(key))
    };
    let number = |key: &str| file[key].as_f64().ok_or_else(|| bad(key));
    let coordinates = 3 * molecules::load(name)?.molecule.natoms() as usize;
    let gradient_at = |key: &str| {
        numbers(&file[key])
            .filter(|g| g.len() == coordinates)
            .ok_or_else(|| bad(key))
    };
    let energies: Vec<[f64; 4]> = file["e_corr_df_ccsd"]
        .as_array()
        .filter(|rows| rows.len() == coordinates)
        .and_then(|rows| rows.iter().map(|r| numbers(r)?.try_into().ok()).collect())
        .ok_or_else(|| bad("e_corr_df_ccsd"))?;
    Ok(CanonicalGradient {
        n_valence: count("n_valence")?,
        n_virtual: count("n_virtual")?,
        naux: count("naux")?,
        e_corr: number("e_corr_reference")?,
        step: number("step")?,
        energies,
        gradient: gradient_at("gradient")?,
        analytic: match file.get("analytic") {
            Some(_) => Some(gradient_at("analytic")?),
            None => None,
        },
    })
}

/// `value` as a list of numbers, if every entry is one.
fn numbers(value: &Value) -> Option<Vec<f64>> {
    value.as_array()?.iter().map(Value::as_f64).collect()
}
