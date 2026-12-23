//! The canonical frozen-core DF-CCSD goldens, the Rust half of
//! `reference/ccsd.py`: `reference/data/<name>/` holds, for each of
//! `fb_dlpno_mp2::molecules`' molecules, the correlation energy over
//! cc-pVDZ-JKFIT in the orbitals of that crate's SCF golden, and for `h2o`
//! and `h2o_dimer` the converged amplitudes in the same canonical orbitals.

use std::path::{Path, PathBuf};

use fb_core::error_handling::{Error, Result};
use fb_io::npy::read_npy;
use serde_json::Value;

/// The converged closed-shell amplitudes in the canonical orbitals,
/// column-major (first index fastest).
#[derive(Clone, Debug)]
pub struct Amplitudes {
    /// `t_i^a` at `[i, a]`, `n_valence × n_virtual`.
    pub t1: Vec<f64>,
    /// `t_ij^ab` at `[i, j, a, b]`, equal to `t_ji^ba`.
    pub t2: Vec<f64>,
}

/// One molecule's DF-CCSD golden.
#[derive(Clone, Debug)]
pub struct CcsdGolden {
    /// Correlated occupied orbitals.
    pub n_valence: usize,
    /// Virtual orbitals.
    pub n_virtual: usize,
    /// Fitting functions.
    pub naux: usize,
    /// The canonical frozen-core DF-CCSD correlation energy, hartree.
    pub e_corr: f64,
    /// The canonical DF-MP2 energy of the same integrals, hartree.
    pub e_corr_mp2: f64,
    /// The amplitudes, where the golden stores them.
    pub amplitudes: Option<Amplitudes>,
}

/// `reference/data/`, under the manifest.
#[must_use]
pub fn reference_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("reference")
        .join("data")
}

/// The golden of the molecule `name`.
///
/// # Errors
///
/// A file cannot be read or parsed, the header lacks a field, or an array's
/// shape is not the header's.
pub fn load(name: &str) -> Result<CcsdGolden> {
    let folder = reference_dir().join(name);
    let path = folder.join("golden.json");
    let text = std::fs::read_to_string(&path)
        .map_err(|e| Error::io(format!("cannot read '{}': {e}", path.display())))?;
    let header: Value =
        serde_json::from_str(&text).map_err(|e| Error::io(format!("'{}': {e}", path.display())))?;
    let missing = |key: &str| Error::config(format!("{}: no {key}", path.display()));
    let count = |key: &str| {
        header
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| missing(key))
    };
    let energy = |key: &str| {
        header
            .get(key)
            .and_then(Value::as_f64)
            .ok_or_else(|| missing(key))
    };
    let (o, v) = (count("n_valence")?, count("n_virtual")?);
    let array = |key: &str, want: &[usize]| -> Result<Vec<f64>> {
        let stated: Option<Vec<usize>> = header["shapes"][key].as_array().map(|list| {
            list.iter()
                .filter_map(Value::as_u64)
                .filter_map(|n| usize::try_from(n).ok())
                .collect()
        });
        let got = read_npy(&folder.join(format!("{key}.npy")))?;
        if got.shape != want || stated.as_deref() != Some(want) {
            return Err(Error::config(format!(
                "{name}/{key}.npy: shape {:?}, header {stated:?}, the dimensions give {want:?}",
                got.shape
            )));
        }
        Ok(got.data)
    };
    let stored = header["shapes"].as_object().is_some_and(|s| !s.is_empty());
    let amplitudes = if stored {
        Some(Amplitudes {
            t1: array("t1", &[o, v])?,
            t2: array("t2", &[o, o, v, v])?,
        })
    } else {
        None
    };
    Ok(CcsdGolden {
        n_valence: o,
        n_virtual: v,
        naux: count("naux")?,
        e_corr: energy("e_corr_df_ccsd")?,
        e_corr_mp2: energy("e_corr_df_mp2")?,
        amplitudes,
    })
}
