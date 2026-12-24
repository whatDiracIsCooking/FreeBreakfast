//! The canonical frozen-core DF-CCSDT goldens (#6234), the Rust half of
//! `reference/ccsdt.py`: `reference/data/<name>/` holds, for each of
//! [`NAMES`], the CCSDT, CCSD and (T) correlation energies over
//! cc-pVDZ-JKFIT in the orbitals of the molecule's SCF golden
//! ([`molecule`]), and for `h2o` the converged amplitudes in the same
//! canonical orbitals.

use std::path::{Path, PathBuf};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::{le, lt};
use fb_dlpno_mp2::molecules::{self, TestMolecule};
use fb_io::npy::read_npy;
use serde_json::Value;

/// The molecules that have a golden, the smallest first.
pub const NAMES: [&str; 3] = ["h2o", "h2o_dimer", "h2o_dimer_60"];

/// The converged closed-shell amplitudes in the canonical orbitals,
/// column-major (first index fastest).
#[derive(Clone, Debug)]
pub struct Amplitudes {
    /// `t_i^a` at `[i, a]`, `n_valence × n_virtual`.
    pub t1: Vec<f64>,
    /// `t_ij^ab` at `[i, j, a, b]`, equal to `t_ji^ba`.
    pub t2: Vec<f64>,
    /// `t_ijk^abc` at `[ijk, a, b, c]`, `ijk` the [`triple_index`] of
    /// i ≤ j ≤ k. It has no totally symmetric part, which the energy does
    /// not depend on: `Σ_P t_ijk^P(abc) = 0`.
    pub t3: Vec<f64>,
}

/// One molecule's DF-CCSDT golden.
#[derive(Clone, Debug)]
pub struct CcsdtGolden {
    /// Correlated occupied orbitals.
    pub n_valence: usize,
    /// Virtual orbitals.
    pub n_virtual: usize,
    /// Fitting functions.
    pub naux: usize,
    /// The canonical frozen-core DF-CCSDT correlation energy, hartree.
    pub e_corr: f64,
    /// The DF-CCSD correlation energy of the same integrals, hartree.
    pub e_corr_ccsd: f64,
    /// The (T) correction at the CCSD amplitudes, hartree.
    pub e_t: f64,
    /// The amplitudes, where the golden stores them.
    pub amplitudes: Option<Amplitudes>,
}

/// The place of i ≤ j ≤ k among the triples of `o` orbitals, k fastest:
/// `(0,0,0), (0,0,1), …, (0,1,1), …, (o−1,o−1,o−1)`.
#[must_use]
#[debug_requires(le!(i, j) && le!(j, k) && lt!(k, o), "a sorted triple of the o orbitals")]
pub fn triple_index(o: usize, [i, j, k]: [usize; 3]) -> usize {
    let first: usize = (0..i).map(|p| (o - p) * (o - p + 1) / 2).sum();
    let second: usize = (i..j).map(|q| o - q).sum();
    first + second + (k - j)
}

/// The triples i ≤ j ≤ k of `o` orbitals: `o (o + 1) (o + 2) / 6`.
#[must_use]
pub fn n_triples(o: usize) -> usize {
    o * (o + 1) * (o + 2) / 6
}

/// `reference/data/`, under the manifest.
#[must_use]
pub fn reference_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("reference")
        .join("data")
}

/// The molecule `name`, one of [`NAMES`] or `propane`, with its SCF golden: `fb_dlpno_mp2`'s,
/// or for `propane`, which that crate does not have, this crate's own under
/// [`reference_dir`].
///
/// # Errors
///
/// [`molecules::load_in`]'s.
pub fn molecule(name: &str) -> Result<TestMolecule> {
    let own = reference_dir();
    if molecules::names_in(&own)?.iter().any(|n| n == name) {
        molecules::load_in(&own, name)
    } else {
        molecules::load(name)
    }
}

/// The golden of the molecule `name`.
///
/// # Errors
///
/// A file cannot be read or parsed, the header lacks a field, or an array's
/// shape is not the header's.
pub fn load(name: &str) -> Result<CcsdtGolden> {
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
            t3: array("t3", &[n_triples(o), v, v, v])?,
        })
    } else {
        None
    };
    Ok(CcsdtGolden {
        n_valence: o,
        n_virtual: v,
        naux: count("naux")?,
        e_corr: energy("e_corr_df_ccsdt")?,
        e_corr_ccsd: energy("e_corr_df_ccsd")?,
        e_t: energy("e_corr_df_t")?,
        amplitudes,
    })
}
