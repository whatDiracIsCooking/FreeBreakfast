//! What the tests read under this package's `reference/data/`: the Rust half
//! of `reference/common.py`. The molecules are `experimental/host_scf`'s
//! (`fb_host_scf::molecules`), read from its own `molecules.json`; the
//! solvents are `solvents.json` here.

use std::path::{Path, PathBuf};

use fb_core::error_handling::{Error, Result};
use fb_io::npy::{NpyArray, read_npy};
use serde_json::Value;

/// A solvent of `solvents.json`.
#[derive(Clone, Debug)]
pub struct Solvent {
    /// Its key (`water`, `toluene`).
    pub name: String,
    /// The static dielectric constant.
    pub epsilon: f64,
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

/// The array `reference/data/<relative>.npy`, its data column-major.
///
/// # Errors
///
/// The file cannot be read or is not a float64 `.npy`.
pub fn read_reference(relative: &str) -> Result<NpyArray> {
    read_npy(&reference_dir().join(format!("{relative}.npy")))
}

/// Every solvent of `solvents.json`, in its order.
///
/// # Errors
///
/// The file cannot be read, or an entry has no name or no `epsilon`.
pub fn solvents() -> Result<Vec<Solvent>> {
    let table = read_json("solvents.json")?;
    let entries = table
        .get("solvents")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::config("solvents.json has no solvents"))?;
    entries
        .iter()
        .map(|entry| {
            let name = entry.get("name").and_then(Value::as_str);
            let epsilon = entry.get("epsilon").and_then(Value::as_f64);
            match (name, epsilon) {
                (Some(name), Some(epsilon)) => Ok(Solvent {
                    name: name.to_owned(),
                    epsilon,
                }),
                _ => Err(Error::config(format!("a solvent entry is {entry}"))),
            }
        })
        .collect()
}
