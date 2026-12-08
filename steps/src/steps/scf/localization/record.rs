//! The localization's file list's builders (`docs/step_files.md`,
//! "Files"): `localization.json`, built from the `Output` and read back
//! into it, and `localization.molden`, the localized orbitals as Molden
//! text, a report never read back.

use std::io::Write;

use fb_core::error_handling::{Error, Status};
use serde::Deserialize;
use serde_json::json;

use super::options::LocalizationMode;
use super::{LocalizationOutput, LocalizationStep};
use crate::bus::Shared;

/// `localization.json`'s name.
pub(super) const RECORD: &str = "localization.json";
/// `C_local`'s file, `n_ao × n_alpha`.
pub(super) const ORBITALS: &str = "localized_orbitals.npy";
/// The localized orbitals as Molden text.
pub(super) const MOLDEN: &str = "localization.molden";

/// The fields of `localization.json` a load reads: the `Output`'s scalars.
/// The file's `mode` and `exponent` are a report's, never read back.
#[derive(Deserialize)]
pub(super) struct Record {
    functional_before: f64,
    functional_after: f64,
    sweeps: usize,
    orbital_energies: Vec<f64>,
}

/// `localization.json` built from the `Output`'s scalars and the table.
pub(super) fn record(out: &LocalizationOutput, shared: &Shared) -> serde_json::Value {
    let options = shared.options::<LocalizationStep>();
    json!({
        "mode": match options.mode {
            LocalizationMode::PipekMezey => "pipek_mezey",
            LocalizationMode::Ibo => "ibo",
        },
        "exponent": options.exponent(),
        "functional_before": out.functional_before(),
        "functional_after": out.functional_after(),
        "sweeps": out.sweeps(),
        "orbital_energies": out.orbital_energies(),
    })
}

/// `localization.json`'s four fields read back into `out`.
///
/// # Errors
/// `InvalidConfig` for a record that does not parse, or whose orbital
/// energies are not one a localized column.
pub(super) fn set_record(
    out: &mut LocalizationOutput,
    _: &Shared,
    record: serde_json::Value,
) -> Status {
    let refused =
        |why: String| Error::config(format!("[scf.localization] load = true: '{RECORD}' {why}"));
    let record: Record = serde_json::from_value(record).map_err(|e| refused(e.to_string()))?;
    if record.orbital_energies.len() != out.energies.len() {
        return Err(refused(format!(
            "holds {} orbital energies for {} localized orbitals",
            record.orbital_energies.len(),
            out.energies.len()
        )));
    }
    out.energies.copy_from_slice(&record.orbital_energies);
    (out.before, out.after, out.sweeps) = (
        record.functional_before,
        record.functional_after,
        record.sweeps,
    );
    Ok(())
}

/// `localization.molden`: the localized orbitals, the doubly occupied at
/// occupation 2 and an open shell's singly occupied at 1, each at its
/// `⟨i|F|i⟩`, over the run's atoms and basis (`fb_io::molden::write`).
///
/// # Errors
/// `fb_io::molden::write`'s.
pub(super) fn molden(out: &LocalizationOutput, shared: &Shared, w: &mut dyn Write) -> Status {
    let dims = &shared.dims;
    let occupations: Vec<f64> = (0..out.n_cols)
        .map(|j| if j < dims.n_beta { 2.0 } else { 1.0 })
        .collect();
    fb_io::molden::write(
        w,
        shared.molecule.atoms(),
        &shared.basis,
        out.c(),
        out.orbital_energies(),
        &occupations,
    )
}
