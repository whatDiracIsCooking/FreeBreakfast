//! The localization's file list's builders (`docs/step_files.md`,
//! "Files"): `localization.json`, built from the `Output` and read back
//! into it, and `localization.molden`, the localized orbitals and the
//! SCF's virtuals as Molden text, a report never read back; under
//! `livvo = true`, the record's `livvo` object and
//! `localization_livvo.molden`, the LIVVOs'.

use std::io::Write;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Status};
use serde::Deserialize;
use serde_json::json;

use super::options::LocalizationMode;
use super::{LocalizationOutput, LocalizationStep};
use crate::bus::Shared;
use crate::steps::scf::ScfOutput;

/// `localization.json`'s name.
pub(super) const RECORD: &str = "localization.json";
/// `C_local`'s file, `n_ao × n_alpha`.
pub(super) const ORBITALS: &str = "localized_orbitals.npy";
/// The localized orbitals as Molden text.
pub(super) const MOLDEN: &str = "localization.molden";
/// The LIVVOs as Molden text, the C++ step's name.
pub(super) const LIVVO_MOLDEN: &str = "localization_livvo.molden";

/// The fields of `localization.json` a load reads: the `Output`'s scalars.
/// The file's `mode` and `exponent` are a report's, never read back.
#[derive(Deserialize)]
pub(super) struct Record {
    functional_before: f64,
    functional_after: f64,
    sweeps: usize,
    orbital_energies: Vec<f64>,
    /// Under `livvo = true`, the LIVVOs' fields and their coefficients,
    /// `orbitals`, `n_ao × v` in Fortran order: MINAO's count `v` is no
    /// dimension setup knows, so no `.npy` it could check.
    #[serde(default)]
    livvo: Option<Box<Record>>,
    #[serde(default)]
    orbitals: Vec<f64>,
}

/// The four fields of `out` a load reads.
fn fields(out: &LocalizationOutput) -> serde_json::Value {
    json!({
        "functional_before": out.functional_before(),
        "functional_after": out.functional_after(),
        "sweeps": out.sweeps(),
        "orbital_energies": out.orbital_energies(),
    })
}

/// `localization.json` built from the `Output`'s scalars and the table.
pub(super) fn record(out: &LocalizationOutput, shared: &Shared) -> serde_json::Value {
    let options = shared.options::<LocalizationStep>();
    let mut record = fields(out);
    record["mode"] = json!(match options.mode {
        LocalizationMode::PipekMezey => "pipek_mezey",
        LocalizationMode::Ibo => "ibo",
    });
    record["exponent"] = json!(options.exponent());
    if let Some(livvo) = out.livvo() {
        record["livvo"] = fields(livvo);
        record["livvo"]["orbitals"] = json!(livvo.c());
    }
    record
}

/// `localization.json`'s four fields read back into `out`, and under
/// `livvo = true` its `livvo` object's and coefficients into the LIVVOs'.
///
/// # Errors
/// `InvalidConfig` for a record that does not parse, whose orbital
/// energies are not one a localized column, or, under `livvo = true`,
/// with no `livvo` object of the LIVVOs' count.
pub(super) fn set_record(
    out: &mut LocalizationOutput,
    _: &Shared,
    record: serde_json::Value,
) -> Status {
    let refused =
        |why: String| Error::config(format!("[scf.localization] load = true: '{RECORD}' {why}"));
    let record: Record = serde_json::from_value(record).map_err(|e| refused(e.to_string()))?;
    set(out, &record).map_err(refused)?;
    match (&mut out.livvo, record.livvo) {
        (Some(livvo), Some(record)) if record.orbitals.len() == livvo.c_host.len() => {
            livvo.c_host.copy_from_slice(&record.orbitals);
            set(livvo, &record).map_err(|why| refused(format!("livvo: {why}")))
        }
        (Some(livvo), _) => Err(refused(format!(
            "holds no livvo object of {} orbitals",
            livvo.n_cols
        ))),
        (None, _) => Ok(()),
    }
}

/// `record`'s four fields into `out`, or why not.
fn set(out: &mut LocalizationOutput, record: &Record) -> std::result::Result<(), String> {
    if record.orbital_energies.len() != out.n_cols {
        return Err(format!(
            "holds {} orbital energies for {} localized orbitals",
            record.orbital_energies.len(),
            out.n_cols
        ));
    }
    out.energies[..out.n_cols].copy_from_slice(&record.orbital_energies);
    (out.before, out.after, out.sweeps) = (
        record.functional_before,
        record.functional_after,
        record.sweeps,
    );
    Ok(())
}

impl LocalizationOutput {
    /// `C_local` on the host, the load's: [`c`](Self::c), writable.
    pub(super) fn c_mut(&mut self) -> &mut [f64] {
        let k = self.c().len();
        &mut self.c_host[..k]
    }
}

/// The SCF's virtuals and their orbital energies, from its host copy, into
/// the columns of `out` past the localized ones: every column where the
/// step writes, none where it does not.
#[debug_requires(
    out.c_host.len() <= scf.c().len() && out.energies.len() <= scf.epsilon().len(),
    "the SCF holds every column out does"
)]
pub(super) fn virtuals(out: &mut LocalizationOutput, scf: &ScfOutput) {
    let (k, m) = (out.c().len(), out.c_host.len());
    out.c_host[k..].copy_from_slice(&scf.c()[k..m]);
    let (k, m) = (out.n_cols, out.energies.len());
    out.energies[k..].copy_from_slice(&scf.epsilon()[k..m]);
}

/// `localization.molden`: the localized orbitals, the doubly occupied at
/// occupation 2 and an open shell's singly occupied at 1, each at its
/// `⟨i|F|i⟩`, then the SCF's canonical virtuals at occupation 0, each at
/// its `ε_a`, as the C++ step wrote them, over the run's atoms and basis
/// (`fb_io::molden::write`). The localization mixes occupied orbitals
/// alone, so the set is orthonormal and spans every MO; the file's text
/// through the localized orbitals is theirs alone.
///
/// # Errors
/// `fb_io::molden::write`'s.
pub(super) fn molden(out: &LocalizationOutput, shared: &Shared, w: &mut dyn Write) -> Status {
    let dims = &shared.dims;
    let occupations: Vec<f64> = (0..out.energies.len())
        .map(|j| match j {
            j if j < dims.n_beta => 2.0,
            j if j < out.n_cols => 1.0,
            _ => 0.0,
        })
        .collect();
    fb_io::molden::write(
        w,
        shared.molecule.atoms(),
        &shared.basis,
        &out.c_host,
        &out.energies,
        &occupations,
    )
}

/// `localization_livvo.molden`: the LIVVOs at occupation 0, each at its
/// `⟨l|F|l⟩`, over the run's atoms and basis; nothing without them.
///
/// # Errors
/// `fb_io::molden::write`'s.
pub(super) fn livvo_molden(out: &LocalizationOutput, shared: &Shared, w: &mut dyn Write) -> Status {
    let Some(livvo) = out.livvo() else {
        return Ok(());
    };
    fb_io::molden::write(
        w,
        shared.molecule.atoms(),
        &shared.basis,
        livvo.c(),
        livvo.orbital_energies(),
        &std::iter::repeat_n(0.0, livvo.n_cols).collect::<Vec<_>>(),
    )
}
