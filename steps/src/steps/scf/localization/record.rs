//! The localization's file list's builders (`docs/step_files.md`,
//! "Files"): `localization.json`, built from the `Output` and read back
//! into it, and `localization.molden`, the localized orbitals and the
//! SCF's virtuals as Molden text, a report never read back; under
//! `livvo = true`, the record's `livvo` object and
//! `localization_livvo.molden`, the LIVVOs'.
//!
//! **The LIVVOs' bonds**, the C++ step's `livvo_bonds` (`cpp-final:src/analysis/bond`,
//! Knizia's reading, J. Chem. Theory Comput. 9, 4834 (2013), section
//! 3.2), are read off [`Livvo::populations`] as the record is built,
//! a report's: a LIVVO's **centers** are the atoms holding at least
//! [`CENTER`] of it, largest first, the largest whatever it holds; each
//! with its `population` and its `character`, the s, p, d and f shares
//! of that; and it is `"pi"` when every center is at least [`PI`] p, else
//! `"sigma"` (Derricotte and Evangelista's rule, section 2.2). Both
//! thresholds are the C++ step's reading choices: over MINAO a π*
//! orbital's centers are all p, a carbon sp² hybrid 62–74 % p and a
//! hydrogen none.

use std::io::Write;

use contracts::debug_requires;
use fb_core::error_handling::{Error, Status};
use serde::Deserialize;
use serde_json::json;

use super::livvo::{Livvo, MOMENTA};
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
/// The least population of a LIVVO an atom holds to be one of its centers.
pub(super) const CENTER: f64 = 0.1;
/// The least p share of every center of a π LIVVO.
pub(super) const PI: f64 = 0.9;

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
    /// dimension setup knows, so no `.npy` it could check; with them each
    /// canonical virtual's `valence_character` and each LIVVO's
    /// `populations`, atom by atom, s, p, d, f.
    #[serde(default)]
    livvo: Option<Box<Record>>,
    #[serde(default)]
    orbitals: Vec<f64>,
    #[serde(default)]
    valence_character: Vec<f64>,
    #[serde(default)]
    populations: Vec<Vec<[f64; MOMENTA]>>,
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
        let orbitals = livvo.orbitals();
        record["livvo"] = fields(orbitals);
        record["livvo"]["orbitals"] = json!(orbitals.c());
        record["livvo"]["valence_character"] = json!(livvo.valence_character());
        let n_atom = shared.dims.n_atom;
        let populations: Vec<Vec<&[f64]>> = (livvo.populations().chunks(MOMENTA * n_atom))
            .map(|q| q.chunks(MOMENTA).collect())
            .collect();
        record["livvo"]["populations"] = json!(populations);
        record["livvo"]["bonds"] = bonds(livvo, n_atom);
    }
    record
}

/// Each LIVVO's bond reading (the module doc's): its `kind` and its
/// `centers`, each an `atom`, its `population` and its `character`.
pub(super) fn bonds(livvo: &Livvo, n_atom: usize) -> serde_json::Value {
    let reading = |q: &[f64]| {
        let population = |a: usize| q[MOMENTA * a..MOMENTA * (a + 1)].iter().sum::<f64>();
        let mut atoms: Vec<usize> = (0..n_atom).collect();
        // Stable, so equal populations keep the molecule's order.
        atoms.sort_by(|&a, &b| population(b).total_cmp(&population(a)));
        let centers: Vec<(usize, f64, &[f64])> = (atoms.iter().enumerate())
            .take_while(|&(k, &a)| k == 0 || population(a) >= CENTER)
            .map(|(_, &a)| (a, population(a), &q[MOMENTA * a..MOMENTA * (a + 1)]))
            .collect();
        let pi = centers.iter().all(|&(_, p, by_l)| by_l[1] >= PI * p);
        json!({
            "kind": if pi { "pi" } else { "sigma" },
            "centers": centers.iter().map(|&(atom, p, by_l)| json!({
                "atom": atom,
                "population": p,
                "character": by_l.iter().map(|x| if p > 0.0 { x / p } else { 0.0 }).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
        })
    };
    json!(
        livvo
            .populations()
            .chunks(MOMENTA * n_atom)
            .map(reading)
            .collect::<Vec<_>>()
    )
}

/// `localization.json`'s four fields read back into `out`, and under
/// `livvo = true` its `livvo` object's and coefficients into the LIVVOs'.
///
/// # Errors
/// `InvalidConfig` for a record that does not parse, whose orbital
/// energies are not one a localized column, or, under `livvo = true`,
/// with no `livvo` object of the LIVVOs' count, a `valence_character`
/// for each virtual and `populations` for each LIVVO and atom.
pub(super) fn set_record(
    out: &mut LocalizationOutput,
    shared: &Shared,
    record: serde_json::Value,
) -> Status {
    let refused =
        |why: String| Error::config(format!("[scf.localization] load = true: '{RECORD}' {why}"));
    let record: Record = serde_json::from_value(record).map_err(|e| refused(e.to_string()))?;
    set(out, &record).map_err(refused)?;
    match (&mut out.livvo, record.livvo) {
        (Some(livvo), Some(record))
            if record.orbitals.len() == livvo.orbitals.c_host.len()
                && record.valence_character.len() == livvo.valence_character.len()
                && record.populations.len() * MOMENTA * shared.dims.n_atom
                    == livvo.populations.len()
                && (record.populations.iter()).all(|q| q.len() == shared.dims.n_atom) =>
        {
            livvo.orbitals.c_host.copy_from_slice(&record.orbitals);
            livvo
                .valence_character
                .copy_from_slice(&record.valence_character);
            let from = record.populations.iter().flatten().flatten();
            livvo
                .populations
                .iter_mut()
                .zip(from)
                .for_each(|(to, q)| *to = *q);
            set(&mut livvo.orbitals, &record).map_err(|why| refused(format!("livvo: {why}")))
        }
        (Some(livvo), _) => Err(refused(format!(
            "holds no livvo object of {} orbitals, their valence characters and populations",
            livvo.orbitals.n_cols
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
/// step writes, none where it does not. A load fills them from the SCF it
/// reads, so they are in no file of the step's.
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
    let Some(livvo) = out.livvo().map(Livvo::orbitals) else {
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
