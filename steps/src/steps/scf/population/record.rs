//! `population.json`, the population step's record (`docs/step_files.md`,
//! "Files"), built from the `Output` and read back into it.

use fb_core::error_handling::{Error, Status};
use fb_localization::population::DBlock;
use serde::Deserialize;
use serde_json::json;

use super::{PopulationOutput, PopulationStep};
use crate::bus::Shared;

/// `population.json`'s name.
pub(super) const RECORD: &str = "population.json";

/// `population.json`, the module doc's "Its file": every field a load
/// reads.
#[derive(Deserialize)]
pub(super) struct Record {
    alpha_populations: Vec<f64>,
    beta_populations: Vec<f64>,
    charges: Vec<f64>,
    spin_populations: Vec<f64>,
    d_threshold: f64,
    d_blocks: Vec<DBlockRecord>,
}

/// One of `population.json`'s `d_blocks`, [`DBlock`]'s fields.
#[derive(Deserialize)]
struct DBlockRecord {
    atom: usize,
    alpha_occupations: [f64; 5],
    beta_occupations: [f64; 5],
    alpha_count: usize,
    beta_count: usize,
    d_count: usize,
    oxidation_state: i32,
}

impl Record {
    /// The four arrays, in the file's order.
    fn arrays(&self) -> [&[f64]; 4] {
        [
            &self.alpha_populations,
            &self.beta_populations,
            &self.charges,
            &self.spin_populations,
        ]
    }
}

/// Refuse a record whose arrays are not one double an atom, or whose d
/// blocks are not of the config's atoms at its threshold.
///
/// # Errors
/// That refusal, `InvalidConfig` naming the table and the file.
pub(super) fn check(record: &Record, shared: &Shared) -> Status {
    let n_atom = shared.dims.n_atom;
    if let Some(a) = record.arrays().iter().find(|a| a.len() != n_atom) {
        return Err(Error::config(format!(
            "[scf.population] load = true: '{RECORD}' holds {} values an array, not the run's \
             {n_atom} atoms",
            a.len()
        )));
    }
    let options = shared.options::<PopulationStep>();
    let atoms = record.d_blocks.iter().map(|b| b.atom);
    if !atoms.eq(options.d_block_atoms.iter().copied())
        || record.d_threshold.to_bits() != options.d_threshold.to_bits()
    {
        return Err(Error::config(format!(
            "[scf.population] load = true: '{RECORD}' holds the d blocks of atoms {:?} at \
             d_threshold = {}, not the config's {:?} at {}",
            record.d_blocks.iter().map(|b| b.atom).collect::<Vec<_>>(),
            record.d_threshold,
            options.d_block_atoms,
            options.d_threshold
        )));
    }
    Ok(())
}

/// `population.json` read back into `out`, refused as [`check`] refuses.
pub(super) fn set_record(
    out: &mut PopulationOutput,
    shared: &Shared,
    record: serde_json::Value,
) -> Status {
    let record: Record = serde_json::from_value(record)
        .map_err(|e| Error::config(format!("[scf.population] load = true: '{RECORD}' {e}")))?;
    check(&record, shared)?;
    for (to, from) in out.d_blocks.iter_mut().zip(&record.d_blocks) {
        *to = DBlock {
            atom: from.atom,
            alpha_occupations: from.alpha_occupations,
            beta_occupations: from.beta_occupations,
            alpha_count: from.alpha_count,
            beta_count: from.beta_count,
            d_count: from.d_count,
            oxidation_state: from.oxidation_state,
        };
    }
    let into = [
        &mut out.alpha,
        &mut out.beta,
        &mut out.charges,
        &mut out.spin,
    ];
    for (to, from) in into.into_iter().zip(record.arrays()) {
        to.copy_from_slice(from);
    }
    Ok(())
}

/// `population.json` built from `out`.
pub(super) fn record(out: &PopulationOutput, shared: &Shared) -> serde_json::Value {
    let d_blocks: Vec<_> = (out.d_blocks().iter())
        .map(|b| {
            json!({
                "atom": b.atom,
                "alpha_occupations": b.alpha_occupations,
                "beta_occupations": b.beta_occupations,
                "alpha_count": b.alpha_count,
                "beta_count": b.beta_count,
                "d_count": b.d_count,
                "oxidation_state": b.oxidation_state,
            })
        })
        .collect();
    json!({
        "alpha_populations": out.alpha_populations(),
        "beta_populations": out.beta_populations(),
        "charges": out.charges(),
        "spin_populations": out.spin_populations(),
        "d_threshold": shared.options::<PopulationStep>().d_threshold,
        "d_blocks": d_blocks,
    })
}
