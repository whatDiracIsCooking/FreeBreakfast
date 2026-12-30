//! `stability.json`, the `stability` step's record (the step module's
//! "Its file"): what a load reads and checks against `[scf.stability]`,
//! and what a write builds, beside the step, in a module of its own since
//! `stability.rs` is at its length's ceiling.

use fb_core::error_handling::{Error, Status};
use fb_scf::Occupations;
use fb_scf::stability::{self, Kinds};
use serde::Deserialize;
use serde_json::json;

use super::options::StabilityKind;
use super::{StabilityCheck, StabilityOutput, StabilityStep};
use crate::bus::{Dims, Shared};

/// Which checks `kind` makes: the singlet's, the triplet's.
pub(super) fn kinds(kind: StabilityKind) -> Kinds<bool> {
    let (singlet, triplet) = match kind {
        StabilityKind::Singlet => (true, false),
        StabilityKind::Triplet => (false, true),
        StabilityKind::Both => (true, true),
    };
    Kinds { singlet, triplet }
}

/// The run's occupations.
pub(super) fn occupations(dims: &Dims) -> Occupations {
    Occupations {
        n: dims.n_ao,
        alpha: dims.n_alpha,
        beta: dims.n_beta,
    }
}

/// Each check's eigenvalues and residuals, as [`stability::check`] fills
/// them.
pub(super) fn roots<'a>(
    singlet: Option<&'a mut StabilityCheck>,
    triplet: Option<&'a mut StabilityCheck>,
) -> Kinds<Option<stability::Roots<'a>>> {
    let of = |check: Option<&'a mut StabilityCheck>| {
        check.map(|c| stability::Roots {
            eigenvalues: &mut c.eigenvalues,
            residuals: &mut c.residuals,
        })
    };
    Kinds {
        singlet: of(singlet),
        triplet: of(triplet),
    }
}

/// `kind`'s name in the config and the file.
fn kind_name(kind: StabilityKind) -> &'static str {
    match kind {
        StabilityKind::Singlet => "singlet",
        StabilityKind::Triplet => "triplet",
        StabilityKind::Both => "both",
    }
}

/// `stability.json`'s name.
pub(super) const RECORD: &str = "stability.json";

/// The fields of one kind's object in `stability.json` a load reads.
#[derive(Deserialize)]
struct CheckRecord {
    eigenvalues: Vec<f64>,
    residuals: Vec<f64>,
    iterations: usize,
    passes: usize,
}

/// The fields of `stability.json` a load reads.
#[derive(Deserialize)]
pub(super) struct Record {
    kind: StabilityKind,
    singlet: Option<CheckRecord>,
    triplet: Option<CheckRecord>,
}

/// `[scf.stability] load`'s refusal of `why`, naming the file.
fn refused(why: &str) -> Error {
    Error::config(format!("[scf.stability] load = true: '{RECORD}' {why}"))
}

/// Refuse a `record` not of the config's `kind` and `roots`.
///
/// # Errors
/// Those refusals, `InvalidConfig` naming `[scf.stability]` and the file.
pub(super) fn check_record(record: &Record, shared: &Shared) -> Status {
    let options = shared.options::<StabilityStep>();
    let (kind, roots) = (options.kind, options.roots);
    let Kinds { singlet, triplet } = kinds(kind);
    if record.kind != kind
        || record.singlet.is_some() != singlet
        || record.triplet.is_some() != triplet
    {
        return Err(refused(&format!(
            "is the record of kind = \"{}\", not \"{}\"",
            kind_name(record.kind),
            kind_name(kind)
        )));
    }
    for (name, check) in [("singlet", &record.singlet), ("triplet", &record.triplet)] {
        let Some(check) = check else { continue };
        if check.eigenvalues.len() != roots || check.residuals.len() != roots {
            return Err(refused(&format!(
                "holds {} {name} eigenvalues and {} residuals, not roots = {roots}",
                check.eigenvalues.len(),
                check.residuals.len()
            )));
        }
    }
    Ok(())
}

/// `stability.json` read back into `out`, checked against the config: a
/// record that does not parse is refused as [`check_record`]'s are.
pub(super) fn set_record(
    out: &mut StabilityOutput,
    shared: &Shared,
    record: serde_json::Value,
) -> Status {
    let record: Record = serde_json::from_value(record).map_err(|e| refused(&e.to_string()))?;
    check_record(&record, shared)?;
    let pairs = [
        (out.singlet.as_mut(), record.singlet),
        (out.triplet.as_mut(), record.triplet),
    ];
    for (check, read) in pairs {
        if let (Some(check), Some(read)) = (check, read) {
            check.eigenvalues.copy_from_slice(&read.eigenvalues);
            check.residuals.copy_from_slice(&read.residuals);
            (check.iterations, check.passes) = (read.iterations, read.passes);
        }
    }
    Ok(())
}

/// `stability.json` built from `out` and the table.
pub(super) fn record(out: &StabilityOutput, shared: &Shared) -> serde_json::Value {
    let options = shared.options::<StabilityStep>();
    let mut record = json!({
        "kind": kind_name(options.kind),
        "stable": out.stable(),
        "tolerance": options.tolerance,
    });
    for (name, check) in out.checks() {
        record[name] = json!({
            "eigenvalues": &*check.eigenvalues,
            "residuals": &*check.residuals,
            "iterations": check.iterations,
            "passes": check.passes,
            "stable": check.stable(),
        });
    }
    record
}
