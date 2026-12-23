//! `caspt2.json`, the `caspt2` step's record ([`record`], [`set_record`]),
//! and the step's lines ([`report`]), in a module of their own beside the
//! step.

use fb_core::error_handling::{Error, Status};
use fb_mcscf::caspt2::CLASSES;
use fb_mcscf::caspt2::state::Results;
use serde::{Deserialize, Serialize};

use super::{Caspt2Output, Caspt2Step};
use crate::bus::Shared;

/// `caspt2.json`'s name.
pub(super) const RECORD: &str = "caspt2.json";

/// One class of one root: its share of E_shift.
#[derive(Serialize, Deserialize)]
struct ClassRecord {
    name: String,
    energy: f64,
}

/// One root in `caspt2.json` (`docs/caspt2.md`, "What a run writes").
#[derive(Serialize, Deserialize)]
struct RootRecord {
    reference_energy: f64,
    e0: f64,
    classes: Vec<ClassRecord>,
    e_shift: f64,
    e2: f64,
    energy: f64,
    weight: f64,
    iterations: usize,
    residual: f64,
    least_denominator: f64,
}

/// `caspt2.json`: the frozen core as a count, the shifts and IPEA, and
/// each root's entries; a load reads it all back, refusing a record of
/// other settings or another root count.
#[derive(Serialize, Deserialize)]
struct Record {
    frozen_core: usize,
    shift: f64,
    imaginary_shift: f64,
    ipea: f64,
    roots: Vec<RootRecord>,
}

/// `caspt2.json` built from `out`.
pub(super) fn record(out: &Caspt2Output, _: &Shared) -> serde_json::Value {
    let roots = (out.references.iter().zip(out.results.iter()))
        .map(|(&reference_energy, r)| RootRecord {
            reference_energy,
            e0: r.e0,
            classes: (CLASSES.iter().zip(r.classes))
                .map(|(class, energy)| ClassRecord {
                    name: format!("{class:?}"),
                    energy,
                })
                .collect(),
            e_shift: r.e_shift,
            e2: r.e2,
            energy: r.total,
            weight: r.weight,
            iterations: r.iterations,
            residual: r.residual,
            least_denominator: r.least_denominator,
        })
        .collect();
    let (shift, imaginary_shift, ipea) = out.settings;
    let record = Record {
        frozen_core: out.frozen,
        shift,
        imaginary_shift,
        ipea,
        roots,
    };
    serde_json::to_value(record).expect("the record is plain numbers")
}

/// `caspt2.json` read back into `out`: refused, `InvalidConfig` naming
/// `[caspt2]` and the file, where its settings or its roots are not the
/// config's.
pub(super) fn set_record(out: &mut Caspt2Output, _: &Shared, value: serde_json::Value) -> Status {
    let r: Record = crate::files::read_back::<Caspt2Step, _>(RECORD, value)?;
    let roots = out.results.len();
    let shaped = r
        .roots
        .iter()
        .all(|root| root.classes.len() == CLASSES.len());
    let settings = (r.shift, r.imaginary_shift, r.ipea);
    let frozen = (r.frozen_core, out.frozen);
    if settings != out.settings || frozen.0 != frozen.1 || r.roots.len() != roots || !shaped {
        return Err(Error::config(format!(
            "[caspt2] load = true: '{RECORD}' is the record of {} roots at (shift, \
             imaginary_shift, ipea) = {settings:?} and {} frozen, not the config's {roots} at \
             {:?} and {}",
            r.roots.len(),
            frozen.0,
            out.settings,
            frozen.1
        )));
    }
    for (k, root) in r.roots.iter().enumerate() {
        out.references[k] = root.reference_energy;
        let mut classes = [0.0; 8];
        for (to, class) in classes.iter_mut().zip(&root.classes) {
            *to = class.energy;
        }
        out.results[k] = Results {
            e0: root.e0,
            classes,
            e_shift: root.e_shift,
            e2: root.e2,
            total: root.energy,
            weight: root.weight,
            iterations: root.iterations,
            residual: root.residual,
            least_denominator: root.least_denominator,
        };
    }
    Ok(())
}

/// The step's lines: per root its total, E2 over the reference, E0 and
/// the weight, then its classes.
pub(super) fn report(out: &Caspt2Output) -> Vec<String> {
    let mut lines = Vec::new();
    for (k, (e, r)) in out.references.iter().zip(out.results.iter()).enumerate() {
        lines.push(format!(
            "caspt2: root {k}: E = {:.10} Eh, E2 = {:.10} Eh over the reference's {e:.10}, \
             E0 = {:.10}, weight {:.6}, {} iterations to {:.1e}",
            r.total, r.e2, r.e0, r.weight, r.iterations, r.residual
        ));
        let classes: Vec<String> = (CLASSES.iter().zip(r.classes))
            .map(|(class, energy)| format!("{class:?} {energy:.10}"))
            .collect();
        lines.push(format!(
            "caspt2: root {k}'s classes: {}",
            classes.join(", ")
        ));
    }
    lines
}
