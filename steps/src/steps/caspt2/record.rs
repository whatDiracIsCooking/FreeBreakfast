//! `caspt2.json`, the `caspt2` step's record ([`record`], [`set_record`]),
//! and the step's lines ([`report`]), in a module of their own beside the
//! step.

use fb_core::error_handling::{Error, Status};
use fb_mrpt::caspt2::CLASSES;
use fb_mrpt::caspt2::state::Results;
use serde::{Deserialize, Serialize};

use super::options::Multistate;
use super::{Caspt2Output, Caspt2Step, States};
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

/// The multistate form's answer in `caspt2.json`, every matrix by rows
/// (`docs/caspt2.md`, "What a run writes").
#[derive(Serialize, Deserialize)]
struct MultistateRecord {
    form: Multistate,
    /// XDW's ζ; none for XMS, and for RMS, whose ζ is ∞.
    zeta: Option<f64>,
    weights: Vec<f64>,
    rotation: Vec<Vec<f64>>,
    /// XDW's and RMS's ω.
    omega: Option<Vec<Vec<f64>>>,
    heff: Vec<Vec<f64>>,
    energies: Vec<f64>,
    vectors: Vec<Vec<f64>>,
    vectors_original: Vec<Vec<f64>>,
}

/// `caspt2.json`: the frozen core as a count, the shifts and IPEA, each
/// root's entries, each rotated state's with `multistate`, and the
/// multistate answer; a load reads it all back, refusing a record of
/// other settings, another form or another root count.
#[derive(Serialize, Deserialize)]
struct Record {
    frozen_core: usize,
    shift: f64,
    imaginary_shift: f64,
    ipea: f64,
    roots: Vec<RootRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    multistate: Option<MultistateRecord>,
}

/// `m`, `n × n` row-major, by rows.
pub(crate) fn rows(m: &[f64]) -> Vec<Vec<f64>> {
    let n = m.len().isqrt();
    m.chunks(n.max(1)).map(<[f64]>::to_vec).collect()
}

/// The record of `m`.
fn multistate(m: &States) -> MultistateRecord {
    MultistateRecord {
        form: m.form,
        zeta: (m.form == Multistate::Xdw).then_some(m.zeta),
        weights: m.weights.to_vec(),
        rotation: rows(&m.rotation),
        omega: (!m.omega.is_empty()).then(|| rows(&m.omega)),
        heff: rows(&m.heff),
        energies: m.energies.to_vec(),
        vectors: rows(&m.vectors),
        vectors_original: rows(&m.original),
    }
}

/// `r` read back into `m`: `false` where its form, ζ or shape is not
/// `m`'s.
fn set_multistate(m: &mut States, r: &MultistateRecord) -> bool {
    let flat = |x: &[Vec<f64>]| x.concat();
    let fits = r.form == m.form
        && r.zeta == (m.form == Multistate::Xdw).then_some(m.zeta)
        && r.weights.len() == m.weights.len()
        && flat(&r.rotation).len() == m.rotation.len()
        && r.omega.as_ref().map_or(0, |o| flat(o).len()) == m.omega.len()
        && flat(&r.heff).len() == m.heff.len()
        && r.energies.len() == m.energies.len()
        && flat(&r.vectors).len() == m.vectors.len()
        && flat(&r.vectors_original).len() == m.original.len();
    if fits {
        m.weights.copy_from_slice(&r.weights);
        m.rotation.copy_from_slice(&flat(&r.rotation));
        if let Some(o) = &r.omega {
            m.omega.copy_from_slice(&flat(o));
        }
        m.heff.copy_from_slice(&flat(&r.heff));
        m.energies.copy_from_slice(&r.energies);
        m.vectors.copy_from_slice(&flat(&r.vectors));
        m.original.copy_from_slice(&flat(&r.vectors_original));
    }
    fits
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
        multistate: out.multistate.as_ref().map(multistate),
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
    let form = (out.multistate.as_mut(), r.multistate.as_ref());
    let same = match form {
        (None, None) => true,
        (Some(m), Some(r)) => set_multistate(m, r),
        _ => false,
    };
    if !same {
        return Err(Error::config(format!(
            "[caspt2] load = true: '{RECORD}' is not the record of the config's multistate form, \
             ζ and {roots} roots"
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

/// The step's lines: per root, or rotated state with `multistate`, its
/// total, E2 over the reference, E0 and the weight, then its classes; then
/// the multistate energies.
pub(super) fn report(out: &Caspt2Output) -> Vec<String> {
    let mut lines = Vec::new();
    let what = match out.multistate {
        Some(_) => "rotated state",
        None => "root",
    };
    for (k, (e, r)) in out.references.iter().zip(out.results.iter()).enumerate() {
        lines.push(format!(
            "caspt2: {what} {k}: E = {:.10} Eh, E2 = {:.10} Eh over the reference's {e:.10}, \
             E0 = {:.10}, weight {:.6}, {} iterations to {:.1e}",
            r.total, r.e2, r.e0, r.weight, r.iterations, r.residual
        ));
        let classes: Vec<String> = (CLASSES.iter().zip(r.classes))
            .map(|(class, energy)| format!("{class:?} {energy:.10}"))
            .collect();
        lines.push(format!(
            "caspt2: {what} {k}'s classes: {}",
            classes.join(", ")
        ));
    }
    if let Some(m) = &out.multistate {
        let form = serde_json::to_value(m.form).unwrap_or_default();
        for (k, e) in m.energies.iter().enumerate() {
            lines.push(format!("caspt2 {form}: state {k}: E = {e:.10} Eh"));
        }
    }
    lines
}
