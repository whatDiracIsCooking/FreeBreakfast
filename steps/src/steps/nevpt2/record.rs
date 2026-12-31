//! `nevpt2.json`, the `nevpt2` step's record ([`record`], [`set_record`]),
//! and the step's lines ([`report`]), in a module of their own beside the
//! step.

use fb_core::error_handling::{Error, Status};
use fb_mrpt::class::Class;
use serde::{Deserialize, Serialize};

use super::options::{Contraction, Perturbers, name};
use super::{Nevpt2Output, Nevpt2Step};
use crate::bus::Shared;

/// `nevpt2.json`'s name.
pub(super) const RECORD: &str = "nevpt2.json";

/// One class of one root in `nevpt2.json`: SC's norm, or PC's dropped
/// count, beside its energy.
#[derive(Serialize, Deserialize)]
struct ClassRecord {
    name: String,
    energy: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    norm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dropped: Option<u64>,
}

/// One root in `nevpt2.json`.
#[derive(Serialize, Deserialize)]
struct RootRecord {
    reference_energy: f64,
    correlation_energy: f64,
    energy: f64,
    classes: Vec<ClassRecord>,
}

/// `nevpt2.json`: the contraction, the frozen core resolved, and each
/// root's reference energy, its classes, their sum and the total, and
/// `perturbers` where it is `"uniform"`; a load reads it all back,
/// refusing a record of another contraction, perturber space, frozen
/// count or root count, or one without or with `quasi_degenerate` where
/// the config differs. `naf_threshold` is there where the config set it,
/// and a load, which the key is refused beside, refuses its record.
#[derive(Serialize, Deserialize)]
struct Record {
    contraction: Contraction,
    frozen_core: usize,
    roots: Vec<RootRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    quasi_degenerate: Option<QdRecord>,
    #[serde(default, skip_serializing_if = "Perturbers::is_state_specific")]
    perturbers: Perturbers,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    naf_threshold: Option<f64>,
}

/// QD's part of `nevpt2.json`: H_eff by rows, its eigenvalues ascending
/// and its eigenvectors, each a list over the roots.
#[derive(Serialize, Deserialize)]
struct QdRecord {
    effective_hamiltonian: Vec<Vec<f64>>,
    energies: Vec<f64>,
    vectors: Vec<Vec<f64>>,
}

/// `nevpt2.json` built from `out`.
pub(super) fn record(out: &Nevpt2Output, shared: &Shared) -> serde_json::Value {
    let sc = out.contraction == Contraction::Sc;
    let roots = (0..out.references.len())
        .map(|r| RootRecord {
            reference_energy: out.references[r],
            correlation_energy: out.correlation[r],
            energy: out.references[r] + out.correlation[r],
            classes: (Class::ALL.iter().enumerate())
                .map(|(k, &class)| ClassRecord {
                    name: name(class),
                    energy: out.classes[r * 8 + k],
                    norm: sc.then(|| out.norms[r * 8 + k]),
                    dropped: (!sc).then(|| out.dropped[r * 8 + k]),
                })
                .collect(),
        })
        .collect();
    let n = out.references.len();
    let rows = |m: &[f64]| m.chunks(n.max(1)).map(<[f64]>::to_vec).collect();
    let record = Record {
        contraction: out.contraction,
        frozen_core: out.frozen,
        roots,
        quasi_degenerate: out.qd.as_ref().map(|q| QdRecord {
            effective_hamiltonian: rows(&q.heff),
            energies: q.eigenvalues.to_vec(),
            vectors: rows(&q.eigenvectors),
        }),
        perturbers: out.perturbers,
        naf_threshold: shared.options::<Nevpt2Step>().naf_threshold,
    };
    serde_json::to_value(record).expect("the record is plain numbers")
}

/// `nevpt2.json` read back into `out`: refused, `InvalidConfig` naming
/// `[nevpt2]` and the file, where its contraction or its roots are not
/// the config's.
pub(super) fn set_record(out: &mut Nevpt2Output, _: &Shared, value: serde_json::Value) -> Status {
    let r: Record = crate::files::read_back::<Nevpt2Step, _>(RECORD, value)?;
    if let Some(t) = r.naf_threshold {
        return Err(Error::config(format!(
            "[nevpt2] load = true: '{RECORD}' is the energy at naf_threshold = {t}, not the whole \
             fitting set's"
        )));
    }
    let roots = out.references.len();
    let shaped = r.roots.iter().all(|root| root.classes.len() == 8);
    let same = (r.contraction, r.frozen_core, r.perturbers)
        == (out.contraction, out.frozen, out.perturbers);
    let qd_shaped = match (&r.quasi_degenerate, &out.qd) {
        (None, None) => true,
        (Some(q), Some(_)) => {
            q.energies.len() == roots
                && (q.effective_hamiltonian.iter().chain(&q.vectors)).all(|row| row.len() == roots)
                && q.effective_hamiltonian.len() == roots
                && q.vectors.len() == roots
        }
        _ => false,
    };
    if !same || r.roots.len() != roots || !shaped || !qd_shaped {
        return Err(Error::config(format!(
            "[nevpt2] load = true: '{RECORD}' is the {:?} ({:?}) record of {} roots at {} frozen, \
             not the config's {:?} ({:?}) of {roots} at {}",
            r.contraction,
            r.perturbers,
            r.roots.len(),
            r.frozen_core,
            out.contraction,
            out.perturbers,
            out.frozen
        )));
    }
    if let (Some(q), Some(into)) = (&r.quasi_degenerate, out.qd.as_mut()) {
        let flat = |m: &[Vec<f64>]| m.iter().flatten().copied().collect::<Vec<f64>>();
        into.heff.copy_from_slice(&flat(&q.effective_hamiltonian));
        into.eigenvectors.copy_from_slice(&flat(&q.vectors));
        into.eigenvalues.copy_from_slice(&q.energies);
    }
    for (k, root) in r.roots.iter().enumerate() {
        out.references[k] = root.reference_energy;
        out.correlation[k] = root.correlation_energy;
        for (j, class) in root.classes.iter().enumerate() {
            out.classes[k * 8 + j] = class.energy;
            out.norms[k * 8 + j] = class.norm.unwrap_or(0.0);
            out.dropped[k * 8 + j] = class.dropped.unwrap_or(0);
        }
    }
    Ok(())
}

/// The step's lines: per root its total and correlation energy, then its
/// classes.
pub(super) fn report(out: &Nevpt2Output) -> Vec<String> {
    let sc = out.contraction == Contraction::Sc;
    let what = match (sc, out.perturbers) {
        (true, _) => "SC",
        (false, Perturbers::StateSpecific) => "PC",
        (false, Perturbers::Uniform) => "uniform PC",
    };
    let mut lines = Vec::new();
    for r in 0..out.references.len() {
        lines.push(format!(
            "nevpt2: {what} root {r}{}: E = {:.10} Eh, E_corr = {:.10} Eh over the reference's \
             {:.10}, {} core orbitals frozen",
            if out.qd.is_some() {
                " (the QD diagonal)"
            } else {
                ""
            },
            out.references[r] + out.correlation[r],
            out.correlation[r],
            out.references[r],
            out.frozen
        ));
        let classes: Vec<String> = (Class::ALL.iter().enumerate())
            .map(|(k, &class)| {
                let at = r * 8 + k;
                match sc {
                    true => format!(
                        "{} {:.10} (norm {:.6})",
                        name(class),
                        out.classes[at],
                        out.norms[at]
                    ),
                    false => format!(
                        "{} {:.10} ({} dropped)",
                        name(class),
                        out.classes[at],
                        out.dropped[at]
                    ),
                }
            })
            .collect();
        lines.push(format!(
            "nevpt2: root {r}'s classes: {}",
            classes.join(", ")
        ));
    }
    if let Some(q) = &out.qd {
        let n = out.references.len();
        for k in 0..n {
            let v: Vec<String> = (q.eigenvectors[k * n..(k + 1) * n].iter())
                .map(|x| format!("{x:.6}"))
                .collect();
            lines.push(format!(
                "nevpt2: {what}-QD state {k}: E = {:.10} Eh, over the roots [{}]",
                q.eigenvalues[k],
                v.join(", ")
            ));
        }
    }
    lines
}
