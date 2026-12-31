//! `nevpt2_response`'s files (`docs/step_files.md`, "Files"), of its
//! `Output` ([`Nevpt2ResponseOutput`]): `nevpt2_response.json`, the
//! diagnostics and the class energies, which a load reads, and of a QD
//! state its `quasi_degenerate` record (the state, H_eff's eigenvalues and
//! eigenvectors R, the mix ρ, with dynamic weights ρ + q + u, ζ's pair
//! matrix, Θ, the gaps and under the uniform perturber space max |τ|,
//! [`super::qd_record`]'s)
//! and `"perturbers": "uniform"`, and with dynamic weights
//! `response_residuals`, each root's Z-vector's true residual; the
//! multipliers Z (`nevpt2_z_orbital.npy`, over the packed pairs), z
//! (`nevpt2_z_ci.npy`, every root's full layout, root r's from `r dim`)
//! and z^c (`nevpt2_inactive.npy`, `n_mo × n_mo`); and the extra MO adjoint the
//! derivative pass reads, h̄ (`nevpt2_adjoint_h.npy`, `n_mo × n_mo`), Λ
//! (`nevpt2_adjoint_lambda.npy`, `n_aux × n_mo × n_mo` in Fortran order,
//! the aux index fastest) and X (`nevpt2_adjoint_x.npy`, `n_mo × n_mo`).
//! Of a coupling, the `coupling` module's (h_PQ's own, beside d^CAS's and
//! d^PT2's), alone in the state's place, the mix, ζ and Θ empty, beside
//! `[gradient]` after QD state K's; with dynamic weights, `kept`'s. Of
//! several `[gradient] roots`, each state's array a trailing axis over
//! them, and the record their `states` beside each state's field as a
//! list ([`join`]). H̃'s ρ is the record's `rho`, once. Each QD column's
//! start ([`Nevpt2ResponseOutput::carried`]) is these files': a state's Z
//! and z its slab of `nevpt2_z_*`, its Θ the record's
//! `quasi_degenerate.theta` at the rotating pairs, and h_PQ's the
//! coupling's `nevpt2_hpq_z_*` and `numerator`'s Θ (with `[nac] pieces =
//! false` the folded column's). With `[nevpt2_response] write_lambda =
//! false` the list holds neither Λ ([`LAMBDA`]), which no start reads.

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::class::Class;
use serde::{Deserialize, Serialize};

use super::coupling::{self, CouplingRecord};
use super::dynamic::kept::{self, WeightTerms};
use super::output::{Nevpt2ResponseOutput, Report};
use super::qd_record::{self, QdRecord};
use super::{Nevpt2ResponseStep, lambda, nac, qd};
use crate::bus::{Config, Dims, Shared};
use crate::files::File;
use crate::registry::Entry;
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::Scf;
use crate::steps::gradient::sum::Gradient;
use crate::steps::nevpt2::options::{Contraction, Perturbers, name};

/// `nevpt2_response.json`'s name.
pub(super) const RECORD: &str = "nevpt2_response.json";
/// The states' Z and z files.
pub(super) const Z_ORBITAL: &str = "nevpt2_z_orbital.npy";
pub(super) const Z_CI: &str = "nevpt2_z_ci.npy";
/// Λ's two files, a state's and h_PQ's: `n_aux n_mo²` a column, B's size
/// class, which `[nevpt2_response] write_lambda = false` leaves unwritten;
/// each its seeds' runs ([`super::lambda`]).
pub(super) const LAMBDA: [&str; 2] = ["nevpt2_adjoint_lambda.npy", "nevpt2_hpq_adjoint_lambda.npy"];

/// One class in the record.
#[derive(Serialize, Deserialize)]
struct ClassRecord {
    name: String,
    energy: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dropped: Option<u64>,
}

/// `nevpt2_response.json`.
#[derive(Serialize, Deserialize)]
struct Record {
    /// Of several states, `[gradient] roots`; none of one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    states: Option<Vec<usize>>,
    contraction: Contraction,
    #[serde(default, skip_serializing_if = "Perturbers::is_state_specific")]
    perturbers: Perturbers,
    #[serde(default)]
    frozen_core: usize,
    #[serde(flatten)]
    report: Report,
    classes: Vec<ClassRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    quasi_degenerate: Option<QdRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    response_residuals: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    coupling: Option<CouplingRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dynamic: Option<WeightTerms>,
    /// H̃'s ρ ([`Nevpt2ResponseOutput::rho`]); a record without it loads
    /// as one no later step can start from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rho: Option<f64>,
}

/// The fields a record of several states holds once, by their path; each
/// other holds a list, a state each in `[gradient] roots`' order, and
/// `quasi_degenerate` an object of such lists.
const ONCE: [&str; 10] = [
    "states",
    "rho",
    "contraction",
    "perturbers",
    "frozen_core",
    "response_residuals",
    "coupling",
    "dynamic",
    "quasi_degenerate.eigenvalues",
    "quasi_degenerate.eigenvectors",
];

/// The record of state `k` of `out`'s, without `states`.
fn of(out: &Nevpt2ResponseOutput, k: usize) -> serde_json::Value {
    let pc = out.contraction == Contraction::Pc;
    let (classes, dropped) = (out.at(&out.classes, k), out.at(&out.dropped, k));
    let classes = (Class::ALL.iter().zip(&out.classes[classes]))
        .zip(&out.dropped[dropped])
        .map(|((&class, &energy), &dropped)| ClassRecord {
            name: name(class),
            energy,
            dropped: pc.then_some(dropped),
        })
        .collect();
    let record = Record {
        states: None,
        contraction: out.contraction,
        perturbers: out.perturbers,
        frozen_core: out.frozen,
        report: out.report[k],
        classes,
        quasi_degenerate: out.qd.as_ref().map(|q| qd_record::record(q, k)),
        response_residuals: out.residuals.to_vec(),
        coupling: out.coupling.as_ref().map(coupling::record),
        dynamic: out.kept.as_ref().map(kept::record),
        rho: out.rho,
    };
    serde_json::to_value(record).expect("the record is plain numbers")
}

/// `nevpt2_response.json` from `out`: of several states, each one's
/// record joined ([`ONCE`]) beside `states`.
fn record(out: &Nevpt2ResponseOutput, _: &Shared) -> serde_json::Value {
    let Some(states) = (out.qd.as_ref()).and_then(|q| (q.states.len() > 1).then_some(&q.states))
    else {
        return of(out, 0);
    };
    let parts: Vec<_> = (0..states.len()).map(|k| of(out, k)).collect();
    let mut joined = join(&parts, "");
    joined["states"] = serde_json::Value::from(states.clone());
    joined
}

/// The records `parts`, one a state, as one: [`ONCE`]'s fields the
/// first's, under `at` the path so far.
fn join(parts: &[serde_json::Value], at: &str) -> serde_json::Value {
    let keys = parts[0].as_object().into_iter().flat_map(|o| o.keys());
    let field = |key: &str| parts.iter().map(|p| p[key].clone()).collect::<Vec<_>>();
    let joined = keys.map(|key| {
        let value = match key.as_str() {
            _ if ONCE.contains(&format!("{at}{key}").as_str()) => parts[0][key].clone(),
            "quasi_degenerate" => join(&field(key), "quasi_degenerate."),
            _ => serde_json::Value::Array(field(key)),
        };
        (key.clone(), value)
    });
    serde_json::Value::Object(joined.collect())
}

/// State `k`'s record out of the joined `record` ([`join`]'s inverse).
fn split(record: &serde_json::Value, k: usize, at: &str) -> serde_json::Value {
    let fields = record.as_object().into_iter().flatten();
    let part = fields.map(|(key, value)| {
        let value = match key.as_str() {
            _ if ONCE.contains(&format!("{at}{key}").as_str()) => value.clone(),
            "quasi_degenerate" => split(value, k, "quasi_degenerate."),
            _ => value[k].clone(),
        };
        (key.clone(), value)
    });
    serde_json::Value::Object(part.collect())
}

/// `nevpt2_response.json` read back into `out`: refused, `InvalidConfig`
/// naming the step's table and the file, where its states are not the
/// config's `[gradient] roots`, its contraction, its `[nevpt2] perturbers`
/// or its frozen count is not the config's or its classes are not eight, or its QD state, root
/// residuals or weight terms are not the config's.
fn set_record(out: &mut Nevpt2ResponseOutput, _: &Shared, value: serde_json::Value) -> Status {
    let table = Nevpt2ResponseStep::TABLE;
    let states = value.get("states").cloned().unwrap_or_default();
    let got: Option<Vec<usize>> = crate::files::read_back::<Nevpt2ResponseStep, _>(RECORD, states)?;
    let want = (out.qd.as_ref()).and_then(|q| (q.states.len() > 1).then(|| q.states.clone()));
    if got != want {
        let of = |s: &Option<Vec<usize>>| {
            s.as_ref()
                .map_or("one state".to_owned(), |s| format!("states {s:?}"))
        };
        return Err(Error::config(format!(
            "[{table}] load = true: '{RECORD}' is of {}, not the config's {} ([gradient] roots)",
            of(&got),
            of(&want)
        )));
    }
    let n = want.map_or(1, |s| s.len());
    for k in 0..n {
        let part = if n > 1 {
            split(&value, k, "")
        } else {
            value.clone()
        };
        let r: Record = crate::files::read_back::<Nevpt2ResponseStep, _>(RECORD, part)?;
        let config = (out.contraction, out.perturbers, out.frozen);
        if (r.contraction, r.perturbers, r.frozen_core) != config || r.classes.len() != 8 {
            return Err(Error::config(format!(
                "[{table}] load = true: '{RECORD}' is the {:?} ({:?}) record of {} classes at {} \
                 frozen, not the config's {:?} ({:?}) of eight at {}",
                r.contraction,
                r.perturbers,
                r.classes.len(),
                r.frozen_core,
                config.0,
                config.1,
                config.2
            )));
        }
        qd_record::read_back(r.quasi_degenerate, out.qd.as_mut(), k)?;
        if k == 0 {
            kept::read_back((r.response_residuals, r.dynamic), out)?;
            coupling::read_back(r.coupling, out.coupling.as_mut())?;
            out.rho = r.rho;
        }
        out.report[k] = r.report;
        let (classes, dropped) = (out.at(&out.classes, k), out.at(&out.dropped, k));
        for ((energy, dropped), class) in (out.classes[classes].iter_mut())
            .zip(&mut out.dropped[dropped])
            .zip(&r.classes)
        {
            *energy = class.energy;
            *dropped = class.dropped.unwrap_or(0);
        }
    }
    Ok(())
}

/// The record, the multipliers and the extra adjoint (the module doc),
/// with `write_lambda = false` but Λ's ([`LAMBDA`]).
pub(super) fn files(config: &Config, dims: &Dims) -> Vec<File<Nevpt2ResponseOutput>> {
    let mut files = every(config, dims);
    if !config.options::<Nevpt2ResponseStep>().write_lambda {
        files.retain(|f| !LAMBDA.contains(&f.name));
    }
    files
}

/// `write_lambda`'s refusals, each `InvalidConfig` naming the key: false
/// beside `load`, and a load from an `input` without a Λ file of the
/// config's list, which a run with it false wrote.
pub(super) fn check_lambda(config: &Config, dims: &Dims) -> Result<()> {
    let table = config.options::<Nevpt2ResponseStep>();
    let name = Nevpt2ResponseStep::TABLE;
    if table.load && !table.write_lambda {
        return Err(Error::config(format!(
            "[{name}] write_lambda = false beside load = true: a loaded step writes the files \
             it read, Λ's among them"
        )));
    }
    let Some(input) = config.input.as_ref().filter(|_| table.load) else {
        return Ok(());
    };
    let files = every(config, dims).into_iter().map(|f| input.join(f.name));
    match (files.filter(|f| LAMBDA.iter().any(|l| f.ends_with(l)))).find(|f| !f.is_file()) {
        Some(missing) => Err(Error::config(format!(
            "[{name}] load = true needs '{}', which is missing: a run with [{name}] \
             write_lambda = false does not write it",
            missing.display()
        ))),
        None => Ok(()),
    }
}

/// Every file of the step's list, Λ's among them.
fn every(config: &Config, dims: &Dims) -> Vec<File<Nevpt2ResponseOutput>> {
    let space = config.options::<CasscfStep>().space(config, dims).ok();
    let (m, q) = (dims.n_ao, dims.eri.n_aux);
    let count = space
        .as_ref()
        .and_then(|s| Pairs::new(m, s.n_core, s.n_act).ok())
        .map_or(0, |p| p.count());
    let roots = config.options::<CasscfStep>().nroots;
    let dim = space.as_ref().map_or(0, |s| {
        let set = |k: usize| StringSet::new(s.n_act, k).map_or(0, |set| set.count());
        set(s.electrons.0) * set(s.electrons.1) * roots
    });
    let mut files = Vec::from([File::record(RECORD, record, set_record)]);
    // h_PQ's own, and the state's beside them where it solves one.
    let coupling = nac::states(config).map(|_| coupling::files((count, dim, m, q)));
    files.extend(coupling.into_iter().flatten());
    if !nac::solves_state(config) {
        return files;
    }
    // Of several states, a trailing axis over them.
    let n = (config.options::<Gradient<Scf>>().roots.as_ref()).map_or(1, Vec::len);
    let each = |mut shape: Vec<usize>| {
        shape.extend((n > 1).then_some(n));
        shape
    };
    files.extend::<[File<Nevpt2ResponseOutput>; 6]>([
        File::device(
            Z_ORBITAL,
            each(Vec::from([count])),
            |out| std::slice::from_ref(&out.z_o),
            |out| std::slice::from_mut(&mut out.z_o),
        ),
        File::device(
            Z_CI,
            each(Vec::from([dim])),
            |out| std::slice::from_ref(&out.z_c),
            |out| std::slice::from_mut(&mut out.z_c),
        ),
        File::host(
            "nevpt2_inactive.npy",
            each(Vec::from([m, m])),
            false,
            (|out| &out.zc, |out| &mut out.zc),
        ),
        File::host(
            "nevpt2_adjoint_h.npy",
            each(Vec::from([m, m])),
            false,
            (|out| &out.h_bar, |out| &mut out.h_bar),
        ),
        File::rows(LAMBDA[0], each(Vec::from([q, m, m])), q * m, lambda::STATES),
        File::host(
            "nevpt2_adjoint_x.npy",
            each(Vec::from([m, m])),
            false,
            (|out| &out.x, |out| &mut out.x),
        ),
    ]);
    files.extend(kept::files(config, (count, dim / roots.max(1), roots)));
    files
}

/// `got`, the Lagrangian's answer, into `out`'s class energies and
/// report, beside the CASSCF's root energy `e_casscf` and PC's `dropped`.
pub(super) fn set(
    out: &mut Nevpt2ResponseOutput,
    got: &fb_mrpt::nevpt2::lagrangian::Lagrangian,
    e_casscf: f64,
    dropped: [u64; 8],
) {
    for (k, class) in got.energies.classes.iter().enumerate() {
        out.classes[k] = class.energy;
    }
    out.dropped.copy_from_slice(&dropped);
    out.report[0] = Report {
        e_casscf,
        e_corr: got.energies.total,
        phi: got.phi,
        max_zc: got.multipliers.max_z,
        min_inactive_gap: got.multipliers.min_gap,
        residual: got.residual,
        products: got.products,
        asymmetry: got.asymmetry,
    };
}

/// The step's lines: each state's two, of a QD state its line after
/// them, then a coupling's and the dynamic weights' roots'.
pub(super) fn report(out: &Nevpt2ResponseOutput) -> Vec<String> {
    let mut lines = Vec::new();
    for (k, r) in out.report.iter().enumerate() {
        lines.push(format!(
            "nevpt2_response: {:?} E_corr = {:.10} Eh over the CASSCF's {:.10}; the Z-vector at \
             {:.3e} in {} products",
            out.contraction, r.e_corr, r.e_casscf, r.residual, r.products
        ));
        lines.push(format!(
            "nevpt2_response: max |z^c| {:.3e}, min inactive gap {:.3e}, Φ {:.3e}; the gate's \
             blocks {:?}",
            r.max_zc, r.min_inactive_gap, r.phi, r.asymmetry
        ));
        lines.extend(out.qd.as_ref().map(|q| qd::line(q, k)));
    }
    lines.extend(out.coupling.as_ref().map(coupling::line));
    let roots = (!out.residuals.is_empty()).then(|| {
        format!(
            "nevpt2_response: with dynamic weights, the roots' Z-vectors at {:?}",
            &out.residuals[..]
        )
    });
    lines.extend(roots);
    lines
}
