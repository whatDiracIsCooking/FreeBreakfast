//! `nevpt2_response`'s files (`docs/step_files.md`, "Files"), of its
//! `Output` ([`Nevpt2ResponseOutput`]): `nevpt2_response.json`, the
//! diagnostics and the class energies, which a load reads, and of a QD
//! state its `quasi_degenerate` record (the state, H_eff's eigenvalues, the
//! mix ρ, with dynamic weights ρ + q + u, ζ's pair matrix, Θ and the
//! gaps, [`super::qd_record`]'s), and with dynamic weights
//! `response_residuals`, each root's Z-vector's true residual; the
//! multipliers Z (`nevpt2_z_orbital.npy`, over the packed pairs), z
//! (`nevpt2_z_ci.npy`, every root's full layout, root r's from `r dim`)
//! and z^c (`nevpt2_inactive.npy`, `n_mo × n_mo`); and the extra MO adjoint the
//! derivative pass reads, h̄ (`nevpt2_adjoint_h.npy`, `n_mo × n_mo`), Λ
//! (`nevpt2_adjoint_lambda.npy`, `n_aux × n_mo × n_mo` in Fortran order,
//! the aux index fastest) and X (`nevpt2_adjoint_x.npy`, `n_mo × n_mo`).
//! Of a coupling, the `coupling` module's (h_PQ's own, beside d^CAS's and
//! d^PT2's), alone in the state's place, the mix, ζ and Θ empty, beside
//! `[gradient]` after QD state K's; with dynamic weights, `kept`'s.

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Status};
use fb_mcscf::nevpt2::sc::Class;
use fb_mcscf::orbital_pairs::Pairs;
use serde::{Deserialize, Serialize};

use super::Nevpt2ResponseStep;
use super::coupling::{self, CouplingRecord};
use super::dynamic::kept::{self, WeightTerms};
use super::nac;
use super::output::{Nevpt2ResponseOutput, Report};
use super::qd;
use super::qd_record::{self, QdRecord};
use crate::bus::{Config, Dims, Shared};
use crate::files::File;
use crate::registry::Entry;
use crate::steps::casscf::CasscfStep;
use crate::steps::nevpt2::options::{Contraction, name};

/// `nevpt2_response.json`'s name.
pub(super) const RECORD: &str = "nevpt2_response.json";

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
    contraction: Contraction,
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
}

/// `nevpt2_response.json` from `out`.
fn record(out: &Nevpt2ResponseOutput, _: &Shared) -> serde_json::Value {
    let pc = out.contraction == Contraction::Pc;
    let classes = (Class::ALL.iter().enumerate())
        .map(|(k, &class)| ClassRecord {
            name: name(class),
            energy: out.classes[k],
            dropped: pc.then(|| out.dropped[k]),
        })
        .collect();
    let record = Record {
        contraction: out.contraction,
        frozen_core: out.frozen,
        report: out.report[0],
        classes,
        quasi_degenerate: out.qd.as_ref().map(qd_record::record),
        response_residuals: out.residuals.to_vec(),
        coupling: out.coupling.as_ref().map(coupling::record),
        dynamic: out.kept.as_ref().map(kept::record),
    };
    serde_json::to_value(record).expect("the record is plain numbers")
}

/// `nevpt2_response.json` read back into `out`: refused, `InvalidConfig`
/// naming the step's table and the file, where its contraction or its
/// frozen count is not the config's or its classes are not eight, or its
/// QD state, root residuals or weight terms are not the config's.
fn set_record(out: &mut Nevpt2ResponseOutput, _: &Shared, value: serde_json::Value) -> Status {
    let r: Record = crate::files::read_back::<Nevpt2ResponseStep, _>(RECORD, value)?;
    let config = (out.contraction, out.frozen);
    if (r.contraction, r.frozen_core) != config || r.classes.len() != 8 {
        return Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' is the {:?} record of {} classes at {} frozen, not the \
             config's {:?} of eight at {}",
            Nevpt2ResponseStep::TABLE,
            r.contraction,
            r.classes.len(),
            r.frozen_core,
            config.0,
            config.1
        )));
    }
    qd_record::read_back(r.quasi_degenerate, out.qd.as_mut())?;
    kept::read_back((r.response_residuals, r.dynamic), out)?;
    coupling::read_back(r.coupling, out.coupling.as_mut())?;
    out.report[0] = r.report;
    for (k, class) in r.classes.iter().enumerate() {
        out.classes[k] = class.energy;
        out.dropped[k] = class.dropped.unwrap_or(0);
    }
    Ok(())
}

/// The record, the multipliers and the extra adjoint (the module doc).
pub(super) fn files(config: &Config, dims: &Dims) -> Vec<File<Nevpt2ResponseOutput>> {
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
    files.extend::<[File<Nevpt2ResponseOutput>; 6]>([
        File::device(
            "nevpt2_z_orbital.npy",
            Vec::from([count]),
            |out| std::slice::from_ref(&out.z_o),
            |out| std::slice::from_mut(&mut out.z_o),
        ),
        File::device(
            "nevpt2_z_ci.npy",
            Vec::from([dim]),
            |out| std::slice::from_ref(&out.z_c),
            |out| std::slice::from_mut(&mut out.z_c),
        ),
        File::host(
            "nevpt2_inactive.npy",
            Vec::from([m, m]),
            false,
            (|out| &out.zc, |out| &mut out.zc),
        ),
        File::host(
            "nevpt2_adjoint_h.npy",
            Vec::from([m, m]),
            false,
            (|out| &out.h_bar, |out| &mut out.h_bar),
        ),
        File::host(
            "nevpt2_adjoint_lambda.npy",
            Vec::from([q, m, m]),
            false,
            (|out| &out.lambda, |out| &mut out.lambda),
        ),
        File::host(
            "nevpt2_adjoint_x.npy",
            Vec::from([m, m]),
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
    got: &fb_mcscf::nevpt2::lagrangian::Lagrangian,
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
