//! `caspt2_response`'s files (`docs/step_files.md`, "Files"), of its
//! `Output`: `caspt2_response.json` ([`Record`]), the energies, the
//! diagnostics, over an average the root's or the state's mix, ζ and Θ,
//! and the arrays' names; the multipliers Z
//! (`caspt2_z_orbital.npy`, over the packed pairs), z (`caspt2_z_ci.npy`,
//! every root's full layout, root r's from `r dim`) and z^c (`caspt2_inactive.npy`, `n_mo × n_mo`, of
//! an XDW or RMS state `n_mo × n_mo × n`, each rotated state's);
//! and the extra MO adjoint, h̄ (`caspt2_adjoint_h.npy`, `n_mo × n_mo`), Λ
//! (`caspt2_adjoint_lambda.npy`, `n_aux × n_mo × n_mo` in Fortran order,
//! the aux index fastest) and X (`caspt2_adjoint_x.npy`, `n_mo × n_mo`).
//! Of several functionals, the states of `[gradient] roots` and then a
//! coupling's ([`coupling::functionals`]), each array has a trailing axis
//! over them, and the record each functional's field as a list, but
//! [`ONCE`]'s, beside the `states`; of a coupling it holds `coupling` and
//! the combinations' arrays besides ([`coupling`]).

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::caspt2::CLASSES;
use serde::{Deserialize, Serialize};

use super::average::{Average, Shape, gradient_states};
use super::coupling::{self, Coupling, CouplingRecord};
use super::{Caspt2ResponseOutput, Caspt2ResponseReport, Caspt2ResponseStep};
use crate::bus::{Config, Dims, Shared};
use crate::files::{File, HostArray, read_back};
use crate::registry::Entry;
use crate::steps::caspt2::Caspt2Step;
use crate::steps::caspt2::options::Multistate;
use crate::steps::caspt2::record::rows;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::record::{joined, state_of};

/// The record's name.
pub(super) const RECORD: &str = "caspt2_response.json";
/// The arrays' names: Z's, z's, z^c's, h̄'s, Λ's and X's.
const ARRAYS: [&str; 6] = [
    "caspt2_z_orbital.npy",
    "caspt2_z_ci.npy",
    "caspt2_inactive.npy",
    "caspt2_adjoint_h.npy",
    "caspt2_adjoint_lambda.npy",
    "caspt2_adjoint_x.npy",
];

/// One class: its share of E_shift, and what its cut dropped.
#[derive(Serialize, Deserialize)]
struct ClassRecord {
    name: String,
    energy: f64,
    dropped: usize,
}

/// `caspt2_response.json`.
#[derive(Serialize, Deserialize)]
struct Record {
    frozen_core: usize,
    shift: f64,
    imaginary_shift: f64,
    e_casscf: f64,
    e_shift: f64,
    e2: f64,
    classes: Vec<ClassRecord>,
    amplitude_residual: f64,
    multiplier_residual: f64,
    least_denominator: f64,
    phi: f64,
    max_zc: f64,
    min_inactive_gap: f64,
    residual: f64,
    products: usize,
    asymmetry: [f64; 6],
    /// Of an average alone, as the rest to `arrays`: `[gradient] root`,
    /// under a multistate form `state` with the form, XDW's ζ, H_eff's
    /// eigenvalues and gap, max |τ| and, of XDW and RMS, ω by rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    root: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    multistate: Option<Multistate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    zeta: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    omega: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    state: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    eigenvalues: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    heff_gap: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tau: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_zeta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    root_gap: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    mix: Vec<f64>,
    /// ζ's pair matrix, ζ_sr at `r + n s`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pairs: Vec<f64>,
    /// Θ every pair r < s.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    theta: Vec<f64>,
    /// At dynamic weights, each root's Z-vector's.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    response_residuals: Vec<f64>,
    #[serde(default)]
    arrays: Vec<String>,
}

/// The fields a record of several functionals holds once ([`joined`]).
const ONCE: [&str; 11] = [
    "coupling",
    "states",
    "frozen_core",
    "shift",
    "imaginary_shift",
    "multistate",
    "zeta",
    "omega",
    "eigenvalues",
    "response_residuals",
    "arrays",
];

/// `caspt2_response.json` from `out`: of several functionals, each one's
/// record joined; beside several, or a coupling, the `states`.
fn record(out: &Caspt2ResponseOutput, _: &Shared) -> serde_json::Value {
    let mut parts: Vec<_> = (0..out.report.len()).map(|k| of(out, k)).collect();
    let several = parts.len() > 1;
    let mut record = match several {
        true => joined(&parts, &ONCE),
        false => parts.remove(0),
    };
    if several || out.coupling.is_some() {
        record["states"] = (out.average.as_ref())
            .map_or(Vec::new(), |a| a.states.clone())
            .into();
    }
    if let Some(k) = &out.coupling {
        record["coupling"] = serde_json::to_value(k.record()).expect("plain numbers");
    }
    record
}

/// The record of functional `k` of `out`'s, without `states`; `state` of a
/// coupling's none.
fn of(out: &Caspt2ResponseOutput, k: usize) -> serde_json::Value {
    let r = &out.report[k];
    let (frozen_core, shift, imaginary_shift) = out.settings;
    let classes = (CLASSES.iter().zip(r.classes))
        .zip(r.dropped)
        .map(|((class, energy), dropped)| ClassRecord {
            name: format!("{class:?}"),
            energy,
            dropped,
        })
        .collect();
    let average = out.average.as_ref();
    let multistate = average.filter(|a| a.form != Multistate::None);
    let whole = |slab: fn(&Average) -> &[f64]| average.map_or(Vec::new(), |a| slab(a).to_vec());
    let slab = |slab: fn(&Average) -> &[f64]| {
        average.map_or(Vec::new(), |a| slab(a)[a.at(slab(a), k)].to_vec())
    };
    let record = Record {
        frozen_core,
        shift,
        imaginary_shift,
        e_casscf: r.e_casscf,
        e_shift: r.e_shift,
        e2: r.e2,
        classes,
        amplitude_residual: r.solves[0],
        multiplier_residual: r.solves[1],
        least_denominator: r.least_denominator,
        phi: r.phi,
        max_zc: r.max_zc,
        min_inactive_gap: r.min_inactive_gap,
        residual: r.residual,
        products: r.products,
        asymmetry: r.asymmetry,
        root: match multistate {
            None => average.map(|a| a.states[k]),
            Some(_) => None,
        },
        multistate: multistate.map(|a| a.form),
        zeta: average.and_then(|a| a.zeta),
        omega: average.map_or(Vec::new(), |a| rows(&a.omega)),
        state: multistate.and_then(|a| a.states.get(k).copied()),
        eigenvalues: whole(|a| &a.eigenvalues),
        heff_gap: r.heff_gap,
        tau: r.tau,
        max_zeta: r.max_zeta,
        root_gap: r.root_gap,
        mix: slab(|a| &a.mix),
        pairs: slab(|a| &a.pairs),
        theta: slab(|a| &a.theta),
        response_residuals: whole(|a| &a.residuals),
        arrays: (ARRAYS.iter())
            .chain(out.coupling.iter().flat_map(|_| &coupling::ARRAYS))
            .map(|&name| name.to_owned())
            .collect(),
    };
    serde_json::to_value(record).expect("the record is plain numbers")
}

/// `caspt2_response.json` read back into `out`: refused, `InvalidConfig`
/// naming the step's table and the file, where its frozen core or shifts
/// are not the config's, its classes are not eight or it is of another
/// root, form or list of states ([`Average::check`]) or coupling
/// ([`coupling::read_back`]).
fn set_record(out: &mut Caspt2ResponseOutput, _: &Shared, value: serde_json::Value) -> Status {
    let states = value.get("states").cloned().unwrap_or_default();
    let states: Option<Vec<usize>> = read_back::<Caspt2ResponseStep, _>(RECORD, states)?;
    let pair = value.get("coupling").cloned().unwrap_or_default();
    let pair: Option<CouplingRecord> = read_back::<Caspt2ResponseStep, _>(RECORD, pair)?;
    coupling::read_back(pair.as_ref(), out.coupling.as_mut())?;
    let count = states.as_ref().map_or(1, Vec::len)
        + pair.as_ref().map_or(0, |k| 1 + usize::from(k.pieces));
    let records: Vec<Record> = match count {
        1 => Vec::from([read_back::<Caspt2ResponseStep, _>(RECORD, value)?]),
        _ => (0..count)
            .map(|k| read_back::<Caspt2ResponseStep, _>(RECORD, state_of(&value, k, &ONCE)))
            .collect::<Result<_>>()?,
    };
    for r in &records {
        let settings = (r.frozen_core, r.shift, r.imaginary_shift);
        if settings != out.settings || r.classes.len() != CLASSES.len() {
            return Err(Error::config(format!(
                "[{}] load = true: '{RECORD}' is the record of {} classes at (frozen_core, \
                 shift, imaginary_shift) = {settings:?}, not of eight at [caspt2]'s {:?}",
                Caspt2ResponseStep::TABLE,
                r.classes.len(),
                out.settings
            )));
        }
        let lens = [
            &r.mix,
            &r.pairs,
            &r.theta,
            &r.response_residuals,
            &r.eigenvalues,
            &r.omega.concat(),
        ];
        let one = r.state.or(r.root).unwrap_or(0);
        let got = Shape {
            form: r.multistate.unwrap_or_default(),
            zeta: r.zeta,
            states: states.clone().unwrap_or_else(|| Vec::from([one])),
            lens: lens.map(Vec::len),
        };
        Average::check(&got, out.average.as_ref())?;
    }
    for (k, r) in records.into_iter().enumerate() {
        if let Some(average) = out.average.as_mut() {
            let slabs = [
                &r.mix[..],
                &r.pairs,
                &r.theta,
                &r.response_residuals,
                &r.eigenvalues,
                &r.omega.concat(),
            ];
            average.read_back(k, slabs);
        }
        out.report[k] = Caspt2ResponseReport {
            e_casscf: r.e_casscf,
            e_shift: r.e_shift,
            e2: r.e2,
            classes: std::array::from_fn(|k| r.classes[k].energy),
            dropped: std::array::from_fn(|k| r.classes[k].dropped),
            solves: [r.amplitude_residual, r.multiplier_residual],
            least_denominator: r.least_denominator,
            phi: r.phi,
            max_zc: r.max_zc,
            min_inactive_gap: r.min_inactive_gap,
            residual: r.residual,
            products: r.products,
            asymmetry: r.asymmetry,
            max_zeta: r.max_zeta,
            root_gap: r.root_gap,
            tau: r.tau,
            heff_gap: r.heff_gap,
        };
    }
    Ok(())
}

/// The record, the multipliers and the extra adjoint (the module doc), of
/// several functionals a trailing axis over them, and a coupling's arrays.
pub(super) fn files(config: &Config, dims: &Dims) -> Vec<File<Caspt2ResponseOutput>> {
    let space = config.options::<CasscfStep>().space(config, dims).ok();
    let (m, q) = (dims.n_ao, dims.eri.n_aux);
    let count = (space.as_ref())
        .and_then(|s| Pairs::new(m, s.n_core, s.n_act).ok())
        .map_or(0, |p| p.count());
    let dim = space.as_ref().map_or(0, |s| {
        let set = |k: usize| StringSet::new(s.n_act, k).map_or(0, |set| set.count());
        set(s.electrons.0) * set(s.electrons.1)
    }) * config.options::<CasscfStep>().nroots;
    let [z_o, z_c, zc, h_bar, lambda, x] = ARRAYS;
    let states = gradient_states(config).len() + coupling::functionals(config);
    // Of XDW and RMS each rotated state's.
    let frames = match config.options::<Caspt2Step>().zeta() {
        Some(_) => &[m, m, config.options::<CasscfStep>().nroots][..],
        None => &[m, m],
    };
    let each = |shape: &[usize]| {
        let axis = (states > 1).then_some(states);
        shape.iter().copied().chain(axis).collect::<Vec<_>>()
    };
    let host = |name, shape: &[usize], array: HostArray<Caspt2ResponseOutput>| {
        File::host(name, each(shape), false, array)
    };
    let mut files = Vec::from([
        File::record(RECORD, record, set_record),
        File::device(
            z_o,
            each(&[count]),
            |out| std::slice::from_ref(&out.z_o),
            |out| std::slice::from_mut(&mut out.z_o),
        ),
        File::device(
            z_c,
            each(&[dim]),
            |out| std::slice::from_ref(&out.z_c),
            |out| std::slice::from_mut(&mut out.z_c),
        ),
        host(zc, frames, (|out| &out.zc, |out| &mut out.zc)),
        host(h_bar, &[m, m], (|out| &out.h_bar, |out| &mut out.h_bar)),
        host(
            lambda,
            &[q, m, m],
            (|out| &out.lambda, |out| &mut out.lambda),
        ),
        host(x, &[m, m], (|out| &out.x, |out| &mut out.x)),
    ]);
    if coupling::pair_states(config).is_some() {
        files.extend(coupling::files(count, dim, m));
    }
    files
}

/// The step's lines: a state's energies and solves, its diagnostics and
/// over an average its own; then a coupling's, each functional's
/// diagnostics among them.
pub(super) fn report(out: &Caspt2ResponseOutput) -> Vec<String> {
    let mut lines = Vec::new();
    let states = (out.average.as_ref()).map_or(1, |a| a.states.len());
    for (k, r) in out.report.iter().enumerate() {
        if k >= states {
            lines.push(format!(
                "caspt2_response: {}: max |z^c| {:.3e}, Φ {:.3e}, max |ζ| {:.3e}; the gate's \
                 blocks {:?}",
                if k == states { "h_PQ" } else { "d^XMS" },
                r.max_zc,
                r.phi,
                r.max_zeta.unwrap_or(0.0),
                r.asymmetry
            ));
            continue;
        }
        lines.push(format!(
            "caspt2_response: E2 = {:.10} Eh over the CASSCF's {:.10}; the amplitudes at {:.1e}, \
             their multiplier at {:.1e}, the Z-vector at {:.3e} in {} products",
            r.e2, r.e_casscf, r.solves[0], r.solves[1], r.residual, r.products
        ));
        lines.push(format!(
            "caspt2_response: max |z^c| {:.3e}, min inactive gap {:.3e}, Φ {:.3e}; the gate's \
             blocks {:?}",
            r.max_zc, r.min_inactive_gap, r.phi, r.asymmetry
        ));
        lines.extend(out.average.as_ref().map(|a| a.line(k, r)));
    }
    lines.extend(out.coupling.as_ref().map(Coupling::line));
    lines
}
