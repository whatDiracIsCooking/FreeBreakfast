//! `Gradient<Casscf>`'s `gradient.json` (its module's "Its files"): the
//! record ([`record`]), what its load reads ([`set`]) and the fields the
//! run's plan writes, which it requires: of a state average
//! `casscf_response`'s, beside `[nevpt2]` or `[caspt2]` its record's
//! ([`read`]);
//! of several `[gradient] roots`, each state's record joined, a field a
//! list over them, but [`ONCE`]'s. In a module of their own beside the
//! step, which would pass its length's cap with them.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::flow::Step;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::response::CasscfResponseStep;
use super::tenants::multipliers;
use crate::bus::{Config, Shared};
use crate::files::read_back;
use crate::steps::Entry;
use crate::steps::caspt2::Caspt2Step;
use crate::steps::caspt2::options::Multistate;
use crate::steps::caspt2::record::rows;
use crate::steps::caspt2::response::{Caspt2ResponseOutput, Caspt2ResponseStep};
use crate::steps::densities::Scf;
use crate::steps::gradient::sum::{Gradient, GradientOutput};
use crate::steps::gradient::{RECORD, record as summed, require_fields};
use crate::steps::nevpt2::response::Nevpt2ResponseStep;

/// The fields a record of several states holds once; each other holds a
/// list, a state each in `[gradient] roots`' order.
const ONCE: [&str; 11] = [
    "roots",
    "gradient_norm",
    "weights",
    "contraction",
    "eigenvalues",
    "multistate",
    "zeta",
    "omega",
    "frozen_core",
    "shift",
    "imaginary_shift",
];

/// The records `parts`, one a state, as one: each field a list over them
/// but `once`'s, the first's.
pub(in crate::steps) fn joined(parts: &[Value], once: &[&str]) -> Value {
    let keys = parts[0].as_object().into_iter().flat_map(|o| o.keys());
    let fields = keys.map(|key| match once.contains(&key.as_str()) {
        true => (key.clone(), parts[0][key].clone()),
        false => (key.clone(), parts.iter().map(|p| p[key].clone()).collect()),
    });
    Value::Object(fields.collect())
}

/// State `k`'s record out of the [`joined`] `record`.
pub(in crate::steps) fn state_of(record: &Value, k: usize, once: &[&str]) -> Value {
    (record.as_object().into_iter().flatten())
        .map(|(key, value)| match once.contains(&key.as_str()) {
            true => (key.clone(), value.clone()),
            false => (key.clone(), value[k].clone()),
        })
        .collect()
}

/// `gradient.json` of `out`: of several states each one's record, joined
/// beside `roots`.
pub(super) fn record(out: &GradientOutput) -> Value {
    let Some(c) = &out.casscf else {
        return summed(out.total(), &[], out.terms());
    };
    let len = out.total().len() / c.roots.len().max(1);
    let of = |k: usize| {
        let residuals = [
            ("energy", c.energies[k]),
            ("gradient_norm", c.gradient_norm),
        ];
        let g = &out.total()[k * len..(k + 1) * len];
        let mut record = summed(g, &residuals, out.terms());
        record["root"] = c.roots[k].into();
        record["weights"] = c.weights.to_vec().into();
        if let Some((residual, products)) = c.response {
            record["response_residual"] = residual.into();
            record["response_products"] = products.into();
        }
        let nevpt2 = (c.nevpt2.get(k)).map(serde_json::to_value);
        let caspt2 = (c.caspt2.get(k)).map(serde_json::to_value);
        for fields in nevpt2.into_iter().chain(caspt2) {
            let fields = fields.expect("plain numbers");
            for (key, value) in fields.as_object().into_iter().flatten() {
                record[key] = value.clone();
            }
        }
        if let Some(beta) = c.beta {
            record["dynamic_weights_beta"] = beta.into();
            record["mix"] = c.mix.to_vec().into();
            record["response_residuals"] = c.residuals.to_vec().into();
        }
        record
    };
    if c.roots.len() == 1 {
        return of(0);
    }
    let parts: Vec<Value> = (0..c.roots.len()).map(of).collect();
    let mut record = joined(&parts, &ONCE);
    record["roots"] = c.roots.clone().into();
    record
}

/// `gradient.json` read back into `out` as step `S` loads it ([`read`]):
/// refused, `InvalidConfig` naming the table and the file, where a state's
/// root, the count of weights or β is not the config's.
pub(super) fn set<S: Entry>(out: &mut GradientOutput, shared: &Shared, value: Value) -> Status {
    let records = read::<S>(shared, value)?;
    let Some(c) = out.casscf.as_mut() else {
        return Ok(());
    };
    c.nevpt2.clear();
    c.caspt2.clear();
    for (k, r) in records.into_iter().enumerate() {
        if r.root != c.roots[k] || r.weights.len() != c.weights.len() {
            return Err(Error::config(format!(
                "[{}] load = true: '{RECORD}' is root {} of {} roots, not [gradient] root = {} \
                 of [casscf]'s {}",
                S::TABLE,
                r.root,
                r.weights.len(),
                c.roots[k],
                c.weights.len()
            )));
        }
        let dynamic = (r.mix.len(), r.response_residuals.len());
        if r.dynamic_weights_beta != c.beta || dynamic != (c.mix.len(), c.residuals.len()) {
            return Err(Error::config(format!(
                "[{}] load = true: '{RECORD}' is at dynamic_weights_beta = {:?}, not \
                 [casscf]'s {:?}",
                S::TABLE,
                r.dynamic_weights_beta,
                c.beta
            )));
        }
        c.mix.copy_from_slice(&r.mix);
        c.residuals.copy_from_slice(&r.response_residuals);
        (c.energies[k], c.gradient_norm) = (r.energy, r.gradient_norm);
        c.weights.copy_from_slice(&r.weights);
        c.response = r.response_residual.zip(r.response_products);
        c.nevpt2.extend(r.nevpt2);
        c.caspt2.extend(r.caspt2);
    }
    Ok(())
}

/// What `gradient.json` holds of the NEVPT2 gradient beside `[nevpt2]`
/// (`docs/nevpt2_gradient.md`, "Config"): its `contraction`, the CASSCF's
/// root energy `e_casscf` and `e_corr` (their sum is the record's
/// `energy`), z^c's `max_zc` and `min_inactive_gap`, the gate's six
/// `asymmetry` blocks and PC's `dropped` counts; of a QD state its
/// `state`, H_eff's `eigenvalues`, `max_zeta`, `root_gap` and `heff_gap`,
/// `e_casscf` then Σ_M ρ_M E_M and `energy` the state's eigenvalue.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct Nevpt2Record {
    pub(super) contraction: String,
    pub(super) e_casscf: f64,
    pub(super) e_corr: f64,
    pub(super) max_zc: f64,
    pub(super) min_inactive_gap: f64,
    pub(super) asymmetry: [f64; 6],
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) dropped: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) state: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) eigenvalues: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) max_zeta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) root_gap: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) heff_gap: Option<f64>,
}

/// What `gradient.json` holds of the CASPT2 gradient beside `[caspt2]`
/// (`docs/caspt2_gradient.md`, "Config"): the CASSCF's root energy
/// `e_casscf` and `e2` (their sum is the record's `energy`), the frozen core
/// as a count and the two shifts, z^c's `max_zc` and `min_inactive_gap`, the
/// gate's six `asymmetry` blocks and what each class's cut `dropped`; over
/// an average `max_zeta` and `root_gap`; of a multistate state the form,
/// its `state`, H_eff's `eigenvalues`, `tau` and `heff_gap`, `e_casscf`
/// then the reference block's and `energy` the state's eigenvalue, and of
/// XDW and RMS `omega` by rows, state I's weights in row I, and XDW's `zeta`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Caspt2Record {
    pub(super) e_casscf: f64,
    pub(super) e2: f64,
    frozen_core: usize,
    shift: f64,
    imaginary_shift: f64,
    max_zc: f64,
    min_inactive_gap: f64,
    asymmetry: [f64; 6],
    dropped: [usize; 8],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_zeta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    root_gap: Option<f64>,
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
    tau: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    heff_gap: Option<f64>,
}

impl Caspt2Record {
    /// `response`'s `k`-th state's, `root` of `[gradient] root` or `roots`.
    pub(super) fn of(response: &Caspt2ResponseOutput, k: usize, root: usize) -> Self {
        let (frozen_core, shift, imaginary_shift) = response.settings();
        let r = response.report(k);
        let multistate = Some(response.form()).filter(|form| *form != Multistate::None);
        Self {
            e_casscf: r.e_casscf,
            e2: r.e2,
            frozen_core,
            shift,
            imaginary_shift,
            max_zc: r.max_zc,
            min_inactive_gap: r.min_inactive_gap,
            asymmetry: r.asymmetry,
            dropped: r.dropped,
            max_zeta: r.max_zeta,
            root_gap: r.root_gap,
            multistate,
            zeta: response.zeta(),
            omega: rows(response.omega()),
            state: multistate.map(|_| root),
            eigenvalues: response.eigenvalues().to_vec(),
            tau: r.tau,
            heff_gap: r.heff_gap,
        }
    }

    /// Refuses, in step `S`'s load, a record of another `[caspt2]
    /// multistate` or XDW's `zeta` than the config's: a state's gradient is
    /// no root's.
    fn check<S: Entry>(&self, config: &Config) -> Status {
        let caspt2 = config.options::<Caspt2Step>();
        let zeta = caspt2.zeta().filter(|zeta| zeta.is_finite());
        let got = (self.multistate.unwrap_or_default(), self.zeta);
        let want = (caspt2.multistate, zeta);
        let name = |(form, zeta): (Multistate, Option<f64>)| {
            let form = serde_json::to_value(form).unwrap_or_default();
            zeta.map_or(form.to_string(), |zeta| format!("{form} at zeta = {zeta}"))
        };
        match got == want {
            true => Ok(()),
            false => Err(Error::config(format!(
                "[{}] load = true: '{RECORD}' is at [caspt2] multistate = {}, not the config's {}",
                S::TABLE,
                name(got),
                name(want)
            ))),
        }
    }
}

/// The fields of `gradient.json` a load reads.
#[derive(Deserialize)]
pub(super) struct GradientRecord {
    pub(super) energy: f64,
    pub(super) gradient_norm: f64,
    pub(super) root: usize,
    pub(super) weights: Vec<f64>,
    pub(super) response_residual: Option<f64>,
    pub(super) response_products: Option<usize>,
    pub(super) dynamic_weights_beta: Option<f64>,
    #[serde(default)]
    pub(super) mix: Vec<f64>,
    #[serde(default)]
    pub(super) response_residuals: Vec<f64>,
    #[serde(default, flatten)]
    pub(super) nevpt2: Option<Nevpt2Record>,
    /// Set where the plan writes it alone ([`read`]).
    #[serde(skip)]
    pub(super) caspt2: Option<Caspt2Record>,
}

/// `record` as step `S`'s load reads it, a state each, requiring the
/// fields the run's plan writes: where the pass takes `casscf_response`'s
/// multipliers, a state average's, `response_residual` and
/// `response_products`; where it takes `nevpt2_response`'s, beside
/// `[nevpt2]`, the NEVPT2 record ([`Nevpt2Record`]), and where
/// `caspt2_response`'s the CASPT2 one ([`Caspt2Record`]), at the config's
/// `[caspt2] multistate` and ζ; at one root none.
///
/// # Errors
/// `InvalidConfig` naming `S`'s table and the file where its `roots` are
/// not the config's `[gradient] roots`, or naming the first required field
/// the record lacks, as [`require_fields`] and serde refuse; a record that
/// is not one ([`read_back`]).
pub(super) fn read<S: Entry>(shared: &Shared, record: Value) -> Result<Vec<GradientRecord>> {
    let roots = record.get("roots").cloned().unwrap_or_default();
    let got: Option<Vec<usize>> = read_back::<S, _>(RECORD, roots)?;
    let want = shared.config.options::<Gradient<Scf>>().roots.clone();
    if got != want {
        let of = |s: &Option<Vec<usize>>| {
            s.as_ref()
                .map_or("one state".to_owned(), |s| format!("roots {s:?}"))
        };
        return Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' is of {}, not the config's {} ([gradient] roots)",
            S::TABLE,
            of(&got),
            of(&want)
        )));
    }
    let n = want.map_or(1, |s| s.len());
    let part = |k: usize| match n {
        1 => record.clone(),
        _ => state_of(&record, k, &ONCE),
    };
    (0..n)
        .map(|k| {
            let record = part(k);
            let mut r: GradientRecord = read_back::<S, _>(RECORD, record.clone())?;
            match multipliers(shared) {
                Some(name) if name == Nevpt2ResponseStep::NAME => {
                    r.nevpt2 = Some(read_back::<S, Nevpt2Record>(RECORD, record)?);
                }
                Some(name) if name == Caspt2ResponseStep::NAME => {
                    let caspt2 = read_back::<S, Caspt2Record>(RECORD, record)?;
                    caspt2.check::<S>(&shared.config)?;
                    r.caspt2 = Some(caspt2);
                }
                Some(name) if name == CasscfResponseStep::NAME => require_fields::<S>([
                    ("response_residual", r.response_residual.is_none()),
                    ("response_products", r.response_products.is_none()),
                ])?,
                _ => {}
            }
            Ok(r)
        })
        .collect()
}
