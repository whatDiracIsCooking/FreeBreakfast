//! The gradient's property steps after the method (`docs/gradient.md`,
//! "Steps"; `docs/derivatives.md`, "The property steps"): `df_gradient`
//! ([`df`]), the [`EriManager`]'s gradient pass, and `gradient` ([`sum`]),
//! the sum of every term and the products, each generic over the method.
//! Every term and the sum are `n_atom × 3` at `3 A + k` in
//! hartree/bohr, in the atoms' order. What the two share is here: the
//! `[gradient]` table, [`GradientTable`], which every method's sum shares
//! (`docs/step.md`, "Options"), a load's check of its record, and the
//! record every gradient sum writes, the CASSCF's too ([`record`]).
//!
//! **Their files** (`docs/step_files.md`, "Files"), listed in each step's
//! module, are each step's one declared list (`Entry::files`), written
//! from its `Output` by the generic write at the step's end when it
//! writes, under a temporary name then renamed, and read into the same
//! `Output` by the generic load in place of the work. Each `n_atom × 3` is
//! written in C order, `3 A + k` as it is held, so NumPy reads it as
//! atoms by axes. A load beside `[gradient] terms` is refused at setup:
//! exchange's terms are in no file.
//!
//! [`EriManager`]: crate::EriManager

pub mod df;
pub mod sum;

use fb_core::error_handling::{Error, Result};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::bus::{Config, Dims, Shared};
use crate::registry::{Entry, STEPS, Table};
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::Scf;
use crate::steps::read_record;

use sum::{Gradient, GradientHook};

/// `[gradient]`: the analytic nuclear gradient of the run's method, every
/// key at its default when absent (`docs/gradient.md`, "Config"). Setup
/// refuses an open shell under a method of [`Gradient<M>`], `Unsupported`
/// at the line of `[molecule]`'s spin, in the one shape of
/// `docs/derivatives.md`, "The refusal": those gradients are the closed
/// shell's. An unknown key is refused as parsing refuses one, naming it and
/// its line.
///
/// ```
/// use std::path::Path;
/// use fb_steps::{Config, Gradient, Scf};
///
/// let base = "[molecule]\nxyz = \"h2o.xyz\"\n\
///             [basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n";
/// let config = Config::parse(base, Path::new(".")).unwrap();
/// assert!(!config.options::<Gradient<Scf>>().terms);
/// let text = format!("{base}[gradient]\nterms = true\n");
/// let config = Config::parse(&text, Path::new(".")).unwrap();
/// assert!(config.options::<Gradient<Scf>>().terms);
/// let error = Config::parse(&format!("{base}[gradient]\nfused = true\n"), Path::new("."))
///     .unwrap_err();
/// assert!(error.message.starts_with("config:8: unknown field `fused`"), "{}", error.message);
/// ```
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct GradientTable {
    /// The terms apart: the gradient pass split into its Coulomb and
    /// exchange parts, and `gradient.json` holding each of the six terms
    /// beside their sum. Default false: one fused pass, the sum alone.
    pub terms: bool,
    /// The CASSCF's root whose gradient `[gradient]` asks for under
    /// `[casscf]`, 0-based, below `[casscf] nroots`; of a state average, the
    /// root's at the averaged orbitals (`docs/casscf_gradient.md`,
    /// "Config"). Absent, root 0; refused, `InvalidConfig` at the table's
    /// line, under any other method.
    pub root: Option<usize>,
    /// Whether the `gradient` step reads its files from the run's input
    /// instead of doing its work. Default false.
    pub load: bool,
    /// Whether the `gradient` step writes its files at its end, `gradient.json` and `gradient.npy`;
    /// absent, the step's default, true ([`Config::writes`]).
    pub write: Option<bool>,
}

impl Table for GradientTable {
    fn load(&self) -> bool {
        self.load
    }

    fn write(&self) -> Option<bool> {
        self.write
    }

    /// Where the config asks for the gradient: under `[casscf]` a `root`
    /// past the last root refused, `InvalidConfig` naming the key. Otherwise a `root`
    /// refused, `InvalidConfig` naming the key, and under a method of
    /// [`Gradient<M>`] an open shell, `Unsupported` at `[molecule]`'s spin
    /// line; the CASSCF's RDMs are spin-summed, so its ROHF start is taken.
    fn check(&self, config: &Config, dims: &Dims) -> Result<()> {
        if !config.written::<Gradient<Scf>>() {
            return Ok(());
        }
        let at = config.tables.at(Gradient::<Scf>::TABLE).unwrap_or_default();
        if config.written::<CasscfStep>() {
            let casscf = config.options::<CasscfStep>();
            let root = self.root.unwrap_or(0);
            if root >= casscf.nroots {
                return Err(Error::config(format!(
                    "{at}: [gradient] root = {root}: past the last of [casscf]'s {} roots, \
                     0-based",
                    casscf.nroots
                )));
            }
            return Ok(());
        }
        if let Some(root) = self.root {
            return Err(Error::config(format!(
                "{at}: [gradient] root = {root}: a root is the CASSCF's, and the run's method \
                 is not [casscf]; remove the key"
            )));
        }
        // The method's own refusal of the reference first: a reference the
        // method refuses is no property's.
        if let Some(row) = config.method() {
            (row.check)(config, dims)?;
        }
        let method = config.method().map(|row| row.name);
        let summed = STEPS
            .iter()
            .any(|r| r.table == Gradient::<Scf>::TABLE && r.method.is_some() && r.method == method);
        if summed && dims.n_alpha != dims.n_beta {
            let method = method.unwrap_or_default();
            return Err(Error::unsupported(format!(
                "{}: [gradient]: {method} at multiplicity = {} has no gradient (implemented by: \
                 {method} at multiplicity = 1)",
                config.molecule.at, config.molecule.multiplicity
            )));
        }
        Ok(())
    }
}

/// Setup's checks of step `S`'s load beyond the files' sizes: none beside
/// `[gradient] terms`, whose exchange parts no file holds, and its record
/// `file` parsing; the record parsed, for the step's own checks, where the
/// step loads.
///
/// # Errors
/// Each `InvalidConfig`, naming the step's table.
pub(in crate::steps) fn check_record<S: Entry, R: DeserializeOwned>(
    shared: &Shared,
    terms: bool,
    file: &str,
) -> Result<Option<R>> {
    if !shared.options::<S>().load() {
        return Ok(None);
    }
    if terms {
        return Err(Error::config(format!(
            "[{}] load = true: [gradient] terms = true splits terms no file holds; \
             a load reads the fused gradient alone",
            S::TABLE
        )));
    }
    read_record::<S, R>(shared, file).map(Some)
}

/// The fields of `gradient.json` a load reads: the SCF's residual, and the
/// hook's, of which the run's method's are required ([`hook_fields`]).
/// Its `sum_over_atoms`, `max_abs`, `rms` and `terms` are a report's,
/// never read back.
#[derive(Deserialize)]
struct Record {
    residual: f64,
    lambda_update: Option<f64>,
    response_residual: Option<f64>,
}

/// `record`'s `lambda_update` and `response_residual` as step `S` of
/// method `M` reads them: each of [`GradientHook::FIELDS`] required, the
/// others none, so a record of another method carries none of its fields
/// into the run's `Output`.
///
/// # Errors
/// `InvalidConfig` naming `S`'s table, the file and the first of
/// `M::FIELDS` the record lacks, as serde refuses a record without
/// `residual` ([`read_back`](crate::files::read_back)).
fn hook_fields<S: Entry, M: GradientHook>(record: &Record) -> Result<(Option<f64>, Option<f64>)> {
    let read = [
        ("lambda_update", record.lambda_update),
        ("response_residual", record.response_residual),
    ];
    require_fields::<S>(
        (read.iter()).map(|(name, value)| (*name, value.is_none() && M::FIELDS.contains(name))),
    )?;
    let [lambda_update, response_residual] =
        read.map(|(name, value)| value.filter(|_| M::FIELDS.contains(&name)));
    Ok((lambda_update, response_residual))
}

/// Step `S`'s load of `gradient.json` refused at the first of `fields`,
/// each a field's name and whether the run requires it and the record
/// lacks it: the run's method's hook fields ([`hook_fields`]), and the
/// CASSCF's that its plan writes.
///
/// # Errors
/// `InvalidConfig` naming `S`'s table, the file and the field, as serde
/// refuses a record without `residual` ([`read_back`](crate::files::read_back)).
pub(in crate::steps) fn require_fields<S: Entry>(
    fields: impl IntoIterator<Item = (&'static str, bool)>,
) -> Result<()> {
    match fields.into_iter().find(|(_, missing)| *missing) {
        Some((name, _)) => Err(Error::config(format!(
            "[{}] load = true: '{RECORD}': missing field `{name}`",
            S::TABLE
        ))),
        None => Ok(()),
    }
}

/// What a sum step requests of the pass it reads, `df_gradient`'s and
/// `df_hessian`'s [`Step::Request`](fb_core_gpu::flow::Step::Request)
/// (`docs/step.md`, "Demands and requests"): its kept parts by name,
/// folded by union, each false where no reader asks.
///
/// ```
/// use fb_core_gpu::flow::Request;
/// use fb_steps::Terms;
///
/// let mut folded = Terms::default();
/// folded.fold(Terms { terms: true, ..Terms::default() });
/// folded.fold(Terms { cross_sides: true, ..Terms::default() });
/// assert_eq!(folded, Terms::hessian(true));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Terms {
    /// The terms apart, the pass split into its Coulomb and exchange
    /// parts, which `gradient` asks of `df_gradient` under `[gradient]
    /// terms` and `hessian` of both passes under `[hessian] terms`.
    pub terms: bool,
    /// `df_gradient`'s cross sides kept for the Hessian's explicit pass
    /// (`docs/derivatives.md`, "Two slots"), which the Hessian's sums ask
    /// of it: the SCF's fitted occupied pairs and MP2's two sides,
    /// [`DfGradientOutput::cross_sides`](df::DfGradientOutput::cross_sides).
    /// `df_hessian` keeps none.
    pub cross_sides: bool,
}

impl Terms {
    /// What a Hessian's sum asks of each pass it reads: the terms apart
    /// where `terms`, and the cross sides, which `df_gradient` alone has.
    #[must_use]
    pub const fn hessian(terms: bool) -> Terms {
        Terms {
            terms,
            cross_sides: true,
        }
    }
}

impl fb_core_gpu::flow::Request for Terms {
    fn fold(&mut self, other: Self) {
        self.terms |= other.terms;
        self.cross_sides |= other.cross_sides;
    }
}

/// The six terms by name, in the order [`GradientOutput::terms`](sum::GradientOutput::terms) holds
/// them: `fb_integrals_host::df_gradient`'s, whose sum fills them.
pub(crate) use fb_integrals_host::df_gradient::TERMS;

/// `gradient.json`'s name.
pub(crate) const RECORD: &str = "gradient.json";
/// The gradient's file, `n_atom × 3`.
pub(crate) const FILE: &str = "gradient.npy";

/// Whether the plan splits the gradient's terms: `[gradient] terms`, false
/// with no `[gradient]` (a caller's own `Dag`). The one reading of the key
/// by the steps that do not read it as a request, MP2's and CCSD's
/// gradient steps' refusals.
pub(crate) fn terms(config: &crate::bus::Config) -> bool {
    use crate::steps::densities::Scf;
    config.written::<sum::Gradient<Scf>>() && config.options::<sum::Gradient<Scf>>().terms
}

/// The largest `|g_i|` and the root mean square of `g`.
fn largest_and_rms(g: &[f64]) -> (f64, f64) {
    let largest = g.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let rms = (g.iter().map(|v| v * v).sum::<f64>() / g.len().max(1) as f64).sqrt();
    (largest, rms)
}

/// `g`, `n_atom × 3` at `3 A + k`, as rows of three.
fn rows(g: &[f64]) -> Value {
    Value::from(
        g.as_chunks::<3>()
            .0
            .iter()
            .map(|r| r.to_vec())
            .collect::<Vec<_>>(),
    )
}

/// [`RECORD`] of a gradient step, built from its `Output` for the generic
/// write (`docs/step_files.md`, "Writing"): of `total`, `n_atom × 3` at
/// `3 A + k`, the per-axis sum over the atoms (`sum_over_atoms`), the
/// largest and RMS components (`max_abs`, `rms`); each of `residuals`
/// under its name; and with `terms`, each term by its name as `n_atom`
/// rows of three. The record of the gradient sums, the blanket `Gradient<M>`'s and
/// `Gradient<Casscf>`'s, whose loads read their residuals back.
pub(crate) fn record<'a>(
    total: &[f64],
    residuals: &[(&str, f64)],
    terms: impl Iterator<Item = (&'static str, &'a [f64])>,
) -> Value {
    let n_atom = total.len() / 3;
    let (largest, rms) = largest_and_rms(total);
    let sum: Vec<f64> = (0..3)
        .map(|k| (0..n_atom).map(|a| total[3 * a + k]).sum())
        .collect();
    let mut record = json!({
        "sum_over_atoms": sum,
        "max_abs": largest,
        "rms": rms,
    });
    for (name, value) in residuals {
        record[*name] = Value::from(*value);
    }
    let terms: serde_json::Map<_, _> = terms.map(|(name, t)| (name.to_owned(), rows(t))).collect();
    if !terms.is_empty() {
        record["terms"] = terms.into();
    }
    record
}
