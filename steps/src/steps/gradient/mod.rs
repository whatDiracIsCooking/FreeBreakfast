//! The closed-shell DF-RHF gradient after the SCF (`docs/gradient.md`,
//! "Steps"): `df_gradient` ([`df`]), the [`EriManager`]'s gradient pass,
//! and `gradient` ([`sum`]), the sum of every term and the products.
//! Every term and the sum are `n_atom × 3` at `3 A + k` in
//! hartree/bohr, in the atoms' order. What the two share is here: a
//! load's check of its record, and the record every gradient step writes,
//! the MP2 gradient's too ([`record`]).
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
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::bus::Shared;
use crate::registry::{Entry, Table};
use crate::steps::read_record;

/// Setup's checks of step `S`'s load beyond the files' sizes: none beside
/// `[gradient] terms`, whose exchange parts no file holds, and its record
/// `file` parsing.
///
/// # Errors
/// Each `InvalidConfig`, naming the step's table.
fn check_record<S: Entry, R: DeserializeOwned>(
    shared: &Shared,
    terms: bool,
    file: &str,
) -> Result<()> {
    if !shared.options::<S>().load() {
        return Ok(());
    }
    if terms {
        return Err(Error::config(format!(
            "[{}] load = true: [gradient] terms = true splits terms no file holds; \
             a load reads the fused gradient alone",
            S::TABLE
        )));
    }
    read_record::<S, R>(shared, file).map(drop)
}

/// What a sum step requests of the pass it reads, `df_gradient`'s and
/// `df_hessian`'s [`Step::Request`](fb_core_gpu::flow::Step::Request)
/// (`docs/step.tmp.md`, "Demands and requests"): the terms apart, the pass split into its Coulomb and
/// exchange parts, which `gradient` asks of `df_gradient` under
/// `[gradient] terms` and `hessian` of both under `[hessian] terms`.
/// Folded by union.
///
/// ```
/// use fb_core_gpu::flow::Request;
/// use fb_steps::Terms;
///
/// let mut folded = Terms::default();
/// folded.fold(Terms(true));
/// folded.fold(Terms(false));
/// assert_eq!(folded, Terms(true));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Terms(pub bool);

impl fb_core_gpu::flow::Request for Terms {
    fn fold(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

/// The six terms by name, in the order [`GradientOutput::terms`](sum::GradientOutput::terms) holds
/// them: `gradient.json`'s keys, and PySCF's `df.grad.rhf`'s split.
pub(crate) const TERMS: [&str; 6] = [
    "kinetic",
    "potential",
    "overlap",
    "coulomb",
    "exchange",
    "nuclear_repulsion",
];

/// `gradient.json`'s name.
pub(crate) const RECORD: &str = "gradient.json";
/// The gradient's file, `n_atom × 3`.
pub(crate) const FILE: &str = "gradient.npy";

/// Whether the plan splits the gradient's terms: `[gradient] terms`, false
/// with no `[gradient]` (a caller's own `Dag`). The one reading of the key
/// by the gradients whose sum step has a table of its own, MP2's and the
/// CASSCF's.
pub(crate) fn terms(config: &crate::bus::Config) -> bool {
    config.written::<sum::GradientStep>() && config.options::<sum::GradientStep>().terms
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
/// rows of three. The record of both gradient steps, `gradient`'s and
/// `mp2_gradient`'s, whose loads read their residuals back.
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
