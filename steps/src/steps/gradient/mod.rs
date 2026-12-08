//! The closed-shell DF-RHF gradient after the SCF (`docs/gradient.md`,
//! "Steps"): `df_gradient` ([`df`]), the [`EriManager`]'s gradient pass,
//! and `gradient` ([`sum`]), the sum of every term and the products.
//! Every term and the sum are `n_atom × 3` at `3 A + k` in
//! hartree/bohr, in the atoms' order. What the two share is here: the
//! rows' write and read, a load's check of its record, and the record
//! every gradient step writes, the MP2 gradient's too.
//!
//! **Their files** (`docs/step_files.md`, "Files"), listed in each step's
//! module, are each written at the step's end when it writes, under a
//! temporary name then renamed, and read in place of the work by its
//! load, which writes the bytes it read. Each `n_atom × 3` is
//! written in C order, `3 A + k` as it is held, so NumPy reads it as
//! atoms by axes. A load beside `[gradient] terms` is refused at setup:
//! exchange's terms are in no file.
//!
//! [`EriManager`]: crate::EriManager

pub mod df;
pub mod sum;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::flow::Step;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::bus::{MainBus, Shared};
use crate::steps::read_record;
use crate::write::write_json;

/// Step `S`'s file `file`, an `n_atom × 3` at `3 A + k`, written in C
/// order as it is held when the step writes, at its end, under a temporary
/// name then renamed ([`fb_io::npy::write_npy_c`]). Nothing with `output`
/// unset (a test's).
///
/// # Errors
/// `Io`, naming the file that cannot be written.
pub(crate) fn write_rows<S: Step<MainBus>>(shared: &Shared, file: &str, g: &[f64]) -> Status {
    let config = &shared.config;
    match &config.output {
        Some(dir) if config.writes(S::NAME) => {
            fb_io::npy::write_npy_c(&dir.join(file), &[shared.dims.n_atom, 3], g)
        }
        _ => Ok(()),
    }
}

/// Step `S`'s file `file` from `input`, an `n_atom × 3`, into `g` at
/// `3 A + k`, for its load; setup checked its shape.
///
/// # Errors
/// [`fb_io::npy::read_npy_c_into`]'s: `Io` for a file gone or cut short
/// since setup.
pub(crate) fn read_rows<S: Step<MainBus>>(shared: &Shared, file: &str, g: &mut [f64]) -> Status {
    let input = shared
        .config
        .input
        .as_ref()
        .ok_or_else(|| Error::config(format!("[{}] load = true with no input", S::NAME)))?;
    fb_io::npy::read_npy_c_into(&input.join(file), &[shared.dims.n_atom, 3], g)
}

/// Setup's checks of step `S`'s load beyond the files' sizes: none beside
/// `[gradient] terms`, whose exchange parts no file holds, and its record
/// `file` parsing.
///
/// # Errors
/// Each `InvalidConfig`, naming the step's table.
fn check_record<S: Step<MainBus>, R: DeserializeOwned>(
    shared: &Shared,
    terms: bool,
    file: &str,
) -> Result<()> {
    if !shared.config.loads(S::NAME) {
        return Ok(());
    }
    if terms {
        return Err(Error::config(format!(
            "[{}] load = true: [gradient] terms = true splits terms no file holds; \
             a load reads the fused gradient alone",
            S::NAME
        )));
    }
    read_record::<S, R>(shared, file).map(drop)
}

/// What a sum step requests of the pass it reads, `df_gradient`'s and
/// `df_hessian`'s [`Step::Request`] (`docs/step.tmp.md`, "Demands and
/// requests"): the terms apart, the pass split into its Coulomb and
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

/// A gradient step `S`'s files into `output` when it writes, at its end
/// (`docs/step_files.md`, "Writing"): [`FILE`], `total`, `n_atom × 3`
/// float64, and [`RECORD`], the per-axis sum over the atoms
/// (`sum_over_atoms`), the largest and RMS components (`max_abs`, `rms`),
/// each of `residuals` under its name, and with `terms`, the six terms
/// stacked in [`TERMS`]' order, each as `n_atom` rows of three under its
/// name. Nothing with `output` unset. The writer of both gradient steps,
/// whose load reads the record back through [`read_record`].
///
/// # Errors
/// `Io`, naming the file that cannot be written.
pub(crate) fn write_record<S: Step<MainBus>>(
    shared: &Shared,
    total: &[f64],
    terms: Option<&[f64]>,
    residuals: &[(&str, f64)],
) -> Status {
    let config = &shared.config;
    let Some(dir) = config.output.as_ref().filter(|_| config.writes(S::NAME)) else {
        return Ok(());
    };
    let n_atom = shared.dims.n_atom;
    write_rows::<S>(shared, FILE, total)?;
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
    if let Some(terms) = terms {
        record["terms"] = TERMS
            .iter()
            .zip(terms.chunks_exact(total.len().max(1)))
            .map(|(name, t)| ((*name).to_owned(), rows(t)))
            .collect::<serde_json::Map<_, _>>()
            .into();
    }
    write_json(&dir.join(RECORD), &record)
}
