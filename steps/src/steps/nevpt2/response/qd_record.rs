//! `nevpt2_response`'s QD state in `nevpt2_response.json`: its part of
//! the record ([`QdRecord`]), written from the `Output` ([`record`]) and
//! read back into it ([`read_back`]); in a module of its own beside
//! [`super::qd`].

use fb_core::error_handling::{Error, Result};
use serde::{Deserialize, Serialize};

use super::Nevpt2ResponseStep;
use super::files::RECORD;
use super::qd::{Qd, QdReport};
use crate::registry::Entry;

/// A QD state's part of the record.
#[derive(Serialize, Deserialize)]
pub(super) struct QdRecord {
    state: usize,
    eigenvalues: Vec<f64>,
    mix: Vec<f64>,
    pairs: Vec<f64>,
    theta: Vec<f64>,
    #[serde(flatten)]
    report: QdReport,
}

/// `q`'s part of `nevpt2_response.json`, of its first state (a run of
/// several writes no files).
pub(super) fn record(q: &Qd) -> QdRecord {
    QdRecord {
        state: q.states[0],
        eigenvalues: q.eigenvalues.to_vec(),
        mix: q.mix.to_vec(),
        pairs: q.pairs.to_vec(),
        theta: q.theta.to_vec(),
        report: q.report[0],
    }
}

/// The record's QD part `got` read back into `into`, the config's.
///
/// # Errors
/// `InvalidConfig` naming the step's table and the file where it is
/// another QD state, over another count of roots, or none where the config
/// has one, or the other way round.
pub(super) fn read_back(got: Option<QdRecord>, into: Option<&mut Qd>) -> Result<()> {
    let of = |state: Option<(usize, usize)>| {
        state.map_or("no QD state".to_owned(), |(k, n)| {
            format!("QD state {k} over {n} roots")
        })
    };
    let shape = |g: &QdRecord| (g.state, g.mix.len(), g.pairs.len(), g.theta.len());
    let want = into
        .as_ref()
        .map(|q| (q.states[0], q.mix.len(), q.pairs.len(), q.theta.len()));
    let eigenvalues = (got.as_ref()).map(|g| g.eigenvalues.len());
    if got.as_ref().map(shape) != want || eigenvalues != into.as_ref().map(|q| q.eigenvalues.len())
    {
        return Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' is {}, not the config's {}",
            Nevpt2ResponseStep::TABLE,
            of(got.as_ref().map(|g| (g.state, g.mix.len()))),
            of(want.map(|w| (w.0, w.1)))
        )));
    }
    if let (Some(g), Some(q)) = (got, into) {
        q.eigenvalues.copy_from_slice(&g.eigenvalues);
        q.mix.copy_from_slice(&g.mix);
        q.pairs.copy_from_slice(&g.pairs);
        q.theta.copy_from_slice(&g.theta);
        q.report[0] = g.report;
    }
    Ok(())
}
