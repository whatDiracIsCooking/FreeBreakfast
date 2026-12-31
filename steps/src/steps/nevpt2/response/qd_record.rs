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
    /// [`Qd::eigenvectors`], R_MI at `M + n I`.
    eigenvectors: Vec<f64>,
    mix: Vec<f64>,
    pairs: Vec<f64>,
    theta: Vec<f64>,
    #[serde(flatten)]
    report: QdReport,
}

/// State `k`'s slab of `buf`, one entry a state of `q`'s side by side.
fn slab(q: &Qd, len: usize, k: usize) -> std::ops::Range<usize> {
    let one = len / q.states.len();
    k * one..(k + 1) * one
}

/// `q`'s state `k`'s part of `nevpt2_response.json`.
pub(super) fn record(q: &Qd, k: usize) -> QdRecord {
    QdRecord {
        state: q.states[k],
        eigenvalues: q.eigenvalues.to_vec(),
        eigenvectors: q.eigenvectors.to_vec(),
        mix: q.mix[slab(q, q.mix.len(), k)].to_vec(),
        pairs: q.pairs[slab(q, q.pairs.len(), k)].to_vec(),
        theta: q.theta[slab(q, q.theta.len(), k)].to_vec(),
        report: q.report[k],
    }
}

/// The record's QD part `got` of state `k` read back into `into`, the
/// config's.
///
/// # Errors
/// `InvalidConfig` naming the step's table and the file where it is
/// another QD state, over another count of roots, or none where the config
/// has one, or the other way round.
pub(super) fn read_back(got: Option<QdRecord>, into: Option<&mut Qd>, k: usize) -> Result<()> {
    let of = |state: Option<(usize, usize)>| {
        state.map_or("no QD state".to_owned(), |(k, n)| {
            format!("QD state {k} over {n} roots")
        })
    };
    let shape = |g: &QdRecord| (g.state, g.mix.len(), g.pairs.len(), g.theta.len());
    let want = into.as_ref().map(|q| {
        let one = |len: usize| slab(q, len, k).len();
        (
            q.states[k],
            one(q.mix.len()),
            one(q.pairs.len()),
            one(q.theta.len()),
        )
    });
    let spectrum = (got.as_ref()).map(|g| (g.eigenvalues.len(), g.eigenvectors.len()));
    let run = (into.as_ref()).map(|q| (q.eigenvalues.len(), q.eigenvectors.len()));
    if got.as_ref().map(shape) != want || spectrum != run {
        return Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' is {}, not the config's {}",
            Nevpt2ResponseStep::TABLE,
            of(got.as_ref().map(|g| (g.state, g.mix.len()))),
            of(want.map(|w| (w.0, w.1)))
        )));
    }
    if let (Some(g), Some(q)) = (got, into) {
        q.eigenvalues.copy_from_slice(&g.eigenvalues);
        q.eigenvectors.copy_from_slice(&g.eigenvectors);
        let (mix, pairs, theta) = (
            slab(q, q.mix.len(), k),
            slab(q, q.pairs.len(), k),
            slab(q, q.theta.len(), k),
        );
        q.mix[mix].copy_from_slice(&g.mix);
        q.pairs[pairs].copy_from_slice(&g.pairs);
        q.theta[theta].copy_from_slice(&g.theta);
        q.report[k] = g.report;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! The record's fields a load needs (tier 3).

    use fb_core::error_handling::ErrorKind;

    use super::{Nevpt2ResponseStep, QdRecord, QdReport, RECORD};

    /// A record without `eigenvectors` is refused by the field's name, and
    /// with it is read.
    #[test]
    fn a_record_without_the_eigenvectors_is_refused_by_key() {
        let record = QdRecord {
            state: 1,
            eigenvalues: Vec::from([-1.1, -0.9]),
            eigenvectors: Vec::from([0.6, -0.8, 0.8, 0.6]),
            mix: Vec::from([0.64, 0.36]),
            pairs: Vec::from([0.0; 4]),
            theta: Vec::from([0.0]),
            report: QdReport::default(),
        };
        let mut value = serde_json::to_value(&record).unwrap();
        let read = |v| crate::files::read_back::<Nevpt2ResponseStep, QdRecord>(RECORD, v);
        let whole = read(value.clone()).expect("the whole record");
        assert_eq!(whole.eigenvectors, record.eigenvectors);
        value.as_object_mut().unwrap().remove("eigenvectors");
        let error = read(value).err().expect("a record without R");
        assert_eq!(error.kind, ErrorKind::InvalidConfig);
        for name in ["[nevpt2_response]", RECORD, "`eigenvectors`"] {
            assert!(error.message.contains(name), "{error}");
        }
    }
}
