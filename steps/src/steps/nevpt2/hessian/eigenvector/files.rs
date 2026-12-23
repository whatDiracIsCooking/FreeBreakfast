//! `nevpt2_eigenvector_response`'s `Output` and its files (the step's
//! "Its files"), in a module of their own beside the step.

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::HeapBuf;
use serde::{Deserialize, Serialize};

use super::Nevpt2EigenvectorResponseStep;
use crate::bus::{Dims, Shared};
use crate::files::{File, HostArray, read_back};
use crate::steps::Entry;
use crate::steps::nevpt2::options::{Contraction, Perturbers};

/// `nevpt2_eigenvector_response.npy`, term (ii).
pub(super) const TERM: &str = "nevpt2_eigenvector_response.npy";
/// `nevpt2_couplings.npy`, every pair's h_PQ.
pub(super) const COUPLINGS: &str = "nevpt2_couplings.npy";
/// `nevpt2_eigenvector_response.json`, the record.
pub(super) const RECORD: &str = "nevpt2_eigenvector_response.json";

/// A QD state's eigenvector response (`docs/nevpt2_hessian.md`, "The QD
/// Hessian", term (ii)), in Cartesians, k = 3 n_atom:
///
/// ```text
/// term (ii)_AB = 2 Σ_{Q≠P} h_PQ,A h_PQ,B / (E_P − E_Q)
/// dR_P/dR_A    = Σ_{Q≠P} R_Q h_QP,A / (E_P − E_Q)
/// ```
///
/// every pair's coupling h_PQ = G(W^PQ) through the gradient's coupling
/// path, R signed as the first pair's numerator signs it (each later
/// pair's h_PQ multiplied by s_P s_Q, the signs of its R_P and R_Q
/// against those), by [`fb_mcscf::nevpt2::hessian::eigenvector_response`].
/// Under [`EveryPair`](super::EveryPair) it holds the full h_A too: each
/// state's gradient h_QQ = G(W^Q) beside the pairs.
pub struct Nevpt2EigenvectorResponseOutput {
    /// Term (ii), `k × k` at `i + k j`, hartree/bohr², symmetric.
    pub(super) term: HeapBuf<f64>,
    /// h_PQ of every pair P < Q in row order, `k` a pair at `3 A + x`,
    /// hartree/bohr.
    pub(super) couplings: HeapBuf<f64>,
    /// dR_P, component r of coordinate i at `r + n i`, bohr⁻¹.
    pub(super) dr: HeapBuf<f64>,
    /// h_QQ of every state Q, `k` a state at `3 A + x`, hartree/bohr;
    /// empty without [`EveryPair`](super::EveryPair).
    pub(super) gradients: HeapBuf<f64>,
    /// H_eff's eigenvalues ascending and R, column Q at `Q n`.
    pub(super) eigenvalues: HeapBuf<f64>,
    pub(super) eigenvectors: HeapBuf<f64>,
    /// Each pair's Z-vector's unreduced residual, then under
    /// [`EveryPair`](super::EveryPair) each state's.
    pub(super) residuals: HeapBuf<f64>,
    pub(super) scalars: Scalars,
}

/// What the record holds beside the arrays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Scalars {
    /// The QD state P, `[hessian] root`.
    pub(super) state: usize,
    pub(super) contraction: Contraction,
    /// `[nevpt2] perturbers`, left out where it is `"state_specific"`.
    #[serde(default, skip_serializing_if = "Perturbers::is_state_specific")]
    pub(super) perturbers: Perturbers,
    /// The largest element of Σ_Q term_Q, a diagnostic.
    pub(super) sum_rule: f64,
    /// The smallest |E_Q − E_R| over every pair of QD states.
    pub(super) qd_gap: f64,
    /// max |term (ii)|.
    pub(super) largest: f64,
}

impl Nevpt2EigenvectorResponseOutput {
    /// Term (ii) of the QD state, `3 n_atom × 3 n_atom`, element (i, j) at
    /// `i + 3 n_atom j`, hartree/bohr², symmetric.
    #[must_use]
    pub fn term(&self) -> &[f64] {
        &self.term
    }

    /// h_PQ of every pair P < Q in row order ((0, 1), (0, 2), …, (1, 2),
    /// …), `3 n_atom` a pair at `3 A + x`, hartree/bohr, in the sign of
    /// [`Nevpt2EigenvectorResponseOutput::spectrum`]'s R.
    #[must_use]
    pub fn couplings(&self) -> &[f64] {
        &self.couplings
    }

    /// h_QQ of every state Q in H_eff's order, `3 n_atom` a state at
    /// `3 A + x`, hartree/bohr, the QD gradient of each: with
    /// [`Nevpt2EigenvectorResponseOutput::couplings`], every element of
    /// h_A, symmetric. Empty without [`EveryPair`](super::EveryPair).
    #[must_use]
    pub fn gradients(&self) -> &[f64] {
        &self.gradients
    }

    /// dR_P/dR_A in the gauge R_Pᵀ dR_P = 0, component r of coordinate A
    /// at `r + n A`, bohr⁻¹.
    #[must_use]
    pub fn dr(&self) -> &[f64] {
        &self.dr
    }

    /// H_eff's eigenvalues ascending, hartree, and R, column Q at `Q n`.
    #[must_use]
    pub fn spectrum(&self) -> (&[f64], &[f64]) {
        (&self.eigenvalues, &self.eigenvectors)
    }

    /// Each pair's Z-vector's unreduced residual, row order, then under
    /// [`EveryPair`](super::EveryPair) each state's in H_eff's order.
    #[must_use]
    pub fn residuals(&self) -> &[f64] {
        &self.residuals
    }

    /// The QD state, the sum rule's largest element, the smallest QD gap
    /// and max |term (ii)|.
    #[must_use]
    pub fn report(&self) -> (usize, f64, f64, f64) {
        let s = &self.scalars;
        (s.state, s.sum_rule, s.qd_gap, s.largest)
    }
}

/// `nevpt2_eigenvector_response.json`.
#[derive(Serialize, Deserialize)]
struct Record {
    #[serde(flatten)]
    scalars: Scalars,
    eigenvalues: Vec<f64>,
    eigenvectors: Vec<f64>,
    dr: Vec<f64>,
    /// Under [`EveryPair`](super::EveryPair) alone, so a record without it
    /// is as before.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    gradients: Vec<f64>,
    residuals: Vec<f64>,
}

/// The record from `out`.
fn record(out: &Nevpt2EigenvectorResponseOutput, _: &Shared) -> serde_json::Value {
    let r = Record {
        scalars: out.scalars,
        eigenvalues: out.eigenvalues.to_vec(),
        eigenvectors: out.eigenvectors.to_vec(),
        dr: out.dr.to_vec(),
        gradients: out.gradients.to_vec(),
        residuals: out.residuals.to_vec(),
    };
    serde_json::to_value(r).expect("the record is plain numbers")
}

/// The record read back into `out`: refused, `InvalidConfig` naming the
/// table and the file, for another state, contraction or perturber space,
/// or over another
/// count of states or coordinates, or with the states' gradients where
/// the run holds none or without them where it does.
fn set_record(
    out: &mut Nevpt2EigenvectorResponseOutput,
    _: &Shared,
    value: serde_json::Value,
) -> Status {
    let r: Record = read_back::<Nevpt2EigenvectorResponseStep, _>(RECORD, value)?;
    let of = |s: &Scalars| (s.state, s.contraction, s.perturbers);
    if of(&r.scalars) != of(&out.scalars)
        || r.eigenvalues.len() != out.eigenvalues.len()
        || r.eigenvectors.len() != out.eigenvectors.len()
        || r.dr.len() != out.dr.len()
        || r.gradients.len() != out.gradients.len()
        || r.residuals.len() != out.residuals.len()
    {
        return Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' is {:?} (state, contraction, perturbers) over {} states and {} \
             components of dR and {} of the states' gradients, not the run's {:?} over {}, {} \
             and {}",
            Nevpt2EigenvectorResponseStep::TABLE,
            of(&r.scalars),
            r.eigenvalues.len(),
            r.dr.len(),
            r.gradients.len(),
            of(&out.scalars),
            out.eigenvalues.len(),
            out.dr.len(),
            out.gradients.len()
        )));
    }
    out.scalars = r.scalars;
    out.eigenvalues.copy_from_slice(&r.eigenvalues);
    out.eigenvectors.copy_from_slice(&r.eigenvectors);
    out.dr.copy_from_slice(&r.dr);
    out.gradients.copy_from_slice(&r.gradients);
    out.residuals.copy_from_slice(&r.residuals);
    Ok(())
}

/// The step's files at `pairs` pairs of QD states: term (ii), `k × k`, and
/// every pair's h_PQ, `pairs × n_atom × 3`, in C order, and the record.
pub(super) fn files(dims: &Dims, pairs: usize) -> Vec<File<Nevpt2EigenvectorResponseOutput>> {
    let k = 3 * dims.n_atom;
    let term: HostArray<Nevpt2EigenvectorResponseOutput> = (|o| &o.term, |o| &mut o.term);
    let couplings: HostArray<Nevpt2EigenvectorResponseOutput> =
        (|o| &o.couplings, |o| &mut o.couplings);
    Vec::from([
        File::record(RECORD, record, set_record),
        File::host(TERM, Vec::from([k, k]), true, term),
        File::host(
            COUPLINGS,
            Vec::from([pairs, dims.n_atom, 3]),
            true,
            couplings,
        ),
    ])
}
