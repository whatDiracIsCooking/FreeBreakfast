//! `nevpt2_eigenvector_response`'s `Output` and its files (the step's
//! "Its files"), in a module of their own beside the step.

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::HeapBuf;
use serde::{Deserialize, Serialize};

use super::Nevpt2EigenvectorResponseStep;
use crate::bus::{Config, Dims, Shared};
use crate::files::{File, HostArray, read_back};
use crate::steps::Entry;
use crate::steps::casscf::CasscfStep;
use crate::steps::nevpt2::options::{Contraction, Perturbers};
use crate::steps::nevpt2::tenants::reference;

/// `nevpt2_eigenvector_response.npy`, term (ii).
pub(super) const TERM: &str = "nevpt2_eigenvector_response.npy";
/// `nevpt2_couplings.npy`, every pair's h_PQ.
pub(super) const COUPLINGS: &str = "nevpt2_couplings.npy";
/// `nevpt2_eigenvector_response.json`, the record.
pub(super) const RECORD: &str = "nevpt2_eigenvector_response.json";
/// The files of each pair's kept quantities under
/// [`PairRequest::coupling_pairs`](super::PairRequest::coupling_pairs), in
/// [`CouplingPair`]'s order, each `pairs ×` a pair's length in C order.
pub(super) const KEPT: [&str; 11] = [
    "nevpt2_pair_z.npy",
    "nevpt2_pair_z_ci.npy",
    "nevpt2_pair_z_core.npy",
    "nevpt2_pair_zeta.npy",
    "nevpt2_pair_theta.npy",
    "nevpt2_pair_h_bar.npy",
    "nevpt2_pair_lambda.npy",
    "nevpt2_pair_x.npy",
    "nevpt2_pair_densities.npy",
    "nevpt2_pair_three_center.npy",
    "nevpt2_pair_w_pq.npy",
];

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
/// against those), by [`fb_mrpt::nevpt2::hessian::eigenvector_response`].
/// Under [`PairRequest::every_pair`](super::PairRequest::every_pair) it
/// holds the full h_A too: each state's gradient h_QQ = G(W^Q) beside the
/// pairs; under
/// [`PairRequest::coupling_pairs`](super::PairRequest::coupling_pairs)
/// each pair's multipliers, adjoint and densities
/// ([`Nevpt2EigenvectorResponseOutput::pair`]).
pub struct Nevpt2EigenvectorResponseOutput {
    /// Term (ii), `k × k` at `i + k j`, hartree/bohr², symmetric.
    pub(super) term: HeapBuf<f64>,
    /// h_PQ of every pair P < Q in row order, `k` a pair at `3 A + x`,
    /// hartree/bohr.
    pub(super) couplings: HeapBuf<f64>,
    /// dR_P, component r of coordinate i at `r + n i`, bohr⁻¹.
    pub(super) dr: HeapBuf<f64>,
    /// h_QQ of every state Q, `k` a state at `3 A + x`, hartree/bohr;
    /// empty without [`PairRequest::every_pair`](super::PairRequest::every_pair).
    pub(super) gradients: HeapBuf<f64>,
    /// H_eff's eigenvalues ascending and R, column Q at `Q n`.
    pub(super) eigenvalues: HeapBuf<f64>,
    pub(super) eigenvectors: HeapBuf<f64>,
    /// Each pair's Z-vector's unreduced residual, then under
    /// [`PairRequest::every_pair`](super::PairRequest::every_pair) each state's.
    pub(super) residuals: HeapBuf<f64>,
    /// Each pair's kept quantities, [`KEPT`]'s order, a pair after another
    /// in row order; empty without
    /// [`PairRequest::coupling_pairs`](super::PairRequest::coupling_pairs).
    pub(super) kept: [HeapBuf<f64>; KEPT.len()],
    /// [`Self::weights`]' entries, kept at dynamic weights alone.
    pub(super) weights: Option<super::weights::Kept>,
    pub(super) scalars: Scalars,
}

/// Holds the quantities of a pair P < Q that the pass of the coupling h_PQ
/// ran at, those of W^PQ (`docs/nevpt2_gradient.md`, "The coupling").
///
/// They are in the sign of [`Nevpt2EigenvectorResponseOutput::spectrum`]'s R:
/// what `fb_mcscf::nac::numerator` and the Hessian's term (i) at W^PQ read.
#[derive(Clone, Copy, Debug)]
pub struct CouplingPair<'a> {
    /// The orbital Z over the rotating pairs, `Pairs::count`.
    pub z: &'a [f64],
    /// The CI z, every root's in turn over the full determinant space.
    pub z_ci: &'a [f64],
    /// z^c, `n_mo × n_mo`.
    pub z_core: &'a [f64],
    /// ζ's pair matrix, `n_roots²`, ζ_sr at `r + n s` for r < s.
    pub zeta: &'a [f64],
    /// Θ every pair of roots r < s, 0 at a pair of equal weights.
    pub theta: &'a [f64],
    /// The MO adjoint's h̄, `n_mo²`.
    pub h_bar: &'a [f64],
    /// The MO adjoint's Λ, `n_aux n_mo²`.
    pub lambda: &'a [f64],
    /// The MO adjoint's X, `n_mo²`.
    pub x: &'a [f64],
    /// The pass's AO D then W, `n_ao²` each.
    pub densities: &'a [f64],
    /// The pass's three-center term, `n_atom × 3`.
    pub three_center: &'a [f64],
    /// The pass's W_PQ, `n_aux²`.
    pub w_pq: &'a [f64],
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
    /// Whether each pair's quantities are kept, left out where not.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) coupling_pairs: bool,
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
    /// h_A, symmetric. Empty without [`PairRequest::every_pair`](super::PairRequest::every_pair).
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
    /// [`PairRequest::every_pair`](super::PairRequest::every_pair) each state's in H_eff's order.
    #[must_use]
    pub fn residuals(&self) -> &[f64] {
        &self.residuals
    }

    /// Pair `at`'s kept quantities, pairs P < Q in row order; `None`
    /// past the pairs or without
    /// [`PairRequest::coupling_pairs`](super::PairRequest::coupling_pairs).
    #[must_use]
    pub fn pair(&self, at: usize) -> Option<CouplingPair<'_>> {
        let n = self.eigenvalues.len();
        let pairs = n * n.saturating_sub(1) / 2;
        if !self.scalars.coupling_pairs || at >= pairs {
            return None;
        }
        let [
            z,
            z_ci,
            z_core,
            zeta,
            theta,
            h_bar,
            lambda,
            x,
            densities,
            three_center,
            w_pq,
        ] = self.kept.each_ref().map(|kept| {
            let len = kept.len() / pairs;
            &kept[at * len..(at + 1) * len]
        });
        Some(CouplingPair {
            z,
            z_ci,
            z_core,
            zeta,
            theta,
            h_bar,
            lambda,
            x,
            densities,
            three_center,
            w_pq,
        })
    }

    /// Pair `at`'s quantities, [`KEPT`]'s order, each a host end at
    /// least its kept length, copied in where they are kept: past the
    /// pairs, a state's (Q, Q), nothing.
    pub(super) fn keep(
        &mut self,
        at: usize,
        multipliers: [&[f64]; 5],
        adjoint: [&[f64]; 4],
        pass: [&[f64]; 2],
    ) {
        let n = self.eigenvalues.len();
        let pairs = n * n.saturating_sub(1) / 2;
        if at >= pairs {
            return;
        }
        let quantities = multipliers.into_iter().chain(adjoint).chain(pass);
        for (kept, from) in self.kept.iter_mut().zip(quantities) {
            let len = kept.len() / pairs;
            kept[at * len..(at + 1) * len].copy_from_slice(&from[..len]);
        }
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
    /// Under
    /// [`PairRequest::every_pair`](super::PairRequest::every_pair)
    /// alone, and absent from a record without it.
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
/// table and the file, for another state, contraction, perturber space or
/// request of the pairs' quantities, or over another
/// count of states or coordinates, or with the states' gradients where
/// the run holds none or without them where it does.
fn set_record(
    out: &mut Nevpt2EigenvectorResponseOutput,
    _: &Shared,
    value: serde_json::Value,
) -> Status {
    let r: Record = read_back::<Nevpt2EigenvectorResponseStep, _>(RECORD, value)?;
    let of = |s: &Scalars| (s.state, s.contraction, s.perturbers, s.coupling_pairs);
    if of(&r.scalars) != of(&out.scalars)
        || r.eigenvalues.len() != out.eigenvalues.len()
        || r.eigenvectors.len() != out.eigenvectors.len()
        || r.dr.len() != out.dr.len()
        || r.gradients.len() != out.gradients.len()
        || r.residuals.len() != out.residuals.len()
    {
        return Err(Error::config(format!(
            "[{}] load = true: '{RECORD}' is {:?} (state, contraction, perturbers, coupling pairs) over {} states and {} \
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

/// A pair's length of each kept quantity, [`KEPT`]'s order:
/// [`CouplingPair`]'s fields' lengths at the run's space.
///
/// # Errors
/// [`reference`]'s, [`StringSet::new`]'s and
/// [`Pairs::new`](fb_mcscf::orbital_pairs::Pairs::new)'s, which setup
/// refuses first.
pub(super) fn kept_lens(config: &Config, dims: &Dims) -> Result<[usize; KEPT.len()]> {
    let (space, _) = reference(config, dims)?;
    let (na, nb) = space.electrons;
    let dim = StringSet::new(space.n_act, na)?.count() * StringSet::new(space.n_act, nb)?.count();
    let (m, q, r) = (
        dims.n_ao,
        dims.eri.n_aux,
        config.options::<CasscfStep>().nroots,
    );
    let count = fb_mcscf::orbital_pairs::Pairs::new(m, space.n_core, space.n_act)?.count();
    Ok([
        count,
        r * dim,
        m * m,
        r * r,
        r * r.saturating_sub(1) / 2,
        m * m,
        q * m * m,
        m * m,
        2 * m * m,
        3 * dims.n_atom,
        q * q,
    ])
}

/// The step's files at `pairs` pairs of QD states: term (ii), `k × k`, and
/// every pair's h_PQ, `pairs × n_atom × 3`, in C order, the record, and
/// kept at the request each pair's quantities, `pairs ×` a pair's length.
pub(super) fn files(
    config: &Config,
    dims: &Dims,
    pairs: usize,
) -> Vec<File<Nevpt2EigenvectorResponseOutput>> {
    let k = 3 * dims.n_atom;
    let term: HostArray<Nevpt2EigenvectorResponseOutput> = (|o| &o.term, |o| &mut o.term);
    let couplings: HostArray<Nevpt2EigenvectorResponseOutput> =
        (|o| &o.couplings, |o| &mut o.couplings);
    let lens = kept_lens(config, dims).unwrap_or_default();
    let kept: [HostArray<Nevpt2EigenvectorResponseOutput>; KEPT.len()] = [
        (|o| &o.kept[0], |o| &mut o.kept[0]),
        (|o| &o.kept[1], |o| &mut o.kept[1]),
        (|o| &o.kept[2], |o| &mut o.kept[2]),
        (|o| &o.kept[3], |o| &mut o.kept[3]),
        (|o| &o.kept[4], |o| &mut o.kept[4]),
        (|o| &o.kept[5], |o| &mut o.kept[5]),
        (|o| &o.kept[6], |o| &mut o.kept[6]),
        (|o| &o.kept[7], |o| &mut o.kept[7]),
        (|o| &o.kept[8], |o| &mut o.kept[8]),
        (|o| &o.kept[9], |o| &mut o.kept[9]),
        (|o| &o.kept[10], |o| &mut o.kept[10]),
    ];
    let kept = (KEPT.into_iter().zip(lens).zip(kept)).map(|((name, len), array)| {
        File::host(name, Vec::from([pairs, len]), true, array).kept(|o| o.scalars.coupling_pairs)
    });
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
    .into_iter()
    .chain(kept)
    .collect()
}
