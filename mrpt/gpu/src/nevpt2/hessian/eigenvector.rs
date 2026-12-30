//! Forms a QD state's term (ii) from the couplings h_PQ and the states' gaps.
//!
//! # Term (ii)
//!
//! A QD state P's Hessian is term (i), eq. `hess` at W^P, plus term (ii)
//! from the couplings h_PQ = R_Pᵀ (dH_eff/dq) R_Q (`docs/nevpt2_hessian.md`,
//! "The QD Hessian"; `nevpt2.tex` Eqs. `qd-hess`, `qd-dR`, `qd-sum`):
//!
//! ```text
//! term_P,ij = 2 Σ_{Q≠P} h_PQ,i h_PQ,j / (E_P − E_Q)
//! dR_P/dq_i = Σ_{Q≠P} R_Q h_PQ,i / (E_P − E_Q)        R_Pᵀ dR_P = 0
//! ```
//!
//! h_QP = h_PQ, since W^PQ is symmetric, so each pair's term enters
//! term_P and term_Q with opposite signs and Σ_P term_P = 0 term by term:
//! [`eigenvector_response`] reports that sum's largest element, a check
//! of the construction and never gated. It takes the couplings in
//! whatever coordinates the caller's are; their passes are the step's.
//! Two QD states under the root-gap floor, 1e-8 Eh, apart are refused,
//! `Numerical` naming both: term (ii) divides by their gap, and a
//! symmetry-degenerate E_P has no Hessian of this form.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::strict_index;
use fb_core::{eq, lt};
use fb_mcscf::root_rotation::GAP_FLOOR as ROOT_GAP_FLOOR;

/// What [`eigenvector_response`] returns for QD state P.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct EigenvectorResponse {
    /// Term (ii) of P, `k × k` column-major, (i, j) at `i + k j`,
    /// symmetric by construction.
    pub term: Vec<f64>,
    /// dR_P/dq_i in the gauge R_Pᵀ dR_P = 0, `n` a coordinate, component
    /// r of coordinate i at `r + n i`.
    pub dr: Vec<f64>,
    /// The largest element of Σ_Q term_Q over every state, zero but for
    /// round-off: a diagnostic, never gated.
    pub sum_rule: f64,
    /// The smallest |E_Q − E_R| over every pair of states, infinite at
    /// one state.
    pub qd_gap: f64,
    /// max |term (ii)| of P.
    pub largest: f64,
}

/// Returns term (ii) and dR_P of QD state `state` (the module's "Term
/// (ii)").
///
/// `energies` is H_eff's n eigenvalues, `eigenvectors` its R, column Q at
/// `Q n`, signed as the couplings sign them, and `couplings` h_PQ for
/// every pair P < Q in row order ((0, 1), (0, 2), …, (1, 2), …), `k` a
/// pair, in the caller's coordinates. Every state's term is formed, for
/// the sum rule.
///
/// ```
/// use fb_mrpt::nevpt2::hessian::eigenvector_response;
///
/// // Two states one hartree apart, coupled by h_01 = (1, 2): the lower
/// // state's curvature goes down by 2 h h^T, the upper's up.
/// let r = [1.0, 0.0, 0.0, 1.0];
/// let lower = eigenvector_response(&[0.0, 1.0], &r, (&[1.0, 2.0], 2), 0).unwrap();
/// assert_eq!(lower.term, [-2.0, -4.0, -4.0, -8.0]);
/// // dR_0 = R_1 h_01 / (E_0 − E_1).
/// assert_eq!(lower.dr, [0.0, -1.0, 0.0, -2.0]);
/// assert_eq!((lower.sum_rule, lower.qd_gap, lower.largest), (0.0, 1.0, 8.0));
/// let upper = eigenvector_response(&[0.0, 1.0], &r, (&[1.0, 2.0], 2), 1).unwrap();
/// assert_eq!(upper.term, [2.0, 4.0, 4.0, 8.0]);
/// // Under the floor apart, refused naming both.
/// let e = eigenvector_response(&[0.0, 5e-9], &r, (&[1.0, 2.0], 2), 0).unwrap_err();
/// assert!(e.to_string().contains("QD states 0 and 1"));
/// ```
///
/// # Errors
/// `Numerical` for two states under 1e-8 Eh apart, or an energy that is
/// not finite, naming both states and their gap.
#[debug_requires(lt!(state, energies.len()), "the state is one of H_eff's")]
#[debug_requires(
    eq!(eigenvectors.len(), energies.len() * energies.len()),
    "R is n columns of n"
)]
#[debug_requires(
    eq!(couplings.len(), energies.len() * energies.len().saturating_sub(1) / 2 * k),
    "every pair has k couplings"
)]
pub fn eigenvector_response(
    energies: &[f64],
    eigenvectors: &[f64],
    (couplings, k): (&[f64], usize),
    state: usize,
) -> Result<EigenvectorResponse> {
    let n = energies.len();
    let mut qd_gap = f64::INFINITY;
    for p in 0..n {
        for q in p + 1..n {
            let gap = (energies[q] - energies[p]).abs();
            if !gap.is_finite() || gap < ROOT_GAP_FLOOR {
                return Err(Error::numerical(format!(
                    "nevpt2 QD Hessian: QD states {p} and {q} are {gap:.3e} Eh apart, under \
                     {ROOT_GAP_FLOOR:.0e}: term (ii) divides by their gap, and a degenerate \
                     state has no Hessian of this form"
                )));
            }
            qd_gap = qd_gap.min(gap);
        }
    }
    // Pair (lo, hi)'s place in row order.
    let pair = |a: usize, b: usize| strict_index(n, a.min(b), a.max(b));
    #[expect(clippy::disallowed_macros, reason = "k² and n k doubles on the host")]
    let (mut term, mut dr, mut sum) = (vec![0.0; k * k], vec![0.0; n * k], vec![0.0; k * k]);
    #[expect(clippy::disallowed_macros, reason = "one state's k² on the host")]
    let mut other = vec![0.0; k * k];
    for p in 0..n {
        let into: &mut [f64] = if p == state { &mut term } else { &mut other };
        into.fill(0.0);
        for q in (0..n).filter(|&q| q != p) {
            let h = &couplings[pair(p, q) * k..][..k];
            let inverse = 1.0 / (energies[p] - energies[q]);
            for j in 0..k {
                for i in 0..k {
                    into[i + k * j] += 2.0 * h[i] * h[j] * inverse;
                }
            }
            if p == state {
                let r_q = &eigenvectors[q * n..][..n];
                for i in 0..k {
                    for r in 0..n {
                        dr[r + n * i] += r_q[r] * h[i] * inverse;
                    }
                }
            }
        }
        for (s, t) in sum.iter_mut().zip(into.iter()) {
            *s += t;
        }
    }
    Ok(EigenvectorResponse {
        sum_rule: fb_core::primitives::max_abs(&sum),
        qd_gap,
        largest: fb_core::primitives::max_abs(&term),
        term,
        dr,
    })
}
