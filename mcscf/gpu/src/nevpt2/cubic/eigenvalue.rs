//! Eq. qd3 (`docs/nevpt2_cubic.md`, "A QD state"): QD state P's
//! eigenvalue of H_eff to third order past term (i), R_Pᵀ H_eff^ABC R_P,
//! from every pair's first-derivative coupling h^A_QQ′ (the diagonal each
//! state's gradient), state P's second-derivative couplings h^AB_PQ (eq.
//! hab) and the gaps Δ_Q = E_P − E_Q, over n coordinates, on the host:
//!
//! ```text
//! second:  Σ_(AB|C) Σ_{Q≠P} 2 h^AB_PQ h^C_QP / Δ_Q
//! squared: Σ_perm [ Σ_{Q,Q′≠P} u^A_Q h^B_QQ′ u^C_Q′ − h^A_PP Σ_{Q≠P} u^B_Q u^C_Q ]
//! ```
//!
//! u^A_Q = h^A_PQ / Δ_Q the first-order eigenvector's component along R_Q.
//! The gaps and the mixing rates are the page's "The divisions": a gap
//! under 1e-8 Eh, and φ = max |u^A_Q| above 0.5 per bohr, are
//! [`mixing`]'s to refuse; φ and χ = max |h^AB_PQ| / |Δ_Q| are reported
//! for the pair bound.

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::{eq, lt};

use super::super::divisions::mixing;

/// What [`eigenvalue_third`] returns.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct EigenvalueThird {
    /// The module's two sums, `n³` at `(A n + B) n + C`, symmetric in
    /// (A, B, C) by their sums over the orderings.
    pub terms: Vec<f64>,
    /// φ, max |h^A_PQ| / |E_P − E_Q| over Q ≠ P and every coordinate;
    /// zero at one state.
    pub phi: f64,
    /// χ, max |h^AB_PQ| / |E_P − E_Q| over Q ≠ P and every pair of
    /// coordinates; zero at one state.
    pub chi: f64,
}

/// Eq. qd3's terms past term (i) for QD state `state` of H_eff's
/// `energies`: `first` every h^A_QQ′, (Q, Q′) of coordinate A at
/// `Q + m Q′ + m² A` over the m states, symmetric in (Q, Q′); `second`
/// state P's h^AB_PQ, Q's `n²` at `Q n²`, (A, B) at `A + n B`, P's own
/// block not read. Both in the eigenvectors' signs and the caller's
/// coordinates.
///
/// ```
/// use fb_mcscf::nevpt2::cubic::eigenvalue::eigenvalue_third;
///
/// // H(x) = [[0, x/4], [x/4, 1 + x]]: h^x_01 = ¼, h^x_11 = 1 and no
/// // second coupling. The lower eigenvalue is −x²/16 + x³/16 + O(x⁴), so
/// // its third derivative is ⅜ = Σ_perm u h_11 u, all of the second sum.
/// let first = [0.0, 0.25, 0.25, 1.0];
/// let got = eigenvalue_third(&[0.0, 1.0], (&first, &[0.0; 2]), 0).unwrap();
/// assert_eq!((got.terms, got.phi, got.chi), (vec![0.375], 0.25, 0.0));
/// ```
///
/// Two states nearer than 1e-8 Eh are refused, naming both.
///
/// ```
/// use fb_mcscf::nevpt2::cubic::eigenvalue::eigenvalue_third;
///
/// let first = [0.0, 0.1, 0.1, 0.0];
/// let e = eigenvalue_third(&[0.0, 5e-9], (&first, &[0.0; 2]), 1).unwrap_err();
/// assert!(e.to_string().contains("QD states 1 and 0"));
/// ```
///
/// # Errors
/// [`mixing`]'s, before anything is formed.
#[debug_requires(lt!(state, energies.len()), "the state is one of H_eff's")]
#[debug_requires(
    eq!(first.len() % energies.len().pow(2), 0),
    "the first couplings are m² a coordinate"
)]
#[debug_requires(
    eq!(second.len(), energies.len() * (first.len() / energies.len().pow(2)).pow(2)),
    "the second couplings are n² a state"
)]
pub fn eigenvalue_third(
    energies: &[f64],
    (first, second): (&[f64], &[f64]),
    state: usize,
) -> Result<EigenvalueThird> {
    let (m, p) = (energies.len(), state);
    let n = first.len() / (m * m);
    let h = |q: usize, r: usize, a: usize| first[q + m * (r + m * a)];
    let phi = mixing(energies, p, n, |q, a| h(p, q, a))?;
    let others: Vec<usize> = (0..m).filter(|&q| q != p).collect();
    // u^A_Q at Q + m A, zero at Q = P.
    #[allow(clippy::disallowed_methods, reason = "m n doubles on the host")]
    let u: Vec<f64> = (0..m * n)
        .map(|e| {
            let (q, a) = (e % m, e / m);
            if q == p {
                0.0
            } else {
                h(p, q, a) / (energies[p] - energies[q])
            }
        })
        .collect();
    let mut chi = 0.0_f64;
    for &q in &others {
        let gap = (energies[p] - energies[q]).abs();
        for v in &second[q * n * n..][..n * n] {
            chi = chi.max(v.abs() / gap);
        }
    }
    // One ordering of each sum: s2(A, B; C), symmetric in (A, B), and
    // s3(A, B, C).
    let s2 = |a: usize, b: usize, c: usize| -> f64 {
        (others.iter())
            .map(|&q| 2.0 * second[q * n * n + a + n * b] * u[q + m * c])
            .sum()
    };
    let s3 = |a: usize, b: usize, c: usize| -> f64 {
        let mut s = 0.0;
        for &q in &others {
            let uq = u[q + m * a];
            for &r in &others {
                s += uq * h(q, r, b) * u[r + m * c];
            }
            s -= h(p, p, a) * u[q + m * b] * u[q + m * c];
        }
        s
    };
    #[allow(clippy::disallowed_methods, reason = "the n³ result on the host")]
    let terms = (0..n * n * n)
        .map(|e| {
            let (a, b, c) = (e / (n * n), (e / n) % n, e % n);
            let split = s2(a, b, c) + s2(a, c, b) + s2(b, c, a);
            let orderings = [
                (a, b, c),
                (a, c, b),
                (b, a, c),
                (b, c, a),
                (c, a, b),
                (c, b, a),
            ];
            split + orderings.iter().map(|&(x, y, z)| s3(x, y, z)).sum::<f64>()
        })
        .collect();
    Ok(EigenvalueThird { terms, phi, chi })
}
