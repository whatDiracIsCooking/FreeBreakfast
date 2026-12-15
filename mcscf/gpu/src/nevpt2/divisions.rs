//! The QD Hessian's table of divisions (`docs/nevpt2_hessian.md`, "The QD
//! Hessian", its "What divides, and each one's refusal"): the small numbers
//! the Hessian divides by at one or two powers more than the gradient,
//! each refused or reported by [`divisions`] on the host before anything
//! runs. The port of the gap checks of `cpp-final:src/hessian/df_qd_nevpt2.cpp`'s
//! `qd_nevpt2_terms`, step 1, with the edge root `qd_sc_edge_gap` computes
//! handed in.
//!
//! | Small quantity | Here |
//! |---|---|
//! | Two CASSCF roots E_r − E_s | refused under 1e-8 Eh, `Numerical` naming both |
//! | The ensemble's edge E_{n+1} − E_n | refused under 1e-8 Eh, `Numerical` naming both roots |
//! | The QD gap E_P − E_Q | reported: `lagrangian::state` and `hessian::eigenvector_response` refuse it |
//! | An inactive gap ε_p − ε_q | reported as given: the degenerate-pair rule refuses it |
//! | A perturber denominator Δ_t + H_t / N_t | reported as given, never refused |
//!
//! A NaN or infinite energy, a root's, the edge's or H_eff's, is refused
//! `Numerical`. Whether the CI has an edge at all is [`spin_states`]'
//! count of the roots' spin.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::binomial;
use fb_core::{eq, le, lt};

use crate::root_rotation::GAP_FLOOR;

/// Every gap of the table, hartree, as [`divisions`] reports it.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Divisions {
    /// The smallest |E_P − E_Q| over H_eff's states Q ≠ P, infinite at
    /// one state.
    pub qd_gap: f64,
    /// The smallest |E_r − E_s| over the CASSCF's roots, infinite at one.
    pub root_gap: f64,
    /// E_{n+1} − E_n, the first root past the average over its last;
    /// infinite where the CI has no further root of the roots' spin.
    pub edge_gap: f64,
    /// The smallest inactive gap, as given.
    pub min_inactive_gap: f64,
    /// The smallest |Δ_t + H_t / N_t| over every state's kept perturbers,
    /// as given.
    pub min_denominator: f64,
}

/// The table of divisions of QD state `state` (the module's table):
/// `energies` the CASSCF's n roots in the average's order, `edge` the
/// energy of root n + 1 of the CI at the solution's orbitals (`None`
/// where there is none of the roots' spin), `eigenvalues` H_eff's n, and
/// `(min_inactive_gap, min_denominator)` reported as given.
///
/// ```
/// use fb_mcscf::nevpt2::divisions::divisions;
///
/// let roots = [-1.0, -0.9];
/// let got = divisions(&roots, Some(-0.7), &[-1.01, -0.92], 0, (0.3, 0.5)).unwrap();
/// assert!((got.root_gap - 0.1).abs() < 1e-15 && (got.edge_gap - 0.2).abs() < 1e-15);
/// assert!((got.qd_gap - 0.09).abs() < 1e-15);
/// assert_eq!((got.min_inactive_gap, got.min_denominator), (0.3, 0.5));
/// // No further root: the edge is infinite, never refused.
/// let got = divisions(&roots, None, &[-1.01, -0.92], 1, (0.3, 0.5)).unwrap();
/// assert_eq!(got.edge_gap, f64::INFINITY);
/// // The first excluded root within the floor of the last: refused.
/// let e = divisions(&roots, Some(-0.9 + 5e-9), &[-1.01, -0.92], 0, (0.3, 0.5)).unwrap_err();
/// assert!(e.to_string().contains("roots 1 and 2"));
/// ```
///
/// # Errors
/// `Numerical` for two CASSCF roots, or the last root and `edge`, under
/// 1e-8 Eh apart, naming both; and for an energy, a root's, the edge's or
/// an eigenvalue, that is not finite, naming it.
#[debug_requires(lt!(state, eigenvalues.len()), "the state is one of H_eff's")]
#[debug_requires(
    le!(1, energies.len()) && eq!(eigenvalues.len(), energies.len()),
    "a root, and H_eff a state a root"
)]
pub fn divisions(
    energies: &[f64],
    edge: Option<f64>,
    eigenvalues: &[f64],
    state: usize,
    (min_inactive_gap, min_denominator): (f64, f64),
) -> Result<Divisions> {
    let refuse = |why: String| Err(Error::numerical(format!("nevpt2 QD Hessian: {why}")));
    let named = energies.iter().map(|&e| ("root", e));
    let every = named.chain(eigenvalues.iter().map(|&e| ("QD state", e)));
    for (at, (what, e)) in every.enumerate() {
        if !e.is_finite() {
            let i = at % energies.len();
            return refuse(format!("{what} {i}'s energy is {e}, not finite"));
        }
    }
    let n = energies.len();
    let mut root_gap = f64::INFINITY;
    for r in 0..n {
        for s in r + 1..n {
            let gap = (energies[s] - energies[r]).abs();
            if gap < GAP_FLOOR {
                return refuse(format!(
                    "CASSCF roots {r} and {s} are {gap:.3e} Eh apart, under {GAP_FLOOR:.0e}: \
                     their rotation divides by the gap twice, and the Hessian has no form there"
                ));
            }
            root_gap = root_gap.min(gap);
        }
    }
    let edge_gap = match edge {
        None => f64::INFINITY,
        Some(e) if !e.is_finite() => {
            return refuse(format!("the edge root {n}'s energy is {e}, not finite"));
        }
        Some(e) => e - energies[n - 1],
    };
    if edge_gap < GAP_FLOOR {
        return refuse(format!(
            "the ensemble's edge, roots {} and {n}, is {edge_gap:.3e} Eh, under {GAP_FLOOR:.0e}: \
             the first excluded root enters the average there",
            n - 1
        ));
    }
    let p = eigenvalues[state];
    let qd_gap = (eigenvalues.iter().enumerate())
        .filter(|&(q, _)| q != state)
        .fold(f64::INFINITY, |m, (_, e)| m.min((e - p).abs()));
    Ok(Divisions {
        qd_gap,
        root_gap,
        edge_gap,
        min_inactive_gap,
        min_denominator,
    })
}

/// The count of spin-`S` states of `electrons` in `orbitals` orbitals
/// (Weyl's dimension formula, `two_s` = 2S):
///
/// ```text
/// (2S + 1) / (m + 1) · C(m + 1, N/2 − S) · C(m + 1, N/2 + S + 1)
/// ```
///
/// over m orbitals and N electrons, 0 where N − 2S is odd or negative.
/// An average over this many roots has no edge: the CI has no further root
/// of the spin (ethylene's SA3-CAS(2,2)). The count of
/// `cpp-final:src/hessian/df_qd_nevpt2.cpp`'s `qd_sc_edge_gap`.
///
/// ```
/// use fb_mcscf::nevpt2::divisions::spin_states;
///
/// // CAS(2,2): three singlets and one triplet.
/// assert_eq!((spin_states(2, 2, 0), spin_states(2, 2, 2)), (3.0, 1.0));
/// // CAS(6,6): 175 singlets.
/// assert_eq!(spin_states(6, 6, 0), 175.0);
/// ```
#[must_use]
pub fn spin_states(orbitals: usize, electrons: usize, two_s: usize) -> f64 {
    if two_s > electrons || !(electrons - two_s).is_multiple_of(2) {
        return 0.0;
    }
    let as_i32 = |x: usize| i32::try_from(x).unwrap_or(i32::MAX);
    let (m, low, high) = (
        as_i32(orbitals + 1),
        as_i32((electrons - two_s) / 2),
        as_i32((electrons + two_s) / 2 + 1),
    );
    let (b1, b2) = (binomial(m, low), binomial(m, high));
    (two_s as f64 + 1.0) / f64::from(m) * b1 * b2
}
