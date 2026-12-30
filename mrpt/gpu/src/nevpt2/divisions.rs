//! Builds the QD Hessian's table of divisions and the QD cubic's, one
//! power more of each.
//!
//! The pages are `docs/nevpt2_hessian.md`, "The QD Hessian", its "What
//! divides, and each one's refusal", and `docs/nevpt2_cubic.md`, "The
//! divisions". They are the gaps refused or reported by [`divisions`] on
//! the host before anything runs, and the cubic's two mixing rates by
//! [`rotations`] and [`mixing`] where each is first formed. The port of
//! the gap checks of `cpp-final:src/hessian/df_qd_nevpt2.cpp`'s
//! `qd_nevpt2_terms`, step 1, with the edge root `qd_sc_edge_gap` computes
//! handed in.
//!
//! | Small quantity | Here |
//! |---|---|
//! | Two CASSCF roots E_r − E_s | refused under 1e-8 Eh, `Numerical` naming both |
//! | The ensemble's edge E_{n+1} − E_n | refused under 1e-8 Eh, `Numerical` naming both roots |
//! | The QD gap E_P − E_Q | reported: `lagrangian::state` and `hessian::eigenvector_response` refuse it |
//! | A root's rotation \|θ^A_sr\| | the cubic's: refused above 1 per bohr by [`rotations`], naming the pair and the coordinate; the Hessian's 10 is `hessian_tangents::theta`'s |
//! | A QD state's mixing φ = \|h^A_PQ\| / \|E_P − E_Q\| | the cubic's: refused above 0.5 per bohr by [`mixing`], naming both states and the coordinate |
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

use fb_mcscf::root_rotation::{GAP_FLOOR, MAX_CUBIC_ROTATION};

/// The most QD state P may mix into another beside the cubic,
/// |h^A_PQ| / |E_P − E_Q|, per bohr (`docs/nevpt2_cubic.md`, "The
/// divisions": the pair bound at 1 per bohr is past the device bars).
const MAX_MIXING: f64 = 0.5;

/// The highest derivative a run divides for, which its refusals name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// The Hessian: a root gap twice.
    Hessian,
    /// The cubic: a root gap three times.
    Cubic,
}

impl Order {
    /// The derivative's name and the times it divides by a root gap.
    fn words(self) -> (&'static str, &'static str) {
        match self {
            Order::Hessian => ("Hessian", "twice"),
            Order::Cubic => ("cubic", "three times"),
        }
    }
}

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

/// Returns the table of divisions of QD state `state` (the module's table)
/// in a run of the derivative `order`, the floors the same at each.
///
/// `energies` is the CASSCF's n roots in the average's order, `edge` the
/// energy of root n + 1 of the CI at the solution's orbitals (`None` where
/// there is none of the roots' spin), `eigenvalues` H_eff's n, and
/// `(min_inactive_gap, min_denominator)` reported as given.
///
/// ```
/// use fb_mrpt::nevpt2::divisions::{Order, divisions};
///
/// let roots = [-1.0, -0.9];
/// let got = divisions(Order::Hessian, &roots, Some(-0.7), &[-1.01, -0.92], 0, (0.3, 0.5)).unwrap();
/// assert!((got.root_gap - 0.1).abs() < 1e-15 && (got.edge_gap - 0.2).abs() < 1e-15);
/// assert!((got.qd_gap - 0.09).abs() < 1e-15);
/// assert_eq!((got.min_inactive_gap, got.min_denominator), (0.3, 0.5));
/// // No further root: the edge is infinite, never refused.
/// let got = divisions(Order::Hessian, &roots, None, &[-1.01, -0.92], 1, (0.3, 0.5)).unwrap();
/// assert_eq!(got.edge_gap, f64::INFINITY);
/// // The first excluded root within the floor of the last: refused.
/// let e = divisions(Order::Cubic, &roots, Some(-0.9 + 5e-9), &[-1.01, -0.92], 0, (0.3, 0.5)).unwrap_err();
/// assert!(e.to_string().contains("QD cubic") && e.to_string().contains("roots 1 and 2"));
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
    order: Order,
    energies: &[f64],
    edge: Option<f64>,
    eigenvalues: &[f64],
    state: usize,
    (min_inactive_gap, min_denominator): (f64, f64),
) -> Result<Divisions> {
    let (name, times) = order.words();
    let refuse = |why: String| Err(Error::numerical(format!("nevpt2 QD {name}: {why}")));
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
                     their rotation divides by the gap {times}, and the {name} has no form there"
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

/// Returns the cubic's bound on every pair of roots' rotation θ^A_sr (the
/// module's table), a CP parameter at a pair of unequal weights and Eq.
/// `qd-theta`'s at an equal one.
///
/// `theta` is over the pairs r < s of the `roots` in row order, a
/// Cartesian `3 A + k` after another
/// ([`QdResponse::theta`](super::hessian_tangents::QdResponse::theta)).
/// Returns the largest |θ^A_sr|, zero at one root. ζ^A divides by the same
/// gap, so the bound refuses its division too.
///
/// ```
/// use fb_mrpt::nevpt2::divisions::rotations;
///
/// assert_eq!(rotations(&[0.1, -1.0], 2).unwrap(), 1.0);
/// // Three roots' pairs (0, 1), (0, 2) and (1, 2), along atom 0's x and y.
/// let e = rotations(&[0.1, 0.2, 0.3, 0.1, -1.5, 0.3], 3).unwrap_err();
/// assert!(e.to_string().contains("roots 0 and 2") && e.to_string().contains("atom 0's y"));
/// ```
///
/// # Errors
/// `Numerical` for a rotation above 1 per bohr or not finite, naming the
/// pair and the Cartesian.
#[debug_requires(le!(1, roots), "a root")]
#[debug_requires(
    eq!(theta.len() % (roots * (roots - 1) / 2).max(1), 0),
    "θ is every pair's a Cartesian"
)]
pub fn rotations(theta: &[f64], roots: usize) -> Result<f64> {
    let pairs = || (0..roots).flat_map(|r| (r + 1..roots).map(move |s| (r, s)));
    let mut most = 0.0_f64;
    for (x, column) in (theta.chunks_exact((roots * (roots - 1) / 2).max(1))).enumerate() {
        for ((r, s), value) in pairs().zip(column) {
            let rate = value.abs();
            if !rate.is_finite() || rate > MAX_CUBIC_ROTATION {
                return Err(Error::numerical(format!(
                    "nevpt2 QD cubic: CASSCF roots {r} and {s} rotate into each other at \
                     {rate:.3e} per bohr along {}, past {MAX_CUBIC_ROTATION}: so near a \
                     degeneracy the couplings' error reaches the cubic past its bar",
                    cartesian(x)
                )));
            }
            most = most.max(rate);
        }
    }
    Ok(most)
}

/// Returns the largest rate φ = |h^A_PQ| / |E_P − E_Q| at which QD state
/// P = `state` of H_eff's `eigenvalues` mixes into another (the module's
/// table).
///
/// It is taken over the `n` Cartesians `3 A + k`: `coupling(Q, A)` is
/// h^A_PQ, asked at Q ≠ P. Zero at one state.
///
/// ```
/// use fb_mrpt::nevpt2::divisions::mixing;
///
/// let h = [0.02, -0.04, 0.01];
/// assert_eq!(mixing(&[0.0, 0.125], 0, 3, |_, a| h[a]).unwrap(), 0.32);
/// let e = mixing(&[0.0, 0.0625], 0, 3, |_, a| h[a]).unwrap_err();
/// assert!(e.to_string().contains("QD state 0 mixes into state 1"));
/// assert!(e.to_string().contains("atom 0's y"));
/// ```
///
/// # Errors
/// `Numerical` for a gap E_P − E_Q under 1e-8 Eh or not finite, naming
/// both states; then for a rate above 0.5 per bohr or not finite, naming
/// both states and the Cartesian.
#[debug_requires(lt!(state, eigenvalues.len()), "the state is one of H_eff's")]
pub fn mixing(
    eigenvalues: &[f64],
    state: usize,
    n: usize,
    coupling: impl Fn(usize, usize) -> f64,
) -> Result<f64> {
    let refuse = |why: String| Err(Error::numerical(format!("nevpt2 QD cubic: {why}")));
    let gap = |q: usize| (eigenvalues[state] - eigenvalues[q]).abs();
    let others = || (0..eigenvalues.len()).filter(|&q| q != state);
    for q in others() {
        let gap = gap(q);
        if !gap.is_finite() || gap < GAP_FLOOR {
            return refuse(format!(
                "QD states {state} and {q} are {gap:.3e} Eh apart, under {GAP_FLOOR:.0e}: eq. \
                 qd3 divides by their gap squared, and a degenerate state has no cubic of this \
                 form"
            ));
        }
    }
    let mut phi = 0.0_f64;
    for a in 0..n {
        for q in others() {
            let rate = coupling(q, a).abs() / gap(q);
            if !rate.is_finite() || rate > MAX_MIXING {
                return refuse(format!(
                    "QD state {state} mixes into state {q} at {rate:.3e} per bohr along {}, \
                     past {MAX_MIXING}: so near an intersection the couplings' error reaches \
                     the cubic past its bar (the pair bound)",
                    cartesian(a)
                ));
            }
            phi = phi.max(rate);
        }
    }
    Ok(phi)
}

/// Cartesian `x = 3 A + k`'s name in a refusal.
fn cartesian(x: usize) -> String {
    format!(
        "coordinate {x} (atom {}'s {})",
        x / 3,
        ["x", "y", "z"][x % 3]
    )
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
/// use fb_mrpt::nevpt2::divisions::spin_states;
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
