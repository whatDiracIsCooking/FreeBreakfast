//! L[W^P]'s third derivative at fixed multipliers along the one
//! parametrization at the fixed-weight QD points (`docs/nevpt2_cubic.md`,
//! "The 2n+1 form", "The one parametrization at third order", "A QD
//! state"), SC and PC: each of L's terms apart, in `QdTerms::all`'s order
//! (L, E_ρ with V_nn(R), E^corr\[W^P\], Z·g_SA, the roots' CI terms, the
//! pairs' terms and ⟨z^c, f^SA⟩), at a [`Qd`]'s multipliers over
//! `Point::inputs_at(R₀ + α a + β b + γ c, α x^a + β x^b + γ x^c)`, the
//! array eqs. nabc, tx3, ci3 and rot3 on the state average are checked by.
//!
//! - **L's terms at a moved point** ([`terms_at`]): `qd::b::evaluate`'s,
//!   PC's walk at `point::PC_FLOOR`, a dropped count other than the
//!   point's refused. x^d is linear in d (`Point::along`), so a corner is
//!   one evaluation along its own offset.
//! - **The third** ([`third`]): the eight corners ±a ± b ± c at s = k h,
//!   k in `skeleton::RUNGS`, D(s) = Σ σ_a σ_b σ_c T / 8 s³ for each term
//!   T, corners that coincide where two directions are one taken once, and
//!   once over every step a caller asks for ([`Corners`]). Its error is
//!   O(s²): R = (4 D(h) − D(2h)) / 3 (`skeleton::Ladder`).
//! - **The first** ([`first`]): the central difference of L along (d,
//!   x^d) at the same steps, state P's QD-NEVPT2 nuclear gradient along d,
//!   L being stationary in the parameters and the multipliers.
//! - **One evaluation's rounding** ([`rounding`]): 64 ε of each term's
//!   scale, |E_ρ| and |E^corr| for the energies, |E_ρ| (the Fock's and
//!   H's) times the multiplier's 1-norm for the contractions, a pair's
//!   |p_sr| = |2 (w_r − w_s) Θ_sr + ζ_sr| and a root's 2 w_r ‖z_r‖₁; L's
//!   the sum.
//! - **At the dynamic weights** ([`terms_at_dynamic`], [`TERMS_DYNAMIC`]):
//!   the terms of `qd::b::evaluate_dynamic` with ω riding the path (ω =
//!   w + ẇ^r), μ held, and the weights' term μ·(ω − w(E)) eighth, L
//!   with it; [`third_dynamic`] and [`rounding_dynamic`] over them, the
//!   weights' term's rounding 64 ε Σ_r |μ_r| (1 + Σ_s |W′_rs| |E_s|).

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::HashMap;

use super::super::skeleton::{Ladder, RUNGS};
use super::b as qd_b;
use super::lx;
use super::point::{CONTRACTIONS, Point, Qd};

/// The terms' names, in `QdTerms::all`'s order.
pub(crate) const TERMS: [&str; 7] = ["l", "e_rho", "e_corr", "orbital", "ci", "pairs", "phi"];
/// At the dynamic weights, [`TERMS`] and the weights' term.
pub(crate) const TERMS_DYNAMIC: [&str; 8] = [
    "l", "e_rho", "e_corr", "orbital", "ci", "pairs", "phi", "weights",
];

/// L's terms at R₀ + `r` and the parameters x^r under `qd`'s contraction
/// and multipliers (the module's "L's terms at a moved point"): one plan
/// at R.
///
/// # Panics
/// `qd::b::evaluate`'s.
pub(crate) fn terms_at(p: &Point, qd: &Qd, r: &[f64]) -> [f64; 7] {
    let stay = (vec![0.0; lx::n_param(p)], 0.0);
    let mut got = qd_b::evaluate(p, qd, (1.0, r), &[stay]).values;
    got.pop().expect("one move")
}

/// [`terms_at`] at the dynamic weights (the module's "At the dynamic
/// weights"): L with the weights' term, then the six, then the weights'
/// term.
///
/// # Panics
/// `qd::b::evaluate_dynamic`'s.
pub(crate) fn terms_at_dynamic(p: &Point, qd: &Qd, r: &[f64]) -> [f64; 8] {
    let stay = (vec![0.0; lx::n_param_dynamic(p)], 0.0);
    let got = qd_b::evaluate_dynamic(p, qd, (1.0, r), &[stay]);
    let (terms, weights) = (got.evaluated.values[0], got.weights_term[0]);
    let mut out = [0.0; 8];
    out[..7].copy_from_slice(&terms);
    out[0] += weights;
    out[7] = weights;
    out
}

/// The terms at every corner evaluated so far, by the corner's bits.
pub(crate) struct Corners<const N: usize = 7>(HashMap<Vec<u64>, [f64; N]>);

impl<const N: usize> Default for Corners<N> {
    fn default() -> Self {
        Self(HashMap::new())
    }
}

impl<const N: usize> Corners<N> {
    /// `eval` at R₀ + `r`, evaluated once.
    fn of(&mut self, r: &[f64], eval: impl FnOnce() -> [f64; N]) -> [f64; N] {
        let key: Vec<u64> = r.iter().map(|x| (x + 0.0).to_bits()).collect();
        *self.0.entry(key).or_insert_with(eval)
    }

    /// How many corners were evaluated.
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether none was.
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Corners<8> {
    /// The terms at R₀ + `r` at the dynamic weights, evaluated once.
    ///
    /// # Panics
    /// [`terms_at_dynamic`]'s.
    pub(crate) fn at_dynamic(&mut self, p: &Point, qd: &Qd, r: &[f64]) -> [f64; 8] {
        self.of(r, || terms_at_dynamic(p, qd, r))
    }
}

impl Corners {
    /// The terms at R₀ + `r`, evaluated once.
    ///
    /// # Panics
    /// [`terms_at`]'s.
    pub(crate) fn at(&mut self, p: &Point, qd: &Qd, r: &[f64]) -> [f64; 7] {
        self.of(r, || terms_at(p, qd, r))
    }
}

/// Each term's ladder D(k h), k in `skeleton::RUNGS`, along a triple (the
/// module's "The third").
#[derive(Clone, Copy, Debug)]
pub(crate) struct Third<const N: usize = 7> {
    pub h: f64,
    /// `[rung][term]`.
    pub d: [[f64; N]; 3],
}

impl<const N: usize> Third<N> {
    /// `term`'s ladder at the rounding `sigma`.
    pub(crate) fn ladder(&self, term: usize, sigma: f64) -> Ladder {
        Ladder {
            h: self.h,
            d: self.d.map(|rung| vec![rung[term]]),
            sigma,
        }
    }
}

/// The mixed third central difference of L's terms along the unit
/// Cartesian directions `(a, b, c)` and their parameters at `p`, at h, 2h
/// and 4h (the module's "The third"), its corners through `corners`.
///
/// # Panics
/// [`terms_at`]'s.
pub(crate) fn third(
    p: &Point,
    qd: &Qd,
    (a, b, c): (&[f64], &[f64], &[f64]),
    h: f64,
    corners: &mut Corners,
) -> Third {
    third_of([a, b, c], h, |r| corners.at(p, qd, r))
}

/// [`third`] at the dynamic weights, over [`terms_at_dynamic`].
///
/// # Panics
/// [`terms_at_dynamic`]'s.
pub(crate) fn third_dynamic(
    p: &Point,
    qd: &Qd,
    (a, b, c): (&[f64], &[f64], &[f64]),
    h: f64,
    corners: &mut Corners<8>,
) -> Third<8> {
    third_of([a, b, c], h, |r| corners.at_dynamic(p, qd, r))
}

/// The third's rungs over the corners' terms `at`.
fn third_of<const N: usize>(
    dirs: [&[f64]; 3],
    h: f64,
    mut at: impl FnMut(&[f64]) -> [f64; N],
) -> Third<N> {
    let a = dirs[0];
    let d = RUNGS.map(|k| {
        let s = k * h;
        let mut sum = [0.0; N];
        for corner in 0..8_u32 {
            let signs = [0, 1, 2].map(|bit| if corner >> bit & 1 == 0 { 1.0 } else { -1.0 });
            let r: Vec<f64> = (0..a.len())
                .map(|i| s * (0..3).map(|k| signs[k] * dirs[k][i]).sum::<f64>())
                .collect();
            let terms = at(&r);
            let weight = signs.iter().product::<f64>() / (8.0 * s * s * s);
            sum.iter_mut()
                .zip(terms)
                .for_each(|(o, t)| *o += weight * t);
        }
        sum
    });
    Third { h, d }
}

/// The central difference of L along the unit Cartesian direction `d` and
/// x^d at `p`, at h, 2h and 4h (the module's "The first"), at dynamic
/// weights L with the weights' term ([`terms_at_dynamic`]).
///
/// # Panics
/// [`terms_at`]'s.
pub(crate) fn first(p: &Point, qd: &Qd, d: &[f64], h: f64) -> [f64; 3] {
    RUNGS.map(|k| {
        let s = k * h;
        let l = |s: f64| {
            let r: Vec<f64> = d.iter().map(|x| s * x).collect();
            match p.dynamic {
                Some(_) => terms_at_dynamic(p, qd, &r)[0],
                None => terms_at(p, qd, &r)[0],
            }
        };
        0.5 / s * (l(s) - l(-s))
    })
}

/// One evaluation's rounding on each term at `p` under `qd`, its terms
/// there `at` (the module's "One evaluation's rounding").
pub(crate) fn rounding(p: &Point, qd: &Qd, at: &[f64; 7]) -> [f64; 7] {
    let unit = 64.0 * f64::EPSILON;
    let one = |v: &[f64]| v.iter().map(|x| x.abs()).sum::<f64>();
    let (w, n) = (&p.weights, p.weights.len());
    let dim = qd.z_c.len() / n;
    let ci: f64 = (0..n)
        .map(|r| 2.0 * w[r] * one(&qd.z_c[r * dim..(r + 1) * dim]))
        .sum();
    let (mut pairs, mut k) = (0.0, 0);
    let mut rotating = fb_mcscf::zvector::rotating_pairs(w);
    let mut theta = qd.theta.iter();
    for r in 0..n {
        for s in r + 1..n {
            let mut coefficient = qd.zeta[k];
            if rotating.next() == Some(true) {
                coefficient += 2.0 * (w[r] - w[s]) * theta.next().expect("a Θ a rotating pair");
            }
            pairs += coefficient.abs();
            k += 1;
        }
    }
    let cas = at[1].abs();
    let parts = [
        cas,
        at[2].abs(),
        cas * one(&qd.z_o),
        cas * ci,
        cas * pairs,
        cas * one(&qd.zc),
    ]
    .map(|x| unit * x);
    let mut out = [parts.iter().sum(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    out[1..].copy_from_slice(&parts);
    out
}

/// [`rounding`] at the dynamic weights, its terms `at` ([`terms_at_dynamic`]),
/// the weights' term's eighth and in L's (the module's "At the dynamic
/// weights").
///
/// # Panics
/// At a point that is not dynamic.
pub(crate) fn rounding_dynamic(p: &Point, qd: &Qd, at: &[f64; 8]) -> [f64; 8] {
    let function = p.dynamic.expect("a point at dynamic weights");
    let mut seven = [0.0; 7];
    seven.copy_from_slice(&at[..7]);
    let fixed = rounding(p, qd, &seven);
    let at_ = CONTRACTIONS
        .iter()
        .position(|&k| k == qd.contraction)
        .expect("one of the point's contractions");
    let n = p.weights.len();
    let jacobian = function.jacobian(&p.energies);
    let weights = 64.0
        * f64::EPSILON
        * (0..n)
            .map(|r| {
                let spread: f64 = (0..n)
                    .map(|s| jacobian[r + n * s].abs() * p.energies[s].abs())
                    .sum();
                p.mu[at_][r].abs() * (1.0 + spread)
            })
            .sum::<f64>();
    let mut out = [0.0; 8];
    out[..7].copy_from_slice(&fixed);
    out[0] += weights;
    out[7] = weights;
    out
}
