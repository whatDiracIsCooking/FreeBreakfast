//! L's third derivative at fixed multipliers along the one parametrization
//! (`docs/nevpt2_cubic.md`, "The 2n+1 form", "The one parametrization at
//! third order") at the harness's [`Point`], SC and PC: each of L's terms
//! apart, in `water::Terms::all`'s order (L, E_cas with V_nn(R), E_corr,
//! Z·g_orb, z·g_ci and ⟨z^c, f⟩), at the point's multipliers over
//! `Point::inputs_at(R₀ + α a + β b + γ c, α x^a + β x^b + γ x^c)`, the
//! array eqs. nabc, tx3, ci3 and rot3 are checked by.
//!
//! - **L's terms at a moved point** ([`terms_at`]): `b::evaluate`'s, PC's
//!   walk at `point::PC_FLOOR`, Z·g_orb in the moved orbitals' own frame.
//!   x^d is linear in d (`Point::along`), so a corner is one evaluation
//!   along its own offset.
//! - **The third** ([`path_third`]): the eight corners s (±a ± b ± c) at
//!   s = k h, k in [`RUNGS`], D(s) = Σ σ_a σ_b σ_c T / 8 s³ for each term
//!   T; corners that coincide where two directions are one taken once. Its
//!   error is O(s²): R = (4 D(h) − D(2h)) / 3 (`skeleton::Ladder`).
//! - **The first** ([`path_first`]): the central difference of L along
//!   (d, x^d) at the same steps, the NEVPT2 nuclear gradient along d, L
//!   being stationary in the parameters and the multipliers.
//! - **Along κ_nr alone** ([`terms_at_nr`], [`path_third_nr`],
//!   [`path_first_nr`]): the same with x^d's κ_oo dropped and the
//!   multipliers' terms in the CASSCF cubic's global form
//!   (`b::evaluate_global_nr`), the path `cas_parts::groups`' parts are
//!   along.
//! - **One evaluation's rounding** ([`rounding`]): 64 ε of each term's
//!   scale, |E_cas| and |E_corr| for the energies, |E_cas| (the Fock's and
//!   H₀'s) times the multiplier's 1-norm for the contractions, L's the sum.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::HashMap;

use super::b;
use super::point::{self, Point};
use super::skeleton::{Ladder, RUNGS};

/// The terms' names, in `water::Terms::all`'s order.
pub const TERMS: [&str; 6] = ["l", "e_cas", "e_corr", "orbital", "ci", "phi"];

/// L's terms at R₀ + `r` and the parameters x^r (the module's "L's terms at
/// a moved point"): one plan at R.
///
/// # Panics
/// If the plan fails.
pub fn terms_at(p: &Point, r: &[f64]) -> [f64; 6] {
    let mut got = b::evaluate(&[p], (1.0, r), point::PC_FLOOR, &[]);
    got.pop().expect("one evaluation").terms
}

/// [`terms_at`] along κ_nr alone, in the global form (the module's).
///
/// # Panics
/// If the plan fails.
pub fn terms_at_nr(p: &Point, r: &[f64]) -> [f64; 6] {
    let mut got = b::evaluate_global_nr(&[p], (1.0, r), point::PC_FLOOR);
    got.pop().expect("one evaluation").terms
}

/// Each term's ladder D(k h), k in [`RUNGS`], along a triple (the
/// module's "The third").
#[derive(Clone, Copy, Debug)]
pub struct Third {
    pub h: f64,
    /// `[rung][term]`.
    pub d: [[f64; 6]; 3],
}

impl Third {
    /// `term`'s ladder at the rounding `sigma`.
    pub fn ladder(&self, term: usize, sigma: f64) -> Ladder {
        Ladder {
            h: self.h,
            d: self.d.map(|rung| vec![rung[term]]),
            sigma,
        }
    }
}

/// The mixed third central difference of L's terms along the unit
/// Cartesian directions `(a, b, c)` and their parameters at `p`, at h,
/// 2h and 4h (the module's "The third").
///
/// # Panics
/// [`terms_at`]'s.
pub fn path_third(p: &Point, dirs: (&[f64], &[f64], &[f64]), h: f64) -> Third {
    third_by(p, dirs, h, terms_at)
}

/// [`path_third`] along κ_nr alone ([`terms_at_nr`]).
///
/// # Panics
/// [`terms_at_nr`]'s.
pub fn path_third_nr(p: &Point, dirs: (&[f64], &[f64], &[f64]), h: f64) -> Third {
    third_by(p, dirs, h, terms_at_nr)
}

/// [`path_third`]'s body over the evaluation `at`.
fn third_by(
    p: &Point,
    (a, b, c): (&[f64], &[f64], &[f64]),
    h: f64,
    at: fn(&Point, &[f64]) -> [f64; 6],
) -> Third {
    let dirs = [a, b, c];
    let mut seen: HashMap<Vec<u64>, [f64; 6]> = HashMap::new();
    let d = RUNGS.map(|k| {
        let s = k * h;
        let mut sum = [0.0; 6];
        for corner in 0..8_u32 {
            let signs = [0, 1, 2].map(|bit| if corner >> bit & 1 == 0 { 1.0 } else { -1.0 });
            let r: Vec<f64> = (0..a.len())
                .map(|i| s * (0..3).map(|k| signs[k] * dirs[k][i]).sum::<f64>())
                .collect();
            let key: Vec<u64> = r.iter().map(|x| (x + 0.0).to_bits()).collect();
            let terms = *seen.entry(key).or_insert_with(|| at(p, &r));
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
/// x^d at `p`, at h, 2h and 4h (the module's "The first").
///
/// # Panics
/// [`terms_at`]'s.
pub fn path_first(p: &Point, d: &[f64], h: f64) -> [f64; 3] {
    first_by(p, d, h, terms_at)
}

/// [`path_first`] along κ_nr alone ([`terms_at_nr`]).
///
/// # Panics
/// [`terms_at_nr`]'s.
pub fn path_first_nr(p: &Point, d: &[f64], h: f64) -> [f64; 3] {
    first_by(p, d, h, terms_at_nr)
}

/// [`path_first`]'s body over the evaluation `at`.
fn first_by(p: &Point, d: &[f64], h: f64, at: fn(&Point, &[f64]) -> [f64; 6]) -> [f64; 3] {
    RUNGS.map(|k| {
        let s = k * h;
        let l = |s: f64| at(p, &d.iter().map(|x| s * x).collect::<Vec<f64>>())[0];
        0.5 / s * (l(s) - l(-s))
    })
}

/// One evaluation's rounding on each term at `p`, its terms there `at`
/// (the module's "One evaluation's rounding").
pub fn rounding(p: &Point, at: &[f64; 6]) -> [f64; 6] {
    let unit = 64.0 * f64::EPSILON;
    let one = |v: &[f64]| v.iter().map(|x| x.abs()).sum::<f64>();
    let m = &p.multipliers;
    let cas = at[1].abs();
    let parts = [
        cas,
        at[2].abs(),
        cas * one(&m.z_o),
        cas * one(&m.z_c),
        cas * one(&m.zc),
    ]
    .map(|x| unit * x);
    [
        parts.iter().sum(),
        parts[0],
        parts[1],
        parts[2],
        parts[3],
        parts[4],
    ]
}
