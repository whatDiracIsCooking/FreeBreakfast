//! The NEVPT2 cubic harness's total at the fixed-weight QD points along
//! the directional reference's v (`docs/nevpt2_cubic.md`, "A QD state",
//! eqs. qd3 and hab; "The residuals"; "The divisions"; "The bars", the
//! total's row), SC and PC: E_P^abv = term (i) + eq. qd3's eigenvalue
//! terms, against aᵀ R(v) b of `directional_<point><sc|pc>.npy`.
//!
//! - **Term (i)** ([`term_i`]): R_Pᵀ H_eff^abv R_P, eq. cubic at L[W^P],
//!   D_abv L |_λ + Σ_(ab|v) λ^·D g. L's third is the sum of its six parts
//!   (`qd::third::TERMS` past `l`), each on its own ladder, as
//!   `qd_unequal_third` takes them: E^corr\[W^P\] at the caller's step
//!   (SC's near-null perturbers bound it), the rest at a coarser one,
//!   whose rounding on E_ρ's 114 Eh a finer step multiplies by 1 / h³; L's
//!   own ladder at E^corr's step does not resolve. Each part's bar is
//!   |R(h) − R(2h)| + 1.375 σ / h³ (`skeleton::Ladder`), σ
//!   `qd::third::rounding` at the point's terms; the bars add. The
//!   multiplier term ([`multiplier`]) is the one-root's over
//!   `qd::multiplier::second`'s D_ab g. At the dynamic weights
//!   ([`term_i_dynamic`]) the parts are `qd::third::TERMS_DYNAMIC`'s past
//!   `l`, the weights' term μ·(ω − w(E)) the seventh, at the coarser step.
//! - **The couplings** ([`geometries`]): H_eff at the corners of
//!   `qd::couplings::corners` over a caller's three directions, R₀ first,
//!   each a re-solve (`qd::couplings::at`), so that `Couplings::from`'s
//!   pattern (u, u), (u, w), (w, x) over directions of the caller's choice
//!   gives the couplings along v that `qd_<point>_couplings` does not
//!   hold; [`settled`] takes them at that set's step rule, the largest 2⁻ⁿ
//!   from the set's own step down to [`LEAST`] at which every root is
//!   matched, PC's dropped counts hold and the order's ladder settles.
//! - **Eq. qd3** ([`eigenvalue`]): `fb_mcscf`'s
//!   `nevpt2::cubic::eigenvalue::eigenvalue_third` over the caller's
//!   directions as its coordinates, at the eigenvalues of H_eff at R₀;
//!   its bar the pair bound ([`pair_bound`]) at the returned φ and χ.
//! - **The residuals' share** ([`residual_estimate`]): S = 3 τ ‖A⁻¹‖ (2 +
//!   ‖(Z, z)‖) max|H|, τ the CP columns' tolerance plus the point's ‖g‖,
//!   ‖(Z, z)‖ the state's multipliers.
//! - **The W‴ term** ([`weight_third`]): eq. dw3's Σ_r b_r Σ_stu W‴_rstu
//!   D_A E_s D_B E_t D_C E_u, b = −μ, from the point's scalars alone.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::collections::HashMap;

use fb_mcscf::dynamic_weights::{DynamicWeights, Jet};
use fb_mrpt::nevpt2::cubic::eigenvalue::{EigenvalueThird, eigenvalue_third};

use super::super::super::nevpt2_water::{self as water, Multipliers};
use super::super::multiplier::{Second, Term};
use super::super::skeleton::Ladder;
use super::super::straight::PAIRS;
use super::couplings::{self, Couplings, Geometry, Richardson};
use super::point::{Point, Qd};
use super::third::{self, Corners, Third};

/// The index of E^corr\[W^P\] among `qd::third::TERMS`.
const E_CORR: usize = 2;
/// The couplings' least step's n, 2⁻ⁿ bohr: `qd_<point>_couplings`' own.
pub(crate) const LEAST: i32 = 15;
/// `qd_dynamic_total`'s rows' pairs over the record's directions a, b, c
/// and e: the straight set's `PAIRS`, then (e, e).
pub(crate) const ROWS: [(usize, usize); 3] = [PAIRS[0], PAIRS[1], (3, 3)];

/// Term (i)'s L part: its parts' ladders, E^corr's at its own step; six
/// at fixed weights, seven at dynamic.
pub(crate) struct TermI<const N: usize = 7> {
    /// Every term at the coarser step, then at E^corr's.
    pub cas: Third<N>,
    pub corr: Third<N>,
    /// Each term's rounding at one evaluation.
    pub sigma: [f64; N],
}

impl<const N: usize> TermI<N> {
    /// Part `t`'s ladder (`t` ≥ 1, `qd::third::TERMS`' order).
    pub(crate) fn part(&self, t: usize) -> Ladder {
        let third = if t == E_CORR { &self.corr } else { &self.cas };
        third.ladder(t, self.sigma[t])
    }

    /// The parts' summed R(h) and bar (the module's "Term (i)").
    pub(crate) fn richardson(&self) -> (f64, f64) {
        (1..N).fold((0.0, 0.0), |(v, e), t| {
            let (r, b) = self.part(t).richardson();
            (v + r[0], e + b[0])
        })
    }
}

/// L's parts along `(a, b, v)` at `qd`'s multipliers, E^corr at `h.1`
/// and the rest at `h.0`, each over its own corners (the module's "Term
/// (i)").
///
/// # Panics
/// `qd::third::third`'s.
pub(crate) fn term_i(
    p: &Point,
    qd: &Qd,
    dirs: (&[f64], &[f64], &[f64]),
    h: (f64, f64),
    corners: (&mut Corners, &mut Corners),
) -> TermI {
    let cas = third::third(p, qd, dirs, h.0, corners.0);
    let corr = third::third(p, qd, dirs, h.1, corners.1);
    TermI {
        cas,
        corr,
        sigma: third::rounding(p, qd, &qd.terms),
    }
}

/// [`term_i`] at the dynamic weights (the module's "Term (i)"), over
/// `qd::third::third_dynamic`, σ `qd::third::rounding_dynamic` at the
/// point's terms, its weights' term zero there.
///
/// # Panics
/// `qd::third::third_dynamic`'s, and at a point that is not dynamic.
pub(crate) fn term_i_dynamic(
    p: &Point,
    qd: &Qd,
    dirs: (&[f64], &[f64], &[f64]),
    h: (f64, f64),
    corners: (&mut Corners<8>, &mut Corners<8>),
) -> TermI<8> {
    let cas = third::third_dynamic(p, qd, dirs, h.0, corners.0);
    let corr = third::third_dynamic(p, qd, dirs, h.1, corners.1);
    let mut at = [0.0; 8];
    at[..7].copy_from_slice(&qd.terms);
    TermI {
        cas,
        corr,
        sigma: third::rounding_dynamic(p, qd, &at),
    }
}

/// Σ_(ab|v) λ^·D g from the three seconds D_ab g, D_bv g and D_av g and
/// λ^v, λ^a and λ^b with their bars, in that order.
pub(crate) fn multiplier(
    seconds: [&Second; 3],
    along: [(&Multipliers<'_>, &Multipliers<'_>); 3],
) -> Term {
    seconds
        .iter()
        .zip(along)
        .map(|(s, (l, bar))| s.term(l, Some(bar)))
        .fold(Term::default(), |s, t| s.plus(&t))
}

/// H_eff at R₀ and at every corner of `qd::couplings::corners(dirs, h)`,
/// in its order (the module's "The couplings"), each geometry solved once
/// over the calls that share `seen`, R₀ `at_r0`.
///
/// # Panics
/// `qd::couplings::at`'s, and if a root is not R₀'s own at a corner or PC's
/// dropped counts are not the point's there.
pub(crate) fn geometries(
    p: &Point,
    (dirs, h): (&[Vec<f64>; 3], f64),
    at_r0: &Geometry,
    seen: &mut HashMap<Vec<u64>, Geometry>,
) -> Vec<Geometry> {
    held(p, (dirs, h), at_r0, seen).unwrap_or_else(|| {
        panic!("a root is not R₀'s own or PC's dropped counts move at a corner of step {h}")
    })
}

/// [`geometries`], `None` where it panics past `qd::couplings::at`.
fn held(
    p: &Point,
    (dirs, h): (&[Vec<f64>; 3], f64),
    at_r0: &Geometry,
    seen: &mut HashMap<Vec<u64>, Geometry>,
) -> Option<Vec<Geometry>> {
    let all = couplings::corners(dirs, h);
    let mut out = vec![at_r0.clone()];
    for r in &all[1..] {
        let key: Vec<u64> = r.iter().map(|x| (x + 0.0).to_bits()).collect();
        out.push(
            seen.entry(key)
                .or_insert_with(|| couplings::at(p, r))
                .clone(),
        );
    }
    (out.iter().all(|g| g.matched() && g.holds(p))).then_some(out)
}

/// The couplings over `dirs` of order `power` (1, the firsts; 2, the
/// seconds) at `qd`'s state and σ `sigma`, at the largest 2⁻ⁿ from `h`
/// down to [`LEAST`] where they settle (the module's "The couplings"):
/// the step and R(h) with its bar.
///
/// # Errors
/// If no step settles, each step's refusal named.
///
/// # Panics
/// `qd::couplings::at`'s.
pub(crate) fn settled(
    p: &Point,
    qd: &Qd,
    dirs: &[Vec<f64>; 3],
    (h, power): (f64, i32),
    sigma: &[f64],
    (at_r0, seen): (&Geometry, &mut HashMap<Vec<u64>, Geometry>),
) -> Result<(f64, Richardson), String> {
    let mut why = Vec::new();
    let mut h = h;
    while h >= 2.0_f64.powi(-LEAST) {
        match held(p, (dirs, h), at_r0, seen) {
            None => why.push(format!(
                "2^{}: a root unmatched or PC's counts moved",
                h.log2()
            )),
            Some(gs) => {
                let ms: Vec<Vec<f64>> = gs.iter().map(|g| g.projected(qd)).collect();
                let c = Couplings::from(dirs, h, &ms, qd.state);
                let d = if power == 1 { c.first } else { c.second };
                match couplings::richardson(&d, (h, power), sigma) {
                    Ok(r) => return Ok((h, r)),
                    Err(e) => why.push(format!("2^{}: {e}", h.log2())),
                }
            }
        }
        h /= 2.0;
    }
    Err(why.join("; "))
}

/// Eq. qd3's terms over `n` coordinates for `qd`'s state P (the module's
/// "Eq. qd3"): `first[A]` every h^A_QQ′ (`m²`, at `Q + m Q′`), `second`
/// each known pair (A, B)'s h^AB_PQ (`m`, P's own not read), the rest of
/// the n² taken as zero.
///
/// # Errors
/// `eigenvalue_third`'s refusals.
pub(crate) fn eigenvalue(
    qd: &Qd,
    first: &[&[f64]],
    second: &[((usize, usize), &[f64])],
) -> fb_core::error_handling::Result<EigenvalueThird> {
    let (m, n) = (qd.eigenvalues.len(), first.len());
    let first: Vec<f64> = first.iter().flat_map(|f| f.iter().copied()).collect();
    let mut s = vec![0.0; m * n * n];
    for &((a, b), h) in second {
        for (q, x) in h.iter().enumerate() {
            s[q * n * n + a + n * b] = *x;
            s[q * n * n + b + n * a] = *x;
        }
    }
    eigenvalue_third(&qd.eigenvalues, (&first, &s), qd.state)
}

/// The pair bound over `m` QD states (`docs/nevpt2_cubic.md`, "The
/// divisions"), at the rates φ and χ, a first coupling's error `dh`, a
/// second's `dh_ab` and a gap's `de`.
pub(crate) fn pair_bound(
    m: usize,
    (phi, chi): (f64, f64),
    (dh, dh_ab, de): (f64, f64, f64),
) -> f64 {
    let m = m as f64;
    6.0 * m * (m - 1.0) * (3.0 * phi * phi * dh + 2.0 * phi.powi(3) * de)
        + 6.0 * (m - 1.0) * (phi * dh_ab + chi * (dh + phi * de))
}

/// Eq. dw3's W‴ term along `dirs` (the module's "The W‴ term") at the
/// roots' `energies`, the weights' multiplier `mu` and each root's
/// dE_s/dR_A `total` (`A R + s`, R roots).
pub(crate) fn weight_third(
    weights: DynamicWeights,
    (energies, mu, total): (&[f64], &[f64], &[f64]),
    dirs: [&[f64]; 3],
) -> f64 {
    let n = energies.len();
    let along = |d: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|s| d.iter().zip(total.chunks(n)).map(|(x, e)| x * e[s]).sum())
            .collect()
    };
    let [x, y, z] = dirs.map(along);
    let zero = vec![0.0; n];
    let zero = zero.as_slice();
    let jet = Jet {
        x: x.as_slice(),
        y: &y,
        z: &z,
        xy: zero,
        xz: zero,
        yz: zero,
        xyz: zero,
    };
    let w = weights.jet(energies, &jet).xyz;
    -mu.iter().zip(&w).map(|(m, w)| m * w).sum::<f64>()
}

/// S at `p` under `qd` (the module's "The residuals' share"), ‖A⁻¹‖
/// `inverse_norm`, max|H| `max_hessian`.
pub(crate) fn residual_estimate(p: &Point, qd: &Qd, inverse_norm: f64, max_hessian: f64) -> f64 {
    let norm = (qd.z_o.iter().chain(&qd.z_c))
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    let tau = water::TOLERANCE + p.gradient_norm;
    3.0 * tau * inverse_norm * (2.0 + norm) * max_hessian
}

/// The bar of a cubic along a committed row of `qd_<point>_total` whose own
/// error is none: twice R(v)'s error and the pair bound, plus `extra`.
pub(crate) fn energies_bar(row: &[f64], extra: f64) -> f64 {
    2.0 * (row[9] + row[7]) + extra
}
