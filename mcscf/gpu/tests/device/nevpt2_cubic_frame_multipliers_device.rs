//! `fb_mcscf::nevpt2::cubic::cas_parts::frame_multipliers` over a state
//! average (tier 4; `docs/nevpt2_cubic.md`, "The κ_oo rows at third
//! order", eq. frame): check (a) at the unequal-weight QD point's
//! integrals (`qd::point::Point::unequal`, three roots at 0.5, 0.3 and
//! 0.2, every pair rotating), at seeded inputs, no stationarity: the
//! identity holds at any orbitals and roots.
//!
//! - **The inputs**: C₀ the point's orbitals; the roots the point's own
//!   mixed with [`MIX`] of a seeded vector each, then orthonormalized
//!   ([`ROOT_SEED`]), so each root's CI gradient and every pair's
//!   ⟨c_s|H|c_r⟩ is live; κ_nr and Z seeded over the packed pairs
//!   ([`KAPPA_SEED`], [`Z_SEED`]); M = [κ_nr, K(Z)], `n_mo²`.
//! - **The forward**: E_SA = Σ_r w_r E_r at (C, roots), the e_cas term of
//!   `QdMoved::lagrangian` at W = diag(w) (`Point::lagrangian` at R₀ under
//!   SC, the multipliers held, so its other terms are g_SA's rows at
//!   them).
//! - **The tangent**: g_SA · λ_M at (C₀, roots), λ_M = `frame_multipliers`
//!   at the point's weights: L's orbital (Z · g_SA), CI (Σ_r 2 w_r z_r ·
//!   (H − E_r) c_r) and pairs (Σ_{r<s} 2 (w_r − w_s) Θ_sr ⟨c_s|H|c_r⟩)
//!   terms with (Z, {z_r}, Θ) = λ_M, ζ and z^c zero.
//! - **The check, twice**: the central difference of E_SA along C₀ e^{t X},
//!   X M's active block alone, against the CI and pairs terms; and along
//!   C₀ e^{t M}, M whole, against all three. At [`STEP`], its bar twice
//!   the ladder's spread |D(h) − D(2h)| plus D(h)'s rounding σ / h, σ
//!   [`UNIT`] of |E_SA| (the first difference's rule, one run).
//!
//! Slow: `cas_parts`' `at_one_root_the_ci_rows_are_the_excitation` is its
//! fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_ci::strings::StringSet;
use fb_mcscf::nevpt2::cubic::cas_parts;
use fb_mcscf::orbital_pairs::Pairs;

use crate::common;

use common::fd;
use common::nevpt2_cubic::qd::point::Point;
use common::{kappa_of, rotated};

/// The roots' seeded share, and its seed (one a root past it).
const MIX: f64 = 0.3;
const ROOT_SEED: u64 = 69050;
/// κ_nr's and Z's seeds, and their scale over the packed pairs.
const KAPPA_SEED: u64 = 69053;
const Z_SEED: u64 = 69054;
const SCALE: f64 = 0.5;
/// The difference's step, bohr-free: t along e^{t M}.
const STEP: f64 = 1.0 / 1024.0;
/// One evaluation's rounding of E_SA, of its magnitude.
const UNIT: f64 = 1e-14;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The point's roots, each mixed with [`MIX`] of a seeded unit vector,
/// then orthonormalized in order.
fn seeded_roots(p: &Point) -> Vec<f64> {
    let nr = p.weights.len();
    let dim = p.roots.len() / nr;
    let mut out: Vec<Vec<f64>> = Vec::new();
    for r in 0..nr {
        let noise = fd::direction(ROOT_SEED + r as u64, dim);
        let mut v: Vec<f64> = (p.roots[r * dim..][..dim].iter())
            .zip(&noise)
            .map(|(c, n)| c + MIX * n)
            .collect();
        for c in &out {
            let along = dot(c, &v);
            v.iter_mut().zip(c).for_each(|(x, c)| *x -= along * c);
        }
        let norm = dot(&v, &v).sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
        out.push(v);
    }
    out.concat()
}

/// M = [κ, K(Z)], full and column-major.
fn commutator(kappa: &[f64], zk: &[f64], m: usize) -> Vec<f64> {
    (0..m * m)
        .map(|e| {
            let (p, q) = (e % m, e / m);
            (0..m)
                .map(|r| kappa[p + m * r] * zk[r + m * q] - zk[p + m * r] * kappa[r + m * q])
                .sum()
        })
        .collect()
}

#[test]
#[ignore = "tier 4: needs a GPU"]
#[allow(
    clippy::too_many_lines,
    reason = "the inputs, one plan, then the two checks"
)]
fn over_a_state_average_the_frame_is_the_difference_of_e_sa() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = std::time::Instant::now();
    let mut p = Point::unequal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    let w = &p.water;
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let n_ao = w.c.len() / m;
    let nr = p.weights.len();
    let pairs = Pairs::new(m, nc, a).expect("the pairs");
    let count = pairs.count();
    let sets = (
        StringSet::new(a, w.electrons.0).expect("the α strings"),
        StringSet::new(a, w.electrons.1).expect("the β strings"),
    );
    let roots = seeded_roots(&p);
    let lr = roots.len();
    let kappa = kappa_of(
        &pairs,
        m,
        &fd::direction(KAPPA_SEED, count)
            .iter()
            .map(|x| SCALE * x)
            .collect::<Vec<_>>(),
    );
    let z: Vec<f64> = (fd::direction(Z_SEED, count).iter())
        .map(|x| SCALE * x)
        .collect();
    let lambda = cas_parts::frame_multipliers(
        &pairs,
        (m, nc, a),
        &kappa,
        &z,
        (&roots, &p.weights, (&sets.0, &sets.1)),
    );
    let n_theta = nr * (nr - 1) / 2;
    assert_eq!(
        lambda.len(),
        count + lr + n_theta,
        "every pair rotates at the unequal weights"
    );
    println!(
        "λ_M: ‖pairs‖ {:.3e}, ‖CI‖ {:.3e}, Θ {:?}",
        dot(&lambda[..count], &lambda[..count]).sqrt(),
        dot(&lambda[count..count + lr], &lambda[count..count + lr]).sqrt(),
        &lambda[count + lr..]
    );

    // M whole, and its active block alone.
    let whole = commutator(&kappa, &kappa_of(&pairs, m, &z), m);
    let mut active = vec![0.0; m * m];
    for u in nc..nc + a {
        for t in nc..nc + a {
            active[t + m * u] = whole[t + m * u];
        }
    }

    // One plan: the tangent at (C₀, roots), then E_SA along each line.
    let mut at = vec![(w.c.clone(), roots.clone())];
    for line in [&active, &whole] {
        for s in [STEP, -STEP, 2.0 * STEP, -2.0 * STEP] {
            at.push((rotated(&w.c, n_ao, m, line, s), roots.clone()));
        }
    }
    // SC's state, its W and multipliers set to the check's: only the
    // contraction-free terms are read.
    let nr2 = nr * nr;
    let held = &mut p.qd[0];
    held.w = (0..nr2)
        .map(|e| {
            if e % nr == e / nr {
                p.weights[e % nr]
            } else {
                0.0
            }
        })
        .collect();
    held.z_o = lambda[..count].to_vec();
    held.z_c = lambda[count..count + lr].to_vec();
    held.theta = lambda[count + lr..].to_vec();
    held.zeta = vec![0.0; n_theta];
    held.zc = vec![0.0; m * m];
    let start = std::time::Instant::now();
    let terms = p.lagrangian(&p.qd[0], &vec![0.0; p.coordinates()], &at);
    println!(
        "{} evaluations in one plan: {:.1} s",
        at.len(),
        start.elapsed().as_secs_f64()
    );
    // QdTerms::all's order: L, e_cas, e_corr, orbital, ci, pairs, φ.
    let base = terms[0];
    let e_sa = base[1];
    let sigma = UNIT * e_sa.abs();
    let tangents = [base[4] + base[5], base[3] + base[4] + base[5]];
    for (k, (name, tangent)) in ["active block", "whole M"]
        .into_iter()
        .zip(tangents)
        .enumerate()
    {
        let e = |j: usize| terms[1 + 4 * k + j][1];
        // Two central rungs against the analytic tangent, not fd's three-rung ladder.
        let d1 = (e(0) - e(1)) / (2.0 * STEP);
        let d2 = (e(2) - e(3)) / (4.0 * STEP);
        let bar = 2.0 * (d1 - d2).abs() + sigma / STEP;
        let miss = (d1 - tangent).abs();
        println!(
            "{name}: D(h) {d1:+.12e}, D(2h) {d2:+.12e}, g_SA·λ_M {tangent:+.12e}; miss {miss:.2e}, \
             {:.3} of the bar {bar:.2e}",
            miss / bar
        );
        assert!(
            tangent.abs() > 10.0 * bar,
            "{name}: the tangent {tangent:e} is not resolved past its bar {bar:e}"
        );
        assert!(
            miss <= bar,
            "{name}: g_SA·λ_M {tangent:e} against the difference {d1:e}, off {miss:e}, past \
             {bar:e}"
        );
    }
}
