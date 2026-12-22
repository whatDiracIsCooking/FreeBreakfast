//! The dynamic weights' third derivatives and their jets along a path
//! (`fb_mcscf::dynamic_weights`): W‴ against the central difference of
//! W″, and the jets against the mixed central differences of the weights
//! along a path whose energies are polynomials in its three parameters,
//! at seeded random energies, two and three roots, β = 3 and 10 Eh⁻¹.
//!
//! **The ladder.** Each check takes the difference at three steps,
//! h = c/β with c = 0.02, 0.01 and 0.005: the weights are functions of
//! x = β (E − E_0), so each derivative of order n is βⁿ times one of x, and
//! the steps are alike in x at either β. A central difference's error is
//! A h² + B h⁴ + …, so the largest miss over a case quarters as h halves:
//! each of the two ratios lies in [3.9, 4.1] (B h² / A, the next term's
//! share, is ~1e-4 at c = 0.02, and a wrong analytic value by δ moves the
//! finest ratio by about 3 δ over the finest miss). Then Richardson's
//! R(h, h/2) = (4 D(h/2) − D(h)) / 3, its error −B h⁴ / 4, sixteenfold at
//! the coarser pair: the finer's miss is 1/15 of max |R₀₁ − R₁₂|, and is
//! held to a fifth of it, plus a floor for the rounding: each of the 2ⁿ
//! values an n-th order stencil sums rounds at a few ε of the differenced
//! quantity's size m, so the stencil at h rounds at about 2 ε m / hⁿ, and R
//! by 5/3 of that; the floor is 10 ε m / hⁿ at the finest h.
//!
//! **The energies.** The least root at a seeded place, the others above
//! it by (0.2 + 1.5 |u|)/β, u seeded in [−1, 1): no step reaches a tie
//! (each moves an energy by under 4 c/β = 0.08/β), where the least root,
//! and so the weights' form, changes.
//!
//! Not gated (implied: the differences): each order's sum over the roots
//! is 0, and W‴'s symmetry in its energy indices.

#![allow(clippy::disallowed_macros, reason = "a test's own small host arrays")]

use fb_mcscf::dynamic_weights::{DynamicWeights, Jet};

/// The ladder's steps in x = β (E − E_0).
const STEPS: [f64; 3] = [0.02, 0.01, 0.005];

/// splitmix64's stream from `seed`, uniform in [-1, 1).
fn seeded(seed: u64, n: usize) -> Vec<f64> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            2.0 * (z >> 11) as f64 / (1_u64 << 53) as f64 - 1.0
        })
        .collect()
}

/// `n` roots' energies from `seed` at β, hartree, the least at a seeded
/// place and the rest at least 0.2/β above it.
fn energies(seed: u64, n: usize, beta: f64) -> Vec<f64> {
    let u = seeded(seed, n + 1);
    let least = ((u[n] + 1.0) / 2.0 * n as f64) as usize % n;
    (0..n)
        .map(|r| {
            if r == least {
                -1.0
            } else {
                -1.0 + (0.2 + 1.5 * u[r].abs()) / beta
            }
        })
        .collect()
}

/// The largest |a|.
fn largest(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// The largest |a − b|.
fn missed(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// The ladder's verdict on `analytic` against `difference(h)` at each of
/// `STEPS` over β: both ratios of the misses in [3.9, 4.1], and the finer
/// Richardson value's miss within a fifth of the two values' difference
/// plus the rounding floor of an `order`-th stencil over a quantity of size
/// `size`.
fn ladder(
    what: &str,
    beta: f64,
    analytic: &[f64],
    (order, size): (i32, f64),
    difference: impl Fn(f64) -> Vec<f64>,
) {
    let d: Vec<Vec<f64>> = STEPS.iter().map(|c| difference(c / beta)).collect();
    let misses: Vec<f64> = d.iter().map(|d| missed(d, analytic)).collect();
    for pair in misses.windows(2) {
        let ratio = pair[0] / pair[1];
        assert!(
            (3.9..=4.1).contains(&ratio),
            "{what}: the misses {misses:?} do not quarter ({ratio})"
        );
    }
    let richardson = |fine: &[f64], coarse: &[f64]| -> Vec<f64> {
        fine.iter()
            .zip(coarse)
            .map(|(f, c)| (4.0 * f - c) / 3.0)
            .collect()
    };
    let (coarse, fine) = (richardson(&d[1], &d[0]), richardson(&d[2], &d[1]));
    let got = missed(&fine, analytic);
    let floor = 10.0 * f64::EPSILON * size / (STEPS[2] / beta).powi(order);
    let bar = 0.2 * missed(&coarse, &fine) + floor;
    assert!(
        got <= bar,
        "{what}: Richardson misses by {got:e}, over {bar:e}"
    );
}

/// The cases: two and three roots at β = 3 and 10, three seeds each.
fn cases() -> Vec<(f64, Vec<f64>, u64)> {
    let mut out = Vec::new();
    for beta in [3.0, 10.0] {
        for n in [2, 3] {
            for seed in [1, 2, 3] {
                let seed = seed + 10 * n as u64;
                out.push((beta, energies(seed, n, beta), seed));
            }
        }
    }
    out
}

/// W‴ against the central difference of W″ in each energy on the ladder.
#[test]
fn the_third_derivative_matches_the_difference_of_the_hessian() {
    for (beta, e, _) in cases() {
        let n = e.len();
        let dw = DynamicWeights::new(beta).unwrap();
        let w3 = dw.third(&e);
        assert_eq!(w3.len(), n.pow(4));
        let size = largest(&dw.hessian(&e));
        ladder(
            &format!("W‴ at β {beta} {e:?}"),
            beta,
            &w3,
            (1, size),
            |h| {
                let mut d = Vec::new();
                for u in 0..n {
                    let (mut plus, mut minus) = (e.clone(), e.clone());
                    plus[u] += h;
                    minus[u] -= h;
                    let (plus, minus) = (dw.hessian(&plus), dw.hessian(&minus));
                    d.extend(plus.iter().zip(&minus).map(|(p, m)| (p - m) / (2.0 * h)));
                }
                d
            },
        );
    }
}

/// The jets against the mixed central differences of the weights along
/// the path E_s(a) = E_s + Σ_i a_i E_s^i + Σ_{i<j} a_i a_j E_s^ij plus
/// a_x a_y a_z E_s^xyz, whose derivatives at a = 0 are the seeded scalars,
/// on the ladder.
#[test]
fn the_jets_match_the_differences_of_the_weights_along_a_path() {
    for (beta, e, seed) in cases() {
        let n = e.len();
        let dw = DynamicWeights::new(beta).unwrap();
        let s = seeded(100 + seed, 7 * n);
        let part = |k: usize| &s[k * n..(k + 1) * n];
        let scalars = Jet {
            x: part(0),
            y: part(1),
            z: part(2),
            xy: part(3),
            xz: part(4),
            yz: part(5),
            xyz: part(6),
        };
        let at = |a: [f64; 3]| -> Vec<f64> {
            let moved: Vec<f64> = (0..n)
                .map(|r| {
                    e[r] + a[0] * scalars.x[r]
                        + a[1] * scalars.y[r]
                        + a[2] * scalars.z[r]
                        + a[0] * a[1] * scalars.xy[r]
                        + a[0] * a[2] * scalars.xz[r]
                        + a[1] * a[2] * scalars.yz[r]
                        + a[0] * a[1] * a[2] * scalars.xyz[r]
                })
                .collect();
            dw.weights(&moved)
        };
        // The central difference over the directions `on`, h along each.
        let stencil = |on: &[usize], h: f64| -> Vec<f64> {
            let mut sum = vec![0.0; n];
            for signs in 0..1_usize << on.len() {
                let mut a = [0.0; 3];
                let mut sign = 1.0;
                for (bit, &i) in on.iter().enumerate() {
                    let up = signs >> bit & 1 == 0;
                    a[i] = if up { h } else { -h };
                    sign *= if up { 1.0 } else { -1.0 };
                }
                for (total, w) in sum.iter_mut().zip(at(a)) {
                    *total += sign * w;
                }
            }
            let scale = (2.0 * h).powi(on.len() as i32);
            sum.into_iter().map(|x| x / scale).collect()
        };
        let jet = dw.jet(&e, &scalars);
        for (name, on, analytic) in [
            ("x", &[0][..], &jet.x),
            ("y", &[1], &jet.y),
            ("z", &[2], &jet.z),
            ("xy", &[0, 1], &jet.xy),
            ("xz", &[0, 2], &jet.xz),
            ("yz", &[1, 2], &jet.yz),
            ("xyz", &[0, 1, 2], &jet.xyz),
        ] {
            let what = format!("w^{name} at β {beta} {e:?}");
            let order = on.len() as i32;
            ladder(&what, beta, analytic, (order, 1.0), |h| stencil(on, h));
        }
    }
}
