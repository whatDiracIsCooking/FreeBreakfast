//! U's adjoint (`caspt2::xms_adjoint::rotation_adjoint`;
//! `docs/caspt2_gradient.md`, "XMS") on the host, no device: two to five
//! states at a seeded model Fock whose eigenvalues lie 0.4 to 1.6 apart.
//!
//! - ⟨F̄, dF⟩ is the five-point difference of ⟨Ū, U⟩ along a seeded dF
//!   within 1e-7 of it (the page's "The bars"): at a step of 2e-4 the
//!   truncation is under 1e-9, the rounding under 1e-11.
//! - At Ū = U T̃, a coupling's seed, F̄ is U (T̃ ∘ G) Uᵀ, and at any Ū its
//!   trace is 0, each within 1e-13 of the terms' size: n³ ≤ 125 products
//!   at ε, with Jacobi's own ε n in UᵀU.
//! - One state's U is 1 whatever F is: its F̄ is 0.
//! - A pair of eigenvalues `rotation` refuses is refused with its error.

use fb_core::error_handling::ErrorKind;
use fb_core::stencil::FIRST_5;
use fb_core::testing::{Seeded, max_abs_diff};
use fb_mrpt::caspt2::rotation;
use fb_mrpt::caspt2::xms_adjoint::rotation_adjoint;

/// U's adjoint against the difference.
const DIFFERENCE: f64 = 1e-7;
/// F̄'s closed form and its trace.
const ROUNDING: f64 = 1e-13;
/// Seeded draws, two to five states in turn.
const DRAWS: u64 = 40;

/// `a · b`, every element.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
fn the_rotations_bar_is_the_difference_and_a_couplings_closed_form() {
    let mut worst = 0.0_f64;
    for draw in 0..DRAWS {
        let n = 2 + (draw % 4) as usize;
        let mut seeded = Seeded::splitmix64(7251 + draw);
        let (q, off) = (seeded.orthogonal(n), seeded.uniform(n));
        let f: Vec<f64> = (0..n * n)
            .map(|ij| {
                let (i, j) = (ij / n, ij % n);
                (0..n)
                    .map(|k| q[i + n * k] * (k as f64 + 0.3 * off[k]) * q[j + n * k])
                    .sum()
            })
            .collect();
        let (df, u_bar) = (seeded.symmetric(n), seeded.uniform(n * n));
        let turned = seeded.antisymmetric(n);
        let (values, u) = rotation(&f, n).unwrap();
        // U T̃ for a coupling's.
        let coupling: Vec<f64> = (0..n * n)
            .map(|ji| {
                (0..n)
                    .map(|k| u[ji / n * n + k] * turned[k * n + ji % n])
                    .sum()
            })
            .collect();
        for seed in [&u_bar, &coupling] {
            let bar = rotation_adjoint(&values, &u, seed).unwrap();
            let size = bar.iter().fold(1.0_f64, |m, x| m.max(x.abs()));
            let trace: f64 = (0..n).map(|k| bar[k * (n + 1)]).sum();
            assert!(
                trace.abs() <= ROUNDING * size,
                "draw {draw}: a trace of {trace:e}"
            );
            let h = 2e-4;
            let moved = FIRST_5.accumulate(h, |k| {
                let t = f64::from(k) * h;
                let at: Vec<f64> = f.iter().zip(&df).map(|(f, d)| f + t * d).collect();
                [dot(seed, &rotation(&at, n).unwrap().1)]
            })[0];
            let along = dot(&bar, &df);
            let miss = (along - moved).abs();
            worst = worst.max(miss / moved.abs());
            assert!(
                miss <= DIFFERENCE * moved.abs(),
                "draw {draw}, {n} states: {along:e} against {moved:e}"
            );
        }
        let closed: Vec<f64> = (0..n * n)
            .map(|kl| {
                let (k, l) = (kl / n, kl % n);
                (0..n * n)
                    .filter(|ij| ij / n != ij % n)
                    .map(|ij| {
                        let (i, j) = (ij / n, ij % n);
                        u[k * n + i] * turned[ij] / (values[j] - values[i]) * u[l * n + j]
                    })
                    .sum()
            })
            .collect();
        let bar = rotation_adjoint(&values, &u, &coupling).unwrap();
        let size = closed.iter().fold(1.0_f64, |m, x| m.max(x.abs()));
        let miss = max_abs_diff(&bar, &closed);
        assert!(
            miss <= ROUNDING * size,
            "draw {draw}: off the closed form by {miss:e}"
        );
    }
    assert_eq!(rotation_adjoint(&[0.7], &[1.0], &[0.3]).unwrap(), [0.0]);
    println!("U's adjoint: {worst:.1e} relative at worst");
}

#[test]
fn a_degenerate_pair_is_refused_as_the_rotation_refuses_it() {
    // Three states, the upper two within 100 ε n of the largest.
    let values = [-1.0, 2.0, 2.0 + 4e-14];
    let f = [
        values[0], 0.0, 0.0, 0.0, values[1], 0.0, 0.0, 0.0, values[2],
    ];
    let forward = rotation(&f, 3).unwrap_err();
    let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let backward = rotation_adjoint(&values, &identity, &[0.1; 9]).unwrap_err();
    assert_eq!(backward.kind, ErrorKind::Numerical);
    assert_eq!(backward.to_string(), forward.to_string());
}
