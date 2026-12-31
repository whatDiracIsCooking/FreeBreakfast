//! XDW's weights ω (`caspt2::xdw::weights`; `docs/caspt2.md`, "The
//! multistate forms") at seeded H_ĨĨ on the host, no device: one to five
//! states spread over about a hartree, along a ladder of ζ from 0 to ∞.
//!
//! - Each row sums to 1 within 1e-14: n ≤ 5 terms in [0, 1] divided by
//!   their sum, a few ε.
//! - At ζ = 0 each row is the equal average 1/n, exactly: every term is 1.
//! - Each row's distance from the identity, 1 − ω_II, never grows along
//!   the ladder (every off-diagonal term falls, the own term stays 1), and
//!   at ζ = ∞, RMS, ω is the identity exactly.
//! - ω's adjoint (`weights_adjoint`; `docs/caspt2_gradient.md`, "XDW and
//!   RMS") at a seeded ω̄ and gaps of about a tenth of a hartree is the
//!   five-point difference of ⟨ω̄, ω(H)⟩ within 1e-8 of its largest element:
//!   ω varies over 1/√(2ζ) ≥ 0.1, so a step of 2e-4 truncates at about
//!   (2e-3)⁴ and rounds at 1e-12. Its elements sum to 0 within 1e-13 of 2 ζ
//!   Σ |d_IJ ω̄_IJ|, and RMS's are 0.

#![expect(clippy::disallowed_macros, reason = "a test's own small host arrays")]

use fb_core::stencil::FIRST_5;
use fb_core::testing::{Seeded, max_abs_diff};
use fb_mrpt::caspt2::xdw::{weights, weights_adjoint};

/// The rows' sums against 1.
const ROWS: f64 = 1e-14;
/// Seeded draws of H_ĨĨ.
const DRAWS: u64 = 64;
/// ζ, Eh⁻², ascending to RMS's.
const LADDER: [f64; 8] = [0.0, 0.5, 5.0, 50.0, 500.0, 5e4, 5e8, f64::INFINITY];

#[test]
fn rows_sum_to_one_and_reach_the_identity() {
    for draw in 0..DRAWS {
        let n = 1 + (draw % 5) as usize;
        let h: Vec<f64> = Seeded::splitmix64(4716 + draw)
            .uniform(n)
            .iter()
            .map(|x| x - 76.0)
            .collect();
        let mut last = vec![f64::INFINITY; n];
        for zeta in LADDER {
            let w = weights(&h, zeta);
            assert_eq!(w.len(), n * n);
            for i in 0..n {
                let row = &w[i * n..(i + 1) * n];
                let sum: f64 = row.iter().sum();
                assert!(
                    (sum - 1.0).abs() <= ROWS,
                    "draw {draw}, ζ = {zeta}: row {i} sums to {sum}"
                );
                if zeta == 0.0 {
                    assert!(row.iter().all(|&x| x == 1.0 / n as f64), "ζ = 0: {row:?}");
                }
                let off = 1.0 - row[i];
                assert!(
                    off <= last[i],
                    "draw {draw}, ζ = {zeta}: row {i} moved away from the identity, {off:e} \
                     after {:e}",
                    last[i]
                );
                last[i] = off;
            }
            if zeta.is_infinite() {
                let identity = (0..n * n).all(|ij| w[ij] == f64::from(u8::from(ij / n == ij % n)));
                assert!(identity, "draw {draw}: RMS's ω is not the identity: {w:?}");
            }
        }
    }
}

#[test]
fn the_weights_bar_is_the_difference_and_sums_to_zero() {
    const STEP: f64 = 2e-4;
    let mut worst = 0.0_f64;
    for draw in 0..DRAWS {
        let n = 2 + (draw % 4) as usize;
        let mut seeded = Seeded::splitmix64(7256 + draw);
        let h: Vec<f64> = seeded.uniform(n).iter().map(|x| 0.2 * x - 76.0).collect();
        let bar = seeded.uniform(n * n);
        for zeta in [0.0, 5.0, 50.0] {
            let got = weights_adjoint(&h, zeta, &bar);
            let want: Vec<f64> = (0..n)
                .map(|i| {
                    let along = FIRST_5.accumulate(STEP, |k| {
                        let mut at = h.clone();
                        at[i] += f64::from(k) * STEP;
                        let w = weights(&at, zeta);
                        [w.iter().zip(&bar).map(|(w, b)| w * b).sum::<f64>()]
                    });
                    along[0]
                })
                .collect();
            if zeta == 0.0 {
                assert_eq!(got, vec![0.0; n], "ω is constant in H at ζ = 0");
                continue;
            }
            let largest = got.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let miss = max_abs_diff(&got, &want) / largest;
            worst = worst.max(miss);
            assert!(miss <= 1e-8, "{n} states at ζ = {zeta}: off by {miss:e}");
            let size: f64 = (0..n * n)
                .map(|ij| 2.0 * zeta * ((h[ij / n] - h[ij % n]) * bar[ij]).abs())
                .sum();
            let sum: f64 = got.iter().sum();
            assert!(sum.abs() <= 1e-13 * size, "{n} states: Σ H̄ = {sum:e}");
        }
        let rms = weights_adjoint(&h, f64::INFINITY, &bar);
        assert_eq!(rms, vec![0.0; n], "RMS's ω is constant");
    }
    println!("ω's bar off the difference by {worst:.1e} at most");
}
