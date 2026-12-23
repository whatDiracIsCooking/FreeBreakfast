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

#![allow(clippy::disallowed_macros, reason = "a test's own small host arrays")]

use fb_mcscf::caspt2::xdw::weights;

/// The rows' sums against 1.
const ROWS: f64 = 1e-14;
/// Seeded draws of H_ĨĨ.
const DRAWS: u64 = 64;
/// ζ, Eh⁻², ascending to RMS's.
const LADDER: [f64; 8] = [0.0, 0.5, 5.0, 50.0, 500.0, 5e4, 5e8, f64::INFINITY];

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
            2.0 * ((z >> 11) as f64 / (1_u64 << 53) as f64) - 1.0
        })
        .collect()
}

#[test]
fn rows_sum_to_one_and_reach_the_identity() {
    for draw in 0..DRAWS {
        let n = 1 + (draw % 5) as usize;
        let h: Vec<f64> = seeded(4716 + draw, n).iter().map(|x| x - 76.0).collect();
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
