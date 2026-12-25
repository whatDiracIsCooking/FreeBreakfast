//! `fb_recipes::axpby`, `axpy` over an `f64` `x`, `dot` and `column_dots`
//! on GPU 0 (tier 4), against the host on seeded vectors: the folds bit
//! for bit, since each element is the same one or two roundings on both
//! sides, and the dots within their rounding bound.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use crate::common;

use common::{device, gpu0, host, ledger};
use fb_core::testing::Seeded;
use fb_recipes::{axpby, axpy, column_dots, dot};

/// One block of the launches: four warps of the widest warp, 64 lanes.
const BLOCK: usize = 4 * 64;

/// The launches' grid-axis cap, `kMaxBlocks`, past which they stride.
const MAX_BLOCKS: usize = 65_535;

/// The unit roundoff of `f64`.
const U: f64 = f64::EPSILON / 2.0;

/// `n` seeded values spread over eight decades, so a product and a sum
/// round.
fn spread(n: usize, state: &mut Seeded) -> Vec<f64> {
    (0..n)
        .map(|_| state.next_f64() * 10f64.powf(4.0 * state.next_f64()))
        .collect()
}

/// `Σ a_i b_i` and `Σ |a_i b_i|`, the sum compensated: each product split
/// exactly by an fma and every term added by Neumaier's two-sum, so its
/// own error is a few `u |Σ|`, far under the bar it judges.
fn reference(a: &[f64], b: &[f64]) -> (f64, f64) {
    let (mut sum, mut carry, mut magnitude) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let p = x * y;
        magnitude += p.abs();
        for term in [p, x.mul_add(y, -p)] {
            let t = sum + term;
            carry += if sum.abs() >= term.abs() {
                (sum - t) + term
            } else {
                (term - t) + sum
            };
            sum = t;
        }
    }
    (sum + carry, magnitude)
}

/// The bar on a dot of length `n` (Higham, *Accuracy and Stability of
/// Numerical Algorithms*, 2nd ed., §3.1): any order of summation is within
/// `γ_n Σ |x_i y_i|`, `n u` to first order, of the exact sum.
fn dot_bar(n: usize, magnitude: f64) -> f64 {
    n as f64 * U * magnitude
}

/// `axpby` over an `f64` `x` past one block is the host's
/// `alpha.mul_add(x, beta * y)` bit for bit at a general `beta`, the
/// fma's at a `beta` of 1 through `axpy`, and `alpha x` alone at a `beta`
/// of 0, where a NaN `y` does not survive.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn axpby_f64_is_the_hosts_rounding_for_every_element() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let mut state = Seeded::splitmix64(23);
    let len = 512 * BLOCK + 3;
    let x = spread(len, &mut state);
    let y = spread(len, &mut state);
    let alpha = std::f64::consts::FRAC_1_SQRT_2;
    let src = device(&budget, held.stream(), &x);
    for beta in [-0.75, 1.0] {
        let mut dst = device(&budget, held.stream(), &y);
        if beta == 1.0 {
            axpy(&held, alpha, &src, &mut dst).unwrap();
        } else {
            axpby(&held, alpha, &src, beta, &mut dst).unwrap();
        }
        let got = host(&budget, held.stream(), &dst, len);
        for (i, ((&xi, &yi), &g)) in x.iter().zip(&y).zip(&got).enumerate() {
            let want = alpha.mul_add(xi, beta * yi);
            assert_eq!(
                g.to_bits(),
                want.to_bits(),
                "beta {beta}, element {i}: {g:e} against {want:e}"
            );
        }
    }
    let mut dst = device(&budget, held.stream(), &vec![f64::NAN; len]);
    axpby(&held, alpha, &src, 0.0, &mut dst).unwrap();
    let got = host(&budget, held.stream(), &dst, len);
    for (i, (&xi, &g)) in x.iter().zip(&got).enumerate() {
        assert_eq!(g.to_bits(), (alpha * xi).to_bits(), "beta 0, element {i}");
    }
}

/// `axpby` over an `f32` `x` longer than the grid's cap times a block
/// strides the rest, and every element is still the host's
/// `alpha.mul_add(f64::from(x), beta * y)`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn axpby_f32_strides_past_the_grid() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let len = MAX_BLOCKS * BLOCK + 1001;
    // Cheap values, distinct along the array, so a missed or doubled
    // element shows: the grid's turns are what this case checks.
    let x: Vec<f32> = (0..len).map(|i| (i % 4093) as f32 * 0.37 - 700.0).collect();
    let y: Vec<f64> = (0..len).map(|i| (i % 3001) as f64 * 1.3e-3).collect();
    let (alpha, beta) = (-1.25, 0.5);
    let src = device(&budget, held.stream(), &x);
    let mut dst = device(&budget, held.stream(), &y);
    axpby(&held, alpha, &src, beta, &mut dst).unwrap();
    let got = host(&budget, held.stream(), &dst, len);
    for (i, ((&xi, &yi), &g)) in x.iter().zip(&y).zip(&got).enumerate() {
        let want = alpha.mul_add(f64::from(xi), beta * yi);
        assert_eq!(
            g.to_bits(),
            want.to_bits(),
            "element {i}: {g:e} against {want:e}"
        );
    }
}

/// `dot` of one column many blocks long, of `x` with `y` and of `x` with
/// itself through one buffer, each within `n u Σ |x_i y_i|` of the
/// compensated host sum.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn dot_is_the_hosts_sum_within_its_bound() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let mut state = Seeded::splitmix64(29);
    let n = 1024 * BLOCK + 5;
    let x = spread(n, &mut state);
    let y = spread(n, &mut state);
    let (dx, dy) = (
        device(&budget, held.stream(), &x),
        device(&budget, held.stream(), &y),
    );
    let mut slot = device(&budget, held.stream(), &[f64::NAN]);
    for (name, other, d_other) in [("x · y", &y, &dy), ("x · x", &x, &dx)] {
        dot(&held, &dx, d_other, &mut slot).unwrap();
        let got = host(&budget, held.stream(), &slot, 1)[0];
        let (want, magnitude) = reference(&x, other);
        let bar = dot_bar(n, magnitude);
        assert!(
            (got - want).abs() <= bar,
            "{name}: {got:e} against {want:e}, off {:e} past {bar:e}",
            (got - want).abs()
        );
    }
}

/// `column_dots` over columns past one block, and over more columns than
/// the grid's cap, which strides the rest, each column within its own
/// `n u Σ |x_i y_i|` of the compensated host sum; a column of order 0
/// writes a zero over the slot's NaN.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn column_dots_are_the_hosts_sums_within_their_bound() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let mut state = Seeded::splitmix64(31);
    for (n, m) in [(4 * BLOCK + 7, 5), (3, MAX_BLOCKS + 9)] {
        let x = spread(n * m, &mut state);
        let y = spread(n * m, &mut state);
        let (dx, dy) = (
            device(&budget, held.stream(), &x),
            device(&budget, held.stream(), &y),
        );
        let mut into = device(&budget, held.stream(), &vec![f64::NAN; m]);
        column_dots(&held, n, &dx, &dy, &mut into).unwrap();
        let got = host(&budget, held.stream(), &into, m);
        for (j, &g) in got.iter().enumerate() {
            let (want, magnitude) = reference(&x[j * n..][..n], &y[j * n..][..n]);
            let bar = dot_bar(n, magnitude);
            assert!(
                (g - want).abs() <= bar,
                "order {n}, column {j}: {g:e} against {want:e}, off {:e} past {bar:e}",
                (g - want).abs()
            );
        }
    }
    let empty = device(&budget, held.stream(), &[0.0f64; 0]);
    let mut zeros = device(&budget, held.stream(), &[f64::NAN; 3]);
    column_dots(&held, 0, &empty, &empty, &mut zeros).unwrap();
    let got = host(&budget, held.stream(), &zeros, 3);
    assert!(got.iter().all(|&g| g == 0.0), "order 0: {got:?}");
}
