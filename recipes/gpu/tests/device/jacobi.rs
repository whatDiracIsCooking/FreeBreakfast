//! `fb_recipes::jacobi` on GPU 0 (tier 4): the eigenpairs of a symmetric
//! matrix against Jacobi's rounding bound.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use crate::common;

use common::{device, gpu0, host, ledger};
use fb_core::testing::Seeded;
use fb_recipes::{JACOBI_MAX_ORDER, jacobi};

/// `jacobi`'s eigenpairs of a symmetric matrix with entries of order one,
/// at orders 1, 24 and the kernel's largest, against Jacobi's rounding
/// error: each rotation is accurate to ε and a converged run applies O(n)
/// of them to an element, so the backward error is a small multiple of
/// `n ε ‖A‖`. Every pair's residual `‖A v − λ v‖₂` is within
/// `16 n ε ‖A‖_F`, `VᵀV` within `16 n ε` of the identity, and the
/// eigenvalues ascend. The leading dimensions are past n: the rows of `a`
/// between are NaN, which the kernel must not read, and those of the
/// vectors a sentinel it must not write.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn jacobi_diagonalizes_a_symmetric_matrix() {
    const SENTINEL: f64 = 7.0;
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    for n in [1, 24, JACOBI_MAX_ORDER] {
        let (lda, ldv) = (n + 3, n + 1);
        let mut state = Seeded::splitmix64(2519 + n as u64);
        let mut a = vec![f64::NAN; lda * n];
        for j in 0..n {
            for i in 0..=j {
                let x = state.next_f64();
                a[i + j * lda] = x;
                a[j + i * lda] = x;
            }
        }
        let matrix = device(&budget, held.stream(), &a);
        let mut values = budget.device::<f64>(0, n);
        let mut vectors = device(&budget, held.stream(), &vec![SENTINEL; ldv * n]);
        let (ni, la, lv) = (n as i32, lda as i32, ldv as i32);
        jacobi(&held, ni, &matrix, la, &mut values, &mut vectors, lv).unwrap();
        let values = host(&budget, held.stream(), &values, n);
        let v = host(&budget, held.stream(), &vectors, ldv * n);

        assert!(
            values.windows(2).all(|w| w[0] <= w[1]),
            "n = {n}: the eigenvalues do not ascend: {values:?}"
        );
        let kept = (0..n).all(|j| (n..ldv).all(|i| v[i + j * ldv] == SENTINEL));
        assert!(kept, "n = {n}: a row of the vectors past n was written");

        let bar = 16.0 * n as f64 * f64::EPSILON;
        let norm = (0..n)
            .flat_map(|j| (0..n).map(move |i| i + j * lda))
            .map(|ix| a[ix] * a[ix])
            .sum::<f64>()
            .sqrt();
        let residual = (0..n)
            .map(|k| {
                let square: f64 = (0..n)
                    .map(|i| {
                        let av: f64 = (0..n).map(|j| a[i + j * lda] * v[j + k * ldv]).sum();
                        (av - values[k] * v[i + k * ldv]).powi(2)
                    })
                    .sum();
                square.sqrt()
            })
            .fold(0.0, f64::max);
        let overlap = (0..n)
            .flat_map(|p| (0..n).map(move |q| (p, q)))
            .map(|(p, q)| {
                let dot: f64 = (0..n).map(|i| v[i + p * ldv] * v[i + q * ldv]).sum();
                (dot - f64::from(u8::from(p == q))).abs()
            })
            .fold(0.0, f64::max);
        println!(
            "n = {n}: residual {:.3} of its bar, orthonormality {:.3} of its bar",
            residual / (bar * norm),
            overlap / bar
        );
        assert!(
            residual <= bar * norm,
            "n = {n}: a residual of {residual:e} past {:e}",
            bar * norm
        );
        assert!(
            overlap <= bar,
            "n = {n}: VᵀV is {overlap:e} from the identity, past {bar:e}"
        );
    }
}
