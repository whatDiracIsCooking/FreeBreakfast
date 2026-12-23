//! `linalg` against its defining identities on seeded random matrices, to
//! 1e-12: rounding of products of O(1) entries at n = 40, the factored
//! matrix's condition number near 10.

use fb_dlpno_ccsd::linalg::{cholesky, matmul, par_matmul, solve_lower, transposed};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-12;

fn random(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    (0..n).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn max_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0, |m, (x, y)| f64::max(m, (x - y).abs()))
}

#[test]
fn the_factor_and_its_solves() {
    let n = 40;
    let mut rng = XorShiftRng::seed_from_u64(5731);
    let x = random(&mut rng, n * n);
    let mut a = matmul(&x, (n, n), false, &x, (n, n), true);
    (0..n).for_each(|i| a[i + n * i] += n as f64);
    let l = cholesky(&a, n).unwrap();
    assert!((0..n).all(|j| (0..j).all(|i| l[i + j * n] == 0.0)));
    let llt = matmul(&l, (n, n), false, &l, (n, n), true);
    assert!(max_difference(&llt, &a) < BAR * n as f64);
    let b = random(&mut rng, n * 7);
    for transpose in [false, true] {
        let mut y = b.clone();
        solve_lower(&l, n, transpose, &mut y);
        let back = matmul(&l, (n, n), transpose, &y, (n, 7), false);
        assert!(max_difference(&back, &b) < BAR, "transpose {transpose}");
    }
}

#[test]
fn an_indefinite_matrix_is_an_error() {
    assert!(cholesky(&[1.0, 2.0, 2.0, 1.0], 2).is_err());
}

#[test]
fn the_split_product_is_the_product() {
    let mut rng = XorShiftRng::seed_from_u64(5732);
    for (m, k, n) in [(13, 9, 31), (5, 4, 1), (3, 2, 0), (4, 0, 6)] {
        let (a, b) = (random(&mut rng, m * k), random(&mut rng, k * n));
        let want = matmul(&a, (m, k), false, &b, (k, n), false);
        assert!(max_difference(&par_matmul(&a, (m, k), false, &b, (k, n)), &want) < BAR);
        let a_t = transposed(&a, (m, k));
        assert!(max_difference(&par_matmul(&a_t, (k, m), true, &b, (k, n)), &want) < BAR);
    }
}
