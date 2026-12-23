//! `linalg`'s wrappers, each against its defining identity at seeded random
//! inputs (#5522). The bar is 1e-12 relative: each residual over the norms
//! it is made of, so rounding (about n ε of a sum of n terms, n ≤ 60) sits
//! well under it.

use fb_dlpno_mp2::linalg::{
    cholesky_solve, eigh, eigh_generalized, inverse_sqrt, matmul, unpack_lower,
};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-12;
const SIZES: [usize; 3] = [1, 7, 60];

fn uniform(rng: &mut XorShiftRng, count: usize) -> Vec<f64> {
    (0..count).map(|_| rng.random_range(-1.0..1.0)).collect()
}

/// A symmetric `n × n` matrix of uniform entries in [-1, 1).
fn symmetric(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for j in 0..n {
        for i in j..n {
            let x = rng.random_range(-1.0..1.0);
            a[i + j * n] = x;
            a[j + i * n] = x;
        }
    }
    a
}

/// `Bᵀ B / n + 1/2`, B uniform: positive definite, eigenvalues in about
/// [0.5, 4.5].
fn positive_definite(rng: &mut XorShiftRng, n: usize) -> Vec<f64> {
    let b = uniform(rng, n * n);
    let mut s = naive(&b, (n, n), true, &b, (n, n), false);
    for (k, x) in s.iter_mut().enumerate() {
        *x /= n as f64;
        if k % (n + 1) == 0 {
            *x += 0.5;
        }
    }
    s
}

/// `op(A) op(B)` by the triple loop, the reference for `matmul`.
fn naive(
    a: &[f64],
    (ar, ac): (usize, usize),
    ta: bool,
    b: &[f64],
    (br, bc): (usize, usize),
    tb: bool,
) -> Vec<f64> {
    let (m, k) = if ta { (ac, ar) } else { (ar, ac) };
    let n = if tb { br } else { bc };
    let at = |i: usize, l: usize| if ta { a[l + i * ar] } else { a[i + l * ar] };
    let bt = |l: usize, j: usize| if tb { b[j + l * br] } else { b[l + j * br] };
    let mut out = vec![0.0; m * n];
    for j in 0..n {
        for i in 0..m {
            out[i + j * m] = (0..k).map(|l| at(i, l) * bt(l, j)).sum();
        }
    }
    out
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn difference(x: &[f64], y: &[f64]) -> Vec<f64> {
    x.iter().zip(y).map(|(a, b)| a - b).collect()
}

fn identity(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|k| if k % (n + 1) == 0 { 1.0 } else { 0.0 })
        .collect()
}

/// `x` with column `j` scaled by `d[j]`.
fn scale_columns(x: &[f64], rows: usize, d: &[f64]) -> Vec<f64> {
    x.iter().enumerate().map(|(k, v)| v * d[k / rows]).collect()
}

#[test]
fn eigh_diagonalizes_with_orthonormal_vectors() {
    let mut rng = XorShiftRng::seed_from_u64(5522);
    for n in SIZES {
        let a = symmetric(&mut rng, n);
        let (values, u) = eigh(&a, n).unwrap();
        assert!(values.windows(2).all(|w| w[0] <= w[1]), "ascending");
        let au = naive(&a, (n, n), false, &u, (n, n), false);
        let residual = norm(&difference(&au, &scale_columns(&u, n, &values))) / norm(&a);
        let utu = naive(&u, (n, n), true, &u, (n, n), false);
        let orthogonality = norm(&difference(&utu, &identity(n))) / (n as f64).sqrt();
        println!("eigh n {n:2}: residual {residual:.1e}, orthogonality {orthogonality:.1e}");
        assert!(residual <= BAR && orthogonality <= BAR);
    }
}

#[test]
fn eigh_generalized_solves_the_pencil_s_orthonormally() {
    let mut rng = XorShiftRng::seed_from_u64(5523);
    for n in SIZES {
        let a = symmetric(&mut rng, n);
        let s = positive_definite(&mut rng, n);
        let (values, c) = eigh_generalized(&a, &s, n).unwrap();
        assert!(values.windows(2).all(|w| w[0] <= w[1]), "ascending");
        let ac = naive(&a, (n, n), false, &c, (n, n), false);
        let sc = naive(&s, (n, n), false, &c, (n, n), false);
        let residual = norm(&difference(&ac, &scale_columns(&sc, n, &values)))
            / (norm(&a) + norm(&s) * values.iter().fold(0.0_f64, |m, v| m.max(v.abs())))
            / norm(&c);
        let ctsc = naive(&c, (n, n), true, &sc, (n, n), false);
        let orthonormality = norm(&difference(&ctsc, &identity(n))) / (n as f64).sqrt();
        println!(
            "eigh_generalized n {n:2}: residual {residual:.1e}, orthonormality {orthonormality:.1e}"
        );
        assert!(residual <= BAR && orthonormality <= BAR);
    }
}

#[test]
fn cholesky_solve_inverts_a_positive_definite_matrix() {
    let mut rng = XorShiftRng::seed_from_u64(5524);
    for n in SIZES {
        for nrhs in [1, 5] {
            let a = positive_definite(&mut rng, n);
            let b = uniform(&mut rng, n * nrhs);
            let x = cholesky_solve(&a, n, &b, nrhs).unwrap();
            let ax = naive(&a, (n, n), false, &x, (n, nrhs), false);
            let residual = norm(&difference(&ax, &b)) / (norm(&a) * norm(&x));
            println!("cholesky_solve n {n:2} nrhs {nrhs}: residual {residual:.1e}");
            assert!(residual <= BAR);
        }
    }
    // An indefinite matrix is an error, not a panic.
    assert!(cholesky_solve(&[1.0, 0.0, 0.0, -1.0], 2, &[1.0, 1.0], 1).is_err());
}

#[test]
fn inverse_sqrt_squares_to_the_inverse() {
    let mut rng = XorShiftRng::seed_from_u64(5525);
    for n in SIZES {
        let s = positive_definite(&mut rng, n);
        let x = inverse_sqrt(&s, n).unwrap();
        let xs = naive(&x, (n, n), false, &s, (n, n), false);
        let xsx = naive(&xs, (n, n), false, &x, (n, n), false);
        let error = norm(&difference(&xsx, &identity(n))) / (n as f64).sqrt();
        let xt = naive(&x, (n, n), true, &identity(n), (n, n), false);
        let asymmetry = norm(&difference(&x, &xt)) / norm(&x);
        println!("inverse_sqrt n {n:2}: X S X - 1 {error:.1e}, asymmetry {asymmetry:.1e}");
        assert!(error <= BAR && asymmetry <= BAR);
    }
    assert!(inverse_sqrt(&[1.0, 0.0, 0.0, -1.0], 2).is_err());
}

#[test]
fn matmul_is_the_triple_loop_for_every_transpose() {
    let mut rng = XorShiftRng::seed_from_u64(5526);
    let (m, k, n) = (13, 29, 7);
    for ta in [false, true] {
        for tb in [false, true] {
            let a_dims = if ta { (k, m) } else { (m, k) };
            let b_dims = if tb { (n, k) } else { (k, n) };
            let a = uniform(&mut rng, m * k);
            let b = uniform(&mut rng, k * n);
            let got = matmul(&a, a_dims, ta, &b, b_dims, tb);
            let want = naive(&a, a_dims, ta, &b, b_dims, tb);
            assert_eq!(got.len(), m * n);
            let error = norm(&difference(&got, &want)) / (norm(&a) * norm(&b));
            println!("matmul ta {ta:5} tb {tb:5}: {error:.1e}");
            assert!(error <= BAR);
        }
    }
}

#[test]
fn unpack_lower_mirrors_the_triangle() {
    // (0,0), (1,0), (1,1), (2,0), (2,1), (2,2).
    let full = unpack_lower(3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(full, [1.0, 2.0, 4.0, 2.0, 3.0, 5.0, 4.0, 5.0, 6.0]);
}
