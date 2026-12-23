//! [`super`]'s checks on seeded random matrices: the generalized
//! eigenproblem's residual and S-orthonormality at n = 50 (#5447's bar),
//! and the identities each other wrapper must keep; `experimental/
//! relativistic`'s, with the Cholesky pair's added.

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::{
    cholesky, eigh, eigh_generalized, inverse_sqrt, solve_lower, solve_lower_transpose, sqrt,
    unpack_lower,
};

const N: usize = 50;

/// A symmetric `n × n` matrix of uniform entries in [-1, 1).
fn symmetric(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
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

/// A positive-definite `n × n` matrix, `Bᵀ B / n + 1/2`, B uniform: its
/// eigenvalues lie in about [0.5, 4.5], so it is well conditioned, as an
/// AO overlap after canonical orthogonalization is not, but the bar is the
/// solver's.
fn positive_definite(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    let b: Vec<f64> = (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect();
    let mut s = product(&b, &b, n, true);
    for (k, x) in s.iter_mut().enumerate() {
        *x /= n as f64;
        if k % (n + 1) == 0 {
            *x += 0.5;
        }
    }
    s
}

/// `xᵀ y` (if `transpose_x`) or `x y`, column-major `n × n`.
fn product(x: &[f64], y: &[f64], n: usize, transpose_x: bool) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            out[i + j * n] = (0..n)
                .map(|k| {
                    let xik = if transpose_x {
                        x[k + i * n]
                    } else {
                        x[i + k * n]
                    };
                    xik * y[k + j * n]
                })
                .sum();
        }
    }
    out
}

fn frobenius(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// `‖x − 1‖_F`.
fn distance_from_identity(x: &[f64], n: usize) -> f64 {
    let mut d = x.to_vec();
    for i in 0..n {
        d[i + i * n] -= 1.0;
    }
    frobenius(&d)
}

#[test]
fn eigh_generalized_meets_the_bar_at_n_50() {
    let mut rng = ChaCha8Rng::seed_from_u64(5657);
    let a = symmetric(&mut rng, N);
    let s = positive_definite(&mut rng, N);
    let (values, c) = eigh_generalized(&a, &s, N).unwrap();
    assert!(values.windows(2).all(|w| w[0] <= w[1]), "ascending");

    // ‖A C − S C ε‖_F ≤ 1e-12 ‖A‖_F.
    let ac = product(&a, &c, N, false);
    let mut residual = product(&s, &c, N, false);
    for (j, &e) in values.iter().enumerate() {
        for i in 0..N {
            residual[i + j * N] = ac[i + j * N] - e * residual[i + j * N];
        }
    }
    let residual = frobenius(&residual) / frobenius(&a);
    // ‖Cᵀ S C − 1‖_F ≤ 1e-12.
    let orthonormality =
        distance_from_identity(&product(&c, &product(&s, &c, N, false), N, true), N);
    println!("n = {N}: residual {residual:.3e} ‖A‖, orthonormality {orthonormality:.3e}");
    assert!(residual <= 1e-12, "residual {residual:e}");
    assert!(orthonormality <= 1e-12, "orthonormality {orthonormality:e}");
}

#[test]
fn eigh_diagonalizes_and_is_orthonormal() {
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let a = symmetric(&mut rng, N);
    let (values, u) = eigh(&a, N).unwrap();
    assert!(values.windows(2).all(|w| w[0] <= w[1]), "ascending");
    assert!(distance_from_identity(&product(&u, &u, N, true), N) <= 1e-12);
    let d = product(&u, &product(&a, &u, N, false), N, true);
    let mut off = d.clone();
    for (i, &e) in values.iter().enumerate() {
        assert!((d[i + i * N] - e).abs() <= 1e-12 * frobenius(&a));
        off[i + i * N] = 0.0;
    }
    assert!(frobenius(&off) <= 1e-12 * frobenius(&a));
}

#[test]
fn inverse_sqrt_and_sqrt_invert_each_other() {
    let mut rng = ChaCha8Rng::seed_from_u64(2);
    let s = positive_definite(&mut rng, N);
    let x = inverse_sqrt(&s, N).unwrap();
    let r = sqrt(&s, N).unwrap();
    // X S X = 1, R R = S, X R = 1.
    assert!(distance_from_identity(&product(&x, &product(&s, &x, N, false), N, false), N) <= 1e-12);
    let rr = product(&r, &r, N, false);
    let diff: Vec<f64> = rr.iter().zip(&s).map(|(p, q)| p - q).collect();
    assert!(frobenius(&diff) <= 1e-12 * frobenius(&s));
    assert!(distance_from_identity(&product(&x, &r, N, false), N) <= 1e-12);
}

#[test]
fn inverse_sqrt_refuses_an_indefinite_matrix() {
    let a = [1.0, 0.0, 0.0, -1.0];
    assert!(inverse_sqrt(&a, 2).is_err());
    assert!(sqrt(&a, 2).is_err());
    assert!(eigh_generalized(&[1.0, 0.0, 0.0, 1.0], &a, 2).is_err());
    assert!(cholesky(&a, 2).is_err());
}

#[test]
fn unpack_lower_mirrors_the_triangle() {
    // (0,0) (1,0) (1,1) (2,0) (2,1) (2,2).
    let full = unpack_lower(3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(full, vec![1.0, 2.0, 4.0, 2.0, 3.0, 5.0, 4.0, 5.0, 6.0]);
}

#[test]
fn cholesky_factors_and_solve_lower_inverts_it() {
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let s = positive_definite(&mut rng, N);
    let l = cholesky(&s, N).unwrap();
    for j in 0..N {
        assert!((0..j).all(|i| l[i + j * N] == 0.0), "column {j} is lower");
    }
    // L Lᵀ = S.
    let mut lt = vec![0.0; N * N];
    for j in 0..N {
        for i in 0..N {
            lt[i + j * N] = l[j + i * N];
        }
    }
    let llt = product(&l, &lt, N, false);
    let diff: Vec<f64> = llt.iter().zip(&s).map(|(p, q)| p - q).collect();
    assert!(frobenius(&diff) <= 1e-12 * frobenius(&s));
    // L⁻¹ L = 1, over N columns, and over a narrower right-hand side.
    let mut x = l.clone();
    solve_lower(&l, N, &mut x, N);
    assert!(distance_from_identity(&x, N) <= 1e-12);
    // L⁻ᵀ Lᵀ = 1.
    solve_lower_transpose(&l, N, &mut lt, N);
    assert!(distance_from_identity(&lt, N) <= 1e-12);
    let mut column = l[..N].to_vec();
    solve_lower(&l, N, &mut column, 1);
    assert!((column[0] - 1.0).abs() <= 1e-14 && column[1..].iter().all(|v| v.abs() <= 1e-14));
}
