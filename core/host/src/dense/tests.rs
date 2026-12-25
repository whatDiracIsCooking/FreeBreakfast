use super::*;

/// Jacobi's eigenpairs of a small symmetric matrix: `A v = λ v` for
/// each, to round-off, and the vectors orthonormal.
#[test]
fn jacobi_diagonalizes_a_symmetric_matrix() {
    let n = 5;
    let mut a = [0.0; 25];
    for c in 0..n {
        for r in 0..n {
            a[r + n * c] = 1.0 / (1.0 + r as f64 + c as f64) + f64::from(u8::from(r == c));
        }
    }
    let original = a;
    let mut v = [0.0; 25];
    jacobi(&mut a, &mut v, n);
    for j in 0..n {
        let lambda = a[j + n * j];
        for r in 0..n {
            let av: f64 = (0..n).map(|c| original[r + n * c] * v[c + n * j]).sum();
            assert!(
                (av - lambda * v[r + n * j]).abs() < 1e-14,
                "pair {j}, row {r}"
            );
        }
        for q in 0..n {
            let dot: f64 = (0..n).map(|r| v[r + n * j] * v[r + n * q]).sum();
            let want = f64::from(u8::from(j == q));
            assert!((dot - want).abs() < 1e-14, "columns {j} and {q}");
        }
    }
    let order = ascending(&a, n);
    assert!(
        order
            .windows(2)
            .all(|p| a[p[0] * (n + 1)] <= a[p[1] * (n + 1)])
    );
}

/// Two right-hand sides through a system whose first pivot is zero, so
/// the rows swap: each column its own known solution, exactly.
#[test]
fn solve_swaps_rows_for_every_right_hand_side() {
    // A = [[0, 2], [1, 1]], X = [[1, -1], [2, 3]]: B = A X = [[4, 6], [3, 2]].
    let x = solve(&[0.0, 1.0, 2.0, 1.0], &[4.0, 3.0, 6.0, 2.0], 2, 2);
    assert_eq!(x, Some(vec![1.0, 2.0, -1.0, 3.0]));
}

/// A rank-one matrix, a zero one and one holding a NaN are refused.
#[test]
fn solve_refuses_a_singular_or_nan_matrix() {
    assert_eq!(solve(&[1.0, 2.0, 2.0, 4.0], &[1.0, 1.0], 2, 1), None);
    assert_eq!(solve(&[0.0; 4], &[1.0, 1.0], 2, 1), None);
    assert_eq!(solve(&[f64::NAN, 0.0, 0.0, 1.0], &[1.0, 1.0], 2, 1), None);
}

/// An empty system has the empty solution, and a product with an empty
/// inner extent is zero.
#[test]
fn empty_extents_give_empty_or_zero_results() {
    assert_eq!(solve(&[], &[], 0, 3), Some(vec![]));
    assert_eq!(matmul(&[], &[], 2, 0, 2), [0.0; 4]);
}
