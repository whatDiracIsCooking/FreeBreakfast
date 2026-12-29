//! The small dense linear algebra a method does on the host, over
//! column-major `f64` slices: the cyclic Jacobi eigensolver and the order of
//! its eigenvalues, a product and a pivoted solve.
//!
//! Each is for matrices of a
//! few tens of rows, a projected problem or a coupling between roots, where
//! a device call would cost more than the work; a product of the
//! orbital space belongs on the device.

#![forbid(unsafe_code)]

use contracts::debug_requires;

use crate::eq;

/// The indices of the diagonal of the `n × n` `a` in ascending order of
/// value, a stable sort: [`jacobi`]'s eigenvalues in order.
#[debug_requires(eq!(a.len(), n * n), "a is n × n")]
#[must_use]
pub fn ascending(a: &[f64], n: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&p, &q| a[p + n * p].total_cmp(&a[q + n * q]));
    order
}

/// The eigendecomposition of the symmetric `n × n` `a` in place by cyclic
/// Jacobi, to round-off.
///
/// On return its diagonal holds the eigenvalues, unordered, and
/// `vectors`' column j the eigenvector of `a[j + n j]`. Its rotations
/// are `fb-stamps`' atomic SCF's.
///
/// ```
/// use fb_core::dense::{ascending, jacobi};
///
/// let mut a = [2.0, 1.0, 1.0, 2.0];
/// let mut v = [0.0; 4];
/// jacobi(&mut a, &mut v, 2);
/// let order = ascending(&a, 2);
/// assert!((a[order[0] * 3] - 1.0).abs() < 1e-15);
/// assert!((a[order[1] * 3] - 3.0).abs() < 1e-15);
/// ```
#[debug_requires(eq!(a.len(), n * n) && eq!(vectors.len(), n * n), "a and vectors are n × n")]
pub fn jacobi(a: &mut [f64], vectors: &mut [f64], n: usize) {
    vectors.fill(0.0);
    for i in 0..n {
        vectors[i + n * i] = 1.0;
    }
    let scale: f64 = a.iter().map(|e| e * e).sum::<f64>().max(f64::MIN_POSITIVE);
    for _sweep in 0..100 {
        let mut off = 0.0;
        for j in 0..n {
            for i in 0..j {
                off += a[i + n * j] * a[i + n * j];
            }
        }
        if off <= 1e-32 * scale {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p + n * q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q + n * q] - a[p + n * p]) / (2.0 * apq);
                let t = 1.0_f64.copysign(theta) / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for r in 0..n {
                    let (arp, arq) = (a[r + n * p], a[r + n * q]);
                    a[r + n * p] = c * arp - s * arq;
                    a[r + n * q] = s * arp + c * arq;
                }
                for r in 0..n {
                    let (apr, aqr) = (a[p + n * r], a[q + n * r]);
                    a[p + n * r] = c * apr - s * aqr;
                    a[q + n * r] = s * apr + c * aqr;
                }
                for r in 0..n {
                    let (vrp, vrq) = (vectors[r + n * p], vectors[r + n * q]);
                    vectors[r + n * p] = c * vrp - s * vrq;
                    vectors[r + n * q] = s * vrp + c * vrq;
                }
            }
        }
    }
}

/// `A B` of the `m × k` `a` and the `k × n` `b`, `m × n`, each element
/// summed over k in order.
///
/// ```
/// use fb_core::dense::matmul;
///
/// // [[1, 2], [3, 4]] [5, 6]ᵀ, column-major.
/// assert_eq!(matmul(&[1.0, 3.0, 2.0, 4.0], &[5.0, 6.0], 2, 2, 1), [17.0, 39.0]);
/// ```
#[debug_requires(eq!(a.len(), m * k) && eq!(b.len(), k * n), "a is m × k and b is k × n")]
#[must_use]
pub fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for j in 0..n {
        let column = &mut c[m * j..m * (j + 1)];
        for p in 0..k {
            let bpj = b[p + k * j];
            for (cij, aip) in column.iter_mut().zip(&a[m * p..m * (p + 1)]) {
                *cij += aip * bpj;
            }
        }
    }
    c
}

/// `A⁻¹ B` of the `n × n` `a` and the `n × rhs` `b`, by Gaussian
/// elimination with partial pivoting; `None` when a pivot is NaN or not
/// above `n ε` of A's largest magnitude, A singular to working precision.
///
/// ```
/// use fb_core::dense::solve;
///
/// // [[0, 2], [1, 1]] x = (4, 3), column-major: a row swap, x = (1, 2).
/// assert_eq!(solve(&[0.0, 1.0, 2.0, 1.0], &[4.0, 3.0], 2, 1), Some(vec![1.0, 2.0]));
/// assert_eq!(solve(&[1.0, 2.0, 2.0, 4.0], &[1.0, 1.0], 2, 1), None);
/// ```
#[debug_requires(eq!(a.len(), n * n) && eq!(b.len(), n * rhs), "a is n × n and b is n × rhs")]
#[must_use]
pub fn solve(a: &[f64], b: &[f64], n: usize, rhs: usize) -> Option<Vec<f64>> {
    let (mut a, mut x) = (a.to_vec(), b.to_vec());
    let floor = n as f64 * f64::EPSILON * a.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
    for col in 0..n {
        let pivot = (col..n).fold(col, |p, i| {
            if a[i + n * col].abs() > a[p + n * col].abs() {
                i
            } else {
                p
            }
        });
        let size = a[pivot + n * col].abs();
        if size.is_nan() || size <= floor {
            return None;
        }
        if pivot != col {
            for j in col..n {
                a.swap(col + n * j, pivot + n * j);
            }
            for j in 0..rhs {
                x.swap(col + n * j, pivot + n * j);
            }
        }
        let d = a[col + n * col];
        for i in col + 1..n {
            let f = a[i + n * col] / d;
            if f == 0.0 {
                continue;
            }
            for j in col + 1..n {
                a[i + n * j] -= f * a[col + n * j];
            }
            for j in 0..rhs {
                x[i + n * j] -= f * x[col + n * j];
            }
        }
    }
    for j in 0..rhs {
        for row in (0..n).rev() {
            let tail: f64 = (row + 1..n).map(|q| a[row + n * q] * x[q + n * j]).sum();
            x[row + n * j] = (x[row + n * j] - tail) / a[row + n * row];
        }
    }
    Some(x)
}

#[cfg(test)]
mod tests;
