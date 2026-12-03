//! A singular value decomposition for the acCD contraction's small blocks,
//! one-sided (Hestenes) Jacobi, beside the symmetric eigensolver it shares
//! with the atomic SCF ([`jacobi_eigen`], re-exported here for `accd`).
//!
//! A tall `J` is rotated, two columns at a time, until every pair is
//! orthogonal: the rotated columns are then `U S`, their norms the singular
//! values `s`, and the accumulated rotations the right singular vectors.
//! `JᵀJ` is never formed, so `J`'s condition number is not squared. The
//! sweep order is fixed and nothing runs in parallel, so the output is the
//! same bytes on every run.

pub(crate) use super::eigen::jacobi_eigen;

/// The sweeps before giving up, as [`jacobi_eigen`]'s.
const MAX_SWEEPS: usize = 100;

/// A pair of columns counts as orthogonal once `|aₚ·a_q| ≤ ORTHOGONAL
/// ‖aₚ‖ ‖a_q‖`.
const ORTHOGONAL: f64 = 1e-15;

/// The thin singular value decomposition of a `rows × cols` matrix `J`:
/// `Svd`.
pub(crate) struct Svd {
    /// The singular values, descending.
    pub(crate) values: Vec<f64>,
    /// `cols × cols`, column-major, column j the right singular vector of
    /// `values[j]`.
    pub(crate) right: Vec<f64>,
}

/// The thin SVD of the `rows × cols` column-major `a`, by one-sided Jacobi:
/// `jacobi_svd`.
///
/// Each sweep visits every column pair `p < q` in order and rotates the
/// pair orthogonal unless it already is ([`ORTHOGONAL`]); a sweep with no
/// rotation ends it, and a degenerate block stops at [`MAX_SWEEPS`].
/// Ties in the final descending sort keep column order.
pub(crate) fn jacobi_svd(mut a: Vec<f64>, rows: usize, cols: usize) -> Svd {
    let mut v = vec![0.0; cols * cols];
    for i in 0..cols {
        v[i + (cols * i)] = 1.0;
    }
    for _sweep in 0..MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..cols {
            for q in p + 1..cols {
                let (head, tail) = a.split_at_mut(q * rows);
                let ap = &mut head[p * rows..(p + 1) * rows];
                let aq = &mut tail[..rows];
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                for (x, y) in ap.iter().zip(aq.iter()) {
                    alpha += x * x;
                    beta += y * y;
                    gamma += x * y;
                }
                if gamma.abs() <= ORTHOGONAL * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                // The smaller root of t² + 2ζt − 1 = 0 makes the pair
                // orthogonal: (c²−s²)γ + cs(α−β) = 0.
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = 1.0_f64.copysign(zeta) / (zeta.abs() + zeta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for (x, y) in ap.iter_mut().zip(aq.iter_mut()) {
                    let (xp, xq) = (*x, *y);
                    *x = (c * xp) - (s * xq);
                    *y = (s * xp) + (c * xq);
                }
                for k in 0..cols {
                    let vkp = v[k + (cols * p)];
                    let vkq = v[k + (cols * q)];
                    v[k + (cols * p)] = (c * vkp) - (s * vkq);
                    v[k + (cols * q)] = (s * vkp) + (c * vkq);
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let norms: Vec<f64> = a
        .chunks_exact(rows.max(1))
        .take(cols)
        .map(|column| column.iter().map(|x| x * x).sum::<f64>().sqrt())
        .collect();
    let mut order: Vec<usize> = (0..cols).collect();
    order.sort_by(|&x, &y| norms[y].total_cmp(&norms[x]));
    let mut out = Svd {
        values: Vec::with_capacity(cols),
        right: Vec::with_capacity(cols * cols),
    };
    for &o in &order {
        out.values.push(norms[o]);
        out.right.extend_from_slice(&v[cols * o..cols * (o + 1)]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reproducible matrix of uniform entries in [−1, 1), column-major.
    fn random(rows: usize, cols: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..rows * cols)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 11) as f64 / (1u64 << 53) as f64).mul_add(2.0, -1.0)
            })
            .collect()
    }

    /// `U S Vᵀ` is `a` back and `V` is orthonormal, each to a few hundred
    /// ε of `a`'s largest singular value, with `U S = a V`; the values
    /// descend.
    fn check(a: &[f64], rows: usize, cols: usize) {
        let svd = jacobi_svd(a.to_vec(), rows, cols);
        let bar = 300.0 * f64::EPSILON;
        assert!(svd.values.windows(2).all(|w| w[0] >= w[1]));
        for i in 0..cols {
            for j in 0..cols {
                let dot: f64 = (0..cols)
                    .map(|k| svd.right[k + (cols * i)] * svd.right[k + (cols * j)])
                    .sum();
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((dot - want).abs() < bar, "VᵀV[{i},{j}] = {dot:e}");
            }
        }
        // U S = a V, column by column; then (U S) Vᵀ is a.
        let mut us = vec![0.0; rows * cols];
        for j in 0..cols {
            for k in 0..cols {
                let w = svd.right[k + (cols * j)];
                for r in 0..rows {
                    us[r + (rows * j)] += a[r + (rows * k)] * w;
                }
            }
            let norm: f64 = us[rows * j..rows * (j + 1)]
                .iter()
                .map(|x| x * x)
                .sum::<f64>()
                .sqrt();
            assert!((norm - svd.values[j]).abs() < bar * svd.values[0]);
        }
        for j in 0..cols {
            for r in 0..rows {
                let back: f64 = (0..cols)
                    .map(|k| us[r + (rows * k)] * svd.right[j + (cols * k)])
                    .sum();
                assert!(
                    (back - a[r + (rows * j)]).abs() < bar * svd.values[0],
                    "({r}, {j}): {back:e} against {:e}",
                    a[r + (rows * j)]
                );
            }
        }
    }

    #[test]
    fn decomposes_random_tall_matrices() {
        check(&random(50, 7, 1), 50, 7);
        check(&random(400, 30, 2), 400, 30);
    }

    /// Singular values 1 and 1 + 1e-12, a pair no sweep can tell apart by
    /// its rotations alone: `U` from Gram–Schmidt, `S` given, `Vᵀ` a chain
    /// of rotations mixing every column. The values come back as given.
    #[test]
    fn decomposes_a_near_degenerate_pair() {
        let (rows, cols) = (40, 5);
        let mut u = random(rows, cols, 4);
        for j in 0..cols {
            for k in 0..j {
                let dot: f64 = (0..rows).map(|r| u[r + rows * k] * u[r + rows * j]).sum();
                for r in 0..rows {
                    u[r + rows * j] -= dot * u[r + rows * k];
                }
            }
            let norm: f64 = (0..rows)
                .map(|r| u[r + rows * j].powi(2))
                .sum::<f64>()
                .sqrt();
            for r in 0..rows {
                u[r + rows * j] /= norm;
            }
        }
        let s = [3.0, 2.0, 1.0 + 1e-12, 1.0, 0.5];
        for (j, sj) in s.iter().enumerate() {
            for r in 0..rows {
                u[r + rows * j] *= sj;
            }
        }
        // a = U S Vᵀ with Vᵀ the rotations (k, k+1) by 0.3 + 0.1 k.
        let mut a = u;
        for k in 0..cols - 1 {
            let (c, sn) = ((0.3 + 0.1 * k as f64).cos(), (0.3 + 0.1 * k as f64).sin());
            for r in 0..rows {
                let (x, y) = (a[r + rows * k], a[r + rows * (k + 1)]);
                a[r + rows * k] = c * x - sn * y;
                a[r + rows * (k + 1)] = sn * x + c * y;
            }
        }
        check(&a, rows, cols);
        let svd = jacobi_svd(a, rows, cols);
        for (got, want) in svd.values.iter().zip(s) {
            assert!(
                (got - want).abs() < 300.0 * f64::EPSILON,
                "{got} against {want}"
            );
        }
    }

    /// Two columns equal to 1e-9, as near-duplicate pivot exponents make
    /// them: the bottom value is 1e-9 of the top, and the rotations still
    /// converge and reconstruct.
    #[test]
    fn decomposes_nearly_parallel_columns() {
        let (rows, cols) = (60, 6);
        let mut a = random(rows, cols, 3);
        for r in 0..rows {
            a[r + (rows * 5)] = a[r + (rows * 4)] * (1.0 + 1e-9);
        }
        check(&a, rows, cols);
        let svd = jacobi_svd(a, rows, cols);
        assert!(svd.values[cols - 1] < 1e-8 * svd.values[0]);
    }
}
