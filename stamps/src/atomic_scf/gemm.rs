//! `:gemm`: the two host matrix products the SCF's l blocks need. The
//! blocks are a handful of shells across, so plain loops, not BLAS, in the
//! C++ loop order: each element is the same sum in the same order.

/// `C = Aᵀ B` for A (k × m) and B (k × n), all column-major: `gemm_tn`.
pub(super) fn gemm_tn(a: &[f64], b: &[f64], k: usize, m: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for j in 0..n {
        for i in 0..m {
            let mut sum = 0.0;
            for r in 0..k {
                sum += a[r + (k * i)] * b[r + (k * j)];
            }
            c[i + (m * j)] = sum;
        }
    }
    c
}

/// `C = A B` for A (m × k) and B (k × n), all column-major: `gemm_nn`.
pub(super) fn gemm_nn(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for j in 0..n {
        for r in 0..k {
            let w = b[r + (k * j)];
            for i in 0..m {
                c[i + (m * j)] += a[i + (m * r)] * w;
            }
        }
    }
    c
}
