//! What makes an eigendecomposition right, measured on device 0.

use crate::device::{Gpu, Op, Result};

/// How far `(w, z)` is from an eigendecomposition of `a`.
#[derive(Debug, Clone, Copy)]
pub struct Quality {
    /// `||A Z - Z diag(w)||_F / (||A||_F sqrt(k / n))` over the `k` columns
    /// measured: the whole decomposition's relative residual when `k = n`,
    /// and an estimate of it otherwise.
    pub residual: f64,
    /// `||Z^T Z - I||_F / sqrt(k)` over the same columns.
    pub orthogonality: f64,
    /// Whether `w` ascends, to a rounding of its largest entry.
    pub ascending: bool,
    /// How many of the `n` eigenpairs were measured: all of them where
    /// `3 n^2` doubles fit device 0, every eighth otherwise.
    pub columns: usize,
}

/// Measure `(w, z)` against the symmetric `a` (both triangles filled), all
/// column-major and of order `n`.
pub fn quality(n: usize, a: &[f64], w: &[f64], z: &[f64]) -> Result<Quality> {
    let gpu = Gpu::new(0)?;
    let all = 3 * n * n * size_of::<f64>() + (1 << 30) <= gpu.memory()?.0;
    let stride = if all { 1 } else { 8 };
    let k = n.div_ceil(stride);
    // The measured columns of Z, and the same scaled by their eigenvalues.
    let mut zs = Vec::with_capacity(n * k);
    let mut zw = Vec::with_capacity(n * k);
    for j in (0..n).step_by(stride) {
        let col = &z[j * n..(j + 1) * n];
        zs.extend_from_slice(col);
        zw.extend(col.iter().map(|x| x * w[j]));
    }
    let ad = gpu.upload(a)?;
    let av = ad.square(n);
    let norm_a = gpu.norm(av)?;
    let zd = gpu.upload(&zs)?;
    let r = gpu.upload(&zw)?;
    drop((zs, zw));
    let (zv, rv) = (zd.view(0, n, k, n), r.view(0, n, k, n));
    gpu.gemm(1.0, Op::N, av, Op::N, zv, -1.0, rv)?;
    let residual = gpu.norm(rv)? / (norm_a * (k as f64 / n as f64).sqrt());
    drop((r, ad));

    let gram = gpu.alloc(k * k)?;
    let ones = gpu.upload(&vec![1.0f64; k])?;
    gpu.gemm(1.0, Op::T, zv, Op::N, zv, 0.0, gram.square(k))?;
    gpu.add_to_diagonal(-1.0, gram.square(k), ones.view(0, k, 1, k))?;
    let orthogonality = gpu.norm(gram.square(k))? / (k as f64).sqrt();

    // Equal eigenvalues come back in either order, a rounding apart.
    let slack = 1e-13 * w.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let ascending = w.windows(2).all(|p| p[0] <= p[1] + slack);
    Ok(Quality {
        residual,
        orthogonality,
        ascending,
        columns: k,
    })
}
