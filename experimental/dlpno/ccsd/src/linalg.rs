//! The dense linear algebra `fb_dlpno_mp2::linalg` does not have, over the
//! same column-major `&[f64]`: a Cholesky factor kept and applied one side
//! at a time (`B = L⁻¹ (K|pq)`, so that integrals are `Bᵀ B`), and a
//! product split over the caller's rayon pool.

use contracts::debug_requires;
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::{MatMut, MatRef, Par, Side};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use rayon::prelude::*;

pub use fb_dlpno_mp2::linalg::{eigh, inverse_sqrt, matmul, unpack_lower};

/// The lower Cholesky factor `L` of the symmetric positive definite `n × n`
/// `a` (its lower triangle is read), `a = L Lᵀ`, zero above the diagonal.
///
/// # Errors
///
/// [`Error::numerical`] when `a` is not positive definite.
#[debug_requires(eq!(a.len(), n * n), "a is n × n")]
pub fn cholesky(a: &[f64], n: usize) -> Result<Vec<f64>> {
    let llt = MatRef::from_column_major_slice(a, n, n)
        .llt(Side::Lower)
        .map_err(|e| Error::numerical(format!("the matrix is not positive definite: {e:?}")))?;
    let l = llt.L();
    let mut out = vec![0.0; n * n];
    for j in 0..n {
        for i in j..n {
            out[i + j * n] = l[(i, j)];
        }
    }
    Ok(out)
}

/// `L⁻¹ b`, or `L⁻ᵀ b` when `transpose`, in place: `l` the `n × n` lower
/// factor of [`cholesky`], `b` of `n` rows and any number of columns.
#[debug_requires(eq!(l.len(), n * n), "l is n × n")]
#[debug_requires(n == 0 || b.len().is_multiple_of(n), "b has n rows")]
pub fn solve_lower(l: &[f64], n: usize, transpose: bool, b: &mut [f64]) {
    let columns = b.len() / n.max(1);
    let l = MatRef::from_column_major_slice(l, n, n);
    let b = MatMut::from_column_major_slice_mut(b, n, columns);
    if transpose {
        solve_upper_triangular_in_place(l.transpose(), b, Par::Seq);
    } else {
        solve_lower_triangular_in_place(l, b, Par::Seq);
    }
}

/// [`matmul`]`(a, a_dims, transpose_a, b, b_dims, false)`, `b`'s columns
/// split over the rayon pool.
#[debug_requires(eq!(a.len(), a_dims.0 * a_dims.1), "a holds a_dims")]
#[debug_requires(eq!(b.len(), b_dims.0 * b_dims.1), "b holds b_dims")]
#[debug_requires(
    eq!(if transpose_a { a_dims.0 } else { a_dims.1 }, b_dims.0),
    "the inner dimensions agree"
)]
#[must_use]
pub fn par_matmul(
    a: &[f64],
    a_dims: (usize, usize),
    transpose_a: bool,
    b: &[f64],
    b_dims: (usize, usize),
) -> Vec<f64> {
    let (inner, columns) = b_dims;
    let rows = if transpose_a { a_dims.1 } else { a_dims.0 };
    let width = columns
        .div_ceil(2 * rayon::current_num_threads().max(1))
        .max(1);
    let mut out = vec![0.0; rows * columns];
    if out.is_empty() || inner == 0 {
        return out;
    }
    out.par_chunks_mut(rows * width)
        .zip(b.par_chunks(inner * width))
        .for_each(|(out, b)| {
            let n = b.len() / inner;
            out.copy_from_slice(&matmul(a, a_dims, transpose_a, b, (inner, n), false));
        });
    out
}

/// The transpose of the column-major `rows × columns` `a`.
#[debug_requires(eq!(a.len(), dims.0 * dims.1), "a holds dims")]
#[must_use]
pub fn transposed(a: &[f64], dims: (usize, usize)) -> Vec<f64> {
    let (rows, columns) = dims;
    let mut out = Vec::with_capacity(a.len());
    for i in 0..rows {
        out.extend((0..columns).map(|j| a[i + j * rows]));
    }
    out
}

/// `2 x − xᵀ` of the `n × n` `x`: `u_ij` of a pair's `t_ij`, or `L` of its
/// exchange integrals.
#[debug_requires(eq!(x.len(), n * n), "x is n × n")]
#[must_use]
pub fn spin_summed(x: &[f64], n: usize) -> Vec<f64> {
    let y = transposed(x, (n, n));
    x.iter().zip(&y).map(|(x, y)| 2.0 * x - y).collect()
}

/// `x += scale y`.
#[debug_requires(eq!(x.len(), y.len()), "x and y are one shape")]
pub fn add(x: &mut [f64], scale: f64, y: &[f64]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += scale * y);
}
