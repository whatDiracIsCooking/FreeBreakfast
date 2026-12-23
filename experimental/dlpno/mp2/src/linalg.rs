//! The dense linear algebra every module shares: thin wrappers over faer on
//! column-major `&[f64]`, the layout of a `.npy` golden and of
//! [`unpack_lower`]'s output. `experimental/relativistic/src/linalg.rs` is
//! the model.
//!
//! The tree has no public host eigensolver or Cholesky solve
//! (`experimental/faer_blas_lapack` is the precedent for faer), so these
//! are the crate's. faer is called on one thread (no default features, so
//! no rayon of its own): a module's parallelism is its own rayon tasks
//! around these calls.
//!
//! - [`eigh`]: `A = U diag(ε) Uᵀ`, ε ascending.
//! - [`eigh_generalized`]: `A C = S C diag(ε)` with `Cᵀ S C = 1`, through
//!   the Cholesky factor `S = L Lᵀ`: the eigenvectors `Y` of the symmetric
//!   `L⁻¹ A L⁻ᵀ`, and `C = L⁻ᵀ Y`.
//! - [`cholesky_solve`]: `X = A⁻¹ B` for a symmetric positive-definite A
//!   (the local fit's metric block), by `A = L Lᵀ` and two triangular
//!   solves, never an inverse.
//! - [`inverse_sqrt`]: `S^{-1/2}` of a symmetric positive-definite S,
//!   through [`eigh`].
//! - [`matmul`]: `op(A) op(B)`, either factor transposed.
//! - [`unpack_lower`]: `fb-integrals-host`'s packed lower triangle as the
//!   full symmetric matrix.
//!
//! Only the lower triangle of a symmetric input is read.

use contracts::debug_requires;
use faer::linalg::matmul::matmul as faer_matmul;
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::{Accum, Mat, MatRef, Par, Side};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::lower_index;

/// The eigenvalues, ascending, and eigenvectors (column `j` for value `j`,
/// column-major `n × n`) of the symmetric column-major `a`; both empty for
/// `n` = 0, which faer does not take.
///
/// # Errors
///
/// [`Error::numerical`] if faer's decomposition does not converge.
#[debug_requires(eq!(a.len(), n * n), "a is n × n")]
pub fn eigh(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let view = MatRef::from_column_major_slice(a, n, n);
    let decomposition = view
        .self_adjoint_eigen(Side::Lower)
        .map_err(|e| Error::numerical(format!("eigh did not converge: {e:?}")))?;
    let values = decomposition.S().column_vector().iter().copied().collect();
    Ok((values, to_vec(decomposition.U())))
}

/// The eigenvalues `ε`, ascending, and eigenvectors `C` (column-major
/// `n × n`) of the symmetric-definite pencil `(a, s)`: `A C = S C diag(ε)`,
/// `Cᵀ S C = 1`.
///
/// # Errors
///
/// [`Error::numerical`] if `s` is not positive definite (its Cholesky
/// factor fails) or the eigendecomposition does not converge.
#[debug_requires(eq!(a.len(), n * n), "a is n × n")]
#[debug_requires(eq!(s.len(), n * n), "s is n × n")]
pub fn eigh_generalized(a: &[f64], s: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let s = MatRef::from_column_major_slice(s, n, n);
    let llt = s
        .llt(Side::Lower)
        .map_err(|e| Error::numerical(format!("S is not positive definite: {e:?}")))?;
    let l = llt.L();
    // M = L⁻¹ A L⁻ᵀ: L⁻¹ A, then (L⁻¹ (L⁻¹ A)ᵀ)ᵀ, A symmetric.
    let mut m = lower_full(MatRef::from_column_major_slice(a, n, n));
    solve_lower_triangular_in_place(l, m.as_mut(), Par::Seq);
    let mut m = m.transpose().to_owned();
    solve_lower_triangular_in_place(l, m.as_mut(), Par::Seq);
    let (values, y) = eigh(&to_vec(m.as_ref()), n)?;
    // C = L⁻ᵀ Y.
    let mut c = MatRef::from_column_major_slice(&y, n, n).to_owned();
    solve_upper_triangular_in_place(l.transpose(), c.as_mut(), Par::Seq);
    Ok((values, to_vec(c.as_ref())))
}

/// `X = A⁻¹ B`, column-major `n × nrhs`, for the symmetric positive-definite
/// column-major `n × n` `a` and the column-major `n × nrhs` `b`: the
/// Cholesky factor `A = L Lᵀ`, then `L Y = B` and `Lᵀ X = Y`.
///
/// # Errors
///
/// [`Error::numerical`] if `a` is not positive definite (its Cholesky
/// factor fails).
#[debug_requires(eq!(a.len(), n * n), "a is n × n")]
#[debug_requires(eq!(b.len(), n * nrhs), "b is n × nrhs")]
pub fn cholesky_solve(a: &[f64], n: usize, b: &[f64], nrhs: usize) -> Result<Vec<f64>> {
    let a = MatRef::from_column_major_slice(a, n, n);
    let llt = a
        .llt(Side::Lower)
        .map_err(|e| Error::numerical(format!("the matrix is not positive definite: {e:?}")))?;
    let l = llt.L();
    let mut x = MatRef::from_column_major_slice(b, n, nrhs).to_owned();
    solve_lower_triangular_in_place(l, x.as_mut(), Par::Seq);
    solve_upper_triangular_in_place(l.transpose(), x.as_mut(), Par::Seq);
    Ok(to_vec(x.as_ref()))
}

/// `S^{-1/2}`, column-major `n × n`, of the symmetric positive-definite
/// column-major `s`: `U diag(λ^{-1/2}) Uᵀ`.
///
/// # Errors
///
/// [`Error::numerical`] if an eigenvalue of `s` is not positive, or the
/// eigendecomposition does not converge.
#[debug_requires(eq!(s.len(), n * n), "s is n × n")]
pub fn inverse_sqrt(s: &[f64], n: usize) -> Result<Vec<f64>> {
    let (values, u) = eigh(s, n)?;
    let mut scaled = u.clone();
    for (j, &lambda) in values.iter().enumerate() {
        if lambda <= 0.0 {
            return Err(Error::numerical(format!(
                "eigenvalue {j} of the matrix, {lambda:e}, is not positive"
            )));
        }
        let factor = lambda.sqrt().recip();
        scaled[j * n..(j + 1) * n]
            .iter_mut()
            .for_each(|x| *x *= factor);
    }
    Ok(matmul(&scaled, (n, n), false, &u, (n, n), true))
}

/// `op(A) op(B)`, column-major: `a` is stored column-major with the
/// dimensions `a_dims` (rows, columns) and used transposed when
/// `transpose_a`, `b` likewise; the product is `m × n` with `m` the rows of
/// `op(A)` and `n` the columns of `op(B)`.
#[debug_requires(eq!(a.len(), a_dims.0 * a_dims.1), "a holds a_dims")]
#[debug_requires(eq!(b.len(), b_dims.0 * b_dims.1), "b holds b_dims")]
#[debug_requires(
    eq!(
        if transpose_a { a_dims.0 } else { a_dims.1 },
        if transpose_b { b_dims.1 } else { b_dims.0 }
    ),
    "the inner dimensions agree"
)]
#[must_use]
pub fn matmul(
    a: &[f64],
    a_dims: (usize, usize),
    transpose_a: bool,
    b: &[f64],
    b_dims: (usize, usize),
    transpose_b: bool,
) -> Vec<f64> {
    let mut lhs = MatRef::from_column_major_slice(a, a_dims.0, a_dims.1);
    if transpose_a {
        lhs = lhs.transpose();
    }
    let mut rhs = MatRef::from_column_major_slice(b, b_dims.0, b_dims.1);
    if transpose_b {
        rhs = rhs.transpose();
    }
    let mut out = Mat::<f64>::zeros(lhs.nrows(), rhs.ncols());
    faer_matmul(out.as_mut(), Accum::Replace, lhs, rhs, 1.0, Par::Seq);
    to_vec(out.as_ref())
}

/// The full symmetric column-major `n × n` matrix of the packed lower
/// triangle `packed`, `(μ, ν)`, `ν <= μ`, at `lower_index(μ, ν)`: the layout
/// of `fb-integrals-host`'s S, dipole and metric.
#[debug_requires(eq!(packed.len(), lower_index(n, 0)), "packed is the n (n + 1) / 2 triangle")]
#[must_use]
pub fn unpack_lower(n: usize, packed: &[f64]) -> Vec<f64> {
    let mut full = vec![0.0; n * n];
    for mu in 0..n {
        for nu in 0..=mu {
            let value = packed[lower_index(mu, nu)];
            full[mu + nu * n] = value;
            full[nu + mu * n] = value;
        }
    }
    full
}

/// The symmetric matrix whose lower triangle is `a`'s.
fn lower_full(a: MatRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| {
        if i >= j { a[(i, j)] } else { a[(j, i)] }
    })
}

/// `m`'s elements, column-major.
fn to_vec(m: MatRef<'_, f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        out.extend(m.col(j).iter().copied());
    }
    out
}
