//! The dense linear algebra every module shares: thin wrappers over faer on
//! column-major `&[f64]` (and, for [`eigh_hermitian`], `&[c64]`), `n × n`,
//! the layout of a `.npy` reference and of [`unpack_lower`]'s output.
//!
//! The tree has no public host eigensolver (`fb_stamps`' Jacobi is
//! private, `experimental/faer_blas_lapack` the precedent for faer), so
//! these are the crate's. faer is called on one thread (no default
//! features, so no rayon of its own): a module's parallelism is its own
//! rayon tasks around these calls.
//!
//! - [`eigh`]: `A = U diag(ε) Uᵀ`, ε ascending.
//! - [`eigh_hermitian`]: `A = U diag(ε) U†` of a complex Hermitian A, ε
//!   real and ascending (a spin-orbit Hamiltonian over the sublevels).
//! - [`eigh_generalized`]: `A C = S C diag(ε)` with `Cᵀ S C = 1`, through
//!   the Cholesky factor `S = L Lᵀ`: the eigenvectors `Y` of the symmetric
//!   `L⁻¹ A L⁻ᵀ`, and `C = L⁻ᵀ Y`.
//! - [`inverse_sqrt`], [`sqrt`]: `S^{-1/2}` and `S^{1/2}` of a symmetric
//!   positive-(semi)definite S, through [`eigh`].
//! - [`unpack_lower`]: `fb-integrals-host`'s packed lower triangle as the
//!   full symmetric matrix.
//!
//! Only the lower triangle of a symmetric or Hermitian input is read.

use contracts::debug_requires;
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::{Mat, MatRef, Par, Side, c64};
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::lower_index;

/// The eigenvalues, ascending, and eigenvectors (column `j` for value `j`,
/// column-major `n × n`) of the symmetric column-major `a`.
///
/// # Errors
///
/// [`Error::numerical`] if faer's decomposition does not converge.
#[debug_requires(eq!(a.len(), n * n), "a is n × n")]
pub fn eigh(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let view = MatRef::from_column_major_slice(a, n, n);
    let decomposition = view
        .self_adjoint_eigen(Side::Lower)
        .map_err(|e| Error::numerical(format!("eigh did not converge: {e:?}")))?;
    let values = decomposition.S().column_vector().iter().copied().collect();
    Ok((values, to_vec(decomposition.U())))
}

/// The eigenvalues, real and ascending, and eigenvectors (column `j` for
/// value `j`, column-major `n × n`, `U† U = 1`) of the Hermitian
/// column-major `a`: `A U = U diag(ε)`.
///
/// # Errors
///
/// [`Error::numerical`] if faer's decomposition does not converge.
#[debug_requires(eq!(a.len(), n * n), "a is n × n")]
pub fn eigh_hermitian(a: &[c64], n: usize) -> Result<(Vec<f64>, Vec<c64>)> {
    let view = MatRef::from_column_major_slice(a, n, n);
    let decomposition = view
        .self_adjoint_eigen(Side::Lower)
        .map_err(|e| Error::numerical(format!("eigh_hermitian did not converge: {e:?}")))?;
    let values = decomposition
        .S()
        .column_vector()
        .iter()
        .map(|v| v.re)
        .collect();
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

/// `S^{-1/2}`, column-major `n × n`, of the symmetric positive-definite
/// column-major `s`: `U diag(λ^{-1/2}) Uᵀ`.
///
/// # Errors
///
/// [`Error::numerical`] if an eigenvalue of `s` is not positive, or the
/// eigendecomposition does not converge.
#[debug_requires(eq!(s.len(), n * n), "s is n × n")]
pub fn inverse_sqrt(s: &[f64], n: usize) -> Result<Vec<f64>> {
    spectral(s, n, |lambda| (lambda > 0.0).then(|| lambda.sqrt().recip()))
}

/// `S^{1/2}`, column-major `n × n`, of the symmetric positive-semidefinite
/// column-major `s`: `U diag(λ^{1/2}) Uᵀ`.
///
/// # Errors
///
/// [`Error::numerical`] if an eigenvalue of `s` is negative, or the
/// eigendecomposition does not converge.
#[debug_requires(eq!(s.len(), n * n), "s is n × n")]
pub fn sqrt(s: &[f64], n: usize) -> Result<Vec<f64>> {
    spectral(s, n, |lambda| (lambda >= 0.0).then(|| lambda.sqrt()))
}

/// The full symmetric column-major `n × n` matrix of the packed lower
/// triangle `packed`, `(μ, ν)`, `ν <= μ`, at `lower_index(μ, ν)`: the layout
/// of `fb-integrals-host`'s S, T and V.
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

/// `U diag(f(λ)) Uᵀ` of the symmetric `s`, `f` refusing an eigenvalue with
/// `None`.
fn spectral(s: &[f64], n: usize, f: impl Fn(f64) -> Option<f64>) -> Result<Vec<f64>> {
    let (values, u) = eigh(s, n)?;
    let mut scaled = u.clone();
    for (j, &lambda) in values.iter().enumerate() {
        let Some(factor) = f(lambda) else {
            return Err(Error::numerical(format!(
                "eigenvalue {j} of the matrix, {lambda:e}, is outside the function's domain"
            )));
        };
        scaled[j * n..(j + 1) * n]
            .iter_mut()
            .for_each(|x| *x *= factor);
    }
    let u = MatRef::from_column_major_slice(&u, n, n);
    let scaled = MatRef::from_column_major_slice(&scaled, n, n);
    Ok(to_vec((scaled * u.transpose()).as_ref()))
}

/// The symmetric matrix whose lower triangle is `a`'s.
fn lower_full(a: MatRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| {
        if i >= j { a[(i, j)] } else { a[(j, i)] }
    })
}

/// `m`'s elements, column-major.
fn to_vec<T: Copy>(m: MatRef<'_, T>) -> Vec<T> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        out.extend(m.col(j).iter().copied());
    }
    out
}

#[cfg(test)]
mod tests;
