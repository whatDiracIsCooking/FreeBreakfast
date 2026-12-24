//! The fitted Coulomb and exchange matrices of a symmetric density, and the
//! exchange matrix of any.
//!
//! **The fit.** With the three-centre tensor `(P|μν)` (`three_center`) and
//! the metric `(P|Q) = L Lᵀ` (`fb-integrals-host`'s `df_metric`), the
//! robust fit of a four-index integral is
//! `(μν|λσ) ≈ Σ_PQ (μν|P) (P|Q)⁻¹ (Q|λσ) = Σ_R B_R,μν B_R,λσ` with
//! `B = L⁻¹ (P|μν)`. A [`Fit`] is `B`, solved once per geometry
//! ([`Fit::new`]), so neither matrix of a density costs a solve:
//!
//! ```text
//! J_μν = Σ_R B_R,μν d_R,  d_R = Σ_λσ B_R,λσ D_λσ        (J = Bᵀ (B d))
//! K_μν = Σ_R Σ_λσ B_R,μλ D_λσ B_R,σν                    (K = Σ_R B_R D B_R)
//! ```
//!
//! [`jk`] returns both; the closed-shell convention is the caller's
//! (`F = h + J − K/2` for a closed-shell `D = 2 C_occ C_occᵀ`).
//!
//! **Under another operator** ([`Fit::with_operator`], the exchange
//! `K_lr` of `erf(ω r) / r`), the tensor and the metric are both that
//! operator's, and the metric has no Cholesky factor: `erf(ω r) / r` damps
//! what is tighter than ω, so the fitting set is linearly dependent in it
//! to working precision (a third of water's 116 eigenvalues are under
//! 1e-7 at ω = 0.3, some under the rounding). Its inverse is PySCF's
//! (`df/incore.py`, `_eig_decompose`): over the eigenvalues above
//! [`LONG_RANGE_FLOOR`] alone, `W = U_kept λ_kept^(-1/2)` in place of `L⁻ᵀ`,
//! so `B = Wᵀ (P|μν)`, a dropped direction's row zero, and nothing past the
//! solve knows the difference.
//!
//! **The density** is any symmetric matrix, not an occupied-orbital factor:
//! a coupled-perturbed or an open-shell density is not positive, so `K` is
//! formed from `D` itself, never from a factor of it. Only `D`'s lower
//! triangle is read (as `linalg` reads a symmetric input), so a density
//! symmetric to rounding is the same as its exactly symmetric lower half.
//!
//! **A nonsymmetric density**, a transition density `C_occ X C_virᵀ` of an
//! excitation's `A` and `B` matrices, has [`exchange`]: the same sum with
//! all of `D` read and the result not symmetrised, so `K[Dᵀ] = K[D]ᵀ` and
//! `K` is symmetric only when `D` is. J needs no such entry:
//! `(μν|λσ)` is symmetric in λσ, so `J[D] = J[(D + Dᵀ) / 2]`.
//!
//! **The layout** of `B` is the tensor's: pair `k = lower_index(μ, ν)`,
//! `ν <= μ`, and fitting function `R` at `k * naux + R`, the column-major
//! `naux × npairs` block `linalg::solve_lower` solves in place, so the fit
//! is the tensor's own buffer.
//!
//! **The tasks.** `J` is two matrix-vector products. `K` is summed over
//! the fitting functions in fixed chunks of [`CHUNK`], one rayon task per
//! chunk, the partial sums added in chunk order, so neither result depends
//! on the thread count. [`jk`]'s `K` is returned as `(K + Kᵀ) / 2`, exactly
//! symmetric, and `J` is symmetric by construction.

use contracts::debug_requires;
use faer::{Mat, MatRef};
use fb_basis::BasisSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core::primitives::lower_index;
use fb_integrals_host::df_metric::metric;
use rayon::prelude::*;

use crate::linalg::{cholesky, eigh, solve_lower, solve_lower_transpose, unpack_lower};
use crate::three_center::{Operator, metric_with, pair_count, tensor_into, tensor_into_with};

/// The fitting functions one task of [`jk`]'s and [`exchange`]'s sum takes.
pub const CHUNK: usize = 16;

/// The eigenvalues of a long-range metric at or below which a direction is
/// dropped: PySCF's `LINEAR_DEP_THR`, 1e-7, of the metric over normalized
/// fitting functions. An energy depends on the choice (to about 2e-8
/// hartree here), so it is PySCF's to agree with PySCF.
pub const LONG_RANGE_FLOOR: f64 = 1e-7;

/// The fitted three-centre tensor `B = L⁻¹ (P|μν)` of one geometry, `L`
/// the metric's lower Cholesky factor, or `B = Wᵀ (P|μν)` under a
/// long-range operator (the module's "Under another operator"): what
/// [`jk`] contracts.
#[derive(Clone)]
pub struct Fit {
    nao: usize,
    naux: usize,
    b: Vec<f64>,
    root: Root,
}

/// The metric's inverse as a square root, `(P|Q)⁻¹ = W Wᵀ`, `naux × naux`.
#[derive(Clone)]
enum Root {
    /// `W = L⁻ᵀ`, held as the lower Cholesky factor `L`.
    Cholesky(Vec<f64>),
    /// `W = U λ^(-1/2)` over the kept directions, a dropped one's column 0.
    Spectral(Vec<f64>),
}

impl Root {
    /// `X ← Wᵀ X`, `x` of `naux` rows.
    fn transpose_times(&self, naux: usize, x: &mut [f64]) {
        let ncols = x.len() / naux;
        match self {
            Root::Cholesky(l) => solve_lower(l, naux, x, ncols),
            Root::Spectral(w) => times(
                MatRef::from_column_major_slice(w, naux, naux).transpose(),
                x,
            ),
        }
    }

    /// `X ← W X`, `x` of `naux` rows.
    fn times(&self, naux: usize, x: &mut [f64]) {
        let ncols = x.len() / naux;
        match self {
            Root::Cholesky(l) => solve_lower_transpose(l, naux, x, ncols),
            Root::Spectral(w) => times(MatRef::from_column_major_slice(w, naux, naux), x),
        }
    }
}

/// `X ← W X`, `w` square, `x` of its order's rows.
fn times(w: MatRef<'_, f64>, x: &mut [f64]) {
    let n = w.nrows();
    let product = w * MatRef::from_column_major_slice(x, n, x.len() / n);
    for (j, column) in x.chunks_exact_mut(n).enumerate() {
        for (x, value) in column.iter_mut().zip(product.col(j).iter()) {
            *x = *value;
        }
    }
}

impl Fit {
    /// The fit of `basis` in `aux`: the tensor (`three_center::tensor_into`)
    /// and the metric (`df_metric::metric`), each set used as it holds its
    /// coefficients (place both `primitive_normalized()`), and the metric's
    /// Cholesky factor solved into the tensor.
    ///
    /// # Errors
    ///
    /// [`Error::numerical`] if the metric is not positive definite (a
    /// fitting set linearly dependent to working precision).
    pub fn new(basis: &BasisSet, aux: &BasisSet) -> Result<Fit> {
        let (nao, naux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
        let npairs = pair_count(nao);
        let mut b = vec![0.0; npairs * naux];
        tensor_into(basis, aux, &mut b);
        let l = cholesky(&unpack_lower(naux, &metric(aux)), naux).map_err(|e| {
            Error::numerical(format!(
                "the fitting set's metric (P|Q), n = {naux}, has no Cholesky factor: {e}"
            ))
        })?;
        solve_lower(&l, naux, &mut b, npairs);
        let root = Root::Cholesky(l);
        Ok(Fit { nao, naux, b, root })
    }

    /// The fit of the integrals under `operator`, in the same set:
    /// [`Fit::new`]'s at [`Operator::Coulomb`], and at a long-range one over
    /// the metric's directions above [`LONG_RANGE_FLOOR`] (the module's
    /// "Under another operator"). [`exchange`] is then the operator's K.
    ///
    /// # Errors
    ///
    /// As [`Fit::new`], and [`Error::numerical`] if the metric's
    /// eigensolve does not converge.
    pub fn with_operator(basis: &BasisSet, aux: &BasisSet, operator: Operator) -> Result<Fit> {
        if operator == Operator::Coulomb {
            return Fit::new(basis, aux);
        }
        let (nao, naux) = (basis.nao_sphe() as usize, aux.nao_sphe() as usize);
        let mut b = vec![0.0; pair_count(nao) * naux];
        tensor_into_with(basis, aux, operator, &mut b);
        let (values, mut w) = eigh(&unpack_lower(naux, &metric_with(aux, operator)), naux)?;
        for (column, &value) in w.chunks_exact_mut(naux).zip(&values) {
            let scale = if value > LONG_RANGE_FLOOR {
                value.sqrt().recip()
            } else {
                0.0
            };
            column.iter_mut().for_each(|u| *u *= scale);
        }
        let root = Root::Spectral(w);
        root.transpose_times(naux, &mut b);
        Ok(Fit { nao, naux, b, root })
    }

    /// The orbital functions, `nao`.
    #[must_use]
    pub fn nao(&self) -> usize {
        self.nao
    }

    /// The fitting functions, `naux`.
    #[must_use]
    pub fn naux(&self) -> usize {
        self.naux
    }

    /// `B`, column-major `naux × pair_count(nao)`: `B_R,μν` at
    /// `lower_index(μ, ν) * naux + R`, `ν <= μ` (the module's "The
    /// layout").
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.b
    }

    /// The fitting coefficients `C = (P|Q)⁻¹ (Q|μν) = L⁻ᵀ B` (`W B`), in `B`'s
    /// layout: what a derivative of the fitted integrals contracts with.
    #[must_use]
    pub fn fitting_coefficients(&self) -> Vec<f64> {
        let mut c = self.b.clone();
        self.root.times(self.naux, &mut c);
        c
    }

    /// `X ← L⁻¹ X` (`Wᵀ X`) in place, `x` column-major `naux × ncols`: `B`'s solve,
    /// of another tensor.
    pub(crate) fn solve_lower(&self, x: &mut [f64]) {
        self.root.transpose_times(self.naux, x);
    }

    /// `X ← (P|Q)⁻¹ X` (`W Wᵀ X`) in place, `x` column-major `naux × ncols`.
    pub(crate) fn solve(&self, x: &mut [f64]) {
        self.root.transpose_times(self.naux, x);
        self.root.times(self.naux, x);
    }

    fn matrix(&self) -> MatRef<'_, f64> {
        MatRef::from_column_major_slice(&self.b, self.naux, pair_count(self.nao))
    }
}

impl std::fmt::Debug for Fit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Fit")
            .field("nao", &self.nao)
            .field("naux", &self.naux)
            .finish_non_exhaustive()
    }
}

/// The fitted Coulomb and exchange matrices `(J, K)` of the symmetric
/// column-major `nao × nao` `density`, each column-major `nao × nao` and
/// symmetric. Only `density`'s lower triangle is read; it need not be
/// positive.
#[debug_requires(eq!(density.len(), fit.nao * fit.nao), "density is nao × nao")]
#[must_use]
pub fn jk(fit: &Fit, density: &[f64]) -> (Vec<f64>, Vec<f64>) {
    (coulomb(fit, density), symmetric_exchange(fit, density))
}

/// [`jk`]'s J alone, `J = Bᵀ (B d)`, `d` the density's lower triangle packed with its
/// off-diagonal elements doubled (`(μν)` and `(νμ)` are one pair). What
/// `rhf` builds alone when no exchange enters its Fock matrix.
#[debug_requires(eq!(density.len(), fit.nao * fit.nao), "density is nao × nao")]
#[must_use]
pub fn coulomb(fit: &Fit, density: &[f64]) -> Vec<f64> {
    let n = fit.nao;
    let mut packed = Mat::<f64>::zeros(pair_count(n), 1);
    for nu in 0..n {
        for mu in nu..n {
            let weight = if mu == nu { 1.0 } else { 2.0 };
            packed[(lower_index(mu, nu), 0)] = weight * density[mu + n * nu];
        }
    }
    let b = fit.matrix();
    let fitted = b * &packed;
    let j = b.transpose() * &fitted;
    let mut out = vec![0.0; n * n];
    for nu in 0..n {
        for mu in nu..n {
            let value = j[(lower_index(mu, nu), 0)];
            out[mu + n * nu] = value;
            out[nu + n * mu] = value;
        }
    }
    out
}

/// The fitted exchange matrix `K_μν = Σ_R Σ_λσ B_R,μλ D_λσ B_R,σν` of any
/// column-major `nao × nao` `density` (`D_λσ` at `λ + nao σ`), column-major
/// `nao × nao`: every element of `density` is read, and `K` is returned as
/// summed, not symmetrised.
#[debug_requires(eq!(density.len(), fit.nao * fit.nao), "density is nao × nao")]
#[must_use]
pub fn exchange(fit: &Fit, density: &[f64]) -> Vec<f64> {
    let n = fit.nao;
    let k = exchange_sum(fit, MatRef::from_column_major_slice(density, n, n));
    let mut out = Vec::with_capacity(n * n);
    for j in 0..n {
        out.extend(k.col(j).iter().copied());
    }
    out
}

/// [`jk`]'s K: of `density`'s lower triangle, symmetrised.
pub(crate) fn symmetric_exchange(fit: &Fit, density: &[f64]) -> Vec<f64> {
    let n = fit.nao;
    let d = Mat::from_fn(n, n, |i, j| density[i.max(j) + n * i.min(j)]);
    let k = exchange_sum(fit, d.as_ref());
    let mut out = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            out[i + n * j] = 0.5 * (k[(i, j)] + k[(j, i)]);
        }
    }
    out
}

/// `Σ_R B_R D B_R`, `B_R` the fitting function `R`'s symmetric `nao × nao`
/// slice, summed by [`CHUNK`]s in order.
fn exchange_sum(fit: &Fit, d: MatRef<'_, f64>) -> Mat<f64> {
    let (n, naux) = (fit.nao, fit.naux);
    let functions: Vec<usize> = (0..naux).collect();
    let partials: Vec<Mat<f64>> = functions
        .par_chunks(CHUNK)
        .map(|chunk| {
            let mut sum = Mat::<f64>::zeros(n, n);
            for &r in chunk {
                let slice = Mat::from_fn(n, n, |i, j| {
                    fit.b[lower_index(i.max(j), i.min(j)) * naux + r]
                });
                let left = &slice * d;
                sum += &left * &slice;
            }
            sum
        })
        .collect();
    let mut k = Mat::<f64>::zeros(n, n);
    for partial in &partials {
        k += partial;
    }
    k
}
