//! The nuclear gradient of the molecular spin-free X2C core Hamiltonian
//! (#5456; `notes/x2c_gradient.md` is the account, the derivation
//! included).
//!
//! For a symmetric `D` over the working (contracted) basis,
//! `E(R) = Σ_μν D_μν h_μν(R)`, `h = Pᵀ h_X2C P` of [`crate::x2c`], and its
//! derivative by every nuclear coordinate. `h_X2C` depends on the
//! geometry through the uncontracted set's `S`, `T`, `V` and `W = p·Vp`,
//! directly and through `X` and `R`; the construction is run backwards
//! (reverse mode) from `G = P D Pᵀ`, the adjoint of `h_X2C`, to four
//! adjoint matrices `S̄`, `T̄`, `V̄`, `W̄` ([`adjoints`]), each contracted
//! once with its derivative integrals ([`x2c_gradient`]): `S`, `T`, `V`
//! by `fb-integrals-host`'s `*_gradient`, `W` by
//! [`crate::pvp_gradient::pvp_gradient`].
//!
//! - [`hamiltonian`]: `h_X2C` recomputed from an [`X2cParts`]' `S`, `T`,
//!   `V` and `W` alone, the forward function the adjoints are of (the
//!   operations of `x2c`'s own decoupling, in its order, so the same
//!   matrix; `tests/x2c_gradient.rs` holds it to `x2c_parts`' `h`). It is
//!   what a check of the adjoints differences, at inputs no integral made.
//! - [`adjoints`]: `(S̄, T̄, V̄, W̄)` with
//!   `⟨G, δh_X2C⟩ = ⟨S̄, δS⟩ + ⟨T̄, δT⟩ + ⟨V̄, δV⟩ + ⟨W̄, δW⟩`.
//! - [`x2c_gradient`]: the two and the derivative integrals, `3 n_atom`
//!   numbers at `3 A + k`.
//!
//! The decoupling's adjoint needs only the eigenvalue differences between
//! the positive- and the negative-energy solutions, `ε₊ − ε₋ ≳ 2c²`:
//! `X` is unchanged by any mixing within the positive block, so no
//! denominator between two positive (or two negative) eigenvalues appears,
//! and degenerate levels need no care.
//!
//! Matrices are column-major `Vec<f64>`, `N × N` over the uncontracted
//! set, `n × n` over the contracted one.

use contracts::debug_requires;
use faer::linalg::solvers::Solve;
use faer::{Mat, MatRef};
use fb_basis::BasisStamp;
use fb_basis::molecule::Molecule;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_integrals_host::s_overlap_gradient::overlap_gradient;
use fb_integrals_host::t_kinetic_gradient::kinetic_gradient;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_gradient::potential_en_gradient;

use crate::atomic::Renormalization;
use crate::linalg::{eigh, eigh_generalized};
use crate::pvp_gradient::pvp_gradient;
use crate::x2c::{X2cParts, uncontraction, x2c_parts};

/// The adjoints of `h_X2C`'s four inputs, each column-major `N × N` and
/// symmetric: `⟨G, δh_X2C⟩ = Σ ⟨Ō, δO⟩` over `O = S, T, V, W` for every
/// symmetric tangent ([`adjoints`]).
#[derive(Clone, Debug)]
pub struct Adjoints {
    /// `S̄`.
    pub s: Vec<f64>,
    /// `T̄`.
    pub t: Vec<f64>,
    /// `V̄`.
    pub v: Vec<f64>,
    /// `W̄`, the adjoint of `W = p·Vp` itself (not of `W/4c²`).
    pub w: Vec<f64>,
}

/// `h_X2C`, column-major `N × N`, recomputed from `parts`' `n`, `s`, `t`,
/// `v` and `w` alone at speed of light `c` (its other fields are not
/// read): the forward function [`adjoints`] differentiates.
///
/// # Errors
///
/// [`Error::numerical`] as [`x2c_parts`]': the metric or S not positive
/// definite, an eigendecomposition not converging, or `C_L` singular.
#[debug_requires(c > 0.0, "c is a speed")]
pub fn hamiltonian(parts: &X2cParts, c: f64) -> Result<Vec<f64>> {
    Ok(to_vec(&Forward::new(parts, c)?.h))
}

/// The adjoints `(S̄, T̄, V̄, W̄)` of `parts`' `s`, `t`, `v`, `w` (its other
/// fields are not read) at speed of light `c`, for the adjoint `g` of
/// `h_X2C`, column-major `N × N` (only its symmetric part counts): the
/// four matrices whose pairing with a tangent of the inputs is `⟨g,
/// δh_X2C⟩`, the derivative of [`hamiltonian`] along it.
///
/// # Errors
///
/// [`hamiltonian`]'s, or `S` or `S^{−1/2} S̃ S^{−1/2}` failing their
/// eigendecomposition.
#[debug_requires(c > 0.0, "c is a speed")]
#[debug_requires(eq!(g.len(), parts.n * parts.n), "g is N × N")]
pub fn adjoints(parts: &X2cParts, g: &[f64], c: f64) -> Result<Adjoints> {
    let forward = Forward::new(parts, c)?;
    forward.reverse(parts, g, c)
}

/// `Σ_A,k ∂/∂R_Ak Σ_μν D_μν h_μν` of `stamp`'s spin-free X2C core
/// Hamiltonian on `molecule` at speed of light `c`, `3 n_atom` numbers at
/// `3 A + k`, for `d` column-major `n × n` over `stamp`'s contracted
/// functions (only its symmetric part counts): the derivative of `⟨D,
/// x2c_core_hamiltonian(stamp, molecule, c)⟩`.
///
/// # Errors
///
/// [`crate::x2c::x2c_core_hamiltonian`]'s and [`adjoints`]'.
#[debug_requires(c > 0.0, "c is a speed")]
pub fn x2c_gradient(
    stamp: &BasisStamp,
    molecule: &Molecule,
    d: &[f64],
    c: f64,
) -> Result<Vec<f64>> {
    let unc = uncontraction(stamp, molecule)?;
    if d.len() != unc.n_contracted * unc.n_contracted {
        return Err(Error::config(format!(
            "d has {} elements, the contracted set {} AOs",
            d.len(),
            unc.n_contracted
        )));
    }
    let charges = point_charges(molecule);
    let parts = x2c_parts(&unc.basis, &charges, c)?;
    let (big, small) = (unc.n_uncontracted, unc.n_contracted);
    let p = MatRef::from_column_major_slice(&unc.p, big, small);
    let d = MatRef::from_column_major_slice(d, small, small);
    let g = to_vec(&(p * d * p.transpose()));
    let bar = adjoints(&parts, &g, c)?;
    let terms = [
        overlap_gradient(&unc.basis, &bar.s),
        kinetic_gradient(&unc.basis, &bar.t),
        potential_en_gradient(&unc.basis, &charges, &bar.v),
        pvp_gradient(&unc.basis, &charges, &bar.w),
    ];
    let mut out = vec![0.0; 3 * molecule.atoms().len()];
    for term in &terms {
        for (o, t) in out.iter_mut().zip(term) {
            *o += t;
        }
    }
    Ok(out)
}

/// Every intermediate of the forward construction the reverse pass reads.
struct Forward {
    n: usize,
    /// The `2N` eigenvalues, ascending, and `M̂`-orthonormal eigenvectors
    /// of the problem in `(C_L, D)` variables.
    values: Vec<f64>,
    vectors: Mat<f64>,
    x: Mat<f64>,
    /// `W/4c² − T`.
    lower: Mat<f64>,
    /// `S̃ = S + Xᵀ T X / 2c²`.
    modified: Mat<f64>,
    /// `R` and what it is formed from, in S's eigenbasis.
    renormalization: Renormalization,
    /// `V + T X + Xᵀ T + Xᵀ (W/4c² − T) X`.
    h_fw: Mat<f64>,
    h: Mat<f64>,
    /// The spectral decomposition of `renormalization.middle`.
    middle_eigen: (Vec<f64>, Mat<f64>),
}

impl Forward {
    /// `x2c`'s decoupling of `parts`' four inputs, the same operations in
    /// the same order, keeping what the reverse pass needs.
    fn new(parts: &X2cParts, c: f64) -> Result<Self> {
        let n = parts.n;
        let m = |a: &[f64]| MatRef::from_column_major_slice(a, n, n).to_owned();
        let (sm, tm, vm, wm) = (m(&parts.s), m(&parts.t), m(&parts.v), m(&parts.w));
        let c2 = c * c;
        let n2 = 2 * n;
        let w4 = &wm * faer::Scale(0.25 / c2);
        let lower = &w4 - &tm;
        let small_metric = &tm * faer::Scale(0.5 / c2);
        let upper = &vm + &tm + &w4;
        let large_metric = &sm + &small_metric;
        let hamiltonian = Mat::from_fn(n2, n2, |i, j| match (i < n, j < n) {
            (true, true) => upper[(i, j)],
            (true, false) => w4[(i, j - n)],
            (false, true) => w4[(i - n, j)],
            (false, false) => lower[(i - n, j - n)],
        });
        let metric = Mat::from_fn(n2, n2, |i, j| match (i < n, j < n) {
            (true, true) => large_metric[(i, j)],
            (true, false) => small_metric[(i, j - n)],
            (false, true) => small_metric[(i - n, j)],
            (false, false) => small_metric[(i - n, j - n)],
        });
        let (values, vectors) = eigh_generalized(&to_vec(&hamiltonian), &to_vec(&metric), n2)?;
        let vectors = MatRef::from_column_major_slice(&vectors, n2, n2).to_owned();
        let large = vectors.submatrix(0, n, n, n);
        let difference = vectors.submatrix(n, n, n, n);
        let x = large
            .transpose()
            .partial_piv_lu()
            .solve(difference.transpose())
            .transpose()
            + Mat::<f64>::identity(n, n);
        if !x.as_ref().is_all_finite() {
            return Err(Error::numerical("the positive-energy C_L is singular"));
        }
        let tx = &tm * &x;
        let modified = &sm + x.transpose() * &tx * faer::Scale(0.5 / c2);
        let renormalization = Renormalization::new(&parts.s, &modified)?;
        let r = &renormalization.r;
        let h_fw = &vm + &tx + tx.transpose() + x.transpose() * &lower * &x;
        let h = r.transpose() * &h_fw * r;
        let (mu, w) = eigh(&renormalization.middle, n)?;
        Ok(Forward {
            n,
            middle_eigen: (mu, m(&w)),
            values,
            vectors,
            x,
            lower,
            modified,
            renormalization,
            h_fw,
            h,
        })
    }

    /// The reverse pass from `h_X2C`'s adjoint `g` (`notes/x2c_gradient.md`,
    /// "The derivation", step by step).
    fn reverse(&self, parts: &X2cParts, g: &[f64], c: f64) -> Result<Adjoints> {
        let n = self.n;
        let c2 = c * c;
        let tm = MatRef::from_column_major_slice(&parts.t, n, n);
        let g = symmetric(MatRef::from_column_major_slice(g, n, n));
        let x = &self.x;
        let Renormalization {
            lambda,
            u,
            middle_inverse_half: mi,
            r,
            ..
        } = &self.renormalization;

        // 1. h = Rᵀ h_FW R.
        let a = r * &g * r.transpose();
        let r_bar = &self.h_fw * r * &g * faer::Scale(2.0);

        // 2. h_FW = V + T X + Xᵀ T + Xᵀ (W/4c² − T) X.
        let xax = x * &a * x.transpose();
        let mut v_bar = a.clone();
        let mut t_bar = &a * x.transpose() + x * &a - &xax;
        let mut w_bar = &xax * faer::Scale(0.25 / c2);
        let mut x_bar = (tm * &a + &self.lower * x * &a) * faer::Scale(2.0);

        // 3. R = S^{−1/2} M^{−1/2} S^{1/2}, M = S^{−1/2} S̃ S^{−1/2}, in S's
        // eigenbasis, where S^{±1/2} are the diagonals `si` and `sh`.
        let to_eigen = |m: &Mat<f64>| u.transpose() * m * u;
        let scale = |f: &dyn Fn(usize, usize) -> f64, m: &Mat<f64>| {
            Mat::from_fn(n, n, |i, j| f(i, j) * m[(i, j)])
        };
        let sh: Vec<f64> = lambda.iter().map(|l| l.sqrt()).collect();
        let si: Vec<f64> = sh.iter().map(|l| 1.0 / l).collect();
        let r_bar = to_eigen(&r_bar);
        let modified = to_eigen(&self.modified);
        let mi_bar = scale(&|i, j| si[i] * sh[j], &r_bar);
        let middle_bar = matrix_function_adjoint(&self.middle_eigen, &mi_bar, inverse_sqrt_divided);
        let si_bar = scale(&|_, j| sh[j], &r_bar) * mi
            + scale(&|_, j| si[j], &middle_bar) * &modified
            + &modified * scale(&|i, _| si[i], &middle_bar);
        let sh_bar = mi * scale(&|i, _| si[i], &r_bar);
        let modified_bar = scale(&|i, j| si[i] * si[j], &middle_bar);
        let s_bar = &modified_bar
            + scale(&|i, j| inverse_sqrt_divided(lambda[i], lambda[j]), &si_bar)
            + scale(&|i, j| sqrt_divided(lambda[i], lambda[j]), &sh_bar);
        let modified_bar = symmetric((u * &modified_bar * u.transpose()).as_ref());
        let mut s_bar = u * &s_bar * u.transpose();

        // 4. S̃ = S + Xᵀ T X / 2c².
        t_bar += x * &modified_bar * x.transpose() * faer::Scale(0.5 / c2);
        x_bar += tm * x * &modified_bar * faer::Scale(1.0 / c2);

        // 5. X = 1 + D C_L⁻¹, [C_L; D] the positive-energy eigenvectors.
        let n2 = 2 * n;
        let large = self.vectors.submatrix(0, n, n, n);
        // Z = X̄ C_L⁻ᵀ, as C_L Zᵀ = X̄ᵀ.
        let z = large
            .partial_piv_lu()
            .solve(x_bar.transpose())
            .transpose()
            .to_owned();
        if !z.as_ref().is_all_finite() {
            return Err(Error::numerical("the positive-energy C_L is singular"));
        }
        let x_minus_one = x - Mat::<f64>::identity(n, n);
        let top = -(x_minus_one.transpose() * &z);
        let y_bar = Mat::from_fn(
            n2,
            n,
            |i, j| if i < n { top[(i, j)] } else { z[(i - n, j)] },
        );
        let negative = self.vectors.submatrix(0, 0, n2, n);
        let positive = self.vectors.submatrix(0, n, n2, n);
        let q = negative.transpose() * &y_bar;
        let f = Mat::from_fn(n, n, |k, j| {
            q[(k, j)] / (self.values[n + j] - self.values[k])
        });
        let fe = Mat::from_fn(n, n, |k, j| f[(k, j)] * self.values[n + j]);
        let h_hat_bar = symmetric((negative * &f * positive.transpose()).as_ref());
        let m_hat_bar = -symmetric((negative * &fe * positive.transpose()).as_ref());
        let block = |m: &Mat<f64>, i: usize, j: usize| m.submatrix(i * n, j * n, n, n).to_owned();
        let (h11, h12, h21, h22) = (
            block(&h_hat_bar, 0, 0),
            block(&h_hat_bar, 0, 1),
            block(&h_hat_bar, 1, 0),
            block(&h_hat_bar, 1, 1),
        );
        let m_sum = block(&m_hat_bar, 0, 0)
            + block(&m_hat_bar, 0, 1)
            + block(&m_hat_bar, 1, 0)
            + block(&m_hat_bar, 1, 1);
        v_bar += &h11;
        t_bar += &h11 - &h22 + m_sum * faer::Scale(0.5 / c2);
        w_bar += (&h11 + &h12 + &h21 + &h22) * faer::Scale(0.25 / c2);
        s_bar += block(&m_hat_bar, 0, 0);

        Ok(Adjoints {
            s: to_vec(&symmetric(s_bar.as_ref())),
            t: to_vec(&symmetric(t_bar.as_ref())),
            v: to_vec(&symmetric(v_bar.as_ref())),
            w: to_vec(&symmetric(w_bar.as_ref())),
        })
    }
}

/// The adjoint of `A ↦ f(A)` for the symmetric `A = U diag(λ) Uᵀ`
/// (`eigen`), at the output's adjoint `bar`: `U (Γ ∘ Uᵀ bar U) Uᵀ`, `Γ`
/// the divided differences `(f(λᵢ) − f(λⱼ)) / (λᵢ − λⱼ)` (`f'(λᵢ)` at
/// `i = j`) that `divided` gives in closed form.
fn matrix_function_adjoint(
    eigen: &(Vec<f64>, Mat<f64>),
    bar: &Mat<f64>,
    divided: fn(f64, f64) -> f64,
) -> Mat<f64> {
    let (lambda, u) = eigen;
    let inner = u.transpose() * bar * u;
    let n = lambda.len();
    let weighted = Mat::from_fn(n, n, |i, j| inner[(i, j)] * divided(lambda[i], lambda[j]));
    u * weighted * u.transpose()
}

/// The divided difference of `λ^{−1/2}`: `−1 / (√a √b (√a + √b))`,
/// no cancellation, `−½ a^{−3/2}` at `a = b`.
fn inverse_sqrt_divided(a: f64, b: f64) -> f64 {
    let (ra, rb) = (a.sqrt(), b.sqrt());
    -1.0 / (ra * rb * (ra + rb))
}

/// The divided difference of `λ^{1/2}`: `1 / (√a + √b)`.
fn sqrt_divided(a: f64, b: f64) -> f64 {
    1.0 / (a.sqrt() + b.sqrt())
}

/// `(M + Mᵀ) / 2`.
fn symmetric(m: MatRef<'_, f64>) -> Mat<f64> {
    (m + m.transpose()) * faer::Scale(0.5)
}

/// `m`'s elements, column-major.
fn to_vec(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        out.extend(m.col(j).iter().copied());
    }
    out
}
