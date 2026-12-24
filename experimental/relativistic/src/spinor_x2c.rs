//! The molecule's two-component one-electron X2C core Hamiltonian, the
//! spin-orbit term kept in the decoupling (#6164; `notes/spinor_x2c.md` is
//! the account), and the matrix convention every two-component module
//! shares.
//!
//! # A two-component matrix
//!
//! Over `n` functions it is a `2n × 2n` `&[c64]` (`faer::c64`, what
//! [`crate::linalg::eigh_hermitian`] takes), column-major, all alpha
//! functions then all beta (PySCF's GHF order): with `s`, `t` 0 for alpha
//! and 1 for beta, `⟨μ s| M |ν t⟩` is at `(μ + s n) + (ν + t n) 2n`, so
//! `M = [[M_aa, M_ab], [M_ba, M_bb]]`. `σ ⊗ A` has blocks `σ_st A`. A
//! `faer::MatRef::from_column_major_slice(m, 2 * n, 2 * n)` is the view to
//! multiply with. The helpers:
//!
//! - [`spin_diagonal`]: `1 ⊗ A` of a real spin-free matrix;
//! - [`spin_block`]: one `M_st`;
//! - [`add_spin_orbit`]: `M += (i/2) Σ_k σ_k ⊗ h^k` for the crate's real
//!   antisymmetric triple `h^k` ([`crate::x2c_soc`], [`crate::x2c_amfi`]),
//!   the operator `i Σ_k s_k h^k`. The 1/2 is `s = σ/2`; without it the
//!   coupling is doubled;
//! - [`contract`]: `(1 ⊗ P)ᵀ M (1 ⊗ P)`;
//! - [`time_reversed`]: `Θ M Θ⁻¹`, `Θ = −iσ_y K`, which is `M` for every
//!   operator without a magnetic field.
//!
//! # The Hamiltonian
//!
//! [`crate::x2c`]'s equations with every matrix two-component. The small
//! component's block of the modified Dirac problem is
//!
//! ```text
//! W = (σ·p) V (σ·p) = 1 ⊗ p·Vp + i Σ_k σ_k ⊗ (pV×p)_k,
//! ```
//!
//! both parts folded from the nine components of [`crate::pvp`] or
//! [`crate::gaussian_nucleus`] ([`integrals`]). [`decouple`] solves the
//! complex pencil of dimension `4N` over the uncontracted set in
//! [`crate::x2c`]'s variables `(C_L, C_S − C_L)` ("Numerics" there), and
//! gives `X`, `R` and `h` ([`SpinorX2c`]); [`transformed`] is the last step
//! alone, `h` of any `X` and `R`, for a decoupling put together from
//! atoms' blocks. [`spinor_core_hamiltonian`] is the whole, contracted:
//! PySCF's `scf.GHF(mol).x2c1e().get_hcore()`. An isolated atom's `X` and
//! `R` are [`decouple`]'s for the one-atom molecule.
//!
//! **Numerics.** With `G = C_L† S C_L`, `C_L⁻¹ = G⁻¹ C_L† S` and
//! `R = C_L G^{−1/2} C_L† S` exactly (`notes/spinor_x2c.md`, "X and R
//! without an inverse root of S"). `G` holds the large components' share
//! of each solution's norm and stays well conditioned where S does not (TlH's
//! `cond(S)` is 4.2e12), so neither S nor `C_L` is inverted. Both `X` and `R` commute with `Θ`; the eigenvectors of a
//! Kramers pair come out mixed at rounding times `cond(S)`, so each is
//! replaced by its time-reversal-even part, and `h` inherits the symmetry
//! to rounding.

use contracts::debug_requires;
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::{Mat, MatRef, Par, Side, c64};
use fb_basis::molecule::Molecule;
use fb_basis::{BasisSet, BasisStamp};
use fb_core::error_handling::{Error, Result};
use fb_core::{eq, lt};
use fb_integrals_host::s_overlap::overlap;
use fb_integrals_host::t_kinetic::kinetic;
use fb_integrals_host::v_potential_en::{point_charges, potential_en};

use crate::gaussian_nucleus;
use crate::linalg::{eigh_hermitian, unpack_lower};
use crate::pvp::{components, pvp, pvxp};
use crate::x2c::{Uncontraction, uncontraction};

/// How a molecule's nuclei are charged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NuclearModel {
    /// Point charges.
    Point,
    /// [`gaussian_nucleus::nuclei`]'s Gaussian charges.
    Gaussian,
}

/// The real one-electron matrices the two-component X2C is made of, over
/// an uncontracted set of `N` functions, each column-major `N × N`.
#[derive(Clone, Debug)]
pub struct Integrals {
    /// `N`.
    pub n: usize,
    /// The overlap.
    pub s: Vec<f64>,
    /// The kinetic energy, `−½ ∇²`.
    pub t: Vec<f64>,
    /// The attraction to the nuclei.
    pub v: Vec<f64>,
    /// `p·Vp`, the spin-free part of W.
    pub pvp: Vec<f64>,
    /// `(pV×p)_k`, real antisymmetric: W's spin-orbit part is
    /// `i Σ_k σ_k ⊗ (pV×p)_k`.
    pub pvxp: [Vec<f64>; 3],
}

/// The two-component X2C over the uncontracted set: `X`, `R` and `h`, each
/// a two-component matrix over `N` functions (the module's convention).
#[derive(Clone, Debug)]
pub struct SpinorX2c {
    /// The integrals decoupled.
    pub integrals: Integrals,
    /// The decoupling `X = C_S C_L⁻¹` of the positive-energy solutions.
    pub x: Vec<c64>,
    /// The renormalization `R = S^{−1/2} (S^{−1/2} S̃ S^{−1/2})^{−1/2}
    /// S^{1/2}`, `S̃ = S + X† T X / 2c²`, `S` read as `1 ⊗ S`.
    pub r: Vec<c64>,
    /// `h` of [`transformed`] at this `X` and `R`.
    pub h: Vec<c64>,
}

/// `1 ⊗ A` of the real column-major `n × n` `a`.
#[must_use]
#[debug_requires(eq!(a.len(), n * n), "a is n × n")]
pub fn spin_diagonal(a: &[f64], n: usize) -> Vec<c64> {
    let mut out = vec![c64::new(0.0, 0.0); 4 * n * n];
    for j in 0..n {
        for i in 0..n {
            let value = c64::new(a[i + j * n], 0.0);
            out[i + j * 2 * n] = value;
            out[(i + n) + (j + n) * 2 * n] = value;
        }
    }
    out
}

/// The block `M_st` of the two-component `m`, column-major `n × n`: `s` the
/// row's spin, `t` the column's, 0 for alpha and 1 for beta.
#[must_use]
#[debug_requires(eq!(m.len(), 4 * n * n), "m is 2n × 2n")]
#[debug_requires(lt!(s, 2) && lt!(t, 2), "a spin is 0 or 1")]
pub fn spin_block(m: &[c64], n: usize, s: usize, t: usize) -> Vec<c64> {
    let mut out = Vec::with_capacity(n * n);
    for j in 0..n {
        let start = s * n + (j + t * n) * 2 * n;
        out.extend_from_slice(&m[start..start + n]);
    }
    out
}

/// `m += (i/2) Σ_k σ_k ⊗ h^k`, the crate's spin-orbit triple `h` (real
/// antisymmetric, each column-major `n × n`) as the two-component operator
/// `i Σ_k s_k h^k`, `s = σ/2`.
#[debug_requires(eq!(m.len(), 4 * n * n), "m is 2n × 2n")]
#[debug_requires(h.iter().all(|h| h.len() == n * n), "each h^k is n × n")]
pub fn add_spin_orbit(m: &mut [c64], n: usize, h: &[Vec<f64>; 3]) {
    add_i_sigma(m, n, 0.5, h);
}

/// `(1 ⊗ P)ᵀ M (1 ⊗ P)`: the two-component `m` over the uncontracted set,
/// in the contracted functions.
#[must_use]
#[debug_requires(
    eq!(m.len(), 4 * uncontraction.n_uncontracted * uncontraction.n_uncontracted),
    "m is 2N × 2N"
)]
pub fn contract(uncontraction: &Uncontraction, m: &[c64]) -> Vec<c64> {
    let (big, small) = (uncontraction.n_uncontracted, uncontraction.n_contracted);
    let mut out = vec![c64::new(0.0, 0.0); 4 * small * small];
    for t in 0..2 {
        for s in 0..2 {
            let block = spin_block(m, big, s, t);
            let part = |pick: fn(&c64) -> f64| {
                uncontraction.contract(&block.iter().map(pick).collect::<Vec<_>>())
            };
            let (re, im) = (part(|z| z.re), part(|z| z.im));
            for j in 0..small {
                for i in 0..small {
                    out[(i + s * small) + (j + t * small) * 2 * small] =
                        c64::new(re[i + j * small], im[i + j * small]);
                }
            }
        }
    }
    out
}

/// `Θ M Θ⁻¹` of the two-component `m`, `Θ = −iσ_y K`:
/// `[[M_bb*, −M_ba*], [−M_ab*, M_aa*]]`. A time-reversal-even operator is
/// its own.
#[must_use]
#[debug_requires(eq!(m.len(), 4 * n * n), "m is 2n × 2n")]
pub fn time_reversed(m: &[c64], n: usize) -> Vec<c64> {
    let mut out = Vec::with_capacity(m.len());
    for t in 0..2 {
        for j in 0..n {
            for s in 0..2 {
                let start = (1 - s) * n + (j + (1 - t) * n) * 2 * n;
                let sign = if s == t { 1.0 } else { -1.0 };
                out.extend(
                    m[start..start + n]
                        .iter()
                        .map(|z| c64::new(sign * z.re, -sign * z.im)),
                );
            }
        }
    }
    out
}

/// The [`Integrals`] of `basis`, an uncontracted (or any linearly
/// independent) primitive-normalized set placed on `molecule`, in the field
/// of `molecule`'s nuclei charged as `model` says.
///
/// # Errors
///
/// [`gaussian_nucleus::nuclei`]'s, for [`NuclearModel::Gaussian`].
pub fn integrals(basis: &BasisSet, molecule: &Molecule, model: NuclearModel) -> Result<Integrals> {
    let n = basis.nao_sphe() as usize;
    let (v, g) = match model {
        NuclearModel::Point => {
            let charges = point_charges(molecule);
            (
                unpack_lower(n, &potential_en(basis, &charges)),
                components(basis, &charges),
            )
        }
        NuclearModel::Gaussian => {
            let charges = gaussian_nucleus::nuclei(molecule)?;
            (
                gaussian_nucleus::potential(basis, &charges),
                gaussian_nucleus::components(basis, &charges),
            )
        }
    };
    Ok(Integrals {
        n,
        s: unpack_lower(n, &overlap(basis)),
        t: unpack_lower(n, &kinetic(basis)),
        v,
        pvp: pvp(&g),
        pvxp: pvxp(&g),
    })
}

/// The two-component X2C of `integrals` at speed of light `c`: the modified
/// Dirac problem of dimension `4N`,
/// `[[V, T], [T, W/4c² − T]] C = [[S, 0], [0, T/2c²]] C ε`, its upper `2N`
/// (positive-energy) solutions `[C_L; C_S]`, and from them [`SpinorX2c`].
///
/// # Errors
///
/// [`Error::numerical`] if the metric is not positive definite, an
/// eigendecomposition does not converge, or `C_L` is singular.
#[debug_requires(c > 0.0, "c is a speed")]
pub fn decouple(integrals: Integrals, c: f64) -> Result<SpinorX2c> {
    let n = integrals.n;
    let m = 2 * n;
    let c2 = c * c;
    let s = square(&spin_diagonal(&integrals.s, n), m);
    let t = square(&spin_diagonal(&integrals.t, n), m);
    let v = square(&spin_diagonal(&integrals.v, n), m);
    let w4 = scaled(&square(&small_block(&integrals), m), 0.25 / c2);
    let small_metric = scaled(&t, 0.5 / c2);
    // Uᵀ H U and Uᵀ M U, U = [[1, 0], [1, 1]] (crate::x2c's "Numerics").
    let upper = &v + &t + &w4;
    let lower = &w4 - &t;
    let large_metric = &s + &small_metric;
    let vectors = positive_vectors(
        &two_by_two(&upper, &w4, &lower),
        &two_by_two(&large_metric, &small_metric, &small_metric),
    )?;
    let large = vectors.submatrix(0, 0, m, m);
    let difference = vectors.submatrix(m, 0, m, m);
    // G = C_L† S C_L, well conditioned; C_L⁻¹ = G⁻¹ C_L† S.
    let projector = (&s * large).adjoint().to_owned();
    let gram_inverse_half = inverse_sqrt_hermitian(&(&projector * large))?;
    let half = &gram_inverse_half * &projector;
    let x = difference * (&gram_inverse_half * &half) + Mat::<c64>::identity(m, m);
    let r = large * &half;
    let x = time_even(&to_vec(x.as_ref()), n);
    let r = time_even(&to_vec(r.as_ref()), n);
    let h = transformed(&integrals, &x, &r, c);
    Ok(SpinorX2c { integrals, x, r, h })
}

/// `h = R† [V + T X + X† T + X† (W/4c² − T) X] R` of `integrals` at any
/// two-component `x` and `r` over its `N` functions.
#[must_use]
#[debug_requires(c > 0.0, "c is a speed")]
#[debug_requires(eq!(x.len(), 4 * integrals.n * integrals.n), "x is 2N × 2N")]
#[debug_requires(eq!(r.len(), 4 * integrals.n * integrals.n), "r is 2N × 2N")]
pub fn transformed(integrals: &Integrals, x: &[c64], r: &[c64], c: f64) -> Vec<c64> {
    let (n, m) = (integrals.n, 2 * integrals.n);
    let x = MatRef::from_column_major_slice(x, m, m);
    let r = MatRef::from_column_major_slice(r, m, m);
    let t = square(&spin_diagonal(&integrals.t, n), m);
    let v = square(&spin_diagonal(&integrals.v, n), m);
    let lower = scaled(&square(&small_block(integrals), m), 0.25 / (c * c)) - &t;
    let tx = &t * x;
    let h = &v + &tx + tx.adjoint() + x.adjoint() * &lower * x;
    to_vec((r.adjoint() * &h * r).as_ref())
}

/// `stamp`'s two-component X2C core Hamiltonian on `molecule` at speed of
/// light `c`, `2n × 2n` over `stamp`'s contracted functions: [`contract`]
/// of [`decouple`]'s `h` over the [`uncontraction`].
///
/// # Errors
///
/// [`uncontraction`]'s, [`integrals`]' and [`decouple`]'s.
#[debug_requires(c > 0.0, "c is a speed")]
pub fn spinor_core_hamiltonian(
    stamp: &BasisStamp,
    molecule: &Molecule,
    c: f64,
    model: NuclearModel,
) -> Result<Vec<c64>> {
    let uncontraction = uncontraction(stamp, molecule)?;
    let x2c = decouple(integrals(&uncontraction.basis, molecule, model)?, c)?;
    Ok(contract(&uncontraction, &x2c.h))
}

/// `W = 1 ⊗ p·Vp + i Σ_k σ_k ⊗ (pV×p)_k`.
fn small_block(integrals: &Integrals) -> Vec<c64> {
    let mut w = spin_diagonal(&integrals.pvp, integrals.n);
    add_i_sigma(&mut w, integrals.n, 1.0, &integrals.pvxp);
    w
}

/// `m += i f Σ_k σ_k ⊗ h^k`: with `i σ_x = [[0, i], [i, 0]]`,
/// `i σ_y = [[0, 1], [−1, 0]]`, `i σ_z = [[i, 0], [0, −i]]`.
fn add_i_sigma(m: &mut [c64], n: usize, f: f64, [hx, hy, hz]: &[Vec<f64>; 3]) {
    for j in 0..n {
        for i in 0..n {
            let k = i + j * n;
            let (x, y, z) = (f * hx[k], f * hy[k], f * hz[k]);
            let (alpha, beta) = (j * 2 * n, (j + n) * 2 * n);
            m[i + alpha] += c64::new(0.0, z);
            m[i + n + alpha] += c64::new(-y, x);
            m[i + beta] += c64::new(y, x);
            m[i + n + beta] += c64::new(0.0, -z);
        }
    }
}

/// The upper half of the eigenvectors of the pencil `(h, metric)`, as
/// [`generalized_eigen`] orders them, cleared of the lower half's.
///
/// The solver's error is rounding times the largest eigenvalue, `2c²`, and
/// mixes the two halves by it; `X` is read off that mixing. The residual
/// `C₋†(H − ε M) C₊` is formed from the small elements themselves and holds
/// their digits, so one first-order step over the gap removes the error
/// (`notes/spinor_x2c.md`, "The limit").
fn positive_vectors(h: &Mat<c64>, metric: &Mat<c64>) -> Result<Mat<c64>> {
    let m = h.nrows() / 2;
    let (values, vectors) = generalized_eigen(h, metric)?;
    let negative = vectors.submatrix(0, 0, 2 * m, m);
    let positive = vectors.submatrix(0, m, 2 * m, m);
    let coupling = negative.adjoint() * (h * positive);
    let overlap = negative.adjoint() * (metric * positive);
    let mixing = Mat::from_fn(m, m, |i, j| {
        let (below, above) = (values[i], values[m + j]);
        (coupling[(i, j)] - overlap[(i, j)] * above) * (above - below).recip()
    });
    Ok(positive + negative * mixing)
}

/// The eigenvalues, ascending, and eigenvectors `C` of the Hermitian-definite
/// pencil `A C = S C ε`, `C† S C = 1`: [`crate::linalg::eigh_generalized`]
/// over complex matrices, `S = L L†` and `L⁻¹ A L⁻†` diagonalized.
fn generalized_eigen(a: &Mat<c64>, s: &Mat<c64>) -> Result<(Vec<f64>, Mat<c64>)> {
    let n = a.nrows();
    let llt = s
        .llt(Side::Lower)
        .map_err(|e| Error::numerical(format!("the metric is not positive definite: {e:?}")))?;
    let l = llt.L();
    // L⁻¹ A, then (L⁻¹ (L⁻¹ A)†)†, A Hermitian.
    let mut m = a.clone();
    solve_lower_triangular_in_place(l, m.as_mut(), Par::Seq);
    let mut m = m.adjoint().to_owned();
    solve_lower_triangular_in_place(l, m.as_mut(), Par::Seq);
    let (values, y) = eigh_hermitian(&to_vec(m.as_ref()), n)?;
    let mut c = square(&y, n);
    solve_upper_triangular_in_place(l.adjoint(), c.as_mut(), Par::Seq);
    Ok((values, c))
}

/// `S^{−1/2}` of the Hermitian positive-definite `s`.
fn inverse_sqrt_hermitian(s: &Mat<c64>) -> Result<Mat<c64>> {
    let n = s.nrows();
    let (values, u) = eigh_hermitian(&to_vec(s.as_ref()), n)?;
    if let Some(lambda) = values.iter().find(|&&lambda| lambda <= 0.0) {
        return Err(Error::numerical(format!(
            "the large components' overlap has the eigenvalue {lambda:e}"
        )));
    }
    let u = square(&u, n);
    let weighted = Mat::from_fn(n, n, |i, j| u[(i, j)] * values[j].sqrt().recip());
    Ok(weighted * u.adjoint())
}

/// `(M + Θ M Θ⁻¹)/2`, the time-reversal-even part of the two-component `m`.
fn time_even(m: &[c64], n: usize) -> Vec<c64> {
    m.iter()
        .zip(time_reversed(m, n))
        .map(|(a, b)| (a + b) * 0.5)
        .collect()
}

/// `[[a, b], [b, d]]`.
fn two_by_two(a: &Mat<c64>, b: &Mat<c64>, d: &Mat<c64>) -> Mat<c64> {
    let n = a.nrows();
    Mat::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
        (true, true) => a[(i, j)],
        (true, false) => b[(i, j - n)],
        (false, true) => b[(i - n, j)],
        (false, false) => d[(i - n, j - n)],
    })
}

/// `f a`.
fn scaled(a: &Mat<c64>, f: f64) -> Mat<c64> {
    a * faer::Scale(c64::new(f, 0.0))
}

/// The column-major `n × n` `a`, owned.
fn square(a: &[c64], n: usize) -> Mat<c64> {
    MatRef::from_column_major_slice(a, n, n).to_owned()
}

/// `m`'s elements, column-major.
fn to_vec(m: MatRef<'_, c64>) -> Vec<c64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        out.extend(m.col(j).iter().copied());
    }
    out
}
