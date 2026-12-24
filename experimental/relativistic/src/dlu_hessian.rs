//! The DLU core Hamiltonian's nuclear Hessian, second-derivative
//! integrals only and no response (#5647; `notes/dlu_hessian.md` is the
//! account).
//!
//! In [`Decoupling::Dlu`] each atom's `X_A` and `R_A` are its own atom's
//! X2C, constants of the geometry, and the contraction `P` is too, so
//! `E = Σ D ⊙ h` is linear in the molecule's `V`, `T` and `W = p·Vp` over
//! the uncontracted primitives with fixed weights
//! ([`crate::dlu_gradient`]):
//!
//! ```text
//! E = Σ G ⊙ V + Σ (X G + G Xᵀ − X G Xᵀ) ⊙ T + Σ (X G Xᵀ / 4c²) ⊙ W,   G = R P D Pᵀ Rᵀ
//! ```
//!
//! and its Hessian is the same three weights contracted with the
//! second-derivative integrals: `experimental/one_electron_hessians`'
//! `potential_hessian` and [`kinetic_hessian`], and
//! [`crate::pvp_hessian::pvp_hessian`] for `W`, or, for `parts` with
//! Gaussian nuclei, V's and `W`'s of
//! [`crate::gaussian_nucleus_hessian`]
//! ([`crate::dlu_gaussian_derivatives`]). `S` does not enter, nothing
//! is solved and no weight is differentiated. [`Decoupling::AtomicX`]
//! is refused: its `R` is the molecule's.

use contracts::debug_requires;
use faer::{Mat, MatRef};
use fb_basis::molecule::Molecule;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_one_electron_hessians::kinetic_hessian;

use crate::dlu::{Decoupling, DluParts};
use crate::dlu_gaussian_derivatives::nuclear_hessian;

/// `Σ_μν D_μν ∂²h_μν/∂R_Ak ∂R_Bl` of the DLU core Hamiltonian `parts`
/// holds ([`crate::dlu::dlu_parts`] or
/// [`crate::dlu::dlu_parts_gaussian`] with [`Decoupling::Dlu`], the
/// nuclei those of `parts`) on `molecule`, the molecule `parts` was
/// built on, at speed of light `c`: the symmetric `3 n_atom × 3 n_atom`
/// matrix, `(3 A + k, 3 B + l)` at `(3 A + k) 3 n_atom + 3 B + l`. `d`
/// is column-major `n × n` over the contracted functions, any real
/// matrix (only its symmetric part counts).
///
/// # Errors
///
/// [`Error::config`] if `parts` is [`Decoupling::AtomicX`]: its `R` is the
/// molecule's, which depends on the geometry, and this Hessian carries no
/// response.
#[debug_requires(c > 0.0, "c is a speed")]
#[debug_requires(
    eq!(molecule.atoms().len(), parts.atoms.len()),
    "molecule is the one parts was built on"
)]
#[debug_requires(
    eq!(d.len(), parts.uncontraction.n_contracted * parts.uncontraction.n_contracted),
    "d is n × n"
)]
pub fn dlu_hessian(parts: &DluParts, molecule: &Molecule, c: f64, d: &[f64]) -> Result<Vec<f64>> {
    if parts.decoupling == Decoupling::AtomicX {
        return Err(Error::config(
            "the DLU Hessian takes Decoupling::Dlu: AtomicX's R is the molecule's and has a \
             response",
        ));
    }
    let [m_v, m_t, m_w] = weights(parts, c, d);
    let basis = &parts.uncontraction.basis;
    let [mut h, w] = nuclear_hessian(parts, molecule, [&m_v, &m_w]);
    for (h, (t, w)) in h
        .iter_mut()
        .zip(kinetic_hessian(basis, &m_t).into_iter().zip(w))
    {
        *h += t + w;
    }
    Ok(h)
}

/// The three `N × N` matrices `∂²V`, `∂²T` and `∂²W` are contracted
/// with: `G`, `X G + G Xᵀ − X G Xᵀ` and `X G Xᵀ / 4c²`,
/// `G = R P D Pᵀ Rᵀ` (`dlu_gradient`'s, which keeps its own private).
fn weights(parts: &DluParts, c: f64, d: &[f64]) -> [Vec<f64>; 3] {
    let (big, small) = (parts.n, parts.uncontraction.n_contracted);
    let p = MatRef::from_column_major_slice(&parts.uncontraction.p, big, small);
    let d = MatRef::from_column_major_slice(d, small, small);
    let r = MatRef::from_column_major_slice(&parts.r, big, big);
    let x = MatRef::from_column_major_slice(&parts.x, big, big);
    let rp = r * p;
    let g = &rp * d * rp.transpose();
    let xg = x * &g;
    let xgx = &xg * x.transpose();
    let m_t = &xg + &g * x.transpose() - &xgx;
    let m_w = &xgx * faer::Scale(0.25 / (c * c));
    [to_vec(&g), to_vec(&m_t), to_vec(&m_w)]
}

/// `m`'s elements, column-major.
fn to_vec(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        out.extend(m.col(j).iter().copied());
    }
    out
}
