//! The nuclear gradient of the DLU core Hamiltonian's energy,
//! `E = Σ_μν D_μν h_μν` over the contracted functions, for
//! [`Decoupling::Dlu`] (#5458; `notes/dlu_gradient.md` is the account).
//!
//! Each atom's `X_A` and `R_A` are its own atom's X2C ([`crate::dlu`]) and
//! do not move with the geometry, so only the molecule's `V`, `T` and
//! `W = p·Vp` over the uncontracted primitives are differentiated:
//!
//! ```text
//! ∂h_AB = R_A† [ ∂V_AB + ∂T_AB X_B + X_A† ∂T_AB + X_A† ( ∂W_AB/4c² − ∂T_AB ) X_B ] R_B
//! ```
//!
//! With `D_u = P D Pᵀ` (the density carried to the uncontracted set by
//! the contraction `P`) and `G = R D_u Rᵀ`,
//!
//! ```text
//! ∂E = Σ G ⊙ ∂V + Σ (X G + G Xᵀ − X G Xᵀ) ⊙ ∂T + Σ (X G Xᵀ / 4c²) ⊙ ∂W
//! ```
//!
//! three contractions of derivative integrals: `fb-integrals-host`'s
//! `potential_en_gradient` and [`kinetic_gradient`] and
//! [`crate::pvp_gradient::pvp_gradient`] for `W`, or, for `parts` with
//! Gaussian nuclei, V's and `W`'s of [`crate::gaussian_nucleus_gradient`]
//! ([`crate::dlu_gaussian_derivatives`]). `S` does not enter and no
//! eigenproblem is differentiated. [`Decoupling::AtomicX`] is refused:
//! its `R` is the molecule's and has a response.

use contracts::debug_requires;
use faer::{Mat, MatRef};
use fb_basis::molecule::Molecule;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_integrals_host::t_kinetic_gradient::kinetic_gradient;

use crate::dlu::{Decoupling, DluParts};
use crate::dlu_gaussian_derivatives::nuclear_gradient;

/// `Σ_μν D_μν ∂h_μν/∂R_Ak` of the DLU core Hamiltonian `parts` holds
/// ([`crate::dlu::dlu_parts`] or [`crate::dlu::dlu_parts_gaussian`] with
/// [`Decoupling::Dlu`], the nuclei those of `parts`) on `molecule`, the
/// molecule `parts` was built on, at speed of light `c`: `3 n_atom`
/// numbers, atom `A`'s `k` at `3 A + k`. `d` is column-major `n × n` over
/// the contracted functions, any real matrix (only its symmetric part
/// counts).
///
/// # Errors
///
/// [`Error::config`] if `parts` is [`Decoupling::AtomicX`]: its `R` is the
/// molecule's, which depends on the geometry, and this gradient carries no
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
pub fn dlu_gradient(parts: &DluParts, molecule: &Molecule, c: f64, d: &[f64]) -> Result<Vec<f64>> {
    if parts.decoupling == Decoupling::AtomicX {
        return Err(Error::config(
            "the DLU gradient takes Decoupling::Dlu: AtomicX's R is the molecule's and has a \
             response",
        ));
    }
    let [m_v, m_t, m_w] = weights(parts, c, d);
    let basis = &parts.uncontraction.basis;
    let [mut g, w] = nuclear_gradient(parts, molecule, [&m_v, &m_w]);
    for (g, (t, w)) in g
        .iter_mut()
        .zip(kinetic_gradient(basis, &m_t).into_iter().zip(w))
    {
        *g += t + w;
    }
    Ok(g)
}

/// The three `N × N` matrices `∂V`, `∂T` and `∂W` are contracted with:
/// `G`, `X G + G Xᵀ − X G Xᵀ` and `X G Xᵀ / 4c²`, `G = R P D Pᵀ Rᵀ`.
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
