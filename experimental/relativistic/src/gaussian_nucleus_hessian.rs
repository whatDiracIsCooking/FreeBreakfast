//! The second nuclear derivatives of V and `p·Vp` when each nucleus is a
//! normalized Gaussian charge ([`crate::gaussian_nucleus`]), contracted
//! with a real `n × n` matrix `M` (`n = nao_sphe`):
//!
//! ```text
//! H_AB = sum_μν M_μν ∂²/∂R_A ∂R_B V_μν         ([`potential_hessian`])
//! H_AB = sum_μν M_μν ∂²/∂R_A ∂R_B (p·Vp)_μν    ([`pvp_hessian`])
//! ```
//!
//! symmetric `3 n_atom × 3 n_atom` matrices, `(3 A + k, 3 B + l)` at
//! `(3 A + k) 3 n_atom + 3 B + l`: the twins of
//! `fb_one_electron_hessians`' `potential_hessian` and of
//! [`crate::pvp_hessian::pvp_hessian`], on the host on rayon.
//!
//! **The derivative** is [`crate::gaussian_nucleus_gradient`]'s once more:
//! `ζ` does not move with the geometry and a term depends on `A - C` and
//! `B - C` alone, so the Hessian is the point charge's with its Hermite
//! Coulomb integrals at `q = p ζ / (p + ζ)` and times `sqrt(q / p)`. Both
//! are `crate::pvp_hessian`'s pass run with each charge's `ζ`, V as its
//! undifferentiated component. As `ζ → ∞` the point charge's returns.

use contracts::debug_requires;
use fb_basis::{BasisSet, Shell};
use fb_core::{eq, le};

use crate::gaussian_nucleus::{GaussianCharge, split};
use crate::pvp::UNDIFFERENTIATED;
use crate::pvp_gradient::pvp_terms;
use crate::pvp_hessian::{MAX_MOMENTUM, pass};

/// `sum_μν M_μν ∂²/∂R_A ∂R_B V_μν` of `basis` in the field of the Gaussian
/// `charges`, `V` [`crate::gaussian_nucleus::potential`]'s, laid out as the
/// module says. `m` is column-major `n × n`, any real matrix (only its
/// symmetric part counts). `charges` are the nuclei, one per atom of
/// `basis` in its order ([`crate::gaussian_nucleus::nuclei`] of the
/// molecule the basis was placed on), each moving with its atom at a fixed
/// `ζ`. Place `basis` `primitive_normalized()`, as
/// [`crate::pvp::components`].
#[debug_requires(
    basis.shells().iter().map(Shell::angular_momentum).all(|l| le!(l as usize, MAX_MOMENTUM)),
    "no shell is past MAX_MOMENTUM"
)]
#[debug_requires(
    eq!(charges.len(), basis.natoms() as usize),
    "one charge per atom of basis"
)]
#[debug_requires(
    eq!(m.len(), (basis.nao_sphe() as usize).pow(2)),
    "m is n × n"
)]
#[must_use]
pub fn potential_hessian(basis: &BasisSet, charges: &[GaussianCharge], m: &[f64]) -> Vec<f64> {
    let (points, zetas) = split(charges);
    let v = ((UNDIFFERENTIATED, UNDIFFERENTIATED), 1.0, m);
    pass(basis, &points, Some(&zetas), &[v])
}

/// `sum_μν M_μν ∂²/∂R_A ∂R_B (p·Vp)_μν` of `basis` in the field of the
/// Gaussian `charges`, `p·Vp` the fold of
/// [`crate::gaussian_nucleus::components`]: `basis`, `charges`, `m` and the
/// layout as [`potential_hessian`]'s.
#[debug_requires(
    basis.shells().iter().map(Shell::angular_momentum).all(|l| le!(l as usize, MAX_MOMENTUM)),
    "no shell is past MAX_MOMENTUM"
)]
#[debug_requires(
    eq!(charges.len(), basis.natoms() as usize),
    "one charge per atom of basis"
)]
#[debug_requires(
    eq!(m.len(), (basis.nao_sphe() as usize).pow(2)),
    "m is n × n"
)]
#[must_use]
pub fn pvp_hessian(basis: &BasisSet, charges: &[GaussianCharge], m: &[f64]) -> Vec<f64> {
    let (points, zetas) = split(charges);
    pass(basis, &points, Some(&zetas), &pvp_terms(m))
}
