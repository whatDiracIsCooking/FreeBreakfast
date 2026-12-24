//! The first nuclear derivatives of V and `p·Vp` when each nucleus is a
//! normalized Gaussian charge ([`crate::gaussian_nucleus`]), contracted
//! with a real `n × n` matrix `M` (`n = nao_sphe`):
//!
//! ```text
//! g_A = sum_μν M_μν ∂/∂R_A V_μν         ([`potential_gradient`])
//! g_A = sum_μν M_μν ∂/∂R_A (p·Vp)_μν    ([`pvp_gradient`])
//! ```
//!
//! `3 n_atom` numbers at `3 A + k`: the twins of `fb_integrals_host`'s
//! `potential_en_gradient` and of [`crate::pvp_gradient::pvp_gradient`],
//! on the host on rayon.
//!
//! **The derivative.** A nucleus's width belongs to its element, so `ζ`
//! does not move with the geometry, and the integral of a pair with a
//! nucleus still depends on `A - C` and `B - C` alone. So the gradient is
//! the point charge's, its Hermite Coulomb integrals at
//! `q = p ζ / (p + ζ)` in place of `p` and times `sqrt(q / p)`, as the
//! integrals themselves: both are `crate::pvp_gradient`'s pass run with
//! each charge's `ζ`, V as its undifferentiated component. As `ζ → ∞` the
//! point charge's gradient returns.
//!
//! `pV×p`'s is not offered: a Gaussian nucleus moves the spin-orbit
//! splittings by about 1e-5 relative (`notes/soc_heavy.md`).

use contracts::debug_requires;
use fb_basis::{BasisSet, Shell};
use fb_core::{eq, le};

use crate::gaussian_nucleus::{GaussianCharge, split};
use crate::pvp::UNDIFFERENTIATED;
use crate::pvp_gradient::{MAX_MOMENTUM, pass, pvp_terms};

/// `sum_μν M_μν ∂/∂R_A V_μν` of `basis` in the field of the Gaussian
/// `charges`, `V` [`crate::gaussian_nucleus::potential`]'s: `3 n_atom`
/// numbers, atom `A`'s `k` at `3 A + k`. `m` is column-major `n × n`, any
/// real matrix (only its symmetric part counts). `charges` are the nuclei,
/// one per atom of `basis` in its order
/// ([`crate::gaussian_nucleus::nuclei`] of the molecule the basis was
/// placed on), each moving with its atom at a fixed `ζ`. Place `basis`
/// `primitive_normalized()`, as [`crate::pvp::components`].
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
pub fn potential_gradient(basis: &BasisSet, charges: &[GaussianCharge], m: &[f64]) -> Vec<f64> {
    let (points, zetas) = split(charges);
    let v = ((UNDIFFERENTIATED, UNDIFFERENTIATED), 1.0, m);
    pass(basis, &points, Some(&zetas), &[v])
}

/// `sum_μν M_μν ∂/∂R_A (p·Vp)_μν` of `basis` in the field of the Gaussian
/// `charges`, `p·Vp` the fold of [`crate::gaussian_nucleus::components`]:
/// `basis`, `charges`, `m` and the layout as [`potential_gradient`]'s.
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
pub fn pvp_gradient(basis: &BasisSet, charges: &[GaussianCharge], m: &[f64]) -> Vec<f64> {
    let (points, zetas) = split(charges);
    pass(basis, &points, Some(&zetas), &pvp_terms(m))
}
