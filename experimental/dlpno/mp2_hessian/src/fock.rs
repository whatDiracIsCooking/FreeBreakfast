//! The second derivative of a matrix contracted with the Fock matrix
//! (#6106): the tangent of `../mp2_gradient`'s
//! [`fock_gradient`](fb_dlpno_mp2_gradient::fock_gradient::fock_gradient),
//! `⟨M, F^(x)[D]⟩`, along a nuclear direction v with D and M moving,
//!
//! ```text
//! ⟨M^v, F^(x)[D]⟩ + ⟨M, G^(x)[D^v]⟩ + Σ_y ⟨M, F^(xy)[D]⟩ v_y,
//! ```
//!
//! `F = T + V + G`, `G[D] = J[D] − ½ K[D]`.
//!
//! - [`fock_hessian`]: the matrix `⟨M, F^(xy)[D]⟩`, once for a geometry's
//!   directions; [`two_electron_part`] is its costly half.
//! - [`fock_gradient_tangent`]: one direction, inner products alone.
//!
//! `G^(x)` is symmetric between its density and what it is contracted with,
//! so the second term is `⟨D^v, G^(x)[M]⟩`: with `F^(x)[D]` and `G^(x)[M]`
//! kept for the `3N` coordinates a direction builds no integral.
//!
//! **The two-electron matrix is polarized**, not coded: `host_scf` has the
//! second derivative of `E2[D] = ½ tr(D G[D])` at any symmetric density, and
//! `⟨M, G[D]⟩ = ½ (E2[D + M] − E2[D − M])`. `notes/fock.md` is the account.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::eq;
use fb_host_scf::jk::Fit;
use fb_host_scf::two_electron_hessian::two_electron_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;

use crate::pno::{add, dot, symmetrized};

/// `Σ_μν M_μν ∂²F_μν/∂x∂y` of `F = T + V + J[D] − ½ K[D]` at the fixed
/// symmetric `density`, hartree/bohr² for an M of no unit: the symmetric
/// `3N × 3N` matrix, `(x, y)` at `x * 3N + y`. Only the symmetric part of
/// `m` enters. `basis`, `aux` and `fit` are `molecule`'s.
#[debug_requires(eq!(m.len(), density.len()), "m and the density are both nao × nao")]
#[must_use]
pub fn fock_hessian(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    fit: &Fit,
    density: &[f64],
    m: &[f64],
) -> Vec<f64> {
    let m = symmetrized(m, fit.nao());
    let mut out = two_electron_part(basis, aux, fit, density, &m);
    add(&mut out, 1.0, &kinetic_hessian(basis, &m));
    let charges = point_charges(molecule);
    add(&mut out, 1.0, &potential_en_hessian(basis, &charges, &m));
    out
}

/// `⟨M, G^(xy)[D]⟩`, [`fock_hessian`]'s two-electron part, of two symmetric
/// matrices; it does not tell one from the other.
#[debug_requires(eq!(density.len(), fit.nao() * fit.nao()), "the density is nao × nao")]
#[debug_requires(eq!(m.len(), density.len()), "m and the density are both nao × nao")]
#[must_use]
pub fn two_electron_part(
    basis: &BasisSet,
    aux: &BasisSet,
    fit: &Fit,
    density: &[f64],
    m: &[f64],
) -> Vec<f64> {
    let norm = |a: &[f64]| dot(a, a).sqrt();
    let (of_d, of_m) = (norm(density), norm(m));
    // At a zero matrix the two energies are equal at any scale.
    let scale = if of_d == 0.0 || of_m == 0.0 {
        1.0
    } else {
        of_d / of_m
    };
    let mut out = vec![0.0; (3 * basis.natoms() as usize).pow(2)];
    for sign in [1.0, -1.0] {
        let mut d = density.to_vec();
        add(&mut d, sign * scale, m);
        let e = two_electron_hessian(basis, aux, fit, &d, 1.0);
        add(&mut out, 0.5 * sign / scale, &e.coulomb);
        add(&mut out, 0.5 * sign / scale, &e.exchange);
    }
    out
}

/// The derivative along `v` of `fock_gradient(molecule, D, M)`, `3N`
/// numbers, D and M moving by the symmetric `density_v` and by `m_v`, of
/// which the symmetric part enters.
///
/// `hessian` is [`fock_hessian`]'s; `fock_derivatives` is `F^(x)[D]` and
/// `two_electron_derivatives` `G^(x)[M]`, each the symmetric `nao × nao`
/// matrices of the `3N` coordinates x in turn, at the same D and M.
#[debug_requires(eq!(hessian.len(), v.len() * v.len()), "hessian is 3N × 3N")]
#[debug_requires(eq!(m_v.len(), density_v.len()), "m_v and density_v are both nao × nao")]
#[debug_requires(
    eq!(fock_derivatives.len(), v.len() * m_v.len()),
    "fock_derivatives is a matrix a coordinate"
)]
#[debug_requires(
    eq!(two_electron_derivatives.len(), v.len() * density_v.len()),
    "two_electron_derivatives is a matrix a coordinate"
)]
#[must_use]
pub fn fock_gradient_tangent(
    hessian: &[f64],
    fock_derivatives: &[f64],
    two_electron_derivatives: &[f64],
    density_v: &[f64],
    m_v: &[f64],
    v: &[f64],
) -> Vec<f64> {
    let fock = fock_derivatives.chunks_exact(m_v.len());
    let two_electron = two_electron_derivatives.chunks_exact(density_v.len());
    hessian
        .chunks_exact(v.len())
        .zip(fock.zip(two_electron))
        .map(|(row, (fock, two_electron))| {
            dot(m_v, fock) + dot(density_v, two_electron) + dot(row, v)
        })
        .collect()
}
