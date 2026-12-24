//! The third nuclear derivative of the fitted two-electron energy
//!
//! ```text
//! E[D] = ½ tr(D J[D]) − (x/4) tr(D K[D])
//! ```
//!
//! with `D`'s elements held fixed, contracted with two directions `a` and
//! `b`, the third index free ([`two_electron_cubic`]): the two-electron part
//! of a nuclear cubic before the density responds.
//!
//! **The derivation**, in `two_electron_hessian`'s form and one order past
//! it. `E = ½ s ⟨A, M⁻¹ A⟩` for each of the two energies, `A = (P|μν)`,
//! `M = (P|Q)` and `C = M⁻¹ A`, and `E_x = s ⟨C, A_x⟩ − ½ s ⟨C, M_x C⟩`.
//! With a subscript `a` the derivative along the direction, that once more
//! along `a` and `b` is
//!
//! ```text
//! E_xab = s ⟨C, A_xab⟩ + s ⟨C_b, A_xa⟩ + s ⟨C_a, A_xb⟩ + s ⟨C_ab, A_x⟩
//!       − ½ s ⟨C, M_xab C⟩ − s ⟨C_b, M_xa C⟩ − s ⟨C_a, M_xb C⟩
//!       − s ⟨C_ab, M_x C⟩ − s ⟨C_a, M_x C_b⟩,
//!
//! C_a  = M⁻¹ (A_a − M_a C),
//! C_ab = M⁻¹ (A_ab − M_ab C − M_a C_b − M_b C_a).
//! ```
//!
//! Every term is a contraction with the free index inside the integral: the
//! three-centre ones of order 3, 2 and 1 (`three_center_cubic`,
//! `three_center_hessian`, `three_center_gradient`) at the weights
//! `Γ[U]`, `s ⟨U, X⟩ = Σ_kP Γ[U]_kP X_kP`, of `U = C`, `C_a`, `C_b` and
//! `C_ab`; and the metric's (`fb_integrals_host`'s `metric_cubic`,
//! `metric_hessian` and `metric_gradient`) at `Σ_k Γ[U]_kP V_kQ`. `A_a`,
//! `M_a`, `A_ab` and `M_ab` are `directional`'s, so nothing here is held or
//! solved for each of the `3N` coordinates.
//!
//! **The weights** are the gradient's map (`rhf_gradient`, "The
//! two-electron part") at another tensor than `C`, both energies' summed:
//! `Γ[U] = D ⊗ (U·D) − (x/2) D U D`.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::eq;
use fb_integrals_host::df_metric_cubic::metric_cubic;
use fb_integrals_host::df_metric_gradient::metric_gradient;
use fb_integrals_host::df_metric_hessian::metric_hessian;

use crate::directional::{
    FitResponse, metric_along, solve, subtract_product, three_center_along_into,
};
use crate::jk::Fit;
use crate::rhf::{to_vec, view};
use crate::rhf_gradient::{exchange_gamma, pair_weighted};
use crate::three_center_gradient::atoms_of;
use crate::{three_center_cubic, three_center_gradient, three_center_hessian};

/// The third nuclear derivative of `½ tr(D J[D]) − (x/4) tr(D K[D])` at the
/// fixed symmetric column-major `nao × nao` `density`, which need not be
/// positive, `x` the fraction `exchange`, along the displacements `a` and
/// `b` of the atoms, `3N` values each: `3N` values, hartree/bohr³ times the
/// two. `basis`, `aux` and `fit` are the geometry's, both sets placed on its
/// atoms.
#[debug_requires(eq!(fit.nao(), basis.nao_sphe() as usize), "basis is the fit's")]
#[debug_requires(eq!(fit.naux(), aux.nao_sphe() as usize), "aux is the fit's")]
#[debug_requires(eq!(aux.natoms(), basis.natoms()), "both sets are placed on the molecule")]
#[debug_requires(eq!(density.len(), fit.nao() * fit.nao()), "density is nao × nao")]
#[debug_requires(exchange.is_finite(), "the exchange fraction is finite")]
#[debug_requires(eq!(a.len(), 3 * basis.natoms() as usize), "a is 3N")]
#[debug_requires(eq!(b.len(), 3 * basis.natoms() as usize), "b is 3N")]
#[must_use]
pub fn two_electron_cubic(
    basis: &BasisSet,
    aux: &BasisSet,
    fit: &Fit,
    density: &[f64],
    exchange: f64,
    a: &[f64],
    b: &[f64],
) -> Vec<f64> {
    let c = fit.fitting_coefficients();
    let along_a = FitResponse::new(basis, aux, fit, &c, a);
    let along_b = FitResponse::new(basis, aux, fit, &c, b);
    let (c_a, c_b) = (&along_a.coefficients, &along_b.coefficients);
    let mut c_ab = vec![0.0; c.len()];
    three_center_along_into(basis, aux, &[a, b], &mut c_ab);
    subtract_product(1.0, &metric_along(aux, &[a, b]), &c, &mut c_ab);
    subtract_product(1.0, &along_a.metric, c_b, &mut c_ab);
    subtract_product(1.0, &along_b.metric, c_a, &mut c_ab);
    solve(fit, &mut c_ab);

    let packed = pair_weighted(fit.nao(), density);
    let weights = |u: &[f64]| weights(fit, density, &packed, exchange, u);
    let (gamma, gamma_a, gamma_b) = (weights(&c), weights(c_a), weights(c_b));
    let atoms = atoms_of(aux);

    let mut out = three_center_cubic::contract_gamma(basis, aux, &gamma, a, b);
    let mut add = |factor: f64, terms: &[f64]| {
        for (o, t) in out.iter_mut().zip(terms) {
            *o += factor * t;
        }
    };
    let second = |gamma| three_center_hessian::contract_gamma(basis, aux, &atoms, gamma);
    add(1.0, &times(&second(&gamma_b), a));
    add(1.0, &times(&second(&gamma_a), b));
    let first = three_center_gradient::contract_gamma(basis, aux, &atoms, &weights(&c_ab));
    add(1.0, &first.atoms);

    // `Σ_k Γ_kP V_kQ`.
    let (naux, npairs) = (fit.naux(), packed.len());
    let metric_weight = |gamma: &[f64], v: &[f64]| -> Vec<f64> {
        to_vec((view(gamma, naux, npairs) * view(v, naux, npairs).transpose()).as_ref())
    };
    let third = metric_cubic(aux, &metric_weight(&gamma, &c));
    add(-0.5, &times(&times(&third, b), a));
    add(
        -1.0,
        &times(&metric_hessian(aux, &metric_weight(&gamma, c_b)), a),
    );
    add(
        -1.0,
        &times(&metric_hessian(aux, &metric_weight(&gamma, c_a)), b),
    );
    add(-1.0, &metric_gradient(aux, &metric_weight(&gamma, &c_ab)));
    add(-1.0, &metric_gradient(aux, &metric_weight(&gamma_a, c_b)));
    out
}

/// `Γ[u] = D ⊗ (u·D) − (x/2) D u_P D` over the packed pairs, off-diagonal
/// elements doubled, in the tensor's layout: the weights with which
/// `s ⟨u, X⟩` of both energies reads `X`. `packed` is the density's
/// `pair_weighted`.
fn weights(fit: &Fit, density: &[f64], packed: &[f64], exchange: f64, u: &[f64]) -> Vec<f64> {
    let naux = fit.naux();
    let mut gamma = if exchange == 0.0 {
        vec![0.0; u.len()]
    } else {
        exchange_gamma(fit, &[density], 0.25 * exchange, u)
    };
    let fitted = to_vec((view(u, naux, packed.len()) * view(packed, packed.len(), 1)).as_ref());
    for (row, d) in gamma.chunks_exact_mut(naux).zip(packed) {
        for (g, f) in row.iter_mut().zip(&fitted) {
            *g += d * f;
        }
    }
    gamma
}

/// The contraction of `m`'s last index, `x.len()` long, with `x`.
pub(crate) fn times(m: &[f64], x: &[f64]) -> Vec<f64> {
    m.chunks_exact(x.len())
        .map(|row| row.iter().zip(x).fold(0.0, |s, (m, x)| m.mul_add(*x, s)))
        .collect()
}
