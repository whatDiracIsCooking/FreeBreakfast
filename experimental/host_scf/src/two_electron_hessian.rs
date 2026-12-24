//! The second nuclear derivative of the fitted two-electron energy
//!
//! ```text
//! E[D] = ½ tr(D J[D]) − (x/4) tr(D K[D])
//! ```
//!
//! with `D`'s elements held fixed, `x` the fraction of exact exchange: the
//! two-electron part of a nuclear Hessian before the density responds, the
//! Coulomb and the exchange energies' apart ([`two_electron_hessian`]).
//!
//! **The derivation**, in `rhf_gradient`'s notation. Both energies are one
//! quadratic form of the three-centre tensor, `E = ½ s ⟨A, M⁻¹ A⟩`,
//! `A = (P|μν)`, `M = (P|Q)`: the Coulomb with `s = 1` and
//! `⟨U, V⟩ = Σ_P tr(D U_P) tr(D V_P)`, the exchange with `s = −x/2` and
//! `⟨U, V⟩ = Σ_P tr(D U_P D V_P)`. With `C = M⁻¹ A`, whose own derivative is
//! `C_y = M⁻¹ (A_y − M_y C)`,
//!
//! ```text
//! E_x  = s ⟨C, A_x⟩ − ½ s ⟨C, M_x C⟩
//! E_xy = s ⟨C, A_xy⟩ − ½ s ⟨C, M_xy C⟩ + s ⟨G_x, M⁻¹ G_y⟩,
//! G_x  = A_x − M_x C.
//! ```
//!
//! The first two terms are the gradient's contractions with the second
//! derivatives in the first ones' place: `Σ Γ ∂²(μν|P)`
//! (`three_center_hessian`) and `Σ Ω ∂²(P|Q)`
//! (`fb_integrals_host::df_metric_hessian`) at the gradient's own `Γ` and
//! `Ω`. The third is every product of two first derivatives, the fitting
//! coefficients' response among them: with `M = L Lᵀ` and `W_x = L⁻¹ G_x`
//! it is `s ⟨W_x, W_y⟩`, a Gram matrix.
//!
//! **The size.** The Coulomb `W_x` contracted with `D` is `naux` numbers a
//! coordinate. The exchange needs every pair of tensors `W_x`, so all `3N`
//! are held, `3N npairs naux` doubles, 13 MB on formaldehyde; at a fraction
//! of 0 none is.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::eq;
use fb_integrals_host::df_metric_hessian::metric_hessian;
use rayon::prelude::*;

use crate::jk::Fit;
use crate::jk_derivative::FitDerivative;
use crate::rhf::{to_vec, view};
use crate::rhf_gradient::{coulomb_weights, exchange_gamma, exchange_weights, pair_weighted};
use crate::three_center_gradient::atoms_of;
use crate::three_center_hessian::{contract_gamma, contract_product};

/// The two energies' second derivatives, hartree/bohr², each the symmetric
/// `3N × 3N` matrix, `(3 A + i, 3 B + j)` at `(3 A + i) * 3N + 3 B + j`.
#[derive(Clone, Debug, PartialEq)]
pub struct TwoElectronHessian {
    /// Of `½ tr(D J[D])`.
    pub coulomb: Vec<f64>,
    /// Of `−(x/4) tr(D K[D])`, signed and scaled as it adds; zero at a
    /// fraction of 0, where nothing of it is built.
    pub exchange: Vec<f64>,
}

/// The second nuclear derivative of `½ tr(D J[D]) − (x/4) tr(D K[D])` at the
/// fixed symmetric column-major `nao × nao` `density`, which need not be
/// positive, `x` the fraction `exchange`. `basis`, `aux` and `fit` are the
/// geometry's, both sets placed on its atoms.
#[debug_requires(eq!(fit.nao(), basis.nao_sphe() as usize), "basis is the fit's")]
#[debug_requires(eq!(fit.naux(), aux.nao_sphe() as usize), "aux is the fit's")]
#[debug_requires(eq!(aux.natoms(), basis.natoms()), "both sets are placed on the molecule")]
#[debug_requires(eq!(density.len(), fit.nao() * fit.nao()), "density is nao × nao")]
#[debug_requires(exchange.is_finite(), "the exchange fraction is finite")]
#[must_use]
pub fn two_electron_hessian(
    basis: &BasisSet,
    aux: &BasisSet,
    fit: &Fit,
    density: &[f64],
    exchange: f64,
) -> TwoElectronHessian {
    of_densities(basis, aux, fit, density, &[density], 0.25 * exchange)
}

/// The second derivative of `½ tr(D J[D]) − factor Σ_σ tr(D_σ K[D_σ])`, `D`
/// the `density` and `D_σ` each of `exchanged`: the gradient's two terms
/// (`rhf_gradient`'s `System::gradient`) at the same arguments. In the module
/// doc's form the exchange's `s` is `−2 factor` and its product a sum over
/// the `D_σ`.
pub(crate) fn of_densities(
    basis: &BasisSet,
    aux: &BasisSet,
    fit: &Fit,
    density: &[f64],
    exchanged: &[&[f64]],
    factor: f64,
) -> TwoElectronHessian {
    let first = FitDerivative::new(basis, aux, fit);
    let naux = first.naux;
    let atoms = atoms_of(aux);

    // `W_x` for every coordinate: contracted with the density, and whole
    // where the exchange reads it.
    let packed = pair_weighted(first.nao, density);
    let npairs = packed.len();
    let n3 = first.coordinates();
    let mut by_density = Vec::with_capacity(n3 * naux);
    let mut whole = Vec::new();
    let mut w = vec![0.0; npairs * naux];
    for x in 0..n3 {
        first.tensor_into(x, 1.0, &mut w);
        w.par_chunks_mut(64 * naux).for_each(|w| fit.solve_lower(w));
        by_density.extend(to_vec(
            (view(&w, naux, npairs) * view(&packed, npairs, 1)).as_ref(),
        ));
        if factor != 0.0 {
            whole.push(w.clone());
        }
    }

    let (fitted, omega) = coulomb_weights(fit, density, &first.c);
    let w = view(&by_density, naux, n3);
    let coulomb = sum([
        contract_product(basis, aux, &atoms, density, &fitted),
        metric_hessian(aux, &omega),
        to_vec((w.transpose() * w).as_ref()),
    ]);

    let exchange = if factor == 0.0 {
        vec![0.0; n3 * n3]
    } else {
        let (gamma, omega) = exchange_weights(fit, exchanged, factor, &first.c);
        // `s ⟨W_x, W_y⟩ = Σ_kP W_x Γ[W_y]`, `Γ` the gradient's map of a
        // tensor.
        let products = whole
            .iter()
            .flat_map(|y| {
                let gamma = exchange_gamma(fit, exchanged, factor, y);
                whole
                    .par_iter()
                    .map(|x| x.iter().zip(&gamma).fold(0.0, |s, (x, g)| x.mul_add(*g, s)))
                    .collect::<Vec<f64>>()
            })
            .collect();
        sum([
            contract_gamma(basis, aux, &atoms, &gamma),
            metric_hessian(aux, &omega),
            products,
        ])
    };
    TwoElectronHessian { coulomb, exchange }
}

/// The terms' sum.
fn sum([mut total, b, c]: [Vec<f64>; 3]) -> Vec<f64> {
    for (t, (b, c)) in total.iter_mut().zip(b.iter().zip(&c)) {
        *t += b + c;
    }
    total
}
