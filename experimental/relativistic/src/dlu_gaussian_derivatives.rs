//! What the DLU gradient and Hessian need for Gaussian nuclei (#6175;
//! `notes/dlu_gaussian_derivatives.md` is the account).
//!
//! **The derivatives.** [`crate::dlu_gradient::dlu_gradient`] and
//! [`crate::dlu_hessian::dlu_hessian`] are one entry each for both nuclear
//! models: they read [`DluParts::nuclei`]. With Gaussian nuclei an atom's
//! `X` and `R` are still its own atom's, `ζ` fixed with it, and T does not
//! know the nucleus, so only V's and `W = p·Vp`'s derivative integrals
//! change: `nuclear_gradient` and `nuclear_hessian` here take them from
//! [`crate::gaussian_nucleus_gradient`] and
//! [`crate::gaussian_nucleus_hessian`], or from the point charges'
//! modules.
//!
//! **The nuclei's own repulsion.** Two normalized Gaussian charges of
//! exponents `ζ_A`, `ζ_B` repel by `Z_A Z_B erf(sqrt(μ) R) / R`,
//! `μ = ζ_A ζ_B / (ζ_A + ζ_B)` ([`nuclear_repulsion_energy`]), the points'
//! `Z_A Z_B / R` but for a relative `erfc(sqrt(μ) R)`
//! ([`log10_repulsion_change`]).

use std::f64::consts::PI;

use contracts::debug_requires;
use fb_basis::molecule::Molecule;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_gradient::potential_en_gradient;
use fb_one_electron_hessians::potential_hessian;

use crate::dlu::DluParts;
use crate::gaussian_nucleus::GaussianCharge;
use crate::{gaussian_nucleus_gradient, gaussian_nucleus_hessian, pvp_gradient, pvp_hessian};

/// V's gradient contracted with `m_v` and `p·Vp`'s with `m_w`, over
/// `parts`' uncontracted set and in the field of its nuclei; `molecule` is
/// the one `parts` was built on.
pub(crate) fn nuclear_gradient(
    parts: &DluParts,
    molecule: &Molecule,
    [m_v, m_w]: [&[f64]; 2],
) -> [Vec<f64>; 2] {
    let basis = &parts.uncontraction.basis;
    if let Some(nuclei) = &parts.nuclei {
        return [
            gaussian_nucleus_gradient::potential_gradient(basis, nuclei, m_v),
            gaussian_nucleus_gradient::pvp_gradient(basis, nuclei, m_w),
        ];
    }
    let charges = point_charges(molecule);
    [
        potential_en_gradient(basis, &charges, m_v),
        pvp_gradient::pvp_gradient(basis, &charges, m_w),
    ]
}

/// [`nuclear_gradient`]'s second derivatives, each `3 n_atom` square.
pub(crate) fn nuclear_hessian(
    parts: &DluParts,
    molecule: &Molecule,
    [m_v, m_w]: [&[f64]; 2],
) -> [Vec<f64>; 2] {
    let basis = &parts.uncontraction.basis;
    if let Some(nuclei) = &parts.nuclei {
        return [
            gaussian_nucleus_hessian::potential_hessian(basis, nuclei, m_v),
            gaussian_nucleus_hessian::pvp_hessian(basis, nuclei, m_w),
        ];
    }
    let charges = point_charges(molecule);
    [
        potential_hessian(basis, &charges, m_v),
        pvp_hessian::pvp_hessian(basis, &charges, m_w),
    ]
}

/// `sqrt(μ) R` of two charges, `μ = ζ_A ζ_B / (ζ_A + ζ_B)`.
fn reduced_distance(a: &GaussianCharge, b: &GaussianCharge) -> f64 {
    (a.zeta * b.zeta / (a.zeta + b.zeta)).sqrt() * distance(a, b)
}

/// `|R_A - R_B|`.
fn distance(a: &GaussianCharge, b: &GaussianCharge) -> f64 {
    (0..3)
        .map(|k| (a.charge.position[k] - b.charge.position[k]).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// The classical repulsion of the Gaussian charges `nuclei`,
/// `sum_{A<B} Z_A Z_B erf(sqrt(μ_AB) R_AB) / R_AB`, hartree: the twin of
/// [`fb_basis::molecule::nuclear_repulsion_energy`]. No two may share a
/// centre.
#[must_use]
pub fn nuclear_repulsion_energy(nuclei: &[GaussianCharge]) -> f64 {
    let mut energy = 0.0;
    for (k, a) in nuclei.iter().enumerate() {
        for b in &nuclei[k + 1..] {
            energy += a.charge.charge * b.charge.charge / distance(a, b)
                * libm::erf(reduced_distance(a, b));
        }
    }
    energy
}

/// `log10 erfc(x)`, `x = sqrt(μ) R`: the size of the relative change of
/// two charges' repulsion from the points', where `erfc` itself underflows
/// (at any chemical distance, `x²` is of the order of 1e9). From the
/// leading term of its expansion, `exp(-x²) / (x sqrt(π))`, whose relative
/// error is under `1 / 2x²`.
#[debug_requires(reduced_distance(a, b) > 1.0, "the charges are apart")]
#[must_use]
pub fn log10_repulsion_change(a: &GaussianCharge, b: &GaussianCharge) -> f64 {
    let x = reduced_distance(a, b);
    -(x * x + (x * PI.sqrt()).ln()) / std::f64::consts::LN_10
}
