//! The surface potential of a density and the Fock term of surface charges
//! (#5668), the README's "The potential" and "The energy and the Fock
//! term", through host_scf's three-centre contractions: the smeared charges
//! are an all-s auxiliary set, and no integral code is this crate's.

use std::f64::consts::{FRAC_2_SQRT_PI, PI};

use contracts::debug_requires;
use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_basis::{BasisSet, ShellStamp};
use fb_core::eq;
use fb_core::types::Double3;
use fb_host_scf::three_center::{contract_aux, contract_density};
use libm::erf;

use crate::surface::{Surface, distance};

/// The surface as an auxiliary set, one s shell per point in the points'
/// order, each the Gaussian of **unit charge** `(α/π)^{3/2} exp(−α r²)` of
/// exponent `α = ζ_P²`, so that `(μν|P)` is the potential of `μν` averaged
/// over the unit smeared charge at `P`. Not to be primitive-normalized: a
/// unit self-overlap is not a unit charge.
#[must_use]
pub fn aux_set(surface: &Surface) -> BasisSet {
    let shells = surface.points.iter().zip(&surface.zetas);
    let shells = shells.map(|(&[x, y, z], zeta)| {
        let alpha = zeta * zeta;
        ShellStamp::zipped(0, &[alpha], &[(alpha / PI).powf(1.5)]).place(Double3 { x, y, z })
    });
    BasisSet::new(shells.collect())
}

/// The nuclei's potential at each smeared charge,
/// `Σ_A Z_A erf(ζ_P |r_P − R_A|)/|r_P − R_A|`.
#[must_use]
pub fn nuclear(molecule: &Molecule, surface: &Surface) -> Vec<f64> {
    surface
        .points
        .iter()
        .zip(&surface.zetas)
        .map(|(point, zeta)| {
            molecule
                .atoms()
                .iter()
                .map(|atom| {
                    let r = distance(*point, [atom.position.x, atom.position.y, atom.position.z]);
                    f64::from(nuclear_charge(atom)) * erf_over_r(*zeta, r)
                })
                .sum()
        })
        .collect()
}

/// `erf(ζ r)/r`, its limit `2ζ/√π` at `r = 0`.
fn erf_over_r(zeta: f64, r: f64) -> f64 {
    if r == 0.0 {
        FRAC_2_SQRT_PI * zeta
    } else {
        erf(zeta * r) / r
    }
}

/// The electrons' potential at each smeared charge,
/// `−Σ_μν (μν|P) D_μν`, `aux` the surface's [`aux_set`].
#[debug_requires(eq!(d.len(), (basis.nao_sphe() as usize).pow(2)), "D is nao × nao")]
#[must_use]
pub fn electronic(basis: &BasisSet, aux: &BasisSet, d: &[f64]) -> Vec<f64> {
    let mut v = contract_density(basis, aux, d);
    v.iter_mut().for_each(|v| *v = -*v);
    v
}

/// The Fock term of the surface charges `q`, `−Σ_P (μν|P) q_P`, column-major
/// `nao × nao`: [`electronic`]'s adjoint.
#[debug_requires(eq!(q.len(), aux.nao_sphe() as usize), "one charge per surface point")]
#[must_use]
pub fn fock(basis: &BasisSet, aux: &BasisSet, q: &[f64]) -> Vec<f64> {
    let mut f = contract_aux(basis, aux, q);
    f.iter_mut().for_each(|f| *f = -*f);
    f
}
