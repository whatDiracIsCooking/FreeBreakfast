//! Nuclear derivatives of the surface potential, contracted (#5672):
//! `Σ_P q_P ∂v_P/∂R_A` at a density and a surface vector, the electrons'
//! part through host_scf's `three_center_gradient` and the nuclei's in
//! closed form. `pyscf.solvent.grad.pcm`'s `grad_qv` and `grad_nuc`.
//!
//! The points move rigidly with their atoms and their widths do not change.

use std::f64::consts::FRAC_2_SQRT_PI;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_core::eq;
use fb_host_scf::three_center_gradient::contract_product;
use libm::erf;

use crate::surface::{Surface, distance};

/// `Σ_P q_P ∂v_P/∂R` of the potential of `molecule`'s nuclei and the
/// density `d` (column-major `nao × nao`), `3 natoms` values, `3 A + k`;
/// `aux` is `surface`'s `esp::aux_set`.
#[debug_requires(eq!(q.len(), surface.len()), "one value per surface point")]
#[debug_requires(eq!(d.len(), (basis.nao_sphe() as usize).pow(2)), "D is nao × nao")]
#[must_use]
pub fn potential_gradient(
    molecule: &Molecule,
    basis: &BasisSet,
    surface: &Surface,
    aux: &BasisSet,
    d: &[f64],
    q: &[f64],
) -> Vec<f64> {
    // −(μν|P) D_μν q_P, each point's shell moving with its owner.
    let owners: Vec<Option<usize>> = surface.owners.iter().map(|o| Some(*o)).collect();
    let electrons = contract_product(basis, aux, &owners, d, q).atoms;
    let mut out = nuclear_gradient(molecule, surface, q);
    out.iter_mut().zip(&electrons).for_each(|(o, e)| *o -= e);
    out
}

/// The nuclei's part: `Z_A erf(ζ_P r)/r` on the owner of `P` and on `A`.
pub(crate) fn nuclear_gradient(molecule: &Molecule, surface: &Surface, q: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; 3 * molecule.atoms().len()];
    for (p, point) in surface.points.iter().enumerate() {
        let (owner, zeta) = (surface.owners[p], surface.zetas[p]);
        for (a, atom) in molecule.atoms().iter().enumerate() {
            // A point keeps its distance to its own nucleus.
            if a == owner {
                continue;
            }
            let center = [atom.position.x, atom.position.y, atom.position.z];
            let r = distance(*point, center);
            let x = zeta * r;
            // −(1/r) d/dr [erf(ζ r)/r].
            let field = (erf(x) - FRAC_2_SQRT_PI * x * (-x * x).exp()) / (r * r * r);
            let weight = q[p] * f64::from(nuclear_charge(atom)) * field;
            for k in 0..3 {
                let term = weight * (point[k] - center[k]);
                out[3 * owner + k] -= term;
                out[3 * a + k] += term;
            }
        }
    }
    out
}
