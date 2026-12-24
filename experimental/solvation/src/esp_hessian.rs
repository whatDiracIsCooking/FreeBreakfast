//! The second nuclear derivative of the surface potential, contracted
//! (#5915): `Σ_P q_P ∂²v_P` at a density and a surface vector, both fixed.
//! `pyscf.solvent.hessian.pcm`'s `analytical_hess_qv` and
//! `analytical_hess_nuc` without the charges' response.
//!
//! The electrons' part is `esp_derivative::smeared`'s loop at second order:
//! `∂²/∂A∂A`, `∂²/∂A∂B` and `∂²/∂B∂B` of a shell pair, the point's own
//! derivative minus their sum. The nuclei's is closed form.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::eq;
use rayon::prelude::*;

use crate::esp_derivative::nuclei;
use crate::esp_derivative::smeared::{
    PrimitivePair, Shell, Table, cartesian_density, hermite_density, hermite_indices, shell_pairs,
    shells,
};
use crate::surface::{Surface, isotropic_and_along};
use crate::surface_gradient::{add, field_slope};
use crate::surface_hessian::add_pair;

/// `Σ_P q_P ∂²v_P` of the potential of `molecule`'s nuclei and the density
/// `d` (column-major `nao × nao`, taken as it is): a symmetric
/// `3 natoms × 3 natoms` matrix, element `(3 A + k) 3 natoms + (3 B + l)`.
#[debug_requires(
    eq!(basis.natoms() as usize, molecule.atoms().len()),
    "the basis is placed on the molecule"
)]
#[debug_requires(eq!(q.len(), surface.len()), "one value per surface point")]
#[debug_requires(eq!(d.len(), (basis.nao_sphe() as usize).pow(2)), "D is nao × nao")]
#[must_use]
pub fn potential_hessian(
    molecule: &Molecule,
    basis: &BasisSet,
    surface: &Surface,
    d: &[f64],
    q: &[f64],
) -> Vec<f64> {
    let mut out = nuclear(molecule, surface, q);
    let shells = shells(basis);
    let partials: Vec<Vec<f64>> = shell_pairs(&shells)
        .par_iter()
        .map(|&(a, b)| {
            shell_pair(
                &shells[a],
                &shells[b],
                surface,
                molecule.atoms().len(),
                d,
                q,
            )
        })
        .collect();
    // v = −(μν|P) D_μν.
    partials.iter().for_each(|x| add(&mut out, -1.0, x));
    out
}

/// The nuclei's part of [`potential_hessian`], `Z_A erf(ζ_P r)/r` between
/// the owner of `P` and `A`.
#[debug_requires(eq!(q.len(), surface.len()), "one value per surface point")]
#[must_use]
pub fn nuclear(molecule: &Molecule, surface: &Surface, q: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; (3 * molecule.atoms().len()).pow(2)];
    for (p, q) in q.iter().enumerate() {
        for (a, charge, pair) in nuclei(molecule, surface, p) {
            // As S's element: ∂ = −g d and ∇g = (g'/r) d.
            let block = isotropic_and_along(-pair.field(), -field_slope(&pair), pair.d);
            add_pair(&mut out, (surface.owners[p], a), q * charge, &block);
        }
    }
    out
}

/// `Σ_P q_P D_μν ∂²(μν|P)` over the two orders of one shell pair.
fn shell_pair(
    a: &Shell,
    b: &Shell,
    surface: &Surface,
    natoms: usize,
    d: &[f64],
    q: &[f64],
) -> Vec<f64> {
    let size = 3 * natoms;
    let density = cartesian_density(a, b, d);
    let order = a.harmonics.l() + b.harmonics.l() + 2;
    let (hermite, mut table) = (hermite_indices(order), Table::new(order));
    let nh = hermite.len();
    let mut out = vec![0.0; size * size];
    for pair in PrimitivePair::all(a, b, 2) {
        // Each atom's points together: Σ_P q_P R_tuv.
        let mut fields = vec![0.0; natoms * nh];
        for (p, q) in q.iter().enumerate() {
            let field = &mut fields[surface.owners[p] * nh..][..nh];
            pair.coulomb(surface, p, &mut table).add_to(*q, field);
        }
        // Directions x and y: A's three axes, then B's.
        for x in 0..6 {
            for y in 0..=x {
                let mut derivatives = [0; 6];
                derivatives[x] += 1;
                derivatives[y] += 1;
                let [ax, ay, az, bx, by, bz] = derivatives;
                let derivatives = ([ax, ay, az], [bx, by, bz]);
                let h = hermite_density((a, b), &pair, derivatives, &density, &hermite);
                for (owner, field) in fields.chunks_exact(nh).enumerate() {
                    let value: f64 = h.iter().zip(field).map(|(h, r)| h * r).sum();
                    // A step along x moves its centre, or the points back.
                    let ends = |x: usize| {
                        let atom = [a.atom, b.atom][x / 3];
                        [(3 * atom + x % 3, 1.0), (3 * owner + x % 3, -1.0)]
                    };
                    for (i, si) in ends(x) {
                        for (j, sj) in ends(y) {
                            out[i * size + j] += si * sj * value;
                            if x != y {
                                out[j * size + i] += si * sj * value;
                            }
                        }
                    }
                }
            }
        }
    }
    out
}
