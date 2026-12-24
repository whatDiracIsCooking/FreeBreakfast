//! The nuclear derivatives of the surface potential at every point and of
//! the Fock term as matrices (#5914): `esp_gradient` with one side open.
//! `pyscf.solvent.hessian.pcm`'s `get_dvgrids` and the first half of its
//! `analytical_grad_vmat`.
//!
//! The points move rigidly with their atoms and their widths do not change.
//! Each result is one block a coordinate `3 A + k`, one after the other, as
//! `surface_derivative`'s.

mod boys;
pub(crate) mod smeared;

use contracts::debug_requires;
use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_basis::{BasisSet, to_spherical};
use fb_core::eq;
use rayon::prelude::*;

use crate::matrices::Pair;
use crate::surface::{Surface, distance};
use crate::surface_gradient::add;
use smeared::{
    PrimitivePair, Table, cartesian_density, hermite_density, hermite_indices, shell_pairs, shells,
};

/// `∂v_P` of the potential of `molecule`'s nuclei and the density `d`
/// (column-major `nao × nao`, taken as it is), `3 natoms × n`: element
/// `c n + P`.
#[debug_requires(eq!(basis.natoms() as usize, molecule.atoms().len()), "the basis is placed on the molecule")]
#[debug_requires(eq!(d.len(), (basis.nao_sphe() as usize).pow(2)), "D is nao × nao")]
#[must_use]
pub fn potential(molecule: &Molecule, basis: &BasisSet, surface: &Surface, d: &[f64]) -> Vec<f64> {
    let mut out = nuclear(molecule, surface);
    let n = surface.len();
    let shells = shells(basis);
    let pairs = shell_pairs(&shells);
    // ∂/∂A x, y, z, then ∂/∂B, of Σ D (μν|P) over one shell pair.
    let partials: Vec<Vec<f64>> = pairs
        .par_iter()
        .map(|&(sa, sb)| {
            let (a, b) = (&shells[sa], &shells[sb]);
            let density = cartesian_density(a, b, d);
            let order = a.harmonics.l() + b.harmonics.l() + 1;
            let (hermite, mut table) = (hermite_indices(order), Table::new(order));
            let mut partial = vec![0.0; 6 * n];
            for pair in PrimitivePair::all(a, b, 1) {
                let expansions =
                    DIRECTIONS.map(|x| hermite_density((a, b), &pair, x, &density, &hermite));
                for p in 0..n {
                    let coulomb = pair.coulomb(surface, p, &mut table);
                    for (x, h) in expansions.iter().enumerate() {
                        partial[x * n + p] += coulomb.dot(h);
                    }
                }
            }
            partial
        })
        .collect();
    // v = −(μν|P) D_μν; the point's own derivative is minus the orbitals'.
    for (&(sa, sb), partial) in pairs.iter().zip(&partials) {
        for (x, values) in partial.chunks_exact(n).enumerate() {
            let (atom, k) = ([shells[sa].atom, shells[sb].atom][x / 3], x % 3);
            add(&mut out[(3 * atom + k) * n..][..n], -1.0, values);
            for (p, value) in values.iter().enumerate() {
                out[(3 * surface.owners[p] + k) * n + p] += value;
            }
        }
    }
    out
}

/// The nuclei's part of [`potential`], `∂ Σ_A Z_A erf(ζ_P r)/r`.
#[must_use]
pub fn nuclear(molecule: &Molecule, surface: &Surface) -> Vec<f64> {
    let n = surface.len();
    let mut out = vec![0.0; 3 * molecule.atoms().len() * n];
    for p in 0..n {
        for (a, charge, pair) in nuclei(molecule, surface, p) {
            let weight = charge * pair.field();
            for k in 0..3 {
                out[(3 * surface.owners[p] + k) * n + p] -= weight * pair.d[k];
                out[(3 * a + k) * n + p] += weight * pair.d[k];
            }
        }
    }
    out
}

/// The nuclei that point `p` moves against, every one but its owner: the
/// atom, its charge and the pair.
pub(crate) fn nuclei(
    molecule: &Molecule,
    surface: &Surface,
    p: usize,
) -> impl Iterator<Item = (usize, f64, Pair)> {
    let (point, zeta, owner) = (surface.points[p], surface.zetas[p], surface.owners[p]);
    let atoms = molecule.atoms().iter().enumerate();
    atoms
        .filter(move |(a, _)| *a != owner)
        .map(move |(a, atom)| {
            let center = [atom.position.x, atom.position.y, atom.position.z];
            let r = distance(point, center);
            let pair = Pair {
                d: [0, 1, 2].map(|k| point[k] - center[k]),
                r,
                x: zeta * r,
            };
            (a, f64::from(nuclear_charge(atom)), pair)
        })
}

/// `∂F_μν = −∂ Σ_P (μν|P) q_P` at fixed charges `q`, `3 natoms` symmetric
/// `nao × nao` matrices: the functions' centres and the points both move.
#[debug_requires(eq!(q.len(), surface.len()), "one charge per surface point")]
#[must_use]
pub fn fock(basis: &BasisSet, surface: &Surface, q: &[f64]) -> Vec<f64> {
    let (nao, natoms) = (basis.nao_sphe() as usize, basis.natoms() as usize);
    let shells = shells(basis);
    let pairs = shell_pairs(&shells);
    // Every coordinate's spherical block of one shell pair.
    let blocks: Vec<Vec<Vec<f64>>> = pairs
        .par_iter()
        .map(|&(sa, sb)| {
            let (a, b) = (&shells[sa], &shells[sb]);
            let (va, vb) = (&a.harmonics, &b.harmonics);
            let order = va.l() + vb.l() + 1;
            let (hermite, mut table) = (hermite_indices(order), Table::new(order));
            let nh = hermite.len();
            let mut cartesian = vec![vec![0.0; va.ncart() * vb.ncart()]; 3 * natoms];
            for pair in PrimitivePair::all(a, b, 1) {
                // Each atom's points together: −Σ_P q_P R_tuv.
                let mut fields = vec![0.0; natoms * nh];
                for (p, q) in q.iter().enumerate() {
                    let field = &mut fields[surface.owners[p] * nh..][..nh];
                    pair.coulomb(surface, p, &mut table).add_to(-q, field);
                }
                for (x, derivatives) in DIRECTIONS.into_iter().enumerate() {
                    let (atom, k) = ([a.atom, b.atom][x / 3], x % 3);
                    let powers = va.powers().iter();
                    let powers = powers.flat_map(|i| vb.powers().iter().map(move |j| (*i, *j)));
                    for (at, powers) in powers.enumerate() {
                        let mut e = vec![0.0; nh];
                        pair.add_expansion(powers, derivatives, 1.0, &hermite, &mut e);
                        for (owner, field) in fields.chunks_exact(nh).enumerate() {
                            let value: f64 = e.iter().zip(field).map(|(e, r)| e * r).sum();
                            cartesian[3 * atom + k][at] += value;
                            cartesian[3 * owner + k][at] -= value;
                        }
                    }
                }
            }
            let blocks = cartesian.iter();
            blocks.map(|block| to_spherical(block, va, vb)).collect()
        })
        .collect();
    let mut out = vec![0.0; 3 * natoms * nao * nao];
    for (&(sa, sb), blocks) in pairs.iter().zip(&blocks) {
        let (a, b) = (&shells[sa], &shells[sb]);
        for (f, block) in out.chunks_exact_mut(nao * nao).zip(blocks) {
            for (at, value) in block.iter().enumerate() {
                let (mu, nu) = (
                    a.offset + at / b.harmonics.nsph(),
                    b.offset + at % b.harmonics.nsph(),
                );
                f[mu + nao * nu] = *value;
                f[nu + nao * mu] = *value;
            }
        }
    }
    out
}

/// `∂/∂A` along x, y and z, then `∂/∂B`.
const DIRECTIONS: [([usize; 3], [usize; 3]); 6] = [
    ([1, 0, 0], [0, 0, 0]),
    ([0, 1, 0], [0, 0, 0]),
    ([0, 0, 1], [0, 0, 0]),
    ([0, 0, 0], [1, 0, 0]),
    ([0, 0, 0], [0, 1, 0]),
    ([0, 0, 0], [0, 0, 1]),
];
