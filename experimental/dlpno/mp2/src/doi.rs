//! AO values on a grid and the differential overlap integrals (paper I,
//! Eq. 4 and Scheme 2; #5527).
//!
//! [`ao_values`] evaluates every spherical AO of a basis at a list of
//! points, in the tree's AO order and normalization: the contraction as the
//! basis holds it (place it `primitive_normalized()`, as
//! `fb-integrals-host` takes it) times the shell's real solid harmonics,
//! [`fb_basis::SolidHarmonics`]'s Cartesian-to-spherical terms with their
//! `sqrt((2l-1)!!)` scale, so `∫ φ_μ φ_ν` on a grid is the host overlap.
//!
//! [`doi`] is the differential overlap of two sets of expanded functions,
//! `X_l = Σ_μ x_μl φ_μ` and `Y_m = Σ_μ y_μm φ_μ`, on a quadrature:
//!
//! `DOI_lm = sqrt( Σ_k w_k X_l(r_k)² Y_m(r_k)² )`,
//!
//! batched over the points on the caller's rayon pool. [`grid`] is the
//! quadrature the method takes, `fb-grid`'s molecular grid at
//! [`GRID_LEVEL`] under the original Becke partition: the DOIs only build
//! sparse maps, so three or four significant figures suffice (paper I).
//! The prototype evaluates every AO at every point; Scheme 2's sparse
//! batching is the port's (`notes/doi.md`).

use contracts::debug_requires;
use fb_basis::molecule::{Molecule, nuclear_charge};
use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::error_handling::Result;
use fb_core::{eq, lt};
use fb_grid::becke::Scheme;
use fb_grid::molecule::MolecularGrid;
use rayon::prelude::*;

use crate::linalg::matmul;

/// The DOI grid's level: `fb-grid`'s level 3.
pub const GRID_LEVEL: usize = 3;

/// The DOI grid's partition: the original Becke cell function.
pub const GRID_SCHEME: Scheme = Scheme::OriginalBecke;

/// Points evaluated together: one AO block and one product per batch.
const BATCH: usize = 128;

/// Points one rayon task sums: its batches in order, so the DOI depends on
/// the points alone, never on the thread count.
const BLOCK: usize = 32 * BATCH;

/// `molecule`'s DOI grid: [`GRID_LEVEL`] under [`GRID_SCHEME`].
///
/// # Errors
///
/// [`MolecularGrid::new`]'s: an element `fb-grid` has no stamp for.
pub fn grid(molecule: &Molecule) -> Result<MolecularGrid> {
    let charges: Vec<u32> = molecule
        .atoms()
        .iter()
        .map(|atom| nuclear_charge(atom) as u32)
        .collect();
    let nuclei: Vec<[f64; 3]> = molecule
        .positions()
        .iter()
        .map(|p| [p.x, p.y, p.z])
        .collect();
    MolecularGrid::new(&charges, &nuclei, GRID_LEVEL, GRID_SCHEME)
}

/// Every spherical AO of `basis` at every one of `points` (bohr):
/// `points.len() × nao`, column-major, so column μ is AO μ at each point.
#[must_use]
pub fn ao_values(basis: &BasisSet, points: &[[f64; 3]]) -> Vec<f64> {
    let n = points.len();
    let nao = basis.nao_sphe() as usize;
    let harmonics = SolidHarmonics::through(basis);
    let batches: Vec<Vec<f64>> = points
        .par_chunks(BATCH)
        .map(|batch| ao_batch(basis, &harmonics, batch))
        .collect();
    let mut out = vec![0.0; n * nao];
    for (b, block) in batches.iter().enumerate() {
        let width = block.len() / nao.max(1);
        for mu in 0..nao {
            let column = &mut out[mu * n + b * BATCH..][..width];
            column.copy_from_slice(&block[mu * width..][..width]);
        }
    }
    out
}

/// The AOs at one batch of points, `points.len() × nao`, column-major.
fn ao_batch(basis: &BasisSet, harmonics: &[SolidHarmonics], points: &[[f64; 3]]) -> Vec<f64> {
    let n = points.len();
    let mut out = vec![0.0; n * basis.nao_sphe() as usize];
    for (s, shell) in (0u32..).zip(basis.shells()) {
        let h = &harmonics[shell.angular_momentum() as usize];
        let l = h.l();
        let first = basis.ao_offset_sphe(s) as usize;
        let center = shell.center();
        // x^t, y^u, z^v for t, u, v up to l, one point at a time.
        let mut powers = vec![[1.0; 3]; l + 1];
        for (k, p) in points.iter().enumerate() {
            let d = [p[0] - center.x, p[1] - center.y, p[2] - center.z];
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let radial: f64 = shell
                .primitives()
                .iter()
                .map(|prim| prim.coefficient * (-prim.exponent * r2).exp())
                .sum();
            for e in 1..=l {
                for x in 0..3 {
                    powers[e][x] = powers[e - 1][x] * d[x];
                }
            }
            for m in 0..h.nsph() {
                let angular: f64 = h
                    .column(m)
                    .iter()
                    .map(|term| {
                        term.c
                            * powers[term.t][0]
                            * powers[term.u][1]
                            * powers[l - term.t - term.u][2]
                    })
                    .sum();
                out[k + n * (first + m)] = radial * angular;
            }
        }
    }
    out
}

/// The differential overlaps `DOI_lm` of the functions `x` and `y` expand
/// in `basis`'s AOs (`nao × nx` and `nao × ny`, column-major) on the
/// quadrature `points` (bohr) and `weights` (bohr³): `nx × ny`,
/// column-major.
///
/// Each entry is the square root of a sum of `w_k (X_l² Y_m²)` over the
/// points, in their order, so a DOI is non-negative for non-negative
/// weights, unchanged by a sign flip of any column of `x` or `y`, and
/// exactly symmetric when `x` is `y`.
#[debug_requires(lt!(0, basis.nao_sphe()), "the basis has functions")]
#[debug_requires(eq!(points.len(), weights.len()), "one weight per point")]
#[debug_requires(eq!(x.len() % basis.nao_sphe() as usize, 0), "x has nao rows")]
#[debug_requires(eq!(y.len() % basis.nao_sphe() as usize, 0), "y has nao rows")]
#[must_use]
pub fn doi(
    basis: &BasisSet,
    points: &[[f64; 3]],
    weights: &[f64],
    x: &[f64],
    y: &[f64],
) -> Vec<f64> {
    let nao = basis.nao_sphe() as usize;
    let (nx, ny) = (x.len() / nao, y.len() / nao);
    let harmonics = SolidHarmonics::through(basis);
    let blocks: Vec<Vec<f64>> = points
        .par_chunks(BLOCK)
        .zip(weights.par_chunks(BLOCK))
        .map(|(points, weights)| {
            let mut sum = vec![0.0; nx * ny];
            for (points, weights) in points.chunks(BATCH).zip(weights.chunks(BATCH)) {
                let n = points.len();
                let phi = ao_batch(basis, &harmonics, points);
                let square = |c: &[f64], width: usize| -> Vec<f64> {
                    let mut v = matmul(&phi, (n, nao), false, c, (nao, width), false);
                    v.iter_mut().for_each(|e| *e *= *e);
                    v
                };
                let xx = square(x, nx);
                let yy = square(y, ny);
                for m in 0..ny {
                    let ym = &yy[m * n..][..n];
                    for l in 0..nx {
                        let xl = &xx[l * n..][..n];
                        let mut part = 0.0;
                        for k in 0..n {
                            part += weights[k] * (xl[k] * ym[k]);
                        }
                        sum[l + nx * m] += part;
                    }
                }
            }
            sum
        })
        .collect();
    let mut total = vec![0.0; nx * ny];
    for block in &blocks {
        for (t, b) in total.iter_mut().zip(block) {
            *t += b;
        }
    }
    total.iter().map(|v| v.sqrt()).collect()
}
