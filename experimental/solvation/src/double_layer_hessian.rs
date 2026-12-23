//! The second nuclear derivative of the double layer, contracted (#5913):
//! `Σ a_P b_Q ∂²D_PQ`, `pyscf.solvent.hessian.pcm`'s `get_d2D_d2S` (its D
//! half) and never the derivative array.
//!
//! `D_PQ = g(r) d·n_Q` with `d = r_P − r_Q` and the normal fixed, so
//! `∂²D/∂r_P∂r_P = (g'/r)(d nᵀ + n dᵀ + d·n 1) + ((g'/r)'/r)(d·n) d dᵀ`.
//! The diagonal is constant, and a pair on one sphere keeps `d` and
//! contributes nothing.

use contracts::debug_requires;
use fb_basis::molecule::Molecule;
use fb_core::eq;

use crate::matrices::Pair;
use crate::surface::{Surface, isotropic_and_along};
use crate::surface_gradient::field_slope;
use crate::surface_hessian::add_pair;

/// `Σ_PQ a_P b_Q ∂²D_PQ` of `surface`, `molecule`'s:
/// `3 natoms × 3 natoms` values as [`SurfaceHessian`]'s, symmetric. D is
/// not, so `a` and `b` do not exchange.
///
/// [`SurfaceHessian`]: crate::surface_hessian::SurfaceHessian
#[debug_requires(eq!(a.len(), surface.len()), "one value per point")]
#[debug_requires(eq!(b.len(), surface.len()), "one value per point")]
#[must_use]
pub fn d(molecule: &Molecule, surface: &Surface, a: &[f64], b: &[f64]) -> Vec<f64> {
    let size = 3 * molecule.atoms().len();
    let mut out = vec![0.0; size * size];
    for (p, a) in a.iter().enumerate() {
        for (q, b) in b.iter().enumerate() {
            let (i, j) = (surface.owners[p], surface.owners[q]);
            if i != j {
                let block = pair_block(&Pair::new(surface, p, q), surface.normals[q]);
                add_pair(&mut out, (i, j), a * b, &block);
            }
        }
    }
    out
}

/// `∂²D_PQ/∂r_P∂r_P`, `n` Q's normal.
fn pair_block(pair: &Pair, n: [f64; 3]) -> [[f64; 3]; 3] {
    let (d, along, r2) = (pair.d, pair.along(n), pair.r * pair.r);
    // γ = g'/r = (G − 3g)/r² with G = 4ζ³ exp(−ζ²r²)/√π and G' = −2ζ² r G,
    // so γ'/r = −(2ζ² G + 5γ)/r².
    let slope = field_slope(pair);
    let gauss = slope * r2 + 3.0 * pair.field();
    let zeta = pair.x / pair.r;
    let curvature = -(2.0 * zeta * zeta * gauss + 5.0 * slope) / r2;
    let mut block = isotropic_and_along(slope * along, curvature * along, d);
    for (k, row) in block.iter_mut().enumerate() {
        for (l, x) in row.iter_mut().enumerate() {
            *x += slope * (d[k] * n[l] + n[k] * d[l]);
        }
    }
    block
}
