//! The second nuclear derivatives of S and of the areas, contracted (#5912):
//! `Σ a_P b_Q ∂²S_PQ` and `Σ a_P ∂²A_P`. `pyscf.solvent.hessian.pcm`'s
//! `get_d2D_d2S` (its S half), `get_d2Sii` and `get_d2F_d2A`, never the
//! derivative arrays.
//!
//! Every result is `3 natoms × 3 natoms` values, element
//! `(3 A + k) 3 natoms + (3 B + l)`, symmetric. The kept points are taken as
//! fixed. The switching function's second derivative is continuous and its
//! third is not.

use contracts::debug_requires;
use fb_basis::molecule::Molecule;
use fb_core::eq;
use fb_core::error_handling::Result;

use crate::matrices::Pair;
use crate::surface::{
    Options, Surface, SwitchingBlock, isotropic_and_along, log_switching_gradient,
    log_switching_hessian,
};
use crate::surface_gradient::{add, field_slope, times};

/// The second derivatives of one surface's S and A.
#[derive(Clone, Debug)]
pub struct SurfaceHessian<'a> {
    surface: &'a Surface,
    /// `∂ ln F_P/∂R`, `3 natoms` values per point.
    gradient: Vec<f64>,
    /// `∂² ln F_P`.
    blocks: Vec<SwitchingBlock>,
    size: usize,
}

impl<'a> SurfaceHessian<'a> {
    /// The second derivatives of `surface`, which is
    /// `Surface::new(molecule, options)`.
    ///
    /// # Errors
    ///
    /// [`Surface::new`]'s.
    pub fn new(
        molecule: &Molecule,
        surface: &'a Surface,
        options: &Options,
    ) -> Result<SurfaceHessian<'a>> {
        Ok(SurfaceHessian {
            surface,
            gradient: log_switching_gradient(molecule, surface, options)?,
            blocks: log_switching_hessian(molecule, surface, options)?,
            size: 3 * molecule.atoms().len(),
        })
    }

    /// `Σ_PQ a_P b_Q ∂²S_PQ`.
    #[debug_requires(eq!(a.len(), self.surface.len()), "one value per point")]
    #[debug_requires(eq!(b.len(), self.surface.len()), "one value per point")]
    #[must_use]
    pub fn s(&self, a: &[f64], b: &[f64]) -> Vec<f64> {
        let surface = self.surface;
        // S_PP = c/F_P, so ∂²S_PP = S_PP (∂ ln F ⊗ ∂ ln F − ∂² ln F).
        let diagonal: Vec<f64> = (0..surface.len())
            .map(|p| a[p] * b[p] * surface.self_interaction(p))
            .collect();
        let mut out = self.switched(&diagonal, -1.0);
        // S is symmetric: each pair once.
        for p in 0..surface.len() {
            for q in 0..p {
                let (i, j) = (surface.owners[p], surface.owners[q]);
                // One sphere's points keep their distances.
                if i == j {
                    continue;
                }
                // ∂S = −g d and ∇g = (g'/r) d.
                let pair = Pair::new(surface, p, q);
                let block = isotropic_and_along(-pair.field(), -field_slope(&pair), pair.d);
                add_pair(&mut out, (i, j), a[p] * b[q] + a[q] * b[p], &block);
            }
        }
        out
    }

    /// `Σ_P a_P ∂²A_P`.
    #[debug_requires(eq!(a.len(), self.surface.len()), "one value per point")]
    #[must_use]
    pub fn area(&self, a: &[f64]) -> Vec<f64> {
        self.switched(&times(a, &self.surface.areas), 1.0)
    }

    /// `Σ_P w_P (∂ ln F_P ⊗ ∂ ln F_P + sign ∂² ln F_P)`: `∂²F_P/F_P` at 1.
    fn switched(&self, weights: &[f64], sign: f64) -> Vec<f64> {
        let mut out = vec![0.0; self.size * self.size];
        for (weight, g) in weights.iter().zip(self.gradient.chunks_exact(self.size)) {
            for (row, x) in out.chunks_exact_mut(self.size).zip(g) {
                if *x != 0.0 {
                    add(row, weight * x, g);
                }
            }
        }
        for b in &self.blocks {
            let atoms = (self.surface.owners[b.point], b.other);
            add_pair(&mut out, atoms, sign * weights[b.point], &b.block);
        }
        out
    }
}

/// `out += weight ×` the second derivative of a function of `r_i − r_j`
/// alone, `block` its own: on the two atoms' diagonal blocks, and negative
/// between them.
pub(crate) fn add_pair(
    out: &mut [f64],
    (i, j): (usize, usize),
    weight: f64,
    block: &[[f64; 3]; 3],
) {
    let size = out.len().isqrt();
    for (k, row) in block.iter().enumerate() {
        for (l, value) in row.iter().enumerate() {
            let value = weight * value;
            out[(3 * i + k) * size + 3 * i + l] += value;
            out[(3 * j + k) * size + 3 * j + l] += value;
            out[(3 * i + k) * size + 3 * j + l] -= value;
            out[(3 * j + k) * size + 3 * i + l] -= value;
        }
    }
}
