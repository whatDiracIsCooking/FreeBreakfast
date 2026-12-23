//! The solvent term of the nuclear gradient (#5673), the README's "The
//! gradient": `∂G/∂R` at a fixed density. The solvated SCF is variational in
//! `D`, so at its converged density this is the solvent's whole
//! contribution, beside the vacuum gradient's terms at that density.

use fb_core::error_handling::Result;

use crate::energy::{Pcm, symmetric_charges};
use crate::esp_gradient::potential_gradient;
use crate::matrices::Matrices;
use crate::surface_gradient::SurfaceGradient;

/// `∂G/∂R` at the symmetric density `d` held fixed, hartree/bohr, `3 natoms`
/// values, `3 A + k`:
///
/// `q_sym · ∂v + ½ (pᵀ ∂R v − pᵀ ∂K q)`, `q = K⁻¹ R v`, `p = K⁻ᵀ v`.
///
/// # Errors
///
/// [`SurfaceGradient::new`]'s.
pub fn solvent_gradient(pcm: &Pcm, d: &[f64]) -> Result<Vec<f64>> {
    let v = pcm.potential(d);
    let (q, p) = (pcm.solver.solve(&v), pcm.solver.adjoint(&v));
    let mut out = potential_gradient(
        &pcm.molecule,
        &pcm.basis,
        &pcm.surface,
        &pcm.aux,
        d,
        &symmetric_charges(&pcm.solver, &v),
    );
    let matrices = Matrices::new(&pcm.surface);
    let surface = SurfaceGradient::new(&pcm.molecule, &pcm.surface, &pcm.options)?;
    let k = surface.k(&matrices, pcm.method, pcm.epsilon, &p, &q);
    let r = surface.r(&matrices, pcm.method, pcm.epsilon, &p, &v);
    for (out, (k, r)) in out.iter_mut().zip(k.iter().zip(&r)) {
        *out += 0.5 * (r - k);
    }
    Ok(out)
}
