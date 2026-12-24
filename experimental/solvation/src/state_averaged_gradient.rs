//! The state-averaged field's explicit nuclear derivative (#5899), as one
//! function of two densities: the README's "`nonequilibrium`", "What the
//! state-averaged field adds to those Lagrangians". The densities are fixed
//! AO matrices, so this is what the solvent adds to a state's gradient beside
//! the terms that move them.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;

use crate::energy::{Pcm, symmetric_charges};
use crate::esp_gradient::{nuclear_gradient, potential_gradient};
use crate::matrices::Matrices;
use crate::surface_gradient::SurfaceGradient;

/// The derivative in the field of the symmetric average `d_bar`, hartree/bohr,
/// `3 natoms` values, `3 A + k`, `Q` the symmetrized `K⁻¹ R`, `q̄ = Q v̄`:
///
/// - with `nuclei`, of a state's `g = q̄ · v − ½ q̄ · v̄`, `v` the potential of
///   the nuclei and the symmetric density `d`:
///   `q̄ · ∂v + Q[v − v̄] · ∂v̄ + v̄ᵀ ∂Q (v − ½ v̄)`;
/// - without, of `q̄ · v`, `v` the potential of `d` alone, a response density
///   or a symmetrized transition density:
///   `q̄ · ∂v + Q[v] · ∂v̄ + v̄ᵀ ∂Q v`.
///
/// The second is linear in `d`, and is what the first gains when `d` is added
/// to its state's density.
///
/// # Errors
///
/// [`SurfaceGradient::new`]'s.
#[debug_requires(eq!(d.len(), (pcm.basis.nao_sphe() as usize).pow(2)), "D is nao × nao")]
#[debug_requires(eq!(d_bar.len(), d.len()), "both densities are nao × nao")]
pub fn explicit(pcm: &Pcm, d: &[f64], d_bar: &[f64], nuclei: bool) -> Result<Vec<f64>> {
    let mean = pcm.potential(d_bar);
    // What Q[·] and ∂Q take: v − v̄ and v − ½ v̄, or v twice.
    let (shift, right) = if nuclei {
        let v = pcm.potential(d);
        (combine(&v, -1.0, &mean), combine(&v, -0.5, &mean))
    } else {
        let v = pcm.electronic(d);
        (v.clone(), v)
    };
    let charges = symmetric_charges(&pcm.solver, &mean);
    let along = |d: &[f64], q: &[f64]| {
        potential_gradient(&pcm.molecule, &pcm.basis, &pcm.surface, &pcm.aux, d, q)
    };
    let mut out = along(d, &charges);
    if !nuclei {
        add(
            &mut out,
            -1.0,
            &nuclear_gradient(&pcm.molecule, &pcm.surface, &charges),
        );
    }
    add(
        &mut out,
        1.0,
        &along(d_bar, &symmetric_charges(&pcm.solver, &shift)),
    );

    // v̄ᵀ ∂Q x is the mean of aᵀ ∂(K⁻¹ R) b = pᵀ (∂R b − ∂K q), p = K⁻ᵀ a and
    // q = K⁻¹ R b, over (a, b) = (v̄, x) and (x, v̄).
    let matrices = Matrices::new(&pcm.surface);
    let surface = SurfaceGradient::new(&pcm.molecule, &pcm.surface, &pcm.options)?;
    for (a, b) in [(&mean, &right), (&right, &mean)] {
        let (p, q) = (pcm.solver.adjoint(a), pcm.solver.solve(b));
        let r = surface.r(&matrices, pcm.method, pcm.epsilon, &p, b);
        let k = surface.k(&matrices, pcm.method, pcm.epsilon, &p, &q);
        add(&mut out, 0.5, &r);
        add(&mut out, -0.5, &k);
    }
    Ok(out)
}

/// `a + scale b`.
fn combine(a: &[f64], scale: f64, b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a + scale * b).collect()
}

/// `out += scale x`.
fn add(out: &mut [f64], scale: f64, x: &[f64]) {
    out.iter_mut().zip(x).for_each(|(o, x)| *o += scale * x);
}
