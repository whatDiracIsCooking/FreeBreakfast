//! The total nuclear gradient of the solvated DF-RKS (#6406). The energy of
//! `ks::solvated_rks` is stationary in D, so the solvent adds to
//! `fb_grid::ks_scf::gradient`'s terms its own explicit one and nothing else:
//!
//! ```text
//! dE/dR = dE_DF-RHF/dR (at x, W over F) + ∂E_xc/∂R |_D + ∂G/∂R |_D,
//! ```
//!
//! `fb_host_scf::rhf_gradient` at the functional's exchange fraction, its W
//! over the F that holds both potentials, with the last two terms summed as
//! its hook's. The grid and the cavity both ride on the nuclei, each in its
//! own term: `∂E_xc/∂R` has the points' motion and their weights'
//! (`fb_grid::ks_gradient`), `∂G/∂R` the surface's
//! ([`solvent_gradient`]).

use fb_core::error_handling::Result;
use fb_grid::{ks_gradient, response};
use fb_host_scf::rhf_gradient::rhf_gradient;

use crate::energy::Pcm;
use crate::gradient::solvent_gradient;
use crate::ks::SolvatedRks;

/// The gradient and its terms, hartree/bohr, each `3 natoms` values,
/// `3 A + k`.
#[derive(Clone, Debug, PartialEq)]
pub struct Gradient {
    /// `dE/dR`, every term's sum.
    pub total: Vec<f64>,
    /// `fb_host_scf::rhf_gradient::NuclearGradient::terms`' six at the
    /// solvated density.
    pub terms: [Vec<f64>; 6],
    /// The semilocal E_xc's, at fixed D: explicit, riding and weight.
    pub xc: response::Gradient,
    /// The solvent's, `∂G/∂R` at fixed D.
    pub solvent: Vec<f64>,
}

/// The nuclear gradient of `solvated`, `ks::solvated_rks`'s in `pcm`. Its
/// error is first order in the SCF's residual.
///
/// # Errors
///
/// `fb_grid::ks_gradient::gradient`'s and [`solvent_gradient`]'s.
pub fn gradient(pcm: &Pcm, solvated: &SolvatedRks) -> Result<Gradient> {
    let rks = &solvated.rks;
    let density = &rks.scf.density;
    let xc = ks_gradient::gradient(&rks.grid, &rks.basis, density, rks.functional)?;
    let solvent = solvent_gradient(pcm, density)?;
    // The hook is called at `density`, the D both are at.
    let mut hook = |_: &[f64]| {
        xc.total()
            .iter()
            .zip(&solvent)
            .map(|(x, s)| x + s)
            .collect()
    };
    let rest = rhf_gradient(
        &rks.molecule,
        &rks.basis,
        &rks.aux,
        &rks.scf,
        Some(&mut hook),
    );
    Ok(Gradient {
        total: rest.total,
        terms: rest.terms,
        xc,
        solvent,
    })
}
