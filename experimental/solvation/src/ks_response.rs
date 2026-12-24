//! The linear response of a solvated DF-RKS (#6407): the functional's kernel
//! and the solvent's together, `δD → δ(V_xc + F_solvent)`, and the static
//! polarizability they give through `fb_host_scf::cphf`:
//!
//! ```text
//! (ε_a − ε_i) U_ai + C_virᵀ (J − (x/2) K + f_xc + K_solvent)[δD] C_occ = −C_virᵀ r C_occ.
//! ```
//!
//! **Two regimes, one function.** A static field gives the solvent time to
//! relax, and `K_solvent` is `response::kernel` at the [`Pcm`] the SCF ran
//! in. A field too quick for the solvent's nuclei moves its electrons alone:
//! the slow charges stay the ground state's, already in the orbitals, and
//! what answers is `K∞`, `response::kernel` at [`optical`]'s cavity. So each
//! function here takes the cavity that answers.
//!
//! A uniform field moves no nucleus, so neither the grid nor the cavity
//! responds. The field is the one at the solute, with no cavity-field factor
//! in it.

use fb_core::error_handling::Result;
use fb_grid::ao::Ao;
use fb_grid::ks_kernel::KsKernel;
use fb_grid::ks_scf::Rks;
use fb_host_scf::cphf;

use crate::energy::Pcm;
use crate::matrices::{Matrices, Solver};
use crate::response;

/// `f_xc[δD] + K_solvent[δD]` at the symmetric `delta`, column-major
/// `nao × nao`, symmetric: what an `fb_host_scf::cphf::Kernel` returns. `xc`
/// is the functional's at the ground state's density, `pcm` the cavity that
/// answers (module doc). The solvent's half alone, which is what is added to
/// `ks_excitations::matrices`, is `response::kernel(pcm, delta)`.
#[must_use]
pub fn kernel(xc: &KsKernel<'_>, pcm: &Pcm, delta: &[f64]) -> Vec<f64> {
    let mut out = xc.apply(delta);
    let solvent = response::kernel(pcm, delta);
    out.iter_mut().zip(&solvent).for_each(|(o, s)| *o += s);
    out
}

/// `pcm` with its equations at the optical dielectric constant `epsilon`
/// (`ε∞ = n²`, water's 1.78), the solver `nonequilibrium::Nonequilibrium`
/// holds: `response::kernel` there is `K∞`. Only its response means
/// anything: its `term` at a density is an equilibrium at ε∞, not the
/// solvated energy.
#[must_use]
pub fn optical(pcm: &Pcm, epsilon: f64) -> Pcm {
    let mut out = pcm.clone();
    out.epsilon = epsilon;
    out.solver = Solver::new(&Matrices::new(&pcm.surface), pcm.method, epsilon);
    out
}

/// The dipole polarizability of `rks`, `ks::solvated_rks`'s, `α[k][l] =
/// ∂μ_k/∂E_l`, atomic units: the static one at the SCF's own `pcm`, the
/// quick field's at [`optical`]'s of it.
///
/// # Errors
///
/// `cphf::polarizability`'s: the SCF is not a minimum, or the equations did
/// not converge.
pub fn polarizability(rks: &Rks, pcm: &Pcm, options: &cphf::Options) -> Result<[[f64; 3]; 3]> {
    let ao = Ao::new(&rks.basis);
    let xc = KsKernel::new(&rks.grid, &ao, &rks.scf.density, rks.functional);
    let mut apply = |delta: &[f64]| kernel(&xc, pcm, delta);
    cphf::polarizability(&rks.scf, &rks.basis, Some(&mut apply), options)
}
