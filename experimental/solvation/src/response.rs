//! The solvent's linear response `δD → δF` (#5674), `PCM._B_dot_x`:
//! [`Pcm::term`] with the nuclei dropped, the second derivative of `G`. A
//! coupled-perturbed solver, a Z-vector or a TDHF adds it to its product.

use crate::energy::{Pcm, symmetric_charges};

/// The Fock term that the symmetric `delta` induces through the solvent,
/// `−(μν|P) q_sym[−(P|λσ) δD_λσ]`, column-major `nao × nao`: what an
/// `fb_host_scf::cphf::Kernel` returns. Since it is `∂²G/∂D²`, it is
/// symmetric for every method, on `symmetric_charges`; on `K⁻¹ R v` alone
/// it would not be for IEF-PCM and SS(V)PE.
#[must_use]
pub fn kernel(pcm: &Pcm, delta: &[f64]) -> Vec<f64> {
    pcm.fock(&symmetric_charges(&pcm.solver, &pcm.electronic(delta)))
}
