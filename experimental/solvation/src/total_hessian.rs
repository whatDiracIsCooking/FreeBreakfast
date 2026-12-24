//! The total nuclear Hessian of the solvated DF-RHF (#6396):
//! `fb_host_scf::rhf_hessian` with this package's three pieces as its hook,
//! the ones its "The Hessian's terms" names. With `F_s` the solvent's Fock
//! term,
//!
//! ```text
//! ∂²G/∂R∂R' at a fixed D   hessian::solvent_hessian
//! ∂F_s/∂R   at a fixed D   fock_derivative::fock_derivative
//! δD → δF_s                response::kernel
//! ```
//!
//! [`solvent_term`] is the first two. Another model's Hessian over a [`Pcm`]
//! adds its own terms to them and calls `rhf_hessian` itself.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_host_scf::cphf;
use fb_host_scf::hook::{HessianHook, HessianTerm};
use fb_host_scf::rhf_hessian::{NuclearHessian, rhf_hessian};

use crate::energy::Pcm;
use crate::fock_derivative::fock_derivative;
use crate::hessian::solvent_hessian;
use crate::response::kernel;
use crate::scf::Solvated;

/// The total nuclear Hessian of `solvated`, `scf::solvated_rhf`'s over
/// `core_hamiltonian` with the same `molecule`, `basis`, `aux` and `pcm`,
/// hartree/bohr², the orbitals' response solved to `options`.
///
/// Its `terms` are `rhf_hessian`'s at the solvated density, the response's
/// with the solvent in it, and its `hook` is [`solvent_hessian`], the
/// solvent's explicit share. `total` is not symmetrized: its asymmetry is
/// the response's residual.
///
/// # Errors
///
/// [`solvent_term`]'s and `rhf_hessian`'s.
pub fn hessian(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    pcm: &Pcm,
    solvated: &Solvated,
    options: &cphf::Options,
) -> Result<NuclearHessian> {
    let term = solvent_term(pcm, &solvated.scf.density)?;
    let mut term = |_: &[f64]| term.clone();
    let mut kernel = |delta: &[f64]| kernel(pcm, delta);
    let hook = HessianHook {
        term: &mut term,
        kernel: Some(&mut kernel),
    };
    rhf_hessian(molecule, basis, aux, &solvated.scf, Some(hook), options)
}

/// The solvent's `HessianTerm` at the symmetric density `d` held fixed: what
/// a hook over `pcm` returns, its kernel [`kernel`].
///
/// # Errors
///
/// [`solvent_hessian`]'s and [`fock_derivative`]'s.
#[debug_requires(eq!(d.len(), (pcm.basis.nao_sphe() as usize).pow(2)), "D is nao × nao")]
pub fn solvent_term(pcm: &Pcm, d: &[f64]) -> Result<HessianTerm> {
    let potentials = fock_derivative(pcm, d)?;
    Ok(HessianTerm {
        second: solvent_hessian(pcm, d)?,
        potentials: potentials
            .chunks_exact(d.len())
            .map(<[f64]>::to_vec)
            .collect(),
    })
}
