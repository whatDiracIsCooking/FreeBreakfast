//! The total nuclear gradient of the solvated UHF (#5920):
//! [`solvent_gradient`] as host_scf's gradient hook at the total density, as
//! `scf::solvated_gradient` does it for the closed shell.

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::Result;
use fb_host_scf::hook::UhfGradientHook;
use fb_host_scf::rhf_gradient::NuclearGradient;
use fb_host_scf::uhf_gradient::uhf_gradient;

use crate::energy::Pcm;
use crate::gradient::solvent_gradient;
use crate::uhf::SolvatedUhf;

/// The total nuclear gradient of `solvated`, `uhf::solvated_uhf`'s over
/// `core_hamiltonian` with the same `molecule`, `basis`, `aux` and `pcm`,
/// hartree/bohr: the vacuum terms at the two solvated spin densities, and
/// [`solvent_gradient`] at their sum as its `hook`.
///
/// # Errors
///
/// [`solvent_gradient`]'s.
pub fn solvated_uhf_gradient(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    pcm: &Pcm,
    solvated: &SolvatedUhf,
) -> Result<NuclearGradient> {
    let term = solvent_gradient(pcm, &solvated.scf.density())?;
    let mut hook = |_: &[f64]| term.clone();
    let hook = Some(UhfGradientHook::Total(&mut hook));
    let scf = &solvated.scf;
    Ok(uhf_gradient(molecule, basis, aux, scf, hook))
}
