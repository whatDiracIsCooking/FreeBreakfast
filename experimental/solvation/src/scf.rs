//! The solvated Hartree-Fock (#5670): [`Pcm::term`] as host_scf's Fock hook,
//! and its total nuclear gradient (#5681): [`solvent_gradient`] as host_scf's
//! gradient hook. Nothing else.

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::Result;
use fb_host_scf::rhf::{Options, Scf, rhf};
use fb_host_scf::rhf_gradient::{NuclearGradient, rhf_gradient};

use crate::energy::{Pcm, dot, symmetric_charges};
use crate::gradient::solvent_gradient;

/// A converged solvated SCF.
#[derive(Clone, Debug)]
pub struct Solvated {
    /// The SCF; its energy and Fock matrix include the solvent's.
    pub scf: Scf,
    /// The solvation free energy `G` at the converged density, hartree.
    pub solvation: f64,
    /// The converged surface charges, `energy::symmetric_charges`.
    pub charges: Vec<f64>,
}

/// The closed-shell DF-RHF of `molecule` in the cavity `pcm`, the arguments
/// [`rhf`]'s and `pcm` built over the same `basis`.
///
/// # Errors
///
/// [`rhf`]'s.
pub fn solvated_rhf(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    core: &[f64],
    pcm: &Pcm,
    options: &Options,
) -> Result<Solvated> {
    let mut hook = |d: &[f64]| pcm.term(d);
    let scf = rhf(molecule, basis, aux, core, Some(&mut hook), options)?;
    let v = pcm.potential(&scf.density);
    let charges = symmetric_charges(&pcm.solver, &v);
    Ok(Solvated {
        solvation: 0.5 * dot(&charges, &v),
        charges,
        scf,
    })
}

/// The total nuclear gradient of `solvated`, [`solvated_rhf`]'s over
/// `core_hamiltonian` with the same `molecule`, `basis`, `aux` and `pcm`,
/// hartree/bohr: the vacuum terms at the solvated density, and
/// [`solvent_gradient`] as its `hook`.
///
/// `G` is stationary in `D` (its Fock term is `∂G/∂D`) but, for IEF-PCM and
/// SS(V)PE, not in the charges, so the term is not its explicit derivative
/// at fixed `q`: [`solvent_gradient`] carries the transpose solve
/// `p = K⁻ᵀ v` for that.
///
/// # Errors
///
/// [`solvent_gradient`]'s.
pub fn solvated_gradient(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    pcm: &Pcm,
    solvated: &Solvated,
) -> Result<NuclearGradient> {
    let term = solvent_gradient(pcm, &solvated.scf.density)?;
    let mut hook = |_: &[f64]| term.clone();
    let scf = &solvated.scf;
    Ok(rhf_gradient(molecule, basis, aux, scf, Some(&mut hook)))
}
