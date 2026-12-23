//! The solvated Hartree-Fock (#5670): [`Pcm::term`] as host_scf's Fock hook,
//! and nothing else.

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::Result;
use fb_host_scf::rhf::{Options, Scf, rhf};

use crate::energy::{Pcm, dot, symmetric_charges};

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
