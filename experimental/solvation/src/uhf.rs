//! The solvated unrestricted Hartree-Fock (#5919): [`Pcm::term`] as the hook
//! of host_scf's [`uhf`], which calls it with the total density
//! `D = D_α + D_β`. The solvent answers the charge density alone, so its
//! Fock term is the same for both spins and nothing here knows of a spin.

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::Result;
use fb_host_scf::hook::UhfHook;
use fb_host_scf::rhf::Options;
use fb_host_scf::uhf::{Uhf, uhf};

use crate::energy::{Pcm, dot, symmetric_charges};

/// A converged solvated UHF: `scf::Solvated`'s open-shell counterpart.
#[derive(Clone, Debug)]
pub struct SolvatedUhf {
    /// The SCF; its energy and both Fock matrices include the solvent's.
    pub scf: Uhf,
    /// The solvation free energy `G` at the converged total density,
    /// hartree.
    pub solvation: f64,
    /// The converged surface charges, `energy::symmetric_charges`.
    pub charges: Vec<f64>,
}

/// The DF-UHF of `molecule` at its own multiplicity in the cavity `pcm`, the
/// arguments [`uhf`]'s and `pcm` built over the same `basis`.
///
/// A hole free to turn in vacuum, the OH radical's, is held in the cavity by
/// the surface's discretization alone, so weakly that the default
/// `max_iterations` may not do (the README's `uhf`).
///
/// # Errors
///
/// [`uhf`]'s.
pub fn solvated_uhf(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    core: &[f64],
    pcm: &Pcm,
    options: &Options,
) -> Result<SolvatedUhf> {
    let mut hook = |d: &[f64]| pcm.term(d);
    let hook = Some(UhfHook::Total(&mut hook));
    let scf = uhf(molecule, basis, aux, core, hook, options)?;
    let v = pcm.potential(&scf.density());
    let charges = symmetric_charges(&pcm.solver, &v);
    Ok(SolvatedUhf {
        solvation: 0.5 * dot(&charges, &v),
        charges,
        scf,
    })
}
