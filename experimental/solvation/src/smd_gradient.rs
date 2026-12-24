//! SMD's total energy and its nuclear gradient (#6397): [`scf`]'s solvated
//! DF-RHF and gradient on [`smd`]'s surface, with [`cds`]'s term and
//! [`cds_gradient`]'s. `G_CDS` is a constant of the SCF, so nothing couples
//! the two.
//!
//! Oxygen's radius follows the solvent's acidity and no geometry, so the
//! spheres are rigid and `scf::solvated_gradient` is whole as it stands.
//!
//! [`scf`]: crate::scf
//! [`cds`]: crate::cds
//! [`cds_gradient`]: crate::cds_gradient

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::Result;
use fb_host_scf::rhf::Options;
use fb_host_scf::rhf_gradient::NuclearGradient;

use crate::cds::free_energy;
use crate::cds_gradient::free_energy_gradient;
use crate::energy::Pcm;
use crate::matrices::Method;
use crate::scf::{Solvated, solvated_gradient, solvated_rhf};
use crate::smd::{self, Solvent};

/// A converged SMD calculation.
#[derive(Clone, Debug)]
pub struct Smd {
    /// The solvent.
    pub solvent: Solvent,
    /// The electrostatics: IEF-PCM on [`smd::options`]' surface.
    pub pcm: Pcm,
    /// The SCF in it; its energy is without [`Smd::cds`].
    pub solvated: Solvated,
    /// `G_CDS`, [`free_energy`], hartree.
    pub cds: f64,
}

impl Smd {
    /// SMD's total energy, hartree.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.solvated.scf.energy + self.cds
    }
}

/// The closed-shell DF-RHF of `molecule` in SMD's `solvent`, the other
/// arguments [`solvated_rhf`]'s.
///
/// # Errors
///
/// An element without a radius of either kind, and [`solvated_rhf`]'s.
pub fn smd_rhf(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    core: &[f64],
    solvent: &Solvent,
    options: &Options,
) -> Result<Smd> {
    let cavity = smd::options(molecule, solvent)?;
    let cds = free_energy(molecule, solvent)?;
    let pcm = Pcm::new(molecule, basis, Method::IefPcm, solvent.epsilon, &cavity)?;
    Ok(Smd {
        solvated: solvated_rhf(molecule, basis, aux, core, &pcm, options)?,
        solvent: solvent.clone(),
        pcm,
        cds,
    })
}

/// The nuclear gradient of [`Smd::energy`], hartree/bohr, of [`smd_rhf`]'s
/// `smd` with the same `molecule`, `basis` and `aux`. Its `hook` is all that
/// SMD adds: `gradient::solvent_gradient` and [`free_energy_gradient`].
///
/// It jumps where `cds`' accessible spheres first touch, as
/// [`free_energy_gradient`] does.
///
/// # Errors
///
/// [`solvated_gradient`]'s and [`free_energy_gradient`]'s.
pub fn gradient(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    smd: &Smd,
) -> Result<NuclearGradient> {
    let mut out = solvated_gradient(molecule, basis, aux, &smd.pcm, &smd.solvated)?;
    let term = free_energy_gradient(molecule, &smd.solvent)?;
    for own in [Some(&mut out.total), out.hook.as_mut()] {
        let own = own.into_iter().flatten();
        own.zip(&term).for_each(|(g, t)| *g += t);
    }
    Ok(out)
}
