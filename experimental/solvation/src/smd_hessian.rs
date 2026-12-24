//! SMD's total nuclear Hessian (#6405): [`total_hessian`] on [`smd`]'s
//! surface and [`cds_hessian`]'s term. `G_CDS` is a constant of the SCF, so
//! it adds nothing to the orbitals' response.
//!
//! [`total_hessian`]: crate::total_hessian
//! [`smd`]: crate::smd
//! [`cds_hessian`]: crate::cds_hessian

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::Result;
use fb_host_scf::cphf;
use fb_host_scf::rhf_hessian::NuclearHessian;

use crate::cds_hessian::free_energy_hessian;
use crate::smd_gradient::Smd;
use crate::total_hessian;

/// The nuclear Hessian of [`Smd::energy`], hartree/bohr², of
/// `smd_gradient::smd_rhf`'s `smd` with the same `molecule`, `basis` and
/// `aux`, the orbitals' response solved to `options`.
///
/// Its `hook` is SMD's explicit share, `hessian::solvent_hessian` and
/// [`free_energy_hessian`]. `total` is not symmetrized: its asymmetry is the
/// response's residual.
///
/// # Errors
///
/// [`total_hessian::hessian`]'s, and [`free_energy_hessian`]'s, which
/// refuses a geometry where `G_CDS` has no second derivative.
pub fn hessian(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    smd: &Smd,
    options: &cphf::Options,
) -> Result<NuclearHessian> {
    // First, so that a refused geometry costs no response.
    let term = free_energy_hessian(molecule, &smd.solvent)?;
    let mut out = total_hessian::hessian(molecule, basis, aux, &smd.pcm, &smd.solvated, options)?;
    for own in [Some(&mut out.total), out.hook.as_mut()] {
        let own = own.into_iter().flatten();
        own.zip(&term).for_each(|(h, t)| *h += t);
    }
    Ok(out)
}
