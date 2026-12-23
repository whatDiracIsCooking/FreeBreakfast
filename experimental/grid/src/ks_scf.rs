//! The self-consistent closed-shell Kohn-Sham energy of a pure functional
//! or a hybrid, density-fitted: [`fb_host_scf::rhf::rhf`] with [`ks::vxc`] through its
//! Fock hook, PySCF's `dft.RKS(mol).density_fit()`.
//!
//! **The equations.** With `D = 2 C_occ C_occᵀ`, `h = T + V`, J and K
//! fitted, x the functional's fraction of exact exchange
//! ([`crate::xc::Functional::exact_exchange`]) and E_xc its semilocal part, the
//! quadrature of [`crate::ks`] on one molecular grid,
//!
//! ```text
//! E = tr(D h) + ½ tr(D J) − (x/4) tr(D K) + E_xc[D] + E_nuc,
//! F = ∂E/∂D = h + J − (x/2) K + V_xc[D],   V_xc = ∂E_xc/∂D,
//! ```
//!
//! so the SCF is `rhf`'s at the exchange fraction x
//! ([`fb_host_scf::rhf::Options::exchange`]; a pure functional's is 0, and
//! no K is built) with a hook that returns `(V_xc[D], E_xc[D])` at each
//! turn's D, the hook's contract
//! ([`fb_host_scf::hook`]) as it stands: `E_xc` is not linear in D, and
//! `V_xc` is its derivative, not a half of anything. `ks::vxc`'s V is the
//! exact derivative of the quadrature `ks::vxc` sums, not of the integral
//! it stands for, so the energy is stationary at the converged orbitals
//! whatever the grid's error.
//!
//! **The grid** is built once, under [`crate::becke::Scheme::Ssf`], and
//! held for the whole SCF: it depends on the nuclei alone. The AOs are evaluated chunk
//! by chunk at every build, not kept.
//!
//! **What is returned.** `rhf`'s last build is the converged one and its
//! `Scf` is that build's (`density` the D it was given, `fock` and
//! `energy` its own), so the last hook call's E_xc and electron count
//! belong to the same D.

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::Result;
use fb_host_scf::rhf::{Options, Scf, core_hamiltonian, rhf};

use crate::ao::Ao;
use crate::becke::Scheme;
use crate::ks;
use crate::molecule::MolecularGrid;
use crate::xc::Functional;

/// A converged closed-shell Kohn-Sham SCF.
#[derive(Clone, Debug)]
pub struct Rks {
    /// The SCF: its `energy` the total, E_xc and the nuclear repulsion
    /// included, its `fock` `h + J − (x/2) K + V_xc`, its `exchange` x.
    pub scf: Scf,
    /// The functional it ran with.
    pub functional: Functional,
    /// The semilocal `E_xc` at `scf.density`, hartree: a hybrid's exact
    /// exchange is not in it.
    pub exc: f64,
    /// The electron count on the grid at `scf.density`, `Σ_g w_g ρ_g`.
    pub electrons: f64,
    /// The grid every build took.
    pub grid: MolecularGrid,
}

/// The self-consistent Kohn-Sham energy of the closed-shell `molecule` in
/// `basis`, fitted in `aux` (both placed `primitive_normalized()` on
/// `molecule`, `basis` by name, as [`rhf`] takes them), with `functional`
/// on the [`Scheme::Ssf`] grid of `level`.
///
/// `options` is [`rhf`]'s, but for its exchange fraction, which is
/// `functional`'s [`exact_exchange`](Functional::exact_exchange): whatever `options.exchange` holds is not read.
///
/// # Errors
///
/// - [`MolecularGrid::new`]'s, for a level or an element without a grid;
/// - [`ks::vxc`]'s;
/// - [`rhf`]'s: an open shell, a metric or an eigensolve that fails, or a
///   run that does not converge.
pub fn rks(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    level: usize,
    functional: Functional,
    options: &Options,
) -> Result<Rks> {
    let (charges, nuclei) = nuclei(molecule);
    let grid = MolecularGrid::new(&charges, &nuclei, level, Scheme::Ssf)?;
    let ao = Ao::new(basis);
    let core = core_hamiltonian(basis, molecule);
    let options = Options {
        exchange: functional.exact_exchange(),
        ..*options
    };
    // The last build's E_xc and N, or the first error: a hook returns no
    // Result, so a failed build hands the SCF zeros and is reported after.
    let mut last = Ok((0.0, 0.0));
    let mut hook = |d: &[f64]| match ks::vxc(&grid, &ao, d, functional) {
        Ok(xc) => {
            if last.is_ok() {
                last = Ok((xc.exc, xc.electrons));
            }
            (xc.matrix, xc.exc)
        }
        Err(e) => {
            if last.is_ok() {
                last = Err(e);
            }
            (vec![0.0; d.len()], 0.0)
        }
    };
    let scf = rhf(molecule, basis, aux, &core, Some(&mut hook), &options);
    let (exc, electrons) = last?;
    Ok(Rks {
        scf: scf?,
        functional,
        exc,
        electrons,
        grid,
    })
}

/// The charges and positions (bohr) of `molecule`'s nuclei, as a grid takes
/// them.
fn nuclei(molecule: &Molecule) -> (Vec<u32>, Vec<[f64; 3]>) {
    molecule
        .atoms()
        .iter()
        .map(|atom| {
            let r = &atom.position;
            (u32::from(atom.element.z()), [r.x, r.y, r.z])
        })
        .unzip()
}
