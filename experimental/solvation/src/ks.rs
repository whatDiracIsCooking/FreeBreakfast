//! The solvated DF-RKS (#6400): host_scf's `rhf` at the functional's
//! fraction x of exact exchange, its one Fock hook [`term`], the sum of the
//! grid crate's `E_xc` and the solvent's `G`, each with its derivative in D:
//!
//! ```text
//! E = tr(D h) + ½ tr(D J) − (x/4) tr(D K) + E_xc[D] + G[D] + E_nuc,
//! F = h + J − (x/2) K + V_xc[D] + F_solvent[D].
//! ```
//!
//! The solvent answers the Kohn-Sham density as it does Hartree-Fock's, by
//! [`Pcm::term`]; the two terms never meet but in F.
//!
//! **What a solvated `fb_grid::ks_scf::Rks` can be handed to.** Its orbitals,
//! `fock` and `energy` have the solvent in them, and the grid crate's
//! functions add none, so one is right where the solvent acts through the
//! orbitals alone:
//!
//! | `fb_grid` | On a solvated `Rks` |
//! |-----------|---------------------|
//! | `ks_excitations::matrices` | right as it stands, for what it is: A and B's orbital energies, fitted integrals and `f_xc` on the solvated orbitals. The solvent's own kernel is a term to add to both (#6410); without it the solvent is frozen at the ground state |
//! | `ks_excitations::{tda, tddft}` | right, for the matrices they are given |
//! | `ks_scf::gradient` | **wrong**: `∂G/∂R` is missing. Its W is over the solvated F, so `gradient::solvent_gradient` is all there is to add (#6406) |
//! | `ks_scf::polarizability` | **wrong**: the solvent does not answer the field (#6407) |
//! | `ks_scf::hessian` | **wrong**: `∂²G/∂R∂R'`, `∂F_solvent/∂R` and the solvent's kernel are missing (#6411) |
//!
//! None of the wrong ones can tell: each returns a number.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_grid::ao::Ao;
use fb_grid::becke::Scheme;
use fb_grid::ks::vxc;
use fb_grid::ks_scf::Rks;
use fb_grid::molecule::MolecularGrid;
use fb_grid::xc::Functional;
use fb_host_scf::rhf::{Options, core_hamiltonian, rhf};

use crate::energy::{Pcm, dot, symmetric_charges};
use crate::scf::Solvated;

/// A converged solvated Kohn-Sham SCF, as both packages' functions take it:
/// the two hold the same `Scf`.
#[derive(Clone, Debug)]
pub struct SolvatedRks {
    /// The SCF with `G` and the converged charges.
    pub solvated: Solvated,
    /// The SCF with the functional, `E_xc` and the grid; the module doc says
    /// which of the grid crate's functions are right on it.
    pub rks: Rks,
}

/// The functional's and the solvent's terms at one density.
#[derive(Clone, Debug, PartialEq)]
pub struct Term {
    /// `V_xc + F_solvent = ∂(E_xc + G)/∂D`, `nao × nao`, symmetric.
    pub matrix: Vec<f64>,
    /// The semilocal `E_xc`, hartree.
    pub exc: f64,
    /// The solvation free energy `G`, hartree.
    pub solvation: f64,
    /// The electrons on the grid.
    pub electrons: f64,
}

/// `functional` on `grid` and the solvent `pcm` at the symmetric density
/// `d`, `ao` the evaluator of `pcm`'s basis: what the SCF's hook adds.
///
/// # Errors
///
/// [`vxc`]'s.
#[debug_requires(eq!(d.len(), ao.nao().pow(2)), "D is nao × nao")]
pub fn term(
    grid: &MolecularGrid,
    ao: &Ao<'_>,
    functional: Functional,
    pcm: &Pcm,
    d: &[f64],
) -> Result<Term> {
    let xc = vxc(grid, ao, d, functional)?;
    let (mut matrix, solvation) = pcm.term(d);
    matrix.iter_mut().zip(&xc.matrix).for_each(|(f, v)| *f += v);
    Ok(Term {
        matrix,
        exc: xc.exc,
        solvation,
        electrons: xc.electrons,
    })
}

/// The closed-shell DF-RKS of `molecule` in the cavity `pcm`, built over the
/// same `basis`: `fb_grid::ks_scf::rks`, its arguments and its SSF grid of
/// `level`, with the solvent's term in F. `options.exchange` and `options.long_range`
/// are not read: the exchange is `functional`'s.
///
/// # Errors
///
/// `MolecularGrid::new`'s, [`term`]'s and [`rhf`]'s.
pub fn solvated_rks(
    molecule: &Molecule,
    basis: &BasisSet,
    aux: &BasisSet,
    level: usize,
    functional: Functional,
    pcm: &Pcm,
    options: &Options,
) -> Result<SolvatedRks> {
    let atoms = molecule.atoms().iter().map(|atom| {
        let r = &atom.position;
        (u32::from(atom.element.z()), [r.x, r.y, r.z])
    });
    let (charges, nuclei): (Vec<u32>, Vec<[f64; 3]>) = atoms.unzip();
    let grid = MolecularGrid::new(&charges, &nuclei, level, Scheme::Ssf)?;
    let ao = Ao::new(basis);
    let core = core_hamiltonian(basis, molecule);
    let options = Options {
        exchange: functional.exact_exchange(),
        long_range: functional.long_range(),
        ..*options
    };
    // The last build's E_xc and N, or the first error, which a hook cannot
    // return: it hands the SCF zeros and is reported after.
    let mut last = Ok((0.0, 0.0));
    let mut hook = |d: &[f64]| match term(&grid, &ao, functional, pcm, d) {
        Ok(term) => {
            if last.is_ok() {
                last = Ok((term.exc, term.electrons));
            }
            (term.matrix, term.exc + term.solvation)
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
    let scf = scf?;
    let v = pcm.potential(&scf.density);
    let charges = symmetric_charges(&pcm.solver, &v);
    Ok(SolvatedRks {
        solvated: Solvated {
            scf: scf.clone(),
            solvation: 0.5 * dot(&charges, &v),
            charges,
        },
        rks: Rks {
            scf,
            functional,
            exc,
            dispersion: None,
            electrons,
            grid,
            molecule: molecule.clone(),
            basis: basis.clone(),
            aux: aux.clone(),
        },
    })
}
