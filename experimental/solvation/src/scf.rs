//! The solvated Hartree-Fock (#5670): [`Pcm::term`] as host_scf's Fock hook,
//! and its total nuclear gradient (#5681): [`solvent_gradient`] as host_scf's
//! gradient hook. [`Iterated`] (#5910) is the same term where neither
//! `(μν|P)` nor K fits: `walk`'s passes and `iterative`'s solves.

use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_core::error_handling::Result;
use fb_host_scf::rhf::{Options, Scf, rhf};
use fb_host_scf::rhf_gradient::{NuclearGradient, rhf_gradient};

use crate::energy::{Pcm, dot, symmetric_charges};
use crate::esp::{aux_set, nuclear};
use crate::gradient::solvent_gradient;
use crate::iterative::{self, Solver};
use crate::matrices::Method;
use crate::matrix_free::Operator;
use crate::surface::Surface;
use crate::walk::{focks, potentials};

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

/// The solvent's term with nothing of the surface's size squared or of the
/// tensor's held: a walked potential, the charges iterated from the last
/// call's, a walked Fock term. It keeps the solutions between calls, so it
/// is one SCF's, its [`Iterated::term`] the `fb_host_scf::hook::Hook`.
#[derive(Clone, Debug)]
pub struct Iterated<'a> {
    basis: &'a BasisSet,
    aux: BasisSet,
    nuclear: Vec<f64>,
    solver: Solver<'a>,
    /// Whether `K⁻¹ R` is symmetric, so that one solve is enough.
    symmetric: bool,
    batch: usize,
    /// The last `K⁻¹ R v` and `K⁻ᵀ v`.
    last: [Option<Vec<f64>>; 2],
}

/// What one [`Iterated::term`] took.
#[derive(Clone, Copy, Debug)]
pub struct Cost {
    /// The seconds of the two passes over the integrals.
    pub walk: f64,
    /// The seconds of the solves.
    pub solve: f64,
    /// The Krylov iterations of `K⁻¹ R v` and of `K⁻ᵀ v`, the second 0 for
    /// C-PCM and COSMO.
    pub iterations: [usize; 2],
}

impl<'a> Iterated<'a> {
    /// The term of `molecule`, its electrons in `basis`, in the cavity
    /// `surface`; `batch` is `walk`'s.
    #[must_use]
    pub fn new(
        molecule: &Molecule,
        basis: &'a BasisSet,
        surface: &'a Surface,
        method: Method,
        epsilon: f64,
        options: iterative::Options,
        batch: usize,
    ) -> Iterated<'a> {
        Iterated {
            basis,
            aux: aux_set(surface),
            nuclear: nuclear(molecule, surface),
            solver: Solver::new(Operator::new(surface, method, epsilon), options),
            symmetric: !method.has_double_layer(),
            batch,
            last: [None, None],
        }
    }

    /// [`Pcm::term`]: the Fock term and the free energy `G` at the symmetric
    /// density `d`, and their cost.
    ///
    /// # Errors
    ///
    /// [`Solver::solve`]'s.
    pub fn term(&mut self, d: &[f64]) -> Result<(Vec<f64>, f64, Cost)> {
        let start = Instant::now();
        let mut v = potentials(self.basis, &self.aux, &[d], self.batch).swap_remove(0);
        for (v, nuclear) in v.iter_mut().zip(&self.nuclear) {
            *v += nuclear;
        }
        let mut walk = start.elapsed().as_secs_f64();

        let start = Instant::now();
        let solved = self.solver.solve(&v, self.last[0].as_deref())?;
        let mut iterations = [solved.iterations, 0];
        let mut q = solved.x.clone();
        self.last[0] = Some(solved.x);
        if !self.symmetric {
            let transposed = self.solver.solve_transpose(&v, self.last[1].as_deref())?;
            iterations[1] = transposed.p.iterations;
            for (q, transposed) in q.iter_mut().zip(&transposed.charges) {
                *q = 0.5 * (*q + transposed);
            }
            self.last[1] = Some(transposed.p.x);
        }
        let solve = start.elapsed().as_secs_f64();

        let start = Instant::now();
        let f = focks(self.basis, &self.aux, &[&q], self.batch).swap_remove(0);
        walk += start.elapsed().as_secs_f64();
        let cost = Cost {
            walk,
            solve,
            iterations,
        };
        Ok((f, 0.5 * dot(&q, &v), cost))
    }
}
