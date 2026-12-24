//! The converged CCSD points of every later check, and the Hessian by
//! difference of the frozen gradient (#6575).
//!
//! It is `../mp2_hessian`'s harness over `../ccsd_gradient`'s stages. The
//! directions, the moved molecules and the four-point stencils are that
//! module's, re-exported.
//!
//! - [`capture`]: the choices of one run, with a reference SCF converged as
//!   every point's is.
//! - [`Point`]: the converged SCF of any geometry with the integrals and the
//!   stages of one [`Choices`], forwards and backwards, each run only when
//!   asked for.
//! - [`gradient_difference`]: the derivative of [`frozen_gradient`] along a
//!   direction, the milestone's reference for `H v` at any threshold.
//!
//! `notes/harness.md` is the account.

use contracts::debug_requires;
use fb_basis::molecule::nuclear_repulsion_energy;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_ccsd::energy::{Amplitudes, Equations, Solution, Solver};
use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd::transform_vv::PairIntegrals;
use fb_dlpno_ccsd_gradient::crude::{CrudePass, crude_adjoint};
use fb_dlpno_ccsd_gradient::frozen::{self, OrbitalStage, PairStage, SOLVER};
use fb_dlpno_ccsd_gradient::gradient::{Choices, frozen_gradient};
use fb_dlpno_ccsd_gradient::lambda::{self, Multipliers};
use fb_dlpno_ccsd_gradient::orbitals::orbitals_adjoint;
use fb_dlpno_ccsd_gradient::pairs::{PairsAdjoint, Response, pairs_adjoint};
use fb_dlpno_mp2::linalg::{inverse_sqrt, matmul, unpack_lower};
use fb_dlpno_mp2_gradient::frozen::{Integrals, OrbitalInputs, PairInputs, ao_fock};
use fb_dlpno_mp2_gradient::orbitals::FrozenAdjoint;
use fb_host_scf::rhf::{Options, core_hamiltonian, rhf};
use fb_integrals_host::s_overlap::overlap;

pub use fb_dlpno_mp2_hessian::harness::{
    Golden, OFFSETS, STEP, TestMolecule, difference, direction, load, moved, stencil,
};

/// The largest element of every point's SCF residual. The pipeline's own SCF
/// stops at 1e-9, which over [`STEP`] is 1e-6 in a difference of orbitals.
pub const SCF_TOLERANCE: f64 = 1e-12;

/// The choices `gradient::gradient(molecule, thresholds)` makes, their
/// reference SCF converged on to [`SCF_TOLERANCE`]: what a tangent at
/// [`Point::reference`] needs, which is compared with points converged so.
///
/// # Errors
///
/// As [`Choices::capture`], or the SCF's.
pub fn capture(molecule: &TestMolecule, thresholds: &CcsdThresholds) -> Result<Choices> {
    let mut choices = Choices::capture(molecule, thresholds)?;
    let scf = converged(molecule, choices.kept.mp2.reference.n_frozen)?;
    choices.dropped.reference.clone_from(&scf);
    choices.kept.mp2.reference = scf;
    Ok(choices)
}

/// `molecule`'s DF-RHF to [`SCF_TOLERANCE`], canonical orbitals, the signs as
/// they come.
fn converged(molecule: &TestMolecule, n_frozen: usize) -> Result<Golden> {
    let (basis, aux) = (molecule.basis()?, molecule.aux_basis()?);
    let core = core_hamiltonian(&basis, &molecule.molecule);
    let options = Options {
        tolerance: SCF_TOLERANCE,
        ..Options::default()
    };
    let scf = rhf(&molecule.molecule, &basis, &aux, &core, None, &options)?;
    let nao = basis.nao_sphe() as usize;
    Ok(Golden {
        nao,
        nmo: scf.nmo(),
        naux: aux.nao_sphe() as usize,
        n_frozen,
        n_occupied: scf.occupied,
        e_rhf: scf.energy,
        e_nuc: nuclear_repulsion_energy(&molecule.molecule),
        e_corr_df_mp2: None,
        s: unpack_lower(nao, &overlap(&basis)),
        c: scf.c,
        mo_energy: scf.orbital_energies,
    })
}

/// One geometry at one set of frozen choices, its SCF converged: what every
/// check that relies on stationarity is taken at.
///
/// **Smooth along a stencil.** The core and the valence orbitals are the
/// SCF's, each block turned within itself onto the frozen reference's, as
/// `mp2_hessian::harness::Point`'s: the frame of the orbitals' tangent,
/// `U^v = −½ Cᵀ S^v C` within the block. The LMOs keep the reference's order,
/// signs and maximum. So the orbital stage's results may be differenced
/// element by element, and the adjoints of its inputs and outputs.
///
/// **The bases of the pairs' domains, PNOs and singles spaces are not
/// carried**: they are eigenvectors chosen anew at each point. Of
/// anything in them, the amplitudes and the multipliers among them, compare
/// only what the frame drops out of, as `Q t Qᵀ` over the PAOs.
#[derive(Clone, Debug)]
pub struct Point<'a> {
    /// The choices held.
    pub choices: &'a Choices,
    /// The molecule at this geometry.
    pub molecule: TestMolecule,
    /// Its converged DF-RHF, canonical orbitals: what `gradient`'s own
    /// functions take.
    pub scf: Golden,
    /// The core orbitals, `nao × n_core`, carried.
    pub c_core: Vec<f64>,
    /// The valence orbitals, `nao × n`, carried.
    pub c_val: Vec<f64>,
    /// The AO Fock matrix.
    pub f_ao: Vec<f64>,
    /// The integrals, the dipoles about the frozen origin.
    pub integrals: Integrals,
}

impl<'a> Point<'a> {
    /// The point at `molecule`'s geometry, its SCF run here to
    /// [`SCF_TOLERANCE`].
    ///
    /// # Errors
    ///
    /// The SCF's, a set that is not carried, or a block of orbitals that has
    /// lost a direction of the reference's.
    pub fn new(molecule: &TestMolecule, choices: &'a Choices) -> Result<Point<'a>> {
        let scf = converged(molecule, choices.kept.mp2.reference.n_frozen)?;
        Point::at(molecule, choices, scf)
    }

    /// The point `choices` were captured at, `molecule` the one they were
    /// captured from: their own SCF, none run.
    ///
    /// # Errors
    ///
    /// As [`Point::new`], but the SCF's.
    pub fn reference(molecule: &TestMolecule, choices: &'a Choices) -> Result<Point<'a>> {
        Point::at(molecule, choices, choices.kept.mp2.reference.clone())
    }

    /// The point at `molecule`'s geometry with `scf`, converged there.
    #[debug_requires(
        eq!(scf.c.len(), choices.kept.mp2.reference.c.len()),
        "scf is over the frozen AOs"
    )]
    fn at(molecule: &TestMolecule, choices: &'a Choices, scf: Golden) -> Result<Point<'a>> {
        let frozen = &choices.kept.mp2;
        let integrals = Integrals::new(molecule.basis()?, molecule.aux_basis()?, frozen.origin);
        let core = frozen.nao() * scf.n_frozen;
        let (reference_core, reference_val) = frozen.reference.occupied().split_at(core);
        let (c_core, c_val) = scf.occupied().split_at(core);
        let carry = |c: &[f64], onto: &[f64]| carried(&integrals.overlap, frozen.nao(), c, onto);
        Ok(Point {
            choices,
            molecule: molecule.clone(),
            c_core: carry(c_core, reference_core)?,
            c_val: carry(c_val, reference_val)?,
            f_ao: ao_fock(&scf),
            scf,
            integrals,
        })
    }

    /// The orbital stage's arguments beside the integrals.
    #[must_use]
    pub fn orbitals(&self) -> OrbitalInputs<'_> {
        OrbitalInputs {
            c_core: &self.c_core,
            c_val: &self.c_val,
            f_ao: &self.f_ao,
        }
    }

    /// `frozen::orbital_stage` here.
    ///
    /// # Errors
    ///
    /// Its own.
    pub fn orbital_stage(&self) -> Result<OrbitalStage> {
        frozen::orbital_stage(&self.choices.kept, &self.integrals, &self.orbitals())
    }

    /// `frozen::pair_stage` of `inputs` and `like`, this point's or perturbed
    /// ones, the amplitudes to [`SOLVER`]'s 1e-12.
    ///
    /// # Errors
    ///
    /// Its own.
    pub fn pair_stage(&self, inputs: &PairInputs, like: &PairIntegrals) -> Result<PairStage> {
        frozen::pair_stage(&self.choices.kept, inputs, like, &SOLVER)
    }

    /// [`Point::pair_stage`] with nothing solved: the domains, the PNOs, the
    /// singles spaces and the amplitude equations, at the cost of one
    /// residual. The amplitudes are the solver's start, no singles and the
    /// semicanonical doubles, which are a weak pair's for good;
    /// [`Point::amplitudes`] goes on from them. `e_strong` is of that start.
    ///
    /// # Errors
    ///
    /// As [`Point::pair_stage`]'s, but the amplitudes'.
    pub fn unsolved(&self, inputs: &PairInputs, like: &PairIntegrals) -> Result<PairStage> {
        let start = Solver {
            residual: f64::INFINITY,
            energy: f64::INFINITY,
            max_iterations: 1,
        };
        frozen::pair_stage(&self.choices.kept, inputs, like, &start)
    }

    /// The amplitudes of `equations`, a pair stage's or perturbed ones, from
    /// `start`, whose weak pairs' are kept, to [`SOLVER`]'s 1e-12.
    ///
    /// # Errors
    ///
    /// The solver's.
    pub fn amplitudes(&self, equations: &Equations, start: Amplitudes) -> Result<Solution> {
        equations.solve(start, &SOLVER)
    }

    /// The multipliers of `equations` at their converged amplitudes `t`, to
    /// [`lambda::RESIDUAL`], 1e-12.
    ///
    /// # Errors
    ///
    /// `lambda::solve`'s.
    pub fn multipliers(&self, equations: &Equations, t: &Amplitudes) -> Result<Multipliers> {
        lambda::solve(equations, t, lambda::RESIDUAL, lambda::MAX_ITERATIONS)
    }

    /// The pair stage backwards: `pairs::pairs_adjoint` of `stage`, which is
    /// [`Point::pair_stage`]'s of `inputs` and `like`, at `multipliers`,
    /// [`Point::multipliers`]' of it, with every response on.
    ///
    /// # Errors
    ///
    /// Its own.
    pub fn pairs_adjoint(
        &self,
        inputs: &PairInputs,
        like: &PairIntegrals,
        stage: &PairStage,
        multipliers: &Multipliers,
    ) -> Result<PairsAdjoint> {
        let kept = &self.choices.kept;
        pairs_adjoint(kept, inputs, like, stage, multipliers, Response::default())
    }

    /// The orbital stage backwards: `orbitals::orbitals_adjoint` of `stage`,
    /// [`Point::orbital_stage`]'s, from the adjoints of its result,
    /// [`Point::pairs_adjoint`]'s or any others. The dropped pairs' are not
    /// in it.
    ///
    /// # Errors
    ///
    /// Its own.
    pub fn orbitals_adjoint(
        &self,
        stage: &OrbitalStage,
        pairs: PairsAdjoint,
    ) -> Result<FrozenAdjoint> {
        orbitals_adjoint(
            &self.choices.kept,
            &self.integrals,
            &self.orbitals(),
            stage,
            pairs.source,
            pairs.paos,
            &pairs.fock,
        )
    }

    /// The dropped pairs' `ΔE_crude` and its adjoint: `crude::crude_adjoint`
    /// here.
    ///
    /// # Errors
    ///
    /// Its own.
    pub fn dropped(&self) -> Result<CrudePass> {
        crude_adjoint(&self.choices.dropped, &self.integrals, &self.orbitals())
    }
}

/// The orthonormal basis of `c`'s span nearest to `onto`, `nao × n` both:
/// `C A (AᵀA)^{-½}`, `A = Cᵀ S C_onto`.
fn carried(overlap: &[f64], nao: usize, c: &[f64], onto: &[f64]) -> Result<Vec<f64>> {
    let n = c.len() / nao;
    let s_onto = matmul(overlap, (nao, nao), false, onto, (nao, n), false);
    let a = matmul(c, (nao, n), true, &s_onto, (nao, n), false);
    let gram = matmul(&a, (n, n), true, &a, (n, n), false);
    let u = matmul(&a, (n, n), false, &inverse_sqrt(&gram, n)?, (n, n), false);
    Ok(matmul(c, (nao, n), false, &u, (n, n), false))
}

/// `H v` by difference: the derivative along `v` of the frozen energy's
/// analytic gradient, `ΔE_crude` in it, `3N` numbers in hartree/bohr², at
/// `point`'s choices and each displaced geometry's own SCF, converged to
/// [`SCF_TOLERANCE`].
///
/// # Errors
///
/// An SCF's, or [`frozen_gradient`]'s.
pub fn gradient_difference(point: &Point<'_>, v: &[f64], h: f64) -> Result<Vec<f64>> {
    let n_frozen = point.scf.n_frozen;
    stencil(&point.molecule, v, h, |molecule| {
        let scf = converged(molecule, n_frozen)?;
        Ok(frozen_gradient(molecule, point.choices, &scf, Response::default())?.total)
    })
}
