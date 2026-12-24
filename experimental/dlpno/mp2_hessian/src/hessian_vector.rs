//! One direction of the DLPNO-MP2 correlation energy's nuclear Hessian at
//! frozen maps (#6117; `../README.md`, "The Hessian"): the derivative along
//! v of `../mp2_gradient`'s
//! [`frozen_gradient`](fb_dlpno_mp2_gradient::gradient::frozen_gradient),
//! stage by stage in its order.
//!
//! - [`HessianReference`]: the gradient's own pass at one geometry, kept,
//!   and the matrices of the integrals' second derivatives, which no
//!   direction enters.
//! - [`hessian_vector`]: `H v`, by terms.
//!
//! `ΔE_DIP` and the SCF energy are left out, as the gradient leaves them
//! out. `notes/hessian_vector.md` is the account.

use std::time::Instant;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_mp2::linalg::matmul;
use fb_dlpno_mp2::molecules::{Golden, TestMolecule};
use fb_dlpno_mp2_gradient::explicit::ExplicitGradient;
use fb_dlpno_mp2_gradient::frozen::{
    Frozen, Integrals, OrbitalInputs, OrbitalStage, PairStage, ao_fock, orbital_stage, pair_stage,
};
use fb_dlpno_mp2_gradient::gradient::{RESIDUAL_TOLERANCE, relax};
use fb_dlpno_mp2_gradient::orbitals::{FrozenAdjoint, orbitals_adjoint};
use fb_dlpno_mp2_gradient::pairs::{PnoResponse, pairs_adjoint};
use fb_integrals_host::s_overlap_gradient::overlap_gradient;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;

use crate::explicit::{ExplicitHessian, explicit_gradient_tangent, explicit_hessian};
use crate::fock::{fock_gradient_tangent, fock_hessian};
use crate::geometry::IntegralsTangent;
use crate::orbital_response::{OrbitalResponse, ScfReference, orbital_response};
use crate::orbital_stage::{OrbitalInputsTangent, OrbitalStageTangent, orbital_stage_tangent};
use crate::orbitals_adjoint::{StageAdjoint, StagePoint};
use crate::pair_stage::{PairInputsTangent, pair_stage_tangent};
use crate::pairs_adjoint::{PairDiagnostics, PairsAdjointTangent, pairs_adjoint_tangent};
use crate::pno::add;
use crate::relax::{RelaxReference, relax_tangent};

/// What every direction at one geometry shares: the gradient's pass, each
/// stage's result and its adjoint, and the second derivatives' matrices.
#[derive(Clone, Debug)]
pub struct HessianReference<'a> {
    /// The choices held.
    pub frozen: &'a Frozen,
    /// `E_iterated + ΔE_PNO`, hartree.
    pub energy: f64,
    /// The SCF, its fit and `F^(x)[D]`.
    pub scf: ScfReference,
    /// The integrals.
    pub integrals: Integrals,
    /// The orbital stage's result.
    pub stage: OrbitalStage,
    /// The pair stage's result.
    pub pairs: PairStage,
    /// The adjoints of its inputs, as the orbital stage's way back reads
    /// them.
    pub stage_adjoint: StageAdjoint,
    /// The orbital response's multipliers and `G^(x)[F̄]`.
    pub relax: RelaxReference,
    /// `⟨X̄, X^(xy)⟩` of the four integrals.
    pub explicit: ExplicitHessian,
    /// `⟨F̄, F^(xy)[D]⟩` at the relaxed F̄.
    pub fock: Vec<f64>,
    /// `⟨C W̄ Cᵀ, S^(xy)⟩`.
    pub energy_weighted: Vec<f64>,
    /// The wall time of each stage, seconds, in the order they ran.
    pub seconds: Vec<(&'static str, f64)>,
}

impl<'a> HessianReference<'a> {
    /// The reference at `molecule`'s geometry, where `frozen` was captured,
    /// from the orbitals of `scf`, any converged DF-RHF there.
    ///
    /// # Errors
    ///
    /// As `frozen_gradient`.
    #[debug_requires(eq!(scf.c.len(), frozen.reference.c.len()), "scf is over the frozen AOs")]
    pub fn new(
        molecule: &TestMolecule,
        frozen: &'a Frozen,
        scf: &Golden,
    ) -> Result<HessianReference<'a>> {
        let mut clock = Clock::start();
        let integrals = Integrals::new(molecule.basis()?, molecule.aux_basis()?, frozen.origin);
        let f_ao = ao_fock(scf);
        let orbitals = OrbitalInputs {
            c_core: &scf.c[..scf.nao * scf.n_frozen],
            c_val: scf.valence(),
            f_ao: &f_ao,
        };
        let stage = orbital_stage(frozen, &integrals, &orbitals)?;
        let pairs = pair_stage(frozen, &stage.inputs, RESIDUAL_TOLERANCE)?;
        clock.lap("energy");
        let reverse = pairs_adjoint(frozen, &stage.inputs, &pairs, PnoResponse::Relaxed)?;
        let point = StagePoint {
            frozen,
            integrals: &integrals,
            orbitals,
            stage: &stage,
        };
        let stage_adjoint = StageAdjoint::new(
            &point,
            reverse.fit.clone(),
            reverse.paos.clone(),
            reverse.fock.clone(),
        );
        let adjoint = orbitals_adjoint(
            frozen,
            &integrals,
            &orbitals,
            &stage,
            reverse.fit,
            reverse.paos,
            &reverse.fock,
        )?;
        clock.lap("backwards");

        let scf = ScfReference::new(molecule, scf)?;
        let c_bar = [&adjoint.c_core[..], &adjoint.c_val].concat();
        let relaxed = relax(
            &scf.scf,
            &integrals.overlap,
            scf.n_core,
            &c_bar,
            &adjoint.f_ao,
        )?;
        let relax = RelaxReference::new(&scf, &c_bar, &adjoint.f_ao, &relaxed);
        clock.lap("orbital response");

        let explicit = explicit_hessian(&integrals, frozen.origin, &adjoint);
        clock.lap("integrals' second derivatives");
        let mut f_bar = relaxed.fock_response;
        add(&mut f_bar, 1.0, &adjoint.f_ao);
        let fock = fock_hessian(
            &molecule.molecule,
            &integrals.basis,
            &integrals.aux,
            &scf.scf.fit,
            &scf.scf.density,
            &f_bar,
        );
        clock.lap("Fock second derivatives");
        Ok(HessianReference {
            frozen,
            energy: pairs.energy(),
            energy_weighted: overlap_hessian(&integrals.basis, &relaxed.overlap),
            scf,
            integrals,
            stage,
            pairs,
            stage_adjoint,
            relax,
            explicit,
            fock,
            seconds: clock.laps,
        })
    }

    /// The orbital stage's arguments beside the integrals.
    #[must_use]
    pub fn orbitals(&self) -> OrbitalInputs<'_> {
        let (nao, scf) = (self.scf.nao(), &self.scf.scf);
        let core = nao * self.scf.n_core;
        OrbitalInputs {
            c_core: &scf.c[..core],
            c_val: &scf.c[core..nao * scf.occupied],
            f_ao: &scf.fock,
        }
    }

    pub(crate) fn stage_point(&self) -> StagePoint<'_> {
        StagePoint {
            frozen: self.frozen,
            integrals: &self.integrals,
            orbitals: self.orbitals(),
            stage: &self.stage,
        }
    }

    /// `3N`.
    #[must_use]
    pub fn coordinates(&self) -> usize {
        3 * self.integrals.basis.natoms() as usize
    }
}

/// What each iterative solve of a direction took. The Boys equations' two are
/// `boys::solve`'s, which does not count.
#[derive(Clone, Copy, Debug)]
pub struct Iterations {
    /// The coupled-perturbed equations' Fock builds.
    pub orbitals: usize,
    /// The first-order residual equations' updates.
    pub amplitudes: usize,
    /// The first-order z-vector equation's Fock builds.
    pub multipliers: usize,
}

/// `H v` and what it is made of; every vector `3N` numbers in
/// hartree/bohr² for a v of no unit, atom A's axis k at `3 A + k`.
#[derive(Clone, Debug)]
pub struct HessianVector {
    /// The sum of [`HessianVector::terms`].
    pub total: Vec<f64>,
    /// The integrals' derivatives at fixed orbitals and AO Fock matrix,
    /// along v.
    pub explicit: ExplicitGradient,
    /// `⟨F̄, F^(x)[D]⟩^v`, F̄ the relaxed one: the gradient's `fock` and
    /// `response` together.
    pub fock: Vec<f64>,
    /// `⟨C W̄ Cᵀ, S^x⟩^v`.
    pub energy_weighted: Vec<f64>,
    /// The iterative solves'.
    pub iterations: Iterations,
    /// One per pair, in the order of `Frozen::domains.pairs`.
    pub diagnostics: Vec<PairDiagnostics>,
    /// The wall time of each stage, seconds, in the order they ran.
    pub seconds: Vec<(&'static str, f64)>,
}

impl HessianVector {
    /// Every term, by name.
    #[must_use]
    pub fn terms(&self) -> Vec<(&'static str, &[f64])> {
        let mut terms = self.explicit.terms().to_vec();
        terms.push(("Fock", &self.fock));
        terms.push(("energy-weighted", &self.energy_weighted));
        terms
    }
}

/// A direction's tangents through the pair stage backwards: what comes
/// before either set of first-order multipliers.
pub(crate) struct Forward {
    /// The integrals'.
    pub integrals_v: IntegralsTangent,
    /// The SCF's.
    pub response: OrbitalResponse,
    /// The orbital stage's.
    pub stage_v: OrbitalStageTangent,
    /// The first-order residual equations' updates.
    pub amplitudes: usize,
    /// The pair stage's adjoints'.
    pub reverse_v: PairsAdjointTangent,
}

/// `OrbitalInputs` along v.
pub(crate) fn orbitals_along(response: &OrbitalResponse) -> OrbitalInputsTangent<'_> {
    OrbitalInputsTangent {
        c_core: &response.c_core,
        c_val: &response.c_val,
        f_ao: &response.f_ao,
    }
}

/// The first half of [`hessian_vector`], up to the pair stage backwards.
pub(crate) fn forward(
    reference: &HessianReference<'_>,
    v: &[f64],
    clock: &mut Clock,
) -> Result<Forward> {
    let (frozen, integrals, stage) = (reference.frozen, &reference.integrals, &reference.stage);
    let integrals_v = IntegralsTangent::new(integrals, frozen.origin, v);
    clock.lap("integrals");
    let response = orbital_response(&reference.scf, &integrals_v.overlap, v)?;
    clock.lap("orbital response");
    let orbitals = reference.orbitals();
    let orbitals_v = orbitals_along(&response);
    let stage_v = orbital_stage_tangent(
        frozen,
        integrals,
        &orbitals,
        stage,
        &integrals_v,
        &orbitals_v,
    )?;
    clock.lap("orbital stage");
    let inputs_v = PairInputsTangent {
        slabs: stage_v.slabs.clone(),
        pao_overlap: stage_v.paos.overlap.clone(),
        pao_fock: stage_v.paos.fock.clone(),
        fock: stage_v.localized.fock.clone(),
        metric: stage_v.metric.clone(),
    };
    let pairs_v = pair_stage_tangent(frozen, &stage.inputs, &reference.pairs, &inputs_v)?;
    clock.lap("pair stage");
    let reverse_v =
        pairs_adjoint_tangent(frozen, &stage.inputs, &reference.pairs, &inputs_v, &pairs_v)?;
    clock.lap("pair stage backwards");
    Ok(Forward {
        amplitudes: pairs_v.solution.iterations,
        integrals_v,
        response,
        stage_v,
        reverse_v,
    })
}

/// Its last step: the adjoints' tangents contracted with the integrals'
/// derivatives, `fock_response` and `overlap` being `RelaxedTangent`'s.
pub(crate) fn contracted(
    reference: &HessianReference<'_>,
    response: &OrbitalResponse,
    adjoint_v: &FrozenAdjoint,
    fock_response: &[f64],
    overlap: &[f64],
    v: &[f64],
) -> (ExplicitGradient, Vec<f64>, Vec<f64>) {
    let integrals = &reference.integrals;
    let explicit = explicit_gradient_tangent(
        integrals,
        reference.frozen.origin,
        adjoint_v,
        &reference.explicit,
        v,
    );
    let mut f_bar_v = adjoint_v.f_ao.clone();
    add(&mut f_bar_v, 1.0, fock_response);
    let fock = fock_gradient_tangent(
        &reference.fock,
        reference.scf.fock_derivatives(),
        reference.relax.two_electron_derivatives(),
        &response.density,
        &f_bar_v,
        v,
    );
    let n = v.len();
    let mut energy_weighted = overlap_gradient(&integrals.basis, overlap);
    let still = &reference.energy_weighted;
    let still = matmul(still, (n, n), false, v, (n, 1), false);
    add(&mut energy_weighted, 1.0, &still);
    (explicit, fock, energy_weighted)
}

/// `H v` at `reference`'s frozen choices.
///
/// # Errors
///
/// As the stages' tangents: an occupation, an overlap eigenvalue or a pair
/// of LMOs degenerate where a solve divides by the gap, or a first-order
/// equation not solved to its tolerance.
#[debug_requires(eq!(v.len(), reference.coordinates()), "v is 3N numbers")]
pub fn hessian_vector(reference: &HessianReference<'_>, v: &[f64]) -> Result<HessianVector> {
    let mut clock = Clock::start();
    let Forward {
        integrals_v,
        response,
        stage_v,
        amplitudes,
        reverse_v,
    } = forward(reference, v, &mut clock)?;
    let adjoint_v = reference.stage_adjoint.tangent(
        &reference.stage_point(),
        &integrals_v,
        &orbitals_along(&response),
        &stage_v,
        reverse_v.fit,
        reverse_v.paos,
        &reverse_v.fock,
    )?;
    clock.lap("orbital stage backwards");
    let relaxed = relax_tangent(
        &reference.scf,
        &reference.relax,
        &response,
        &[&adjoint_v.c_core[..], &adjoint_v.c_val].concat(),
        &adjoint_v.f_ao,
        v,
    )?;
    clock.lap("orbital multipliers");

    let (explicit, fock, energy_weighted) = contracted(
        reference,
        &response,
        &adjoint_v,
        &relaxed.fock_response,
        &relaxed.overlap,
        v,
    );
    clock.lap("integral derivatives");

    let mut out = HessianVector {
        total: vec![0.0; v.len()],
        explicit,
        fock,
        energy_weighted,
        iterations: Iterations {
            orbitals: response.iterations,
            amplitudes,
            multipliers: relaxed.iterations,
        },
        diagnostics: reverse_v.diagnostics,
        seconds: clock.laps,
    };
    let mut total = vec![0.0; v.len()];
    for (_, term) in out.terms() {
        add(&mut total, 1.0, term);
    }
    out.total = total;
    Ok(out)
}

/// The wall time of each stage.
pub(crate) struct Clock {
    last: Instant,
    pub laps: Vec<(&'static str, f64)>,
}

impl Clock {
    pub fn start() -> Clock {
        Clock {
            last: Instant::now(),
            laps: Vec::new(),
        }
    }

    pub fn lap(&mut self, stage: &'static str) {
        let now = Instant::now();
        let seconds = now.duration_since(self.last).as_secs_f64();
        self.laps.push((stage, seconds));
        self.last = now;
    }
}
