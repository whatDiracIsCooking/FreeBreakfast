//! One direction of the DLPNO-CCSD correlation energy's nuclear Hessian at
//! frozen choices (#6597; `../README.md`, "The CCSD Hessian"): the derivative
//! along v of `../ccsd_gradient`'s
//! [`frozen_gradient`](fb_dlpno_ccsd_gradient::gradient::frozen_gradient),
//! stage by stage in its order.
//!
//! - [`GradientPass`]: the gradient's own pass at one geometry, kept, and the
//!   matrices of the integrals' second derivatives, which no direction
//!   enters.
//! - [`HessianReference`]: the pass with its amplitude equations
//!   differentiated: what every direction shares.
//! - [`hessian_vector`]: `H v`, by terms.
//!
//! `ΔE_DIP` and the SCF energy are left out, as the gradient leaves them
//! out. `notes/hessian_vector.md` is the account.

use std::time::Instant;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_ccsd::linalg::{add, matmul};
use fb_dlpno_ccsd_gradient::frozen::{OrbitalStage, PairStage, SOLVER, orbital_stage, pair_stage};
use fb_dlpno_ccsd_gradient::gradient::{Choices, Energy};
use fb_dlpno_ccsd_gradient::lambda::{MAX_ITERATIONS, Multipliers, RESIDUAL};
use fb_dlpno_ccsd_gradient::orbitals::orbitals_adjoint;
use fb_dlpno_ccsd_gradient::pairs::{PairDiagnostics, PairsAdjoint, Response, pairs_adjoint};
use fb_dlpno_mp2::molecules::{Golden, TestMolecule};
use fb_dlpno_mp2_gradient::explicit::ExplicitGradient;
use fb_dlpno_mp2_gradient::fock_gradient::fock_gradient;
use fb_dlpno_mp2_gradient::frozen::{Integrals, OrbitalInputs, ao_fock};
use fb_dlpno_mp2_gradient::gradient::relax;
use fb_dlpno_mp2_gradient::orbitals::FrozenAdjoint;
use fb_dlpno_mp2_hessian::explicit::{
    ExplicitHessian, explicit_gradient_tangent, explicit_hessian,
};
use fb_dlpno_mp2_hessian::fock::fock_hessian;
use fb_dlpno_mp2_hessian::geometry::IntegralsTangent;
use fb_dlpno_mp2_hessian::orbital_response::{OrbitalResponse, ScfReference, orbital_response};
use fb_dlpno_mp2_hessian::orbital_stage::OrbitalInputsTangent;
use fb_dlpno_mp2_hessian::pair_stage as mp2;
use fb_dlpno_mp2_hessian::relax::{RelaxReference, relax_tangent};
use fb_integrals_host::s_overlap_gradient::overlap_gradient;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;

use crate::amplitudes::{self, AmplitudesTangent};
use crate::crude::{CrudePoint, CrudeReference};
use crate::lambda;
use crate::orbital_stage::{OrbitalStageTangent, orbital_stage_tangent};
use crate::orbitals_adjoint::{StageAdjoint, StagePoint};
use crate::pair_stage::{PairInputsTangent, PairStageTangent, pair_stage_tangent};
use crate::pairs_adjoint::{self, MultipliersTangent};
use crate::residual::{self, Along, Reverse};

/// The gradient's pass at one geometry: each stage's result and its adjoint,
/// and the second derivatives' matrices.
#[derive(Clone, Debug)]
pub struct GradientPass<'a> {
    /// The molecule, at the geometry.
    pub molecule: &'a TestMolecule,
    /// The choices held.
    pub choices: &'a Choices,
    /// The frozen energy.
    pub energy: Energy,
    /// The SCF, its fit and `F^(x)[D]`.
    pub scf: ScfReference,
    /// The integrals.
    pub integrals: Integrals,
    /// The orbital stage's result.
    pub stage: OrbitalStage,
    /// The pair stage's result.
    pub pairs: PairStage,
    /// The amplitudes' multipliers.
    pub multipliers: Multipliers,
    /// The adjoints of the pair stage's inputs, as the orbital stage's way
    /// back reads them.
    pub stage_adjoint: StageAdjoint,
    /// The dropped pairs' pass.
    pub crude: CrudeReference,
    /// The orbital response's multipliers.
    pub relax: RelaxReference,
    /// `⟨X̄, X^(xy)⟩` of the four integrals.
    pub explicit: ExplicitHessian,
    /// The relaxed F̄: `F̄_ao` and the response's together, `nao × nao`.
    pub f_bar: Vec<f64>,
    /// `⟨F̄, h^(x)⟩`, the core Hamiltonian's.
    pub core: Vec<f64>,
    /// `⟨F̄, F^(xy)[D]⟩`.
    pub fock: Vec<f64>,
    /// `⟨C W̄ Cᵀ, S^(xy)⟩`.
    pub energy_weighted: Vec<f64>,
    /// The wall time of each stage, seconds, in the order they ran.
    pub seconds: Vec<(&'static str, f64)>,
}

impl<'a> GradientPass<'a> {
    /// The pass at `molecule`'s geometry, where `choices` were captured, from
    /// the orbitals of `scf`, any converged DF-RHF there.
    ///
    /// # Errors
    ///
    /// As `frozen_gradient`.
    #[debug_requires(
        eq!(scf.c.len(), choices.kept.mp2.reference.c.len()),
        "scf is over the frozen AOs"
    )]
    pub fn new(
        molecule: &'a TestMolecule,
        choices: &'a Choices,
        scf: &Golden,
    ) -> Result<GradientPass<'a>> {
        let Choices { kept, dropped } = choices;
        let origin = kept.mp2.origin;
        let mut clock = Clock::start();
        let integrals = Integrals::new(molecule.basis()?, molecule.aux_basis()?, origin);
        let f_ao = ao_fock(scf);
        let orbitals = OrbitalInputs {
            c_core: &scf.c[..scf.nao * scf.n_frozen],
            c_val: scf.valence(),
            f_ao: &f_ao,
        };
        let stage = orbital_stage(kept, &integrals, &orbitals)?;
        let inputs = &stage.mp2.inputs;
        let pairs = pair_stage(kept, inputs, &stage.like, &SOLVER)?;
        clock.lap("energy");
        let multipliers = fb_dlpno_ccsd_gradient::lambda::solve(
            &pairs.equations,
            &pairs.solution.amplitudes,
            RESIDUAL,
            MAX_ITERATIONS,
        )?;
        clock.lap("multipliers");
        let reverse = pairs_adjoint(
            kept,
            inputs,
            &stage.like,
            &pairs,
            &multipliers,
            Response::default(),
        )?;
        let point = StagePoint {
            frozen: kept,
            integrals: &integrals,
            orbitals,
            stage: &stage,
        };
        let stage_adjoint = StageAdjoint::new(
            &point,
            reverse.source.clone(),
            reverse.paos.clone(),
            reverse.fock.clone(),
        );
        let mut adjoint = orbitals_adjoint(
            kept,
            &integrals,
            &orbitals,
            &stage,
            reverse.source,
            reverse.paos,
            &reverse.fock,
        )?;
        clock.lap("backwards");
        let of_dropped =
            fb_dlpno_ccsd_gradient::crude::crude_adjoint(dropped, &integrals, &orbitals)?;
        accumulate(&mut adjoint, &of_dropped.adjoint);
        let crude = CrudeReference::new(&CrudePoint {
            frozen: dropped,
            integrals: &integrals,
            orbitals,
        })?;
        clock.lap("dropped pairs");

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
        let explicit = explicit_hessian(&integrals, origin, &adjoint);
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
        let core = fock_gradient(molecule, &vec![0.0; f_bar.len()], &f_bar)?;
        clock.lap("Fock second derivatives");
        Ok(GradientPass {
            molecule,
            choices,
            energy: Energy {
                strong: pairs.e_strong,
                weak: pairs.e_weak,
                pno: pairs.delta_e_pno,
                crude: of_dropped.energy,
            },
            energy_weighted: overlap_hessian(&integrals.basis, &relaxed.overlap),
            scf,
            integrals,
            stage,
            pairs,
            multipliers,
            stage_adjoint,
            crude,
            relax,
            explicit,
            f_bar,
            core,
            fock,
            seconds: clock.laps,
        })
    }

    /// The amplitude equations at the converged amplitudes, for
    /// [`HessianReference::new`].
    #[must_use]
    pub fn amplitude_point(&self) -> residual::Point<'_> {
        residual::Point::new(&self.pairs.equations, &self.pairs.solution.amplitudes)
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

    /// `3N`.
    #[must_use]
    pub fn coordinates(&self) -> usize {
        3 * self.integrals.basis.natoms() as usize
    }

    pub(crate) fn stage_point(&self) -> StagePoint<'_> {
        StagePoint {
            frozen: &self.choices.kept,
            integrals: &self.integrals,
            orbitals: self.orbitals(),
            stage: &self.stage,
        }
    }

    pub(crate) fn crude_point(&self) -> CrudePoint<'_> {
        CrudePoint {
            frozen: &self.choices.dropped,
            integrals: &self.integrals,
            orbitals: self.orbitals(),
        }
    }
}

/// What every direction at one geometry shares. It borrows the pass and its
/// [`GradientPass::amplitude_point`], which the caller holds.
pub struct HessianReference<'a> {
    /// The gradient's pass.
    pub pass: &'a GradientPass<'a>,
    /// The amplitude equations there.
    pub point: &'a residual::Point<'a>,
    /// Their adjoint at the multipliers.
    pub reverse: Reverse<'a>,
    /// The pair stage backwards.
    pub pairs: pairs_adjoint::Point<'a>,
}

impl<'a> HessianReference<'a> {
    /// The reference of `pass`, `point` being its own.
    ///
    /// # Errors
    ///
    /// As `residual::Point::reverse` and `pairs_adjoint::Point::new`.
    pub fn new(
        pass: &'a GradientPass<'a>,
        point: &'a residual::Point<'a>,
    ) -> Result<HessianReference<'a>> {
        Ok(HessianReference {
            pass,
            point,
            reverse: point.reverse(&pass.multipliers.lambda)?,
            pairs: pairs_adjoint::Point::new(
                &pass.choices.kept,
                &pass.stage.mp2.inputs,
                &pass.stage.like,
                &pass.pairs,
                &pass.multipliers,
            )?,
        })
    }
}

/// What each iterative solve of a direction took. The Boys equations' two,
/// the kept and the dropped pairs' each, are `boys::solve`'s, which does not
/// count.
#[derive(Clone, Copy, Debug)]
pub struct Iterations {
    /// The coupled-perturbed equations' Fock builds.
    pub orbitals: usize,
    /// The first-order amplitudes' updates.
    pub amplitudes: usize,
    /// The first-order amplitude multipliers' updates.
    pub lambda: usize,
    /// The first-order z-vector equation's Fock builds.
    pub z_vector: usize,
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
    /// One per kept pair, in the order of `Frozen::mp2.pairs`.
    pub diagnostics: Vec<PairDiagnostics>,
    /// `CrudeTangent::asymmetry`, the dropped pairs'.
    pub crude_asymmetry: f64,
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

/// A direction's tangents through the amplitudes: what comes before any
/// first-order multiplier.
pub(crate) struct Forward {
    /// The integrals'.
    pub integrals_v: IntegralsTangent,
    /// The SCF's.
    pub response: OrbitalResponse,
    /// The orbital stage's.
    pub stage_v: OrbitalStageTangent,
    /// The pair stage's inputs', `stage_v`'s.
    pub inputs_v: PairInputsTangent,
    /// The pair stage's up to the amplitude equations.
    pub pairs_v: PairStageTangent,
    /// The amplitudes'.
    pub amplitudes_v: AmplitudesTangent,
}

impl Forward {
    /// The first half of [`hessian_vector`].
    pub fn new(reference: &HessianReference<'_>, v: &[f64], clock: &mut Clock) -> Result<Forward> {
        let pass = reference.pass;
        let (kept, integrals, stage) = (&pass.choices.kept, &pass.integrals, &pass.stage);
        let integrals_v = IntegralsTangent::new(integrals, kept.mp2.origin, v);
        clock.lap("integrals");
        let response = orbital_response(&pass.scf, &integrals_v.overlap, v)?;
        clock.lap("orbital response");
        let stage_v = orbital_stage_tangent(
            kept,
            integrals,
            &pass.orbitals(),
            stage,
            &integrals_v,
            &orbitals_along(&response),
        )?;
        clock.lap("orbital stage");
        let inputs_v = PairInputsTangent {
            mp2: mp2::PairInputsTangent {
                slabs: stage_v.mp2.slabs.clone(),
                pao_overlap: stage_v.mp2.paos.overlap.clone(),
                pao_fock: stage_v.mp2.paos.fock.clone(),
                fock: stage_v.mp2.localized.fock.clone(),
                metric: stage_v.mp2.metric.clone(),
            },
            like: stage_v.like.clone(),
        };
        let inputs = &stage.mp2.inputs;
        let pairs_v = pair_stage_tangent(kept, inputs, &stage.like, &pass.pairs, &inputs_v)?;
        clock.lap("pair stage");
        let amplitudes_v = amplitudes::solve(
            reference.point,
            pairs_v.inputs(),
            &pairs_v.weak_exchange,
            SOLVER.residual,
            SOLVER.max_iterations,
        )?;
        clock.lap("amplitudes");
        Ok(Forward {
            integrals_v,
            response,
            stage_v,
            inputs_v,
            pairs_v,
            amplitudes_v,
        })
    }

    /// The amplitude equations' point along the direction, everything in it.
    pub fn along<'v>(&'v self, reference: &HessianReference<'_>) -> Along<'v> {
        let inputs_v = Some(self.pairs_v.inputs());
        reference.point.along(&self.amplitudes_v.t, inputs_v)
    }

    /// The orbitals' and the AO Fock matrix's tangents.
    pub fn orbitals_v(&self) -> OrbitalInputsTangent<'_> {
        orbitals_along(&self.response)
    }

    /// The pair stage backwards along the direction, at `multipliers_v`.
    pub fn pairs_adjoint(
        &self,
        reference: &HessianReference<'_>,
        along: &Along<'_>,
        multipliers_v: MultipliersTangent<'_>,
    ) -> Result<PairsAdjoint> {
        reference.pairs.tangent(
            &self.inputs_v,
            &self.pairs_v,
            (&reference.reverse, along),
            multipliers_v,
            Response::default(),
        )
    }

    /// The adjoints' tangents contracted with the integrals' derivatives,
    /// the last step: `fock_response` and `overlap` are `RelaxedTangent`'s.
    /// They are [`HessianVector`]'s three.
    pub fn contracted(
        &self,
        pass: &GradientPass<'_>,
        adjoint_v: &FrozenAdjoint,
        fock_response: &[f64],
        overlap: &[f64],
        v: &[f64],
    ) -> Result<(ExplicitGradient, Vec<f64>, Vec<f64>)> {
        let integrals = &pass.integrals;
        let n = v.len();
        let still = |hessian: &[f64]| matmul(hessian, (n, n), false, v, (n, 1), false);
        let explicit = explicit_gradient_tangent(
            integrals,
            pass.choices.kept.mp2.origin,
            adjoint_v,
            &pass.explicit,
            v,
        );
        let mut f_bar_v = adjoint_v.f_ao.clone();
        add(&mut f_bar_v, 1.0, fock_response);
        // ⟨F̄^v, F^(x)[D]⟩ + ⟨F̄, G^(x)[D^v]⟩ + Σ_y ⟨F̄, F^(xy)[D]⟩ v_y.
        let mut fock = fock_gradient(pass.molecule, &pass.scf.scf.density, &f_bar_v)?;
        let of_density = fock_gradient(pass.molecule, &self.response.density, &pass.f_bar)?;
        add(&mut fock, 1.0, &of_density);
        add(&mut fock, -1.0, &pass.core);
        add(&mut fock, 1.0, &still(&pass.fock));
        let mut energy_weighted = overlap_gradient(&integrals.basis, overlap);
        add(&mut energy_weighted, 1.0, &still(&pass.energy_weighted));
        Ok((explicit, fock, energy_weighted))
    }
}

/// `OrbitalInputs` along v.
fn orbitals_along(response: &OrbitalResponse) -> OrbitalInputsTangent<'_> {
    OrbitalInputsTangent {
        c_core: &response.c_core,
        c_val: &response.c_val,
        f_ao: &response.f_ao,
    }
}

/// `H v` at `reference`'s frozen choices.
///
/// # Errors
///
/// As the stages' tangents: an occupation, an overlap eigenvalue or a pair
/// of LMOs degenerate where a solve divides by the gap, or a first-order
/// equation not solved to its tolerance.
#[debug_requires(eq!(v.len(), reference.pass.coordinates()), "v is 3N numbers")]
pub fn hessian_vector(reference: &HessianReference<'_>, v: &[f64]) -> Result<HessianVector> {
    let pass = reference.pass;
    let mut clock = Clock::start();
    let forward = Forward::new(reference, v, &mut clock)?;
    let along = forward.along(reference);
    let multipliers_v = lambda::solve(
        &reference.reverse,
        &along,
        &pass.multipliers.weak,
        RESIDUAL,
        MAX_ITERATIONS,
    )?;
    clock.lap("multipliers");
    let reverse_v = forward.pairs_adjoint(reference, &along, (&multipliers_v).into())?;
    clock.lap("pair stage backwards");
    let (integrals_v, orbitals_v) = (&forward.integrals_v, forward.orbitals_v());
    let mut adjoint_v = pass.stage_adjoint.tangent(
        &pass.stage_point(),
        integrals_v,
        &orbitals_v,
        &forward.stage_v,
        reverse_v.source,
        reverse_v.paos,
        &reverse_v.fock,
    )?;
    clock.lap("orbital stage backwards");
    let crude_v = pass
        .crude
        .tangent(&pass.crude_point(), integrals_v, &orbitals_v)?;
    accumulate(&mut adjoint_v, &crude_v.adjoint);
    clock.lap("dropped pairs");
    let relaxed = relax_tangent(
        &pass.scf,
        &pass.relax,
        &forward.response,
        &[&adjoint_v.c_core[..], &adjoint_v.c_val].concat(),
        &adjoint_v.f_ao,
        v,
    )?;
    clock.lap("orbital multipliers");

    let (explicit, fock, energy_weighted) = forward.contracted(
        pass,
        &adjoint_v,
        &relaxed.fock_response,
        &relaxed.overlap,
        v,
    )?;
    clock.lap("integral derivatives");
    let mut out = HessianVector {
        total: vec![0.0; v.len()],
        explicit,
        fock,
        energy_weighted,
        iterations: Iterations {
            orbitals: forward.response.iterations,
            amplitudes: forward.amplitudes_v.iterations,
            lambda: multipliers_v.iterations,
            z_vector: relaxed.iterations,
        },
        diagnostics: reverse_v.diagnostics,
        crude_asymmetry: crude_v.asymmetry,
        seconds: clock.laps,
    };
    let mut total = vec![0.0; v.len()];
    for (_, term) in out.terms() {
        add(&mut total, 1.0, term);
    }
    out.total = total;
    Ok(out)
}

/// `x += y`.
pub(crate) fn accumulate(x: &mut FrozenAdjoint, y: &FrozenAdjoint) {
    add(&mut x.c_core, 1.0, &y.c_core);
    add(&mut x.c_val, 1.0, &y.c_val);
    add(&mut x.f_ao, 1.0, &y.f_ao);
    add(&mut x.overlap, 1.0, &y.overlap);
    add(&mut x.dipoles, 1.0, &y.dipoles);
    add(&mut x.gamma, 1.0, &y.gamma);
    add(&mut x.metric, 1.0, &y.metric);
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
