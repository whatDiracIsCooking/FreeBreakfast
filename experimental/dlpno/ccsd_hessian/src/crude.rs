//! The dropped pairs' energy derivative to first order (#6589;
//! `../README.md`, "The CCSD Hessian", "The pair stage backwards, to first
//! order"): the tangent of `fb_dlpno_ccsd_gradient::crude::crude_adjoint`.
//!
//! The dropped pairs are a frozen MP2 problem of their own over the crude
//! maps, with no partner and no PNO, so `ΔE_crude` is that problem's whole
//! energy and `../mp2_hessian`'s stages are its Hessian's: the orbital stage
//! and the pair stage to first order, then each backwards.
//!
//! - [`CrudePoint`]: the arguments of `crude_adjoint`;
//! - [`CrudeReference`]: the pass there, kept, which every direction shares;
//! - [`CrudeReference::tangent`]: one direction, and
//!   [`CrudeReference::right_hand_side`], the same stopped before the
//!   localization's multipliers.
//!
//! With no pair dropped nothing is computed and every array is zero.
//! `notes/crude.md` is the account.

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_dlpno_mp2_gradient::frozen::{
    Frozen, Integrals, OrbitalInputs, OrbitalStage, PairStage, orbital_stage, pair_stage,
};
use fb_dlpno_mp2_gradient::orbitals::FrozenAdjoint;
use fb_dlpno_mp2_gradient::pairs::{PnoResponse, pairs_adjoint};
use fb_dlpno_mp2_hessian::geometry::IntegralsTangent;
use fb_dlpno_mp2_hessian::orbital_stage::{
    OrbitalInputsTangent, OrbitalStageTangent, orbital_stage_tangent,
};
use fb_dlpno_mp2_hessian::orbitals_adjoint::{StageAdjoint, StagePoint};
use fb_dlpno_mp2_hessian::pair_stage::{PairInputsTangent, pair_stage_tangent};
use fb_dlpno_mp2_hessian::pairs_adjoint::{
    PairDiagnostics, PairsAdjointTangent, pairs_adjoint_tangent,
};

/// `crude_adjoint`'s arguments at the reference.
#[derive(Clone, Copy, Debug)]
pub struct CrudePoint<'a> {
    /// `ccsd_gradient::crude::choices`'.
    pub frozen: &'a Frozen,
    /// The integrals at the geometry.
    pub integrals: &'a Integrals,
    /// The orbitals and the AO Fock matrix there.
    pub orbitals: OrbitalInputs<'a>,
}

/// The dropped pairs' pass at one [`CrudePoint`], as every direction's
/// tangent reads it. It borrows nothing: each direction is given the point
/// again.
#[derive(Clone, Debug)]
pub struct CrudeReference {
    /// None with no pair dropped.
    pass: Option<Pass>,
}

#[derive(Clone, Debug)]
struct Pass {
    stage: OrbitalStage,
    pairs: PairStage,
    adjoint: StageAdjoint,
}

/// `CrudePass` along v.
#[derive(Clone, Debug)]
pub struct CrudeTangent {
    /// `ΔE_crude^v`.
    pub energy: f64,
    /// The adjoints of its arguments along v, to be added to the kept pairs'.
    pub adjoint: FrozenAdjoint,
    /// The largest relative antisymmetric part met in a domain's rotation
    /// along v, at most `mp2_hessian::pairs_adjoint::ASYMMETRY`.
    pub asymmetry: f64,
}

/// One direction up to the orbital stage's way back.
struct Along {
    energy: f64,
    stage_v: OrbitalStageTangent,
    reverse_v: PairsAdjointTangent,
}

impl CrudeReference {
    /// The pass at `at`, forwards and backwards.
    ///
    /// # Errors
    ///
    /// As `crude_adjoint`.
    #[debug_requires(
        at.frozen.pairs.iter().all(|p| p.count == 0 && p.kj.is_empty() && p.ik.is_empty()),
        "a dropped pair has no PNO and no partner"
    )]
    pub fn new(at: &CrudePoint<'_>) -> Result<CrudeReference> {
        let CrudePoint {
            frozen,
            integrals,
            orbitals,
        } = *at;
        if frozen.pairs.is_empty() {
            return Ok(CrudeReference { pass: None });
        }
        let stage = orbital_stage(frozen, integrals, &orbitals)?;
        // No PNO, so no residual to converge.
        let pairs = pair_stage(frozen, &stage.inputs, f64::INFINITY)?;
        let bar = pairs_adjoint(frozen, &stage.inputs, &pairs, PnoResponse::Relaxed)?;
        let adjoint = StageAdjoint::new(&at.stage(&stage), bar.fit, bar.paos, bar.fock);
        Ok(CrudeReference {
            pass: Some(Pass {
                stage,
                pairs,
                adjoint,
            }),
        })
    }

    /// The derivative of `crude_adjoint` along v, `at` being
    /// [`CrudeReference::new`]'s: its arguments move by `integrals_v` and
    /// `orbitals_v`, free of one another.
    ///
    /// # Errors
    ///
    /// As `mp2_hessian`'s two stages and their adjoints: a domain's overlap
    /// eigenvalue degenerate across its frozen cut, an antisymmetric part
    /// above its bar, or LMOs not at an isolated maximum.
    #[debug_requires(orbitals_v.matches(&at.orbitals), "orbitals_v is the orbitals'")]
    pub fn tangent(
        &self,
        at: &CrudePoint<'_>,
        integrals_v: &IntegralsTangent,
        orbitals_v: &OrbitalInputsTangent<'_>,
    ) -> Result<CrudeTangent> {
        let Some(pass) = &self.pass else {
            return Ok(at.zeros());
        };
        let along = pass.along(at, integrals_v, orbitals_v)?;
        let (asymmetry, bar) = (along.asymmetry(), along.reverse_v);
        let adjoint = pass.adjoint.tangent(
            &at.stage(&pass.stage),
            integrals_v,
            orbitals_v,
            &along.stage_v,
            bar.fit,
            bar.paos,
            &bar.fock,
        )?;
        Ok(CrudeTangent {
            energy: along.energy,
            adjoint,
            asymmetry,
        })
    }

    /// [`CrudeReference::tangent`] with the localization's first-order
    /// multipliers left out, and their right-hand side, a number per rotation
    /// of two LMOs, in `StageAdjoint::right_hand_side`'s order. The equations
    /// are the kept pairs' own, over the same LMOs, so the two right-hand
    /// sides add.
    ///
    /// # Errors
    ///
    /// As [`CrudeReference::tangent`].
    #[debug_requires(orbitals_v.matches(&at.orbitals), "orbitals_v is the orbitals'")]
    pub fn right_hand_side(
        &self,
        at: &CrudePoint<'_>,
        integrals_v: &IntegralsTangent,
        orbitals_v: &OrbitalInputsTangent<'_>,
    ) -> Result<(CrudeTangent, Vec<f64>)> {
        let Some(pass) = &self.pass else {
            let n = at.frozen.n_lmo();
            return Ok((at.zeros(), vec![0.0; n * n.saturating_sub(1) / 2]));
        };
        let along = pass.along(at, integrals_v, orbitals_v)?;
        let (asymmetry, bar) = (along.asymmetry(), along.reverse_v);
        let (adjoint, right) = pass.adjoint.right_hand_side(
            &at.stage(&pass.stage),
            integrals_v,
            orbitals_v,
            &along.stage_v,
            bar.fit,
            bar.paos,
            &bar.fock,
        )?;
        let tangent = CrudeTangent {
            energy: along.energy,
            adjoint,
            asymmetry,
        };
        Ok((tangent, right))
    }
}

impl<'a> CrudePoint<'a> {
    fn stage(&self, stage: &'a OrbitalStage) -> StagePoint<'a> {
        StagePoint {
            frozen: self.frozen,
            integrals: self.integrals,
            orbitals: self.orbitals,
            stage,
        }
    }

    /// The tangent with no pair dropped, in every shape.
    fn zeros(&self) -> CrudeTangent {
        let (of, orbitals) = (self.integrals, &self.orbitals);
        let nao = of.eri.nao();
        CrudeTangent {
            energy: 0.0,
            adjoint: FrozenAdjoint {
                c_core: vec![0.0; orbitals.c_core.len()],
                c_val: vec![0.0; orbitals.c_val.len()],
                f_ao: vec![0.0; nao * nao],
                overlap: vec![0.0; nao * nao],
                dipoles: vec![0.0; of.dipoles.len()],
                gamma: vec![0.0; nao * (nao + 1) / 2 * of.eri.naux()],
                metric: vec![0.0; of.metric.len()],
            },
            asymmetry: 0.0,
        }
    }
}

impl Pass {
    /// The two stages along v, and the pair stage backwards.
    fn along(
        &self,
        at: &CrudePoint<'_>,
        integrals_v: &IntegralsTangent,
        orbitals_v: &OrbitalInputsTangent<'_>,
    ) -> Result<Along> {
        let (frozen, stage) = (at.frozen, &self.stage);
        let stage_v = orbital_stage_tangent(
            frozen,
            at.integrals,
            &at.orbitals,
            stage,
            integrals_v,
            orbitals_v,
        )?;
        let inputs_v = PairInputsTangent {
            slabs: stage_v.slabs.clone(),
            pao_overlap: stage_v.paos.overlap.clone(),
            pao_fock: stage_v.paos.fock.clone(),
            fock: stage_v.localized.fock.clone(),
            metric: stage_v.metric.clone(),
        };
        let pairs_v = pair_stage_tangent(frozen, &stage.inputs, &self.pairs, &inputs_v)?;
        let reverse_v =
            pairs_adjoint_tangent(frozen, &stage.inputs, &self.pairs, &inputs_v, &pairs_v)?;
        Ok(Along {
            energy: pairs_v.energy(),
            stage_v,
            reverse_v,
        })
    }
}

impl Along {
    fn asymmetry(&self) -> f64 {
        let of = |d: &PairDiagnostics| d.domain_asymmetry;
        self.reverse_v
            .diagnostics
            .iter()
            .map(of)
            .fold(0.0, f64::max)
    }
}
