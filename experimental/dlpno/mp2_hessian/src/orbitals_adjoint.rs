//! The orbital stage's adjoint to first order (#6116; `../README.md`, "The
//! Hessian", "The reverse tangents"): the derivative along v of
//! `fb_dlpno_mp2_gradient::orbitals::orbitals_adjoint`, from the pair
//! stage's adjoints and their tangents to [`FrozenAdjoint`]'s seven fields.
//!
//! [`StageAdjoint`] holds what every direction shares beside the reference
//! point: the adjoints put in and what the transformation's adjoint makes of
//! them.
//! [`StageAdjoint::tangent`] is one direction: the tangents of
//! `transform_adjoint`, `projector_adjoint` and `localize_adjoint`, in that
//! order; [`StageAdjoint::right_hand_side`] stops before the last one's
//! solve. `notes/orbitals_adjoint.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_mp2_gradient::frozen::{Frozen, Integrals, OrbitalInputs, OrbitalStage};
use fb_dlpno_mp2_gradient::local_fit::FitAdjoint;
use fb_dlpno_mp2_gradient::localize::LocalizeAdjoint;
use fb_dlpno_mp2_gradient::orbitals::FrozenAdjoint;
use fb_dlpno_mp2_gradient::pao::{PaosAdjoint, ReferenceAdjoint};
use fb_dlpno_mp2_gradient::transform::{TransformAdjoint, transform_adjoint};
use fb_host_scf::three_center::pair_count;

use crate::geometry::IntegralsTangent;
use crate::localize::LocalizeInputTangent;
use crate::localize_adjoint::{LocalizedAdjoint, Multipliers, accumulate};
use crate::orbital_stage::{OrbitalInputsTangent, OrbitalStageTangent, transform_inputs};
use crate::projector::{ReferenceTangent, projector_adjoint_tangent};
use crate::transform::{TransformInputsTangent, transform_adjoint_tangent};

/// Where the orbital stage is differentiated: `stage` is
/// `orbital_stage(frozen, integrals, &orbitals)`.
#[derive(Clone, Copy, Debug)]
pub struct StagePoint<'a> {
    /// The choices held.
    pub frozen: &'a Frozen,
    /// The integrals at the geometry.
    pub integrals: &'a Integrals,
    /// The orbitals and the AO Fock matrix there.
    pub orbitals: OrbitalInputs<'a>,
    /// The stage's result.
    pub stage: &'a OrbitalStage,
}

impl StagePoint<'_> {
    /// The integrals and the orbitals are over the frozen AOs and LMOs.
    #[must_use]
    pub fn is_consistent(&self) -> bool {
        let nao = self.frozen.nao();
        self.integrals.eri.nao() == nao
            && self.orbitals.c_core.len().is_multiple_of(nao)
            && self.orbitals.c_val.len() == nao * self.frozen.n_lmo()
    }
}

/// The orbital stage backwards at one [`StagePoint`], as every direction's
/// tangent reads it. It borrows nothing: each direction is given the point
/// again.
#[derive(Clone, Debug)]
pub struct StageAdjoint {
    /// The slabs' adjoints, per LMO.
    slabs: Vec<Vec<f64>>,
    /// `P̄̃`, the slabs' part in it, `S̄̃` and `F̄̃`.
    paos: PaosAdjoint,
    /// `F̄_ij`.
    fock: Vec<f64>,
    /// `C̄_loc`, all of it the slabs'.
    c_loc: Vec<f64>,
}

impl StageAdjoint {
    /// Of `orbitals_adjoint(.., fit, paos, &fock)` at `at`:
    /// `transform_adjoint` is run once, here.
    #[debug_requires(at.is_consistent(), "the point's arrays are over the frozen AOs and LMOs")]
    #[debug_requires(eq!(fit.slabs.len(), at.frozen.n_lmo()), "one slab's adjoint per LMO")]
    #[debug_requires(eq!(fock.len(), at.stage.inputs.fock.len()), "fock is F_ij's")]
    #[must_use]
    pub fn new(
        at: &StagePoint<'_>,
        fit: FitAdjoint,
        mut paos: PaosAdjoint,
        fock: Vec<f64>,
    ) -> StageAdjoint {
        let StagePoint {
            frozen,
            integrals,
            orbitals,
            stage,
        } = *at;
        let mut c_loc = vec![0.0; orbitals.c_val.len()];
        // Γ is the gradient's; its tangent reads the slabs' adjoints.
        let mut gamma = vec![0.0; pair_count(frozen.nao()) * integrals.eri.naux()];
        transform_adjoint(
            &transform_inputs(frozen, integrals, stage),
            &fit.slabs,
            &mut TransformAdjoint {
                c: &mut c_loc,
                paos: &mut paos.coefficients,
                gamma: &mut gamma,
            },
        );
        StageAdjoint {
            slabs: fit.slabs,
            paos,
            fock,
            c_loc,
        }
    }

    /// The derivative of [`FrozenAdjoint`] along v, `at` being
    /// [`StageAdjoint::new`]'s: the arguments move by
    /// `integrals_v` and `orbitals_v`, the stage with them by `stage_v`,
    /// `orbital_stage_tangent`'s of the same two, and the adjoints put in by
    /// `fit_v`, `paos_v` and `fock_v` (`F̄_ij^v`), each in its adjoint's
    /// layout.
    ///
    /// # Errors
    ///
    /// As `localize_adjoint_tangent`: the LMOs are not at an isolated
    /// maximum.
    #[expect(
        clippy::too_many_arguments,
        reason = "the point, the inputs' and the stage's tangents, and the adjoints'"
    )]
    #[debug_requires(orbitals_v.matches(&at.orbitals), "orbitals_v is the orbitals'")]
    #[debug_requires(eq!(fit_v.slabs.len(), self.slabs.len()), "one slab's adjoint per LMO")]
    #[debug_requires(eq!(fit_v.metric.len(), at.integrals.metric.len()), "fit_v is for the metric")]
    #[debug_requires(eq!(fock_v.len(), self.fock.len()), "fock_v is F_ij's")]
    pub fn tangent(
        &self,
        at: &StagePoint<'_>,
        integrals_v: &IntegralsTangent,
        orbitals_v: &OrbitalInputsTangent<'_>,
        stage_v: &OrbitalStageTangent,
        fit_v: FitAdjoint,
        paos_v: PaosAdjoint,
        fock_v: &[f64],
    ) -> Result<FrozenAdjoint> {
        self.along(
            Multipliers::Solved,
            at,
            integrals_v,
            orbitals_v,
            stage_v,
            fit_v,
            paos_v,
            fock_v,
        )
        .map(|(adjoint, _)| adjoint)
    }

    /// [`StageAdjoint::tangent`] stopped before the localization's
    /// first-order multipliers: the same with them left out, and their
    /// right-hand side (`localize_adjoint_right_hand_side`), a number per
    /// rotation of two LMOs.
    ///
    /// # Errors
    ///
    /// As [`StageAdjoint::tangent`].
    #[expect(
        clippy::too_many_arguments,
        reason = "the point, the inputs' and the stage's tangents, and the adjoints'"
    )]
    #[debug_requires(orbitals_v.matches(&at.orbitals), "orbitals_v is the orbitals'")]
    #[debug_requires(eq!(fit_v.slabs.len(), self.slabs.len()), "one slab's adjoint per LMO")]
    #[debug_requires(eq!(fit_v.metric.len(), at.integrals.metric.len()), "fit_v is for the metric")]
    #[debug_requires(eq!(fock_v.len(), self.fock.len()), "fock_v is F_ij's")]
    pub fn right_hand_side(
        &self,
        at: &StagePoint<'_>,
        integrals_v: &IntegralsTangent,
        orbitals_v: &OrbitalInputsTangent<'_>,
        stage_v: &OrbitalStageTangent,
        fit_v: FitAdjoint,
        paos_v: PaosAdjoint,
        fock_v: &[f64],
    ) -> Result<(FrozenAdjoint, Vec<f64>)> {
        self.along(
            Multipliers::LeftOut,
            at,
            integrals_v,
            orbitals_v,
            stage_v,
            fit_v,
            paos_v,
            fock_v,
        )
    }

    /// Both of the above.
    #[expect(
        clippy::too_many_arguments,
        reason = "the point, the inputs' and the stage's tangents, and the adjoints'"
    )]
    fn along(
        &self,
        multipliers: Multipliers,
        at: &StagePoint<'_>,
        integrals_v: &IntegralsTangent,
        orbitals_v: &OrbitalInputsTangent<'_>,
        stage_v: &OrbitalStageTangent,
        fit_v: FitAdjoint,
        mut paos_v: PaosAdjoint,
        fock_v: &[f64],
    ) -> Result<(FrozenAdjoint, Vec<f64>)> {
        let StagePoint {
            frozen,
            integrals,
            orbitals,
            stage,
        } = *at;
        let nao = frozen.nao();
        let mut c_loc_v = vec![0.0; self.c_loc.len()];
        let mut gamma = vec![0.0; integrals_v.eri.len()];
        transform_adjoint_tangent(
            &transform_inputs(frozen, integrals, stage),
            &TransformInputsTangent {
                eri: &integrals_v.eri,
                c: &stage_v.localized.coefficients,
                paos: &stage_v.paos.coefficients,
            },
            &self.slabs,
            &fit_v.slabs,
            &mut TransformAdjoint {
                c: &mut c_loc_v,
                paos: &mut paos_v.coefficients,
                gamma: &mut gamma,
            },
        );

        let c_occ = [orbitals.c_core, orbitals.c_val].concat();
        let mut reference = ReferenceAdjoint::zeros(nao, c_occ.len() / nao.max(1));
        projector_adjoint_tangent(
            &stage.inputs.paos,
            &integrals.overlap,
            &c_occ,
            orbitals.f_ao,
            &ReferenceTangent {
                c_occ: &[orbitals_v.c_core, orbitals_v.c_val].concat(),
                s: &integrals_v.overlap,
                f_ao: orbitals_v.f_ao,
            },
            &stage_v.paos,
            &self.paos,
            &paos_v,
            &mut reference,
        );

        let ReferenceAdjoint {
            c_occ: mut c_core,
            s: overlap,
            mut f_ao,
        } = reference;
        let mut c_val = c_core.split_off(orbitals.c_core.len());
        let mut dipoles = vec![0.0; integrals.dipoles.len()];
        let right = accumulate(
            multipliers,
            &stage.localized,
            &integrals.dipoles,
            nao,
            orbitals.f_ao,
            &LocalizeInputTangent {
                c_val: orbitals_v.c_val,
                dipoles: &integrals_v.dipoles,
                f_ao: orbitals_v.f_ao,
            },
            &stage_v.localized,
            &LocalizedAdjoint {
                c_loc: &self.c_loc,
                fock: &self.fock,
            },
            &LocalizedAdjoint {
                c_loc: &c_loc_v,
                fock: fock_v,
            },
            &mut LocalizeAdjoint {
                c_val: &mut c_val,
                dipoles: &mut dipoles,
                f_ao: &mut f_ao,
            },
        )?;
        let adjoint = FrozenAdjoint {
            c_core,
            c_val,
            f_ao,
            overlap,
            dipoles,
            gamma,
            metric: fit_v.metric,
        };
        Ok((adjoint, right))
    }
}
