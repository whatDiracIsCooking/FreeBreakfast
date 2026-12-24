//! The orbital stage's adjoint to first order (#6592): the derivative along v
//! of `fb_dlpno_ccsd_gradient::orbitals::orbitals_adjoint`, from the pair
//! stage's adjoints and their tangents to [`FrozenAdjoint`]'s seven fields.
//!
//! It is `mp2_hessian::orbitals_adjoint` with two more integral sets.
//! [`StageAdjoint`] holds what every direction shares: the adjoints put in
//! and what the transformations' adjoints make of them.
//! [`StageAdjoint::tangent`] is one direction: the tangents of the three
//! transformations' adjoints into one `C̄_loc^v`, one `P̃̄^v` and one `Γ^v`, then
//! the projector's and the localization's, once each;
//! [`StageAdjoint::right_hand_side`] stops before the last one's solve.
//! `notes/orbitals_adjoint.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_ccsd::transform_vv::PairIntegrals;
use fb_dlpno_ccsd_gradient::blocks::SourceAdjoint;
use fb_dlpno_ccsd_gradient::frozen::{Frozen, OrbitalStage};
use fb_dlpno_ccsd_gradient::transform_vv::transform_like_adjoint;
use fb_dlpno_mp2_gradient::frozen::{Integrals, OrbitalInputs};
use fb_dlpno_mp2_gradient::localize::LocalizeAdjoint;
use fb_dlpno_mp2_gradient::orbitals::FrozenAdjoint;
use fb_dlpno_mp2_gradient::pao::{PaosAdjoint, ReferenceAdjoint};
use fb_dlpno_mp2_gradient::transform::{TransformAdjoint, TransformInputs, transform_adjoint};
use fb_dlpno_mp2_hessian::geometry::IntegralsTangent;
use fb_dlpno_mp2_hessian::localize::LocalizeInputTangent;
use fb_dlpno_mp2_hessian::localize_adjoint::{
    LocalizedAdjoint, localize_adjoint_right_hand_side, localize_adjoint_tangent,
};
use fb_dlpno_mp2_hessian::orbital_stage::OrbitalInputsTangent;
use fb_dlpno_mp2_hessian::projector::{ReferenceTangent, projector_adjoint_tangent};
use fb_dlpno_mp2_hessian::transform::transform_adjoint_tangent;
use fb_host_scf::three_center::pair_count;

use crate::orbital_stage::{OrbitalStageTangent, like_inputs, transform_inputs_tangent};
use crate::transform_vv::transform_like_adjoint_tangent;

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

impl<'a> StagePoint<'a> {
    /// The integrals and the orbitals are over the frozen AOs and LMOs.
    #[must_use]
    pub fn is_consistent(&self) -> bool {
        let nao = self.frozen.mp2.nao();
        self.integrals.eri.nao() == nao
            && self.orbitals.c_core.len().is_multiple_of(nao)
            && self.orbitals.c_val.len() == nao * self.frozen.mp2.n_lmo()
    }

    /// `(i μ̃|K)`'s transformation's arguments.
    fn half(&self) -> TransformInputs<'a> {
        TransformInputs {
            eri: &self.integrals.eri,
            basis: &self.integrals.basis,
            aux: &self.integrals.aux,
            c: &self.stage.mp2.localized.coefficients,
            paos: &self.stage.mp2.inputs.paos.coefficients,
            maps: self.frozen.mp2.transform_maps(),
        }
    }
}

/// The orbital stage backwards at one [`StagePoint`], as every direction's
/// tangent reads it. It borrows nothing: each direction is given the point
/// again.
#[derive(Clone, Debug)]
pub struct StageAdjoint {
    /// The slabs' adjoints, per LMO.
    slabs: Vec<Vec<f64>>,
    /// The two like-index sets'.
    like: PairIntegrals,
    /// `P̃̄`, the three sets' part in it, `S̃̄` and `F̃̄`.
    paos: PaosAdjoint,
    /// `F̄_ij`.
    fock: Vec<f64>,
    /// `C̄_loc`, all of it the three sets'.
    c_loc: Vec<f64>,
}

/// Whether a direction solves for the localization's first-order multipliers.
#[derive(Clone, Copy, Debug)]
enum Multipliers {
    Solved,
    LeftOut,
}

impl StageAdjoint {
    /// Of `orbitals_adjoint(.., source, paos, &fock)` at `at`: the three
    /// transformations' adjoints are run once, here.
    #[debug_requires(at.is_consistent(), "the point's arrays are over the frozen AOs and LMOs")]
    #[debug_requires(eq!(source.fit.slabs.len(), at.frozen.mp2.n_lmo()), "one slab's adjoint per LMO")]
    #[debug_requires(eq!(fock.len(), at.stage.mp2.inputs.fock.len()), "fock is F_ij's")]
    #[must_use]
    pub fn new(
        at: &StagePoint<'_>,
        source: SourceAdjoint,
        mut paos: PaosAdjoint,
        fock: Vec<f64>,
    ) -> StageAdjoint {
        let SourceAdjoint { fit, like } = source;
        let mut c_loc = vec![0.0; at.orbitals.c_val.len()];
        // Γ is the gradient's; its tangent reads the sets' adjoints.
        let naux = at.integrals.eri.naux();
        let mut gamma = vec![0.0; pair_count(at.frozen.mp2.nao()) * naux];
        let mut out = TransformAdjoint {
            c: &mut c_loc,
            paos: &mut paos.coefficients,
            gamma: &mut gamma,
        };
        transform_adjoint(&at.half(), &fit.slabs, &mut out);
        let of_like = like_inputs(at.frozen, at.integrals, at.stage);
        transform_like_adjoint(&of_like, &like, &mut out);
        StageAdjoint {
            slabs: fit.slabs,
            like,
            paos,
            fock,
            c_loc,
        }
    }

    /// The derivative of [`FrozenAdjoint`] along v, `at` being
    /// [`StageAdjoint::new`]'s: the arguments move by `integrals_v` and
    /// `orbitals_v`, the stage with them by `stage_v`,
    /// `orbital_stage_tangent`'s of the same two, and the adjoints put in by
    /// `source_v`, `paos_v` and `fock_v` (`F̄_ij^v`), each in its adjoint's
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
    #[debug_requires(eq!(source_v.fit.slabs.len(), self.slabs.len()), "one slab's adjoint per LMO")]
    #[debug_requires(eq!(source_v.fit.metric.len(), at.integrals.metric.len()), "source_v is for the metric")]
    #[debug_requires(eq!(fock_v.len(), self.fock.len()), "fock_v is F_ij's")]
    pub fn tangent(
        &self,
        at: &StagePoint<'_>,
        integrals_v: &IntegralsTangent,
        orbitals_v: &OrbitalInputsTangent<'_>,
        stage_v: &OrbitalStageTangent,
        source_v: SourceAdjoint,
        paos_v: PaosAdjoint,
        fock_v: &[f64],
    ) -> Result<FrozenAdjoint> {
        self.along(
            Multipliers::Solved,
            at,
            integrals_v,
            orbitals_v,
            stage_v,
            source_v,
            paos_v,
            fock_v,
        )
        .map(|(adjoint, _)| adjoint)
    }

    /// [`StageAdjoint::tangent`] stopped before the localization's
    /// first-order multipliers: the same with them left out, and their
    /// right-hand side (`localize_adjoint_right_hand_side`), a number per
    /// rotation of two LMOs. What is left out adds `−⟨r^v, κ^x⟩` to the
    /// second derivative along x and v, κ^x `LocalizedTangent::turn`.
    ///
    /// # Errors
    ///
    /// As [`StageAdjoint::tangent`].
    #[expect(
        clippy::too_many_arguments,
        reason = "the point, the inputs' and the stage's tangents, and the adjoints'"
    )]
    #[debug_requires(orbitals_v.matches(&at.orbitals), "orbitals_v is the orbitals'")]
    #[debug_requires(eq!(source_v.fit.slabs.len(), self.slabs.len()), "one slab's adjoint per LMO")]
    #[debug_requires(eq!(source_v.fit.metric.len(), at.integrals.metric.len()), "source_v is for the metric")]
    #[debug_requires(eq!(fock_v.len(), self.fock.len()), "fock_v is F_ij's")]
    pub fn right_hand_side(
        &self,
        at: &StagePoint<'_>,
        integrals_v: &IntegralsTangent,
        orbitals_v: &OrbitalInputsTangent<'_>,
        stage_v: &OrbitalStageTangent,
        source_v: SourceAdjoint,
        paos_v: PaosAdjoint,
        fock_v: &[f64],
    ) -> Result<(FrozenAdjoint, Vec<f64>)> {
        self.along(
            Multipliers::LeftOut,
            at,
            integrals_v,
            orbitals_v,
            stage_v,
            source_v,
            paos_v,
            fock_v,
        )
    }

    /// Both of the above; the right-hand side is empty where it was solved.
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
        source_v: SourceAdjoint,
        mut paos_v: PaosAdjoint,
        fock_v: &[f64],
    ) -> Result<(FrozenAdjoint, Vec<f64>)> {
        let StagePoint {
            frozen,
            integrals,
            orbitals,
            stage,
        } = *at;
        let nao = frozen.mp2.nao();
        let (localized, localized_v) = (&stage.mp2.localized, &stage_v.mp2.localized);

        // The three transformations.
        let mut c_loc_v = vec![0.0; self.c_loc.len()];
        let mut gamma = vec![0.0; integrals_v.eri.len()];
        let mut out = TransformAdjoint {
            c: &mut c_loc_v,
            paos: &mut paos_v.coefficients,
            gamma: &mut gamma,
        };
        let moved = transform_inputs_tangent(integrals_v, &stage_v.mp2);
        let (slabs, slabs_v) = (&self.slabs, &source_v.fit.slabs);
        transform_adjoint_tangent(&at.half(), &moved, slabs, slabs_v, &mut out);
        let of_like = like_inputs(frozen, integrals, stage);
        transform_like_adjoint_tangent(&of_like, &moved, &self.like, &source_v.like, &mut out);

        // The projector, over the core and the valence orbitals together.
        let c_occ = [orbitals.c_core, orbitals.c_val].concat();
        let mut reference = ReferenceAdjoint::zeros(nao, c_occ.len() / nao.max(1));
        projector_adjoint_tangent(
            &stage.mp2.inputs.paos,
            &integrals.overlap,
            &c_occ,
            orbitals.f_ao,
            &ReferenceTangent {
                c_occ: &[orbitals_v.c_core, orbitals_v.c_val].concat(),
                s: &integrals_v.overlap,
                f_ao: orbitals_v.f_ao,
            },
            &stage_v.mp2.paos,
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

        // The localization, onto the valence orbitals' share and F_ao's.
        let mut dipoles = vec![0.0; integrals.dipoles.len()];
        let inputs_v = LocalizeInputTangent {
            c_val: orbitals_v.c_val,
            dipoles: &integrals_v.dipoles,
            f_ao: orbitals_v.f_ao,
        };
        let bar = LocalizedAdjoint {
            c_loc: &self.c_loc,
            fock: &self.fock,
        };
        let bar_v = LocalizedAdjoint {
            c_loc: &c_loc_v,
            fock: fock_v,
        };
        let mut out = LocalizeAdjoint {
            c_val: &mut c_val,
            dipoles: &mut dipoles,
            f_ao: &mut f_ao,
        };
        let (m, f) = (&integrals.dipoles, orbitals.f_ao);
        let right = match multipliers {
            Multipliers::Solved => {
                localize_adjoint_tangent(
                    localized,
                    m,
                    nao,
                    f,
                    &inputs_v,
                    localized_v,
                    &bar,
                    &bar_v,
                    &mut out,
                )?;
                Vec::new()
            }
            Multipliers::LeftOut => localize_adjoint_right_hand_side(
                localized,
                m,
                nao,
                f,
                &inputs_v,
                localized_v,
                &bar,
                &bar_v,
                &mut out,
            )?,
        };
        let adjoint = FrozenAdjoint {
            c_core,
            c_val,
            f_ao,
            overlap,
            dipoles,
            gamma,
            metric: source_v.fit.metric,
        };
        Ok((adjoint, right))
    }
}
