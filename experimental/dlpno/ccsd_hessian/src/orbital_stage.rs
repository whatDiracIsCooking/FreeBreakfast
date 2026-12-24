//! The orbital stage to first order, over the three transformations (#6591):
//! the derivative along v of `fb_dlpno_ccsd_gradient::frozen::orbital_stage`,
//! from the orbitals', the AO Fock matrix's and the integrals' to what the
//! pair stage reads.
//!
//! [`orbital_stage_tangent`] is `mp2_hessian::orbital_stage`'s and then
//! [`transform_like_tangent`] of its LMOs' and PAOs' tangents.
//! `notes/orbital_stage.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_ccsd::transform_vv::{LikeMaps, PairIntegrals};
use fb_dlpno_ccsd_gradient::frozen::{Frozen, OrbitalStage};
use fb_dlpno_ccsd_gradient::transform_vv::LikeInputs;
use fb_dlpno_mp2_gradient::frozen::{Integrals, OrbitalInputs};
use fb_dlpno_mp2_hessian::geometry::IntegralsTangent;
use fb_dlpno_mp2_hessian::orbital_stage::{self as mp2, OrbitalInputsTangent};
use fb_dlpno_mp2_hessian::transform::TransformInputsTangent;

use crate::transform_vv::transform_like_tangent;

/// An [`OrbitalStage`] along v.
#[derive(Clone, Debug)]
pub struct OrbitalStageTangent {
    /// The LMOs, the PAOs with `S̃^v` and `F̃^v`, `F_ij^v`, the slabs and the
    /// metric.
    pub mp2: mp2::OrbitalStageTangent,
    /// `(μ̃ ν̃|K)^v` and `(i j|K)^v`, over the stage's own lists.
    pub like: PairIntegrals,
}

/// The derivative of `orbital_stage(frozen, integrals, orbitals)`, whose
/// result `stage` is, along `integrals_v` and `orbitals_v`. The two are free
/// arguments: nothing asks them to keep the orbitals orthonormal.
///
/// # Errors
///
/// As `mp2_hessian::orbital_stage::orbital_stage_tangent`: the LMOs are not
/// at an isolated maximum.
#[debug_requires(
    eq!(integrals.eri.nao(), frozen.mp2.nao()),
    "the integrals are over the frozen AOs"
)]
#[debug_requires(orbitals_v.matches(orbitals), "orbitals_v is the orbitals'")]
#[debug_requires(
    eq!(integrals_v.overlap.len(), integrals.overlap.len()),
    "integrals_v is the integrals'"
)]
pub fn orbital_stage_tangent(
    frozen: &Frozen,
    integrals: &Integrals,
    orbitals: &OrbitalInputs<'_>,
    stage: &OrbitalStage,
    integrals_v: &IntegralsTangent,
    orbitals_v: &OrbitalInputsTangent<'_>,
) -> Result<OrbitalStageTangent> {
    let mp2 = mp2::orbital_stage_tangent(
        &frozen.mp2,
        integrals,
        orbitals,
        &stage.mp2,
        integrals_v,
        orbitals_v,
    )?;
    let like = transform_like_tangent(
        &like_inputs(frozen, integrals, stage),
        &transform_inputs_tangent(integrals_v, &mp2),
    );
    Ok(OrbitalStageTangent { mp2, like })
}

/// The like-index transformations' arguments in `stage`.
pub(crate) fn like_inputs<'a>(
    frozen: &'a Frozen,
    integrals: &'a Integrals,
    stage: &'a OrbitalStage,
) -> LikeInputs<'a> {
    LikeInputs {
        eri: &integrals.eri,
        basis: &integrals.basis,
        aux: &integrals.aux,
        c: &stage.mp2.localized.coefficients,
        paos: &stage.mp2.inputs.paos.coefficients,
        maps: LikeMaps::from(&frozen.mp2.domains),
    }
}

/// What moves of any of the three transformations' arguments.
pub(crate) fn transform_inputs_tangent<'a>(
    integrals_v: &'a IntegralsTangent,
    stage_v: &'a mp2::OrbitalStageTangent,
) -> TransformInputsTangent<'a> {
    TransformInputsTangent {
        eri: &integrals_v.eri,
        c: &stage_v.localized.coefficients,
        paos: &stage_v.paos.coefficients,
    }
}
