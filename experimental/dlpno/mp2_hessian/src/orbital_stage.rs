//! The orbital stage to first order (#6113; `../README.md`, "The Hessian",
//! "The forward tangents"): the derivative along v of
//! `fb_dlpno_mp2_gradient::frozen::orbital_stage`, from the orbitals', the
//! AO Fock matrix's and the integrals' to `PairInputs`'.
//!
//! [`orbital_stage_tangent`] is `localize`, `projector` and `transform` in
//! the stage's own order, the metric passed through.
//! `notes/orbital_stage.md` is the account.

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_mp2_gradient::frozen::{Frozen, Integrals, OrbitalInputs, OrbitalStage};
use fb_dlpno_mp2_gradient::transform::TransformInputs;

use crate::geometry::IntegralsTangent;
use crate::localize::{LocalizeInputTangent, LocalizedTangent, localize_tangent};
use crate::projector::{PaosTangent, ReferenceTangent, projector_tangent};
use crate::transform::{TransformInputsTangent, transform_tangent};

/// [`OrbitalInputs`] along v, each in its own layout. A turn within the core
/// or within the valence is any: the stage's result does not see it.
#[derive(Clone, Copy, Debug)]
pub struct OrbitalInputsTangent<'a> {
    /// `C_core^v`, `nao × n_core`.
    pub c_core: &'a [f64],
    /// `C_val^v`, `nao × n`.
    pub c_val: &'a [f64],
    /// `F_ao^v`, `nao × nao`, symmetric.
    pub f_ao: &'a [f64],
}

impl OrbitalInputsTangent<'_> {
    /// Every field has the length of `orbitals`'.
    #[must_use]
    pub fn matches(&self, orbitals: &OrbitalInputs<'_>) -> bool {
        self.c_core.len() == orbitals.c_core.len()
            && self.c_val.len() == orbitals.c_val.len()
            && self.f_ao.len() == orbitals.f_ao.len()
    }
}

/// An [`OrbitalStage`] along v: the pair stage's four inputs, `slabs`,
/// `paos`, `localized.fock` (`F_ij^v`) and `metric`, and what the way back
/// reads.
#[derive(Clone, Debug)]
pub struct OrbitalStageTangent {
    /// `C_loc^v`, `F_ij^v`, the LMO dipoles' `D^{x,v}` and the LMOs' turn κ.
    pub localized: LocalizedTangent,
    /// `P̃^v`, `S̃^v` and `F̃^v`, with the PAOs' normalization.
    pub paos: PaosTangent,
    /// `(i μ̃|K)^v`: per LMO, over its slab's own lists, in `Slab::values`'
    /// layout.
    pub slabs: Vec<Vec<f64>>,
    /// `V^v`, `integrals_v`'s own.
    pub metric: Vec<f64>,
}

/// The derivative of `orbital_stage(frozen, integrals, orbitals)`, whose
/// result `stage` is, along `integrals_v` and `orbitals_v`. The two are free
/// arguments: nothing asks them to keep the orbitals orthonormal.
///
/// # Errors
///
/// As [`localize_tangent`]: the LMOs are not at an isolated maximum.
#[debug_requires(eq!(integrals.eri.nao(), frozen.nao()), "the integrals are over the frozen AOs")]
#[debug_requires(orbitals_v.matches(orbitals), "orbitals_v is the orbitals'")]
#[debug_requires(eq!(integrals_v.overlap.len(), integrals.overlap.len()), "integrals_v is the integrals'")]
pub fn orbital_stage_tangent(
    frozen: &Frozen,
    integrals: &Integrals,
    orbitals: &OrbitalInputs<'_>,
    stage: &OrbitalStage,
    integrals_v: &IntegralsTangent,
    orbitals_v: &OrbitalInputsTangent<'_>,
) -> Result<OrbitalStageTangent> {
    let localized = localize_tangent(
        &stage.localized,
        &integrals.dipoles,
        frozen.nao(),
        orbitals.f_ao,
        &LocalizeInputTangent {
            c_val: orbitals_v.c_val,
            dipoles: &integrals_v.dipoles,
            f_ao: orbitals_v.f_ao,
        },
    )?;
    let paos = projector_tangent(
        &stage.inputs.paos,
        &integrals.overlap,
        &[orbitals.c_core, orbitals.c_val].concat(),
        orbitals.f_ao,
        &ReferenceTangent {
            c_occ: &[orbitals_v.c_core, orbitals_v.c_val].concat(),
            s: &integrals_v.overlap,
            f_ao: orbitals_v.f_ao,
        },
    );
    let slabs = transform_tangent(
        &transform_inputs(frozen, integrals, stage),
        &TransformInputsTangent {
            eri: &integrals_v.eri,
            c: &localized.coefficients,
            paos: &paos.coefficients,
        },
    );
    Ok(OrbitalStageTangent {
        localized,
        paos,
        slabs: slabs.into_iter().map(|slab| slab.values).collect(),
        metric: integrals_v.metric.clone(),
    })
}

/// The sparse transformation's arguments in `stage`.
pub(crate) fn transform_inputs<'a>(
    frozen: &'a Frozen,
    integrals: &'a Integrals,
    stage: &'a OrbitalStage,
) -> TransformInputs<'a> {
    TransformInputs {
        eri: &integrals.eri,
        basis: &integrals.basis,
        aux: &integrals.aux,
        c: &stage.localized.coefficients,
        paos: &stage.inputs.paos.coefficients,
        maps: frozen.transform_maps(),
    }
}
