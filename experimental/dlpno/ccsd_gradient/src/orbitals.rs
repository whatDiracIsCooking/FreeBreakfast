//! The orbital stage backwards, over all three transformations (#6217):
//! [`frozen::orbital_stage`] in reverse, from the adjoints of what the pair
//! stage reads to those of the orbitals, the AO Fock matrix and the
//! geometry's integrals.
//!
//! It is `mp2_gradient::orbitals::orbitals_adjoint` with two more integral
//! sets, and its result is that module's [`FrozenAdjoint`], which the
//! geometry's derivative and the orbital response take as it is.
//! `notes/orbitals.md` is the account.
//!
//! [`frozen::orbital_stage`]: crate::frozen::orbital_stage

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::Result;
use fb_dlpno_ccsd::transform_vv::LikeMaps;
use fb_dlpno_mp2_gradient::frozen::{Integrals, OrbitalInputs};
use fb_dlpno_mp2_gradient::localize::{LocalizeAdjoint, localize_adjoint};
use fb_dlpno_mp2_gradient::orbitals::FrozenAdjoint;
use fb_dlpno_mp2_gradient::pao::{PaosAdjoint, ReferenceAdjoint, projector_adjoint};
use fb_dlpno_mp2_gradient::transform::{TransformAdjoint, TransformInputs, transform_adjoint};
use fb_host_scf::three_center::pair_count;

use crate::blocks::SourceAdjoint;
use crate::frozen::{Frozen, OrbitalStage};
use crate::transform_vv::{LikeInputs, transform_like_adjoint};

/// The adjoint of `orbital_stage(frozen, integrals, orbitals)`, whose result
/// is `stage`: from the adjoints of the three integral sets and the metric
/// (`source`), of `P̃`, `S̃` and `F̃` (`paos`) and of `F_ij` (`fock_bar`, `n × n`,
/// symmetrized here) to those of its arguments. A `paos.coefficients` that
/// is not zero is the adjoint of `P̃` read beside the integral sets.
///
/// The three transformations add into one `C̄_loc`, one `P̃̄` and one Γ, so the
/// projector's adjoint and the localization's are each taken once.
///
/// # Errors
///
/// As [`localize_adjoint`]: the LMOs are not at an isolated maximum.
#[debug_requires(eq!(integrals.eri.nao(), frozen.mp2.nao()), "the integrals are over the frozen AOs")]
#[debug_requires(eq!(orbitals.c_core.len() % frozen.mp2.nao(), 0), "c_core is nao × n_core")]
#[debug_requires(eq!(orbitals.c_val.len(), frozen.mp2.nao() * frozen.mp2.n_lmo()), "c_val is nao × n")]
#[debug_requires(eq!(source.fit.slabs.len(), frozen.mp2.n_lmo()), "one slab's adjoint per LMO")]
#[debug_requires(eq!(source.fit.metric.len(), integrals.metric.len()), "source is for the metric")]
#[debug_requires(eq!(fock_bar.len(), stage.mp2.inputs.fock.len()), "fock_bar is F_ij's")]
pub fn orbitals_adjoint(
    frozen: &Frozen,
    integrals: &Integrals,
    orbitals: &OrbitalInputs<'_>,
    stage: &OrbitalStage,
    source: SourceAdjoint,
    mut paos: PaosAdjoint,
    fock_bar: &[f64],
) -> Result<FrozenAdjoint> {
    let nao = frozen.mp2.nao();
    let (localized, inputs) = (&stage.mp2.localized, &stage.mp2.inputs);
    let Integrals {
        eri, basis, aux, ..
    } = integrals;
    let (c, coefficients) = (&localized.coefficients, &inputs.paos.coefficients);

    // The three transformations.
    let mut c_loc_bar = vec![0.0; orbitals.c_val.len()];
    let mut gamma = vec![0.0; pair_count(nao) * eri.naux()];
    let mut out = TransformAdjoint {
        c: &mut c_loc_bar,
        paos: &mut paos.coefficients,
        gamma: &mut gamma,
    };
    let half = TransformInputs {
        eri,
        basis,
        aux,
        c,
        paos: coefficients,
        maps: frozen.mp2.transform_maps(),
    };
    transform_adjoint(&half, &source.fit.slabs, &mut out);
    let like = LikeInputs {
        eri,
        basis,
        aux,
        c,
        paos: coefficients,
        maps: LikeMaps::from(&frozen.mp2.domains),
    };
    transform_like_adjoint(&like, &source.like, &mut out);

    // The projector, over the core and the valence orbitals together.
    let c_occ = [orbitals.c_core, orbitals.c_val].concat();
    let mut reference = ReferenceAdjoint::zeros(nao, c_occ.len() / nao.max(1));
    projector_adjoint(
        &inputs.paos,
        &integrals.overlap,
        &c_occ,
        orbitals.f_ao,
        &paos,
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
    localize_adjoint(
        localized,
        &integrals.dipoles,
        nao,
        orbitals.f_ao,
        &c_loc_bar,
        fock_bar,
        &mut LocalizeAdjoint {
            c_val: &mut c_val,
            dipoles: &mut dipoles,
            f_ao: &mut f_ao,
        },
    )?;
    Ok(FrozenAdjoint {
        c_core,
        c_val,
        f_ao,
        overlap,
        dipoles,
        gamma,
        metric: source.fit.metric,
    })
}
