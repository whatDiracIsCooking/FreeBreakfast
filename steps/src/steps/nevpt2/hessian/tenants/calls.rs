//! The ERI buffer's question for `nevpt2_hessian_response`'s manager
//! calls: their [`least`], the step's demand, and whether a set `[eri]
//! mem_per_gpu` holds them ([`fits`]). L_AB's two are one root's alone.

use fb_basis::BasisSet;
use fb_core::error_handling::Status;
use fb_integrals::df_eri::{EriManager, PassSize};
use fb_mcscf::{derivative, exy, hessian_explicit, sa_terms};

use crate::bus::Shared;
use crate::steps::casscf::hessian::beside_qd;
use crate::steps::eri::EriStep;
use crate::steps::selection::Space;

/// The `(device, pinned)` bytes of the ERI buffer the calls take at the
/// least: the derivative's walk, `sa_terms`' operator, the active-space
/// integrals, the Fock's pass and B's transform, and at one root L_AB's
/// connection's transform and rotated explicit pass over `gpus` GPUs.
pub(in crate::steps::nevpt2::hessian) fn least(
    shared: &Shared,
    aux: &BasisSet,
    space: &Space,
    gpus: usize,
) -> (usize, usize) {
    let (eri, d) = (shared.options::<EriStep>(), &shared.dims.eri);
    let (m, nc, a) = (d.n_ao, space.n_core, space.n_act);
    let calls = [
        derivative::least(d, aux, (m, nc, a)),
        sa_terms::least(d, aux, m),
        EriManager::active_space_least(d, (m, a), eri.ring),
        EriManager::jk_least(d, (Some(nc + a), 1), PassSize::new(2, eri.ring)),
        EriManager::transform_least(d, (m, m)),
    ];
    let l_ab = (!beside_qd(&shared.config)).then(|| {
        let explicit = hessian_explicit::rotated_least(d, aux, (m, nc, a), gpus.max(1));
        [exy::least(d, m), explicit]
    });
    (calls.into_iter())
        .chain(l_ab.into_iter().flatten())
        .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)))
}

/// Refuses a plan whose calls cannot run over `gpus` GPUs.
///
/// # Errors
/// `Unsupported`: each call's own `fits`'.
pub(in crate::steps::nevpt2::hessian) fn fits(
    shared: &Shared,
    aux: &BasisSet,
    space: &Space,
    gpus: usize,
) -> Status {
    let (d, limit) = (&shared.dims.eri, shared.options::<EriStep>().mem_per_gpu);
    let (m, nc, a) = (d.n_ao, space.n_core, space.n_act);
    derivative::fits(d, aux, (m, nc, a), limit)?;
    sa_terms::fits(d, aux, m, limit)?;
    if beside_qd(&shared.config) {
        return Ok(());
    }
    exy::fits(d, m, limit)?;
    hessian_explicit::fits(d, aux, (nc, a), gpus, limit)
}
