//! `mp2_hessian_response`'s body: [`Mp2HessianResponseStep`]'s `compute`
//! but the sum, the calls and products of the step's doc over the step's
//! guards, its lease and its readers' outputs.

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::flow::{Held, Step, View};
use fb_mp2::hessian;
use fb_mp2::lagrangian::Integrals;

use super::{Mp2HessianAmplitudesStep, Mp2HessianResponseOutput, Mp2HessianResponseStep};
use crate::bus::MainBus;
use crate::steps::aux_basis;
use crate::steps::eri::EriStep;
use crate::steps::hessian_response::HessianResponseStep;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::mp2::gradient::{Mp2DensityStep, Mp2ResponseStep};
use crate::steps::mp2::orbitals;
use crate::steps::overlap::OverlapStep;
use crate::steps::scf::ScfStep;

/// The calls and products of the step's doc into `out`, but the sum.
///
/// # Errors
/// As [`Mp2HessianResponseStep`]'s `compute`.
pub(super) fn compute(
    out: &mut Mp2HessianResponseOutput,
    view: &View<'_, MainBus, Mp2HessianResponseStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let dims = &shared.dims;
    let Some((nf, a, v)) = orbitals(&shared.config, dims) else {
        return Err(Error::config(format!(
            "the {} step runs with [mp2]",
            Mp2HessianResponseStep::NAME
        )));
    };
    let aux = aux_basis::<Mp2HessianResponseStep>(shared)?;
    let scf = view.read(ScfStep);
    let overlap = view.read(OverlapStep);
    let shell = view.read(HessianShellStep);
    let response = view.read(HessianResponseStep);
    let density = view.read(Mp2DensityStep);
    let relaxed = view.read(Mp2ResponseStep);
    let amplitudes = view.read(Mp2HessianAmplitudesStep);
    let manager = view.read(EriStep);
    let manager = manager.fitted()?;
    hessian::response_part(
        &hessian::Engine {
            eri: Integrals {
                manager,
                dims: &dims.eri,
                basis: &shared.basis,
            },
            aux,
            pool: shared.host_pool(),
        },
        held,
        scratch,
        hessian::Spaces { nf, a, v },
        out.atoms,
        &hessian::ResponseInputs {
            eps: scf.epsilon(),
            c_device: scf.c_device(),
            d_device: scf.d_device(),
            s: overlap.s(),
            metric_first: shell.metric_first(),
            u: response.u(),
            frozen_active: response.frozen_active(),
            stacks: response.stacks(),
            field: response.field(),
            gamma: density.gamma(),
            p_mo: relaxed.p_mo(),
            w_ao: relaxed.w_ao(),
            g_ao: relaxed.g_ao(),
            p_ij: amplitudes.p_ij(),
            p_ab: amplitudes.p_ab(),
            y: amplitudes.y(),
            rotated: amplitudes.rotated(),
        },
        &mut out.b,
    )
}
