//! `mp2_hessian`'s work after the total, summed or loaded (the parent's
//! [`Mp2HessianStep`]): the records, the dipole derivative, the
//! polarizability and the harmonic analysis on gpu0.

use fb_core::error_handling::Status;
use fb_core_gpu::budget::Lease;
use fb_core_gpu::flow::{Held, View};
use fb_core_gpu::scope;
use fb_integrals_host::df_hessian;

use super::{Mp2HessianOutput, Mp2HessianStep, STATIONARY};
use crate::bus::MainBus;
use crate::steps::GPU0;
use crate::steps::hessian::{ORIGIN, harmonic_layout};
use crate::steps::hessian_response::HessianResponseStep;
use crate::steps::mp2::gradient::Mp2ResponseStep;
use crate::steps::mp2::hessian::response::Mp2HessianResponseStep;
use crate::steps::scf::ScfStep;

/// The step after the total and its checks, a run's and a load's alike:
/// the records, the dipole derivative, the polarizability and the
/// harmonic analysis on gpu0.
///
/// # Errors
/// The analysis's failures, its eigensolve's `Numerical`.
pub(super) fn analyse(
    out: &mut Mp2HessianOutput,
    view: &View<'_, MainBus, Mp2HessianStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let x = 3 * shared.dims.n_atom;
    if out.gradient_max_abs > STATIONARY {
        log::warn!(
            "step 'mp2_hessian': the gradient's largest component is {:.3e} hartree/bohr, \
             above {STATIONARY:e}: the frequencies are not those of a stationary point",
            out.gradient_max_abs
        );
    }
    let cphf = view.read(HessianResponseStep);
    (out.sweeps, out.passes) = (cphf.sweeps(), cphf.passes());
    out.residual = cphf.residuals().iter().fold(0.0_f64, |m, r| m.max(*r));
    let z = view.read(Mp2ResponseStep);
    (out.z_residual, out.z_sweeps) = (z.residual(), z.sweeps());
    dipole_derivative(out, view);
    let lwork = held.gpu(GPU0).syevd_lwork(x)?;
    let (_, _, harmonic) = harmonic_layout(&shared.dims, lwork);
    let _harmonic = scope!(info, "harmonic analysis");
    let vibrations = harmonic.analyse(
        held.gpu(GPU0),
        scratch,
        (&shared.molecule.masses(), &shared.molecule.positions()),
        &out.total,
        &mut out.frequencies,
        Some((&out.dipole_derivative, &mut out.intensities)),
        None,
    )?;
    (out.modes, out.projected) = (vibrations.modes, vibrations.projected);
    Ok(())
}

/// The dipole derivative and the polarizability into `out` (the step's
/// doc): [`df_hessian::relaxed_dipole`] at the SCF's D and the response's
/// P_AO with `mp2_hessian_response`'s field part.
fn dipole_derivative(out: &mut Mp2HessianOutput, view: &View<'_, MainBus, Mp2HessianStep>) {
    let (shared, _scope) = (view.shared(), scope!("dipole derivative"));
    let (scf, relaxed) = (view.read(ScfStep), view.read(Mp2ResponseStep));
    df_hessian::relaxed_dipole(
        (&shared.basis, &shared.molecule),
        shared.host_pool(),
        (scf.d(), relaxed.p_ao(), &mut out.d_rel),
        ORIGIN,
        view.read(Mp2HessianResponseStep).field(),
        (&mut out.dipole_derivative, &mut out.polarizability),
    );
}
