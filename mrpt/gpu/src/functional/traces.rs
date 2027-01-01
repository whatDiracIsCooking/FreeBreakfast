//! Runs dm1 and dm2, dm3's traces, backwards onto its bar.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{DeviceSliceMut, GpuResources, Part, part};

use crate::intermediates::adjoint::{einsum_adjoint, einsum_adjoint_scratch};

/// dm2 as dm3's trace, over δ and `/ N`.
pub(crate) const DM2_TRACE: &str = "pqrstt->pqrs";
/// dm1 as dm2's trace, over δ and `/ N`.
pub(crate) const DM1_TRACE: &str = "pqrr->pq";

/// The traces backwards: `dm2_bar += ∂⟨dm1_bar, dm1⟩/∂dm2`, then `dm3_bar
/// += ∂⟨dm2_bar, dm2⟩/∂dm3`, each over the forward's operand.
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
pub(crate) fn traces_adjoint(
    gpu: &GpuResources,
    (a, per_electron): (usize, f64),
    delta: Part<'_, f64>,
    (dm2, dm3): (Part<'_, f64>, Part<'_, f64>),
    dm1_bar: Part<'_, f64>,
    dm2_bar: &mut impl DeviceSliceMut<f64>,
    dm3_bar: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    einsum_adjoint(
        gpu,
        DM1_TRACE,
        &[(dm2, &[a; 4][..])],
        0,
        dm2_bar,
        (dm1_bar, &[a, a]),
        delta,
        per_electron,
        scratch,
    )?;
    einsum_adjoint(
        gpu,
        DM2_TRACE,
        &[(dm3, &[a; 6][..])],
        0,
        dm3_bar,
        (part(dm2_bar, 0, a.pow(4)), &[a; 4]),
        delta,
        per_electron,
        scratch,
    )
}

/// The doubles of scratch the two traces' adjoints take.
pub(crate) fn trace_scratch(a: usize) -> Result<usize> {
    let dm1 = einsum_adjoint_scratch(DM1_TRACE, &[&[a; 4]], 0, &[a, a])?;
    let dm2 = einsum_adjoint_scratch(DM2_TRACE, &[&[a; 6]], 0, &[a; 4])?;
    Ok(dm1.max(dm2))
}
