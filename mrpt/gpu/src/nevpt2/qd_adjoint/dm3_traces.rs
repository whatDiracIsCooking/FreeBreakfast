//! Traces dm3 into dm2 and dm1, forwards and backwards.

use fb_core::error_handling::Status;
use fb_core_gpu::device::{DeviceSliceMut, GpuResources, Part, part, split_at_mut};

use super::super::sc_adjoint::einsum_adjoint;
use super::adjoint::{BUILDS, Field};
use crate::intermediates::einsum;

/// The trace build's string whose output is `out`, dm2's or dm1's.
pub(super) fn trace_spec(out: Field) -> &'static str {
    BUILDS
        .iter()
        .find(|b| b.out == out)
        .and_then(|b| b.terms.first())
        .map_or("", |t| t.spec)
}

/// dm2 and dm1, dm3's traces `/ N`, into `dm12`'s head (`a²`, dm1) and
/// tail (`a⁴`, dm2), over δ.
pub(in crate::nevpt2) fn traces(
    gpu: &GpuResources,
    (a, per_electron): (usize, f64),
    delta: Part<'_, f64>,
    dm3: Part<'_, f64>,
    dm12: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let (mut dm1, mut dm2) = split_at_mut(dm12, a * a);
    gpu.stream().zero(&mut dm2)?;
    einsum(
        gpu,
        trace_spec(Field::Dm2),
        &[(dm3, &[a; 6][..])],
        Some(delta),
        per_electron,
        (&mut dm2, &[a; 4]),
        scratch,
    )?;
    gpu.stream().zero(&mut dm1)?;
    einsum(
        gpu,
        trace_spec(Field::Dm1),
        &[(part(&dm2, 0, a.pow(4)), &[a; 4][..])],
        Some(delta),
        per_electron,
        (&mut dm1, &[a, a]),
        scratch,
    )
}

/// The traces backwards: `dm2_bar += ∂⟨dm1_bar, dm1⟩/∂dm2`, then `dm3_bar
/// += ∂⟨dm2_bar, dm2⟩/∂dm3`, each over the forward's operand.
#[expect(
    clippy::too_many_arguments,
    reason = "the sizes, δ, the two operands and the three bars"
)]
pub(in crate::nevpt2) fn traces_adjoint(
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
        trace_spec(Field::Dm1),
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
        trace_spec(Field::Dm2),
        &[(dm3, &[a; 6][..])],
        0,
        dm3_bar,
        (part(dm2_bar, 0, a.pow(4)), &[a; 4]),
        delta,
        per_electron,
        scratch,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_traces_are_the_builders() {
        assert_eq!(trace_spec(Field::Dm2), "pqrstt->pqrs");
        assert_eq!(trace_spec(Field::Dm1), "pqrr->pq");
    }
}
