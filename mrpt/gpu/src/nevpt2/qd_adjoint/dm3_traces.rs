//! Traces dm3 into dm2 and dm1.

use fb_core::error_handling::Status;
use fb_core_gpu::device::{DeviceSliceMut, GpuResources, Part, part, split_at_mut};

use crate::functional::{DM1_TRACE, DM2_TRACE};
use crate::intermediates::einsum;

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
        DM2_TRACE,
        &[(dm3, &[a; 6][..])],
        Some(delta),
        per_electron,
        (&mut dm2, &[a; 4]),
        scratch,
    )?;
    gpu.stream().zero(&mut dm1)?;
    einsum(
        gpu,
        DM1_TRACE,
        &[(part(&dm2, 0, a.pow(4)), &[a; 4][..])],
        Some(delta),
        per_electron,
        (&mut dm1, &[a, a]),
        scratch,
    )
}

#[cfg(test)]
mod tests {
    use crate::nevpt2::adjoint::{BUILDS, Field};

    #[test]
    fn the_traces_are_the_builders() {
        let trace_spec = |out| {
            BUILDS
                .iter()
                .find(|b| b.out == out)
                .and_then(|b| b.terms.first())
                .map_or("", |t| t.spec)
        };
        assert_eq!(trace_spec(Field::Dm2), "pqrstt->pqrs");
        assert_eq!(trace_spec(Field::Dm1), "pqrr->pq");
    }
}
