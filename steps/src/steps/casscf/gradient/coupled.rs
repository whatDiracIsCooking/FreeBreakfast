//! `casscf_response`'s Z-vector by the coupled solve, `[casscf]
//! response_solve = "coupled"` ([`fb_mcscf::coupled`];
//! `docs/casscf_gradient.md`, "The state-averaged Lagrangian"): its one
//! column at the orbital right-hand side, the CI rows zero (the averaged
//! energy is stationary in the CI), diag(H₀) its CI rows' preconditioner,
//! in a module of its own beside the step.

use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::{Part, PartMut, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_mcscf::coupled;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::Lambda;

use crate::steps::GPU0;

/// The coupled solve's tenants of `casscf_response`'s scratch past H̃'s:
/// [`coupled::Spans::new`]'s at one column, diag(H₀) on gpu0, and pinned
/// its host end, the right-hand side's two halves and λ's.
pub(super) struct Spans {
    solve: coupled::Spans,
    h0: Span<f64>,
    h_h0: Span<f64>,
    h_b: [Span<f64>; 2],
    h_lambda: [Span<f64>; 2],
}

impl Spans {
    /// The tenants after what `device` and `pinned` hold, for `count`
    /// packed pairs and `roots` roots of `dim` determinants each.
    pub(super) fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        (count, roots, dim): (usize, usize, usize),
    ) -> Spans {
        Spans {
            solve: coupled::Spans::new(device, pinned, (count, roots, dim), 1),
            h0: device.span(dim),
            h_h0: pinned.span(dim),
            h_b: [count, roots * dim].map(|len| pinned.span(len)),
            h_lambda: [count, roots * dim].map(|len| pinned.span(len)),
        }
    }

    /// The multipliers into `z_o` and `z_c` from `scratch`'s tenants, on
    /// `relaxed` at `gradients`' one column (H's diagonal `diagonal`) to
    /// `tolerance`, at the roots `roots` (on gpu0, side by side) and `energies`,
    /// diag(H₀) from H₀'s `sigma` over its strings `alpha` and `beta`; Θ zero, the weights equal
    /// (setup's refusal); its unreduced residual and coupled products into
    /// `report`'s.
    ///
    /// # Errors
    /// The diagonal's launch, a copy's or a read's failure, and
    /// [`coupled::Tenants::solve`]'s.
    #[expect(
        clippy::too_many_arguments,
        reason = "the system, the roots and the two results"
    )]
    #[expect(clippy::type_complexity, reason = "the CI the coupled solve reads")]
    pub(super) fn solve(
        self,
        scratch: &Lease<'_>,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        ((gradients, diagonal), tolerance): ((&Part<'_, f64>, &[f64]), f64),
        (energies, (sigma, (alpha, beta), roots)): (
            &[f64],
            (
                &Sigma<'_>,
                (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
                &Part<'_, f64>,
            ),
        ),
        (z_o, z_c, theta): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>, &mut [f64]),
        report: (&mut f64, &mut usize),
    ) -> Status {
        let (count, dim) = (self.h_lambda[0].len(), self.h0.len());
        let mut h0 = scratch.device(GPU0, self.h0);
        let [h_o, h_c] = self.h_b.map(|span| scratch.pinned(GPU0, span));
        let [mut l_o, mut l_c] = self.h_lambda.map(|span| scratch.pinned(GPU0, span));
        let gpu = held.gpu(GPU0);
        sigma.diagonal(gpu, alpha, beta, &mut h0)?;
        let h_h0 = turn_read!(
            (gpu.stream()).download(scratch.pinned(GPU0, self.h_h0), &part(&h0, 0, dim))?
        )?;
        let b_o = turn_read!(gpu.stream().download(h_o, &part(gradients, 0, count))?)?;
        let mut b_c = h_c;
        b_c.fill(0.0);
        let (mut products, mut residuals) = ([0], [0.0]);
        (self.solve.carve(scratch)).solve(
            held,
            relaxed,
            (&b_o[..], &b_c[..]),
            (roots, energies),
            (diagonal, &h_h0[..]),
            &[tolerance],
            &mut Lambda {
                orbital: &mut l_o[..],
                ci: &mut l_c[..],
                theta: &mut [],
                products: &mut products,
                residuals: &mut residuals,
            },
        )?;
        let stream = held.gpu(GPU0).stream();
        turn_read!(stream.upload(z_o, l_o)?)?;
        turn_read!(stream.upload(z_c, l_c)?)?;
        theta.fill(0.0);
        (*report.0, *report.1) = (residuals[0], products[0]);
        Ok(())
    }
}
