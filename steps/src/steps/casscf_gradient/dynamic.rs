//! What dynamic weights add to `casscf_response` (`docs/casscf_gradient.md`,
//! "Dynamic weights"): one Z-vector a root at its own g_r, the
//! correction u ([`fb_mcscf::dynamic_response`]) and the mix v = e_I + u's
//! multipliers, Σ_s v_s of the roots', which `casscf_df_gradient` takes
//! with v as the fixed-weight Lagrangian's at the converged weights, in a
//! module of its own beside the step, which would pass its length's cap
//! with it.

use fb_core::error_handling::Status;
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_mcscf::dynamic_response;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector;

use crate::steps::GPU0;

/// How `casscf_response` solves: the functional's one Z-vector
/// ([`zvector::Spans::new`]), or with dynamic weights one a root, the
/// correction and the mix ([`Spans::new`]).
pub(super) enum Solves {
    One(zvector::Spans),
    Dynamic(Spans),
}

/// Where a solve's multipliers go: z_o, z_c and Θ, and v.
type Into<'a, 'b> = (
    (
        &'a mut PartMut<'b, f64>,
        &'a mut PartMut<'b, f64>,
        &'a mut [f64],
    ),
    &'a mut [f64],
);

impl Solves {
    /// The multipliers into `into`'s z_o, z_c and Θ, from `scratch`'s
    /// tenants on `relaxed`, the right-hand sides `gradients` (H's diagonal
    /// `diagonal`) each to `tolerance`: the one solve's, or with dynamic
    /// weights [`Spans::solve`]'s at `energies` and root `root`, v into
    /// `into`'s; each solve's true residual and products into `reports`'.
    ///
    /// # Errors
    /// [`zvector::Tenants::solve`]'s, or [`Spans::solve`]'s.
    #[allow(
        clippy::too_many_arguments,
        reason = "the system, the weights, the root and the two results"
    )]
    pub(super) fn solve(
        self,
        scratch: &Lease<'_>,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        ((gradients, diagonal), tolerance): ((&Part<'_, f64>, &[f64]), f64),
        (energies, root): (&[f64], usize),
        into: Into<'_, '_>,
        reports: (&mut [f64], &mut [usize]),
    ) -> Status {
        match self {
            Solves::Dynamic(spans) => spans.solve(
                scratch,
                held,
                relaxed,
                (gradients, diagonal),
                tolerance,
                (energies, root),
                into,
                reports,
            ),
            Solves::One(spans) => {
                let ((z_o, z_c, theta), _) = into;
                let solved = (spans.carve(scratch)).solve(
                    held,
                    relaxed,
                    (gradients, diagonal),
                    tolerance,
                    (z_o, z_c),
                    theta,
                )?;
                (reports.0[0], reports.1[0]) = (solved.residual, solved.products);
                Ok(())
            }
        }
    }
}

/// The dynamic weights' tenants of `casscf_response`'s scratch past H̃'s:
/// [`dynamic_response::Spans`]' (the Z-vector's and the dots'), then the
/// roots' z_o, `n_pairs` a root, and z_c, `nroots · dim` a root, on gpu0
/// and their Θ, a rotation a pair of roots a root, pinned.
pub(super) struct Spans {
    spans: dynamic_response::Spans,
    weights: DynamicWeights,
    z_o: Span<f64>,
    z_c: Span<f64>,
    h_theta: Span<f64>,
}

impl Spans {
    /// The tenants after what `device` and `pinned` hold, for `count`
    /// packed pairs and `roots` roots of `block` (`nroots · dim`) each, at
    /// the weights `weights`.
    pub(super) fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        (count, weights): (usize, DynamicWeights),
        (roots, block): (usize, usize),
    ) -> Spans {
        Spans {
            spans: dynamic_response::Spans::new(device, pinned, count, roots),
            weights,
            z_o: device.span(count * roots),
            z_c: device.span(block * roots),
            h_theta: pinned.span(roots * roots * roots.saturating_sub(1) / 2),
        }
    }

    /// Root I's multipliers with dynamic weights, from `scratch`'s
    /// tenants: every root's Z-vector on `relaxed` at its own g_r, the
    /// `count` from `r count` of `gradients` (H's diagonal over the pairs
    /// `diagonal`), each to `tolerance`; u at the weights' W′ at `energies`
    /// for b = g_I; `v` = e_I + u; and the mix's z_o, z_c and Θ into
    /// `into`'s, each root's true residual and products into `reports`'.
    ///
    /// # Errors
    /// [`dynamic_response::Tenants::solve`]'s, `correction`'s (`Numerical`
    /// naming β for a singular system) and `mix`'s.
    #[allow(
        clippy::too_many_arguments,
        reason = "the system, the weights, the root and the three results"
    )]
    pub(super) fn solve(
        self,
        scratch: &Lease<'_>,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        (gradients, diagonal): (&Part<'_, f64>, &[f64]),
        tolerance: f64,
        (energies, root): (&[f64], usize),
        (into, v): Into<'_, '_>,
        reports: (&mut [f64], &mut [usize]),
    ) -> Status {
        let roots = v.len();
        let count = self.z_o.len() / roots;
        let mut tenants = self.spans.carve(scratch);
        let (mut z_o, mut z_c) = (
            scratch.device(GPU0, self.z_o),
            scratch.device(GPU0, self.z_c),
        );
        let mut theta = scratch.pinned(GPU0, self.h_theta);
        let solved = tenants.solve(
            held,
            relaxed,
            (gradients, diagonal),
            tolerance,
            (&mut z_o, &mut z_c),
            &mut theta[..],
        )?;
        for (r, solved) in solved.iter().enumerate() {
            (reports.0[r], reports.1[r]) = (solved.residual, solved.products);
        }
        let u = tenants.correction(
            held,
            (self.weights, energies),
            (gradients, &z_o),
            &part(gradients, root * count, count),
        )?;
        v.copy_from_slice(&u);
        v[root] += 1.0;
        let all = (part(&z_o, 0, z_o.len()), part(&z_c, 0, z_c.len()));
        let (o, c, t) = into;
        tenants.mix(
            held,
            v,
            (all.0, all.1, &theta[..]),
            (
                &mut part_mut(o, 0, count),
                &mut part_mut(c, 0, z_c.len() / roots),
                t,
            ),
        )
    }
}
