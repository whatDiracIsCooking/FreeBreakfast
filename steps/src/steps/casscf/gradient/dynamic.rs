//! What dynamic weights add to `casscf_response` (`docs/casscf_gradient.md`,
//! "Dynamic weights"): one Z-vector a root at its own g_r, the
//! correction u ([`fb_mcscf::dynamic_response`]) and the mix v = e_I + u's
//! multipliers, Σ_s v_s of the roots', which `DfGradient<Casscf>` takes
//! with v as the fixed-weight Lagrangian's at the converged weights; of a
//! coupling u for b = g^(IJ) and one more solve at g^(IJ) + Σ_s u_s g_s,
//! the transition functional's plus Σ_s u_s E_s, in a module of its own
//! beside the step, which would pass its length's cap with it.

use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, OP_N, Part, PartMut, blas_extent, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::{dynamic_response, zvector};

use super::coupled;
use crate::steps::GPU0;

/// How `casscf_response` solves: the functional's one Z-vector
/// ([`zvector::Spans::new`]) or by the coupled solve
/// ([`coupled::Spans::new`]), or with dynamic weights one a root, the
/// correction and the mix ([`Spans::new`]).
pub(super) enum Solves {
    One(zvector::Spans),
    Coupled(Box<coupled::Spans>),
    Dynamic(Spans),
}

/// The system a solve reads: its right-hand sides and H's diagonal over
/// the pairs, the tolerance of each solve, the roots' energies and the
/// functional's root, and the CI the coupled solve reads, H₀'s sigma over
/// its strings and the roots on gpu0, side by side.
pub(super) struct System<'a> {
    pub(super) gradients: &'a Part<'a, f64>,
    pub(super) diagonal: &'a [f64],
    pub(super) tolerance: f64,
    pub(super) energies: &'a [f64],
    pub(super) root: usize,
    pub(super) sigma: &'a Sigma<'a>,
    pub(super) alpha: &'a DeviceStringSet<'a>,
    pub(super) beta: &'a DeviceStringSet<'a>,
    pub(super) vectors: &'a Part<'a, f64>,
}

/// Where one solve's multipliers go: z_o, z_c and Θ, and its true
/// residual and products.
pub(super) struct One<'a, 'b> {
    pub(super) z_o: &'a mut PartMut<'b, f64>,
    pub(super) z_c: &'a mut PartMut<'b, f64>,
    pub(super) theta: &'a mut [f64],
    pub(super) residual: &'a mut f64,
    pub(super) products: &'a mut usize,
}

/// Every root's solve kept on the host with dynamic weights, as
/// [`CasscfResponseOutput::roots`](super::files::CasscfResponseOutput::roots)
/// lays them out.
pub(super) struct Kept<'a> {
    pub(super) z_o: &'a mut [f64],
    pub(super) z_c: &'a mut [f64],
    pub(super) theta: &'a mut [f64],
    pub(super) gradients: &'a mut [f64],
}

impl<'a> Kept<'a> {
    /// The roots' z_o, z_c, Θ and g_r, in the `Output`'s order.
    pub(super) fn new([z_o, z_c, theta, gradients]: [&'a mut [f64]; 4]) -> Self {
        Self {
            z_o,
            z_c,
            theta,
            gradients,
        }
    }
}

/// Where a step's solves go: the multipliers z_o, z_c and Θ, the mix v
/// and every root's solve with dynamic weights, and each solve's true
/// residual and products.
pub(super) struct Into<'a, 'b> {
    pub(super) z_o: &'a mut PartMut<'b, f64>,
    pub(super) z_c: &'a mut PartMut<'b, f64>,
    pub(super) theta: &'a mut [f64],
    pub(super) v: &'a mut [f64],
    pub(super) kept: Kept<'a>,
    pub(super) residuals: &'a mut [f64],
    pub(super) products: &'a mut [usize],
}

impl Solves {
    /// The multipliers into `into`'s z_o, z_c and Θ, from `scratch`'s
    /// tenants on `relaxed` and `system`, each right-hand side to its
    /// tolerance: H̃'s probe column ([`zvector::Tenants::probe`]) then the
    /// one solve's, or with dynamic weights [`Spans::solve`]'s, which
    /// probes too, v into `into`'s; or by the coupled solve's
    /// ([`coupled::Spans::solve`]); each solve's true residual and
    /// products into `into`'s.
    ///
    /// # Errors
    /// The probe's `Divergence` for a saddle H̃, naming `p·Ap`;
    /// [`zvector::Tenants::solve`]'s, [`coupled::Spans::solve`]'s or
    /// [`Spans::solve`]'s.
    pub(super) fn solve(
        self,
        scratch: &Lease<'_>,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        system: &System<'_>,
        into: Into<'_, '_>,
    ) -> Status {
        match self {
            Self::Coupled(spans) => spans.solve(
                scratch,
                held,
                relaxed,
                system,
                One {
                    z_o: into.z_o,
                    z_c: into.z_c,
                    theta: into.theta,
                    residual: &mut into.residuals[0],
                    products: &mut into.products[0],
                },
            ),
            Self::Dynamic(spans) => spans.solve(scratch, held, relaxed, system, into),
            Self::One(spans) => {
                let mut tenants = spans.carve(scratch);
                tenants.probe(held, relaxed, system.diagonal, system.tolerance)?;
                let solved = tenants.solve(
                    held,
                    relaxed,
                    (system.gradients, system.diagonal),
                    system.tolerance,
                    (into.z_o, into.z_c),
                    into.theta,
                )?;
                (into.residuals[0], into.products[0]) = (solved.residual, solved.products);
                Ok(())
            }
        }
    }
}

/// The dynamic weights' tenants of `casscf_response`'s scratch past H̃'s:
/// [`dynamic_response::Spans`]' (the Z-vector's and the dots'), then the
/// roots' z_o, `n_pairs` a root, and z_c, `nroots · dim` a root, on gpu0
/// and their Θ, a rotation a pair of roots a root, and the reads of z_o,
/// z_c and G to the `Output`'s, pinned; of a coupling [`Coupling`]'s past
/// them.
pub(super) struct Spans {
    spans: dynamic_response::Spans,
    weights: DynamicWeights,
    z_o: Span<f64>,
    z_c: Span<f64>,
    h_theta: Span<f64>,
    h_roots: Span<f64>,
    coupling: Option<Box<Coupling>>,
}

/// A coupling's last solve's tenants: its Z-vector's
/// ([`zvector::Spans::new`]), its right-hand side g^(IJ) + G u over the
/// pairs, and u on gpu0 and pinned.
struct Coupling {
    zvector: zvector::Spans,
    b: Span<f64>,
    u: Span<f64>,
    h_u: Span<f64>,
}

impl Spans {
    /// The tenants after what `device` and `pinned` hold, for `count`
    /// packed pairs and `roots` roots of `block` (`nroots · dim`) each, at
    /// the weights `weights`, of a coupling where `coupling`.
    pub(super) fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        (count, weights, coupling): (usize, DynamicWeights, bool),
        (roots, block): (usize, usize),
    ) -> Self {
        Self {
            spans: dynamic_response::Spans::new(device, pinned, count, roots),
            weights,
            z_o: device.span(count * roots),
            z_c: device.span(block * roots),
            h_theta: pinned.span(roots * roots * roots.saturating_sub(1) / 2),
            h_roots: pinned.span(count.max(block) * roots),
            coupling: coupling.then(|| {
                Box::new(Coupling {
                    zvector: zvector::Spans::new(device, pinned, count, roots),
                    b: device.span(count),
                    u: device.span(roots),
                    h_u: pinned.span(roots),
                })
            }),
        }
    }

    /// Root I's multipliers with dynamic weights, from `scratch`'s
    /// tenants: every root's Z-vector on `relaxed` at its own g_r, the
    /// `count` from `r count` of `system`'s gradients, each to its
    /// tolerance; u at the weights' W′ at its energies for b = g_I;
    /// `into`'s v = e_I + u; and the mix's z_o, z_c and Θ into `into`'s,
    /// each root's true residual and products into its reports. Every
    /// root's z_o, z_c, Θ and g_r are read into its `kept`. Of a
    /// coupling, b = g^(IJ), the column past the roots', v = u, and the
    /// multipliers one more solve's at g^(IJ) + Σ_s u_s g_s, its report
    /// past the roots'.
    ///
    /// # Errors
    /// [`dynamic_response::Tenants::solve`]'s, `correction`'s (`Numerical`
    /// naming β for a singular system), the reads' and `mix`'s; of a
    /// coupling an enqueue's or the upload's failure, and the last solve's.
    pub(super) fn solve(
        self,
        scratch: &Lease<'_>,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        system: &System<'_>,
        into: Into<'_, '_>,
    ) -> Status {
        let System {
            gradients,
            diagonal,
            tolerance,
            energies,
            root,
            ..
        } = *system;
        let Into {
            z_o: o,
            z_c: c,
            theta: t,
            v,
            kept,
            residuals,
            products,
        } = into;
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
            (residuals[r], products[r]) = (solved.residual, solved.products);
        }
        let Kept {
            z_o: k_o,
            z_c: k_c,
            theta: k_theta,
            gradients: k_g,
        } = kept;
        let mut host = scratch.pinned(GPU0, self.h_roots);
        let reads = [
            (k_o, part(&z_o, 0, z_o.len())),
            (k_c, part(&z_c, 0, z_c.len())),
            (k_g, part(gradients, 0, count * roots)),
        ];
        for (to, from) in reads {
            host = turn_read!(held.gpu(GPU0).stream().download(host, &from)?)?;
            to.copy_from_slice(&host[..to.len()]);
        }
        k_theta.copy_from_slice(&theta[..]);
        let b = if self.coupling.is_some() { roots } else { root };
        let u = tenants.correction(
            held,
            (self.weights, energies),
            (gradients, &z_o),
            &part(gradients, b * count, count),
        )?;
        v.copy_from_slice(&u);
        // The Hessian's control with the corrections off: u = 0, v = e_I.
        if crate::steps::casscf::hessian::corrections_off() {
            v.fill(0.0);
        }
        if let Some(coupling) = self.coupling {
            return coupling.solve(
                scratch,
                held,
                relaxed,
                system,
                v,
                One {
                    z_o: o,
                    z_c: c,
                    theta: t,
                    residual: &mut residuals[roots],
                    products: &mut products[roots],
                },
            );
        }
        v[root] += 1.0;
        let all = (part(&z_o, 0, z_o.len()), part(&z_c, 0, z_c.len()));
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

impl Coupling {
    /// The coupling's multipliers into `into`'s z_o, z_c and Θ: one
    /// Z-vector on `relaxed`, from `scratch`'s tenants, at g^(IJ) + G u,
    /// G the roots' columns of `system`'s gradients and g^(IJ) the one
    /// past them, u `u`, to its tolerance; its true residual and products
    /// into `into`'s. By linearity it is z^(IJ) + Σ_s u_s z_s, the
    /// per-root solves' combined.
    ///
    /// # Errors
    /// An enqueue's or the upload's failure, and
    /// [`zvector::Tenants::solve`]'s.
    fn solve(
        self,
        scratch: &Lease<'_>,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        system: &System<'_>,
        u: &[f64],
        into: One<'_, '_>,
    ) -> Status {
        let (gradients, diagonal) = (system.gradients, system.diagonal);
        let (roots, count) = (u.len(), self.b.len());
        let (mut b, mut u_device) = (scratch.device(GPU0, self.b), scratch.device(GPU0, self.u));
        let mut h_u = scratch.pinned(GPU0, self.h_u);
        h_u.copy_from_slice(u);
        let gpu = held.gpu(GPU0);
        turn_read!(gpu.stream().upload(&mut u_device, h_u)?)?;
        gpu.stream()
            .copy_device(&mut b, &part(gradients, roots * count, count))?;
        let (ni, ri) = (blas_extent("count", count)?, blas_extent("roots", roots)?);
        gpu.gemv(
            OP_N,
            ni,
            ri,
            1.0,
            &part(gradients, 0, count * roots),
            ni,
            &u_device,
            1.0,
            &mut b,
        )?;
        let solved = (self.zvector.carve(scratch)).solve(
            held,
            relaxed,
            (&part(&b, 0, count), diagonal),
            system.tolerance,
            (into.z_o, into.z_c),
            into.theta,
        )?;
        (*into.residual, *into.products) = (solved.residual, solved.products);
        Ok(())
    }
}
