//! What dynamic weights add to `casscf_hessian_response`'s CP solve
//! (`docs/casscf_hessian.md`, "Dynamic weights", its CP solve by
//! Woodbury): the operator is `A + G W′ Gᵀ`, and λ^x comes from the
//! fixed-weight λ₀^x by [`zvector::BlockTenants::solve`]'s [`Dynamic`]
//! path, over the roots' g_r and z_r = −Y_r that `casscf_response` solved
//! for the gradient's z and keeps ([`CasscfResponseOutput::roots`]):
//! nothing is solved twice. Then each root's g_s·λ^x, which at converged
//! CI is g_s·λ_o^x, since a root's energy depends on λ through its
//! orbital rows alone. In a module of its own beside the step, which would
//! pass its length's cap with it.
//!
//! [`zvector::BlockTenants::solve`]: fb_mcscf::zvector::BlockTenants::solve

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::zvector::Dynamic;

use crate::steps::GPU0;
use crate::steps::casscf::gradient::response::CasscfResponseOutput;

/// The Woodbury step's tenants of the step's scratch past the block
/// solve's: on gpu0 G, the roots' g_r over the pairs, and their z_o and
/// z_c as `casscf_response` lays them out; pinned, the uploads' host end.
pub(super) struct Spans {
    g: Span<f64>,
    z_o: Span<f64>,
    z_c: Span<f64>,
    h_io: Span<f64>,
}

/// [`Spans`] carved and filled: G and the roots' z on gpu0, ready for
/// [`Tenants::dynamic`].
pub(super) struct Tenants<'a> {
    weights: DynamicWeights,
    g: DeviceScratch<'a, f64>,
    z_o: DeviceScratch<'a, f64>,
    z_c: DeviceScratch<'a, f64>,
}

impl Spans {
    /// The tenants after what `device` and `pinned` hold, for `count`
    /// packed pairs and `roots` roots whose CI rows are `rows` (`nroots ·
    /// dim`) a column.
    pub(super) fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        (count, roots, rows): (usize, usize, usize),
    ) -> Spans {
        Spans {
            g: device.span(count * roots),
            z_o: device.span(count * roots),
            z_c: device.span(rows * roots),
            h_io: pinned.span(count.max(rows) * roots),
        }
    }

    /// The tenants carved from `scratch` on gpu0, `response`'s G and the
    /// roots' z_o and z_c uploaded into them, W′ to be taken of
    /// `weights`.
    ///
    /// # Errors
    /// An upload's failure.
    pub(super) fn carve<'a>(
        self,
        scratch: &'a Lease<'_>,
        held: &mut Held<'_>,
        response: &CasscfResponseOutput,
        weights: DynamicWeights,
    ) -> Result<Tenants<'a>> {
        let [z_o, z_c, _, g] = response.roots();
        let mut tenants = Tenants {
            weights,
            g: scratch.device(GPU0, self.g),
            z_o: scratch.device(GPU0, self.z_o),
            z_c: scratch.device(GPU0, self.z_c),
        };
        let mut host = scratch.pinned(GPU0, self.h_io);
        let uploads = [
            (&mut tenants.g, g),
            (&mut tenants.z_o, z_o),
            (&mut tenants.z_c, z_c),
        ];
        for (to, from) in uploads {
            host[..from.len()].copy_from_slice(from);
            host = turn_read!(held.gpu(GPU0).stream().upload(to, host)?)?;
        }
        Ok(tenants)
    }
}

impl Tenants<'_> {
    /// The block solve's [`Dynamic`] term: W′ at `energies`, G, and the
    /// roots' z, Θ every pair a root (`theta`, `casscf_response`'s).
    pub(super) fn dynamic<'d>(&'d self, energies: &'d [f64], theta: &'d [f64]) -> Dynamic<'d> {
        Dynamic {
            weights: (self.weights, energies),
            gradients: part(&self.g, 0, self.g.len()),
            z: (
                part(&self.z_o, 0, self.z_o.len()),
                part(&self.z_c, 0, self.z_c.len()),
                theta,
            ),
        }
    }
}

/// Each root's g_s·λ^x into `into` at `s + nroots x`, from the roots'
/// orbital gradients `g` and λ_o, `count` pairs a root and a column: the
/// orbital rows alone, since the CI rows of g_s vanish at converged CI.
pub(super) fn g_lambda(g: &[f64], lambda_o: &[f64], count: usize, into: &mut [f64]) {
    let roots = g.len() / count;
    for (at, e) in into.iter_mut().enumerate() {
        let (s, x) = (at % roots, at / roots);
        let (g, l) = (&g[s * count..][..count], &lambda_o[x * count..][..count]);
        *e = g.iter().zip(l).map(|(u, v)| u * v).sum();
    }
}
