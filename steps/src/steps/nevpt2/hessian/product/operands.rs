//! The operands `nevpt2_hessian_response`'s products share (the step's
//! doc, stage 4): the point and the coordinates' stacks ([`At`]), a QD
//! state's W, z^c and weight slot ([`Wz`]), what a product runs through
//! ([`Run`]) and the degenerate pairs' tenants ([`DegenerateTenants`]).

use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::Part;
use fb_mrpt::functional::Functional;
use fb_mrpt::nevpt2::hessian::Coordinates;
use fb_mrpt::nevpt2::hessian_tangents::Degenerate;
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;

use super::Pc;

/// What a product and the rotation rows are taken at.
///
/// One root's or a QD state's, beside W and its kept quantities.
pub(in crate::steps::nevpt2::hessian) struct At<'a> {
    pub(in crate::steps::nevpt2::hessian) f: &'a Functional,
    /// PC's floor, none under SC.
    pub(in crate::steps::nevpt2::hessian) pc: Option<Pc>,
    /// PC's degenerate records along the Cartesians.
    pub(in crate::steps::nevpt2::hessian) records: &'a [Degenerate],
    /// The coordinates.
    pub(in crate::steps::nevpt2::hessian) q: &'a Coordinates,
    /// Whether `[hessian] coordinates` is written, the rows brought back
    /// to Cartesians.
    pub(in crate::steps::nevpt2::hessian) keyed: bool,
    /// The Cartesians, `3 n_atom`: the side of a pair's blocks.
    pub(in crate::steps::nevpt2::hessian) x: usize,
    /// The point `(h_mo, b_mo)`.
    pub(in crate::steps::nevpt2::hessian) point_mo: (Part<'a, f64>, Part<'a, f64>),
    pub(in crate::steps::nevpt2::hessian) strings:
        (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    /// The roots' weights.
    pub(in crate::steps::nevpt2::hessian) weights: &'a [f64],
    /// The root, or every root of a QD state.
    pub(in crate::steps::nevpt2::hessian) vectors: Part<'a, f64>,
    /// The coordinates' stacks the product takes: ḣ, Ḃ and ċ (every
    /// root's of a QD state). Ḃ is empty where
    /// [`batches`](super::super::batches::batches) forms it a batch at a
    /// time, as in `rotating`.
    pub(in crate::steps::nevpt2::hessian) stacks: (Part<'a, f64>, Part<'a, f64>, Part<'a, f64>),
    /// The stacks the rotation takes: ḣ, Ḃ, κ and κ_nr.
    pub(in crate::steps::nevpt2::hessian) rotating:
        (Part<'a, f64>, Part<'a, f64>, Part<'a, f64>, Part<'a, f64>),
}

/// What a QD state's product is taken at beside [`At`].
#[derive(Clone, Copy)]
pub(in crate::steps::nevpt2::hessian) struct Wz<'a> {
    /// W^P, or a pair's W^PQ, `n × n`.
    pub(in crate::steps::nevpt2::hessian) w: &'a [f64],
    /// z^c on gpu0, the state's or the pair's.
    pub(in crate::steps::nevpt2::hessian) z: Part<'a, f64>,
    /// The coordinates' weight slot ẇ, `k × n` at `j n + r`; `None` at
    /// fixed weights.
    pub(in crate::steps::nevpt2::hessian) w_dot: Option<&'a [f64]>,
}

/// What a product runs through: the sigma and the step's layout's scratch.
pub(in crate::steps::nevpt2::hessian) struct Run<'s, 'g, 'h, D> {
    pub(in crate::steps::nevpt2::hessian) sigma: &'s mut Sigma<'g>,
    /// The walks' slabs.
    pub(in crate::steps::nevpt2::hessian) pool: &'s HeldPool,
    /// The host end.
    pub(in crate::steps::nevpt2::hessian) end: &'s mut Option<PinnedScratch<'h, f64>>,
    /// The host work.
    pub(in crate::steps::nevpt2::hessian) h_work: &'s mut [f64],
    /// The device scratch.
    pub(in crate::steps::nevpt2::hessian) work: &'s mut D,
}

impl<'g, 'h, D> Run<'_, 'g, 'h, D> {
    /// The same operands, borrowed for one more call.
    pub(in crate::steps::nevpt2::hessian) fn again(&mut self) -> Run<'_, 'g, 'h, D> {
        Run {
            sigma: &mut *self.sigma,
            pool: self.pool,
            end: &mut *self.end,
            h_work: &mut *self.h_work,
            work: &mut *self.work,
        }
    }
}

/// The degenerate pairs' tenants, carved.
pub(in crate::steps::nevpt2::hessian) struct DegenerateTenants<'s, 'l> {
    /// [`degenerate_scratch`](fb_mrpt::nevpt2::hessian::degenerate_scratch)'s
    /// device doubles.
    pub(in crate::steps::nevpt2::hessian) scratch: &'s mut DeviceScratch<'l, f64>,
    /// The solver's flag.
    pub(in crate::steps::nevpt2::hessian) info: &'s mut DeviceScratch<'l, i32>,
    /// The flag's host end.
    pub(in crate::steps::nevpt2::hessian) host_info: &'s mut Option<PinnedScratch<'l, i32>>,
}
