//! What the derivative pass takes of [`Nevpt2ResponseOutput`], one
//! [`PassAdjoint`] a functional.

use fb_core_gpu::budget::DeviceBuf;
use fb_core_gpu::device::{DeviceSlice, part};

use super::output::Nevpt2ResponseOutput;
use crate::steps::casscf::gradient::shared::PassAdjoint;

impl Nevpt2ResponseOutput {
    /// The functionals the derivative pass is taken at, in its order: each
    /// of `[gradient] roots`' states', none of a coupling alone, then a
    /// coupling's h_PQ's.
    pub(in crate::steps) fn passes(&self) -> Vec<PassAdjoint<'_>> {
        let states = match (&self.coupling, self.z_o.is_empty()) {
            (Some(_), true) => 0,
            _ => self.report.len(),
        };
        let one = |z: &DeviceBuf<f64>| z.len() / self.report.len();
        let (o, c) = (one(&self.z_o), one(&self.z_c));
        let mut passes: Vec<_> = (0..states)
            .map(|k| PassAdjoint {
                mix: self.mix(k),
                pairs: self.pairs(k),
                z: (part(&self.z_o, k * o, o), part(&self.z_c, k * c, c)),
                theta: self.theta(k),
                extra: self.adjoint(k),
            })
            .collect();
        passes.extend(self.coupling.as_ref().map(|q| {
            let h = &q.h_pq;
            PassAdjoint {
                mix: &h.mix,
                pairs: Some(&h.pairs),
                z: (part(&h.z_o, 0, h.z_o.len()), part(&h.z_c, 0, h.z_c.len())),
                theta: &h.theta,
                extra: h.adjoint(),
            }
        }));
        passes
    }
}
