//! The coordinates' Ḃ = W + O(B, T) in [`Loop`]'s slab: a batch's from
//! the W its last walk left there ([`Loop::form`]), and one coordinate's
//! anew ([`Loop::fitted`]).

use std::ops::Range;

use fb_core::error_handling::Status;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_mrpt::nevpt2::hessian::{WRows, WRun, rotation_x, w_pass};
use fb_mrpt::nevpt2::hessian_tangents::one_index;

use super::Loop;
use crate::steps::GPU0;
use crate::steps::nevpt2::hessian::product::At;
use crate::steps::nevpt2::hessian::tenants::down_into;

impl Loop<'_, '_> {
    /// Ḃ of the coordinate `i` into the slab's `slot`, a Ḃ each from its
    /// head, W_i by a walk of the atoms its row of Q weighs, which pairs
    /// nothing. It is for a product past
    /// [`batches`](super::batches), which leaves the slab free.
    pub(in crate::steps::nevpt2::hessian) fn fitted<D: DeviceSliceMut<f64>>(
        &mut self,
        held: &mut Held<'_>,
        at: &At<'_>,
        i: usize,
        slot: usize,
        work: &mut D,
    ) -> Status {
        let bq = self.lambda.len();
        let [h, tau, w] = self.run;
        let _runs = w_pass(
            held,
            self.walk,
            &self.source,
            WRows {
                lambda: part(&self.lambda, 0, 0),
                pairing: &mut part_mut(self.paired, 0, 0),
                scratch: &mut part_mut(work, 0, 0),
            },
            i..i + 1,
            &mut part_mut(self.slab, slot * bq, bq),
            WRun { h, tau, w },
        )?;
        self.transformed(held, at, i, slot, work)
    }

    /// Ḃ_i = W_i + O(B, T_i) in place of the W_i in the slab's `slot`.
    fn transformed<D: DeviceSliceMut<f64>>(
        &mut self,
        held: &mut Held<'_>,
        at: &At<'_>,
        i: usize,
        slot: usize,
        work: &mut D,
    ) -> Status {
        let (m2, bq, (h_mo, b_mo)) = (self.h_bar.len(), self.lambda.len(), at.point_mo);
        one_index(
            held.gpu(GPU0),
            at.f,
            h_mo,
            b_mo,
            &part(&self.t, i * m2, m2),
            // h's half is in ḣ already: a sink here.
            &mut part_mut(work, 0, m2),
            &mut part_mut(self.slab, slot * bq, bq),
        )
    }

    /// Ḃ of `batch` from its W at the slab's head, in place, down into the
    /// kept stack where there is one, and the batch's X(t).
    pub(super) fn form<D: DeviceSliceMut<f64>>(
        &mut self,
        held: &mut Held<'_>,
        at: &At<'_>,
        batch: Range<usize>,
        work: &mut D,
    ) -> Status {
        let m2 = at.f.n_mo() * at.f.n_mo();
        let bq = at.f.counts.aux * m2;
        for (slot, i) in batch.clone().enumerate() {
            self.transformed(held, at, i, slot, work)?;
        }
        let (first, b) = (batch.start, batch.len());
        rotation_x(
            held.gpu(GPU0),
            at.f,
            self.h_bar,
            self.lambda,
            part(&at.stacks.0, first * m2, b * m2),
            part(&*self.slab, 0, b * bq),
            &mut part_mut(self.x_t, first * m2, b * m2),
        )?;
        if let Some(kept) = &mut self.kept {
            let into = &mut kept[first * bq..batch.end * bq];
            down_into(held, self.io, &*self.slab, into)?;
        }
        Ok(())
    }
}
