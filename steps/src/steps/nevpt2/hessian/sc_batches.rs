//! `nevpt2_hessian_response`'s one-root SC product (the step's doc, stage
//! 4): [`sc_product`], every coordinate's [`sc_hessian_product`] through
//! [`batches`], a batch of directions at a time, then the coordinates that
//! break the symmetry taken again as each other's partners
//! ([`partnered`]), a direction and its partner a call, and SC's
//! conditioning refusal.

use std::ops::Range;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, PartMut, part, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_mrpt::nevpt2::hessian::{PartneredPairs, ScPoint, ScRun, Tangent, breaking_pairs};
use fb_mrpt::nevpt2::hessian_product::{product_len, sc_hessian_product};
use fb_mrpt::nevpt2::sc_hvp::EmptyReport;

use super::batches::{Batched, Directions, Loop, batches};
use super::product::{At, Run};
use super::refusals::{Rounding, rounding};
use super::tenants::BATCH;
use crate::steps::GPU0;

/// What SC's product hands the step: Σ ⟨t_i, product(t_j)⟩, `k × k`
/// column-major, (i, j) at `i + k j`, not symmetrized; how many pairs were
/// taken again as each other's partners and the largest accepted one's
/// defect, 0 when none; and the root's largest rounding bound
/// ([`rounding`]).
pub(super) struct ScTerms {
    pub(super) hvp: Vec<f64>,
    pub(super) pairs: usize,
    pub(super) defect: f64,
    pub(super) rounding: Vec<Rounding>,
}

/// The one-root SC product's batches.
struct ScBatches<'s> {
    at: &'s At<'s>,
    /// z^c on gpu0.
    z: Part<'s, f64>,
    /// Each coordinate's report, in turn.
    reports: Vec<EmptyReport>,
}

impl<D: DeviceSliceMut<f64>> Batched<D> for ScBatches<'_> {
    fn product(
        &mut self,
        held: &mut Held<'_>,
        _: Range<usize>,
        directions: &Directions<'_>,
        into: &mut PartMut<'_, f64>,
        run: Run<'_, '_, '_, D>,
    ) -> Status {
        let at = self.at;
        let none = part(&self.z, 0, 0);
        let got = sc_hessian_product(
            held.gpu(GPU0),
            at.f,
            at.point_mo,
            (run.sigma, at.strings),
            at.vectors,
            self.z,
            BATCH,
            (directions.h_dot, directions.b_dot, directions.c_dot),
            (none, none, none),
            (into, false),
            (run.end, run.h_work),
            run.work,
        )?;
        self.reports.extend(got.reports);
        Ok(())
    }

    /// None: a partnered pair's elements take no row against every Ḃ.
    fn columns(&mut self) -> Result<usize> {
        Ok(0)
    }

    fn column(
        &mut self,
        _: &mut Held<'_>,
        _: Range<usize>,
        _: &mut PartMut<'_, f64>,
        _: Run<'_, '_, '_, D>,
    ) -> Status {
        Ok(())
    }

    fn rows(&mut self, _: Range<usize>, _: &[f64]) {}
}

/// [`ScTerms`] over `at`'s k coordinates, through `on`'s batches, X(t)
/// filled on the way: SC's product at the point and the fixed multipliers
/// `z`, its pairing read, then the pairs that break the symmetry over
/// every batch's reports.
///
/// # Errors
/// [`batches`]' and [`sc_hessian_product`]'s; [`partnered`]'s (`Numerical`
/// naming every refused pair), then SC's conditioning refusal
/// ([`rounding`]).
///
/// # Panics
/// If a host end is not home: an earlier copy failed and took it.
pub(super) fn sc_product<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    at: &At<'_>,
    z: Part<'_, f64>,
    on: &mut Loop<'_, '_>,
    run: Run<'_, '_, '_, D>,
) -> Result<ScTerms> {
    let mut run = run;
    let mut products = ScBatches {
        at,
        z,
        reports: Vec::new(),
    };
    let _walks = batches(held, at, on, run.again(), &mut products)?;
    let mut hvp = on.pairing(held)?;
    let pairs = breaking_pairs(&products.reports);
    let defect = partnered(held, at, z, on, run, &pairs, &mut hvp)?;
    let rounding = rounding(products.reports.iter().map(std::slice::from_ref))?;
    Ok(ScTerms {
        hvp,
        pairs: pairs.len(),
        defect,
        rounding,
    })
}

/// The `pairs` taken again as each other's partners, their two elements of
/// `hvp` replaced; returns the largest accepted defect.
///
/// Each coordinate's Ḃ is formed anew in `on`'s slab, which holds as many
/// of them as it has room for before one product, two at the least, and
/// keeps each until its place is needed.
///
/// # Errors
/// [`PartneredPairs`]' and [`Loop::fitted`]'s.
fn partnered<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    at: &At<'_>,
    z: Part<'_, f64>,
    on: &mut Loop<'_, '_>,
    run: Run<'_, '_, '_, D>,
    pairs: &[(usize, usize)],
    hvp: &mut [f64],
) -> Result<f64> {
    let (k, m2, rd) = (at.q.k(), at.f.n_mo() * at.f.n_mo(), at.vectors.len());
    let bq = at.f.counts.aux * m2;
    let room = (on.slab.len() - product_len(at.f, rd)) / bq;
    let mut slots: Vec<Option<usize>> = Vec::from_iter((0..room.min(k)).map(|_| None));
    let point = ScPoint {
        f: at.f,
        h_mo: at.point_mo.0,
        b_mo: at.point_mo.1,
        vector: at.vectors,
        strings: at.strings,
        z,
        batch: BATCH,
    };
    let (mut taken, mut formed) = (PartneredPairs::default(), 0);
    for &(i, j) in pairs {
        let mut slot = [0; 2];
        for (slot, (c, other)) in slot.iter_mut().zip([(i, j), (j, i)]) {
            let (at_slot, held_there) = place(&mut slots, c, other);
            *slot = at_slot;
            if !held_there {
                on.fitted(held, at, c, at_slot, run.work)?;
                formed += 1;
            }
        }
        let (fitted, mut product) = split_at_mut(on.slab, slots.len() * bq);
        let tangent = |c: usize, slot: usize| Tangent {
            h_dot: part(&at.stacks.0, c * m2, m2),
            b_dot: part(&fitted, slot * bq, bq),
            c_dot: part(&at.stacks.2, c * rd, rd),
        };
        let mut through = ScRun {
            sigma: &mut *run.sigma,
            host: &mut *run.end,
            work: &mut *run.h_work,
            product: &mut product,
            scratch: &mut *run.work,
        };
        let tangents = [tangent(i, slot[0]), tangent(j, slot[1])];
        let gpu = held.gpu(GPU0);
        if let Some([ij, ji]) = taken.take(gpu, &point, [i, j], tangents, &mut through)? {
            (hvp[i + k * j], hvp[j + k * i]) = (ij, ji);
        }
    }
    if !pairs.is_empty() {
        log::info!(
            "nevpt2_hessian_response: {} partnered pairs, {formed} Ḃ formed anew for them in {} \
             places",
            pairs.len(),
            slots.len()
        );
    }
    taken.defect()
}

/// The place of the coordinate `c`'s Ḃ among `slots`, and whether it is
/// there: else an empty one, else one `other`, its partner, is not in,
/// which is `c`'s from here on.
fn place(slots: &mut [Option<usize>], c: usize, other: usize) -> (usize, bool) {
    if let Some(at) = slots.iter().position(|s| *s == Some(c)) {
        return (at, true);
    }
    let at = (slots.iter().position(Option::is_none))
        .or_else(|| slots.iter().position(|s| *s != Some(other)))
        .unwrap_or_default();
    slots[at] = Some(c);
    (at, false)
}
