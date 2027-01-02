//! `nevpt2_hessian_response`'s product a batch of directions at a time
//! (the step's doc, stage 4; `docs/nevpt2_hessian.md`, "What it holds"),
//! with no stack of every coordinate's Ḃ: [`batches`], whatever the
//! contraction, over a product ([`Batched`]) and the tenants its walks run
//! through ([`Loop`]).
//!
//! T_i = τ_i + κ_i splits Ḃ_i = W_i + O(B, T_i), so a batch's Ḃ_J is
//! formed from its W_J in place, and every row against Ḃ is one against W
//! and one against T:
//!
//! ```text
//! ⟨Ḃ_i, Λ̇_j⟩ = ⟨W_i, Λ̇_j⟩ + ⟨T_i, O*_B(Λ̇_j)⟩
//! ```
//!
//! One walk of W^x ([`w_pass`]) gives both ⟨W_i, Λ̇_J⟩ over every i and
//! the next batch's W, the first batch's being the tangents' own walk's.
//! Columns of Λ̇ past the directions' ([`Batched::columns`]) ride in the
//! last batch's walk, where the slab has their places.

use std::ops::Range;

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, OP_N, OP_T, Part, PartMut, blas_extent, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_mcscf::derivative;
use fb_mrpt::functional::Functional;
use fb_mrpt::nevpt2::hessian::{WRows, WRun, WSource, rotation_x, w_pass, w_pass_scratch};
use fb_mrpt::nevpt2::hessian_product::product_len;
use fb_mrpt::nevpt2::hessian_tangents::{one_index, one_index_adjoint};

use super::product::{At, Pc, Run};
use super::tenants::{RUN, down, down_into};
use crate::steps::GPU0;

/// Whether the product goes by [`batches`], with no stack of every
/// coordinate's Ḃ: one root's PC, which has no partners.
pub(super) fn batched(pc: Option<Pc>, quasi: bool) -> bool {
    pc.is_some() && !quasi
}

/// The doubles a direction of a batch takes of [`Loop`]'s `slab`: its Ḃ,
/// then its product, over `n_det` determinants (every root's).
pub(super) fn slab_len(f: &Functional, n_det: usize) -> usize {
    f.counts.aux * f.n_mo() * f.n_mo() + product_len(f, n_det)
}

/// The doubles [`batches`] takes of the device scratch at batches of
/// `width`, beside its products': a coordinate's O*_B, or a walk's rows
/// over a batch and as many columns past it.
pub(super) fn loop_scratch(f: &Functional, width: usize) -> usize {
    (f.n_mo() * f.n_mo()).max(w_pass_scratch(RUN, 2 * width))
}

/// A batch's directions on gpu0, `n_mo²`, `n_aux n_mo²` and the roots'
/// determinants each.
pub(super) struct Directions<'a> {
    pub(super) h_dot: Part<'a, f64>,
    pub(super) b_dot: Part<'a, f64>,
    pub(super) c_dot: Part<'a, f64>,
}

/// What [`batches`] takes of a contraction.
pub(super) trait Batched<D> {
    /// The product along the coordinates `batch`, whose `directions` they
    /// are, into `into`: [`product_len`] each, field by field (every ḣ̄,
    /// then every Λ̇, symmetric in its orbital pair, then every ẏ).
    fn product(
        &mut self,
        held: &mut Held<'_>,
        batch: Range<usize>,
        directions: &Directions<'_>,
        into: &mut PartMut<'_, f64>,
        run: Run<'_, '_, '_, D>,
    ) -> Status;

    /// The columns of Λ̇ past the directions' whose rows it takes, asked
    /// once every batch's product is in: where what those found is
    /// refused.
    fn columns(&mut self) -> Result<usize>;

    /// Λ̇ of its own `columns` into `into`, `n_aux n_mo²` each and
    /// symmetric in its orbital pair.
    fn column(
        &mut self,
        held: &mut Held<'_>,
        columns: Range<usize>,
        into: &mut PartMut<'_, f64>,
        run: Run<'_, '_, '_, D>,
    ) -> Status;

    /// ⟨Ḃ_i, Λ̇_c⟩ of its own `columns`, `i + k c` over them.
    fn rows(&mut self, columns: Range<usize>, rows: &[f64]);
}

/// What [`batches`] reads past the product's [`At`], and the tenants it
/// runs through.
pub(super) struct Loop<'s, 'a> {
    /// The directions a batch takes.
    pub(super) width: usize,
    /// What W^x is walked at.
    pub(super) source: WSource<'s>,
    /// Every coordinate's T = τ + κ, `n_mo²` each.
    pub(super) t: Part<'s, f64>,
    /// The rotation terms' adjoint h̄ on gpu0.
    pub(super) h_bar: Part<'s, f64>,
    /// The rotation terms' adjoint Λ on gpu0.
    pub(super) lambda: Part<'s, f64>,
    /// [`slab_len`] a direction of a batch: a batch's Ḃ, the first's W
    /// coming in, then its products.
    pub(super) slab: &'s mut DeviceScratch<'a, f64>,
    /// Every coordinate's column and a batch's width of them past it, k
    /// rows each.
    pub(super) paired: &'s mut DeviceScratch<'a, f64>,
    /// The coordinates' X(t) at the adjoint, filled.
    pub(super) x_t: &'s mut DeviceScratch<'a, f64>,
    /// A run's h^x, τ^x and W^x.
    pub(super) run: &'s mut [DeviceScratch<'a, f64>; 3],
    pub(super) walk: &'s mut derivative::Tenants<'a>,
    /// The copies' host end.
    pub(super) io: &'s mut Option<PinnedScratch<'a, f64>>,
    /// Where the `Output` keeps every coordinate's Ḃ.
    pub(super) kept: Option<&'s mut [f64]>,
}

/// Σ ⟨t_i, product(t_j)⟩ over every coordinate, `k × k` column-major at
/// `on.paired`'s head, and X(t) into `on.x_t`, `on.width` directions at a
/// time; returns how many walks of W^x it took past the tangents' own.
///
/// For a batch J: Ḃ_J = W_J + O(B, T_J) in the slab, kept where the
/// `Output` keeps it, X(t_J) by [`rotation_x`], `products`' product along
/// J, and column J = ⟨ḣ, ḣ̄_J⟩ + ⟨ċ, ẏ_J⟩ + ⟨T, O*_B(Λ̇_J)⟩ + ⟨W, Λ̇_J⟩, the
/// last by the walk that leaves W of the batch after J in the slab. Then
/// `products`' own columns, a width of them in the last batch's walk and
/// each further width in a walk of its own.
///
/// It logs the batches and the walks at `info`, and a width of one over
/// several coordinates at `warn`.
///
/// # Errors
/// `products`', a walk's, a copy's or a gemm's failure; `Unsupported` past
/// the BLAS's 32-bit dispatch.
///
/// # Panics
/// If a host end is not home: an earlier copy failed and took it.
#[debug_requires(le!(1, on.width), "a batch takes a direction at the least")]
#[debug_requires(
    le!(on.width * slab_len(at.f, at.vectors.len()), on.slab.len()),
    "the slab holds a batch's Ḃ and products"
)]
#[debug_requires(eq!(on.t.len(), at.stacks.0.len()), "T is every coordinate's")]
pub(super) fn batches<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    at: &At<'_>,
    on: &mut Loop<'_, '_>,
    run: Run<'_, '_, '_, D>,
    products: &mut impl Batched<D>,
) -> Result<usize> {
    let mut run = run;
    let (width, m2) = (on.width, at.f.n_mo() * at.f.n_mo());
    let (bq, rd, k) = (
        at.f.counts.aux * m2,
        at.vectors.len(),
        at.stacks.0.len() / m2,
    );
    let (mut walks, mut count, mut last) = (0, 0, 0..0);
    for batch in chunk_ranges(0..k, width) {
        let (first, b) = (batch.start, batch.len());
        on.form(held, at, batch.clone(), run.work)?;
        let (b_dot, mut into) = split_at_mut(on.slab, width * bq);
        let directions = Directions {
            h_dot: part(&at.stacks.0, first * m2, b * m2),
            b_dot: part(&b_dot, 0, b * bq),
            c_dot: part(&at.stacks.2, first * rd, b * rd),
        };
        let mut into = part_mut(&mut into, 0, b * product_len(at.f, rd));
        products.product(held, batch.clone(), &directions, &mut into, run.again())?;
        on.pair(held, at, batch.clone())?;
        let lambda = width * bq + b * m2;
        on.turn(held, at, lambda, batch.clone(), run.work)?;
        let next = batch.end..(batch.end + width).min(k);
        if !next.is_empty() {
            on.walk(held, lambda, batch.clone(), next, run.work)?;
            walks += 1;
        }
        (count, last) = (count + 1, batch);
    }
    walks += on.tail(held, at, last, run, products)?;
    log::info!(
        "nevpt2_hessian_response: the product over {k} coordinates in {count} batches of \
         {width}, {walks} walks of W^x past the tangents'"
    );
    if width == 1 && k > 1 {
        log::warn!(
            "nevpt2_hessian_response: the product takes one direction a batch, a walk of W^x \
             each; a larger [eri] mem_per_gpu widens the batch"
        );
    }
    Ok(walks)
}

impl Loop<'_, '_> {
    /// Ḃ of `batch` from its W at the slab's head, in place, down into the
    /// kept stack where there is one, and the batch's X(t).
    fn form<D: DeviceSliceMut<f64>>(
        &mut self,
        held: &mut Held<'_>,
        at: &At<'_>,
        batch: Range<usize>,
        work: &mut D,
    ) -> Status {
        let m2 = at.f.n_mo() * at.f.n_mo();
        let (bq, (h_mo, b_mo)) = (at.f.counts.aux * m2, at.point_mo);
        let gpu = held.gpu(GPU0);
        for (slot, i) in batch.clone().enumerate() {
            let mut b_i = part_mut(self.slab, slot * bq, bq);
            // h's half is in ḣ already: a sink here.
            let sink = &mut part_mut(work, 0, m2);
            one_index(
                gpu,
                at.f,
                h_mo,
                b_mo,
                &part(&self.t, i * m2, m2),
                sink,
                &mut b_i,
            )?;
        }
        let (first, b) = (batch.start, batch.len());
        rotation_x(
            gpu,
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

    /// ⟨ḣ, ḣ̄⟩ + ⟨ċ, ẏ⟩ of `batch`'s products over every coordinate, into
    /// its columns.
    fn pair(&mut self, held: &mut Held<'_>, at: &At<'_>, batch: Range<usize>) -> Status {
        let (m2, rd) = (at.f.n_mo() * at.f.n_mo(), at.vectors.len());
        let bq = at.f.counts.aux * m2;
        let (k, b) = (at.stacks.0.len() / m2, batch.len());
        let (ki, bi) = (extent("k", k)?, extent("a batch", b)?);
        let into = &mut part_mut(self.paired, k * batch.start, k * b);
        let from = self.width * bq;
        for (stack, field, rows, beta) in [
            (&at.stacks.0, from, m2, 0.0),
            (&at.stacks.2, from + b * (m2 + bq), rd, 1.0),
        ] {
            let (field, l) = (part(&*self.slab, field, b * rows), extent("a field", rows)?);
            held.gpu(GPU0).gemm(
                OP_T, OP_N, ki, bi, l, 1.0, stack, l, &field, l, beta, into, ki,
            )?;
        }
        Ok(())
    }

    /// Adds ⟨T_i, O*_B(Λ̇_c)⟩ over every i to the pairing's `columns`, whose
    /// Λ̇ is the slab's from `lambda`.
    fn turn<D: DeviceSliceMut<f64>>(
        &mut self,
        held: &mut Held<'_>,
        at: &At<'_>,
        lambda: usize,
        columns: Range<usize>,
        work: &mut D,
    ) -> Status {
        let m2 = at.f.n_mo() * at.f.n_mo();
        let (bq, k) = (at.f.counts.aux * m2, self.t.len() / m2);
        let (m2i, ki) = (extent("n_mo²", m2)?, extent("k", k)?);
        let (gpu, b_mo) = (held.gpu(GPU0), at.point_mo.1);
        let adjoint = &mut part_mut(work, 0, m2);
        for (slot, c) in columns.enumerate() {
            let lambda_c = part(&*self.slab, lambda + slot * bq, bq);
            one_index_adjoint(gpu, at.f, &b_mo, &lambda_c, adjoint)?;
            let into = &mut part_mut(self.paired, k * c, k);
            gpu.gemv(OP_T, m2i, ki, 1.0, &self.t, m2i, &*adjoint, 1.0, into)?;
        }
        Ok(())
    }

    /// One walk of W^x: ⟨W_i, Λ̇_c⟩ over every i onto the pairing's
    /// `columns`, whose Λ̇ is the slab's from `lambda`, and W of the
    /// coordinates `next` into the slab's head, which then `lambda` is
    /// past a batch's width of.
    fn walk<D: DeviceSliceMut<f64>>(
        &mut self,
        held: &mut Held<'_>,
        lambda: usize,
        columns: Range<usize>,
        next: Range<usize>,
        work: &mut D,
    ) -> Status {
        let bq = self.lambda.len();
        let (k, b) = (self.source.coordinates.k(), columns.len());
        let end = lambda + b * bq;
        let cut = if next.is_empty() {
            end
        } else {
            self.width * bq
        };
        let (mut low, mut high) = split_at_mut(self.slab, cut);
        let (lambda, mut into) = match next.is_empty() {
            true => (part(&low, lambda, b * bq), part_mut(&mut high, 0, 0)),
            false => (
                part(&high, lambda - cut, b * bq),
                part_mut(&mut low, 0, next.len() * bq),
            ),
        };
        let [h, tau, w] = self.run;
        let length = work.len();
        let _runs = w_pass(
            held,
            self.walk,
            &self.source,
            WRows {
                lambda,
                pairing: &mut part_mut(self.paired, k * columns.start, k * b),
                scratch: &mut part_mut(work, 0, length),
            },
            next,
            &mut into,
            WRun { h, tau, w },
        )?;
        Ok(())
    }

    /// The `last` batch's walk, which no W follows: with `products`' own
    /// columns, as many as a batch's width, each further width of them in a
    /// walk of its own; returns the walks.
    fn tail<D: DeviceSliceMut<f64>>(
        &mut self,
        held: &mut Held<'_>,
        at: &At<'_>,
        last: Range<usize>,
        run: Run<'_, '_, '_, D>,
        products: &mut impl Batched<D>,
    ) -> Result<usize> {
        let mut run = run;
        let m2 = at.f.n_mo() * at.f.n_mo();
        let (bq, k, b) = (at.f.counts.aux * m2, last.end, last.len());
        let from = self.width * bq + b * m2;
        let own = products.columns()?;
        if own == 0 {
            self.walk(held, from, last, k..k, run.work)?;
            return Ok(1);
        }
        // Λ̇ of the last batch over its Ḃ, read by now, so that the own
        // columns follow it.
        let (mut head, products_of) = split_at_mut(self.slab, self.width * bq);
        held.gpu(GPU0).stream().copy_device(
            &mut part_mut(&mut head, 0, b * bq),
            &part(&products_of, b * m2, b * bq),
        )?;
        let (mut walks, mut before) = (0, b);
        for columns in chunk_ranges(0..own, self.width) {
            let c = columns.len();
            let into = &mut part_mut(self.slab, before * bq, c * bq);
            products.column(held, columns.clone(), into, run.again())?;
            let mut rows = part_mut(self.paired, k * k, k * c);
            held.gpu(GPU0).stream().zero(&mut rows)?;
            self.turn(held, at, before * bq, k..k + c, run.work)?;
            self.walk(held, 0, k - before..k + c, k..k, run.work)?;
            let end = self.io.take().expect("the copies' host end is home");
            let end = down(held, end, &part(&*self.paired, k * k, k * c), k * c)?;
            products.rows(columns, &end[..k * c]);
            *self.io = Some(end);
            (walks, before) = (walks + 1, 0);
        }
        Ok(walks)
    }
}

/// The extent `n` as the BLAS takes it.
///
/// # Errors
/// `Unsupported` past its 32-bit dispatch.
fn extent(what: &str, n: usize) -> Result<i32> {
    blas_extent(what, n).map_err(|e| e.with_context("nevpt2_hessian_response"))
}
