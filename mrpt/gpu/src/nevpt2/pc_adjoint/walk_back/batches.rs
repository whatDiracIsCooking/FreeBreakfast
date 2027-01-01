//! Walks a class's batches: each one's y forward, its host copies and terms, then each seed's multipliers and its einsums backwards.

use std::ops::{DerefMut, Range};

use fb_ci::srsi;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut, part,
    part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, permute};

use super::super::held::{Held, HeldField, Rows};
use super::super::one_class::Ket;
use super::super::terms::{BatchOf, Terms, deltas, up};
use super::totals::Totals;
use crate::class::{Class, one_body, shares, slab_dims, tuples, walked, y_dims};
use crate::class_solve::{Solved, Walk, dispatch, finish};
use crate::inputs::EnergyBars;
use crate::integrals::{BlockSource, Counts, LambdaTarget, slab, slab_adjoint};
use crate::intermediates::adjoint::swapped;
use crate::intermediates::einsum;
use crate::nevpt2::pc::h1e_v_dims;

/// What every batch of the walk reads: the class, its blocks and its
/// ket, a fixed walk's held set, the solve of `m` kept modes over `d`,
/// T and t1 (`t`, `t1p`) and each bra's (`b_t`, `b_t1`) with their
/// extents, each seed's bras' weights, Srsi's λ and orbital energies on
/// the card, and `rows_all`, the whole extent's rows a share.
pub(super) struct Batches<'a, 'k, 'i, BL, B> {
    pub(super) gpu: &'a GpuResources,
    pub(super) class: Class,
    pub(super) counts: &'a Counts,
    pub(super) blocks: &'a BL,
    pub(super) ket: &'a Ket<'k, 'i>,
    pub(super) held: Option<&'a Held<B>>,
    pub(super) report: bool,
    pub(super) solved: &'a Solved,
    pub(super) d: usize,
    pub(super) n1: usize,
    pub(super) m: usize,
    pub(super) mi: i32,
    pub(super) t: Part<'a, f64>,
    pub(super) t1p: Part<'a, f64>,
    pub(super) b_t: Part<'a, f64>,
    pub(super) b_t1: Part<'a, f64>,
    pub(super) td: Vec<usize>,
    pub(super) t_len: usize,
    pub(super) t1d: Vec<usize>,
    pub(super) weights: &'a [Vec<f64>],
    pub(super) lambda_d: Part<'a, f64>,
    pub(super) ec_d: Part<'a, f64>,
    pub(super) ev_d: Part<'a, f64>,
    pub(super) rows_all: usize,
}

/// What the walk carries from batch to batch beside its seeds' bars:
/// its host end, its host-side sums, its report, a caller's rows a batch
/// at a time, and Srsi's running sums on the card.
pub(super) struct Carried<'s, 'w, 'a, 'p, 'o, H, I, S> {
    pub(super) walk: &'s mut Walk<'w, 'a, H, I>,
    pub(super) totals: &'s mut Totals,
    pub(super) seen: &'s mut Held<S>,
    pub(super) batched: Option<&'s mut (dyn Rows<H> + 'o)>,
    pub(super) sums: &'s mut PartMut<'p, f64>,
}

/// Every seed's accumulators on the device, a seed's at `s` times its
/// length (M, M_Δ, T̄, t̄1 and its bras' T̄ and t̄1), and each seed's bars
/// and Λ target.
pub(super) struct Seeds<'s, 'p, 'e, L> {
    pub(super) mggs: &'s mut PartMut<'p, f64>,
    pub(super) mgg_deltas: &'s mut PartMut<'p, f64>,
    pub(super) t_bars: &'s mut PartMut<'p, f64>,
    pub(super) t1_bars: &'s mut PartMut<'p, f64>,
    pub(super) b_t_bar: &'s mut PartMut<'p, f64>,
    pub(super) b_t1_bar: &'s mut PartMut<'p, f64>,
    pub(super) bars: &'s mut [EnergyBars<'e>],
    pub(super) lambdas: &'s mut [L],
}

/// One batch `[b0, b1)` of the batch axis: its tuples (`count`, the
/// whole extent's `ts`, their rows from `first`), its rows a share, its
/// y's and h1e_v's extents, and where the host end holds its terms, Δ
/// and a seed's weights past the `read` rows.
struct Dims {
    b0: usize,
    b1: usize,
    nb: usize,
    count: usize,
    rows: usize,
    sh: usize,
    ci: i32,
    out: Vec<usize>,
    h1e_dims: [usize; 2],
    copy: usize,
    read: usize,
    y_at: usize,
    w_at: usize,
    delta_at: usize,
    weights_at: usize,
    first: usize,
    ts: Range<usize>,
}

/// A batch's tenants of the walk's region, in order: y and ȳ, the
/// seed's a, Δ a and the weights w, the slabs and their bars, Si's
/// dense h1e_v and its bar, the bras' y and ȳ, the seed-free terms of a
/// and of ȳ's own rows, Δ, a seed's weights, and the rest.
struct Tenants<'b> {
    y: PartMut<'b, f64>,
    y_bar: PartMut<'b, f64>,
    gs: PartMut<'b, f64>,
    gd: PartMut<'b, f64>,
    ws: PartMut<'b, f64>,
    xs: PartMut<'b, f64>,
    x_bars: PartMut<'b, f64>,
    h1e_copy: PartMut<'b, f64>,
    h1e_bar: PartMut<'b, f64>,
    ys: PartMut<'b, f64>,
    ys_bar: PartMut<'b, f64>,
    a_terms: PartMut<'b, f64>,
    y_terms: PartMut<'b, f64>,
    delta: PartMut<'b, f64>,
    seed_weights: PartMut<'b, f64>,
    work: PartMut<'b, f64>,
}

impl<BL: BlockSource, B: HeldField> Batches<'_, '_, '_, BL, B> {
    /// The walk backwards over `extent` of the batch axis, `step` at a
    /// time, each batch's tenants carved from `walk_region`.
    #[track_caller]
    pub(super) fn run<H, I, S, L>(
        &self,
        step: usize,
        extent: usize,
        walk_region: &mut PartMut<'_, f64>,
        st: &mut Carried<'_, '_, '_, '_, '_, H, I, S>,
        seeds: &mut Seeds<'_, '_, '_, L>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
        S: DerefMut<Target = [f64]>,
        L: LambdaTarget,
    {
        let nbra = self.ket.bras.len();
        let terms = 1 + nbra;
        let mut b0 = 0;
        while b0 < extent {
            let b1 = (b0 + step).min(extent);
            let batch = self.dims(b0, b1)?;
            let (nb, count, rows, sh, copy) =
                (batch.nb, batch.count, batch.rows, batch.sh, batch.copy);
            let (y, mut rest) = split_at_mut(walk_region, sh * rows);
            let (y_bar, mut rest) = split_at_mut(&mut rest, sh * rows);
            let (gs, mut rest) = split_at_mut(&mut rest, rows);
            let (gd, mut rest) = split_at_mut(&mut rest, rows);
            let (ws, mut rest) = split_at_mut(&mut rest, rows);
            let (xs, mut rest) = split_at_mut(&mut rest, self.slabs_len(nb));
            let (x_bars, mut rest) = split_at_mut(&mut rest, self.slabs_len(nb));
            let (h1e_copy, mut rest) = split_at_mut(&mut rest, copy);
            let (h1e_bar, mut rest) = split_at_mut(&mut rest, copy);
            let (ys, mut rest) = split_at_mut(&mut rest, nbra * rows);
            let (ys_bar, mut rest) = split_at_mut(&mut rest, nbra * rows);
            // The seed-free terms of a and of ȳ's own rows, the ket's then
            // each bra's, Δ, and a seed's weights on them.
            let (a_terms, mut rest) = split_at_mut(&mut rest, terms * rows);
            let (y_terms, mut rest) = split_at_mut(&mut rest, terms * rows);
            let (delta, mut rest) = split_at_mut(&mut rest, count);
            let (seed_weights, work) = split_at_mut(&mut rest, terms);
            let mut to = Tenants {
                y,
                y_bar,
                gs,
                gd,
                ws,
                xs,
                x_bars,
                h1e_copy,
                h1e_bar,
                ys,
                ys_bar,
                a_terms,
                y_terms,
                delta,
                seed_weights,
                work,
            };
            self.one_batch(&batch, &mut to, st, seeds)?;
            b0 = b1;
        }
        Ok(())
    }

    /// One batch's stages in order: y forward, its host copies and
    /// finish, the report's rows, the terms, then each seed in turn over
    /// the batch's one read, its multipliers, M and M_Δ, and its walk
    /// backwards onto its own bars and Λ.
    #[track_caller]
    fn one_batch<H, I, S, L>(
        &self,
        batch: &Dims,
        to: &mut Tenants<'_>,
        st: &mut Carried<'_, '_, '_, '_, '_, H, I, S>,
        seeds: &mut Seeds<'_, '_, '_, L>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
        S: DerefMut<Target = [f64]>,
        L: LambdaTarget,
    {
        let (gpu, d, n1, m) = (self.gpu, self.d, self.n1, self.m);
        let (rows, sh, count, delta_at) = (batch.rows, batch.sh, batch.count, batch.delta_at);
        let (nbra, on_card) = (self.ket.bras.len(), self.class == Class::Srsi);
        self.forward(batch, to)?;
        self.one_forward(batch, to)?;
        // The batch's host copies in the walk's host end (`reverse_plan`'s
        // pinned): y and each bra's y, read once for every seed, then the
        // multipliers' seed-free terms (a's, ȳ's own rows', w and Δ) and a
        // seed's weights, each uploaded from where it lies.
        let rows_wanted = self.report || st.batched.is_some();
        let end = fb_mcscf::home(st.walk.host, "nevpt2 PC's");
        let mut end = self.copies(batch, to, st.totals, rows_wanted, end)?;
        let (yh, rest) = end.split_at_mut(sh * rows);
        let ysh = &rest[..nbra * rows];
        let delta_h = &rest[delta_at - sh * rows..][..count];
        if !on_card {
            self.finish_host(batch, yh, st.totals);
        }
        let rows_to = st.batched.as_deref_mut();
        self.report_rows(batch, yh, ysh, delta_h, st.seen, rows_to);
        let end = self.seed_free_terms(batch, to, st.sums, st.totals, end)?;
        *st.walk.host = Some(end);
        if let Some(rows_to) = st.batched.as_deref_mut() {
            let device = (part(&to.y, 0, sh * rows), part(&to.ys, 0, nbra * rows));
            rows_to.on_device(gpu, st.walk.host, batch.ts.clone(), device)?;
        }
        for (s, (bars, lambda)) in seeds
            .bars
            .iter_mut()
            .zip(seeds.lambdas.iter_mut())
            .enumerate()
        {
            let mut mgg = part_mut(seeds.mggs, s * d * d, m * m);
            let mut mgg_delta = part_mut(seeds.mgg_deltas, s * d * d, m * m);
            self.multipliers(batch, s, to, st, &mut mgg, &mut mgg_delta)?;
            let mut t_bar = part_mut(seeds.t_bars, s * d * d, d * m);
            let mut t1_bar = part_mut(seeds.t1_bars, s * d * n1, n1 * m);
            // This seed's bras' T̄ and t̄1, bra r's at r.
            let mut bt_bar = part_mut(seeds.b_t_bar, s * nbra * d * d, nbra * d * d);
            let mut bt1_bar = part_mut(seeds.b_t1_bar, s * nbra * d * n1, nbra * d * n1);
            self.one_backward(batch, to, &mut t1_bar, &mut bt1_bar, bars)?;
            self.slabs_backward(batch, to, &mut t_bar, &mut bt_bar, lambda)?;
        }
        Ok(())
    }

    /// The batch `[b0, b1)`'s extents; a tuple count past a 32-bit one
    /// is refused.
    fn dims(&self, b0: usize, b1: usize) -> Result<Dims> {
        let (class, counts, m) = (self.class, self.counts, self.m);
        let nbra = self.ket.bras.len();
        let terms = 1 + nbra;
        let nb = b1 - b0;
        let count = tuples(class, counts, nb);
        let rows = count * m;
        let sh = shares(class);
        let ci = dispatch(class, count)?;
        let out = y_dims(class, counts, nb, m);
        let (h1e_dims, copy) = h1e_v_dims(class, counts, nb);
        let read = (sh + nbra) * rows;
        let (y_at, w_at) = (read + terms * rows, read + 2 * terms * rows);
        let (delta_at, weights_at) = (w_at + rows, w_at + rows + count);
        // The batch's rows in the whole extent's, share by share.
        let first = tuples(class, counts, b0) * m;
        let ts = tuples(class, counts, b0)..tuples(class, counts, b0) + count;
        Ok(Dims {
            b0,
            b1,
            nb,
            count,
            rows,
            sh,
            ci,
            out,
            h1e_dims,
            copy,
            read,
            y_at,
            w_at,
            delta_at,
            weights_at,
            first,
            ts,
        })
    }

    /// The doubles of the class's slabs over `nb` of the batch axis.
    fn slabs_len(&self, nb: usize) -> usize {
        walked(self.class)
            .iter()
            .map(|w| slab_dims(w.0, self.counts, nb).iter().product::<usize>())
            .sum()
    }

    /// T's block `b`: Sir's second slab reads T's second block.
    fn t_block(&self, b: usize) -> Part<'_, f64> {
        part(&self.t, b * (self.d / 2) * self.m, self.t_len)
    }

    /// Bra `r`'s T's block `b`.
    fn bra_block(&self, r: usize, b: usize) -> Part<'_, f64> {
        let (d, m) = (self.d, self.m);
        part(&self.b_t, r * d * d + b * (d / 2) * m, self.t_len)
    }

    /// Bra `r`'s t1.
    fn bra_t1(&self, r: usize) -> Part<'_, f64> {
        part(&self.b_t1, r * self.d * self.n1, self.n1 * self.m)
    }

    /// Share or bra `s`'s rows of the batch in the whole extent's.
    fn whole(&self, batch: &Dims, s: usize) -> Range<usize> {
        let (rows_all, first, rows) = (self.rows_all, batch.first, batch.rows);
        s * rows_all + first..s * rows_all + first + rows
    }

    /// Si's columns of the batch in the strided h1e_v.
    fn block_si(&self, batch: &Dims) -> Block {
        let (n, nc) = (self.counts.act, self.counts.core);
        Block::of(&[n, nc], &[0, batch.b0], &[n, batch.nb])
    }

    /// The class's one-body einsum and the batch's h1e_v, Si's the
    /// dense copy of its columns.
    fn one_of<'x>(
        &'x self,
        batch: &Dims,
        h1e_copy: &'x impl DeviceSlice<f64>,
    ) -> Option<(&'static str, Part<'x, f64>)> {
        let (class, inputs) = (self.class, self.ket.inputs);
        let (n, nc) = (self.counts.act, self.counts.core);
        let (b0, nb, copy) = (batch.b0, batch.nb, batch.copy);
        one_body(class).map(|spec| {
            let h1e_v = match class {
                Class::Sr => part(&inputs.h1e_v_sr, b0 * n, nb * n),
                Class::Si => part(h1e_copy, 0, copy),
                _ => part(&inputs.h1e_v_sir, b0 * nc, nb * nc),
            };
            (spec, h1e_v)
        })
    }

    /// The batch's slabs and y forward, and each bra's y: a bra's walk
    /// reads no exchange rows.
    #[track_caller]
    fn forward(&self, batch: &Dims, to: &mut Tenants<'_>) -> Status {
        let (gpu, class, counts, blocks) = (self.gpu, self.class, self.counts, self.blocks);
        let (b0, b1, nb, rows) = (batch.b0, batch.b1, batch.nb, batch.rows);
        let (out, td, nbra) = (&batch.out, &self.td, self.ket.bras.len());
        let Tenants {
            y, ys, xs, work, ..
        } = to;
        let on = gpu.stream();
        on.zero(y)?;
        on.zero(ys)?;
        let mut at = 0;
        for &(block, spec, share, tb) in walked(class) {
            let dims = slab_dims(block, counts, nb);
            let len = dims.iter().product::<usize>();
            let mut x = part_mut(xs, at, len);
            slab(gpu, counts, blocks, block, b0..b1, &mut x, work)?;
            let x = part(&x, 0, len);
            let ops = [(x, &dims[..]), (self.t_block(tb), &td[..])];
            let mut yo = part_mut(y, share * rows, rows);
            einsum(gpu, spec, &ops, None, 1.0, (&mut yo, out), work)?;
            // A bra's walk reads no exchange rows.
            if share == 0 {
                for r in 0..nbra {
                    let ops = [(x, &dims[..]), (self.bra_block(r, tb), &td[..])];
                    let mut yo = part_mut(ys, r * rows, rows);
                    einsum(gpu, spec, &ops, None, 1.0, (&mut yo, out), work)?;
                }
            }
            at += len;
        }
        Ok(())
    }

    /// The batch's h1e_v, Si's columns laid dense, and its share of y
    /// and of each bra's.
    #[track_caller]
    fn one_forward(&self, batch: &Dims, to: &mut Tenants<'_>) -> Status {
        let (gpu, class, inputs) = (self.gpu, self.class, self.ket.inputs);
        let (n, nb, rows) = (self.counts.act, batch.nb, batch.rows);
        let (out, h1e_dims, t1d) = (&batch.out, &batch.h1e_dims, &self.t1d);
        let (t1p, nbra) = (self.t1p, self.ket.bras.len());
        let Tenants {
            y,
            ys,
            h1e_copy,
            work,
            ..
        } = to;
        let dense = Block::whole(&[n, nb]);
        if class == Class::Si {
            let from = (&inputs.h1e_v_si, &self.block_si(batch));
            permute(gpu, 1.0, from, 0.0, (&mut *h1e_copy, &dense))?;
        }
        let one = self.one_of(batch, h1e_copy);
        if let Some((spec, h1e_v)) = one {
            let ops = [(h1e_v, &h1e_dims[..]), (t1p, &t1d[..])];
            let mut yo = part_mut(y, 0, rows);
            einsum(gpu, spec, &ops, None, 1.0, (&mut yo, out), work)?;
            for r in 0..nbra {
                let ops = [(h1e_v, &h1e_dims[..]), (self.bra_t1(r), &t1d[..])];
                let mut yo = part_mut(ys, r * rows, rows);
                einsum(gpu, spec, &ops, None, 1.0, (&mut yo, out), work)?;
            }
        }
        Ok(())
    }

    /// The batch's reads into the host end `end`: Srsi's energy and
    /// poles from its finish on the card, then, off the card or with
    /// `rows_wanted`, each bra's y, y and Δ. A download lands at the
    /// end's head, so the bras' y go down first and step aside for y.
    #[track_caller]
    fn copies<H>(
        &self,
        batch: &Dims,
        to: &mut Tenants<'_>,
        totals: &mut Totals,
        rows_wanted: bool,
        mut end: H,
    ) -> Result<H>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (gpu, class, inputs) = (self.gpu, self.class, self.ket.inputs);
        let (nc, nv, nbra) = (self.counts.core, self.counts.virt, self.ket.bras.len());
        let (b0, b1, nb, rows, sh) = (batch.b0, batch.b1, batch.nb, batch.rows, batch.sh);
        let (count, delta_at, on_card) = (batch.count, batch.delta_at, class == Class::Srsi);
        let (lambda_d, ec_d, ev_d) = (self.lambda_d, self.ec_d, self.ev_d);
        let Tenants { y, ys, work, .. } = to;
        let on = gpu.stream();
        if on_card {
            // The batch's energy and poles: the kernel's fields down.
            let (mut partials, mut fields) =
                split_at_mut(work, srsi::finish_workspace_len((nc, nv), nb));
            let mut fields = part_mut(&mut fields, 0, srsi::FINISH_FIELDS);
            let of_y = part(y, 0, sh * rows);
            let energies = (&ec_d, &ev_d);
            srsi::finish(
                gpu,
                (nc, nv),
                (b0, b1),
                &of_y,
                &lambda_d,
                energies,
                None,
                &mut partials,
                &mut fields,
            )?;
            end = turn_read!(on.download(end, &part(&fields, 0, srsi::FINISH_FIELDS))?)?;
            let f = &end[..srsi::FINISH_FIELDS];
            totals.energy -= f[0];
            totals.poles.merge((f[3], f[4]), (f[5], f[6]), f[7]);
        }
        if !on_card || rows_wanted {
            if nbra > 0 {
                end = turn_read!(on.download(end, &part(ys, 0, nbra * rows))?)?;
                end.copy_within(..nbra * rows, sh * rows);
            }
            end = turn_read!(on.download(end, &part(y, 0, sh * rows))?)?;
            // Δ in its place in the end, read there by the report,
            // `batched` and the multipliers' upload.
            let of = BatchOf {
                counts: self.counts,
                ec: inputs.e_core,
                ev: inputs.e_virt,
                class,
                b0,
                b1,
            };
            deltas(&of, &mut end[delta_at..delta_at + count]);
        }
        Ok(end)
    }

    /// The batch's energy and poles from its y on the host, `yh`.
    fn finish_host(&self, batch: &Dims, yh: &[f64], totals: &mut Totals) {
        let (counts, inputs, class) = (self.counts, self.ket.inputs, self.class);
        let (b0, b1, solved) = (batch.b0, batch.b1, self.solved);
        finish(
            counts,
            inputs,
            class,
            (b0, b1),
            yh,
            &solved.lambda,
            &mut totals.energy,
            None,
            &mut totals.poles,
        );
    }

    /// The batch's y, Δ and each bra's y into the report `seen`'s whole
    /// extent, share by share, and to a caller's rows.
    fn report_rows<H, S: DerefMut<Target = [f64]>>(
        &self,
        batch: &Dims,
        yh: &[f64],
        ysh: &[f64],
        delta_h: &[f64],
        seen: &mut Held<S>,
        batched: Option<&mut (dyn Rows<H> + '_)>,
    ) {
        let (rows, sh, nbra) = (batch.rows, batch.sh, self.ket.bras.len());
        let ts = &batch.ts;
        if self.report {
            for s in 0..sh {
                seen.y[self.whole(batch, s)].copy_from_slice(&yh[s * rows..(s + 1) * rows]);
            }
            seen.delta[ts.clone()].copy_from_slice(delta_h);
            for r in 0..nbra {
                seen.ys[self.whole(batch, r)].copy_from_slice(&ysh[r * rows..(r + 1) * rows]);
            }
        }
        if let Some(to) = batched {
            to.read(ts.clone(), yh, ysh, delta_h);
        }
    }

    /// An own walk's seed-free terms of the batch where the seeds'
    /// gemms read them: Srsi's on the card, their sums onto the walk's
    /// running totals `sums`; else on the host end `end`, each uploaded
    /// from where it lies.
    #[track_caller]
    fn seed_free_terms<H>(
        &self,
        batch: &Dims,
        to: &mut Tenants<'_>,
        sums: &mut impl DeviceSliceMut<f64>,
        totals: &mut Totals,
        mut end: H,
    ) -> Result<H>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (gpu, class, counts, inputs) = (self.gpu, self.class, self.counts, self.ket.inputs);
        let (nc, nv, nbra) = (counts.core, counts.virt, self.ket.bras.len());
        let (b0, b1, rows, sh, count) = (batch.b0, batch.b1, batch.rows, batch.sh, batch.count);
        let (read, y_at, w_at, delta_at) = (batch.read, batch.y_at, batch.w_at, batch.delta_at);
        let (lambda_d, ec_d, ev_d) = (self.lambda_d, self.ec_d, self.ev_d);
        let (solved, fixed, on_card) = (self.solved, self.held, class == Class::Srsi);
        let Tenants {
            y,
            ys,
            ws,
            a_terms,
            y_terms,
            delta,
            work,
            ..
        } = to;
        let on = gpu.stream();
        if fixed.is_none() && on_card {
            // The terms written where the seeds' gemms read them, their
            // sums onto the walk's running totals.
            let mut dots = part_mut(work, 0, srsi::dots_len(count, nbra));
            let read = (part(y, 0, sh * rows), part(ys, 0, nbra * rows));
            srsi::terms(
                gpu,
                (nc, nv),
                (b0, b1),
                nbra,
                (&read.0, &read.1),
                &lambda_d,
                (&ec_d, &ev_d),
                (&mut *a_terms, &mut *y_terms),
                (&mut *ws, &mut *delta),
                &mut dots,
                sums,
            )?;
        } else if fixed.is_none() {
            let (yh, rest) = end.split_at_mut(sh * rows);
            let (ysh, rest) = rest.split_at_mut(nbra * rows);
            let (g_h, rest) = rest.split_at_mut(rows);
            let (gb_h, rest) = rest.split_at_mut(nbra * rows);
            let (p_h, rest) = rest.split_at_mut(rows);
            let (q_h, rest) = rest.split_at_mut(nbra * rows);
            let (w_h, _) = rest.split_at_mut(rows);
            // Sijr's bras' terms add onto a partner's rows.
            if class == Class::Sijr {
                q_h.fill(0.0);
            }
            let of = BatchOf {
                counts,
                ec: inputs.e_core,
                ev: inputs.e_virt,
                class,
                b0,
                b1,
            };
            Terms {
                g: g_h,
                gb: gb_h,
                p: p_h,
                q: q_h,
                w: w_h,
                ys: ysh,
                couplings: &mut totals.shared_couplings,
                core_bar: &mut totals.core_terms,
                virt_bar: &mut totals.virt_terms,
            }
            .walk(&of, yh, &solved.lambda);
            for (dst, from) in [
                (&mut *a_terms, read),
                (&mut *y_terms, y_at),
                (&mut *ws, w_at),
                (&mut *delta, delta_at),
            ] {
                end = up(on, dst, end, from)?;
            }
        }
        Ok(end)
    }

    /// Seed `s`'s ȳ and each bra's over the batch, and at an own walk
    /// its M and M_Δ: a caller's rows, the held set's, or the seed's own
    /// from the batch's terms.
    #[track_caller]
    fn multipliers<'x, H, I, S>(
        &self,
        batch: &Dims,
        s: usize,
        to: &mut Tenants<'_>,
        st: &mut Carried<'_, '_, '_, '_, '_, H, I, S>,
        mgg: &mut PartMut<'x, f64>,
        mgg_delta: &mut PartMut<'x, f64>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
        S: DerefMut<Target = [f64]>,
    {
        if let Some(given) = st.batched.as_deref_mut() {
            self.given_rows(batch, to, st.walk, given)
        } else if let Some(h) = self.held {
            self.held_rows(batch, h, to, st.walk)
        } else {
            self.own_rows(batch, s, to, st, mgg, mgg_delta)
        }
    }

    /// The batch's ȳ and each bra's from the caller, in the host end's
    /// head, each up from it in turn.
    #[track_caller]
    fn given_rows<H, I>(
        &self,
        batch: &Dims,
        to: &mut Tenants<'_>,
        walk: &mut Walk<'_, '_, H, I>,
        given: &mut (dyn Rows<H> + '_),
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (rows, sh, nbra) = (batch.rows, batch.sh, self.ket.bras.len());
        let ts = &batch.ts;
        let Tenants { y_bar, ys_bar, .. } = to;
        let on = self.gpu.stream();
        let (own, theirs) = (sh * rows, nbra * rows);
        let mut end = fb_mcscf::home(walk.host, "nevpt2 PC's");
        {
            let (y_bar_h, rest) = end.split_at_mut(own);
            given.bars(ts.clone(), y_bar_h, &mut rest[..theirs]);
        }
        end = turn_read!(on.upload(&mut part_mut(y_bar, 0, own), end)?)?;
        if theirs > 0 {
            end.copy_within(own..own + theirs, 0);
            end = turn_read!(on.upload(&mut part_mut(ys_bar, 0, theirs), end)?)?;
        }
        *walk.host = Some(end);
        Ok(())
    }

    /// The batch's ȳ and each bra's from the held set `h`'s rows.
    #[track_caller]
    fn held_rows<H, I>(
        &self,
        batch: &Dims,
        h: &Held<B>,
        to: &mut Tenants<'_>,
        walk: &mut Walk<'_, '_, H, I>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (sh, nbra) = (batch.sh, self.ket.bras.len());
        let Tenants { y_bar, ys_bar, .. } = to;
        let y_bar_of = (0..sh).flat_map(|s| h.y_bar.host()[self.whole(batch, s)].iter().copied());
        walk.put(y_bar, y_bar_of)?;
        if nbra > 0 {
            let ys_bar_of =
                (0..nbra).flat_map(|r| h.ys_bar.host()[self.whole(batch, r)].iter().copied());
            walk.put(ys_bar, ys_bar_of)?;
        }
        Ok(())
    }

    /// Seed `s`'s multipliers from the batch's terms at its weights: a
    /// and ȳ's own rows a gemm each over the terms, Srsi's exchange rows
    /// a itself, Δ a, and each bra's ȳ −W̄_IJ w; then M += Σ_t a_t w_tᵀ
    /// and M_Δ += Σ_t Δ_t a_t w_tᵀ.
    #[track_caller]
    fn own_rows<'x, H, I, S>(
        &self,
        batch: &Dims,
        s: usize,
        to: &mut Tenants<'_>,
        st: &mut Carried<'_, '_, '_, '_, '_, H, I, S>,
        mgg: &mut PartMut<'x, f64>,
        mgg_delta: &mut PartMut<'x, f64>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
        S: DerefMut<Target = [f64]>,
    {
        let (gpu, class, ket, weights) = (self.gpu, self.class, self.ket, self.weights);
        let (rows, sh, count, ci) = (batch.rows, batch.sh, batch.count, batch.ci);
        let (mi, nbra, weights_at) = (self.mi, ket.bras.len(), batch.weights_at);
        let terms = 1 + nbra;
        let Carried { walk, seen, .. } = st;
        let Tenants {
            y_bar,
            gs,
            gd,
            ws,
            ys_bar,
            a_terms,
            y_terms,
            delta,
            seed_weights,
            ..
        } = to;
        let on = gpu.stream();
        let mut end = fb_mcscf::home(walk.host, "nevpt2 PC's");
        end[weights_at] = ket.weights[s];
        end[weights_at + 1..weights_at + terms].copy_from_slice(&weights[s]);
        end = up(on, seed_weights, end, weights_at)?;
        *walk.host = Some(end);
        if rows > 0 {
            let (ri, ti) = (dispatch(class, rows)?, dispatch(class, terms)?);
            let of = part(seed_weights, 0, terms);
            let from = part(a_terms, 0, terms * rows);
            gpu.gemm(OP_N, OP_N, ri, 1, ti, 1.0, &from, ri, &of, ti, 0.0, gs, ri)?;
            let from = part(y_terms, 0, terms * rows);
            let mut own = part_mut(y_bar, 0, rows);
            gpu.gemm(
                OP_N, OP_N, ri, 1, ti, 1.0, &from, ri, &of, ti, 0.0, &mut own, ri,
            )?;
            let a = part(gs, 0, rows);
            if sh == 2 {
                on.copy_device(&mut part_mut(y_bar, rows, rows), &a)?;
            }
            let delta = part(delta, 0, count);
            gpu.dgmm(fb_core_gpu::device::RIGHT, mi, ci, &a, mi, &delta, gd, mi)?;
            let w_rows = part(ws, 0, rows);
            for (r, &wb) in weights[s].iter().enumerate() {
                let mut to = part_mut(ys_bar, r * rows, rows);
                gpu.geam(
                    OP_N, OP_N, mi, ci, -wb, &w_rows, mi, 0.0, &w_rows, mi, &mut to, mi,
                )?;
            }
        }
        if self.report {
            for x in 0..sh {
                let from = part(y_bar, x * rows, rows);
                walk.read(&from, |v| {
                    seen.y_bar[self.whole(batch, x)].copy_from_slice(v);
                })?;
            }
            for r in 0..nbra {
                let from = part(ys_bar, r * rows, rows);
                walk.read(&from, |v| {
                    seen.ys_bar[self.whole(batch, r)].copy_from_slice(v);
                })?;
            }
        }
        // M += Σ_t a_t w_tᵀ and M_Δ += Σ_t Δ_t a_t w_tᵀ, each
        // row-major count × m read column-major as its m × count
        // transpose.
        let w_rows = part(ws, 0, rows);
        for (of, to) in [(part(gs, 0, rows), mgg), (part(gd, 0, rows), mgg_delta)] {
            gpu.gemm(
                OP_N, OP_T, mi, mi, ci, 1.0, &of, mi, &w_rows, mi, 1.0, to, mi,
            )?;
        }
        Ok(())
    }

    /// The one-body einsum backwards: t̄1, and h1e_v's bar (Si's on its
    /// dense copy, permuted back into the strided block); each bra's
    /// t̄1 and its share of h1e_v's.
    #[track_caller]
    fn one_backward(
        &self,
        batch: &Dims,
        to: &mut Tenants<'_>,
        t1_bar: &mut PartMut<'_, f64>,
        bt1_bar: &mut PartMut<'_, f64>,
        bars: &mut EnergyBars<'_>,
    ) -> Status {
        let (gpu, class, counts) = (self.gpu, self.class, self.counts);
        let (n, nc, nbra) = (counts.act, counts.core, self.ket.bras.len());
        let (d, n1, m, t1p) = (self.d, self.n1, self.m, self.t1p);
        let (b0, nb, rows) = (batch.b0, batch.nb, batch.rows);
        let (out, h1e_dims, t1d) = (&batch.out, &batch.h1e_dims, &self.t1d);
        let Tenants {
            y_bar,
            ys_bar,
            h1e_copy,
            h1e_bar,
            work,
            ..
        } = to;
        let on = gpu.stream();
        let dense = Block::whole(&[n, nb]);
        if let Some((spec, h1e_v)) = self.one_of(batch, h1e_copy) {
            let rows_of = swapped(spec, 0)?;
            let of_t1 = swapped(spec, 1)?;
            // (ȳ, t1, t̄1) of the ket, then of each bra.
            let sources = std::iter::once((part(y_bar, 0, rows), t1p, None))
                .chain((0..nbra).map(|r| (part(ys_bar, r * rows, rows), self.bra_t1(r), Some(r))));
            if class == Class::Si {
                on.zero(h1e_bar)?;
            }
            for (bar, t1_of, which) in sources {
                let bar = (bar, &out[..]);
                let ops = [bar, (h1e_v, &h1e_dims[..])];
                match which {
                    None => {
                        let to = (&mut *t1_bar, &t1d[..]);
                        einsum(gpu, &of_t1, &ops, None, 1.0, to, work)?;
                    }
                    Some(r) => {
                        let mut to = part_mut(bt1_bar, r * d * n1, n1 * m);
                        einsum(gpu, &of_t1, &ops, None, 1.0, (&mut to, t1d), work)?;
                    }
                }
                let ops = [bar, (t1_of, &t1d[..])];
                match class {
                    Class::Sr => {
                        let mut to = part_mut(&mut bars.h1e_v_sr, b0 * n, nb * n);
                        let to = (&mut to, &h1e_dims[..]);
                        einsum(gpu, &rows_of, &ops, None, 1.0, to, work)?;
                    }
                    Class::Si => {
                        let to = (&mut *h1e_bar, &h1e_dims[..]);
                        einsum(gpu, &rows_of, &ops, None, 1.0, to, work)?;
                    }
                    _ => {
                        let mut to = part_mut(&mut bars.h1e_v_sir, b0 * nc, nb * nc);
                        let to = (&mut to, &h1e_dims[..]);
                        einsum(gpu, &rows_of, &ops, None, 1.0, to, work)?;
                    }
                }
            }
            if class == Class::Si {
                let from = (&*h1e_bar, &dense);
                let into = &self.block_si(batch);
                permute(gpu, 1.0, from, 1.0, (&mut bars.h1e_v_si, into))?;
            }
        }
        Ok(())
    }

    /// Each slab einsum backwards: T̄ and the slab's bar, and each bra's
    /// T̄ and share of it, onto Λ.
    #[track_caller]
    fn slabs_backward<L: LambdaTarget>(
        &self,
        batch: &Dims,
        to: &mut Tenants<'_>,
        t_bar: &mut PartMut<'_, f64>,
        bt_bar: &mut PartMut<'_, f64>,
        lambda: &mut L,
    ) -> Status {
        let (gpu, class, counts, blocks) = (self.gpu, self.class, self.counts, self.blocks);
        let (d, m, t_len, nbra) = (self.d, self.m, self.t_len, self.ket.bras.len());
        let (b0, b1, nb, rows) = (batch.b0, batch.b1, batch.nb, batch.rows);
        let (out, td) = (&batch.out, &self.td);
        let Tenants {
            y_bar,
            ys_bar,
            xs,
            x_bars,
            work,
            ..
        } = to;
        gpu.stream().zero(x_bars)?;
        let mut at = 0;
        for &(block, spec, share, tb) in walked(class) {
            let dims = slab_dims(block, counts, nb);
            let len = dims.iter().product::<usize>();
            let bar = (part(y_bar, share * rows, rows), &out[..]);
            let x = (part(xs, at, len), &dims[..]);
            let mut x_bar = part_mut(x_bars, at, len);
            let mut tb_bar = part_mut(t_bar, tb * (d / 2) * m, t_len);
            einsum(
                gpu,
                &swapped(spec, 1)?,
                &[bar, x],
                None,
                1.0,
                (&mut tb_bar, td),
                work,
            )?;
            einsum(
                gpu,
                &swapped(spec, 0)?,
                &[bar, (self.t_block(tb), &td[..])],
                None,
                1.0,
                (&mut x_bar, &dims),
                work,
            )?;
            if share == 0 {
                for r in 0..nbra {
                    let bar = (part(ys_bar, r * rows, rows), &out[..]);
                    let mut tb_bar = part_mut(bt_bar, r * d * d + tb * (d / 2) * m, t_len);
                    einsum(
                        gpu,
                        &swapped(spec, 1)?,
                        &[bar, x],
                        None,
                        1.0,
                        (&mut tb_bar, td),
                        work,
                    )?;
                    einsum(
                        gpu,
                        &swapped(spec, 0)?,
                        &[bar, (self.bra_block(r, tb), &td[..])],
                        None,
                        1.0,
                        (&mut x_bar, &dims),
                        work,
                    )?;
                }
            }
            slab_adjoint(
                gpu,
                counts,
                blocks,
                block,
                b0..b1,
                &part(&x_bar, 0, len),
                &mut *lambda,
                work,
            )?;
            at += len;
        }
        Ok(())
    }
}
