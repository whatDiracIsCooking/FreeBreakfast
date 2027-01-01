//! Walks one batch of the uniform walk backwards: every root's y, the forward's C′ and poles, every ket's multipliers, and the einsums back.

use std::ops::DerefMut;

use fb_ci::srsi;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::einsum::{Block, permute};

use super::super::held::{Held, HeldField};
use super::super::terms::{BatchOf, Pair, each_tuple, up};
use super::super::uniform::UniformRows;
use super::Sizes;
use crate::class::{Class, one_body, slab_dims, tuples, walked, y_dims};
use crate::class_solve::{Poles, Walk, dispatch, finish_over};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::{BlockSource, Counts, LambdaTarget, slab, slab_adjoint};
use crate::intermediates::adjoint::swapped;
use crate::intermediates::einsum;
use crate::nevpt2::pc::h1e_v_dims;

/// What every batch of the walk reads: the first pair's inputs, every
/// root's T and t1 (`td`, `t1d` a block's extents), Srsi's ket λ and
/// orbital energies on the device, the held set of a fixed walk, the
/// eigenframe's multipliers `cb`, every ket's shifted λ (`lambdas`), the
/// frame's energies `e` and the pencil's `lambda`.
pub(super) struct Batches<'a, S, B> {
    pub(super) gpu: &'a GpuResources,
    pub(super) counts: &'a Counts,
    pub(super) blocks: &'a S,
    pub(super) first: &'a EnergyInputs<'a>,
    pub(super) sizes: Sizes,
    pub(super) td: &'a [usize],
    pub(super) t1d: &'a [usize],
    pub(super) ts: &'a PartMut<'a, f64>,
    pub(super) t1s: &'a PartMut<'a, f64>,
    pub(super) lambdas_d: &'a PartMut<'a, f64>,
    pub(super) ec_d: Part<'a, f64>,
    pub(super) ev_d: Part<'a, f64>,
    pub(super) held: Option<&'a Held<B>>,
    pub(super) report: bool,
    pub(super) cb: &'a [f64],
    pub(super) lambdas: &'a [Vec<f64>],
    pub(super) e: &'a [f64],
    pub(super) lambda: &'a [f64],
    pub(super) dead: &'a Poles,
    pub(super) step: usize,
    pub(super) extent: usize,
}

/// One batch `[b0, b1)` of the extent: its `count` tuples, `rows` a
/// root's share, y's extents `out`, h1e_v's and its dense copy's length.
pub(super) struct Span {
    pub(super) b0: usize,
    pub(super) b1: usize,
    pub(super) nb: usize,
    pub(super) count: usize,
    pub(super) rows: usize,
    pub(super) out: Vec<usize>,
    pub(super) h1e_dims: [usize; 2],
    pub(super) copy: usize,
    pub(super) dense: Block,
}

/// A batch's tenants of the walk's region, in the carve's order.
pub(super) struct BatchTenants<'s> {
    pub(super) y: PartMut<'s, f64>,
    pub(super) y_bar: PartMut<'s, f64>,
    pub(super) a_rows: PartMut<'s, f64>,
    pub(super) w_rows: PartMut<'s, f64>,
    pub(super) ad_rows: PartMut<'s, f64>,
    pub(super) xs: PartMut<'s, f64>,
    pub(super) x_bars: PartMut<'s, f64>,
    pub(super) h1e_copy: PartMut<'s, f64>,
    pub(super) h1e_bar: PartMut<'s, f64>,
    pub(super) work: PartMut<'s, f64>,
}

/// What the batches add to on the device: every root's T̄ and t̄1, M and
/// M_Δ.
pub(super) struct Sums<'a, 's> {
    pub(super) t_bars: &'a mut PartMut<'s, f64>,
    pub(super) t1_bars: &'a mut PartMut<'s, f64>,
    pub(super) mgg: &'a mut PartMut<'s, f64>,
    pub(super) mgg_delta: &'a mut PartMut<'s, f64>,
}

/// The caller's ends a batch reaches: its rows' hook, the first pair's
/// bars and its Λ target.
pub(super) struct Hooks<'a, 'r, 'e, L> {
    pub(super) rows_of: Option<UniformRows<'r>>,
    pub(super) bars: &'a mut EnergyBars<'e>,
    pub(super) lambda: &'a mut L,
}

/// What the batches add to on the host: the eigenframe's C′, every ket's
/// poles, H̄′, the orbital energies' bars and the report's rows; `aw` and
/// `ww` a mode's a and w, a ket each.
pub(super) struct Tally<Y> {
    pub(super) c: Vec<f64>,
    pub(super) poles: Vec<Poles>,
    pub(super) h_frame: Vec<f64>,
    pub(super) core_bar: Vec<f64>,
    pub(super) virt_bar: Vec<f64>,
    pub(super) rep_y: Y,
    pub(super) rep_y_bar: Y,
    pub(super) rep_delta: Y,
    pub(super) aw: Vec<f64>,
    pub(super) ww: Vec<f64>,
}

/// A batch's multipliers, a tuple at a time: what it read (`yh`), its ȳ
/// (`yb`), a, w and (Δ − E) a in the host end, and the sums they join.
struct Tuples<'a> {
    sizes: Sizes,
    rows: usize,
    yh: &'a [f64],
    yb: &'a mut [f64],
    ah: &'a mut [f64],
    wh: &'a mut [f64],
    adh: &'a mut [f64],
    cb: &'a [f64],
    lambdas: &'a [Vec<f64>],
    e: &'a [f64],
    lambda: &'a [f64],
    dead: &'a Poles,
    aw: &'a mut [f64],
    ww: &'a mut [f64],
    h_frame: &'a mut [f64],
    core_bar: &'a mut [f64],
    virt_bar: &'a mut [f64],
}

impl Tuples<'_> {
    /// Tuple `t`'s share of every ket's a, w and ȳ, of H̄′ and of the
    /// orbital energies' bars.
    fn tuple(&mut self, t: usize, pair: Pair, delta: f64, virt: &[usize], core: &[usize]) {
        let Sizes { roots, m, sh, .. } = self.sizes;
        let (rows, yh, cb, e) = (self.rows, self.yh, self.cb, self.e);
        let o = t * m;
        let mut on_delta = 0.0;
        for k in 0..m {
            for ket in 0..roots {
                let yk = &yh[ket * sh * rows..];
                let partner = match pair {
                    Pair::Single(_) => None,
                    Pair::Row(p) => Some(&yk[p * m..p * m + m]),
                    Pair::Exchange => Some(&yk[rows + o..rows + o + m]),
                };
                let own = &yk[o..o + m];
                let scale = own
                    .iter()
                    .chain(partner.into_iter().flatten())
                    .fold(0.0_f64, |a, y| a.max(y.abs()));
                (self.aw[ket], self.ww[ket]) = (0.0, 0.0);
                let den = self.lambdas[ket][k] + delta;
                // A round-off numerator's term carries nothing in
                // C but its first order onto ȳ_N, a_N, whose bra
                // numerators need not vanish with it; on a pole,
                // λ + Δ − e_N at round-off of its terms, nothing.
                let terms = self.lambda[k].abs() + e[ket].abs() + delta.abs();
                if !self.dead.live(own[k], partner.map(|p| p[k]), scale)
                    && !self.dead.live(den, None, terms)
                {
                    continue;
                }
                let g = own[k] / den;
                let w = match pair {
                    Pair::Single(c) => c * g,
                    Pair::Row(_) | Pair::Exchange => 2.0 * g - partner.map_or(0.0, |p| p[k]) / den,
                };
                let q: f64 = (0..roots)
                    .map(|bra| cb[bra * roots + ket] * yh[bra * sh * rows + o + k])
                    .sum();
                let a = q / den;
                (self.aw[ket], self.ww[ket]) = (a, w);
                let at = ket * rows + o + k;
                (self.ah[at], self.wh[at], self.adh[at]) = (a, w, (delta - e[ket]) * a);
                for bra in 0..roots {
                    self.yb[bra * sh * rows + o + k] -= cb[bra * roots + ket] * w;
                }
                let own_at = ket * sh * rows + o + k;
                match pair {
                    Pair::Single(c) => self.yb[own_at] -= c * a,
                    Pair::Row(p) => {
                        self.yb[own_at] -= 2.0 * a;
                        self.yb[ket * sh * rows + p * m + k] += a;
                    }
                    Pair::Exchange => {
                        self.yb[own_at] -= 2.0 * a;
                        self.yb[own_at + rows] += a;
                    }
                }
                on_delta += a * w;
            }
            for x in 0..roots {
                for y in 0..roots {
                    self.h_frame[x * roots + y] -= self.aw[x] * self.ww[y];
                }
            }
        }
        for &i in virt {
            self.virt_bar[i] += on_delta;
        }
        for &i in core {
            self.core_bar[i] -= on_delta;
        }
    }
}

impl<S: BlockSource, B: HeldField> Batches<'_, S, B> {
    /// Si's block of `h1e_v` at the batch.
    fn block_si(&self, span: &Span) -> Block {
        let Sizes { n, nc, .. } = self.sizes;
        Block::of(&[n, nc], &[0, span.b0], &[n, span.nb])
    }

    /// The class's one-body string and its `h1e_v` at the batch, Si's
    /// the dense copy.
    fn one<'x>(
        &'x self,
        span: &Span,
        h1e_copy: &'x PartMut<'_, f64>,
    ) -> Option<(&'static str, Part<'x, f64>)> {
        let Sizes { class, n, nc, .. } = self.sizes;
        let (first, b0, nb) = (self.first, span.b0, span.nb);
        one_body(class).map(|spec| {
            let h1e_v = match class {
                Class::Sr => part(&first.h1e_v_sr, b0 * n, nb * n),
                Class::Si => part(h1e_copy, 0, span.copy),
                _ => part(&first.h1e_v_sir, b0 * nc, nb * nc),
            };
            (spec, h1e_v)
        })
    }

    /// A batch's slabs' length, every walked block's.
    fn slabs_len(&self, nb: usize) -> usize {
        walked(self.sizes.class)
            .iter()
            .map(|w| slab_dims(w.0, self.counts, nb).iter().product::<usize>())
            .sum()
    }

    /// The walk backwards over the extent, `step` a batch: a batch's
    /// extents, its tenants carved off `walk_region`, then its stages,
    /// the host end taken from `walk` for the host terms and put back.
    #[track_caller]
    pub(super) fn run<H, I, Y, L>(
        &self,
        walk_region: &mut PartMut<'_, f64>,
        walk: &mut Walk<'_, '_, H, I>,
        tally: &mut Tally<Y>,
        sums: &mut Sums<'_, '_>,
        hooks: &mut Hooks<'_, '_, '_, L>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
        Y: DerefMut<Target = [f64]>,
        L: LambdaTarget,
    {
        let Sizes {
            class,
            roots,
            n,
            m,
            sh,
            ..
        } = self.sizes;
        let counts = self.counts;
        let on = self.gpu.stream();
        let on_card = class == Class::Srsi;
        let mut b0 = 0;
        while b0 < self.extent {
            let b1 = (b0 + self.step).min(self.extent);
            let nb = b1 - b0;
            let count = tuples(class, counts, nb);
            let rows = count * m;
            let out = y_dims(class, counts, nb, m);
            let (h1e_dims, copy) = h1e_v_dims(class, counts, nb);
            let dense = Block::whole(&[n, nb]);
            let (y, mut rest) = split_at_mut(walk_region, roots * sh * rows);
            let (y_bar, mut rest) = split_at_mut(&mut rest, roots * sh * rows);
            let (a_rows, mut rest) = split_at_mut(&mut rest, roots * rows);
            let (w_rows, mut rest) = split_at_mut(&mut rest, roots * rows);
            let (ad_rows, mut rest) = split_at_mut(&mut rest, roots * rows);
            let (xs, mut rest) = split_at_mut(&mut rest, self.slabs_len(nb));
            let (x_bars, mut rest) = split_at_mut(&mut rest, self.slabs_len(nb));
            let (h1e_copy, mut rest) = split_at_mut(&mut rest, copy);
            let (h1e_bar, work) = split_at_mut(&mut rest, copy);
            let span = Span {
                b0,
                b1,
                nb,
                count,
                rows,
                out,
                h1e_dims,
                copy,
                dense,
            };
            let mut t = BatchTenants {
                y,
                y_bar,
                a_rows,
                w_rows,
                ad_rows,
                xs,
                x_bars,
                h1e_copy,
                h1e_bar,
                work,
            };
            self.forward(&span, &mut t)?;

            // The batch's y on the host, the forward's C′ and poles from it,
            // and the multipliers after it in the host end, each up in turn.
            let all = roots * sh * rows;
            let mut end = fb_mcscf::home(walk.host, "nevpt2 PC's");
            if on_card {
                end = self.srsi_poles(&span, &mut t, end, &mut tally.poles)?;
            }
            end = turn_read!(on.download(end, &part(&t.y, 0, all))?)?;
            self.host_terms(&span, &mut end, tally, hooks.rows_of.as_mut());
            let ups = if self.held.is_some() { 1 } else { 4 };
            for (dst, from) in [
                (&mut t.y_bar, all),
                (&mut t.a_rows, 2 * all),
                (&mut t.w_rows, 2 * all + roots * rows),
                (&mut t.ad_rows, 2 * all + 2 * roots * rows),
            ]
            .into_iter()
            .take(ups)
            {
                end = up(on, dst, end, from)?;
            }
            *walk.host = Some(end);

            self.accumulate_m(&span, &t, sums)?;
            self.one_body_back(&span, &mut t, sums, hooks.bars)?;
            self.slabs_back(&span, &mut t, sums, hooks.lambda)?;
            b0 = b1;
        }
        Ok(())
    }

    /// Every root's y of the batch: each walked slab against its T, and
    /// `h1e_v` against its t1.
    #[track_caller]
    pub(super) fn forward(&self, span: &Span, room: &mut BatchTenants<'_>) -> Status {
        let Sizes {
            class,
            roots,
            d,
            m,
            n1,
            sh,
            t_len,
            ..
        } = self.sizes;
        let (gpu, counts, first) = (self.gpu, self.counts, self.first);
        let (b0, b1, nb, rows) = (span.b0, span.b1, span.nb, span.rows);
        let (out, td, t1d) = (&span.out, self.td, self.t1d);
        let on = gpu.stream();
        on.zero(&mut room.y)?;
        let mut at = 0;
        for &(block, spec, share, tb) in walked(class) {
            let dims = slab_dims(block, counts, nb);
            let len = dims.iter().product::<usize>();
            let mut x = part_mut(&mut room.xs, at, len);
            slab(
                gpu,
                counts,
                self.blocks,
                block,
                b0..b1,
                &mut x,
                &mut room.work,
            )?;
            let x = part(&x, 0, len);
            for r in 0..roots {
                let t = part(self.ts, r * d * m + tb * (d / 2) * m, t_len);
                let ops = [(x, &dims[..]), (t, td)];
                let mut yo = part_mut(&mut room.y, (r * sh + share) * rows, rows);
                einsum(gpu, spec, &ops, None, 1.0, (&mut yo, out), &mut room.work)?;
            }
            at += len;
        }
        if class == Class::Si {
            let from = (&first.h1e_v_si, &self.block_si(span));
            permute(gpu, 1.0, from, 0.0, (&mut room.h1e_copy, &span.dense))?;
        }
        if let Some((spec, h1e_v)) = self.one(span, &room.h1e_copy) {
            for r in 0..roots {
                let t1 = part(self.t1s, r * n1 * m, n1 * m);
                let ops = [(h1e_v, &span.h1e_dims[..]), (t1, t1d)];
                let mut yo = part_mut(&mut room.y, r * sh * rows, rows);
                einsum(gpu, spec, &ops, None, 1.0, (&mut yo, out), &mut room.work)?;
            }
        }
        Ok(())
    }

    /// Srsi's poles of the batch, every ket's on the device
    /// (`fb_ci::srsi::finish`): its fields a row each, down at once
    /// through `end` and merged into `poles`.
    #[track_caller]
    pub(super) fn srsi_poles<H>(
        &self,
        span: &Span,
        room: &mut BatchTenants<'_>,
        mut end: H,
        poles: &mut [Poles],
    ) -> Result<H>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let Sizes {
            roots,
            m,
            nc,
            nv,
            sh,
            ..
        } = self.sizes;
        let (gpu, b0, b1, nb, rows) = (self.gpu, span.b0, span.b1, span.nb, span.rows);
        let on = gpu.stream();
        let (mut partials, mut fields) =
            split_at_mut(&mut room.work, srsi::finish_workspace_len((nc, nv), nb));
        for (ket, of) in poles.iter().enumerate() {
            let own = part(&room.y, ket * sh * rows, sh * rows);
            let at = ket * srsi::FINISH_FIELDS;
            srsi::finish(
                gpu,
                (nc, nv),
                (b0, b1),
                &own,
                &part(self.lambdas_d, ket * m, m),
                (&self.ec_d, &self.ev_d),
                of.dead(),
                &mut partials,
                &mut part_mut(&mut fields, at, srsi::FINISH_FIELDS),
            )?;
        }
        let fields = part(&fields, 0, roots * srsi::FINISH_FIELDS);
        end = turn_read!(on.download(end, &fields)?)?;
        for (f, of) in end.chunks(srsi::FINISH_FIELDS).zip(poles.iter_mut()) {
            of.merge((f[3], f[4]), (f[5], f[6]), f[7]);
        }
        Ok(end)
    }

    /// The first pair's orbital energies, core then virtual.
    fn energies(&self) -> (&[f64], &[f64]) {
        (self.first.e_core, self.first.e_virt)
    }

    /// The forward's C′ of the batch's y on the host, `yh`, and every
    /// ket's poles from it where the device did not form them.
    fn overlaps<Y>(&self, span: &Span, yh: &[f64], tally: &mut Tally<Y>) {
        let Sizes {
            class,
            roots,
            big,
            sh,
            ..
        } = self.sizes;
        let (counts, energies) = (self.counts, self.energies());
        let (b0, b1, rows) = (span.b0, span.b1, span.rows);
        let on_card = class == Class::Srsi;
        for ket in 0..roots {
            let own = &yh[ket * sh * rows..(ket + 1) * sh * rows];
            let mut skip = 0.0;
            if !on_card {
                finish_over(
                    counts,
                    energies,
                    class,
                    (b0, b1),
                    own,
                    &self.lambdas[ket],
                    &mut skip,
                    None,
                    None,
                    &mut tally.poles[ket],
                );
            }
            for bra in 0..roots {
                let of = &yh[bra * sh * rows..bra * sh * rows + rows];
                finish_over(
                    counts,
                    energies,
                    class,
                    (b0, b1),
                    own,
                    &self.lambdas[ket],
                    &mut skip,
                    None,
                    Some((of, &mut tally.c[bra * roots + ket])),
                    &mut Poles::uniform(big),
                );
            }
        }
    }

    /// The batch's host terms in the host end `end`, y at its head: the
    /// forward's C′ and poles, then every ket's multipliers onto every
    /// root's ȳ, a, w and (Δ − E) a after it (the walk's own, `rows_of`'s
    /// or the held set's ȳ), and the report's rows.
    pub(super) fn host_terms<Y>(
        &self,
        span: &Span,
        end: &mut [f64],
        tally: &mut Tally<Y>,
        rows_of: Option<&mut UniformRows<'_>>,
    ) where
        Y: DerefMut<Target = [f64]>,
    {
        let Sizes {
            class,
            roots,
            total,
            m,
            sh,
            ..
        } = self.sizes;
        let (counts, (ec, ev)) = (self.counts, self.energies());
        let (b0, b1, count, rows) = (span.b0, span.b1, span.count, span.rows);
        let of_batch = BatchOf {
            counts,
            ec,
            ev,
            class,
            b0,
            b1,
        };
        let all = roots * sh * rows;
        let (yh, rest) = end.split_at_mut(all);
        self.overlaps(span, yh, tally);
        let (yb, rest) = rest.split_at_mut(all);
        let (ah, rest) = rest.split_at_mut(roots * rows);
        let (wh, rest) = rest.split_at_mut(roots * rows);
        let adh = &mut rest[..roots * rows];
        yb.fill(0.0);
        ah.fill(0.0);
        wh.fill(0.0);
        adh.fill(0.0);
        let yh = &*yh;
        let t0 = tuples(class, counts, b0);
        if self.report {
            each_tuple(&of_batch, &mut |t, _, delta, _, _| {
                tally.rep_delta[t0 + t] = delta;
            });
        }
        match (self.held, rows_of) {
            (None, _) => {
                let mut of = Tuples {
                    sizes: self.sizes,
                    rows,
                    yh,
                    yb,
                    ah,
                    wh,
                    adh,
                    cb: self.cb,
                    lambdas: self.lambdas,
                    e: self.e,
                    lambda: self.lambda,
                    dead: self.dead,
                    aw: &mut tally.aw,
                    ww: &mut tally.ww,
                    h_frame: &mut tally.h_frame,
                    core_bar: &mut tally.core_bar,
                    virt_bar: &mut tally.virt_bar,
                };
                let mut tuple =
                    |t: usize, pair: Pair, delta: f64, virt: &[usize], core: &[usize]| {
                        of.tuple(t, pair, delta, virt, core);
                    };
                each_tuple(&of_batch, &mut tuple);
            }
            (Some(_), Some(rows_of)) => rows_of(t0..t0 + count, yh, yb),
            (Some(held), None) => {
                for (r, run) in yb.chunks_mut(rows).enumerate() {
                    let from = (r * total + t0) * m;
                    run.copy_from_slice(&held.y_bar.host()[from..from + rows]);
                }
            }
        }
        if self.report {
            for (r, (got, bar)) in yh.chunks(rows).zip(yb.chunks(rows)).enumerate() {
                let from = (r * total + t0) * m;
                tally.rep_y[from..from + rows].copy_from_slice(got);
                tally.rep_y_bar[from..from + rows].copy_from_slice(bar);
            }
        }
    }

    /// M += Σ_N Σ_t a_t w_tᵀ and M_Δ += Σ_N Σ_t (Δ_t − E_N) a_t w_tᵀ,
    /// every ket's rows one m × (n count) column-major run; nothing of a
    /// fixed walk.
    #[track_caller]
    pub(super) fn accumulate_m(
        &self,
        span: &Span,
        room: &BatchTenants<'_>,
        sums: &mut Sums<'_, '_>,
    ) -> Status {
        let Sizes {
            class, roots, mi, ..
        } = self.sizes;
        let (count, rows) = (span.count, span.rows);
        if rows > 0 && self.held.is_none() {
            let ci = dispatch(class, roots * count)?;
            let w = part(&room.w_rows, 0, roots * rows);
            for (of, to) in [
                (part(&room.a_rows, 0, roots * rows), &mut *sums.mgg),
                (part(&room.ad_rows, 0, roots * rows), &mut *sums.mgg_delta),
            ] {
                self.gpu
                    .gemm(OP_N, OP_T, mi, mi, ci, 1.0, &of, mi, &w, mi, 1.0, to, mi)?;
            }
        }
        Ok(())
    }

    /// The one-body einsum backwards: every root's t̄1 and `h1e_v`'s bar
    /// onto `bars` (Si's on its dense copy, permuted back).
    #[track_caller]
    pub(super) fn one_body_back(
        &self,
        span: &Span,
        room: &mut BatchTenants<'_>,
        sums: &mut Sums<'_, '_>,
        bars: &mut EnergyBars<'_>,
    ) -> Status {
        let Sizes {
            class,
            roots,
            m,
            n,
            nc,
            n1,
            sh,
            ..
        } = self.sizes;
        let gpu = self.gpu;
        let (b0, nb, rows) = (span.b0, span.nb, span.rows);
        let (out, h1e_dims, t1d) = (&span.out, &span.h1e_dims, self.t1d);
        let on = gpu.stream();
        if let Some((spec, h1e_v)) = self.one(span, &room.h1e_copy) {
            let (rows_of, of_t1) = (swapped(spec, 0)?, swapped(spec, 1)?);
            if class == Class::Si {
                on.zero(&mut room.h1e_bar)?;
            }
            for r in 0..roots {
                let bar = (part(&room.y_bar, r * sh * rows, rows), &out[..]);
                let ops = [bar, (h1e_v, &h1e_dims[..])];
                let mut to = part_mut(sums.t1_bars, r * n1 * m, n1 * m);
                einsum(gpu, &of_t1, &ops, None, 1.0, (&mut to, t1d), &mut room.work)?;
                let ops = [bar, (part(self.t1s, r * n1 * m, n1 * m), t1d)];
                match class {
                    Class::Sr => {
                        let mut to = part_mut(&mut bars.h1e_v_sr, b0 * n, nb * n);
                        einsum(
                            gpu,
                            &rows_of,
                            &ops,
                            None,
                            1.0,
                            (&mut to, h1e_dims),
                            &mut room.work,
                        )?;
                    }
                    Class::Si => {
                        let to = (&mut room.h1e_bar, &h1e_dims[..]);
                        einsum(gpu, &rows_of, &ops, None, 1.0, to, &mut room.work)?;
                    }
                    _ => {
                        let mut to = part_mut(&mut bars.h1e_v_sir, b0 * nc, nb * nc);
                        einsum(
                            gpu,
                            &rows_of,
                            &ops,
                            None,
                            1.0,
                            (&mut to, h1e_dims),
                            &mut room.work,
                        )?;
                    }
                }
            }
            if class == Class::Si {
                let from = (&room.h1e_bar, &span.dense);
                permute(
                    gpu,
                    1.0,
                    from,
                    1.0,
                    (&mut bars.h1e_v_si, &self.block_si(span)),
                )?;
            }
        }
        Ok(())
    }

    /// The slab einsums backwards: every root's T̄, and each slab's bar
    /// onto `lambda`.
    #[track_caller]
    pub(super) fn slabs_back(
        &self,
        span: &Span,
        room: &mut BatchTenants<'_>,
        sums: &mut Sums<'_, '_>,
        lambda: &mut impl LambdaTarget,
    ) -> Status {
        let Sizes {
            class,
            roots,
            d,
            m,
            sh,
            t_len,
            ..
        } = self.sizes;
        let (gpu, counts) = (self.gpu, self.counts);
        let (b0, b1, nb, rows) = (span.b0, span.b1, span.nb, span.rows);
        let (out, td) = (&span.out, self.td);
        let on = gpu.stream();
        on.zero(&mut room.x_bars)?;
        let mut at = 0;
        for &(block, spec, share, tb) in walked(class) {
            let dims = slab_dims(block, counts, nb);
            let len = dims.iter().product::<usize>();
            let x = (part(&room.xs, at, len), &dims[..]);
            let mut x_bar = part_mut(&mut room.x_bars, at, len);
            for r in 0..roots {
                let bar = (part(&room.y_bar, (r * sh + share) * rows, rows), &out[..]);
                let block_at = r * d * m + tb * (d / 2) * m;
                let mut tb_bar = part_mut(sums.t_bars, block_at, t_len);
                einsum(
                    gpu,
                    &swapped(spec, 1)?,
                    &[bar, x],
                    None,
                    1.0,
                    (&mut tb_bar, td),
                    &mut room.work,
                )?;
                let t = (part(self.ts, block_at, t_len), td);
                einsum(
                    gpu,
                    &swapped(spec, 0)?,
                    &[bar, t],
                    None,
                    1.0,
                    (&mut x_bar, &dims),
                    &mut room.work,
                )?;
            }
            let x_bar = part(&x_bar, 0, len);
            slab_adjoint(
                gpu,
                counts,
                self.blocks,
                block,
                b0..b1,
                &x_bar,
                &mut *lambda,
                &mut room.work,
            )?;
            at += len;
        }
        Ok(())
    }
}
