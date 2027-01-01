//! Runs a carved walk's phases in order: the ket's solve, the bras' T, the batches, and each seed's bars after them.

use std::ops::DerefMut;

use fb_ci::srsi;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};

use super::super::held::{Held, HeldField, Report, Rows, matrices_len, transition_matrices_len};
use super::super::one_class::{Order, build};
use super::bars::{After, Scratch, SeedBars};
use super::batches::{Batches, Carried, Seeds};
use super::bras::BrasT;
use super::solve::{FixedT, held_solve, keep_matrices, lend_rows, report_solve, u_onto};
use super::totals::{Totals, held_sums, kept_span, report_sums, srsi_tail};
use super::{Back, Fixed, Kept, Of, Out};
use crate::class::{Class, shares, t_dims, t1_dims, tuples};
use crate::class_solve::{ClassEnergy, Solved, Walk, dispatch};
use crate::integrals::{BlockSource, LambdaTarget};
use crate::intermediates::Intermediate;
use crate::intermediates::adjoint::offsets;

/// What every phase of a carved walk reads: the class and how it is
/// walked, a fixed walk's held set, the batch's `step` over `extent`,
/// the class's order `d` and one-body rows `n1`, and its
/// intermediates' and each bra's lists and lengths.
pub(super) struct Phases<'a, 'k, 'i, BL, B> {
    pub(super) gpu: &'a GpuResources,
    pub(super) of: &'a Of<'a, 'k, 'i, BL>,
    pub(super) fixed: Option<Fixed<'a, B>>,
    pub(super) report: bool,
    pub(super) step: usize,
    pub(super) extent: usize,
    pub(super) d: usize,
    pub(super) n1: usize,
    pub(super) di: i32,
    pub(super) built: &'a [Intermediate],
    pub(super) lens: Vec<usize>,
    pub(super) tbuilt: &'a [Intermediate],
    pub(super) tlens: Vec<usize>,
}

/// The scratch's tenants, in order: the intermediates and each seed's
/// bars on them, T, t1 and U, each seed's T̄, t̄1, M and M_Δ, each
/// bra's intermediates, T and t1 and each seed's bars on them, and the
/// region the phases carve in turn.
pub(super) struct Carved<'c> {
    pub(super) made: PartMut<'c, f64>,
    pub(super) made_bar: PartMut<'c, f64>,
    pub(super) t: PartMut<'c, f64>,
    pub(super) t1: PartMut<'c, f64>,
    pub(super) u: PartMut<'c, f64>,
    pub(super) t_bars: PartMut<'c, f64>,
    pub(super) t1_bars: PartMut<'c, f64>,
    pub(super) mggs: PartMut<'c, f64>,
    pub(super) mgg_deltas: PartMut<'c, f64>,
    pub(super) b_made: PartMut<'c, f64>,
    pub(super) b_made_bar: PartMut<'c, f64>,
    pub(super) b_t: PartMut<'c, f64>,
    pub(super) b_t1: PartMut<'c, f64>,
    pub(super) b_t_bar: PartMut<'c, f64>,
    pub(super) b_t1_bar: PartMut<'c, f64>,
    pub(super) region: PartMut<'c, f64>,
}

/// What the phases share beside the tenants: the walk's host ends, the
/// eigensolves' flag and the report.
struct Ends<'s, 'w, 'a, H, I, N, S> {
    walk: &'s mut Walk<'w, 'a, H, I>,
    info: &'s mut N,
    seen: &'s mut Held<S>,
}

/// The solve the walk runs at, of `m` kept modes.
struct Modes {
    solved: Solved,
    m: usize,
    mi: i32,
}

/// The intermediate `which` of `built` in `made`, at `offs` of `lens`.
fn getter<'m>(
    made: &'m Part<'_, f64>,
    built: &'m [Intermediate],
    offs: &'m [usize],
    lens: &'m [usize],
) -> impl Fn(Intermediate) -> Part<'m, f64> {
    move |which: Intermediate| -> Part<'m, f64> {
        let j = built.iter().position(|&b| b == which).unwrap_or(0);
        part(made, offs[j], lens[j])
    }
}

impl<'a, BL: BlockSource, B: HeldField> Phases<'a, '_, '_, BL, B> {
    /// The phases over the tenants `c`, in order, and the poles' check
    /// and the sums' close between the batches and the seeds' bars.
    #[track_caller]
    pub(super) fn walk_carved<R, H, I, L, P, N>(
        &self,
        mut c: Carved<'_>,
        mut walk: Walk<'_, '_, H, I>,
        info: &mut N,
        batched: Option<&mut dyn Rows<H>>,
        mut kept: Kept<'_, '_, R>,
        mut out: Out<'_, '_, P, L>,
    ) -> Result<Back<R::Buf>>
    where
        R: Report,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
        L: LambdaTarget,
        P: DeviceSliceMut<f64>,
        N: DeviceSliceMut<i32>,
    {
        let (gpu, class, counts, ket) = (self.gpu, self.of.class, self.of.counts, self.of.ket);
        let held = self.held();
        let mut seen = Held::empty();
        let mut ends = Ends {
            walk: &mut walk,
            info,
            seen: &mut seen,
        };
        let modes = self.solve_phase(&mut c, &mut ends, &mut kept)?;
        self.bras_phase(&mut c, &modes, &mut ends, &mut kept)?;
        let mut totals = self.loop_phase(&mut c, &modes, &mut ends, batched, &mut out)?;
        let m = modes.m;
        if held.is_none() {
            totals.weigh(counts, ket, &self.bra_weights());
        }
        // A fixed walk's bars divide by no λ + Δ: only a solve meets a pole.
        if held.is_none() {
            totals.poles.check(class, self.d)?;
        }
        if let Some(h) = held {
            let host = &mut *ends.walk.host;
            held_sums(gpu, h, host, &mut c.mggs, &mut c.mgg_deltas, m)?;
        }
        if self.report && held.is_none() {
            let (mggs, mgg_deltas) = (&c.mggs, &c.mgg_deltas);
            report_sums(ends.walk, &kept.rep, mggs, mgg_deltas, m, ends.seen)?;
        }
        let (own, couplings) = self.after_phase(&mut c, &modes, &mut ends, totals, &mut out)?;
        Ok(Back {
            own,
            couplings,
            held: seen,
        })
    }

    /// A fixed walk's held set.
    fn held(&self) -> Option<&'a Held<B>> {
        self.fixed.as_ref().map(|f| f.held)
    }

    /// The doubles of the ket's matrices and of a bra's, which lie one
    /// after another in the held matrices and the kept ones.
    fn bras_lens(&self) -> (usize, usize) {
        let (class, counts) = (self.of.class, self.of.counts);
        (
            matrices_len(class, counts),
            transition_matrices_len(class, counts),
        )
    }

    /// The held matrices when they hold each bra's too (a walk at the
    /// base inputs).
    fn held_bras(&self) -> Option<&Part<'a, f64>> {
        let (own_len, bra_len) = self.bras_lens();
        let nbra = self.of.ket.bras.len();
        match &self.fixed {
            Some(Fixed { mats: Some(x), .. }) if x.len() == own_len + nbra * bra_len => Some(x),
            _ => None,
        }
    }

    /// Each seed's bras' weights.
    fn bra_weights(&self) -> Vec<Vec<f64>> {
        let ket = self.of.ket;
        (0..ket.weights.len())
            .map(|s| ket.bras.iter().map(|b| b.weights[s]).collect())
            .collect()
    }

    /// The ket's intermediates and its solve onto the tenants: T and
    /// t1, U, a fixed walk's from the held set, and the report's fields
    /// and rows.
    #[track_caller]
    fn solve_phase<R, H, I, N>(
        &self,
        c: &mut Carved<'_>,
        ends: &mut Ends<'_, '_, '_, H, I, N, R::Buf>,
        kept: &mut Kept<'_, '_, R>,
    ) -> Result<Modes>
    where
        R: Report,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
        N: DeviceSliceMut<i32>,
    {
        let (gpu, class, counts, ket) = (self.gpu, self.of.class, self.of.counts, self.of.ket);
        let (d, n1, di, floor) = (self.d, self.n1, self.di, self.of.floor);
        let (n, nbra, extent) = (counts.act, ket.bras.len(), self.extent);
        let (held, report, rep) = (self.held(), self.report, &kept.rep);
        let (walk, info, seen) = (&mut *ends.walk, &mut *ends.info, &mut *ends.seen);
        let (t, t1, region) = (&mut c.t, &mut c.t1, &mut c.region);
        let (built, lens) = (self.built, &self.lens[..]);
        let made_len: usize = lens.iter().sum();
        // The intermediates, each after those it reads, as the forward's.
        build(
            gpu,
            n,
            ket.inputs,
            Order {
                built,
                lens,
                transition: false,
            },
            &mut c.made,
            region,
        )?;
        let made = part(&c.made, 0, made_len);
        let offs = offsets(lens);
        let get = getter(&made, built, &offs, lens);

        // The forward's solve: T and t1, and λ, the cut and U on the host.
        let solved = match &self.fixed {
            None => {
                // U stays on the device, read into the report from its
                // tenant below: d·m doubles, past the allocation record at
                // n_act = 8.
                let solved = walk.solve_class(
                    class,
                    &get,
                    d,
                    floor,
                    (&mut *t, &mut *t1),
                    region,
                    false,
                    info,
                )?;
                if let Some(keep) = kept.keep.as_deref_mut() {
                    keep_matrices(gpu, keep, &*region, d, n1)?;
                }
                if report {
                    report_solve(walk, rep, &*region, d, seen)?;
                }
                solved
            }
            Some(f) => held_solve(f.held, d),
        };
        let m = solved.lambda.len();
        let mi = dispatch(class, m)?;
        let mut u = part_mut(&mut c.u, 0, d * m);
        u_onto(gpu, held, walk.host, &mut u, &*region, d, m)?;
        let u = part(&u, 0, d * m);
        if report && held.is_none() {
            seen.u = walk.read(&u, |x| rep.hold("U", x))??;
        }
        if let Some(f) = &self.fixed {
            FixedT {
                class,
                get: &get,
                mats: f.mats.as_ref(),
                u,
                d,
                n1,
                m,
                di,
                mi,
            }
            .form_fixed(walk, t, t1, region)?;
        }
        let rows_all = tuples(class, counts, extent) * m;
        let sh_all = shares(class);
        if report {
            let count = tuples(class, counts, extent);
            let own = held.is_none();
            lend_rows(rep, sh_all, nbra, rows_all, count, own, seen)?;
        }
        Ok(Modes { solved, m, mi })
    }

    /// Every seed's bars zeroed, then each bra's T = Sᵀ U and
    /// t1 = S₁ᵀ U over its transition metrics, as the forward's
    /// transition entry (`class_solve::coupling`, "A transition entry").
    #[track_caller]
    fn bras_phase<R, H, I, N>(
        &self,
        c: &mut Carved<'_>,
        modes: &Modes,
        ends: &mut Ends<'_, '_, '_, H, I, N, R::Buf>,
        kept: &mut Kept<'_, '_, R>,
    ) -> Status
    where
        R: Report,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (gpu, class, counts, ket) = (self.gpu, self.of.class, self.of.counts, self.of.ket);
        let (d, di, m, mi) = (self.d, self.di, modes.m, modes.mi);
        let (nbra, held) = (ket.bras.len(), self.held());
        let on = gpu.stream();
        on.zero(&mut c.made_bar)?;
        on.zero(&mut c.t_bars)?;
        on.zero(&mut c.t1_bars)?;
        on.zero(&mut c.mggs)?;
        on.zero(&mut c.mgg_deltas)?;
        let toffs = offsets(&self.tlens);
        on.zero(&mut c.b_made_bar)?;
        on.zero(&mut c.b_t_bar)?;
        on.zero(&mut c.b_t1_bar)?;
        // Each bra's S^(J,I) and S₁^(J,I) after the ket's matrices: read from
        // the held matrices when they hold them (a walk at the base inputs),
        // else built and, into `keep` when it holds them, kept.
        let (own_len, bra_len) = self.bras_lens();
        let held_bras = self.held_bras();
        let keep = kept.keep.take();
        let keep_bras = keep.filter(|k| held.is_none() && k.len() >= own_len + nbra * bra_len);
        let u = part(&c.u, 0, d * m);
        BrasT {
            gpu,
            class,
            counts,
            ket,
            tbuilt: self.tbuilt,
            tlens: &self.tlens,
            toffs: &toffs,
            own_len,
            bra_len,
            held_bras,
            u,
            m,
            di,
            mi,
        }
        .form(
            ends.walk,
            keep_bras,
            &mut c.b_made,
            &mut c.b_t,
            &mut c.b_t1,
            &mut c.region,
        )
    }

    /// The walk backwards over the batches: its set-up, Srsi's tenants
    /// at the region's tail, the batches, and Srsi's sums down; the
    /// walk's host-side sums.
    #[track_caller]
    fn loop_phase<H, I, N, S, P, L>(
        &self,
        c: &mut Carved<'_>,
        modes: &Modes,
        ends: &mut Ends<'_, '_, '_, H, I, N, S>,
        batched: Option<&mut dyn Rows<H>>,
        out: &mut Out<'_, '_, P, L>,
    ) -> Result<Totals>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
        S: DerefMut<Target = [f64]>,
        L: LambdaTarget,
    {
        let (gpu, class, counts, ket) = (self.gpu, self.of.class, self.of.counts, self.of.ket);
        let (d, n1, m, mi, solved) = (self.d, self.n1, modes.m, modes.mi, &modes.solved);
        let (n, nc, nbra, k) = (counts.act, counts.core, ket.bras.len(), ket.weights.len());
        let (held, extent) = (self.held(), self.extent);
        let b_t = part(&c.b_t, 0, nbra * d * d);
        let b_t1 = part(&c.b_t1, 0, nbra * d * n1);
        // The walk backwards. Sir's second slab reads T's second block.
        let td = t_dims(class, n, m);
        let t_len: usize = td.iter().product();
        let t = part(&c.t, 0, d * m);
        let t1d = t1_dims(class, n, m);
        let t1p = part(&c.t1, 0, n1 * m);
        // Each seed's bras' weights, couplings and orbital energies' bars.
        let weights = self.bra_weights();
        let mut totals = Totals::start(counts, nbra, k, held);
        // Srsi's finish and terms run on the device (`fb_ci::srsi`), so y
        // stays there but for a report or a caller's rows: λ, the orbital
        // energies and the terms' running sums at the region's tail.
        let (nv, on_card) = (counts.virt, class == Class::Srsi);
        let held_len = match on_card {
            true => m + nc + nv + srsi::sums_len((nc, nv), nbra),
            false => 0,
        };
        let cut = c.region.len() - held_len;
        let (mut walk_region, mut held_srsi) = split_at_mut(&mut c.region, cut);
        let (mut lambda_d, mut rest) = split_at_mut(&mut held_srsi, if on_card { m } else { 0 });
        let (mut ec_d, mut rest) = split_at_mut(&mut rest, if on_card { nc } else { 0 });
        let (mut ev_d, mut sums) = split_at_mut(&mut rest, if on_card { nv } else { 0 });
        if on_card {
            let walk = &mut *ends.walk;
            srsi_tail(walk, solved, &mut lambda_d, &mut ec_d, &mut ev_d, &mut sums)?;
        }
        let batches = Batches {
            gpu,
            class,
            counts,
            blocks: self.of.blocks,
            ket,
            held,
            report: self.report,
            solved,
            d,
            n1,
            m,
            mi,
            t,
            t1p,
            b_t,
            b_t1,
            td,
            t_len,
            t1d,
            weights: &weights,
            lambda_d: part(&lambda_d, 0, lambda_d.len()),
            ec_d: part(&ec_d, 0, ec_d.len()),
            ev_d: part(&ev_d, 0, ev_d.len()),
            rows_all: tuples(class, counts, extent) * m,
        };
        let mut carried = Carried {
            walk: &mut *ends.walk,
            totals: &mut totals,
            seen: &mut *ends.seen,
            batched,
            sums: &mut sums,
        };
        let mut seeds = Seeds {
            mggs: &mut c.mggs,
            mgg_deltas: &mut c.mgg_deltas,
            t_bars: &mut c.t_bars,
            t1_bars: &mut c.t1_bars,
            b_t_bar: &mut c.b_t_bar,
            b_t1_bar: &mut c.b_t1_bar,
            bars: &mut *out.bars,
            lambdas: &mut *out.lambdas,
        };
        batches.run(
            self.step,
            extent,
            &mut walk_region,
            &mut carried,
            &mut seeds,
        )?;
        if on_card && held.is_none() {
            totals.down(ends.walk, &sums, nbra)?;
        }
        Ok(totals)
    }

    /// The kept span's basis, each seed's bars after the walk with its
    /// orbital energies' bars, and the walk's return.
    #[track_caller]
    fn after_phase<H, I, N, S, P, L>(
        &self,
        c: &mut Carved<'_>,
        modes: &Modes,
        ends: &mut Ends<'_, '_, '_, H, I, N, S>,
        totals: Totals,
        out: &mut Out<'_, '_, P, L>,
    ) -> Result<(ClassEnergy, Vec<Vec<f64>>)>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
        N: DeviceSliceMut<i32>,
        P: DeviceSliceMut<f64>,
    {
        let (gpu, class, counts, ket) = (self.gpu, self.of.class, self.of.counts, self.of.ket);
        let (d, n1, m, mi, solved) = (self.d, self.n1, modes.m, modes.mi, &modes.solved);
        let (nbra, held) = (ket.bras.len(), self.held());
        let (walk, info) = (&mut *ends.walk, &mut *ends.info);
        let (made_len, tmade_len): (usize, usize) =
            (self.lens.iter().sum(), self.tlens.iter().sum());
        let b_made = part(&c.b_made, 0, nbra * tmade_len);
        let made = part(&c.made, 0, made_len);
        let (offs, toffs) = (offsets(&self.lens), offsets(&self.tlens));
        let get = getter(&made, self.built, &offs, &self.lens);
        let (own_len, bra_len) = self.bras_lens();
        // The kept span's basis where the cut drops a mode, S, K, V, S₁
        // and σ, once for every seed (the module's "The kept span's
        // rotation").
        let spans = held.is_none() && solved.dropped > 0;
        let (basis, mut region, sigma) = kept_span(walk, class, &get, spans, &mut c.region, info)?;
        let after = After {
            gpu,
            class,
            counts,
            ket,
            held,
            mats: self.fixed.as_ref().and_then(|f| f.mats.as_ref()),
            get: &get,
            u: part(&c.u, 0, d * m),
            m,
            di: self.di,
            mi,
            dropped: solved.dropped,
            built: self.built,
            made,
            lens: &self.lens,
            tbuilt: self.tbuilt,
            b_made,
            tlens: &self.tlens,
            toffs: &toffs,
            own_len,
            bra_len,
            held_bras: self.held_bras(),
            spans,
            basis: part(&basis, 0, basis.len()),
            sigma: &sigma,
            plen: out.plen,
        };
        for (s, bars) in out.bars.iter_mut().enumerate() {
            let of = SeedBars {
                t_bar: part(&c.t_bars, s * d * d, d * m),
                t1_bar: part(&c.t1_bars, s * d * n1, n1 * m),
                mgg: part(&c.mggs, s * d * d, m * m),
                mgg_delta: part(&c.mgg_deltas, s * d * d, m * m),
                b_t_bar: part(&c.b_t_bar, s * nbra * d * d, nbra * d * d),
                b_t1_bar: part(&c.b_t1_bar, s * nbra * d * n1, nbra * d * n1),
            };
            let mut room = Scratch {
                region: &mut region,
                made_bar: &mut c.made_bar,
                b_made_bar: &mut c.b_made_bar,
                pair_bars: &mut *out.pair_bars,
            };
            after.seed(s, &of, walk, &mut room, bars)?;
            for (to, v) in bars.e_core.iter_mut().zip(&totals.core_bars[s]) {
                *to += v;
            }
            for (to, v) in bars.e_virt.iter_mut().zip(&totals.virt_bars[s]) {
                *to += v;
            }
        }
        let held_sigma = held.map(|h| &h.sigma);
        Ok(totals.close(solved, held_sigma, self.report, ends.seen))
    }
}
