//! Runs the uniform walk's phases over its stack in order: the pencil, the batches backwards, and the bars after them.

use std::ops::DerefMut;

use fb_core::error_handling::Result;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, PartMut, part, split_at_mut,
};

use super::super::held::{Held, HeldField, Report};
use super::super::uniform::UniformRows;
use super::bars::{After, SpanReport, StackBars};
use super::batch::{Batches, Hooks, Sums, Tally};
use super::frame::{energies_from_frame, h_from_frame};
use super::report::held_report;
use super::solve::{pencil_or_held, t_and_zeros};
use super::{Sizes, Stack, Stacked};
use crate::class::{Class, n1, shares, sizes, t_dims, t1_dims, tuples};
use crate::integrals::{BlockSource, Counts, LambdaTarget};
use crate::nevpt2::pc::{ClassEnergy, Poles, Solved, Walk, dispatch, stack};
use crate::nevpt2::sc::EnergyInputs;
use crate::nevpt2::sc_adjoint::EnergyBars;

/// What every phase of the walk reads: the class and its blocks, every
/// pair's inputs, a fixed walk's held set, the cut's floor, the report,
/// the batch's `step`, the BLAS extents of the stack (`bigi`) and of a
/// state's block (`di`), and the frame: its H (`hc`), energies `e` and
/// vectors `v`, and the multipliers in it (`cb`).
pub(super) struct Phases<'a, S, B, R> {
    pub(super) gpu: &'a GpuResources,
    pub(super) class: Class,
    pub(super) counts: &'a Counts,
    pub(super) blocks: &'a S,
    pub(super) pairs: &'a [&'a EnergyInputs<'a>],
    pub(super) held: Option<&'a Held<B>>,
    pub(super) floor: f64,
    pub(super) rep: R,
    pub(super) step: usize,
    pub(super) bigi: i32,
    pub(super) di: i32,
    pub(super) hc: Vec<f64>,
    pub(super) e: Vec<f64>,
    pub(super) v: Vec<f64>,
    pub(super) cb: Vec<f64>,
}

/// The caller's ends the phases reach: its rows' hook, every pair's
/// bars, h̄, its Λ target and the eigensolves' flag.
pub(super) struct Ends<'a, 'r, 'e, L, N> {
    pub(super) rows_of: Option<UniformRows<'r>>,
    pub(super) bars: &'a mut [EnergyBars<'e>],
    pub(super) h_bar: &'a mut [f64],
    pub(super) lambda: L,
    pub(super) info: &'a mut N,
}

/// The pencil the walk runs at, and the walk's extents with its kept
/// modes.
struct Modes {
    solved: Solved,
    sizes: Sizes,
}

impl<S: BlockSource, B: HeldField, R: Report> Phases<'_, S, B, R> {
    /// The phases over the stack `st` and the `region` after it, in
    /// order; between the batches and the bars the poles' check and the
    /// orbital energies' bars, and after the bars the frame's energies
    /// and the report.
    ///
    /// # Errors
    /// A phase's failure, and a ket's pole, named by its state.
    #[track_caller]
    pub(super) fn walk_stacked<H, I, L, N>(
        &self,
        mut st: Stack<'_>,
        mut region: PartMut<'_, f64>,
        host: &mut Option<H>,
        host_info: &mut Option<I>,
        mut ends: Ends<'_, '_, '_, L, N>,
    ) -> Result<(Vec<ClassEnergy>, Held<R::Buf>)>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
        L: LambdaTarget,
        N: DeviceSliceMut<i32>,
    {
        let mut walk = Walk {
            gpu: self.gpu,
            counts: self.counts,
            inputs: self.pairs[0],
            host,
            host_info,
        };
        let modes = self.pencil_phase(&mut walk, &mut st, &mut region, ends.info)?;
        let Sizes {
            class,
            roots,
            big,
            m,
            ..
        } = modes.sizes;
        let tally = self.batches_phase(&mut walk, &mut st, &mut region, &modes, &mut ends)?;
        let kets = tally.poles.iter().enumerate();
        for (ket, poles) in kets.filter(|_| self.held.is_none()) {
            poles
                .check(class, big)
                .map_err(|e| e.with_context(format!("state {ket}")))?;
        }
        for (to, x) in ends.bars[0].e_core.iter_mut().zip(&tally.core_bar) {
            *to += x;
        }
        for (to, x) in ends.bars[0].e_virt.iter_mut().zip(&tally.virt_bar) {
            *to += x;
        }
        let span = self.bars_phase(&mut walk, &st, &mut region, &modes, &tally, &mut ends)?;

        let out = energies_from_frame(roots, &self.v, &tally.c, &modes.solved);
        let u = part(&st.u, 0, big * m);
        let lambda = modes.solved.lambda;
        let report = held_report(&mut walk, &self.rep, &st, u, lambda, tally, span)?;
        Ok((out, report))
    }

    /// The stack's extents, known before the pencil.
    fn stacked(&self) -> Stacked {
        let roots = self.pairs.len().isqrt();
        let d = sizes(self.class, self.counts).0;
        Stacked {
            class: self.class,
            roots,
            d,
            big: roots * d,
        }
    }

    /// The stacked S, A, B and S₁, the forward's pencil over every
    /// root's span (a fixed walk's held U), and every root's T and t1
    /// against it.
    #[track_caller]
    fn pencil_phase<H, I>(
        &self,
        walk: &mut Walk<'_, '_, H, I>,
        st: &mut Stack<'_>,
        region: &mut PartMut<'_, f64>,
        info: &mut impl DeviceSliceMut<i32>,
    ) -> Result<Modes>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (class, counts, held) = (self.class, self.counts, self.held);
        let stacked = self.stacked();
        stack(
            self.gpu,
            class,
            counts,
            self.pairs,
            (&self.hc, &self.v),
            (&mut st.s_all, &mut st.a_all, &mut st.b_all, &mut st.s1_all),
            region,
            (&mut *walk.host, &mut *walk.host_info),
        )?;
        let solved = pencil_or_held(walk, stacked, held, self.floor, st, region, info)?;
        let m = solved.lambda.len();
        let mi = dispatch(class, m)?;
        t_and_zeros(walk, stacked, held, m, st)?;
        let Stacked { roots, d, big, .. } = stacked;
        let (n, extent) = (counts.act, sizes(class, counts).1);
        let sizes = Sizes {
            class,
            roots,
            d,
            total: tuples(class, counts, extent),
            n,
            nc: counts.core,
            nv: counts.virt,
            n1: n1(class, n),
            big,
            m,
            mi,
            sh: shares(class),
            t_len: t_dims(class, n, m).iter().product(),
        };
        Ok(Modes { solved, sizes })
    }

    /// The walk backwards: every root's y, the forward's C′ and poles,
    /// then every ket's multipliers onto every root's ȳ, M and M_Δ.
    /// Returns the batches' host sums.
    #[expect(
        clippy::disallowed_macros,
        reason = "C, H̄′, the orbital energies' bars and a mode's a and w on the host, n² or an orbital space's length"
    )]
    #[track_caller]
    fn batches_phase<H, I, L, N>(
        &self,
        walk: &mut Walk<'_, '_, H, I>,
        st: &mut Stack<'_>,
        region: &mut PartMut<'_, f64>,
        modes: &Modes,
        ends: &mut Ends<'_, '_, '_, L, N>,
    ) -> Result<Tally<R::Buf>>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
        L: LambdaTarget,
    {
        let extent = sizes(self.class, self.counts).1;
        let sizes = modes.sizes;
        let Sizes {
            class,
            roots,
            total,
            n,
            nc,
            nv,
            big,
            m,
            sh,
            ..
        } = sizes;
        let (held, rep, first) = (self.held, &self.rep, self.pairs[0]);
        let report = rep.on();
        let solved = &modes.solved;
        let lambdas: Vec<Vec<f64>> = (0..roots)
            .map(|k| solved.lambda.iter().map(|w| w - self.e[k]).collect())
            .collect();
        let td = t_dims(class, n, m);
        let t1d = t1_dims(class, n, m);
        let dead = Poles::uniform(big);
        let row_len = if report { roots * sh * total * m } else { 0 };
        let mut tally = Tally {
            c: vec![0.0; roots * roots],
            poles: (0..roots).map(|_| Poles::uniform(big)).collect(),
            h_frame: held.map_or_else(|| vec![0.0; roots * roots], |x| x.h_frame.clone()),
            core_bar: held.map_or_else(|| vec![0.0; nc], |x| x.core_bar.clone()),
            virt_bar: held.map_or_else(|| vec![0.0; nv], |x| x.virt_bar.clone()),
            rep_y: rep.lend("y", row_len)?,
            rep_y_bar: rep.lend("ȳ", row_len)?,
            rep_delta: rep.lend("Δ", if report { total } else { 0 })?,
            aw: vec![0.0; roots],
            ww: vec![0.0; roots],
        };
        // Srsi's ket poles on the device (`fb_ci::srsi::finish`): every ket's
        // λ and the orbital energies at the region's tail.
        let on_card = class == Class::Srsi;
        let held_len = if on_card { roots * m + nc + nv } else { 0 };
        let cut = region.len() - held_len;
        let (mut walk_region, mut held_srsi) = split_at_mut(region, cut);
        let (mut lambdas_d, mut rest) =
            split_at_mut(&mut held_srsi, if on_card { roots * m } else { 0 });
        let (mut ec_d, mut ev_d) = split_at_mut(&mut rest, if on_card { nc } else { 0 });
        if on_card {
            walk.put(&mut lambdas_d, lambdas.iter().flatten().copied())?;
            walk.put(&mut ec_d, first.e_core.iter().copied())?;
            walk.put(&mut ev_d, first.e_virt.iter().copied())?;
        }
        let (ec_d, ev_d) = (part(&ec_d, 0, ec_d.len()), part(&ev_d, 0, ev_d.len()));
        let of = Batches {
            gpu: self.gpu,
            counts: self.counts,
            blocks: self.blocks,
            first,
            sizes,
            td: &td,
            t1d: &t1d,
            ts: &st.ts,
            t1s: &st.t1s,
            lambdas_d: &lambdas_d,
            ec_d,
            ev_d,
            held,
            report,
            cb: &self.cb,
            lambdas: &lambdas,
            e: &self.e,
            lambda: &solved.lambda,
            dead: &dead,
            step: self.step,
            extent,
        };
        let mut sums = Sums {
            t_bars: &mut st.t_bars,
            t1_bars: &mut st.t1_bars,
            mgg: &mut st.mgg,
            mgg_delta: &mut st.mgg_delta,
        };
        let mut hooks = Hooks {
            rows_of: ends.rows_of.take(),
            bars: &mut ends.bars[0],
            lambda: &mut ends.lambda,
        };
        of.run(&mut walk_region, walk, &mut tally, &mut sums, &mut hooks)?;
        Ok(tally)
    }

    /// The bars on the stacked A, S (symmetrized, as the pencil read
    /// them) and B, and on S₁; h̄ through A, and each pair's back onto
    /// its bars. Returns the report's V and σ.
    #[expect(
        clippy::disallowed_macros,
        reason = "h̄′'s dots through A on the host, n²"
    )]
    #[track_caller]
    fn bars_phase<H, I, L, N>(
        &self,
        walk: &mut Walk<'_, '_, H, I>,
        st: &Stack<'_>,
        region: &mut PartMut<'_, f64>,
        modes: &Modes,
        tally: &Tally<R::Buf>,
        ends: &mut Ends<'_, '_, '_, L, N>,
    ) -> Result<SpanReport<R::Buf>>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
        N: DeviceSliceMut<i32>,
    {
        let sizes = modes.sizes;
        let Sizes {
            roots, n1, big, m, ..
        } = sizes;
        let u = part(&st.u, 0, big * m);
        let (a_bar, mut rest) = split_at_mut(region, big * big);
        let (s_bar, mut rest) = split_at_mut(&mut rest, big * big);
        let (b_bar, mut rest) = split_at_mut(&mut rest, big * big);
        let (s1_bar, mut region) = split_at_mut(&mut rest, roots * big * n1);
        let mut to = StackBars {
            a_bar,
            s_bar,
            b_bar,
            s1_bar,
        };
        let after = After {
            gpu: self.gpu,
            sizes,
            bigi: self.bigi,
            di: self.di,
            dropped: modes.solved.dropped,
            held: self.held,
            pairs: self.pairs,
            st,
            u,
        };
        after.m_onto_bars(&mut to, &mut region)?;
        let span = after.span_bars(walk, &self.rep, &mut to, &mut region, ends.info)?;
        after.t_bars_onto(&mut to)?;
        let of_bars = after.views(&to);
        let mut h_dots = vec![0.0; roots * roots];
        after.h_dots(walk, &of_bars, &mut region, &mut h_dots)?;
        h_from_frame(roots, &self.v, &tally.h_frame, h_dots, ends.h_bar);
        after.pairs_back(&self.hc, &self.v, &of_bars, &mut region, ends.bars)?;
        Ok(span)
    }
}
