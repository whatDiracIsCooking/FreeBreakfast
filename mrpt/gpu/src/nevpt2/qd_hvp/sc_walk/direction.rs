//! Holds the walk's stages along one direction: the kets' shifted passes,
//! the ordered pairs', the coupling defects and the kets' tangents.

use std::ops::DerefMut;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, HostSliceMut, Part, part};
use fb_core_gpu::scope;

use super::{Base, Tenants, Walk, lent, rows, view};
use crate::class::Class;
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::MoBlocks;
use crate::nevpt2::pc_adjoint::Report as Lender;
use crate::nevpt2::qd_adjoint::off_diagonal;
use crate::nevpt2::qd_hvp::empty::{Tuple, coupling_scores, populated_into};
use crate::nevpt2::qd_hvp::multipliers::{
    Dotted, Fixed, amplitudes_dot_into, derivative_into, guarded,
};
use crate::nevpt2::qd_hvp::sc::QdEmptyReport;
use crate::nevpt2::qd_hvp::walk_parts::{SijrsLine, pair_rungs_into, sijrs_at_trace, with_pair};
use crate::nevpt2::sc::ClassEnergy;
use crate::nevpt2::sc_adjoint::{Report, Seed, fixed_into, joined, reverse_into, transition_len};
use crate::nevpt2::sc_hvp::{
    DEFECT, EmptyReport, LINE, Line, line_step, partner_scores_into, rungs_into,
};

/// One direction of the walk: its index, blocks, entries and partner, over
/// the walk and its base.
pub(super) struct Direction<'a, S, R: Lender, D> {
    /// The walk.
    pub(super) walk: &'a Walk<'a, S, R>,
    /// The base reads and multipliers.
    pub(super) base: &'a Base<R::Buf>,
    /// The direction's index.
    pub(super) u: usize,
    /// Its MO blocks.
    pub(super) blocks: &'a MoBlocks<D>,
    /// Its entries, n × n row-major.
    pub(super) entries: &'a [EnergyInputs<'a>],
    /// Its partner's blocks and entries, if it has one.
    pub(super) partner: Option<(&'a MoBlocks<D>, &'a [EnergyInputs<'a>])>,
}

/// What one direction's product is added onto: its n bar sets and its Λ.
pub(super) struct Onto<'a, 'b, L> {
    /// The direction's bar sets, a state each.
    pub(super) set: &'a mut [EnergyBars<'b>],
    /// The direction's Λ.
    pub(super) lambda: &'a mut L,
}

/// The kets' shifted passes along a direction, `[ket]` then `[class]`.
pub(super) struct Kets<B> {
    /// The reads' derivatives.
    dots: Vec<Vec<Report<B>>>,
    /// Each ket's step, none where the direction does not move it.
    steps: Vec<Option<f64>>,
    /// Each ket's scores against the partner (flag, ρ, weighted ρ, η, one
    /// more), where both populate a tuple.
    both: Vec<Option<Vec<[B; 5]>>>,
    /// Each ket's rays' limits (T̄, η, N^uu, H^uu).
    limits: Vec<Vec<[B; 4]>>,
}

impl<B: DerefMut<Target = [f64]>> Kets<B> {
    /// Whether ket `j` has a tuple the direction and its partner both
    /// populate.
    fn scored(&self, j: usize) -> bool {
        self.both[j]
            .iter()
            .flatten()
            .any(|[flag, ..]| flag.iter().any(|&f| f != 0.0))
    }
}

/// One ket's shifted reads along a direction, per class.
struct Rungs<B> {
    /// The reads' derivatives.
    dots: Vec<Report<B>>,
    /// Each class's rungs' reads, a moved class's alone.
    rungs: Vec<Vec<Report<B>>>,
}

/// One ket's empty perturbers along a direction.
struct Limits<B> {
    /// Each class's rays' limits (T̄, η, N^uu, H^uu).
    rays: Vec<[B; 4]>,
    /// What the direction populates.
    got: EmptyReport,
    /// The scores against the partner, where both populate a tuple.
    scored: Option<Vec<[B; 5]>>,
}

/// One ordered pair's shifted norms along a direction, per class.
struct PairLine<B> {
    /// T's derivative.
    dots: Vec<B>,
    /// T's second table.
    seconds: Vec<B>,
}

/// The amplitudes the fixed-multiplier term takes along a direction,
/// `[ket][class]`.
pub(super) struct Rays<B> {
    /// c, and T̄ on each perturber the direction populates.
    c_ray: Vec<Vec<B>>,
    /// c's tangent.
    c_dot: Vec<Vec<B>>,
}

/// The ordered pairs' shifted norms along a direction, `[pair][class]`.
pub(super) struct Found<B> {
    /// T's derivative along the direction.
    norm_dots: Vec<Vec<B>>,
    /// T's second table along the direction.
    norm_seconds: Vec<Vec<B>>,
    /// T's derivative along the partner, where it was walked.
    partner_dots: Vec<Vec<B>>,
}

/// What a direction's passes found before the coupling defects and the
/// kets' tangents.
pub(super) struct Moved<'a, B> {
    /// The kets' shifted passes.
    pub(super) kets: &'a Kets<B>,
    /// The amplitudes along the direction.
    pub(super) rays: &'a Rays<B>,
    /// The pairs' shifted norms.
    pub(super) found: &'a Found<B>,
}

impl<S: DeviceSlice<f64>, R: Lender + Copy, D: DeviceSlice<f64>> Direction<'_, S, R, D> {
    /// Walks each ket's shifted own passes at its base multipliers: the
    /// reads' derivatives and the empty perturbers the direction populates,
    /// each ket's report pushed onto `report` and its refusals onto
    /// `refused`.
    #[expect(
        clippy::disallowed_methods,
        reason = "the direction's few n-long lists of rows"
    )]
    #[track_caller]
    pub(super) fn kets_shifted<L, H>(
        &self,
        onto: &mut Onto<'_, '_, L>,
        tenants: &mut Tenants<'_, '_, H>,
        report: &mut QdEmptyReport,
        refused: &mut Vec<String>,
    ) -> Result<Kets<R::Buf>>
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (wk, b) = (self.walk, self.base);
        let pt = wk.point;
        let n = wk.n;
        let slots = report.coupling_defects.len();
        let mut dots: Vec<Vec<Report<R::Buf>>> = Vec::new();
        let mut steps = Vec::with_capacity(n);
        let mut both: Vec<Option<Vec<[R::Buf; 5]>>> = Vec::with_capacity(n);
        let mut limits: Vec<Vec<[R::Buf; 4]>> = Vec::with_capacity(n);
        for j in 0..n {
            let _ket = scope!("ket shifted");
            let point = (pt.blocks, &pt.pairs[wk.at(j, j)]);
            let along = (self.blocks, &self.entries[wk.at(j, j)]);
            let step = line_step(pt.gpu, point, along, false, tenants.host, &mut tenants.work)?;
            let (first, rest) = onto.set.split_at_mut(1);
            let mut on = joined(&mut first[0], j.checked_sub(1).map(|r| &mut rest[r]));
            let rungs = self.ket_rungs(j, step, &mut on, onto.lambda, tenants)?;
            let mut found =
                self.ket_limits(j, step, &rungs.rungs, &mut on, onto.lambda, tenants)?;
            let defects = self.ket_defects(j, &mut found, slots, refused);
            let Limits { rays, got, scored } = found;
            report.kets.push(EmptyReport {
                defects,
                rounding: b.rounding[j],
                ..got
            });
            both.push(scored);
            steps.push(step);
            limits.push(rays);
            dots.push(rungs.dots);
        }
        Ok(Kets {
            dots,
            steps,
            both,
            limits,
        })
    }

    /// Walks ket `j`'s six shifted own passes of each class at its base
    /// multipliers, at the step `step`: the reads and their derivatives.
    #[track_caller]
    fn ket_rungs<L, H>(
        &self,
        j: usize,
        step: Option<f64>,
        on: &mut EnergyBars<'_>,
        lambda: &mut L,
        tenants: &mut Tenants<'_, '_, H>,
    ) -> Result<Rungs<R::Buf>>
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (wk, b) = (self.walk, self.base);
        let pt = wk.point;
        let point = (pt.blocks, &pt.pairs[wk.at(j, j)]);
        let along = (self.blocks, &self.entries[wk.at(j, j)]);
        let mut ket = Vec::new();
        let mut ket_rungs: Vec<Vec<Report<R::Buf>>> = Vec::new();
        for (x, (&class, &count)) in wk.finished.iter().zip(&wk.sizes).enumerate() {
            let read = &b.own[j][x];
            let mut dot = lent(wk.store, count, read.eta.map(|_| (0.0, 0.0)))?;
            let Some(s) = step else {
                ket.push(dot);
                continue;
            };
            let b = &b.fixed[j][x];
            let mut reads = (0..2 * LINE.len())
                .map(|_| lent(wk.store, count, None))
                .collect::<Result<Vec<_>>>()?;
            let [mut p, mut q] = rows(wk.store, "a rung's multipliers", count)?;
            rungs_into(
                pt.gpu,
                class,
                pt.counts,
                point,
                &[(along, 1.0)],
                (pt.batch, s),
                Some((&b.p, &b.q, b.eta)),
                (&mut reads, (&mut p, &mut q)),
                &mut *on,
                (&mut *lambda, pt.frozen),
                tenants.host,
                &mut tenants.work,
            )?;
            derivative_into(class, read, &reads, s, &mut dot)?;
            ket.push(dot);
            ket_rungs.push(reads);
        }
        Ok(Rungs {
            dots: ket,
            rungs: ket_rungs,
        })
    }

    /// Finds the empty perturbers the direction populates in ket `j`, each
    /// its ray's limit, and their scores against the partner.
    #[expect(
        clippy::disallowed_methods,
        reason = "a ket's class-long list of second tables"
    )]
    #[track_caller]
    fn ket_limits<L, H>(
        &self,
        j: usize,
        step: Option<f64>,
        ket_rungs: &[Vec<Report<R::Buf>>],
        on: &mut EnergyBars<'_>,
        lambda: &mut L,
        tenants: &mut Tenants<'_, '_, H>,
    ) -> Result<Limits<R::Buf>>
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (wk, b) = (self.walk, self.base);
        let pt = wk.point;
        let point = (pt.blocks, &pt.pairs[wk.at(j, j)]);
        let along = (self.blocks, &self.entries[wk.at(j, j)]);
        let mut rays: Vec<[R::Buf; 4]> = wk
            .sizes
            .iter()
            .map(|&count| rows(wk.store, "a ray's limit", count))
            .collect::<Result<_>>()?;
        let mut got = EmptyReport::default();
        let mut scored = None;
        if let Some(s) = step {
            let lines: Vec<(Class, Line<&[f64]>)> = (wk.finished.iter().zip(&b.own[j]))
                .zip(ket_rungs)
                .map(|((&class, read), rungs)| {
                    let rungs = rungs.iter().map(view).collect();
                    (
                        class,
                        Line {
                            base: view(read),
                            rungs,
                            step: s,
                        },
                    )
                })
                .collect();
            let mut seconds: Vec<[R::Buf; 2]> = Vec::with_capacity(lines.len());
            for (_, line) in &lines {
                let [mut nn, mut hh] = rows(wk.store, "a second table", line.base.norm.len())?;
                line.second_into((&mut nn, &mut hh));
                seconds.push([nn, hh]);
            }
            got = populated_into(&b.own[j], &seconds, s, &wk.finished, &mut rays);
            // The partner's score on the tuples both populate, and the
            // mean η there in the ray's limit.
            if let Some((v_blocks, v_entries)) = self.partner.filter(|_| got.population > 0.0) {
                let n_u: Vec<&[f64]> = seconds.iter().map(|[nn, _]| &nn[..]).collect();
                let h_u: Vec<&[f64]> = seconds.iter().map(|[_, hh]| &hh[..]).collect();
                let mut tables: Vec<[R::Buf; 4]> = wk
                    .sizes
                    .iter()
                    .map(|&count| rows(wk.store, "a partner's second table", count))
                    .collect::<Result<_>>()?;
                let mut scores: Vec<[R::Buf; 5]> = wk
                    .sizes
                    .iter()
                    .map(|&count| rows(wk.store, "a partner's score", count))
                    .collect::<Result<_>>()?;
                let most = wk.sizes.iter().copied().max().unwrap_or(0);
                let mut rung = (0..2 * LINE.len())
                    .map(|_| lent(wk.store, most, None))
                    .collect::<Result<Vec<_>>>()?;
                let moved = partner_scores_into(
                    pt.gpu,
                    pt.counts,
                    point,
                    (along, (v_blocks, &v_entries[wk.at(j, j)])),
                    pt.batch,
                    (&lines, &n_u, &h_u, got.scale),
                    (&mut tables, &mut scores, &mut rung),
                    &mut *on,
                    (&mut *lambda, pt.frozen),
                    tenants.host,
                    &mut tenants.work,
                )?;
                if moved {
                    scored = Some(scores);
                }
            }
        }
        Ok(Limits { rays, got, scored })
    }

    /// Takes the partner's scores into ket `j`'s rays' limits (the mean η
    /// on the tuples both populate) and returns its defects, `slots` of
    /// them, a tuple past the bar named onto `refused`.
    #[expect(
        clippy::disallowed_macros,
        reason = "the report's defects, one a partner"
    )]
    fn ket_defects(
        &self,
        j: usize,
        limits: &mut Limits<R::Buf>,
        slots: usize,
        refused: &mut Vec<String>,
    ) -> Vec<f64> {
        let (wk, b) = (self.walk, self.base);
        let u = self.u;
        let Limits { rays, scored, .. } = limits;
        let mut defects = vec![0.0_f64; slots];
        for (((&class, read), ray), scores) in wk
            .finished
            .iter()
            .zip(&b.own[j])
            .zip(rays.iter_mut())
            .zip(scored.iter().flatten())
        {
            let [flag, rho, weighted_rho, eta, _] = scores;
            let [tbar, ray_eta, nuu, _] = ray;
            for t in 0..read.norm.len() {
                if nuu[t] == 0.0 || flag[t] == 0.0 {
                    continue;
                }
                defects[0] = defects[0].max(weighted_rho[t]);
                if weighted_rho[t] > DEFECT {
                    refused.push(format!(
                        "state {j}, {class:?} perturber {t}, direction {u} and its partner: \
                             rho_tau {:.3e}, weighted {:.3e}",
                        rho[t], weighted_rho[t]
                    ));
                }
                ray_eta[t] = eta[t];
                tbar[t] = -1.0 / (read.delta[t] + eta[t]);
            }
        }
        defects
    }

    /// Forms the amplitudes the fixed-multiplier term takes along the
    /// direction: c, T̄ on each perturber it populates, and c's tangent.
    #[expect(
        clippy::disallowed_methods,
        reason = "the direction's few n-long lists of rows"
    )]
    pub(super) fn amplitudes(&self, kets: &Kets<R::Buf>) -> Result<Rays<R::Buf>> {
        let (wk, b) = (self.walk, self.base);
        let n = wk.n;
        let Kets { dots, limits, .. } = kets;
        let mut c_ray: Vec<Vec<R::Buf>> = Vec::with_capacity(n);
        let mut c_dot: Vec<Vec<R::Buf>> = Vec::with_capacity(n);
        for j in 0..n {
            let (mut ray_row, mut dot_row) = (Vec::new(), Vec::new());
            for (x, &count) in wk.sizes.iter().enumerate() {
                let [tbar, _, nuu, _] = &limits[j][x];
                let mut row = wk.store.lend("an amplitude row along u", count)?;
                for (t, o) in row.iter_mut().enumerate() {
                    *o = if nuu[t] == 0.0 { b.c[j][x][t] } else { tbar[t] };
                }
                ray_row.push(row);
                let mut row = wk.store.lend("an amplitude tangent", count)?;
                amplitudes_dot_into(&b.own[j][x], &dots[j][x], &mut row);
                dot_row.push(row);
            }
            c_ray.push(ray_row);
            c_dot.push(dot_row);
        }

        Ok(Rays { c_ray, c_dot })
    }

    /// Walks each ordered pair's shifted norm passes, along the partner
    /// where its bra or ket has a tuple both populate, then along the
    /// direction, and hands its transition bars' tangent to `transition`.
    #[track_caller]
    pub(super) fn pairs_shifted<L, H>(
        &self,
        kets: &Kets<R::Buf>,
        rays: &Rays<R::Buf>,
        onto: &mut Onto<'_, '_, L>,
        tenants: &mut Tenants<'_, '_, H>,
        transition: &mut impl FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    ) -> Result<Found<R::Buf>>
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let wk = self.walk;
        let pt = wk.point;
        let act = pt.counts.act;
        let (n2, n4) = (act * act, act.pow(4));
        let pair_len = transition_len(act);
        let mut norm_dots = wk.no_rows();
        let mut norm_seconds = wk.no_rows();
        let mut partner_dots = wk.no_rows();
        for (bra, ket) in off_diagonal(wk.n) {
            let _pair = scope!("pair shifted");
            if let Some((v_blocks, v_entries)) = self
                .partner
                .filter(|_| kets.scored(bra) || kets.scored(ket))
            {
                partner_dots[wk.at(bra, ket)] =
                    self.partner_line(bra, ket, v_blocks, v_entries, onto, tenants)?;
            }
            pt.gpu.stream().zero(&mut tenants.pair_bars)?;
            let line = self.pair_line(bra, ket, rays, onto, tenants)?;
            (norm_dots[wk.at(bra, ket)], norm_seconds[wk.at(bra, ket)]) = (line.dots, line.seconds);
            transition(
                self.u,
                bra,
                ket,
                [
                    part(&tenants.pair_bars, 0, n2),
                    part(&tenants.pair_bars, n2, n4),
                    part(&tenants.pair_bars, n2 + n4, pair_len - n2 - n4),
                ],
            )?;
        }
        Ok(Found {
            norm_dots,
            norm_seconds,
            partner_dots,
        })
    }

    /// Walks the pair (bra, ket)'s six shifted norm passes along the
    /// partner's `v_blocks` and `v_entries`, the reads alone: Ṫ_v per class.
    #[track_caller]
    fn partner_line<L, H>(
        &self,
        bra: usize,
        ket: usize,
        v_blocks: &MoBlocks<D>,
        v_entries: &[EnergyInputs<'_>],
        onto: &mut Onto<'_, '_, L>,
        tenants: &mut Tenants<'_, '_, H>,
    ) -> Result<Vec<R::Buf>>
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let wk = self.walk;
        let pt = wk.point;
        let entry = &pt.pairs[wk.at(bra, ket)];
        let along = (v_blocks, &v_entries[wk.at(bra, ket)]);
        let step = line_step(
            pt.gpu,
            (pt.blocks, entry),
            along,
            false,
            tenants.host,
            &mut tenants.work,
        )?;
        let dots = with_pair(
            &mut onto.set[0],
            &mut tenants.pair_bars,
            pt.counts.act,
            |on| {
                let mut out = Vec::new();
                for (&class, &count) in wk.finished.iter().zip(&wk.sizes) {
                    let mut t_dot = wk.store.lend("a transition tangent", count)?;
                    if let Some(s) = step {
                        let mut read = wk.store.lend("a rung's transition norms", count)?;
                        pair_rungs_into(
                            pt.gpu,
                            (class, pt.counts, pt.batch, &wk.lens),
                            (pt.blocks, entry),
                            (along, s),
                            &[],
                            (&mut t_dot, None),
                            (&mut read, &mut []),
                            on,
                            (&mut *onto.lambda, pt.frozen),
                            tenants.host,
                            &mut tenants.work,
                        )?;
                    }
                    out.push(t_dot);
                }
                Ok(out)
            },
        )?;
        Ok(dots)
    }

    /// Walks the pair (bra, ket)'s shifted norm passes along the direction
    /// at its base B and one at Ḃ: T's derivative and second table per
    /// class, its transition bars' tangent in `tenants.pair_bars`.
    #[track_caller]
    fn pair_line<L, H>(
        &self,
        bra: usize,
        ket: usize,
        rays: &Rays<R::Buf>,
        onto: &mut Onto<'_, '_, L>,
        tenants: &mut Tenants<'_, '_, H>,
    ) -> Result<PairLine<R::Buf>>
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (wk, b) = (self.walk, self.base);
        let pt = wk.point;
        let entry = &pt.pairs[wk.at(bra, ket)];
        let Rays { c_ray, c_dot } = rays;
        let along = (self.blocks, &self.entries[wk.at(bra, ket)]);
        let step = line_step(
            pt.gpu,
            (pt.blocks, entry),
            along,
            false,
            tenants.host,
            &mut tenants.work,
        )?;
        let got = with_pair(
            &mut onto.set[0],
            &mut tenants.pair_bars,
            pt.counts.act,
            |on| {
                let (mut dots_out, mut seconds_out) = (Vec::new(), Vec::new());
                for (x, (&class, &count)) in wk.finished.iter().zip(&wk.sizes).enumerate() {
                    let mut t_dot = wk.store.lend("a transition tangent", count)?;
                    let mut t_uu = wk.store.lend("a transition second table", count)?;
                    if let Some(s) = step {
                        let mut bar = wk.store.lend("a transition's multipliers", count)?;
                        wk.pair_bar(bra, ket, x, c_ray, &mut bar);
                        let [mut read, mut scaled] =
                            rows(wk.store, "a rung's transition norms", count)?;
                        pair_rungs_into(
                            pt.gpu,
                            (class, pt.counts, pt.batch, &wk.lens),
                            (pt.blocks, entry),
                            (along, s),
                            &bar,
                            (&mut t_dot, Some((&b.norms[wk.at(bra, ket)][x], &mut t_uu))),
                            (&mut read, &mut scaled),
                            on,
                            (&mut *onto.lambda, pt.frozen),
                            tenants.host,
                            &mut tenants.work,
                        )?;
                    }
                    let mut bar_dot = wk
                        .store
                        .lend("a transition's multipliers' tangent", count)?;
                    wk.pair_bar(bra, ket, x, c_dot, &mut bar_dot);
                    reverse_into(
                        pt.gpu,
                        class,
                        pt.counts,
                        pt.blocks,
                        (entry, &mut []),
                        pt.batch,
                        Seed::Transition(&bar_dot),
                        on,
                        (&mut *onto.lambda, pt.frozen),
                        tenants.host,
                        &mut tenants.work,
                    )?;
                    dots_out.push(t_dot);
                    seconds_out.push(t_uu);
                }
                Ok((dots_out, seconds_out))
            },
        )?;
        let (dots, seconds) = got;
        Ok(PairLine { dots, seconds })
    }

    /// Scores the couplings: per ket with a tuple both populate and per
    /// bra, ρ_τ by the tuple's share of the coupling's first order, the
    /// largest into `report` and a tuple past the bar named onto `refused`.
    pub(super) fn coupling_defects(
        &self,
        moved: &Moved<'_, R::Buf>,
        report: &mut QdEmptyReport,
        refused: &mut Vec<String>,
    ) {
        let (wk, b) = (self.walk, self.base);
        let (n, u) = (wk.n, self.u);
        let Moved { kets, found, .. } = *moved;
        let both = &kets.both;
        let (norm_dots, partner_dots) = (&found.norm_dots, &found.partner_dots);
        for j in (0..n).filter(|&j| kets.scored(j)) {
            for i in (0..n).filter(|&i| i != j) {
                let tuples = || {
                    wk.finished.iter().enumerate().flat_map(move |(x, &class)| {
                        let read = &b.own[j][x];
                        let scores = both[j].as_ref().map(|s| &s[x]);
                        (0..read.norm.len()).filter_map(move |t| {
                            let score = scores.filter(|s| s[0][t] != 0.0);
                            let eta = match (read.eta, score) {
                                (Some((xy, s)), _) => xy / s,
                                (None, _) if !guarded(read, t) => read.h[t] / read.norm[t],
                                (None, Some(score)) => score[3][t],
                                (None, None) => return None,
                            };
                            let dot = |of: &[Vec<R::Buf>]| -> f64 {
                                let get = |p: usize| of[p].get(x).map_or(0.0, |d| d[t]);
                                0.5 * (get(wk.at(i, j)) + get(wk.at(j, i)))
                            };
                            let tuple = Tuple {
                                t_u: dot(norm_dots),
                                t_v: dot(partner_dots),
                                gap: read.delta[t] + eta,
                                rho: score.map(|s| s[1][t]),
                            };
                            Some((class, t, tuple))
                        })
                    })
                };
                let weights = coupling_scores(tuples().map(|(_, _, tuple)| tuple));
                for ((class, t, tuple), weighted) in tuples().zip(weights) {
                    report.coupling_defects[0] = report.coupling_defects[0].max(weighted);
                    if weighted > DEFECT {
                        refused.push(format!(
                            "coupling ({i}, {j}), {class:?} tuple {t}, direction {u} and its \
                             partner: rho_tau {:.3e}, weighted {weighted:.3e}",
                            tuple.rho.unwrap_or(0.0)
                        ));
                    }
                }
            }
        }
    }

    /// Walks each ket's own pass at the multipliers' tangent, then the
    /// ray's limit on its own tables.
    #[track_caller]
    pub(super) fn kets_tangent<L, H>(
        &self,
        moved: &Moved<'_, R::Buf>,
        onto: &mut Onto<'_, '_, L>,
        tenants: &mut Tenants<'_, '_, H>,
        report: &mut QdEmptyReport,
    ) -> Status
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        for j in 0..self.walk.n {
            let _ket = scope!("ket tangent");
            let (first, rest) = onto.set.split_at_mut(1);
            let mut on = joined(&mut first[0], j.checked_sub(1).map(|r| &mut rest[r]));
            self.ket_tangent(j, moved, &mut on, onto.lambda, tenants)?;
            self.ket_ray(j, moved, &mut on, onto.lambda, tenants, report)?;
        }
        Ok(())
    }

    /// Walks Sijrs along the direction at tr W and returns its energy.
    #[track_caller]
    pub(super) fn sijrs<L, H>(
        &self,
        onto: &mut Onto<'_, '_, L>,
        tenants: &mut Tenants<'_, '_, H>,
    ) -> Result<ClassEnergy>
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let wk = self.walk;
        let pt = wk.point;
        let trace: f64 = (0..wk.n).map(|j| pt.w[wk.at(j, j)]).sum();
        let line = SijrsLine::new(
            pt.counts,
            pt.blocks,
            self.blocks,
            pt.batch,
            pt.frozen,
            trace,
        );
        sijrs_at_trace(
            pt.gpu,
            &line,
            Dotted {
                at: &pt.pairs[0],
                dot: &self.entries[0],
            },
            &mut joined(&mut onto.set[0], None),
            &mut *onto.lambda,
            tenants.host,
            &mut tenants.work,
        )
    }

    /// Walks ket `j`'s own pass of each class at the multipliers' tangent.
    #[track_caller]
    fn ket_tangent<L, H>(
        &self,
        j: usize,
        moved: &Moved<'_, R::Buf>,
        on: &mut EnergyBars<'_>,
        lambda: &mut L,
        tenants: &mut Tenants<'_, '_, H>,
    ) -> Status
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (wk, b) = (self.walk, self.base);
        let pt = wk.point;
        let Moved { kets, rays, found } = *moved;
        let (dots, c_dot, norm_dots) = (&kets.dots, &rays.c_dot, &found.norm_dots);
        for (x, (&class, &count)) in wk.finished.iter().zip(&wk.sizes).enumerate() {
            let mut tau_dot = wk.store.lend("τ̇", count)?;
            wk.weighted(j, x, &dots[j][x].norm, norm_dots, &mut tau_dot);
            let t = Fixed::tangent(
                Dotted {
                    at: &b.own[j][x],
                    dot: &dots[j][x],
                },
                Dotted {
                    at: &b.c[j][x],
                    dot: &c_dot[j][x],
                },
                Dotted {
                    at: &b.tau[j][x],
                    dot: &tau_dot,
                },
                pt.w[wk.at(j, j)],
                rows(wk.store, "a multiplier tangent", count)?,
            );
            let seed = Seed::Fixed {
                p: &t.p,
                q: &t.q,
                r: &t.r,
                eta: t.eta,
                one: None,
            };
            let mut unread = lent(wk.store, count, None)?;
            fixed_into(
                pt.gpu,
                class,
                pt.counts,
                pt.blocks,
                (
                    &pt.pairs[wk.at(j, j)],
                    [
                        &mut unread.norm[..],
                        &mut unread.h[..],
                        &mut unread.delta[..],
                    ],
                ),
                pt.batch,
                seed,
                &mut *on,
                (&mut *lambda, pt.frozen),
                tenants.host,
                &mut tenants.work,
            )?;
        }
        Ok(())
    }

    /// Walks the ray's limit on ket `j`'s own tables, where the direction
    /// moves it: six more shifted passes along it at its multipliers
    /// alone, the couplings' share summed into `report`.
    #[track_caller]
    fn ket_ray<L, H>(
        &self,
        j: usize,
        moved: &Moved<'_, R::Buf>,
        on: &mut EnergyBars<'_>,
        lambda: &mut L,
        tenants: &mut Tenants<'_, '_, H>,
        report: &mut QdEmptyReport,
    ) -> Status
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let (wk, b) = (self.walk, self.base);
        let pt = wk.point;
        let n = wk.n;
        let (limits, norm_seconds) = (&moved.kets.limits, &moved.found.norm_seconds);
        let Some(s) = moved.kets.steps[j] else {
            return Ok(());
        };
        let _ray = scope!("ket ray");
        let _ray = scope!("ket ray");
        let point = (pt.blocks, &pt.pairs[wk.at(j, j)]);
        let along = (self.blocks, &self.entries[wk.at(j, j)]);
        for (x, (&class, &count)) in wk.finished.iter().zip(&wk.sizes).enumerate() {
            let [tbar, ray_eta, nuu, huu] = &limits[j][x];
            if nuu.iter().all(|&v| v == 0.0) {
                continue;
            }
            let read = &b.own[j][x];
            let [mut p, mut q] = rows(wk.store, "a ray's multipliers", count)?;
            for t in (0..count).filter(|&t| nuu[t] != 0.0) {
                let delta = read.delta[t];
                let tbar2 = tbar[t] * tbar[t];
                p[t] = pt.w[wk.at(j, j)] * (2.0 * tbar[t] + delta * tbar2);
                q[t] = pt.w[wk.at(j, j)] * tbar2;
                for i in (0..n).filter(|&i| i != j && guarded(&b.own[i][x], t)) {
                    let wij = pt.w[wk.at(i, j)];
                    let t_uu =
                        0.5 * (norm_seconds[wk.at(i, j)][x][t] + norm_seconds[wk.at(j, i)][x][t]);
                    let rho = t_uu / nuu[t];
                    p[t] -= wij * rho * ray_eta[t] * tbar2;
                    q[t] += wij * rho * tbar2;
                    report.coupling_k6 +=
                        wij * (tbar[t] * t_uu + rho * tbar2 * (huu[t] - ray_eta[t] * nuu[t]));
                }
            }
            let mut reads = (0..2 * LINE.len())
                .map(|_| lent(wk.store, count, None))
                .collect::<Result<Vec<_>>>()?;
            let [mut sp, mut sq] = rows(wk.store, "a rung's multipliers", count)?;
            rungs_into(
                pt.gpu,
                class,
                pt.counts,
                point,
                &[(along, 1.0)],
                (pt.batch, s),
                Some((&p, &q, (0.0, 0.0))),
                (&mut reads, (&mut sp, &mut sq)),
                &mut *on,
                (&mut *lambda, pt.frozen),
                tenants.host,
                &mut tenants.work,
            )?;
        }
        Ok(())
    }
}
