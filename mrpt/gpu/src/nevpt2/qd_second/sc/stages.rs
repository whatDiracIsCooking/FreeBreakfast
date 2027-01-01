//! Holds the stages of the SC line's walk, in the order the entry calls them.

use std::ops::DerefMut;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, split_at_mut,
};
use fb_core_gpu::scope;

use super::super::Scratch;
use super::super::jets::finish;
use super::QdSecondEmpty;
use crate::class::{Batch, Class};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::{Counts, MoBlocks};
use crate::nevpt2::qd::eight;
use crate::nevpt2::qd_adjoint::off_diagonal;
use crate::nevpt2::qd_hvp::{ZERO, pair_rungs_into, with_pair};
use crate::nevpt2::sc::{ClassEnergies, ClassEnergy};
use crate::nevpt2::sc_adjoint::{Report, Seed, fixed, joined, reverse_into, transition_len};
use crate::nevpt2::sc_hvp::{LINE, line_step, moved, shift};
use crate::nevpt2::sc_second::{Jet, Stencil, combine, guarded, lin, walk};

/// What every stage of [`sc_effective_hamiltonian_second`] reads: the point,
/// W, the line's two tangents and the finished classes.
pub(super) struct SecondLine<'a, B, D> {
    /// The guard of gpu0.
    pub(super) gpu: &'a GpuResources,
    /// The orbital counts.
    pub(super) counts: &'a Counts,
    /// The point's MO blocks.
    pub(super) blocks: &'a MoBlocks<B>,
    /// The point's n² entries, row-major.
    pub(super) pairs: &'a [EnergyInputs<'a>],
    /// W, n × n row-major.
    pub(super) w: &'a [f64],
    /// The batch every walk takes.
    pub(super) batch: Batch,
    /// The first tangent: its blocks and its n² entries.
    pub(super) first: (&'a MoBlocks<D>, &'a [EnergyInputs<'a>]),
    /// The second tangent, as the first.
    pub(super) second: (&'a MoBlocks<D>, &'a [EnergyInputs<'a>]),
    /// The states' count.
    pub(super) n: usize,
    /// The classes with a finish and a perturber, in [`Class::ALL`]'s
    /// order.
    pub(super) finished: &'a [Class],
    /// Each finished class's perturbers' count.
    pub(super) sizes: &'a [usize],
    /// The shifted inputs' lengths.
    pub(super) lens: &'a [usize; 15],
}

/// What the stages write on: the n bar sets, one ordered pair's transition
/// bars and the passes' scratch.
pub(super) struct Tenants<'a, 'b, 's, L, H> {
    /// The n bar sets, the shared fields' on the first.
    pub(super) bars: &'a mut [EnergyBars<'b>],
    /// One ordered pair's transition dm1, dm2 and dm3 bars.
    pub(super) pair_bars: &'a mut PartMut<'s, f64>,
    /// What each pass takes beside its bars.
    pub(super) scratch: Scratch<'a, 's, L, H>,
}

/// What the kets' shifted passes give: each ket's tables as jets and its
/// step.
pub(super) struct KetJets {
    /// Per ket and finished class, its tables' `[F, Ḟ, F̈]`.
    pub(super) jets: Vec<Vec<[Report; 3]>>,
    /// Per ket, its step along the first tangent; none where it moves
    /// nothing.
    steps: Vec<Option<f64>>,
}

/// One ordered pair's class on the line: the pair's entry, its two tangents
/// and their steps.
struct PairClass<'a, D> {
    /// The class.
    class: Class,
    /// The pair's entry at the point.
    entry: &'a EnergyInputs<'a>,
    /// The pair's first tangent.
    along1: (&'a MoBlocks<D>, &'a EnergyInputs<'a>),
    /// The pair's second tangent.
    along2: (&'a MoBlocks<D>, &'a EnergyInputs<'a>),
    /// The step along the first tangent; none where it moves nothing.
    s1: Option<f64>,
    /// The step along the second tangent, as the first's.
    s2: Option<f64>,
}

/// One ordered pair's T of a class as a jet along the line: T, read at the
/// base, and the tangent and second tangent its passes write.
struct PairNorms<'a> {
    /// T at the point.
    base_t: &'a [f64],
    /// Ṫ.
    t_dot: &'a mut [f64],
    /// T̈.
    t_ddot: &'a mut [f64],
}

impl<B: DeviceSlice<f64>, D: DeviceSlice<f64>> SecondLine<'_, B, D> {
    /// Reads each ket's own tables, per finished class, at zero multipliers.
    #[expect(
        clippy::disallowed_methods,
        reason = "the kets' reads, a report a finished class"
    )]
    #[track_caller]
    pub(super) fn ket_reads<L, H>(
        &self,
        t: &mut Tenants<'_, '_, '_, L, H>,
    ) -> Result<Vec<Vec<Report>>>
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let Self {
            gpu,
            counts,
            blocks,
            pairs,
            batch,
            n,
            finished,
            ..
        } = *self;
        let bars = &mut *t.bars;
        let Scratch {
            lambda,
            frozen,
            host,
            work,
        } = t.scratch.lend();
        let at = |i: usize, j: usize| i * n + j;
        let mut own: Vec<Vec<Report>> = Vec::with_capacity(n);
        for j in 0..n {
            let _ket = scope!("ket reads");
            let (head, rest) = bars.split_at_mut(1);
            let mut on = joined(&mut head[0], j.checked_sub(1).map(|r| &mut rest[r]));
            let mut reads = Vec::with_capacity(finished.len());
            for &class in finished {
                reads.push(fixed(
                    gpu,
                    class,
                    counts,
                    blocks,
                    &pairs[at(j, j)],
                    batch,
                    ZERO,
                    &mut on,
                    (&mut *lambda, frozen),
                    host,
                    work,
                )?);
            }
            own.push(reads);
        }
        Ok(own)
    }

    /// Reads each ordered pair's T per finished class at zero multipliers,
    /// its tangent and second tangent zero beside it.
    #[expect(
        clippy::disallowed_methods,
        clippy::disallowed_macros,
        reason = "the pairs' norms and their jets, a double a perturber"
    )]
    #[track_caller]
    pub(super) fn pair_reads<L, H>(
        &self,
        t: &mut Tenants<'_, '_, '_, L, H>,
    ) -> Result<Vec<[Vec<Vec<f64>>; 3]>>
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let Self {
            gpu,
            counts,
            blocks,
            pairs,
            batch,
            n,
            finished,
            sizes,
            ..
        } = *self;
        let (bars, pair_bars, act) = (&mut *t.bars, &mut *t.pair_bars, counts.act);
        let Scratch {
            lambda,
            frozen,
            host,
            work,
        } = t.scratch.lend();
        let at = |i: usize, j: usize| i * n + j;
        let mut norms: Vec<[Vec<Vec<f64>>; 3]> = (0..n * n).map(|_| Default::default()).collect();
        for (bra, ket) in off_diagonal(n) {
            let _pair = scope!("pair reads");
            let got = with_pair(&mut bars[0], pair_bars, act, |on| {
                let mut out = Vec::with_capacity(finished.len());
                for (&class, &count) in finished.iter().zip(sizes) {
                    let mut t = vec![0.0; count];
                    reverse_into(
                        gpu,
                        class,
                        counts,
                        blocks,
                        (&pairs[at(bra, ket)], &mut t),
                        batch,
                        Seed::Transition(&[]),
                        on,
                        (&mut *lambda, frozen),
                        host,
                        &mut *work,
                    )?;
                    out.push(t);
                }
                Ok(out)
            })?;
            norms[at(bra, ket)] = [
                got,
                sizes.iter().map(|&c| vec![0.0; c]).collect(),
                sizes.iter().map(|&c| vec![0.0; c]).collect(),
            ];
        }
        Ok(norms)
    }

    /// τ's jet of ket `j`'s class `x`: W_jj N + Σ_{i≠j} W_ij T̄_ij over the
    /// orders `k` of its tables given so far.
    fn tau(
        &self,
        j: usize,
        x: usize,
        jets: &[Report; 3],
        norms: &[[Vec<Vec<f64>>; 3]],
    ) -> Vec<Jet> {
        let Self { w, n, sizes, .. } = *self;
        let at = |i: usize, j: usize| i * n + j;
        (0..sizes[x])
            .map(|t| {
                std::array::from_fn::<f64, 3, _>(|k| {
                    let mut v = w[at(j, j)] * jets[k].norm[t];
                    for i in (0..n).filter(|&i| i != j) {
                        v += w[at(i, j)]
                            * 0.5
                            * (norms[at(i, j)][k][x][t] + norms[at(j, i)][k][x][t]);
                    }
                    v
                })
            })
            .collect::<Vec<Jet>>()
    }

    /// Walks each ket's shifted own passes at its base multipliers and
    /// returns its tables' `[F, Ḟ, F̈]` per finished class and its step
    /// along the first tangent.
    #[expect(
        clippy::disallowed_methods,
        clippy::disallowed_macros,
        reason = "the kets' jets, three reports a finished class"
    )]
    #[track_caller]
    pub(super) fn ket_shifted<L, H>(
        &self,
        own: &[Vec<Report>],
        norms: &[[Vec<Vec<f64>>; 3]],
        t: &mut Tenants<'_, '_, '_, L, H>,
    ) -> Result<KetJets>
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let Self {
            gpu,
            counts,
            blocks,
            pairs,
            w,
            batch,
            first,
            second,
            n,
            finished,
            ..
        } = *self;
        let bars = &mut *t.bars;
        let Scratch {
            lambda,
            frozen,
            host,
            work,
        } = t.scratch.lend();
        let at = |i: usize, j: usize| i * n + j;
        let copy = |r: &Report| Report {
            norm: r.norm.clone(),
            h: r.h.clone(),
            delta: r.delta.clone(),
            eta: r.eta,
        };
        let zero = |base: &Report| Report {
            norm: vec![0.0; base.norm.len()],
            h: vec![0.0; base.norm.len()],
            delta: vec![0.0; base.norm.len()],
            eta: base.eta.map(|_| (0.0, 0.0)),
        };
        let mut jets: Vec<Vec<[Report; 3]>> = Vec::with_capacity(n);
        let mut steps = Vec::with_capacity(n);
        for j in 0..n {
            let _ket = scope!("ket shifted");
            let point = (blocks, &pairs[at(j, j)]);
            let (along1, along2) = (
                (first.0, &first.1[at(j, j)]),
                (second.0, &second.1[at(j, j)]),
            );
            let s1 = line_step(gpu, point, along1, false, host, work)?;
            let s2 = line_step(gpu, point, along2, false, host, work)?;
            let (head, rest) = bars.split_at_mut(1);
            let mut on = joined(&mut head[0], j.checked_sub(1).map(|r| &mut rest[r]));
            let mut ket = Vec::with_capacity(finished.len());
            for (x, &class) in finished.iter().enumerate() {
                let base = &own[j][x];
                let mut ket_jets = [copy(base), zero(base), zero(base)];
                let m =
                    finish(&ket_jets, &self.tau(j, x, &ket_jets, norms), w[at(j, j)])[0].clone();
                let [_, dot, ddot] = &mut ket_jets;
                if let Some(s) = s1 {
                    let reads = walk(
                        gpu,
                        class,
                        counts,
                        point,
                        along1,
                        (batch, s, Stencil::Even),
                        &m,
                        &mut on,
                        (&mut *lambda, frozen),
                        host,
                        work,
                    )?;
                    combine(class, base, &reads, s, Stencil::Odd, dot)?;
                    combine(class, base, &reads, s, Stencil::Even, ddot)?;
                }
                if let Some(s) = s2 {
                    let reads = walk(
                        gpu,
                        class,
                        counts,
                        point,
                        along2,
                        (batch, s, Stencil::Odd),
                        &m,
                        &mut on,
                        (&mut *lambda, frozen),
                        host,
                        work,
                    )?;
                    combine(class, base, &reads, s, Stencil::Odd, ddot)?;
                }
                ket.push(ket_jets);
            }
            jets.push(ket);
            steps.push(s1);
        }
        Ok(KetJets { jets, steps })
    }

    /// Walks each ordered pair's second tangent, per finished class at B's
    /// jet, and hands its transition bars to `transition`.
    #[track_caller]
    pub(super) fn pair_second<L, H>(
        &self,
        c: &[Vec<Vec<Jet>>],
        norms: &mut [[Vec<Vec<f64>>; 3]],
        transition: &mut impl FnMut(usize, usize, [Part<'_, f64>; 3]) -> Status,
        t: &mut Tenants<'_, '_, '_, L, H>,
    ) -> Status
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let Self {
            gpu,
            counts,
            blocks,
            pairs,
            w,
            first,
            second,
            n,
            finished,
            sizes,
            ..
        } = *self;
        let (bars, pair_bars, act) = (&mut *t.bars, &mut *t.pair_bars, counts.act);
        let mut scratch = t.scratch.lend();
        let (n2, n4) = (act * act, act.pow(4));
        let pair_len = transition_len(act);
        let at = |i: usize, j: usize| i * n + j;
        for (bra, ket) in off_diagonal(n) {
            let _pair = scope!("pair second");
            let entry = &pairs[at(bra, ket)];
            let (along1, along2) = (
                (first.0, &first.1[at(bra, ket)]),
                (second.0, &second.1[at(bra, ket)]),
            );
            let s1 = line_step(
                gpu,
                (blocks, entry),
                along1,
                false,
                scratch.host,
                scratch.work,
            )?;
            let s2 = line_step(
                gpu,
                (blocks, entry),
                along2,
                false,
                scratch.host,
                scratch.work,
            )?;
            gpu.stream().zero(pair_bars)?;
            let (base_t, rest) = norms[at(bra, ket)].split_at_mut(1);
            let (t_dot, t_ddot) = rest.split_at_mut(1);
            with_pair(&mut bars[0], pair_bars, act, |on| {
                for (x, (&class, &count)) in finished.iter().zip(sizes).enumerate() {
                    // B's jet, ½ (W_{bra ket} c^ket + W_{ket bra} c^bra).
                    let b: Vec<Jet> = (0..count)
                        .map(|t| {
                            lin(
                                c[ket][x][t],
                                0.5 * w[at(bra, ket)],
                                c[bra][x][t],
                                0.5 * w[at(ket, bra)],
                            )
                        })
                        .collect();
                    self.pair_class(
                        &PairClass {
                            class,
                            entry,
                            along1,
                            along2,
                            s1,
                            s2,
                        },
                        &b,
                        PairNorms {
                            base_t: &base_t[0][x][..],
                            t_dot: &mut t_dot[0][x][..],
                            t_ddot: &mut t_ddot[0][x][..],
                        },
                        on,
                        scratch.lend(),
                    )?;
                }
                Ok(())
            })?;
            transition(
                bra,
                ket,
                [
                    part(&*pair_bars, 0, n2),
                    part(&*pair_bars, n2, n4),
                    part(&*pair_bars, n2 + n4, pair_len - n2 - n4),
                ],
            )?;
        }
        Ok(())
    }

    /// Walks one ordered pair's class at B's jet `b`: along ẋ at 2Ḃ, which
    /// reads Ṫ and ∂²T, and at B by the even stencil; along ẍ at B, which
    /// reads ∂_ẍ T; its base pass at B̈ and the centre times B.
    #[expect(
        clippy::disallowed_macros,
        reason = "the pass's seeds and reads, a double a perturber"
    )]
    #[track_caller]
    fn pair_class<L, H>(
        &self,
        pair: &PairClass<'_, D>,
        b: &[Jet],
        norms: PairNorms<'_>,
        on: &mut EnergyBars<'_>,
        mut scratch: Scratch<'_, '_, L, H>,
    ) -> Status
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let Self {
            gpu,
            counts,
            blocks,
            batch,
            lens,
            ..
        } = *self;
        let PairClass {
            class,
            entry,
            along1,
            along2,
            s1,
            s2,
        } = *pair;
        let PairNorms {
            base_t,
            t_dot,
            t_ddot,
        } = norms;
        let count = b.len();
        let order = |k: usize| -> Vec<f64> { b.iter().map(|j| j[k]).collect() };
        let (mut read, mut scaled) = (vec![0.0; count], vec![0.0; count]);
        let mut centre = 0.0;
        if let Some(s) = s1 {
            let twice: Vec<f64> = b.iter().map(|j| 2.0 * j[1]).collect();
            pair_rungs_into(
                gpu,
                (class, counts, batch, lens),
                (blocks, entry),
                (along1, s),
                &twice,
                (&mut *t_dot, Some((base_t, &mut *t_ddot))),
                (&mut read, &mut scaled),
                on,
                (&mut *scratch.lambda, scratch.frozen),
                scratch.host,
                scratch.work,
            )?;
            self.pair_even(pair, s, &order(0), &mut scaled, on, scratch.lend())?;
            centre = Stencil::centre(s);
        }
        if let Some(s) = s2 {
            pair_rungs_into(
                gpu,
                (class, counts, batch, lens),
                (blocks, entry),
                (along2, s),
                &order(0),
                (&mut *t_ddot, None),
                (&mut read, &mut scaled),
                on,
                (&mut *scratch.lambda, scratch.frozen),
                scratch.host,
                scratch.work,
            )?;
        }
        let seed: Vec<f64> = b.iter().map(|j| j[2] + centre * j[0]).collect();
        reverse_into(
            gpu,
            class,
            counts,
            blocks,
            (entry, &mut []),
            batch,
            Seed::Transition(&seed),
            on,
            (&mut *scratch.lambda, scratch.frozen),
            scratch.host,
            scratch.work,
        )?;
        Ok(())
    }

    /// Walks one ordered pair's six shifted norm passes of its class along
    /// its first tangent at the step `s`, each seeded with `bar` at its
    /// rung's even-stencil weight (the parent's "The three terms"), its
    /// seed scaled into `scaled` (at least `bar`'s length); the stencil's
    /// centre is the caller's.
    #[track_caller]
    fn pair_even<L, H>(
        &self,
        pair: &PairClass<'_, D>,
        s: f64,
        bar: &[f64],
        scaled: &mut [f64],
        on: &mut EnergyBars<'_>,
        scratch: Scratch<'_, '_, L, H>,
    ) -> Status
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let Self {
            gpu,
            counts,
            blocks,
            batch,
            lens,
            ..
        } = *self;
        let (class, entry, along) = (pair.class, pair.entry, pair.along1);
        let Scratch {
            lambda,
            frozen,
            host,
            work,
        } = scratch;
        let (mut held, mut rest) = split_at_mut(work, lens.iter().sum());
        let line = [(along, 1.0)];
        for (k, weight) in LINE {
            for sign in [1.0, -1.0] {
                let t = sign * k * s;
                let coefficient = Stencil::Even.coefficient(sign, k, weight, s);
                for (to, b) in scaled.iter_mut().zip(bar) {
                    *to = coefficient * b;
                }
                let e_core = moved(entry.e_core, &line, t, |d| d.e_core);
                let e_virt = moved(entry.e_virt, &line, t, |d| d.e_virt);
                let (at_inputs, at_blocks) = shift(
                    gpu,
                    lens,
                    (blocks, entry),
                    &line,
                    t,
                    &mut held,
                    (&e_core, &e_virt),
                )?;
                reverse_into(
                    gpu,
                    class,
                    counts,
                    &at_blocks,
                    (&at_inputs, &mut []),
                    batch,
                    Seed::Transition(&scaled[..bar.len()]),
                    on,
                    (&mut *lambda, frozen),
                    host,
                    &mut rest,
                )?;
            }
        }
        Ok(())
    }

    /// Walks each ket's passes along ẋ at 2ṁ and its base pass at m̈ and
    /// the centre times m.
    #[track_caller]
    pub(super) fn ket_second<L, H>(
        &self,
        kets: &KetJets,
        norms: &[[Vec<Vec<f64>>; 3]],
        t: &mut Tenants<'_, '_, '_, L, H>,
    ) -> Status
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let Self {
            gpu,
            counts,
            blocks,
            pairs,
            w,
            batch,
            first,
            n,
            finished,
            ..
        } = *self;
        let (bars, KetJets { jets, steps }) = (&mut *t.bars, kets);
        let Scratch {
            lambda,
            frozen,
            host,
            work,
        } = t.scratch.lend();
        let at = |i: usize, j: usize| i * n + j;
        for j in 0..n {
            let _ket = scope!("ket second");
            let point = (blocks, &pairs[at(j, j)]);
            let along1 = (first.0, &first.1[at(j, j)]);
            let (head, rest) = bars.split_at_mut(1);
            let mut on = joined(&mut head[0], j.checked_sub(1).map(|r| &mut rest[r]));
            for (x, &class) in finished.iter().enumerate() {
                let m = finish(
                    &jets[j][x],
                    &self.tau(j, x, &jets[j][x], norms),
                    w[at(j, j)],
                );
                let mut seed = m[2].clone();
                if let Some(s) = steps[j] {
                    walk(
                        gpu,
                        class,
                        counts,
                        point,
                        along1,
                        (batch, s, Stencil::Odd),
                        &m[1].scaled(2.0),
                        &mut on,
                        (&mut *lambda, frozen),
                        host,
                        work,
                    )?;
                    seed.add(&m[0], Stencil::centre(s));
                }
                fixed(
                    gpu,
                    class,
                    counts,
                    blocks,
                    &pairs[at(j, j)],
                    batch,
                    Seed::Fixed {
                        p: &seed.p,
                        q: &seed.q,
                        r: &seed.r,
                        eta: seed.eta,
                        one: None,
                    },
                    &mut on,
                    (&mut *lambda, frozen),
                    host,
                    work,
                )?;
            }
        }
        Ok(())
    }

    /// Reports the empty perturbers: per ket each one its guard drops with
    /// its N̈, and each coupling whose bra's is populated with Ṫ̄.
    #[expect(
        clippy::disallowed_macros,
        reason = "the report, an entry an empty perturber"
    )]
    pub(super) fn empty(
        &self,
        jets: &[Vec<[Report; 3]>],
        norms: &[[Vec<Vec<f64>>; 3]],
    ) -> QdSecondEmpty {
        let Self {
            n, finished, sizes, ..
        } = *self;
        let at = |i: usize, j: usize| i * n + j;
        let mut report = QdSecondEmpty {
            kets: vec![Vec::new(); n],
            couplings: Vec::new(),
        };
        for j in 0..n {
            for (x, &class) in finished.iter().enumerate() {
                let [base, _, ddot] = &jets[j][x];
                for t in (0..sizes[x]).filter(|&t| guarded(base, t)) {
                    report.kets[j].push((class, t, ddot.norm[t]));
                    for i in (0..n).filter(|&i| i != j && !guarded(&jets[i][x][0], t)) {
                        let t_bar = 0.5 * (norms[at(i, j)][1][x][t] + norms[at(j, i)][1][x][t]);
                        report.couplings.push((i, j, class, t, t_bar));
                    }
                }
            }
        }
        report
    }

    /// Builds the forward's n² elements from the base reads: the diagonal's
    /// Σ N c, the couplings' Σ T̄ c of their ket, Sijrs's on the diagonal.
    #[expect(
        clippy::disallowed_methods,
        reason = "the elements, eight classes each"
    )]
    pub(super) fn elements(
        &self,
        own: &[Vec<Report>],
        norms: &[[Vec<Vec<f64>>; 3]],
        c: &[Vec<Vec<Jet>>],
        sijrs: &ClassEnergy,
    ) -> Result<Vec<ClassEnergies>> {
        let Self { n, finished, .. } = *self;
        let at = |i: usize, j: usize| i * n + j;
        let mut out = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                let mut classes = Vec::with_capacity(Class::ALL.len());
                for &class in &Class::ALL {
                    if class == Class::Sijrs {
                        classes.push(if i == j {
                            sijrs.clone()
                        } else {
                            ClassEnergy::none()
                        });
                        continue;
                    }
                    let Some(x) = finished.iter().position(|&f| f == class) else {
                        classes.push(ClassEnergy::none());
                        continue;
                    };
                    let cs = c[j][x].iter().map(|jet| jet[0]);
                    let t: Vec<f64> = if i == j {
                        own[j][x].norm.clone()
                    } else {
                        (norms[at(i, j)][0][x].iter())
                            .zip(&norms[at(j, i)][0][x])
                            .map(|(a, b)| 0.5 * (a + b))
                            .collect()
                    };
                    classes.push(ClassEnergy {
                        norm: t.iter().sum(),
                        energy: t.iter().zip(cs.clone()).map(|(t, c)| t * c).sum(),
                        amplitudes: if i == j { cs.collect() } else { Vec::new() },
                    });
                }
                out.push(eight(classes)?);
            }
        }
        Ok(out)
    }
}
