//! Walks SC-QD's product: the base reads once a call, then each direction's
//! kets, ordered pairs, multipliers' tangent and Sijrs, its rows lent from a store.
//!
//! # Exact by degree, not a difference
//!
//! Along a line of a walk's inputs ([`EnergyInputs`] and the five B blocks)
//! at fixed multipliers, every N, H and T table is a polynomial of degree at
//! most six and the bars of degree at most five ([`crate::nevpt2::sc_hvp`], "Exact
//! by degree, not a difference"); a transition entry's norm walk reads the
//! same slabs and blocks as an own walk's norm. So the seven-point weights
//! are the derivative exactly, the step chosen for rounding alone, each
//! entry its own (each ordered pair moves its own transition RDMs, and each
//! norm's derivative is exact at any step), and no generated reference
//! holds them. It does not hold for the multipliers, which recompute from
//! the tables, nor for Sijrs along ε̇: those are analytic.
//!
//! # The walk
//!
//! Once a call: each ket's own reads and each ordered pair's norms, at zero
//! multipliers. Then per direction: each ket's six shifted own passes at
//! its base multipliers; each ordered pair's six shifted norm passes at its
//! base B and one at Ḃ, its transition dm1, dm2 and dm3 bars' tangent, which
//! the pair's passes alone write, handed to the callback before the next
//! pair; each ket's own pass at the multipliers' tangent; and Sijrs's,
//! which reads no RDM, as [`crate::nevpt2::sc_hvp`]'s at weight tr W (the bars are
//! linear in it). The shared fields' bars land on the direction's first
//! state's set, each state's own RDMs' on its own, as the reverse pass
//! lays them.

use std::ops::{Deref, DerefMut};

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, part, split_at_mut,
};
use fb_core_gpu::scope;

use super::empty::{Tuple, coupling_scores, populated_into, refusal};
use super::multipliers::{Fixed, amplitudes_dot_into, amplitudes_into, derivative_into, guarded};
use super::sc::{QdEmptyReport, WHO};
#[cfg(doc)]
use super::sc::{sc_effective_hamiltonian_hvp_partnered, sc_effective_hamiltonian_hvp_pooled};
use super::walk_parts::{ZERO, pair_rungs_into, sijrs_at_trace, with_pair};
use crate::class::{Batch, Class};
use crate::integrals::{Counts, MoBlocks};
use crate::nevpt2::pc_adjoint::Report as Lender;
use crate::nevpt2::qd::{eight, states};
use crate::nevpt2::qd_adjoint::off_diagonal;
use crate::nevpt2::sc::{ClassEnergies, ClassEnergy, EnergyInputs, perturbers, walked};
use crate::nevpt2::sc_adjoint::{
    EnergyBars, Report, Seed, fixed_into, joined, reverse_into, transition_len,
};
use crate::nevpt2::sc_hvp::{
    DEFECT, EmptyReport, LINE, Line, Rounding, line_step, partner_scores_into, rungs_into,
    shifted_lens,
};

/// A report's rows, `count` zeros each, lent from `store`.
fn lent<R: Lender>(store: R, count: usize, eta: Option<(f64, f64)>) -> Result<Report<R::Buf>> {
    Ok(Report {
        norm: store.lend("a read's N", count)?,
        h: store.lend("a read's H", count)?,
        delta: store.lend("a read's Δ", count)?,
        eta,
    })
}

/// `count`-long rows, `K` of them, lent from `store`.
fn rows<R: Lender, const K: usize>(store: R, what: &str, count: usize) -> Result<[R::Buf; K]> {
    let mut out: [R::Buf; K] = std::array::from_fn(|_| R::Buf::default());
    for row in &mut out {
        *row = store.lend(what, count)?;
    }
    Ok(out)
}

/// A read's rows, borrowed.
fn view<B: Deref<Target = [f64]>>(read: &Report<B>) -> Report<&[f64]> {
    Report {
        norm: &read.norm,
        h: &read.h,
        delta: &read.delta,
        eta: read.eta,
    }
}

/// [`sc_effective_hamiltonian_hvp_partnered`]'s and
/// [`sc_effective_hamiltonian_hvp_pooled`]'s walk, its rows lent from
/// `store` (a `Vec` each, or a pool's slab), the diagonal elements'
/// amplitudes kept where `keep`.
#[expect(
    clippy::too_many_arguments,
    reason = "the point, the directions, the bars, the host end and scratch, and the rows' store"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the base reads, then per direction the kets, the pairs, the kets' tangents and Sijrs, in order"
)]
#[expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "the call's few n- and class-long lists of rows, and the reports' defects, one a partner"
)]
#[expect(
    clippy::type_complexity,
    reason = "each direction's blocks and entries, as the walks take them"
)]
#[track_caller]
pub(super) fn partnered<D, H, R>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    (pairs, w, batch): (&[EnergyInputs<'_>], &[f64], Batch),
    (directions, partners): (
        &[(&MoBlocks<D>, &[EnergyInputs<'_>])],
        &[(&MoBlocks<D>, &[EnergyInputs<'_>])],
    ),
    (bars, (lambdas, frozen), mut transition): (
        &mut [EnergyBars<'_>],
        (&mut [impl DeviceSliceMut<f64>], usize),
        impl FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    ),
    (host, scratch): (&mut Option<H>, &mut impl DeviceSliceMut<f64>),
    (store, keep): (R, bool),
) -> Result<(Vec<ClassEnergies>, Vec<QdEmptyReport>)>
where
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    R: Lender + Copy,
{
    let given: Vec<Option<EnergyInputs<'_>>> = pairs.iter().copied().map(Some).collect();
    let n = states(WHO, &given)?;
    let m = directions.len();
    if w.len() != n * n
        || m == 0
        || bars.len() != m * n
        || lambdas.len() != m
        || directions.iter().any(|(_, d)| d.len() != n * n)
    {
        return Err(Error::config(format!(
            "{WHO}: {n} states take W of {} and, per direction, {} entries, {n} bar sets and one \
             Λ, at least one direction; given W of {}, {m} directions, {} bar sets and {} Λs",
            n * n,
            n * n,
            w.len(),
            bars.len(),
            lambdas.len()
        )));
    }
    if !(partners.is_empty() || partners.len() == m)
        || partners.iter().any(|(_, d)| d.len() != n * n)
    {
        return Err(Error::config(format!(
            "{WHO}: partners are none or one a direction, each of {} entries; given {} partners \
             for {m} directions",
            n * n,
            partners.len()
        )));
    }
    // Each direction's report holds one defect, its partner's, when
    // partners are given.
    let slots = usize::from(!partners.is_empty());
    let (mut couplings_refused, mut kets_refused) = (Vec::new(), Vec::new());
    let act = counts.act;
    let (n2, n4) = (act * act, act.pow(4));
    let pair_len = transition_len(act);
    if scratch.len() < pair_len {
        return Err(Error::config(format!(
            "{WHO}: the scratch is {} doubles, under one pair's {pair_len} transition bars",
            scratch.len()
        )));
    }
    let (mut pair_bars, mut work) = split_at_mut(scratch, pair_len);
    let lens = shifted_lens(counts);
    let at = |i: usize, j: usize| i * n + j;
    let finished: Vec<Class> = Class::ALL
        .iter()
        .copied()
        .filter(|&c| c != Class::Sijrs && walked(c, counts))
        .collect();
    let sizes: Vec<usize> = finished.iter().map(|&c| perturbers(c, counts)).collect();
    let none = || -> Vec<Vec<R::Buf>> { (0..n * n).map(|_| Vec::new()).collect() };

    // The base reads, once: each ket's own tables and each ordered pair's
    // norms, at zero multipliers (onto the first direction's bars, nothing).
    let mut own: Vec<Vec<Report<R::Buf>>> = Vec::new();
    {
        let (first, rest) = bars[..n].split_at_mut(1);
        for j in 0..n {
            let _ket = scope!("ket reads");
            let mut on = joined(&mut first[0], j.checked_sub(1).map(|r| &mut rest[r]));
            let mut reads = Vec::new();
            for (&class, &count) in finished.iter().zip(&sizes) {
                let mut read = lent(store, count, None)?;
                read.eta = fixed_into(
                    gpu,
                    class,
                    counts,
                    blocks,
                    (
                        &pairs[at(j, j)],
                        [&mut read.norm[..], &mut read.h[..], &mut read.delta[..]],
                    ),
                    batch,
                    ZERO,
                    &mut on,
                    (&mut lambdas[0], frozen),
                    host,
                    &mut work,
                )?;
                reads.push(read);
            }
            own.push(reads);
        }
    }
    let mut norms = none();
    for (bra, ket) in off_diagonal(n) {
        let _pair = scope!("pair reads");
        let got = with_pair(&mut bars[0], &mut pair_bars, act, |on| {
            let mut out = Vec::new();
            for (&class, &count) in finished.iter().zip(&sizes) {
                let mut t = store.lend("a transition's norms", count)?;
                reverse_into(
                    gpu,
                    class,
                    counts,
                    blocks,
                    (&pairs[at(bra, ket)], &mut t),
                    batch,
                    Seed::Transition(&[]),
                    on,
                    (&mut lambdas[0], frozen),
                    host,
                    &mut work,
                )?;
                out.push(t);
            }
            Ok(out)
        })?;
        for (x, (t, class)) in got.iter().zip(&finished).enumerate() {
            for state in [ket, bra] {
                if t.len() != own[state][x].norm.len() {
                    return Err(Error::config(format!(
                        "{WHO}: state {state}'s {class:?} ket has {} perturbers, and the \
                         transition ({bra}, {ket}) {}",
                        own[state][x].norm.len(),
                        t.len()
                    )));
                }
            }
        }
        norms[at(bra, ket)] = got;
    }

    // The base multipliers: c per ket, τ, (P, Q, a, b) per ket, B per
    // ordered pair.
    let mut c: Vec<Vec<R::Buf>> = Vec::with_capacity(n);
    for reads in &own {
        let mut cs = Vec::with_capacity(reads.len());
        for read in reads {
            let mut row = store.lend("an amplitude row", read.norm.len())?;
            amplitudes_into(read, &mut row);
            cs.push(row);
        }
        c.push(cs);
    }
    // τ = W_JJ diagonal + Σ_{I≠J} W_IJ T̄_IJ into `out`, T̄ the mean of
    // the two ordered pairs' rows of `of`.
    let weighted = |j: usize, x: usize, diagonal: &[f64], of: &[Vec<R::Buf>], out: &mut [f64]| {
        for (o, v) in out.iter_mut().zip(diagonal) {
            *o = w[at(j, j)] * v;
        }
        for i in (0..n).filter(|&i| i != j) {
            let means = of[at(i, j)][x].iter().zip(&of[at(j, i)][x][..]);
            for (t, (a, b)) in out.iter_mut().zip(means) {
                *t += w[at(i, j)] * (0.5 * (a + b));
            }
        }
    };
    let mut tau: Vec<Vec<R::Buf>> = Vec::with_capacity(n);
    for (j, reads) in own.iter().enumerate() {
        let mut ts = Vec::with_capacity(finished.len());
        for (x, (read, &count)) in reads.iter().zip(&sizes).enumerate() {
            let mut row = store.lend("τ", count)?;
            weighted(j, x, &read.norm, &norms, &mut row);
            ts.push(row);
        }
        tau.push(ts);
    }
    let mut base: Vec<Vec<Fixed<R::Buf>>> = Vec::with_capacity(n);
    for (j, ((reads, cs), ts)) in own.iter().zip(&c).zip(&tau).enumerate() {
        let mut fs = Vec::with_capacity(finished.len());
        for (((read, c), tau), &count) in reads.iter().zip(cs).zip(ts).zip(&sizes) {
            let rows = rows(store, "a multiplier row", count)?;
            fs.push(Fixed::at(read, c, tau, w[at(j, j)], rows));
        }
        base.push(fs);
    }
    // B_{bra ket} = ½ (W_{bra ket} c^ket + W_{ket bra} c^bra) into `out`.
    let pair_bar = |bra: usize, ket: usize, x: usize, of: &[Vec<R::Buf>], out: &mut [f64]| {
        for (o, (ck, cb)) in out.iter_mut().zip(of[ket][x].iter().zip(&of[bra][x][..])) {
            *o = 0.5 * (w[at(bra, ket)] * ck + w[at(ket, bra)] * cb);
        }
    };

    // Each ket's largest rounding bound over its kept perturbers, where W
    // weighs it (Σ_I |W_IJ| > 0; the module's "The rounding report").
    let rounding: Vec<Option<Rounding>> = (0..n)
        .map(|j| {
            let weighed = (0..n).any(|i| w[at(i, j)] != 0.0);
            (finished.iter().zip(&own[j]))
                .filter(|_| weighed)
                .fold(None, |m, (&class, read)| {
                    Rounding::larger(m, Rounding::largest(class, read))
                })
        })
        .collect();

    let mut sijrs = ClassEnergy::none();
    let mut reports = Vec::with_capacity(m);
    for (u, &(dot_blocks, dot_entries)) in directions.iter().enumerate() {
        let set = &mut bars[u * n..(u + 1) * n];
        let lambda = &mut lambdas[u];
        let partner = partners.get(u).copied();
        let mut report = QdEmptyReport {
            coupling_defects: vec![0.0; slots],
            ..QdEmptyReport::default()
        };

        // Each ket's shifted own passes at its base multipliers, the reads'
        // derivatives, and the empty perturbers u populates: each its ray's
        // limit (T̄, η, N^uu, H^uu), N^uu zero where it is not populated
        // (a populated one's is above zero).
        let mut dots: Vec<Vec<Report<R::Buf>>> = Vec::new();
        let mut steps = Vec::with_capacity(n);
        let mut both: Vec<Option<Vec<[R::Buf; 5]>>> = Vec::with_capacity(n);
        let mut limits: Vec<Vec<[R::Buf; 4]>> = Vec::with_capacity(n);
        for j in 0..n {
            let _ket = scope!("ket shifted");
            let point = (blocks, &pairs[at(j, j)]);
            let along = (dot_blocks, &dot_entries[at(j, j)]);
            let step = line_step(gpu, point, along, false, host, &mut work)?;
            let (first, rest) = set.split_at_mut(1);
            let mut on = joined(&mut first[0], j.checked_sub(1).map(|r| &mut rest[r]));
            let mut ket = Vec::new();
            let mut ket_rungs: Vec<Vec<Report<R::Buf>>> = Vec::new();
            for (x, (&class, &count)) in finished.iter().zip(&sizes).enumerate() {
                let read = &own[j][x];
                let mut dot = lent(store, count, read.eta.map(|_| (0.0, 0.0)))?;
                let Some(s) = step else {
                    ket.push(dot);
                    continue;
                };
                let b = &base[j][x];
                let mut reads = (0..2 * LINE.len())
                    .map(|_| lent(store, count, None))
                    .collect::<Result<Vec<_>>>()?;
                let [mut p, mut q] = rows(store, "a rung's multipliers", count)?;
                rungs_into(
                    gpu,
                    class,
                    counts,
                    point,
                    &[(along, 1.0)],
                    (batch, s),
                    Some((&b.p, &b.q, b.eta)),
                    (&mut reads, (&mut p, &mut q)),
                    &mut on,
                    (&mut *lambda, frozen),
                    host,
                    &mut work,
                )?;
                derivative_into(class, read, &reads, s, &mut dot)?;
                ket.push(dot);
                ket_rungs.push(reads);
            }
            let mut rays: Vec<[R::Buf; 4]> = sizes
                .iter()
                .map(|&count| rows(store, "a ray's limit", count))
                .collect::<Result<_>>()?;
            let mut got = EmptyReport::default();
            let mut scored = None;
            let mut defects = vec![0.0_f64; slots];
            if let Some(s) = step {
                let lines: Vec<(Class, Line<&[f64]>)> = (finished.iter().zip(&own[j]))
                    .zip(&ket_rungs)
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
                    let [mut nn, mut hh] = rows(store, "a second table", line.base.norm.len())?;
                    line.second_into((&mut nn, &mut hh));
                    seconds.push([nn, hh]);
                }
                got = populated_into(&own[j], &seconds, s, &finished, &mut rays);
                // The partner's score on the tuples both populate, and the
                // mean η there in the ray's limit.
                if let Some((v_blocks, v_entries)) = partner.filter(|_| got.population > 0.0) {
                    let n_u: Vec<&[f64]> = seconds.iter().map(|[nn, _]| &nn[..]).collect();
                    let h_u: Vec<&[f64]> = seconds.iter().map(|[_, hh]| &hh[..]).collect();
                    let mut tables: Vec<[R::Buf; 4]> = sizes
                        .iter()
                        .map(|&count| rows(store, "a partner's second table", count))
                        .collect::<Result<_>>()?;
                    let mut scores: Vec<[R::Buf; 5]> = sizes
                        .iter()
                        .map(|&count| rows(store, "a partner's score", count))
                        .collect::<Result<_>>()?;
                    let most = sizes.iter().copied().max().unwrap_or(0);
                    let mut rung = (0..2 * LINE.len())
                        .map(|_| lent(store, most, None))
                        .collect::<Result<Vec<_>>>()?;
                    let moved = partner_scores_into(
                        gpu,
                        counts,
                        point,
                        (along, (v_blocks, &v_entries[at(j, j)])),
                        batch,
                        (&lines, &n_u, &h_u, got.scale),
                        (&mut tables, &mut scores, &mut rung),
                        &mut on,
                        (&mut *lambda, frozen),
                        host,
                        &mut work,
                    )?;
                    if moved {
                        scored = Some(scores);
                    }
                }
            }
            for (((&class, read), ray), scores) in finished
                .iter()
                .zip(&own[j])
                .zip(&mut rays)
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
                        kets_refused.push(format!(
                            "state {j}, {class:?} perturber {t}, direction {u} and its partner: \
                             rho_tau {:.3e}, weighted {:.3e}",
                            rho[t], weighted_rho[t]
                        ));
                    }
                    ray_eta[t] = eta[t];
                    tbar[t] = -1.0 / (read.delta[t] + eta[t]);
                }
            }
            report.kets.push(EmptyReport {
                defects,
                rounding: rounding[j],
                ..got
            });
            both.push(scored);
            steps.push(step);
            limits.push(rays);
            dots.push(ket);
        }
        // The amplitudes the fixed-multiplier term takes along u: c, and
        // T̄ on each perturber u populates.
        let mut c_ray: Vec<Vec<R::Buf>> = Vec::with_capacity(n);
        let mut c_dot: Vec<Vec<R::Buf>> = Vec::with_capacity(n);
        for j in 0..n {
            let (mut ray_row, mut dot_row) = (Vec::new(), Vec::new());
            for (x, &count) in sizes.iter().enumerate() {
                let [tbar, _, nuu, _] = &limits[j][x];
                let mut row = store.lend("an amplitude row along u", count)?;
                for (t, o) in row.iter_mut().enumerate() {
                    *o = if nuu[t] == 0.0 { c[j][x][t] } else { tbar[t] };
                }
                ray_row.push(row);
                let mut row = store.lend("an amplitude tangent", count)?;
                amplitudes_dot_into(&own[j][x], &dots[j][x], &mut row);
                dot_row.push(row);
            }
            c_ray.push(ray_row);
            c_dot.push(dot_row);
        }

        // Each ordered pair's shifted norm passes at its base B (T̄ on the
        // perturbers u populates), and one at Ḃ; its transition bars'
        // tangent handed over, and its T second tables kept.
        let mut norm_dots = none();
        let mut norm_seconds = none();
        // And, where its bra or ket has a tuple u and the partner both
        // populate, its six shifted norm passes along the partner: Ṫ_v.
        let mut partner_dots = none();
        let scored = |j: usize| {
            both[j]
                .iter()
                .flatten()
                .any(|[flag, ..]| flag.iter().any(|&f| f != 0.0))
        };
        for (bra, ket) in off_diagonal(n) {
            let _pair = scope!("pair shifted");
            let entry = &pairs[at(bra, ket)];
            if let Some((v_blocks, v_entries)) = partner.filter(|_| scored(bra) || scored(ket)) {
                let along = (v_blocks, &v_entries[at(bra, ket)]);
                let step = line_step(gpu, (blocks, entry), along, false, host, &mut work)?;
                partner_dots[at(bra, ket)] = with_pair(&mut set[0], &mut pair_bars, act, |on| {
                    let mut out = Vec::new();
                    for (&class, &count) in finished.iter().zip(&sizes) {
                        let mut t_dot = store.lend("a transition tangent", count)?;
                        if let Some(s) = step {
                            let mut read = store.lend("a rung's transition norms", count)?;
                            pair_rungs_into(
                                gpu,
                                (class, counts, batch, &lens),
                                (blocks, entry),
                                (along, s),
                                &[],
                                (&mut t_dot, None),
                                (&mut read, &mut []),
                                on,
                                (&mut *lambda, frozen),
                                host,
                                &mut work,
                            )?;
                        }
                        out.push(t_dot);
                    }
                    Ok(out)
                })?;
            }
            gpu.stream().zero(&mut pair_bars)?;
            let along = (dot_blocks, &dot_entries[at(bra, ket)]);
            let step = line_step(gpu, (blocks, entry), along, false, host, &mut work)?;
            let got = with_pair(&mut set[0], &mut pair_bars, act, |on| {
                let (mut dots_out, mut seconds_out) = (Vec::new(), Vec::new());
                for (x, (&class, &count)) in finished.iter().zip(&sizes).enumerate() {
                    let mut t_dot = store.lend("a transition tangent", count)?;
                    let mut t_uu = store.lend("a transition second table", count)?;
                    if let Some(s) = step {
                        let mut bar = store.lend("a transition's multipliers", count)?;
                        pair_bar(bra, ket, x, &c_ray, &mut bar);
                        let [mut read, mut scaled] =
                            rows(store, "a rung's transition norms", count)?;
                        pair_rungs_into(
                            gpu,
                            (class, counts, batch, &lens),
                            (blocks, entry),
                            (along, s),
                            &bar,
                            (&mut t_dot, Some((&norms[at(bra, ket)][x], &mut t_uu))),
                            (&mut read, &mut scaled),
                            on,
                            (&mut *lambda, frozen),
                            host,
                            &mut work,
                        )?;
                    }
                    let mut bar_dot = store.lend("a transition's multipliers' tangent", count)?;
                    pair_bar(bra, ket, x, &c_dot, &mut bar_dot);
                    reverse_into(
                        gpu,
                        class,
                        counts,
                        blocks,
                        (entry, &mut []),
                        batch,
                        Seed::Transition(&bar_dot),
                        on,
                        (&mut *lambda, frozen),
                        host,
                        &mut work,
                    )?;
                    dots_out.push(t_dot);
                    seconds_out.push(t_uu);
                }
                Ok((dots_out, seconds_out))
            })?;
            (norm_dots[at(bra, ket)], norm_seconds[at(bra, ket)]) = got;
            transition(
                u,
                bra,
                ket,
                [
                    part(&pair_bars, 0, n2),
                    part(&pair_bars, n2, n4),
                    part(&pair_bars, n2 + n4, pair_len - n2 - n4),
                ],
            )?;
        }

        // The coupling defects: per ket with a tuple both populate and per
        // bra, ρ_τ by the tuple's share of the coupling's first order.
        for j in (0..n).filter(|&j| scored(j)) {
            for i in (0..n).filter(|&i| i != j) {
                let tuples = || {
                    let (own, both) = (&own, &both);
                    let (norm_dots, partner_dots) = (&norm_dots, &partner_dots);
                    finished.iter().enumerate().flat_map(move |(x, &class)| {
                        let read = &own[j][x];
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
                                0.5 * (get(at(i, j)) + get(at(j, i)))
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
                        couplings_refused.push(format!(
                            "coupling ({i}, {j}), {class:?} tuple {t}, direction {u} and its \
                             partner: rho_tau {:.3e}, weighted {weighted:.3e}",
                            tuple.rho.unwrap_or(0.0)
                        ));
                    }
                }
            }
        }

        // Each ket's own pass at the multipliers' tangent.
        for j in 0..n {
            let _ket = scope!("ket tangent");
            let (first, rest) = set.split_at_mut(1);
            let mut on = joined(&mut first[0], j.checked_sub(1).map(|r| &mut rest[r]));
            for (x, (&class, &count)) in finished.iter().zip(&sizes).enumerate() {
                let mut tau_dot = store.lend("τ̇", count)?;
                weighted(j, x, &dots[j][x].norm, &norm_dots, &mut tau_dot);
                let t = Fixed::tangent(
                    (&own[j][x], &dots[j][x]),
                    (&c[j][x], &c_dot[j][x]),
                    (&tau[j][x], &tau_dot),
                    w[at(j, j)],
                    rows(store, "a multiplier tangent", count)?,
                );
                let seed = Seed::Fixed {
                    p: &t.p,
                    q: &t.q,
                    r: &t.r,
                    eta: t.eta,
                    one: None,
                };
                let mut unread = lent(store, count, None)?;
                fixed_into(
                    gpu,
                    class,
                    counts,
                    blocks,
                    (
                        &pairs[at(j, j)],
                        [
                            &mut unread.norm[..],
                            &mut unread.h[..],
                            &mut unread.delta[..],
                        ],
                    ),
                    batch,
                    seed,
                    &mut on,
                    (&mut *lambda, frozen),
                    host,
                    &mut work,
                )?;
            }
            // The ray's limit on ket j's own tables, in six more shifted
            // passes along u at its multipliers alone.
            let Some(s) = steps[j] else { continue };
            let _ray = scope!("ket ray");
            let point = (blocks, &pairs[at(j, j)]);
            let along = (dot_blocks, &dot_entries[at(j, j)]);
            for (x, (&class, &count)) in finished.iter().zip(&sizes).enumerate() {
                let [tbar, ray_eta, nuu, huu] = &limits[j][x];
                if nuu.iter().all(|&v| v == 0.0) {
                    continue;
                }
                let read = &own[j][x];
                let [mut p, mut q] = rows(store, "a ray's multipliers", count)?;
                for t in (0..count).filter(|&t| nuu[t] != 0.0) {
                    let delta = read.delta[t];
                    let tbar2 = tbar[t] * tbar[t];
                    p[t] = w[at(j, j)] * (2.0 * tbar[t] + delta * tbar2);
                    q[t] = w[at(j, j)] * tbar2;
                    for i in (0..n).filter(|&i| i != j && guarded(&own[i][x], t)) {
                        let wij = w[at(i, j)];
                        let t_uu =
                            0.5 * (norm_seconds[at(i, j)][x][t] + norm_seconds[at(j, i)][x][t]);
                        let rho = t_uu / nuu[t];
                        p[t] -= wij * rho * ray_eta[t] * tbar2;
                        q[t] += wij * rho * tbar2;
                        report.coupling_k6 +=
                            wij * (tbar[t] * t_uu + rho * tbar2 * (huu[t] - ray_eta[t] * nuu[t]));
                    }
                }
                let mut reads = (0..2 * LINE.len())
                    .map(|_| lent(store, count, None))
                    .collect::<Result<Vec<_>>>()?;
                let [mut sp, mut sq] = rows(store, "a rung's multipliers", count)?;
                rungs_into(
                    gpu,
                    class,
                    counts,
                    point,
                    &[(along, 1.0)],
                    (batch, s),
                    Some((&p, &q, (0.0, 0.0))),
                    (&mut reads, (&mut sp, &mut sq)),
                    &mut on,
                    (&mut *lambda, frozen),
                    host,
                    &mut work,
                )?;
            }
        }

        // Sijrs at tr W.
        if walked(Class::Sijrs, counts) {
            let trace: f64 = (0..n).map(|j| w[at(j, j)]).sum();
            sijrs = sijrs_at_trace(
                gpu,
                counts,
                (blocks, &pairs[0]),
                (dot_blocks, &dot_entries[0]),
                (batch, trace),
                &mut joined(&mut set[0], None),
                (&mut *lambda, frozen),
                host,
                &mut work,
            )?;
        }
        reports.push(report);
    }
    if let Some(e) = refusal(&couplings_refused, &kets_refused) {
        return Err(e);
    }

    // The elements, from the base reads: the diagonal's Σ N c, the
    // couplings' Σ T̄ c of their ket.
    let mut out = Vec::new();
    for i in 0..n {
        for j in 0..n {
            let mut classes = Vec::new();
            let mut x = 0;
            for &class in &Class::ALL {
                if class == Class::Sijrs {
                    classes.push(if i == j {
                        sijrs.clone()
                    } else {
                        ClassEnergy::none()
                    });
                    continue;
                }
                if !finished.contains(&class) {
                    classes.push(ClassEnergy::none());
                    continue;
                }
                let cs = &c[j][x];
                let (norm, energy) = if i == j {
                    let t = &own[j][x].norm;
                    (
                        t.iter().sum(),
                        t.iter().zip(&cs[..]).map(|(t, c)| t * c).sum(),
                    )
                } else {
                    let t = || {
                        norms[at(i, j)][x]
                            .iter()
                            .zip(&norms[at(j, i)][x][..])
                            .map(|(a, b)| 0.5 * (a + b))
                    };
                    (t().sum(), t().zip(&cs[..]).map(|(t, c)| t * c).sum())
                };
                classes.push(ClassEnergy {
                    norm,
                    energy,
                    amplitudes: if i == j && keep {
                        cs.to_vec()
                    } else {
                        Vec::new()
                    },
                });
                x += 1;
            }
            out.push(eight(classes)?);
        }
    }
    Ok((out, reports))
}
