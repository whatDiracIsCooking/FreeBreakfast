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
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, split_at_mut,
};
use fb_core_gpu::scope;

use super::empty::{Tuple, coupling_scores, populated_into, refusal};
use super::multipliers::{Fixed, amplitudes_dot_into, derivative_into, guarded};
use super::sc::{QdEmptyReport, WHO};
#[cfg(doc)]
use super::sc::{sc_effective_hamiltonian_hvp_partnered, sc_effective_hamiltonian_hvp_pooled};
use super::walk_parts::{pair_rungs_into, sijrs_at_trace, with_pair};
use crate::class::{Batch, Class};
use crate::integrals::{Counts, MoBlocks};
use crate::nevpt2::pc_adjoint::Report as Lender;
use crate::nevpt2::qd::states;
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

/// The point [`partnered`] walks: the guard, the spaces, the MO blocks,
/// the n × n entries, W, the batch and the frozen core's count.
pub(super) struct Point<'a, S> {
    /// The guard.
    pub(super) gpu: &'a GpuResources,
    /// The spaces.
    pub(super) counts: &'a Counts,
    /// The point's MO blocks.
    pub(super) blocks: &'a MoBlocks<S>,
    /// The point's entries, n × n row-major.
    pub(super) pairs: &'a [EnergyInputs<'a>],
    /// W, n × n row-major.
    pub(super) w: &'a [f64],
    /// The classes' batch.
    pub(super) batch: Batch,
    /// The frozen core's count, Λ's.
    pub(super) frozen: usize,
}

/// The lines [`partnered`] walks along: the directions and their partners.
pub(super) struct Lines<'a, D> {
    /// Each direction's blocks and entries.
    pub(super) directions: &'a [(&'a MoBlocks<D>, &'a [EnergyInputs<'a>])],
    /// None, or each direction's partner's blocks and entries.
    pub(super) partners: &'a [(&'a MoBlocks<D>, &'a [EnergyInputs<'a>])],
}

/// What [`partnered`] adds onto and hands over: the bar sets, the Λs and
/// the transition bars' callback.
pub(super) struct Sinks<'a, 'b, L, T> {
    /// Each direction's n bar sets, direction after direction.
    pub(super) bars: &'a mut [EnergyBars<'b>],
    /// Each direction's Λ.
    pub(super) lambdas: &'a mut [L],
    /// Takes `(u, bra, ket, [dm1, dm2, dm3])`, a pair's transition bars'
    /// tangent.
    pub(super) transition: T,
}

/// What every stage of [`partnered`] reads: the point, the rows' store
/// and the classes walked.
struct Walk<'a, S, R> {
    /// The point.
    point: &'a Point<'a, S>,
    /// The rows' store.
    store: R,
    /// The states.
    n: usize,
    /// The classes walked but Sijrs, in [`Class::ALL`]'s order.
    finished: Vec<Class>,
    /// Each of `finished`'s perturbers.
    sizes: Vec<usize>,
    /// The shifted inputs' lengths.
    lens: [usize; 15],
}

/// The host end and the carved scratch of [`partnered`].
struct Tenants<'a, 's, H> {
    /// The doubles' host end.
    host: &'a mut Option<H>,
    /// One pair's transition bars.
    pair_bars: PartMut<'s, f64>,
    /// The walks' scratch.
    work: PartMut<'s, f64>,
}

/// The base reads and multipliers of [`partnered`], once a call: per ket
/// or ordered pair, then per class walked.
struct Base<B> {
    /// `[ket][class]`: each ket's own tables.
    own: Vec<Vec<Report<B>>>,
    /// `[pair][class]`: each ordered pair's norms, the diagonal's empty.
    norms: Vec<Vec<B>>,
    /// `[ket][class]`: the amplitudes c.
    c: Vec<Vec<B>>,
    /// `[ket][class]`: τ.
    tau: Vec<Vec<B>>,
    /// `[ket][class]`: the multipliers (P, Q, a, b).
    fixed: Vec<Vec<Fixed<B>>>,
    /// Each ket's largest rounding bound, where W weighs it.
    rounding: Vec<Option<Rounding>>,
}

/// Refuses a W, directions, partners, bar sets or Λs that are not `n`
/// states'.
fn walk_extents<D>(
    n: usize,
    w: usize,
    lines: &Lines<'_, D>,
    bars: usize,
    lambdas: usize,
) -> Status {
    let Lines {
        directions,
        partners,
    } = lines;
    let m = directions.len();
    if w != n * n
        || m == 0
        || bars != m * n
        || lambdas != m
        || directions.iter().any(|(_, d)| d.len() != n * n)
    {
        return Err(Error::config(format!(
            "{WHO}: {n} states take W of {} and, per direction, {} entries, {n} bar sets and one \
             Λ, at least one direction; given W of {}, {m} directions, {} bar sets and {} Λs",
            n * n,
            n * n,
            w,
            bars,
            lambdas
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
    Ok(())
}

/// [`sc_effective_hamiltonian_hvp_partnered`]'s and
/// [`sc_effective_hamiltonian_hvp_pooled`]'s walk, its rows lent from
/// `store` (a `Vec` each, or a pool's slab), the diagonal elements'
/// amplitudes kept where `keep`.
#[expect(
    clippy::too_many_lines,
    reason = "the base reads, then per direction the kets, the pairs, the kets' tangents and Sijrs, in order"
)]
#[expect(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "the call's few n- and class-long lists of rows, and the reports' defects, one a partner"
)]
#[track_caller]
pub(super) fn partnered<S, D, L, T, H, R>(
    point: &Point<'_, S>,
    lines: &Lines<'_, D>,
    sinks: Sinks<'_, '_, L, T>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
    store: R,
    keep: bool,
) -> Result<(Vec<ClassEnergies>, Vec<QdEmptyReport>)>
where
    S: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
    L: DeviceSliceMut<f64>,
    T: FnMut(usize, usize, usize, [Part<'_, f64>; 3]) -> Status,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    R: Lender + Copy,
{
    let Point {
        gpu,
        counts,
        blocks,
        pairs,
        w,
        batch,
        frozen,
    } = *point;
    let Lines {
        directions,
        partners,
    } = *lines;
    let Sinks {
        bars,
        lambdas,
        mut transition,
    } = sinks;
    let given: Vec<Option<EnergyInputs<'_>>> = pairs.iter().copied().map(Some).collect();
    let n = states(WHO, &given)?;
    let m = directions.len();
    walk_extents(n, w.len(), lines, bars.len(), lambdas.len())?;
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
    let (pair_bars, work) = split_at_mut(scratch, pair_len);
    let at = |i: usize, j: usize| i * n + j;
    let finished: Vec<Class> = Class::ALL
        .iter()
        .copied()
        .filter(|&c| c != Class::Sijrs && walked(c, counts))
        .collect();
    let sizes: Vec<usize> = finished.iter().map(|&c| perturbers(c, counts)).collect();
    let walk = Walk {
        point,
        store,
        n,
        finished,
        sizes,
        lens: shifted_lens(counts),
    };
    let mut tenants = Tenants {
        host,
        pair_bars,
        work,
    };
    // The base reads, once: each ket's own tables and each ordered pair's
    // norms, at zero multipliers (onto the first direction's bars, nothing).
    let own = walk.own_reads(&mut bars[..n], &mut lambdas[0], &mut tenants)?;
    let norms = walk.pair_reads(&own, &mut bars[0], &mut lambdas[0], &mut tenants)?;
    let whole = walk.base_multipliers(own, norms)?;
    let Base {
        own,
        norms,
        c,
        tau,
        fixed: base,
        rounding,
    } = &whole;
    let (finished, sizes) = (walk.finished.clone(), walk.sizes.clone());
    let none = || walk.no_rows();
    let weighted = |j: usize, x: usize, diagonal: &[f64], of: &[Vec<R::Buf>], out: &mut [f64]| {
        walk.weighted(j, x, diagonal, of, out);
    };
    let pair_bar = |bra: usize, ket: usize, x: usize, of: &[Vec<R::Buf>], out: &mut [f64]| {
        walk.pair_bar(bra, ket, x, of, out);
    };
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
            let step = line_step(gpu, point, along, false, tenants.host, &mut tenants.work)?;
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
                    tenants.host,
                    &mut tenants.work,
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
                        tenants.host,
                        &mut tenants.work,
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
                let step = line_step(
                    gpu,
                    (blocks, entry),
                    along,
                    false,
                    tenants.host,
                    &mut tenants.work,
                )?;
                partner_dots[at(bra, ket)] =
                    with_pair(&mut set[0], &mut tenants.pair_bars, act, |on| {
                        let mut out = Vec::new();
                        for (&class, &count) in finished.iter().zip(&sizes) {
                            let mut t_dot = store.lend("a transition tangent", count)?;
                            if let Some(s) = step {
                                let mut read = store.lend("a rung's transition norms", count)?;
                                pair_rungs_into(
                                    gpu,
                                    (class, counts, batch, &walk.lens),
                                    (blocks, entry),
                                    (along, s),
                                    &[],
                                    (&mut t_dot, None),
                                    (&mut read, &mut []),
                                    on,
                                    (&mut *lambda, frozen),
                                    tenants.host,
                                    &mut tenants.work,
                                )?;
                            }
                            out.push(t_dot);
                        }
                        Ok(out)
                    })?;
            }
            gpu.stream().zero(&mut tenants.pair_bars)?;
            let along = (dot_blocks, &dot_entries[at(bra, ket)]);
            let step = line_step(
                gpu,
                (blocks, entry),
                along,
                false,
                tenants.host,
                &mut tenants.work,
            )?;
            let got = with_pair(&mut set[0], &mut tenants.pair_bars, act, |on| {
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
                            (class, counts, batch, &walk.lens),
                            (blocks, entry),
                            (along, s),
                            &bar,
                            (&mut t_dot, Some((&norms[at(bra, ket)][x], &mut t_uu))),
                            (&mut read, &mut scaled),
                            on,
                            (&mut *lambda, frozen),
                            tenants.host,
                            &mut tenants.work,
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
                        tenants.host,
                        &mut tenants.work,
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
                    part(&tenants.pair_bars, 0, n2),
                    part(&tenants.pair_bars, n2, n4),
                    part(&tenants.pair_bars, n2 + n4, pair_len - n2 - n4),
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
                    tenants.host,
                    &mut tenants.work,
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
                    tenants.host,
                    &mut tenants.work,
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
                tenants.host,
                &mut tenants.work,
            )?;
        }
        reports.push(report);
    }
    if let Some(e) = refusal(&couplings_refused, &kets_refused) {
        return Err(e);
    }

    let elements = walk.elements(&whole, &sijrs, keep)?;
    Ok((elements, reports))
}

mod base;
