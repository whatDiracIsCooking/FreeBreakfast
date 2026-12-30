//! Lays the rows a fixed walk of the second line tangent carries, a rung's
//! and the multipliers', and runs one walk at the entries moved along a
//! tangent.

use std::ops::{DerefMut, Range};

use fb_core::error_handling::Status;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, HostSliceMut, part_mut, split_at_mut};

use super::super::pc_adjoint::{Held, HeldField, Rows, couplings_walk};
use super::super::pc_hvp::{ENTRY, Pair, each_tuple, laid, runs};
use super::super::sc::EnergyInputs;
use super::super::sc_hvp::{moved, shift};
use super::couplings::{Sinks, Tangent, Walk};
use crate::class::{Class, shares, sizes, tuples};
use crate::integrals::Counts;

/// `x` over the tuples `ts`, `m` modes each, a tuple's mode `k` at `f` of
/// it, its pairing and `k`.
pub(super) fn fill(
    class: Class,
    counts: &Counts,
    ts: Range<usize>,
    m: usize,
    x: &mut [f64],
    f: &dyn Fn(usize, Pair, usize) -> f64,
) {
    let t0 = ts.start;
    each_tuple(class, counts, ts, |t, pair, _, _| {
        for k in 0..m {
            x[(t - t0) * m + k] = f(t, pair, k);
        }
    });
}

/// Tuple `t`'s w at mode `k` over the multipliers `g` (a row's, by its
/// index in `y`'s layout), by its pairing, `m` modes and `rows` a share.
pub(super) fn w_of(
    g: &dyn Fn(usize) -> f64,
    t: usize,
    pair: Pair,
    k: usize,
    m: usize,
    rows: usize,
) -> f64 {
    let at = t * m + k;
    match pair {
        Pair::Single(s) => s * g(at),
        Pair::Row(p) => 2.0 * g(at) - g(p * m + k),
        Pair::Exchange => 2.0 * g(at) - g(rows + at),
    }
}

/// One slab a rung's reads are added onto, each at the coefficient `c`.
pub(super) struct Read<'r> {
    pub(super) c: f64,
    pub(super) slab: Option<&'r mut [f64]>,
}

/// A rung's rows: its `ȳ` the base walk's, the ket's (`y_bar`) and each
/// bra's (`ys_bar`), scaled by `c`, and what it reads added onto each of
/// `reads`' slabs, laid as [`rows_len`](super::super::pc_hvp)'s rows, `m`
/// modes over `count` tuples.
pub(super) struct Rung<'r> {
    pub(super) c: f64,
    pub(super) y_bar: &'r [f64],
    pub(super) ys_bar: &'r [f64],
    pub(super) m: usize,
    pub(super) count: usize,
    pub(super) reads: [Read<'r>; 2],
}

impl<H> Rows<H> for Rung<'_> {
    fn bars(&mut self, ts: Range<usize>, y_bar: &mut [f64], ys_bar: &mut [f64]) {
        let (rows, nb) = (self.count * self.m, ts.len() * self.m);
        for (from, to) in [(self.y_bar, y_bar), (self.ys_bar, ys_bar)] {
            if from.is_empty() || nb == 0 {
                to.fill(0.0);
                continue;
            }
            for (whole, here) in runs(to.len() / nb, rows, (&ts, self.m)) {
                for (x, v) in to[here].iter_mut().zip(&from[whole]) {
                    *x = self.c * v;
                }
            }
        }
    }

    fn read(&mut self, ts: Range<usize>, y: &[f64], ys: &[f64], delta: &[f64]) {
        let (rows, nb) = (self.count * self.m, ts.len() * self.m);
        if nb == 0 {
            return;
        }
        let (own, theirs) = (y.len() / nb, ys.len() / nb);
        for Read { c, slab } in &mut self.reads {
            let Some(slab) = slab.as_deref_mut() else {
                continue;
            };
            let (yd, rest) = slab.split_at_mut(own * rows);
            let (ysd, dd) = rest.split_at_mut(theirs * rows);
            for (from, to, n) in [(y, yd, own), (ys, ysd, theirs)] {
                for (whole, here) in runs(n, rows, (&ts, self.m)) {
                    for (x, v) in to[whole].iter_mut().zip(&from[here]) {
                        *x += *c * v;
                    }
                }
            }
            for (x, v) in dd[ts.clone()].iter_mut().zip(delta) {
                *x += *c * v;
            }
        }
    }
}

/// A walk's rows at the multipliers `g` (the ket's rows and then each
/// bra's, laid as [`rows_len`](super::super::pc_hvp)'s) scaled by `scale`.
///
/// The ket's `ȳ` is by the energy's pairing at its `weight` and each
/// bra's coupling's at its own of `weights`, each bra's `ȳ` `−W̄_IJ w` (the
/// module's "PC-QD"); plus `y_bar` and `ys_bar`, the base walk's `ȳ` of
/// the ket and the bras, scaled by `centre`. It reads nothing.
pub(super) struct Multiplied<'r> {
    pub(super) scale: f64,
    pub(super) g: &'r [f64],
    pub(super) centre: f64,
    pub(super) y_bar: &'r [f64],
    pub(super) ys_bar: &'r [f64],
    pub(super) weight: f64,
    pub(super) weights: &'r [f64],
    pub(super) class: Class,
    pub(super) counts: &'r Counts,
    pub(super) m: usize,
}

impl<H> Rows<H> for Multiplied<'_> {
    fn bars(&mut self, ts: Range<usize>, y_bar: &mut [f64], ys_bar: &mut [f64]) {
        let m = self.m;
        let (c, g) = (self.scale, self.g);
        let (weight, bras) = (self.weight, self.weights);
        let rows = tuples(self.class, self.counts, sizes(self.class, self.counts).1) * m;
        let own = shares(self.class) * rows;
        let (t0, nb) = (ts.start, ts.len() * m);
        y_bar.fill(0.0);
        ys_bar.fill(0.0);
        each_tuple(self.class, self.counts, ts.clone(), |t, pair, _, _| {
            for k in 0..m {
                let (at, here) = (t * m + k, (t - t0) * m + k);
                let cw = c * weight;
                match pair {
                    Pair::Single(s) => y_bar[here] -= cw * 2.0 * s * g[at],
                    Pair::Row(p) => y_bar[here] -= cw * (4.0 * g[at] - 2.0 * g[p * m + k]),
                    Pair::Exchange => {
                        y_bar[here] -= cw * (4.0 * g[at] - g[rows + at]);
                        y_bar[nb + here] += cw * g[at];
                    }
                }
                // Each bra's coupling −Σ y_I w: its ȳ on y_I, its share of
                // the ket's ȳ. A partner row is in the batch.
                let w = w_of(&|i| g[i], t, pair, k, m, rows);
                for (r, &wb) in bras.iter().enumerate() {
                    let gb = c * wb * g[own + r * rows + at];
                    ys_bar[r * nb + here] -= c * wb * w;
                    match pair {
                        Pair::Single(s) => y_bar[here] -= s * gb,
                        Pair::Row(p) => {
                            y_bar[here] -= 2.0 * gb;
                            y_bar[(p - t0) * m + k] += gb;
                        }
                        Pair::Exchange => {
                            y_bar[here] -= 2.0 * gb;
                            y_bar[nb + here] += gb;
                        }
                    }
                }
            }
        });
        let (c0, ket, theirs) = (self.centre, self.y_bar, self.ys_bar);
        if c0 != 0.0 && nb > 0 {
            for (from, to) in [(ket, &mut *y_bar), (theirs, &mut *ys_bar)] {
                for (whole, here) in runs(to.len() / nb, rows, (&ts, m)) {
                    for (x, v) in to[here].iter_mut().zip(&from[whole]) {
                        *x += c0 * v;
                    }
                }
            }
        }
    }

    fn read(&mut self, _: Range<usize>, _: &[f64], _: &[f64], _: &[f64]) {}
}

/// One fixed walk at the held set `set` with its rows `rows`, at the ket
/// and its bras each moved by `t` along `tangent`.
///
/// Each entry is shifted into the sinks' `held`, [`shift`]'s layout over
/// the walk's `lens`, the ket's whole and each bra's first [`ENTRY`] fields
/// after it; the walk's bars go onto the sinks' bars, pair bars and Λ.
#[track_caller]
pub(super) fn walk_at<K, D, B, S, P, L, H, I, N>(
    walk: &Walk<'_, K, D, B>,
    sinks: &mut Sinks<'_, '_, P, L, H, I, N>,
    tangent: Tangent<'_, D>,
    t: f64,
    set: &Held<S>,
    rows: &mut dyn Rows<H>,
) -> Status
where
    K: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
    S: HeldField,
    P: DeviceSliceMut<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    N: DeviceSliceMut<i32>,
{
    let (gpu, class, counts, batch) = (walk.gpu, walk.class, walk.counts, walk.batch);
    let (blocks, inputs, weight, bras) = (walk.blocks, walk.inputs, walk.weight, walk.bras);
    let (dot_blocks, dot, dots) = (tangent.blocks, tangent.ket, tangent.bras);
    let lens = &walk.x.lens;
    let along = [((dot_blocks, dot), 1.0)];
    let mut entry_lens = *lens;
    entry_lens[ENTRY..].fill(0);
    let (ket_len, entry_len) = (lens.iter().sum(), entry_lens.iter().sum::<usize>());
    let e_core = moved(inputs.e_core, &along, t, |d| d.e_core);
    let e_virt = moved(inputs.e_virt, &along, t, |d| d.e_virt);
    let bra_along: Vec<_> = dots.iter().map(|&d| [((dot_blocks, d), 1.0)]).collect();
    let bra_e: Vec<(Vec<f64>, Vec<f64>)> = bras
        .iter()
        .zip(&bra_along)
        .map(|(&(b, _), a)| {
            (
                moved(b.e_core, a, t, |d| d.e_core),
                moved(b.e_virt, a, t, |d| d.e_virt),
            )
        })
        .collect();
    let (mut ket_held, mut bra_held) = split_at_mut(&mut sinks.held, ket_len);
    for (r, (&(b, _), a)) in bras.iter().zip(&bra_along).enumerate() {
        let mut to = part_mut(&mut bra_held, r * entry_len, entry_len);
        shift(
            gpu,
            &entry_lens,
            (blocks, b),
            a,
            t,
            &mut to,
            (&bra_e[r].0, &bra_e[r].1),
        )?;
    }
    let (at_inputs, at_blocks) = shift(
        gpu,
        lens,
        (blocks, inputs),
        &along,
        t,
        &mut ket_held,
        (&e_core, &e_virt),
    )?;
    let at_bras: Vec<EnergyInputs<'_>> = bras
        .iter()
        .zip(&bra_e)
        .enumerate()
        .map(|(r, (&(b, _), (ec, ev)))| laid((&bra_held, r * entry_len), &entry_lens, b, (ec, ev)))
        .collect();
    let at_bras: Vec<(&EnergyInputs<'_>, f64)> = at_bras
        .iter()
        .zip(bras)
        .map(|(b, &(_, w))| (b, w))
        .collect();
    couplings_walk(
        gpu,
        class,
        counts,
        &at_blocks,
        (&at_inputs, weight),
        &at_bras,
        (batch, 0.0),
        (Some((set, None)), Some(rows)),
        sinks.bars,
        &mut *sinks.pair_bars,
        (&mut *sinks.lambda, sinks.frozen),
        (None, false),
        (&mut *sinks.host, &mut *sinks.host_info),
        &mut sinks.work,
        &mut *sinks.info,
    )?;
    Ok(())
}

/// One fixed walk at the base inputs and the base walk's matrices, at the
/// held set `set` with its rows `rows`.
#[track_caller]
pub(super) fn walk_base<K, D, B, S, P, L, H, I, N>(
    walk: &Walk<'_, K, D, B>,
    sinks: &mut Sinks<'_, '_, P, L, H, I, N>,
    set: &Held<S>,
    rows: &mut dyn Rows<H>,
) -> Status
where
    K: DeviceSlice<f64>,
    S: HeldField,
    P: DeviceSliceMut<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    N: DeviceSliceMut<i32>,
{
    couplings_walk(
        walk.gpu,
        walk.class,
        walk.counts,
        walk.blocks,
        (walk.inputs, walk.weight),
        walk.bras,
        (walk.batch, 0.0),
        (Some((set, Some(walk.base_matrices))), Some(rows)),
        sinks.bars,
        &mut *sinks.pair_bars,
        (&mut *sinks.lambda, sinks.frozen),
        (None, false),
        (&mut *sinks.host, &mut *sinks.host_info),
        &mut sinks.work,
        &mut *sinks.info,
    )?;
    Ok(())
}
