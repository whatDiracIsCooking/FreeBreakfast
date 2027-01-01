//! Gives each fixed walk its rows a batch of tuples at a time and takes
//! what it read.
//!
//! # What it holds
//!
//! A fixed walk takes its `ȳ` and hands over what it read a batch of
//! tuples at a time, through the walk's own host end (its batch loop's
//! hooks, [`super::super::pc_adjoint`]'s "The fixed walk"): a rung's and U's
//! walks' `ȳ` is the base walk's scaled, read by batch slice, the probe's
//! and the inject's zero, the tangent walk's formed from ġ a batch at a
//! time; the probe's leak `Vᵀ b` goes onto ẏ and onto Ū's rows on the
//! device as it is read. What one walk leaves for the next, ẏ of the
//! ket's rows and each bra's and Δ̇ from the six rungs and the probe, then
//! ġ in ẏ's place, is row-long by nature, six walks at different inputs
//! each passing over every batch, so it is declared: a slab of the heap
//! kind lent by the pool the base walk's report is held on
//! ([`HeldField::lend`]), `(shares + bras) · tuples · m + tuples` doubles,
//! `rows_len`'s, which a step's plan sizes at `m = d` for the largest
//! class (`pc_hessian_product_pool`); a held set of another storage has
//! them on its own heap. The multipliers' tangent passes over the tuples
//! in batches each closed under its pairing (`pair_closed`: Sijr's
//! partner rows and Srsi's exchange rows in one), so a tuple's w and ẇ
//! read only its own batch's ġ. Nothing else row-long is formed between
//! the walks; the base walk's own rows, y, Δ, ȳ and each bra's, are the
//! caller's [`Held`]'s, read by batch slice, on the same pool's slabs
//! when the base walk reported onto one.

use std::ops::{DerefMut, Range};

use fb_core::error_handling::Status;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, part, part_mut,
};

use super::super::pc_adjoint::{Held, HeldField, Rows};
use super::algebra::put_with;
#[cfg(doc)]
use super::body::class_couplings_hvp_at;
use super::multipliers::{Pair, each_tuple};
use crate::class::{Class, shares, sizes, tuples};
use crate::class_solve::dispatch;
use crate::integrals::Counts;

/// The doubles of the rows [`class_couplings_hvp_at`] carries from one
/// fixed walk to the next for `class` over `counts` with `bras` bras at
/// `m` kept modes (the module's "What it holds"): ẏ, then ġ in its place,
/// of the ket's rows and each bra's, and each tuple's Δ̇.
pub(in crate::nevpt2) fn rows_len(class: Class, counts: &Counts, bras: usize, m: usize) -> usize {
    let count = tuples(class, counts, sizes(class, counts).1);
    (shares(class) + bras) * count * m + count
}

/// The rows of a batch of tuples `ts` within the whole extent's, `n`
/// sets of them (shares or bras) laid one after another, `rows` a set:
/// each set's run in the whole and in the batch.
pub(in crate::nevpt2) fn runs(
    n: usize,
    rows: usize,
    (ts, m): (&Range<usize>, usize),
) -> impl Iterator<Item = (Range<usize>, Range<usize>)> {
    let nb = ts.len() * m;
    (0..n).map(move |s| {
        let at = s * rows + ts.start * m;
        (at..at + nb, s * nb..(s + 1) * nb)
    })
}

/// A fixed walk's rows at the base walk's `ȳ` scaled by `c` (none, zero),
/// `m` modes over `count` tuples, its reads added at `c` onto the
/// product's ẏ and Δ̇ (`dots`, [`rows_len`]'s layout) when it is a rung's.
pub(super) struct Scaled<'r> {
    pub(super) c: f64,
    /// The base walk's ȳ of the ket's rows and of each bra's.
    pub(super) y_bar: &'r [f64],
    pub(super) ys_bar: &'r [f64],
    pub(super) m: usize,
    pub(super) count: usize,
    pub(super) dots: Option<&'r mut [f64]>,
}

impl<H> Rows<H> for Scaled<'_> {
    fn bars(&mut self, ts: Range<usize>, y_bar: &mut [f64], ys_bar: &mut [f64]) {
        let rows = self.count * self.m;
        for (from, to) in [(self.y_bar, y_bar), (self.ys_bar, ys_bar)] {
            if from.is_empty() {
                to.fill(0.0);
                continue;
            }
            for (whole, here) in runs(to.len() / (ts.len() * self.m), rows, (&ts, self.m)) {
                for (x, v) in to[here].iter_mut().zip(&from[whole]) {
                    *x = self.c * v;
                }
            }
        }
    }

    fn read(&mut self, ts: Range<usize>, y: &[f64], ys: &[f64], delta: &[f64]) {
        let Some(dots) = self.dots.as_deref_mut() else {
            return;
        };
        let (rows, nb) = (self.count * self.m, ts.len() * self.m);
        let (own, theirs) = (y.len() / nb, ys.len() / nb);
        let (yd, rest) = dots.split_at_mut(own * rows);
        let (ysd, dd) = rest.split_at_mut(theirs * rows);
        for (from, to, n) in [(y, yd, own), (ys, ysd, theirs)] {
            for (whole, here) in runs(n, rows, (&ts, self.m)) {
                for (x, v) in to[whole].iter_mut().zip(&from[here]) {
                    *x += self.c * v;
                }
            }
        }
        for (x, v) in dd[ts].iter_mut().zip(delta) {
            *x += self.c * v;
        }
    }
}

/// The kept span's probe walk's rows (the module's "The kept span's
/// rotation"): its `ȳ` zero; of what it reads, the rows' leak `Vᵀ b` (`d`
/// a row), the span's share of ẏ, `Θ′ᵀ V_nᵀ b`, added onto `dots` (the
/// ket's rows, then each bra's from `theirs`) on the host, and `Σ_rows (Vᵀ
/// b) ȳᵀ` onto `vu_bar` on the device, d rows at a time through `tile`,
/// the base walk's `y_bar` and `ys_bar` read by batch slice.
pub(super) struct Probe<'r, V, T> {
    pub(super) class: Class,
    /// The class's dimension, the kept modes, the tuples and the dropped
    /// modes.
    pub(super) d: usize,
    pub(super) m: usize,
    pub(super) count: usize,
    pub(super) nd: usize,
    pub(super) theta_u: &'r [f64],
    pub(super) dots: &'r mut [f64],
    pub(super) theirs: usize,
    pub(super) y_bar: &'r [f64],
    pub(super) ys_bar: &'r [f64],
    pub(super) vu_bar: &'r mut V,
    pub(super) tile: &'r mut T,
}

impl<H, V, T> Rows<H> for Probe<'_, V, T>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    V: DeviceSliceMut<f64>,
    T: DeviceSliceMut<f64>,
{
    fn bars(&mut self, _: Range<usize>, y_bar: &mut [f64], ys_bar: &mut [f64]) {
        y_bar.fill(0.0);
        ys_bar.fill(0.0);
    }

    fn read(&mut self, ts: Range<usize>, y: &[f64], ys: &[f64], _: &[f64]) {
        let (d, m, count, nd) = (self.d, self.m, self.count, self.nd);
        let nb = ts.len();
        let (dots, theirs) = (&mut *self.dots, self.theirs);
        for (leak, from) in [(y, 0), (ys, theirs)] {
            for (r, row) in leak.chunks(d).enumerate() {
                let at = from + ((r / nb) * count + ts.start + r % nb) * m;
                for k in 0..m {
                    dots[at + k] += (0..nd)
                        .map(|n| self.theta_u[n + nd * k] * row[n])
                        .sum::<f64>();
                }
            }
        }
    }

    fn on_device(
        &mut self,
        gpu: &GpuResources,
        host: &mut Option<H>,
        ts: Range<usize>,
        (y, ys): (Part<'_, f64>, Part<'_, f64>),
    ) -> Status {
        let (d, m, count) = (self.d, self.m, self.count);
        let nb = ts.len();
        let (di, mi) = (dispatch(self.class, d)?, dispatch(self.class, m)?);
        for (leak, bar) in [(y, self.y_bar), (ys, self.ys_bar)] {
            let rows = DeviceSlice::len(&leak) / d;
            for r0 in (0..rows).step_by(d) {
                let r1 = (r0 + d).min(rows);
                let n = dispatch(self.class, r1 - r0)?;
                put_with(gpu, host, &mut part_mut(self.tile, 0, m * (r1 - r0)), |x| {
                    for r in r0..r1 {
                        let at = ((r / nb) * count + ts.start + r % nb) * m;
                        x[(r - r0) * m..(r - r0 + 1) * m].copy_from_slice(&bar[at..at + m]);
                    }
                })?;
                gpu.gemm(
                    OP_N,
                    OP_T,
                    di,
                    mi,
                    n,
                    1.0,
                    &part(&leak, d * r0, d * (r1 - r0)),
                    di,
                    &*self.tile,
                    mi,
                    1.0,
                    self.vu_bar,
                    di,
                )?;
            }
        }
        Ok(())
    }
}

/// The multipliers and their tangent where they are used, never held:
/// the base walk's reads, ġ of the ket's rows then of each bra's
/// (`dots`, [`rows_len`]'s layout), the ket's weight and each bra's.
pub(super) struct Mults<'r> {
    y: &'r [f64],
    ys: &'r [f64],
    lambda: &'r [f64],
    delta: &'r [f64],
    dots: &'r [f64],
    weight: f64,
    bras: &'r [f64],
}

impl<'r> Mults<'r> {
    /// Over `base`'s reads and ġ `dots`.
    pub(super) fn of<B: HeldField>(
        base: &'r Held<B>,
        dots: &'r [f64],
        weight: f64,
        bras: &'r [f64],
    ) -> Self {
        Mults {
            y: base.y.host(),
            ys: base.ys.host(),
            lambda: &base.lambda,
            delta: base.delta.host(),
            dots,
            weight,
            bras,
        }
    }

    /// The kept count and the rows a share or a bra.
    fn shape(&self) -> (usize, usize) {
        let m = self.lambda.len();
        (m, self.delta.len() * m)
    }

    /// g = y / (λ + Δ) at row `at` of `y` (the ket's, Srsi's exchange
    /// rows after its own, or the bras' one after another).
    pub(super) fn g(&self, y: &[f64], at: usize) -> f64 {
        let (m, rows) = self.shape();
        y[at] / (self.lambda[at % m] + self.delta[(at % rows) / m])
    }

    /// Tuple `t`'s w, ẇ and the tangent of the ket's ȳ on its own row at
    /// mode k, by its pairing.
    pub(super) fn w_of(&self, t: usize, pair: Pair, k: usize) -> (f64, f64, f64) {
        let (m, rows) = self.shape();
        let g_dot = self.dots;
        let at = t * m + k;
        let (g_t, g_t_dot) = (self.g(self.y, at), g_dot[at]);
        match pair {
            Pair::Single(s) => (s * g_t, s * g_t_dot, -2.0 * s * g_t_dot),
            Pair::Row(p) => {
                let (gp, gp_dot) = (self.g(self.y, p * m + k), g_dot[p * m + k]);
                (
                    2.0 * g_t - gp,
                    2.0 * g_t_dot - gp_dot,
                    -(4.0 * g_t_dot - 2.0 * gp_dot),
                )
            }
            Pair::Exchange => {
                let (gx, gx_dot) = (self.g(self.y, rows + at), g_dot[rows + at]);
                (
                    2.0 * g_t - gx,
                    2.0 * g_t_dot - gx_dot,
                    -(4.0 * g_t_dot - gx_dot),
                )
            }
        }
    }

    /// a and ȧ at row `at`, over the ket's and every bra's multipliers.
    pub(super) fn a_of(&self, at: usize) -> (f64, f64) {
        let (_, rows) = self.shape();
        let own = self.y.len();
        let mut ak = self.weight * self.g(self.y, at);
        let mut ak_dot = self.weight * self.dots[at];
        for (r, &wb) in self.bras.iter().enumerate() {
            ak += wb * self.g(self.ys, r * rows + at);
            ak_dot += wb * self.dots[own + r * rows + at];
        }
        (ak, ak_dot)
    }

    /// Bra `r`'s ġ at row `at`.
    fn gb_dot(&self, r: usize, at: usize) -> f64 {
        let (_, rows) = self.shape();
        self.dots[self.y.len() + r * rows + at]
    }
}

/// The multipliers' tangent's fixed walk's rows: each batch's `ȳ`, the
/// ket's and each bra's, from ġ (the module's "PC-QD").
pub(super) struct Tangent<'r> {
    pub(super) of: Mults<'r>,
    pub(super) class: Class,
    pub(super) counts: &'r Counts,
}

impl<H> Rows<H> for Tangent<'_> {
    fn bars(&mut self, ts: Range<usize>, y_bar: &mut [f64], ys_bar: &mut [f64]) {
        let of = &self.of;
        let (m, _) = of.shape();
        let (t0, nb) = (ts.start, ts.len() * m);
        y_bar.fill(0.0);
        ys_bar.fill(0.0);
        each_tuple(self.class, self.counts, ts, |t, pair, _, _| {
            let (at, here) = (t * m, (t - t0) * m);
            for k in 0..m {
                let (_, wk_dot, bar_dot) = of.w_of(t, pair, k);
                if let Pair::Exchange = pair {
                    y_bar[nb + here + k] += of.weight * of.dots[at + k];
                }
                y_bar[here + k] += of.weight * bar_dot;
                // Each bra's coupling −Σ y_I w: its ȳ on y_I, its share
                // of the ket's ȳ. A partner row is in the batch.
                for (r, &wb) in of.bras.iter().enumerate() {
                    let gbk_dot = of.gb_dot(r, at + k);
                    ys_bar[r * nb + here + k] = -wb * wk_dot;
                    match pair {
                        Pair::Single(s) => y_bar[here + k] -= s * wb * gbk_dot,
                        Pair::Row(p) => {
                            y_bar[here + k] -= 2.0 * wb * gbk_dot;
                            y_bar[(p - t0) * m + k] += wb * gbk_dot;
                        }
                        Pair::Exchange => {
                            y_bar[here + k] -= 2.0 * wb * gbk_dot;
                            y_bar[nb + here + k] += wb * gbk_dot;
                        }
                    }
                }
            }
        });
    }

    fn read(&mut self, _: Range<usize>, _: &[f64], _: &[f64], _: &[f64]) {}
}
