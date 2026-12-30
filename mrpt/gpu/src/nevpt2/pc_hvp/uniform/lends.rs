//! Lends [`uniform_class_hvp`](super::uniform_class_hvp)'s held sets from
//! its pool and lays its walks' rows.

use std::ops::{Deref, Range};

use fb_core::error_handling::Result;

use crate::integrals::Counts;
use crate::nevpt2::pc_adjoint::{Held, HeldPool, Pooled};
use crate::nevpt2::pc_hvp::uniform_slabs::{Unheld, lent};

/// The pool the product lends from, the base walk and the sizes its held
/// sets and its walks' rows are laid by.
pub(super) struct Lends<'a, B> {
    pub(super) pool: &'a HeldPool,
    pub(super) counts: &'a Counts,
    pub(super) base: &'a Held<B>,
    /// The roots, the stack's dimension and its kept modes.
    pub(super) roots: usize,
    pub(super) big: usize,
    pub(super) m: usize,
    /// The class's shares and its tuples.
    pub(super) sh: usize,
    pub(super) total: usize,
}

impl<B: Deref<Target = [f64]>> Lends<'_, B> {
    /// A held set of `of`'s lengths and spectrum on the pool, nothing held on it.
    pub(super) fn none_held(&self, of: Unheld) -> Result<Held<Pooled>> {
        lent(self.pool, of, self.counts, self.roots)
    }

    /// A held set at the base's U, V, ω and σ, its M and M_Δ the base's
    /// scaled by `c`.
    pub(super) fn at_base(&self, c: f64) -> Result<Held<Pooled>> {
        let base = self.base;
        let mut held = self.none_held(Unheld {
            u: self.big * self.m,
            v: base.v.len(),
            m: self.m * self.m,
            lambda: base.lambda.clone(),
            sigma: base.sigma.clone(),
        })?;
        held.u.copy_from_slice(&base.u);
        held.v.copy_from_slice(&base.v);
        for (to, from) in [(&mut held.m, &base.m), (&mut held.m_delta, &base.m_delta)] {
            to.iter_mut().zip(from.iter()).for_each(|(t, x)| *t = c * x);
        }
        Ok(held)
    }

    /// A rung's rows of the tuples `ts`: the base's ȳ turned by `r_t` into
    /// the rung's frame at `c` into `y_bar`, and what the rung read, `y`,
    /// turned back and added at `c` onto `y_dot`.
    pub(super) fn rung_rows(
        &self,
        r_t: &[f64],
        c: f64,
        y_dot: &mut [f64],
        ts: Range<usize>,
        y: &[f64],
        y_bar: &mut [f64],
    ) {
        let (base, roots, m, sh, total) = (self.base, self.roots, self.m, self.sh, self.total);
        let rows = ts.len() * m;
        if rows == 0 {
            return;
        }
        for share in 0..sh {
            let run = |root: usize| (root * sh + share) * rows;
            let from = |root: usize| ((root * sh + share) * total + ts.start) * m;
            for j in 0..rows {
                for k in 0..roots {
                    let bar: f64 = (0..roots)
                        .map(|l| r_t[l * roots + k] * base.y_bar[from(l) + j])
                        .sum();
                    let got: f64 = (0..roots).map(|l| r_t[k * roots + l] * y[run(l) + j]).sum();
                    y_bar[run(k) + j] = c * bar;
                    y_dot[from(k) + j] += c * got;
                }
            }
        }
    }

    /// The probe's rows of the tuples `ts`, nothing held: every row's leak
    /// `Vᵀ b` read from `y`, its `Θ′ᵀ` share (`theta`) added onto `y_dot` and its
    /// product with the base's ȳ onto `leak`.
    pub(super) fn leak_rows(
        &self,
        theta: &[f64],
        y_dot: &mut [f64],
        leak: &mut [f64],
        ts: Range<usize>,
        y: &[f64],
        y_bar: &mut [f64],
    ) {
        let (base, big, m, total) = (self.base, self.big, self.m, self.total);
        let nd = big - m;
        y_bar.fill(0.0);
        if ts.is_empty() {
            return;
        }
        for (set, rows) in y.chunks(ts.len() * big).enumerate() {
            for (r, read) in rows.chunks(big).enumerate() {
                let at = (set * total + ts.start + r) * m;
                for k in 0..m {
                    y_dot[at + k] += (0..nd).map(|n| theta[n + nd * k] * read[n]).sum::<f64>();
                    let bar = base.y_bar[at + k];
                    for (to, x) in leak[k * big..(k + 1) * big].iter_mut().zip(read) {
                        *to += x * bar;
                    }
                }
            }
        }
    }

    /// The rows of the tuples `ts` at the base's ȳ scaled by `c`, into `y_bar`.
    pub(super) fn scaled_rows(&self, c: f64, ts: Range<usize>, y_bar: &mut [f64]) {
        let (base, m, total) = (self.base, self.m, self.total);
        let rows = ts.len() * m;
        if rows == 0 {
            return;
        }
        for (r, bar) in y_bar.chunks_mut(rows).enumerate() {
            let from = (r * total + ts.start) * m;
            for (b, x) in bar.iter_mut().zip(&base.y_bar[from..from + rows]) {
                *b = c * x;
            }
        }
    }
}
