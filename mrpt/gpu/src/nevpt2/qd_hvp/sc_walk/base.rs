//! Holds the walk's stages that run once a call: the base reads, the base
//! multipliers and the elements.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, HostSliceMut};
use fb_core_gpu::scope;

use super::{Base, Point, Tenants, Walk, lent, rows};
use crate::class::Class;
use crate::inputs::EnergyBars;
use crate::nevpt2::pc_adjoint::Report as Lender;
use crate::nevpt2::qd::eight;
use crate::nevpt2::qd_adjoint::off_diagonal;
use crate::nevpt2::qd_hvp::multipliers::{Fixed, amplitudes_into};
use crate::nevpt2::qd_hvp::sc::WHO;
use crate::nevpt2::qd_hvp::walk_parts::{ZERO, with_pair};
use crate::nevpt2::sc::{ClassEnergies, ClassEnergy, perturbers, walked};
use crate::nevpt2::sc_adjoint::{Report, Seed, fixed_into, joined, reverse_into};
use crate::nevpt2::sc_hvp::{Rounding, shifted_lens};

impl<'a, S: DeviceSlice<f64>, R: Lender + Copy> Walk<'a, S, R> {
    /// The walk of `point`'s `n` states, its rows lent from `store`: the
    /// classes walked but Sijrs, their perturbers and the shifted lengths.
    pub(super) fn new(point: &'a Point<'a, S>, store: R, n: usize) -> Self {
        let counts = point.counts;
        let finished: Vec<Class> = Class::ALL
            .iter()
            .copied()
            .filter(|&c| c != Class::Sijrs && walked(c, counts))
            .collect();
        let sizes: Vec<usize> = finished.iter().map(|&c| perturbers(c, counts)).collect();
        Walk {
            point,
            store,
            n,
            finished,
            sizes,
            lens: shifted_lens(counts),
        }
    }

    /// The pair (i, j)'s place in an n × n row-major list.
    pub(super) fn at(&self, i: usize, j: usize) -> usize {
        i * self.n + j
    }

    /// An empty list of rows per ordered pair.
    pub(super) fn no_rows(&self) -> Vec<Vec<R::Buf>> {
        (0..self.n * self.n).map(|_| Vec::new()).collect()
    }

    /// τ = W_JJ `diagonal` + Σ_{I≠J} W_IJ T̄_IJ into `out`, T̄ the mean of
    /// the two ordered pairs' rows of `of` in class `x`.
    pub(super) fn weighted(
        &self,
        j: usize,
        x: usize,
        diagonal: &[f64],
        of: &[Vec<R::Buf>],
        out: &mut [f64],
    ) {
        let w = self.point.w;
        for (o, v) in out.iter_mut().zip(diagonal) {
            *o = w[self.at(j, j)] * v;
        }
        for i in (0..self.n).filter(|&i| i != j) {
            let means = of[self.at(i, j)][x].iter().zip(&of[self.at(j, i)][x][..]);
            for (t, (a, b)) in out.iter_mut().zip(means) {
                *t += w[self.at(i, j)] * (0.5 * (a + b));
            }
        }
    }

    /// B_{bra ket} = ½ (W_{bra ket} c^ket + W_{ket bra} c^bra) into `out`,
    /// c the rows of `of` in class `x`.
    pub(super) fn pair_bar(
        &self,
        bra: usize,
        ket: usize,
        x: usize,
        of: &[Vec<R::Buf>],
        out: &mut [f64],
    ) {
        let w = self.point.w;
        for (o, (ck, cb)) in out.iter_mut().zip(of[ket][x].iter().zip(&of[bra][x][..])) {
            *o = 0.5 * (w[self.at(bra, ket)] * ck + w[self.at(ket, bra)] * cb);
        }
    }

    /// Reads each ket's own tables at zero multipliers, onto `bars`, the
    /// first direction's (nothing is added).
    #[track_caller]
    pub(super) fn own_reads<L, H>(
        &self,
        bars: &mut [EnergyBars<'_>],
        lambda: &mut L,
        tenants: &mut Tenants<'_, '_, H>,
    ) -> Result<Vec<Vec<Report<R::Buf>>>>
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let p = self.point;
        let mut own: Vec<Vec<Report<R::Buf>>> = Vec::new();
        let (first, rest) = bars.split_at_mut(1);
        for j in 0..self.n {
            let _ket = scope!("ket reads");
            let mut on = joined(&mut first[0], j.checked_sub(1).map(|r| &mut rest[r]));
            let mut reads = Vec::new();
            for (&class, &count) in self.finished.iter().zip(&self.sizes) {
                let mut read = lent(self.store, count, None)?;
                read.eta = fixed_into(
                    p.gpu,
                    class,
                    p.counts,
                    p.blocks,
                    (
                        &p.pairs[self.at(j, j)],
                        [&mut read.norm[..], &mut read.h[..], &mut read.delta[..]],
                    ),
                    p.batch,
                    ZERO,
                    &mut on,
                    (&mut *lambda, p.frozen),
                    tenants.host,
                    &mut tenants.work,
                )?;
                reads.push(read);
            }
            own.push(reads);
        }
        Ok(own)
    }

    /// Reads each ordered pair's norms at zero multipliers, onto `shared`,
    /// the first direction's first set, and refuses a pair whose perturbers
    /// are not its kets'.
    #[track_caller]
    pub(super) fn pair_reads<L, H>(
        &self,
        own: &[Vec<Report<R::Buf>>],
        shared: &mut EnergyBars<'_>,
        lambda: &mut L,
        tenants: &mut Tenants<'_, '_, H>,
    ) -> Result<Vec<Vec<R::Buf>>>
    where
        L: DeviceSliceMut<f64>,
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    {
        let p = self.point;
        let mut norms = self.no_rows();
        for (bra, ket) in off_diagonal(self.n) {
            let _pair = scope!("pair reads");
            let got = with_pair(shared, &mut tenants.pair_bars, p.counts.act, |on| {
                let mut out = Vec::new();
                for (&class, &count) in self.finished.iter().zip(&self.sizes) {
                    let mut t = self.store.lend("a transition's norms", count)?;
                    reverse_into(
                        p.gpu,
                        class,
                        p.counts,
                        p.blocks,
                        (&p.pairs[self.at(bra, ket)], &mut t),
                        p.batch,
                        Seed::Transition(&[]),
                        on,
                        (&mut *lambda, p.frozen),
                        tenants.host,
                        &mut tenants.work,
                    )?;
                    out.push(t);
                }
                Ok(out)
            })?;
            for (x, (t, class)) in got.iter().zip(&self.finished).enumerate() {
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
            norms[self.at(bra, ket)] = got;
        }
        Ok(norms)
    }

    /// Forms the base multipliers from the reads: c per ket, τ, (P, Q, a,
    /// b) per ket, and each ket's rounding bound.
    #[expect(
        clippy::disallowed_methods,
        reason = "the call's few n- and class-long lists of rows"
    )]
    pub(super) fn base_multipliers(
        &self,
        own: Vec<Vec<Report<R::Buf>>>,
        norms: Vec<Vec<R::Buf>>,
    ) -> Result<Base<R::Buf>> {
        let (n, w, store) = (self.n, self.point.w, self.store);
        let (finished, sizes) = (&self.finished, &self.sizes);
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
        let mut tau: Vec<Vec<R::Buf>> = Vec::with_capacity(n);
        for (j, reads) in own.iter().enumerate() {
            let mut ts = Vec::with_capacity(finished.len());
            for (x, (read, &count)) in reads.iter().zip(sizes).enumerate() {
                let mut row = store.lend("τ", count)?;
                self.weighted(j, x, &read.norm, &norms, &mut row);
                ts.push(row);
            }
            tau.push(ts);
        }
        let mut fixed: Vec<Vec<Fixed<R::Buf>>> = Vec::with_capacity(n);
        for (j, ((reads, cs), ts)) in own.iter().zip(&c).zip(&tau).enumerate() {
            let mut fs = Vec::with_capacity(finished.len());
            for (((read, c), tau), &count) in reads.iter().zip(cs).zip(ts).zip(sizes) {
                let rows = rows(store, "a multiplier row", count)?;
                fs.push(Fixed::at(read, c, tau, w[self.at(j, j)], rows));
            }
            fixed.push(fs);
        }
        let rounding = self.rounding(&own);
        Ok(Base {
            own,
            norms,
            c,
            tau,
            fixed,
            rounding,
        })
    }

    /// Each ket's largest rounding bound over its kept perturbers, where W
    /// weighs it (Σ_I |W_IJ| > 0; the module's "The rounding report").
    fn rounding(&self, own: &[Vec<Report<R::Buf>>]) -> Vec<Option<Rounding>> {
        let (n, w) = (self.n, self.point.w);
        (0..n)
            .map(|j| {
                let weighed = (0..n).any(|i| w[self.at(i, j)] != 0.0);
                (self.finished.iter().zip(&own[j]))
                    .filter(|_| weighed)
                    .fold(None, |m, (&class, read)| {
                        Rounding::larger(m, Rounding::largest(class, read))
                    })
            })
            .collect()
    }

    /// Sums the elements from the base reads: the diagonal's Σ N c, the
    /// couplings' Σ T̄ c of their ket, Sijrs's `sijrs` on the diagonal, the
    /// diagonal's amplitudes kept where `keep`.
    pub(super) fn elements(
        &self,
        base: &Base<R::Buf>,
        sijrs: &ClassEnergy,
        keep: bool,
    ) -> Result<Vec<ClassEnergies>> {
        let Base { own, norms, c, .. } = base;
        let mut out = Vec::new();
        for i in 0..self.n {
            for j in 0..self.n {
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
                    if !self.finished.contains(&class) {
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
                            norms[self.at(i, j)][x]
                                .iter()
                                .zip(&norms[self.at(j, i)][x][..])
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
        Ok(out)
    }
}
