//! Forms the solve's two tangents and the multipliers' on the host and
//! the device, a run of tuples at a time.

use std::ops::DerefMut;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSliceMut, OP_N, OP_T, Part, PartMut, part, part_mut,
    split_at_mut,
};

use super::super::super::pc::dispatch;
use super::super::super::pc_adjoint::HeldField;
use super::super::super::pc_hvp::{Pair, each_tuple, put_with, with_read};
use super::super::super::sc_hvp::LINE;
use super::super::rows::{fill, w_of};
use super::{Extents, Multipliers, OrbitalBars, Pass, Walk};

/// The multipliers at the three orders of the line: g, ġ and g̈ of a row by
/// its index in the rows' layout, and w and a of them.
struct Orders<'a> {
    mu: Multipliers<'a>,
    dot: &'a [f64],
    ddot: &'a [f64],
    weight: f64,
    weights: &'a [f64],
}

impl Orders<'_> {
    /// Row `at`'s multiplier at order `o`.
    fn g(&self, o: usize, at: usize) -> f64 {
        match o {
            0 => self.mu.g(at),
            1 => self.dot[at],
            _ => self.ddot[at],
        }
    }

    /// Tuple `t`'s w at mode `k` at order `o`, the ket's.
    fn wk(&self, o: usize, t: usize, pair: Pair, k: usize) -> f64 {
        w_of(&|at| self.g(o, at), (t, pair, k), (self.mu.m, self.mu.rows))
    }

    /// Row `at`'s a at order `o`, over the ket's and every bra's at their
    /// weights.
    fn ak(&self, o: usize, at: usize) -> f64 {
        self.weight * self.g(o, at)
            + self
                .weights
                .iter()
                .enumerate()
                .map(|(r, &wb)| wb * self.g(o, self.mu.own + r * self.mu.rows + at))
                .sum::<f64>()
    }
}

impl<K, D, B, P, L, H, I, N> Pass<'_, '_, '_, '_, '_, K, D, B, P, L, H, I, N>
where
    K: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
    B: HeldField,
    P: DeviceSliceMut<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    N: DeviceSliceMut<i32>,
{
    /// The even stencil's centre, its share of the base walk's rows added
    /// onto (ÿ, Δ̈); it returns the centre's coefficient.
    #[track_caller]
    pub(super) fn centre(&mut self) -> f64 {
        let walk = self.walk;
        let ddot = &mut *self.slabs.ddot;
        let &Walk { s1, base, .. } = walk;
        let Extents { own, dl, .. } = walk.x;
        let centre = s1.map_or(0.0, |s| {
            LINE.iter()
                .map(|(k, w)| -2.0 * w / (k * s).powi(2))
                .sum::<f64>()
        });
        for (x, v) in ddot[..own].iter_mut().zip(base.y.host()) {
            *x += centre * v;
        }
        for (x, v) in ddot[own..dl].iter_mut().zip(base.ys.host()) {
            *x += centre * v;
        }
        for (x, v) in ddot[dl..].iter_mut().zip(base.delta.host()) {
            *x += centre * v;
        }
        centre
    }

    /// The solve's first and second tangents through the base walk's
    /// factorization, the ket's rows and then each bra's.
    #[track_caller]
    pub(super) fn solve(&mut self) -> Status {
        let walk = self.walk;
        let &Walk { .. } = walk;
        let Extents {
            nbra,
            count,
            sh,
            run,
            ..
        } = walk.x;
        // The solve's first and second tangents through the base walk's
        // factorization, the ket's rows and then each bra's, a run of tuples at
        // a time: seven slots.tiles of `p`, G, K̇′G, Ṡ′G, K̈′G and S̈′G, then Ġ in G's
        // place, K̇′Ġ and Ṡ′Ġ. g is a row's by its index in the rows' layout.
        for set in 0..sh + nbra {
            for t0 in (0..count).step_by(run) {
                self.solve_run(set, t0)?;
            }
        }
        Ok(())
    }

    /// One run of tuples of the solve's tangents, from tuple `t0` of the
    /// share or bra `set`: ġ and then g̈ in their rows' places.
    #[track_caller]
    fn solve_run(&mut self, set: usize, t0: usize) -> Status {
        let walk = self.walk;
        let slots = &mut *self.slots;
        let sinks = &mut *self.sinks;
        let dot = &mut *self.slabs.dot;
        let ddot = &mut *self.slabs.ddot;
        let &Walk { gpu, class, mi, .. } = walk;
        let Extents {
            m,
            mm,
            count,
            rows,
            dl,
            run,
            p,
            ..
        } = walk.x;
        let s1q = part(&slots.s1p, 0, mm);
        let k1q = part(&slots.k1p, 0, mm);
        let s2q = part(&slots.s2p, 0, mm);
        let k2q = part(&slots.k2p, 0, mm);
        let mu = walk.multipliers();
        let (delta0, lam) = (mu.delta0, mu.lam);
        let g = |at: usize| mu.g(at);
        let t1 = (t0 + run).min(count);
        let len = (t1 - t0) * m;
        let n = dispatch(class, t1 - t0)?;
        let r0 = set * rows + t0 * m;
        {
            let (mut x0, mut rest) = split_at_mut(&mut slots.tiles, p);
            let (mut x1, mut rest) = split_at_mut(&mut rest, p);
            let (mut x2, mut rest) = split_at_mut(&mut rest, p);
            let (mut x3, mut rest) = split_at_mut(&mut rest, p);
            let (mut x4, _) = split_at_mut(&mut rest, p);
            put_with(gpu, sinks.host, &mut part_mut(&mut x0, 0, len), |x| {
                for (i, v) in x[..len].iter_mut().enumerate() {
                    *v = g(r0 + i);
                }
            })?;
            for (a, to) in [
                (&k1q, &mut x1),
                (&s1q, &mut x2),
                (&k2q, &mut x3),
                (&s2q, &mut x4),
            ] {
                gpu.gemm(OP_N, OP_N, mi, n, mi, 1.0, a, mi, &x0, mi, 0.0, to, mi)?;
            }
        }
        with_read(gpu, sinks.host, &part(&slots.tiles, p, 2 * p), |x| {
            for t in t0..t1 {
                let (delta, delta_dot) = (delta0[t], dot[dl + t]);
                for (k, l) in lam.iter().enumerate() {
                    let (here, at) = ((t - t0) * m + k, r0 + (t - t0) * m + k);
                    let a_g = x[here] + delta * x[p + here] + delta_dot * g(at);
                    dot[at] = (dot[at] - a_g) / (l + delta);
                }
            }
        })?;
        {
            let (mut x0, mut rest) = split_at_mut(&mut slots.tiles, p);
            let (_, mut rest) = split_at_mut(&mut rest, 4 * p);
            let (mut x5, mut rest) = split_at_mut(&mut rest, p);
            let (mut x6, _) = split_at_mut(&mut rest, p);
            put_with(gpu, sinks.host, &mut part_mut(&mut x0, 0, len), |x| {
                x[..len].copy_from_slice(&dot[r0..r0 + len]);
            })?;
            gpu.gemm(
                OP_N, OP_N, mi, n, mi, 1.0, &k1q, mi, &x0, mi, 0.0, &mut x5, mi,
            )?;
            gpu.gemm(
                OP_N, OP_N, mi, n, mi, 1.0, &s1q, mi, &x0, mi, 0.0, &mut x6, mi,
            )?;
        }
        with_read(gpu, sinks.host, &part(&slots.tiles, 2 * p, 5 * p), |x| {
            for t in t0..t1 {
                let (delta, delta_dot, delta_ddot) = (delta0[t], dot[dl + t], ddot[dl + t]);
                for (k, l) in lam.iter().enumerate() {
                    let (here, at) = ((t - t0) * m + k, r0 + (t - t0) * m + k);
                    let (sg, kkg, ssg, kgd, sgd) = (
                        x[here],
                        x[p + here],
                        x[2 * p + here],
                        x[3 * p + here],
                        x[4 * p + here],
                    );
                    let a2_g = kkg + delta * ssg + 2.0 * delta_dot * sg + delta_ddot * g(at);
                    let a1_gd = kgd + delta * sgd + delta_dot * dot[at];
                    ddot[at] = (ddot[at] - a2_g - 2.0 * a1_gd) / (l + delta);
                }
            }
        })?;
        Ok(())
    }

    /// The multipliers' tangents Ṁ, M̈, Ṁ_Δ and M̈_Δ into their slots, and R̈
    /// onto the orbital energies' bars, which it returns.
    #[expect(
        clippy::disallowed_macros,
        reason = "the orbital energies' bars on the host, n_core and n_virt long"
    )]
    #[track_caller]
    pub(super) fn multipliers(&mut self) -> Result<OrbitalBars> {
        let walk = self.walk;
        let slots = &mut *self.slots;
        let &Walk { gpu, counts, .. } = walk;
        let Extents { count, run, .. } = walk.x;
        let on = gpu.stream();
        // The multipliers' tangents: W, Ẇ, Ẅ, A, Ȧ and Ä of a run of tuples in
        // six slots.tiles (w the ket's, a over the ket's and every bra's at their
        // weights, the module's "PC-QD"), Ṁ and M̈ by gemm; then (Δ a, Δ̇ a + Δ ȧ, Δ̈ a + 2 Δ̇ ȧ + Δ ä)
        // in A's three, Ṁ_Δ and M̈_Δ; then Ṡ′ W, Ṡ′ Ẇ and S̈′ W there, and R̈ on
        // the sinks.host onto the orbital energies' bars.
        for x in [&mut slots.m1, &mut slots.md1, &mut slots.m2, &mut slots.md2] {
            on.zero(x)?;
        }
        let mut seeds = OrbitalBars {
            core: vec![0.0; counts.core],
            virt: vec![0.0; counts.virt],
        };
        for t0 in (0..count).step_by(run) {
            self.m_tangents(t0)?;
            self.m_delta_tangents(t0)?;
            self.r_ddot(t0, &mut seeds)?;
        }
        Ok(seeds)
    }

    /// One run of tuples' W, A and their tangents in six tiles from tuple
    /// `t0`, and their outer products onto Ṁ and M̈.
    #[track_caller]
    fn m_tangents(&mut self, t0: usize) -> Status {
        let walk = self.walk;
        let slots = &mut *self.slots;
        let sinks = &mut *self.sinks;
        let dot = &mut *self.slabs.dot;
        let ddot = &mut *self.slabs.ddot;
        let &Walk {
            gpu,
            class,
            counts,
            weight,
            weights,
            mi,
            ..
        } = walk;
        let Extents {
            m, count, run, p, ..
        } = walk.x;
        let mu = walk.multipliers();
        let orders = Orders {
            mu,
            dot: &*dot,
            ddot: &*ddot,
            weight,
            weights,
        };
        let wk = |o: usize, t: usize, pair: Pair, k: usize| orders.wk(o, t, pair, k);
        let ak = |o: usize, at: usize| orders.ak(o, at);
        let t1 = (t0 + run).min(count);
        let len = (t1 - t0) * m;
        let n = dispatch(class, t1 - t0)?;
        {
            let (mut x0, mut rest) = split_at_mut(&mut slots.tiles, p);
            let (mut x1, mut rest) = split_at_mut(&mut rest, p);
            let (mut x2, mut rest) = split_at_mut(&mut rest, p);
            let (mut x3, mut rest) = split_at_mut(&mut rest, p);
            let (mut x4, mut rest) = split_at_mut(&mut rest, p);
            let (mut x5, _) = split_at_mut(&mut rest, p);
            for (o, to) in [&mut x0, &mut x1, &mut x2].into_iter().enumerate() {
                put_with(gpu, sinks.host, &mut part_mut(to, 0, len), |x| {
                    fill(class, counts, (t0..t1, m), x, &|t, pair, k| {
                        wk(o, t, pair, k)
                    });
                })?;
            }
            for (o, to) in [&mut x3, &mut x4, &mut x5].into_iter().enumerate() {
                put_with(gpu, sinks.host, &mut part_mut(to, 0, len), |x| {
                    fill(class, counts, (t0..t1, m), x, &|t, _, k| ak(o, t * m + k));
                })?;
            }
            let outer =
                |a: &Part<'_, f64>, b: &Part<'_, f64>, c: f64, to: &mut PartMut<'_, f64>| {
                    gpu.gemm(OP_N, OP_T, mi, mi, n, c, a, mi, b, mi, 1.0, to, mi)
                };
            {
                let (w, w1, w2) = (part(&x0, 0, len), part(&x1, 0, len), part(&x2, 0, len));
                let (a, a1, a2) = (part(&x3, 0, len), part(&x4, 0, len), part(&x5, 0, len));
                outer(&a1, &w, 1.0, &mut slots.m1)?;
                outer(&a, &w1, 1.0, &mut slots.m1)?;
                outer(&a2, &w, 1.0, &mut slots.m2)?;
                outer(&a1, &w1, 2.0, &mut slots.m2)?;
                outer(&a, &w2, 1.0, &mut slots.m2)?;
            }
        }
        Ok(())
    }

    /// One run of tuples' (Δ a) and its tangents in A's three tiles from
    /// tuple `t0`, their outer products onto Ṁ_Δ and M̈_Δ, then Ṡ′ W, Ṡ′ Ẇ
    /// and S̈′ W there.
    #[track_caller]
    fn m_delta_tangents(&mut self, t0: usize) -> Status {
        let walk = self.walk;
        let slots = &mut *self.slots;
        let sinks = &mut *self.sinks;
        let dot = &mut *self.slabs.dot;
        let ddot = &mut *self.slabs.ddot;
        let &Walk {
            gpu,
            class,
            counts,
            weight,
            weights,
            mi,
            ..
        } = walk;
        let Extents {
            m,
            mm,
            count,
            dl,
            run,
            p,
            ..
        } = walk.x;
        let s1q = part(&slots.s1p, 0, mm);
        let s2q = part(&slots.s2p, 0, mm);
        let mu = walk.multipliers();
        let delta0 = mu.delta0;
        let orders = Orders {
            mu,
            dot: &*dot,
            ddot: &*ddot,
            weight,
            weights,
        };
        let ak = |o: usize, at: usize| orders.ak(o, at);
        let t1 = (t0 + run).min(count);
        let len = (t1 - t0) * m;
        let n = dispatch(class, t1 - t0)?;
        {
            let (x0, mut rest) = split_at_mut(&mut slots.tiles, p);
            let (x1, mut rest) = split_at_mut(&mut rest, p);
            let (x2, mut rest) = split_at_mut(&mut rest, p);
            let (mut x3, mut rest) = split_at_mut(&mut rest, p);
            let (mut x4, mut rest) = split_at_mut(&mut rest, p);
            let (mut x5, _) = split_at_mut(&mut rest, p);
            let delta_of = |t: usize| (delta0[t], dot[dl + t], ddot[dl + t]);
            let outer =
                |a: &Part<'_, f64>, b: &Part<'_, f64>, c: f64, to: &mut PartMut<'_, f64>| {
                    gpu.gemm(OP_N, OP_T, mi, mi, n, c, a, mi, b, mi, 1.0, to, mi)
                };
            let deltas: [&dyn Fn(usize, usize) -> f64; 3] = [
                &|t, k| delta_of(t).0 * ak(0, t * m + k),
                &|t, k| {
                    let (d0, d1, _) = delta_of(t);
                    d1 * ak(0, t * m + k) + d0 * ak(1, t * m + k)
                },
                &|t, k| {
                    let (d0, d1, d2) = delta_of(t);
                    let at = t * m + k;
                    d2 * ak(0, at) + 2.0 * d1 * ak(1, at) + d0 * ak(2, at)
                },
            ];
            for (o, to) in [&mut x3, &mut x4, &mut x5].into_iter().enumerate() {
                put_with(gpu, sinks.host, &mut part_mut(to, 0, len), |x| {
                    fill(class, counts, (t0..t1, m), x, &|t, _, k| deltas[o](t, k));
                })?;
            }
            {
                let (w, w1, w2) = (part(&x0, 0, len), part(&x1, 0, len), part(&x2, 0, len));
                let (a, a1, a2) = (part(&x3, 0, len), part(&x4, 0, len), part(&x5, 0, len));
                outer(&a1, &w, 1.0, &mut slots.md1)?;
                outer(&a, &w1, 1.0, &mut slots.md1)?;
                outer(&a2, &w, 1.0, &mut slots.md2)?;
                outer(&a1, &w1, 2.0, &mut slots.md2)?;
                outer(&a, &w2, 1.0, &mut slots.md2)?;
            }
            for (s, from, to) in [
                (&s1q, &x0, &mut x3),
                (&s1q, &x1, &mut x4),
                (&s2q, &x0, &mut x5),
            ] {
                gpu.gemm(OP_N, OP_N, mi, n, mi, 1.0, s, mi, from, mi, 0.0, to, mi)?;
            }
        }
        Ok(())
    }

    /// One run of tuples' R̈ from tuple `t0`, onto `seeds`.
    #[expect(
        clippy::disallowed_macros,
        reason = "a run's R̈ on the host, a tuple each"
    )]
    #[track_caller]
    fn r_ddot(&mut self, t0: usize, seeds: &mut OrbitalBars) -> Status {
        let walk = self.walk;
        let slots = &mut *self.slots;
        let sinks = &mut *self.sinks;
        let dot = &mut *self.slabs.dot;
        let ddot = &mut *self.slabs.ddot;
        let &Walk {
            gpu,
            class,
            counts,
            weight,
            weights,
            ..
        } = walk;
        let Extents {
            m, count, run, p, ..
        } = walk.x;
        let mu = walk.multipliers();
        let orders = Orders {
            mu,
            dot: &*dot,
            ddot: &*ddot,
            weight,
            weights,
        };
        let wk = |o: usize, t: usize, pair: Pair, k: usize| orders.wk(o, t, pair, k);
        let ak = |o: usize, at: usize| orders.ak(o, at);
        let t1 = (t0 + run).min(count);
        let mut r_ddot = vec![0.0; t1 - t0];
        with_read(gpu, sinks.host, &part(&slots.tiles, 3 * p, 3 * p), |x| {
            each_tuple(class, counts, t0..t1, |t, pair, _, _| {
                let mut r = 0.0;
                for k in 0..m {
                    let here = (t - t0) * m + k;
                    let [w, w1, w2] = [0, 1, 2].map(|o| wk(o, t, pair, k));
                    let [a, a1, a2] = [0, 1, 2].map(|o| ak(o, t * m + k));
                    let (z1, z2, z3) = (x[here], x[p + here], x[2 * p + here]);
                    r += a2 * w + 2.0 * a1 * w1 + a * w2 + 2.0 * (a1 * z1 + a * z2) + a * z3;
                }
                r_ddot[t - t0] = r;
            });
        })?;
        each_tuple(class, counts, t0..t1, |t, _, virt, core| {
            for &v in virt {
                seeds.virt[v] += r_ddot[t - t0];
            }
            for &i in core {
                seeds.core[i] -= r_ddot[t - t0];
            }
        });
        Ok(())
    }
}
