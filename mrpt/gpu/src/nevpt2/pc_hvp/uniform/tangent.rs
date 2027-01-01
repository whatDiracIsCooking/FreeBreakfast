//! Forms the uniform product's multipliers' tangent through the stack's
//! own factorization, a pair-closed batch of tuples at a time.

use std::ops::{Deref, DerefMut, Range};

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, HostSliceMut, OP_N, OP_T, Part, PartMut, part, split_at_mut,
};

use super::Line;
use crate::class_solve::{Poles, dispatch};
use crate::nevpt2::pc_adjoint::Pooled;
use crate::nevpt2::pc_hvp::algebra::{put, with_read};
use crate::nevpt2::pc_hvp::multipliers::{Pair, each_tuple, pair_closed};
use crate::nevpt2::pc_hvp::uniform_slabs::lend;

/// What the multipliers' tangent sums on the host: every root's ȳ̇, the
/// orbital energies' bars and H̄′'s.
pub(super) struct Sums {
    pub(super) y_bar_dot: Pooled,
    pub(super) core_dot: Vec<f64>,
    pub(super) virt_dot: Vec<f64>,
    pub(super) h_frame_dot: Vec<f64>,
}

/// Ṡ′ and K̇′, which the tangent reads, and Ṁ and Ṁ_Δ, which it forms, as
/// the scratch holds them.
pub(super) struct Primed<'r, 's> {
    pub(super) s_prime: &'r PartMut<'s, f64>,
    pub(super) k_prime: &'r PartMut<'s, f64>,
    pub(super) m_dot: &'r mut PartMut<'s, f64>,
    pub(super) m_delta_dot: &'r mut PartMut<'s, f64>,
}

/// Ṡ′ and K̇′, which a batch's Ȧ products read, and Ṁ and Ṁ_Δ, which its
/// moments add onto, on the device.
struct Moments<'r, 's> {
    s_prime: Part<'r, f64>,
    k_prime: Part<'r, f64>,
    m_dot: &'r mut PartMut<'s, f64>,
    m_delta_dot: &'r mut PartMut<'s, f64>,
}

/// A batch's multipliers on the host, every ket's a then every ket's w,
/// and the modes that are taken.
struct Kets {
    x: Vec<f64>,
    live: Vec<bool>,
}

impl<X: DeviceSlice<f64>, Y: DeviceSlice<f64>, B: Deref<Target = [f64]>> Line<'_, '_, X, Y, B> {
    /// The multipliers' tangent of every pair-closed batch: every root's
    /// ȳ̇, the orbital energies' bars and H̄′'s on the host, Ṁ and Ṁ_Δ on
    /// the device, zeroed first.
    #[expect(
        clippy::disallowed_macros,
        reason = "the orbital energies' and H̄′'s bars, n_core, n_virt and n² doubles"
    )]
    #[track_caller]
    pub(super) fn tangent<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        y_dot: &[f64],
        at: Primed<'_, '_>,
        work: &mut PartMut<'_, f64>,
        host: &mut Option<H>,
    ) -> Result<Sums> {
        let (g, n) = (self.g, self.n);
        let (roots, m) = (n.roots, n.m);
        let width = (work.len() / (10 * roots * m))
            .min(n.host_len / (2 * roots * m))
            .max(1);
        let mut sums = Sums {
            y_bar_dot: lend(g.pool, "ȳ̇", n.rows_len)?,
            core_dot: vec![0.0; g.counts.core],
            virt_dot: vec![0.0; g.counts.virt],
            h_frame_dot: vec![0.0; roots * roots],
        };
        let on = g.gpu.stream();
        on.zero(at.m_dot)?;
        on.zero(at.m_delta_dot)?;
        let mut mo = Moments {
            s_prime: part(at.s_prime, 0, m * m),
            k_prime: part(at.k_prime, 0, m * m),
            m_dot: at.m_dot,
            m_delta_dot: at.m_delta_dot,
        };
        for ts in pair_closed(g.class, g.counts, width) {
            self.batch(ts, y_dot, &mut mo, &mut sums, work, host)?;
        }
        Ok(sums)
    }

    /// One batch's share: every ket's a and w, their Ȧ products on the
    /// device, then ȧ, ẇ and the host's sums, and Ṁ's and Ṁ_Δ's gemms.
    #[track_caller]
    fn batch<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        ts: Range<usize>,
        y_dot: &[f64],
        mo: &mut Moments<'_, '_>,
        sums: &mut Sums,
        work: &mut PartMut<'_, f64>,
        host: &mut Option<H>,
    ) -> Status {
        let (g, n, mi) = (self.g, self.n, self.mi);
        let (gpu, class, roots, m) = (g.gpu, g.class, n.roots, n.m);
        let what = &g.what;
        let cnt = ts.len();
        let r_len = roots * cnt * m;
        if 10 * r_len > work.len() || 2 * r_len > n.host_len {
            return Err(Error::config(format!(
                "{what}: a pair-closed batch of {cnt} tuples passes its scratch"
            )));
        }
        let kets = self.multipliers(ts.clone());
        let (mut xd, mut rest) = split_at_mut(work, 2 * r_len);
        let (mut kx, mut rest) = split_at_mut(&mut rest, 2 * r_len);
        let (mut sx, mut rest) = split_at_mut(&mut rest, 2 * r_len);
        let (mut dots_d, _) = split_at_mut(&mut rest, 4 * r_len);
        put(gpu, host, &mut xd, &kets.x)?;
        let ni = dispatch(class, 2 * roots * cnt)?;
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            ni,
            mi,
            1.0,
            &mo.k_prime,
            mi,
            &xd,
            mi,
            0.0,
            &mut kx,
            mi,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            ni,
            mi,
            1.0,
            &mo.s_prime,
            mi,
            &xd,
            mi,
            0.0,
            &mut sx,
            mi,
        )?;
        let kxh = with_read(gpu, host, &kx, <[f64]>::to_vec)?;
        let sxh = with_read(gpu, host, &sx, <[f64]>::to_vec)?;
        let rows = self.tangent_rows(ts, &kets, &kxh, &sxh, y_dot, sums);
        put(gpu, host, &mut dots_d, &rows)?;
        let ci = dispatch(class, roots * cnt)?;
        let (a_rows, w_rows) = (part(&xd, 0, r_len), part(&xd, r_len, r_len));
        let (ad_rows, wd_rows) = (part(&dots_d, 0, r_len), part(&dots_d, r_len, r_len));
        let (dd_rows, ddd_rows) = (
            part(&dots_d, 2 * r_len, r_len),
            part(&dots_d, 3 * r_len, r_len),
        );
        // Ṁ += Ȧ Wᵀ + A Ẇᵀ and Ṁ_Δ += ((Δ − e) Ȧ + (Δ̇ − ė) A) Wᵀ + (Δ − e) A Ẇᵀ.
        for (of, by, delta) in [
            (&ad_rows, &w_rows, false),
            (&a_rows, &wd_rows, false),
            (&ddd_rows, &w_rows, true),
            (&dd_rows, &wd_rows, true),
        ] {
            let to = if delta {
                &mut *mo.m_delta_dot
            } else {
                &mut *mo.m_dot
            };
            gpu.gemm(OP_N, OP_T, mi, mi, ci, 1.0, of, mi, by, mi, 1.0, to, mi)?;
        }
        Ok(())
    }

    /// Where the row of `root`'s `share` at the tuple `t` starts.
    fn row(&self, root: usize, share: usize, t: usize) -> usize {
        ((root * self.n.sh + share) * self.n.total + t) * self.n.m
    }

    /// Mode `k` of the row `pair` joins to `ket`'s at the tuple `t`, read
    /// from `of`.
    fn partner(&self, pair: Pair, ket: usize, t: usize, k: usize, of: &[f64]) -> Option<f64> {
        match pair {
            Pair::Single(_) => None,
            Pair::Row(p) => Some(of[self.row(ket, 0, p) + k]),
            Pair::Exchange => Some(of[self.row(ket, 1, t) + k]),
        }
    }

    /// Every ket's a and w over the tuples `ts`, a mode whose numerators
    /// are at round-off skipped only on a pole.
    #[expect(
        clippy::disallowed_macros,
        reason = "a batch's multipliers and which are taken, on the host"
    )]
    fn multipliers(&self, ts: Range<usize>) -> Kets {
        let (g, n) = (self.g, self.n);
        let (base, roots, m) = (g.base, n.roots, n.m);
        let (e, cb) = (&self.turn.e, &self.turn.cb);
        let pole = Poles::uniform(n.big);
        let cnt = ts.len();
        let r_len = roots * cnt * m;
        let at = |ket: usize, t: usize| (ket * cnt + t - ts.start) * m;
        let mut x = vec![0.0; 2 * r_len];
        let mut live = vec![false; r_len];
        each_tuple(g.class, g.counts, ts.clone(), |t, pair, virt, core| {
            let delta = base.delta[t];
            for ket in 0..roots {
                let own = &base.y[self.row(ket, 0, t)..self.row(ket, 0, t) + m];
                let scale = (0..m)
                    .flat_map(|k| [Some(own[k]), self.partner(pair, ket, t, k, &base.y)])
                    .flatten()
                    .fold(0.0_f64, |a, y| a.max(y.abs()));
                for k in 0..m {
                    let partner = self.partner(pair, ket, t, k, &base.y);
                    let den = base.lambda[k] - e[ket] + delta;
                    // The reverse's rule: a mode whose numerators are at
                    // round-off is skipped only on a pole.
                    let size = base.lambda[k].abs() + e[ket].abs() + delta.abs();
                    if !pole.live(own[k], partner, scale) && !pole.live(den, None, size) {
                        continue;
                    }
                    let q: f64 = (0..roots)
                        .map(|bra| cb[bra * roots + ket] * base.y[self.row(bra, 0, t) + k])
                        .sum();
                    let w = match pair {
                        Pair::Single(c) => c * own[k],
                        _ => 2.0 * own[k] - partner.unwrap_or(0.0),
                    } / den;
                    live[at(ket, t) + k] = true;
                    x[at(ket, t) + k] = q / den;
                    x[r_len + at(ket, t) + k] = w;
                }
            }
            let _ = (virt, core);
        });
        Kets { x, live }
    }

    /// ȧ, ẇ, (Δ − e_N) a and (Δ − e_N) ȧ + (Δ̇ − ė_N) a, every ket's, over
    /// the tuples `ts`, from the batch's `K̇′ x` and `Ṡ′ x`; every root's
    /// ȳ̇, the orbital energies' bars and H̄′'s are added onto `sums`.
    #[expect(
        clippy::disallowed_macros,
        reason = "a batch's multipliers' tangent on the host"
    )]
    fn tangent_rows(
        &self,
        ts: Range<usize>,
        kets: &Kets,
        kxh: &[f64],
        sxh: &[f64],
        y_dot: &[f64],
        sums: &mut Sums,
    ) -> Vec<f64> {
        let (g, n) = (self.g, self.n);
        let (base, roots, m) = (g.base, n.roots, n.m);
        let (e, e_dot, cb, cb_dot) = (
            &self.turn.e,
            &self.turn.e_dot,
            &self.turn.cb,
            &self.turn.cb_dot,
        );
        let dots = (g.dot_pairs[0].e_core, g.dot_pairs[0].e_virt);
        let (x, live) = (&kets.x, &kets.live);
        let Sums {
            y_bar_dot,
            core_dot,
            virt_dot,
            h_frame_dot,
        } = sums;
        let cnt = ts.len();
        let r_len = roots * cnt * m;
        let at = |ket: usize, t: usize| (ket * cnt + t - ts.start) * m;
        let mut rows = vec![0.0; 4 * r_len];
        each_tuple(g.class, g.counts, ts.clone(), |t, pair, virt, core| {
            let delta = base.delta[t];
            let delta_dot = virt.iter().map(|&i| dots.1[i]).sum::<f64>()
                - core.iter().map(|&i| dots.0[i]).sum::<f64>();
            let mut on_delta = 0.0;
            for k in 0..m {
                for ket in 0..roots {
                    let o = at(ket, t) + k;
                    if !live[o] {
                        continue;
                    }
                    let den = base.lambda[k] - e[ket] + delta;
                    let shift = delta_dot - e_dot[ket];
                    let (a, w) = (x[o], x[r_len + o]);
                    let a_a = kxh[o] + (delta - e[ket]) * sxh[o] + shift * a;
                    let a_w = kxh[r_len + o] + (delta - e[ket]) * sxh[r_len + o] + shift * w;
                    let q_dot: f64 = (0..roots)
                        .map(|bra| {
                            let at = self.row(bra, 0, t) + k;
                            cb[bra * roots + ket] * y_dot[at]
                                + cb_dot[bra * roots + ket] * base.y[at]
                        })
                        .sum();
                    let own_dot = y_dot[self.row(ket, 0, t) + k];
                    let z_dot = match pair {
                        Pair::Single(c) => c * own_dot,
                        _ => 2.0 * own_dot - self.partner(pair, ket, t, k, y_dot).unwrap_or(0.0),
                    };
                    let a_dot = (q_dot - a_a) / den;
                    let w_dot = (z_dot - a_w) / den;
                    rows[o] = a_dot;
                    rows[r_len + o] = w_dot;
                    rows[2 * r_len + o] = (delta - e[ket]) * a;
                    rows[3 * r_len + o] = (delta - e[ket]) * a_dot + shift * a;
                    for bra in 0..roots {
                        let (c, c_dot) = (cb[bra * roots + ket], cb_dot[bra * roots + ket]);
                        y_bar_dot[self.row(bra, 0, t) + k] -= c * w_dot + c_dot * w;
                    }
                    let own_at = self.row(ket, 0, t) + k;
                    match pair {
                        Pair::Single(c) => y_bar_dot[own_at] -= c * a_dot,
                        Pair::Row(p) => {
                            y_bar_dot[own_at] -= 2.0 * a_dot;
                            y_bar_dot[self.row(ket, 0, p) + k] += a_dot;
                        }
                        Pair::Exchange => {
                            y_bar_dot[own_at] -= 2.0 * a_dot;
                            y_bar_dot[self.row(ket, 1, t) + k] += a_dot;
                        }
                    }
                    on_delta += a_dot * w + a * w_dot + a * sxh[r_len + o];
                }
                // H̄′_KN −= ȧ_K w_N + a_K ẇ_N + a_K (Ṡ′ w_N), mode k's.
                for kk in 0..roots {
                    for kn in 0..roots {
                        let (ok, on_) = (at(kk, t) + k, at(kn, t) + k);
                        h_frame_dot[kk * roots + kn] -= rows[ok] * x[r_len + on_]
                            + x[ok] * rows[r_len + on_]
                            + x[ok] * sxh[r_len + on_];
                    }
                }
            }
            for &i in virt {
                virt_dot[i] += on_delta;
            }
            for &i in core {
                core_dot[i] -= on_delta;
            }
        });
        rows
    }
}
