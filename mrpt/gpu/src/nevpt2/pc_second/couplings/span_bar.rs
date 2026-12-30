//! Adds the span bar at second order onto S̄: Ū's rows and their tangent
//! with the leak walks', Ÿ at fixed R and the R tangent's shares, and the
//! inject walk at U = 1.

use std::ops::DerefMut;

use fb_core::error_handling::Status;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSliceMut, OP_N, OP_T, PartMut, part, part_mut, split_at_mut,
};

use super::super::super::pc::dispatch;
use super::super::super::pc_adjoint::{Held, HeldField, Rows, couplings_walk};
use super::super::super::pc_hvp::{FAR, add, at_base, put, put_with, span_bar_dot, with_read};
use super::super::super::sc_hvp::LINE;
use super::super::frame::{Bar, Frame, span_bar_second};
use super::super::rows::{Multiplied, walk_at, walk_base};
use super::super::span::{Leak, Sink, Turned};
use super::{Extents, Pass, Walk};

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
    /// Ū's rows at the base into s1p and the first shares of their tangent
    /// into k1p (the module's "The kept span").
    #[track_caller]
    pub(super) fn u_bar_rows(&mut self, tn: &Turned) -> Status {
        let walk = self.walk;
        let slots = &mut *self.slots;
        let sinks = &mut *self.sinks;
        let &Walk {
            gpu,
            base_matrices,
            di,
            mi,
            ..
        } = walk;
        let Extents { d2, mm, .. } = walk.x;
        let ub = slots.ub;
        let vb = slots.vb;
        let mb = slots.mb;
        // The span bar at second order (the module's "The kept span"): Ū's
        // rows at the base, `Vᵀ Ū = Vᵀ K U (M + Mᵀ) + Σ_rows (Vᵀ b) ȳᵀ`, into
        // slots.s1p, and their tangent, `Vᵀ (K̇ U + K U̇)(M + Mᵀ) + Vᵀ K U (Ṁ + Ṁᵀ) +
        // Σ_rows (Vᵀ ḃ) ȳᵀ + Σ_rows (Vᵀ b) ȳ̇ᵀ`, into slots.k1p, the leak's by the
        // walks at U = V, Vᵀ ḃ by the odd stencil along ẋ.
        let m1q = part(&slots.m1, 0, mm);
        let (mut t0, mut rest) = split_at_mut(&mut slots.tiles, d2);
        let (mut t1, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t2, _) = split_at_mut(&mut rest, d2);
        {
            let k0 = part(&base_matrices, d2, d2);
            gpu.gemm(
                OP_N, OP_N, di, mi, di, 1.0, &k0, di, &ub, di, 0.0, &mut t0, di,
            )?;
            gpu.gemm(
                OP_T, OP_N, di, mi, di, 1.0, &vb, di, &t0, di, 0.0, &mut t1, di,
            )?;
            gpu.geam(OP_N, OP_T, mi, mi, 1.0, &mb, mi, 1.0, &mb, mi, &mut t2, mi)?;
            gpu.gemm(
                OP_N,
                OP_N,
                di,
                mi,
                mi,
                1.0,
                &t1,
                di,
                &t2,
                mi,
                0.0,
                &mut slots.s1p,
                di,
            )?;
            put(gpu, sinks.host, &mut slots.k1p, &tn.early)?;
            gpu.geam(
                OP_N, OP_T, mi, mi, 1.0, &m1q, mi, 1.0, &m1q, mi, &mut t2, mi,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                di,
                mi,
                mi,
                1.0,
                &t1,
                di,
                &t2,
                mi,
                1.0,
                &mut slots.k1p,
                di,
            )?;
        }
        Ok(())
    }

    /// ȳ̇ from ġ, the ket's and each bra's, in g̈'s place.
    #[track_caller]
    pub(super) fn y_bar_dot(&mut self) {
        let walk = self.walk;
        let dot = &mut *self.slabs.dot;
        let ddot = &mut *self.slabs.ddot;
        let &Walk {
            class,
            counts,
            weight,
            weights,
            ..
        } = walk;
        let Extents {
            m, count, own, dl, ..
        } = walk.x;
        // ȳ̇ from ġ, the ket's and each bra's, in g̈'s place now its walk is
        // done.
        {
            let (ket_dot, bras_dot) = ddot[..dl].split_at_mut(own);
            <Multiplied<'_> as Rows<H>>::bars(
                &mut Multiplied {
                    scale: 1.0,
                    g: &dot[..dl],
                    centre: 0.0,
                    y_bar: &[],
                    ys_bar: &[],
                    weight,
                    weights,
                    class,
                    counts,
                    m,
                },
                0..count,
                ket_dot,
                bras_dot,
            );
        }
    }

    /// The leak walks at U = V: one at the base and six along ẋ by the odd
    /// stencil, their rows' leak onto s1p and k1p.
    #[expect(
        clippy::disallowed_macros,
        reason = "the probe's far eigenvalues on the host, d long"
    )]
    #[track_caller]
    pub(super) fn leak_walks(&mut self) -> Status {
        let walk = self.walk;
        let slots = &mut *self.slots;
        let sinks = &mut *self.sinks;
        let ddot = &mut *self.slabs.ddot;
        let &Walk {
            gpu,
            class,
            counts,
            first,
            s1,
            base,
            ..
        } = walk;
        let Extents {
            d,
            m,
            d2,
            count,
            own,
            dl,
            ..
        } = walk.x;
        let vb = slots.vb;
        let on = gpu.stream();
        let (y_bar_dot, ys_bar_dot) = ddot[..dl].split_at(own);
        on.zero(&mut slots.rm)?;
        on.zero(&mut slots.rmd)?;
        let probe = Held {
            lambda: vec![FAR; d],
            ..at_base(
                base,
                counts,
                (vb, vb),
                (
                    part(&slots.rm, 0, d2),
                    part(&slots.rmd, 0, d2),
                    part(&slots.rm, 0, 0),
                ),
            )
        };
        let shifts = s1.map_or(&[][..], |_| &LINE[..]);
        for (k, w) in std::iter::once((0.0, 0.0)).chain(shifts.iter().copied()) {
            for sign in if k == 0.0 {
                &[1.0][..]
            } else {
                &[1.0, -1.0][..]
            } {
                let mut rows_of = Leak {
                    class,
                    d,
                    m,
                    count,
                    sinks: [None, None],
                    tile: &mut slots.s2p,
                };
                if k == 0.0 {
                    rows_of.sinks = [
                        Some(Sink {
                            c: 1.0,
                            y_bar: base.y_bar.host(),
                            ys_bar: base.ys_bar.host(),
                            to: &mut slots.s1p,
                        }),
                        Some(Sink {
                            c: 1.0,
                            y_bar: y_bar_dot,
                            ys_bar: ys_bar_dot,
                            to: &mut slots.k1p,
                        }),
                    ];
                    walk_base(walk, sinks, &probe, &mut rows_of)?;
                    continue;
                }
                let s = s1.unwrap_or(0.0);
                let t = sign * k * s;
                let c = sign * w / (2.0 * k * s);
                rows_of.sinks[0] = Some(Sink {
                    c,
                    y_bar: base.y_bar.host(),
                    ys_bar: base.ys_bar.host(),
                    to: &mut slots.k1p,
                });
                walk_at(walk, sinks, first, t, &probe, &mut rows_of)?;
            }
        }
        Ok(())
    }

    /// Ÿ at fixed R into rmd, with twice `span_bar_dot` at the R tangent
    /// and its dropped columns' share.
    #[track_caller]
    pub(super) fn y_ddot(&mut self, tn: &Turned) -> Status {
        let walk = self.walk;
        let slots = &mut *self.slots;
        let sinks = &mut *self.sinks;
        let &Walk {
            gpu,
            class,
            di,
            mi,
            d2i,
            ..
        } = walk;
        let Extents { d, m, d2, .. } = walk.x;
        let one = slots.one;
        let ub = slots.ub;
        let vb = slots.vb;
        let nd = tn.sp.nd;
        let ndi = dispatch(class, nd)?;
        let dm = d * m;
        let (mut t0, mut rest) = split_at_mut(&mut slots.tiles, d2);
        let (mut t1, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t2, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t3, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t4, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t5, mut t6) = split_at_mut(&mut rest, d2);
        // Ÿ at fixed R into slots.rmd, twice `span_bar_dot` at Ṙ = Ū̇ Uᵀ + Ū U̇ᵀ,
        // which reads Ṙ's kept columns (Ū̇'s), and once `V_n [(Ṙ′_nn Θ) ⊘ Γ]
        // V_kᵀ`, Ṙ′_nn = (V_nᵀ Ū) Θ′ᵀ, which it does not (the module's "The
        // kept span").
        put(gpu, sinks.host, &mut slots.m2, &tn.e)?;
        put(gpu, sinks.host, &mut slots.md1, &tn.theta)?;
        put(gpu, sinks.host, &mut slots.md2, &tn.s_ddot)?;
        put(
            gpu,
            sinks.host,
            &mut part_mut(&mut slots.k2p, d * nd, dm),
            &tn.q_kept,
        )?;
        let (e, theta) = (part(&slots.m2, 0, d2), part(&slots.md1, 0, nd * m));
        span_bar_second(
            gpu,
            class,
            sinks.host,
            &Frame {
                sp: &tn.sp,
                s_ddot: &slots.md2,
                v: vb,
                u: ub,
                e,
                theta,
            },
            &Bar {
                vu_bar: part(&slots.s1p, 0, dm),
                q_ddot: part(&slots.k2p, 0, d2),
            },
            [&mut t0, &mut t1, &mut t2, &mut t3, &mut t4, &mut t5],
            &mut slots.rmd,
        )?;
        span_bar_dot(
            gpu,
            class,
            sinks.host,
            &tn.sp,
            (vb, ub, part(&slots.k1p, 0, dm)),
            (e, theta),
            [&mut t0, &mut t1, &mut t2, &mut t3, &mut t4, &mut t5],
            &mut slots.md2,
        )?;
        add(
            gpu,
            (2.0, &part(&slots.md2, 0, d2), d2i),
            &one,
            &mut slots.rmd,
        )?;
        put(gpu, sinks.host, &mut t6, &tn.theta_u)?;
        gpu.gemm(
            OP_N, OP_T, ndi, ndi, mi, 1.0, &slots.s1p, di, &t6, ndi, 0.0, &mut t0, ndi,
        )?;
        gpu.gemm(
            OP_N, OP_N, ndi, mi, ndi, 1.0, &t0, ndi, &theta, ndi, 0.0, &mut t1, ndi,
        )?;
        let mut divided = with_read(gpu, sinks.host, &part(&t1, 0, nd * m), <[f64]>::to_vec)?;
        tn.sp.by_gaps(&mut divided);
        put(gpu, sinks.host, &mut t1, &divided)?;
        let (v_n, v_k) = (part(&vb, 0, d * nd), part(&vb, d * nd, dm));
        gpu.gemm(
            OP_N, OP_N, di, mi, ndi, 1.0, &v_n, di, &t1, ndi, 0.0, &mut t2, di,
        )?;
        gpu.gemm(
            OP_N,
            OP_T,
            di,
            di,
            mi,
            1.0,
            &t2,
            di,
            &v_k,
            di,
            1.0,
            &mut slots.rmd,
            di,
        )?;
        Ok(())
    }

    /// The span bar onto S̄, by a walk at U = 1 with nothing else held.
    #[expect(
        clippy::disallowed_macros,
        reason = "the inject walk's far eigenvalues on the host, d long"
    )]
    #[track_caller]
    pub(super) fn inject(&mut self) -> Status {
        let walk = self.walk;
        let slots = &mut *self.slots;
        let sinks = &mut *self.sinks;
        let &Walk {
            gpu,
            class,
            counts,
            batch,
            blocks,
            inputs,
            base,
            base_matrices,
            ..
        } = walk;
        let Extents {
            d,
            d2,
            count,
            mats_len,
            ..
        } = walk.x;
        let vb = slots.vb;
        let on = gpu.stream();
        let (mut t0, mut rest) = split_at_mut(&mut slots.tiles, d2);
        let (mut t1, _) = split_at_mut(&mut rest, d2);
        // Onto S̄ as U M_Δ Uᵀ of a walk at U = 1 with nothing else sinks.held,
        // symmetrized as the span bar is: no bra, its T̄ zero, so the ket's
        // matrices alone.
        put_with(gpu, sinks.host, &mut t0, |x| {
            x[..d2].fill(0.0);
            for k in 0..d {
                x[k + d * k] = 1.0;
            }
        })?;
        on.zero(&mut slots.rm)?;
        let inject = Held {
            lambda: vec![FAR; d],
            ..at_base(
                base,
                counts,
                (part(&t0, 0, d2), vb),
                (
                    part(&slots.rm, 0, d2),
                    part(&slots.rmd, 0, d2),
                    part(&slots.rm, 0, 0),
                ),
            )
        };
        couplings_walk(
            gpu,
            class,
            counts,
            blocks,
            (inputs, 1.0),
            &[],
            (batch, 0.0),
            (
                Some((&inject, Some(part(&base_matrices, 0, mats_len)))),
                Some(&mut Leak::<PartMut<'_, f64>, _> {
                    class,
                    d,
                    m: d,
                    count,
                    sinks: [None, None],
                    tile: &mut t1,
                }),
            ),
            sinks.bars,
            &mut sinks.no_bars,
            (&mut *sinks.lambda, sinks.frozen),
            (None, false),
            (&mut *sinks.host, &mut *sinks.host_info),
            &mut sinks.work,
            &mut *sinks.info,
        )?;
        Ok(())
    }
}
