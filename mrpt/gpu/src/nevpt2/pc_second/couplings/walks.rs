//! Runs the second line tangent's fixed walks: the bars at fixed
//! multipliers, at the multipliers' tangent and at their second tangent,
//! and U's two symmetric differences.

use std::ops::DerefMut;

use fb_core::error_handling::Status;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, HostSliceMut, OP_N, part, split_at_mut};

use super::super::super::pc::dispatch;
use super::super::super::pc_adjoint::{Held, HeldField};
use super::super::super::pc_hvp::{at_base, norm, put, scale, with_read};
use super::super::super::sc_hvp::LINE;
use super::super::rows::{Multiplied, Read, Rung, walk_at, walk_base};
use super::super::span::Turned;
use super::{Extents, OrbitalBars, Pass, Walk};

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
    /// The bars at fixed multipliers: six walks along ẋ by the even
    /// stencil, U turning with them, and six along ẍ by the odd one.
    #[track_caller]
    pub(super) fn fixed_walks(&mut self, turned: &Option<Turned>) -> Status {
        let walk = self.walk;
        let slots = &mut *self.slots;
        let sinks = &mut *self.sinks;
        let dot = &mut *self.slabs.dot;
        let ddot = &mut *self.slabs.ddot;
        let &Walk {
            gpu,
            counts,
            first,
            second,
            s1,
            s2,
            base,
            di,
            mi,
            ..
        } = walk;
        let Extents {
            d,
            m,
            d2,
            mm,
            count,
            ..
        } = walk.x;
        let ub = slots.ub;
        let vb = slots.vb;
        let mb = slots.mb;
        let mdb = slots.mdb;
        let (_, mut rest) = split_at_mut(&mut slots.tiles, 4 * d2);
        let (mut t4, mut rest) = split_at_mut(&mut rest, d2);
        let (_, t6) = split_at_mut(&mut rest, d2);
        let moving = turned
            .is_some()
            .then(|| (part(&slots.md2, 0, d * m), part(&t6, 0, d * m)));
        // The bars at fixed multipliers: six walks along ẋ by the even
        // stencil, U turning with them (`U + t U̇`), whose reads give ẏ, Δ̇
        // and ∂²y, and six along ẍ by the odd one at U, whose reads give
        // ∂_ẍ y and ∂_ẍ Δ.
        for (along, step, even) in [(first, s1, true), (second, s2, false)] {
            let Some(s) = step else { continue };
            for (k, w) in LINE {
                for sign in [1.0, -1.0] {
                    let t = sign * k * s;
                    let odd = sign * w / (2.0 * k * s);
                    let c = if even { w / (k * s).powi(2) } else { odd };
                    scale(gpu, (c, &mb, mi), &mut slots.rm)?;
                    scale(gpu, (c, &mdb, mi), &mut slots.rmd)?;
                    let u_at = match moving {
                        Some((u_dot, _)) if even => {
                            gpu.geam(OP_N, OP_N, di, mi, 1.0, &ub, di, t, &u_dot, di, &mut t4, di)?;
                            part(&t4, 0, d * m)
                        }
                        _ => ub,
                    };
                    let rung = at_base(
                        base,
                        counts,
                        (u_at, vb),
                        (
                            part(&slots.rm, 0, mm),
                            part(&slots.rmd, 0, mm),
                            part(&slots.rm, 0, 0),
                        ),
                    );
                    let reads = if even {
                        [(odd, Some(&mut *dot)), (c, Some(&mut *ddot))]
                    } else {
                        [(c, Some(&mut *ddot)), (0.0, None)]
                    }
                    .map(|(c, slab)| Read { c, slab });
                    let mut rows_of = Rung {
                        c,
                        y_bar: base.y_bar.host(),
                        ys_bar: base.ys_bar.host(),
                        m,
                        count,
                        reads,
                    };
                    walk_at(walk, sinks, along, t, &rung, &mut rows_of)?;
                }
            }
        }
        Ok(())
    }

    /// U's second tangent at fixed inputs and multipliers, by the
    /// symmetric difference along Ü.
    #[track_caller]
    pub(super) fn u_second(&mut self, turned: &Option<Turned>) -> Status {
        let walk = self.walk;
        let slots = &mut *self.slots;
        let sinks = &mut *self.sinks;
        let ddot = &mut *self.slabs.ddot;
        let &Walk {
            gpu,
            counts,
            base,
            di,
            mi,
            ..
        } = walk;
        let Extents {
            d,
            m,
            d2,
            mm,
            count,
            ..
        } = walk.x;
        let ub = slots.ub;
        let vb = slots.vb;
        let mb = slots.mb;
        let mdb = slots.mdb;
        let (_, mut rest) = split_at_mut(&mut slots.tiles, 4 * d2);
        let (mut t4, mut rest) = split_at_mut(&mut rest, d2);
        let (_, t6) = split_at_mut(&mut rest, d2);
        let moving = turned
            .is_some()
            .then(|| (part(&slots.md2, 0, d * m), part(&t6, 0, d * m)));
        // U's second tangent at fixed inputs and multipliers: the bars
        // quadratic in U, the symmetric difference along Ü is exact, its
        // reads Üᵀ b.
        if let Some((_, u_ddot)) = moving {
            let u_norm = with_read(gpu, sinks.host, &ub, norm)?;
            let ddot_norm = with_read(gpu, sinks.host, &u_ddot, norm)?;
            if ddot_norm > 0.0 {
                let h = (u_norm / ddot_norm).log2().round().exp2();
                for sign in [1.0, -1.0] {
                    let c = sign / (2.0 * h);
                    gpu.geam(
                        OP_N,
                        OP_N,
                        di,
                        mi,
                        1.0,
                        &ub,
                        di,
                        sign * h,
                        &u_ddot,
                        di,
                        &mut t4,
                        di,
                    )?;
                    scale(gpu, (c, &mb, mi), &mut slots.rm)?;
                    scale(gpu, (c, &mdb, mi), &mut slots.rmd)?;
                    let at = at_base(
                        base,
                        counts,
                        (part(&t4, 0, d * m), vb),
                        (
                            part(&slots.rm, 0, mm),
                            part(&slots.rmd, 0, mm),
                            part(&slots.rm, 0, 0),
                        ),
                    );
                    let mut rows_of = Rung {
                        c,
                        y_bar: base.y_bar.host(),
                        ys_bar: base.ys_bar.host(),
                        m,
                        count,
                        reads: [(c, Some(&mut *ddot)), (0.0, None)]
                            .map(|(c, slab)| Read { c, slab }),
                    };
                    walk_base(walk, sinks, &at, &mut rows_of)?;
                }
            }
        }
        Ok(())
    }

    /// The bars at the multipliers' tangent: six walks along ẋ at 2μ̇.
    #[track_caller]
    pub(super) fn tangent_walks(&mut self) -> Status {
        let walk = self.walk;
        let slots = &mut *self.slots;
        let sinks = &mut *self.sinks;
        let dot = &mut *self.slabs.dot;
        let &Walk {
            gpu,
            class,
            counts,
            weight,
            weights,
            first,
            s1,
            base,
            mi,
            ..
        } = walk;
        let Extents { m, mm, dl, .. } = walk.x;
        let ub = slots.ub;
        let vb = slots.vb;
        // The bars at the multipliers' tangent: six walks along ẋ at 2μ̇.
        let (m1q, md1q) = (part(&slots.m1, 0, mm), part(&slots.md1, 0, mm));
        if let Some(s) = s1 {
            for (k, w) in LINE {
                for sign in [1.0, -1.0] {
                    let t = sign * k * s;
                    let c = 2.0 * sign * w / (2.0 * k * s);
                    scale(gpu, (c, &m1q, mi), &mut slots.rm)?;
                    scale(gpu, (c, &md1q, mi), &mut slots.rmd)?;
                    let rung = at_base(
                        base,
                        counts,
                        (ub, vb),
                        (
                            part(&slots.rm, 0, mm),
                            part(&slots.rmd, 0, mm),
                            part(&slots.rm, 0, 0),
                        ),
                    );
                    let mut rows_of = Multiplied {
                        scale: c,
                        g: &dot[..dl],
                        centre: 0.0,
                        y_bar: &[],
                        ys_bar: &[],
                        weight,
                        weights,
                        class,
                        counts,
                        m,
                    };
                    walk_at(walk, sinks, first, t, &rung, &mut rows_of)?;
                }
            }
        }
        Ok(())
    }

    /// U's tangent at 2μ̇, by the symmetric difference along U̇ at the
    /// base inputs.
    #[track_caller]
    pub(super) fn u_tangent(&mut self, tn: &Turned) -> Status {
        let walk = self.walk;
        let slots = &mut *self.slots;
        let sinks = &mut *self.sinks;
        let dot = &mut *self.slabs.dot;
        let &Walk {
            gpu,
            class,
            counts,
            weight,
            weights,
            base,
            di,
            mi,
            ..
        } = walk;
        let Extents {
            d, m, d2, mm, dl, ..
        } = walk.x;
        let ub = slots.ub;
        let vb = slots.vb;
        // U's tangent at 2μ̇: the symmetric difference along U̇ at the base
        // inputs, exact as at μ, U̇ = V_n Θ′ put back from Θ′.
        let m1q = part(&slots.m1, 0, mm);
        let md1q = part(&slots.md1, 0, mm);
        let nd = tn.sp.nd;
        let ndi = dispatch(class, nd)?;
        let (mut ud, mut rest) = split_at_mut(&mut slots.tiles, d2);
        let (mut th, mut rest) = split_at_mut(&mut rest, d2);
        let (mut at_u, _) = split_at_mut(&mut rest, d2);
        put(gpu, sinks.host, &mut th, &tn.theta_u)?;
        let v_n = part(&vb, 0, d * nd);
        gpu.gemm(
            OP_N, OP_N, di, mi, ndi, 1.0, &v_n, di, &th, ndi, 0.0, &mut ud, di,
        )?;
        let u_dot = part(&ud, 0, d * m);
        let u_norm = with_read(gpu, sinks.host, &ub, norm)?;
        let dot_norm = with_read(gpu, sinks.host, &u_dot, norm)?;
        if dot_norm > 0.0 {
            let h = (u_norm / dot_norm).log2().round().exp2();
            for sign in [1.0, -1.0] {
                let c = sign / h;
                gpu.geam(
                    OP_N,
                    OP_N,
                    di,
                    mi,
                    1.0,
                    &ub,
                    di,
                    sign * h,
                    &u_dot,
                    di,
                    &mut at_u,
                    di,
                )?;
                scale(gpu, (c, &m1q, mi), &mut slots.rm)?;
                scale(gpu, (c, &md1q, mi), &mut slots.rmd)?;
                let at = at_base(
                    base,
                    counts,
                    (part(&at_u, 0, d * m), vb),
                    (
                        part(&slots.rm, 0, mm),
                        part(&slots.rmd, 0, mm),
                        part(&slots.rm, 0, 0),
                    ),
                );
                let mut rows_of = Multiplied {
                    scale: c,
                    g: &dot[..dl],
                    centre: 0.0,
                    y_bar: &[],
                    ys_bar: &[],
                    weight,
                    weights,
                    class,
                    counts,
                    m,
                };
                walk_base(walk, sinks, &at, &mut rows_of)?;
            }
        }
        Ok(())
    }

    /// The base walk at μ̈ and the even stencil's `centre` at μ, the
    /// orbital energies' bars `seeds` its seed.
    #[track_caller]
    pub(super) fn base_walk(&mut self, centre: f64, seeds: OrbitalBars) -> Status {
        let walk = self.walk;
        let slots = &mut *self.slots;
        let sinks = &mut *self.sinks;
        let ddot = &mut *self.slabs.ddot;
        let &Walk {
            gpu,
            class,
            counts,
            weight,
            weights,
            base,
            mi,
            ..
        } = walk;
        let Extents { m, mm, dl, .. } = walk.x;
        let ub = slots.ub;
        let vb = slots.vb;
        let mb = slots.mb;
        let mdb = slots.mdb;
        // The base walk at μ̈ and the even stencil's centre at μ.
        let (m2q, md2q) = (part(&slots.m2, 0, mm), part(&slots.md2, 0, mm));
        gpu.geam(
            OP_N,
            OP_N,
            mi,
            mi,
            1.0,
            &m2q,
            mi,
            centre,
            &mb,
            mi,
            &mut slots.rm,
            mi,
        )?;
        gpu.geam(
            OP_N,
            OP_N,
            mi,
            mi,
            1.0,
            &md2q,
            mi,
            centre,
            &mdb,
            mi,
            &mut slots.rmd,
            mi,
        )?;
        let seeded = Held {
            core_bar: seeds.core,
            virt_bar: seeds.virt,
            ..at_base(
                base,
                counts,
                (ub, vb),
                (
                    part(&slots.rm, 0, mm),
                    part(&slots.rmd, 0, mm),
                    part(&slots.rm, 0, 0),
                ),
            )
        };
        let mut rows_of = Multiplied {
            scale: 1.0,
            g: &ddot[..dl],
            centre,
            y_bar: base.y_bar.host(),
            ys_bar: base.ys_bar.host(),
            weight,
            weights,
            class,
            counts,
            m,
        };
        walk_base(walk, sinks, &seeded, &mut rows_of)?;
        Ok(())
    }
}
