//! Builds the metrics' tangents of the second line tangent: Ṡ, K̇, S̈ and K̈
//! by central polarization, the kept span's turn from them, and each
//! sandwiched by U.

use std::ops::DerefMut;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSliceMut, part, part_mut, split_at_mut,
};

use super::super::super::pc_adjoint::{HeldField, class_matrices};
use super::super::super::pc_hvp::{Rotation, add};
use super::super::super::sc_hvp::{metric_step, moved, shift};
use super::super::span::{self, AtBase, By, Metric, Moving, Raw, TurnOut, Turned};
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
    /// Ṡ, K̇, S̈ and K̈ into the first four tiles by the metrics' central
    /// polarization (the module's "Exact by degree").
    #[track_caller]
    pub(super) fn polarize(&mut self) -> Status {
        let walk = self.walk;
        let slots = &mut *self.slots;
        let sinks = &mut *self.sinks;
        let &Walk {
            gpu,
            class,
            counts,
            blocks,
            inputs,
            first,
            second,
            base_matrices,
            d2i,
            ..
        } = walk;
        let Extents { d2, lens, .. } = walk.x;
        let one = slots.one;
        let on = gpu.stream();
        let (mut sd, mut rest) = split_at_mut(&mut slots.tiles, d2);
        let (mut kd, mut rest) = split_at_mut(&mut rest, d2);
        let (mut sdd, mut rest) = split_at_mut(&mut rest, d2);
        let (mut kdd, _) = split_at_mut(&mut rest, d2);
        for x in [&mut sd, &mut kd, &mut sdd, &mut kdd] {
            on.zero(x)?;
        }
        // The metrics are the ket's: its tangents alone move them.
        for (tangent, even) in [(first, true), (second, false)] {
            let (b, dot) = (tangent.blocks, tangent.ket);
            let along = (b, dot);
            let Some(sm) = metric_step(gpu, (blocks, inputs), along, sinks.host, &mut sinks.work)?
            else {
                continue;
            };
            let along = [(along, 1.0)];
            for sign in [1.0, -1.0] {
                let t = sign * sm;
                let e_core = moved(inputs.e_core, &along, t, |d| d.e_core);
                let e_virt = moved(inputs.e_virt, &along, t, |d| d.e_virt);
                let (at_inputs, _) = shift(
                    gpu,
                    &lens,
                    (blocks, inputs),
                    &along,
                    t,
                    &mut sinks.held,
                    (&e_core, &e_virt),
                )?;
                class_matrices(
                    gpu,
                    class,
                    counts,
                    &at_inputs,
                    (&mut *sinks.host, &mut *sinks.host_info),
                    &mut sinks.mats,
                    &mut sinks.work,
                )?;
                let (s_at, k_at) = (part(&sinks.mats, 0, d2), part(&sinks.mats, d2, d2));
                let c = sign / (2.0 * sm);
                if even {
                    add(gpu, (c, &s_at, d2i), &one, &mut sd)?;
                    add(gpu, (c, &k_at, d2i), &one, &mut kd)?;
                    let c2 = 1.0 / (sm * sm);
                    add(gpu, (c2, &s_at, d2i), &one, &mut sdd)?;
                    add(gpu, (c2, &k_at, d2i), &one, &mut kdd)?;
                } else {
                    add(gpu, (c, &s_at, d2i), &one, &mut sdd)?;
                    add(gpu, (c, &k_at, d2i), &one, &mut kdd)?;
                }
            }
            if even {
                let c0 = -2.0 / (sm * sm);
                let (s0, k0) = (part(&base_matrices, 0, d2), part(&base_matrices, d2, d2));
                add(gpu, (c0, &s0, d2i), &one, &mut sdd)?;
                add(gpu, (c0, &k0, d2i), &one, &mut kdd)?;
            }
        }
        Ok(())
    }

    /// The kept span's turn from the raw tangents, where it is taken.
    #[track_caller]
    pub(super) fn turn(&mut self) -> Result<Option<Turned>> {
        let walk = self.walk;
        let slots = &mut *self.slots;
        let sinks = &mut *self.sinks;
        let &Walk {
            gpu,
            class,
            rotation,
            base,
            base_matrices,
            ..
        } = walk;
        let Extents { d, m, d2, .. } = walk.x;
        let ub = slots.ub;
        let vb = slots.vb;
        let mb = slots.mb;
        let (sd, mut rest) = split_at_mut(&mut slots.tiles, d2);
        let (kd, mut rest) = split_at_mut(&mut rest, d2);
        let (sdd, mut rest) = split_at_mut(&mut rest, d2);
        let (_, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t4, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t5, mut t6) = split_at_mut(&mut rest, d2);
        let k0 = part(&base_matrices, d2, d2);
        let turned = if rotation == Rotation::In && m < d {
            Some(span::turn(
                gpu,
                class,
                sinks.host,
                &Raw {
                    s_dot: part(&sd, 0, d2),
                    k_dot: part(&kd, 0, d2),
                    s_ddot: part(&sdd, 0, d2),
                },
                &AtBase {
                    v: vb,
                    u: ub,
                    mb,
                    k0,
                    sigma: &base.sigma,
                },
                [
                    &mut part_mut(&mut t4, 0, d2),
                    &mut part_mut(&mut t5, 0, d2),
                    &mut part_mut(&mut slots.rm, 0, d2),
                    &mut part_mut(&mut slots.rmd, 0, d2),
                ],
                TurnOut {
                    e: &mut part_mut(&mut slots.m1, 0, d2),
                    theta: &mut part_mut(&mut slots.md1, 0, d2),
                    theta_u: &mut part_mut(&mut slots.m2, 0, d2),
                    u_dot: &mut part_mut(&mut slots.md2, 0, d2),
                    u_ddot: &mut part_mut(&mut t6, 0, d2),
                },
            )?)
        } else {
            None
        };
        Ok(turned)
    }

    /// Each metric's tangents sandwiched by U, turning with it where the
    /// span `turned`.
    #[track_caller]
    pub(super) fn sandwich(&mut self, turned: &Option<Turned>) -> Status {
        let walk = self.walk;
        let slots = &mut *self.slots;
        let &Walk {
            gpu,
            base_matrices,
            di,
            mi,
            ..
        } = walk;
        let Extents { d, m, d2, .. } = walk.x;
        let ub = slots.ub;
        let (sd, mut rest) = split_at_mut(&mut slots.tiles, d2);
        let (kd, mut rest) = split_at_mut(&mut rest, d2);
        let (sdd, mut rest) = split_at_mut(&mut rest, d2);
        let (kdd, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t4, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t5, t6) = split_at_mut(&mut rest, d2);
        let (s0, k0) = (part(&base_matrices, 0, d2), part(&base_matrices, d2, d2));
        let moving = turned
            .is_some()
            .then(|| (part(&slots.md2, 0, d * m), part(&t6, 0, d * m)));
        let by = By {
            di,
            mi,
            u: ub,
            moving: moving.map(|(u_dot, u_ddot)| Moving { u_dot, u_ddot }),
        };
        for (a0, a1, a2, to1, to2) in [
            (
                s0,
                part(&sd, 0, d2),
                part(&sdd, 0, d2),
                &mut slots.s1p,
                &mut slots.s2p,
            ),
            (
                k0,
                part(&kd, 0, d2),
                part(&kdd, 0, d2),
                &mut slots.k1p,
                &mut slots.k2p,
            ),
        ] {
            span::sandwich(
                gpu,
                &by,
                &Metric { a0, a1, a2 },
                [
                    &mut part_mut(&mut t4, 0, d2),
                    &mut part_mut(&mut t5, 0, d2),
                    &mut part_mut(&mut slots.rm, 0, d2),
                    &mut part_mut(&mut slots.rmd, 0, d2),
                ],
                &mut part_mut(to1, 0, d2),
                &mut part_mut(to2, 0, d2),
            )?;
        }
        Ok(())
    }
}
