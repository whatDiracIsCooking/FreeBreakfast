//! The kept span's rotation at second order in [`super::class_energy_second`]
//! (its module's "The kept span"): the turn at the base walk's V and U,
//! the metrics sandwiched by the turning U, and the leak walk's rows.

use std::ops::{DerefMut, Range};

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_N, OP_T, Part, part,
};

use super::super::pc::dispatch;
use super::super::pc_adjoint::Rows;
use super::super::pc_hvp::{Span, put_with, span_turn, with_read};
use super::frame::{Frame, span_turn_second};
use crate::class::Class;

/// What the kept span's turn leaves on the host for the span bar's terms,
/// past the walks that take every tile: the span, E = Vᵀ Ṡ V (`d × d`), Θ,
/// Θ′ (`nd × m` each), Q̈'s kept columns (`d × m`, Z̈ their dropped rows),
/// the raw S̈ (`d × d`), and the first share of `Vᵀ Ū̇` that the raw K̇ and
/// U̇ give, `Vᵀ (K̇ U + K U̇)(M + Mᵀ)` (`d × m`).
pub(super) struct Turned {
    pub(super) sp: Span,
    pub(super) e: Vec<f64>,
    pub(super) theta: Vec<f64>,
    pub(super) theta_u: Vec<f64>,
    pub(super) q_kept: Vec<f64>,
    pub(super) s_ddot: Vec<f64>,
    pub(super) early: Vec<f64>,
}

/// The kept span's turn along a line whose raw metric tangents are
/// `s_dot`, `k_dot` and `s_ddot` (`d × d`), at the base walk's V, U, M
/// and K: U̇ = V_n Θ′ into `u_dot` and Ü = V_n Ẍ into `u_ddot` (`d × m`
/// each), E, Θ and Θ′ through `e`, `theta` and `theta_u`, over the four
/// `d²` tiles `t`.
#[expect(
    clippy::too_many_arguments,
    reason = "span_turn's and span_turn_second's, the base walk's M and K beside them"
)]
#[track_caller]
pub(super) fn turn<H, T>(
    gpu: &GpuResources,
    class: Class,
    host: &mut Option<H>,
    (s_dot, k_dot, s_ddot): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (v, u, mb, k0): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    sigma: &[f64],
    [t0, t1, t2, t3]: [&mut T; 4],
    (e, theta, theta_u): (&mut T, &mut T, &mut T),
    (u_dot, u_ddot): (&mut T, &mut T),
) -> Result<Turned>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    T: DeviceSliceMut<f64>,
{
    let d = sigma.len();
    let m = DeviceSlice::len(&u) / d;
    let nd = d - m;
    let (di, mi, ndi) = (
        dispatch(class, d)?,
        dispatch(class, m)?,
        dispatch(class, nd)?,
    );
    let (sp, theta_u_host) = span_turn(
        gpu,
        class,
        host,
        (&s_dot, v, u),
        sigma,
        (&mut *t0, &mut *t1),
        (&mut *e, &mut *theta, &mut *theta_u, &mut *u_dot),
    )?;
    let (e_d, theta_d) = (part(&*e, 0, d * d), part(&*theta, 0, nd * m));
    span_turn_second(
        gpu,
        class,
        host,
        &Frame {
            sp: &sp,
            s_ddot: &s_ddot,
            v,
            u,
            e: e_d,
            theta: theta_d,
        },
        [&mut *t0, &mut *t1],
        &mut *t2,
        &mut *t3,
    )?;
    // Ü = V_n Ẍ.
    let v_n = part(&v, 0, d * nd);
    gpu.gemm(
        OP_N, OP_N, di, mi, ndi, 1.0, &v_n, di, &*t2, ndi, 0.0, u_ddot, di,
    )?;
    let e_host = with_read(gpu, host, &e_d, <[f64]>::to_vec)?;
    let theta_host = with_read(gpu, host, &theta_d, <[f64]>::to_vec)?;
    let q_kept = with_read(gpu, host, &part(&*t3, d * nd, d * m), <[f64]>::to_vec)?;
    let s_ddot_host = with_read(gpu, host, &s_ddot, <[f64]>::to_vec)?;
    // Vᵀ (K̇ U + K U̇)(M + Mᵀ).
    gpu.gemm(OP_N, OP_N, di, mi, di, 1.0, &k_dot, di, &u, di, 0.0, t0, di)?;
    gpu.gemm(
        OP_N, OP_N, di, mi, di, 1.0, &k0, di, &*u_dot, di, 1.0, t0, di,
    )?;
    gpu.gemm(OP_T, OP_N, di, mi, di, 1.0, &v, di, &*t0, di, 0.0, t1, di)?;
    gpu.geam(OP_N, OP_T, mi, mi, 1.0, &mb, mi, 1.0, &mb, mi, t2, mi)?;
    gpu.gemm(OP_N, OP_N, di, mi, mi, 1.0, &*t1, di, &*t2, mi, 0.0, t3, di)?;
    let early = with_read(gpu, host, &part(&*t3, 0, d * m), <[f64]>::to_vec)?;
    Ok(Turned {
        sp,
        e: e_host,
        theta: theta_host,
        theta_u: theta_u_host,
        q_kept,
        s_ddot: s_ddot_host,
        early,
    })
}

/// One metric's sandwich by U along the line: `A′₁ = Uᵀ Ȧ U` and `A′₂ =
/// Uᵀ Ä U` into `to`'s two, `m × m`, from the raw base `a0`, Ȧ and Ä
/// (`d × d`), and with U turning (`moving`, U̇ and Ü) their shares `U̇ᵀ A
/// U + Uᵀ A U̇` onto A′₁ and `2 (U̇ᵀ Ȧ U + Uᵀ Ȧ U̇) + 2 U̇ᵀ A U̇ + Üᵀ A U +
/// Uᵀ A Ü` onto A′₂ (A symmetric), through the four `d × m` tiles `t`.
#[expect(clippy::type_complexity, reason = "U and, turning, U̇ and Ü")]
#[track_caller]
pub(super) fn sandwich<T: DeviceSliceMut<f64>>(
    gpu: &GpuResources,
    (di, mi): (i32, i32),
    (u, moving): (Part<'_, f64>, Option<(Part<'_, f64>, Part<'_, f64>)>),
    (a0, a1, a2): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    [p, q, r, w]: [&mut T; 4],
    (to1, to2): (&mut T, &mut T),
) -> Status {
    gpu.gemm(OP_N, OP_N, di, mi, di, 1.0, &a1, di, &u, di, 0.0, p, di)?;
    gpu.gemm(OP_T, OP_N, mi, mi, di, 1.0, &u, di, &*p, di, 0.0, to1, mi)?;
    gpu.gemm(OP_N, OP_N, di, mi, di, 1.0, &a2, di, &u, di, 0.0, w, di)?;
    gpu.gemm(OP_T, OP_N, mi, mi, di, 1.0, &u, di, &*w, di, 0.0, to2, mi)?;
    let Some((u_dot, u_ddot)) = moving else {
        return Ok(());
    };
    gpu.gemm(OP_N, OP_N, di, mi, di, 1.0, &a0, di, &u, di, 0.0, q, di)?;
    gpu.gemm(OP_N, OP_N, di, mi, di, 1.0, &a0, di, &u_dot, di, 0.0, r, di)?;
    // Each pair `c (Lᵀ X + Xᵀ L)`, and U̇ᵀ A U̇ once, symmetric itself.
    for (c, left, right, second, both) in [
        (1.0, &u_dot, &*q, false, true),
        (2.0, &u_dot, &*p, true, true),
        (1.0, &u_ddot, &*q, true, true),
        (2.0, &u_dot, &*r, true, false),
    ] {
        let to = if second { &mut *to2 } else { &mut *to1 };
        gpu.gemm(OP_T, OP_N, mi, mi, di, c, left, di, right, di, 1.0, to, mi)?;
        if both {
            gpu.gemm(OP_T, OP_N, mi, mi, di, c, right, di, left, di, 1.0, to, mi)?;
        }
    }
    Ok(())
}

/// A leak walk's rows at U = V (the module's "The kept span"): its `ȳ`
/// zero and nothing read on the host; of the rows' leak `Vᵀ b` (`d` a
/// row), the ket's and each bra's, it adds `c Σ_rows (Vᵀ b) ȳᵀ` onto each
/// sink's `d × m` on the device, ȳ the sink's two, the ket's rows laid as
/// the base walk's `y_bar` and the bras' as its `ys_bar`, `d` rows at a
/// time through `tile`. `dims` is `(d, m, count)`.
#[expect(
    clippy::type_complexity,
    reason = "each sink's ȳ, the ket's and the bras'"
)]
pub(super) struct Leak<'r, V, T> {
    pub(super) class: Class,
    pub(super) dims: (usize, usize, usize),
    pub(super) sinks: [Option<(f64, (&'r [f64], &'r [f64]), &'r mut V)>; 2],
    pub(super) tile: &'r mut T,
}

impl<H, V, T> Rows<H> for Leak<'_, V, T>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    V: DeviceSliceMut<f64>,
    T: DeviceSliceMut<f64>,
{
    fn bars(&mut self, _: Range<usize>, y_bar: &mut [f64], ys_bar: &mut [f64]) {
        y_bar.fill(0.0);
        ys_bar.fill(0.0);
    }

    fn read(&mut self, _: Range<usize>, _: &[f64], _: &[f64], _: &[f64]) {}

    fn on_device(
        &mut self,
        gpu: &GpuResources,
        host: &mut Option<H>,
        ts: Range<usize>,
        (y, ys): (Part<'_, f64>, Part<'_, f64>),
    ) -> Status {
        let (d, m, count) = self.dims;
        let nb = ts.len();
        let (di, mi) = (dispatch(self.class, d)?, dispatch(self.class, m)?);
        for (c, (ket, theirs), to) in self.sinks.iter_mut().flatten() {
            for (bar, leak) in [(*ket, &y), (*theirs, &ys)] {
                let rows = DeviceSlice::len(leak) / d;
                for r0 in (0..rows).step_by(d) {
                    let r1 = (r0 + d).min(rows);
                    let n = dispatch(self.class, r1 - r0)?;
                    let mut at_tile = fb_core_gpu::device::part_mut(self.tile, 0, m * (r1 - r0));
                    put_with(gpu, host, &mut at_tile, |x| {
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
                        *c,
                        &part(leak, d * r0, d * (r1 - r0)),
                        di,
                        &*self.tile,
                        mi,
                        1.0,
                        *to,
                        di,
                    )?;
                }
            }
        }
        Ok(())
    }
}
