//! Runs the uniform product's fixed walks along its line, in order: the
//! stages of [`uniform_class_hvp`](super::uniform_class_hvp) after its
//! refusals, its carve and the base's uploads.

use std::ops::{Deref, DerefMut, Range};

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSliceMut, OP_N, OP_T, Part, PartMut, part, part_mut,
    split_at_mut,
};

use super::tangent::{Primed, Sums};
use super::{Carved, Ends, Line};
use crate::class::n1;
use crate::class_solve::dispatch;
use crate::inputs::EnergyInputs;
use crate::integrals::MoBlocks;
use crate::nevpt2::pc::{frame, stack};
use crate::nevpt2::pc_adjoint::{Pooled, uniform_walk};
use crate::nevpt2::pc_hvp::algebra::{add, norm, put, with_read};
use crate::nevpt2::pc_hvp::energy::{Rotation, laid};
use crate::nevpt2::pc_hvp::span::{FAR, Span, span_bar_dot, span_turn};
use crate::nevpt2::pc_hvp::uniform_slabs::{Unheld, lend};
use crate::nevpt2::sc_hvp::{LINE, moved, shift};

/// An evaluation along the line: whether it is a rung's, its step and the
/// weight of what is read there.
#[derive(Clone, Copy)]
struct Point {
    rung: bool,
    t: f64,
    c: f64,
}

/// The inputs shifted to a point of the line, h there, and the weight of
/// what is read there.
struct Shifted<'r, 'h> {
    at_blocks: &'r MoBlocks<Part<'h, f64>>,
    refs: &'r [&'r EnergyInputs<'h>],
    h_t: &'r [f64],
    c: f64,
}

impl<X: DeviceSlice<f64>, Y: DeviceSlice<f64>, B: Deref<Target = [f64]>> Line<'_, '_, X, Y, B> {
    /// The fixed walks at the rungs' step `s` and the metric's `s_m`, in
    /// order: the rungs' and the polarization's points, the kept span's
    /// probe where the rotation is taken, the multipliers' tangent's, U's
    /// two and the span bar's.
    #[track_caller]
    pub(super) fn walks<H, I>(
        &self,
        s: f64,
        s_m: f64,
        cv: &mut Carved<'_>,
        io: &mut Ends<'_, '_, impl DeviceSliceMut<f64>, H, I, impl DeviceSliceMut<i32>>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (g, n) = (self.g, self.n);
        // The six rungs' fixed walks at their shares of the base multipliers,
        // each reading ẏ's share, then the stack's five-point polarization:
        // S h′ makes A of degree three along a line that moves h.
        let mut y_dot = lend(g.pool, "ẏ", n.rows_len)?;
        self.rungs(s, s_m, cv, &mut y_dot, io)?;
        // The kept span's rotation, where it is taken (the module's "The kept
        // span's rotation", over the stack): Θ from Ṡ symmetrized, `Vᵀ A U`
        // over the base stack's A, and the rows' leak by one walk at U = V,
        // its share of every root's ẏ and its `Σ_rows (Vᵀ b) ȳᵀ` onto `Vᵀ Ū`.
        let span = if g.rotation == Rotation::In && n.m < n.big {
            let (sp, theta_host) = self.span_frame(cv, io)?;
            self.leak_walk(&theta_host, cv, &mut y_dot, io)?;
            Some(sp)
        } else {
            None
        };
        self.primed(span.as_ref(), cv)?;

        // The frame's turn V̇ = V Ω moves every root's rows, `ẏ′_K += Σ_L
        // Ω_LK y′_L`.
        self.turn
            .turn_rows(1.0, &g.base.y, &mut y_dot, n.sh * n.total * n.m);

        // The multipliers' tangent through the stack's own factorization, a
        // pair-closed batch of tuples at a time: every ket's a and w, their
        // Ȧ products on the device, then ȧ, ẇ and every root's ȳ̇, Ṁ, Ṁ_Δ,
        // the orbital energies' bars and H̄′'s.
        let sums = self.tangent(
            &y_dot,
            Primed {
                s_prime: &cv.s_prime,
                k_prime: &cv.k_prime,
                m_dot: &mut cv.m_dot,
                m_delta_dot: &mut cv.m_delta_dot,
            },
            &mut cv.work,
            &mut *io.host,
        )?;
        drop(y_dot);
        self.tangent_walk(sums, cv, io)?;
        let Some(sp) = span else {
            return Ok(());
        };
        let u_dot = self.u_walks(cv, io)?;
        self.span_bar(&sp, u_dot, cv, io)
    }

    /// The six rungs' fixed walks and the five-point polarization's four
    /// stacks, a point of the line at a time.
    #[track_caller]
    fn rungs<H, I>(
        &self,
        s: f64,
        s_m: f64,
        cv: &mut Carved<'_>,
        y_dot: &mut [f64],
        io: &mut Ends<'_, '_, impl DeviceSliceMut<f64>, H, I, impl DeviceSliceMut<i32>>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let mut evaluations: Vec<(f64, Option<f64>)> = Vec::new();
        for (k, w) in LINE {
            for sign in [1.0, -1.0] {
                evaluations.push((sign * k * s, Some(sign * w / (2.0 * k * s))));
            }
        }
        for (t, c) in [(1.0, 8.0), (-1.0, -8.0), (2.0, -1.0), (-2.0, 1.0)] {
            evaluations.push((t * s_m, Some(c / (12.0 * s_m))));
        }
        for (at, &(t, c)) in evaluations.iter().enumerate() {
            let c = c.unwrap_or(0.0);
            let rung = at < 2 * LINE.len();
            self.evaluation(Point { rung, t, c }, cv, y_dot, io)?;
        }
        Ok(())
    }

    /// One point of the line: every pair's inputs shifted there, then a
    /// rung's fixed walk or a polarization point's stack.
    #[expect(
        clippy::disallowed_macros,
        reason = "the shifted pairs' inputs, n² of them"
    )]
    #[track_caller]
    fn evaluation<H, I>(
        &self,
        at: Point,
        cv: &mut Carved<'_>,
        y_dot: &mut [f64],
        io: &mut Ends<'_, '_, impl DeviceSliceMut<f64>, H, I, impl DeviceSliceMut<i32>>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (g, n) = (self.g, self.n);
        let (gpu, blocks, pairs, t) = (g.gpu, g.blocks, g.pairs, at.t);
        let (lens, entry_lens, entry_len) = (n.lens, n.entry_lens, n.entry_len);
        let alongs: Vec<[((&MoBlocks<_>, &EnergyInputs<'_>), f64); 1]> = g
            .dot_pairs
            .iter()
            .map(|&x| [((g.dot_blocks, x), 1.0)])
            .collect();
        let e_core = moved(pairs[0].e_core, &alongs[0], t, |x| x.e_core);
        let e_virt = moved(pairs[0].e_virt, &alongs[0], t, |x| x.e_virt);
        let h_t: Vec<f64> = g.h.iter().zip(g.h_dot).map(|(x, y)| x + t * y).collect();
        let (mut first, mut others) = split_at_mut(&mut cv.held, n.ket_len);
        for (k, (&pair, along)) in pairs.iter().zip(&alongs).enumerate().skip(1) {
            let mut to = part_mut(&mut others, (k - 1) * entry_len, entry_len);
            shift(
                gpu,
                &entry_lens,
                (blocks, pair),
                along,
                t,
                &mut to,
                (&e_core, &e_virt),
            )?;
        }
        let (p0, at_blocks) = shift(
            gpu,
            &lens,
            (blocks, pairs[0]),
            &alongs[0],
            t,
            &mut first,
            (&e_core, &e_virt),
        )?;
        let others: &PartMut<'_, f64> = &others;
        let mut at_pairs = vec![p0];
        at_pairs.extend(pairs.iter().enumerate().skip(1).map(|(k, &pair)| {
            laid(
                (others, (k - 1) * entry_len),
                &entry_lens,
                pair,
                (&e_core, &e_virt),
            )
        }));
        let refs: Vec<&EnergyInputs<'_>> = at_pairs.iter().collect();
        let shifted = Shifted {
            at_blocks: &at_blocks,
            refs: &refs,
            h_t: &h_t,
            c: at.c,
        };
        if at.rung {
            self.rung_walk(&shifted, y_dot, &mut cv.work, io)
        } else {
            let onto = [&mut cv.s_dot, &mut cv.a_dot];
            self.stack_point(&shifted, &mut cv.work, onto, io)
        }
    }

    /// A rung's fixed walk at the shifted inputs, at its share of the base
    /// multipliers, what it read added onto `y_dot`.
    #[track_caller]
    fn rung_walk<H, I>(
        &self,
        at: &Shifted<'_, '_>,
        y_dot: &mut [f64],
        work: &mut PartMut<'_, f64>,
        io: &mut Ends<'_, '_, impl DeviceSliceMut<f64>, H, I, impl DeviceSliceMut<i32>>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let g = self.g;
        let c = at.c;
        let rung_held = self.lends.at_base(c)?;
        // The rung's frame V_t is the base's turned by R = Vᵀ V_t: its
        // ȳ is the base's turned into it, and what it read is turned
        // back, so the walk is the one at the base's frame.
        let r_t = self.turn.to(at.h_t);
        let mut rows_of = |ts: Range<usize>, y: &[f64], y_bar: &mut [f64]| {
            self.lends.rung_rows(&r_t, c, y_dot, ts, y, y_bar);
        };
        uniform_walk(
            g.gpu,
            g.class,
            g.counts,
            at.at_blocks,
            at.refs,
            (at.h_t, g.w_bar),
            (g.batch, g.floor),
            (Some(&rung_held), Some(&mut rows_of)),
            false,
            &mut *io.bars,
            &mut *io.h_bar,
            (&mut *io.lambda, io.frozen),
            (&mut *io.host, &mut *io.host_info),
            work,
            &mut *io.info,
        )?;
        Ok(())
    }

    /// A polarization point's stack at the shifted inputs, its S and A
    /// added at the point's weight onto Ṡ and Ȧ (`onto`).
    #[track_caller]
    fn stack_point<H, I>(
        &self,
        at: &Shifted<'_, '_>,
        work: &mut PartMut<'_, f64>,
        onto: [&mut PartMut<'_, f64>; 2],
        io: &mut Ends<'_, '_, impl DeviceSliceMut<f64>, H, I, impl DeviceSliceMut<i32>>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let g = self.g;
        let (gpu, class, counts, what) = (g.gpu, g.class, g.counts, &g.what);
        let (roots, big, c) = (self.n.roots, self.n.big, at.c);
        let big2 = big * big;
        let [s_dot, a_dot] = onto;
        let n1 = n1(class, counts.act);
        let (hc, _, v) = frame(at.h_t, roots);
        let (mut sb, mut rest) = split_at_mut(work, big2);
        let (mut ab, mut rest) = split_at_mut(&mut rest, big2);
        let (mut bb, mut rest) = split_at_mut(&mut rest, big2);
        let (mut s1b, mut region) = split_at_mut(&mut rest, roots * big * n1);
        stack(
            gpu,
            class,
            counts,
            at.refs,
            (&hc, &v),
            (&mut sb, &mut ab, &mut bb, &mut s1b),
            &mut region,
            (&mut *io.host, &mut *io.host_info),
        )?;
        // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
        let n = i32::try_from(big2).map_err(|_| {
            Error::config(format!(
                "{what}: a stack of {big2} doubles passes a 32-bit count"
            ))
        })?;
        add(gpu, (c, &sb, n), &self.one, s_dot)?;
        add(gpu, (c, &ab, n), &self.one, a_dot)?;
        Ok(())
    }

    /// The kept span's turn Θ from Ṡ symmetrized, `Vᵀ A U` over a build of
    /// the stack at the base inputs, and Ū's rows' first term; the span and
    /// Θ′ on the host.
    #[track_caller]
    fn span_frame<H, I>(
        &self,
        cv: &mut Carved<'_>,
        io: &mut Ends<'_, '_, impl DeviceSliceMut<f64>, H, I, impl DeviceSliceMut<i32>>,
    ) -> Result<(Span, Vec<f64>)>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (g, n) = (self.g, self.n);
        let (gpu, class, counts, base) = (g.gpu, g.class, g.counts, g.base);
        let (roots, big, m) = (n.roots, n.big, n.m);
        let (bigi, mi, ub) = (self.bigi, self.mi, self.ub);
        let big2 = big * big;
        let host = &mut *io.host;
        put(gpu, host, &mut cv.vb, &base.v)?;
        fb_recipes::symmetrize(
            gpu,
            big,
            (0.5, fb_recipes::Parity::Symmetric),
            &cv.s_dot,
            &mut cv.sym,
        )?;
        let (sp, theta_host) = span_turn(
            gpu,
            class,
            host,
            (&cv.sym, part(&cv.vb, 0, big2), ub),
            &base.sigma,
            (&mut cv.t1, &mut cv.t2),
            (
                &mut cv.e_turn,
                &mut cv.theta,
                &mut cv.theta_u,
                &mut cv.u_dot,
            ),
        )?;
        {
            let n1 = n1(class, counts.act);
            let (hc, _, v) = frame(g.h, roots);
            let (mut sb, mut rest) = split_at_mut(&mut cv.work, big2);
            let (mut ab, mut rest) = split_at_mut(&mut rest, big2);
            let (mut bb, mut rest) = split_at_mut(&mut rest, big2);
            let (mut s1b, mut region) = split_at_mut(&mut rest, roots * big * n1);
            stack(
                gpu,
                class,
                counts,
                g.pairs,
                (&hc, &v),
                (&mut sb, &mut ab, &mut bb, &mut s1b),
                &mut region,
                (&mut *host, &mut *io.host_info),
            )?;
            // A U, A symmetrized as the pencil read it, then Vᵀ A U.
            gpu.gemm(
                OP_N, OP_N, bigi, mi, bigi, 0.5, &ab, bigi, &ub, bigi, 0.0, &mut cv.t1, bigi,
            )?;
            gpu.gemm(
                OP_T, OP_N, bigi, mi, bigi, 0.5, &ab, bigi, &ub, bigi, 1.0, &mut cv.t1, bigi,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                bigi,
                mi,
                bigi,
                1.0,
                &cv.vb,
                bigi,
                &cv.t1,
                bigi,
                0.0,
                &mut cv.avu,
                bigi,
            )?;
        }
        // Ū's rows' first term, `Vᵀ A U (M + Mᵀ)`.
        put(gpu, host, &mut cv.t2, &base.m)?;
        fb_recipes::symmetrize(
            gpu,
            m,
            (1.0, fb_recipes::Parity::Symmetric),
            &cv.t2,
            &mut cv.t1,
        )?;
        gpu.gemm(
            OP_N,
            OP_N,
            bigi,
            mi,
            mi,
            1.0,
            &cv.avu,
            bigi,
            &cv.t1,
            mi,
            0.0,
            &mut cv.vu_bar,
            bigi,
        )?;
        Ok((sp, theta_host))
    }

    /// The probe's walk at U = V, which reads every row's leak `Vᵀ b`,
    /// `big` a row: its share of every root's ẏ, and its `Σ_rows (Vᵀ b)
    /// ȳᵀ` onto `Vᵀ Ū`.
    #[expect(
        clippy::disallowed_macros,
        reason = "ω of a set with nothing held, the stack's dimension"
    )]
    #[track_caller]
    fn leak_walk<H, I>(
        &self,
        theta_host: &[f64],
        cv: &mut Carved<'_>,
        y_dot: &mut [f64],
        io: &mut Ends<'_, '_, impl DeviceSliceMut<f64>, H, I, impl DeviceSliceMut<i32>>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (g, n) = (self.g, self.n);
        let (gpu, class, base) = (g.gpu, g.class, g.base);
        let (big, m) = (n.big, n.m);
        let big2 = big * big;
        let mut leak = lend(g.pool, "the leak's Vᵀ Ū", big * m)?;
        let mut rows_of = |ts: Range<usize>, y: &[f64], y_bar: &mut [f64]| {
            self.lends
                .leak_rows(theta_host, y_dot, &mut leak, ts, y, y_bar);
        };
        let mut probe = self.lends.none_held(Unheld {
            u: big2,
            v: 0,
            m: big2,
            lambda: vec![FAR; big],
            sigma: Vec::new(),
        })?;
        probe.u.copy_from_slice(&base.v);
        uniform_walk(
            gpu,
            class,
            g.counts,
            g.blocks,
            g.pairs,
            (g.h, g.w_bar),
            (g.batch, g.floor),
            (Some(&probe), Some(&mut rows_of)),
            false,
            &mut *io.bars,
            &mut *io.h_bar,
            (&mut *io.lambda, io.frozen),
            (&mut *io.host, &mut *io.host_info),
            &mut cv.work,
            &mut *io.info,
        )?;
        put(gpu, io.host, &mut cv.t1, &leak)?;
        let n = dispatch(class, big * m)?;
        add(gpu, (1.0, &cv.t1, n), &self.one, &mut cv.vu_bar)?;
        Ok(())
    }

    /// Ṡ′ = Uᵀ Ṡ U and K̇′ = Uᵀ Ȧ U, each symmetrized as the pencil read
    /// it, and the span's `X + Xᵀ` onto K̇′ where the rotation is taken.
    #[track_caller]
    fn primed(&self, span: Option<&Span>, cv: &mut Carved<'_>) -> Status {
        let (gpu, class) = (self.g.gpu, self.g.class);
        let (big, m) = (self.n.big, self.n.m);
        let (bigi, mi, ub) = (self.bigi, self.mi, self.ub);
        for (dot, to) in [(&cv.s_dot, &mut cv.s_prime), (&cv.a_dot, &mut cv.k_prime)] {
            fb_recipes::symmetrize(
                gpu,
                big,
                (0.5, fb_recipes::Parity::Symmetric),
                dot,
                &mut cv.sym,
            )?;
            let mut z = part_mut(&mut cv.work, 0, big * m);
            gpu.gemm(
                OP_N, OP_N, bigi, mi, bigi, 1.0, &cv.sym, bigi, &ub, bigi, 0.0, &mut z, bigi,
            )?;
            gpu.gemm(
                OP_T, OP_N, mi, mi, bigi, 1.0, &ub, bigi, &z, bigi, 0.0, to, mi,
            )?;
        }
        if let Some(sp) = span {
            // X + Xᵀ, X = Θ′ᵀ V_nᵀ A U, onto K̇′ (Ṡ′ has none: V_nᵀ S U = 0).
            let ndi = dispatch(class, sp.nd)?;
            gpu.gemm(
                OP_T,
                OP_N,
                mi,
                mi,
                ndi,
                1.0,
                &cv.theta_u,
                ndi,
                &cv.avu,
                bigi,
                1.0,
                &mut cv.k_prime,
                mi,
            )?;
            gpu.gemm(
                OP_T,
                OP_N,
                mi,
                mi,
                ndi,
                1.0,
                &cv.avu,
                bigi,
                &cv.theta_u,
                ndi,
                1.0,
                &mut cv.k_prime,
                mi,
            )?;
        }
        Ok(())
    }

    /// The one fixed walk at the base inputs and the multipliers' tangent,
    /// and the frame's turn at fixed multipliers.
    ///
    /// The walk at V R is the walk at V with ȳ turned by R and H̄′ by
    /// R · Rᵀ, so V̇ = V Ω's share is Ω ȳ and `Ω H̄′ + H̄′ Ωᵀ`.
    #[track_caller]
    fn tangent_walk<H, I>(
        &self,
        sums: Sums,
        cv: &mut Carved<'_>,
        io: &mut Ends<'_, '_, impl DeviceSliceMut<f64>, H, I, impl DeviceSliceMut<i32>>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (g, n, turn) = (self.g, self.n, self.turn);
        let (gpu, base, m) = (g.gpu, g.base, n.m);
        let Sums {
            mut y_bar_dot,
            core_dot,
            virt_dot,
            mut h_frame_dot,
        } = sums;
        turn.turn_rows(-1.0, &base.y_bar, &mut y_bar_dot, n.sh * n.total * m);
        turn.turn_frame(&base.h_frame, &mut h_frame_dot);
        let mut tangent = self.lends.at_base(0.0)?;
        with_read(gpu, io.host, &part(&cv.m_dot, 0, m * m), |x| {
            tangent.m.copy_from_slice(x);
        })?;
        with_read(gpu, io.host, &part(&cv.m_delta_dot, 0, m * m), |x| {
            tangent.m_delta.copy_from_slice(x);
        })?;
        tangent.y_bar = y_bar_dot;
        tangent.core_bar = core_dot;
        tangent.virt_bar = virt_dot;
        tangent.h_frame = h_frame_dot;
        uniform_walk(
            gpu,
            g.class,
            g.counts,
            g.blocks,
            g.pairs,
            (g.h, g.w_bar),
            (g.batch, g.floor),
            (Some(&tangent), None),
            false,
            &mut *io.bars,
            &mut *io.h_bar,
            (&mut *io.lambda, io.frozen),
            (&mut *io.host, &mut *io.host_info),
            &mut cv.work,
            &mut *io.info,
        )?;
        Ok(())
    }

    /// U's tangent: the bars at the base multipliers are quadratic in U,
    /// so the symmetric difference along U̇ is exact; U̇ on the host, still
    /// lent.
    #[track_caller]
    fn u_walks<H, I>(
        &self,
        cv: &mut Carved<'_>,
        io: &mut Ends<'_, '_, impl DeviceSliceMut<f64>, H, I, impl DeviceSliceMut<i32>>,
    ) -> Result<Pooled>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (g, n) = (self.g, self.n);
        let (gpu, base) = (g.gpu, g.base);
        let (big, m) = (n.big, n.m);
        let mut u_dot_host = lend(g.pool, "U̇", big * m)?;
        with_read(gpu, io.host, &part(&cv.u_dot, 0, big * m), |x| {
            u_dot_host.copy_from_slice(x);
        })?;
        let u_dot = u_dot_host;
        let dot_norm = norm(&u_dot);
        if dot_norm > 0.0 {
            let step = (norm(&base.u) / dot_norm).log2().round().exp2();
            for sign in [1.0, -1.0] {
                let c = sign / (2.0 * step);
                let mut at = self.lends.at_base(c)?;
                for (to, y) in at.u.iter_mut().zip(&*u_dot) {
                    *to += sign * step * y;
                }
                let mut rows_of = |ts: Range<usize>, _: &[f64], y_bar: &mut [f64]| {
                    self.lends.scaled_rows(c, ts, y_bar);
                };
                uniform_walk(
                    gpu,
                    g.class,
                    g.counts,
                    g.blocks,
                    g.pairs,
                    (g.h, g.w_bar),
                    (g.batch, g.floor),
                    (Some(&at), Some(&mut rows_of)),
                    false,
                    &mut *io.bars,
                    &mut *io.h_bar,
                    (&mut *io.lambda, io.frozen),
                    (&mut *io.host, &mut *io.host_info),
                    &mut cv.work,
                    &mut *io.info,
                )?;
            }
        }
        Ok(u_dot)
    }

    /// The span bar's derivative in V and σ at fixed R = Ū Uᵀ, from Ū's
    /// rows `Vᵀ Ū = Vᵀ A U (M + Mᵀ) + Σ_rows (Vᵀ b) ȳᵀ` over every root's
    /// rows, onto S̄ as U M_Δ Uᵀ of a walk at U = 1 with nothing else held;
    /// `u_dot` goes back to its pool before that walk's set is lent.
    #[expect(
        clippy::disallowed_macros,
        reason = "ω of a set with nothing held, the stack's dimension"
    )]
    #[track_caller]
    fn span_bar<H, I>(
        &self,
        sp: &Span,
        u_dot: Pooled,
        cv: &mut Carved<'_>,
        io: &mut Ends<'_, '_, impl DeviceSliceMut<f64>, H, I, impl DeviceSliceMut<i32>>,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let (g, n) = (self.g, self.n);
        let (gpu, class) = (g.gpu, g.class);
        let (big, m) = (n.big, n.m);
        let big2 = big * big;
        span_bar_dot(
            gpu,
            class,
            io.host,
            sp,
            (part(&cv.vb, 0, big2), self.ub, part(&cv.vu_bar, 0, big * m)),
            (part(&cv.e_turn, 0, big2), part(&cv.theta, 0, sp.nd * m)),
            [
                &mut cv.s_dot,
                &mut cv.a_dot,
                &mut cv.sym,
                &mut cv.m_dot,
                &mut cv.t1,
                &mut cv.t2,
            ],
            &mut cv.m_delta_dot,
        )?;
        drop(u_dot);
        let mut inject = self.lends.none_held(Unheld {
            u: big2,
            v: 0,
            m: big2,
            lambda: vec![FAR; big],
            sigma: Vec::new(),
        })?;
        inject.u.iter_mut().step_by(big + 1).for_each(|x| *x = 1.0);
        with_read(gpu, io.host, &cv.m_delta_dot, |x| {
            inject.m_delta.copy_from_slice(x);
        })?;
        uniform_walk(
            gpu,
            class,
            g.counts,
            g.blocks,
            g.pairs,
            (g.h, g.w_bar),
            (g.batch, g.floor),
            (
                Some(&inject),
                Some(&mut |_, _, y_bar: &mut [f64]| y_bar.fill(0.0)),
            ),
            false,
            &mut *io.bars,
            &mut *io.h_bar,
            (&mut *io.lambda, io.frozen),
            (&mut *io.host, &mut *io.host_info),
            &mut cv.work,
            &mut *io.info,
        )?;
        Ok(())
    }
}
