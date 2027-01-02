//! Runs the product's fixed walks along one line, in order: the stages of
//! [`class_couplings_hvp_at`](super::class_couplings_hvp_at) after its
//! refusals and its carve.

use std::ops::DerefMut;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSlice, HostSliceMut, OP_N, OP_T, part, part_mut, split_at_mut,
};

use super::{Carved, Ends, Line};
use crate::class_solve::dispatch;
use crate::inputs::EnergyInputs;
use crate::integrals::MoBlocks;
use crate::nevpt2::pc_adjoint::{Held, HeldField, class_matrices, couplings_walk};
use crate::nevpt2::pc_hvp::algebra::{add, at_base, norm, put_with, scale, with_read};
use crate::nevpt2::pc_hvp::energy::{Rotation, laid};
use crate::nevpt2::pc_hvp::multipliers::{Solved, multipliers_tangent};
use crate::nevpt2::pc_hvp::rows::{Mults, Probe, Scaled, Tangent, rows_len};
use crate::nevpt2::pc_hvp::span::{FAR, Span, span_bar_dot, span_turn};
use crate::nevpt2::sc_hvp::{LINE, metric_step, moved, shift};

impl<X: DeviceSlice<f64>, Y: DeviceSlice<f64>, B: HeldField> Line<'_, '_, X, Y, B> {
    /// The fixed walks at the step `s`, in order: the rungs', the kept
    /// span's probe where `rotation` takes it, the multipliers' tangent's,
    /// U's two and the span bar's.
    ///
    /// The rows the walks carry from one to the next (the module's "What it
    /// holds"): ẏ of the ket's rows, then of each bra's, then Δ̇, on a slab of
    /// the pool the base walk's report is held on, ġ taking ẏ's place once
    /// the multipliers' tangent forms it.
    #[expect(
        clippy::disallowed_macros,
        reason = "the rows of a base walk held on no pool, a double a tuple and mode"
    )]
    #[track_caller]
    pub(super) fn walks<H, I>(
        &self,
        s: f64,
        rotation: Rotation,
        cv: &mut Carved<'_>,
        io: &mut Ends<
            '_,
            '_,
            impl DeviceSliceMut<f64>,
            impl DeviceSliceMut<f64>,
            H,
            I,
            impl DeviceSliceMut<i32>,
        >,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let g = self.g;
        let (class, counts, bras, base) = (g.class, g.counts, g.bras, g.base);
        let n = self.n;
        let (d, m) = (n.d, n.m);
        let need = rows_len(class, counts, bras.len(), m);
        let mut lent = base.u.lend(need)?;
        let mut unpooled;
        let slab: &mut [f64] = if let Some(x) = lent.as_deref_mut() {
            x
        } else {
            unpooled = vec![0.0; need];
            &mut unpooled
        };
        slab.fill(0.0);
        self.rungs(s, cv, slab, io)?;
        self.polarization(cv, io)?;
        let span = if rotation == Rotation::In && m < d {
            Some(self.span_probe(cv, slab, io)?)
        } else {
            None
        };
        self.sandwich(span.as_ref(), cv)?;
        self.tangent_walk(cv, slab, io)?;
        // The rows are spent: the slab goes back to its pool.
        drop(lent);
        let Some(sp) = span else {
            return Ok(());
        };
        self.u_tangent(cv, io)?;
        self.span_bar(&sp, cv, io)
    }

    /// The six fixed walks at the shifted inputs, each at its rung's share
    /// of the base multipliers, and the rungs' y and Δ, after Ṡ and K̇ are
    /// zeroed.
    #[track_caller]
    fn rungs<H, I>(
        &self,
        s: f64,
        cv: &mut Carved<'_>,
        slab: &mut [f64],
        io: &mut Ends<
            '_,
            '_,
            impl DeviceSliceMut<f64>,
            impl DeviceSliceMut<f64>,
            H,
            I,
            impl DeviceSliceMut<i32>,
        >,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let d2 = self.n.d * self.n.d;
        let on = self.g.gpu.stream();
        let (mut s_dot, mut rest) = split_at_mut(&mut cv.tiles, d2);
        let (mut k_dot, _) = split_at_mut(&mut rest, d2);
        on.zero(&mut s_dot)?;
        on.zero(&mut k_dot)?;
        for (k, w) in LINE {
            for sign in [1.0, -1.0] {
                let t = sign * k * s;
                let c = sign * w / (2.0 * k * s);
                self.rung(t, c, cv, slab, io)?;
            }
        }
        Ok(())
    }

    /// One rung's fixed walk: the inputs shifted by `t` along the line, the
    /// base multipliers at `c`, what it read added at `c` onto `slab`.
    #[track_caller]
    fn rung<H, I>(
        &self,
        t: f64,
        c: f64,
        cv: &mut Carved<'_>,
        slab: &mut [f64],
        io: &mut Ends<
            '_,
            '_,
            impl DeviceSliceMut<f64>,
            impl DeviceSliceMut<f64>,
            H,
            I,
            impl DeviceSliceMut<i32>,
        >,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let g = self.g;
        let (gpu, class, counts, blocks) = (g.gpu, g.class, g.counts, g.blocks);
        let (inputs, weight, bras, dot_blocks) = (g.inputs, g.weight, g.bras, g.dot_blocks);
        let (dot_bras, batch, base) = (g.dot_bras, g.batch, g.base);
        let n = self.n;
        let (m, count, lens, entry_lens) = (n.m, n.count, n.lens, n.entry_lens);
        let (ket_len, entry_len) = (n.ket_len, n.entry_len);
        let at = self.at;
        let (ub, vb, mb, mdb) = (at.ub, at.vb, at.mb, at.mdb);
        let (mi, weights) = (self.mi, self.weights);
        // The line is the one direction at coefficient one.
        let along = [((self.g.dot_blocks, self.g.dot_inputs), 1.0)];
        scale(gpu, (c, &mb, mi), &mut cv.rm)?;
        scale(gpu, (c, &mdb, mi), &mut cv.rmd)?;
        let rung = at_base(
            base,
            counts,
            (ub, vb),
            (
                part(&cv.rm, 0, m * m),
                part(&cv.rmd, 0, m * m),
                part(&cv.rm, 0, 0),
            ),
        );
        let mut rows_of = Scaled {
            c,
            y_bar: base.y_bar.host(),
            ys_bar: base.ys_bar.host(),
            m,
            count,
            dots: Some(&mut *slab),
        };
        let bra_along: Vec<[((&MoBlocks<_>, &EnergyInputs<'_>), f64); 1]> =
            dot_bras.iter().map(|&d| [((dot_blocks, d), 1.0)]).collect();
        let e_core = moved(inputs.e_core, &along, t, |d| d.e_core);
        let e_virt = moved(inputs.e_virt, &along, t, |d| d.e_virt);
        let bra_e: Vec<(Vec<f64>, Vec<f64>)> = bras
            .iter()
            .zip(&bra_along)
            .map(|(&(b, _), a)| {
                (
                    moved(b.e_core, a, t, |d| d.e_core),
                    moved(b.e_virt, a, t, |d| d.e_virt),
                )
            })
            .collect();
        let (mut ket_held, mut bra_held) = split_at_mut(&mut cv.held, ket_len);
        for (r, (&(b, _), a)) in bras.iter().zip(&bra_along).enumerate() {
            let mut to = part_mut(&mut bra_held, r * entry_len, entry_len);
            shift(
                gpu,
                &entry_lens,
                (blocks, b),
                a,
                t,
                &mut to,
                (&bra_e[r].0, &bra_e[r].1),
            )?;
        }
        let (at_inputs, at_blocks) = shift(
            gpu,
            &lens,
            (blocks, inputs),
            &along,
            t,
            &mut ket_held,
            (&e_core, &e_virt),
        )?;
        let at_bras: Vec<EnergyInputs<'_>> = bras
            .iter()
            .zip(&bra_e)
            .enumerate()
            .map(|(r, (&(b, _), (ec, ev)))| {
                laid((&bra_held, r * entry_len), &entry_lens, b, (ec, ev))
            })
            .collect();
        let at_bras: Vec<(&EnergyInputs<'_>, f64)> =
            at_bras.iter().zip(weights).map(|(b, &w)| (b, w)).collect();
        couplings_walk(
            gpu,
            class,
            counts,
            &at_blocks,
            (&at_inputs, weight),
            &at_bras,
            (batch, 0.0),
            (Some((&rung, None)), Some(&mut rows_of)),
            io.bars,
            io.pair_bars,
            (&mut *io.lambda, io.frozen),
            (None, false),
            (&mut *io.host, &mut *io.host_info),
            &mut cv.work,
            io.info,
        )?;
        Ok(())
    }

    /// Ṡ and K̇ by their central polarization at the metric step (the
    /// module's "Exact by degree").
    ///
    /// S and K are of degree at most two along the line, so one pair of
    /// builds at ± s_m is exact, and s_m the power of two nearest the
    /// smallest ‖x‖ / ‖ẋ‖ over the groups they read keeps the difference's
    /// rounding at the tangent's own scale, where the line's six rungs at an
    /// eighth of it carry about fifteen times that into Ṡ′ = Uᵀ Ṡ U, whose
    /// thin modes amplify it by 1 / kept.
    #[track_caller]
    fn polarization<H, I>(
        &self,
        cv: &mut Carved<'_>,
        io: &mut Ends<
            '_,
            '_,
            impl DeviceSliceMut<f64>,
            impl DeviceSliceMut<f64>,
            H,
            I,
            impl DeviceSliceMut<i32>,
        >,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let g = self.g;
        let (gpu, class, counts, blocks) = (g.gpu, g.class, g.counts, g.blocks);
        let (inputs, dot_blocks, dot_inputs) = (g.inputs, g.dot_blocks, g.dot_inputs);
        let n = self.n;
        let (lens, ket_len) = (n.lens, n.ket_len);
        let one = self.at.one;
        let d2i = self.d2i;
        let d2 = self.n.d * self.n.d;
        // The line is the one direction at coefficient one.
        let along = [((self.g.dot_blocks, self.g.dot_inputs), 1.0)];
        let (mut s_dot, mut rest) = split_at_mut(&mut cv.tiles, d2);
        let (mut k_dot, _) = split_at_mut(&mut rest, d2);
        if let Some(sm) = metric_step(
            gpu,
            (blocks, inputs),
            (dot_blocks, dot_inputs),
            io.host,
            &mut cv.work,
        )? {
            for sign in [1.0, -1.0] {
                let t = sign * sm;
                let c = sign / (2.0 * sm);
                let e_core = moved(inputs.e_core, &along, t, |d| d.e_core);
                let e_virt = moved(inputs.e_virt, &along, t, |d| d.e_virt);
                let (mut ket_held, _) = split_at_mut(&mut cv.held, ket_len);
                let (at_inputs, _) = shift(
                    gpu,
                    &lens,
                    (blocks, inputs),
                    &along,
                    t,
                    &mut ket_held,
                    (&e_core, &e_virt),
                )?;
                class_matrices(
                    gpu,
                    class,
                    counts,
                    &at_inputs,
                    (&mut *io.host, &mut *io.host_info),
                    &mut cv.mats,
                    &mut cv.work,
                )?;
                add(gpu, (c, &part(&cv.mats, 0, d2), d2i), &one, &mut s_dot)?;
                add(gpu, (c, &part(&cv.mats, d2, d2), d2i), &one, &mut k_dot)?;
            }
        }
        Ok(())
    }

    /// The kept span's rotation: Θ from Ṡ before it is sandwiched, `Vᵀ K U`
    /// and Ū's rows' first term, then the rows' leak by [`Self::probe_walk`].
    #[track_caller]
    fn span_probe<H, I>(
        &self,
        cv: &mut Carved<'_>,
        slab: &mut [f64],
        io: &mut Ends<
            '_,
            '_,
            impl DeviceSliceMut<f64>,
            impl DeviceSliceMut<f64>,
            H,
            I,
            impl DeviceSliceMut<i32>,
        >,
    ) -> Result<Span>
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let g = self.g;
        let (gpu, class, base, base_matrices) = (g.gpu, g.class, g.base, g.base_matrices);
        let m = self.n.m;
        let at = self.at;
        let (ub, vb, mb) = (at.ub, at.vb, at.mb);
        let (di, mi) = (self.di, self.mi);
        let d2 = self.n.d * self.n.d;
        let (s_dot, mut rest) = split_at_mut(&mut cv.tiles, d2);
        let (_, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t1, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t2, _) = split_at_mut(&mut rest, d2);
        let (sp, theta_host) = span_turn(
            gpu,
            class,
            io.host,
            (&s_dot, vb, ub),
            &base.sigma,
            (&mut t1, &mut t2),
            (&mut cv.e, &mut cv.theta, &mut cv.theta_u, &mut cv.u_dot),
        )?;
        // Vᵀ K U over the base walk's K.
        let k_base = part(&base_matrices, d2, d2);
        gpu.gemm(
            OP_N, OP_N, di, mi, di, 1.0, &k_base, di, &ub, di, 0.0, &mut t1, di,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            di,
            mi,
            di,
            1.0,
            &vb,
            di,
            &t1,
            di,
            0.0,
            &mut cv.kvu,
            di,
        )?;
        // Ū's rows' first term, `Vᵀ K U (M + Mᵀ)`; the probe adds the
        // leak's, `Σ_rows (Vᵀ b) ȳᵀ`, a batch at a time.
        fb_recipes::symmetrize(gpu, m, (1.0, fb_recipes::Parity::Symmetric), &mb, &mut t1)?;
        gpu.gemm(
            OP_N,
            OP_N,
            di,
            mi,
            mi,
            1.0,
            &cv.kvu,
            di,
            &t1,
            mi,
            0.0,
            &mut cv.vu_bar,
            di,
        )?;
        self.probe_walk(&theta_host, cv, slab, io)?;
        Ok(sp)
    }

    /// The rows' leak V_nᵀ b (the ket's and each bra's) by one walk at U =
    /// V: the span's share of ẏ from Θ′ `theta_host`, and its share of Ū's
    /// rows.
    #[expect(clippy::disallowed_macros, reason = "the probe's ω, d long")]
    #[track_caller]
    fn probe_walk<H, I>(
        &self,
        theta_host: &[f64],
        cv: &mut Carved<'_>,
        slab: &mut [f64],
        io: &mut Ends<
            '_,
            '_,
            impl DeviceSliceMut<f64>,
            impl DeviceSliceMut<f64>,
            H,
            I,
            impl DeviceSliceMut<i32>,
        >,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let g = self.g;
        let (gpu, class, counts, blocks) = (g.gpu, g.class, g.counts, g.blocks);
        let (inputs, weight, bras, batch, base) = (g.inputs, g.weight, g.bras, g.batch, g.base);
        let base_matrices = g.base_matrices;
        let n = self.n;
        let (d, m, count, rows, sh, base_len) = (n.d, n.m, n.count, n.rows, n.sh, n.base_len);
        let vb = self.at.vb;
        let d2 = self.n.d * self.n.d;
        let on = self.g.gpu.stream();
        let nd = d - m;
        let (_, mut rest) = split_at_mut(&mut cv.tiles, d2);
        let (_, mut rest) = split_at_mut(&mut rest, d2);
        let (_, mut rest) = split_at_mut(&mut rest, d2);
        let (mut t2, _) = split_at_mut(&mut rest, d2);
        on.zero(&mut cv.rm)?;
        on.zero(&mut cv.rmd)?;
        let probe = Held {
            lambda: vec![FAR; d],
            ..at_base(
                base,
                counts,
                (vb, vb),
                (
                    part(&cv.rm, 0, d2),
                    part(&cv.rmd, 0, d2),
                    part(&cv.rm, 0, 0),
                ),
            )
        };
        let mut rows_of = Probe {
            class,
            d,
            m,
            count,
            nd,
            theta_u: theta_host,
            dots: &mut *slab,
            theirs: sh * rows,
            y_bar: base.y_bar.host(),
            ys_bar: base.ys_bar.host(),
            vu_bar: &mut cv.vu_bar,
            tile: &mut t2,
        };
        couplings_walk(
            gpu,
            class,
            counts,
            blocks,
            (inputs, weight),
            bras,
            (batch, 0.0),
            (
                Some((&probe, Some(part(&base_matrices, 0, base_len)))),
                Some(&mut rows_of),
            ),
            io.bars,
            io.pair_bars,
            (&mut *io.lambda, io.frozen),
            (None, false),
            (&mut *io.host, &mut *io.host_info),
            &mut cv.work,
            io.info,
        )?;
        Ok(())
    }

    /// Ṡ′ = Uᵀ Ṡ U and K̇′ = Uᵀ K̇ U (U̇ adds nothing to Ṡ′: U̇ᵀ S U = 0),
    /// then the span's share of K̇′ where it is taken.
    #[track_caller]
    fn sandwich(&self, span: Option<&Span>, cv: &mut Carved<'_>) -> Status {
        let g = self.g;
        let (gpu, class) = (g.gpu, g.class);
        let ub = self.at.ub;
        let (di, mi) = (self.di, self.mi);
        let d2 = self.n.d * self.n.d;
        {
            let (s_dot, mut rest) = split_at_mut(&mut cv.tiles, d2);
            let (k_dot, mut rest) = split_at_mut(&mut rest, d2);
            let (_, mut rest) = split_at_mut(&mut rest, d2);
            let (mut t2, _) = split_at_mut(&mut rest, d2);
            for (raw, to) in [(&s_dot, &mut cv.s_prime), (&k_dot, &mut cv.k_prime)] {
                gpu.gemm(
                    OP_N, OP_N, di, mi, di, 1.0, raw, di, &ub, di, 0.0, &mut t2, di,
                )?;
                gpu.gemm(OP_T, OP_N, mi, mi, di, 1.0, &ub, di, &t2, di, 0.0, to, mi)?;
            }
        }
        if let Some(sp) = span {
            // X + Xᵀ, X = Θ′ᵀ V_nᵀ K U, onto K̇′.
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
                &cv.kvu,
                di,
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
                &cv.kvu,
                di,
                &cv.theta_u,
                ndi,
                1.0,
                &mut cv.k_prime,
                mi,
            )?;
        }
        Ok(())
    }

    /// The multipliers' tangent, and one fixed walk at it over the base
    /// walk's matrices.
    ///
    /// Its seven tiles are the walks' own scratch, which no walk holds
    /// between two, a seventh each and two within the host end. A tile of
    /// `d²` would be three of Srsi's tuples at n_act = 3, and a run of
    /// tuples is several round trips. The rungs' walks ran in the same
    /// two, whose least are a walk's `7 d²` and S and K's `2 d²`, so a
    /// tile is never under `d²`.
    #[track_caller]
    fn tangent_walk<H, I>(
        &self,
        cv: &mut Carved<'_>,
        slab: &mut [f64],
        io: &mut Ends<
            '_,
            '_,
            impl DeviceSliceMut<f64>,
            impl DeviceSliceMut<f64>,
            H,
            I,
            impl DeviceSliceMut<i32>,
        >,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let g = self.g;
        let (gpu, class, counts, blocks) = (g.gpu, g.class, g.counts, g.blocks);
        let (inputs, weight, bras, batch, base) = (g.inputs, g.weight, g.bras, g.batch, g.base);
        let base_matrices = g.base_matrices;
        let n = self.n;
        let (m, base_len) = (n.m, n.base_len);
        let at = self.at;
        let (ub, vb) = (at.ub, at.vb);
        let weights = self.weights;
        let host_len = io.host.as_ref().map_or(0, HostSlice::len);
        let tile = (cv.work.len() / 7).min(host_len / 2);
        let solved = Solved {
            class,
            counts,
            base,
            s_dot: part(&cv.s_prime, 0, m * m),
            k_dot: part(&cv.k_prime, 0, m * m),
            weight,
            bras: weights,
            tile,
        };
        let (core_bar, virt_bar) = multipliers_tangent(
            gpu,
            &solved,
            &mut *slab,
            &mut cv.rm,
            &mut cv.rmd,
            &mut cv.work,
            io.host,
        )?;
        let tangent = Held {
            core_bar,
            virt_bar,
            ..at_base(
                base,
                counts,
                (ub, vb),
                (
                    part(&cv.rm, 0, m * m),
                    part(&cv.rmd, 0, m * m),
                    part(&cv.rm, 0, 0),
                ),
            )
        };
        let mut rows_of = Tangent {
            of: Mults::of(base, &*slab, weight, weights),
            class,
            counts,
        };
        couplings_walk(
            gpu,
            class,
            counts,
            blocks,
            (inputs, weight),
            bras,
            (batch, 0.0),
            (
                Some((&tangent, Some(part(&base_matrices, 0, base_len)))),
                Some(&mut rows_of),
            ),
            io.bars,
            io.pair_bars,
            (&mut *io.lambda, io.frozen),
            (None, false),
            (&mut *io.host, &mut *io.host_info),
            &mut cv.work,
            io.info,
        )?;
        Ok(())
    }

    /// U's tangent: the bars at the base multipliers are quadratic in U, so
    /// the symmetric difference along U̇ is exact; every bra's T moves with
    /// U.
    #[track_caller]
    fn u_tangent<H, I>(
        &self,
        cv: &mut Carved<'_>,
        io: &mut Ends<
            '_,
            '_,
            impl DeviceSliceMut<f64>,
            impl DeviceSliceMut<f64>,
            H,
            I,
            impl DeviceSliceMut<i32>,
        >,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let g = self.g;
        let (gpu, class, counts, blocks) = (g.gpu, g.class, g.counts, g.blocks);
        let (inputs, weight, bras, batch, base) = (g.inputs, g.weight, g.bras, g.batch, g.base);
        let base_matrices = g.base_matrices;
        let n = self.n;
        let (d, m, count, base_len) = (n.d, n.m, n.count, n.base_len);
        let at = self.at;
        let (ub, vb, mb, mdb) = (at.ub, at.vb, at.mb, at.mdb);
        let (di, mi) = (self.di, self.mi);
        let u_dot = part(&cv.u_dot, 0, d * m);
        let u_norm = with_read(gpu, io.host, &ub, norm)?;
        let dot_norm = with_read(gpu, io.host, &u_dot, norm)?;
        if dot_norm > 0.0 {
            let step = (u_norm / dot_norm).log2().round().exp2();
            let (mut at_u, _) = split_at_mut(&mut cv.tiles, d * m);
            for sign in [1.0, -1.0] {
                let c = sign / (2.0 * step);
                gpu.geam(
                    OP_N,
                    OP_N,
                    di,
                    mi,
                    1.0,
                    &ub,
                    di,
                    sign * step,
                    &u_dot,
                    di,
                    &mut at_u,
                    di,
                )?;
                scale(gpu, (c, &mb, mi), &mut cv.rm)?;
                scale(gpu, (c, &mdb, mi), &mut cv.rmd)?;
                let at = at_base(
                    base,
                    counts,
                    (part(&at_u, 0, d * m), vb),
                    (
                        part(&cv.rm, 0, m * m),
                        part(&cv.rmd, 0, m * m),
                        part(&cv.rm, 0, 0),
                    ),
                );
                let mut rows_of = Scaled {
                    c,
                    y_bar: base.y_bar.host(),
                    ys_bar: base.ys_bar.host(),
                    m,
                    count,
                    dots: None,
                };
                couplings_walk(
                    gpu,
                    class,
                    counts,
                    blocks,
                    (inputs, weight),
                    bras,
                    (batch, 0.0),
                    (
                        Some((&at, Some(part(&base_matrices, 0, base_len)))),
                        Some(&mut rows_of),
                    ),
                    io.bars,
                    io.pair_bars,
                    (&mut *io.lambda, io.frozen),
                    (None, false),
                    (&mut *io.host, &mut *io.host_info),
                    &mut cv.work,
                    io.info,
                )?;
            }
        }

        Ok(())
    }

    /// The span bar's derivative in V and σ at fixed R = Ū Uᵀ (the module's
    /// "The kept span's rotation"), at the base walk's multipliers.
    ///
    /// Ū's rows `Vᵀ Ū = Vᵀ K U (M + Mᵀ) + Σ_rows (Vᵀ b) ȳᵀ` over the ket's
    /// rows and each bra's, then `Ẏ = V_n [(E_nn Ψ − Ψ E_kk − Θ R_kk) ⊘ Γ]
    /// V_kᵀ + V_n Ψ Θᵀ V_nᵀ − V_k Θᵀ Ψ V_kᵀ`, onto S̄ as U M_Δ Uᵀ of a walk at
    /// U = 1 with nothing else held (no bra: its T̄ is zero).
    #[expect(clippy::disallowed_macros, reason = "the inject's ω, d long")]
    #[track_caller]
    fn span_bar<H, I>(
        &self,
        sp: &Span,
        cv: &mut Carved<'_>,
        io: &mut Ends<
            '_,
            '_,
            impl DeviceSliceMut<f64>,
            impl DeviceSliceMut<f64>,
            H,
            I,
            impl DeviceSliceMut<i32>,
        >,
    ) -> Status
    where
        H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
        I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
    {
        let g = self.g;
        let (gpu, class, counts, blocks) = (g.gpu, g.class, g.counts, g.blocks);
        let (inputs, batch, base, base_matrices) = (g.inputs, g.batch, g.base, g.base_matrices);
        let n = self.n;
        let (d, m, count, mats_len) = (n.d, n.m, n.count, n.mats_len);
        let at = self.at;
        let (ub, vb) = (at.ub, at.vb);
        let d2 = self.n.d * self.n.d;
        let on = self.g.gpu.stream();
        let nd = sp.nd;
        {
            let (mut t0, mut rest) = split_at_mut(&mut cv.tiles, d2);
            let (_, mut rest) = split_at_mut(&mut rest, d2);
            let (mut t2, mut rest) = split_at_mut(&mut rest, d2);
            let (mut t3, mut rest) = split_at_mut(&mut rest, d2);
            let (mut dk, mut rest) = split_at_mut(&mut rest, d2);
            let (mut dd, mut rest) = split_at_mut(&mut rest, d2);
            let (mut kk, _) = split_at_mut(&mut rest, d2);
            span_bar_dot(
                gpu,
                class,
                io.host,
                sp,
                (vb, ub, part(&cv.vu_bar, 0, d * m)),
                (part(&cv.e, 0, d2), part(&cv.theta, 0, nd * m)),
                [&mut t0, &mut t2, &mut t3, &mut dk, &mut dd, &mut kk],
                &mut cv.rmd,
            )?;
        }
        put_with(gpu, io.host, &mut cv.vu_bar, |x| {
            x.fill(0.0);
            for k in 0..d {
                x[k + d * k] = 1.0;
            }
        })?;
        on.zero(&mut cv.rm)?;
        let inject = Held {
            lambda: vec![FAR; d],
            ..at_base(
                base,
                counts,
                (part(&cv.vu_bar, 0, d2), vb),
                (
                    part(&cv.rm, 0, d2),
                    part(&cv.rmd, 0, d2),
                    part(&cv.rm, 0, 0),
                ),
            )
        };
        let (mut no_bars, mut work) = split_at_mut(&mut cv.work, 0);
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
                Some(&mut Scaled {
                    c: 0.0,
                    y_bar: &[],
                    ys_bar: &[],
                    m: d,
                    count,
                    dots: None,
                }),
            ),
            io.bars,
            &mut no_bars,
            (&mut *io.lambda, io.frozen),
            (None, false),
            (&mut *io.host, &mut *io.host_info),
            &mut work,
            io.info,
        )?;
        Ok(())
    }
}
