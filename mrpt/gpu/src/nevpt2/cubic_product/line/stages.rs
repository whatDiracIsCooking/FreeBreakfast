//! Holds the stages of a single state's second line tangent, in the
//! body's order, each a method of [`Line`] over the held head.

use std::ops::DerefMut;

use fb_ci::rdm::Parity;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSliceMut, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::{At, Carved, Ends, Extents, Hosts, Line, Out, UNIT, WEIGHTS, keep, runs, seed};
use crate::nevpt2::adjoint::{Built, cut, sc_adjoint, symmetrize};
use crate::nevpt2::hessian_product::{adjoint_tangent, phi_tangent, source_tangent};
use crate::nevpt2::sc::{ClassEnergies, ClassEnergy};
use crate::nevpt2::sc_adjoint::EnergyBars;
use crate::nevpt2::tangent::{builders_second, builders_tangent};
use crate::nevpt2::zc;

impl Line<'_> {
    /// The stages in order over the held head `c`, onto `product`: the
    /// curve, the first tangents, Φ's, the bars' second tangent, the
    /// passes, the curve's first tangent, X and A, and the sphere's terms.
    #[track_caller]
    pub(super) fn run<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
        &self,
        c: &mut Carved<'_>,
        e: &mut Ends<'_, '_, H>,
        product: &mut impl DeviceSliceMut<f64>,
        walk: impl FnOnce(
            &Built<'_>,
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<ClassEnergies>,
        hvp: impl FnMut(
            &Built<'_>,
            &Built<'_>,
            Option<Part<'_, f64>>,
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<R>,
        second: impl FnMut(
            At<'_, '_>,
            (At<'_, '_>, At<'_, '_>),
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Status,
    ) -> Result<(ClassEnergies, f64, R)> {
        let Extents { m2, bq, n_det, .. } = self.x;
        let (alpha, uu) = self.curve(c, e)?;
        #[expect(
            clippy::disallowed_macros,
            reason = "the orbital energies' bars, a double an orbital"
        )]
        let mut hosts: Hosts = [0, 1, 2].map(|_| (vec![0.0; self.s.c], vec![0.0; self.s.v]));
        let (energies, along) = self.first_tangents(c, e, &mut hosts, walk, hvp)?;
        let phi = self.phi_share(c, e)?;
        let (h_out, mut rest) = split_at_mut(product, m2);
        let (lambda_out, mut rest) = split_at_mut(&mut rest, bq);
        let (y_out, mut rest) = split_at_mut(&mut rest, n_det);
        let (x_out, a_out) = split_at_mut(&mut rest, m2);
        let mut o = Out {
            h_out,
            lambda_out,
            y_out,
            x_out,
            a_out,
        };
        self.second_tangent(c, e, &mut o, &mut hosts, second)?;
        self.passes(c, e, &mut o, &hosts, uu)?;
        self.curve_tangent(c, &mut o)?;
        self.source(c, &mut o)?;
        self.sphere(c, e, &mut o, alpha, uu)?;
        Ok((energies, phi, along))
    }

    /// The curve: u = ċ − α c and ĉ″ = −2 α u − |u|² c, the two stacked
    /// directions (ḣ, Ḃ, u) and (0, 0, ĉ″). It returns α and |u|².
    ///
    /// # Errors
    /// `InvalidConfig`, before anything else is enqueued, for a vector
    /// whose |c|² is more than [`UNIT`] from 1.
    #[track_caller]
    fn curve<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        c: &mut Carved<'_>,
        e: &mut Ends<'_, '_, H>,
    ) -> Result<(f64, f64)> {
        let (gpu, vector, who) = (self.gpu, self.vector, self.who);
        let Extents {
            m2, bq, n_det, ni, ..
        } = self.x;
        let stream = gpu.stream();
        let norm2 = e.inner(gpu, &vector, &vector, ni)?;
        if (norm2 - 1.0).abs() > UNIT {
            return Err(Error::config(format!(
                "{who}: |c|² is {norm2:.17}: the vector must be a unit vector within {UNIT:e}"
            )));
        }
        let alpha = e.inner(gpu, &vector, &self.c_dot, ni)?;
        let whole_c = Block::whole(&[n_det]);
        stream.zero(&mut c.h2)?;
        stream.zero(&mut c.b2)?;
        stream.copy_device(&mut part_mut(&mut c.h2, 0, m2), &self.h_dot)?;
        stream.copy_device(&mut part_mut(&mut c.b2, 0, bq), &self.b_dot)?;
        {
            let (mut u, mut curve) = split_at_mut(&mut c.c2, n_det);
            stream.copy_device(&mut u, &self.c_dot)?;
            permute(gpu, -alpha, (&vector, &whole_c), 1.0, (&mut u, &whole_c))?;
            stream.zero(&mut curve)?;
            permute(
                gpu,
                -2.0 * alpha,
                (&u, &whole_c),
                0.0,
                (&mut curve, &whole_c),
            )?;
        }
        let u = part(&c.c2, 0, n_det);
        let uu = e.inner(gpu, &u, &u, ni)?;
        {
            let mut curve = part_mut(&mut c.c2, n_det, n_det);
            permute(gpu, -uu, (&vector, &whole_c), 1.0, (&mut curve, &whole_c))?;
        }
        Ok((alpha, uu))
    }

    /// E_corr's adjoint and its first tangents along both directions, the
    /// walk's bars Ē and the line's Ė kept as they are handed over. It
    /// returns the walk's energies and the second order's along the line.
    #[track_caller]
    fn first_tangents<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
        &self,
        c: &mut Carved<'_>,
        e: &mut Ends<'_, '_, H>,
        hosts: &mut Hosts,
        walk: impl FnOnce(
            &Built<'_>,
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<ClassEnergies>,
        mut hvp: impl FnMut(
            &Built<'_>,
            &Built<'_>,
            Option<Part<'_, f64>>,
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<R>,
    ) -> Result<(ClassEnergies, R)> {
        let (gpu, s, who) = (self.gpu, self.s, self.who);
        let Extents { m2, bq, n_det, .. } = self.x;
        let u = part(&c.c2, 0, n_det);
        let (e0, e1) = (&mut c.e0, &mut c.e1);
        let mut next = 0;
        let mut along = None;
        let (energies, _) = {
            let [h0, h1, _] = hosts;
            adjoint_tangent(
                gpu,
                self.f,
                (self.h_mo, self.b_mo),
                self.strings,
                &self.vector,
                (
                    part(&c.h2, 0, 2 * m2),
                    part(&c.b2, 0, 2 * bq),
                    part(&c.c2, 0, 2 * n_det),
                ),
                (
                    |x: &Built<'_>,
                     bars: &mut EnergyBars<'_>,
                     lambda,
                     host: &mut Option<H>,
                     scratch: &mut PartMut<'_, f64>| {
                        let energies = walk(x, bars, lambda, host, scratch)?;
                        keep(gpu, s, bars, e0, h0)?;
                        Ok(energies)
                    },
                    |x: &Built<'_>,
                     dot: &Built<'_>,
                     bars: &mut EnergyBars<'_>,
                     lambda,
                     host: &mut Option<H>,
                     scratch: &mut PartMut<'_, f64>| {
                        let first = next == 0;
                        next += 1;
                        let got = hvp(x, dot, first.then_some(u), bars, lambda, host, scratch)?;
                        if first {
                            keep(gpu, s, bars, e1, h1)?;
                            along = Some(got);
                        }
                        Ok(())
                    },
                ),
                (&mut c.value, &mut c.tangents, &mut c.bars, &mut c.bar_dot),
                (&mut c.h_bar, &mut c.lambda, &mut c.y),
                (&mut c.h_t, &mut c.lambda_t, &mut c.y_t),
                &mut *e.host,
                &mut e.work_d,
            )?
        };
        let along = along.ok_or_else(|| Error::config(format!("{who}: the line took no walk")))?;
        Ok((energies, along))
    }

    /// Φ's adjoint onto E_corr's and its first tangents onto theirs; it
    /// returns Φ.
    #[track_caller]
    fn phi_share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        c: &mut Carved<'_>,
        e: &mut Ends<'_, '_, H>,
    ) -> Result<f64> {
        let (gpu, f, vector, z) = (self.gpu, self.f, self.vector, self.z);
        let Extents { bq, n_det, .. } = self.x;
        let phi = zc::adjoint(
            gpu,
            f,
            (self.h_mo, self.b_mo),
            (&mut *e.sigma, self.strings),
            (&[1.0], vector),
            z,
            (&mut c.h_bar, &mut c.lambda, &mut c.y, &mut c.w_act),
            (&mut *e.host, &mut *e.work),
            &mut e.work_d,
        )?;
        phi_tangent(
            gpu,
            f,
            (self.h_mo, self.b_mo),
            (&mut *e.sigma, self.strings),
            vector,
            z,
            (part(&c.b2, 0, 2 * bq), part(&c.c2, 0, 2 * n_det)),
            (&mut c.lambda_t, &mut c.y_t),
            (&mut *e.host, &mut *e.work),
            &mut e.work_d,
        )?;
        Ok(phi)
    }

    /// Ë along the line: every class's bars' second tangent by `second`
    /// along the builders' first and second tangents, its blocks' onto Λ̈
    /// symmetrized.
    #[track_caller]
    fn second_tangent<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        c: &mut Carved<'_>,
        e: &mut Ends<'_, '_, H>,
        o: &mut Out<'_>,
        hosts: &mut Hosts,
        mut second: impl FnMut(
            At<'_, '_>,
            (At<'_, '_>, At<'_, '_>),
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Status,
    ) -> Status {
        let (gpu, f, s, vector) = (self.gpu, self.f, self.s, self.vector);
        let (h_mo, b_mo, strings) = (self.h_mo, self.b_mo, self.strings);
        let Extents {
            m,
            q,
            m2,
            bq,
            n_det,
            outputs,
            walk_set,
            ..
        } = self.x;
        let stream = gpu.stream();
        let u = part(&c.c2, 0, n_det);
        stream.zero(&mut o.lambda_out)?;
        stream.zero(&mut c.e2)?;
        {
            let (mut first_set, mut second_set) = split_at_mut(&mut c.tangents, outputs);
            let (v, firsts) = builders_tangent(
                gpu,
                f,
                (h_mo, b_mo),
                strings,
                &vector,
                (part(&c.h2, 0, m2), part(&c.b2, 0, bq), u),
                (&mut c.value, &mut first_set),
                &mut *e.host,
                &mut e.work_d,
            )?;
            let seconds = builders_second(
                gpu,
                f,
                b_mo,
                strings,
                &vector,
                (part(&c.b2, 0, bq), u),
                (&v, &firsts),
                &mut second_set,
                &mut *e.host,
                &mut e.work_d,
            )?;
            let (first, second_built) = (&firsts[0].built, &seconds[0].built);
            let (dot_blocks, dot_inputs) = (first.blocks(), first.inputs());
            let (ddot_blocks, ddot_inputs) = (second_built.blocks(), second_built.inputs());
            let (blocks, inputs) = (v.built.blocks(), v.built.inputs());
            let [_, _, (core, virt)] = hosts;
            let mut lens = runs(s).map(|r| r.1).into_iter();
            let mut rest = part_mut(&mut c.e2, 0, walk_set);
            cut!(rest, lens; h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac);
            let mut bars2 = EnergyBars {
                h1e,
                h2e,
                h1e_v_sr: sr,
                h1e_v_si: si,
                h1e_v_sir: sir,
                dm1,
                dm2,
                dm3,
                f3ca,
                f3ac,
                e_core: core,
                e_virt: virt,
            };
            second(
                (&blocks, &inputs),
                ((&dot_blocks, &dot_inputs), (&ddot_blocks, &ddot_inputs)),
                &mut bars2,
                (&mut o.lambda_out, f.frozen),
                &mut *e.host,
                &mut e.work_d,
            )?;
        }
        symmetrize(gpu, &mut o.lambda_out, (m, q), &mut e.work_d, f.tile_bytes)
    }

    /// The passes along the line at the bars' Taylor line, and Φ's at z by
    /// the rung's weight, onto ḧ̄, Λ̈ and ỹ″, the centre's and the six
    /// rungs' at the rounding step, none for a line that moves nothing.
    #[track_caller]
    fn passes<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        c: &mut Carved<'_>,
        e: &mut Ends<'_, '_, H>,
        o: &mut Out<'_>,
        hosts: &Hosts,
        uu: f64,
    ) -> Status {
        let stream = self.gpu.stream();
        stream.zero(&mut o.h_out)?;
        stream.zero(&mut o.y_out)?;
        if let Some(t) = self.step(e, uu)? {
            let rungs = WEIGHTS.iter().enumerate().flat_map(|(k, &w)| {
                let at = (k + 1) as f64 * t;
                [(at, w / (at * at)), (-at, w / (at * at))]
            });
            let centre: f64 = WEIGHTS
                .iter()
                .enumerate()
                .map(|(k, &w)| -2.0 * w / ((k + 1) as f64 * t).powi(2))
                .sum();
            for (at, weight) in std::iter::once((0.0, centre)).chain(rungs) {
                self.pass(c, e, o, hosts, at, weight)?;
            }
        }
        Ok(())
    }

    /// The stencil's step: the power of two nearest an eighth of the
    /// smallest of ‖h‖ / ‖ḣ‖, ‖B‖ / ‖Ḃ‖ and 1 / ‖u‖ at |u|² `uu`, none for a
    /// line that moves nothing.
    #[track_caller]
    fn step<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        e: &mut Ends<'_, '_, H>,
        uu: f64,
    ) -> Result<Option<f64>> {
        let gpu = self.gpu;
        let mut ratio = |d: &Part<'_, f64>, x: &Part<'_, f64>, n: i32| -> Result<f64> {
            let dd = e.inner(gpu, d, d, n)?;
            Ok(match dd {
                0.0 => 0.0,
                _ => (dd / e.inner(gpu, x, x, n)?).sqrt(),
            })
        };
        let r = ratio(&self.h_dot, &self.h_mo, self.x.mi)?
            .max(ratio(&self.b_dot, &self.b_mo, self.x.bqi)?)
            .max(uu.sqrt());
        Ok((r > 0.0).then(|| (1.0 / (8.0 * r)).log2().round().exp2()))
    }

    /// One pass at `at` along the line by `weight`: [`sc_adjoint`] at the
    /// shifted inputs seeded with the bars' Taylor line there, onto ḧ̄, Λ̈
    /// and ỹ″, then Φ's at z by the weight.
    #[track_caller]
    fn pass<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        c: &mut Carved<'_>,
        e: &mut Ends<'_, '_, H>,
        o: &mut Out<'_>,
        hosts: &Hosts,
        at: f64,
        weight: f64,
    ) -> Status {
        let (gpu, f, s, vector) = (self.gpu, self.f, self.s, self.vector);
        let (h_mo, b_mo, strings) = (self.h_mo, self.b_mo, self.strings);
        let Extents {
            m2,
            bq,
            n_det,
            arrays,
            ..
        } = self.x;
        let stream = gpu.stream();
        let (whole_m, whole_b, whole_c) = self.wholes();
        let u = part(&c.c2, 0, n_det);
        stream.copy_device(&mut c.h_s, &h_mo)?;
        permute(
            gpu,
            at,
            (&self.h_dot, &whole_m),
            1.0,
            (&mut c.h_s, &whole_m),
        )?;
        stream.copy_device(&mut c.b_s, &b_mo)?;
        permute(
            gpu,
            at,
            (&self.b_dot, &whole_b),
            1.0,
            (&mut c.b_s, &whole_b),
        )?;
        stream.copy_device(&mut c.c_s, &vector)?;
        permute(gpu, at, (&u, &whole_c), 1.0, (&mut c.c_s, &whole_c))?;
        let line_bars = [(&c.e0, 1.0), (&c.e1, at), (&c.e2, 0.5 * at * at)];
        let [h0, h1, h2] = hosts;
        sc_adjoint(
            gpu,
            f,
            (part(&c.h_s, 0, m2), part(&c.b_s, 0, bq)),
            strings,
            (&c.c_s, Parity::None),
            |_: &Built<'_>,
             to: &mut EnergyBars<'_>,
             _,
             _: &mut Option<H>,
             _: &mut PartMut<'_, f64>| {
                seed(gpu, s, &line_bars, [h0, h1, h2], to)?;
                Ok(ClassEnergies {
                    classes: std::array::from_fn(|_| ClassEnergy::none()),
                    total: 0.0,
                })
            },
            (&mut part_mut(&mut c.value, 0, arrays), &mut c.bars),
            (&mut c.h_p, &mut c.lambda_p, &mut c.y_p),
            &mut *e.host,
            &mut e.work_d,
        )?;
        permute(
            gpu,
            weight,
            (&c.h_p, &whole_m),
            1.0,
            (&mut o.h_out, &whole_m),
        )?;
        permute(
            gpu,
            weight,
            (&c.lambda_p, &whole_b),
            1.0,
            (&mut o.lambda_out, &whole_b),
        )?;
        permute(
            gpu,
            weight,
            (&c.y_p, &whole_c),
            1.0,
            (&mut o.y_out, &whole_c),
        )?;
        stream.zero(&mut c.z_s)?;
        permute(
            gpu,
            weight,
            (&self.z, &whole_m),
            0.0,
            (&mut c.z_s, &whole_m),
        )?;
        zc::adjoint(
            gpu,
            f,
            (h_mo, part(&c.b_s, 0, bq)),
            (&mut *e.sigma, strings),
            (&[1.0], part(&c.c_s, 0, n_det)),
            part(&c.z_s, 0, m2),
            (&mut c.sink, &mut o.lambda_out, &mut o.y_out, &mut c.w_act),
            (&mut *e.host, &mut *e.work),
            &mut e.work_d,
        )?;
        Ok(())
    }

    /// The whole blocks of h's, B's and c's lengths.
    fn wholes(&self) -> (Block, Block, Block) {
        (
            Block::whole(&[self.x.m2]),
            Block::whole(&[self.x.bq]),
            Block::whole(&[self.x.n_det]),
        )
    }

    /// The curve's raw first tangent along (0, 0, ĉ″), onto ḧ̄, Λ̈ and ỹ″.
    #[track_caller]
    fn curve_tangent(&self, c: &Carved<'_>, o: &mut Out<'_>) -> Status {
        let gpu = self.gpu;
        let Extents { m2, bq, n_det, .. } = self.x;
        let (whole_m, whole_b, whole_c) = self.wholes();
        permute(
            gpu,
            1.0,
            (&part(&c.h_t, m2, m2), &whole_m),
            1.0,
            (&mut o.h_out, &whole_m),
        )?;
        permute(
            gpu,
            1.0,
            (&part(&c.lambda_t, bq, bq), &whole_b),
            1.0,
            (&mut o.lambda_out, &whole_b),
        )?;
        permute(
            gpu,
            1.0,
            (&part(&c.y_t, n_det, n_det), &whole_c),
            1.0,
            (&mut o.y_out, &whole_c),
        )
    }

    /// Ẍ and Ä: the source tangent at the first tangents doubled (the
    /// module's "X and A").
    #[track_caller]
    fn source(&self, c: &mut Carved<'_>, o: &mut Out<'_>) -> Status {
        let gpu = self.gpu;
        let Extents { m2, bq, .. } = self.x;
        let (whole_m, whole_b, _) = self.wholes();
        permute(
            gpu,
            2.0,
            (&part(&c.h_t, 0, m2), &whole_m),
            0.0,
            (&mut c.h_p, &whole_m),
        )?;
        permute(
            gpu,
            2.0,
            (&part(&c.lambda_t, 0, bq), &whole_b),
            0.0,
            (&mut c.lambda_p, &whole_b),
        )?;
        source_tangent(
            gpu,
            self.f,
            (self.h_mo, self.b_mo),
            (part(&c.h_p, 0, m2), part(&c.lambda_p, 0, bq)),
            (self.h_dot, self.b_dot),
            (part(&o.h_out, 0, m2), part(&o.lambda_out, 0, bq)),
            (&mut o.x_out, &mut o.a_out),
        )
    }

    /// The sphere's terms onto ỹ″ at α `alpha` and |u|² `uu` (the
    /// products' "On the sphere").
    #[track_caller]
    fn sphere<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        c: &Carved<'_>,
        e: &mut Ends<'_, '_, H>,
        o: &mut Out<'_>,
        alpha: f64,
        uu: f64,
    ) -> Status {
        let (gpu, vector) = (self.gpu, self.vector);
        let Extents { n_det, ni, .. } = self.x;
        let whole_c = Block::whole(&[n_det]);
        let u = part(&c.c2, 0, n_det);
        let (yv, ydot) = (part(&c.y, 0, n_det), part(&c.y_t, 0, n_det));
        let cy = e.inner(gpu, &vector, &yv, ni)?;
        let uy = e.inner(gpu, &u, &yv, ni)?;
        let c_ydot = e.inner(gpu, &vector, &ydot, ni)?;
        let u_ydot = e.inner(gpu, &u, &ydot, ni)?;
        let c_yddot = e.inner(gpu, &vector, &part(&o.y_out, 0, n_det), ni)?;
        let k_u = 4.0 * alpha * cy - 2.0 * uy - 2.0 * c_ydot;
        let k_c = (3.0 * uu - 2.0 * alpha * alpha) * cy + 4.0 * alpha * uy + 2.0 * alpha * c_ydot
            - 2.0 * u_ydot
            - c_yddot;
        for (scale, from) in [
            (-2.0 * alpha, ydot),
            (2.0 * alpha * alpha - uu, yv),
            (k_u, u),
            (k_c, vector),
        ] {
            permute(gpu, scale, (&from, &whole_c), 1.0, (&mut o.y_out, &whole_c))?;
        }
        Ok(())
    }
}
