//! Holds the stages of a QD state's second line tangent, in the body's
//! order, each a method of [`QdLine`] over the held head.

use std::ops::DerefMut;

use fb_ci::rdm::Parity;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, HostSliceMut, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::super::line::{Out, WEIGHTS};
use super::{
    Carved, Ends, Extents, KeptHosts, ODD, QdLine, Walked, keep_sets, keep_transition, moved_onto,
    seed_sets,
};
use crate::nevpt2::adjoint::{read, symmetrize};
use crate::nevpt2::hessian_product::{qd_adjoint_tangent, qd_orthonormal, source_tangent};
use crate::nevpt2::qd_adjoint::{self, Handoff, QdAdjoint, QdBuilt, off_diagonal};
use crate::nevpt2::sc_adjoint::EnergyBars;
use crate::nevpt2::tangent::{qd_builders_second, qd_builders_tangent};
use crate::nevpt2::zc;

impl QdLine<'_> {
    /// The stages in order over the held head `c`, onto `product`: the
    /// roots' overlaps, the first tangent, the step, Φ^SA's, the bars'
    /// second tangent, the passes, and X and A.
    #[track_caller]
    pub(super) fn run<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, T, R, S>(
        &self,
        c: &mut Carved<'_>,
        e: &mut Ends<'_, '_, H>,
        product: &mut impl DeviceSliceMut<f64>,
        walk: impl FnOnce(
            &QdBuilt<'_>,
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        hvp: impl FnMut(
            &QdBuilt<'_>,
            &QdBuilt<'_>,
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<R>,
        second: impl FnOnce(
            &QdBuilt<'_>,
            (&QdBuilt<'_>, &QdBuilt<'_>),
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<S>,
    ) -> Result<Walked<T, R, S>> {
        let Extents {
            m2,
            bq,
            ny,
            n32,
            d32,
            ..
        } = self.x;
        qd_orthonormal(
            self.gpu,
            &self.vectors,
            (n32, d32),
            &mut e.gram,
            &mut *e.host,
            self.who,
        )?;
        let mut k = KeptHosts::default();
        let (adjoint, report) = self.first_tangent(c, e, &mut k, walk, hvp)?;
        let step = self.step(e)?;
        let phi = self.phi_share(c, e, step)?;
        let (h_out, mut rest) = split_at_mut(product, m2);
        let (lambda_out, mut rest) = split_at_mut(&mut rest, bq);
        let (y_out, mut rest) = split_at_mut(&mut rest, ny);
        let (x_out, a_out) = split_at_mut(&mut rest, m2);
        let mut o = Out {
            h_out,
            lambda_out,
            y_out,
            x_out,
            a_out,
        };
        let empty = self.second_tangent(c, e, &mut o, &mut k, second)?;
        let p_ddot = self.passes(c, e, &mut o, &k, step)?;
        self.source(c, &mut o)?;
        Ok((adjoint, phi, p_ddot, report, empty))
    }

    /// E\[W\]'s adjoint and its first tangent along the line, the walk's
    /// bars Ē and the line's Ė, and every ordered pair's transition bars of
    /// each, kept as they are handed over. It returns the adjoint's result
    /// and the second order's along the line.
    #[track_caller]
    fn first_tangent<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, T, R>(
        &self,
        c: &mut Carved<'_>,
        e: &mut Ends<'_, '_, H>,
        k: &mut KeptHosts,
        walk: impl FnOnce(
            &QdBuilt<'_>,
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        mut hvp: impl FnMut(
            &QdBuilt<'_>,
            &QdBuilt<'_>,
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<R>,
    ) -> Result<(QdAdjoint<T>, R)> {
        let (gpu, who) = (self.gpu, self.who);
        let Extents { n, outputs, .. } = self.x;
        let (p0, p1, e0, e1) = (&mut c.p0, &mut c.p1, &mut c.e0, &mut c.e1);
        let KeptHosts {
            lens, host0, host1, ..
        } = k;
        let (adjoint, mut reports, _) = qd_adjoint_tangent(
            gpu,
            self.f,
            self.weights,
            (self.h_mo, self.b_mo),
            self.strings,
            &self.vectors,
            (self.h_dot, self.b_dot, self.c_dot, self.w_dot),
            (
                |qd: &QdBuilt<'_>,
                 sets: &mut [EnergyBars<'_>],
                 lambda: (&mut PartMut<'_, f64>, usize),
                 transition: &mut Handoff<'_>,
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    let mut kept = |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| -> Status {
                        keep_transition(gpu, (n, bra, ket), got, p0)?;
                        transition(bra, ket, got)
                    };
                    let walked = walk(qd, sets, lambda, &mut kept, host, scratch)?;
                    *lens = keep_sets(gpu, sets, e0, host0)?;
                    Ok(walked)
                },
                |x: &QdBuilt<'_>,
                 along: &QdBuilt<'_>,
                 sets: &mut [EnergyBars<'_>],
                 lambda: (&mut PartMut<'_, f64>, usize),
                 transition: &mut Handoff<'_>,
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    let mut kept = |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| -> Status {
                        keep_transition(gpu, (n, bra, ket), got, p1)?;
                        transition(bra, ket, got)
                    };
                    let got = hvp(x, along, sets, lambda, &mut kept, host, scratch)?;
                    keep_sets(gpu, sets, e1, host1)?;
                    Ok(got)
                },
            ),
            (
                &mut c.value,
                &mut part_mut(&mut c.tangents, 0, outputs),
                &mut c.bars,
                &mut c.bar_dot,
            ),
            (&mut c.h_bar, &mut c.lambda, &mut c.y),
            (&mut c.h_t, &mut c.lambda_t, &mut c.y_t),
            &mut *e.host,
            &mut e.work_d,
        )?;
        let report = reports
            .pop()
            .ok_or_else(|| Error::config(format!("{who}: the line took no walk")))?;
        Ok((adjoint, report))
    }

    /// The step: the power of two nearest an eighth of the smallest of
    /// ‖h‖ / ‖ḣ‖, ‖B‖ / ‖Ḃ‖, ‖C‖ / ‖Ċ‖ and w_r / |ẇ_r|, none for a line
    /// that moves nothing.
    #[track_caller]
    fn step<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        e: &mut Ends<'_, '_, H>,
    ) -> Result<Option<f64>> {
        let gpu = self.gpu;
        let mut ratio = |d: &Part<'_, f64>, x: &Part<'_, f64>, len: i32| -> Result<f64> {
            let dd = e.inner(gpu, d, d, len)?;
            Ok(match dd {
                0.0 => 0.0,
                _ => (dd / e.inner(gpu, x, x, len)?).sqrt(),
            })
        };
        let r = ratio(&self.h_dot, &self.h_mo, self.x.mi)?
            .max(ratio(&self.b_dot, &self.b_mo, self.x.bqi)?)
            .max(ratio(&self.c_dot, &self.vectors, self.x.y32)?)
            .max(self.moved);
        Ok((r > 0.0).then(|| (1.0 / (8.0 * r)).log2().round().exp2()))
    }

    /// The weights at `at` along the line, w + s ẇ.
    fn weights_at(&self, at: f64) -> Vec<f64> {
        match self.w_dot {
            Some(d) => self
                .weights
                .iter()
                .zip(d)
                .map(|(w, d)| w + at * d)
                .collect(),
            None => self.weights.to_vec(),
        }
    }

    /// The inputs at `at` along the line, into the shifted point's runs.
    #[track_caller]
    fn shift(&self, c: &mut Carved<'_>, at: f64) -> Status {
        let gpu = self.gpu;
        moved_onto(gpu, at, (&self.h_mo, &self.h_dot), &mut c.h_s)?;
        moved_onto(gpu, at, (&self.b_mo, &self.b_dot), &mut c.b_s)?;
        moved_onto(gpu, at, (&self.vectors, &self.c_dot), &mut c.c_s)
    }

    /// Φ^SA's adjoint onto E\[W\]'s, and its first tangent onto theirs by
    /// the odd stencil over the rungs at step `step`, z at each rung's
    /// weight; it returns Φ^SA.
    #[track_caller]
    fn phi_share<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        c: &mut Carved<'_>,
        e: &mut Ends<'_, '_, H>,
        step: Option<f64>,
    ) -> Result<f64> {
        let (gpu, f, h_mo, strings) = (self.gpu, self.f, self.h_mo, self.strings);
        let Extents { m2, bq, ny, .. } = self.x;
        let stream = gpu.stream();
        let whole_m = Block::whole(&[m2]);
        let phi = zc::adjoint(
            gpu,
            f,
            (h_mo, self.b_mo),
            (&mut *e.sigma, strings),
            (self.weights, self.vectors),
            self.z,
            (&mut c.h_bar, &mut c.lambda, &mut c.y, &mut c.w_act),
            (&mut *e.host, &mut *e.work),
            &mut e.work_d,
        )?;
        if let Some(t) = step {
            for (k, weight) in ODD {
                for sign in [1.0, -1.0] {
                    let at = sign * k * t;
                    self.shift(c, at)?;
                    stream.zero(&mut c.z_s)?;
                    permute(
                        gpu,
                        sign * weight / t,
                        (&self.z, &whole_m),
                        0.0,
                        (&mut c.z_s, &whole_m),
                    )?;
                    zc::adjoint(
                        gpu,
                        f,
                        (h_mo, part(&c.b_s, 0, bq)),
                        (&mut *e.sigma, strings),
                        (&self.weights_at(at), part(&c.c_s, 0, ny)),
                        part(&c.z_s, 0, m2),
                        (&mut c.sink, &mut c.lambda_t, &mut c.y_t, &mut c.w_act),
                        (&mut *e.host, &mut *e.work),
                        &mut e.work_d,
                    )?;
                }
            }
        }
        Ok(phi)
    }

    /// Ë along the line: the builders' first and second tangents, then the
    /// pair walks' bars' second tangent by `second` onto a zeroed set laid
    /// as Ē's, its blocks' onto Λ̈ symmetrized, each pair's transition bars
    /// kept. It returns what `second` does.
    #[track_caller]
    fn second_tangent<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, S>(
        &self,
        c: &mut Carved<'_>,
        e: &mut Ends<'_, '_, H>,
        o: &mut Out<'_>,
        k: &mut KeptHosts,
        second: impl FnOnce(
            &QdBuilt<'_>,
            (&QdBuilt<'_>, &QdBuilt<'_>),
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<S>,
    ) -> Result<S> {
        let (gpu, f, weights, who) = (self.gpu, self.f, self.weights, self.who);
        let (h_mo, b_mo, strings, vectors) = (self.h_mo, self.b_mo, self.strings, self.vectors);
        let (h_dot, b_dot, c_dot, w_dot) = (self.h_dot, self.b_dot, self.c_dot, self.w_dot);
        let Extents {
            m,
            q,
            n,
            outputs,
            bars_len,
            ..
        } = self.x;
        let stream = gpu.stream();
        let KeptHosts { lens, host2, .. } = k;
        stream.zero(&mut o.lambda_out)?;
        stream.zero(&mut c.e2)?;
        #[expect(
            clippy::disallowed_macros,
            reason = "the orbital energies' bars, a few doubles a set and orbital"
        )]
        let zeroed = lens
            .iter()
            .map(|l| (vec![0.0; l[10]], vec![0.0; l[11]]))
            .collect();
        *host2 = zeroed;
        let empty = {
            let (mut first_set, mut second_set) = split_at_mut(&mut c.tangents, outputs);
            let (v, firsts) = qd_builders_tangent(
                gpu,
                f,
                weights,
                (h_mo, b_mo),
                strings,
                &vectors,
                (h_dot, b_dot, c_dot),
                w_dot,
                (&mut c.value, &mut first_set),
                &mut *e.host,
                &mut e.work_d,
            )?;
            let seconds = qd_builders_second(
                gpu,
                f,
                weights,
                b_mo,
                strings,
                &vectors,
                (b_dot, c_dot),
                w_dot,
                (&v, &firsts),
                &mut second_set,
                &mut *e.host,
                &mut e.work_d,
            )?;
            let runs: Vec<usize> = lens.iter().flat_map(|l| l[..10].to_vec()).collect();
            let mut hosts = host2.iter_mut();
            fb_mcscf::cut(
                part_mut(&mut c.e2, 0, bars_len),
                &runs,
                Vec::new(),
                |runs: &mut [PartMut<'_, f64>]| {
                    let mut sets = bar_sets(runs, &mut hosts, who)?;
                    let mut kept = |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| -> Status {
                        keep_transition(gpu, (n, bra, ket), got, &mut c.p2)
                    };
                    second(
                        &v.qd,
                        (&firsts[0].qd, &seconds[0].qd),
                        &mut sets,
                        (&mut o.lambda_out, 0),
                        &mut kept,
                        &mut *e.host,
                        &mut e.work_d,
                    )
                },
            )?
        };
        symmetrize(gpu, &mut o.lambda_out, (m, q), &mut e.work_d, f.tile_bytes)?;
        Ok(empty)
    }

    /// The passes along the line at the bars' Taylor line, and Φ^SA's at z
    /// by the rung's weight, onto ḧ̄, Λ̈ and Ÿ, the centre's and the six
    /// rungs' at step `step`. It returns p̈, the same stencil over
    /// p_r = ⟨γ̄_SA + 𝒲, γ_r⟩.
    #[track_caller]
    fn passes<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        c: &mut Carved<'_>,
        e: &mut Ends<'_, '_, H>,
        o: &mut Out<'_>,
        k: &KeptHosts,
        step: Option<f64>,
    ) -> Result<Vec<f64>> {
        let stream = self.gpu.stream();
        stream.zero(&mut o.h_out)?;
        stream.zero(&mut o.y_out)?;
        #[expect(clippy::disallowed_macros, reason = "p̈, a double a root")]
        let mut p_ddot = vec![0.0; self.x.n];
        if let Some(t) = step {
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
                let shares = self.pass(c, e, o, k, at, weight)?;
                for (p, share) in p_ddot.iter_mut().zip(shares) {
                    *p += share;
                }
            }
        }
        Ok(p_ddot)
    }

    /// One pass at `at` along the line by `weight`: the adjoint at the
    /// shifted inputs and weights seeded with the bars' Taylor line there,
    /// each pair's transition bars handed over at it, onto ḧ̄, Λ̈ and Ÿ,
    /// then Φ^SA's at z by the weight. It returns the rung's share of p̈, a
    /// root each, γ_r the pass's own.
    #[track_caller]
    fn pass<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        c: &mut Carved<'_>,
        e: &mut Ends<'_, '_, H>,
        o: &mut Out<'_>,
        k: &KeptHosts,
        at: f64,
        weight: f64,
    ) -> Result<Vec<f64>> {
        let (gpu, f, strings) = (self.gpu, self.f, self.strings);
        let Extents {
            a,
            n,
            m2,
            bq,
            arrays,
            tl,
            ..
        } = self.x;
        let (whole_m, whole_b, whole_c) = self.wholes();
        self.shift(c, at)?;
        let scales = [1.0, at, 0.5 * at * at];
        let (stores, kept, hosts) = (
            [&c.e0, &c.e1, &c.e2],
            [&c.p0, &c.p1, &c.p2],
            [&k.host0, &k.host1, &k.host2],
        );
        let one = &mut c.one_pair;
        let weights_s = self.weights_at(at);
        let mut gammas = Vec::new();
        let pass = qd_adjoint::qd_adjoint(
            gpu,
            f,
            &weights_s,
            (part(&c.h_s, 0, m2), part(&c.b_s, 0, bq)),
            strings,
            (&c.c_s, Parity::None),
            |qd: &QdBuilt<'_>,
             sets: &mut [EnergyBars<'_>],
             _: (&mut PartMut<'_, f64>, usize),
             transition: &mut Handoff<'_>,
             host: &mut Option<H>,
             _: &mut PartMut<'_, f64>| {
                let pairs = qd.pairs();
                gammas = (0..n)
                    .map(|r| read(gpu, host, &pairs[r * n + r].dm1))
                    .collect::<Result<_>>()?;
                seed_sets(gpu, (stores, scales, hosts), sets)?;
                for (k, (bra, ket)) in off_diagonal(n).enumerate() {
                    let whole = Block::whole(&[tl]);
                    let mut beta = 0.0;
                    for (from, &scale) in kept.iter().zip(&scales) {
                        if scale != 0.0 {
                            permute(
                                gpu,
                                scale,
                                (&part(*from, k * tl, tl), &whole),
                                beta,
                                (&mut *one, &whole),
                            )?;
                            beta = 1.0;
                        }
                    }
                    transition(
                        bra,
                        ket,
                        [
                            part(&*one, 0, a * a),
                            part(&*one, a * a, a.pow(4)),
                            part(&*one, a * a + a.pow(4), a.pow(6)),
                        ],
                    )?;
                }
                Ok(())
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
        self.phi_rung(c, e, o, &weights_s, weight)?;
        // 𝒲 at z by the rung's weight: its share of p̈ is weighted.
        let w_now = read(gpu, e.host, &c.w_act)?;
        let shares = pass.weight_bars.iter().zip(&gammas).map(|(bar, gamma)| {
            let along: f64 = w_now.iter().zip(gamma).map(|(x, g)| x * g).sum();
            weight * bar + along
        });
        Ok(shares.collect())
    }

    /// Φ^SA's adjoint at the shifted point and the weights `weights_s`, z
    /// scaled by the rung's `weight`, onto Λ̈ and Ÿ, 𝒲 into its sink.
    #[track_caller]
    fn phi_rung<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        c: &mut Carved<'_>,
        e: &mut Ends<'_, '_, H>,
        o: &mut Out<'_>,
        weights_s: &[f64],
        weight: f64,
    ) -> Status {
        let gpu = self.gpu;
        let Extents { m2, bq, ny, .. } = self.x;
        let whole_m = Block::whole(&[m2]);
        gpu.stream().zero(&mut c.z_s)?;
        permute(
            gpu,
            weight,
            (&self.z, &whole_m),
            0.0,
            (&mut c.z_s, &whole_m),
        )?;
        zc::adjoint(
            gpu,
            self.f,
            (self.h_mo, part(&c.b_s, 0, bq)),
            (&mut *e.sigma, self.strings),
            (weights_s, part(&c.c_s, 0, ny)),
            part(&c.z_s, 0, m2),
            (&mut c.sink, &mut o.lambda_out, &mut o.y_out, &mut c.w_act),
            (&mut *e.host, &mut *e.work),
            &mut e.work_d,
        )?;
        Ok(())
    }

    /// The whole blocks of h's, B's and the roots' stack's lengths.
    fn wholes(&self) -> (Block, Block, Block) {
        (
            Block::whole(&[self.x.m2]),
            Block::whole(&[self.x.bq]),
            Block::whole(&[self.x.ny]),
        )
    }

    /// Ẍ and Ä: the source tangent at the first tangents doubled.
    #[track_caller]
    fn source(&self, c: &mut Carved<'_>, o: &mut Out<'_>) -> Status {
        let gpu = self.gpu;
        let Extents { m2, bq, .. } = self.x;
        let (whole_m, whole_b, _) = self.wholes();
        permute(gpu, 2.0, (&c.h_t, &whole_m), 0.0, (&mut c.h_p, &whole_m))?;
        permute(
            gpu,
            2.0,
            (&c.lambda_t, &whole_b),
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
}

/// The runs `runs`, ten a set, as the sets' bars over their orbital
/// energies' bars `hosts`.
///
/// # Errors
/// `InvalidConfig`, naming `who`, for a set that is not ten fields.
fn bar_sets<'s, 'h: 's>(
    runs: &'s mut [PartMut<'_, f64>],
    hosts: impl Iterator<Item = &'h mut (Vec<f64>, Vec<f64>)>,
    who: &str,
) -> Result<Vec<EnergyBars<'s>>> {
    runs.chunks_mut(10)
        .zip(hosts)
        .map(|(r, (core, virt))| {
            let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] =
                <&mut [PartMut<'_, f64>; 10]>::try_from(r)
                    .map_err(|_| Error::config(format!("{who}: a set is not ten fields")))?
                    .each_mut()
                    .map(|x| {
                        let len = x.len();
                        part_mut(x, 0, len)
                    });
            Ok(EnergyBars {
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
            })
        })
        .collect()
}
