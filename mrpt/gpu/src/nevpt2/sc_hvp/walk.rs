//! Walks one class's product: the shifted passes at fixed multipliers and
//! the multipliers' tangent.
//!
//! The sections its items cite are [`super`]'s header's.

use std::ops::{Deref, DerefMut};

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, PartMut, split_at_mut,
};
use fb_core_gpu::scope;

#[cfg(doc)]
use super::class_energy_hvp;
use super::{LINE, Line, Rounding, line_step, moved, shift, shifted_lens};
use crate::class::{Batch, Class};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::{Counts, MoBlocks};
use crate::nevpt2::sc::{ClassEnergy, NUMERICAL_ZERO, perturbers, walked};
use crate::nevpt2::sc_adjoint::{
    Report, Seed, fixed_into, reverse, sijrs_along, takes_one_function,
};
use crate::nevpt2::sc_second::{Along, Pass};

/// The six shifted passes of `pass`'s class's reverse at fixed multipliers
/// along the direction `along` at the step `s`: at the rung's share of
/// `multipliers` (`(p, q, (a, b))`, the bars at fixed multipliers
/// differentiated by the exact weights, onto the pass's bars and Λ), or at
/// none (the reads alone). It returns each rung's reads in [`LINE`]'s
/// order, + then −. [`rungs_into`] over rows of its own.
#[expect(
    clippy::type_complexity,
    reason = "the multipliers as rungs_into takes them"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "six reads and the rung's multipliers, a double a perturber, as the reverse's own finish"
)]
#[track_caller]
pub(in crate::nevpt2) fn rungs<D, B, L, H>(
    pass: &mut Pass<'_, '_, '_, B, L, H>,
    along: &Along<'_, '_, D>,
    s: f64,
    multipliers: Option<(&[f64], &[f64], (f64, f64))>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<Report>>
where
    D: DeviceSlice<f64>,
    B: DeviceSlice<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let count = perturbers(pass.class, pass.counts);
    let mut reads: Vec<Report> = (0..2 * LINE.len())
        .map(|_| Report {
            norm: vec![0.0; count],
            h: vec![0.0; count],
            delta: vec![0.0; count],
            eta: None,
        })
        .collect();
    let (p, q) = multipliers.map_or((0, 0), |(p, q, _)| (p.len(), q.len()));
    let (mut p, mut q) = (vec![0.0; p], vec![0.0; q]);
    rungs_into(
        pass.gpu,
        pass.class,
        pass.counts,
        (pass.blocks, pass.inputs),
        &[((along.blocks, along.inputs), 1.0)],
        (pass.batch, s),
        multipliers,
        (&mut reads, (&mut p, &mut q)),
        pass.bars,
        (&mut *pass.lambda, pass.frozen),
        pass.host,
        scratch,
    )?;
    Ok(reads)
}

/// [`rungs`] over the caller's rows, along the line Σ_i c_i ẋ_i of
/// `along`'s directions `ẋ_i` and coefficients `c_i`: each rung's reads
/// into `reads`, a read a rung in [`LINE`]'s order, each row `class`'s
/// [`perturbers`] long, and the rung's share of `multipliers`' p and q put
/// in `seed`'s two rows, each at least as long as its multiplier.
///
/// # Errors
/// `InvalidConfig` for `reads` not a read a rung or a `seed` row under its
/// multiplier; then [`rungs`]', and [`fixed_into`]'s for a row of `reads`
/// not `class`'s perturbers.
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub(in crate::nevpt2) fn rungs_into<
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    B: DerefMut<Target = [f64]>,
>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    along: &[((&MoBlocks<D>, &EnergyInputs<'_>), f64)],
    (batch, s): (Batch, f64),
    multipliers: Option<(&[f64], &[f64], (f64, f64))>,
    (reads, (p_row, q_row)): (&mut [Report<B>], (&mut [f64], &mut [f64])),
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<()> {
    let (p_len, q_len) = multipliers.map_or((0, 0), |(p, q, _)| (p.len(), q.len()));
    if reads.len() != 2 * LINE.len() || p_row.len() < p_len || q_row.len() < q_len {
        return Err(Error::config(format!(
            "nevpt2 {class:?} rungs: {} reads and seed rows of {p_len} and {q_len} doubles at \
             least; given {} reads and rows of {} and {}",
            2 * LINE.len(),
            reads.len(),
            p_row.len(),
            q_row.len()
        )));
    }
    let one = takes_one_function(gpu, class, counts, inputs, host)?;
    let lens = shifted_lens(counts);
    let shifted_len: usize = lens.iter().sum();
    let (mut held, mut work) = split_at_mut(scratch, shifted_len);
    for (&(k, w), pair) in LINE.iter().zip(reads.chunks_mut(2)) {
        for (sign, read) in [1.0, -1.0].into_iter().zip(pair) {
            let t = sign * k * s;
            let c = sign * w / (2.0 * k * s);
            let (p, q, eta) = match multipliers {
                None => (&[][..], &[][..], (0.0, 0.0)),
                Some((p, q, (a, b))) => {
                    for (to, x) in p_row.iter_mut().zip(p) {
                        *to = c * x;
                    }
                    for (to, x) in q_row.iter_mut().zip(q) {
                        *to = c * x;
                    }
                    (&p_row[..p.len()], &q_row[..q.len()], (c * a, c * b))
                }
            };
            let seed = Seed::Fixed {
                p,
                q,
                r: &[],
                eta,
                one: Some(one),
            };
            let e_core = moved(inputs.e_core, along, t, |d| d.e_core);
            let e_virt = moved(inputs.e_virt, along, t, |d| d.e_virt);
            let shifted = scope!(trace, "rung shift");
            let (at_inputs, at_blocks) = shift(
                gpu,
                &lens,
                (blocks, inputs),
                along,
                t,
                &mut held,
                (&e_core, &e_virt),
            )?;
            drop(shifted);
            let _walk = scope!(trace, "rung walk");
            read.eta = fixed_into(
                gpu,
                class,
                counts,
                &at_blocks,
                (
                    &at_inputs,
                    [&mut read.norm[..], &mut read.h[..], &mut read.delta[..]],
                ),
                batch,
                seed,
                bars,
                (&mut *lambda, frozen),
                host,
                &mut work,
            )?;
        }
    }
    Ok(())
}

/// [`class_energy_hvp`] of `pass`'s class along `direction` but the empty
/// perturbers' ray's limit: the module's two terms with every empty
/// perturber at zero multipliers, and the class's line (its reads, for the
/// empty perturbers), none for Sijrs, a class not walked, or a direction
/// that moves nothing. Its errors are [`class_energy_hvp`]'s.
#[expect(
    clippy::disallowed_macros,
    reason = "the multipliers, a double a perturber, as the reverse's own finish"
)]
#[track_caller]
pub(super) fn class_hvp<D, B, L, H>(
    pass: &mut Pass<'_, '_, '_, B, L, H>,
    direction: &Along<'_, '_, D>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergy, Option<Line>, Option<Rounding>)>
where
    D: DeviceSlice<f64>,
    B: DeviceSlice<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let class = pass.class;
    if !walked(class, pass.counts) {
        return Ok((ClassEnergy::none(), None, None));
    }
    let shifted_len: usize = shifted_lens(pass.counts).iter().sum();
    let host_len = pass.host.as_ref().map_or(0, HostSlice::len);
    if scratch.len() < shifted_len + 8 || host_len < 8 {
        return Err(Error::config(format!(
            "nevpt2 {class:?} Hessian-vector product: its scratch is {} doubles and its host end \
             {host_len}, under the {} and 8 it takes before the reverse's",
            scratch.len(),
            shifted_len + 8
        )));
    }
    let sijrs = class == Class::Sijrs;
    let step = {
        let (_, mut work) = split_at_mut(scratch, shifted_len);
        line_step(
            pass.gpu,
            (pass.blocks, pass.inputs),
            (direction.blocks, direction.inputs),
            sijrs,
            pass.host,
            &mut work,
        )?
    };
    if sijrs {
        let (mut held, mut work) = split_at_mut(scratch, shifted_len);
        let energy = sijrs_hvp(pass, direction, step, &mut held, &mut work)?;
        return Ok((energy, None, None));
    }

    // The base point's reads, at zero multipliers.
    let none = Seed::Fixed {
        p: &[],
        q: &[],
        r: &[],
        eta: (0.0, 0.0),
        one: None,
    };
    let base = pass.fixed(none, scratch)?;
    let count = base.norm.len();
    let m = Multipliers::at(&base, std::array::from_fn(|_| vec![0.0; count]));
    let (dot, line) = pass.derivative(direction, step, &base, &m, scratch)?;
    pass.multipliers_tangent(&base, &m, &dot, scratch)?;
    let rounding = Rounding::largest(class, &base);
    let line = line
        .zip(step)
        .map(|(rungs, step)| Line { base, rungs, step });
    let energy = ClassEnergy {
        norm: m.norm,
        energy: m.energy,
        amplitudes: m.amplitudes,
    };
    Ok((energy, line, rounding))
}

impl<B, L, H> Pass<'_, '_, '_, B, L, H>
where
    B: DeviceSlice<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    /// The shifted passes along `direction` at the step `step`, none
    /// without one: the bars at the fixed multipliers `m` of the base
    /// point's reads `base`, and the reads' derivatives, both by the exact
    /// weights. It returns the derivatives and each rung's reads.
    #[expect(
        clippy::disallowed_macros,
        reason = "the reads' tangents, a double a perturber, as the reverse's own finish"
    )]
    #[track_caller]
    fn derivative<D: DeviceSlice<f64>>(
        &mut self,
        direction: &Along<'_, '_, D>,
        step: Option<f64>,
        base: &Report,
        m: &Multipliers,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<(Report, Option<Vec<Report>>)> {
        let class = self.class;
        let count = base.norm.len();
        let mut dot = Report {
            norm: vec![0.0; count],
            h: vec![0.0; count],
            delta: vec![0.0; count],
            eta: base.eta.map(|_| (0.0, 0.0)),
        };
        let mut line = None;
        if let Some(s) = step {
            let reads = rungs(self, direction, s, Some((&m.p, &m.q, m.eta)), scratch)?;
            for ((k, w), pair) in LINE.iter().zip(reads.chunks(2)) {
                for (sign, read) in [1.0, -1.0].iter().zip(pair) {
                    let t = sign * k * s;
                    let c = sign * w / (2.0 * k * s);
                    if read.norm.len() != count || read.eta.is_some() != base.eta.is_some() {
                        return Err(Error::numerical(format!(
                            "nevpt2 {class:?} Hessian-vector product: the walk at the rung {t:e} \
                             read {} perturbers{} where the base point read {count}{}",
                            read.norm.len(),
                            if read.eta.is_some() {
                                " as one function"
                            } else {
                                ""
                            },
                            if base.eta.is_some() {
                                " as one function"
                            } else {
                                ""
                            },
                        )));
                    }
                    for (to, from) in [
                        (&mut dot.norm, &read.norm),
                        (&mut dot.h, &read.h),
                        (&mut dot.delta, &read.delta),
                    ] {
                        for (d, x) in to.iter_mut().zip(from) {
                            *d += c * x;
                        }
                    }
                    if let (Some(d), Some(x)) = (dot.eta.as_mut(), read.eta) {
                        d.0 += c * x.0;
                        d.1 += c * x.1;
                    }
                }
            }
            line = Some(reads);
        }
        Ok((dot, line))
    }

    /// The base point's pass at the tangent of the multipliers `m` of its
    /// reads `base` along the reads' derivatives `dot`, R's included.
    #[expect(
        clippy::disallowed_macros,
        reason = "the multipliers' tangent, a double a perturber, as the reverse's own finish"
    )]
    #[track_caller]
    fn multipliers_tangent(
        &mut self,
        base: &Report,
        m: &Multipliers,
        dot: &Report,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let count = base.norm.len();
        let tangent = m.tangent(base, dot, std::array::from_fn(|_| vec![0.0; count]));
        let seed = Seed::Fixed {
            p: &tangent.p,
            q: &tangent.q,
            r: &tangent.r,
            eta: tangent.eta,
            one: None,
        };
        self.fixed(seed, scratch)?;
        Ok(())
    }
}

/// [`class_energy_hvp`] of Sijrs (the module's "Sijrs") at `pass`'s point
/// along `direction`: the six shifted passes of its reverse along Ḃ at
/// fixed ε at the step `step`, none when the direction moves no B, then its
/// bars' tangent along ε̇, analytic, which gives its norm and energy. The
/// shifted inputs go into `held`.
#[track_caller]
pub(super) fn sijrs_hvp<D, B, L, H>(
    pass: &mut Pass<'_, '_, '_, B, L, H>,
    direction: &Along<'_, '_, D>,
    step: Option<f64>,
    held: &mut PartMut<'_, f64>,
    work: &mut PartMut<'_, f64>,
) -> Result<ClassEnergy>
where
    D: DeviceSlice<f64>,
    B: DeviceSlice<f64>,
    L: DeviceSliceMut<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (blocks, inputs) = (pass.blocks, pass.inputs);
    let lens = shifted_lens(pass.counts);
    if let Some(s) = step {
        for (k, w) in LINE {
            for sign in [1.0, -1.0] {
                let t = sign * k * s;
                let (at_inputs, at_blocks) = shift(
                    pass.gpu,
                    &lens,
                    (blocks, inputs),
                    &[((direction.blocks, direction.inputs), 1.0)],
                    t,
                    held,
                    (inputs.e_core, inputs.e_virt),
                )?;
                let seed = Seed::Own {
                    weight: sign * w / (2.0 * k * s),
                    a: &[],
                };
                reverse(
                    pass.gpu,
                    Class::Sijrs,
                    pass.counts,
                    &at_blocks,
                    &at_inputs,
                    pass.batch,
                    seed,
                    pass.bars,
                    (&mut *pass.lambda, pass.frozen),
                    pass.host,
                    work,
                )?;
            }
        }
    }
    sijrs_along(
        pass.gpu,
        pass.counts,
        blocks,
        inputs,
        pass.batch,
        (direction.inputs.e_core, direction.inputs.e_virt),
        pass.bars,
        (&mut *pass.lambda, pass.frozen),
        pass.host,
        work,
    )
}

/// The finish's multipliers at one point, in the amplitudes' order, a
/// one-function class's block coefficients (a, b), and the class's norm,
/// energy and amplitudes there. Its rows are `B`'s, as [`Report`]'s.
pub(super) struct Multipliers<B = Vec<f64>> {
    pub(super) p: B,
    pub(super) q: B,
    pub(super) r: B,
    pub(super) eta: (f64, f64),
    pub(super) norm: f64,
    pub(super) energy: f64,
    pub(super) amplitudes: B,
}

impl<B: DerefMut<Target = [f64]>> Multipliers<B> {
    /// The finish's at what `base` read (the module's "The two terms") in
    /// the rows `[p, q, r, amplitudes]`, each overwritten: zero on a
    /// guarded perturber.
    #[debug_requires(
        rows.iter().all(|r| r.len() == base.norm.len()),
        "each row is a perturber's"
    )]
    pub(super) fn at(base: &Report<impl Deref<Target = [f64]>>, rows: [B; 4]) -> Self {
        let count = base.norm.len();
        let [mut p, mut q, mut r, mut amplitudes] = rows;
        for row in [&mut p, &mut q, &mut r, &mut amplitudes] {
            row.fill(0.0);
        }
        let mut m = Self {
            p,
            q,
            r,
            eta: (0.0, 0.0),
            norm: base.norm.iter().sum(),
            energy: 0.0,
            amplitudes,
        };
        if let Some((xy, s)) = base.eta {
            let eta = xy / s;
            let mut eta_bar = 0.0;
            for t in 0..count {
                let (n, c) = (base.norm[t], -1.0 / (base.delta[t] + eta));
                m.p[t] = c;
                m.r[t] = n * c * c;
                eta_bar += m.r[t];
                m.energy += n * c;
                m.amplitudes[t] = c;
            }
            let a = eta_bar / s;
            m.eta = (a, -2.0 * eta * a);
            return m;
        }
        for t in 0..count {
            let (n, h, delta) = (base.norm[t], base.h[t], base.delta[t]);
            if n.abs() <= NUMERICAL_ZERO {
                continue;
            }
            let d = n * delta + h;
            m.p[t] = -2.0 * n / d + n * n * delta / (d * d);
            m.q[t] = n * n / (d * d);
            m.r[t] = n * n * n / (d * d);
            m.energy -= n * n / d;
            m.amplitudes[t] = -n / d;
        }
        m
    }

    /// The multipliers' tangent at the reads `base` along the reads'
    /// derivatives `dot` in the rows `[p, q, r]`, each overwritten: the
    /// finish's 3 × 3 Hessian times (Ṅ, Ḣ, Δ̇), or a one-function class's
    /// through η (the module's "The two terms").
    #[debug_requires(
        rows.iter().all(|r| r.len() == base.norm.len()),
        "each row is a perturber's"
    )]
    pub(super) fn tangent<C: DerefMut<Target = [f64]>>(
        &self,
        base: &Report<impl Deref<Target = [f64]>>,
        dot: &Report<impl Deref<Target = [f64]>>,
        rows: [C; 3],
    ) -> Tangent<C> {
        let count = base.norm.len();
        let [mut p, mut q, mut r] = rows;
        for row in [&mut p, &mut q, &mut r] {
            row.fill(0.0);
        }
        let mut out = Tangent {
            p,
            q,
            r,
            eta: (0.0, 0.0),
        };
        if let (Some((xy, s)), Some((xy_dot, s_dot))) = (base.eta, dot.eta) {
            let eta = xy / s;
            let eta_dot = (xy_dot - eta * s_dot) / s;
            let mut eta_bar_dot = 0.0;
            for t in 0..count {
                let (n, c) = (base.norm[t], self.p[t]);
                let c_dot = c * c * (dot.delta[t] + eta_dot);
                out.p[t] = c_dot;
                out.r[t] = dot.norm[t] * c * c + 2.0 * n * c * c_dot;
                eta_bar_dot += out.r[t];
            }
            let eta_bar = self.eta.0 * s;
            let a_dot = eta_bar_dot / s - eta_bar * s_dot / (s * s);
            out.eta = (a_dot, -2.0 * (eta_dot * self.eta.0 + eta * a_dot));
            return out;
        }
        for t in 0..count {
            let (n, h, delta) = (base.norm[t], base.h[t], base.delta[t]);
            if n.abs() <= NUMERICAL_ZERO {
                continue;
            }
            let d = n * delta + h;
            let (d2, d3) = (d * d, d * d * d);
            let e_nn = -2.0 / d + 4.0 * n * delta / d2 - 2.0 * n * n * delta * delta / d3;
            let e_nh = 2.0 * n / d2 - 2.0 * n * n * delta / d3;
            let e_nd = 3.0 * n * n / d2 - 2.0 * n * n * n * delta / d3;
            let e_hh = -2.0 * n * n / d3;
            let e_hd = -2.0 * n * n * n / d3;
            let e_dd = -2.0 * n * n * n * n / d3;
            let (n_dot, h_dot, d_dot) = (dot.norm[t], dot.h[t], dot.delta[t]);
            out.p[t] = e_nn * n_dot + e_nh * h_dot + e_nd * d_dot;
            out.q[t] = e_nh * n_dot + e_hh * h_dot + e_hd * d_dot;
            out.r[t] = e_nd * n_dot + e_hd * h_dot + e_dd * d_dot;
        }
        out
    }
}

/// The multipliers' tangent, as [`Multipliers`]' fields.
pub(super) struct Tangent<B = Vec<f64>> {
    pub(super) p: B,
    pub(super) q: B,
    pub(super) r: B,
    pub(super) eta: (f64, f64),
}
