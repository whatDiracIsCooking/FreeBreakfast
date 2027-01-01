//! Holds what more than one QD product's walk takes: the zero seed, a pair's norm
//! walk's bars and rungs, and Sijrs's product at tr W.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, PartMut, split_at_mut,
};
use fb_core_gpu::scope;

use super::multipliers::Dotted;
use crate::class::{Batch, Class};
use crate::inputs::{EnergyBars, EnergyInputs};
use crate::integrals::{Counts, MoBlocks};
use crate::intermediates::adjoint::whole_mut;
use crate::nevpt2::sc::ClassEnergy;
use crate::nevpt2::sc_adjoint::{Seed, reverse, reverse_into, sijrs_along};
use crate::nevpt2::sc_hvp::{LINE, line_step, moved, shift, shifted_lens};

/// The fixed seed at no multiplier: the walk's reads alone.
pub(in crate::nevpt2) const ZERO: Seed<'static> = Seed::Fixed {
    p: &[],
    q: &[],
    r: &[],
    eta: (0.0, 0.0),
    one: None,
};

/// `f` over the bars a pair's norm walk adds onto: `shared`'s shared
/// fields and the transition dm1, dm2 and dm3 laid in `dms`. No norm term
/// reads h1e, h2e, f3ca or f3ac, so those are never written.
pub(in crate::nevpt2) fn with_pair<R>(
    shared: &mut EnergyBars<'_>,
    dms: &mut PartMut<'_, f64>,
    act: usize,
    f: impl FnOnce(&mut EnergyBars<'_>) -> Result<R>,
) -> Result<R> {
    let (mut dm1, mut rest) = split_at_mut(dms, act * act);
    let (mut dm2, mut dm3) = split_at_mut(&mut rest, act.pow(4));
    let mut on = EnergyBars {
        h1e: whole_mut(&mut shared.h1e),
        h2e: whole_mut(&mut shared.h2e),
        h1e_v_sr: whole_mut(&mut shared.h1e_v_sr),
        h1e_v_si: whole_mut(&mut shared.h1e_v_si),
        h1e_v_sir: whole_mut(&mut shared.h1e_v_sir),
        dm1: whole_mut(&mut dm1),
        dm2: whole_mut(&mut dm2),
        dm3: whole_mut(&mut dm3),
        f3ca: whole_mut(&mut shared.f3ca),
        f3ac: whole_mut(&mut shared.f3ac),
        e_core: &mut *shared.e_core,
        e_virt: &mut *shared.e_virt,
    };
    f(&mut on)
}

/// One ordered pair's six shifted norm passes of `class` along `along` at
/// the step `s`, each seeded with `bar` at its rung's weight (`bar` empty:
/// the reads alone), over the pair's `entry` at `blocks`: T's derivative
/// along the line by the exact weights added onto `t_dot`, and where
/// given, T's second table at the point's `at` into its row ([`second`]'s
/// weights, the rungs in [`LINE`]'s order, + then −). Each rung's T is
/// read into `read` and its seed scaled into `scaled`, each row the
/// class's perturbers long (`scaled` at least `bar`'s).
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[expect(
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub(in crate::nevpt2) fn pair_rungs_into<
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
>(
    gpu: &GpuResources,
    (class, counts, batch, lens): (Class, &Counts, Batch, &[usize; 15]),
    (blocks, entry): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    (along, s): ((&MoBlocks<D>, &EnergyInputs<'_>), f64),
    bar: &[f64],
    (t_dot, mut t_uu): (&mut [f64], Option<(&[f64], &mut [f64])>),
    (read, scaled): (&mut [f64], &mut [f64]),
    on: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Status {
    const W: [f64; 3] = [270.0, -27.0, 2.0];
    if let Some((at, out)) = t_uu.as_mut() {
        for (o, x) in out.iter_mut().zip(*at) {
            *o = -490.0 * x;
        }
    }
    let (mut held, mut rest) = split_at_mut(work, lens.iter().sum());
    let mut r = 0;
    for (k, weight) in LINE {
        for sign in [1.0, -1.0] {
            let t = sign * k * s;
            let coefficient = sign * weight / (2.0 * k * s);
            for (to, b) in scaled.iter_mut().zip(bar) {
                *to = coefficient * b;
            }
            let line = [(along, 1.0)];
            let e_core = moved(entry.e_core, &line, t, |d| d.e_core);
            let e_virt = moved(entry.e_virt, &line, t, |d| d.e_virt);
            let (at_inputs, at_blocks) = shift(
                gpu,
                lens,
                (blocks, entry),
                &line,
                t,
                &mut held,
                (&e_core, &e_virt),
            )?;
            reverse_into(
                gpu,
                class,
                counts,
                &at_blocks,
                (&at_inputs, &mut *read),
                batch,
                Seed::Transition(&scaled[..bar.len()]),
                on,
                (&mut *lambda, frozen),
                host,
                &mut rest,
            )?;
            for (d, v) in t_dot.iter_mut().zip(&*read) {
                *d += coefficient * v;
            }
            if let Some((_, out)) = t_uu.as_mut() {
                for (o, x) in out.iter_mut().zip(&*read) {
                    *o += W[r / 2] * x;
                }
            }
            r += 1;
        }
    }
    if let Some((_, out)) = t_uu {
        out.iter_mut().for_each(|o| *o /= 180.0 * s * s);
    }
    Ok(())
}

/// What [`sijrs_at_trace`] reads beside the first entry: the point's
/// blocks, their tangents along the direction and the weight.
pub(super) struct SijrsLine<'a, S, D> {
    counts: &'a Counts,
    blocks: &'a MoBlocks<S>,
    dot_blocks: &'a MoBlocks<D>,
    batch: Batch,
    frozen: usize,
    trace: f64,
}

impl<'a, S, D> SijrsLine<'a, S, D> {
    /// The line through `blocks` along `dot_blocks` at the weight `trace`,
    /// tr W.
    pub(super) fn new(
        counts: &'a Counts,
        blocks: &'a MoBlocks<S>,
        dot_blocks: &'a MoBlocks<D>,
        batch: Batch,
        frozen: usize,
        trace: f64,
    ) -> Self {
        Self {
            counts,
            blocks,
            dot_blocks,
            batch,
            frozen,
            trace,
        }
    }
}

/// Sijrs's share of a pair walk's product along `line`, its blocks' and
/// the first `entry`'s tangents (the module's "The walk"): Sijrs reads no
/// RDM, so its bars are the one-state product's at weight `trace`, tr W,
/// onto `on` and Λ. Along Ḃ at fixed ε by the shifted passes, exact by
/// degree; along ε̇ analytically, at `trace` ε̇. `work` holds
/// [`crate::nevpt2::sc_hvp::hvp_scratch`]'s for Sijrs. It returns Sijrs's energy at
/// the point's entry, as the forward's.
#[track_caller]
pub(super) fn sijrs_at_trace<
    S: DeviceSlice<f64>,
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
>(
    gpu: &GpuResources,
    line: &SijrsLine<'_, S, D>,
    entry: Dotted<&EnergyInputs<'_>>,
    on: &mut EnergyBars<'_>,
    lambda: &mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Result<ClassEnergy> {
    let &SijrsLine {
        counts,
        blocks,
        dot_blocks,
        batch,
        frozen,
        trace,
    } = line;
    let Dotted { at: inputs, dot } = entry;
    let along = (dot_blocks, dot);
    let _sijrs = scope!("sijrs");
    let lens = shifted_lens(counts);
    if let Some(s) = line_step(gpu, (blocks, inputs), along, true, host, work)? {
        let (mut held, mut rest) = split_at_mut(work, lens.iter().sum());
        for (k, weight) in LINE {
            for sign in [1.0, -1.0] {
                let t = sign * k * s;
                let (at_inputs, at_blocks) = shift(
                    gpu,
                    &lens,
                    (blocks, inputs),
                    &[(along, 1.0)],
                    t,
                    &mut held,
                    (inputs.e_core, inputs.e_virt),
                )?;
                let seed = Seed::Own {
                    weight: trace * sign * weight / (2.0 * k * s),
                    a: &[],
                };
                reverse(
                    gpu,
                    Class::Sijrs,
                    counts,
                    &at_blocks,
                    &at_inputs,
                    batch,
                    seed,
                    on,
                    (&mut *lambda, frozen),
                    host,
                    &mut rest,
                )?;
            }
        }
    }
    let scaled = |x: &[f64]| -> Vec<f64> { x.iter().map(|v| trace * v).collect() };
    let (e_core, e_virt) = (scaled(along.1.e_core), scaled(along.1.e_virt));
    sijrs_along(
        gpu,
        counts,
        blocks,
        inputs,
        batch,
        (&e_core, &e_virt),
        on,
        (&mut *lambda, frozen),
        host,
        work,
    )
}

/// `x` as the BLAS's 32-bit extent, or `who`'s `InvalidConfig`.
///
/// Not `blas_extent`: this refusal is `InvalidConfig`, `blas_extent`'s
/// `Unsupported`.
pub(super) fn in_dispatch(who: &str, x: usize) -> Result<i32> {
    i32::try_from(x)
        .map_err(|_| Error::config(format!("{who}: {x} is past the BLAS's 32-bit dispatch")))
}
