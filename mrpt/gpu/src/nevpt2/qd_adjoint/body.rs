//! Holds the entries' one body: the rooms checked and zeroed, the
//! builders once, and the reverse handed each seed's bars and outputs.

use std::ops::DerefMut;

use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, Part, PartMut, part_mut,
};
use fb_core_gpu::scope;
use fb_mcscf::cut;

use super::adjoint::{WalkOnto, other_target};
use super::entries::{Handoff, QdAdjoint, SeedHandoff};
#[cfg(doc)]
use super::entries::{qd_adjoint, qd_adjoint_rows, qd_adjoint_streamed};
use super::forward::{Inputs, QdBuilt, build, held};
#[cfg(doc)]
use super::forward::{builders, builders_streamed};
use super::reverse::{Reverse, Stage};
use super::sizes::{
    adjoint_scratch, arrays_len, handoff_len, handoff_work, held_len, own_lens, own_scratch,
    streamed_lens, streamed_scratch,
};
use crate::functional::{Functional, LambdaAt};
use crate::inputs::EnergyBars;
use crate::integrals::{BMo, Streamed, lent};

/// The rooms an adjoint works in: the arrays, the bars, the scratch and
/// the pinned host end.
pub(super) struct Rooms<'r, A, B, S, H> {
    pub(super) arrays: &'r mut A,
    pub(super) bars: &'r mut B,
    pub(super) scratch: &'r mut S,
    pub(super) host: &'r mut Option<H>,
}

/// One adjoint's three outputs as its entry is given them: h̄, Λ and ȳ.
pub(super) struct Targets<'r, 'l, P, Y> {
    pub(super) h_bar: &'r mut P,
    pub(super) lambda: LambdaAt<'l>,
    pub(super) y: &'r mut Y,
}

/// [`qd_adjoint`]'s and [`qd_adjoint_rows`]' body: the walk onto the whole
/// Λ where Λ is on gpu0, else onto the block bars.
#[track_caller]
pub(super) fn adjoint_at<H, T>(
    at: &Inputs<'_, '_, impl DeviceSlice<f64>>,
    b_mo: BMo<'_>,
    walk: impl FnOnce(
        &QdBuilt<'_>,
        &mut [EnergyBars<'_>],
        WalkOnto<'_, '_, H>,
        &mut Handoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    rooms: Rooms<
        '_,
        impl DeviceSliceMut<f64>,
        impl DeviceSliceMut<f64>,
        impl DeviceSliceMut<f64>,
        H,
    >,
    targets: Targets<'_, '_, impl DeviceSliceMut<f64>, impl DeviceSliceMut<f64>>,
) -> Result<QdAdjoint<T>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    adjoint_in(
        at,
        Some(b_mo),
        |qd, _, bars, onto, handoff, host, scratch| walk(qd, bars, onto, handoff, host, scratch),
        rooms,
        targets,
        None,
        None,
    )
}

/// [`adjoint_at`], or, with a `stage`, [`qd_adjoint_streamed`]'s: the
/// streamed builders, the walk handed the streamed source over the stage.
/// With `forward`, the ε_SA of a [`builders`] (or, streamed,
/// [`builders_streamed`]) call that left `arrays` as they are, over these
/// integrals, strings, vectors and weights, the arrays are read as that
/// call left them and not built again. [`adjoint_in_seeds`] at one seed.
#[track_caller]
pub(super) fn adjoint_in<H, T>(
    at: &Inputs<'_, '_, impl DeviceSlice<f64>>,
    b_mo: Option<BMo<'_>>,
    walk: impl FnOnce(
        &QdBuilt<'_>,
        Option<&Streamed<'_, H>>,
        &mut [EnergyBars<'_>],
        WalkOnto<'_, '_, H>,
        &mut Handoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    rooms: Rooms<
        '_,
        impl DeviceSliceMut<f64>,
        impl DeviceSliceMut<f64>,
        impl DeviceSliceMut<f64>,
        H,
    >,
    targets: Targets<'_, '_, impl DeviceSliceMut<f64>, impl DeviceSliceMut<f64>>,
    stage: Option<Stage<'_, '_, H>>,
    forward: Option<Vec<f64>>,
) -> Result<QdAdjoint<T>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let Targets { h_bar, lambda, y } = targets;
    let (h_len, y_len) = (h_bar.len(), y.len());
    let mut outs = [(part_mut(h_bar, 0, h_len), lambda, part_mut(y, 0, y_len))];
    let (walked, epsilon, mut each) = adjoint_in_seeds(
        at.gpu,
        at.f,
        at.weights,
        (at.h_mo, b_mo),
        at.strings,
        (at.vectors, at.parity),
        |qd, source, sets, ontos, handoff, host, scratch| {
            let onto = ontos.into_iter().next().ok_or_else(other_target)?;
            let bars = sets.first_mut().ok_or_else(other_target)?;
            let mut one =
                |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| handoff(0, bra, ket, got);
            walk(qd, source, bars, onto, &mut one, host, scratch)
        },
        (rooms.arrays, rooms.bars),
        &mut outs,
        rooms.host,
        stage,
        rooms.scratch,
        forward,
    )?;
    let (gamma_bar, weight_bars) = each.swap_remove(0);
    Ok(QdAdjoint {
        walked,
        epsilon,
        gamma_bar,
        weight_bars,
    })
}

/// What [`adjoint_in_seeds`] returns: the walk's result, ε_SA, and each
/// seed's γ̄_SA and ⟨γ̄_SA, γ_r⟩ a root.
pub(in crate::nevpt2) type Seeded<T> = (T, Vec<f64>, Vec<(Vec<f64>, Vec<f64>)>);

/// The walk's result and each seed's γ̄_SA and ⟨γ̄_SA, γ_r⟩ a root.
pub(super) type SeedsBack<T> = (T, Vec<(Vec<f64>, Vec<f64>)>);

/// One seed's h̄, Λ and ȳ, [`qd_adjoint`]'s three outputs.
pub(in crate::nevpt2) type Out<'a> = (PartMut<'a, f64>, LambdaAt<'a>, PartMut<'a, f64>);

/// [`adjoint_in`] over several seeds, one walk: the builders once,
/// then `walk` handed each seed's bar sets and Λ target, one a seed, and
/// the seeded hand-off, each seed's pairs folded onto its own ȳ; then each
/// seed's builders backwards in turn onto its own h̄, Λ and ȳ (`outs`, one
/// a seed, every Λ of one kind). `bars` holds `outs.len()` times
/// [`arrays_len`]'s second count (streamed, [`streamed_lens`]'), one
/// seed's after another. Streamed, each of the stage's two bar slots is
/// carved into a sub-slot a seed and the source's runs capped at one.
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub(in crate::nevpt2) fn adjoint_in_seeds<H, T>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    (h_mo, b_in): (Part<'_, f64>, Option<BMo<'_>>),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    walk: impl FnOnce(
        &QdBuilt<'_>,
        Option<&Streamed<'_, H>>,
        &mut [&mut [EnergyBars<'_>]],
        Vec<WalkOnto<'_, '_, H>>,
        &mut SeedHandoff<'_>,
        &mut Option<H>,
        &mut PartMut<'_, f64>,
    ) -> Result<T>,
    (arrays, bars): (&mut impl DeviceSliceMut<f64>, &mut impl DeviceSliceMut<f64>),
    outs: &mut [Out<'_>],
    host: &mut Option<H>,
    stage: Option<Stage<'_, '_, H>>,
    scratch: &mut impl DeviceSliceMut<f64>,
    forward: Option<Vec<f64>>,
) -> Result<Seeded<T>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let at = Inputs {
        gpu,
        f,
        weights,
        h_mo,
        strings,
        vectors,
        parity,
    };
    let streamed = stage.is_some();
    let k = outs.len();
    let b_len = f.counts.aux * f.n_mo() * f.n_mo();
    let n = weights.len();
    let a = f.counts.act;
    let n_det = at.n_det();
    let slots = stage.as_ref().map(|(stage, _)| stage.slots.len());
    let room = host.as_ref().map_or(0, HostSlice::len);
    let (bars_len, handoff) = checked(&at, outs, slots, bars.len(), scratch.len(), room)?;
    zeroed(gpu, f, outs, streamed)?;
    let mut bars = part_mut(bars, 0, k * bars_len);
    gpu.stream().zero(&mut bars)?;
    let qd = if let Some(epsilon) = forward {
        held(f, streamed, n, arrays, epsilon)?
    } else {
        let _builders = scope!("qd builders");
        let b_mo = match (b_in, &stage) {
            (Some(b_mo), _) => b_mo,
            (None, Some((_, b))) => BMo::Host(lent(b.end, b_len)?),
            (None, None) => return Err(Error::config("nevpt2 QD adjoint: no B")),
        };
        build(&at, streamed, b_mo, arrays, host, scratch)?
    };
    let shape = qd.built.shape;
    let lens: Vec<usize> = (0..k)
        .flat_map(|_| {
            shape
                .lens()
                .into_iter()
                .chain((0..n).flat_map(|_| own_lens(a)))
        })
        .collect();
    let at = Reverse {
        gpu,
        f,
        weights,
        strings,
        n_det,
        parity,
        qd: &qd,
        vectors,
        handoff,
    };
    let epsilon = qd.built.epsilon.clone();
    let (walked, each) = cut(
        bars,
        &lens,
        Vec::new(),
        |runs: &mut [PartMut<'_, f64>]| at.reverse(walk, runs, outs, host, stage, scratch),
    )?;
    Ok((walked, epsilon, each))
}

/// [`adjoint_in_seeds`]' checks, before anything is enqueued: the seeds'
/// Λ of one kind, streamed by its rows over bar sub-slots of a row each
/// (`slots` the stage's four slots' doubles), the bars and each ȳ at their
/// lengths, and the scratch and the host end (`room`) at what a tile of
/// one determinant takes. It returns a seed's bars' length and the
/// hand-off's front of the scratch.
fn checked(
    at: &Inputs<'_, '_, impl DeviceSlice<f64>>,
    outs: &[Out<'_>],
    slots: Option<usize>,
    bars: usize,
    scratch: usize,
    room: usize,
) -> Result<(usize, usize)> {
    let Inputs {
        f,
        weights,
        vectors,
        parity,
        ..
    } = *at;
    let streamed = slots.is_some();
    let k = outs.len();
    let device = |o: &Out<'_>| matches!(o.1, LambdaAt::Device(_));
    if k == 0 || outs.iter().any(|o| device(o) != device(&outs[0])) {
        return Err(Error::config(format!(
            "nevpt2 QD adjoint: {k} seeds, every Λ of one kind"
        )));
    }
    // Streamed, each seed's bar sub-slot, a k-th of a bar slot, holds a row
    // of B_cv's and of B_vc's.
    if let Some(slots) = slots {
        let c = &f.counts;
        let (sub, row) = (slots / 4 / k, c.aux * c.core.max(c.virt));
        if sub < row {
            return Err(Error::config(format!(
                "nevpt2 QD streamed adjoint: {k} seeds' bar sub-slots of {sub} doubles, under \
                 one row of B_cv's or B_vc's {row}"
            )));
        }
    }
    if streamed && !matches!(outs[0].1, LambdaAt::Rows(_)) {
        return Err(Error::config(
            "nevpt2 QD streamed adjoint: Λ is whole on gpu0, not by its rows",
        ));
    }
    let n = weights.len();
    let a = f.counts.act;
    let n_det = at.n_det();
    let (_, bars_len) = match streamed {
        true => streamed_lens(f, n),
        false => arrays_len(f, n),
    };
    let y_len = outs.iter().map(|o| o.2.len()).find(|&l| l != vectors.len());
    if bars < k * bars_len || y_len.is_some() {
        return Err(Error::config(format!(
            "nevpt2 QD adjoint: the bars are {bars} doubles and a seed's ȳ {}, for the {k} seeds' \
             {bars_len} each and the vectors' {} {n} roots take",
            y_len.unwrap_or(vectors.len()),
            vectors.len()
        )));
    }
    // The hand-off's front of the scratch through the walk: streamed, every
    // pair's bars, folded after it in the walk's room; else its copies and
    // its work, each pair folded as it comes.
    let (handoff, need) = if streamed {
        let held = k * held_len(a, n);
        let (need, pinned) = streamed_scratch(f, n, k, (1, parity), (0, 0))?;
        let need = need
            .max(own_scratch(f, n_det, 1, true, parity)?)
            .max(held + handoff_work(f, n_det)?);
        (held, (need, pinned))
    } else {
        let handoff = handoff_len(f, n_det)?;
        let (need, pinned) = adjoint_scratch(f, 1, (0, 0))?;
        let need = need.max(handoff + own_scratch(f, n_det, 1, false, parity)?);
        (handoff, (need, pinned))
    };
    let (need, pinned) = need;
    if scratch < need || room < pinned {
        return Err(Error::config(format!(
            "nevpt2 QD adjoint: the scratch is {scratch} doubles and the host end {room}, under \
             the {need} and {pinned} a tile of one determinant takes"
        )));
    }
    Ok((bars_len, handoff))
}

/// Zeroes each seed's h̄, Λ and ȳ: a Λ by its rows only streamed, where
/// the core's runs add onto it before its rows are formed.
fn zeroed(gpu: &GpuResources, f: &Functional, outs: &mut [Out<'_>], streamed: bool) -> Status {
    let stream = gpu.stream();
    for (h_bar, lambda, y) in outs.iter_mut() {
        stream.zero(h_bar)?;
        match lambda {
            LambdaAt::Device(lambda) => stream.zero(lambda)?,
            // Streamed, the core's runs add onto Λ before its rows are formed.
            LambdaAt::Rows(lambda) if streamed => lambda.zero(gpu, f.n_mo() * f.counts.aux)?,
            LambdaAt::Rows(_) => {}
        }
        stream.zero(y)?;
    }
    Ok(())
}
