//! Runs one class's reverse walk and the eight classes', each batch
//! fitted through a kept plan of its scratch and host end.
//!
//! **The batch** is the forward's ([`super::sc`], "The batch"): a given
//! width, 0 the whole extent, or the widest the scratch and the host end
//! hold, fitted by the forward's own fit over the reverse's layout.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut};

use super::back::{Back, Seeded};
use super::bars::EnergyBars;
use super::einsum_bars::term_adjoint_scratch;
use super::finish::{OWN, Report, Seed};
use super::qd::eight;
use super::sc::{
    ClassEnergies, ClassEnergy, EnergyInputs, Plan, builds, extent, fit, h_terms, h1e_v_dims,
    norm_terms, one_function, perturbers, slab_dims, slabs, src_dims, table_count, walked,
    whole_count,
};
use super::sweep::rows_adjoint_scratch;
use crate::class::{Batch, Class};
use crate::integrals::{BlockSource, Counts, ExtBlock, LambdaTarget};
use crate::intermediates::quadratic_scratch;

/// Returns the `(device, pinned)` doubles of scratch
/// [`class_energy_adjoint`] takes for `class` over `counts` at `batch`.
///
/// [`Batch::Budget`]'s least is a batch of one. They are the class's
/// intermediates and their bars, then the larger of their builds' and
/// their reverse's scratch (a slice-add's fdm2 bar among it), and the
/// walk's (its slabs and their bars, Si's dense `h1e_v` and its bar, its
/// tables and multipliers, its contractions and their adjoints); pinned,
/// its tables and a seed's multipliers beside them, and what the
/// one-function test reads.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::{Batch, Class};
/// use fb_mrpt::nevpt2::sc_adjoint::adjoint_scratch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (whole, _) = adjoint_scratch(Class::Sij, &counts, Batch::Width(0)).unwrap();
/// let (one, _) = adjoint_scratch(Class::Sij, &counts, Batch::Budget).unwrap();
/// assert!(one <= whole);
/// ```
///
/// # Errors
/// `InvalidConfig` for a contraction past the BLAS's 32-bit dispatch.
pub fn adjoint_scratch(class: Class, counts: &Counts, batch: Batch) -> Result<(usize, usize)> {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    reverse_plan(class, counts, width, 1).map(|p| (p.device, p.pinned))
}

/// The most plans [`PLANS`] keeps on a thread before it starts again:
/// a bound on its few kilobytes, never a tuning, since a run plans a
/// few classes at a few widths. The table is bounded only: no step's
/// end clears it, as one clears the einsum's lowerings.
const PLANS_KEPT: usize = 1 << 10;

thread_local! {
    /// Each [`reverse_plan`] made on this thread, by its arguments: a
    /// batch's fit asks for the same plans at every walk.
    static PLANS: RefCell<HashMap<(Class, Counts, usize, usize), Plan>> =
        RefCell::new(HashMap::new());
}

/// The reverse walk of `class` at a batch of `width`, 0 the whole extent,
/// over `seeds` seeds: each seed's intermediates' bars and Srsi's whole
/// multipliers beside the one walk's, whose slabs' bars, tables'
/// multipliers and work each seed takes in turn. Sijrs's takes no more:
/// its seeds share the slab's bar and the orbital energies' sums.
pub(super) fn reverse_plan(
    class: Class,
    counts: &Counts,
    width: usize,
    seeds: usize,
) -> Result<Plan> {
    let key = (class, *counts, width, seeds);
    if let Some(plan) = PLANS.with_borrow(|kept| kept.get(&key).copied()) {
        return Ok(plan);
    }
    let plan = (|| -> Result<Plan> {
        let (n, nc, nv) = (counts.act, counts.core, counts.virt);
        let extent = extent(class, counts);
        let step = if width == 0 {
            extent
        } else {
            width.min(extent)
        }
        .max(1);
        if !walked(class, counts) {
            return Ok(Plan {
                step,
                device: 0,
                pinned: 0,
            });
        }
        let slab_len = |b: ExtBlock| slab_dims(b, counts, step).iter().product::<usize>();
        if class == Class::Sijrs {
            let len = slab_len(ExtBlock::Sijrs);
            let run = nc * step * nv;
            return Ok(Plan {
                step,
                device: 3 * len + nc * nv * nv + nc + 2 + 2 * run + nc * step + nc + nv,
                pinned: (nc * nv * nv).max(run).max(nc + nv).max(2),
            });
        }
        let made: usize = builds(class).iter().map(|b| b.len(n)).sum();
        let mut build = 0;
        for &b in builds(class) {
            build = build.max(b.scratch(n)?).max(rows_adjoint_scratch(b, n)?);
        }
        let whole = whole_count(class, counts);
        let count = table_count(class, counts, step);
        let mut work = 0;
        for &b in slabs(class) {
            work = work.max(b.scratch(counts, step));
        }
        for &(spec, _, srcs) in norm_terms(class).iter().chain(h_terms(class)) {
            let dims: Vec<Vec<usize>> = srcs
                .iter()
                .map(|&s| src_dims(class, counts, step, s))
                .collect();
            let refs: Vec<&[usize]> = dims.iter().map(Vec::as_slice).collect();
            work = work.max(quadratic_scratch(spec, &refs)?);
            work = work.max(term_adjoint_scratch(spec, &refs)?);
        }
        let slabs_len: usize = slabs(class).iter().map(|&b| slab_len(b)).sum();
        // Si's batch of h1e_v laid dense, and its bar.
        let copy = h1e_v_dims(class, counts, step).1;
        let walk = 2 * slabs_len + 2 * copy + 4 * count + work;
        // The step's tables, or Srsi's whole ones, and a seed's
        // multipliers beside them; what the one-function test reads.
        let (pinned, eta) = match one_function(class) {
            Some(_) => ((4 * count).max(n * n).max(2), n.pow(4) + 2),
            None => (4 * count.max(whole), 0),
        };
        Ok(Plan {
            step,
            device: (1 + seeds) * made + 2 * (1 + seeds) * whole + build.max(walk).max(eta),
            pinned,
        })
    })()?;
    PLANS.with_borrow_mut(|kept| {
        if kept.len() >= PLANS_KEPT {
            kept.clear();
        }
        kept.insert(key, plan);
    });
    Ok(plan)
}

/// Returns the norm, energy and amplitudes of `class` for the state
/// `inputs`, and adds the class energy's raw partial derivatives onto
/// `bars` and onto Λ (the module's "The walk backwards").
///
/// The first three are over the MO blocks `blocks` on gpu0, as
/// [`class_energy`] gives them; `lambda` is the Λ target
/// ([`LambdaTarget`]), Λ `[p][q][Q]` over every orbital and the frozen
/// orbitals before the correlated frame `counts` counts, or the block
/// bars. Its slabs are walked `batch` of the batch axis at a time, each
/// read back through the host end `host`; `scratch` and `host` hold
/// [`adjoint_scratch`]'s doubles. It synchronizes a few times a slab.
///
/// # Errors
/// `InvalidConfig` for `scratch` or `host` under [`adjoint_scratch`]'s, or a contraction past the BLAS's
/// 32-bit dispatch, before anything is enqueued; an intermediate's, a
/// slab's, a contraction's, a copy's or a divide's failure.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(
    inputs.h1e.len() == counts.act.pow(2)
        && inputs.h2e.len() == counts.act.pow(4)
        && inputs.dm1.len() == counts.act.pow(2)
        && inputs.dm2.len() == counts.act.pow(4)
        && inputs.delta.len() == counts.act.pow(2),
    "the active arrays are n_act², n_act⁴"
)]
#[debug_requires(
    matches!(class, Class::Sijrs | Class::Sijr | Class::Srsi)
        || inputs.dm3.len() == counts.act.pow(6),
    "Sr's, Si's, Srs's, Sij's and Sir's dm3 is n_act⁶"
)]
#[debug_requires(
    !matches!(class, Class::Sr | Class::Si)
        || (inputs.f3ca.len() == counts.act.pow(6) && inputs.f3ac.len() == counts.act.pow(6)),
    "Sr's and Si's f3ca and f3ac are n_act⁶"
)]
#[debug_requires(
    inputs.h1e_v_sr.len() == counts.virt * counts.act
        && inputs.h1e_v_si.len() == counts.act * counts.core
        && inputs.h1e_v_sir.len() == counts.virt * counts.core,
    "the h1e_v are n_virt n_act, n_act n_core and n_virt n_core"
)]
#[debug_requires(
    bars.h1e.len() == inputs.h1e.len()
        && bars.h2e.len() == inputs.h2e.len()
        && bars.h1e_v_sr.len() == inputs.h1e_v_sr.len()
        && bars.h1e_v_si.len() == inputs.h1e_v_si.len()
        && bars.h1e_v_sir.len() == inputs.h1e_v_sir.len()
        && bars.dm1.len() == inputs.dm1.len()
        && bars.dm2.len() == inputs.dm2.len()
        && bars.dm3.len() == inputs.dm3.len()
        && bars.f3ca.len() == inputs.f3ca.len()
        && bars.f3ac.len() == inputs.f3ac.len()
        && bars.e_core.len() == inputs.e_core.len()
        && bars.e_virt.len() == inputs.e_virt.len(),
    "each bar is its field's length"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy's, and the bars and Λ"
)]
#[track_caller]
pub fn class_energy_adjoint<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    bars: &mut EnergyBars<'_>,
    lambda: impl LambdaTarget,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    reverse(
        gpu, class, counts, blocks, inputs, batch, OWN, bars, lambda, host, scratch,
    )
}

/// [`class_energy_adjoint`]'s body, from `seed`: the state's own entry at
/// a weight and with its denominators' bars, or a transition entry's
/// norms against their bars. Its errors are [`class_energy_adjoint`]'s.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's and the seed"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the amplitudes it hands back, a double a perturber, as the forward's"
)]
#[track_caller]
pub(in crate::nevpt2) fn reverse<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    seed: Seed<'_>,
    bars: &mut EnergyBars<'_>,
    lambda: impl LambdaTarget,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    let kept = !matches!(seed, Seed::Fixed { .. });
    let mut amplitudes = vec![0.0; usize::from(kept) * perturbers(class, counts)];
    let mut energy = reverse_into(
        gpu,
        class,
        counts,
        blocks,
        (inputs, &mut amplitudes),
        batch,
        seed,
        bars,
        lambda,
        host,
        scratch,
    )?;
    energy.amplitudes = amplitudes;
    Ok(energy)
}

/// [`reverse`] with the amplitudes (a transition entry's packed norms)
/// written into `amplitudes`, the class's [`perturbers`] long or empty and
/// then not written, and none in the energy it returns. Its errors are
/// [`reverse`]'s, and `InvalidConfig` for `amplitudes` neither.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's and the seed"
)]
#[track_caller]
pub(in crate::nevpt2) fn reverse_into<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    (inputs, amplitudes): (&EnergyInputs<'_>, &mut [f64]),
    batch: Batch,
    seed: Seed<'_>,
    bars: &mut EnergyBars<'_>,
    mut lambda: impl LambdaTarget,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    let (bars, lambda) = (
        std::slice::from_mut(bars),
        std::slice::from_mut(&mut lambda),
    );
    let mut got = run(
        gpu,
        class,
        counts,
        blocks,
        (inputs, amplitudes, Default::default()),
        batch,
        &[seed],
        bars,
        lambda,
        host,
        scratch,
    )?;
    Ok(got.swap_remove(0).0)
}

/// [`reverse`] over `seeds`, one walk: each seed's bars added onto its own
/// of `bars` and its own of the Λ targets `lambdas`, the slabs, the
/// intermediates and the tables formed once and each seed's finish, terms
/// and intermediates backwards taken in turn; Sijrs's slab once, its bar
/// onto each seed's Λ but at a weight of zero. Every seed is of one kind,
/// [`Seed::Own`] or [`Seed::Transition`], and the walk's norm and energy
/// come back once for each, the same, their amplitudes empty. Its errors
/// are [`class_energy_adjoint`]'s, and `InvalidConfig` for no seed, seeds
/// of two kinds, or `bars` or `lambdas` not one a seed.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's and the seeds"
)]
#[track_caller]
pub(in crate::nevpt2) fn reverse_seeds<H, L>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    seeds: &[Seed<'_>],
    bars: &mut [EnergyBars<'_>],
    lambdas: &mut [L],
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<ClassEnergy>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    L: LambdaTarget,
{
    if seeds.iter().any(|s| matches!(s, Seed::Fixed { .. })) {
        return Err(Error::config(format!(
            "nevpt2 {class:?} reverse: fixed multipliers are one seed's, `fixed`'s"
        )));
    }
    let entry = (inputs, &mut [][..], Default::default());
    let got = run(
        gpu, class, counts, blocks, entry, batch, seeds, bars, lambdas, host, scratch,
    )?;
    Ok(got.into_iter().map(|(energy, _)| energy).collect())
}

/// [`reverse`] of any class but Sijrs at the fixed multipliers `seed`
/// ([`Seed::Fixed`]), and what its finish read. Its errors are
/// [`fixed_into`]'s.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's and the seed"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the report it hands back, three doubles a perturber"
)]
#[track_caller]
pub(in crate::nevpt2) fn fixed<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    seed: Seed<'_>,
    bars: &mut EnergyBars<'_>,
    lambda: impl LambdaTarget,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Report> {
    let count = perturbers(class, counts);
    let (mut norm, mut h, mut delta) = (vec![0.0; count], vec![0.0; count], vec![0.0; count]);
    let eta = fixed_into(
        gpu,
        class,
        counts,
        blocks,
        (inputs, [&mut norm, &mut h, &mut delta]),
        batch,
        seed,
        bars,
        lambda,
        host,
        scratch,
    )?;
    Ok(Report {
        norm,
        h,
        delta,
        eta,
    })
}

/// [`fixed`] with what its finish read written into `read`, each
/// perturber's packed N, H and Δ, each row the class's [`perturbers`]
/// long, and a one-function class's ⟨X, Y⟩ and ⟨Y, Y⟩ returned (none for
/// any other class). Its errors are [`class_energy_adjoint`]'s, and
/// `InvalidConfig` for Sijrs, another seed, or a row of `read` another
/// length.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's and the seed"
)]
#[track_caller]
pub(in crate::nevpt2) fn fixed_into<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    (inputs, read): (&EnergyInputs<'_>, [&mut [f64]; 3]),
    batch: Batch,
    seed: Seed<'_>,
    bars: &mut EnergyBars<'_>,
    mut lambda: impl LambdaTarget,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Option<(f64, f64)>> {
    if class == Class::Sijrs || !matches!(seed, Seed::Fixed { .. }) {
        return Err(Error::config(format!(
            "nevpt2 {class:?} reverse: fixed multipliers are any class's but Sijrs's, under a \
             fixed seed"
        )));
    }
    let count = perturbers(class, counts);
    if let Some(row) = read.iter().find(|r| r.len() != count) {
        return Err(Error::config(format!(
            "nevpt2 {class:?} reverse: its {count} perturbers' reads are given {} doubles a row",
            row.len()
        )));
    }
    let (bars, lambda) = (
        std::slice::from_mut(bars),
        std::slice::from_mut(&mut lambda),
    );
    let mut got = run(
        gpu,
        class,
        counts,
        blocks,
        (inputs, &mut [], read),
        batch,
        &[seed],
        bars,
        lambda,
        host,
        scratch,
    )?;
    Ok(got.swap_remove(0).1)
}

/// The tangent of the bars [`class_energy_adjoint`] gives for Sijrs at
/// the state `inputs`, along the orbital energies' direction `along`
/// (`(ε̇_core, ε̇_virt)`) at fixed B, added onto `bars` and Λ, and Sijrs's
/// norm and energy at `inputs`. The bars are rational in D, so it is
/// written analytically: each 1/D's tangent −Ḋ / D² by the reverse's own
/// permutes, gemms and `divide_t1`, Ḋ applied by a scale per j and one per
/// (i, a, b) (the module's "The walk backwards"). `scratch` and `host` hold
/// [`sijrs_along_scratch`]'s doubles. Its errors are
/// [`class_energy_adjoint`]'s.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's and the direction"
)]
#[track_caller]
pub(in crate::nevpt2) fn sijrs_along<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    along: (&[f64], &[f64]),
    bars: &mut EnergyBars<'_>,
    mut lambda: impl LambdaTarget,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    let class = Class::Sijrs;
    if !walked(class, counts) {
        return Ok(ClassEnergy::none());
    }
    let host_len = host.as_ref().map_or(0, HostSlice::len);
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => fit(class, counts, (scratch.len(), host_len), |w| {
            along_plan(counts, w)
        })?,
    };
    let plan = along_plan(counts, width)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 Sijrs tangent along the orbital energies: its scratch is {} doubles and its \
             host end {host_len}, under the {} and {} it takes",
            scratch.len(),
            plan.device,
            plan.pinned
        )));
    }
    let mut back = Back {
        gpu,
        counts,
        blocks,
        inputs,
        host,
    };
    let (bars, lambda) = (
        std::slice::from_mut(bars),
        std::slice::from_mut(&mut lambda),
    );
    back.sijrs(plan.step, &[1.0], Some(along), bars, lambda, scratch)
}

/// The `(device, pinned)` doubles of scratch [`sijrs_along`] takes over
/// `counts` at `batch`: Sijrs's [`adjoint_scratch`] and the direction's
/// ẇ = ε̇_a + ε̇_b − ε̇_i and ε̇_j on the device.
///
/// # Errors
/// [`adjoint_scratch`]'s.
pub(in crate::nevpt2) fn sijrs_along_scratch(
    counts: &Counts,
    batch: Batch,
) -> Result<(usize, usize)> {
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => 1,
    };
    along_plan(counts, width).map(|p| (p.device, p.pinned))
}

/// Sijrs's reverse walk at a batch of `width` with [`sijrs_along`]'s
/// direction beside it.
fn along_plan(counts: &Counts, width: usize) -> Result<Plan> {
    let mut plan = reverse_plan(Class::Sijrs, counts, width, 1)?;
    if walked(Class::Sijrs, counts) {
        plan.device += counts.core * counts.virt * counts.virt + counts.core;
    }
    Ok(plan)
}

/// [`reverse_seeds`]'s body, the walk's amplitudes written into
/// `amplitudes` (a transition entry's packed norms) and what the first
/// seed's finish read into `read` (a [`Seed::Fixed`]'s alone: each
/// perturber's N, H and Δ), each the class's [`perturbers`] long or empty
/// and then not written, and each seed's one-function ⟨X, Y⟩ and ⟨Y, Y⟩
/// (a fixed seed's alone). Its errors are [`reverse_seeds`]', and
/// `InvalidConfig` for `amplitudes` or a row of `read` neither.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's and the seeds"
)]
#[expect(
    clippy::type_complexity,
    reason = "each seed's energy beside its one-function reads"
)]
#[track_caller]
pub(super) fn run<H, L>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    (inputs, amplitudes, read): (&EnergyInputs<'_>, &mut [f64], [&mut [f64]; 3]),
    batch: Batch,
    seeds: &[Seed<'_>],
    bars: &mut [EnergyBars<'_>],
    lambdas: &mut [L],
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<(ClassEnergy, Option<(f64, f64)>)>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    L: LambdaTarget,
{
    let k = seeds.len();
    let kind = |s: &Seed<'_>| match s {
        Seed::Own { .. } => 0,
        Seed::Transition(_) => 1,
        Seed::Fixed { .. } => 2,
    };
    let first = seeds.first().map(kind);
    if bars.len() != k || lambdas.len() != k || seeds.iter().any(|s| Some(kind(s)) != first) {
        return Err(Error::config(format!(
            "nevpt2 {class:?} reverse: {k} seeds, of one kind, take as many bar sets and Λ \
             targets, and are given {} and {}",
            bars.len(),
            lambdas.len()
        )));
    }
    let count = perturbers(class, counts);
    let rows = [
        ("amplitudes", &*amplitudes),
        ("N", &*read[0]),
        ("H", &*read[1]),
        ("Δ", &*read[2]),
    ];
    if let Some((what, got)) = rows.iter().find(|(_, r)| !r.is_empty() && r.len() != count) {
        return Err(Error::config(format!(
            "nevpt2 {class:?} reverse: its {count} perturbers' {what} are given {} doubles",
            got.len()
        )));
    }
    let none = || -> Vec<(ClassEnergy, Option<(f64, f64)>)> {
        (0..k).map(|_| (ClassEnergy::none(), None)).collect()
    };
    if k == 0 || !walked(class, counts) {
        return Ok(none());
    }
    let host_len = host.as_ref().map_or(0, HostSlice::len);
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => fit(class, counts, (scratch.len(), host_len), |w| {
            reverse_plan(class, counts, w, k)
        })?,
    };
    let plan = reverse_plan(class, counts, width, k)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 {class:?} reverse: its scratch is {} doubles and its host end {}, under the \
             {} and {} it takes",
            scratch.len(),
            host_len,
            plan.device,
            plan.pinned
        )));
    }
    let mut back = Back {
        gpu,
        counts,
        blocks,
        inputs,
        host,
    };
    match (class, seeds[0]) {
        (Class::Sijrs, Seed::Own { .. }) => {
            let weights: Vec<f64> = seeds
                .iter()
                .map(|s| match s {
                    Seed::Own { weight, .. } => *weight,
                    _ => 0.0,
                })
                .collect();
            let e = back.sijrs(plan.step, &weights, None, bars, lambdas, scratch)?;
            Ok((0..k).map(|_| (e.clone(), None)).collect())
        }
        // Sijrs reads no RDM: a transition's is ⟨I|J⟩ = 0 times its energy.
        // Its fixed multipliers are `fixed`'s refusal.
        (Class::Sijrs, _) => Ok(none()),
        _ => {
            let seeded = Seeded {
                seeds,
                amplitudes,
                read,
            };
            let walked = back.class(class, plan.step, seeded, bars, lambdas, scratch)?;
            Ok(walked.into_iter().map(|w| (w.energy, w.eta)).collect())
        }
    }
}

/// The `(device, pinned)` doubles of scratch [`class_energies_adjoint`]
/// takes over `counts` at `batch`: the most of the eight classes'
/// [`adjoint_scratch`], since each class takes the one scratch in turn.
///
/// ```
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::{Batch, Class};
/// use fb_mrpt::nevpt2::sc_adjoint::{adjoint_scratch, class_energies_adjoint_scratch};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let all = class_energies_adjoint_scratch(&counts, Batch::Width(0)).unwrap();
/// let si = adjoint_scratch(Class::Si, &counts, Batch::Width(0)).unwrap();
/// assert!(si.0 <= all.0 && si.1 <= all.1);
/// ```
///
/// # Errors
/// [`adjoint_scratch`]'s.
pub fn class_energies_adjoint_scratch(counts: &Counts, batch: Batch) -> Result<(usize, usize)> {
    Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = adjoint_scratch(class, counts, batch)?;
        Ok((d.max(cd), p.max(cp)))
    })
}

/// Runs the eight classes of the state `inputs` backwards, in
/// [`Class::ALL`]'s order.
///
/// It runs [`class_energy_adjoint`] of each in turn over the one `scratch`
/// and `host`, which hold [`class_energies_adjoint_scratch`]'s doubles,
/// the SC correlation energy's raw partial derivatives added onto `bars`
/// and onto Λ; it returns the forward's
/// [`class_energies`](super::sc::class_energies).
///
/// # Errors
/// [`class_energy_adjoint`]'s, the first class's to fail.
///
/// # Panics
/// [`class_energy_adjoint`]'s.
#[expect(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's but the class"
)]
#[track_caller]
pub fn class_energies_adjoint<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &impl BlockSource,
    inputs: &EnergyInputs<'_>,
    batch: Batch,
    bars: &mut EnergyBars<'_>,
    mut lambda: impl LambdaTarget,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergies> {
    let classes: Vec<ClassEnergy> = Class::ALL
        .iter()
        .map(|&class| {
            let lambda = &mut lambda;
            class_energy_adjoint(
                gpu, class, counts, blocks, inputs, batch, bars, lambda, host, scratch,
            )
        })
        .collect::<Result<_>>()?;
    eight(classes)
}
