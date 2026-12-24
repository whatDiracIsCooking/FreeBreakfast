//! `nevpt2_response` under `[nevpt2] perturbers = "uniform"`
//! (`docs/nevpt2_gradient.md`, "The uniform perturber space", "Steps"):
//! E\[W\]'s elements forward ([`forward`]), a coupling's D^PT2
//! ([`density`]) and a QD state's or a coupling's Lagrangian
//! ([`lagrangian`]), each as `fb-mcscf`'s harness runs it; its walks'
//! scratch is the `scratch` module's.

use std::ops::DerefMut;

use fb_basis::BasisSet;
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, GpuResources, HostSliceMut, Part, PartMut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::nevpt2::adjoint::{BRead, Functional};
use fb_mcscf::nevpt2::integrals::{BlockSource, Counts};
use fb_mcscf::nevpt2::lagrangian::{QdLagrangian, Tenants};
use fb_mcscf::nevpt2::qd_adjoint::{self, QdAdjoint, QdBuilt};
use fb_mcscf::nevpt2::sc::Batch;
use fb_mcscf::nevpt2::{nac, qd};
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::Dynamic;

use super::qd::seeds::{self, LambdaEnd};
use super::walks::{self, Elements};
use crate::bus::Shared;
use crate::steps::nevpt2::Nevpt2Step;
use crate::steps::nevpt2::options::Perturbers;

/// Whether the config's `[nevpt2] perturbers` is the uniform space.
pub(super) fn spans(shared: &Shared) -> bool {
    shared.options::<Nevpt2Step>().perturbers == Perturbers::Uniform
}

/// The QD walk forward under the uniform perturber space over `built`'s
/// pairs and the streamed `blocks`, as `fb-mcscf`'s harness walks it: every
/// ordered pair's f3s ([`qd_adjoint::uniform_f3s`]) over the roots
/// `vectors` of `strings` at their declared `parity` in the front of
/// `scratch`, then [`qd::pc_effective_hamiltonian_uniform`] at the model
/// space's h whole ([`qd_adjoint::active_hamiltonian`]) and the energy's
/// floor, 0, its widest batch the rest holds. No perturber denominator.
///
/// # Errors
/// The f3s', the model space's and the walk's: a PC refusal naming the
/// class among them.
#[allow(
    clippy::type_complexity,
    reason = "the walk's operands, as the Lagrangian hands them"
)]
pub(super) fn forward<H, I>(
    (gpu, f, built, blocks): (&GpuResources, &Functional, &QdBuilt<'_>, &impl BlockSource),
    (strings, (vectors, parity)): (
        (&DeviceStringSet, &DeviceStringSet),
        (Part<'_, f64>, Parity),
    ),
    (host, scratch): (&mut Option<H>, &mut PartMut<'_, f64>),
    (host_info, info): (&mut Option<I>, &mut DeviceScratch<'_, i32>),
) -> Result<Elements>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let dim = strings.0.strings().len() * strings.1.strings().len();
    let n = vectors.len() / dim.max(1);
    let (mut f3s, mut work) =
        split_at_mut(scratch, n * n.saturating_sub(1) * 2 * f.counts.act.pow(6));
    qd_adjoint::uniform_f3s(
        gpu,
        f,
        built,
        strings,
        (&vectors, parity),
        &mut f3s,
        &mut work,
    )?;
    let pairs = built.uniform_pairs(&f3s);
    let model = qd_adjoint::active_hamiltonian(gpu, &pairs, host)?;
    let given: Vec<_> = pairs.into_iter().map(Some).collect();
    let got = qd::pc_effective_hamiltonian_uniform(
        gpu,
        &f.counts,
        blocks,
        &given,
        (&model, false),
        Batch::Budget,
        0.0,
        host,
        host_info,
        &mut work,
        info,
    )?;
    Ok(Elements {
        totals: got.iter().map(|e| e.total).collect(),
        classes: (got.iter())
            .map(|e| e.classes.each_ref().map(|c| c.energy))
            .collect(),
        dropped: (got.iter())
            .map(|e| e.classes.each_ref().map(|c| c.dropped as u64))
            .collect(),
        min_denominator: None,
    })
}

/// D^PT2 at T `t` into `d_pt2` (`docs/nevpt2_gradient.md`, "The
/// coupling"): under the uniform perturber space (`uniform`'s functional)
/// over [`forward`]'s walk, every ordered pair's f3s in the front of
/// `scratch` and the model space's h whole, then
/// [`nac::uniform_pt2_transition_density`] over the rest at the floor `pc`
/// holds, as the Lagrangian takes it; else [`walks::density`]'s, with
/// `perturbers`.
///
/// # Errors
/// [`forward`]'s and the densities'.
#[allow(
    clippy::type_complexity,
    reason = "the walk's operands, as the Lagrangian hands them"
)]
pub(super) fn density<H, I>(
    (gpu, (counts, uniform), built, blocks): (
        &GpuResources,
        (&Counts, Option<&Functional>),
        &QdBuilt<'_>,
        &impl BlockSource,
    ),
    (strings, (vectors, parity)): (
        (&DeviceStringSet, &DeviceStringSet),
        (Part<'_, f64>, Parity),
    ),
    (pc, t): (Option<f64>, &[f64]),
    (host, scratch): (&mut Option<H>, &mut PartMut<'_, f64>),
    (host_info, info, perturbers): (&mut Option<I>, &mut DeviceScratch<'_, i32>, &mut [f64]),
    d_pt2: &mut DeviceScratch<'_, f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let Some(f) = uniform else {
        let walk = (gpu, counts, (built, blocks), t);
        return walks::density(
            pc,
            walk,
            (host, scratch),
            (host_info, info, perturbers),
            d_pt2,
        );
    };
    let dim = strings.0.strings().len() * strings.1.strings().len();
    let n = vectors.len() / dim.max(1);
    let (mut f3s, mut work) =
        split_at_mut(scratch, n * n.saturating_sub(1) * 2 * f.counts.act.pow(6));
    qd_adjoint::uniform_f3s(
        gpu,
        f,
        built,
        strings,
        (&vectors, parity),
        &mut f3s,
        &mut work,
    )?;
    let pairs = built.uniform_pairs(&f3s);
    let model = qd_adjoint::active_hamiltonian(gpu, &pairs, host)?;
    let given: Vec<_> = pairs.into_iter().map(Some).collect();
    nac::uniform_pt2_transition_density(
        gpu,
        &f.counts,
        blocks,
        &given,
        &model,
        t,
        Batch::Budget,
        pc.unwrap_or(0.0),
        host,
        host_info,
        &mut work,
        info,
        d_pt2,
    )
}

/// A QD state's Lagrangian at W = `w`, or a coupling's at W^PQ: under the
/// uniform perturber space (`uniform`, `docs/nevpt2_gradient.md`, "The
/// uniform perturber space")
/// [`Tenants::qd_lagrangian_uniform_rows`] over
/// [`qd_adjoint::pc_effective_hamiltonian_uniform_adjoint`] at H̄ = W and
/// the floor `pc` holds, Λ by its rows and B on its host end, with
/// `dynamic` the weights' term, the steps' tests' control
/// (`DYNAMIC_CORRECTIONS_OFF`) taking W′ = 0 there, with `extra` the
/// folded solve, from `start` the column's (Z, z, Θ), and the answer's τ
/// the whole functional's; else [`seeds::lagrangian`]'s, with `walked`.
///
/// # Errors
/// `InvalidConfig` under the uniform space for Λ or B not on its host end,
/// or a `walked` seed, whose walk is the state-specific one; the calls',
/// among them a W neither a state's nor a coupling's.
#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "the Lagrangian's call, the point, W, the walk, the solve and the outputs, as it takes them"
)]
pub(super) fn lagrangian<'a>(
    uniform: bool,
    lagrange: &mut Tenants<'a>,
    (manager, at): (&EriManager, (&EriDims, &BasisSet)),
    held: &mut Held<'_>,
    (c, h_ao, h_mo, b): (
        Part<'_, f64>,
        Part<'_, f64>,
        Part<'_, f64>,
        BRead<'_, '_, PinnedScratch<'a, f64>>,
    ),
    roots: (
        (&DeviceStringSet, &DeviceStringSet),
        (Part<'_, f64>, Parity),
    ),
    (weights, energies, w): (&[f64], &[f64], &[f64]),
    (pc, counts, host_info, info, perturbers): (
        Option<f64>,
        &Counts,
        &mut Option<PinnedScratch<'_, i32>>,
        &mut DeviceScratch<'_, i32>,
        &mut [f64],
    ),
    solve: (&mut RelaxedHessian<'_, '_>, &[f64], f64),
    (h_bar, lambda, x): (
        &mut DeviceScratch<'_, f64>,
        LambdaEnd<'_, '_>,
        &mut DeviceScratch<'_, f64>,
    ),
    into: (&mut [f64], &mut [f64], &mut [f64], &mut [f64], &mut [f64]),
    dynamic: Option<&Dynamic<'_>>,
    (walked, extra, start): (
        Option<(usize, QdAdjoint<()>)>,
        Option<(&[f64], f64)>,
        Option<(&[f64], &[f64], &[f64])>,
    ),
) -> Result<QdLagrangian<()>> {
    if !uniform {
        return seeds::lagrangian(
            lagrange,
            (manager, at),
            held,
            (c, h_ao, h_mo, b),
            roots,
            (weights, energies, w),
            (pc, counts, host_info, info, perturbers),
            solve,
            (h_bar, lambda, x),
            into,
            dynamic,
            (walked, extra, start),
        );
    }
    let (BRead::Owned(b), Ok(lambda), None) = (b, lambda.by_rows(), walked) else {
        return Err(Error::config(
            "nevpt2_response: the uniform Lagrangian takes B's host end and Λ by its rows and \
             walks its own seed",
        ));
    };
    lagrange.without_q_and_u =
        dynamic.is_some() && crate::steps::casscf::hessian::corrections_off();
    lagrange.qd_lagrangian_uniform_rows(
        manager,
        at,
        held,
        (c, h_ao, h_mo, b),
        roots,
        (weights, energies, w),
        |gpu, _, pairs, source, bars, target, host, scratch| {
            qd_adjoint::pc_effective_hamiltonian_uniform_adjoint(
                gpu,
                counts,
                source,
                pairs,
                w,
                Batch::Budget,
                pc.unwrap_or(0.0),
                bars,
                target,
                (host, &mut *host_info),
                scratch,
                &mut *info,
            )
            .map(|_| ())
        },
        solve,
        (h_bar, lambda, x),
        into,
        dynamic,
        extra,
        start,
    )
}
