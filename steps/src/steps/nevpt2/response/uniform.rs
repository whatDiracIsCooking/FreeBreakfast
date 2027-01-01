//! `nevpt2_response` under `[nevpt2] perturbers = "uniform"`
//! (`docs/nevpt2_gradient.md`, "The uniform perturber space", "Steps"):
//! E\[W\]'s elements forward ([`forward`]), a coupling's D^PT2
//! ([`density`]) and a QD state's or a coupling's Lagrangian
//! ([`lagrangian`]), each as `fb-mrpt`'s harness runs it; its walks'
//! scratch is the `scratch` module's.

use std::ops::DerefMut;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::DeviceScratch;
use fb_core_gpu::device::{DeviceSlice, GpuResources, HostSliceMut, PartMut, split_at_mut};
use fb_core_gpu::flow::Held;
use fb_mrpt::class::Batch;
use fb_mrpt::functional::Functional;
use fb_mrpt::integrals::{BRead, BlockSource};
use fb_mrpt::nevpt2::lagrangian::{QdLagrangian, Tenants};
use fb_mrpt::nevpt2::qd_adjoint::{self, QdBuilt};
use fb_mrpt::nevpt2::{nac, qd};

use super::qd::roles::{Ci, Ends, LambdaEnd, Reference, Seed, Solve, Walk};
use super::qd::seeds;
use super::walks::{self, Elements};
use crate::bus::Shared;
use crate::steps::nevpt2::Nevpt2Step;
use crate::steps::nevpt2::options::Perturbers;

/// Whether the config's `[nevpt2] perturbers` is the uniform space.
pub(super) fn spans(shared: &Shared) -> bool {
    shared.options::<Nevpt2Step>().perturbers == Perturbers::Uniform
}

/// What a held forward hands its walk (`qd_forward!`'s closure): E\[W\]'s
/// builders on a GPU, the blocks they are read through, and the walk's
/// host end and scratch.
pub(super) struct Forward<'f, 'b, 's, S, H> {
    pub(super) gpu: &'f GpuResources,
    pub(super) built: &'f QdBuilt<'b>,
    pub(super) blocks: &'f S,
    pub(super) host: &'f mut Option<H>,
    pub(super) scratch: &'f mut PartMut<'s, f64>,
}

/// The QD walk forward under the uniform perturber space, as `fb-mrpt`'s
/// harness walks it.
///
/// Over `on`'s pairs and streamed blocks: every ordered pair's f3s
/// ([`qd_adjoint::uniform_f3s`]) over the roots `ci` in the front of the
/// scratch, then [`qd::pc_effective_hamiltonian_uniform`] at the model
/// space's h whole ([`qd_adjoint::active_hamiltonian`]) and the energy's
/// floor, 0, its widest batch the rest holds. No perturber denominator;
/// of the walk, its flags alone are read.
///
/// # Errors
/// The f3s', the model space's and the walk's: a PC refusal naming the
/// class among them.
pub(super) fn forward<S, H>(
    on: Forward<'_, '_, '_, S, H>,
    f: &Functional,
    ci: Ci<'_>,
    walk: Walk<'_, '_>,
) -> Result<Elements>
where
    S: BlockSource,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let Forward {
        gpu,
        built,
        blocks,
        host,
        scratch,
    } = on;
    let (strings, vectors, parity) = (ci.strings, ci.vectors, ci.parity);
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
        walk.host_info,
        &mut work,
        walk.info,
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
/// coupling").
///
/// Under the uniform perturber space (`uniform`'s functional) over
/// [`forward`]'s walk, every ordered pair's f3s in the front of `on`'s
/// scratch and the model space's h whole, then
/// [`nac::uniform_pt2_transition_density`] over the rest at the floor the
/// walk's `pc` holds, as the Lagrangian takes it; else [`walks::density`]'s,
/// with the walk's `perturbers`.
///
/// # Errors
/// [`forward`]'s and the densities'.
pub(super) fn density<S, H>(
    on: Forward<'_, '_, '_, S, H>,
    uniform: Option<&Functional>,
    ci: Ci<'_>,
    t: &[f64],
    walk: Walk<'_, '_>,
    d_pt2: &mut DeviceScratch<'_, f64>,
) -> Status
where
    S: BlockSource,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let Forward {
        gpu,
        built,
        blocks,
        host,
        scratch,
    } = on;
    let (strings, vectors, parity) = (ci.strings, ci.vectors, ci.parity);
    let (pc, host_info, info) = (walk.pc, walk.host_info, walk.info);
    let Some(f) = uniform else {
        let over = (gpu, walk.counts, (built, blocks), t);
        return walks::density(
            pc,
            over,
            (host, scratch),
            (host_info, info, walk.perturbers),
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

/// A QD state's Lagrangian at the seed's W, or a coupling's at W^PQ.
///
/// Under the uniform perturber space (the walk's `uniform`,
/// `docs/nevpt2_gradient.md`, "The uniform perturber space")
/// [`Tenants::qd_lagrangian_uniform_rows`] over
/// [`qd_adjoint::pc_effective_hamiltonian_uniform_adjoint`] at H̄ = W and
/// the floor the walk's `pc` holds, Λ by its rows and B on its host end,
/// with the solve's `dynamic` the weights' term, the steps' tests' control
/// (`DYNAMIC_CORRECTIONS_OFF`) taking W′ = 0 there, with the seed's
/// `extra` the folded solve, from the solve's `start` the column's (Z, z,
/// Θ), and the answer's τ the whole functional's; else
/// [`seeds::lagrangian`]'s, with a `walked` seed.
///
/// # Errors
/// `InvalidConfig` under the uniform space for Λ or B not on its host end,
/// or a `walked` seed, whose walk is the state-specific one; the calls',
/// among them a W neither a state's nor a coupling's.
pub(super) fn lagrangian<'a>(
    lagrange: &mut Tenants<'a>,
    held: &mut Held<'_>,
    at: Reference<'_, '_, '_, 'a>,
    walk: Walk<'_, '_>,
    solve: Solve<'_, '_, '_>,
    ends: Ends<'_, '_, LambdaEnd<'_, '_>>,
    seed: Seed<'_>,
) -> Result<QdLagrangian<()>> {
    if !walk.uniform {
        return seeds::lagrangian(lagrange, held, at, walk, solve, ends, seed);
    }
    let (BRead::Owned(b), Ok(lambda), None) = (at.b, ends.lambda.by_rows(), seed.walked) else {
        return Err(Error::config(
            "nevpt2_response: the uniform Lagrangian takes B's host end and Λ by its rows and \
             walks its own seed",
        ));
    };
    lagrange.downstream.without_q_and_u =
        solve.dynamic.is_some() && crate::steps::casscf::hessian::corrections_off();
    let w = seed.w;
    lagrange.qd_lagrangian_uniform_rows(
        at.manager,
        (at.dims, at.basis),
        held,
        (at.c, at.h, at.h_mo, b),
        (at.ci.strings, (at.ci.vectors, at.ci.parity)),
        (at.weights, at.energies, w),
        |gpu, _, pairs, source, bars, target, host, scratch| {
            qd_adjoint::pc_effective_hamiltonian_uniform_adjoint(
                gpu,
                walk.counts,
                source,
                pairs,
                w,
                Batch::Budget,
                walk.pc.unwrap_or(0.0),
                bars,
                target,
                (host, &mut *walk.host_info),
                scratch,
                &mut *walk.info,
            )
            .map(|_| ())
        },
        (solve.relaxed, solve.diagonal, solve.tolerance),
        (ends.h_bar, lambda, ends.x),
        (ends.zc, ends.z_o, ends.z_c, seed.theta, seed.zeta),
        solve.dynamic,
        seed.extra,
        solve.start,
    )
}
