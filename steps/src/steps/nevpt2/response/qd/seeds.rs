//! `nevpt2_response`'s QD Lagrangian calls (`docs/nevpt2_gradient.md`,
//! "The QD functional and its Lagrangian", "Steps"): [`lagrangian`], one
//! W's, or the rest of one seed of [`backwards`], which walks E\[W\]
//! backwards once over QD state K's W and h_PQ's W^PQ beside a coupling.
//! Their inputs are `roles`' ([`super::roles`]).

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::DeviceScratch;
use fb_core_gpu::device::Part;
use fb_core_gpu::flow::Held;
use fb_mrpt::integrals::{BRead, LambdaRows};
use fb_mrpt::nevpt2::lagrangian::{QdLagrangian, Tenants};
use fb_mrpt::nevpt2::nac::pair;
use fb_mrpt::nevpt2::qd_adjoint::{QdAdjoint, SeedHandoff};

use super::super::output::Nevpt2ResponseOutput;
use super::super::walks::backwards as backwards_walk;
use super::roles::{Ends, LambdaEnd, Reference, Seed, Solve, Walk, Walked};
use crate::steps::casscf::hessian::corrections_off;

// The walk backwards at W `$w` on the scratch of the `Walk` `$walk`, spelled
// at each call so that its closure takes the Lagrangian's higher-ranked
// signature. `walk!(walk, w, source)`, the rows form's, reads the streamed
// source; else the builders' own blocks.
macro_rules! walk {
    ($walk:ident, $w:ident $(, $source:ident)?) => {
        |gpu, built, $($source,)? bars, mut lambda, handoff, host, scratch| {
            let blocks = walk!(@blocks built $($source)?);
            let mut one =
                |_: usize, bra: usize, ket: usize, got: [Part<'_, f64>; 3]| handoff(bra, ket, got);
            let lambdas = std::slice::from_mut(&mut lambda);
            let handoff: &mut SeedHandoff<'_> = &mut one;
            let at = (lambdas, handoff, host, scratch);
            let ends = (&mut *$walk.host_info, &mut *$walk.info, &mut *$walk.perturbers);
            backwards_walk($walk.pc, &[$w], (gpu, $walk.counts, (built, blocks), &mut [bars]), at, ends)
        }
    };
    (@blocks $built:ident) => { &$built.blocks() };
    (@blocks $built:ident $source:ident) => { $source };
}

/// The QD Lagrangian at the seed's W over the walk [`backwards_walk`].
///
/// [`Tenants::qd_lagrangian`], or with the solve's `dynamic` the weights'
/// term [`Tenants::qd_lagrangian_dynamic`], each with Λ on gpu0
/// ([`resident`]), or [`Tenants::qd_lagrangian_rows`] with Λ by its rows
/// ([`LambdaEnd`], [`streamed`]), the steps' tests' control
/// (`DYNAMIC_CORRECTIONS_OFF`) taking W′ = 0 there; `qd::solve`'s call.
/// With a `walked` seed, its place and answer of a
/// [`Tenants::qd_backwards_rows`] at W that left its h̄ and its Λ (by its
/// rows) in the ends, its rest alone ([`rest`]). With the seed's `extra`
/// the one solve is the folded one, and from the solve's `start` it starts
/// there. The walk's `uniform` is not read: the state-specific walks are
/// these.
///
/// # Errors
/// The calls', and `InvalidConfig` for a `walked` with Λ on gpu0.
pub(in crate::steps::nevpt2) fn lagrangian<'a>(
    lagrange: &mut Tenants<'a>,
    held: &mut Held<'_>,
    reference: Reference<'_, '_, '_, 'a>,
    walk: Walk<'_, '_>,
    solve: Solve<'_, '_, '_>,
    ends: Ends<'_, '_, LambdaEnd<'_, '_>>,
    mut seed: Seed<'_>,
) -> Result<QdLagrangian<()>> {
    if let Some(walked) = seed.walked.take() {
        return rest(lagrange, held, reference, solve, ends, seed, walked);
    }
    let (lambda, ends) = ends.with(());
    match lambda.by_rows() {
        Ok(rows) => {
            let ends = ends.with(rows).1;
            streamed(lagrange, held, reference, walk, solve, ends, seed)
        }
        Err(device) => {
            let ends = ends.with(device).1;
            resident(lagrange, held, reference, walk, solve, ends, seed)
        }
    }
}

/// The rest of the seed `walked` after E\[W\] backwards
/// ([`Tenants::qd_rest_rows`]).
///
/// # Errors
/// `InvalidConfig` for Λ on gpu0; the call's.
fn rest<'a>(
    lagrange: &mut Tenants<'a>,
    held: &mut Held<'_>,
    at: Reference<'_, '_, '_, 'a>,
    solve: Solve<'_, '_, '_>,
    ends: Ends<'_, '_, LambdaEnd<'_, '_>>,
    seed: Seed<'_>,
    walked: Walked,
) -> Result<QdLagrangian<()>> {
    let Ok(lambda) = ends.lambda.by_rows() else {
        return Err(Error::config(
            "nevpt2_response: a seed's rest after E[W] backwards takes Λ by its rows",
        ));
    };
    lagrange.downstream.without_q_and_u = solve.dynamic.is_some() && corrections_off();
    lagrange.qd_rest_rows(
        at.manager,
        (at.dims, at.basis),
        held,
        (at.c, at.h, at.h_mo, at.b),
        (at.ci.strings, at.ci.vectors),
        (at.weights, at.energies, seed.w),
        (walked.place, walked.answer),
        (solve.relaxed, solve.diagonal, solve.tolerance),
        (ends.h_bar, lambda, ends.x),
        (ends.zc, ends.z_o, ends.z_c, seed.theta, seed.zeta),
        solve.dynamic,
        seed.extra,
        solve.start,
    )
}

/// The streamed form, Λ by its rows and B on its host end
/// ([`Tenants::qd_lagrangian_rows`]).
///
/// # Errors
/// `InvalidConfig` for B lent; the call's.
fn streamed<'a>(
    lagrange: &mut Tenants<'a>,
    held: &mut Held<'_>,
    at: Reference<'_, '_, '_, 'a>,
    walk: Walk<'_, '_>,
    solve: Solve<'_, '_, '_>,
    ends: Ends<'_, '_, LambdaRows<'_>>,
    seed: Seed<'_>,
) -> Result<QdLagrangian<()>> {
    let BRead::Owned(b) = at.b else {
        return Err(Error::config(
            "nevpt2_response: the streamed Lagrangian takes B's host end",
        ));
    };
    lagrange.downstream.without_q_and_u = solve.dynamic.is_some() && corrections_off();
    let w = seed.w;
    lagrange.qd_lagrangian_rows(
        at.manager,
        (at.dims, at.basis),
        held,
        (at.c, at.h, at.h_mo, b),
        (at.ci.strings, (at.ci.vectors, at.ci.parity)),
        (at.weights, at.energies, w),
        walk!(walk, w, source),
        (solve.relaxed, solve.diagonal, solve.tolerance),
        (ends.h_bar, ends.lambda, ends.x),
        (ends.zc, ends.z_o, ends.z_c, seed.theta, seed.zeta),
        solve.dynamic,
        seed.extra,
        solve.start,
    )
}

/// The resident form, Λ on gpu0 and B lent ([`Tenants::qd_lagrangian`], or
/// with the solve's `dynamic` [`Tenants::qd_lagrangian_dynamic`]).
///
/// # Errors
/// `InvalidConfig` for B on its host end; the call's.
fn resident<'a>(
    lagrange: &mut Tenants<'a>,
    held: &mut Held<'_>,
    at: Reference<'_, '_, '_, 'a>,
    walk: Walk<'_, '_>,
    solve: Solve<'_, '_, '_>,
    ends: Ends<'_, '_, &mut DeviceScratch<'_, f64>>,
    seed: Seed<'_>,
) -> Result<QdLagrangian<()>> {
    let BRead::Lent(b_mo) = at.b else {
        return Err(Error::config(
            "nevpt2_response: the resident Lagrangian takes B lent",
        ));
    };
    let (point, adjoint) = (
        (at.c, at.h, at.h_mo, b_mo),
        (ends.h_bar, ends.lambda, ends.x),
    );
    let (manager, on, roots) = (
        at.manager,
        (at.dims, at.basis),
        (at.ci.strings, (at.ci.vectors, at.ci.parity)),
    );
    let (w, at_w) = (seed.w, (at.weights, at.energies, seed.w));
    let (to, into) = (
        (solve.relaxed, solve.diagonal, solve.tolerance),
        (ends.zc, ends.z_o, ends.z_c, seed.theta, seed.zeta),
    );
    match solve.dynamic {
        Some(d) => {
            lagrange.downstream.without_q_and_u = corrections_off();
            lagrange.qd_lagrangian_dynamic(
                manager,
                on,
                held,
                point,
                roots,
                at_w,
                walk!(walk, w),
                to,
                adjoint,
                into,
                d,
                seed.extra,
                solve.start,
            )
        }
        None => lagrange.qd_lagrangian(
            manager,
            on,
            held,
            point,
            roots,
            at_w,
            walk!(walk, w),
            to,
            adjoint,
            into,
            seed.extra,
            solve.start,
        ),
    }
}

/// The two seeds [`backwards`] walks at once: QD state K's, the `at`-th
/// state's W `w` with where its h̄ goes, and h_PQ's, the pair of H_eff's
/// eigenpairs at `[nac] mult_ediff` `mult_ediff`.
pub(super) struct Both<'s, 'l> {
    pub(super) at: usize,
    pub(super) w: &'s [f64],
    pub(super) h_bar: &'s mut DeviceScratch<'l, f64>,
    pub(super) eigenvalues: &'s [f64],
    pub(super) eigenvectors: &'s [f64],
    pub(super) mult_ediff: bool,
}

/// E\[W\] backwards once over two seeds (`docs/nevpt2_gradient.md`,
/// "Steps").
///
/// QD state K's W and h_PQ's W^PQ at `out`'s coupling's states ([`pair`]
/// over `both`'s eigenpairs of H_eff), by [`Tenants::qd_backwards_rows`]
/// over the walk [`backwards_walk`] at both on the tenants
/// [`Spans::streamed`](fb_mrpt::nevpt2::lagrangian::Spans::streamed)
/// lays at two seeds: the state's h̄ into `both`'s and Λ into `out`'s
/// state's, h_PQ's h̄ into the tenants and Λ into the coupling's; each
/// seed's answer back, the state's first.
///
/// # Errors
/// `InvalidConfig` for an `out` without the coupling's part or B on gpu0;
/// [`pair`]'s and [`Tenants::qd_backwards_rows`]'.
pub(super) fn backwards<'a>(
    out: &mut Nevpt2ResponseOutput,
    lagrange: &mut Tenants<'a>,
    held: &mut Held<'_>,
    at: Reference<'_, '_, '_, 'a>,
    both: Both<'_, '_>,
    walk: Walk<'_, '_>,
) -> Result<[QdAdjoint<()>; 2]> {
    let Nevpt2ResponseOutput {
        lambda,
        coupling: Some(coupling),
        ..
    } = out
    else {
        return Err(Error::config(
            "nevpt2_response: both seeds' backwards without the coupling's part",
        ));
    };
    let (h_mo, BRead::Owned(b)) = (at.h_mo, at.b) else {
        return Err(Error::config(
            "nevpt2_response: both seeds' backwards takes B on its host end",
        ));
    };
    let (states, mult_ediff) = (coupling.states, both.mult_ediff);
    let pq = pair(both.eigenvalues, both.eigenvectors, states, mult_ediff)?;
    let ws = [both.w, &pq.w[..]];
    let mut lambdas = [lambda[both.at].rows(), coupling.h_pq.lambda.rows()];
    let got = lagrange.qd_backwards_rows(
        held,
        (h_mo, b),
        (at.ci.strings, (at.ci.vectors, at.ci.parity)),
        (at.weights, &ws),
        |gpu, built, source, sets, targets, handoff, host, scratch| {
            backwards_walk(
                walk.pc,
                &ws,
                (gpu, walk.counts, (built, source), sets),
                (targets, handoff, host, scratch),
                (&mut *walk.host_info, &mut *walk.info, &mut *walk.perturbers),
            )
        },
        (both.h_bar, &mut lambdas),
    )?;
    <[QdAdjoint<()>; 2]>::try_from(got).map_err(|got| {
        Error::config(format!(
            "nevpt2_response: both seeds' backwards answered {} seeds",
            got.len()
        ))
    })
}
