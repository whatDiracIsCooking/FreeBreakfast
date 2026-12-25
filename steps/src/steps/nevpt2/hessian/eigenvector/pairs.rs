//! `nevpt2_eigenvector_response`'s scratch ([`layout`]) and its pair loop
//! ([`couplings`]): `df_gradient`'s tenants from the region's start (its
//! pass's manager tenants are laid there), `nevpt2_response`'s point past
//! them, then each pair's multipliers and the pass's host ends
//! (`docs/nevpt2_hessian.md`, "What it holds").

use fb_basis::molecule::nuclear_repulsion_gradient;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Lease, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{EriManager, GradientInto};
use fb_mcscf::gradient::MoAdjoint;
use fb_mcscf::nevpt2::adjoint::BRead;
use fb_mcscf::orbital_pairs::Pairs;

use super::files::Nevpt2EigenvectorResponseOutput;
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::casscf::gradient::{passes, tenants as df};
use crate::steps::nevpt2::response::nac::{LambdaEnd, Numerator, numerator};
use crate::steps::nevpt2::response::prelude::{Point, prelude};
use crate::steps::nevpt2::response::tenants::{self as point, functional, layout_past};
use crate::steps::nevpt2::response::{multipliers, spectrum, tenants};
use crate::steps::nevpt2::tenants::space;

/// The step's tenants: `df_gradient`'s ([`df::layout`], at its pass's
/// Lagrangian with the extra MO adjoint), from the region's start; the QD
/// point's past them ([`layout_past`]); then on gpu0 Z and z, and pinned
/// z^c, h̄, X, ζ's pair matrix, Θ every pair, the pass's three-center term
/// and W_PQ, D then W, the store and its partner, and PC's U
/// ([`pc_effective_hamiltonian_host`](fb_mcscf::nevpt2::qd::pc_effective_hamiltonian_host)),
/// the walks' `perturbers` in place of SC's span. Λ comes down through
/// the point's B end; under the uniform perturber space, whose streamed
/// Lagrangian reads B from that end, Λ's own host end, `n_aux n_mo²`.
pub(super) struct Spans {
    pub(super) df: df::Tenants,
    pub(super) point: point::Tenants,
    z: [Span<f64>; 2],
    host: [Span<f64>; 10],
    u: Span<f64>,
    lambda: Span<f64>,
}

impl Spans {
    /// The region's `(device, pinned)` bytes on gpu0.
    pub(super) fn gpu0(&self) -> (usize, usize) {
        (self.point.device.bytes(), self.point.pinned.bytes())
    }
}

/// [`Spans`] for the run's QD state, PC's walk where `pc`, `lwork`
/// syevd's work at an order on gpu0.
///
/// # Errors
/// [`df::layout`]'s, [`layout_past`]'s.
pub(super) fn layout(
    shared: &Shared,
    pc: bool,
    lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Spans> {
    let (space, sets) = space(shared)?;
    let dims = &shared.dims;
    let (n, q, n_atom) = (dims.n_ao, dims.eri.n_aux, dims.n_atom);
    let roots = shared.options::<crate::CasscfStep>().nroots;
    let dim = sets.0.count() * sets.1.count();
    let count = Pairs::new(n, space.n_core, space.n_act)?.count();
    let mut df = df::layout(dims, &space, &sets, (roots, false, true, 1))?;
    let start = (
        std::mem::take(&mut df.device),
        std::mem::take(&mut df.pinned),
    );
    let mut point = layout_past(shared, &space, &sets, pc, lwork, start)?;
    let z = [count, roots * dim].map(|len| point.device.span(len));
    let pairs = roots * (roots - 1) / 2;
    let lens = [
        n * n,
        n * n,
        n * n,
        roots * roots,
        pairs,
        3 * n_atom,
        q * q,
        2 * n * n,
        q * n * n,
        q * n * n,
    ];
    let host = lens.map(|len| point.pinned.span(len));
    let counts = functional(shared, &space).counts;
    let u = (point.pinned).span(
        usize::from(pc && roots > 1) * fb_mcscf::nevpt2::qd::pc_effective_hamiltonian_host(&counts),
    );
    let uniform = !shared
        .options::<crate::Nevpt2Step>()
        .perturbers
        .is_state_specific();
    let lambda = (point.pinned).span(usize::from(uniform) * q * n * n);
    Ok(Spans {
        df,
        point,
        z,
        host,
        u,
        lambda,
    })
}

/// Every pair P < Q's h_PQ into `out` (the step's doc): the QD point and
/// `df_gradient`'s prelude once, with `[casscf] dynamic_weights_beta` G
/// and every root's Z-vector once (`nevpt2_response`'s `Roots::solve`),
/// E\[W\]'s elements forward and H_eff's eigenpairs once ([`spectrum`]),
/// then a pair at a time [`numerator`] at (P, Q) (under the uniform
/// perturber space its Lagrangian, `[nevpt2] perturbers`'), with dynamic weights
/// its Lagrangian's q and u over them and the pass at its mix ρ + q + u, Z and z up, h̄, Λ and X down, ζ and Θ as the pass takes them
/// ([`multipliers`]), the pass ([`fb_mcscf::gradient::Tenants::with_adjoint`])
/// and D and W down ([`passes::download`]), and h_PQ on the host pool
/// ([`fb_mcscf::nac::numerator`]), every pair in the sign of the one R;
/// and where `out` keeps them its multipliers, adjoint and densities;
/// then where `out` holds the states' gradients
/// ([`PairRequest::every_pair`](super::PairRequest::every_pair)) each state Q's the same way at the
/// pair (Q, Q), W^Q, plus the nuclear repulsion's gradient; H_eff's
/// spectrum and each solve's residual into `out`.
///
/// # Errors
/// The preludes', [`numerator`]'s, the pass's, a copy's or a read's
/// failure.
#[allow(clippy::too_many_lines, reason = "the preludes, then the pair loop")]
#[allow(
    clippy::similar_names,
    reason = "the device and host ends of h̄, Λ and X"
)]
pub(super) fn couplings(
    out: &mut Nevpt2EigenvectorResponseOutput,
    (shared, manager, aux): (&Shared, &EriManager, &fb_basis::BasisSet),
    held: &mut Held<'_>,
    (t, scratch): (Spans, &Lease<'_>),
    (casscf, h): (&crate::CasscfOutput, Part<'_>),
    pc: bool,
) -> Status {
    let dims = &shared.dims;
    let (space, sets) = space(shared)?;
    let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
    let (m, k) = (n, 3 * dims.n_atom);
    let dim = sets.0.count() * sets.1.count();
    let count = Pairs::new(m, nc, a)?.count();
    let (weights, energies) = (casscf.weights(), casscf.energies());
    let r = weights.len();
    let vectors = || part(casscf.vectors(), 0, r * dim);
    let c = part(casscf.c(), 0, n * m);
    let tolerance = shared.options::<crate::CasscfStep>().response_tolerance;
    let f = functional(shared, &space);
    let counts = f.counts;
    let uniform = !shared
        .options::<crate::Nevpt2Step>()
        .perturbers
        .is_state_specific();
    let at = (&dims.eri, &shared.basis);
    let (dev, pin) = (
        |span| scratch.device(GPU0, span),
        |span| scratch.pinned(GPU0, span),
    );
    let Spans {
        df,
        point:
            tenants::Tenants {
                prelude: point_spans,
                walk_info,
                adjoint,
                lagrangian,
                h_walk_info,
                h_perturbers,
                h_zo,
                h_zc,
                dynamic,
                ..
            },
        z,
        host,
        u,
        lambda: lambda_end,
    } = t;
    prelude(
        (manager, at),
        held,
        (point_spans, scratch),
        ((h, c, m), (nc, a), shared.e_nuc),
        (&sets, (energies, weights, vectors()), tolerance),
        |held, point| {
            let Point {
                roots: ci,
                e_core,
                into,
                integrals,
                mut relaxed,
                diagonal,
                h_b,
                active_space,
                ..
            } = point;
            // The Hessian's builders declare no parity: neither does its
            // forward.
            let (strings, ci) = (ci.0, (ci.0, (ci.1.0, fb_ci::rdm::Parity::None)));
            let stage = scope!(info, "the pass's prelude");
            let fock = passes::prelude(
                (manager, at),
                held,
                (df.prelude, scratch),
                ((h, c, m), (nc, a), shared.e_nuc),
                (strings, part(casscf.vectors(), 0, dim)),
            )?;
            let fock = (
                part(&fock.inactive, 0, m * m),
                part(&fock.ppaa, 0, m * m * a * a),
                part(&fock.papa, 0, m * m * a * a),
            );
            drop(stage);
            // The uniform space's streamed Lagrangian borrows the point's
            // active-space scratch, done with, for its gate.
            let mut lagrange = match uniform {
                true => lagrangian.carve_lent(scratch, active_space),
                false => lagrangian.carve(scratch),
            };
            let mut info = scratch.device(GPU0, walk_info);
            let mut host_info = Some(scratch.pinned(GPU0, h_walk_info));
            let mut perturbers = pin(if pc { u } else { h_perturbers });
            let [mut h_bar_d, mut lambda_d, mut x_d] = adjoint.map(dev);
            let (mut h_zo, mut h_zc) = (pin(h_zo), pin(h_zc));
            let [mut z_o, mut z_c] = z.map(dev);
            let mut body = df.body.carve(scratch)?;
            let (mut d, mut w) = (dev(df.d), dev(df.w));
            let mut ends = (pin(df.h_d), pin(df.h_w));
            let [
                zc,
                h_bar,
                x,
                pairs,
                theta,
                three_center,
                w_pq,
                densities,
                store,
                partner,
            ] = host.map(pin);
            let (mut zc, mut h_bar, mut x, mut pairs, mut theta) = (zc, h_bar, x, pairs, theta);
            let (mut three_center, mut w_pq, mut densities) = (three_center, w_pq, densities);
            // B stays on its host end for the uniform Lagrangian, Λ on its own.
            let (mut store, mut partner) = (store, partner);
            let (mut b_end, mut lambda) = match uniform {
                true => (Some(h_b), pin(lambda_end)),
                false => (None, h_b),
            };
            // With dynamic weights G and the roots' Z-vectors, once: every
            // pair's Lagrangian takes its q and u over them.
            let mut roots = dynamic.map(|spans| spans.carve(scratch));
            if let Some(roots) = roots.as_mut() {
                let _solve = scope!(info, "the roots' Z-vectors");
                let mut residuals: Vec<f64> = (0..r).map(|_| 0.0).collect();
                let space = ((nc, a), (e_core, into));
                roots.solve(
                    (manager, at),
                    held,
                    ((c, h), (strings, &vectors()), space),
                    &mut relaxed,
                    (diagonal, tolerance),
                    &mut residuals,
                )?;
                let worst = residuals.iter().fold(0.0_f64, |m, v| m.max(*v));
                log::info!("the roots' Z-vectors' largest residual {worst:.1e}");
            }
            // Every pair, then under the request every state at (Q, Q):
            // W^QQ is the state's W, its tolerance the state's.
            let (pairs_of, states) = (r * (r - 1) / 2, out.gradients.len() / k);
            let every = (0..r)
                .flat_map(|p| (p + 1..r).map(move |q| (p, q)))
                .chain((0..states).map(|s| (s, s)));
            let nuclear = (states > 0).then(|| nuclear_repulsion_gradient(&shared.molecule));
            let floor = pc.then(|| crate::HessianTable::floor(&shared.config));
            // The QD point's spectrum once: every pair's h_PQ is in its R's
            // sign.
            let b_at = match uniform {
                true => BRead::from(&mut b_end),
                false => BRead::from(integrals.1),
            };
            let (_, eigenvalues, eigenvectors) = spectrum(
                &mut lagrange,
                held,
                ((integrals.0, b_at), ci, (weights, energies)),
                (floor, &counts, uniform.then_some(&f)),
                (&mut host_info, &mut info, &mut perturbers[..]),
            )?;
            out.eigenvalues.copy_from_slice(&eigenvalues);
            out.eigenvectors.copy_from_slice(&eigenvectors);
            for (at_pair, (p, q_state)) in every.enumerate() {
                let label = if p == q_state {
                    scope!(info, "h_QQ")
                } else {
                    scope!(info, "h_PQ")
                };
                let Numerator {
                    got,
                    theta: rotating,
                    zeta,
                    ..
                } = {
                    let b_at = match uniform {
                        true => BRead::from(&mut b_end),
                        false => BRead::from(integrals.1),
                    };
                    let lambda_at = match uniform {
                        true => LambdaEnd::Host(&mut lambda[..]),
                        false => LambdaEnd::Device(&mut lambda_d),
                    };
                    numerator(
                        ((p, q_state), (&eigenvalues, &eigenvectors)),
                        &mut lagrange,
                        (manager, at),
                        held,
                        ((c, h), (integrals.0, b_at), ci, (weights, energies)),
                        (floor, (&counts, uniform), false),
                        roots.as_ref().map(|roots| roots.dynamic(energies)).as_ref(),
                        (&mut relaxed, diagonal, tolerance),
                        (&mut h_bar_d, lambda_at, &mut x_d),
                        (&mut zc[..], &mut h_zo[..], &mut h_zc[..]),
                        (&mut host_info, &mut info, &mut perturbers[..]),
                    )?
                };
                {
                    let on = held.gpu(GPU0).stream();
                    h_zo = turn_read!(on.upload(&mut z_o, h_zo)?)?;
                    h_zc = turn_read!(on.upload(&mut z_c, h_zc)?)?;
                    h_bar = turn_read!(on.download(h_bar, &part(&h_bar_d, 0, m * m))?)?;
                    // The uniform Lagrangian left Λ on its host end.
                    if !uniform {
                        lambda = turn_read!(on.download(lambda, &part(&lambda_d, 0, q * m * m))?)?;
                    }
                    x = turn_read!(on.download(x, &part(&x_d, 0, m * m))?)?;
                }
                multipliers(weights, &zeta, &rotating, (&mut pairs[..], &mut theta[..]));
                body.with_adjoint(
                    manager,
                    (&dims.eri, (&shared.basis, aux)),
                    held,
                    (c, m),
                    (nc, a),
                    (strings, vectors(), weights),
                    (&got.mix, Some(&pairs[..])),
                    (part(&z_o, 0, count), part(&z_c, 0, r * dim), &theta[..]),
                    fock,
                    &MoAdjoint {
                        h_bar: &h_bar,
                        lambda: ([None, None], &lambda),
                        x: &x,
                    },
                    (&mut store[..], &mut partner[..]),
                    (&mut d, &mut w),
                    GradientInto {
                        three_center: &mut three_center[..],
                        w: &mut w_pq[..],
                        exchange: None,
                    },
                )?;
                ends = passes::download(held, (&d, &w), ends, &mut densities[..])?;
                let h_pq = match at_pair.checked_sub(pairs_of) {
                    None => &mut out.couplings[at_pair * k..(at_pair + 1) * k],
                    Some(s) => &mut out.gradients[s * k..(s + 1) * k],
                };
                let (d_ao, w_ao) = densities.split_at(n * n);
                shared.host_pool().install(|| {
                    fb_mcscf::nac::numerator(
                        (&shared.basis, aux, &shared.molecule),
                        (d_ao, w_ao, &w_pq, &three_center),
                        h_pq,
                    );
                });
                // At tr W^Q = 1 the numerator and V_nn's gradient are state Q's.
                if let Some(nuclear) = nuclear.as_ref().filter(|_| p == q_state) {
                    h_pq.iter_mut().zip(nuclear).for_each(|(h, v)| *h += v);
                }
                out.residuals[at_pair] = got.residual;
                let multipliers = [&h_zo[..], &h_zc[..], &zc[..], &pairs[..], &theta[..]];
                let adjoint = [&h_bar[..], &lambda[..], &x[..], &densities[..]];
                out.keep(at_pair, multipliers, adjoint, [&three_center, &w_pq]);
                out.keep_weights(at_pair, [&got.mix, &got.a, &got.p]);
                drop(label);
            }
            Ok(())
        },
    )
}

type Part<'a> = fb_core_gpu::device::Part<'a, f64>;
