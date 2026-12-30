//! `nevpt2_eigenvector_response`'s scratch ([`layout`]) and its pair loop
//! ([`couplings`], the loop's stages in [`carved`]): `df_gradient`'s
//! tenants from the region's start (its pass's manager tenants are laid
//! there), `nevpt2_response`'s point past them, then each pair's
//! multipliers and the pass's host ends (`docs/nevpt2_hessian.md`, "What
//! it holds").

mod carved;
mod stages;

use carved::{Given, LoopSpans, every_pair};
use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Lease, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::EriManager;
use fb_mcscf::orbital_pairs::Pairs;

use super::files::Nevpt2EigenvectorResponseOutput;
use crate::bus::Shared;
use crate::steps::casscf::gradient::{passes, tenants as df};
use crate::steps::nevpt2::response::prelude::prelude;
use crate::steps::nevpt2::response::tenants;
use crate::steps::nevpt2::response::tenants::{self as point, functional, layout_past};
use crate::steps::nevpt2::tenants::space;

/// The step's tenants: `df_gradient`'s ([`df::layout`], at its pass's
/// Lagrangian with the extra MO adjoint), from the region's start; the QD
/// point's past them ([`layout_past`]); then on gpu0 Z and z, and pinned
/// z^c, h̄, X, ζ's pair matrix, Θ every pair, the pass's three-center term
/// and W_PQ, D then W, the store and its partner, and PC's U
/// ([`pc_effective_hamiltonian_host`](fb_mrpt::nevpt2::qd::pc_effective_hamiltonian_host)),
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

    /// The point's spans, the pass's prelude's and the pair loop's.
    fn split(self) -> (point::PreludeSpans, df::PreludeSpans, LoopSpans) {
        let Self {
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
            lambda,
        } = self;
        let spans = LoopSpans {
            body: df.body,
            d: df.d,
            w: df.w,
            h_d: df.h_d,
            h_w: df.h_w,
            walk_info,
            adjoint,
            lagrangian,
            h_walk_info,
            h_perturbers,
            h_zo,
            h_zc,
            dynamic,
            z,
            host,
            u,
            lambda,
        };
        (point_spans, df.prelude, spans)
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
        usize::from(pc && roots > 1) * fb_mrpt::nevpt2::qd::pc_effective_hamiltonian_host(&counts),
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

/// What [`couplings`] reads beside its scratch, as the step's `compute`
/// gathered it off the bus.
#[derive(Clone, Copy)]
pub(super) struct Reads<'a> {
    pub(super) shared: &'a Shared,
    pub(super) manager: &'a EriManager,
    pub(super) aux: &'a BasisSet,
    pub(super) casscf: &'a crate::CasscfOutput,
    /// h_AO on gpu0.
    pub(super) h: Part<'a>,
    /// Whether the contraction is PC.
    pub(super) pc: bool,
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
pub(super) fn couplings(
    out: &mut Nevpt2EigenvectorResponseOutput,
    held: &mut Held<'_>,
    reads: &Reads<'_>,
    t: Spans,
    scratch: &Lease<'_>,
) -> Status {
    let Reads {
        shared,
        manager,
        casscf,
        h,
        ..
    } = *reads;
    let dims = &shared.dims;
    let (space, sets) = space(shared)?;
    let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
    let m = n;
    let dim = sets.0.count() * sets.1.count();
    let count = Pairs::new(m, nc, a)?.count();
    let (weights, energies) = (casscf.weights(), casscf.energies());
    let vectors = part(casscf.vectors(), 0, weights.len() * dim);
    let c = part(casscf.c(), 0, n * m);
    let tolerance = shared.options::<crate::CasscfStep>().response_tolerance;
    let f = functional(shared, &space);
    let uniform = !shared
        .options::<crate::Nevpt2Step>()
        .perturbers
        .is_state_specific();
    let at = (&dims.eri, &shared.basis);
    let (point_spans, pass_spans, spans) = t.split();
    let given = Given {
        reads: *reads,
        n,
        q,
        a,
        nc,
        dim,
        count,
        c,
        vectors,
        tolerance,
        f: &f,
        uniform,
    };
    prelude(
        (manager, at),
        held,
        (point_spans, scratch),
        ((h, c, m), (nc, a), shared.e_nuc),
        (&sets, (energies, weights, vectors), tolerance),
        |held, point| {
            let stage = scope!(info, "the pass's prelude");
            let fock = passes::prelude(
                (manager, at),
                held,
                (pass_spans, scratch),
                ((h, c, m), (nc, a), shared.e_nuc),
                (point.roots.0, part(casscf.vectors(), 0, dim)),
            )?;
            drop(stage);
            every_pair(out, held, &given, spans, scratch, point, &fock)
        },
    )
}

type Part<'a> = fb_core_gpu::device::Part<'a, f64>;
