//! `nevpt2_hessian_response`'s `compute` (the step's doc), in a module of
//! its own beside the step, which would pass its length's cap with it:
//! the reads ([`Reads`]), then the stages over them, each a method of
//! [`Body`] in a child module beside [`reads`]: the point ([`point`]),
//! the tangents a run of atoms at a time and SC's mixing refusal
//! ([`tangents`]), the product, SC's or PC's, PC's degenerate pairs and
//! the rotation terms ([`product`]), then the Z terms ([`z`]).

mod point;
mod product;
mod reads;
mod tangents;
mod z;

use fb_core::error_handling::Status;
use fb_core_gpu::budget::{Lease, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, View};
use fb_mcscf::orbital_pairs::Pairs;
use reads::{Body, Lens, Reads};

use super::e_rho::ERhoTenants;
use super::files::Nevpt2HessianResponseOutput;
use super::qd::{self, ZetaTenants};
use super::response::Nevpt2HessianResponseStep;
use super::tenants::{Tenants, layout};
use crate::bus::MainBus;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::metric::MetricStep;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::nevpt2::response::tenants::functional;
use crate::steps::nevpt2::tenants::space;
use crate::steps::{GPU0, aux_basis};

/// The layout's spans, each stage's own, and the copies' host end's.
struct Staged {
    point: point::Spans,
    tangents: tangents::Spans,
    product: product::Spans,
    z: z::Spans,
    io: Span<f64>,
}

/// `t`'s spans handed to the stages that carve them, a QD state's `pair`
/// and `own` ([`qd::roots`]') with the product's and the Z terms'.
fn staged(
    t: Tenants,
    pair: Option<[Span<f64>; 2]>,
    own: Option<(ZetaTenants, ERhoTenants)>,
) -> Staged {
    Staged {
        point: point::Spans {
            strings: t.strings,
            sigma: t.sigma,
            point: t.point,
            h_b: t.h_b,
            integrals: t.integrals,
            h_slab: t.h_slab,
            active_space: t.active_space,
            rdms: t.rdms,
            matrices: t.matrices,
            fock: t.fock,
            h_energy: t.h_energy,
            h_first: t.h_first,
            m1: t.m1,
        },
        tangents: tangents::Spans {
            stacks: t.stacks,
            q_t: t.q_t,
            run: t.run,
            chunk: t.chunk,
            walk: t.walk,
            work: t.work,
            h_end: t.h_end,
            h_kappa: t.h_kappa,
        },
        product: product::Spans {
            multipliers: t.multipliers,
            h_work: t.h_work,
            pc_tenants: t.pc_tenants,
            pair,
        },
        z: z::Spans {
            op: t.op,
            terms: t.terms,
            columns: t.columns,
            h_lxl: t.h_lxl,
            connection: t.connection,
            explicit: t.explicit,
            own,
        },
        io: t.h_io,
    }
}

/// The step's `compute` (its doc).
pub(super) fn compute(
    out: &mut Nevpt2HessianResponseOutput,
    view: &View<'_, MainBus, Nevpt2HessianResponseStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let dims = &shared.dims;
    let aux = aux_basis::<Nevpt2HessianResponseStep>(shared)?;
    let (space, sets) = space(shared)?;
    let f = functional(shared, &space);
    let mut t = layout(shared, &space, &sets, &f, |k| held.gpu(GPU0).syevd_lwork(k))?;
    let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
    let (m, n_atom) = (n, dims.n_atom);
    let (m2, qm2, x) = (m * m, q * m * m, 3 * n_atom);
    let pairs = Pairs::new(m, nc, a)?;
    let (count, dim) = (pairs.count(), sets.0.count() * sets.1.count());
    // A QD state's roots and rotations ([`qd::roots`]), else one root.
    let casscf = view.read(CasscfStep);
    let own = qd::roots(&mut t, &casscf);
    let (roots, rotations, weights) = (own.n, own.rotations, &own.weights[..]);
    let quasi = own.pair.is_some();
    let rd = roots * dim;
    let theta_len = rotations.slots(weights);
    let size = count + rd + theta_len;
    let (h, eri) = (view.read(CoreHamiltonianStep), view.read(EriStep));
    let (metric, store) = (view.read(MetricStep), view.read(HessianShellStep));
    let (lagrangian, cp) = (
        view.read(Nevpt2ResponseStep),
        view.read(CasscfHessianResponseStep),
    );
    let manager = eri.fitted()?;
    let pc = t.pc;
    let spans = staged(t, own.pair, own.own);
    let r = Reads {
        view,
        scratch,
        shared,
        aux,
        manager,
        f: &f,
        pairs: &pairs,
        sets: &sets,
        casscf: &casscf,
        lagrangian: &lagrangian,
        store: &store,
        cp: &cp,
        h: part(h.h(), 0, n * n),
        c: part(casscf.c(), 0, n * m),
        vector: part(casscf.vectors(), 0, rd),
        metric: part(&metric.gpus()[GPU0], 0, q * q),
        weights,
        quasi,
        rotations,
        pc,
        lens: Lens {
            n,
            q,
            a,
            nc,
            x,
            m2,
            qm2,
            count,
            rd,
            theta_len,
            size,
        },
    };
    let io = Some(scratch.pinned(GPU0, spans.io));
    let mut body = Body { r, out, io };
    let mut point = body.point(held, spans.point)?;
    let mut tangents = body.tangents(held, &point, spans.tangents)?;
    let mut produced = body.product(held, &mut point, &mut tangents, spans.product)?;
    let rotation = body.rotation_terms(held, &mut point, &mut tangents, &mut produced)?;
    body.z_terms(
        held,
        &mut point,
        &mut tangents,
        produced,
        &rotation,
        spans.z,
    )
}
