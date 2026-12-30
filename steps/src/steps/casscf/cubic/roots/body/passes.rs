//! A root's three passes of `casscf_cubic_roots`' `compute`, what each
//! reads and the carry's host ends they share.

use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{Lease, PinnedScratch};
use fb_core_gpu::device::{Part, part};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::EriManager;
use fb_mcscf::df_cubic::{K3Inputs, ResponseSpans, k3};
use fb_mcscf::df_hessian::{self, BodyInputs, BodyOut, BodySpans, HessianStacks};
use fb_mcscf::orbital_pairs::Pairs;

use super::super::super::Average;
use super::super::super::df_cubic::Tenants;
use super::super::super::response::{At, Averaged, InputSpans, PointSpans, groups, pack};
use super::super::path;
use super::super::spans::{Carry, PathCarry, Sets};
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::casscf::cubic::df_cubic::FromStore;
use crate::steps::casscf::hessian::every_first;
use crate::steps::hessian::ORIGIN;
use crate::steps::selection::Space;
use crate::{
    CasscfHessianResponseOutput, CasscfOutput, CoreHamiltonianOutput, HessianShellOutput,
    MetricOutput,
};

/// What each of a root's passes reads: the step's reads off the bus, the
/// space, its strings and the average, h and C and the metric on gpu0,
/// the host pool's first derivatives, the lease the passes carve and the
/// root `s`.
#[derive(Clone, Copy)]
pub(super) struct Passes<'a> {
    pub(super) shared: &'a Shared,
    pub(super) aux: &'a BasisSet,
    pub(super) space: &'a Space,
    pub(super) sets: &'a Sets,
    pub(super) average: &'a Average,
    pub(super) casscf: &'a CasscfOutput,
    pub(super) core: &'a CoreHamiltonianOutput,
    pub(super) metric: &'a MetricOutput,
    pub(super) manager: &'a EriManager,
    pub(super) store: &'a HessianShellOutput,
    pub(super) response: &'a CasscfHessianResponseOutput,
    pub(super) first: &'a FromStore<'a>,
    pub(super) h: Part<'a, f64>,
    pub(super) c: Part<'a, f64>,
    pub(super) metric_0: Part<'a, f64>,
    pub(super) scratch: &'a Lease<'a>,
    pub(super) most: usize,
    pub(super) s: usize,
}

impl<'a> Passes<'a> {
    /// The root its path is at, over `reads` and `common` and the root's
    /// `one_hot` weights.
    pub(super) fn path(
        &self,
        reads: &'a path::Reads<'a>,
        common: &'a path::Common<'a>,
        one_hot: &'a [f64],
    ) -> path::Root<'a> {
        path::Root {
            shared: self.shared,
            reads,
            common,
            average: self.average,
            space: self.space,
            sets: self.sets,
            s: self.s,
            one_hot,
            most: self.most,
        }
    }
}

/// The step's [`Carry`] but its path's, pinned: the host ends every root
/// reuses.
pub(super) struct Pinned<'l> {
    pub(super) fock: PinnedScratch<'l, f64>,
    pub(super) rhs_o: PinnedScratch<'l, f64>,
    pub(super) rhs_c: PinnedScratch<'l, f64>,
    pub(super) hamiltonian: PinnedScratch<'l, f64>,
    pub(super) field_connection: PinnedScratch<'l, f64>,
    pub(super) pieces: PinnedScratch<'l, f64>,
    pub(super) w_pq: PinnedScratch<'l, f64>,
    pub(super) densities: PinnedScratch<'l, f64>,
    pub(super) h_store: PinnedScratch<'l, f64>,
    pub(super) partner: PinnedScratch<'l, f64>,
    pub(super) groups: [PinnedScratch<'l, f64>; 3],
    pub(super) one_hot: PinnedScratch<'l, f64>,
}

/// `carry`'s host ends from `scratch` on gpu0, and its path's to carve.
pub(super) fn pinned<'l>(carry: Carry, scratch: &'l Lease<'_>) -> (Pinned<'l>, PathCarry) {
    let pin = |span| scratch.pinned(GPU0, span);
    let [fock, rhs_o, rhs_c] = carry.stacks.map(pin);
    let [h_store, partner] = carry.store.map(pin);
    let host = Pinned {
        fock,
        rhs_o,
        rhs_c,
        hamiltonian: pin(carry.hamiltonian),
        field_connection: pin(carry.field_connection),
        pieces: pin(carry.pieces),
        w_pq: pin(carry.w_pq),
        densities: pin(carry.densities),
        h_store,
        partner,
        groups: carry.groups.map(pin),
        one_hot: pin(carry.one_hot),
    };
    (host, carry.path)
}

/// Root s's state-specific `df_hessian` body, its stacks, pieces, W_PQ,
/// D and W and the store into `host`'s; its scope `body`.
pub(super) fn state_body(
    at: &Passes<'_>,
    held: &mut Held<'_>,
    spans: BodySpans,
    host: &mut Pinned<'_>,
) -> Status {
    let (shared, casscf, s) = (at.shared, at.casscf, at.s);
    let dim = at.sets.0.count() * at.sets.1.count();
    let _body = scope!(info, "body");
    let input = BodyInputs {
        basis: (&shared.basis, at.aux),
        molecule: &shared.molecule,
        space: (at.space.n_core, at.space.n_act),
        sets: at.sets,
        most: at.most,
        h_c: (at.h, at.c),
        roots: (
            part(casscf.vectors(), s * dim, dim),
            &[1.0],
            &casscf.energies()[s..=s],
        ),
        e_nuc: shared.e_nuc,
        origin: ORIGIN,
        metric: at.metric_0,
        one_hot: &[1.0],
        dynamic: false,
        z: None,
        mix: None,
    };
    let into = BodyOut {
        stacks: HessianStacks {
            fock: &mut host.fock,
            rhs_orbital: &mut host.rhs_o,
            rhs_ci: &mut host.rhs_c,
            rhs_theta: &mut [],
            hamiltonian: &mut host.hamiltonian,
            root_rhs: [&mut [], &mut [], &mut []],
            roots: [&mut [], &mut [], &mut [], &mut []],
            n_roots: 1,
            walked: false,
            z_g_x: &mut [],
            energy_x: &mut [],
            field_connection: &mut host.field_connection,
        },
        terms: &mut host.pieces,
        w_pq: &mut host.w_pq,
        densities: &mut host.densities,
        store: (&mut host.h_store, &mut host.partner),
    };
    df_hessian::body(
        at.manager,
        (&shared.dims.eri, shared.dims.n_atom),
        held,
        (spans, at.scratch),
        (shared.host_pool(), at.first),
        &input,
        into,
    )
}

/// Root s's k = 3 into `slab`, at its γ and Γ read back and the body's
/// store, W_PQ, D and W and Fock stack in `host`; its scope `k3`.
pub(super) fn third(
    at: &Passes<'_>,
    held: &mut Held<'_>,
    t: Tenants,
    host: &Pinned<'_>,
    slab: &mut [f64],
) -> Status {
    let (shared, scratch, s) = (at.shared, at.scratch, at.s);
    let (m, n3) = (shared.dims.n_ao, 3 * shared.dims.n_atom);
    let dim = at.sets.0.count() * at.sets.1.count();
    let vector = part(at.casscf.vectors(), s * dim, dim);
    let _k3 = scope!(info, "k3");
    let strings = (t.strings).carve(held.gpu(GPU0).stream(), at.sets, scratch)?;
    let on = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
    let (mut gamma, mut gamma2) = (
        scratch.device(GPU0, t.gamma),
        scratch.device(GPU0, t.gamma2),
    );
    rdm::rdm12(
        held.gpu(GPU0),
        on,
        CiLayout::Full,
        &[1.0],
        &vector,
        &mut gamma,
        &mut gamma2,
        &mut scratch.device(GPU0, t.rdm),
    )?;
    let stream = held.gpu(GPU0).stream();
    let reads = stream
        .download(scratch.pinned(GPU0, t.h_gamma), &gamma)?
        .join(stream.download(scratch.pinned(GPU0, t.h_gamma2), &gamma2)?)?;
    let (h_gamma, h_gamma2) = turn_read!(reads)?;
    let input = K3Inputs {
        basis: (&shared.basis, at.aux),
        molecule: &shared.molecule,
        h_c: (at.h, at.c),
        metric: at.metric_0,
        rdms: (&h_gamma, &h_gamma2, 1.0),
        store: (&host.h_store, &host.partner),
        w_pq: &host.w_pq,
        densities: &host.densities,
        fock_x: &host.fock[..n3 * m * m],
    };
    k3(
        at.manager,
        &shared.dims.eri,
        held,
        (t.k3, scratch),
        (shared.host_pool(), at.first),
        &input,
        0..n3,
        slab,
    )
}

/// Root s's groups k = 2, 1 and 0 added into `slab`, at λ^x packed and
/// z = z^x = 0, over `host`'s groups and its one-hot weights, which it
/// sets; its scope `response`.
pub(super) fn respond(
    at: &Passes<'_>,
    held: &mut Held<'_>,
    body: ResponseSpans,
    point: PointSpans,
    inputs: InputSpans,
    host: &mut Pinned<'_>,
    slab: &mut [f64],
) -> Status {
    let (shared, scratch, average) = (at.shared, at.scratch, at.average);
    let (r, n3) = (average.weights.len(), 3 * shared.dims.n_atom);
    let dim = at.sets.0.count() * at.sets.1.count();
    let count = Pairs::new(shared.dims.n_ao, at.space.n_core, at.space.n_act)?.count();
    let (l_o, l_c, l_t) = at.response.lambda();
    let _response = scope!(info, "response");
    let theta = average.slots();
    let mut host_m1 = scratch.pinned(GPU0, inputs.host_m1);
    let [mut s_x, mut h_x, mut v_x] = inputs.first.map(|s| scratch.pinned(GPU0, s));
    every_first(
        shared,
        at.aux,
        at.store,
        (&mut host_m1, &mut s_x, &mut h_x, &mut v_x),
    );
    let columns = (&l_o[..n3 * count], &l_c[..n3 * dim * r], &l_t[..n3 * theta]);
    let mut lambda = scratch.pinned(GPU0, inputs.lambda);
    pack(&mut lambda, columns, n3);
    let [mut z, _, _] = inputs.z.map(|s| scratch.pinned(GPU0, s));
    let mut zx = scratch.pinned(GPU0, inputs.zx);
    z.fill(0.0);
    zx.fill(0.0);
    host.one_hot.fill(0.0);
    host.one_hot[at.s] = 1.0;
    let groups_at = At {
        aux: at.aux,
        casscf: at.casscf,
        core: at.core,
        metric: at.metric,
        manager: at.manager,
        space: (at.space, at.sets),
        one_hot: &host.one_hot,
        first: (host_m1, &s_x, &h_x),
        lambda: &lambda,
        averaged: Some(Averaged {
            weights: &average.weights,
            z: &z,
            zx: &zx,
            block: None,
        }),
    };
    for group in &mut host.groups {
        group.fill(0.0);
    }
    let [e2, e1, e0] = &mut host.groups;
    groups(
        shared,
        held,
        body,
        point,
        scratch,
        groups_at,
        [&mut *e2, &mut *e1, &mut *e0],
    )?;
    for (i, to) in slab.iter_mut().enumerate() {
        *to += e2[i] + e1[i] + e0[i];
    }
    Ok(())
}
