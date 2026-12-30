//! `casscf_cubic_roots`' `compute`: each root's three passes over its
//! own regions (`Laying::root`), the host ends of the `Carry` reused.

use std::marker::PhantomData;

use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Step, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::df_cubic::{K3Inputs, k3};
use fb_mcscf::df_hessian::{self, BodyInputs, BodyOut, HessianStacks};
use fb_mcscf::orbital_pairs::Pairs;

use super::super::response::{At, Averaged, groups, pack};
use super::spans::{Laying, RootSpans};
use super::{CasscfCubicRootsOutput, CasscfCubicRootsStep, dynamic, path};
use crate::bus::MainBus;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::cubic::df_cubic::FromStore;
use crate::steps::casscf::cubic::response::CasscfCubicResponseStep;
use crate::steps::casscf::gradient::response::CasscfResponseStep;
use crate::steps::casscf::gradient::space_of;
use crate::steps::casscf::hessian::every_first;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::densities::Casscf;
use crate::steps::eri::EriStep;
use crate::steps::hessian::ORIGIN;
use crate::steps::hessian::df::DfHessian;
use crate::steps::hessian_shell::{HessianShellStep, holds_first_derivatives};
use crate::steps::metric::MetricStep;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::{GPU0, aux_basis};

/// The step's `compute`, which its doc on the `Step` impl specifies.
#[expect(
    clippy::too_many_lines,
    reason = "the three passes a root, each its inputs off the bus"
)]
pub(super) fn compute(
    out: &mut CasscfCubicRootsOutput,
    view: &View<'_, MainBus, CasscfCubicRootsStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let aux = aux_basis::<CasscfCubicRootsStep>(shared)?;
    let dims = &shared.dims;
    let (space, sets) = space_of(shared)?;
    let (casscf, core) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
    let average = dynamic(shared, Some(casscf.weights()))?;
    let (eri, metric) = (view.read(EriStep), view.read(MetricStep));
    let manager = eri.fitted()?;
    let store = view.read(HessianShellStep);
    let response = view.read(CasscfHessianResponseStep);
    let (n, q, n_atom) = (dims.n_ao, dims.eri.n_aux, dims.n_atom);
    let (m, nc, a) = (n, space.n_core, space.n_act);
    let (r, n3) = (average.weights.len(), 3 * n_atom);
    let dim = sets.0.count() * sets.1.count();
    let count = Pairs::new(m, nc, a)?.count();
    let (mut laying, carry) = Laying::new(shared, (&space, &sets), &average)?;
    let atoms = laying.atoms;
    let pin = |span| scratch.pinned(GPU0, span);
    let [mut fock, mut rhs_o, mut rhs_c] = carry.stacks.map(pin);
    let (mut hamiltonian, mut field_connection) =
        (pin(carry.hamiltonian), pin(carry.field_connection));
    let (mut pieces, mut w_pq, mut densities) =
        (pin(carry.pieces), pin(carry.w_pq), pin(carry.densities));
    let [mut h_store, mut partner] = carry.store.map(pin);
    let [mut e2, mut e1, mut e0] = carry.groups.map(pin);
    let first = FromStore {
        shared,
        aux,
        store: &store,
        charges: (!holds_first_derivatives(shared)).then(|| point_charges(&shared.molecule)),
    };
    let (h, c) = (part(core.h(), 0, n * n), part(casscf.c(), 0, n * m));
    let metric_0 = part(&metric.gpus()[GPU0], 0, q * q);
    let pool = shared.host_pool();
    let (l_o, l_c, l_t) = response.lambda();
    // Beside a QD [nevpt2] its Lagrangian's z, as for the Hessian's CP
    // columns; else the CASSCF's z and z^x.
    let (qd, z, cubic) = (
        view.read_optional(Nevpt2ResponseStep)
            .filter(|l| !l.roots()[0].is_empty()),
        view.read_optional(CasscfResponseStep),
        view.read_optional(CasscfCubicResponseStep),
    );
    let multipliers = match (&qd, &z, &cubic) {
        (Some(l), _, _) => path::Multipliers::nevpt2(l, &response, n3),
        (None, Some(z), Some(cubic)) => path::Multipliers::casscf(z, cubic),
        _ => {
            return Err(Error::config(format!(
                "the {} step reads casscf_response's z and casscf_cubic_response's z^x, or \
                 beside a QD [nevpt2] nevpt2_response's, which the plan does not hold",
                <CasscfCubicRootsStep as Step<MainBus>>::NAME
            )));
        }
    };
    let reads = path::Reads {
        casscf: &casscf,
        z: multipliers,
        cp: &response,
        store: &store,
    };
    let common = path::Common {
        aux,
        h_c: (h, c),
        metric: metric_0,
        manager,
        first: &first,
    };
    let mut one_hot = pin(carry.one_hot);
    let mut path_host = carry.path.carve(scratch);
    for s in 0..r {
        let slab = &mut out.de_xyz[s * n3.pow(3)..][..n3.pow(3)];
        let RootSpans {
            body: body_spans,
            third: t,
            response: (body, point, inputs),
            path: path_spans,
        } = laying.root(s)?;
        let vector = part(casscf.vectors(), s * dim, dim);
        {
            let _body = scope!(info, "body");
            let input = BodyInputs {
                basis: (&shared.basis, aux),
                molecule: &shared.molecule,
                space: (nc, a),
                sets: &sets,
                most: atoms.0,
                h_c: (h, c),
                roots: (vector, &[1.0], &casscf.energies()[s..=s]),
                e_nuc: shared.e_nuc,
                origin: ORIGIN,
                metric: metric_0,
                one_hot: &[1.0],
                dynamic: false,
                z: None,
                mix: None,
            };
            let into = BodyOut {
                stacks: HessianStacks {
                    fock: &mut fock,
                    rhs_orbital: &mut rhs_o,
                    rhs_ci: &mut rhs_c,
                    rhs_theta: &mut [],
                    hamiltonian: &mut hamiltonian,
                    root_rhs: [&mut [], &mut [], &mut []],
                    roots: [&mut [], &mut [], &mut [], &mut []],
                    n_roots: 1,
                    walked: false,
                    z_g_x: &mut [],
                    energy_x: &mut [],
                    field_connection: &mut field_connection,
                },
                terms: &mut pieces,
                w_pq: &mut w_pq,
                densities: &mut densities,
                store: (&mut h_store, &mut partner),
            };
            df_hessian::body(
                manager,
                (&dims.eri, n_atom),
                held,
                (body_spans, scratch),
                (pool, &first),
                &input,
                into,
            )?;
        }
        {
            let _k3 = scope!(info, "k3");
            let strings = (t.strings).carve(held.gpu(GPU0).stream(), &sets, scratch)?;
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
                basis: (&shared.basis, aux),
                molecule: &shared.molecule,
                h_c: (h, c),
                metric: metric_0,
                rdms: (&h_gamma, &h_gamma2, 1.0),
                store: (&h_store, &partner),
                w_pq: &w_pq,
                densities: &densities,
                fock_x: &fock[..n3 * m * m],
            };
            k3(
                manager,
                &dims.eri,
                held,
                (t.k3, scratch),
                (pool, &first),
                &input,
                0..n3,
                slab,
            )?;
        }
        let _response = scope!(info, "response");
        let theta = average.slots();
        let mut host_m1 = scratch.pinned(GPU0, inputs.host_m1);
        let [mut s_x, mut h_x, mut v_x] = inputs.first.map(|s| scratch.pinned(GPU0, s));
        every_first(
            shared,
            aux,
            &store,
            (&mut host_m1, &mut s_x, &mut h_x, &mut v_x),
        );
        let columns = (&l_o[..n3 * count], &l_c[..n3 * dim * r], &l_t[..n3 * theta]);
        let mut lambda = scratch.pinned(GPU0, inputs.lambda);
        pack(&mut lambda, columns, n3);
        let [mut z, _, _] = inputs.z.map(|s| scratch.pinned(GPU0, s));
        let mut zx = scratch.pinned(GPU0, inputs.zx);
        z.fill(0.0);
        zx.fill(0.0);
        one_hot.fill(0.0);
        one_hot[s] = 1.0;
        let at = At {
            aux,
            reads: (&casscf, &core, &metric, manager),
            space: (&space, &sets),
            one_hot: &one_hot,
            first: (host_m1, &s_x, &h_x),
            lambda: &lambda,
            averaged: Some(Averaged {
                weights: &average.weights,
                z: &z,
                zx: &zx,
                block: None,
            }),
        };
        for group in [&mut e2, &mut e1, &mut e0] {
            group.fill(0.0);
        }
        groups(
            shared,
            held,
            (body, point, scratch),
            at,
            [&mut e2, &mut e1, &mut e0],
        )?;
        for (i, to) in slab.iter_mut().enumerate() {
            *to += e2[i] + e1[i] + e0[i];
        }
        drop(_response);
        path::root(
            &path::Root {
                shared,
                reads: &reads,
                common: &common,
                average: &average,
                space: &space,
                sets: &sets,
                s,
                one_hot: &one_hot,
                most: atoms.0,
            },
            held,
            path::Tenants {
                body: path_spans.0,
                cp: path_spans.1,
                scratch,
            },
            path::Carry {
                host: &mut path_host,
                fock: &mut fock,
                field_connection: &mut field_connection,
                densities: &mut densities,
                w_pq: &mut w_pq,
                pieces: &mut pieces,
            },
            [&mut out.de_xy, &mut out.a_xy, &mut out.a_x],
        )?;
    }
    let df = view.read(DfHessian::<Casscf>(PhantomData));
    let energy_x = df.energy_x();
    path::first_order(&reads, &energy_x[..r * n3], &mut out.de_x, &mut out.a);
    Ok(())
}
