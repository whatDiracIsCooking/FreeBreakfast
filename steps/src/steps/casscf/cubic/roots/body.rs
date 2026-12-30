//! `casscf_cubic_roots`' `compute`: each root's three passes over its
//! own regions (`Laying::root`), the host ends of the `Carry` reused.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Step, View};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::orbital_pairs::Pairs;

use super::spans::Laying;
use super::{CasscfCubicRootsOutput, CasscfCubicRootsStep, dynamic, path};
use crate::bus::MainBus;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::cubic::df_cubic::FromStore;
use crate::steps::casscf::cubic::response::CasscfCubicResponseStep;
use crate::steps::casscf::gradient::response::CasscfResponseStep;
use crate::steps::casscf::gradient::space_of;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::densities::Casscf;
use crate::steps::eri::EriStep;
use crate::steps::hessian::df::DfHessian;
use crate::steps::hessian_shell::{HessianShellStep, holds_first_derivatives};
use crate::steps::metric::MetricStep;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::{GPU0, aux_basis};
use crate::{
    CasscfCubicResponseOutput, CasscfHessianResponseOutput, CasscfResponseOutput,
    Nevpt2ResponseOutput,
};

mod passes;
use passes::{Passes, pinned, respond, state_body, third};

/// The multipliers the roots' scalars are at, off the bus: beside a QD
/// `[nevpt2]` its Lagrangian's z, as for the Hessian's CP columns; else
/// the CASSCF's z and z^x.
///
/// # Errors
/// `Config` for a plan that holds neither.
fn multipliers<'a>(
    qd: Option<&'a Nevpt2ResponseOutput>,
    z: Option<&'a CasscfResponseOutput>,
    cubic: Option<&'a CasscfCubicResponseOutput>,
    response: &'a CasscfHessianResponseOutput,
    n3: usize,
) -> Result<path::Multipliers<'a>> {
    match (qd, z, cubic) {
        (Some(l), _, _) => Ok(path::Multipliers::nevpt2(l, response, n3)),
        (None, Some(z), Some(cubic)) => Ok(path::Multipliers::casscf(z, cubic)),
        _ => Err(Error::config(format!(
            "the {} step reads casscf_response's z and casscf_cubic_response's z^x, or beside a \
             QD [nevpt2] nevpt2_response's, which the plan does not hold",
            <CasscfCubicRootsStep as Step<MainBus>>::NAME
        ))),
    }
}

/// The step's `compute`, which its doc on the `Step` impl specifies.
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
    let (r, n3) = (average.weights.len(), 3 * n_atom);
    Pairs::new(n, space.n_core, space.n_act)?;
    let (mut laying, carry) = Laying::new(shared, (&space, &sets), &average)?;
    let atoms = laying.atoms;
    let (mut host, path_carry) = pinned(carry, scratch);
    let first = FromStore {
        shared,
        aux,
        store: &store,
        charges: (!holds_first_derivatives(shared)).then(|| point_charges(&shared.molecule)),
    };
    let (h, c) = (part(core.h(), 0, n * n), part(casscf.c(), 0, n * n));
    let metric_0 = part(&metric.gpus()[GPU0], 0, q * q);
    let (qd, z, cubic) = (
        view.read_optional(Nevpt2ResponseStep)
            .filter(|l| !l.roots()[0].is_empty()),
        view.read_optional(CasscfResponseStep),
        view.read_optional(CasscfCubicResponseStep),
    );
    let reads = path::Reads {
        casscf: &casscf,
        z: multipliers(qd.as_deref(), z.as_deref(), cubic.as_deref(), &response, n3)?,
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
    let step = Passes {
        shared,
        aux,
        space: &space,
        sets: &sets,
        average: &average,
        casscf: &casscf,
        core: &core,
        metric: &metric,
        manager,
        store: &store,
        response: &response,
        first: &first,
        h,
        c,
        metric_0,
        scratch,
        most: atoms.0,
        s: 0,
    };
    let mut path_host = path_carry.carve(scratch);
    for s in 0..r {
        let at = Passes { s, ..step };
        let slab = &mut out.de_xyz[s * n3.pow(3)..][..n3.pow(3)];
        let spans = laying.root(s)?;
        state_body(&at, held, spans.body, &mut host)?;
        third(&at, held, spans.third, &host, slab)?;
        let (body, point, inputs) = spans.response;
        respond(&at, held, body, point, inputs, &mut host, slab)?;
        path::root(
            &at.path(&reads, &common, &host.one_hot),
            held,
            path::Tenants {
                body: spans.path.0,
                cp: spans.path.1,
                scratch,
            },
            path::Carry {
                host: &mut path_host,
                fock: &mut host.fock,
                field_connection: &mut host.field_connection,
                densities: &mut host.densities,
                w_pq: &mut host.w_pq,
                pieces: &mut host.pieces,
            },
            [&mut out.de_xy, &mut out.a_xy, &mut out.a_x],
        )?;
    }
    let df = view.read(DfHessian::<Casscf>(PhantomData));
    let energy_x = df.energy_x();
    path::first_order(&reads, &energy_x[..r * n3], &mut out.de_x, &mut out.a);
    Ok(())
}
