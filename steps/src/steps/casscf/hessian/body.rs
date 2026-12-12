//! `casscf_df_hessian`'s body, its step's `compute`: its inputs read from
//! the bus, its scratch carved by [`BodySpans`](fb_mcscf::df_hessian::BodySpans)
//! and its host first derivatives from `hessian_shell`'s store, around
//! [`fb_mcscf::df_hessian::body`] (#3886).

use std::ops::Range;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Held, Step, View};
use fb_integrals_host::v_potential_en::{PointCharge, point_charges};
use fb_mcscf::df_hessian::{self, BodyInputs, BodySpans, FirstDerivatives, ResponseZ};

use super::CasscfDfHessianOutput;
use super::df::{CasscfDfHessianStep, set_one_hot};
use super::dynamic;
use super::tenants::{core_first, first_derivatives, layout_weights};
use crate::bus::{MainBus, Shared};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::response::CasscfResponseStep;
use crate::steps::casscf::gradient::space_of;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian::ORIGIN;
use crate::steps::hessian_shell::{HessianShellOutput, HessianShellStep, holds_first_derivatives};
use crate::steps::metric::MetricStep;
use crate::steps::{GPU0, aux_basis};

/// The host's first derivatives from `hessian_shell`'s store, or built
/// past its host cap (`charges` given), as the body reads them.
struct FromStore<'a> {
    shared: &'a Shared,
    aux: &'a BasisSet,
    store: &'a HessianShellOutput,
    charges: Option<Vec<PointCharge>>,
}

impl FirstDerivatives for FromStore<'_> {
    fn metric_and_overlap(&self, m1: &mut [f64], s_x: &mut [f64]) {
        first_derivatives(self.shared, self.aux, self.store, (m1, s_x));
    }

    fn core(&self, atoms: &Range<usize>, hx: &mut [f64], vx: &mut [f64]) {
        let at = (self.store, self.charges.as_deref());
        core_first(self.shared, at, atoms, (hx, vx));
    }
}

pub(super) fn compute(
    out: &mut CasscfDfHessianOutput,
    view: &View<'_, MainBus, CasscfDfHessianStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let aux = aux_basis::<CasscfDfHessianStep>(shared)?;
    let dims = &shared.dims;
    let (space, _) = space_of(shared)?;
    let (casscf, h) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
    set_one_hot(out, shared);
    let most = out.atoms;
    let (sets, one_hot, into) = out.body_parts();
    let r = one_hot.len();
    let averaged = r > 1;
    let single = [1.0];
    let weights: &[f64] = if averaged { casscf.weights() } else { &single };
    let (laid, dynamic) = layout_weights(shared)?;
    let (n, nc, a) = (dims.n_ao, space.n_core, space.n_act);
    let spans = BodySpans::new(
        (&dims.eri, dims.n_atom),
        (nc, a),
        sets,
        most,
        (&laid, dynamic),
    )?;
    let dim = sets.0.count() * sets.1.count();
    let (eri, metric) = (view.read(EriStep), view.read(MetricStep));
    let manager = eri.fitted()?;
    // A state average's root reads casscf_response's z, and with dynamic
    // weights its mix v first.
    let response = view.read_optional(CasscfResponseStep);
    if averaged && response.is_none() {
        return Err(Error::config(format!(
            "the {} step: a state average's root reads casscf_response's z, which the \
             plan does not hold",
            CasscfDfHessianStep::NAME
        )));
    }
    let mix = response.as_ref().filter(|_| dynamic).map(|r| r.mix());
    // The converged dynamic weights' refusals, before any device work.
    if let (Some(_), Some(beta)) = (mix, shared.options::<CasscfStep>().dynamic_weights_beta) {
        dynamic::refused(weights, beta)?;
    }
    let dw = match mix {
        Some(_) => dynamic::weights(shared)?,
        None => None,
    };
    let store = view.read(HessianShellStep);
    let first = FromStore {
        shared,
        aux,
        store: &store,
        charges: (!holds_first_derivatives(shared)).then(|| point_charges(&shared.molecule)),
    };
    let input = BodyInputs {
        basis: (&shared.basis, aux),
        molecule: &shared.molecule,
        space: (nc, a),
        sets,
        most,
        h_c: (part(h.h(), 0, n * n), part(casscf.c(), 0, n * n)),
        roots: (
            part(casscf.vectors(), 0, dim * r),
            weights,
            casscf.energies(),
        ),
        e_nuc: shared.e_nuc,
        origin: ORIGIN,
        metric: part(&metric.gpus()[GPU0], 0, dims.eri.n_aux * dims.eri.n_aux),
        one_hot,
        dynamic,
        z: response.as_ref().map(|z| {
            let [z_o, z_c, z_theta, _] = z.roots();
            ResponseZ {
                device: z.z(),
                theta: z.theta(),
                roots: [z_o, z_c, z_theta],
            }
        }),
        mix: mix.map(|v| (v, dw)),
    };
    df_hessian::body(
        manager,
        (&dims.eri, dims.n_atom),
        held,
        (spans, scratch),
        (shared.host_pool(), &first),
        &input,
        into,
    )
}
