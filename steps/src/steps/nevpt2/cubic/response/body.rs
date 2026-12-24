//! `nevpt2_cubic_response`'s `compute` (the step's doc), in a module of its
//! own beside the step, which would pass its length's cap with it: the
//! reads, SC's mixing refusal, the point, and [`response`] at it, the
//! first derivatives' host ends and SC's empty-perturber refusal handed
//! to it.

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::{DeviceSlice, part};
use fb_core_gpu::flow::{Held, Step, View};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::nevpt2::cubic::response::{Inputs, response};
use fb_mcscf::nevpt2::hessian::mixing_step;

use super::super::tenants::{Tenants, layout};
use super::output::Report;
use super::refusal::refusal;
use super::{Nevpt2CubicResponseOutput, Nevpt2CubicResponseStep};
use crate::bus::MainBus;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian::sum::Hessian;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::metric::MetricStep;
use crate::steps::nevpt2::hessian::first_derivatives;
use crate::steps::nevpt2::hessian::response::Nevpt2HessianResponseStep;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::nevpt2::response::prelude::{Point, prelude};
use crate::steps::nevpt2::response::tenants::functional;
use crate::steps::nevpt2::tenants::space;
use crate::steps::{GPU0, aux_basis};

/// The step's `compute` (its doc).
pub(super) fn compute(
    out: &mut Nevpt2CubicResponseOutput,
    view: &View<'_, MainBus, Nevpt2CubicResponseStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let name = <Nevpt2CubicResponseStep as Step<MainBus>>::NAME;
    let shared = view.shared();
    let dims = &shared.dims;
    let aux = aux_basis::<Nevpt2CubicResponseStep>(shared)?;
    let (space, sets) = space(shared)?;
    let f = functional(shared, &space);
    let kept = view.read(Nevpt2HessianResponseStep);
    let Some((stacks, rows)) = kept.kept() else {
        return Err(Error::config(format!(
            "{name}: nevpt2_hessian_response kept no tangents"
        )));
    };
    let (n, q, m) = (dims.n_ao, dims.eri.n_aux, dims.n_ao);
    let (x, dim) = (3 * dims.n_atom, sets.0.count() * sets.1.count());
    let k = rows.len() / x;
    let Tenants {
        spans,
        point: point_spans,
        body,
        pc,
    } = layout(shared, (&space, &sets), (&f, k), |w| {
        held.gpu(GPU0).syevd_lwork(w)
    })?;
    let (casscf, h, eri) = (
        view.read(CasscfStep),
        view.read(CoreHamiltonianStep),
        view.read(EriStep),
    );
    let (store, lagrangian) = (view.read(HessianShellStep), view.read(Nevpt2ResponseStep));
    let (metric, cp) = (view.read(MetricStep), view.read(CasscfHessianResponseStep));
    let manager = eri.fitted()?;
    let (h, c) = (part(h.h(), 0, n * n), part(casscf.c(), 0, n * m));
    let vector = part(casscf.vectors(), 0, dim);
    let eps = casscf.orbital_energies();
    let tolerance = shared.options::<CasscfStep>().response_tolerance;
    let keyed = (shared.options::<Hessian<crate::Scf>>().coordinates).is_some();
    if pc.is_none() {
        mixing_step(stacks[3], stacks[4], eps, (space.n_core, space.n_act))?;
    }
    #[allow(
        clippy::disallowed_methods,
        reason = "the nuclei's charges, n_atom of them"
    )]
    let charges = point_charges(&shared.molecule);
    let (z_o, z_c) = lagrangian.multipliers();
    let (cp_o, cp_c, _) = cp.lambda();

    prelude(
        (manager, (&dims.eri, &shared.basis)),
        held,
        (point_spans.prelude, scratch),
        ((h, c, m), (space.n_core, space.n_act), shared.e_nuc),
        (
            &sets,
            (casscf.energies(), casscf.weights(), vector),
            tolerance,
        ),
        |held, point| {
            let Point {
                roots,
                e_core,
                into,
                integrals,
                fock,
                rdms,
                mut relaxed,
                diagonal,
                ..
            } = point;
            let inputs = Inputs {
                name,
                f: &f,
                manager,
                at: (&dims.eri, dims.n_atom),
                n_core: space.n_core,
                bases: (&shared.basis, aux),
                charges: &charges,
                build: (c, h),
                metric: part(&metric.gpus()[GPU0], 0, q * q),
                root: (vector, eps, tolerance),
                kept: (stacks, rows, kept.degenerate()),
                lagrangian: (
                    &lagrangian.zc[..],
                    (part(z_o, 0, z_o.len()), part(z_c, 0, z_c.len())),
                    lagrangian.adjoint(0).x,
                ),
                cp: (cp_o, cp_c),
            };
            let pool = out.pool.clone();
            let [p0, p1, p2, p3, p4, p5, p6, p7] = &mut out.parts;
            let got = response(
                held,
                (scratch, spans, body),
                inputs,
                (
                    (roots.0, (e_core, into), integrals, fock, rdms, diagonal),
                    &mut relaxed,
                ),
                (
                    (&mut out.b[..], &mut out.zc[..], &mut out.z[..]),
                    [p0, p1, p2, p3, p4, p5, p6, p7].map(|p| &mut p[..]),
                ),
                (
                    (&mut out.work[..], &mut out.host),
                    &pool,
                    (
                        |[m1, s_x, h_x, v_x]: [&mut [f64]; 4]| {
                            first_derivatives(shared, aux, &store, (m1, s_x, h_x, v_x));
                        },
                        |reports: &[_]| refusal(reports, keyed),
                    ),
                ),
            )?;
            out.report = Report {
                max_zc: got.max_zc,
                residuals: got.residuals,
                products: got.products,
                asymmetry: got.asymmetry,
                z_norm: got.z_norm,
            };
            Ok(())
        },
    )
}
