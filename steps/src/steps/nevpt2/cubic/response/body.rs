//! `nevpt2_cubic_response`'s `compute` (the step's doc), in a module of its
//! own beside the step, which would pass its length's cap with it: the
//! reads, SC's mixing refusal, the point, and [`response`] at it, or at a
//! QD state [`qd_response`], the first derivatives' host ends and SC's
//! empty-perturber refusal handed to it.

use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::{DeviceSlice, part};
use fb_core_gpu::flow::{Held, Step, View};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::nevpt2::cubic::qd_response::{self, Lagrangian, qd_response};
use fb_mcscf::nevpt2::cubic::response::{Inputs, response};
use fb_mcscf::nevpt2::hessian::mixing_step;
use fb_mcscf::nevpt2::qd_hvp::QdEmptyReport;
use fb_mcscf::nevpt2::sc_hvp::EmptyReport;
use fb_mcscf::zvector::rotating_pairs;

use super::super::tenants::{Bodies, Tenants, layout};
use super::dynamic::Scalars;
use super::output::{Host, Report};
use super::refusal::refusal;
use super::{Nevpt2CubicResponseOutput, Nevpt2CubicResponseStep};
use crate::bus::MainBus;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::cubic::roots::CasscfCubicRootsStep;
use crate::steps::casscf::hessian::response::CasscfHessianResponseStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian::sum::Hessian;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::metric::MetricStep;
use crate::steps::nevpt2::hessian::eigenvector::Nevpt2EigenvectorResponseStep;
use crate::steps::nevpt2::hessian::first_derivatives;
use crate::steps::nevpt2::hessian::response::Nevpt2HessianResponseStep;
use crate::steps::nevpt2::response::prelude::{Point, prelude};
use crate::steps::nevpt2::response::tenants::functional;
use crate::steps::nevpt2::response::{Nevpt2ResponseStep, derivative_state};
use crate::steps::nevpt2::tenants::space;
use crate::steps::{GPU0, aux_basis};

/// The step's `compute` (its doc).
#[allow(
    clippy::too_many_lines,
    reason = "the reads, then one root's call or a QD state's, each its inputs off the bus"
)]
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
    let casscf = view.read(CasscfStep);
    let Tenants {
        spans,
        point: point_spans,
        pc,
    } = layout(
        shared,
        (&space, &sets),
        (&f, k),
        Some(casscf.weights()),
        |w| held.gpu(GPU0).syevd_lwork(w),
    )?;
    let (h, eri) = (view.read(CoreHamiltonianStep), view.read(EriStep));
    let (store, lagrangian) = (view.read(HessianShellStep), view.read(Nevpt2ResponseStep));
    let (metric, cp) = (view.read(MetricStep), view.read(CasscfHessianResponseStep));
    let manager = eri.fitted()?;
    let (h, c) = (part(h.h(), 0, n * n), part(casscf.c(), 0, n * m));
    let r = casscf.weights().len();
    let vectors = part(casscf.vectors(), 0, dim * r);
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
    let (cp_o, cp_c, cp_theta) = cp.lambda();
    let cubic_roots = view.read_optional(CasscfCubicRootsStep);
    let dynamic = Scalars::of(shared, &lagrangian, cubic_roots.as_deref())?;
    let eigenvector = view.read_optional(Nevpt2EigenvectorResponseStep);
    // W^P = R_P R_Pᵀ, blind to R_P's sign.
    let w = eigenvector.as_deref().map(|e| {
        let (_, vectors) = e.spectrum();
        let p = &vectors[derivative_state(&shared.config) * r..][..r];
        #[allow(clippy::disallowed_methods, reason = "W, the roots squared")]
        let w: Vec<f64> = (0..r * r).map(|ij| p[ij / r] * p[ij % r]).collect();
        w
    });

    prelude(
        (manager, (&dims.eri, &shared.basis)),
        held,
        (point_spans.prelude, scratch),
        ((h, c, m), (space.n_core, space.n_act), shared.e_nuc),
        (
            &sets,
            (casscf.energies(), casscf.weights(), vectors),
            tolerance,
        ),
        |held, point| {
            let Point {
                roots,
                e_core,
                into: active,
                integrals,
                fock,
                rdms,
                mut relaxed,
                diagonal,
                ..
            } = point;
            let (at, bases) = ((&dims.eri, dims.n_atom), (&shared.basis, aux));
            let (build, metric) = ((c, h), part(&metric.gpus()[GPU0], 0, q * q));
            let zc = &lagrangian.zc[..];
            let z = (part(z_o, 0, z_o.len()), part(z_c, 0, z_c.len()));
            let first = |[m1, s_x, h_x, v_x]: [&mut [f64]; 4]| {
                first_derivatives(shared, aux, &store, (m1, s_x, h_x, v_x));
            };
            let into = (&mut out.b[..], &mut out.zc[..], &mut out.z[..]);
            let pool = out.pool.clone();
            out.report = match (spans, &mut out.host) {
                (Bodies::One(spans, body), Host::One(host)) => {
                    let inputs = Inputs {
                        name,
                        f: &f,
                        manager,
                        at,
                        n_core: space.n_core,
                        bases,
                        charges: &charges,
                        build,
                        metric,
                        root: (vectors, eps, tolerance),
                        kept: (stacks, rows, kept.degenerate()),
                        lagrangian: (zc, z, lagrangian.adjoint(0).x),
                        cp: (cp_o, cp_c),
                    };
                    let [p0, p1, p2, p3, p4, p5, p6, p7, ..] = &mut out.parts;
                    let refuse = |reports: &[EmptyReport]| {
                        refusal(reports.iter().map(std::slice::from_ref), keyed)
                    };
                    let got = response(
                        held,
                        (scratch, spans, body),
                        inputs,
                        (
                            (roots.0, (e_core, active), integrals, fock, rdms, diagonal),
                            &mut relaxed,
                        ),
                        (into, [p0, p1, p2, p3, p4, p5, p6, p7].map(|p| &mut p[..])),
                        ((&mut out.work[..], host), &pool, (first, refuse)),
                    )?;
                    Report {
                        max_zc: got.max_zc,
                        residuals: got.residuals,
                        products: got.products,
                        asymmetry: got.asymmetry,
                        z_norm: got.z_norm,
                        max_theta: None,
                        max_zeta: None,
                        mu: None,
                    }
                }
                (Bodies::Qd(spans, body), Host::Qd(host)) => {
                    let w = w.as_deref().ok_or_else(|| {
                        Error::config(format!(
                            "{name}: a QD state's plan without nevpt2_eigenvector_response"
                        ))
                    })?;
                    let zeta = lagrangian.zeta(0);
                    let dynamic = dynamic.as_ref().map(Scalars::library);
                    let inputs = qd_response::Inputs {
                        name,
                        f: &f,
                        manager,
                        at,
                        bases,
                        charges: &charges,
                        build,
                        metric,
                        average: (casscf.weights(), casscf.energies(), vectors),
                        solve: (eps, tolerance),
                        kept: (stacks, rows, kept.degenerate()),
                        w,
                        dynamic,
                        lagrangian: Lagrangian {
                            zc,
                            z,
                            theta: lagrangian.theta(0),
                            zeta: &zeta,
                            x: lagrangian.adjoint(0).x,
                        },
                        cp: (cp_o, cp_c, cp_theta),
                    };
                    let refuse = |reports: &[QdEmptyReport]| {
                        refusal(reports.iter().map(|r| &r.kets[..]), keyed)
                    };
                    let got = qd_response(
                        held,
                        (scratch, spans, body),
                        &inputs,
                        (
                            (roots.0, (e_core, active), integrals, fock, rdms, diagonal),
                            &mut relaxed,
                        ),
                        (into, out.parts.each_mut().map(|p| &mut p[..])),
                        ((&mut out.work[..], host), &pool, (first, refuse)),
                    )?;
                    // Whether a pair of either kind is among the weights'.
                    let of = |kind| rotating_pairs(casscf.weights()).any(|r| r == kind);
                    Report {
                        max_zc: got.max_zc,
                        residuals: got.residuals,
                        products: got.products,
                        asymmetry: got.asymmetry,
                        z_norm: got.z_norm,
                        max_theta: of(true).then_some(got.max_theta),
                        max_zeta: of(false).then_some(got.max_zeta),
                        mu: dynamic.is_some().then_some(got.mu),
                    }
                }
                _ => unreachable!("the Output's host arrays are the layout's body's"),
            };
            Ok(())
        },
    )
}
