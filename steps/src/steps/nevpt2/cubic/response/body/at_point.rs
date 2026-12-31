//! `nevpt2_cubic_response`'s body at the point: [`at_point`] picks the one
//! the layout chose, [`one_root`] over
//! [`response`](fb_mrpt::nevpt2::cubic::response::response) or [`qd_state`]
//! over [`qd_response`], each handed the first derivatives' host ends and
//! SC's empty-perturber refusal.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::device::{DeviceSlice, part};
use fb_core_gpu::flow::Held;
use fb_mcscf::zvector::rotating_pairs;
use fb_mrpt::nevpt2::cubic::qd_response::{self, Lagrangian, qd_response};
use fb_mrpt::nevpt2::cubic::response::{self, Inputs, Spans, response};
use fb_mrpt::nevpt2::cubic::{one_root as one_body, qd_body};
use fb_mrpt::nevpt2::qd_hvp::QdEmptyReport;
use fb_mrpt::nevpt2::sc_hvp::EmptyReport;

use super::super::super::tenants::Bodies;
use super::super::Nevpt2CubicResponseOutput;
use super::super::dynamic::Scalars;
use super::super::output::{Host, Report};
use super::super::refusal::refusal;
use super::{Reads, Sinks};
use crate::steps::nevpt2::hessian::first_derivatives;
use crate::steps::nevpt2::response::prelude::Point;

/// The body the layout chose, at the point, its scalars into the
/// `Output`'s report.
pub(super) fn at_point(
    out: &mut Nevpt2CubicResponseOutput,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
    spans: Bodies,
    reads: &Reads<'_>,
    point: Point<'_, '_>,
) -> Status {
    let pool = out.pool.clone();
    let (b, zc, z) = (&mut out.b[..], &mut out.zc[..], &mut out.z[..]);
    let (parts, work, pool) = (&mut out.parts, &mut out.work[..], &pool);
    out.report = match (spans, &mut out.host) {
        (Bodies::One(spans, body), Host::One(host)) => {
            let sinks = Sinks {
                b,
                zc,
                z,
                parts,
                work,
                host,
                pool,
            };
            one_root(held, scratch, spans, body, reads, point, sinks)?
        }
        (Bodies::Qd(spans, body), Host::Qd(host)) => {
            let sinks = Sinks {
                b,
                zc,
                z,
                parts,
                work,
                host,
                pool,
            };
            qd_state(held, scratch, spans, body, reads, point, sinks)?
        }
        _ => unreachable!("the Output's host arrays are the layout's body's"),
    };
    Ok(())
}

/// One root's parts and solve at the point, [`response`] over the reads.
fn one_root(
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
    spans: Spans,
    body: one_body::Spans,
    r: &Reads<'_>,
    point: Point<'_, '_>,
    sinks: Sinks<'_, response::Host>,
) -> Result<Report> {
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
    let dims = &r.shared.dims;
    let (z_o, z_c) = r.lagrangian.multipliers();
    let first = |[m1, s_x, h_x, v_x]: [&mut [f64]; 4]| {
        first_derivatives(r.shared, r.aux, r.store, (m1, s_x, h_x, v_x));
    };
    let inputs = Inputs {
        name: r.name,
        f: r.f,
        manager: r.manager,
        at: (&dims.eri, dims.n_atom),
        n_core: r.n_core,
        bases: (&r.shared.basis, r.aux),
        charges: r.charges,
        build: (r.c, r.h),
        metric: r.metric,
        root: (r.vectors, r.eps, r.tolerance),
        kept: (r.stacks, r.rows, r.degenerate),
        lagrangian: (
            &r.lagrangian.zc[..],
            (part(z_o, 0, z_o.len()), part(z_c, 0, z_c.len())),
            r.lagrangian.adjoint(0).x,
        ),
        cp: (r.cp_o, r.cp_c),
    };
    let [p0, p1, p2, p3, p4, p5, p6, p7, ..] = sinks.parts;
    let refuse =
        |reports: &[EmptyReport]| refusal(reports.iter().map(std::slice::from_ref), r.keyed);
    let got = response(
        held,
        (scratch, spans, body),
        inputs,
        (
            (roots.0, (e_core, active), integrals, fock, rdms, diagonal),
            &mut relaxed,
        ),
        (
            (sinks.b, sinks.zc, sinks.z),
            [p0, p1, p2, p3, p4, p5, p6, p7].map(|p| &mut p[..]),
        ),
        ((sinks.work, sinks.host), sinks.pool, (first, refuse)),
    )?;
    Ok(Report {
        max_zc: got.max_zc,
        residuals: got.residuals,
        products: got.products,
        asymmetry: got.asymmetry,
        z_norm: got.z_norm,
        max_theta: None,
        max_zeta: None,
        mu: None,
        weights_residual: None,
    })
}

/// A QD state's parts and solve at the point, [`qd_response`] over the
/// reads.
///
/// # Errors
/// A plan without the eigenvectors' response; then [`qd_response`]'s.
fn qd_state(
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
    spans: qd_response::Spans,
    body: qd_body::Spans,
    r: &Reads<'_>,
    point: Point<'_, '_>,
    sinks: Sinks<'_, qd_response::Host>,
) -> Result<Report> {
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
    let (dims, name) = (&r.shared.dims, r.name);
    let (z_o, z_c) = r.lagrangian.multipliers();
    let first = |[m1, s_x, h_x, v_x]: [&mut [f64]; 4]| {
        first_derivatives(r.shared, r.aux, r.store, (m1, s_x, h_x, v_x));
    };
    let w = r.w.ok_or_else(|| {
        Error::config(format!(
            "{name}: a QD state's plan without nevpt2_eigenvector_response"
        ))
    })?;
    let zeta = r.lagrangian.zeta(0);
    let dynamic = r.dynamic.map(Scalars::library);
    let inputs = qd_response::Inputs {
        name,
        f: r.f,
        manager: r.manager,
        at: (&dims.eri, dims.n_atom),
        bases: (&r.shared.basis, r.aux),
        charges: r.charges,
        build: (r.c, r.h),
        metric: r.metric,
        average: (r.casscf.weights(), r.casscf.energies(), r.vectors),
        solve: (r.eps, r.tolerance),
        kept: (r.stacks, r.rows, r.degenerate),
        w,
        dynamic,
        lagrangian: Lagrangian {
            zc: &r.lagrangian.zc[..],
            z: (part(z_o, 0, z_o.len()), part(z_c, 0, z_c.len())),
            theta: r.lagrangian.theta(0),
            zeta: &zeta,
            x: r.lagrangian.adjoint(0).x,
        },
        cp: (r.cp_o, r.cp_c, r.cp_theta),
    };
    let refuse = |reports: &[QdEmptyReport]| refusal(reports.iter().map(|r| &r.kets[..]), r.keyed);
    let got = qd_response(
        held,
        (scratch, spans, body),
        &inputs,
        (
            (roots.0, (e_core, active), integrals, fock, rdms, diagonal),
            &mut relaxed,
        ),
        (
            (sinks.b, sinks.zc, sinks.z),
            sinks.parts.each_mut().map(|p| &mut p[..]),
        ),
        ((sinks.work, sinks.host), sinks.pool, (first, refuse)),
    )?;
    // Whether a pair of either kind is among the weights'.
    let of = |kind| rotating_pairs(r.casscf.weights()).any(|r| r == kind);
    Ok(Report {
        max_zc: got.max_zc,
        residuals: got.residuals,
        products: got.products,
        asymmetry: got.asymmetry,
        z_norm: got.z_norm,
        max_theta: of(true).then_some(got.max_theta),
        max_zeta: of(false).then_some(got.max_zeta),
        mu: dynamic.is_some().then_some(got.mu),
        weights_residual: r.dynamic.map(|d| d.weights_residual(r.casscf)),
    })
}
