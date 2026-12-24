//! `nevpt2_cubic_response`'s `compute` (the step's doc), in a module of its
//! own beside the step, which would pass its length's cap with it.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Lease, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, part, part_mut};
use fb_core_gpu::flow::{Held, View};
use fb_core_gpu::{scope, turn_read};
use fb_mcscf::nevpt2::cubic_response::n_share::{NShare, n_share};
use fb_mcscf::nevpt2::cubic_response::solve::solve;
use fb_mcscf::nevpt2::cubic_response::source::source;
use fb_mcscf::nevpt2::cubic_response::z_share::z_share;
use fb_mcscf::nevpt2::hessian::{accumulate, mixing_step};
use fb_mcscf::nevpt2::hessian_product::product_len;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::third_derivative::ThirdDerivative;

use super::super::tenants::{Tenants, layout};
use super::parts::{Inputs, parts};
use super::product::{At, PcEnds, coordinate_records, hessian_product};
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

/// The one root's weight.
const WEIGHTS: [f64; 1] = [1.0];

/// `host` up into `dst`'s head through the pinned end `end`, handed back
/// once the copy is done.
pub(super) fn up<'l>(
    held: &mut Held<'_>,
    mut end: PinnedScratch<'l, f64>,
    host: &[f64],
    dst: &mut impl DeviceSliceMut<f64>,
) -> Result<PinnedScratch<'l, f64>> {
    end[..host.len()].copy_from_slice(host);
    let stream = held.gpu(GPU0).stream();
    Ok(turn_read!(
        stream.upload(&mut part_mut(dst, 0, host.len()), end)?
    )?)
}

/// The step's `compute` (its doc).
#[allow(
    clippy::too_many_lines,
    reason = "the integrals, the point, the product, Z's share, the solve and the parts, in order"
)]
pub(super) fn compute(
    out: &mut Nevpt2CubicResponseOutput,
    view: &View<'_, MainBus, Nevpt2CubicResponseStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let dims = &shared.dims;
    let aux = aux_basis::<Nevpt2CubicResponseStep>(shared)?;
    let (space, sets) = space(shared)?;
    let f = functional(shared, &space);
    let kept = view.read(Nevpt2HessianResponseStep);
    let Some(([h_dot, b_dot, c_dot, kappa, kappa_nr], rows)) = kept.kept() else {
        return Err(Error::config(format!(
            "{}: nevpt2_hessian_response kept no tangents",
            <Nevpt2CubicResponseStep as fb_core_gpu::flow::Step<MainBus>>::NAME
        )));
    };
    let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
    let (m, n_atom) = (n, dims.n_atom);
    let (m2, qm2, x) = (m * m, q * m * m, 3 * n_atom);
    let k = rows.len() / x;
    let pairs = Pairs::new(m, nc, a)?;
    let count = pairs.count();
    let dim = sets.0.count() * sets.1.count();
    let (per, len) = (count + dim, product_len(&f, dim));
    let t = layout(shared, (&space, &sets), (&f, k), |w| {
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
    let Tenants {
        point: point_spans,
        width,
        sigma,
        m1,
        q_t,
        walk,
        run,
        integrals,
        stacks,
        zc,
        products,
        op,
        lambda,
        block,
        parts: part_spans,
        work,
        pc,
        info,
        h_info,
        h_first,
        h_end,
        h_io,
        ..
    } = t;
    let dev = |span| scratch.device(GPU0, span);
    let mut io = scratch.pinned(GPU0, h_io);
    let mut end = Some(scratch.pinned(GPU0, h_end));
    let mut work = dev(work);
    let work_len = work.len();

    let records = pc.map(|_| coordinate_records(kept.degenerate(), rows, x));
    if pc.is_none() {
        mixing_step(kappa, kappa_nr, eps, (nc, a))?;
    }
    let pool = out.pool.clone();
    let (mut pc_info, mut h_info) = (
        scratch.device(GPU0, info),
        Some(scratch.pinned(GPU0, h_info)),
    );
    let mut ends = pc.map(|pc| PcEnds {
        pc,
        pool: &pool,
        info: &mut pc_info,
        h_info: &mut h_info,
    });

    let stage = scope!(info, "integrals");
    let [mut h_m1, mut s_x, mut h_x, mut v_x] = h_first.map(|s| scratch.pinned(GPU0, s));
    first_derivatives(
        shared,
        aux,
        &store,
        (&mut h_m1, &mut s_x, &mut h_x, &mut v_x),
    );
    let mut m1 = dev(m1);
    let _ = turn_read!(held.gpu(GPU0).stream().upload(&mut m1, h_m1)?)?;
    let mut q_t = dev(q_t);
    io = up(held, io, rows, &mut q_t)?;
    let q_t = part(&q_t, 0, x * k);
    let [mut h_a, mut tau_a, mut w_a] = integrals.map(dev);
    let [mut h_run, mut tau_run, mut w_run] = run.map(dev);
    for (stack, l) in [(&mut h_a, m2), (&mut tau_a, m2), (&mut w_a, qm2)] {
        held.gpu(GPU0)
            .stream()
            .zero(&mut part_mut(stack, 0, k * l))?;
    }
    let mut walk = walk.carve(scratch);
    for atom in 0..n_atom {
        let block = 3 * atom * n * n..3 * (atom + 1) * n * n;
        walk.integrals(
            manager,
            (&dims.eri, (&shared.basis, aux)),
            held,
            atom..atom + 1,
            (&s_x[block.clone()], &h_x[block]),
            part(&m1, 0, 3 * q * q),
            c,
            (&mut h_run, &mut tau_run, &mut w_run),
        )?;
        let gpu = held.gpu(GPU0);
        for (chunk, rows, stack) in [
            (&h_run, m2, &mut h_a),
            (&tau_run, m2, &mut tau_a),
            (&w_run, qm2, &mut w_a),
        ] {
            let into = &mut part_mut(stack, 0, k * rows);
            accumulate(
                gpu,
                (q_t, x),
                (3 * atom, 3),
                (part(chunk, 0, 3 * rows), rows),
                into,
            )?;
        }
    }
    drop(stage);

    let stage = scope!(info, "point");
    prelude(
        (manager, (&dims.eri, &shared.basis)),
        held,
        (point_spans.prelude, scratch),
        ((h, c, m), (nc, a), shared.e_nuc),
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
                integrals: point_mo,
                fock,
                rdms,
                mut relaxed,
                diagonal,
                ..
            } = point;
            let strings = roots.0;
            drop(stage);
            let mut sigma = sigma.carve(scratch, GPU0);
            let mut zc = dev(zc);
            io = up(held, io, &lagrangian.zc[..m2], &mut zc)?;
            let at = At::new(&f, point_mo, vector, part(&zc, 0, m2), strings);
            let [mut h_dev, mut b_dev, mut c_dev] = stacks.map(dev);
            for (host, into) in [
                (h_dot, &mut h_dev),
                (b_dot, &mut b_dev),
                (c_dot, &mut c_dev),
            ] {
                io = up(held, io, host, into)?;
            }
            let mut pt = part_spans.carve(scratch);
            let directions =
                [(&h_dev, m2), (&b_dev, qm2), (&c_dev, dim)].map(|(d, l)| part(d, 0, k * l));
            io = pt.start(
                held,
                (rows, &mut out.host),
                io,
                (directions, [m2, qm2, dim]),
            )?;

            let stage = scope!(info, "product");
            let mut products = dev(products);
            #[allow(
                clippy::disallowed_methods,
                reason = "the reports and N's share, the library's host vectors, a run after another"
            )]
            let (reports, n) = {
                let mut reports = Vec::new();
                let mut n: Option<NShare> = None;
                for start in (0..k).step_by(width) {
                    let w = width.min(k - start);
                    let directions = (
                        part(&h_dev, start * m2, w * m2),
                        part(&b_dev, start * qm2, w * qm2),
                        part(&c_dev, start * dim, w * dim),
                    );
                    let got = hessian_product(
                        held.gpu(GPU0),
                        at,
                        &mut sigma,
                        directions,
                        &mut part_mut(&mut products, 0, w * len),
                        (&mut end, &mut out.work[..]),
                        (&mut part_mut(&mut work, 0, work_len), ends.as_mut()),
                    )?;
                    reports.extend(got);
                    let run = part(&products, 0, w * len);
                    pt.first_order(held.gpu(GPU0), (start, w), (run, [m2, qm2, dim]))?;
                    let share = n_share(
                        held.gpu(GPU0),
                        &f,
                        part(&products, 0, w * len),
                        dim,
                        &mut end,
                    )?;
                    match n.as_mut() {
                        Some(n) => {
                            n.rows.extend(share.rows);
                            n.koo.extend(share.koo);
                        }
                        None => n = Some(share),
                    }
                }
                (
                    reports,
                    n.ok_or_else(|| Error::config("nevpt2_cubic_response: no coordinates"))?,
                )
            };
            refusal(&reports, keyed)?;
            drop(stage);

            let stage = scope!(info, "z share");
            let (z_o, z_c) = lagrangian.multipliers();
            let mut lambda = dev(lambda);
            let stream = held.gpu(GPU0).stream();
            stream.copy_device(&mut part_mut(&mut lambda, 0, count), &part(z_o, 0, count))?;
            stream.copy_device(&mut part_mut(&mut lambda, count, dim), &part(z_c, 0, dim))?;
            let multipliers = turn_read!(stream.download(io, &part(&lambda, 0, per))?)?;
            let mut op = op.carve(scratch);
            let mut third = ThirdDerivative::new(
                manager,
                (&dims.eri, &shared.basis),
                held,
                (c, h),
                strings,
                (vector, &WEIGHTS),
                part(&lambda, 0, per),
                &mut op,
            )?;
            let share = z_share(
                held,
                (&mut third, &mut relaxed),
                (&mut sigma, strings),
                (m, nc, a),
                (vector, (&multipliers[..count], &multipliers[count..per])),
                (
                    &part(&h_a, 0, k * m2),
                    &part(&tau_a, 0, k * m2),
                    &part(&w_a, 0, k * qm2),
                ),
                (kappa, c_dot),
                &mut part_mut(&mut work, 0, work_len),
                &mut end,
            )?;
            let b = source(n, &share);
            drop(stage);

            let _solve = scope!(info, "solve");
            let mut block = block.carve(scratch);
            let got = solve(
                held,
                (&mut block, &mut relaxed),
                (diagonal, tolerance),
                &f,
                (&b, eps, records.as_deref()),
                (point_mo, vector),
                (&mut sigma, strings),
                (&mut end, &mut out.work[..]),
                &mut part_mut(&mut work, 0, work_len),
            )?;
            for i in 0..k {
                let column = &mut out.b[i * (per + m2)..(i + 1) * (per + m2)];
                column[..per].copy_from_slice(&b.rows[i * per..(i + 1) * per]);
                column[per..].copy_from_slice(&b.koo[i * m2..(i + 1) * m2]);
                let z = &mut out.z[i * per..(i + 1) * per];
                z[..count].copy_from_slice(&got.orbital[i * count..(i + 1) * count]);
                z[count..].copy_from_slice(&got.ci[i * dim..(i + 1) * dim]);
            }
            out.zc.copy_from_slice(&got.zc[..k * m2]);
            out.report.max_zc = got.max_zc;
            out.report.residuals = got.residuals;
            out.report.products = got.products;
            drop(_solve);

            let (cp_o, cp_c, _) = cp.lambda();
            let inputs = Inputs {
                shared,
                f: &f,
                manager,
                aux,
                build: (c, h),
                fit: (
                    part(&metric.gpus()[GPU0], 0, q * q),
                    part(&m1, 0, 3 * q * q),
                ),
                ao: (&s_x[..], &h_x[..]),
                point: (point_mo.0, point_mo.1, vector),
                zc: part(&zc, 0, m2),
                strings,
                active: (e_core, into),
                fock,
                rdms,
                rows,
                kappa: (kappa, kappa_nr),
                share: &share,
                x_n: lagrangian.adjoint(0).x,
                cp: (&cp_o[..x * count], &cp_c[..x * dim]),
                pairs: &pairs,
            };
            out.report.asymmetry = parts(
                &inputs,
                held,
                (&mut pt, scratch),
                (&mut relaxed, &mut sigma),
                (&mut end, multipliers, &mut work),
                (out, ends.as_mut()),
            )?;
            Ok(())
        },
    )
}
