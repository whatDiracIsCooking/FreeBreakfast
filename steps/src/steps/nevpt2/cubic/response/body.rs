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
use fb_mcscf::nevpt2::hessian_product::{product_len, sc_hessian_product};
use fb_mcscf::nevpt2::sc_hvp::{EmptyReport, POPULATED};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::third_derivative::ThirdDerivative;

use super::super::tenants::{BATCH, Tenants, layout};
use super::{Nevpt2CubicResponseOutput, Nevpt2CubicResponseStep};
use crate::bus::MainBus;
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian::sum::Hessian;
use crate::steps::hessian_shell::HessianShellStep;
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
fn up<'l>(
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

/// SC's refusal of every coordinate whose population of a perturber empty
/// by symmetry is past [`POPULATED`] of the coordinates' largest
/// population scale (`docs/nevpt2_cubic.md`, "Where there is no cubic"),
/// `reports` one a coordinate, each named by its index in `[hessian]
/// coordinates` where `keyed`, else by its Cartesian.
fn refusal(reports: &[EmptyReport], keyed: bool) -> Status {
    let scale = reports.iter().fold(0.0_f64, |s, r| s.max(r.scale));
    #[allow(clippy::disallowed_methods, reason = "the refused coordinates' names")]
    let refused: Vec<String> = (reports.iter().enumerate())
        .filter(|(_, r)| scale > 0.0 && r.population > POPULATED * scale)
        .map(|(i, r)| {
            let name = match keyed {
                true => format!("coordinate {i}"),
                false => format!("atom {}'s {}", i / 3, ["x", "y", "z"][i % 3]),
            };
            format!("{name} ({:.3e} of {scale:.3e})", r.population)
        })
        .collect();
    match refused.is_empty() {
        true => Ok(()),
        false => Err(Error::numerical(format!(
            "{}: under SC, {} populate a perturber empty by symmetry, where the energy has no \
             third derivative: at a symmetric geometry use PC",
            <Nevpt2CubicResponseStep as fb_core_gpu::flow::Step<MainBus>>::NAME,
            refused.join(", ")
        ))),
    }
}

/// The step's `compute` (its doc).
#[allow(
    clippy::too_many_lines,
    reason = "the integrals, the point, the product, Z's share and the solve, in order"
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
    let count = Pairs::new(m, nc, a)?.count();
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
        work,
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

    mixing_step(kappa, kappa_nr, eps, (nc, a))?;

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
                integrals: point_mo,
                mut relaxed,
                diagonal,
                ..
            } = point;
            let strings = roots.0;
            drop(stage);
            let mut sigma = sigma.carve(scratch, GPU0);
            let mut zc = dev(zc);
            io = up(held, io, &lagrangian.zc[..m2], &mut zc)?;
            let [mut h_dev, mut b_dev, mut c_dev] = stacks.map(dev);
            for (host, into) in [
                (h_dot, &mut h_dev),
                (b_dot, &mut b_dev),
                (c_dot, &mut c_dev),
            ] {
                io = up(held, io, host, into)?;
            }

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
                    let none = part(&h_dev, 0, 0);
                    let own = &mut part_mut(&mut products, 0, w * len);
                    let got = sc_hessian_product(
                        held.gpu(GPU0),
                        &f,
                        point_mo,
                        (&mut sigma, strings),
                        vector,
                        part(&zc, 0, m2),
                        BATCH,
                        directions,
                        (none, none, none),
                        (own, false),
                        (&mut end, &mut out.work[..]),
                        &mut work,
                    )?;
                    reports.extend(got.reports);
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
                (&b, eps, None),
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
            Ok(())
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A direction's report of `population` at the scale `scale`.
    fn report(population: f64, scale: f64) -> EmptyReport {
        EmptyReport {
            population,
            scale,
            ..EmptyReport::default()
        }
    }

    /// Three Cartesians that leave a symmetry plane populate the empty
    /// perturbers, the six others leave them at round-off: every refused one is
    /// named, by its Cartesian or by its index under `[hessian]
    /// coordinates`, and none in the plane is; nothing populated is no
    /// refusal.
    #[test]
    fn every_coordinate_that_populates_an_empty_perturber_is_named() {
        #[allow(clippy::disallowed_methods, reason = "a test's planted reports")]
        let reports: Vec<EmptyReport> = (0..9)
            .map(|x| match x % 3 {
                0 => report(3e-3, 0.4),
                _ => report(1e-16, 0.4),
            })
            .collect();
        let cartesian = refusal(&reports, false).unwrap_err().to_string();
        let keyed = refusal(&reports, true).unwrap_err().to_string();
        for (x, out) in [(0, true), (1, false), (2, false), (3, true), (6, true)] {
            let name = format!("atom {}'s {} (", x / 3, ["x", "y", "z"][x % 3]);
            assert_eq!(cartesian.contains(&name), out, "{name}: {cartesian}");
            assert_eq!(keyed.contains(&format!("coordinate {x} (")), out, "{keyed}");
        }
        assert!(cartesian.contains("nevpt2_cubic_response") && cartesian.contains("use PC"));
        assert!(refusal(&[report(1e-12, 0.4), report(0.0, 0.0)], false).is_ok());
    }
}
