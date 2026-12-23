//! `ccsd_hessian_amplitudes`' body, the loop of [`CcsdHessianAmplitudesStep`]'s
//! doc over the step's guards, its ring streams, its lease and its readers'
//! outputs, with the host's rotations of h and B and each coordinate's row
//! (`rows.rs`), then ζ and Q.

use std::ops::Range;

use fb_cc::ccsd::hessian::amplitudes::{self, Options};
use fb_cc::ccsd::hessian::store;
use fb_cc::eom::solve::{Context, OnGpu, Sigma, tenants, zeta};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Lease, PinnedScratch};
use fb_core_gpu::device::{ForkStream, GpuResources, Part, part};
use fb_core_gpu::flow::{Held, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::ResidentScratch;
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mp2::hessian::orbital_response;

use super::cut::{layout, manager};
use super::host::{first_order, partner, rotate, transform};
use super::rows::{self, Constants, Coordinate};
use super::{CcsdHessianAmplitudesOutput, CcsdHessianAmplitudesStep};
use crate::bus::MainBus;
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::gradient::{CcsdDensityStep, CcsdLambdaStep, CcsdResponseStep};
use crate::steps::ccsd::turn::ring_of;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian_response::HessianResponseStep;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;
use crate::steps::{GPU0, aux_basis};

/// The transform's carry: each run's `3 len` blocks of `blk` down through
/// `staged` into `carried` at the run's place in the batch from `start`.
fn carry<'a, 'l: 'a>(
    carried: &'a mut [f64],
    staged: &'a mut Option<PinnedScratch<'l, f64>>,
    (start, blk): (usize, usize),
) -> impl FnMut(&GpuResources, Range<usize>, Part<'_, f64>) -> Status + 'a {
    move |gpu, run, of| {
        let len = 3 * run.len() * blk;
        let at = 3 * (run.start - start) * blk;
        let h = staged.take().expect("the slab's host end is home");
        let h = turn_read!(gpu.stream().download(h, &of)?)?;
        carried[at..at + len].copy_from_slice(&h[..len]);
        *staged = Some(h);
        Ok(())
    }
}

/// The loop of the step's doc into `out`.
///
/// # Errors
/// As [`CcsdHessianAmplitudesStep`]'s `compute`.
#[allow(clippy::too_many_lines, reason = "the loop, in its order")]
pub(super) fn compute(
    out: &mut CcsdHessianAmplitudesOutput,
    view: &View<'_, MainBus, CcsdHessianAmplitudesStep>,
    held: &mut Held<'_>,
    streams: &StepStreams,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let dims = &shared.dims;
    let aux = aux_basis::<CcsdHessianAmplitudesStep>(shared)?;
    let table = shared.options::<CcsdHessianAmplitudesStep>();
    let space = shared.options::<CcsdStep>().diis_space;
    let (scf, core, store) = (
        view.read(ScfStep),
        view.read(CoreHamiltonianStep),
        view.read(MoStoreStep),
    );
    let (ccsd, shell, response) = (
        view.read(CcsdStep),
        view.read(HessianShellStep),
        view.read(HessianResponseStep),
    );
    let (lambda, density, relaxed) = (
        view.read(CcsdLambdaStep),
        view.read(CcsdDensityStep),
        view.read(CcsdResponseStep),
    );
    let manager_out = view.read(EriStep);
    let eri = manager_out.fitted()?;
    let CcsdHessianAmplitudesOutput {
        t_x,
        xi,
        fixed,
        first,
        one,
        squares,
        work,
        zeta: zeta_work,
        densities,
        found,
        stores,
        partner: b_partner,
        three_center,
        w,
        rows: k_a,
        quadratic,
        field: [field, field_rows],
        stacks: [y, k],
        cut,
        sizing: z,
        iterations,
        update,
    } = out;
    let (cut, z) = (*cut, *z);
    let (n, q, n_atom) = (dims.n_ao, dims.eri.n_aux, dims.n_atom);
    let (f, n_occ, column, s) = (cut.f, cut.f + cut.o, cut.column(), z.atoms);
    let (n2, blk, coords) = (n * n, q * n * n, 3 * n_atom);
    let rings: Vec<&ForkStream> = streams.gpus().iter().map(ring_of).collect::<Result<_>>()?;

    // The tenants, carved once.
    let on: Vec<OnGpu<'_>> = (0..rings.len())
        .map(|g| tenants(&cut, &z.sigma).carve(scratch, g))
        .collect();
    let zero = tenants(&cut, &z.sigma).carve_gpu0(scratch);
    let mut on_store: Vec<store::OnGpu<'_>> = (0..rings.len())
        .map(|g| layout(&cut, &z, space, (q, n)).2.carve(scratch, g))
        .collect();
    let mut on_zeta: Vec<zeta::OnGpu<'_>> = (0..rings.len())
        .map(|g| layout(&cut, &z, space, (q, n)).3.carve(scratch, g))
        .collect();
    let (l, at, _, _) = layout(&cut, &z, space, (q, n));
    let past = (l.tenants.device.bytes(), l.tenants.pinned.bytes());
    let [records_end, fit_end, _] = manager(&dims.eri, n_atom, past);
    let mut solver = l.carve(scratch);
    let mut xi_x = scratch.device(GPU0, at.xi);
    let mut slab = scratch.device(GPU0, at.slab);
    let mut m1 = scratch.device(GPU0, at.m1);
    let mut h_xi = Some(scratch.pinned(GPU0, at.h_xi));
    let mut h_slab = Some(scratch.pinned(GPU0, at.h_slab));
    let mut h_m1 = scratch.pinned(GPU0, at.h_m1);
    let h_h = scratch.pinned(GPU0, at.h_h);
    let mut records = ResidentScratch::new(scratch, past);
    let mut fit = ResidentScratch::new(scratch, records_end);
    let mut pass = ResidentScratch::new(scratch, fit_end);

    // M¹ up and h down; h in the orbitals; B in the store's layout.
    let stage = scope!("constants");
    shared
        .host_pool()
        .install(|| metric_first_gather(aux, shell.metric_first(), &mut h_m1));
    let h_ao = {
        let gpu = held.gpu(GPU0);
        // Nothing rewrites M¹'s host end: the `Pending` is dropped, its
        // bytes carved to the step's end.
        drop(gpu.stream().upload(&mut m1, h_m1)?);
        turn_read!(gpu.stream().download(h_h, core.h())?)?
    };
    let [u, h, h_x, row, product, a, b] = squares;
    let c = scf.c();
    transform(n, c, &h_ao, product, h);
    let blocks = [store.oo(), store.vo(), store.vv()];
    partner((n_occ, n, q), blocks, row, b_partner);
    drop(stage);

    let ctx = Context {
        cut,
        phases: z.sigma,
        eps: scf.epsilon(),
        store: blocks,
        t1: ccsd.t1(),
        t2: ccsd.t2(),
    };
    let mut sigma = Sigma::new(&ctx, (on, zero), work);
    sigma.start(held, &rings)?;
    let p = (&cut, &z.densities);
    store::start(
        p,
        (&mut held.all_gpus(), &rings),
        &mut on_store,
        densities,
        blocks,
        (ccsd.t1(), ccsd.t2()),
        (lambda.l1(), lambda.l2()),
    )?;
    let options = Options {
        tolerance: table.tolerance,
        max_iterations: table.max_iterations,
        first: 0,
    };
    let charges = point_charges(&shared.molecule);
    let c_device = part(scf.c_device(), 0, n2);
    let constants = Constants {
        bases: (&shared.basis, aux),
        metric_first: shell.metric_first(),
        charges: &charges,
        c: (c_device, c),
        h,
        store: blocks,
        g3_rel: relaxed.gamma3(),
    };
    let [s_stack, _, _] = response.stacks();
    let (u_all, frozen_active) = (response.u(), response.frozen_active());
    let [u_field, mu, _] = response.field();
    // U^x of a coordinate, U^F of the field's component x − 3 n_atom.
    let u_of = |x: usize, u: &mut [f64]| {
        if let Some(c_f) = x.checked_sub(coords) {
            u.copy_from_slice(&u_field[c_f * n2..][..n2]);
        } else {
            orbital_response((n, n_occ, f), x, u_all, s_stack, frozen_active, u);
        }
    };
    field.fill(0.0);
    // The batches of atoms, then the field's three components as one more
    // with no derivative integrals: B^[F] = r^F = 0, h^[F] = μ_c.
    let batches = n_atom.div_ceil(s);
    for batch in 0..=batches {
        let is_field = batch == batches;
        let atoms = batch * s..((batch + 1) * s).min(n_atom);
        let (x0, width) = if is_field {
            (coords, 3)
        } else {
            (3 * atoms.start, 3 * atoms.len())
        };
        let m1 = part(&m1, 0, 3 * q * q);
        let bases = (&shared.basis, aux);
        let [kinetic, potential] = one;
        if is_field {
            fixed[..3 * blk].fill(0.0);
        } else {
            // 1. B^[x] of the batch, carried to the host; T^x + V^x.
            let stage = scope!("first-order blocks");
            eri.transform_derivative(
                &dims.eri,
                bases,
                held,
                &mut records,
                atoms.clone(),
                (c_device, n),
                (c_device, n),
                m1,
                (&mut slab, s),
                carry(fixed, &mut h_slab, (atoms.start, blk)),
            )?;
            let len = width * n2;
            shared.host_pool().install(|| {
                kinetic_derivative_into(&shared.basis, atoms.clone(), &mut kinetic[..len]);
                potential_en_derivative_into(
                    &shared.basis,
                    &charges,
                    atoms.clone(),
                    &mut potential[..len],
                );
            });
            for (t, v) in kinetic[..len].iter_mut().zip(&potential[..len]) {
                *t += v;
            }
            drop(stage);
        }

        for c_at in 0..width {
            let x = x0 + c_at;
            // 2. U^x, h^x and B^x on the host.
            let stage = scope!("rotation");
            u_of(x, u);
            if is_field {
                h_x.copy_from_slice(&mu[c_at * n2..][..n2]);
            } else {
                transform(n, c, &kinetic[c_at * n2..][..n2], product, h_x);
            }
            rotate(n, u, h, h_x);
            let fixed_x = &fixed[c_at * blk..][..blk];
            first_order((n_occ, n, q), fixed_x, u, blocks, (row, product), first);
            drop(stage);

            // 3. ξ^x on every GPU and its solve.
            let stage = scope!("first-order amplitudes");
            let [oo, vo, vv] = &*first;
            sigma.xi(held, &rings, [oo, vo, vv], h_x, &mut xi_x)?;
            {
                let gpu = held.gpu(GPU0);
                let staged = h_xi.take().expect("ξ's host end is home");
                let staged = turn_read!(gpu.stream().download(staged, &xi_x)?)?;
                xi.copy_from_slice(&staged[..column]);
                h_xi = Some(staged);
            }
            let (atom, axis) = (x / 3, x % 3);
            let ended = amplitudes::solve(
                &ctx,
                held,
                &rings,
                (&mut sigma, &mut solver),
                (xi, &mut t_x[x * column..][..column]),
                &Options {
                    first: x,
                    ..options
                },
            )
            .map_err(|e| {
                e.with_context(if is_field {
                    format!("the field's component {c_at}")
                } else {
                    format!("coordinate {x}, atom {atom}'s axis {axis}")
                })
            })?;
            *iterations = (*iterations).max(ended.iterations);
            *update = update.max(ended.update);
            drop(stage);
        }

        // 4. r^x of the batch into B^[x]'s slab and host buffer.
        if !is_field {
            let stage = scope!("first-order rows");
            eri.transform_derivative_response(
                &dims.eri,
                bases,
                held,
                &mut records,
                atoms.clone(),
                (c_device, n),
                (c_device, n),
                m1,
                (&mut slab, s),
                carry(fixed, &mut h_slab, (atoms.start, blk)),
            )?;
            drop(stage);
        }

        for c_at in 0..width {
            let x = x0 + c_at;
            // 5. β^x on the host; the coordinate's densities at t^x and
            // X = β^x on every GPU; its row and stacks.
            let stage = scope!("first-order densities");
            u_of(x, u);
            let fixed_x = &fixed[c_at * blk..][..blk];
            first_order((n_occ, n, q), fixed_x, u, blocks, (row, product), first);
            let (t2x, t1x) = t_x[x * column..][..column].split_at(cut.l2());
            let [d_x, g3_x, g3_beta] = found;
            let [oo, vo, vv] = &*first;
            store::coordinate(
                p,
                (&mut held.all_gpus(), &rings),
                &mut on_store,
                densities,
                (blocks, [oo, vo, vv]),
                (ccsd.t1(), (t1x, t2x)),
                (density.x(), relaxed.z()),
                (d_x, g3_x, g3_beta),
            )?;
            drop(stage);
            // Kᵃ_(x, F_c) = Σ D^(x) μ_c, the field's only derivative
            // integral.
            if !is_field {
                for (c_f, mu_c) in mu.chunks_exact(n2).enumerate() {
                    field[3 * x + c_f] += d_x.iter().zip(mu_c).map(|(d, m)| d * m).sum::<f64>();
                }
            }
            let row = if is_field {
                &mut field_rows[c_at * coords..][..coords]
            } else {
                &mut k_a[x * coords..][..coords]
            };
            rows::coordinate(
                eri,
                (&dims.eri, shared.host_pool()),
                held,
                (&mut fit, &mut pass),
                &constants,
                (n_occ, n, q),
                (
                    u,
                    Coordinate {
                        d_x,
                        g3_x,
                        g3_beta,
                        stores,
                        partner: b_partner,
                        three_center,
                        w,
                    },
                ),
                (row, [&mut y[x * n2..][..n2], &mut k[x * n2..][..n2]]),
                [h_x, a, b],
            )?;
        }
    }
    // ζ^y on every GPU, between the sigma's turns, and Q's column y.
    let stage = scope!("quadratic");
    for y in 0..coords {
        let t_y = &t_x[y * column..][..column];
        sigma.zeta(
            held,
            &rings,
            (&z.zeta, &mut on_zeta, zeta_work),
            (&densities.vv, &densities.lad),
            h,
            (lambda.l1(), lambda.l2()),
            t_y,
            xi,
        )?;
        for (x, t) in t_x.chunks_exact(column).enumerate() {
            let q_xy: f64 = t.iter().zip(&**xi).map(|(a, b)| a * b).sum();
            match x.checked_sub(coords) {
                Some(c_f) => field[3 * y + c_f] += q_xy,
                None => quadratic[x * coords + y] = q_xy,
            }
        }
    }
    drop(stage);
    // The part, Kᵃ + Kᵃᵀ + Q.
    for x in 0..coords {
        for x2 in 0..x {
            let sum = k_a[x * coords + x2] + k_a[x2 * coords + x];
            (k_a[x * coords + x2], k_a[x2 * coords + x]) = (sum, sum);
        }
        k_a[x * coords + x] *= 2.0;
    }
    for (part, q) in k_a.iter_mut().zip(&**quadratic) {
        *part += q;
    }
    // The field's block, Kᵃ_(F_c, x) + Kᵃ_(x, F_c) + t^F_c·ζ^x.
    for (c_f, row) in field_rows.chunks_exact(coords).enumerate() {
        for (x, k_fx) in row.iter().enumerate() {
            field[3 * x + c_f] += k_fx;
        }
    }
    Ok(())
}
