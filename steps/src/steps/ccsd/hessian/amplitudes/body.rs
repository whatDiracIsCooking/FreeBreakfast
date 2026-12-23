//! `ccsd_hessian_amplitudes`' body, the loop of [`CcsdHessianAmplitudesStep`]'s
//! doc over the step's guards, its ring streams, its lease and its readers'
//! outputs, with the host's rotations of h and B.

use fb_cc::ccsd::hessian::amplitudes::{self, Options};
use fb_cc::eom::solve::{Context, OnGpu, Sigma, tenants};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{HeapBuf, Lease};
use fb_core_gpu::device::{ForkStream, part};
use fb_core_gpu::flow::{Held, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::ResidentScratch;
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mp2::hessian::orbital_response;

use super::cut::layout;
use super::{CcsdHessianAmplitudesOutput, CcsdHessianAmplitudesStep};
use crate::bus::MainBus;
use crate::steps::ccsd::CcsdStep;
use crate::steps::ccsd::turn::ring_of;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian_response::HessianResponseStep;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::mo_store::MoStoreStep;
use crate::steps::scf::ScfStep;
use crate::steps::{GPU0, aux_basis};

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
    let manager = view.read(EriStep);
    let manager = manager.fitted()?;
    let CcsdHessianAmplitudesOutput {
        t_x,
        xi,
        fixed,
        first,
        one,
        squares,
        work,
        cut,
        phases: p,
        atoms: s,
        iterations,
        update,
    } = out;
    let (cut, p, s) = (*cut, *p, *s);
    let (n, q, n_atom) = (dims.n_ao, dims.eri.n_aux, dims.n_atom);
    let (f, n_occ, column) = (cut.f, cut.f + cut.o, cut.column());
    let rings: Vec<&ForkStream> = streams.gpus().iter().map(ring_of).collect::<Result<_>>()?;

    // The tenants, carved once.
    let on: Vec<OnGpu<'_>> = (0..rings.len())
        .map(|k| tenants(&cut, &p).carve(scratch, k))
        .collect();
    let zero = tenants(&cut, &p).carve_gpu0(scratch);
    let (l, at) = layout(&cut, &p, space, (q, n, s));
    let past = (l.tenants.device.bytes(), l.tenants.pinned.bytes());
    let mut solver = l.carve(scratch);
    let mut xi_x = scratch.device(GPU0, at.xi);
    let mut slab = scratch.device(GPU0, at.slab);
    let mut m1 = scratch.device(GPU0, at.m1);
    let mut h_xi = Some(scratch.pinned(GPU0, at.h_xi));
    let mut h_slab = Some(scratch.pinned(GPU0, at.h_slab));
    let mut h_m1 = scratch.pinned(GPU0, at.h_m1);
    let h_h = scratch.pinned(GPU0, at.h_h);
    let mut records = ResidentScratch::new(scratch, past);

    // M¹ up and h down; h in the orbitals.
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
    let [u, h, h_x, row, product] = squares;
    let c = scf.c();
    transform(n, c, &h_ao, product, h);
    drop(stage);

    let ctx = Context {
        cut,
        phases: p,
        eps: scf.epsilon(),
        store: [store.oo(), store.vo(), store.vv()],
        t1: ccsd.t1(),
        t2: ccsd.t2(),
    };
    let mut sigma = Sigma::new(&ctx, (on, zero), work);
    sigma.start(held, &rings)?;
    let options = Options {
        tolerance: table.tolerance,
        max_iterations: table.max_iterations,
    };
    let charges = point_charges(&shared.molecule);
    let c_device = part(scf.c_device(), 0, n * n);
    let [s_stack, _, _] = response.stacks();
    let blk = q * n * n;
    for batch in 0..n_atom.div_ceil(s) {
        let atoms = batch * s..((batch + 1) * s).min(n_atom);
        let (x0, k) = (3 * atoms.start, 3 * atoms.len());

        // 1. B^[x] of the batch, carried to the host; T^x + V^x.
        let stage = scope!("first-order blocks");
        let carried = &mut fixed[..];
        manager.transform_derivative(
            &dims.eri,
            (&shared.basis, aux),
            held,
            &mut records,
            atoms.clone(),
            (c_device, n),
            (c_device, n),
            part(&m1, 0, 3 * q * q),
            (&mut slab, s),
            |gpu, run, of| {
                let len = 3 * run.len() * blk;
                let at = 3 * (run.start - atoms.start) * blk;
                let staged = h_slab.take().expect("the slab's host end is home");
                let staged = turn_read!(gpu.stream().download(staged, &of)?)?;
                carried[at..at + len].copy_from_slice(&staged[..len]);
                h_slab = Some(staged);
                Ok(())
            },
        )?;
        let [kinetic, potential] = one;
        let len = 3 * atoms.len() * n * n;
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

        for c_at in 0..k {
            let x = x0 + c_at;
            // 2. U^x, h^x and B^x on the host.
            let stage = scope!("rotation");
            orbital_response(
                (n, n_occ, f),
                x,
                response.u(),
                s_stack,
                response.frozen_active(),
                u,
            );
            transform(n, c, &kinetic[c_at * n * n..][..n * n], product, h_x);
            rotate(n, u, h, h_x);
            let [oo, vo, vv] = first;
            for r in 0..q {
                // B^[x]_Q,pq at Q + n_aux (q + n p), then the rotation of
                // B_Q.
                let b = &fixed[c_at * blk..][..blk];
                for (pq, y) in product.iter_mut().enumerate() {
                    *y = b[r + q * (pq % n + n * (pq / n))];
                }
                unpack(n_occ, n, [store.oo(), store.vo(), store.vv()], r, row);
                rotate(n, u, row, product);
                pack(n_occ, n, product, r, [&mut *oo, &mut *vo, &mut *vv]);
            }
            drop(stage);

            // 3. ξ^x on every GPU and its solve.
            let stage = scope!("first-order amplitudes");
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
                &options,
            )
            .map_err(|e| e.with_context(format!("coordinate {x}, atom {atom}'s axis {axis}")))?;
            *iterations = (*iterations).max(ended.iterations);
            *update = update.max(ended.update);
            drop(stage);
        }
    }
    Ok(())
}

/// `Cᵀ M C` into `out`, `n × n` row-major, M and C column-major, through
/// `half`.
fn transform(n: usize, c: &[f64], m: &[f64], half: &mut [f64], out: &mut [f64]) {
    // half = M C, column-major.
    for q in 0..n {
        for mu in 0..n {
            half[mu + n * q] = (0..n).map(|nu| m[mu + n * nu] * c[nu + n * q]).sum();
        }
    }
    for p in 0..n {
        for q in 0..n {
            out[p * n + q] = (0..n).map(|mu| c[mu + n * p] * half[mu + n * q]).sum();
        }
    }
}

/// `x += Uᵀ m + m U` for m symmetric, `n × n`, U column-major, `x` and
/// `m` either order.
fn rotate(n: usize, u: &[f64], m: &[f64], x: &mut [f64]) {
    for p in 0..n {
        for q in 0..n {
            // (m U)_pq + (m U)_qp, m symmetric.
            let mu = |p: usize, q: usize| (0..n).map(|t| m[p * n + t] * u[t + n * q]).sum::<f64>();
            x[p * n + q] += mu(p, q) + mu(q, p);
        }
    }
}

/// Row `r` of the MO store's `[oo, vo, vv]` into `out`, the symmetric
/// `n × n` block over `n_occ` occupied orbitals first.
fn unpack(n_occ: usize, n: usize, [oo, vo, vv]: [&[f64]; 3], r: usize, out: &mut [f64]) {
    let v = n - n_occ;
    let (n_oo, n_vo, n_vv) = (n_occ * (n_occ + 1) / 2, v * n_occ, v * (v + 1) / 2);
    let (oo, vo, vv) = (
        &oo[r * n_oo..][..n_oo],
        &vo[r * n_vo..][..n_vo],
        &vv[r * n_vv..][..n_vv],
    );
    for p in 0..n {
        for q in 0..=p {
            let x = match (p < n_occ, q < n_occ) {
                (true, true) => oo[p * (p + 1) / 2 + q],
                (false, true) => vo[(p - n_occ) + v * q],
                _ => {
                    let (a, b) = (p - n_occ, q - n_occ);
                    vv[a * (a + 1) / 2 + b]
                }
            };
            (out[p * n + q], out[q * n + p]) = (x, x);
        }
    }
}

/// The symmetric `x`, `n × n`, into row `r` of the store's three layouts.
fn pack(n_occ: usize, n: usize, x: &[f64], r: usize, [oo, vo, vv]: [&mut HeapBuf<f64>; 3]) {
    let v = n - n_occ;
    let (n_oo, n_vo, n_vv) = (n_occ * (n_occ + 1) / 2, v * n_occ, v * (v + 1) / 2);
    let (oo, vo, vv) = (
        &mut oo[r * n_oo..][..n_oo],
        &mut vo[r * n_vo..][..n_vo],
        &mut vv[r * n_vv..][..n_vv],
    );
    for p in 0..n {
        for q in 0..=p {
            let y = x[p * n + q];
            match (p < n_occ, q < n_occ) {
                (true, true) => oo[p * (p + 1) / 2 + q] = y,
                (false, true) => vo[(p - n_occ) + v * q] = y,
                _ => {
                    let (a, b) = (p - n_occ, q - n_occ);
                    vv[a * (a + 1) / 2 + b] = y;
                }
            }
        }
    }
}
