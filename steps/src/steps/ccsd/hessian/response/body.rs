//! `ccsd_hessian_response`'s body, the steps of [`CcsdHessianResponseStep`]'s
//! doc over the step's guards, its lease and its readers' outputs, and its
//! scratch on gpu0 ([`tenants`]).

use std::marker::PhantomData;

use fb_cc::ccsd::hessian::response::part as traces;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::{Held, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{EriDims, EriManager, Store};
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mp2::hessian::{dim, orbital_response};

use super::{CcsdHessianResponseOutput, CcsdHessianResponseStep};
use crate::bus::MainBus;
use crate::steps::ccsd::cut::cut_of;
use crate::steps::ccsd::gradient::CcsdResponseStep;
use crate::steps::ccsd::hessian::amplitudes::CcsdHessianAmplitudesStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::densities::Ccsd;
use crate::steps::eri::EriStep;
use crate::steps::gradient::df::DfGradient;
use crate::steps::hessian_response::HessianResponseStep;
use crate::steps::overlap::OverlapStep;
use crate::steps::scf::ScfStep;
use crate::steps::{GPU0, OP_N, OP_T, aux_basis};

/// The step's scratch on gpu0: the derivative call's records first
/// ([`EriManager::gradient_scratch`]), then `S C`, D_rel, a working
/// square, a run's slab of `3 s` AO matrices and its image in the
/// orbitals; pinned, the host ends of the two.
pub(super) struct Tenants {
    /// Every device span.
    pub(super) device: Layout,
    /// Every pinned span.
    pub(super) pinned: Layout,
    sc: Span<f64>,
    d: Span<f64>,
    work: Span<f64>,
    slab: Span<f64>,
    mo: Span<f64>,
    h_slab: Span<f64>,
    h_mo: Span<f64>,
}

/// The layout at `eri` over `n_atom` atoms and runs of `s` atoms.
pub(super) fn tenants(eri: &EriDims, n_atom: usize, s: usize) -> Tenants {
    let n2 = eri.n_ao * eri.n_ao;
    let records = EriManager::gradient_scratch(eri, n_atom);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(records.0);
    let _: Span<u8> = pinned.span(records.1);
    Tenants {
        sc: device.span(n2),
        d: device.span(n2),
        work: device.span(n2),
        slab: device.span(3 * s * n2),
        mo: device.span(3 * s * n2),
        h_slab: pinned.span(3 * s * n2),
        h_mo: pinned.span(3 * s * n2),
        device,
        pinned,
    }
}

/// `out = Lᵀ X R` on gpu0, each `n × n` column-major, through `work`.
fn to_mo(
    gpu: &GpuResources,
    dn: i32,
    (left, right): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    x: Part<'_, f64>,
    work: &mut DeviceScratch<'_, f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    gpu.gemm(
        OP_N, OP_N, dn, dn, dn, 1.0, &x, dn, right, dn, 0.0, work, dn,
    )?;
    gpu.gemm(
        OP_T, OP_N, dn, dn, dn, 1.0, left, dn, &*work, dn, 0.0, out, dn,
    )
}

/// `out += m`, `out` row-major and `m` the `n × n` column-major.
fn rows(n: usize, m: &[f64], out: &mut [f64]) {
    for (r, row) in out.chunks_exact_mut(n).enumerate() {
        for (p, x) in row.iter_mut().enumerate() {
            *x += m[r + n * p];
        }
    }
}

/// The steps of the step's doc into `out`, but the sum.
///
/// # Errors
/// As [`CcsdHessianResponseStep`]'s `compute`.
#[allow(clippy::too_many_lines, reason = "the steps, in their order")]
pub(super) fn compute(
    out: &mut CcsdHessianResponseOutput,
    view: &View<'_, MainBus, CcsdHessianResponseStep>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
) -> Status {
    let shared = view.shared();
    let dims = &shared.dims;
    let aux = aux_basis::<CcsdHessianResponseStep>(shared)?;
    let cut = cut_of(shared)?;
    let (n, n_atom, s) = (dims.n_ao, dims.n_atom, out.atoms);
    let (nf, n_occ, n2) = (cut.f, cut.f + cut.o, n * n);
    let dn = dim(n)?;
    let (scf, overlap, core) = (
        view.read(ScfStep),
        view.read(OverlapStep),
        view.read(CoreHamiltonianStep),
    );
    let (response, relaxed) = (view.read(HessianResponseStep), view.read(CcsdResponseStep));
    let gradient = view.read(DfGradient::<Ccsd>(PhantomData));
    let amplitudes = view.read(CcsdHessianAmplitudesStep);
    let manager_out = view.read(EriStep);
    let manager = manager_out.fitted()?;
    let CcsdHessianResponseOutput {
        stacks: [u_stack, f_stack, s_wide],
        products: [hud, uw],
        squares: [h, w, half],
        one: [kinetic, potential],
        zeros,
        terms,
        ..
    } = out;
    let t = tenants(&dims.eri, n_atom, s);
    let mut sc = scratch.device(GPU0, t.sc);
    let mut d = scratch.device(GPU0, t.d);
    let mut work = scratch.device(GPU0, t.work);
    let mut slab = scratch.device(GPU0, t.slab);
    let mut mo = scratch.device(GPU0, t.mo);
    let mut h_slab = Some(scratch.pinned(GPU0, t.h_slab));
    let mut h_mo = Some(scratch.pinned(GPU0, t.h_mo));
    let c = part(scf.c_device(), 0, n2);

    // 1. S C, D_rel up, and W and h in the orbitals.
    let stage = scope!("constants");
    {
        let gpu = held.gpu(GPU0);
        let mut staged = h_slab.take().expect("the slab's host end is home");
        staged[..n2].copy_from_slice(relaxed.w_ao());
        staged[n2..2 * n2].copy_from_slice(relaxed.d_mo());
        let up = gpu
            .stream()
            .upload(&mut part_mut(&mut slab, 0, 2 * n2), staged)?;
        gpu.stream().copy_device(&mut d, &part(&slab, n2, n2))?;
        gpu.gemm(
            OP_N,
            OP_N,
            dn,
            dn,
            dn,
            1.0,
            overlap.s(),
            dn,
            &c,
            dn,
            0.0,
            &mut sc,
            dn,
        )?;
        to_mo(
            gpu,
            dn,
            (&sc, &sc),
            part(&slab, 0, n2),
            &mut work,
            &mut part_mut(&mut mo, 0, n2),
        )?;
        to_mo(
            gpu,
            dn,
            (&c, &c),
            part(core.h(), 0, n2),
            &mut work,
            &mut part_mut(&mut mo, n2, n2),
        )?;
        h_slab = Some(turn_read!(up)?);
        let staged = h_mo.take().expect("the image's host end is home");
        let staged = turn_read!(gpu.stream().download(staged, &part(&mo, 0, 2 * n2))?)?;
        w.fill(0.0);
        h.fill(0.0);
        rows(n, &staged[..n2], w);
        rows(n, &staged[n2..2 * n2], h);
        h_mo = Some(staged);
    }
    drop(stage);

    // 2. F^[x]'s one-electron part, a run of atoms at a time: h^[x] in
    // the orbitals, then `D_rel h^[x]` column-major, `h^[x] D_rel`
    // row-major.
    let stage = scope!("one-electron derivative");
    let charges = point_charges(&shared.molecule);
    for first in (0..n_atom).step_by(s) {
        let atoms = first..(first + s).min(n_atom);
        let (count, len) = (3 * atoms.len(), 3 * atoms.len() * n2);
        shared.host_pool().install(|| {
            kinetic_derivative_into(&shared.basis, atoms.clone(), &mut kinetic[..len]);
            potential_en_derivative_into(
                &shared.basis,
                &charges,
                atoms.clone(),
                &mut potential[..len],
            );
        });
        let gpu = held.gpu(GPU0);
        let mut staged = h_slab.take().expect("the slab's host end is home");
        for ((x, t), v) in staged[..len]
            .iter_mut()
            .zip(&kinetic[..len])
            .zip(&potential[..len])
        {
            *x = t + v;
        }
        let up = gpu
            .stream()
            .upload(&mut part_mut(&mut slab, 0, len), staged)?;
        for k in 0..count {
            to_mo(
                gpu,
                dn,
                (&c, &c),
                part(&slab, k * n2, n2),
                &mut work,
                &mut part_mut(&mut mo, k * n2, n2),
            )?;
        }
        for k in 0..count {
            gpu.gemm(
                OP_N,
                OP_N,
                dn,
                dn,
                dn,
                1.0,
                &d,
                dn,
                &part(&mo, k * n2, n2),
                dn,
                0.0,
                &mut part_mut(&mut slab, k * n2, n2),
                dn,
            )?;
        }
        h_slab = Some(turn_read!(up)?);
        let staged = h_mo.take().expect("the image's host end is home");
        let staged = turn_read!(gpu.stream().download(staged, &part(&slab, 0, len))?)?;
        f_stack[3 * first * n2..][..len].copy_from_slice(&staged[..len]);
        h_mo = Some(staged);
    }
    drop(stage);

    // 3. F^[x]'s two-electron part: the relaxed store against the
    // derivative integrals.
    let stage = scope!(info, "relaxed store against the derivative integrals");
    zeros.fill(0.0);
    manager.lambda_derivative(
        &dims.eri,
        (&shared.basis, aux),
        held,
        scratch,
        &[(&zeros[..], part(scf.d_device(), 0, n2))],
        Store::new(gradient.store(), c, c, -1.0),
        (&mut slab, s),
        |gpu, run, z| {
            let count = 3 * run.len();
            for k in 0..count {
                // The store's index is a density's: `S C` carries it.
                to_mo(
                    gpu,
                    dn,
                    (&c, &sc),
                    part(&z, k * n2, n2),
                    &mut work,
                    &mut part_mut(&mut mo, k * n2, n2),
                )?;
            }
            let staged = h_mo.take().expect("the image's host end is home");
            let staged = turn_read!(gpu.stream().download(staged, &part(&mo, 0, count * n2))?)?;
            for k in 0..count {
                rows(
                    n,
                    &staged[k * n2..][..n2],
                    &mut f_stack[(3 * run.start + k) * n2..][..n2],
                );
            }
            h_mo = Some(staged);
            Ok(())
        },
    )?;
    drop(stage);

    // 4. U^x on the host, row-major; the field's U^F, F^[F] = μ_c D_rel
    // and S^[F] = 0 after the coordinates'; the products and traces.
    let _stage = scope!("traces");
    let [s_stack, _, _] = response.stacks();
    let coords = 3 * n_atom;
    s_wide.fill(0.0);
    s_wide[..coords * n2].copy_from_slice(s_stack);
    let [u_field, mu, _] = response.field();
    let d_rel = relaxed.d_mo();
    for c_f in 0..3 {
        let x = coords + c_f;
        let u = &mut u_stack[x * n2..][..n2];
        u.fill(0.0);
        rows(n, &u_field[c_f * n2..][..n2], u);
        let mu_c = &mu[c_f * n2..][..n2];
        for (pq, f_pq) in f_stack[x * n2..][..n2].iter_mut().enumerate() {
            let (p, q) = (pq / n, pq % n);
            *f_pq = (0..n).map(|r| mu_c[p + n * r] * d_rel[r * n + q]).sum();
        }
    }
    for x in 0..coords {
        orbital_response(
            (n, n_occ, nf),
            x,
            response.u(),
            s_stack,
            response.frozen_active(),
            half,
        );
        let u = &mut u_stack[x * n2..][..n2];
        u.fill(0.0);
        rows(n, &half[..], u);
    }
    let [y, k] = amplitudes.stacks();
    traces(
        n,
        [&h[..], relaxed.d_mo(), &w[..]],
        [&u_stack[..], &f_stack[..], &s_wide[..], y, k],
        [&mut hud[..], &mut uw[..]],
        &mut half[..],
        &mut terms[..],
    );
    Ok(())
}
