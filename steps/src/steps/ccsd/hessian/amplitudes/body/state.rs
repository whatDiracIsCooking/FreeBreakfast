//! What `ccsd_hessian_amplitudes`' body holds across its loop: the readers'
//! outputs ([`Readers`]), the loop's counts ([`Sizes`]) and a batch's
//! ([`Batch`]), the lease's tenants ([`carve`]) and the output's host
//! buffers ([`split`]).

use std::ops::Range;

use fb_cc::ccsd::hessian::amplitudes::Solver;
use fb_cc::ccsd::hessian::store;
use fb_cc::eom::solve::{Gpu0, OnGpu, Work, tenants, zeta};
use fb_core_gpu::budget::{DeviceScratch, HeapBuf, Lease, PinnedScratch};
use fb_core_gpu::flow::{Read, View};
use fb_integrals::df_eri::ResidentScratch;

use super::super::cut::{Sizing, layout, manager};
use super::super::{CcsdHessianAmplitudesOutput, CcsdHessianAmplitudesStep};
use crate::bus::{Dims, MainBus};
use crate::steps::GPU0;
use crate::steps::ccsd::cut::Cut;
use crate::steps::ccsd::gradient::{
    CcsdDensityOutput, CcsdDensityStep, CcsdLambdaOutput, CcsdLambdaStep, CcsdResponseOutput,
    CcsdResponseStep,
};
use crate::steps::ccsd::{CcsdOutput, CcsdStep};
use crate::steps::core_hamiltonian::{CoreHamiltonianOutput, CoreHamiltonianStep};
use crate::steps::eri::{Eri, EriStep};
use crate::steps::hessian_response::{HessianResponseOutput, HessianResponseStep};
use crate::steps::hessian_shell::{HessianShellOutput, HessianShellStep};
use crate::steps::mo_store::{MoStoreOutput, MoStoreStep};
use crate::steps::scf::{ScfOutput, ScfStep};

/// The outputs the step reads, held for the body.
pub(super) struct Readers<'a> {
    pub(super) scf: Read<'a, ScfOutput>,
    pub(super) core: Read<'a, CoreHamiltonianOutput>,
    pub(super) store: Read<'a, MoStoreOutput>,
    pub(super) ccsd: Read<'a, CcsdOutput>,
    pub(super) shell: Read<'a, HessianShellOutput>,
    pub(super) response: Read<'a, HessianResponseOutput>,
    pub(super) lambda: Read<'a, CcsdLambdaOutput>,
    pub(super) density: Read<'a, CcsdDensityOutput>,
    pub(super) relaxed: Read<'a, CcsdResponseOutput>,
    pub(super) eri: Read<'a, Eri>,
}

impl<'a> Readers<'a> {
    /// Every output `view`'s step reads.
    pub(super) fn of(view: &View<'a, MainBus, CcsdHessianAmplitudesStep>) -> Self {
        Self {
            scf: view.read(ScfStep),
            core: view.read(CoreHamiltonianStep),
            store: view.read(MoStoreStep),
            ccsd: view.read(CcsdStep),
            shell: view.read(HessianShellStep),
            response: view.read(HessianResponseStep),
            lambda: view.read(CcsdLambdaStep),
            density: view.read(CcsdDensityStep),
            relaxed: view.read(CcsdResponseStep),
            eri: view.read(EriStep),
        }
    }
}

/// The loop's counts: the orbitals `n`, the aux functions `q` and the
/// atoms, the frozen and the occupied orbitals, a column of t^x, the atoms
/// a batch, and `n²`, `q n²` and the `3 n_atom` coordinates.
#[derive(Clone, Copy)]
pub(super) struct Sizes {
    pub(super) n: usize,
    pub(super) q: usize,
    pub(super) n_atom: usize,
    pub(super) f: usize,
    pub(super) n_occ: usize,
    pub(super) column: usize,
    pub(super) s: usize,
    pub(super) n2: usize,
    pub(super) blk: usize,
    pub(super) coords: usize,
}

impl Sizes {
    /// The counts at `dims`, the cut `cut` and the sizing `z`.
    pub(super) fn of(dims: &Dims, cut: &Cut, z: &Sizing) -> Self {
        let (n, q, n_atom) = (dims.n_ao, dims.eri.n_aux, dims.n_atom);
        Self {
            n,
            q,
            n_atom,
            f: cut.f,
            n_occ: cut.f + cut.o,
            column: cut.column(),
            s: z.atoms,
            n2: n * n,
            blk: q * n * n,
            coords: 3 * n_atom,
        }
    }
}

/// A batch of the loop: its atoms, none for the field's, its first
/// coordinate and how many it has.
pub(super) struct Batch {
    pub(super) is_field: bool,
    pub(super) atoms: Range<usize>,
    pub(super) x0: usize,
    pub(super) width: usize,
}

/// gpu0's tenants and every GPU's past the sigma's, for the loop: the
/// densities' and ζ's on every GPU, the solve's, ξ^x, a batch's slab and M¹
/// with ξ^x's and the slab's host ends, and the manager's three scratches.
pub(super) struct Device<'l> {
    pub(super) on_store: Vec<store::OnGpu<'l>>,
    pub(super) on_zeta: Vec<zeta::OnGpu<'l>>,
    pub(super) solver: Solver<'l>,
    pub(super) xi_x: DeviceScratch<'l, f64>,
    pub(super) slab: DeviceScratch<'l, f64>,
    pub(super) m1: DeviceScratch<'l, f64>,
    pub(super) h_xi: Option<PinnedScratch<'l, f64>>,
    pub(super) h_slab: Option<PinnedScratch<'l, f64>>,
    pub(super) records: ResidentScratch<'l>,
    pub(super) fit: ResidentScratch<'l>,
    pub(super) pass: ResidentScratch<'l>,
}

/// M¹'s and h's pinned host ends, which the constants' copies take.
pub(super) struct Ends<'l> {
    pub(super) h_m1: PinnedScratch<'l, f64>,
    pub(super) h_h: PinnedScratch<'l, f64>,
}

/// The step's lease, carved: the sigma's tenants on every GPU and gpu0's
/// own, the constants' host ends and the loop's.
pub(super) struct Carved<'l> {
    pub(super) on: Vec<OnGpu<'l>>,
    pub(super) zero: Gpu0<'l>,
    pub(super) ends: Ends<'l>,
    pub(super) device: Device<'l>,
}

/// The tenants of `scratch` over `gpus` GPUs at the cut `cut`, the sizing
/// `z` and a ring of `space` pairs, carved once.
pub(super) fn carve<'l>(
    scratch: &'l Lease<'_>,
    cut: &Cut,
    z: &Sizing,
    space: usize,
    dims: &Dims,
    gpus: usize,
) -> Carved<'l> {
    let (n, q, n_atom) = (dims.n_ao, dims.eri.n_aux, dims.n_atom);
    let on: Vec<OnGpu<'_>> = (0..gpus)
        .map(|g| tenants(cut, &z.sigma).carve(scratch, g))
        .collect();
    let zero = tenants(cut, &z.sigma).carve_gpu0(scratch);
    let on_store: Vec<store::OnGpu<'_>> = (0..gpus)
        .map(|g| layout(cut, z, space, (q, n)).2.carve(scratch, g))
        .collect();
    let on_zeta: Vec<zeta::OnGpu<'_>> = (0..gpus)
        .map(|g| layout(cut, z, space, (q, n)).3.carve(scratch, g))
        .collect();
    let (l, at, _, _) = layout(cut, z, space, (q, n));
    let past = (l.tenants.device.bytes(), l.tenants.pinned.bytes());
    let [records_end, fit_end, _] = manager(&dims.eri, n_atom, past);
    let solver = l.carve(scratch);
    let xi_x = scratch.device(GPU0, at.xi);
    let slab = scratch.device(GPU0, at.slab);
    let m1 = scratch.device(GPU0, at.m1);
    let h_xi = Some(scratch.pinned(GPU0, at.h_xi));
    let h_slab = Some(scratch.pinned(GPU0, at.h_slab));
    let h_m1 = scratch.pinned(GPU0, at.h_m1);
    let h_h = scratch.pinned(GPU0, at.h_h);
    let records = ResidentScratch::new(scratch, past.into());
    let fit = ResidentScratch::new(scratch, records_end.into());
    let pass = ResidentScratch::new(scratch, fit_end.into());
    Carved {
        on,
        zero,
        ends: Ends { h_m1, h_h },
        device: Device {
            on_store,
            on_zeta,
            solver,
            xi_x,
            slab,
            m1,
            h_xi,
            h_slab,
            records,
            fit,
            pass,
        },
    }
}

/// The output's host buffers but the sigma's, each as
/// [`CcsdHessianAmplitudesOutput`] documents its field: `squares` as `u`,
/// `h`, `h_x`, `row`, `product`, `a` and `b`, `one` as `kinetic` and
/// `potential`, `found` as `d_x`, `g3_x` and `g3_beta`, `field` as `field`
/// and `field_rows`, and `stacks` as `y` and `k`.
pub(super) struct Host<'a> {
    pub(super) t_x: &'a mut [f64],
    pub(super) xi: &'a mut [f64],
    pub(super) fixed: &'a mut [f64],
    pub(super) first: &'a mut [HeapBuf<f64>; 3],
    pub(super) kinetic: &'a mut [f64],
    pub(super) potential: &'a mut [f64],
    pub(super) u: &'a mut [f64],
    pub(super) h: &'a mut [f64],
    pub(super) h_x: &'a mut [f64],
    pub(super) row: &'a mut [f64],
    pub(super) product: &'a mut [f64],
    pub(super) a: &'a mut [f64],
    pub(super) b: &'a mut [f64],
    pub(super) zeta: &'a mut zeta::Work,
    pub(super) densities: &'a mut store::Work,
    pub(super) d_x: &'a mut [f64],
    pub(super) g3_x: &'a mut [f64],
    pub(super) g3_beta: &'a mut [f64],
    pub(super) stores: &'a mut [f64],
    pub(super) partner: &'a mut [f64],
    pub(super) three_center: &'a mut [f64],
    pub(super) w: &'a mut [f64],
    pub(super) k_a: &'a mut [f64],
    pub(super) quadratic: &'a mut [f64],
    pub(super) field: &'a mut [f64],
    pub(super) field_rows: &'a mut [f64],
    pub(super) y: &'a mut [f64],
    pub(super) k: &'a mut [f64],
    pub(super) iterations: &'a mut usize,
    pub(super) update: &'a mut f64,
}

/// `out`'s host buffers for the loop and the sigma's.
pub(super) fn split(out: &mut CcsdHessianAmplitudesOutput) -> (Host<'_>, &mut Work) {
    let CcsdHessianAmplitudesOutput {
        t_x,
        xi,
        fixed,
        first,
        one: [kinetic, potential],
        squares: [u, h, h_x, row, product, a, b],
        work,
        zeta,
        densities,
        found: [d_x, g3_x, g3_beta],
        stores,
        partner,
        three_center,
        w,
        rows: k_a,
        quadratic,
        field: [field, field_rows],
        stacks: [y, k],
        cut: _,
        sizing: _,
        iterations,
        update,
    } = out;
    let host = Host {
        t_x,
        xi,
        fixed,
        first,
        kinetic,
        potential,
        u,
        h,
        h_x,
        row,
        product,
        a,
        b,
        zeta,
        densities,
        d_x,
        g3_x,
        g3_beta,
        stores,
        partner,
        three_center,
        w,
        k_a,
        quadratic,
        field,
        field_rows,
        y,
        k,
        iterations,
        update,
    };
    (host, work)
}
