//! `ccsd_hessian_response`'s body, the steps of [`CcsdHessianResponseStep`]'s
//! doc over the step's guards, its lease and its readers' outputs, and its
//! scratch on gpu0 ([`tenants`]): its stages are `stages`'.

use std::marker::PhantomData;

use fb_core::error_handling::Status;
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::{blas_extent, part};
use fb_core_gpu::flow::{Held, View};
use fb_integrals::df_eri::{EriDims, EriManager};

use self::stages::{Readers, Run, Sizes};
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
use crate::steps::{GPU0, aux_basis};

mod stages;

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
    let _: Span<u8> = device.span(records.device);
    let _: Span<u8> = pinned.span(records.pinned);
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

/// The steps of the step's doc into `out`, but the sum.
///
/// # Errors
/// As [`CcsdHessianResponseStep`]'s `compute`.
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
    let dn = blas_extent("ccsd_hessian_response: n_ao", n)?;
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
    let t = tenants(&dims.eri, n_atom, s);
    let mut run = Run {
        shared,
        aux,
        manager,
        of: Readers {
            scf: &scf,
            overlap: &overlap,
            core: &core,
            response: &response,
            relaxed: &relaxed,
            gradient: &gradient,
            amplitudes: &amplitudes,
        },
        sizes: Sizes {
            n,
            dn,
            n_atom,
            s,
            nf: cut.f,
            n_occ: cut.f + cut.o,
        },
        c: part(scf.c_device(), 0, n * n),
        out,
        sc: scratch.device(GPU0, t.sc),
        d: scratch.device(GPU0, t.d),
        work: scratch.device(GPU0, t.work),
        slab: scratch.device(GPU0, t.slab),
        mo: scratch.device(GPU0, t.mo),
        h_slab: Some(scratch.pinned(GPU0, t.h_slab)),
        h_mo: Some(scratch.pinned(GPU0, t.h_mo)),
    };
    // 1. S C, D_rel up, and W and h in the orbitals.
    run.constants(held)?;
    // 2. F^[x]'s one-electron part, a run of atoms at a time: h^[x] in
    // the orbitals, then `D_rel h^[x]` column-major, `h^[x] D_rel`
    // row-major.
    run.core_derivative(held)?;
    // 3. F^[x]'s two-electron part: the relaxed store against the
    // derivative integrals.
    run.store_derivative(held, scratch)?;
    // 4. U^x on the host, row-major; the field's U^F, F^[F] = μ_c D_rel
    // and S^[F] = 0 after the coordinates'; the products and traces.
    run.traces();
    Ok(())
}
