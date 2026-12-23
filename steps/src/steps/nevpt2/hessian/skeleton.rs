//! `nevpt2_hessian_skeleton` (`docs/nevpt2_hessian.md`, "The skeleton
//! and its gauge", "Steps"): Σ h̄ h^xy + Σ Λ B^xy at `nevpt2_response`'s
//! adjoint. The step's spec is on [`Nevpt2HessianSkeletonStep`]'s page.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Layout, Lease, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals_host::df_metric_hessian::metric_hessian;
use fb_integrals_host::s_overlap_hessian::overlap_hessian;
use fb_integrals_host::t_kinetic_hessian::kinetic_hessian;
use fb_integrals_host::v_potential_en::point_charges;
use fb_integrals_host::v_potential_en_hessian::potential_en_hessian;
use fb_mcscf::adjoint_xy::{self, Skeleton};

pub use super::files::Nevpt2HessianSkeletonOutput;
use super::first_derivatives;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::metric::MetricStep;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The `nevpt2_hessian_skeleton` step: on gpu0 under the manager's lock
/// and every GPU's, at the CASSCF's C, [`adjoint_xy::Tenants::build`] at
/// `nevpt2_response`'s adjoint (h̄, Λ, X), then the host's kinetic and
/// potential Hessians at its D^AO, the overlap's at its weight and the
/// metric's at its W, summed with the device's part. A step of its own:
/// its explicit pass lays its tenants from the region's start, as
/// `nevpt2_hessian_response`'s L_AB does.
///
/// | Exploit | Answer |
/// |---|---|
/// | Other steps beside it | taken: it reads `nevpt2_response` alone of the Hessian's chain, so it may run beside the CASSCF Hessian's steps where the plan allows |
/// | Host compute beside its device work | declined: the host's four integrals read the pass's forms |
/// | Transfers beside compute | declined: the manager's passes ring their own |
/// | More cards | the manager's explicit pass spans every GPU |
/// | Lower precision | declined: fp64 alone |
/// | An inner graph | the manager's |
#[derive(Clone, Copy)]
pub struct Nevpt2HessianSkeletonStep;

/// The step's tenants: `adjoint_xy`'s from the region's start, then M¹ on
/// gpu0, and pinned past its own the host ends of the first derivatives
/// and of Φ's pieces.
struct Tenants {
    spans: adjoint_xy::Spans,
    device: Layout,
    pinned: Layout,
    m1: Span<f64>,
    /// M¹, S^x, h^x and V^x.
    first: [Span<f64>; 4],
    /// Φ's device part, D^AO, the weight and W.
    pieces: [Span<f64>; 4],
}

/// [`Tenants`] for the run's dimensions.
fn layout(shared: &Shared) -> Tenants {
    let dims = &shared.dims;
    let (n, q, n_atom) = (dims.n_ao, dims.eri.n_aux, dims.n_atom);
    let spans = adjoint_xy::Spans::new(&dims.eri, n_atom, n, 1);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(spans.gpu0().0);
    let _: Span<u8> = pinned.span(spans.gpu0().1);
    let m1 = device.span(3 * q * q);
    let ao = 3 * n_atom * n * n;
    let first = [3 * q * q, ao, ao, ao].map(|l| pinned.span(l));
    let pieces = [9 * n_atom * n_atom, n * n, n * n, q * q].map(|l| pinned.span(l));
    Tenants {
        spans,
        device,
        pinned,
        m1,
        first,
        pieces,
    }
}

impl Step<MainBus> for Nevpt2HessianSkeletonStep {
    const NAME: &'static str = "nevpt2_hessian_skeleton";
    type Output = Nevpt2HessianSkeletonOutput;
    type Reads = (
        EriStep,
        MetricStep,
        CoreHamiltonianStep,
        CasscfStep,
        HessianShellStep,
        Nevpt2ResponseStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Nevpt2HessianSkeletonOutput> {
        &bus.nevpt2_hessian_skeleton
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// [`adjoint_xy::least`].
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        let Some(aux) = &shared.aux else {
            return;
        };
        let d = &shared.dims.eri;
        let (device, pinned) = adjoint_xy::least(d, aux, d.n_ao, gpus.max(1));
        on.bytes(EriStep, device, pinned);
    }

    /// The skeleton on the heap; `adjoint_xy`'s scratch on every GPU, M¹
    /// and the host ends on gpu0, the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"` and
    /// [`adjoint_xy::fits`]'; `InvalidConfig` with no `[eri]`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Nevpt2HessianSkeletonOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        let aux = aux_basis::<Self>(shared)?;
        let d = &shared.dims.eri;
        let limit = shared.options::<EriStep>().mem_per_gpu;
        adjoint_xy::fits(d, aux, d.n_ao, budget.gpus(), limit)?;
        let t = layout(shared);
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        for gpu in 1..budget.gpus() {
            let (device, pinned) = t.spans.others();
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        let x = 3 * shared.dims.n_atom;
        Ok(Nevpt2HessianSkeletonOutput {
            skeleton: budget.heap(x * x),
        })
    }

    /// The class doc's; its scope `skeleton`.
    ///
    /// # Errors
    /// [`adjoint_xy::Tenants::build`]'s and an upload's failure.
    fn compute(
        out: &mut Nevpt2HessianSkeletonOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let _skeleton = scope!(info, "skeleton");
        let aux = aux_basis::<Self>(shared)?;
        let dims = &shared.dims;
        let (n, q) = (dims.n_ao, dims.eri.n_aux);
        let t = layout(shared);
        let (casscf, h, eri) = (
            view.read(CasscfStep),
            view.read(CoreHamiltonianStep),
            view.read(EriStep),
        );
        let (metric, store) = (view.read(MetricStep), view.read(HessianShellStep));
        let lagrangian = view.read(Nevpt2ResponseStep);
        let [m1, mut s_x, mut h_x, mut v_x] = t.first.map(|s| scratch.pinned(GPU0, s));
        let mut m1 = m1;
        first_derivatives(shared, aux, &store, (&mut m1, &mut s_x, &mut h_x, &mut v_x));
        let mut m1_dev = scratch.device(GPU0, t.m1);
        let _ = turn_read!(held.gpu(GPU0).stream().upload(&mut m1_dev, m1)?)?;
        let [phi, density, weight, w] = t.pieces.map(|s| scratch.pinned(GPU0, s));
        let (mut phi, mut density, mut weight, mut w) = (phi, density, weight, w);
        t.spans.carve(scratch).build(
            eri.fitted()?,
            (&dims.eri, (&shared.basis, aux)),
            held,
            part(casscf.c(), 0, n * n),
            part(h.h(), 0, n * n),
            (
                part(&metric.gpus()[GPU0], 0, q * q),
                part(&m1_dev, 0, 3 * q * q),
            ),
            (&s_x[..], &h_x[..]),
            &lagrangian.adjoint(0),
            Skeleton {
                phi: &mut phi[..],
                density: &mut density[..],
                weight: &mut weight[..],
                w: &mut w[..],
            },
        )?;
        let charges = point_charges(&shared.molecule);
        let terms = shared.host_pool().install(|| {
            [
                kinetic_hessian(&shared.basis, &density),
                potential_en_hessian(&shared.basis, &charges, &density),
                overlap_hessian(&shared.basis, &weight),
                metric_hessian(aux, &w),
            ]
        });
        for (at, to) in out.skeleton.iter_mut().enumerate() {
            *to = phi[at] + terms.iter().map(|t| t[at]).sum::<f64>();
        }
        Ok(())
    }

    fn load(
        out: &mut Nevpt2HessianSkeletonOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &Nevpt2HessianSkeletonOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `nevpt2_hessian_skeleton.npy` (the parent module's "Its files").
impl Entry for Nevpt2HessianSkeletonStep {
    type Options = crate::StepTable;

    fn files(_: &Config, dims: &Dims) -> Vec<File<Nevpt2HessianSkeletonOutput>> {
        skeleton_files(dims)
    }

    fn lines(out: &Nevpt2HessianSkeletonOutput, _: &Shared) -> Vec<String> {
        let largest = out.skeleton.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        Vec::from([format!("{}: max |skeleton| {largest:.6e}", Self::NAME)])
    }
}

/// `nevpt2_hessian_skeleton.npy`, `3 n_atom × 3 n_atom`, symmetric to
/// rounding, in C order.
pub(super) fn skeleton_files(dims: &Dims) -> Vec<File<Nevpt2HessianSkeletonOutput>> {
    let x = 3 * dims.n_atom;
    let skeleton: HostArray<Nevpt2HessianSkeletonOutput> = (|o| &o.skeleton, |o| &mut o.skeleton);
    Vec::from([File::host(
        "nevpt2_hessian_skeleton.npy",
        Vec::from([x, x]),
        true,
        skeleton,
    )])
}
