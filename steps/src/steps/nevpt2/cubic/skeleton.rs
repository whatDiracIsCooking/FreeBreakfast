//! `nevpt2_cubic_skeleton` (`docs/nevpt2_cubic.md`, "Steps", "The
//! correlation energy's third derivative"): ⟨N_I, I^ABC⟩, Σ h̄ h^xyz +
//! Σ Λ B^xyz at `nevpt2_response`'s adjoint. The step's spec is on
//! [`Nevpt2CubicSkeletonStep`]'s page.

use fb_core::error_handling::{Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Layout, Lease, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::{scope, turn_read};
use fb_mcscf::adjoint_xyz::Spans;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::cubes::cube_files;
use crate::steps::eri::EriStep;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::metric::MetricStep;
use crate::steps::nevpt2::hessian::first_derivatives;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The step's file (the parent module's "Its files").
const FILE: &str = "nevpt2_cubic_skeleton.npy";

/// The `nevpt2_cubic_skeleton` step runs on gpu0 under the manager's lock and
/// every GPU's, at the CASSCF's C.
///
/// It is [`fb_mcscf::adjoint_xyz::Tenants::build`] at `nevpt2_response`'s
/// adjoint (h̄, Λ, X), the device's terms and the host's cubics and Hessians
/// of the one-electron integrals and the metric summed by the body. A step of
/// its own: its passes lay their tenants from the region's start, as
/// `nevpt2_hessian_skeleton`'s do.
///
/// | Exploit | Answer |
/// |---|---|
/// | Other steps beside it | taken: it reads `nevpt2_response` alone of the Hessian's chain, so it may run beside the CASSCF Hessian's and cubic's steps where the plan allows |
/// | Host compute beside its device work | declined: the host's terms read the passes' forms |
/// | Transfers beside compute | declined: the manager's passes ring their own |
/// | More cards | the manager's Hessian and cubic passes span every GPU |
/// | Lower precision | declined: fp64 alone |
/// | An inner graph | the manager's |
#[derive(Clone, Copy)]
pub struct Nevpt2CubicSkeletonStep;

/// ⟨N_I, I^ABC⟩ at `nevpt2_response`'s adjoint, `(3 n_atom)³` at `(x 3
/// n_atom + y) 3 n_atom + z`, hartree/bohr³.
pub struct Nevpt2CubicSkeletonOutput {
    skeleton: HeapBuf<f64>,
}

impl Nevpt2CubicSkeletonOutput {
    /// The skeleton, symmetric in (x, y, z) to rounding.
    #[must_use]
    pub fn skeleton(&self) -> &[f64] {
        &self.skeleton
    }
}

/// The step's tenants: `adjoint_xyz`'s from the region's start, then M¹
/// on gpu0, and pinned past its own the host ends of the first
/// derivatives and the body's host work.
struct Tenants {
    spans: Spans,
    device: Layout,
    pinned: Layout,
    m1: Span<f64>,
    /// M¹, S^x, h^x and V^x.
    first: [Span<f64>; 4],
    work: Span<f64>,
}

/// [`Tenants`] for the run's dimensions.
fn tenants(shared: &Shared) -> Tenants {
    let dims = &shared.dims;
    let (n, q, n_atom) = (dims.n_ao, dims.eri.n_aux, dims.n_atom);
    let spans = Spans::new(&dims.eri, n_atom, n);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let _: Span<u8> = device.span(spans.gpu0().0);
    let _: Span<u8> = pinned.span(spans.gpu0().1);
    let m1 = device.span(3 * q * q);
    let ao = 3 * n_atom * n * n;
    let first = [3 * q * q, ao, ao, ao].map(|l| pinned.span(l));
    let work = pinned.span(spans.host());
    Tenants {
        spans,
        device,
        pinned,
        m1,
        first,
        work,
    }
}

impl Step<MainBus> for Nevpt2CubicSkeletonStep {
    const NAME: &'static str = "nevpt2_cubic_skeleton";
    type Output = Nevpt2CubicSkeletonOutput;
    type Reads = (
        EriStep,
        MetricStep,
        CoreHamiltonianStep,
        CasscfStep,
        HessianShellStep,
        Nevpt2ResponseStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Nevpt2CubicSkeletonOutput> {
        &bus.nevpt2_cubic_skeleton
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// [`Spans::least`].
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        let Some(aux) = &shared.aux else {
            return;
        };
        let d = &shared.dims.eri;
        let (device, pinned) = Spans::least(d, aux, d.n_ao, gpus.max(1));
        on.bytes(EriStep, device, pinned);
    }

    /// The skeleton on the heap; `adjoint_xyz`'s scratch on every GPU, M¹,
    /// the host ends and the host work on gpu0, the manager's lock and
    /// every GPU's.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"` and
    /// [`Spans::fits`]'; `InvalidConfig` with no `[eri]`.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Nevpt2CubicSkeletonOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        let aux = aux_basis::<Self>(shared)?;
        let d = &shared.dims.eri;
        let limit = shared.options::<EriStep>().mem_per_gpu;
        Spans::fits(d, aux, d.n_ao, budget.gpus(), limit)?;
        let t = tenants(shared);
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        for gpu in 1..budget.gpus() {
            let (device, pinned) = t.spans.others();
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        lock_eri_and_every_gpu(budget);
        Ok(Nevpt2CubicSkeletonOutput {
            skeleton: budget.heap((3 * shared.dims.n_atom).pow(3)),
        })
    }

    /// The class doc's; its scope `skeleton`.
    ///
    /// # Errors
    /// [`fb_mcscf::adjoint_xyz::Tenants::build`]'s and an upload's
    /// failure.
    fn compute(
        out: &mut Nevpt2CubicSkeletonOutput,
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
        let t = tenants(shared);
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
        let mut work = scratch.pinned(GPU0, t.work);
        t.spans.carve(scratch).build(
            eri.fitted()?,
            (&dims.eri, (&shared.basis, aux), &shared.molecule),
            held,
            part(casscf.c(), 0, n * n),
            part(h.h(), 0, n * n),
            (
                part(&metric.gpus()[GPU0], 0, q * q),
                part(&m1_dev, 0, 3 * q * q),
            ),
            (&s_x[..], &h_x[..]),
            &lagrangian.adjoint(0),
            (&mut out.skeleton[..], &mut work[..]),
        )
    }

    fn load(
        out: &mut Nevpt2CubicSkeletonOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &Nevpt2CubicSkeletonOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `nevpt2_cubic_skeleton.npy` (the parent module's "Its files").
impl Entry for Nevpt2CubicSkeletonStep {
    type Options = crate::StepTable;

    fn files(_: &Config, dims: &Dims) -> Vec<File<Nevpt2CubicSkeletonOutput>> {
        let skeleton: HostArray<Nevpt2CubicSkeletonOutput> = (|o| &o.skeleton, |o| &mut o.skeleton);
        cube_files(dims, [(FILE, skeleton)])
    }

    fn lines(out: &Nevpt2CubicSkeletonOutput, _: &Shared) -> Vec<String> {
        let largest = max_abs(&out.skeleton);
        Vec::from([format!(
            "{}: max |skeleton| {largest:.6e} hartree/bohr³",
            Self::NAME
        )])
    }
}
