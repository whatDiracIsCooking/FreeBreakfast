//! X = S^(-1/2), the symmetric orthogonalizer, under gpu0's lock:
//! `fb_scf::Orthogonalizer`'s eigensolve of S and `V diag(w^(-1/2)) Vᵀ`,
//! each eigenvalue at or below `fb_scf::EIGENVALUE_FLOOR` dropped, its tenants
//! the step's scratch.
//!
//! Its file is `orthogonalizer.npy`, X square, `n_ao × n_ao` float64
//! (`docs/step_files.md`, "Files"), declared as X on gpu0. X lives there
//! alone, so the generic write downloads it through the step's pinned
//! staging when the step writes, and only then; the generic load reads the
//! file into that staging and uploads it into X, with no eigensolve.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, LockId};
use fb_core_gpu::device::syevd_lwork;
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_scf::Orthogonalizer;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::overlap::OverlapStep;
use crate::steps::{Entry, GPU0};

/// The step.
#[derive(Clone, Copy)]
pub struct OrthogonalizerStep;

/// X on gpu0.
pub struct OrthogonalizerOutput {
    x: DeviceBuf<f64>,
}

impl OrthogonalizerOutput {
    /// X, `n_ao × n_ao`, symmetric.
    #[must_use]
    pub fn x(&self) -> &DeviceBuf<f64> {
        &self.x
    }
}

/// The body's tenants, laid out at `n` AOs and syevd's work `lwork`: the
/// device's and the pinned layouts, and the body.
fn tenants(n: usize, lwork: usize) -> (Layout, Layout, Orthogonalizer) {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let body = Orthogonalizer::new(&mut device, &mut pinned, (n, lwork));
    (device, pinned, body)
}

/// The file's name.
const FILE: &str = "orthogonalizer.npy";

impl Step<MainBus> for OrthogonalizerStep {
    const NAME: &'static str = "orthogonalizer";
    type Output = OrthogonalizerOutput;
    type Reads = (OverlapStep,);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<OrthogonalizerOutput> {
        &bus.orthogonalizer
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<OrthogonalizerOutput> {
        let n = shared.dims.n_ao;
        // The work buffer is the step's, sized by the query at the call's
        // arguments.
        let (device, pinned, _) = tenants(n, syevd_lwork([n], |n| shared.syevd_lwork(budget, n))?);
        budget.scratch(GPU0, Kind::Device, device.bytes());
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
        files::declare_staging::<Self>(shared, budget);
        budget.locks([LockId::Gpu(GPU0)]);
        Ok(OrthogonalizerOutput {
            x: budget.device(GPU0, n * n),
        })
    }

    fn compute(
        out: &mut OrthogonalizerOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let n = view.shared().dims.n_ao;
        let gpu = held.gpu(GPU0);
        let (_, _, body) = tenants(n, syevd_lwork([n], |n| gpu.syevd_lwork(n))?);
        body.run(gpu, scratch, view.read(OverlapStep).s(), &mut out.x)
    }

    fn load(
        out: &mut OrthogonalizerOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &OrthogonalizerOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `orthogonalizer.npy`, X downloaded from gpu0 when the step writes.
impl Entry for OrthogonalizerStep {
    type Options = crate::StepTable;
    fn files(_: &Config, dims: &Dims) -> Vec<File<OrthogonalizerOutput>> {
        let shape = Vec::from([dims.n_ao, dims.n_ao]);
        Vec::from([File::<OrthogonalizerOutput>::device(
            FILE,
            shape,
            |o| std::slice::from_ref(&o.x),
            |o| std::slice::from_mut(&mut o.x),
        )])
    }
}
