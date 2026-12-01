//! The overlap S: built on the host directly in the solid harmonics, in
//! the host integrals' pool, as its packed lower triangle into the step's
//! pinned staging, uploaded to gpu0 and written out square there. A host step: it calls no library, takes no lock, and runs
//! beside the GPU work.

use std::path::Path;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapSlab, Kind, Lease};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};

use crate::bus::{MainBus, Shared};
use crate::steps::{
    GPU0, Report, declare_triangles, host_copy, staging, triangle_len, unpack_lower_in_place,
    upload_triangle,
};

/// The step.
#[derive(Clone, Copy)]
pub struct OverlapStep;

/// S on gpu0.
pub struct OverlapOutput {
    s: DeviceBuf<f64>,
    s_host: Option<HeapSlab<f64>>,
}

impl OverlapOutput {
    /// S, `n_ao × n_ao`, symmetric.
    #[must_use]
    pub fn s(&self) -> &DeviceBuf<f64> {
        &self.s
    }

    /// S on the host, `n_ao × n_ao`, for `calculation = "overlap"`,
    /// which writes it as `overlap.npy`; `None` for any other.
    #[must_use]
    pub fn s_host(&self) -> Option<&[f64]> {
        self.s_host.as_deref()
    }
}

impl Step<MainBus> for OverlapStep {
    const NAME: &'static str = "overlap";
    type Output = OverlapOutput;
    type Reads = ();

    fn slot(bus: &MainBus) -> &Slot<OverlapOutput> {
        &bus.overlap
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<OverlapOutput> {
        let n = shared.dims.n_ao;
        budget.scratch(GPU0, Kind::Pinned, staging(triangle_len(n)).0.bytes());
        declare_triangles(budget, n, 1);
        Ok(OverlapOutput {
            s: budget.device(GPU0, n * n),
            s_host: host_copy::<Self>(shared, budget, n * n),
        })
    }

    fn run(
        out: &mut OverlapOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let n = shared.dims.n_ao;
        let mut staged = scratch.pinned(GPU0, staging(triangle_len(n)).1);
        shared
            .host_pool()
            .install(|| fb_integrals_host::s_overlap::overlap_into(&shared.basis, &mut staged));
        if let Some(host) = out.s_host.as_mut() {
            host[..triangle_len(n)].copy_from_slice(&staged);
            unpack_lower_in_place(n, host);
        }
        upload_triangle(
            streams,
            scratch,
            n,
            std::slice::from_mut(&mut out.s),
            staged,
        )
    }
}

/// `overlap.npy`, S's host copy, `n_ao × n_ao` float64, when it has one.
impl Report for OverlapStep {
    const STEP: Self = OverlapStep;

    fn write(out: &OverlapOutput, shared: &Shared, dir: &Path) -> Status {
        let n = shared.dims.n_ao;
        match out.s_host() {
            Some(s) => fb_io::npy::write_npy(&dir.join("overlap.npy"), &[n, n], s),
            None => Ok(()),
        }
    }
}
