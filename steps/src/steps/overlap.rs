//! The overlap S: built on the host directly in the solid harmonics, in
//! the host integrals' pool, as its packed lower triangle into the step's
//! pinned staging, uploaded to gpu0 and written out square there. A host
//! step: it calls no library, takes no lock, and runs beside the GPU work.
//!
//! Its file is `overlap.npy`, S square, `n_ao × n_ao` float64
//! (`docs/step_files.md`, "Files"), written at the step's end from its host
//! copy when the step writes. A load reads it into that copy and packs its
//! lower triangle into the staging the build fills, so the upload is the
//! one a run makes; a loaded step writes the bytes it read.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapSlab, Kind, Lease};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};

use crate::bus::{Dims, MainBus, Shared};
use crate::steps::{
    Files, GPU0, declare_triangles, host_copy, read_file, staging, triangle_len,
    unpack_lower_in_place, upload_triangle, write_file,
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

    /// S on the host, `n_ao × n_ao`, for a step that writes
    /// `overlap.npy` or loads it (`[overlap] write`, `load`); `None` for
    /// any other.
    #[must_use]
    pub fn s_host(&self) -> Option<&[f64]> {
        self.s_host.as_deref()
    }
}

/// The file's name.
const FILE: &str = "overlap.npy";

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
        match out.s_host.as_mut() {
            // A loading step has its host copy (`host_copy`).
            Some(host) if shared.loads(Self::NAME) => {
                read_file::<Self>(shared, FILE, &[n, n], host)?;
                // Row p's first p + 1 entries, the lower triangle the build
                // packs: S is symmetric, so either order reads it.
                for p in 0..n {
                    let at = p * (p + 1) / 2;
                    staged[at..=at + p].copy_from_slice(&host[p * n..=p * n + p]);
                }
            }
            host => {
                shared.host_pool().install(|| {
                    fb_integrals_host::s_overlap::overlap_into(&shared.basis, &mut staged);
                });
                if let Some(host) = host {
                    host[..triangle_len(n)].copy_from_slice(&staged);
                    unpack_lower_in_place(n, host);
                }
            }
        }
        upload_triangle(
            streams,
            scratch,
            n,
            std::slice::from_mut(&mut out.s),
            staged,
        )?;
        match out.s_host() {
            Some(s) => write_file::<Self>(shared, FILE, &[n, n], s),
            None => Ok(()),
        }
    }
}

/// `overlap.npy`.
impl Files for OverlapStep {
    fn files(dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        Vec::from([(FILE, Vec::from([dims.n_ao, dims.n_ao]))])
    }
}
