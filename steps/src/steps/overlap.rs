//! The overlap S: built on the host directly in the solid harmonics, in
//! the host integrals' pool, as its packed lower triangle into the step's
//! pinned staging, uploaded to gpu0 and written out square there. A host
//! step: it calls no library, takes no lock, and runs beside the GPU work.
//!
//! Its file is `overlap.npy`, S square, `n_ao × n_ao` float64
//! (`docs/step_files.md`, "Files"), declared as S's host copy, which the
//! step keeps when it writes ([`host_copy`](super::host_copy)) and the
//! generic write writes from. Its load packs the file's lower triangle
//! into the staging the build fills, so the upload is the one a run makes:
//! straight from the file when the step does not write, through the host
//! copy when it does, so a loaded step writes the bytes it read
//! ([`read_triangle`](super::read_triangle)).

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{
    Budget, DeviceBuf, HeapSlab, Kind, Lease, PinnedScratch, staging, triangle_len,
};
use fb_core_gpu::flow::{
    Held, Placement, Slot, Step, StepStreams, View, unpack_lower_in_place, upload_triangle,
};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::{Entry, GPU0, declare_triangles, host_copy, read_triangle};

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
    /// `overlap.npy` (`[overlap] write`); `None` for any other, a load
    /// that does not write among them.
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
    type Request = ();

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

    fn compute(
        out: &mut OverlapOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let n = shared.dims.n_ao;
        let mut staged = scratch.pinned(GPU0, staging(triangle_len(n)).1);
        shared.host_pool().install(|| {
            fb_integrals_host::s_overlap::overlap_into(&shared.basis, &mut staged);
        });
        if let Some(host) = out.s_host.as_deref_mut() {
            host[..triangle_len(n)].copy_from_slice(&staged);
            unpack_lower_in_place(n, host);
        }
        upload_s(n, out, streams, scratch, staged)
    }

    /// `overlap.npy` read into the staging the build fills, through the
    /// host copy when the step writes (`read_triangle`), and uploaded.
    fn load(
        out: &mut OverlapOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let n = shared.dims.n_ao;
        let mut staged = scratch.pinned(GPU0, staging(triangle_len(n)).1);
        let host = out.s_host.as_deref_mut();
        read_triangle::<Self>(shared, FILE, n, host, &mut staged[..triangle_len(n)])?;
        upload_s(n, out, streams, scratch, staged)
    }

    fn write(
        out: &OverlapOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// S's packed triangle of order `n` in `staged` uploaded to gpu0 and
/// written out square there.
///
/// # Errors
/// [`upload_triangle`]'s.
fn upload_s(
    n: usize,
    out: &mut OverlapOutput,
    streams: &StepStreams,
    scratch: &Lease<'_>,
    staged: PinnedScratch<'_, f64>,
) -> Status {
    upload_triangle(
        streams,
        scratch,
        n,
        std::slice::from_mut(&mut out.s),
        staged,
        |s, n, tri, dst| fb_integrals_sys::unpack_lower(s, n, tri, dst),
    )
}

/// `overlap.npy`, from S's host copy.
impl Entry for OverlapStep {
    type Options = crate::StepTable;
    fn files(_: &Config, dims: &Dims) -> Vec<File<OverlapOutput>> {
        let shape = Vec::from([dims.n_ao, dims.n_ao]);
        Vec::from([File::<OverlapOutput>::host(
            FILE,
            shape,
            false,
            (
                |o| o.s_host().unwrap_or_default(),
                |o| o.s_host.as_deref_mut().unwrap_or_default(),
            ),
        )])
    }
}
