//! The fitting metric (P|Q): built on the host directly in the solid
//! harmonics, in the host integrals' pool, as its packed lower triangle
//! into gpu0's pinned staging, uploaded to every GPU and written out square
//! there. A real
//! `Output`: the ERI step factors a copy of it, and a gradient reads it. A
//! host step: no library, no lock.
//!
//! One staging, in gpu0's pinned scratch, uploaded to every GPU under one
//! `Pending`: each later GPU's copy joins the first
//! ([`Pending::and_upload`](fb_core_gpu::device::Pending::and_upload)), so the
//! staging is held until every copy of it has run, and its pinned bytes do
//! not grow with the GPUs (`n_aux (n_aux + 1) / 2 × 8`, 52 MB at gly10's
//! 3606 aux, once rather than once per GPU). Each GPU's device scratch
//! takes the triangle, which the unpack writes out into its (P|Q).
//!
//! Its file is `metric.npy`, (P|Q) square, `n_aux × n_aux` float64, one
//! file however many GPUs hold the `Output` (`docs/step_files.md`,
//! "Files"), written at the step's end from its host copy when the step
//! writes. A load reads it into that copy and packs its lower triangle
//! into the staging the build fills, so the upload to every GPU is the one
//! a run makes; a loaded step writes the bytes it read.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapSlab, Kind, Lease};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};

use crate::bus::{Dims, MainBus, Shared};
use crate::steps::{
    Files, GPU0, aux_basis, declare_triangles, host_copy, read_file, staging, triangle_len,
    unpack_lower_in_place, upload_triangle, write_file,
};

/// The step.
#[derive(Clone, Copy)]
pub struct MetricStep;

/// (P|Q) on every GPU.
pub struct MetricOutput {
    gpus: Vec<DeviceBuf<f64>>,
    /// (P|Q) on the host, `n_aux × n_aux`, for a step that writes
    /// `metric.npy` or loads it ([`host_copy`]).
    host: Option<HeapSlab<f64>>,
}

impl MetricOutput {
    /// (P|Q) on each GPU, gpu0 first, `n_aux × n_aux`, symmetric.
    #[must_use]
    pub fn gpus(&self) -> &[DeviceBuf<f64>] {
        &self.gpus
    }
}

/// The file's name.
const FILE: &str = "metric.npy";

impl Step<MainBus> for MetricStep {
    const NAME: &'static str = "metric";
    type Output = MetricOutput;
    type Reads = ();

    fn slot(bus: &MainBus) -> &Slot<MetricOutput> {
        &bus.metric
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<MetricOutput> {
        let q = shared.dims.eri.n_aux;
        budget.scratch(GPU0, Kind::Pinned, staging(triangle_len(q)).0.bytes());
        declare_triangles(budget, q, budget.gpus());
        Ok(MetricOutput {
            gpus: (0..budget.gpus())
                .map(|gpu| budget.device(gpu, q * q))
                .collect(),
            host: host_copy::<Self>(shared, budget, q * q),
        })
    }

    fn run(
        out: &mut MetricOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let q = shared.dims.eri.n_aux;
        let mut staged = scratch.pinned(GPU0, staging(triangle_len(q)).1);
        match out.host.as_mut() {
            // A loading step has its host copy (`host_copy`).
            Some(host) if shared.loads(Self::NAME) => {
                read_file::<Self>(shared, FILE, &[q, q], host)?;
                // Row P's first P + 1 entries, the lower triangle the build
                // packs: (P|Q) is symmetric, so either order reads it.
                for p in 0..q {
                    let at = p * (p + 1) / 2;
                    staged[at..=at + p].copy_from_slice(&host[p * q..=p * q + p]);
                }
            }
            host => {
                let aux = aux_basis::<Self>(shared)?;
                shared
                    .host_pool()
                    .install(|| fb_integrals_host::df_metric::metric_into(aux, &mut staged));
                if let Some(host) = host {
                    host[..triangle_len(q)].copy_from_slice(&staged);
                    unpack_lower_in_place(q, host);
                }
            }
        }
        upload_triangle(streams, scratch, q, &mut out.gpus, staged)?;
        match out.host.as_deref() {
            Some(m) => write_file::<Self>(shared, FILE, &[q, q], m),
            None => Ok(()),
        }
    }
}

/// `metric.npy`, one file for every GPU's copy.
impl Files for MetricStep {
    fn files(dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        Vec::from([(FILE, Vec::from([dims.eri.n_aux, dims.eri.n_aux]))])
    }
}
