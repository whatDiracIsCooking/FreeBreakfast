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

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Lease};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};

use crate::bus::{MainBus, Shared};
use crate::steps::{
    Files, GPU0, aux_basis, declare_triangles, staging, triangle_len, upload_triangle,
};

/// The step.
#[derive(Clone, Copy)]
pub struct MetricStep;

/// (P|Q) on every GPU.
pub struct MetricOutput {
    gpus: Vec<DeviceBuf<f64>>,
}

impl MetricOutput {
    /// (P|Q) on each GPU, gpu0 first, `n_aux × n_aux`, symmetric.
    #[must_use]
    pub fn gpus(&self) -> &[DeviceBuf<f64>] {
        &self.gpus
    }
}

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
        let aux = aux_basis::<Self>(shared)?;
        let mut staged = scratch.pinned(GPU0, staging(triangle_len(q)).1);
        shared
            .host_pool()
            .install(|| fb_integrals_host::df_metric::metric_into(aux, &mut staged));
        upload_triangle(streams, scratch, q, &mut out.gpus, staged)
    }
}

/// No files yet (`docs/step_files.md`, "Where each part is built").
impl Files for MetricStep {}
