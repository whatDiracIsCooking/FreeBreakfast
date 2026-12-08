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
//! "Files"), declared as its host copy, which the step keeps when it
//! writes and the generic write writes from. Its load packs its lower triangle into the staging the build
//! fills, so the upload to every GPU is the one a run makes: straight from
//! the file when the step does not write, through the host copy when it
//! does, so a loaded step writes the bytes it read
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
use crate::steps::{Entry, GPU0, aux_basis, declare_triangles, host_copy, read_triangle};

/// The step.
#[derive(Clone, Copy)]
pub struct MetricStep;

/// (P|Q) on every GPU.
pub struct MetricOutput {
    gpus: Vec<DeviceBuf<f64>>,
    /// (P|Q) on the host, `n_aux × n_aux`, for a step that writes
    /// `metric.npy` ([`host_copy`]).
    host: Option<HeapSlab<f64>>,
}

impl MetricOutput {
    /// (P|Q) on each GPU, gpu0 first, `n_aux × n_aux`, symmetric; none in
    /// the conventional mode.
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
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<MetricOutput> {
        &bus.metric
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Nothing in the conventional mode, which fits nothing: its plan keeps
    /// the step, `eri` reading it by type, with nothing to hold
    /// (`docs/conventional_eri.md`, "Config").
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<MetricOutput> {
        if shared.config.conventional() {
            return Ok(MetricOutput {
                gpus: Vec::new(),
                host: None,
            });
        }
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

    fn compute(
        out: &mut MetricOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        if shared.config.conventional() {
            return Ok(());
        }
        let q = shared.dims.eri.n_aux;
        let mut staged = scratch.pinned(GPU0, staging(triangle_len(q)).1);
        let aux = aux_basis::<Self>(shared)?;
        shared
            .host_pool()
            .install(|| fb_integrals_host::df_metric::metric_into(aux, &mut staged));
        if let Some(host) = out.host.as_deref_mut() {
            host[..triangle_len(q)].copy_from_slice(&staged);
            unpack_lower_in_place(q, host);
        }
        upload_metric(q, out, streams, scratch, staged)
    }

    /// `metric.npy` read into the staging the build fills, through the
    /// host copy when the step writes (`read_triangle`), and uploaded to
    /// every GPU.
    fn load(
        out: &mut MetricOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        if shared.config.conventional() {
            return Ok(());
        }
        let q = shared.dims.eri.n_aux;
        let mut staged = scratch.pinned(GPU0, staging(triangle_len(q)).1);
        let host = out.host.as_deref_mut();
        read_triangle::<Self>(shared, FILE, q, host, &mut staged[..triangle_len(q)])?;
        upload_metric(q, out, streams, scratch, staged)
    }

    /// `metric.npy`, but under the conventional ERI, which holds no
    /// metric.
    fn write(
        out: &MetricOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        if view.shared().config.conventional() {
            return Ok(());
        }
        files::write(out, view, held, streams, scratch)
    }
}

/// (P|Q)'s packed triangle of order `q` in `staged` uploaded to every GPU
/// and written out square there.
///
/// # Errors
/// [`upload_triangle`]'s.
fn upload_metric(
    q: usize,
    out: &mut MetricOutput,
    streams: &StepStreams,
    scratch: &Lease<'_>,
    staged: PinnedScratch<'_, f64>,
) -> Status {
    upload_triangle(
        streams,
        scratch,
        q,
        &mut out.gpus,
        staged,
        |s, n, tri, dst| fb_integrals_sys::unpack_lower(s, n, tri, dst),
    )
}

/// `metric.npy`, one file for every GPU's copy, from (P|Q)'s host copy.
impl Entry for MetricStep {
    type Options = crate::StepTable;
    fn files(_: &Config, dims: &Dims) -> Vec<File<MetricOutput>> {
        let shape = Vec::from([dims.eri.n_aux, dims.eri.n_aux]);
        Vec::from([File::<MetricOutput>::host(
            FILE,
            shape,
            false,
            (
                |o| o.host.as_deref().unwrap_or_default(),
                |o| o.host.as_deref_mut().unwrap_or_default(),
            ),
        )])
    }
}
