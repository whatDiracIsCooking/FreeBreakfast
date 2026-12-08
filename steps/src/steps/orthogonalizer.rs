//! X = S^(-1/2), the symmetric orthogonalizer: an eigensolve of S on
//! gpu0's stream, under gpu0's lock, then `V diag(w^(-1/2)) Vᵀ`, each
//! eigenvalue at or below [`EIGENVALUE_FLOOR`] dropped. The simple library
//! user: everything goes on the GPU's stream, in the order it is enqueued,
//! with no event. The eigenvectors, the scaled copy, syevd's work buffer
//! and its flag are step scratch.
//!
//! Its file is `orthogonalizer.npy`, X square, `n_ao × n_ao` float64
//! (`docs/step_files.md`, "Files"). X lives on gpu0 alone, so a step that
//! writes downloads it at its end, beside the solver's flag under the one
//! wait, into a pinned tenant of its scratch, and writes it from there. A
//! load reads the file into that tenant, writes those bytes when the step
//! writes, and uploads them into X, with no eigensolve.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, LockId, Span};
use fb_core_gpu::device::syevd_lwork;
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::overlap::OverlapStep;
use crate::steps::{Entry, GPU0, OP_N, OP_T, RIGHT, read_file, write_file};

/// The eigenvalues of S at or below which a direction is dropped: the
/// C++ tree's `kOrthogonalizeEigenvalueFloor`.
pub const EIGENVALUE_FLOOR: f64 = 1e-10;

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

/// The step's device scratch, one layout: `mem_budget` declares its
/// bytes, `run` carves its spans.
struct DeviceLayout {
    bytes: usize,
    vectors: Span<f64>,
    values: Span<f64>,
    scaled: Span<f64>,
    work: Span<f64>,
    info: Span<i32>,
}

fn device_layout(n: usize, lwork: usize) -> DeviceLayout {
    let mut l = Layout::new();
    DeviceLayout {
        vectors: l.span(n * n),
        values: l.span(n),
        scaled: l.span(n * n),
        work: l.span(lwork),
        info: l.span(1),
        bytes: l.bytes(),
    }
}

/// The step's pinned scratch: the solver's flag, read on the host, and,
/// for a step that writes its file or loads it (`files`), X's host end,
/// `n × n`.
fn pinned_layout(n: usize, files: bool) -> (Layout, Span<i32>, Option<Span<f64>>) {
    let mut l = Layout::new();
    let info = l.span(1);
    let x = files.then(|| l.span(n * n));
    (l, info, x)
}

/// Whether the step writes its file or loads it: X's host end is in its
/// pinned layout.
fn has_files(shared: &Shared) -> bool {
    let config = &shared.config;
    config.writes(OrthogonalizerStep::NAME) || config.loads(OrthogonalizerStep::NAME)
}

/// The file's name.
const FILE: &str = "orthogonalizer.npy";

impl Step<MainBus> for OrthogonalizerStep {
    const NAME: &'static str = "orthogonalizer";
    type Output = OrthogonalizerOutput;
    type Reads = (OverlapStep,);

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
        let l = device_layout(n, syevd_lwork([n], |n| shared.syevd_lwork(budget, n))?);
        budget.scratch(GPU0, Kind::Device, l.bytes);
        let pinned = pinned_layout(n, has_files(shared)).0;
        budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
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
        let shared = view.shared();
        let n = shared.dims.n_ao;
        let (_, h_info, h_x) = pinned_layout(n, has_files(shared));
        let gpu = held.gpu(GPU0);
        // A load fills X from its file; a run downloads X for its file
        // only when the step writes.
        let h_x = match h_x {
            Some(span) if shared.loads(Self::NAME) => {
                let mut h = scratch.pinned(GPU0, span);
                read_file::<Self>(shared, FILE, &[n, n], &mut h)?;
                write_file::<Self>(shared, FILE, &[n, n], &h)?;
                // X's copy is dropped: its host end is a tenant of the
                // lease, held until the step-end sync.
                drop(gpu.stream().upload(&mut out.x, h)?);
                return Ok(());
            }
            h_x => h_x.filter(|_| shared.config.writes(Self::NAME)),
        };
        let ni = i32::try_from(n)
            .map_err(|_| Error::unsupported(format!("{n} AOs is past the solver's i32")))?;
        let overlap = view.read(OverlapStep);
        let l = device_layout(n, syevd_lwork([n], |n| gpu.syevd_lwork(n))?);
        let mut vectors = scratch.device(GPU0, l.vectors);
        let mut values = scratch.device(GPU0, l.values);
        let mut scaled = scratch.device(GPU0, l.scaled);
        let mut work = scratch.device(GPU0, l.work);
        let mut info = scratch.device(GPU0, l.info);

        gpu.stream().copy_device(&mut vectors, overlap.s())?;
        gpu.syevd(n, &mut vectors, &mut values, &mut work, &mut info)?;
        fb_recipes::inverse_sqrt(gpu, &mut values, EIGENVALUE_FLOOR)?;
        // scaled = V diag(w^(-1/2)); X = scaled Vᵀ.
        gpu.dgmm(RIGHT, ni, ni, &vectors, ni, &values, &mut scaled, ni)?;
        gpu.gemm(
            OP_N, OP_T, ni, ni, ni, 1.0, &scaled, ni, &vectors, ni, 0.0, &mut out.x, ni,
        )?;
        let on = gpu.stream();
        let read = on.download(scratch.pinned(GPU0, h_info), &info)?;
        // The solver's flag, read on the host after the step's last
        // enqueue; with X downloaded for its file, only when the step
        // writes, both copies joined: one wait.
        let (flag, x) = match h_x {
            Some(span) => {
                let x = on.download(scratch.pinned(GPU0, span), &out.x)?;
                let (flag, x) = solver_flag!(read.join(x)?)?;
                (flag, Some(x))
            }
            None => (solver_flag!(read)?, None),
        };
        if flag[0] != 0 {
            return Err(Error::numerical(format!("syevd of S: info = {}", flag[0])));
        }
        match x {
            Some(x) => write_file::<Self>(shared, FILE, &[n, n], &x),
            None => Ok(()),
        }
    }
}

/// `orthogonalizer.npy`.
impl Entry for OrthogonalizerStep {
    type Options = crate::StepTable;
    fn files(_: &Config, dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        Vec::from([(FILE, Vec::from([dims.n_ao, dims.n_ao]))])
    }
}
