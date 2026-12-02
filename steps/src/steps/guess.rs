//! The initial guess: the superposition of atomic densities, read from the
//! compiled-in stamps (or computed, for a basis that carries none), on the
//! host into the step's pinned staging, and uploaded to gpu0. A host step:
//! no library, no lock.
//!
//! Its file is `guess.npy`, D square, `n_ao × n_ao` float64
//! (`docs/step_files.md`, "Files"), written at the step's end from its host
//! copy when the step writes. A load (`[guess] load = true`) reads it into
//! that copy and the staging the SAD density would fill, so the upload is
//! the one a run makes; a loaded step writes the bytes it read.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapSlab, Kind, Lease};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_io::sad::builtin_sad_density;
use fb_sad::SadStampLookup;

use crate::bus::{Dims, MainBus, Shared};
use crate::steps::{Files, GPU0, host_copy, read_file, staging, upload, write_file};

/// The step.
#[derive(Clone, Copy)]
pub struct GuessStep;

/// The guess density D on gpu0.
pub struct GuessOutput {
    d: DeviceBuf<f64>,
    d_host: Option<HeapSlab<f64>>,
}

impl GuessOutput {
    /// D, `n_ao × n_ao`.
    #[must_use]
    pub fn d(&self) -> &DeviceBuf<f64> {
        &self.d
    }

    /// D on the host, `n_ao × n_ao`, for a guess that writes
    /// `guess.npy` or loads it (`[guess] write`, `load`); `None` for any
    /// other.
    #[must_use]
    pub fn d_host(&self) -> Option<&[f64]> {
        self.d_host.as_deref()
    }
}

/// The file's name.
const FILE: &str = "guess.npy";

/// The SAD density of the run's molecule, on the host, into `density`. A
/// stamp is taken only for a basis resolved by name.
fn sad_density(shared: &Shared, density: &mut [f64]) -> Status {
    let baked: Option<SadStampLookup> =
        (!shared.basis.name().is_empty()).then_some(builtin_sad_density);
    fb_sad::sad_density_into(&shared.basis, shared.molecule.atoms(), baked, density)
}

impl Step<MainBus> for GuessStep {
    const NAME: &'static str = "guess";
    type Output = GuessOutput;
    type Reads = ();

    fn slot(bus: &MainBus) -> &Slot<GuessOutput> {
        &bus.guess
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<GuessOutput> {
        let n = shared.dims.n_ao;
        budget.scratch(GPU0, Kind::Pinned, staging(n * n).0.bytes());
        Ok(GuessOutput {
            d: budget.device(GPU0, n * n),
            d_host: host_copy::<Self>(shared, budget, n * n),
        })
    }

    fn run(
        out: &mut GuessOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let n = shared.dims.n_ao;
        let mut staged = scratch.pinned(GPU0, staging(n * n).1);
        if shared.loads(Self::NAME) {
            read_file::<Self>(shared, FILE, &[n, n], &mut staged)?;
        } else {
            sad_density(shared, &mut staged)?;
        }
        if let Some(host) = out.d_host.as_mut() {
            host.copy_from_slice(&staged[..n * n]);
        }
        upload(streams, std::slice::from_mut(&mut out.d), staged)?;
        match out.d_host() {
            Some(d) => write_file::<Self>(shared, FILE, &[n, n], d),
            None => Ok(()),
        }
    }
}

/// `guess.npy`.
impl Files for GuessStep {
    fn files(dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        Vec::from([(FILE, Vec::from([dims.n_ao, dims.n_ao]))])
    }
}
