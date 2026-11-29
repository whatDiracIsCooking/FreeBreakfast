//! The initial guess: the superposition of atomic densities, read from the
//! compiled-in stamps (or computed, for a basis that carries none), or the
//! density `[guess] from` names, read from its `.npy`, on the host into
//! the step's pinned staging, and uploaded to gpu0. A host step: no
//! library, no lock. Either way the staging is the same `n_ao²` doubles,
//! so `from` leaves the budget as it was; setup has checked the file's
//! shape, and the read checks it again.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapSlab, Kind, Lease};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};
use fb_io_sad::builtin_sad_density;
use fb_sad::SadStampLookup;

use crate::bus::{Calculation, MainBus, Shared};
use crate::steps::{GPU0, staging, upload};

/// The step.
#[derive(Clone, Copy)]
pub struct GuessStep;

/// The guess density D on gpu0, and on every GPU under `[scf] replicated`, the same
/// bytes on each.
pub struct GuessOutput {
    d: Vec<DeviceBuf<f64>>,
    d_host: Option<HeapSlab<f64>>,
}

impl GuessOutput {
    /// D on each GPU, gpu0 first, `n_ao × n_ao`.
    #[must_use]
    pub fn d(&self) -> &[DeviceBuf<f64>] {
        &self.d
    }

    /// D on the host, `n_ao × n_ao`, for `calculation = "guess"`,
    /// which writes it as `d.npy`; `None` for any other.
    #[must_use]
    pub fn d_host(&self) -> Option<&[f64]> {
        self.d_host.as_deref()
    }
}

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

    fn placement(shared: &Shared) -> Placement {
        shared.replica_placement()
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<GuessOutput> {
        let n = shared.dims.n_ao;
        budget.scratch(GPU0, Kind::Pinned, staging(n * n).0.bytes());
        Ok(GuessOutput {
            d: (0..shared.replicas())
                .map(|gpu| budget.device(gpu, n * n))
                .collect(),
            d_host: (shared.config.calculation == Some(Calculation::Guess))
                .then(|| budget.heap(n * n)),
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
        match shared.config.guess.as_ref().and_then(|g| g.from.as_deref()) {
            Some(from) => fb_io_npy::read_npy_into(from, &[n, n], &mut staged)?,
            None => sad_density(shared, &mut staged)?,
        }
        if let Some(host) = out.d_host.as_mut() {
            host.copy_from_slice(&staged[..n * n]);
        }
        upload(streams, &mut out.d, staged)
    }
}
