//! The core Hamiltonian H = T + V: both built on the host directly in the
//! solid harmonics, in the host integrals' pool, side by side in the
//! step's pinned staging, summed as packed lower triangles, uploaded to
//! gpu0 and written out square there. A host step: no
//! library, no lock.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Lease};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};

use crate::bus::{MainBus, Shared};
use crate::steps::{Files, GPU0, declare_triangles, staging, triangle_len, upload_triangle};

/// The step.
#[derive(Clone, Copy)]
pub struct CoreHamiltonianStep;

/// H on gpu0.
pub struct CoreHamiltonianOutput {
    h: DeviceBuf<f64>,
}

impl CoreHamiltonianOutput {
    /// H, `n_ao × n_ao`, symmetric.
    #[must_use]
    pub fn h(&self) -> &DeviceBuf<f64> {
        &self.h
    }
}

/// The staging's length: T's packed triangle and V's after it, two of
/// `n (n + 1) / 2`; H's is T's, summed in place.
fn staging_len(n: usize) -> usize {
    2 * triangle_len(n)
}

/// H's packed lower triangle at the front of `staged`, T + V over the
/// molecule's point nuclei, V built behind it.
fn core_hamiltonian_host(shared: &Shared, staged: &mut [f64]) {
    let n = shared.dims.n_ao;
    let (t, v) = staged.split_at_mut(triangle_len(n));
    let charges = fb_integrals_host::v_potential_en::point_charges(&shared.molecule);
    shared.host_pool().install(|| {
        fb_integrals_host::t_kinetic::kinetic_into(&shared.basis, t);
        fb_integrals_host::v_potential_en::potential_en_into(&shared.basis, &charges, v);
    });
    for (t, v) in t.iter_mut().zip(&*v) {
        *t += v;
    }
}

impl Step<MainBus> for CoreHamiltonianStep {
    const NAME: &'static str = "core_hamiltonian";
    type Output = CoreHamiltonianOutput;
    type Reads = ();

    fn slot(bus: &MainBus) -> &Slot<CoreHamiltonianOutput> {
        &bus.core_hamiltonian
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CoreHamiltonianOutput> {
        let n = shared.dims.n_ao;
        budget.scratch(GPU0, Kind::Pinned, staging(staging_len(n)).0.bytes());
        declare_triangles(budget, n, 1);
        Ok(CoreHamiltonianOutput {
            h: budget.device(GPU0, n * n),
        })
    }

    fn run(
        out: &mut CoreHamiltonianOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let n = shared.dims.n_ao;
        let mut staged = scratch.pinned(GPU0, staging(staging_len(n)).1);
        core_hamiltonian_host(shared, &mut staged);
        upload_triangle(
            streams,
            scratch,
            n,
            std::slice::from_mut(&mut out.h),
            staged,
        )
    }
}

/// No files yet (`docs/step_files.md`, "Where each part is built").
impl Files for CoreHamiltonianStep {}
