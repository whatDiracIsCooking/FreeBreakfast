//! The core Hamiltonian H = T + V: both built on the host directly in the
//! solid harmonics, in the host integrals' pool, side by side in the
//! step's pinned staging, summed as packed lower triangles, uploaded to
//! gpu0 and written out square there. A host step: no
//! library, no lock.
//!
//! Its file is `core_hamiltonian.npy`, H square, `n_ao × n_ao` float64
//! (`docs/step_files.md`, "Files"); T and V are not written apart. It is
//! written at the step's end from its host copy when the step writes. A
//! load reads it into that copy and packs its lower triangle into the
//! staging's front, where the build sums H, so the upload is the one a run
//! makes; a loaded step writes the bytes it read.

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
pub struct CoreHamiltonianStep;

/// H on gpu0.
pub struct CoreHamiltonianOutput {
    h: DeviceBuf<f64>,
    h_host: Option<HeapSlab<f64>>,
}

impl CoreHamiltonianOutput {
    /// H, `n_ao × n_ao`, symmetric.
    #[must_use]
    pub fn h(&self) -> &DeviceBuf<f64> {
        &self.h
    }

    /// H on the host, `n_ao × n_ao`, for a step that writes
    /// `core_hamiltonian.npy` or loads it (`[core_hamiltonian] write`,
    /// `load`); `None` for any other.
    #[must_use]
    pub fn h_host(&self) -> Option<&[f64]> {
        self.h_host.as_deref()
    }
}

/// The file's name.
const FILE: &str = "core_hamiltonian.npy";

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
            h_host: host_copy::<Self>(shared, budget, n * n),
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
        match out.h_host.as_mut() {
            // A loading step has its host copy (`host_copy`).
            Some(host) if shared.loads(Self::NAME) => {
                read_file::<Self>(shared, FILE, &[n, n], host)?;
                // Row p's first p + 1 entries, the lower triangle the build
                // sums: H is symmetric, so either order reads it.
                for p in 0..n {
                    let at = p * (p + 1) / 2;
                    staged[at..=at + p].copy_from_slice(&host[p * n..=p * n + p]);
                }
            }
            host => {
                core_hamiltonian_host(shared, &mut staged);
                if let Some(host) = host {
                    host[..triangle_len(n)].copy_from_slice(&staged[..triangle_len(n)]);
                    unpack_lower_in_place(n, host);
                }
            }
        }
        upload_triangle(
            streams,
            scratch,
            n,
            std::slice::from_mut(&mut out.h),
            staged,
        )?;
        match out.h_host() {
            Some(h) => write_file::<Self>(shared, FILE, &[n, n], h),
            None => Ok(()),
        }
    }
}

/// `core_hamiltonian.npy`.
impl Files for CoreHamiltonianStep {
    fn files(dims: &Dims) -> Vec<(&'static str, Vec<usize>)> {
        Vec::from([(FILE, Vec::from([dims.n_ao, dims.n_ao]))])
    }
}
