//! The core Hamiltonian H = T + V: both built on the host directly in the
//! solid harmonics, in the host integrals' pool, side by side in the
//! step's pinned staging, summed as packed lower triangles, uploaded to
//! gpu0 and written out square there. A host step: no
//! library, no lock.
//!
//! Its file is `core_hamiltonian.npy`, H square, `n_ao × n_ao` float64
//! (`docs/step_files.md`, "Files"); T and V are not written apart. It is
//! declared as H's host copy, which the step keeps when it writes
//! ([`host_copy`](super::host_copy)) and the generic write writes from.
//! Its load packs its lower triangle into the staging's front, where the build
//! sums H, so the upload is the one a run makes: straight from the file
//! when the step does not write, through the host copy when it does, so a
//! loaded step writes the bytes it read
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
    /// `core_hamiltonian.npy` (`[core_hamiltonian] write`); `None` for
    /// any other, a load that does not write among them.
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
    type Request = ();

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

    fn compute(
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
        if let Some(host) = out.h_host.as_deref_mut() {
            host[..triangle_len(n)].copy_from_slice(&staged[..triangle_len(n)]);
            unpack_lower_in_place(n, host);
        }
        upload_h(n, out, streams, scratch, staged)
    }

    /// `core_hamiltonian.npy` read into the staging's front, where the
    /// build sums H, through the host copy when the step writes
    /// (`read_triangle`), and uploaded.
    fn load(
        out: &mut CoreHamiltonianOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let n = shared.dims.n_ao;
        let mut staged = scratch.pinned(GPU0, staging(staging_len(n)).1);
        let host = out.h_host.as_deref_mut();
        read_triangle::<Self>(shared, FILE, n, host, &mut staged[..triangle_len(n)])?;
        upload_h(n, out, streams, scratch, staged)
    }

    fn write(
        out: &CoreHamiltonianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// H's packed triangle of order `n` at the front of `staged` uploaded to
/// gpu0 and written out square there.
///
/// # Errors
/// [`upload_triangle`]'s.
fn upload_h(
    n: usize,
    out: &mut CoreHamiltonianOutput,
    streams: &StepStreams,
    scratch: &Lease<'_>,
    staged: PinnedScratch<'_, f64>,
) -> Status {
    upload_triangle(
        streams,
        scratch,
        n,
        std::slice::from_mut(&mut out.h),
        staged,
        |s, n, tri, dst| fb_integrals_sys::unpack_lower(s, n, tri, dst),
    )
}

/// `core_hamiltonian.npy`, from H's host copy.
impl Entry for CoreHamiltonianStep {
    type Options = crate::StepTable;
    fn files(_: &Config, dims: &Dims) -> Vec<File<CoreHamiltonianOutput>> {
        let shape = Vec::from([dims.n_ao, dims.n_ao]);
        Vec::from([File::<CoreHamiltonianOutput>::host(
            FILE,
            shape,
            false,
            (
                |o| o.h_host().unwrap_or_default(),
                |o| o.h_host.as_deref_mut().unwrap_or_default(),
            ),
        )])
    }
}
