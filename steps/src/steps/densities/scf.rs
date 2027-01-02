//! `Densities<Scf>`: the SCF's D and its closed-shell W (the parent's
//! module doc).

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Lease};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_scf::energy_weighted_density;

use super::{Densities, DensitiesOutput, Method, Scf, budget_of, files_of, upload_both};
use crate::bus::{Config, Dims, MainBus, Shared, StepTable};
use crate::files::{self, File};
use crate::steps::Entry;
use crate::steps::scf::ScfStep;

impl Step<MainBus> for Densities<Scf> {
    const NAME: &'static str = "densities";
    type Output = DensitiesOutput;
    type Reads = (ScfStep,);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<DensitiesOutput> {
        &bus.densities
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    /// D and W on the heap and on gpu0, and their staging, pinned.
    ///
    /// # Errors
    /// `Unsupported` for an open shell: W is the closed shell's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DensitiesOutput> {
        let dims = &shared.dims;
        if dims.n_alpha != dims.n_beta {
            return Err(Error::unsupported(format!(
                "the {} step of the SCF takes a closed shell, not {} alpha and {} beta \
                 electrons",
                Self::NAME,
                dims.n_alpha,
                dims.n_beta
            )));
        }
        Ok(budget_of(shared, budget))
    }

    /// D the SCF's host copy; W = 2 C_occ diag(ε_occ) C_occᵀ from its host
    /// orbitals and energies.
    fn compute(
        out: &mut DensitiesOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let scf = view.read(ScfStep);
        out.d.copy_from_slice(scf.d());
        let (n, n_occ) = (shared.dims.n_ao, shared.dims.n_beta);
        energy_weighted_density(n, n_occ, scf.c(), scf.epsilon(), &mut out.w);
        upload_both(out, shared, streams, scratch)
    }

    fn load(
        out: &mut DensitiesOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)?;
        upload_both(out, view.shared(), streams, scratch)
    }

    fn write(
        out: &DensitiesOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// D and W (the module doc's "Its files").
impl Entry for Densities<Scf> {
    type Options = StepTable;
    const METHOD: Option<&'static str> = Some(Scf::ENERGY);
    fn files(_: &Config, dims: &Dims) -> Vec<File<DensitiesOutput>> {
        files_of(dims)
    }
}
