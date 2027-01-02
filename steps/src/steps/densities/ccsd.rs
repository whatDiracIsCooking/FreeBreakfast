//! `Densities<Ccsd>`: `ccsd_response`'s D_rel,AO and W_AO (the parent's
//! module doc).

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Lease};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, WriteScratch};

use super::{Ccsd, Densities, DensitiesOutput, Method, budget_of, files_of, upload_both};
use crate::bus::{Config, Dims, MainBus, Shared, StepTable};
use crate::files::{self, File};
use crate::steps::Entry;
use crate::steps::ccsd::gradient::CcsdResponseStep;

impl Step<MainBus> for Densities<Ccsd> {
    const NAME: &'static str = "densities";
    type Output = DensitiesOutput;
    type Reads = (CcsdResponseStep,);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<DensitiesOutput> {
        &bus.densities
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    /// D_rel,AO and W_AO on the heap and on gpu0, and their staging,
    /// pinned.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DensitiesOutput> {
        Ok(budget_of(shared, budget))
    }

    /// `ccsd_response`'s D_rel,AO and W_AO.
    fn compute(
        out: &mut DensitiesOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let response = view.read(CcsdResponseStep);
        out.d.copy_from_slice(response.d_ao());
        out.w.copy_from_slice(response.w_ao());
        upload_both(out, view.shared(), streams, scratch)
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

/// D_rel,AO and W_AO (the module doc's "Its files").
impl Entry for Densities<Ccsd> {
    type Options = StepTable;
    const METHOD: Option<&'static str> = Some(Ccsd::ENERGY);
    fn files(_: &Config, dims: &Dims) -> Vec<File<DensitiesOutput>> {
        files_of(dims)
    }
}
