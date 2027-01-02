//! `Densities<Mp2>`: D_rel = D + P_AO and `mp2_response`'s W (the
//! parent's module doc).

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Lease};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, WriteScratch};

use super::{Densities, DensitiesOutput, Method, Mp2, budget_of, files_of, upload_both};
use crate::bus::{Config, Dims, MainBus, Shared, StepTable};
use crate::files::{self, File};
use crate::steps::Entry;
use crate::steps::mp2::gradient::Mp2ResponseStep;
use crate::steps::scf::ScfStep;

impl Step<MainBus> for Densities<Mp2> {
    const NAME: &'static str = "densities";
    type Output = DensitiesOutput;
    type Reads = (ScfStep, Mp2ResponseStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<DensitiesOutput> {
        &bus.densities
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    /// D_rel and W on the heap and on gpu0, and their staging, pinned.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DensitiesOutput> {
        Ok(budget_of(shared, budget))
    }

    /// D_rel = D + P_AO, and `mp2_response`'s W.
    fn compute(
        out: &mut DensitiesOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let scf = view.read(ScfStep);
        let response = view.read(Mp2ResponseStep);
        for ((x, d), p) in out.d.iter_mut().zip(scf.d()).zip(response.p_ao()) {
            *x = d + p;
        }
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

/// D_rel and W (the module doc's "Its files").
impl Entry for Densities<Mp2> {
    type Options = StepTable;
    const METHOD: Option<&'static str> = Some(Mp2::ENERGY);
    fn files(_: &Config, dims: &Dims) -> Vec<File<DensitiesOutput>> {
        files_of(dims)
    }
}
