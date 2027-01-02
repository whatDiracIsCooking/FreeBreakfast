//! `Multipoles<Mp2>`: the moments of the MP2 relaxed density, D + P_AO
//! (the parent's module doc).

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View, WriteScratch};

use super::options::MultipolesTable;
use super::{Multipoles, MultipolesOutput, compute, files_of, lines_of, load, output};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::densities::{Method, Mp2};
use crate::steps::mp2::gradient::Mp2ResponseStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, StepKind};

impl Step<MainBus> for Multipoles<Mp2> {
    const NAME: &'static str = "multipoles";
    type Output = MultipolesOutput;
    type Reads = (ScfStep, Mp2ResponseStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<MultipolesOutput> {
        &bus.multipoles
    }

    /// The three parts on the heap, and the largest order's moment
    /// matrices in the pinned scratch.
    ///
    /// # Errors
    /// `InvalidConfig`, loading, for a `multipoles.json` that is not the
    /// record at the config's `origin` and `max_order`, or holds no `mp2`
    /// record.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<MultipolesOutput> {
        output(shared, budget, Mp2::ENERGY)
    }

    /// The moments of the MP2 relaxed density, `D + P_AO`.
    fn compute(
        out: &mut MultipolesOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let (scf, response) = (view.read(ScfStep), view.read(Mp2ResponseStep));
        compute(out, view.shared(), scratch, scf.d(), Some(response.p_ao()));
        Ok(())
    }

    /// `multipoles.json` in place of the work: the generic load's; then
    /// the kept moment matrices built again on the host.
    fn load(
        out: &mut MultipolesOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        load(out, view, held, streams, scratch)
    }

    fn write(
        out: &MultipolesOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `multipoles.json` with the `mp2` record, and its lines.
impl Entry for Multipoles<Mp2> {
    type Options = MultipolesTable;
    const KIND: StepKind = StepKind::Property;
    const METHOD: Option<&'static str> = Some(Mp2::ENERGY);

    fn files(config: &Config, dims: &Dims) -> Vec<File<MultipolesOutput>> {
        files_of(config, dims)
    }

    fn lines(out: &MultipolesOutput, shared: &Shared) -> Vec<String> {
        lines_of(out, shared)
    }
}
