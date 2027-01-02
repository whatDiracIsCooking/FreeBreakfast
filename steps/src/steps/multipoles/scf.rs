//! `Multipoles<Scf>`: the moments of the SCF's total density (the
//! parent's module doc).

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View, WriteScratch};

use super::options::MultipolesTable;
use super::{Multipoles, MultipolesOutput, compute, files_of, lines_of, load, output};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::densities::{Method, Scf};
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, StepKind};

impl Step<MainBus> for Multipoles<Scf> {
    const NAME: &'static str = "multipoles";
    type Output = MultipolesOutput;
    type Reads = (ScfStep,);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<MultipolesOutput> {
        &bus.multipoles
    }

    /// The three parts on the heap, and the largest order's moment
    /// matrices in the pinned scratch.
    ///
    /// # Errors
    /// `InvalidConfig`, loading, for a `multipoles.json` that is not the
    /// record at the config's `origin` and `max_order`, or holds no `scf`
    /// record.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<MultipolesOutput> {
        output(shared, budget, Scf::ENERGY)
    }

    /// The moments of the SCF's density.
    fn compute(
        out: &mut MultipolesOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        compute(out, view.shared(), scratch, view.read(ScfStep).d(), None);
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

/// `multipoles.json` with the `scf` record, and its lines.
impl Entry for Multipoles<Scf> {
    type Options = MultipolesTable;
    const KIND: StepKind = StepKind::Property;
    const METHOD: Option<&'static str> = Some(Scf::ENERGY);

    fn files(config: &Config, dims: &Dims) -> Vec<File<MultipolesOutput>> {
        files_of(config, dims)
    }

    fn lines(out: &MultipolesOutput, shared: &Shared) -> Vec<String> {
        lines_of(out, shared)
    }
}
