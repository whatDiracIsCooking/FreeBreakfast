//! `Densities<Casscf>`: `DfGradient<Casscf>`'s D and W of its first pass
//! (the parent's module doc).

use std::marker::PhantomData;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Lease};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View};

use super::{Casscf, Densities, DensitiesOutput, Method, budget_of, files_of, upload_both};
use crate::bus::{Config, Dims, MainBus, Shared, StepTable};
use crate::files::{self, File};
use crate::steps::Entry;
use crate::steps::gradient::df::DfGradient;

impl Step<MainBus> for Densities<Casscf> {
    const NAME: &'static str = "densities";
    type Output = DensitiesOutput;
    type Reads = (DfGradient<Casscf>,);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<DensitiesOutput> {
        &bus.densities
    }

    fn placement(_: &Shared) -> Placement {
        Placement::Gpu0
    }

    /// D and W on the heap and on gpu0, and their staging, pinned.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DensitiesOutput> {
        Ok(budget_of(shared, budget))
    }

    /// `df_gradient`'s D and W of the root's functional, its first pass.
    fn compute(
        out: &mut DensitiesOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let pass = view.read(DfGradient::<Casscf>(PhantomData));
        let (d, w, _, _) = pass.pass(0);
        out.d.copy_from_slice(d);
        out.w.copy_from_slice(w);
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
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// D and W (the module doc's "Its files").
impl Entry for Densities<Casscf> {
    type Options = StepTable;
    const METHOD: Option<&'static str> = Some(Casscf::ENERGY);
    fn files(_: &Config, dims: &Dims) -> Vec<File<DensitiesOutput>> {
        files_of(dims)
    }
}
