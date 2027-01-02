//! `Densities<Casscf>`: `DfGradient<Casscf>`'s D and W of its first pass
//! (the parent's module doc), and every pass's past it that
//! `one_electron_gradient` sweeps: the other states' of `[gradient] roots`,
//! then the coupling's.

use std::marker::PhantomData;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Lease};
use fb_core_gpu::flow::{Held, Placement, Slot, Step, StepStreams, View, WriteScratch};

use super::{Casscf, Densities, DensitiesOutput, Method, budget_of, files_of, upload_both};
use crate::bus::{Config, Dims, MainBus, Shared, StepTable};
use crate::files::{self, File};
use crate::steps::Entry;
use crate::steps::casscf::gradient::passes::{after_state, states};
use crate::steps::gradient::df::{DfGradient, DfGradientOutput};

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

    /// D and W on the heap and on gpu0, and their staging, pinned; the
    /// other states' and the coupling's passes' D and W on the heap,
    /// `2 n_ao²` a pass.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DensitiesOutput> {
        let n = shared.dims.n_ao;
        Ok(DensitiesOutput {
            coupling: budget.heap(2 * n * n * past_first(&shared.config)),
            ..budget_of(shared, budget)
        })
    }

    /// `df_gradient`'s D and W of the first state's functional, its first
    /// pass, and the other states' and the coupling's after it.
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
        coupling(out, &pass);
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
        coupling(out, &view.read(DfGradient::<Casscf>(PhantomData)));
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

/// The passes past the first `one_electron_gradient` sweeps: the other
/// states', then the coupling's where `[gradient]` is beside it.
fn past_first(config: &Config) -> usize {
    states(config) - 1 + after_state(config)
}

/// The passes' D and W from `pass` past the first, the last
/// [`past_first`] of them.
fn coupling(out: &mut DensitiesOutput, pass: &DfGradientOutput) {
    let len = 2 * out.d.len();
    let first = pass.passes() - out.coupling.len() / len.max(1);
    for (k, to) in (first..).zip(out.coupling.chunks_exact_mut(len.max(1))) {
        let (d, w, _, _) = pass.pass(k);
        let (to_d, to_w) = to.split_at_mut(d.len());
        to_d.copy_from_slice(d);
        to_w.copy_from_slice(w);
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
