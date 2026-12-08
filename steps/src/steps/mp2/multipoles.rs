//! `multipoles` under `[mp2]`, the multipole
//! moments of the MP2 relaxed density as well as the SCF's
//! (`[multipoles]`). This module is private, so rustdoc publishes no page
//! for this header; the spec is on [`Mp2MultipolesStep`]'s page.
//!
//! **Its file** is `multipoles`' (`docs/step_files.md`, "Files"):
//! planned as [`Mp2MultipolesStep`] the file holds `mp2` too, the MP2
//! relaxed density's record in the same form, which its load reads as
//! well.

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Lease};
use fb_core_gpu::flow::{Held, Slot, Step, StepStreams, View};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::steps::mp2::gradient::Mp2ResponseStep;
use crate::steps::scf::ScfStep;
use crate::steps::{Entry, StepKind};

use crate::files;
use crate::steps::multipoles::{MultipolesOutput, MultipolesStep, compute, load, output};

/// `multipoles` under `[mp2]`: [`MultipolesStep`]'s
/// moments of the SCF's density, and from the same moment matrices those
/// of the MP2 relaxed density ([`MultipolesOutput::mp2`]),
///
/// ```text
/// electronic_e = −Σ_μν (D + P_AO)_μν ⟨μ| (r − O)^e |ν⟩
/// ```
///
/// D the SCF's and `P_AO` the relaxed correction
/// ([`Mp2ResponseOutput::p_ao`](crate::Mp2ResponseOutput::p_ao),
/// `docs/mp2_gradient.md`, "The Z-vector"), the nuclear part the SCF
/// record's. It is `multipoles` by name, table, file and `Output`, and
/// differs from [`MultipolesStep`] in its reads alone, `scf` and
/// `mp2_response`: a step's reads are its type's
/// (`docs/programming_model.md`, "Steps on rustflow"), and
/// `[multipoles]` requests the moments of the run's method, so the run's
/// method picks the type: under `[mp2]` this one, whose read of
/// `mp2_response` plans the relaxed density's chain, `mp2_density`,
/// `mp2_lagrangian` and `mp2_response`, beside the MP2 energy alone too
/// (`docs/step.tmp.md`, "The spelling"). What it holds is [`MultipolesStep`]'s and a second record's
/// three parts.
#[derive(Clone, Copy)]
pub struct Mp2MultipolesStep;

impl Step<MainBus> for Mp2MultipolesStep {
    const NAME: &'static str = MultipolesStep::NAME;
    type Output = MultipolesOutput;
    type Reads = (ScfStep, Mp2ResponseStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<MultipolesOutput> {
        &bus.multipoles
    }

    /// [`MultipolesStep`]'s, and the MP2 record's three parts on the heap.
    ///
    /// # Errors
    /// [`MultipolesStep`]'s, and, loading, for a `multipoles.json` with no
    /// `mp2` record of the same shape.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<MultipolesOutput> {
        output(shared, budget, true)
    }

    /// The moments of the SCF's density and of the MP2 relaxed density from
    /// the same moment matrices.
    fn compute(
        out: &mut MultipolesOutput,
        view: &View<'_, MainBus, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let (scf, response) = (view.read(ScfStep), view.read(Mp2ResponseStep));
        compute(out, shared, scratch, scf.d(), Some(response.p_ao()));
        Ok(())
    }

    /// `multipoles.json`, both records, in place of the work: the generic
    /// load's; then the kept moment matrices built again, as
    /// [`MultipolesStep`]'s.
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
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// [`MultipolesStep`]'s file, the `mp2` record in it, and its lines.
impl Entry for Mp2MultipolesStep {
    type Options = crate::steps::multipoles::options::MultipolesTable;
    const KIND: StepKind = StepKind::Property;

    fn files(config: &Config, dims: &Dims) -> Vec<files::File<Self::Output>> {
        MultipolesStep::files(config, dims)
    }

    fn lines(out: &MultipolesOutput, shared: &Shared) -> Vec<String> {
        MultipolesStep::lines(out, shared)
    }
}
