//! `nevpt2_response` (`docs/nevpt2_gradient.md`, "Steps", "The
//! single-state Lagrangian", "What it holds"): the single-state SC- or
//! PC-NEVPT2 Lagrangian of a one-root CASSCF, its Z-vector and the
//! symmetry gate, [`fb_mrpt::nevpt2::lagrangian`]'s, over the CASSCF's
//! solution; the port of `cpp-final:src/pipeline/nevpt2_gradient`'s
//! response half. This module is private, so rustdoc publishes no page
//! for this header; the spec is on [`Nevpt2ResponseStep`]'s page.

pub(crate) mod b_mo;
mod coupling;
pub(in crate::steps) mod dynamic;
mod edge;
mod files;
mod keep;
pub(crate) mod lambda;
pub(in crate::steps::nevpt2) mod nac;
pub(crate) mod options;
mod output;
mod parts;
mod passes;
mod pc_u;
pub(in crate::steps) mod prelude;
mod qd;
mod qd_record;
mod scratch;
mod stages;
mod start;
pub(in crate::steps) mod tenants;
mod uniform;
mod walks;

pub(crate) use coupling::Coupling;
pub(crate) use edge::Gaps;
pub(in crate::steps::nevpt2) use edge::order;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mrpt::intermediates::Lowerings;
use files::{files, report};
pub(crate) use nac::{solves_state, states as coupling_states};
pub use options::{Nevpt2ResponseStart, Nevpt2ResponseTable};
pub use output::Nevpt2ResponseOutput;
use prelude::prelude;
pub(in crate::steps) use qd::multipliers;
pub(in crate::steps::nevpt2) use qd::{derivative_state, spectrum};
use stages::{Given, Spans, lagrangian};
use tenants::{functional, layout};

use super::Nevpt2Step;
use super::options::Contraction;
use super::tenants::space;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self as step_files, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::overlap::OverlapStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The `nevpt2_response` step is `[gradient]`'s target beside `[nevpt2]` over
/// a one-root `[casscf]` (`docs/nevpt2_gradient.md`, "Steps").
///
/// It runs on gpu0 under the manager's lock and every GPU's, at the CASSCF's
/// canonical C and root,
///
/// 1. the point as `casscf_response` builds it: the active-space
///    integrals and H₀ into the sigma, the root's γ and Γ, the Fock
///    matrices and g ([`fock::build`](fb_mcscf::fock::build)), H
///    ([`Hessian::new`](fb_mcscf::hessian::Hessian::new)) and H̃ over it
///    ([`RelaxedHessian`](fb_mcscf::relaxed_hessian::RelaxedHessian)) at
///    [`response_tolerance_for`](fb_mcscf::zvector::response_tolerance_for)
///    the Z-vector's;
/// 2. h over every orbital, Cᵀ h C by two gemms, and B over every
///    orbital pair, `[p][q][Q]`, by one `EriManager::transform` of C by C,
///    on its host end, its granted pieces copied up from it (`b_mo`); these
///    two are `prelude::prelude`, which another step runs over its own lease;
/// 3. [`fb_mrpt::nevpt2::lagrangian::Tenants::lagrangian_rows`] over the
///    `[nevpt2] contraction`'s class walk backwards (SC's
///    [`fb_mrpt::nevpt2::sc_adjoint::class_energies_adjoint`], PC's
///    [`fb_mrpt::nevpt2::pc_adjoint::class_energies_adjoint`] at the energy's floor, 0, or in a Hessian's or a cubic's run `[hessian] pc_floor`,
///    where a class kept below 1e-10 is refused before the solve): E_corr
///    and Φ backwards, z^c, X and A, the Z-vector to `[casscf] response_tolerance` and the
///    symmetry gate, refused past 1e-8 (none under `[nevpt2_response] symmetry_gate = false`).
///
/// Of a QD state in a Hessian's or a cubic's run, the table of divisions comes between
/// H_eff and the Lagrangian (the `edge` module's): the ensemble's edge by
/// one more CI solve over n + 1 roots, and two roots or the edge under
/// 1e-8 Eh refused before any CP solve.
///
/// Of a QD coupling (`[nac]` beside `[nevpt2] quasi_degenerate`), the
/// coupling's three solves in a part of its own, `Coupling`; beside
/// `[gradient]` too, one step solves both over one point: E\[W\]'s walk
/// forward, H_eff and the walk backwards once, QD state K's Lagrangian
/// first, its multipliers and adjoint kept, then the coupling's. Over
/// `[gradient] roots`, each state's in the list's order on the same tenants.
///
/// Its `Output` is (Z, z), z^c, the extra MO adjoint (h̄, Λ, X), the class
/// energies and the diagnostics, one a state, and of a QD state with dynamic weights
/// every root's own solve and the weight terms p, a, q and u
/// ([`Nevpt2ResponseOutput::roots`], [`Nevpt2ResponseOutput::weight_terms`]);
/// the plan holds no `nevpt2` energy step.
///
/// | Exploit | Answer |
/// |---|---|
/// | Other steps beside it | declined: it reads the CASSCF's solution, so it runs after it |
/// | Host compute beside its device work | declined: the host work is the walks' finish and z^c's division, each reading what was just walked |
/// | Transfers beside compute | taken: a streamed walk's next run of B up and its last run of Λ's bars down on the step's two streams beside its gemms (`docs/nevpt2_gradient.md`, "What it holds"); B's transform and Λ's half-transform are the manager's, which ring their own |
/// | More cards | the manager's passes span every GPU; the walks are gpu0's, a later milestone's split (`docs/nevpt2_gradient.md`, "The decisions") |
/// | Lower precision | declined: fp64 alone, as the gradient it feeds |
/// | An inner graph | the manager's |
#[derive(Clone, Copy)]
pub struct Nevpt2ResponseStep;

impl Step<MainBus> for Nevpt2ResponseStep {
    const NAME: &'static str = "nevpt2_response";
    type Output = Nevpt2ResponseOutput;
    type Reads = (EriStep, CoreHamiltonianStep, CasscfStep, OverlapStep);
    type Request = ();
    /// B's rows up and Λ's bars down beside the streamed walks' gemms.
    const STREAMS: usize = 2;

    fn slot(bus: &MainBus) -> &Slot<Nevpt2ResponseOutput> {
        &bus.nevpt2_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its calls' least: the active-space integrals', the pass of two
    /// densities over the occupied orbitals (F^I's, H's and the gate's),
    /// B's transform of C by C and Λ's half-transform over every orbital.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        if let Some((device, pinned)) = prelude::least(shared) {
            on.bytes(EriStep, device, pinned);
        }
    }

    /// On the heap z^c, h̄, X, the class energies and the diagnostics (of a
    /// QD state with dynamic weights the roots' solves and weight terms
    /// among them); Λ a seed's leading rows and B's pieces on gpu0 under
    /// claims (`lambda`'s, `b_mo`'s); on gpu0 Z and z. Its scratch on gpu0 (the
    /// `tenants` module's layout), the files' staging, the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, and past a
    /// 32-bit extent; `InvalidConfig` with no `[eri]`, `[casscf]`'s
    /// refusals, and the layout's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Nevpt2ResponseOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        aux_basis::<Self>(shared)?;
        let (space, sets) = space(shared)?;
        let _lowerings = Lowerings::scope();
        let contraction = shared.options::<Nevpt2Step>().contraction;
        let mut t = layout(shared, &space, &sets, contraction == Contraction::Pc, |k| {
            shared.syevd_lwork(budget, k)
        })?;
        start::Spans::new(shared, &mut t.pinned);
        pc_u::span(
            shared,
            &space,
            contraction == Contraction::Pc,
            &mut t.pinned,
        );
        t.declare(budget);
        step_files::declare_staging::<Self>(shared, budget);
        lock_eri_and_every_gpu(budget);
        let dynamic = t.dynamic.is_some();
        output::budget(shared, budget, (&space, &sets), (contraction, dynamic))
    }

    /// The class doc's stages, the Lagrangian's `stages::lagrangian`'s; its
    /// scopes `point` and `lagrangian`.
    ///
    /// # Errors
    /// An enqueue's, a copy's or a read's failure, the manager calls', the
    /// walk's (a PC refusal, the step's error; in a Hessian's run a PC class
    /// kept below 1e-10, `Numerical`), of a QD state in a Hessian's or a cubic's run
    /// the edge's solve's and the divisions' (`Numerical` naming two roots,
    /// or the last and the edge, under 1e-8 Eh), z^c's (`Numerical` for a
    /// near-degenerate inactive pair), the Z-vector's past its tolerance
    /// and the gate's, when on, `Numerical` naming the block past 1e-8.
    fn compute(
        out: &mut Nevpt2ResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let (shared, _lowerings) = (view.shared(), Lowerings::scope());
        let dims = &shared.dims;
        lambda::place(out);
        let mut b_pieces = b_mo::take(out); // beside the `Output` the solves write
        let (space, sets) = space(shared)?;
        let pc = out.contraction == Contraction::Pc;
        let mut t = layout(shared, &space, &sets, pc, |k| held.gpu(GPU0).syevd_lwork(k))?;
        let carried = start::Spans::new(shared, &mut t.pinned);
        let u = pc_u::span(shared, &space, pc, &mut t.pinned);
        let (n, a, nc) = (dims.n_ao, space.n_act, space.n_core);
        let (m, dim) = (n, sets.0.count() * sets.1.count());
        let f = functional(shared, &space);
        let (casscf, h, eri) = (
            view.read(CasscfStep),
            view.read(CoreHamiltonianStep),
            view.read(EriStep),
        );
        let manager = eri.fitted()?;
        let (h, c) = (part(h.h(), 0, n * n), part(casscf.c(), 0, n * m));
        let (weights, energies) = (casscf.weights(), casscf.energies());
        let vectors = part(casscf.vectors(), 0, weights.len() * dim);
        let tolerance = shared.options::<CasscfStep>().response_tolerance;
        let (at_point, spans) = Spans::split(t, carried, pc.then_some(u));
        let given = Given {
            view,
            scratch,
            streams: streams.gpus().first().and_then(|on| match on.streams() {
                [up, down, ..] => Some([up, down]),
                _ => None,
            }),
            manager,
            f: &f,
            sets: &sets,
            pc,
            uniform: !out.perturbers.is_state_specific(),
            space: (nc, a),
            c,
            h,
            vectors,
            weights,
            energies,
            tolerance,
        };
        prelude(
            (manager, (&dims.eri, &shared.basis)),
            held,
            (at_point, scratch),
            ((h, c, m), (nc, a), shared.e_nuc),
            (&sets, (energies, weights, vectors), tolerance),
            |held, point| lagrangian(out, held, &given, spans, point, &mut b_pieces),
        )?;
        report(out).iter().for_each(|line| log::info!("{line}"));
        Ok(())
    }

    fn load(
        out: &mut Nevpt2ResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        lambda::place(out);
        step_files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &Nevpt2ResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        step_files::write(out, view, held, streams, scratch)
    }
}

/// `nevpt2_response.json`, the multipliers and the extra adjoint (`files`').
impl Entry for Nevpt2ResponseStep {
    type Options = Nevpt2ResponseTable;
    fn gauge(_: &Config) -> &'static [&'static str] {
        &[CasscfStep::NAME]
    }

    fn files(config: &Config, dims: &Dims) -> Vec<File<Nevpt2ResponseOutput>> {
        files(config, dims)
    }
    fn lines(out: &Nevpt2ResponseOutput, _: &Shared) -> Vec<String> {
        report(out)
    }
}
