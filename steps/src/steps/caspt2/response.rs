//! `caspt2_response` (`docs/caspt2_gradient.md`, "Steps", "The Lagrangians"): the
//! CASPT2 Lagrangian of a CASSCF's root or of each multistate state, and of
//! a pair's coupling (`nac`), its
//! Z-vector and the symmetry gate, [`fb_mrpt::caspt2::lagrangian`]'s, over
//! the point `nevpt2_response` builds. This module is private, so rustdoc publishes
//! no page for this header; the spec is on [`Caspt2ResponseStep`]'s page.

mod average;
mod coupling;
mod files;
mod nac;
pub(crate) mod options;
mod output;
mod solve;
mod tenants;

pub(crate) use coupling::pair_states;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Lease};
use fb_core_gpu::device::{DeviceSlice, part};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_mrpt::caspt2::lagrangian::{Given, RESPONSE};
use fb_mrpt::intermediates::Lowerings;
use fb_mrpt::lagrangian::Point as At;
use files::{files, report};
pub use options::Caspt2ResponseTable;
pub use output::{Caspt2ResponseOutput, Caspt2ResponseReport};
use solve::{On, solve};
use tenants::lay;

use super::tenants::{Over, space};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self as step_files, File};
use crate::steps::caspt2::Caspt2Step;
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::nevpt2::response::prelude::{least, prelude};
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The `caspt2_response` step solves the CASPT2 gradient's Lagrangian,
/// asked for by the CASSCF's `df_gradient` where `[gradient]` or `[nac]`
/// is beside `[caspt2]` (`docs/caspt2_gradient.md`, "Steps").
///
/// It runs on gpu0 under the manager's lock and every GPU's, at the CASSCF's
/// canonical C and `[gradient] root` or `roots`,
///
/// 1. the point `nevpt2_response` is taken at, its `prelude`: the
///    active-space integrals, the RDMs, the Fock matrices, H and H̃ over it,
///    and h and B over every orbital, B on gpu0 whole;
/// 2. [`fb_mrpt::caspt2::lagrangian::Tenants::lagrangian`] at `[caspt2]`'s
///    shift and frozen core, the coupled solve and its multiplier's to
///    [`RESPONSE`], the Z-vector to `[casscf] response_tolerance`, and the
///    symmetry gate, refused past 1e-8 (none under `[caspt2_response]
///    symmetry_gate = false`). Over a state average it is
///    [`Tenants::root_lagrangian`], at the root's own Fock in its frame
///    ([`Tenants::root_frame`]). Under `[caspt2] multistate = "xms"` it is
///    [`Tenants::xms_forward`] once, then [`Tenants::xms_lagrangian`] at
///    each state's W in the list's order, on the same tenants; under `"xdw"`
///    and `"rms"` [`Tenants::xdw_forward`] and [`Tenants::xdw_lagrangian`],
///    each rotated state in its own frame. Where the
///    weights are dynamic every root's Z-vector is solved first. With
///    `[nac]` beside it the pair's solves follow, one of the folded sum
///    or with `[nac] pieces` four; without `[gradient]` they are all.
///
/// [`Tenants::root_lagrangian`]: fb_mrpt::caspt2::lagrangian::Tenants::root_lagrangian
/// [`Tenants::root_frame`]: fb_mrpt::caspt2::lagrangian::Tenants::root_frame
/// [`Tenants::xms_forward`]: fb_mrpt::caspt2::lagrangian::Tenants::xms_forward
/// [`Tenants::xms_lagrangian`]: fb_mrpt::caspt2::lagrangian::Tenants::xms_lagrangian
/// [`Tenants::xdw_forward`]: fb_mrpt::caspt2::lagrangian::Tenants::xdw_forward
/// [`Tenants::xdw_lagrangian`]: fb_mrpt::caspt2::lagrangian::Tenants::xdw_lagrangian
///
/// Its `Output` is (Z, z), z^c and the extra MO adjoint (h̄, Λ, X), over
/// an average ζ, Θ and the mix besides, a functional each, which
/// `df_gradient`'s one pass takes as it takes `nevpt2_response`'s, and the
/// diagnostics. The forward pass is the energy, so the plan holds no
/// `caspt2` step.
///
/// | Exploit | Answer |
/// |---|---|
/// | Other steps beside it | declined: it reads the CASSCF's solution, so it runs after it |
/// | Host compute beside its device work | declined: each class's finish and the solves' scalars read what the device just wrote |
/// | Transfers beside compute | declined: B's transform and Λ's half-transform are the manager's, which ring their own |
/// | More cards | the manager's passes span every GPU; the class walks are gpu0's (`docs/caspt2.md`, "The decisions") |
/// | Lower precision | declined: fp64 alone, as the gradient it feeds |
/// | An inner graph | the manager's |
#[derive(Clone, Copy)]
pub struct Caspt2ResponseStep;

impl Step<MainBus> for Caspt2ResponseStep {
    const NAME: &'static str = "caspt2_response";
    type Output = Caspt2ResponseOutput;
    type Reads = (EriStep, CoreHamiltonianStep, CasscfStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Caspt2ResponseOutput> {
        &bus.caspt2_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The point's calls' and the Lagrangian's least, `nevpt2_response`'s.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        if let Some((device, pinned)) = least(shared) {
            on.bytes(EriStep, device, pinned);
        }
    }

    /// A state each, on gpu0 Z and z, on the heap z^c, h̄, Λ and X, and
    /// over an average ζ's pair matrix, Θ and the mix, z^c under XDW and
    /// RMS a rotated state each; once the roots'
    /// residuals, H_eff's eigenvalues and ω. Its scratch on gpu0,
    /// B and Λ whole among it (the `tenants` module's layout), the files'
    /// staging, the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, and past a 32-bit
    /// extent; `InvalidConfig` with no `[eri]`, `[casscf]`'s refusals, and
    /// the layout's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Caspt2ResponseOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        aux_basis::<Self>(shared)?;
        let _lowerings = Lowerings::scope();
        let over = space(&shared.config, &shared.dims)?;
        let t = lay(shared, &over, |k| shared.syevd_lwork(budget, k))?;
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        step_files::declare_staging::<Self>(shared, budget);
        lock_eri_and_every_gpu(budget);
        output::budget(shared, budget, &over)
    }

    /// The struct's two stages, under the scopes `point` and `lagrangian`.
    ///
    /// # Errors
    /// An enqueue's, a copy's or a read's failure and the manager calls';
    /// the Lagrangian's, each the step's error: a class's, a pole's or an
    /// unconverged solve's refusal, `Numerical` for a near-degenerate
    /// inactive pair, for two roots of equal weight, two of the model Fock's
    /// eigenvalues or two multistate states within 1e-8 hartree, for
    /// a Z-vector past its tolerance and for the gate,
    /// when on, naming the block past 1e-8.
    fn compute(
        out: &mut Caspt2ResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let (shared, _lowerings) = (view.shared(), Lowerings::scope());
        let over = space(&shared.config, &shared.dims)?;
        let t = lay(shared, &over, |k| held.gpu(GPU0).syevd_lwork(k))?;
        let Over { space, sets, .. } = &over;
        let (casscf, h, eri) = (
            view.read(CasscfStep),
            view.read(CoreHamiltonianStep),
            view.read(EriStep),
        );
        let manager = eri.fitted()?;
        let (n, dims) = (shared.dims.n_ao, &shared.dims.eri);
        let (c, h) = (part(casscf.c(), 0, n * n), part(h.h(), 0, n * n));
        let (weights, energies) = (casscf.weights(), casscf.energies());
        let vectors = part(casscf.vectors(), 0, casscf.vectors().len());
        let tolerance = shared.options::<CasscfStep>().response_tolerance;
        prelude(
            (manager, (dims, &shared.basis)),
            held,
            (t.point, scratch),
            ((h, c, n), (space.n_core, space.n_act), shared.e_nuc),
            (sets, (energies, weights, vectors), tolerance),
            |held, point| {
                let at = At {
                    manager,
                    dims,
                    basis: &shared.basis,
                    c,
                    h_ao: h,
                    h_mo: point.integrals.0,
                    strings: point.roots.0,
                    roots: vectors,
                    weights,
                    energies,
                };
                let given = Given {
                    b: point.integrals.1,
                    parity: point.roots.1.1,
                    options: &RESPONSE,
                };
                let on = On {
                    at,
                    given,
                    tolerance,
                    e_nuc: shared.e_nuc,
                    zeta: shared.options::<Caspt2Step>().zeta(),
                };
                solve(out, held, t.spans, scratch, &on, point)
            },
        )?;
        report(out).iter().for_each(|line| log::info!("{line}"));
        Ok(())
    }

    fn load(
        out: &mut Caspt2ResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        step_files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &Caspt2ResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        step_files::write(out, view, held, streams, scratch)
    }
}

/// `caspt2_response.json`, the multipliers and the extra adjoint (`files`').
impl Entry for Caspt2ResponseStep {
    type Options = Caspt2ResponseTable;

    fn gauge(_: &Config) -> &'static [&'static str] {
        &[CasscfStep::NAME]
    }

    fn files(config: &Config, dims: &Dims) -> Vec<File<Caspt2ResponseOutput>> {
        files(config, dims)
    }

    fn lines(out: &Caspt2ResponseOutput, _: &Shared) -> Vec<String> {
        report(out)
    }
}
