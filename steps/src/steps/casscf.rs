//! The `casscf` step (`docs/casscf.md`, "The loop", "Where it runs and
//! what it holds"): the state-averaged DF-CASSCF from the SCF's orbitals,
//! over the SCF's fitted ERI. The port of `cpp-final:src/pipeline/casscf`
//! over density fitting, by index alone (no AVAS, no Molden), its loop
//! [`fb_mcscf::solve`]'s. A private module: the spec is [`CasscfStep`]'s.
//!
//! **Its files** (`docs/step_files.md`, "Files"), written at the step's
//! end by default and read in place of the work by its load:
//! `casscf.json`, the space, the weighted energy, each root's energy and
//! ⟨S²⟩, the weights, ‖g‖ and the loop's counts; `casscf_orbitals.npy`,
//! the canonical C, `n_ao × n_ao`; `casscf_orbital_energies.npy`, F's
//! diagonal over it; `casscf_ci.npy`, the roots' CI vectors, `dim ×
//! nroots`; and `casscf_rdm1.npy`, each root's 1-RDM, `nroots × ncas ×
//! ncas`. The orbitals and the CI are a later run's start.
//!
//! **`[rasscf]`** ([`RasscfStep`], `rasscf`) is the same body over a
//! restricted space (`docs/rasscf.md`, "Config"): its table names the
//! space by `ras`, `min_holes`, `max_holes` and `max_electrons` in `ncas`'s place, the
//! step's `mem_budget` and `compute` are this module's over the
//! [`fb_mcscf::ras::Spec`], and it writes `casscf`'s five files named
//! `rasscf`, the spec beside the space in `rasscf.json`.

mod body;
pub(crate) mod cubic;
pub(crate) mod gradient;
pub(crate) mod hessian;
pub(crate) mod options;
pub(crate) mod rasscf;
pub(crate) mod record;
mod start;
mod tenants;

use std::path::PathBuf;

use body::{compute, demands, mem_budget};
use fb_ci::strings::{Space as CiSpace, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapBuf, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_mcscf::ras;
use options::{CI, CasscfStart, ORBITAL_ENERGIES, ORBITALS, RDM1, RECORD, dim};
pub use rasscf::RasscfStep;
use record::{record, report, set_record};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::overlap::OverlapStep;
use crate::steps::scf::ScfStep;
use crate::steps::selection::Space;
use crate::steps::{Entry, StepKind};

/// The state-averaged DF-CASSCF (`[casscf]`), the run's method: `casscf`,
/// after the SCF, RHF or ROHF, an all-GPU step that reaches the other GPUs
/// through the [`EriManager`](fb_integrals::df_eri::EriManager) alone, under its lock and every GPU's:
///
/// 1. **The start**: the SCF's orbitals, or with `[casscf] start =
///    "input"` an earlier run's `casscf_orbitals.npy`, carried to this
///    geometry (with `earlier_input`, extrapolated over it and the runs
///    before it), and its `casscf_ci.npy` as the first CI's guess, put in
///    the active space's order (`[casscf] ncas`, `nelecas` and `active`,
///    PySCF's `sort_mo`, 0-based), as `[casci]` puts the SCF's;
/// 2. **the loop**, [`fb_mcscf::solve`]'s, at `[casscf] nroots`,
///    `weights` or `dynamic_weights_beta` (the weights set from the roots'
///    energies, [`fb_mcscf::dynamic_weights`]), `conv_tol`,
///    `conv_tol_grad` and `max_cycle`: the lowest
///    roots of spin S, `N_α − N_β = 2S` the molecule's, their weighted
///    energy made stationary in the orbitals and the CI; its stages are
///    the scopes of its `loop` (`integrals`, `ci`, `fock`, `step`,
///    `rotation`) in the run's table;
/// 3. **the canonical orbitals**
///    ([`fb_mcscf::solve::Tenants::canonicalize`]): the core and the virtuals
///    rotated to the eigenvectors of the state-averaged Fock F^I + F^A
///    within their spaces, F's diagonal the orbital energies, the active
///    orbitals as optimized, so the CI and the energy are unchanged.
///
/// Its energies are PySCF's `mcscf.CASSCF(...).density_fit()` over the
/// SCF's aux set (`docs/casscf.md`, "The bars"). `[eri] mode =
/// "conventional"` is refused: there is no conventional path.
///
/// | Exploit | Answer |
/// |---|---|
/// | Other steps beside it | declined: it reads the SCF and the manager, so it runs after both |
/// | Host compute beside its device work | declined: the host work is the CI-relaxed Hessian's H′ map, between its reads |
/// | Transfers beside compute | declined: what it moves is O(n_mo² n_act²) a macro iteration beside the manager's passes, which ring their own |
/// | More cards | the manager's passes span every GPU; the rest is the active space's or `n_mo²`, so gpu0 is the algorithm |
/// | Lower precision | declined: fp64 alone (`docs/casscf.md`, "The decisions") |
/// | An inner graph | the manager's |
#[derive(Clone, Copy)]
pub struct CasscfStep;

/// The CASSCF's solution: the canonical C and the CI vectors on gpu0, the
/// rest on the host.
pub struct CasscfOutput {
    space: Space,
    /// The canonical orbitals, `n_ao × n_ao`: core, active, virtual.
    c: DeviceBuf<f64>,
    /// Root r's CI vector at `[r dim, (r + 1) dim)`, the full layout.
    vectors: DeviceBuf<f64>,
    orbital_energies: HeapBuf<f64>,
    energies: HeapBuf<f64>,
    spin_squares: HeapBuf<f64>,
    weights: HeapBuf<f64>,
    /// Root k's γ at `k ncas²`, `ncas × ncas`.
    rdm1: HeapBuf<f64>,
    energy: f64,
    gradient_norm: f64,
    /// The macro iterations, the Hessian's products and the J/K calls.
    counts: (usize, usize, usize),
    sets: (StringSet, StringSet),
    /// The restricted space's spec, and its space and extended space over
    /// `sets`; `None` for a CAS.
    ras: Option<(ras::Spec, CiSpace, CiSpace)>,
    /// `[rasscf] hold_ras1`.
    hold_ras1: bool,
    /// The roots asked for, and where the loop starts: with
    /// `[casscf] earlier_input`, its directories, the later run's first.
    nroots: usize,
    start: CasscfStart,
    earlier: Vec<PathBuf>,
    /// ‖g‖ at the start, the first macro iteration's; `None` from a
    /// record that does not hold it.
    start_gradient_norm: Option<f64>,
    /// The first macro iteration's CI's iterations; `None` as above.
    start_ci_iterations: Option<usize>,
}

impl CasscfOutput {
    /// `Σ_r w_r E_r`, hartree.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.energy
    }

    /// Each root's total energy, hartree.
    #[must_use]
    pub fn energies(&self) -> &[f64] {
        &self.energies
    }

    /// Each root's ⟨S²⟩, S(S+1) within 1e-6.
    #[must_use]
    pub fn spin_squares(&self) -> &[f64] {
        &self.spin_squares
    }

    /// The weights solved at, equal ones `1 / nroots` exactly; with
    /// `dynamic_weights_beta` the final ones, the weight function of
    /// [`Self::energies`] within the loop's 1e-8.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// ‖g‖ at the solution, over the final CI.
    #[must_use]
    pub fn gradient_norm(&self) -> f64 {
        self.gradient_norm
    }

    /// The canonical orbital energies: the core's and the virtuals' F's
    /// eigenvalues, ascending within each, and F's diagonal over the
    /// active orbitals.
    #[must_use]
    pub fn orbital_energies(&self) -> &[f64] {
        &self.orbital_energies
    }

    /// ‖g‖ at the loop's start, its first macro iteration's: `None` from a
    /// loaded `casscf.json` written without it.
    #[must_use]
    pub fn start_gradient_norm(&self) -> Option<f64> {
        self.start_gradient_norm
    }

    /// The Davidson iterations of the first macro iteration's CI, which
    /// starts from the guess: `None` from a loaded `casscf.json` written
    /// without them.
    #[must_use]
    pub fn start_ci_iterations(&self) -> Option<usize> {
        self.start_ci_iterations
    }

    /// The macro iterations run, rejected ones included.
    #[must_use]
    pub fn macro_iterations(&self) -> usize {
        self.counts.0
    }

    /// The space's split of C's columns, `(n_core, n_act)`: core, then
    /// active, then the virtuals.
    #[must_use]
    pub fn split(&self) -> (usize, usize) {
        (self.space.n_core, self.space.n_act)
    }

    /// The α and the β strings the CI vectors are over.
    #[must_use]
    pub fn sets(&self) -> (&StringSet, &StringSet) {
        (&self.sets.0, &self.sets.1)
    }

    /// The restricted space the roots are over, `[rasscf]`'s; `None` for
    /// a CAS.
    #[must_use]
    pub fn ras(&self) -> Option<&ras::Spec> {
        self.ras.as_ref().map(|(spec, _, _)| spec)
    }

    /// A CI vector's length in the full layout: the space's dimension.
    fn dim(&self) -> usize {
        self.ras.as_ref().map_or_else(
            || self.sets.0.count() * self.sets.1.count(),
            |(_, space, _)| space.dimension(),
        )
    }
}

/// What a CASSCF step, `[casscf]` or `[rasscf]`, reads.
type CasscfReads = (EriStep, CoreHamiltonianStep, ScfStep, OverlapStep);

impl Step<MainBus> for CasscfStep {
    const NAME: &'static str = "casscf";
    type Output = CasscfOutput;
    type Reads = (EriStep, CoreHamiltonianStep, ScfStep, OverlapStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CasscfOutput> {
        &bus.casscf
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The larger of [`EriManager::active_space_least`](fb_integrals::df_eri::EriManager::active_space_least) at the space's
    /// `(n_mo, ncas)` and the pass of two densities over the core and the
    /// active space, F^I's and H's products'.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let space = shared.options::<Self>().space(&shared.config, &shared.dims);
        demands(shared, space, on);
    }

    /// Its scratch on gpu0 (the module's `layout`), the manager's lock and every
    /// GPU's, and the files' staging; in the `Output`, C and the CI
    /// vectors on gpu0, and the solution on the heap. The strings, the two
    /// sigmas' tables and the manager call's scratch are tenants of the
    /// scratch.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, past a 32-bit
    /// extent, and [`EriManager::active_space_fits`](fb_integrals::df_eri::EriManager::active_space_fits)'s, naming `[eri]
    /// mem_per_gpu`; `InvalidConfig` for the table's refusals and the
    /// loop's ([`fb_ci::sigma::SigmaSpans::new`],
    /// [`fb_mcscf::solve::Spans::new`]).
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasscfOutput> {
        let options = shared.options::<Self>();
        let space = options.space(&shared.config, &shared.dims)?;
        mem_budget::<Self>(
            shared,
            budget,
            (space, None, false),
            (options.nroots, options.start, options.earlier_input.clone()),
        )
    }

    /// The class doc's three stages.
    ///
    /// # Errors
    /// The start's read and its record's refusal (`options::carried`), the
    /// loop's (`MaxIterationsExceeded` past `max_cycle`, and the first
    /// error of its integrals, CI, Fock, Hessians, step or rotation), the
    /// canonicalization's, or a copy's failure.
    fn compute(
        out: &mut CasscfOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let options = view.shared().options::<Self>();
        let run = (&options.weights[..], &options.options()?);
        compute(out, view, held, scratch, (run, (ORBITALS, CI)))
    }

    fn load(
        out: &mut CasscfOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CasscfOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `casscf.json`, the canonical orbitals and their energies, the CI
/// vectors and the roots' 1-RDMs (the module doc's "Its files").
impl Entry for CasscfStep {
    type Options = options::CasscfTable;
    const KIND: StepKind = StepKind::Energy;

    fn files(config: &Config, dims: &Dims) -> Vec<File<CasscfOutput>> {
        let table = config.options::<Self>();
        let (n, r) = (dims.n_ao, table.nroots);
        let space = table.space(config, dims).ok();
        let a = space.as_ref().map_or(0, |s| s.n_act);
        let length = space.as_ref().and_then(|s| dim(s, None).ok()).unwrap_or(0);
        let energies: HostArray<CasscfOutput> =
            (|out| &out.orbital_energies, |out| &mut out.orbital_energies);
        let rdm1: HostArray<CasscfOutput> = (|out| &out.rdm1, |out| &mut out.rdm1);
        Vec::from([
            File::record(RECORD, record, set_record::<Self>),
            File::device(
                ORBITALS,
                Vec::from([n, n]),
                |out| std::slice::from_ref(&out.c),
                |out| std::slice::from_mut(&mut out.c),
            ),
            File::host(ORBITAL_ENERGIES, Vec::from([n]), false, energies),
            File::device(
                CI,
                Vec::from([length, r]),
                |out| std::slice::from_ref(&out.vectors),
                |out| std::slice::from_mut(&mut out.vectors),
            ),
            File::host(RDM1, Vec::from([r, a, a]), true, rdm1),
        ])
    }

    fn lines(out: &CasscfOutput, _: &Shared) -> Vec<String> {
        report(out)
    }
}
