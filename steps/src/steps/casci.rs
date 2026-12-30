//! The `casci` step (`docs/casscf.md`, "The energy at fixed orbitals",
//! "Where it runs and what it holds"): the lowest roots of the molecule's
//! spin of an active space of the SCF's orbitals, over the SCF's fitted
//! ERI. The port of `cpp-final:src/pipeline/casci` over density fitting,
//! by index alone (no AVAS, no Molden). This module is private, so rustdoc
//! publishes no page for this header; the spec is on [`CasciStep`]'s page.
//!
//! **Its files** (`docs/step_files.md`, "Files"), written at the step's
//! end by default and read in place of the work by its load:
//! `casci.json`, the space, E_core and each root's energy, ⟨S²⟩ and
//! natural occupations, and the Davidson's iterations; and
//! `casci_rdm1.npy`, each root's 1-RDM, `nroots × ncas × ncas`. The CI
//! vectors are in no file.
//!
//! **`[rasci]`** ([`RasciStep`], `rasci`) is the same body over a
//! restricted space (`docs/rasscf.md`, "Config"): its table names the
//! space by `ras`, `min_holes`, `max_holes` and `max_electrons` in `ncas`'s place, the
//! step's `mem_budget` and `compute` are this module's over the
//! [`fb_mcscf::ras::Spec`], and it writes `rasci.json` and
//! `rasci_rdm1.npy`, `casci`'s two files with the spec beside the space.

pub(crate) mod body;
mod dipoles;
pub mod options;
pub mod rasci;

use fb_ci::strings::{Space as CiSpace, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapBuf, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::ras;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::scf::ScfStep;
use crate::steps::selection::Space;
use crate::steps::{Entry, StepKind};
pub use options::KeepReference;
use options::{CasciStart, RDM1, RECORD, record, report, set_record};
pub use rasci::RasciStep;

/// The CASCI (`[casci]`), the run's method, after the SCF, RHF or ROHF.
///
/// It is `casci`, after the SCF, RHF or ROHF, an all-GPU step that reaches
/// the other GPUs through the
/// [`EriManager`](fb_integrals::df_eri::EriManager) alone, under its lock and
/// every GPU's. At the SCF's orbitals, or with `[casci] start = "input"` a
/// `[casscf]` run's written `casscf_orbitals.npy`
/// ([`CasciStart`](options::CasciStart)), put in the active space's order
/// (`[casci] ncas`, `nelecas` and `active`, PySCF's `sort_mo`, 0-based):
///
/// 1. E_core, h_eff and (tu|vw) by [`EriManager::active_space`](fb_integrals::df_eri::EriManager::active_space), the SCF's
///    fit, on gpu0, read on the host once, the CI's first turn;
/// 2. the lowest `[casci] nroots` roots of spin S, `N_α − N_β = 2S` the
///    molecule's, by [`fb_ci::solver`]'s Davidson over the sigma on gpu0
///    in fp64, at a relative residual of 1e-12 and at most 100 iterations;
/// 3. each root's spin-summed 1-RDM γ ([`Sigma::rdm1`](fb_ci::sigma::Sigma::rdm1)), and its natural
///    occupations, γ's eigenvalues by one `syevd` a root on gpu0,
///    descending, read with γ after the step's last enqueue.
///
/// Its energies are PySCF's `mcscf.CASCI` over the SCF's density fit
/// (`docs/casscf.md`, "The bars"). `[eri] mode = "conventional"` is
/// refused: there is no conventional path.
///
/// | Exploit | Answer |
/// |---|---|
/// | Other steps beside it | declined: it reads the SCF and the manager, so it runs after both |
/// | Host compute beside its device work | declined: the host work is the sigma's table, between the integrals' read and the first product |
/// | Transfers beside compute | declined: what it moves is O(n_act⁴) beside the manager's passes, which ring their own |
/// | More cards | the manager's passes span every GPU; the CI's size is the active space's, so gpu0 is the algorithm |
/// | Lower precision | declined: fp64 alone (`docs/casscf.md`, "The decisions") |
/// | An inner graph | the manager's |
#[derive(Clone, Copy)]
pub struct CasciStep;

/// The CASCI's roots, ascending in energy, on the host; on gpu0 its C and
/// CI vectors only where a reader asked them kept ([`KeepReference`]).
pub struct CasciOutput {
    space: Space,
    core_energy: f64,
    energies: HeapBuf<f64>,
    spin_squares: HeapBuf<f64>,
    /// Root k's γ at `k ncas²`, `ncas × ncas`.
    rdm1: HeapBuf<f64>,
    /// Root k's natural occupations at `k ncas`, descending.
    occupations: HeapBuf<f64>,
    iterations: usize,
    sets: (StringSet, StringSet),
    /// The restricted space's spec, and its space and extended space over
    /// `sets`; `None` for a CAS.
    ras: Option<(ras::Spec, CiSpace, CiSpace)>,
    /// The roots asked for, and whether C is the input's.
    nroots: usize,
    start: CasciStart,
    /// C in the space's order, `n_ao × n_ao`, and the roots' CI vectors,
    /// root r at `[r dim, (r + 1) dim)` in the full layout, where kept.
    kept: Option<(DeviceBuf<f64>, DeviceBuf<f64>)>,
    /// `[rasci] transition_dipoles`'.
    dipoles: Option<dipoles::Dipoles>,
}

impl CasciOutput {
    /// Each root's total energy, hartree: E_core, nuclear repulsion
    /// included, and the active space's.
    #[must_use]
    pub fn energies(&self) -> &[f64] {
        &self.energies
    }

    /// Each root's ⟨S²⟩, S(S+1) within 1e-6.
    #[must_use]
    pub fn spin_squares(&self) -> &[f64] {
        &self.spin_squares
    }

    /// Each root's spin-summed 1-RDM over the active orbitals, `ncas ×
    /// ncas`, root k's at `k ncas²`: PySCF's `make_rdm1`.
    #[must_use]
    pub fn rdm1(&self) -> &[f64] {
        &self.rdm1
    }

    /// Root `k`'s natural occupations, γ's eigenvalues, descending.
    #[must_use]
    pub fn natural_occupations(&self, k: usize) -> &[f64] {
        let a = self.space.n_act;
        &self.occupations[k * a..(k + 1) * a]
    }

    /// The space's split of the orbitals' columns, `(n_core, n_act)`:
    /// core, then active, then the virtuals.
    #[must_use]
    pub fn split(&self) -> (usize, usize) {
        (self.space.n_core, self.space.n_act)
    }

    /// The α and the β strings the roots are over.
    #[must_use]
    pub fn sets(&self) -> (&StringSet, &StringSet) {
        (&self.sets.0, &self.sets.1)
    }

    /// The restricted space the roots are over, `[rasci]`'s; `None` for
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

    /// The orbitals the roots are over, `n_ao × n_ao` in the space's
    /// order (core, active, virtual), where a reader asked them kept.
    pub(crate) fn c(&self) -> Option<&DeviceBuf<f64>> {
        self.kept.as_ref().map(|k| &k.0)
    }

    /// Root r's CI vector at `[r dim, (r + 1) dim)`, the full layout, where
    /// a reader asked them kept.
    pub(crate) fn vectors(&self) -> Option<&DeviceBuf<f64>> {
        self.kept.as_ref().map(|k| &k.1)
    }

    /// The roots' indices.
    fn roots(&self) -> std::ops::Range<usize> {
        0..self.energies.len()
    }
}

impl Step<MainBus> for CasciStep {
    const NAME: &'static str = "casci";
    type Output = CasciOutput;
    type Reads = (EriStep, CoreHamiltonianStep, ScfStep);
    type Request = KeepReference;

    fn slot(bus: &MainBus) -> &Slot<CasciOutput> {
        &bus.casci
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// [`EriManager::active_space_least`](fb_integrals::df_eri::EriManager::active_space_least) at the space's `(n_mo, ncas)`.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let space = shared.options::<Self>().space(&shared.config, &shared.dims);
        body::demands(shared, space.map(|s| s.n_act), on);
    }

    /// Its scratch on gpu0 (the module's `layout`): the strings, the
    /// sigma's table, the manager call's and the body's; the manager's lock
    /// and every GPU's; in the `Output`, the roots on the heap, and on gpu0 C and the
    /// CI vectors where a reader asked them kept ([`KeepReference`]).
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, past a 32-bit
    /// extent, and [`EriManager::active_space_fits`](fb_integrals::df_eri::EriManager::active_space_fits)'s, naming `[eri]
    /// mem_per_gpu`; `InvalidConfig` for the table's refusals and the
    /// CI's ([`fb_ci::sigma::SigmaSpans::new`], [`fb_ci::solver::Solver::new`]).
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasciOutput> {
        let options = shared.options::<Self>();
        let space = options.space(&shared.config, &shared.dims);
        let keep = budget.request::<KeepReference>().0;
        body::mem_budget::<Self>(
            shared,
            budget,
            (space?, None),
            (options.nroots, options.start),
            (keep, false),
        )
    }

    /// The class doc's three stages, the orbitals put in the space's order
    /// here and the rest [`fb_mcscf::casci`]'s.
    ///
    /// # Errors
    /// The manager's call's, the solver's (`MaxIterationsExceeded`, a root
    /// of the wrong spin), a copy's or a launch's failure; `Numerical` for
    /// a `syevd` flag.
    fn compute(
        out: &mut CasciOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        body::compute(out, view, held, scratch)
    }

    fn load(
        out: &mut CasciOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CasciOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `casci.json` and `casci_rdm1.npy` (the module doc's "Its files").
impl Entry for CasciStep {
    type Options = options::CasciTable;
    const KIND: StepKind = StepKind::Energy;

    fn files(config: &Config, _: &Dims) -> Vec<File<CasciOutput>> {
        let table = config.options::<CasciStep>();
        let (a, r) = (table.ncas.unwrap_or(0), table.nroots);
        let rdm1: HostArray<CasciOutput> = (|out| &out.rdm1, |out| &mut out.rdm1);
        Vec::from([
            File::record(RECORD, record, set_record::<Self>),
            File::host(RDM1, Vec::from([r, a, a]), true, rdm1),
        ])
    }

    fn lines(out: &CasciOutput, _: &Shared) -> Vec<String> {
        report(out)
    }
}
