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
//! `casci_rdm1.npy`, each root's 1-RDM, `nroots × ncas × ncas`.

pub mod options;

use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapSlab, Kind, Layout, Lease, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::EriManager;
use fb_mcscf::casci;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::casscf::options::ORBITALS;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::scf::ScfStep;
use crate::steps::selection::Space;
use crate::steps::{Entry, GPU0, StepKind, aux_basis, lock_eri_and_every_gpu, read_file};
use fb_ci::strings::StringSpans;
pub use options::KeepReference;
use options::{CasciStart, RDM1, RECORD, record, report, set_record};

/// The CASCI (`[casci]`), the run's method: `casci`, after the SCF, RHF or
/// ROHF, an all-GPU step that reaches the other GPUs through the
/// [`EriManager`] alone, under its lock and every GPU's. At the SCF's
/// orbitals, or with `[casci] start = "input"` a `[casscf]` run's written
/// `casscf_orbitals.npy` ([`CasciStart`](options::CasciStart)), put in the
/// active space's order (`[casci] ncas`, `nelecas` and `active`, PySCF's
/// `sort_mo`, 0-based):
///
/// 1. E_core, h_eff and (tu|vw) by [`EriManager::active_space`], the SCF's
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
    energies: HeapSlab<f64>,
    spin_squares: HeapSlab<f64>,
    /// Root k's γ at `k ncas²`, `ncas × ncas`.
    rdm1: HeapSlab<f64>,
    /// Root k's natural occupations at `k ncas`, descending.
    occupations: HeapSlab<f64>,
    iterations: usize,
    sets: (StringSet, StringSet),
    /// C in the space's order, `n_ao × n_ao`, and the roots' CI vectors,
    /// root r at `[r dim, (r + 1) dim)` in the full layout, where kept.
    kept: Option<(DeviceBuf<f64>, DeviceBuf<f64>)>,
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

    /// [`EriManager::active_space_least`] at the space's `(n_mo, ncas)`.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let space = shared.options::<Self>().space(&shared.config, &shared.dims);
        if let (Ok(space), Some(_)) = (space, &shared.aux) {
            let (eri, n) = (shared.options::<EriStep>(), shared.dims.n_ao);
            let (device, pinned) =
                EriManager::active_space_least(&shared.dims.eri, (n, space.n_act), eri.ring);
            on.bytes(EriStep, device, pinned);
        }
    }

    /// Its scratch on gpu0 (the module's `layout`): the strings, the
    /// sigma's table, the manager call's and the body's; the manager's lock
    /// and every GPU's; in the `Output`, the roots on the heap, and on gpu0 C and the
    /// CI vectors where a reader asked them kept ([`KeepReference`]).
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, past a 32-bit
    /// extent, and [`EriManager::active_space_fits`]'s, naming `[eri]
    /// mem_per_gpu`; `InvalidConfig` for the table's refusals and the
    /// CI's ([`SigmaSpans::new`], [`fb_ci::solver::Solver::new`]).
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasciOutput> {
        if shared.config.conventional() {
            return Err(Error::unsupported(
                "[eri] mode = \"conventional\": the casci step is density-fitted alone, over the \
                 SCF's fitted EriManager; remove the key",
            ));
        }
        aux_basis::<Self>(shared)?;
        let (options, dims) = (shared.options::<Self>(), &shared.dims);
        let space = options.space(&shared.config, dims)?;
        let (n, q, a, r) = (dims.n_ao, dims.eri.n_aux, space.n_act, options.nroots);
        let fits = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
        if !(fits(n.checked_mul(n)) && fits(q.checked_mul(n).and_then(|x| x.checked_mul(a)))) {
            return Err(Error::unsupported(format!(
                "casci: {n} AOs and {q} aux functions over {a} active orbitals pass a 32-bit extent"
            )));
        }
        let eri = shared.options::<EriStep>();
        EriManager::active_space_fits(&dims.eri, (n, a), eri.ring, eri.mem_per_gpu)?;
        let (na, nb) = space.electrons;
        let sets = (StringSet::new(a, na)?, StringSet::new(a, nb)?);
        let out = CasciOutput {
            space,
            core_energy: 0.0,
            energies: budget.heap(r),
            spin_squares: budget.heap(r),
            rdm1: budget.heap(r * a * a),
            occupations: budget.heap(r * a),
            iterations: 0,
            kept: budget.request::<KeepReference>().0.then(|| {
                let dim = sets.0.count() * sets.1.count();
                (budget.device(GPU0, n * n), budget.device(GPU0, dim * r))
            }),
            sets,
        };
        let l = layout(shared, &out, |k| shared.syevd_lwork(budget, k))?;
        budget.scratch(GPU0, Kind::Device, l.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, l.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        Ok(out)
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
        let shared = view.shared();
        let n = shared.dims.n_ao;
        let (scf, h) = (view.read(ScfStep), view.read(CoreHamiltonianStep));
        let eri = view.read(EriStep);
        let manager = eri.fitted()?;
        let l = layout(shared, out, |k| held.gpu(GPU0).syevd_lwork(k))?;

        // The orbitals in the space's order, and the strings.
        let mut c = scratch.device(GPU0, l.c);
        let strings = {
            let stream = held.gpu(GPU0).stream();
            match l.start {
                None => out.space.rotate(stream, n, scf.c_device(), &mut c)?,
                Some((on, staged)) => {
                    let mut h_c = scratch.pinned(GPU0, staged);
                    read_file::<Self>(shared, ORBITALS, &[n, n], &mut h_c)?;
                    let mut start = scratch.device(GPU0, on);
                    // Dropped: its host end is a tenant of the lease, and
                    // what reads the copy is on the same stream.
                    drop(stream.upload(&mut start, h_c)?);
                    out.space.rotate(stream, n, &start, &mut c)?;
                }
            }
            l.strings.carve(stream, &out.sets, scratch)?
        };
        let (alpha, beta) = (&strings.0, strings.1.as_ref());
        let mut sigma = l.sigma.carve(scratch, GPU0);
        let mut body = l.body.carve(scratch);
        let (core_energy, roots) = body.solve(
            manager,
            (&shared.dims.eri, &shared.basis),
            held,
            (part(h.h(), 0, n * n), part(&c, 0, n * n), shared.e_nuc),
            &mut sigma,
            (alpha, beta.unwrap_or(alpha)),
            (&mut out.rdm1, &mut out.occupations),
        )?;
        if let Some((kept_c, kept_vectors)) = out.kept.as_mut() {
            let stream = held.gpu(GPU0).stream();
            stream.copy_device(kept_c, &part(&c, 0, n * n))?;
            stream.copy_device(kept_vectors, &body.vectors())?;
        }
        out.core_energy = core_energy;
        out.energies.copy_from_slice(&roots.energies);
        out.spin_squares.copy_from_slice(&roots.spin_squares);
        out.iterations = roots.iterations;
        for line in report(out) {
            log::info!("{line}");
        }
        Ok(())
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

/// The step's scratch on gpu0: the ordered C, with `start = "input"` the
/// file's orbitals, the strings, the sigma's table, then the body's
/// ([`fb_mcscf::casci::Spans`], the manager call's among them); pinned,
/// the file's host end, the strings' staging, then the body's.
struct Tenants {
    device: Layout,
    pinned: Layout,
    c: Span<f64>,
    start: Option<(Span<f64>, Span<f64>)>,
    strings: StringSpans,
    sigma: SigmaSpans,
    body: casci::Spans,
}

/// [`Tenants`] over `out`'s space; `lwork` is syevd's work at an order on
/// gpu0.
///
/// # Errors
/// The sigma's and the solver's refusals; `lwork`'s.
fn layout(
    shared: &Shared,
    out: &CasciOutput,
    lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Tenants> {
    let (dims, space) = (&shared.dims, &out.space);
    let (n, r) = (dims.n_ao, shared.options::<CasciStep>().nroots);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let c = device.span(n * n);
    let start = (shared.options::<CasciStep>().start == CasciStart::Input)
        .then(|| (device.span(n * n), pinned.span(n * n)));
    let (na, nb) = space.electrons;
    let strings = StringSpans::new(&mut device, &mut pinned, &out.sets, na != nb);
    let sigma = SigmaSpans::new(&mut device, &out.sets.0, &out.sets.1)?;
    let body = casci::Spans::new(
        &mut device,
        &mut pinned,
        &dims.eri,
        (&sigma, &out.sets.0, &out.sets.1),
        (n, space.n_core, space.n_act),
        r,
        lwork,
    )?;
    Ok(Tenants {
        device,
        pinned,
        c,
        start,
        strings,
        sigma,
        body,
    })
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
            File::record(RECORD, record, set_record),
            File::host(RDM1, Vec::from([r, a, a]), true, rdm1),
        ])
    }

    fn lines(out: &CasciOutput, _: &Shared) -> Vec<String> {
        report(out)
    }
}
