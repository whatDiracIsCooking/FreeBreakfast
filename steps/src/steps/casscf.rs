//! The `casscf` step (`docs/casscf.md`, "The loop", "Where it runs and
//! what it holds"): the state-averaged DF-CASSCF from the SCF's orbitals,
//! over the SCF's fitted ERI. The port of `cpp-final:src/pipeline/casscf`
//! over density fitting, by index alone (no AVAS, no Molden), its loop
//! [`fb_mcscf::solve`]'s. This module is private, so rustdoc publishes no
//! page for this header; the spec is on [`CasscfStep`]'s page.
//!
//! **Its files** (`docs/step_files.md`, "Files"), written at the step's
//! end by default and read in place of the work by its load:
//! `casscf.json`, the space, the weighted energy, each root's energy and
//! ⟨S²⟩, the weights, ‖g‖ and the loop's counts; `casscf_orbitals.npy`,
//! the canonical C, `n_ao × n_ao`; `casscf_orbital_energies.npy`, F's
//! diagonal over it; `casscf_ci.npy`, the roots' CI vectors, `dim ×
//! nroots`; and `casscf_rdm1.npy`, each root's 1-RDM, `nroots × ncas ×
//! ncas`. The orbitals and the CI are a later run's start (`[casscf]
//! start = "input"`).

pub mod options;
mod tenants;

use fb_ci::sigma::Sigma;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapSlab, Kind, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::EriManager;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::scf::ScfStep;
use crate::steps::selection::Space;
use crate::steps::{Entry, GPU0, StepKind, aux_basis, lock_eri_and_every_gpu, read_file};
use options::{CI, ORBITAL_ENERGIES, ORBITALS, RDM1, RECORD, dim, record, report, set_record};
use tenants::layout;

/// The state-averaged DF-CASSCF (`[casscf]`), the run's method: `casscf`,
/// after the SCF, RHF or ROHF, an all-GPU step that reaches the other GPUs
/// through the [`EriManager`] alone, under its lock and every GPU's:
///
/// 1. **The start**: the SCF's orbitals, or with `[casscf] start =
///    "input"` an earlier run's `casscf_orbitals.npy` and its
///    `casscf_ci.npy` as the first CI's guess, put in the active space's
///    order (`[casscf] ncas`, `nelecas` and `active`, PySCF's `sort_mo`,
///    0-based), as `[casci]` puts the SCF's;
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
/// rest on the host; the CI's tables and the manager call's scratch on
/// gpu0, which only a `Budget` makes, held for the body.
pub struct CasscfOutput {
    space: Space,
    /// The canonical orbitals, `n_ao × n_ao`: core, active, virtual.
    c: DeviceBuf<f64>,
    /// Root r's CI vector at `[r dim, (r + 1) dim)`, the full layout.
    vectors: DeviceBuf<f64>,
    orbital_energies: HeapSlab<f64>,
    energies: HeapSlab<f64>,
    spin_squares: HeapSlab<f64>,
    weights: HeapSlab<f64>,
    /// Root k's γ at `k ncas²`, `ncas × ncas`.
    rdm1: HeapSlab<f64>,
    energy: f64,
    gradient_norm: f64,
    /// The macro iterations, the Hessian's products and the J/K passes.
    counts: (usize, usize, usize),
    sets: (StringSet, StringSet),
    /// The α strings' device copy, and the β's where `N_α ≠ N_β`.
    strings: (DeviceStringSet, Option<DeviceStringSet>),
    /// The sigma of each iteration's H₀, and the response's of H′.
    sigmas: (Sigma, Sigma),
    /// [`EriManager::active_space`]'s scratch, which it takes as a buffer.
    work: DeviceBuf<u8>,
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

    /// The macro iterations run, rejected ones included.
    #[must_use]
    pub fn macro_iterations(&self) -> usize {
        self.counts.0
    }
}

impl Step<MainBus> for CasscfStep {
    const NAME: &'static str = "casscf";
    type Output = CasscfOutput;
    type Reads = (EriStep, CoreHamiltonianStep, ScfStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CasscfOutput> {
        &bus.casscf
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The larger of [`EriManager::active_space_least`] at the space's
    /// `(n_mo, ncas)` and the pass of two densities over the core and the
    /// active space, F^I's and H's products'.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let space = shared.options::<Self>().space(&shared.config, &shared.dims);
        if let (Ok(space), Some(_)) = (space, &shared.aux) {
            let (eri, d, n) = (
                shared.options::<EriStep>(),
                &shared.dims.eri,
                shared.dims.n_ao,
            );
            let integrals = EriManager::active_space_least(d, (n, space.n_act), eri.ring);
            let occupied = Some(space.n_core + space.n_act);
            let pass = EriManager::jk_least(d, (occupied, 1), (2, eri.ring));
            on.bytes(EriStep, integrals.0.max(pass.0), integrals.1.max(pass.1));
        }
    }

    /// Its scratch on gpu0 (the module's `layout`), the manager's lock and every
    /// GPU's, and the files' staging; in the `Output`, C and the CI
    /// vectors, the strings, the two sigmas' tables and the manager call's
    /// scratch on gpu0, and the solution on the heap.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, past a 32-bit
    /// extent, and [`EriManager::active_space_fits`]'s, naming `[eri]
    /// mem_per_gpu`; `InvalidConfig` for the table's refusals and the
    /// loop's ([`Sigma::new`], [`fb_mcscf::solve::Spans::new`]).
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasscfOutput> {
        if shared.config.conventional() {
            return Err(Error::unsupported(
                "[eri] mode = \"conventional\": the casscf step is density-fitted alone, over the \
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
                "casscf: {n} AOs and {q} aux functions over {a} active orbitals pass a 32-bit \
                 extent"
            )));
        }
        let eri = shared.options::<EriStep>();
        EriManager::active_space_fits(&dims.eri, (n, a), eri.ring, eri.mem_per_gpu)?;
        let (na, nb) = space.electrons;
        let sets = (StringSet::new(a, na)?, StringSet::new(a, nb)?);
        let strings = (
            DeviceStringSet::new(budget, GPU0, &sets.0),
            (na != nb).then(|| DeviceStringSet::new(budget, GPU0, &sets.1)),
        );
        let sigma = || Sigma::new(budget, GPU0, &sets.0, &sets.1);
        let sigmas = (sigma()?, sigma()?);
        let out = CasscfOutput {
            c: budget.device(GPU0, n * n),
            vectors: budget.device(GPU0, dim(&space)? * r),
            work: budget.device(GPU0, EriManager::active_space_scratch(&dims.eri, (n, a))),
            space,
            orbital_energies: budget.heap(n),
            energies: budget.heap(r),
            spin_squares: budget.heap(r),
            weights: budget.heap(r),
            rdm1: budget.heap(r * a * a),
            energy: 0.0,
            gradient_norm: 0.0,
            counts: (0, 0, 0),
            sets,
            strings,
            sigmas,
        };
        let l = layout(shared, &out, |k| shared.syevd_lwork(budget, k))?;
        budget.scratch(GPU0, Kind::Device, l.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, l.pinned.bytes());
        files::declare_staging::<Self>(shared, budget);
        lock_eri_and_every_gpu(budget);
        Ok(out)
    }

    /// The class doc's three stages.
    ///
    /// # Errors
    /// The start's read, the loop's (`MaxIterationsExceeded` past
    /// `max_cycle`, and the first error of its integrals, CI, Fock,
    /// Hessians, step or rotation), the canonicalization's, or a copy's
    /// failure.
    fn compute(
        out: &mut CasscfOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let options = shared.options::<Self>();
        let n = shared.dims.n_ao;
        let (scf, h) = (view.read(ScfStep), view.read(CoreHamiltonianStep));
        let eri = view.read(EriStep);
        let manager = eri.fitted()?;
        let l = layout(shared, out, |k| held.gpu(GPU0).syevd_lwork(k))?;
        let block = dim(&out.space)? * options.nroots;

        // The start in the space's order, and the strings.
        let mut guess = None;
        {
            let stream = held.gpu(GPU0).stream();
            match l.start {
                None => out.space.rotate(stream, n, scf.c_device(), &mut out.c)?,
                Some(s) => {
                    let mut h_c = scratch.pinned(GPU0, s.h_c);
                    read_file::<Self>(shared, ORBITALS, &[n, n], &mut h_c)?;
                    let mut c = scratch.device(GPU0, s.c);
                    // Each copy is dropped: its host end is a tenant of the
                    // lease, and what reads it is on the same stream.
                    drop(stream.upload(&mut c, h_c)?);
                    out.space.rotate(stream, n, &c, &mut out.c)?;
                    let mut h_ci = scratch.pinned(GPU0, s.h_ci);
                    let shape = [block / options.nroots, options.nroots];
                    read_file::<Self>(shared, CI, &shape, &mut h_ci)?;
                    let mut ci = scratch.device(GPU0, s.ci);
                    drop(stream.upload(&mut ci, h_ci)?);
                    guess = Some(ci);
                }
            }
            let (alpha, beta) = &mut out.strings;
            drop(alpha.upload(stream, &out.sets.0, scratch.pinned(GPU0, l.h_strings.0))?);
            if let Some(beta) = beta {
                drop(beta.upload(stream, &out.sets.1, scratch.pinned(GPU0, l.h_strings.1))?);
            }
        }

        let mut tenants = l.body.carve(scratch);
        let looped = scope!(info, "loop");
        let (alpha, beta) = (&out.strings.0, out.strings.1.as_ref());
        let (sigma, response) = &mut out.sigmas;
        let solution = tenants.solve(
            manager,
            (&shared.dims.eri, &shared.basis),
            held,
            (part(h.h(), 0, n * n), shared.e_nuc, &mut out.work),
            (sigma, response),
            (alpha, beta.unwrap_or(alpha)),
            (&options.weights, &options.options()?),
            guess.as_ref().map(|g| part(g, 0, block)),
            (&mut out.c, &mut out.vectors),
        )?;
        drop(looped);
        let canonical = scope!(info, "canonicalization");
        tenants.canonicalize(held, &mut out.c, &mut out.orbital_energies)?;
        drop(canonical);

        out.energies.copy_from_slice(&solution.roots.energies);
        out.spin_squares
            .copy_from_slice(&solution.roots.spin_squares);
        out.weights.copy_from_slice(&solution.weights);
        out.rdm1.copy_from_slice(&solution.root_gammas);
        (out.energy, out.gradient_norm) = (solution.energy, solution.gradient_norm);
        let records = &solution.iterations;
        out.counts = (
            records.len(),
            records.iter().map(|i| i.hessian_products).sum(),
            records.iter().map(|i| i.jk_passes).sum(),
        );
        for line in report(out) {
            log::info!("{line}");
        }
        Ok(())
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
        scratch: &Lease<'_>,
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
        let table = config.options::<CasscfStep>();
        let (n, r) = (dims.n_ao, table.nroots);
        let space = table.space(config, dims).ok();
        let a = space.as_ref().map_or(0, |s| s.n_act);
        let length = space.as_ref().and_then(|s| dim(s).ok()).unwrap_or(0);
        let energies: HostArray<CasscfOutput> =
            (|out| &out.orbital_energies, |out| &mut out.orbital_energies);
        let rdm1: HostArray<CasscfOutput> = (|out| &out.rdm1, |out| &mut out.rdm1);
        Vec::from([
            File::record(RECORD, record, set_record),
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
