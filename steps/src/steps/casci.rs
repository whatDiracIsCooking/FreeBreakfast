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
mod tenants;

use fb_ci::sigma::{Layout as CiLayout, Sigma};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, HeapSlab, Kind, Lease};
use fb_core_gpu::device::{part, part_mut, split_at_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File, HostArray};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::scf::ScfStep;
use crate::steps::selection::Space;
use crate::steps::{Entry, GPU0, StepKind, aux_basis, lock_eri_and_every_gpu};
use options::{RDM1, RECORD, record, report, set_record};
use tenants::Tenants;

/// The CI's relative residual tolerance: its floor, at which a CASCI's one
/// solve is made (`docs/casscf.md`, "The loop").
const CI_TOLERANCE: f64 = 1e-12;
/// The CI's most Davidson iterations, the C++ tree's.
const CI_ITERATIONS: usize = 100;

/// The CASCI (`[casci]`), the run's method: `casci`, after the SCF, RHF or
/// ROHF, an all-GPU step that reaches the other GPUs through the
/// [`EriManager`] alone, under its lock and every GPU's. At the SCF's
/// orbitals put in the active space's order (`[casci] ncas`, `nelecas`
/// and `active`, PySCF's `sort_mo`, 0-based):
///
/// 1. E_core, h_eff and (tu|vw) by [`EriManager::active_space`], the SCF's
///    fit, on gpu0, read on the host once, the CI's first turn;
/// 2. the lowest `[casci] nroots` roots of spin S, `N_α − N_β = 2S` the
///    molecule's, by [`fb_ci::solver`]'s Davidson over the sigma on gpu0
///    in fp64, at a relative residual of 1e-12 and at most 100 iterations;
/// 3. each root's spin-summed 1-RDM γ ([`Sigma::rdm1`]), and its natural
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

/// The CASCI's roots, ascending in energy, on the host; the CI's tables on
/// gpu0, which only a `Budget` makes, held for the body.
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
    /// The α strings' device copy, and the β's where `N_α ≠ N_β`.
    strings: (DeviceStringSet, Option<DeviceStringSet>),
    sigma: Sigma,
    /// [`EriManager::active_space`]'s scratch, which it takes as a buffer.
    work: DeviceBuf<u8>,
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

    /// The roots' indices.
    fn roots(&self) -> std::ops::Range<usize> {
        0..self.energies.len()
    }
}

impl Step<MainBus> for CasciStep {
    const NAME: &'static str = "casci";
    type Output = CasciOutput;
    type Reads = (EriStep, CoreHamiltonianStep, ScfStep);
    type Request = ();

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

    /// Its scratch on gpu0 (the module's `Tenants`), the manager's lock and every
    /// GPU's; in the `Output`, the strings, the sigma's table and the
    /// manager call's scratch on gpu0, and the roots on the heap.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, past a 32-bit
    /// extent, and [`EriManager::active_space_fits`]'s, naming `[eri]
    /// mem_per_gpu`; `InvalidConfig` for the table's refusals and the
    /// CI's ([`Sigma::new`], [`fb_ci::solver::Solver::new`]).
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
        let strings = (
            DeviceStringSet::new(budget, GPU0, &sets.0),
            (na != nb).then(|| DeviceStringSet::new(budget, GPU0, &sets.1)),
        );
        let out = CasciOutput {
            sigma: Sigma::new(budget, GPU0, &sets.0, &sets.1)?,
            work: budget.device(GPU0, EriManager::active_space_scratch(&dims.eri, (n, a))),
            space,
            core_energy: 0.0,
            energies: budget.heap(r),
            spin_squares: budget.heap(r),
            rdm1: budget.heap(r * a * a),
            occupations: budget.heap(r * a),
            iterations: 0,
            sets,
            strings,
        };
        let t = Tenants::new((n, q), (n, a, r), &out, |k| shared.syevd_lwork(budget, k))?;
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        Ok(out)
    }

    /// The class doc's three stages.
    ///
    /// # Errors
    /// The manager's call's, the solver's (`MaxIterationsExceeded`, a root
    /// of the wrong spin), a copy's or a launch's failure; `Numerical` for
    /// a `syevd` flag.
    #[allow(clippy::too_many_lines, reason = "the three stages, in order")]
    fn compute(
        out: &mut CasciOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let (n, q, r) = (dims.n_ao, dims.eri.n_aux, shared.options::<Self>().nroots);
        let (nc, a) = (out.space.n_core, out.space.n_act);
        let dim = out.sigma.dim(CiLayout::Full);
        let (scf, h) = (view.read(ScfStep), view.read(CoreHamiltonianStep));
        let eri = view.read(EriStep);
        let manager = eri.fitted()?;
        let t = Tenants::new((n, q), (n, a, r), out, |k| held.gpu(GPU0).syevd_lwork(k))?;

        // The orbitals in the space's order, the strings, the integrals.
        let mut c = scratch.device(GPU0, t.c);
        {
            let stream = held.gpu(GPU0).stream();
            out.space.rotate(stream, n, scf.c_device(), &mut c)?;
            let (alpha, beta) = &mut out.strings;
            drop(alpha.upload(stream, &out.sets.0, scratch.pinned(GPU0, t.h_strings.0))?);
            if let Some(beta) = beta {
                drop(beta.upload(stream, &out.sets.1, scratch.pinned(GPU0, t.h_strings.1))?);
            }
        }
        let mut integrals = scratch.device(GPU0, t.integrals);
        let (mut ppaa, mut papa) = (scratch.device(GPU0, t.ppaa), scratch.device(GPU0, t.papa));
        let mut slab = scratch.pinned(GPU0, t.slab);
        {
            let (h_eff, eri) = split_at_mut(&mut integrals, a * a);
            let mut into = ActiveSpaceInto {
                h_eff,
                eri,
                ppaa: part_mut(&mut ppaa, 0, n * n * a * a),
                papa: part_mut(&mut papa, 0, n * n * a * a),
            };
            out.core_energy = manager.active_space(
                &dims.eri,
                &shared.basis,
                held,
                (part(h.h(), 0, n * n), part(&c, 0, n * n), n),
                (nc, a),
                shared.e_nuc,
                (&mut out.work, &mut slab),
                &mut into,
            )?;
        }
        // The CI's first turn reads its integrals: (tu|vw) column-major is
        // its row-major (wv|ut), the same element by the 8-fold symmetry.
        let stream = held.gpu(GPU0).stream();
        let ints = part(&integrals, 0, a * a + a.pow(4));
        let host = turn_read!(stream.download(scratch.pinned(GPU0, t.h_integrals), &ints)?)?;
        let (h_eff, eri) = host.split_at(a * a);
        let staging = scratch.pinned(GPU0, t.staging);
        drop(
            out.sigma
                .set_integrals(stream, out.core_energy, h_eff, eri, staging)?,
        );

        // The roots.
        let (alpha, beta) = (&out.strings.0, out.strings.1.as_ref());
        let sets = (alpha, beta.unwrap_or(alpha));
        let mut vectors = scratch.device(GPU0, t.vectors);
        let mut solving = t.solver.carve(scratch);
        let limits = (CI_TOLERANCE, CI_ITERATIONS);
        let roots = solving.solve(held, &out.sigma, sets, limits, None, &mut vectors)?;

        // Each root's γ, and its eigenvalues from a copy.
        let gpu = &*held.gpu(GPU0);
        let (mut results, mut eigen) = (
            scratch.device(GPU0, t.results),
            scratch.device(GPU0, t.eigen),
        );
        let mut rdm = scratch.device(GPU0, t.rdm);
        let (mut work, mut info) = (scratch.device(GPU0, t.work), scratch.device(GPU0, t.info));
        for k in 0..r {
            let ck = part(&vectors, k * dim, dim);
            let mut gamma = part_mut(&mut results, k * a * a, a * a);
            out.sigma.rdm1(
                gpu,
                sets.0,
                sets.1,
                CiLayout::Full,
                &ck,
                &mut gamma,
                &mut rdm,
            )?;
        }
        gpu.stream()
            .copy_device(&mut eigen, &part(&results, 0, r * a * a))?;
        for k in 0..r {
            let (mut ek, mut wk) = (
                part_mut(&mut eigen, k * a * a, a * a),
                part_mut(&mut results, r * a * a + k * a, a),
            );
            gpu.syevd(
                a,
                &mut ek,
                &mut wk,
                &mut work,
                &mut part_mut(&mut info, k, 1),
            )?;
        }
        let read = (gpu.stream())
            .download(
                scratch.pinned(GPU0, t.h_results),
                &part(&results, 0, r * a * (a + 1)),
            )?
            .join(
                gpu.stream()
                    .download(scratch.pinned(GPU0, t.h_info), &part(&info, 0, r))?,
            )?;
        let (host, flags) = solver_flag!(read)?;
        if let Some((k, flag)) = flags.iter().enumerate().find(|(_, f)| **f != 0) {
            return Err(Error::numerical(format!(
                "casci: root {k}'s 1-RDM eigensolve returned flag {flag}"
            )));
        }
        out.rdm1.copy_from_slice(&host[..r * a * a]);
        for k in 0..r {
            let w = &host[r * a * a + k * a..][..a];
            for (o, x) in out.occupations[k * a..][..a].iter_mut().zip(w.iter().rev()) {
                *o = *x;
            }
        }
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
