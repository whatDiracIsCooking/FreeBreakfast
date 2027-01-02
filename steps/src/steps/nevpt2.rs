//! The `nevpt2` step (`docs/nevpt2.md`, "The state-specific result", "Where
//! it runs and what it holds"): the state-specific SC- or PC-NEVPT2 of
//! every root of a `[casscf]`, over the SCF's fitted ERI. The port of
//! `cpp-final:src/pipeline/nevpt2`'s state-specific path, its pieces
//! `fb_mrpt::nevpt2`'s. This module is private, so rustdoc publishes no
//! page for this header; the spec is on [`Nevpt2Step`]'s page.
//!
//! **Its file** (`docs/step_files.md`, "Files"), written at the step's
//! end by default and read in place of the work by its load:
//! `nevpt2.json`, the contraction, the frozen core resolved, and each
//! root's reference energy, its eight classes (SC's norms or PC's dropped
//! counts beside their energies), their sum and the total.

pub(crate) mod cubic;
pub(crate) mod hessian;
pub(crate) mod nac;
pub(crate) mod options;
mod record;
pub(crate) mod response;
pub(in crate::steps) mod tenants;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease};
use fb_core_gpu::device::{DeviceSlice, part};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_integrals::df_eri::{EriManager, PassSize};
use fb_mrpt::integrals::{Counts, mo_blocks_least};
use fb_mrpt::intermediates::Lowerings;
use fb_mrpt::nevpt2::state::{QdResults, Reference, Results};
use options::{Contraction, Perturbers};
use record::{RECORD, record, report, set_record};
use tenants::{layout, reference, space};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casci::{CasciStep, KeepReference};
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::{Entry, GPU0, StepKind, aux_basis, lock_eri_and_every_gpu};

/// Runs the state-specific NEVPT2 (`[nevpt2]`), the run's method over a
/// `[casscf]`.
///
/// The step is `nevpt2`, an all-GPU step that reaches the other GPUs through
/// the [`EriManager`] alone, under its lock and every GPU's, the rest on gpu0
/// (`docs/nevpt2.md`, "Where it runs and what it holds"). At the CASSCF's
/// canonical orbitals, the active-space integrals and F^I once; then per root
/// r its γ and Γ, its Fock F^I + F^A(γ_r), the core and the virtuals
/// canonicalized over it ([`fb_mcscf::canonical::canonicalize`], the active
/// orbitals untouched), the one-electron blocks of F^I in those orbitals, the
/// MO blocks of B over them ([`fb_mrpt::integrals::mo_blocks`], no (Q|vv)
/// block) and h2e, dm2 as ⟨E_pq E_rs⟩, dm3, f3ca and f3ac by
/// [`fb_ci::rdm::rdm3`] (folded at `N_α = N_β`, [`Reference::parity_of`]),
/// and `[nevpt2] contraction`'s eight classes
/// ([`fb_mrpt::nevpt2::sc::class_energies`] or
/// [`fb_mrpt::nevpt2::pc::class_energies`] at no floor). Root r's total is
/// the CASSCF's `energies[r]` plus the classes' sum. A class PC refuses is
/// the step's error: a run asks for one contraction, and there is no other to
/// stand in for it.
///
/// Its energies are PySCF's `mrpt.NEVPT` (SC) and block2's `WickICNEVPT2`
/// (PC) over the SCF's density fit (`docs/nevpt2.md`, "The bars").
///
/// | Exploit | Answer |
/// |---|---|
/// | Other steps beside it | declined: it reads the CASSCF's solution, so it runs after it |
/// | Host compute beside its device work | declined: the host work is each class's finish, which reads the slab just walked |
/// | Transfers beside compute | declined: the MO blocks' transforms are the manager's, which ring their own; a walk moves its tables alone |
/// | More cards | the manager's transforms and F^I's pass span every GPU; the walks are gpu0's for now, a later milestone's split (`docs/nevpt2.md`, "The decisions") |
/// | Lower precision | declined: fp64 alone, as the CASSCF it reads |
/// | An inner graph | the manager's |
#[derive(Clone, Copy)]
pub struct Nevpt2Step;

/// Every root's NEVPT2 on the host: it holds nothing on a GPU past its run.
pub struct Nevpt2Output {
    contraction: Contraction,
    perturbers: Perturbers,
    /// The frozen core orbitals, `[nevpt2] frozen_core` resolved.
    frozen: usize,
    /// Root r's reference energy, the CASSCF's.
    references: HeapBuf<f64>,
    /// Root r's correlation energy, the eight classes' sum.
    correlation: HeapBuf<f64>,
    /// Root r's class k's energy at `8 r + k`, in
    /// [`Class::ALL`](fb_mrpt::class::Class::ALL)'s order.
    classes: HeapBuf<f64>,
    /// SC's norms, in `classes`' layout; 0 under PC.
    norms: HeapBuf<f64>,
    /// PC's dropped counts, in `classes`' layout; 0 under SC.
    dropped: HeapBuf<u64>,
    /// With `quasi_degenerate`, H_eff and its spectrum.
    qd: Option<Qd>,
}

/// QD-NEVPT2's answer over n roots, on the heap.
struct Qd {
    /// H_eff, `n × n` row-major.
    heff: HeapBuf<f64>,
    /// Its eigenvalues, ascending.
    eigenvalues: HeapBuf<f64>,
    /// Its eigenvectors, column k at `k n`.
    eigenvectors: HeapBuf<f64>,
}

impl Nevpt2Output {
    /// The contraction computed.
    #[must_use]
    pub fn contraction(&self) -> Contraction {
        self.contraction
    }

    /// The frozen core orbitals, `[nevpt2] frozen_core` resolved to a
    /// count: the chemical core's for `true`.
    #[must_use]
    pub fn frozen_core(&self) -> usize {
        self.frozen
    }

    /// Each root's total energy, hartree: the reference's plus its
    /// correlation energy.
    #[must_use]
    pub fn energies(&self) -> Vec<f64> {
        (self.references.iter().zip(self.correlation.iter()))
            .map(|(e, c)| e + c)
            .collect()
    }

    /// Each root's correlation energy, the eight classes' sum, hartree.
    #[must_use]
    pub fn correlation_energies(&self) -> &[f64] {
        &self.correlation
    }

    /// Root `r`'s eight class energies, hartree, in
    /// [`Class::ALL`](fb_mrpt::class::Class::ALL)'s order.
    #[must_use]
    pub fn class_energies(&self, r: usize) -> &[f64] {
        &self.classes[8 * r..8 * (r + 1)]
    }

    /// Root `r`'s eight SC norms, all 0 under PC.
    #[must_use]
    pub fn norms(&self, r: usize) -> &[f64] {
        &self.norms[8 * r..8 * (r + 1)]
    }

    /// With `quasi_degenerate`, H_eff, `n × n` row-major over the roots:
    /// H_IJ = E_I δ_IJ + ½ (C_IJ + C_JI).
    #[must_use]
    pub fn effective_hamiltonian(&self) -> Option<&[f64]> {
        self.qd.as_ref().map(|q| &q.heff[..])
    }

    /// With `quasi_degenerate`, the QD-NEVPT2 total energies, H_eff's
    /// eigenvalues, ascending.
    #[must_use]
    pub fn qd_energies(&self) -> Option<&[f64]> {
        self.qd.as_ref().map(|q| &q.eigenvalues[..])
    }

    /// With `quasi_degenerate`, H_eff's eigenvectors over the roots,
    /// column k at `k n` for energy k, each signed so its largest-magnitude
    /// component is positive.
    #[must_use]
    pub fn qd_vectors(&self) -> Option<&[f64]> {
        self.qd.as_ref().map(|q| &q.eigenvectors[..])
    }

    /// Root `r`'s eight PC dropped counts, all 0 under SC.
    #[must_use]
    pub fn dropped(&self, r: usize) -> &[u64] {
        &self.dropped[8 * r..8 * (r + 1)]
    }
}

impl Step<MainBus> for Nevpt2Step {
    const NAME: &'static str = "nevpt2";
    type Output = Nevpt2Output;
    type Reads = (
        EriStep,
        CoreHamiltonianStep,
        Option<CasscfStep>,
        Option<CasciStep>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Nevpt2Output> {
        &bus.nevpt2
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The largest of [`EriManager::active_space_least`] at `(n_mo,
    /// ncas)`, F^I's pass of the core, and
    /// [`mo_blocks_least`]'s two transforms; of a `[casci]`, its C and CI
    /// vectors kept ([`KeepReference`]).
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        if let (Ok((space, _)), Some(_)) = (space(shared), &shared.aux) {
            let (eri, d) = (shared.options::<EriStep>(), &shared.dims.eri);
            let (n, nc, a) = (d.n_ao, space.n_core, space.n_act);
            let frozen = shared.options::<Self>().frozen(&shared.dims);
            let counts = Counts {
                aux: d.n_aux,
                core: nc.saturating_sub(frozen),
                act: a,
                virt: n - nc - a,
            };
            let calls = [
                EriManager::active_space_least(d, (n, a), eri.ring),
                EriManager::jk_least(d, (Some(nc + a), 1), PassSize::new(2, eri.ring)),
                mo_blocks_least(d, &counts),
            ];
            let (device, pinned) =
                (calls.into_iter()).fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)));
            on.bytes(EriStep, device, pinned);
        }
        if shared.config.written::<CasciStep>() {
            on.request(Some(CasciStep), KeepReference(true));
        }
    }

    /// Its scratch on gpu0 (the strings, then [`fb_mrpt::nevpt2::state::Spans::new`]'s); the manager's
    /// lock and every GPU's; in the `Output`, each root's classes on the
    /// heap.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, and past a
    /// 32-bit extent; `InvalidConfig` with no `[eri]`, for `[casscf]`'s
    /// refusals, and for the walks' and the contraction's at these
    /// counts.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Nevpt2Output> {
        let _lowerings = Lowerings::scope();
        if shared.config.conventional() {
            return Err(Error::unsupported(
                "[eri] mode = \"conventional\": the nevpt2 step is density-fitted alone, over the \
                 SCF's fitted EriManager; remove the key",
            ));
        }
        aux_basis::<Self>(shared)?;
        let (space, sets) = space(shared)?;
        let fits = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
        let (n, q, a) = (shared.dims.n_ao, shared.dims.eri.n_aux, space.n_act);
        if !(fits(n.checked_mul(n))
            && fits(q.checked_mul(n).and_then(|x| x.checked_mul(a)))
            && fits(a.checked_pow(6))
            && fits(n.checked_mul(n).and_then(|x| x.checked_mul(a * a))))
        {
            return Err(Error::unsupported(format!(
                "nevpt2: {n} orbitals and {q} aux functions over {a} active orbitals pass a \
                 32-bit extent"
            )));
        }
        let options = shared.options::<Self>();
        let (_, r) = reference(&shared.config, &shared.dims)?;
        let out = Nevpt2Output {
            contraction: options.contraction,
            perturbers: options.perturbers,
            frozen: options.frozen(&shared.dims),
            references: budget.heap(r),
            correlation: budget.heap(r),
            classes: budget.heap(8 * r),
            norms: budget.heap(8 * r),
            dropped: budget.heap(8 * r),
            qd: options.quasi_degenerate.then(|| Qd {
                heff: budget.heap(r * r),
                eigenvalues: budget.heap(r),
                eigenvectors: budget.heap(r * r),
            }),
        };
        let l = layout(shared, (&space, &sets), |k| shared.syevd_lwork(budget, k))?;
        budget.scratch(GPU0, Kind::Device, l.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, l.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        Ok(out)
    }

    /// The class doc's stages, [`fb_mrpt::nevpt2::state`]'s.
    ///
    /// # Errors
    /// A copy's, and [`fb_mrpt::nevpt2::state::Tenants::roots`]': the
    /// manager calls', the canonicalization's, `rdm3`'s and the walks',
    /// PC's refusal of a class among them.
    fn compute(
        out: &mut Nevpt2Output,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let (shared, _lowerings) = (view.shared(), Lowerings::scope());
        let (space, sets) = space(shared)?;
        let h = view.read(CoreHamiltonianStep);
        let (casscf, casci) = (
            view.read_optional(CasscfStep),
            view.read_optional(CasciStep),
        );
        let eri = view.read(EriStep);
        let unkept = || Error::config("nevpt2: the [casci] reference kept no C or CI vectors");
        let (c, vectors, energies) = match (&casscf, &casci) {
            (Some(o), _) => (o.c(), o.vectors(), o.energies()),
            (None, Some(o)) => (
                o.c().ok_or_else(unkept)?,
                o.vectors().ok_or_else(unkept)?,
                o.energies(),
            ),
            (None, None) => {
                return Err(Error::config(
                    "nevpt2: neither [casscf] nor [casci] was planned",
                ));
            }
        };
        let l = layout(shared, (&space, &sets), |k| held.gpu(GPU0).syevd_lwork(k))?;
        let n = shared.dims.n_ao;
        let strings = (l.strings).carve(held.gpu(GPU0).stream(), &sets, scratch)?;
        let reference = Reference {
            manager: eri.fitted()?,
            dims: &shared.dims.eri,
            basis: &shared.basis,
            h: part(h.h(), 0, n * n),
            c: part(c, 0, n * n),
            vectors: part(vectors, 0, vectors.len()),
            parity: Reference::parity_of((&sets.0, &sets.1)),
            e_nuc: shared.e_nuc,
        };
        out.references.copy_from_slice(energies);
        let mut results = Results {
            correlation: &mut out.correlation,
            classes: &mut out.classes,
            norms: &mut out.norms,
            dropped: &mut out.dropped,
        };
        let sets = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
        let body = l.body.carve(scratch);
        match out.qd.as_mut() {
            None => body.roots(&reference, held, sets, &mut results)?,
            Some(q) => {
                let mut qd = QdResults {
                    heff: &mut q.heff,
                    eigenvalues: &mut q.eigenvalues,
                    eigenvectors: &mut q.eigenvectors,
                };
                let casscf = casscf.as_ref().ok_or_else(|| {
                    Error::config("nevpt2: quasi_degenerate reads a [casscf]'s weights")
                })?;
                let weights = (casscf.weights(), casscf.energies());
                body.quasi_degenerate(&reference, held, sets, weights, &mut results, &mut qd)?;
            }
        }
        for line in report(out) {
            log::info!("{line}");
        }
        Ok(())
    }

    fn load(
        out: &mut Nevpt2Output,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &Nevpt2Output,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `nevpt2.json` (the module doc's "Its file").
impl Entry for Nevpt2Step {
    type Options = options::Nevpt2Table;
    const KIND: StepKind = StepKind::Energy;

    /// The reference the config writes, `casscf` or `casci`: an optional
    /// read each, since a run has one.
    fn requests(shared: &Shared) -> Vec<&'static str> {
        match shared.config.written::<CasciStep>() {
            true => Vec::from([CasciStep::NAME]),
            false => Vec::from([CasscfStep::NAME]),
        }
    }

    fn files(_: &Config, _: &Dims) -> Vec<File<Nevpt2Output>> {
        Vec::from([File::record(RECORD, record, set_record)])
    }

    fn lines(out: &Nevpt2Output, _: &Shared) -> Vec<String> {
        report(out)
    }
}
