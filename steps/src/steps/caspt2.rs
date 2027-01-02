//! The `caspt2` step (`docs/caspt2.md`, "The state-specific result",
//! "The multistate forms", "Where it runs and what it holds"): the
//! state-specific CASPT2 of every root of a `[casscf]`, a `[casci]`, a
//! `[rasscf]` or a `[rasci]`, or with `multistate` the XMS, XDW or RMS of
//! its roots together, over the SCF's fitted
//! ERI, its body `fb_mrpt::caspt2::state`'s or `multistate`'s. This module is private, so rustdoc
//! publishes no page for this header; the spec is on [`Caspt2Step`]'s
//! page.
//!
//! **Its file** (`docs/step_files.md`, "Files"), written at the step's
//! end by default and read in place of the work by its load:
//! `caspt2.json`, the frozen core as a count, the shifts and IPEA, and
//! per root its reference energy, E0, its eight class shares, E_shift,
//! E2, the total, the weight, the solve's iterations and residual and the
//! smallest denominator; with `multistate` the same of each rotated
//! state, its reference energy ⟨Ĩ|H|Ĩ⟩, and the form, ζ, U, ω (XDW, RMS),
//! H_eff by rows, its eigenvalues and its eigenvectors over the rotated
//! and the original roots.

pub(crate) mod nac;
pub(crate) mod options;
pub(crate) mod record;
pub(crate) mod response;
mod tenants;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Lease};
use fb_core_gpu::device::{DeviceSlice, part};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::EriManager;
use fb_mrpt::caspt2::Options;
use fb_mrpt::caspt2::state::{Reference, Results};
use fb_mrpt::intermediates::Lowerings;
use options::Multistate;
use record::{RECORD, record, report, set_record};
use tenants::{Body, Over, layout, space};

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casci::{CasciStep, KeepReference, RasciStep};
use crate::steps::casscf::{CasscfStep, RasscfStep};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::nevpt2::response::tenants::integrals;
use crate::steps::{Entry, GPU0, StepKind, aux_basis, lock_eri_and_every_gpu};

/// Runs the state-specific CASPT2 (`[caspt2]`), the run's method over one of
/// four references (`docs/caspt2.md`, "The four references"), RASPT2 over a
/// RAS reference.
///
/// The reference is a `[casscf]`, a `[casci]`, a `[rasscf]` or a `[rasci]`.
/// The step is `caspt2`, an all-GPU one that reaches the other GPUs through
/// the [`EriManager`] alone, under its lock and every GPU's, the rest on gpu0
/// (`docs/caspt2.md`, "Where it runs and what it holds"). It builds the
/// reference's `(h, B)` in its orbitals once, `Cᵀ h C` by two gemms and B by
/// one [`EriManager::transform`] of C by C, and hands them with the CI
/// vectors and `frozen_core`'s count to [`fb_mrpt::caspt2::state`], over a
/// RAS reference with its spec, its CI vectors in block order and the α
/// strings carrying the space's tables
/// ([`fb_mrpt::caspt2::state::Spans::restricted`]), which per root builds its
/// RDMs, its Fock with the core and the virtuals canonical over it, its MO
/// blocks, dm4f, the classes at `ipea` and the coupled solve at the shifts,
/// the lowest canonical core orbitals frozen (`docs/caspt2.md`, "Frozen
/// core"). Root r's total is the reference's `energies[r]` plus E2. With
/// `multistate` the body is [`fb_mrpt::caspt2::multistate`]'s instead, over a
/// RAS reference with its spec
/// ([`fb_mrpt::caspt2::multistate::Spans::restricted`]): the roots rotated by
/// XMS's U, each rotated state solved in its frame, XMS's average at the
/// `[casscf]`'s or the `[rasscf]`'s weights, fixed or dynamic, or a
/// `[casci]`'s or a `[rasci]`'s equal ones, or XDW's or RMS's own, and H_eff
/// over them (`docs/caspt2.md`, "The multistate forms"). A class's refusal is
/// the step's error, naming the root or the rotated state.
///
/// | Exploit | Answer |
/// |---|---|
/// | Other steps beside it | declined: it reads the reference's solution, so it runs after it |
/// | Host compute beside its device work | declined: the host work is each class's finish and the solve's scalars, which read what the device just wrote |
/// | Transfers beside compute | declined: B's transform is the manager's, which rings its own |
/// | More cards | the manager's transform spans every GPU; the body is gpu0's (`docs/caspt2.md`, "The decisions") |
/// | Lower precision | declined: fp64 alone, as the reference it reads |
/// | An inner graph | the manager's |
#[derive(Clone, Copy)]
pub struct Caspt2Step;

/// Every root's CASPT2 on the host: it holds nothing on a GPU past its
/// run.
pub struct Caspt2Output {
    /// `shift`, `imaginary_shift` and `ipea`, as the config sets them.
    settings: (f64, f64, f64),
    /// The frozen core orbitals, `frozen_core`'s count.
    frozen: usize,
    /// Root r's reference energy, the reference's.
    references: HeapBuf<f64>,
    /// Root r's result, or rotated state r's with `multistate`.
    results: HeapBuf<Results>,
    /// With `multistate`, its form and its answer.
    multistate: Option<States>,
}

/// The multistate answer over n roots, on the heap.
struct States {
    /// The form, never `"none"`.
    form: Multistate,
    /// XDW's ζ, the config's; read with `"xdw"` alone.
    zeta: f64,
    /// The reference's weights, XMS's average's.
    weights: HeapBuf<f64>,
    /// U, `U[J n + I]` = U_JI.
    rotation: HeapBuf<f64>,
    /// ω, `n²` row-major (XDW, RMS); empty for XMS.
    omega: HeapBuf<f64>,
    /// H_eff, `n²` row-major.
    heff: HeapBuf<f64>,
    /// Its eigenvalues, ascending.
    energies: HeapBuf<f64>,
    /// Its eigenvectors over the rotated states, `V[J n + K]`.
    vectors: HeapBuf<f64>,
    /// The same over the input roots, U V.
    original: HeapBuf<f64>,
}

impl Caspt2Output {
    /// Each root's result, in the reference's order; with `multistate`
    /// each rotated state's, its total ⟨Ĩ|H|Ĩ⟩ plus its E2.
    #[must_use]
    pub fn results(&self) -> &[Results] {
        &self.results
    }

    /// With `multistate`, H_eff's eigenvalues ascending, the energies.
    #[must_use]
    pub fn multistate_energies(&self) -> Option<&[f64]> {
        self.multistate.as_ref().map(|m| &m.energies[..])
    }
}

impl Step<MainBus> for Caspt2Step {
    const NAME: &'static str = "caspt2";
    type Output = Caspt2Output;
    type Reads = (
        EriStep,
        CoreHamiltonianStep,
        Option<CasscfStep>,
        Option<CasciStep>,
        Option<RasscfStep>,
        Option<RasciStep>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Caspt2Output> {
        &bus.caspt2
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// [`EriManager::transform_least`] of every orbital by every orbital;
    /// of a `[casci]` or a `[rasci]`, its C and CI vectors kept
    /// ([`KeepReference`]).
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        if shared.aux.is_some() {
            let d = &shared.dims.eri;
            let (device, pinned) = EriManager::transform_least(d, (d.n_ao, d.n_ao));
            on.bytes(EriStep, device, pinned);
        }
        if shared.config.written::<CasciStep>() {
            on.request(Some(CasciStep), KeepReference(true));
        }
        if shared.config.written::<RasciStep>() {
            on.request(Some(RasciStep), KeepReference(true));
        }
    }

    /// Its scratch on gpu0 (the strings, `(h, B)` in the orbitals and B's
    /// host end, then the state-specific or the multistate body's); the
    /// manager's lock and every GPU's; in the `Output`, each root's or
    /// rotated state's result on the heap, and the multistate answer.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, and past a
    /// 32-bit extent;
    /// `InvalidConfig` with no `[eri]`, for the reference's refusals, and
    /// for the body's at these counts.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Caspt2Output> {
        let _lowerings = Lowerings::scope();
        if shared.config.conventional() {
            return Err(Error::unsupported(
                "[eri] mode = \"conventional\": the caspt2 step is density-fitted alone, over the \
                 SCF's fitted EriManager; remove the key",
            ));
        }
        aux_basis::<Self>(shared)?;
        let over = space(&shared.config, &shared.dims)?;
        let roots = over.roots;
        let fits = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
        let (n, a) = (shared.dims.n_ao, over.space.n_act);
        if !(fits(n.checked_mul(n)) && fits(a.checked_pow(6))) {
            return Err(Error::unsupported(format!(
                "caspt2: {n} orbitals over {a} active orbitals pass a 32-bit extent"
            )));
        }
        let options = shared.options::<Self>();
        let out = Caspt2Output {
            settings: (options.shift, options.imaginary_shift, options.ipea),
            frozen: options.frozen(&shared.dims),
            references: budget.heap(roots),
            results: budget.heap(roots),
            multistate: (options.multistate != Multistate::None).then(|| States {
                form: options.multistate,
                zeta: options.zeta().unwrap_or(0.0),
                weights: budget.heap(roots),
                rotation: budget.heap(roots * roots),
                omega: budget.heap(match options.zeta() {
                    Some(_) => roots * roots,
                    None => 0,
                }),
                heff: budget.heap(roots * roots),
                energies: budget.heap(roots),
                vectors: budget.heap(roots * roots),
                original: budget.heap(roots * roots),
            }),
        };
        let l = layout(shared, &over, |k| shared.syevd_lwork(budget, k))?;
        budget.scratch(GPU0, Kind::Device, l.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, l.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        Ok(out)
    }

    /// `(h, B)` in the reference's orbitals, then
    /// [`fb_mrpt::caspt2::state`]'s stages, or with `multistate`
    /// [`fb_mrpt::caspt2::multistate`]'s.
    ///
    /// # Errors
    /// A gemm's, the transform's or a copy's, the shifts' refusal, and
    /// [`fb_mrpt::caspt2::state::Tenants::roots`]' or
    /// [`fb_mrpt::caspt2::multistate::Tenants::states`]': a class's
    /// refusal, a pole or an amplitude past 1, among them, naming its root
    /// or rotated state, and XMS's refusal of a degenerate pair.
    fn compute(
        out: &mut Caspt2Output,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let (shared, _lowerings) = (view.shared(), Lowerings::scope());
        let options = shared.options::<Self>();
        let shift = options.denominators()?;
        let over = space(&shared.config, &shared.dims)?;
        let roots = over.roots;
        let (h, eri) = (view.read(CoreHamiltonianStep), view.read(EriStep));
        // A RAS reference's `Output` is its CAS twin's type.
        let casscf = (view.read_optional(CasscfStep)).or_else(|| view.read_optional(RasscfStep));
        let casci = (view.read_optional(CasciStep)).or_else(|| view.read_optional(RasciStep));
        let unkept = || Error::config("caspt2: the CI reference kept no C or CI vectors");
        let (c, vectors, energies, weights) = match (&casscf, &casci) {
            (Some(o), _) => (o.c(), o.vectors(), o.energies(), Some(o.weights())),
            (None, Some(o)) => (
                o.c().ok_or_else(unkept)?,
                o.vectors().ok_or_else(unkept)?,
                o.energies(),
                None,
            ),
            (None, None) => {
                return Err(Error::config(
                    "caspt2: none of [casscf], [casci], [rasscf] and [rasci] was planned",
                ));
            }
        };
        let l = layout(shared, &over, |k| held.gpu(GPU0).syevd_lwork(k))?;
        let (n, q) = (shared.dims.n_ao, shared.dims.eri.n_aux);
        let Over { sets, ras, .. } = &over;
        let spaces = ras.as_ref().map(|(_, s, e)| (s, e));
        let strings = (l.strings).carve(held.gpu(GPU0).stream(), sets, spaces, scratch)?;
        let (mut h_mo, mut b_mo) = (scratch.device(GPU0, l.h), scratch.device(GPU0, l.b));
        let c = part(c, 0, n * n);
        // h C goes into B's room, which the upload then fills.
        let at = (&shared.dims.eri, &shared.basis);
        let into = (&mut b_mo, &mut h_mo, None, scratch.pinned(GPU0, l.slab));
        let slab = integrals(eri.fitted()?, at, held, (part(h.h(), 0, n * n), c, n), into)?;
        let gpu = held.gpu(GPU0);
        let _slab = turn_read!(gpu.stream().upload(&mut b_mo, slab)?)?;
        let reference = Reference {
            h: part(&h_mo, 0, n * n),
            b: part(&b_mo, 0, n * n * q),
            vectors: part(vectors, 0, vectors.len()),
            parity: fb_mrpt::nevpt2::state::Reference::parity_of((&sets.0, &sets.1)),
            energies,
        };
        let sets = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
        let at = (shift, options.ipea);
        match (l.body, &mut out.multistate) {
            (Body::State(body), _) => {
                out.references.copy_from_slice(energies);
                (body.carve(scratch)).roots(
                    gpu,
                    &reference,
                    sets,
                    at,
                    &Options::default(),
                    &mut out.results,
                )?;
            }
            (Body::Multistate(body), Some(m)) => {
                // A `[casci]`'s or a `[rasci]`'s weights are equal
                // (`docs/caspt2.md`, "The four references").
                match weights {
                    Some(w) => m.weights.copy_from_slice(w),
                    None => m.weights.fill(1.0 / roots as f64),
                }
                let got = (body.carve(scratch)).states(
                    gpu,
                    &reference,
                    (&m.weights, options.zeta()),
                    sets,
                    at,
                    &Options::default(),
                )?;
                for (k, state) in got.states.iter().enumerate() {
                    out.references[k] = got.heff.reference[k * roots + k];
                    out.results[k] = *state;
                }
                m.rotation.copy_from_slice(&got.rotation);
                if let Some(omega) = &got.omega {
                    m.omega.copy_from_slice(omega);
                }
                m.heff.copy_from_slice(&got.heff.heff);
                m.energies.copy_from_slice(&got.heff.energies);
                m.vectors.copy_from_slice(&got.heff.vectors);
                m.original.copy_from_slice(&got.heff.original);
            }
            (Body::Multistate(_), None) => {
                return Err(Error::config(
                    "caspt2: a multistate body with no multistate output",
                ));
            }
        }
        for line in report(out) {
            log::info!("{line}");
        }
        Ok(())
    }

    fn load(
        out: &mut Caspt2Output,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &Caspt2Output,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `caspt2.json` (the module doc's "Its file").
impl Entry for Caspt2Step {
    type Options = options::Caspt2Table;
    const KIND: StepKind = StepKind::Energy;

    /// The reference the config writes, `casscf`, `casci`, `rasscf` or
    /// `rasci`: an optional read each, since a run has one.
    fn requests(shared: &Shared) -> Vec<&'static str> {
        let config = &shared.config;
        let name = if config.written::<RasscfStep>() {
            RasscfStep::NAME
        } else if config.written::<RasciStep>() {
            RasciStep::NAME
        } else if config.written::<CasciStep>() {
            CasciStep::NAME
        } else {
            CasscfStep::NAME
        };
        Vec::from([name])
    }

    fn files(_: &Config, _: &Dims) -> Vec<File<Caspt2Output>> {
        Vec::from([File::record(RECORD, record, set_record)])
    }

    fn lines(out: &Caspt2Output, _: &Shared) -> Vec<String> {
        report(out)
    }
}
