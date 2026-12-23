//! The `caspt2` step (`docs/caspt2.md`, "The state-specific result",
//! "Where it runs and what it holds"): the state-specific CASPT2 of every
//! root of a `[casscf]`, over the SCF's fitted ERI, its body
//! `fb_mcscf::caspt2::state`'s. This module is private, so rustdoc
//! publishes no page for this header; the spec is on [`Caspt2Step`]'s
//! page.
//!
//! **Its file** (`docs/step_files.md`, "Files"), written at the step's
//! end by default and read in place of the work by its load:
//! `caspt2.json`, the frozen core as a count, the shifts and IPEA, and
//! per root its reference energy, E0, its eight class shares, E_shift,
//! E2, the total, the weight, the solve's iterations and residual and the
//! smallest denominator.

pub mod options;
mod record;

use fb_ci::rdm::{Parity, rdm3_scratch_len, rdm4_f_scratch_len};
use fb_ci::strings::{StringSet, StringSpans};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, HeapBuf, Kind, Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::EriManager;
use fb_mcscf::caspt2::state::{Reference, Results, Spans};
use fb_mcscf::caspt2::{Options, Space};
use fb_mcscf::nevpt2::adjoint::TILE_BYTES;
use fb_mcscf::nevpt2::integrals::Counts;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::selection;
use crate::steps::{Entry, GPU0, OP_N, OP_T, StepKind, aux_basis, lock_eri_and_every_gpu};
use record::{RECORD, record, report, set_record};

/// The state-specific CASPT2 (`[caspt2]`), the run's method over a
/// `[casscf]`: `caspt2`, an all-GPU step that reaches the other GPUs
/// through the [`EriManager`] alone, under its lock and every GPU's, the
/// rest on gpu0 (`docs/caspt2.md`, "Where it runs and what it holds").
/// It builds the reference's `(h, B)` in the CASSCF's canonical orbitals
/// once, `Cᵀ h C` by two gemms and B by one [`EriManager::transform`] of
/// C by C, and hands them with the CI vectors to
/// [`fb_mcscf::caspt2::state`], which per root builds its RDMs, its Fock
/// with the core and the virtuals canonical over it, its MO blocks,
/// dm4f, the classes at `ipea` and the coupled solve at the shifts. Root
/// r's total is the CASSCF's `energies[r]` plus E2. A class's refusal is
/// the step's error, naming the root.
///
/// | Exploit | Answer |
/// |---|---|
/// | Other steps beside it | declined: it reads the CASSCF's solution, so it runs after it |
/// | Host compute beside its device work | declined: the host work is each class's finish and the solve's scalars, which read what the device just wrote |
/// | Transfers beside compute | declined: B's transform is the manager's, which rings its own |
/// | More cards | the manager's transform spans every GPU; the body is gpu0's (`docs/caspt2.md`, "The decisions") |
/// | Lower precision | declined: fp64 alone, as the CASSCF it reads |
/// | An inner graph | the manager's |
#[derive(Clone, Copy)]
pub struct Caspt2Step;

/// Every root's CASPT2 on the host: it holds nothing on a GPU past its
/// run.
pub struct Caspt2Output {
    /// `shift`, `imaginary_shift` and `ipea`, as the config sets them.
    settings: (f64, f64, f64),
    /// Root r's reference energy, the CASSCF's.
    references: HeapBuf<f64>,
    /// Root r's result.
    results: HeapBuf<Results>,
}

impl Caspt2Output {
    /// Each root's result, in the CASSCF's order.
    #[must_use]
    pub fn results(&self) -> &[Results] {
        &self.results
    }
}

/// The step's scratch: the strings, `(h, B)` in the orbitals and B's host
/// end, then the body's ([`Spans::new`]).
struct Tenants {
    device: Layout,
    pinned: Layout,
    strings: StringSpans,
    /// `Cᵀ h C`, `n²`.
    h: Span<f64>,
    /// B, `[p][q][Q]`, `n² n_aux`; its first `n²` hold `h C` before.
    b: Span<f64>,
    /// B's host end, the transform's slab.
    slab: Span<f64>,
    body: Spans,
}

/// The CASSCF's space and its strings.
///
/// # Errors
/// [`selection::Space::new`]'s and [`StringSet::new`]'s, which setup
/// refuses first.
fn space(config: &Config, dims: &Dims) -> Result<(selection::Space, (StringSet, StringSet))> {
    let space = config.options::<CasscfStep>().space(config, dims)?;
    let (na, nb) = space.electrons;
    let sets = (
        StringSet::new(space.n_act, na)?,
        StringSet::new(space.n_act, nb)?,
    );
    Ok((space, sets))
}

/// The widest RDM tile, in determinants of `dim`, whose `rdm3` and
/// `rdm4_f` scratch each fit [`TILE_BYTES`] over `a` active orbitals; one
/// determinant where none does.
fn tile(a: usize, dim: usize) -> usize {
    let fits = |w: usize| {
        let len = rdm3_scratch_len(a, dim, w, Parity::None).max(rdm4_f_scratch_len(
            a,
            dim,
            w,
            Parity::None,
        ));
        len.saturating_mul(size_of::<f64>()) <= TILE_BYTES
    };
    let (mut lo, mut hi) = (1, dim.max(1));
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        match fits(mid) {
            true => lo = mid,
            false => hi = mid - 1,
        }
    }
    lo
}

/// [`Tenants`] over the space and its strings, `lwork` syevd's work at an
/// order on gpu0.
///
/// # Errors
/// [`Spans::new`]'s.
fn layout(
    shared: &Shared,
    (space, sets): (&selection::Space, &(StringSet, StringSet)),
    lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Tenants> {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let (na, nb) = space.electrons;
    let strings = StringSpans::new(&mut device, &mut pinned, sets, na != nb);
    let (n, q) = (shared.dims.n_ao, shared.dims.eri.n_aux);
    let (h, b, slab) = (
        device.span(n * n),
        device.span(n * n * q),
        pinned.span(n * n * q),
    );
    let (nc, a) = (space.n_core, space.n_act);
    let body_space = Space {
        counts: Counts {
            aux: q,
            core: nc,
            act: a,
            virt: n - nc - a,
        },
        frozen: 0,
    };
    let dim = sets.0.count() * sets.1.count();
    let roots = shared.config.options::<CasscfStep>().nroots;
    let body = Spans::new(
        &mut device,
        &mut pinned,
        body_space,
        (dim, roots, tile(a, dim)),
        lwork,
    )?;
    Ok(Tenants {
        device,
        pinned,
        strings,
        h,
        b,
        slab,
        body,
    })
}

impl Step<MainBus> for Caspt2Step {
    const NAME: &'static str = "caspt2";
    type Output = Caspt2Output;
    type Reads = (EriStep, CoreHamiltonianStep, CasscfStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Caspt2Output> {
        &bus.caspt2
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// [`EriManager::transform_least`] of every orbital by every orbital.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        if shared.aux.is_some() {
            let d = &shared.dims.eri;
            let (device, pinned) = EriManager::transform_least(d, (d.n_ao, d.n_ao));
            on.bytes(EriStep, device, pinned);
        }
    }

    /// Its scratch on gpu0 (the strings, `(h, B)` in the orbitals and B's
    /// host end, then [`Spans::new`]'s); the manager's lock and every
    /// GPU's; in the `Output`, each root's result on the heap.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, and past a
    /// 32-bit extent; `InvalidConfig` with no `[eri]`, for `[casscf]`'s
    /// refusals, and for the body's at these counts.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Caspt2Output> {
        if shared.config.conventional() {
            return Err(Error::unsupported(
                "[eri] mode = \"conventional\": the caspt2 step is density-fitted alone, over the \
                 SCF's fitted EriManager; remove the key",
            ));
        }
        aux_basis::<Self>(shared)?;
        let (space, sets) = space(&shared.config, &shared.dims)?;
        let fits = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
        let (n, a) = (shared.dims.n_ao, space.n_act);
        if !(fits(n.checked_mul(n)) && fits(a.checked_pow(6))) {
            return Err(Error::unsupported(format!(
                "caspt2: {n} orbitals over {a} active orbitals pass a 32-bit extent"
            )));
        }
        let options = shared.options::<Self>();
        let roots = shared.config.options::<CasscfStep>().nroots;
        let out = Caspt2Output {
            settings: (options.shift, options.imaginary_shift, options.ipea),
            references: budget.heap(roots),
            results: budget.heap(roots),
        };
        let l = layout(shared, (&space, &sets), |k| shared.syevd_lwork(budget, k))?;
        budget.scratch(GPU0, Kind::Device, l.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, l.pinned.bytes());
        lock_eri_and_every_gpu(budget);
        Ok(out)
    }

    /// `(h, B)` in the CASSCF's orbitals, then
    /// [`fb_mcscf::caspt2::state`]'s stages.
    ///
    /// # Errors
    /// A gemm's, the transform's or a copy's, the shifts' refusal, and
    /// [`fb_mcscf::caspt2::state::Tenants::roots`]': a class's refusal, a
    /// pole or an amplitude past 1, among them, naming its root.
    fn compute(
        out: &mut Caspt2Output,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let options = shared.options::<Self>();
        let shift = options.denominators()?;
        let (space, sets) = space(&shared.config, &shared.dims)?;
        let (h, casscf, eri) = (
            view.read(CoreHamiltonianStep),
            view.read(CasscfStep),
            view.read(EriStep),
        );
        let l = layout(shared, (&space, &sets), |k| held.gpu(GPU0).syevd_lwork(k))?;
        let (n, q) = (shared.dims.n_ao, shared.dims.eri.n_aux);
        let strings = (l.strings).carve(held.gpu(GPU0).stream(), &sets, scratch)?;
        let (mut h_mo, mut b_mo) = (scratch.device(GPU0, l.h), scratch.device(GPU0, l.b));
        let mut slab = scratch.pinned(GPU0, l.slab);
        let c = part(casscf.c(), 0, n * n);
        {
            // h C into B's room, then Cᵀ (h C); within an i32, as
            // mem_budget refuses n² past one.
            let (gpu, ni) = (held.gpu(GPU0), n as i32);
            let mut hc = part_mut(&mut b_mo, 0, n * n);
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                ni,
                ni,
                1.0,
                h.h(),
                ni,
                &c,
                ni,
                0.0,
                &mut hc,
                ni,
            )?;
            gpu.gemm(
                OP_T, OP_N, ni, ni, ni, 1.0, &c, ni, &hc, ni, 0.0, &mut h_mo, ni,
            )?;
        }
        (eri.fitted()?).transform(
            &shared.dims.eri,
            &shared.basis,
            held,
            (c, n),
            (c, n),
            &mut slab[..n * n * q],
        )?;
        let gpu = held.gpu(GPU0);
        let _slab = turn_read!(gpu.stream().upload(&mut b_mo, slab)?)?;
        let vectors = casscf.vectors();
        let reference = Reference {
            h: part(&h_mo, 0, n * n),
            b: part(&b_mo, 0, n * n * q),
            vectors: part(vectors, 0, vectors.len()),
            parity: fb_mcscf::nevpt2::state::Reference::parity_of((&sets.0, &sets.1)),
            energies: casscf.energies(),
        };
        out.references.copy_from_slice(casscf.energies());
        let sets = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
        (l.body.carve(scratch)).roots(
            gpu,
            &reference,
            sets,
            (shift, options.ipea),
            &Options::default(),
            &mut out.results,
        )?;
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
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `caspt2.json` (the module doc's "Its file").
impl Entry for Caspt2Step {
    type Options = options::Caspt2Table;
    const KIND: StepKind = StepKind::Energy;

    fn files(_: &Config, _: &Dims) -> Vec<File<Caspt2Output>> {
        Vec::from([File::record(RECORD, record, set_record)])
    }

    fn lines(out: &Caspt2Output, _: &Shared) -> Vec<String> {
        report(out)
    }
}
