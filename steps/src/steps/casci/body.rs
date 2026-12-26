//! The body the CI steps share, `[casci]`'s and `[rasci]`'s: their
//! demands, `mem_budget`, `compute` and the step scratch's layout, over a
//! CAS or a restricted space, in a module of its own beside the steps.

use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{DeviceStringSet, Space as CiSpace, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Layout, Lease, Span};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Step, View};
use fb_integrals::df_eri::EriManager;
use fb_mcscf::{casci, ras};

use super::CasciOutput;
use super::dipoles::{self, Dipoles};
use super::options::CasciStart;
use super::options::report;
use crate::bus::{MainBus, Shared};
use crate::steps::casscf::options::ORBITALS;
use crate::steps::casscf::rasscf::ORBITALS as RAS_ORBITALS;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::scf::ScfStep;
use crate::steps::selection::Space;
use crate::steps::{GPU0, aux_basis, lock_eri_and_every_gpu, read_file};

/// What a CI step, `[casci]` or `[rasci]`, reads.
pub(super) type CiReads = (EriStep, CoreHamiltonianStep, ScfStep);

/// A CI step's [`EriManager::active_space_least`] at `(n_mo, n_act)`,
/// over the space its table names, or none where the table is refused.
pub(super) fn demands<S: Step<MainBus, Reads = CiReads>>(
    shared: &Shared,
    n_act: Result<usize>,
    on: &mut Demands<'_, MainBus, S>,
) {
    if let (Ok(a), Some(_)) = (n_act, &shared.aux) {
        let (eri, n) = (shared.options::<EriStep>(), shared.dims.n_ao);
        let (device, pinned) = EriManager::active_space_least(&shared.dims.eri, (n, a), eri.ring);
        on.bytes(EriStep, device, pinned);
    }
}

/// The `mem_budget` of the CI step `S`, `[casci]`'s or `[rasci]`'s, over
/// `space` and, for `[rasci]`, its spec, for `nroots` roots from `start`,
/// C and the vectors kept where `keep`, `[rasci]`'s dipoles held where
/// `transition_dipoles`: [`super::CasciStep::mem_budget`]'s.
///
/// # Errors
/// [`super::CasciStep::mem_budget`]'s; [`casci::determinants`]' refusals.
pub(super) fn mem_budget<S: Step<MainBus>>(
    shared: &Shared,
    budget: &Budget<'_>,
    (space, spec): (Space, Option<ras::Spec>),
    (r, start): (usize, CasciStart),
    (keep, transition_dipoles): (bool, bool),
) -> Result<CasciOutput> {
    if shared.config.conventional() {
        return Err(Error::unsupported(format!(
            "[eri] mode = \"conventional\": the {} step is density-fitted alone, over the \
             SCF's fitted EriManager; remove the key",
            S::NAME
        )));
    }
    aux_basis::<S>(shared)?;
    let dims = &shared.dims;
    let (n, q, a) = (dims.n_ao, dims.eri.n_aux, space.n_act);
    let fits = |e: Option<usize>| e.is_some_and(|e| i32::try_from(e).is_ok());
    if !(fits(n.checked_mul(n)) && fits(q.checked_mul(n).and_then(|x| x.checked_mul(a)))) {
        return Err(Error::unsupported(format!(
            "{}: {n} AOs and {q} aux functions over {a} active orbitals pass a 32-bit extent",
            S::NAME
        )));
    }
    let eri = shared.options::<EriStep>();
    EriManager::active_space_fits(&dims.eri, (n, a), eri.ring, eri.mem_per_gpu)?;
    let (sets, spaces) = casci::determinants(a, space.electrons, spec.as_ref())?;
    let dipoles = match (&spec, shared.config.input.as_deref()) {
        (Some(spec), Some(input)) if transition_dipoles => {
            Some(Dipoles::new(input, budget, (&space, spec), r)?)
        }
        _ => None,
    };
    let ras = spec.zip(spaces).map(|(spec, (s, e))| (spec, s, e));
    let mut out = CasciOutput {
        space,
        core_energy: 0.0,
        energies: budget.heap(r),
        spin_squares: budget.heap(r),
        rdm1: budget.heap(r * a * a),
        occupations: budget.heap(r * a),
        iterations: 0,
        kept: None,
        dipoles,
        sets,
        ras,
        nroots: r,
        start,
    };
    if keep {
        out.kept = Some((
            budget.device(GPU0, n * n),
            budget.device(GPU0, out.dim() * r),
        ));
    }
    let l = layout(shared, &out, |k| shared.syevd_lwork(budget, k))?;
    budget.scratch(GPU0, Kind::Device, l.device.bytes());
    budget.scratch(GPU0, Kind::Pinned, l.pinned.bytes());
    lock_eri_and_every_gpu(budget);
    Ok(out)
}

/// The `compute` of the CI step `S`, `[casci]`'s or `[rasci]`'s:
/// [`super::CasciStep::compute`]'s.
///
/// # Errors
/// [`super::CasciStep::compute`]'s.
pub(super) fn compute<S: Step<MainBus, Output = CasciOutput, Reads = CiReads>>(
    out: &mut CasciOutput,
    view: &View<'_, MainBus, S>,
    held: &mut Held<'_>,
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
                let file = if out.ras.is_some() {
                    RAS_ORBITALS
                } else {
                    ORBITALS
                };
                read_file::<S>(shared, file, &[n, n], &mut h_c)?;
                let mut start = scratch.device(GPU0, on);
                // Dropped: its host end is a tenant of the lease, and
                // what reads the copy is on the same stream.
                drop(stream.upload(&mut start, h_c)?);
                out.space.rotate(stream, n, &start, &mut c)?;
            }
        }
        let spaces = out.ras.as_ref().map(|(_, s, e)| (s, e));
        l.strings.carve(stream, &out.sets, spaces, scratch)?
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
    if let (Some(dipoles), Some(tenants), Some((spec, _, _))) =
        (out.dipoles.as_mut(), l.dipoles, &out.ras)
    {
        let dipoles = (dipoles, (&out.space, spec));
        let occupied = n * (out.space.n_core + out.space.n_act);
        let states = (part(&c, 0, occupied), body.vectors());
        tenants.run(shared, held.gpu(GPU0), scratch, dipoles, states)?;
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

/// The step's scratch on gpu0: the ordered C, with `start = "input"` the
/// file's orbitals, the strings (over a restricted space the α copy with
/// its tables), the sigma's table, then the body's
/// ([`fb_mcscf::casci::Spans`], the manager call's among them); pinned,
/// the file's host end, the strings' staging, then the body's; last, where
/// they are asked for, the transition dipoles'.
struct Tenants {
    device: Layout,
    pinned: Layout,
    c: Span<f64>,
    start: Option<(Span<f64>, Span<f64>)>,
    strings: Strings,
    sigma: SigmaSpans,
    body: casci::Spans,
    dipoles: Option<dipoles::Tenants>,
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
    let (n, r) = (dims.n_ao, out.nroots);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let c = device.span(n * n);
    let start = (out.start == CasciStart::Input).then(|| (device.span(n * n), pinned.span(n * n)));
    let (na, nb) = space.electrons;
    let strings = Strings::new(&mut device, &mut pinned, &out.sets, na != nb);
    let (alpha, beta) = &out.sets;
    let sigma = match &out.ras {
        None => SigmaSpans::new(&mut device, alpha, beta)?,
        Some((_, s, e)) => SigmaSpans::restricted(&mut device, alpha, beta, (s, e))?,
    };
    let body = casci::Spans::new(
        &mut device,
        &mut pinned,
        &dims.eri,
        (&sigma, &out.sets.0, &out.sets.1),
        (n, space.n_core, space.n_act),
        r,
        lwork,
    )?;
    let dipoles = (out.dipoles.as_ref())
        .map(|d| dipoles::Tenants::new((&mut device, &mut pinned), d, (n, space), r));
    Ok(Tenants {
        device,
        pinned,
        c,
        start,
        strings,
        sigma,
        body,
        dipoles,
    })
}

/// The strings on gpu0 as tenants of a CI step's scratch, `[casci]`'s,
/// `[rasci]`'s, `[casscf]`'s or `[rasscf]`'s: the α set's device copy,
/// and the β's unless the α copy serves both (`N_α = N_β`), each with its
/// staging, `fb-ci`'s `StringSpans` over a CAS; over a restricted space
/// the α copy holds the space's and the extended space's tables
/// ([`DeviceStringSet::upload_space`]), which every launch reads.
pub(crate) struct Strings {
    device: (Span<u64>, Option<Span<u64>>),
    staging: (Span<u64>, Option<Span<u64>>),
}

impl Strings {
    /// The copies of `sets` after what `device` and `pinned` hold; the β
    /// set's own copy where `two`.
    pub(crate) fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        (a, b): &(StringSet, StringSet),
        two: bool,
    ) -> Strings {
        let len = DeviceStringSet::staging_len;
        Strings {
            device: (device.span(len(a)), two.then(|| device.span(len(b)))),
            staging: (pinned.span(len(a)), two.then(|| pinned.span(len(b)))),
        }
    }

    /// The copies carved from `scratch` on gpu0 and the uploads of `sets`
    /// enqueued on `stream`, with `spaces`, the space and its extended
    /// space over a restricted one, the α copy's tables; each dropped: its
    /// host end is a tenant of the lease, and what reads the copy is on
    /// the same stream.
    ///
    /// # Errors
    /// An enqueue's failure.
    pub(crate) fn carve<'a>(
        self,
        stream: &fb_core_gpu::device::Stream,
        (a, b): &(StringSet, StringSet),
        spaces: Option<(&CiSpace, &CiSpace)>,
        scratch: &'a Lease<'_>,
    ) -> Result<(DeviceStringSet<'a>, Option<DeviceStringSet<'a>>)> {
        let mut alpha = DeviceStringSet::new(scratch.device(GPU0, self.device.0), a);
        let staging = scratch.pinned(GPU0, self.staging.0);
        drop(match spaces {
            None => alpha.upload(stream, a, staging)?,
            Some(spaces) => alpha.upload_space(stream, a, spaces, staging)?,
        });
        let beta = match (self.device.1, self.staging.1) {
            (Some(on), Some(staging)) => {
                let mut beta = DeviceStringSet::new(scratch.device(GPU0, on), b);
                drop(beta.upload(stream, b, scratch.pinned(GPU0, staging))?);
                Some(beta)
            }
            _ => None,
        };
        Ok((alpha, beta))
    }
}
