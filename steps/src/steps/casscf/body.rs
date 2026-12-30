//! The body the CASSCF steps share, `[casscf]`'s and `[rasscf]`'s: their
//! demands, `mem_budget` and `compute`, over a CAS or a restricted space,
//! in a module of its own beside the steps.

use std::path::PathBuf;

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Step, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::{EriManager, PassSize};
use fb_mcscf::solve::Options;
use fb_mcscf::{casci, ras};

use super::options::CasscfStart;
use super::record::{self, report};
use super::tenants::layout;
use super::{CasscfOutput, CasscfReads};
use crate::bus::{MainBus, Shared};
use crate::files;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::overlap::OverlapStep;
use crate::steps::scf::ScfStep;
use crate::steps::selection::Space;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu, read_file, read_file_in};

/// A CASSCF step's demands, `[casscf]`'s or `[rasscf]`'s, over the space
/// its table names, or none where the table is refused:
/// [`CasscfStep::demands`](super::CasscfStep::demands)'.
pub(super) fn demands<S: Step<MainBus, Reads = CasscfReads>>(
    shared: &Shared,
    space: Result<Space>,
    on: &mut Demands<'_, MainBus, S>,
) {
    if let (Ok(space), Some(_)) = (space, &shared.aux) {
        let (eri, d, n) = (
            shared.options::<EriStep>(),
            &shared.dims.eri,
            shared.dims.n_ao,
        );
        let integrals = EriManager::active_space_least(d, (n, space.n_act), eri.ring);
        let occupied = Some(space.n_core + space.n_act);
        let pass = EriManager::jk_least(d, (occupied, 1), PassSize::new(2, eri.ring));
        on.bytes(EriStep, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }
}

/// The `mem_budget` of the CASSCF step `S`, `[casscf]`'s or `[rasscf]`'s,
/// over `space` and, for `[rasscf]`, its spec and `hold_ras1`, for `nroots` roots from
/// `start`, extrapolated with `[casscf] earlier_input`'s where given: [`CasscfStep::mem_budget`](super::CasscfStep::mem_budget)'s.
///
/// # Errors
/// [`CasscfStep::mem_budget`](super::CasscfStep::mem_budget)'s; [`casci::determinants`]' refusals.
pub(super) fn mem_budget<S: Step<MainBus> + Entry>(
    shared: &Shared,
    budget: &Budget<'_>,
    (space, spec, hold_ras1): (Space, Option<ras::Spec>, bool),
    (r, start, earlier): (usize, CasscfStart, Option<PathBuf>),
) -> Result<CasscfOutput> {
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
    let ras = spec.zip(spaces).map(|(spec, (s, e))| (spec, s, e));
    let dim = ras.as_ref().map_or_else(
        || sets.0.count() * sets.1.count(),
        |(_, s, _)| s.dimension(),
    );
    let out = CasscfOutput {
        c: budget.device(GPU0, n * n),
        vectors: budget.device(GPU0, dim * r),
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
        ras,
        hold_ras1,
        nroots: r,
        start,
        earlier,
        start_gradient_norm: None,
    };
    let l = layout(shared, &out, |k| shared.syevd_lwork(budget, k))?;
    budget.scratch(GPU0, Kind::Device, l.device.bytes());
    budget.scratch(GPU0, Kind::Pinned, l.pinned.bytes());
    files::declare_staging::<S>(shared, budget);
    lock_eri_and_every_gpu(budget);
    Ok(out)
}

/// The `compute` of the CASSCF step `S`, `[casscf]`'s or `[rasscf]`'s, at
/// the table's weights and loop options, a start from `input` read from
/// its orbitals' and CI's files, and with `[casscf] earlier_input` from
/// orbitals extrapolated over two runs' (`Extrapolation`):
/// [`CasscfStep::compute`](super::CasscfStep::compute)'s.
///
/// # Errors
/// [`CasscfStep::compute`](super::CasscfStep::compute)'s.
pub(super) fn compute<S: Step<MainBus, Output = CasscfOutput, Reads = CasscfReads> + Entry>(
    out: &mut CasscfOutput,
    view: &View<'_, MainBus, S>,
    held: &mut Held<'_>,
    scratch: &Lease<'_>,
    ((weights, loop_options), (orbitals, ci_file)): ((&[f64], &Options), (&str, &str)),
) -> Status {
    let shared = view.shared();
    let (n, r) = (shared.dims.n_ao, out.nroots);
    let (scf, h) = (view.read(ScfStep), view.read(CoreHamiltonianStep));
    let eri = view.read(EriStep);
    let manager = eri.fitted()?;
    let l = layout(shared, out, |k| held.gpu(GPU0).syevd_lwork(k))?;
    let block = out.dim() * r;

    // The start in the space's order, and the strings.
    let mut guess = None;
    let strings;
    {
        let gpu = &*held.gpu(GPU0);
        let stream = gpu.stream();
        match l.start {
            None => out.space.rotate(stream, n, scf.c_device(), &mut out.c)?,
            Some(s) => {
                let carries_ci = record::carried::<S>(shared, out)?;
                let mut h_c = scratch.pinned(GPU0, s.h_c);
                read_file::<S>(shared, orbitals, &[n, n], &mut h_c)?;
                let mut c = scratch.device(GPU0, s.c);
                // Each copy is dropped: its host end is a tenant of the
                // lease, and what reads it is on the same stream.
                drop(stream.upload(&mut c, h_c)?);
                out.space.rotate(stream, n, &c, &mut out.c)?;
                let overlap = view.read(OverlapStep);
                let overlap = overlap.s();
                match (s.earlier, &out.earlier) {
                    (Some((c0, h_c0, extrapolation)), Some(dir)) => {
                        let mut h_c0 = scratch.pinned(GPU0, h_c0);
                        read_file_in(dir, orbitals, &[n, n], &mut h_c0)?;
                        drop(stream.upload(&mut c, h_c0)?);
                        let mut c0 = scratch.device(GPU0, c0);
                        out.space.rotate(stream, n, &c, &mut c0)?;
                        stream.copy_device(&mut c, &out.c)?;
                        s.carry.run(gpu, scratch, overlap, &mut out.c)?;
                        extrapolation.run(gpu, scratch, overlap, (&mut c, &mut c0), &mut out.c)?;
                    }
                    _ => s.carry.run(gpu, scratch, overlap, &mut out.c)?,
                }
                if carries_ci {
                    let mut h_ci = scratch.pinned(GPU0, s.h_ci);
                    read_file::<S>(shared, ci_file, &[block / r, r], &mut h_ci)?;
                    let mut ci = scratch.device(GPU0, s.ci);
                    drop(stream.upload(&mut ci, h_ci)?);
                    guess = Some(ci);
                }
            }
        }
        let spaces = out.ras.as_ref().map(|(_, s, e)| (s, e));
        strings = l.strings.carve(stream, &out.sets, spaces, scratch)?;
    }

    let mut tenants = l.body.carve(scratch);
    let looped = scope!(info, "loop");
    let (alpha, beta) = (&strings.0, strings.1.as_ref());
    let (mut sigma, mut response) = (
        l.sigmas.0.carve(scratch, GPU0),
        l.sigmas.1.carve(scratch, GPU0),
    );
    let solution = tenants.solve(
        manager,
        (&shared.dims.eri, &shared.basis),
        held,
        (part(h.h(), 0, n * n), shared.e_nuc),
        (&mut sigma, &mut response),
        (alpha, beta.unwrap_or(alpha)),
        (weights, loop_options),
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
    out.start_gradient_norm = records.first().map(|i| i.gradient_norm);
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
