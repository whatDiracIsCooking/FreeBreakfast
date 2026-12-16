//! `nevpt2_response` (`docs/nevpt2_gradient.md`, "Steps", "The
//! single-state Lagrangian", "What it holds"): the single-state SC- or
//! PC-NEVPT2 Lagrangian of a one-root CASSCF, its Z-vector and the
//! symmetry gate, [`fb_mcscf::nevpt2::lagrangian`]'s, over the CASSCF's
//! solution; the port of `cpp-final:src/pipeline/nevpt2_gradient`'s
//! response half. This module is private, so rustdoc publishes no page
//! for this header; the spec is on [`Nevpt2ResponseStep`]'s page.

mod coupling;
pub(in crate::steps::nevpt2) mod dynamic;
mod edge;
mod files;
pub(in crate::steps::nevpt2) mod nac;
pub mod options;
mod parts;
pub(in crate::steps) mod prelude;
mod qd;
mod qd_record;
pub(in crate::steps) mod tenants;
mod walks;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::EriManager;
use fb_mcscf::nevpt2::adjoint::{BMo, Built};
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;
use fb_mcscf::orbital_pairs::Pairs;

use super::Nevpt2Step;
use super::options::Contraction;
use super::tenants::space;
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self as step_files, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::densities::Nevpt2;
use crate::steps::eri::EriStep;
use crate::steps::nac::Nac;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};
pub(crate) use coupling::Coupling;
pub(crate) use edge::Gaps;
pub use files::Nevpt2ResponseOutput;
use files::{Report, files, report};
pub(crate) use nac::states as coupling_states;
pub use options::Nevpt2ResponseTable;
use prelude::{Point, prelude};
pub(in crate::steps::nevpt2) use qd::multipliers;
use tenants::{functional, layout};
use walks::walk_back as walk;

/// The `nevpt2_response` step, `[gradient]`'s target beside `[nevpt2]`
/// over a one-root `[casscf]` (`docs/nevpt2_gradient.md`, "Steps"): on
/// gpu0 under the manager's lock and every GPU's, at the CASSCF's
/// canonical C and root,
///
/// 1. the point as `casscf_response` builds it: the active-space
///    integrals and H₀ into the sigma, the root's γ and Γ, the Fock
///    matrices and g ([`fock::build`](fb_mcscf::fock::build)), H
///    ([`Hessian::new`](fb_mcscf::hessian::Hessian::new)) and H̃ over it
///    ([`RelaxedHessian`](fb_mcscf::relaxed_hessian::RelaxedHessian)) at
///    [`response_tolerance_for`](fb_mcscf::zvector::response_tolerance_for)
///    the Z-vector's;
/// 2. h over every orbital, Cᵀ h C by two gemms, and B over every
///    orbital pair, `[p][q][Q]`, by one `EriManager::transform` of C by C,
///    on its host end alone; these two are `prelude::prelude`, which
///    another step runs over its own lease;
/// 3. [`fb_mcscf::nevpt2::lagrangian::Tenants::lagrangian_rows`] over the
///    `[nevpt2] contraction`'s class walk backwards (SC's
///    [`fb_mcscf::nevpt2::sc_adjoint::class_energies_adjoint`], PC's
///    [`fb_mcscf::nevpt2::pc_adjoint::class_energies_adjoint`] at the energy's floor, 0, or in a Hessian's run `[hessian] pc_floor`,
///    where a class kept below 1e-10 is refused before the solve): E_corr
///    and Φ backwards, z^c, X and A, the Z-vector to `[casscf]
///    response_tolerance` and the symmetry gate, refused past 1e-8.
///
/// Of a QD state in a Hessian's run, the table of divisions comes between
/// H_eff and the Lagrangian (the `edge` module's): the ensemble's edge by
/// one more CI solve over n + 1 roots, and two roots or the edge under
/// 1e-8 Eh refused before any CP solve.
///
/// Its `Output` is (Z, z), z^c, the extra MO adjoint (h̄, Λ, X), the class
/// energies and the diagnostics, and of a QD state with dynamic weights
/// every root's own solve and the weight terms p, a, q and u
/// ([`Nevpt2ResponseOutput::roots`], [`Nevpt2ResponseOutput::weight_terms`]);
/// the plan holds no `nevpt2` energy step.
///
/// | Exploit | Answer |
/// |---|---|
/// | Other steps beside it | declined: it reads the CASSCF's solution, so it runs after it |
/// | Host compute beside its device work | declined: the host work is the walks' finish and z^c's division, each reading what was just walked |
/// | Transfers beside compute | declined: B's transform and Λ's half-transform are the manager's, which ring their own |
/// | More cards | the manager's passes span every GPU; the walks are gpu0's, a later milestone's split (`docs/nevpt2_gradient.md`, "The decisions") |
/// | Lower precision | declined: fp64 alone, as the gradient it feeds |
/// | An inner graph | the manager's |
#[derive(Clone, Copy)]
pub struct Nevpt2ResponseStep;

impl Step<MainBus> for Nevpt2ResponseStep {
    const NAME: &'static str = "nevpt2_response";
    type Output = Nevpt2ResponseOutput;
    type Reads = (EriStep, CoreHamiltonianStep, CasscfStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<Nevpt2ResponseOutput> {
        &bus.nevpt2_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its calls' least: the active-space integrals', the pass of two
    /// densities over the occupied orbitals (F^I's, H's and the gate's),
    /// B's transform of C by C and Λ's half-transform over every orbital.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let (Ok((space, _)), Some(_)) = (space(shared), &shared.aux) else {
            return;
        };
        let (eri, d) = (shared.options::<EriStep>(), &shared.dims.eri);
        let m = d.n_ao;
        let calls = [
            EriManager::active_space_least(d, (m, space.n_act), eri.ring),
            EriManager::jk_least(d, (Some(space.n_core + space.n_act), 1), (2, eri.ring)),
            EriManager::transform_least(d, (m, m)),
            EriManager::lambda_least(d, (m, m)),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)));
        on.bytes(EriStep, device, pinned);
    }

    /// On the heap z^c, h̄, Λ, X, the class energies and the diagnostics
    /// (of a QD state with dynamic weights the roots' solves and weight
    /// terms among them),
    /// Λ formed there, never whole on gpu0; on gpu0 Z and z. Its scratch on gpu0 (the `tenants` module's
    /// layout), the files' staging, the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, and past a
    /// 32-bit extent; `InvalidConfig` with no `[eri]`, `[casscf]`'s
    /// refusals, and the layout's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Nevpt2ResponseOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        aux_basis::<Self>(shared)?;
        let (space, sets) = space(shared)?;
        let (d, a, nc) = (&shared.dims, space.n_act, space.n_core);
        let (n, q) = (d.n_ao, d.eri.n_aux);
        let contraction = shared.options::<Nevpt2Step>().contraction;
        let t = layout(shared, &space, &sets, contraction == Contraction::Pc, |k| {
            shared.syevd_lwork(budget, k)
        })?;
        t.declare(budget);
        step_files::declare_staging::<Self>(shared, budget);
        lock_eri_and_every_gpu(budget);
        let count = Pairs::new(n, nc, a)?.count();
        let dim = sets.0.count() * sets.1.count();
        let (r, qd) = qd::budget(shared, budget);
        let coupling = nac::budget(shared, budget, (r, dim, count, q));
        // A coupling's multipliers and adjoint are h_PQ's, its own; the
        // state's are then empty.
        let state = usize::from(coupling.is_none());
        Ok(Nevpt2ResponseOutput {
            contraction,
            frozen: functional(shared, &space).frozen,
            z_o: budget.device(GPU0, state * count),
            z_c: budget.device(GPU0, state * r * dim),
            zc: budget.heap(state * n * n),
            h_bar: budget.heap(state * n * n),
            lambda: budget.heap(state * q * n * n),
            x: budget.heap(state * n * n),
            classes: budget.heap(8),
            dropped: budget.heap(8),
            report: Report::default(),
            residuals: budget.heap(if t.dynamic.is_some() { r } else { 0 }),
            kept: dynamic::kept::Kept::budget(&shared.config, budget, (r, dim, count)),
            qd,
            coupling,
        })
    }

    /// The class doc's stages; its scopes `point` and `lagrangian`.
    ///
    /// # Errors
    /// An enqueue's, a copy's or a read's failure, the manager calls', the
    /// walk's (a PC refusal, the step's error; in a Hessian's run a PC class
    /// kept below 1e-10, `Numerical`), of a QD state in a Hessian's run
    /// the edge's solve's and the divisions' (`Numerical` naming two roots,
    /// or the last and the edge, under 1e-8 Eh), z^c's (`Numerical` for a
    /// near-degenerate inactive pair), the Z-vector's past its tolerance
    /// and the gate's, `Numerical` naming the block past 1e-8.
    fn compute(
        out: &mut Nevpt2ResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let (space, sets) = space(shared)?;
        let pc = out.contraction == Contraction::Pc;
        let t = layout(shared, &space, &sets, pc, |k| held.gpu(GPU0).syevd_lwork(k))?;
        let (n, a, nc) = (dims.n_ao, space.n_act, space.n_core);
        let (m, dim) = (n, sets.0.count() * sets.1.count());
        let f = functional(shared, &space);
        let (casscf, h, eri) = (
            view.read(CasscfStep),
            view.read(CoreHamiltonianStep),
            view.read(EriStep),
        );
        let manager = eri.fitted()?;
        let (h, c) = (part(h.h(), 0, n * n), part(casscf.c(), 0, n * m));
        let (weights, energies) = (casscf.weights(), casscf.energies());
        let vectors = part(casscf.vectors(), 0, weights.len() * dim);
        let tolerance = shared.options::<CasscfStep>().response_tolerance;
        let dev = |span| scratch.device(GPU0, span);
        prelude(
            (manager, (&dims.eri, &shared.basis)),
            held,
            (t.prelude, scratch),
            ((h, c, m), (nc, a), shared.e_nuc),
            (&sets, (energies, weights, vectors), tolerance),
            |held, point| {
                let Point {
                    strings,
                    e_core,
                    sigma,
                    into,
                    integrals,
                    mut relaxed,
                    gradient,
                    diagonal,
                    mut h_b,
                } = point;
                // B on its host end alone (`layout`'s), which the builders
                // and z^c read a batch at a time.
                let (m2, q) = (m * m, dims.eri.n_aux);
                let integrals = (integrals.0, BMo::Host(&h_b[..q * m2]));
                let solve = scope!(info, "lagrangian");
                let mut lagrange = t.lagrangian.carve(scratch);
                let mut info = scratch.device(GPU0, t.walk_info);
                let mut host_info = Some(scratch.pinned(GPU0, t.h_walk_info));
                let mut dropped = [0u64; 8];
                let counts = f.counts;
                // A Hessian's run refuses PC's thin kept classes in the walk,
                // before the Lagrangian is solved.
                let hessian =
                    (shared.config).written::<crate::steps::hessian::sum::Hessian<crate::Scf>>();
                // Λ on the host, the `Output`'s (`layout`'s leaves it no span
                // on gpu0).
                let [mut h_bar, _, mut x] = t.adjoint.map(dev);
                let (mut h_zo, mut h_zc) =
                    (scratch.pinned(GPU0, t.h_zo), scratch.pinned(GPU0, t.h_zc));
                if let Some(k) = out.qd.as_ref().map(|q| q.state) {
                    let mult_ediff = shared.options::<Nac<Nevpt2>>().mult_ediff;
                    let coupling =
                        (t.coupling).map(|s| ((s, scratch), ((nc, a), (e_core, into)), mult_ediff));
                    let mut dynamic =
                        (t.dynamic).map(|s| (s.carve(scratch), ((nc, a), (e_core, into))));
                    let mut edge = t.edge.map(|s| s.carve(scratch));
                    let floor = pc.then(|| crate::HessianTable::floor(&shared.config));
                    qd::solve(
                        out,
                        &mut lagrange,
                        (manager, (&dims.eri, &shared.basis)),
                        held,
                        ((c, h), integrals, (strings, vectors), (weights, energies)),
                        (floor, &counts, k, coupling, &mut dynamic),
                        (edge.as_mut(), sigma),
                        (&mut relaxed, diagonal, tolerance),
                        (&mut h_bar, &mut x),
                        (&mut h_zo[..], &mut h_zc[..]),
                        (&mut host_info, &mut info),
                    )?;
                    // B's host end, read for the last time, stages the roots' solves.
                    if let (Some((roots, _)), Some(kept)) = (&dynamic, out.kept.as_mut()) {
                        h_b = roots.keep(held, h_b, kept)?;
                    }
                } else {
                    let got = lagrange.lagrangian_rows(
                        manager,
                        (&dims.eri, &shared.basis),
                        held,
                        (c, h, integrals.0, integrals.1),
                        (strings, part(&vectors, 0, dim)),
                        |gpu,
                         built: &Built<'_>,
                         source,
                         bars: &mut EnergyBars<'_>,
                         lambda,
                         host,
                         scratch| {
                            walk(
                                (pc, crate::HessianTable::floor(&shared.config), hessian),
                                (gpu, &counts, (built, source), bars),
                                (lambda, host, scratch),
                                (&mut host_info, &mut info),
                                &mut dropped,
                            )
                        },
                        (&mut relaxed, gradient, diagonal, tolerance),
                        (&mut h_bar, &mut out.lambda[..], &mut x),
                        (&mut out.zc[..], &mut h_zo[..], &mut h_zc[..]),
                    )?;
                    files::set(out, &got, energies[0], dropped);
                }
                keep(out, held, [&h_bar, &x], (h_zo, h_zc, h_b))?;
                drop(solve);
                Ok(())
            },
        )?;
        for line in report(out) {
            log::info!("{line}");
        }
        Ok(())
    }

    fn load(
        out: &mut Nevpt2ResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        step_files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &Nevpt2ResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        step_files::write(out, view, held, streams, scratch)
    }
}

/// The Lagrangian's Z and z up into `out` from their host ends, and the
/// sums' h̄ and X down into it through `end`, each read waited on, the
/// state's or of a coupling h_PQ's ([`Coupling::h_pq`]); Λ is already
/// there, formed on the host.
///
/// # Errors
/// A copy's or a read's failure.
fn keep(
    out: &mut Nevpt2ResponseOutput,
    held: &mut fb_core_gpu::flow::Held<'_>,
    adjoint: [&DeviceScratch<'_, f64>; 2],
    (z_o, z_c, mut end): (
        PinnedScratch<'_, f64>,
        PinnedScratch<'_, f64>,
        PinnedScratch<'_, f64>,
    ),
) -> fb_core::error_handling::Status {
    let on = held.gpu(crate::steps::GPU0).stream();
    let (to_o, to_c, h_bar, x) = match out.coupling.as_mut() {
        Some(k) => {
            let h = &mut k.h_pq;
            (&mut h.z_o, &mut h.z_c, &mut h.h_bar, &mut h.x)
        }
        None => (&mut out.z_o, &mut out.z_c, &mut out.h_bar, &mut out.x),
    };
    // Dropped: each host end is a tenant of the lease, and what reads
    // the copy is on the same stream or past the step-end sync.
    drop(on.upload(to_o, z_o)?);
    drop(on.upload(to_c, z_c)?);
    for (from, to) in adjoint.into_iter().zip([h_bar, x]) {
        let len = to.len();
        end = turn_read!(on.download(end, &fb_core_gpu::device::part(from, 0, len))?)?;
        to.copy_from_slice(&end[..len]);
    }
    Ok(())
}

/// `nevpt2_response.json`, the multipliers and the extra adjoint (the
/// `files` module's).
impl Entry for Nevpt2ResponseStep {
    type Options = Nevpt2ResponseTable;

    fn files(config: &Config, dims: &Dims) -> Vec<File<Nevpt2ResponseOutput>> {
        files(config, dims)
    }

    fn lines(out: &Nevpt2ResponseOutput, _: &Shared) -> Vec<String> {
        report(out)
    }
}
