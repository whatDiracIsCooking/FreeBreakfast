//! `nevpt2_response` (`docs/nevpt2_gradient.md`, "Steps", "The
//! single-state Lagrangian", "What it holds"): the single-state SC- or
//! PC-NEVPT2 Lagrangian of a one-root CASSCF, its Z-vector and the
//! symmetry gate, [`fb_mrpt::nevpt2::lagrangian`]'s, over the CASSCF's
//! solution; the port of `cpp-final:src/pipeline/nevpt2_gradient`'s
//! response half. This module is private, so rustdoc publishes no page
//! for this header; the spec is on [`Nevpt2ResponseStep`]'s page.

pub(crate) mod b_mo;
mod coupling;
pub(in crate::steps::nevpt2) mod dynamic;
mod edge;
mod files;
mod keep;
pub(crate) mod lambda;
pub(in crate::steps::nevpt2) mod nac;
pub(crate) mod options;
mod output;
mod parts;
mod pc_u;
pub(in crate::steps) mod prelude;
mod qd;
mod qd_record;
mod scratch;
mod start;
pub(in crate::steps) mod tenants;
mod uniform;
mod walks;

pub(crate) use coupling::Coupling;
pub(crate) use edge::Gaps;
pub(in crate::steps::nevpt2) use edge::order;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_mrpt::intermediates::Lowerings;
use fb_mrpt::nevpt2::adjoint::Built;
use fb_mrpt::nevpt2::sc_adjoint::EnergyBars;
use files::{files, report};
use keep::keep;
pub(crate) use nac::{solves_state, states as coupling_states};
pub use options::{Nevpt2ResponseStart, Nevpt2ResponseTable};
pub use output::Nevpt2ResponseOutput;
use prelude::{Point, prelude};
pub(in crate::steps::nevpt2) use qd::{derivative_state, multipliers, spectrum};
use tenants::{functional, layout};
use walks::walk_back as walk;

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
use crate::steps::overlap::OverlapStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The `nevpt2_response` step is `[gradient]`'s target beside `[nevpt2]` over
/// a one-root `[casscf]` (`docs/nevpt2_gradient.md`, "Steps").
///
/// It runs on gpu0 under the manager's lock and every GPU's, at the CASSCF's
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
///    on its host end, its granted pieces copied up from it (`b_mo`); these
///    two are `prelude::prelude`, which another step runs over its own lease;
/// 3. [`fb_mrpt::nevpt2::lagrangian::Tenants::lagrangian_rows`] over the
///    `[nevpt2] contraction`'s class walk backwards (SC's
///    [`fb_mrpt::nevpt2::sc_adjoint::class_energies_adjoint`], PC's
///    [`fb_mrpt::nevpt2::pc_adjoint::class_energies_adjoint`] at the energy's floor, 0, or in a Hessian's or a cubic's run `[hessian] pc_floor`,
///    where a class kept below 1e-10 is refused before the solve): E_corr
///    and Φ backwards, z^c, X and A, the Z-vector to `[casscf] response_tolerance` and the
///    symmetry gate, refused past 1e-8 (none under `[nevpt2_response] symmetry_gate = false`).
///
/// Of a QD state in a Hessian's or a cubic's run, the table of divisions comes between
/// H_eff and the Lagrangian (the `edge` module's): the ensemble's edge by
/// one more CI solve over n + 1 roots, and two roots or the edge under
/// 1e-8 Eh refused before any CP solve.
///
/// Of a QD coupling (`[nac]` beside `[nevpt2] quasi_degenerate`), the
/// coupling's three solves in a part of its own, `Coupling`; beside
/// `[gradient]` too, one step solves both over one point: E\[W\]'s walk
/// forward, H_eff and the walk backwards once, QD state K's Lagrangian
/// first, its multipliers and adjoint kept, then the coupling's. Over
/// `[gradient] roots`, each state's in the list's order on the same tenants.
///
/// Its `Output` is (Z, z), z^c, the extra MO adjoint (h̄, Λ, X), the class
/// energies and the diagnostics, one a state, and of a QD state with dynamic weights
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
    type Reads = (EriStep, CoreHamiltonianStep, CasscfStep, OverlapStep);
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
        if let Some((device, pinned)) = prelude::least(shared) {
            on.bytes(EriStep, device, pinned);
        }
    }

    /// On the heap z^c, h̄, X, the class energies and the diagnostics (of a
    /// QD state with dynamic weights the roots' solves and weight terms
    /// among them); Λ a seed's leading rows and B's pieces on gpu0 under
    /// claims (`lambda`'s, `b_mo`'s); on gpu0 Z and z. Its scratch on gpu0 (the
    /// `tenants` module's layout), the files' staging, the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, and past a
    /// 32-bit extent; `InvalidConfig` with no `[eri]`, `[casscf]`'s
    /// refusals, and the layout's.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Nevpt2ResponseOutput> {
        shared.config.refuse_conventional(Self::NAME)?;
        aux_basis::<Self>(shared)?;
        let (space, sets) = space(shared)?;
        let _lowerings = Lowerings::scope();
        let contraction = shared.options::<Nevpt2Step>().contraction;
        let mut t = layout(shared, &space, &sets, contraction == Contraction::Pc, |k| {
            shared.syevd_lwork(budget, k)
        })?;
        start::Spans::new(shared, &mut t.pinned);
        pc_u::span(
            shared,
            &space,
            contraction == Contraction::Pc,
            &mut t.pinned,
        );
        t.declare(budget);
        step_files::declare_staging::<Self>(shared, budget);
        lock_eri_and_every_gpu(budget);
        let dynamic = t.dynamic.is_some();
        output::budget(shared, budget, (&space, &sets), (contraction, dynamic))
    }

    /// The class doc's stages; its scopes `point` and `lagrangian`.
    ///
    /// # Errors
    /// An enqueue's, a copy's or a read's failure, the manager calls', the
    /// walk's (a PC refusal, the step's error; in a Hessian's run a PC class
    /// kept below 1e-10, `Numerical`), of a QD state in a Hessian's or a cubic's run
    /// the edge's solve's and the divisions' (`Numerical` naming two roots,
    /// or the last and the edge, under 1e-8 Eh), z^c's (`Numerical` for a
    /// near-degenerate inactive pair), the Z-vector's past its tolerance
    /// and the gate's, when on, `Numerical` naming the block past 1e-8.
    #[expect(clippy::too_many_lines, reason = "its stages share one lease")]
    fn compute(
        out: &mut Nevpt2ResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let (shared, _lowerings) = (view.shared(), Lowerings::scope());
        let dims = &shared.dims;
        lambda::place(out);
        let mut b_pieces = b_mo::take(out); // beside the `Output` the solves write
        let (space, sets) = space(shared)?;
        let pc = out.contraction == Contraction::Pc;
        let mut t = layout(shared, &space, &sets, pc, |k| held.gpu(GPU0).syevd_lwork(k))?;
        let carried = start::Spans::new(shared, &mut t.pinned);
        let u = pc_u::span(shared, &space, pc, &mut t.pinned);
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
                    mut roots,
                    e_core,
                    sigma,
                    into,
                    integrals,
                    mut relaxed,
                    gradient,
                    diagonal,
                    h_b,
                    active_space,
                    ..
                } = point;
                // B on its host end (`layout`'s), its pieces filled from it, to every reader.
                let (h_mo, mut end) = (integrals.0, Some(h_b));
                let mut b = b_mo::fill(held, &f, &mut end, &mut b_pieces)?;
                let solve = scope!(info, "lagrangian");
                let mut lagrange = t.lagrangian.carve_lent(scratch, active_space);
                let mut info = scratch.device(GPU0, t.walk_info);
                let mut host_info = Some(scratch.pinned(GPU0, t.h_walk_info));
                // SC's kets and norms, or PC's U, one class's at a time.
                let perturbers = if pc { u } else { t.h_perturbers };
                let (mut perturbers, mut dropped) = (scratch.pinned(GPU0, perturbers), [0; 8]);
                let counts = f.counts;
                let uniform = !out.perturbers.is_state_specific();
                let walked_as = (&counts, uniform); // a QD state's, the uniform space's or its own
                // A Hessian's or a cubic's run refuses PC's thin kept classes.
                let hessian = order(&shared.config).is_some();
                roots.1.1 = prelude::parity(shared, &sets);
                let [mut h_bar, _, mut x] = t.adjoint.map(dev); // Λ the `Output`'s
                let (mut h_zo, mut h_zc) =
                    (scratch.pinned(GPU0, t.h_zo), scratch.pinned(GPU0, t.h_zc));
                let last = out.report.len() - 1;
                if let Some(states) = out.qd.as_ref().map(|q| q.states.clone()) {
                    let mult_ediff = shared.options::<Nac<Nevpt2>>().mult_ediff;
                    let solves_state = solves_state(&shared.config);
                    let mut dynamic =
                        (t.dynamic).map(|s| (s.carve(scratch), ((nc, a), (e_core, into))));
                    let mut edge = t.edge.map(|s| s.carve(scratch));
                    let floor = pc.then(|| crate::HessianTable::floor(&shared.config));
                    // The QD point once, the states' and the coupling's.
                    let spectrum = spectrum(
                        &mut lagrange,
                        held,
                        ((h_mo, b.reborrow()), roots, (weights, energies)),
                        (floor, &counts, uniform.then_some(&f)),
                        (&mut host_info, &mut info, &mut perturbers[..]),
                    )?;
                    lagrange.hold_forward(); // h, B and the roots stay put until `roots.keep`
                    // `start = "input"`: the last step's columns here, its ρ H̃'s.
                    let vectors_here = (c, vectors, weights);
                    let carried =
                        start::carry(view, held, (carried, scratch), vectors_here, &spectrum.2)?;
                    if let Some(rho) = carried.as_ref().map(|s| s.rho) {
                        relaxed = relaxed.probed(rho);
                    }
                    let column = |j: usize| carried.as_ref().map(|s| s.column(j));
                    let mut coupling = t.coupling;
                    let mut end = (coupling.as_mut().and_then(|s| s.end.take()))
                        .or(t.end)
                        .map(|span| scratch.pinned(GPU0, span));
                    let mut walked = None;
                    // Each state on the same tenants, the last's walk beside h_PQ's seed
                    // (the uniform space's walks a seed alone).
                    for (at, &k) in states.iter().enumerate().filter(|_| solves_state) {
                        let pq = out.coupling.is_some() && at == last && !uniform;
                        walked = qd::solve(
                            out,
                            &mut lagrange,
                            (manager, (&dims.eri, &shared.basis)),
                            held,
                            ((c, h), (h_mo, b.reborrow()), roots, (weights, energies)),
                            (floor, walked_as, ((at, k, pq), mult_ediff), &mut dynamic),
                            &spectrum,
                            (edge.as_mut(), sigma),
                            (&mut relaxed, diagonal, tolerance, column(at)),
                            (&mut h_bar, &mut x),
                            (&mut h_zo[..], &mut h_zc[..]),
                            (&mut host_info, &mut info, &mut perturbers[..]),
                        )?;
                        // Kept into the `Output` before the next solve takes the same ends.
                        if at < last || out.coupling.is_some() {
                            let ends = (h_zo, h_zc, end.take().expect("an end"));
                            let kept = keep((out, at), false, held, [&h_bar, &x], ends)?;
                            (h_zo, h_zc, end) = (kept.0, kept.1, Some(kept.2));
                        }
                    }
                    if let (Some(spans), Some(staged)) = (coupling, end.take()) {
                        nac::solve(
                            out,
                            (&mut lagrange, (spans, scratch)),
                            (manager, (&dims.eri, &shared.basis)),
                            held,
                            ((c, h), (h_mo, b.reborrow()), roots, (weights, energies)),
                            ((nc, a), (e_core, into)),
                            (floor, &f, mult_ediff, &mut dynamic),
                            (&spectrum, solves_state, walked.take()),
                            (
                                &mut relaxed,
                                diagonal,
                                tolerance,
                                carried.as_ref().map(start::Start::coupling),
                            ),
                            (&mut h_bar, &mut x),
                            (&mut h_zo[..], &mut h_zc[..], staged),
                            (&mut host_info, &mut info, &mut perturbers[..]),
                        )?;
                    }
                    // B's host end, read for the last time, stages the roots' solves.
                    if let (Some((roots, _)), Some(kept)) = (&dynamic, out.kept.as_mut()) {
                        *b.end = Some(roots.keep(held, b.end.take().expect("B is home"), kept)?);
                    }
                } else {
                    let got = lagrange.lagrangian_rows(
                        manager,
                        (&dims.eri, &shared.basis),
                        held,
                        (c, h, h_mo, b.reborrow()),
                        (roots.0, (part(&vectors, 0, dim), roots.1.1)),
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
                        (&mut h_bar, out.lambda[0].rows(), &mut x),
                        (&mut out.zc[..], &mut h_zo[..], &mut h_zc[..]),
                    )?;
                    files::set(out, &got, energies[0], dropped);
                }
                out.rho = relaxed.rho();
                let (coupling, h_b) = (out.coupling.is_some(), b.end.take().expect("B is home"));
                keep((out, last), coupling, held, [&h_bar, &x], (h_zo, h_zc, h_b))?;
                drop(solve);
                out.b_mo = std::mem::take(&mut b_pieces);
                Ok(())
            },
        )?;
        report(out).iter().for_each(|line| log::info!("{line}"));
        Ok(())
    }

    fn load(
        out: &mut Nevpt2ResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        lambda::place(out);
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

/// `nevpt2_response.json`, the multipliers and the extra adjoint (`files`').
impl Entry for Nevpt2ResponseStep {
    type Options = Nevpt2ResponseTable;
    fn files(config: &Config, dims: &Dims) -> Vec<File<Nevpt2ResponseOutput>> {
        files(config, dims)
    }
    fn lines(out: &Nevpt2ResponseOutput, _: &Shared) -> Vec<String> {
        report(out)
    }
}
