//! `nevpt2_response` (`docs/nevpt2_gradient.md`, "Steps", "The
//! single-state Lagrangian", "What it holds"): the single-state SC- or
//! PC-NEVPT2 Lagrangian of a one-root CASSCF, its Z-vector and the
//! symmetry gate, [`fb_mcscf::nevpt2::lagrangian`]'s, over the CASSCF's
//! solution; the port of `cpp-final:src/pipeline/nevpt2_gradient`'s
//! response half. This module is private, so rustdoc publishes no page
//! for this header; the spec is on [`Nevpt2ResponseStep`]'s page.

mod coupling;
mod dynamic;
mod files;
mod nac;
pub mod options;
mod qd;
mod tenants;
mod walks;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Lease};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::Hessian;
use fb_mcscf::nevpt2::adjoint::Built;
use fb_mcscf::nevpt2::sc_adjoint::EnergyBars;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::response_tolerance_for;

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
pub use files::Nevpt2ResponseOutput;
use files::{Report, files, report};
pub(crate) use nac::states as coupling_states;
pub use options::Nevpt2ResponseTable;
use tenants::{functional, layout};
use walks::walk_back as walk;

/// The `nevpt2_response` step, `[gradient]`'s target beside `[nevpt2]`
/// over a one-root `[casscf]` (`docs/nevpt2_gradient.md`, "Steps"): on
/// gpu0 under the manager's lock and every GPU's, at the CASSCF's
/// canonical C and root,
///
/// 1. the point as `casscf_response` builds it: the active-space
///    integrals and H₀ into the sigma, the root's γ and Γ, the Fock
///    matrices and g ([`fock::build`]), H ([`Hessian::new`]) and H̃ over it
///    ([`RelaxedHessian`]) at [`response_tolerance_for`] the Z-vector's;
/// 2. h over every orbital, Cᵀ h C by two gemms, and **B over every
///    orbital pair whole**, `[p][q][Q]`, by one `EriManager::transform` of
///    C by C, a tenant of the step's scratch (the page's departure from
///    "Batched only", as the energy's MO blocks);
/// 3. [`fb_mcscf::nevpt2::lagrangian::Tenants::lagrangian`] over the
///    `[nevpt2] contraction`'s class walk backwards (SC's
///    [`fb_mcscf::nevpt2::sc_adjoint::class_energies_adjoint`], PC's
///    [`fb_mcscf::nevpt2::pc_adjoint::class_energies_adjoint`] at the energy's floor, 0): E_corr
///    and Φ backwards, z^c, X and A, the Z-vector to `[casscf]
///    response_tolerance` and the symmetry gate, refused past 1e-8.
///
/// Its `Output` is (Z, z), z^c, the extra MO adjoint (h̄, Λ, X), the class
/// energies and the diagnostics; the plan holds no `nevpt2` energy step.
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

    /// On the heap Z, z, z^c, the class energies and the diagnostics; on
    /// gpu0 h̄, Λ and X. Its scratch on gpu0 (the `tenants` module's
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
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        step_files::declare_staging::<Self>(shared, budget);
        lock_eri_and_every_gpu(budget);
        let count = Pairs::new(n, nc, a)?.count();
        let dim = sets.0.count() * sets.1.count();
        let (r, qd) = qd::budget(shared, budget);
        let coupling = nac::budget(shared, budget, (r, dim, count));
        Ok(Nevpt2ResponseOutput {
            contraction,
            frozen: functional(shared, &space).frozen,
            z_o: budget.device(GPU0, count),
            z_c: budget.device(GPU0, r * dim),
            zc: budget.heap(n * n),
            h_bar: budget.heap(n * n),
            lambda: budget.heap(q * n * n),
            x: budget.heap(n * n),
            classes: budget.heap(8),
            dropped: budget.heap(8),
            report: Report::default(),
            residuals: budget.heap(if t.dynamic.is_some() { r } else { 0 }),
            qd,
            coupling,
        })
    }

    /// The class doc's stages; its scopes `point` and `lagrangian`.
    ///
    /// # Errors
    /// An enqueue's, a copy's or a read's failure, the manager calls', the
    /// walk's (a PC refusal, the step's error), z^c's (`Numerical` for a
    /// near-degenerate inactive pair), the Z-vector's past its tolerance
    /// and the gate's, `Numerical` naming the block past 1e-8.
    #[allow(
        clippy::too_many_lines,
        reason = "the point's pieces, then the Lagrangian"
    )]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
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
        let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
        let (m, dim) = (n, sets.0.count() * sets.1.count());
        let (count, f) = (Pairs::new(m, nc, a)?.count(), functional(shared, &space));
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

        let point = scope!(info, "point");
        let (mut h_mo, mut b_mo, h_b) = (dev(t.h_mo), dev(t.b_mo), scratch.pinned(GPU0, t.h_b));
        let into = (&mut dev(t.t), &mut h_mo, &mut b_mo, h_b);
        let h_b = tenants::integrals(manager, (&dims.eri, &shared.basis), held, (h, c, n), into)?;

        let strings = (t.strings).carve(held.gpu(GPU0).stream(), &sets, scratch)?;
        let strings = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
        let (mut sigma, mut response) = (
            t.sigmas.0.carve(scratch, GPU0),
            t.sigmas.1.carve(scratch, GPU0),
        );
        let (mut h_eff, mut eri_act) = (dev(t.h_eff), dev(t.eri));
        let (mut ppaa, mut papa) = (dev(t.ppaa), dev(t.papa));
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(&mut h_eff, 0, a * a),
            eri: part_mut(&mut eri_act, 0, a.pow(4)),
            ppaa: part_mut(&mut ppaa, 0, m * m * a * a),
            papa: part_mut(&mut papa, 0, m * m * a * a),
        };
        let mut slab = scratch.pinned(GPU0, t.h_slab);
        let e_core = manager.active_space(
            &dims.eri,
            &shared.basis,
            held,
            (h, c, m),
            (nc, a),
            shared.e_nuc,
            (&mut t.active_space.carve(scratch), &mut slab),
            &mut into,
        )?;
        // H₀ into the sigma: (tu|vw) column-major is its row-major order,
        // by its 8-fold symmetry, and h_eff is symmetric.
        let on = held.gpu(GPU0).stream();
        let reads = on
            .download(scratch.pinned(GPU0, t.h_h_eff), &into.h_eff)?
            .join(on.download(scratch.pinned(GPU0, t.h_eri), &into.eri)?)?;
        let (h_h_eff, h_eri) = turn_read!(reads)?;
        let staging = scratch.pinned(GPU0, t.h_sigma);
        drop(sigma.set_integrals(on, e_core, &h_h_eff[..a * a], &h_eri[..a.pow(4)], staging)?);

        let (mut gamma, mut gamma2) = (dev(t.gamma), dev(t.gamma2));
        fb_ci::rdm::rdm12(
            held.gpu(GPU0),
            strings,
            fb_ci::sigma::Layout::Full,
            weights,
            &vectors,
            &mut gamma,
            &mut gamma2,
            &mut dev(t.rdm),
        )?;
        let [inactive, active, generalized, g_packed] = t.matrices;
        let (mut inactive, mut active) = (dev(inactive), dev(active));
        let (mut generalized, mut g_packed) = (dev(generalized), dev(g_packed));
        let mut matrices = Matrices {
            inactive: part_mut(&mut inactive, 0, m * m),
            active: part_mut(&mut active, 0, m * m),
            generalized: part_mut(&mut generalized, 0, m * m),
            gradient: part_mut(&mut g_packed, 0, count),
        };
        let mut fock_scratch = dev(t.fock);
        let (_, _energy_end) = fock::build(
            manager,
            (&dims.eri, &shared.basis),
            held,
            (h, c, m),
            (nc, a),
            (e_core, &into),
            (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
            (&mut fock_scratch, scratch.pinned(GPU0, t.h_energy)),
            &mut matrices,
        )?;
        let gradient = turn_read!(
            (held.gpu(GPU0).stream()).download(scratch.pinned(GPU0, t.h_g), &matrices.gradient)?
        )?;
        let mut store = dev(t.store);
        let (hessian, diagonal) = Hessian::new(
            manager,
            (&dims.eri, &shared.basis),
            held,
            (h, c, m),
            (nc, a),
            &into,
            (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
            &matrices,
            (&mut store, scratch.pinned(GPU0, t.h_hessian)),
        )?;
        let mut responding = t.response.carve(scratch);
        let mut relaxed = RelaxedHessian::new(
            hessian,
            held,
            (&sigma, &mut response),
            strings,
            (energies, weights, vectors),
            (
                part(&matrices.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(response_tolerance_for(tolerance));
        drop(point);

        let solve = scope!(info, "lagrangian");
        let mut lagrange = t.lagrangian.carve(scratch);
        let mut info = scratch.device(GPU0, t.walk_info);
        let mut host_info = Some(scratch.pinned(GPU0, t.h_walk_info));
        let mut dropped = [0u64; 8];
        let counts = f.counts;
        let [mut h_bar, mut lambda, mut x] = t.adjoint.map(dev);
        let (mut h_zo, mut h_zc) = (scratch.pinned(GPU0, t.h_zo), scratch.pinned(GPU0, t.h_zc));
        let integrals = (part(&h_mo, 0, m * m), part(&b_mo, 0, q * m * m));
        if let Some(k) = out.qd.as_ref().map(|q| q.state) {
            let mult_ediff = shared.options::<Nac<Nevpt2>>().mult_ediff;
            let coupling =
                (t.coupling).map(|s| ((s, scratch), ((nc, a), (e_core, &into)), mult_ediff));
            let dynamic = (t.dynamic).map(|s| (s.carve(scratch), ((nc, a), (e_core, &into))));
            qd::solve(
                out,
                &mut lagrange,
                (manager, (&dims.eri, &shared.basis)),
                held,
                ((c, h), integrals, (strings, vectors), (weights, energies)),
                (pc, &counts, k, coupling, dynamic),
                (&mut relaxed, &diagonal[..count], tolerance),
                (&mut h_bar, &mut lambda, &mut x),
                (&mut h_zo[..], &mut h_zc[..]),
                (&mut host_info, &mut info),
            )?;
        } else {
            let got = lagrange.lagrangian(
                manager,
                (&dims.eri, &shared.basis),
                held,
                (c, h, integrals.0, integrals.1),
                (strings, part(&vectors, 0, dim)),
                |gpu, built: &Built<'_>, bars: &mut EnergyBars<'_>, lambda, host, scratch| {
                    walk(
                        pc,
                        (gpu, &counts, built, bars),
                        (lambda, host, scratch),
                        (&mut host_info, &mut info),
                        &mut dropped,
                    )
                },
                (
                    &mut relaxed,
                    &gradient[..count],
                    &diagonal[..count],
                    tolerance,
                ),
                (&mut h_bar, &mut lambda, &mut x),
                (&mut out.zc[..], &mut h_zo[..], &mut h_zc[..]),
            )?;
            files::set(out, &got, energies[0], dropped);
        }
        tenants::keep(out, held, [&h_bar, &lambda, &x], (h_zo, h_zc, h_b))?;
        drop(solve);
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
