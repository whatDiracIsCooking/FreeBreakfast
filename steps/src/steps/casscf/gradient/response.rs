//! `casscf_response` (`docs/casscf_gradient.md`, "Steps", "The state-averaged Lagrangian"): a
//! state average's root is not stationary in the averaged orbitals, so its gradient takes the
//! Z-vector of the CI-relaxed Hessian at the CASSCF's solution, root `[gradient] root`'s g_I
//! its right-hand side, [`fb_mcscf::zvector`]'s one solve (with `[casscf] response_solve =
//! "coupled"` the `coupled` module's); of a
//! coupling (`[nac] states = [I, J]`, "The coupling") g^(IJ), to the
//! tolerance times the gap; with `[casscf] dynamic_weights_beta` ("Dynamic
//! weights") one solve a root at its g_r, the correction u and the mix
//! v = e_I + u's multipliers, of a coupling u for g^(IJ) and one more
//! solve at g^(IJ) + Σ_s u_s g_s (the `dynamic` module's).
//!
//! **Its files** (the parent module's "Their files"), off by default:
//! `casscf_response.json`, `residuals` (each solve's true residual, one a
//! root with dynamic weights, a coupling's last past them), `products`
//! (H̃'s, each solve's), `theta` (Θ, a rotation a pair of roots) and `mix`
//! (v, of a coupling u, empty at fixed weights),
//! which a load reads; `casscf_z_orbital.npy`, z_o over the packed pairs;
//! and `casscf_z_ci.npy`, z_c, `dim × nroots`, root r the column r; with
//! dynamic weights every root's z_r and g_r, `casscf_roots_*.npy`
//! (`files`' `ROOTS`). A load needs `[casscf] load` from the same run, refused when the step is
//! budgeted without it: the multipliers are in that run's CI phases and
//! orbitals, which another CASSCF need not share.

use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Lease};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::Hessian;
use fb_mcscf::nac;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::response_tolerance_for;

use super::coupling::{gap, pair};
use super::dynamic::{Into, Kept, System};
pub use super::files::CasscfResponseOutput;
use super::files::{response_files, response_lines, root};
use super::tenants::{columns, response_layout, space_of};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The `casscf_response` step runs on gpu0 under the manager's lock and every
/// GPU's.
///
/// H̃'s J and K go through the manager on every GPU. Planned where
/// `DfGradient<Casscf>` asks for it, beside a `[casscf]` of more than one
/// root; not in a one-root plan.
#[derive(Clone, Copy)]
pub struct CasscfResponseStep;

impl Step<MainBus> for CasscfResponseStep {
    const NAME: &'static str = "casscf_response";
    type Output = CasscfResponseOutput;
    type Reads = (EriStep, CoreHamiltonianStep, CasscfStep);
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CasscfResponseOutput> {
        &bus.casscf_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The CASSCF's own calls' least: the active-space integrals' and the
    /// pass of two densities over the occupied orbitals, H's and H̃'s.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        let (Ok((space, _)), Some(_)) = (space_of(shared), &shared.aux) else {
            return;
        };
        let (eri, d) = (shared.options::<EriStep>(), &shared.dims.eri);
        let integrals = EriManager::active_space_least(d, (d.n_ao, space.n_act), eri.ring);
        let pass = EriManager::jk_least(d, (Some(space.n_core + space.n_act), 1), (2, eri.ring));
        on.bytes(EriStep, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    /// On gpu0 z_o and z_c; Θ, v, the reports, every root's z_r and g_r
    /// on the heap. Its scratch
    /// on gpu0 (the `tenants` module's layout: the strings, the two sigmas'
    /// tables, [`EriManager::active_space`]'s and, with dynamic weights,
    /// every root's z), the files' staging, the manager's lock and every
    /// GPU's.
    ///
    /// # Errors
    /// `InvalidConfig` for a load beside a `[casscf]` that does not load;
    /// `Unsupported` beside `[eri] mode = "conventional"`; `InvalidConfig`
    /// with no `[eri]`, and `[casscf]`'s refusals
    /// ([`fb_ci::sigma::SigmaSpans::new`]'s).
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasscfResponseOutput> {
        // z_c is in the writing run's CI phases and z_o in its orbitals,
        // which another CASSCF need not reproduce: only that run's CASSCF,
        // loaded beside it, is sure to share them.
        if shared.options::<Self>().load && !shared.options::<CasscfStep>().load {
            return Err(Error::config(format!(
                "[{}] load = true beside a [casscf] that does not load: the multipliers are in \
                 the CI phases and orbitals of the run that wrote them, which another CASSCF \
                 need not share; set [casscf] load = true from the same run",
                Self::TABLE
            )));
        }
        shared.config.refuse_conventional(Self::NAME)?;
        aux_basis::<Self>(shared)?;
        let (space, sets) = space_of(shared)?;
        let dims = &shared.dims;
        let (n, a, r) = (
            dims.n_ao,
            space.n_act,
            shared.options::<CasscfStep>().nroots,
        );
        let count = Pairs::new(n, space.n_core, a)?.count();
        let t = response_layout(shared, &space, &sets)?;
        let dynamic = shared.options::<CasscfStep>().dynamic_weights()?.is_some();
        let solves = columns(r, dynamic, pair(&shared.config).is_some());
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        files::declare_staging::<Self>(shared, budget);
        lock_eri_and_every_gpu(budget);
        let dim = sets.0.count() * sets.1.count();
        Ok(CasscfResponseOutput {
            z_o: budget.device(GPU0, count),
            z_c: budget.device(GPU0, dim * r),
            theta: budget.heap(r * (r - 1) / 2),
            residuals: budget.heap(solves),
            products: budget.heap(solves),
            mix: budget.heap(if dynamic { r } else { 0 }),
            one_hot: budget.heap(r),
            roots: [count, dim * r, r.saturating_sub(1) * r / 2, count]
                .map(|len| budget.heap(if dynamic { len * r } else { 0 })),
            sets,
        })
    }

    /// At the CASSCF's canonical C and roots: the active-space integrals
    /// and H₀ into the sigma, root I's g_I ([`fock::build`] at its own
    /// RDMs) or a coupling's g^(IJ) ([`nac::transition_gradient`] at the
    /// pair's symmetrized transition RDMs), H at the weighted RDMs
    /// ([`Hessian::new`]), H̃ over it with its response at
    /// [`response_tolerance_for`] the solve's, its probe column and the
    /// Z-vector ([`fb_mcscf::zvector::Tenants::solve`]) to `[casscf]
    /// response_tolerance`, a coupling's by [`nac::tolerance`]; with
    /// dynamic weights every root's g_r (then a coupling's g^(IJ)), each
    /// root's solve, u and the mix or a coupling's last solve (the
    /// `dynamic` module's) in the one solve's place, every solve to the
    /// one tolerance. Its scopes `hessian` and `solve`.
    ///
    /// # Errors
    /// `Unsupported` for a gap under 1e-10 without `[nac] mult_ediff`; an
    /// enqueue's, a copy's or a read's failure, the manager calls', the
    /// probe's `Divergence` for a saddle (naming its `p·Ap`) and the
    /// solve's (`Divergence`, `MaxIterationsExceeded`); with dynamic
    /// weights `Numerical` naming β for a singular `1 + M W′ᵀ`.
    #[expect(clippy::too_many_lines, reason = "the point's pieces, then the solve")]
    fn compute(
        out: &mut CasscfResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let (space, _) = space_of(shared)?;
        let (roots, pair) = (out.one_hot.len(), pair(&shared.config));
        let t = response_layout(shared, &space, &out.sets)?;
        // The right-hand sides: the functional's, or every root's g_r and
        // a coupling's g^(IJ) past them; v with dynamic weights alone.
        let (solves, dynamic) = (out.residuals.len(), !out.mix.is_empty());
        let (n, a, nc) = (dims.n_ao, space.n_act, space.n_core);
        let m = n;
        let (dim, count) = (
            out.sets.0.count() * out.sets.1.count(),
            Pairs::new(m, nc, a)?.count(),
        );
        let block = dim * roots;
        let (casscf, h) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
        let eri = view.read(EriStep);
        let manager = eri.fitted()?;
        let (h, c) = (part(h.h(), 0, n * n), part(casscf.c(), 0, n * m));
        let vectors = part(casscf.vectors(), 0, block);
        let tolerance = shared.options::<CasscfStep>().response_tolerance;
        let tolerance = match pair {
            Some(pair) => nac::tolerance(tolerance, gap(&shared.config, casscf.energies(), pair)?),
            None => tolerance,
        };
        let root = root(&shared.config);

        let point = scope!(info, "hessian");
        let strings = (t.strings).carve(held.gpu(GPU0).stream(), &out.sets, scratch)?;
        let strings = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
        let (mut sigma, mut response) = (
            t.sigmas.0.carve(scratch, GPU0),
            t.sigmas.1.carve(scratch, GPU0),
        );
        let (mut h_eff, mut eri_act) = (scratch.device(GPU0, t.h_eff), scratch.device(GPU0, t.eri));
        let (mut ppaa, mut papa) = (scratch.device(GPU0, t.ppaa), scratch.device(GPU0, t.papa));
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

        let (mut gamma, mut gamma2) = (
            scratch.device(GPU0, t.gamma),
            scratch.device(GPU0, t.gamma2),
        );
        let [inactive, active, generalized, g_packed] = t.matrices;
        let (mut inactive, mut active) =
            (scratch.device(GPU0, inactive), scratch.device(GPU0, active));
        let (mut generalized, mut g_packed) = (
            scratch.device(GPU0, generalized),
            scratch.device(GPU0, g_packed),
        );
        let mut matrices = Matrices {
            inactive: part_mut(&mut inactive, 0, m * m),
            active: part_mut(&mut active, 0, m * m),
            generalized: part_mut(&mut generalized, 0, m * m),
            gradient: part_mut(&mut g_packed, 0, count),
        };
        let (mut fock_scratch, mut rdm_scratch) =
            (scratch.device(GPU0, t.fock), scratch.device(GPU0, t.rdm));
        let mut h_energy = scratch.pinned(GPU0, t.h_energy);
        let mut rhs = scratch.device(GPU0, t.rhs);
        // g_I at root I's RDMs, g^(IJ) at the pair's or every g_r at its
        // root's (then g^(IJ), the last column), then F at the weighted
        // ones, H's.
        for at in 0..=solves {
            out.one_hot.fill(0.0);
            out.one_hot[if dynamic { at % roots } else { root }] = 1.0;
            let weights = [&out.one_hot[..], casscf.weights()][usize::from(at == solves)];
            match pair.filter(|_| at + 1 == solves) {
                Some((bra, ket)) => rdm::trans_rdm12(
                    held.gpu(GPU0),
                    strings,
                    CiLayout::Full,
                    &part(&vectors, bra * dim, dim),
                    &part(&vectors, ket * dim, dim),
                    &mut gamma,
                    &mut gamma2,
                    &mut rdm_scratch,
                ),
                None => rdm::rdm12(
                    held.gpu(GPU0),
                    strings,
                    CiLayout::Full,
                    weights,
                    &vectors,
                    &mut gamma,
                    &mut gamma2,
                    &mut rdm_scratch,
                ),
            }?;
            (_, h_energy) = fock::build(
                manager,
                (&dims.eri, &shared.basis),
                held,
                (h, c, m),
                (nc, a),
                (e_core, &into),
                (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
                (&mut fock_scratch, h_energy),
                &mut matrices,
            )?;
            match (at < solves, pair.filter(|_| at + 1 == solves)) {
                (true, None) => (held.gpu(GPU0).stream()).copy_device(
                    &mut part_mut(&mut rhs, at * count, count),
                    &matrices.gradient,
                )?,
                (true, Some(_)) => nac::transition_gradient(
                    held.gpu(GPU0),
                    (m, nc),
                    &part(&matrices.inactive, 0, m * m),
                    &part(&matrices.gradient, 0, count),
                    &mut part_mut(&mut rhs, at * count, count),
                )?,
                (false, _) => (),
            }
        }
        let mut store = scratch.device(GPU0, t.store);
        let (hessian, host) = Hessian::new(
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
            (casscf.energies(), casscf.weights(), vectors),
            (
                part(&matrices.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(response_tolerance_for(tolerance));
        drop(point);

        let solve = scope!(info, "solve");
        t.solves.solve(
            scratch,
            held,
            &mut relaxed,
            &System {
                gradients: &part(&rhs, 0, count * solves),
                diagonal: &host[..count],
                tolerance,
                energies: casscf.energies(),
                root,
                sigma: &sigma,
                alpha: strings.0,
                beta: strings.1,
                vectors: &vectors,
            },
            Into {
                z_o: &mut part_mut(&mut out.z_o, 0, count),
                z_c: &mut part_mut(&mut out.z_c, 0, block),
                theta: &mut out.theta,
                v: &mut out.mix,
                kept: Kept::new(out.roots.each_mut().map(|k| &mut k[..])),
                residuals: &mut out.residuals,
                products: &mut out.products,
            },
        )?;
        drop(solve);
        Ok(())
    }

    fn load(
        out: &mut CasscfResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CasscfResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// `casscf_response.json`, `casscf_z_orbital.npy` and `casscf_z_ci.npy`
/// (the module doc's "Its files").
impl Entry for CasscfResponseStep {
    type Options = crate::StepTable;

    fn files(config: &Config, dims: &Dims) -> Vec<File<CasscfResponseOutput>> {
        response_files(config, dims)
    }

    fn lines(out: &CasscfResponseOutput, shared: &Shared) -> Vec<String> {
        response_lines(out, shared)
    }
}
