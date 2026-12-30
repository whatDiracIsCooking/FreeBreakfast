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

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::{EriManager, PassSize};
use fb_mcscf::hessian::Hessian;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::response_tolerance_for;
#[cfg(doc)]
use fb_mcscf::{fock, nac};

use super::coupling::pair;
pub use super::files::CasscfResponseOutput;
use super::files::{response_files, response_lines};
use super::tenants::{columns, response_layout, space_of};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

mod point;
pub(crate) use point::{Focks, Integrals};
use point::{HostEnds, Point, Sides, active_space, right_hand_sides, solve};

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
        let pass = EriManager::jk_least(
            d,
            (Some(space.n_core + space.n_act), 1),
            PassSize::new(2, eri.ring),
        );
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
    fn compute(
        out: &mut CasscfResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let (space, _) = space_of(shared)?;
        let t = response_layout(shared, &space, &out.sets)?;
        let (casscf, h) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
        let eri = view.read(EriStep);
        let manager = eri.fitted()?;
        let at = Point::new(shared, &space, out, &casscf, &h, manager)?;
        let (m, a, count) = (at.m, at.a, at.count);

        let point = scope!(info, "hessian");
        let strings = (t.strings).carve(held.gpu(GPU0).stream(), &out.sets, scratch)?;
        let strings = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
        let (mut sigma, mut response) = (
            t.sigmas.0.carve(scratch, GPU0),
            t.sigmas.1.carve(scratch, GPU0),
        );
        let mut integrals = Integrals::carve([t.h_eff, t.eri, t.ppaa, t.papa], scratch);
        let mut into = integrals.parts(m, a);
        let ends = HostEnds {
            slab: t.h_slab,
            h_eff: t.h_h_eff,
            eri: t.h_eri,
            sigma: t.h_sigma,
        };
        let e_core = active_space(
            &at,
            held,
            scratch,
            t.active_space,
            ends,
            &mut sigma,
            &mut into,
        )?;

        let (mut gamma, mut gamma2) = (
            scratch.device(GPU0, t.gamma),
            scratch.device(GPU0, t.gamma2),
        );
        let mut focks = Focks::carve(t.matrices, scratch);
        let mut matrices = focks.parts(m, count);
        let mut rhs = scratch.device(GPU0, t.rhs);
        let sides = Sides {
            strings,
            e_core,
            integrals: &into,
            gamma: &mut gamma,
            gamma2: &mut gamma2,
            matrices: &mut matrices,
            rhs: &mut rhs,
            one_hot: &mut out.one_hot,
            rdm: scratch.device(GPU0, t.rdm),
            fock: scratch.device(GPU0, t.fock),
            h_energy: scratch.pinned(GPU0, t.h_energy),
        };
        right_hand_sides(&at, held, sides)?;
        let mut store = scratch.device(GPU0, t.store);
        let (hessian, host) = Hessian::new(
            manager,
            (&shared.dims.eri, &shared.basis),
            held,
            (at.h, at.c, m),
            (at.nc, a),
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
            (at.energies, at.weights, at.vectors),
            (
                part(&matrices.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(response_tolerance_for(at.tolerance));
        drop(point);

        let solving = scope!(info, "solve");
        let gradients = part(&rhs, 0, count * at.solves);
        let system = at.system(&gradients, &host[..count], &sigma, strings.0, strings.1);
        solve(t.solves, scratch, held, &mut relaxed, &system, out, &at)?;
        drop(solving);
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
