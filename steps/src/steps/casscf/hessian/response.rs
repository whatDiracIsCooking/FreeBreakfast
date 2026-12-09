//! `casscf_hessian_response` (`docs/casscf_hessian.md`, "The
//! state-specific Hessian", "Steps"): the 3 n_atom CP-CASSCF columns λ^x
//! of `casscf_df_hessian`'s right-hand sides by
//! [`fb_mcscf::zvector::BlockTenants::solve`]'s block solve on gpu0, and
//! the response `E_xλ λ^y`.
//!
//! **Its files** (the parent module's "Its files"), off by default:
//! `casscf_hessian_response.json`, `rho` (the probe column's Rayleigh
//! quotient), `products` and `residuals` (each column's products of H̃ and
//! unreduced residual), which a load reads; `casscf_response_hessian.npy`,
//! the response, `3 n_atom × 3 n_atom` in C order;
//! `casscf_lambda_orbital.npy`, λ_o, the packed pairs × `3 n_atom`; and
//! `casscf_lambda_ci.npy`, λ_c, `dim × 3 n_atom`, each Fortran. A load
//! needs `[casscf] load` from the same run, refused when the step is
//! budgeted without it: λ is in that run's CI phases and orbitals, which
//! another CASSCF need not share.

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
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::{Lambda, response_tolerance_for};

use super::df::CasscfDfHessianStep;
pub use super::files::CasscfHessianResponseOutput;
use super::files::response_files;
use super::tenants::{cp_columns, cp_layout};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::space_of;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The `casscf_hessian_response` step: on gpu0 under the manager's lock
/// and every GPU's, H̃'s J and K through the manager on every GPU.
#[derive(Clone, Copy)]
pub struct CasscfHessianResponseStep;

impl Step<MainBus> for CasscfHessianResponseStep {
    const NAME: &'static str = "casscf_hessian_response";
    type Output = CasscfHessianResponseOutput;
    type Reads = (
        EriStep,
        CoreHamiltonianStep,
        CasscfStep,
        CasscfDfHessianStep,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CasscfHessianResponseOutput> {
        &bus.casscf_hessian_response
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

    /// λ, the response and the reports on the heap. Its scratch on gpu0
    /// (the `tenants` module's layout at
    /// its batch of columns), the files' staging, the manager's lock and
    /// every GPU's.
    ///
    /// # Errors
    /// `InvalidConfig` for a load beside a `[casscf]` that does not load;
    /// `Unsupported` beside `[eri] mode = "conventional"` and for a
    /// `[casscf]` of more than one root; `InvalidConfig` with no `[eri]`,
    /// and `[casscf]`'s refusals.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasscfHessianResponseOutput> {
        // λ_c is in the writing run's CI phases and λ_o in its orbitals,
        // which another CASSCF need not reproduce.
        if shared.options::<Self>().load && !shared.options::<CasscfStep>().load {
            return Err(Error::config(format!(
                "[{}] load = true beside a [casscf] that does not load: λ is in the CI phases \
                 and orbitals of the run that wrote it, which another CASSCF need not share; \
                 set [casscf] load = true from the same run",
                Self::TABLE
            )));
        }
        shared.config.refuse_conventional(Self::NAME)?;
        aux_basis::<Self>(shared)?;
        let (space, sets) = space_of(shared)?;
        let roots = shared.options::<CasscfStep>().nroots;
        if roots != 1 {
            return Err(Error::unsupported(format!(
                "the {} step: [casscf] nroots = {roots}: a state average's root has no \
                 Hessian yet, only a single root's",
                Self::NAME
            )));
        }
        let dims = &shared.dims;
        let columns = cp_columns(shared).unwrap_or(1);
        let t = cp_layout(dims, &space, &sets, columns)?;
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        files::declare_staging::<Self>(shared, budget);
        lock_eri_and_every_gpu(budget);
        let n3 = 3 * dims.n_atom;
        let count = Pairs::new(dims.n_ao, space.n_core, space.n_act)?.count();
        let dim = sets.0.count() * sets.1.count();
        Ok(CasscfHessianResponseOutput {
            lambda_orbital: budget.heap(n3 * count),
            lambda_ci: budget.heap(n3 * dim),
            response: budget.heap(n3 * n3),
            products: budget.heap(n3),
            residuals: budget.heap(n3),
            rho: f64::NAN,
            columns,
            sets,
        })
    }

    /// At the CASSCF's canonical C and its root: the active-space
    /// integrals and H₀ into the sigma, the root's RDMs and Fock
    /// matrices, H ([`Hessian::new`]) and H̃ over it with its response at
    /// [`response_tolerance_for`] the solve's, then the block solve of
    /// `casscf_df_hessian`'s right-hand sides to `[casscf]
    /// response_tolerance` and the response on the host. Its scopes
    /// `hessian`, `solve` and `response`.
    ///
    /// # Errors
    /// An enqueue's, a copy's or a read's failure, the manager calls', and
    /// the block solve's: `Divergence` for a singular H̃ or a saddle,
    /// `MaxIterationsExceeded`, passed up with their messages.
    #[allow(clippy::too_many_lines, reason = "the point's pieces, then the solve")]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    fn compute(
        out: &mut CasscfHessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let shared = view.shared();
        let dims = &shared.dims;
        let (space, _) = space_of(shared)?;
        let t = cp_layout(dims, &space, &out.sets, out.columns)?;
        let (n, a, nc) = (dims.n_ao, space.n_act, space.n_core);
        let m = n;
        let dim = out.sets.0.count() * out.sets.1.count();
        let count = Pairs::new(m, nc, a)?.count();
        let (casscf, h) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
        let (eri, stacks) = (view.read(EriStep), view.read(CasscfDfHessianStep));
        let manager = eri.fitted()?;
        let (h, c) = (part(h.h(), 0, n * n), part(casscf.c(), 0, n * m));
        let vectors = part(casscf.vectors(), 0, dim);
        let tolerance = shared.options::<CasscfStep>().response_tolerance;
        let weights = [1.0];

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
        rdm::rdm12(
            held.gpu(GPU0),
            strings,
            CiLayout::Full,
            &weights,
            &vectors,
            &mut gamma,
            &mut gamma2,
            &mut scratch.device(GPU0, t.rdm),
        )?;
        let [inactive, active, generalized, g_packed] =
            t.matrices.map(|span| scratch.device(GPU0, span));
        let (mut inactive, mut active, mut generalized, mut g_packed) =
            (inactive, active, generalized, g_packed);
        let mut matrices = Matrices {
            inactive: part_mut(&mut inactive, 0, m * m),
            active: part_mut(&mut active, 0, m * m),
            generalized: part_mut(&mut generalized, 0, m * m),
            gradient: part_mut(&mut g_packed, 0, count),
        };
        fock::build(
            manager,
            (&dims.eri, &shared.basis),
            held,
            (h, c, m),
            (nc, a),
            (e_core, &into),
            (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
            (
                &mut scratch.device(GPU0, t.fock),
                scratch.pinned(GPU0, t.h_energy),
            ),
            &mut matrices,
        )?;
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
            (casscf.energies(), &weights, vectors),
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
        let (rhs_orbital, rhs_ci) = (stacks.rhs_orbital(), stacks.rhs_ci());
        out.rho = t.block.carve(scratch).solve(
            held,
            &mut relaxed,
            (rhs_orbital, rhs_ci, &[]),
            &host[..count],
            tolerance,
            None,
            &mut Lambda {
                orbital: &mut out.lambda_orbital,
                ci: &mut out.lambda_ci,
                theta: &mut [],
                products: &mut out.products,
                residuals: &mut out.residuals,
            },
        )?;
        drop(solve);

        let _response = scope!("response");
        let n3 = out.products.len();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(u, v)| u * v).sum::<f64>();
        for (at, e) in out.response.iter_mut().enumerate() {
            let (x, y) = (at / n3, at % n3);
            *e = dot(
                &rhs_orbital[x * count..][..count],
                &out.lambda_orbital[y * count..][..count],
            ) + dot(&rhs_ci[x * dim..][..dim], &out.lambda_ci[y * dim..][..dim]);
        }
        Ok(())
    }

    fn load(
        out: &mut CasscfHessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CasscfHessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The module doc's "Its files".
impl Entry for CasscfHessianResponseStep {
    type Options = crate::StepTable;

    fn files(config: &Config, dims: &Dims) -> Vec<File<CasscfHessianResponseOutput>> {
        response_files(config, dims)
    }

    fn lines(out: &CasscfHessianResponseOutput, _: &Shared) -> Vec<String> {
        let residual = out.residuals.iter().fold(0.0_f64, |l, r| l.max(*r));
        Vec::from([format!(
            "{}: {} CP columns in batches of {}, {} products of H̃, the largest unreduced \
             residual {residual:.1e}; the probe's ρ = {:.3e}",
            Self::NAME,
            out.products.len(),
            out.columns,
            out.products.iter().sum::<usize>(),
            out.rho
        )])
    }
}
