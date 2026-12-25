//! `casscf_hessian_response` (`docs/casscf_hessian.md`, "The
//! state-specific Hessian", "The state-averaged Hessian", "The dipole
//! derivative", "Steps"): the 3 n_atom CP-CASSCF columns λ^x of
//! `DfHessian<Casscf>`'s right-hand sides, with the field's three λ^F
//! last, by [`fb_mcscf::zvector::BlockTenants::solve`]'s block
//! solve on gpu0, and the response, `E_xλ λ^y` and the field's `E_xλ λ^F`
//! of one root, and of a state average's root
//! `L_xλ Λ + (L_xλ Λ)ᵀ + Λᵀ ∇²E_I Λ + Λᵀ T(·, Λ, z) + ΔH_I` with its four
//! terms by name (the `sa_response` module's), ΔH_I the pairs of equal
//! weights' ("Root rotations"), and its field block, the same terms at
//! y = F_c with λ^xᵀ L_λF; with dynamic weights those at the mix v and the
//! dynamic z plus H′ and H″, two terms more, the field's block of them
//! among its own (the `mix` module's, "Dynamic weights").
//!
//! **Its files** (the parent module's "Its files"), off by default:
//! `casscf_hessian_response.json`, `rho` (the probe column's Rayleigh
//! quotient), `products` and `residuals` (each column's products of H̃ and
//! unreduced residual), which a load reads; `casscf_response_hessian.npy`,
//! the response, `3 n_atom × 3 n_atom` in C order;
//! `casscf_lambda_orbital.npy`, λ_o, the packed pairs × `n_x`; and
//! `casscf_lambda_ci.npy`, λ_c, `dim × nroots × n_x`, each Fortran, `n_x`
//! the stacks' columns (the parent module's `stack_columns`);
//! `casscf_response_field.npy`, E_xλ λ^F, `3 n_atom × 3` in C order;
//! at a state average also `casscf_lambda_theta.npy`, Θ, the rotating
//! pairs × `3 n_atom`, Fortran, and `casscf_response_terms.npy`, the four
//! terms, `4 × 3 n_atom × 3 n_atom` in C order, six with dynamic weights;
//! with dynamic weights
//! (every pair rotating) also `casscf_g_lambda.npy`, each root's g_s·λ^x,
//! `nroots × n_x`, Fortran, and beside a QD `[nevpt2]` each root's D_x a_r
//! past it, `nroots × n_x × 2`, and under [`CouplingPairs`]
//! `casscf_pairs_h_lambda.npy`, each coupling pair's z·H_r·λ^x and then
//! the state's own, `nroots × n_x × (pairs + 1)`, Fortran. A load
//! needs `[casscf] load` from the same run, refused when the step is
//! budgeted without it: λ is in that run's CI phases and orbitals, which
//! another CASSCF need not share.

use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Layout, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::EriManager;
use fb_mcscf::df_hessian::{DYNAMIC_TERMS, cp_layout};
use fb_mcscf::hessian_response::RESPONSE_TERMS;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::sa_terms;
use fb_mcscf::zvector::rotating_pairs;

use super::CouplingPairs;
use super::cp::{block_pass_least, cp_columns};
use super::cp_body;
pub use super::files::CasscfHessianResponseOutput;
use super::files::FIELD_TERMS;
use super::hessian_files::response_files;
use super::stack_columns;
use super::tenants::{atoms, layout_weights, own};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::response::CasscfResponseStep;
use crate::steps::casscf::gradient::{root, space_of};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::densities::Casscf;
use crate::steps::eri::EriStep;
use crate::steps::hessian::df::DfHessian;
use crate::steps::hessian_response::DIPOLE;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::nevpt2::hessian::eigenvector::{Nevpt2EigenvectorResponseStep, PairRequest};
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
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
        DfHessian<Casscf>,
        HessianShellStep,
        Option<CasscfResponseStep>,
        Option<Nevpt2ResponseStep>,
        Option<Nevpt2EigenvectorResponseStep>,
    );
    type Request = CouplingPairs;

    fn slot(bus: &MainBus) -> &Slot<CasscfHessianResponseOutput> {
        &bus.casscf_hessian_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The CASSCF's own calls' least: the active-space integrals' and H's
    /// pass over the occupied orbitals of two densities a column of the
    /// batch (the `cp` module's `block_pass_least`), H̃'s product a pass a block; at
    /// a state average's root also [`sa_terms::least`], the operator's
    /// transform and the derivative integrals' walk. Under
    /// [`CouplingPairs`] each pair's kept multipliers of
    /// `nevpt2_eigenvector_response`.
    fn demands(shared: &Shared, _: usize, on: &mut Demands<'_, MainBus, Self>) {
        if on.requested().0 {
            let pairs = PairRequest {
                every_pair: false,
                coupling_pairs: true,
            };
            on.request(Some(Nevpt2EigenvectorResponseStep), pairs);
        }
        let (Ok((space, _)), Some(aux)) = (space_of(shared), &shared.aux) else {
            return;
        };
        let (eri, d) = (shared.options::<EriStep>(), &shared.dims.eri);
        let integrals = EriManager::active_space_least(d, (d.n_ao, space.n_act), eri.ring);
        let columns = cp_columns(shared).unwrap_or(1);
        let pass = block_pass_least(&shared.dims, &space, columns, eri.ring);
        let terms = if shared.options::<CasscfStep>().nroots > 1 {
            sa_terms::least(d, aux, d.n_ao)
        } else {
            (0, 0)
        };
        let calls = [integrals, pass, terms];
        let (device, pinned) = calls
            .iter()
            .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriStep, device, pinned);
    }

    /// λ (Θ's among it), the response, a state average's four terms (six
    /// with dynamic weights), with dynamic weights each root's g_s·λ^x, under
    /// [`CouplingPairs`] each pair's z·H_r·λ^x and the state's, and the
    /// reports on the heap. Its scratch on gpu0 (the `cp` module's
    /// layout at its batch of columns, a state average's root's past it,
    /// under [`CouplingPairs`] the mix's again at the pairs' columns),
    /// the files' staging, the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `InvalidConfig` for a load beside a `[casscf]` that does not load;
    /// `Unsupported` beside `[eri] mode = "conventional"`.
    /// `InvalidConfig` with no `[eri]`, `[casscf]`'s refusals and a root
    /// past the last. At a state average, `Unsupported`:
    /// [`sa_terms::fits`]' (a basis past the derivative kernels and a set
    /// `[eri] mem_per_gpu` under a call's least, naming the key), and
    /// [`CouplingPairs`] beside no QD `[nevpt2]` or at fixed weights.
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
        let aux = aux_basis::<Self>(shared)?;
        let (space, sets) = space_of(shared)?;
        let (weights, dynamic) = layout_weights(shared)?;
        let (r, root) = (weights.len(), root(&shared.config));
        if root >= r {
            return Err(Error::config(format!(
                "the {} step: root {root} of [casscf] nroots = {r}",
                Self::NAME
            )));
        }
        let dims = &shared.dims;
        if r > 1 {
            let limit = shared.options::<EriStep>().mem_per_gpu;
            sa_terms::fits(&dims.eri, aux, dims.n_ao, limit)?;
        }
        let columns = cp_columns(shared).unwrap_or(1);
        let orbitals = (dims.n_ao, space.n_core, space.n_act);
        let most = atoms(shared);
        let at = (columns, (most, own(shared, most)), dims.n_atom);
        let qd = super::beside_qd(&shared.config);
        let pairs = if budget.request::<CouplingPairs>().0 {
            if !(qd && dynamic) {
                return Err(Error::unsupported(format!(
                    "the {} step: the coupling pairs' z·H_r·λ^x are a QD [nevpt2] state's \
                     with [casscf] dynamic_weights_beta",
                    Self::NAME
                )));
            }
            r * (r - 1) / 2
        } else {
            0
        };
        let t = cp_layout(
            (&mut Layout::new(), &mut Layout::new()),
            &dims.eri,
            orbitals,
            &sets,
            (&weights, dynamic),
            at,
        )?
        .with_pair_columns(pairs);
        budget.scratch(GPU0, Kind::Device, t.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, t.pinned.bytes());
        files::declare_staging::<Self>(shared, budget);
        lock_eri_and_every_gpu(budget);
        // The field's three columns last ("The dipole derivative").
        let (n3, nx) = (3 * dims.n_atom, stack_columns(dims.n_atom));
        let count = Pairs::new(dims.n_ao, space.n_core, space.n_act)?.count();
        let dim = sets.0.count() * sets.1.count();
        let theta = rotating_pairs(&weights).filter(|&p| p).count();
        let (terms, field_terms) = match (r > 1, dynamic) {
            (true, true) => (
                RESPONSE_TERMS.len() + DYNAMIC_TERMS.len(),
                FIELD_TERMS.len() + DYNAMIC_TERMS.len(),
            ),
            (true, false) => (RESPONSE_TERMS.len(), FIELD_TERMS.len()),
            (false, _) => (0, 0),
        };
        let out = CasscfHessianResponseOutput {
            lambda_orbital: budget.heap(nx * count),
            lambda_ci: budget.heap(nx * dim * r),
            lambda_theta: budget.heap(nx * theta),
            response: budget.heap(n3 * n3),
            field: budget.heap(DIPOLE * n3),
            field_terms: budget.heap(field_terms * DIPOLE * n3),
            terms: budget.heap(terms * n3 * n3),
            products: budget.heap(nx),
            residuals: budget.heap(nx),
            g_lambda: budget.heap(match (dynamic, qd) {
                (false, _) => 0,
                (true, false) => r * nx,
                (true, true) => 2 * r * nx,
            }),
            pairs_h_lambda: budget.heap(if pairs > 0 { (pairs + 1) * r * nx } else { 0 }),
            rho: f64::NAN,
            columns,
            sets,
        };
        files::check_kept::<Self>(&out, shared)?;
        Ok(out)
    }

    /// At the CASSCF's canonical C: the active-space integrals and H₀ into
    /// the sigma, the RDMs and Fock matrices at the average's weights (one
    /// root's), H ([`Hessian::new`]) and H̃ over it with its response at
    /// [`response_tolerance_for`] the solve's, then the block solve of
    /// `DfHessian<Casscf>`'s right-hand sides at those weights, Θ's among
    /// them, to `[casscf] response_tolerance`. One root: the response and
    /// the field's E_xλ λ^F on the host. A state average's root (`docs/casscf_hessian.md`, "The
    /// state-averaged Hessian"): H at root I's RDMs and Fock and H̃ moved
    /// to its one-hot weights ([`RelaxedHessian::at_weights`]), its coupled
    /// product over Λ; S^x, h^x and M¹ from `hessian_shell`'s store; the
    /// operator at `casscf_response`'s z ([`ThirdDerivative::new`]), Λᵀ
    /// T(·, Λ, z) by its action and L_xλ by
    /// [`lxl`](fb_mcscf::sa_terms::Tenants::lxl) over it with root I's
    /// one-hot stacks; the pairs of equal weights' term
    /// ([`root_rotation::Tenants::run`]) from `DfHessian<Casscf>`'s H̃^x and
    /// λ_o, and the field's own at ℋ^F from H̃^F and λ^F's
    /// orbital part ([`root_rotation::Tenants::coupling`],
    /// [`root_rotation::term`]); the response their sum, L_xλ Λ with its transpose. With dynamic
    /// weights the block solve's operator is `A + G W′ Gᵀ`, by Woodbury over
    /// `casscf_response`'s roots' g_r and z_r (`fb_mcscf::df_hessian::Woodbury`'s), and
    /// each root's g_s·λ^x is formed; the terms are at the mix v and the
    /// dynamic z, L_xλ over the mix's right-hand sides and root I's Hessian
    /// Σ_s v_s ∇²E_s, a one-hot pass a root over Λ and z, and H′ and H″
    /// join them ([`fb_mcscf::dynamic_hessian::corrections`]). Its scopes
    /// `hessian`, `solve`, `response`, and at a state average
    /// `root_hessian`, `integrals`, `third`, `lxl` and `rotation`, with
    /// dynamic weights `corrections`. Beside a QD `[nevpt2]`
    /// (`docs/nevpt2_hessian.md`, "Steps") the block solve and its mixing
    /// refusal alone ([`cp_columns`](fb_mcscf::df_hessian::cp_columns)):
    /// no root's terms and no response, which stay zero, those being
    /// `nevpt2_hessian_response`'s; under [`CouplingPairs`] with each
    /// pair's kept (Z, z, Θ) and the state's z past z in each root's
    /// one-hot product ([`cp_pair_columns`](fb_mcscf::df_hessian::cp_pair_columns)).
    ///
    /// # Errors
    /// An enqueue's, a copy's or a read's failure, the manager calls', and
    /// the block solve's: `Divergence` for a singular H̃ or a saddle,
    /// `MaxIterationsExceeded`, passed up with their messages. At a state
    /// average `Numerical`, naming the pair and the coordinate, for a
    /// rotating pair's Θ of λ or an equal pair's mixing past 10 per bohr,
    /// and for an equal pair under 1e-8 hartree apart; with dynamic weights
    /// `Numerical` naming β for a singular `1 + M W′`.
    /// `InvalidConfig` for a state average's root with no `casscf_response`
    /// in the plan, and under [`CouplingPairs`] for a pair
    /// `nevpt2_eigenvector_response` did not keep.
    ///
    /// [`Hessian::new`]: fb_mcscf::hessian::Hessian::new
    /// [`root_rotation::Tenants::run`]: fb_mcscf::root_rotation::Tenants::run
    /// [`root_rotation::Tenants::coupling`]: fb_mcscf::root_rotation::Tenants::coupling
    /// [`root_rotation::term`]: fb_mcscf::root_rotation::term
    /// [`RelaxedHessian::at_weights`]: fb_mcscf::relaxed_hessian::RelaxedHessian::at_weights
    /// [`ThirdDerivative::new`]: fb_mcscf::third_derivative::ThirdDerivative::new
    /// [`response_tolerance_for`]: fb_mcscf::zvector::response_tolerance_for
    fn compute(
        out: &mut CasscfHessianResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        cp_body::compute(out, view, held, scratch)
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
