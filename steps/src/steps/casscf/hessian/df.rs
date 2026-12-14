//! `casscf_df_hessian` (`docs/casscf_hessian.md`, "Steps"): at the
//! CASSCF's solution, the active-space integrals, the root's RDMs and its
//! Fock matrices on gpu0, then [`derivative`]'s walk over the atoms a run
//! at a time, [`hessian_explicit`]'s pass and cross terms and [`exy`]'s
//! connection terms, under the manager's lock and every GPU's.
//!
//! [`derivative`]: fb_mcscf::derivative
//! [`hessian_explicit`]: fb_mcscf::hessian_explicit
//! [`exy`]: fb_mcscf::exy

use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Budget, Kind, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_mcscf::df_hessian::{BodyOut, BodySpans, HessianStacks};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{derivative, exy, gradient, hessian_explicit};

use super::hessian_files::hessian_files;
use super::tenants::{atoms, hessian_least, layout_weights};
use super::{CasscfDfHessianOutput, TERMS, stack_columns};
use super::{body, dynamic, stacks_cap};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::response::CasscfResponseStep;
use crate::steps::casscf::gradient::{pass_store_len, root, space_of};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::hessian_response::DIPOLE;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::metric::MetricStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The `casscf_df_hessian` step: all-GPU under the manager's lock and
/// every GPU's, reading the manager and the metric, H, the CASSCF's
/// solution and `hessian_shell`'s first derivatives, which bring it into
/// the plan before this step.
///
/// The derivative's walk takes the widest run of atoms whose derivative
/// J/K the ERI buffer holds at `[eri] mem_per_gpu` (its default unset),
/// one atom at the least; two runs give the stacks and the pieces one run
/// of both gives, but for the J/K's summation order. The step demands
/// every call's least of the `eri` step, so `--budget-only` refuses a
/// `[eri] mem_per_gpu` under it, naming the key, before the SCF runs.
#[derive(Clone, Copy)]
pub struct CasscfDfHessianStep;

impl Step<MainBus> for CasscfDfHessianStep {
    const NAME: &'static str = "casscf_df_hessian";
    type Output = CasscfDfHessianOutput;
    type Reads = (
        EriStep,
        MetricStep,
        CoreHamiltonianStep,
        CasscfStep,
        HessianShellStep,
        Option<CasscfResponseStep>,
    );
    type Request = ();

    fn slot(bus: &MainBus) -> &Slot<CasscfDfHessianOutput> {
        &bus.casscf_df_hessian
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its calls' least of the ERI buffer, the `tenants` module's.
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        if let Some((device, pinned)) = hessian_least(shared, gpus) {
            on.bytes(EriStep, device, pinned);
        }
    }

    /// On the heap the pieces, W_PQ, D and W, the stacks (the field's
    /// three columns last) and its connection, the store and
    /// its partner (none at a state average, whose explicit pass holds its
    /// own). Its scratch on gpu0 (the `tenants` module's layout), the
    /// explicit pass's resident scratch on every other GPU
    /// ([`hessian_explicit::Spans::others`]), and the files' staging; the
    /// manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, first; with
    /// `dynamic_weights_beta` one root's stacks past the host cap (every
    /// root's past it walk a root at a time). `InvalidConfig` with no
    /// `[eri]`, `[casscf]`'s refusals, a root past the last, and a load of
    /// every root's stacks without their files. `Unsupported`: [`derivative::fits`]',
    /// [`hessian_explicit::fits`]', [`exy::fits`]' and at a state average
    /// [`gradient::lagrangian_fits`]' (a basis past the derivative kernels
    /// and a set `[eri] mem_per_gpu` under a call's least, naming the
    /// key); the store and its partner past the host cap.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<CasscfDfHessianOutput> {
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
        let (n, q, n3) = (dims.n_ao, dims.eri.n_aux, 3 * dims.n_atom);
        let (nc, a) = (space.n_core, space.n_act);
        let limit = shared.options::<EriStep>().mem_per_gpu;
        derivative::fits(&dims.eri, aux, (n, nc, a), limit)?;
        hessian_explicit::fits(&dims.eri, aux, (nc, a), budget.gpus(), limit)?;
        exy::fits(&dims.eri, n, limit)?;
        let len = if r > 1 {
            gradient::lagrangian_fits(&dims.eri, aux, (nc + a, n), budget.gpus(), limit)?;
            0
        } else {
            pass_store_len(shared, aux, (nc + a, false), budget.gpus())?
        };
        let most = atoms(shared);
        let t = BodySpans::new(
            (&dims.eri, dims.n_atom),
            (space.n_core, space.n_act),
            &sets,
            most,
            (&weights, dynamic),
        )?;
        let (device, pinned) = t.bytes();
        budget.scratch(GPU0, Kind::Device, device);
        budget.scratch(GPU0, Kind::Pinned, pinned);
        let (device, pinned) = t.others();
        for gpu in 1..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        files::declare_staging::<Self>(shared, budget);
        lock_eri_and_every_gpu(budget);
        let count = Pairs::new(n, nc, a)?.count();
        let dim = sets.0.count() * sets.1.count();
        let theta = rotating_pairs(&weights).filter(|&p| p).count();
        // The field's three columns last in each stack.
        let nx = stack_columns(dims.n_atom);
        // One-hot, root I's pair with each other root rotates (1 against
        // 0) and no other pair does; at the mix v, with dynamic weights,
        // every pair.
        let root_rhs = match (r > 1, dynamic) {
            (false, _) => [0; 3],
            (true, false) => [nx * count, nx * dim * r, nx * (r - 1)],
            (true, true) => [nx * count, nx * dim * r, nx * theta],
        };
        // With dynamic weights every root's stacks where the cap holds
        // them, else one root's, walked (the `dynamic` module's shapes).
        let one = [n * n, count, dim * r, r - 1].map(|len| nx * len);
        let walked = dynamic
            && dynamic::walks(
                (one.iter().sum(), 2 * r * nx),
                r,
                stacks_cap(shared.host_cap),
            )?;
        let roots = match (dynamic, walked) {
            (false, _) => [0; 4],
            (true, false) => one.map(|len| r * len),
            (true, true) => one,
        };
        let out = CasscfDfHessianOutput {
            terms: budget.heap(TERMS.len() * n3 * n3),
            w_pq: budget.heap(q * q),
            densities: budget.heap(2 * n * n),
            fock: budget.heap(nx * n * n),
            rhs_orbital: budget.heap(nx * count),
            rhs_ci: budget.heap(nx * dim * r),
            rhs_theta: budget.heap(nx * theta),
            hamiltonian: budget.heap(nx * r * r),
            root_rhs: root_rhs.map(|len| budget.heap(len)),
            one_hot: budget.heap(r),
            roots: roots.map(|len| budget.heap(len)),
            walked,
            energy_x: budget.heap(if dynamic { r * nx } else { 0 }),
            z_g_x: budget.heap(if dynamic { r * nx } else { 0 }),
            field_connection: budget.heap(DIPOLE * n3),
            store: budget.heap(len),
            partner: budget.heap(len),
            atoms: most,
            sets,
        };
        // A load of every root's stacks where they are held, not walked.
        files::check_kept::<Self>(&out, shared)?;
        Ok(out)
    }

    /// At the CASSCF's canonical C and roots: the active-space integrals,
    /// γ and Γ ([`rdm12`](fb_ci::rdm::rdm12)) and the Fock matrices ([`fock::build`](fb_mcscf::fock::build)) at
    /// the average's weights and, of a state average, again at root I's
    /// one-hot ones, root I's γ and Γ read to the host; M¹ and S^x from
    /// `hessian_shell`'s store (built here past its host cap); then
    /// [`derivative::Tenants::run`] a run of atoms at a time, h^x a run's
    /// (every coordinate's at a state average), into the stacks: at the
    /// average's weights, and of a state average again one-hot on root I,
    /// F^\[x\] the second's. One root: [`hessian_explicit::Tenants::build`]
    /// at ω = 1 and [`exy::Tenants::build`] at the stacks' F^\[x\]. A state
    /// average's root, at `casscf_response`'s z in the operator's layout
    /// ([`sa_terms`](fb_mcscf::sa_terms)): [`z_c`](fb_mcscf::sa_terms::Tenants::z_c) first, the transition
    /// RDMs and F^\[x\]_T; [`exy::Tenants::build`] at `(γ_I + γ_T, Γ_I +
    /// Γ_T)` and F^\[x\]_I + F^\[x\]_T; then [`z_o`](fb_mcscf::sa_terms::Tenants::z_o) with
    /// that base, the root's one explicit pass and z_o's connection
    /// pieces, which the connection's take in. With dynamic weights
    /// (`docs/casscf_hessian.md`, "Dynamic weights") no run at the
    /// average's weights: a run one-hot on every root into its own stacks,
    /// the average's right-hand sides their weighted sum plus the W′ term
    /// and E_s^(x), F^\[x\] and root I's own the mix v's, and the passes at
    /// the mix's γ and Γ (the `dynamic` module's). The field
    /// (`docs/casscf_hessian.md`, "The dipole derivative") after the walk:
    /// h^F = Cᵀ r_c C from the host's dipole integrals about the xyz frame's
    /// origin, [`derivative::Tenants::field`] into the stacks' last three
    /// columns at each run's weights (with dynamic weights every root's
    /// one-hot run, folded as the coordinates' are, E_s^(F) and the W′ term
    /// with them), and the connection −Σ W^F S^x, W^F = C sym(F^\[F\]) Cᵀ,
    /// on the host, of one root at the field call's F^\[F\] and of a state
    /// average's root at the passes' relaxed D. Its scopes `integrals`, `derivative`, `field`, `explicit`
    /// and `connection`.
    ///
    /// # Errors
    /// `Numerical` for a pair of equal weights under 1e-8 hartree apart
    /// ([`root_rotation::gaps`](fb_mcscf::root_rotation::gaps)), before any
    /// device work. An enqueue's, a copy's or a read's failure, and the
    /// manager calls'. `InvalidConfig` for a state average's root with no
    /// `casscf_response` in the plan. With dynamic weights, before any
    /// device work, `Numerical` for a converged weight under 1e-6, naming
    /// the root and β, and `Unsupported` where two converged weights
    /// agree, by design.
    fn compute(
        out: &mut CasscfDfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        body::compute(out, view, held, scratch)
    }

    /// The files, and the root's one-hot weights from the config.
    fn load(
        out: &mut CasscfDfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        set_one_hot(out, view.shared());
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &CasscfDfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

impl CasscfDfHessianOutput {
    /// The strings and root I's one-hot weights the body reads, and where
    /// it writes ([`BodyOut`]): the stacks the derivative's runs write and
    /// the fold reads, the pieces, W_PQ, D and W, and the store.
    pub(super) fn body_parts(&mut self) -> (&(StringSet, StringSet), &[f64], BodyOut<'_>) {
        let [orbital, ci, theta] = &mut self.root_rhs;
        let [f, o, c, t] = &mut self.roots;
        let stacks = HessianStacks {
            fock: &mut self.fock,
            rhs_orbital: &mut self.rhs_orbital,
            rhs_ci: &mut self.rhs_ci,
            rhs_theta: &mut self.rhs_theta,
            hamiltonian: &mut self.hamiltonian,
            root_rhs: [orbital, ci, theta],
            roots: [f, o, c, t],
            n_roots: self.one_hot.len(),
            walked: self.walked,
            z_g_x: &mut self.z_g_x,
            energy_x: &mut self.energy_x,
            field_connection: &mut self.field_connection,
        };
        let out = BodyOut {
            stacks,
            terms: &mut self.terms,
            w_pq: &mut self.w_pq,
            densities: &mut self.densities,
            store: (&mut self.store, &mut self.partner),
        };
        (&self.sets, &self.one_hot, out)
    }
}

/// Root I's one-hot weights into `out`: `[hessian] root`'s (or
/// `[gradient] root`'s, whichever `casscf_response` solved), 1 alone for
/// one root.
pub(super) fn set_one_hot(out: &mut CasscfDfHessianOutput, shared: &Shared) {
    let at = if out.one_hot.len() > 1 {
        root(&shared.config)
    } else {
        0
    };
    out.one_hot.fill(0.0);
    out.one_hot[at] = 1.0;
}

/// The module doc's "Its files", and the run's width, with dynamic
/// weights whether the roots' stacks were walked, and the pieces' largest
/// element.
impl Entry for CasscfDfHessianStep {
    type Options = crate::StepTable;

    /// `casscf_response`'s z beside a `[casscf]` of more roots, which
    /// `casscf_hessian_response` reads too.
    fn requests(shared: &Shared) -> Vec<&'static str> {
        let roots = shared.options::<CasscfStep>().nroots;
        Vec::from_iter((roots > 1).then_some(CasscfResponseStep::NAME))
    }

    fn files(config: &Config, dims: &Dims) -> Vec<File<CasscfDfHessianOutput>> {
        hessian_files(config, dims)
    }

    fn lines(out: &CasscfDfHessianOutput, shared: &Shared) -> Vec<String> {
        let largest =
            (out.terms().flat_map(|(_, t)| t.iter())).fold(0.0_f64, |l, x| l.max(x.abs()));
        // With dynamic weights, whether the roots' stacks were walked.
        let roots = match (out.z_g_x.is_empty(), out.walked) {
            (true, _) => "",
            (false, false) => "; every root's derivative stacks resident",
            (false, true) => {
                "; the roots' derivative stacks walked a root at a time, past the host cap"
            }
        };
        Vec::from([format!(
            "{}: the derivative in runs of {} of the {} atoms{roots}; max |E_xy device piece| \
             = {largest:.6e} hartree/bohr²",
            Self::NAME,
            out.atoms,
            shared.dims.n_atom
        )])
    }
}
