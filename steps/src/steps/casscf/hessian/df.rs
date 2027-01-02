//! `DfHessian<Casscf>`, the CASSCF's `df_hessian`, an impl of its own
//! beside the blanket one, its body past [`HessianSides`]' reach
//! (`docs/casscf_hessian.md`, "Steps"): at the CASSCF's solution, the active-space integrals, the root's RDMs and its
//! Fock matrices on gpu0, then [`derivative`]'s walk over the atoms a run
//! at a time, [`hessian_explicit`]'s pass and cross terms and [`exy`]'s
//! connection terms, under the manager's lock and every GPU's.
//!
//! [`derivative`]: fb_mcscf::derivative
//! [`hessian_explicit`]: fb_mcscf::hessian_explicit
//! [`exy`]: fb_mcscf::exy
//! [`HessianSides`]: crate::steps::hessian::df::HessianSides

use fb_core::error_handling::{Error, Result, Status};
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{Budget, Kind, Lease};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{derivative, exy, gradient, hessian_explicit};

use super::body::{self, set_one_hot};
use super::coupling::{self, CouplingPairs};
use super::hessian_files::hessian_files;
use super::tenants::{atoms, body_spans, hessian_least, layout_weights};
use super::{TERMS, beside_qd, dynamic, stack_columns, stacks_cap};
use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::response::CasscfResponseStep;
use crate::steps::casscf::gradient::{pass_store_len, root, space_of};
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::densities::{Casscf, Method};
use crate::steps::eri::EriStep;
use crate::steps::hessian::DfHessianTable;
use crate::steps::hessian::df::{DfHessian, DfHessianOutput};
use crate::steps::hessian_response::DIPOLE;
use crate::steps::hessian_shell::HessianShellStep;
use crate::steps::metric::MetricStep;
use crate::steps::nevpt2::hessian::eigenvector::{Nevpt2EigenvectorResponseStep, PairRequest};
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The CASSCF's `df_hessian`: all-GPU under the manager's lock and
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
impl Step<MainBus> for DfHessian<Casscf> {
    const NAME: &'static str = "df_hessian";
    type Output = DfHessianOutput;
    type Reads = (
        EriStep,
        MetricStep,
        CoreHamiltonianStep,
        CasscfStep,
        HessianShellStep,
        Option<CasscfResponseStep>,
        Option<Nevpt2ResponseStep>,
        Option<Nevpt2EigenvectorResponseStep>,
    );
    type Request = CouplingPairs;

    fn slot(bus: &MainBus) -> &Slot<DfHessianOutput> {
        &bus.df_hessian
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its calls' least of the ERI buffer, the `tenants` module's; at
    /// [`CouplingPairs`] `nevpt2_eigenvector_response`'s
    /// [`PairRequest::coupling_pairs`].
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        if on.requested().0 {
            let pairs = PairRequest {
                every_pair: false,
                coupling_pairs: true,
            };
            on.request(Some(Nevpt2EigenvectorResponseStep), pairs);
        }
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
    /// key); the store and its partner past the host cap; at
    /// [`CouplingPairs`] beside no QD `[nevpt2]` or with dynamic weights.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<DfHessianOutput> {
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
        let t = body_spans(shared, (&space, &sets), most, (&weights, dynamic))?;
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
        // every pair; at a QD state's ρ, known at run time alone, every
        // pair, which the body cuts to those that rotate at ρ.
        let (qd, every) = (beside_qd(&shared.config), r * (r - 1) / 2);
        let root_rhs = match (r > 1, dynamic) {
            (false, _) => [0; 3],
            (true, false) if qd => [nx * count, nx * dim * r, nx * every],
            (true, false) => [nx * count, nx * dim * r, nx * (r - 1)],
            (true, true) => [nx * count, nx * dim * r, nx * theta],
        };
        // ζ's shares: ∂²T/∂R∂R, and ∂²T/∂R∂λ a coordinate over every
        // pair's rotation.
        let zeta = if qd {
            [n3 * n3, n3 * (count + dim * r + every)]
        } else {
            [0; 2]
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
        let mut out = DfHessianOutput {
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
            zeta: zeta.map(|len| budget.heap(len)),
            roots: roots.map(|len| budget.heap(len)),
            walked,
            energy_x: budget.heap(if dynamic { r * nx } else { 0 }),
            z_g_x: budget.heap(if dynamic { r * nx } else { 0 }),
            field_connection: budget.heap(DIPOLE * n3),
            store: budget.heap(len),
            partner: budget.heap(len),
            atoms: most,
            ..DfHessianOutput::empty(budget)
        };
        // At the request every pair's parts beside the state's.
        if budget.request::<CouplingPairs>().0 {
            coupling::refused(qd)?;
            out.coupling = Some(coupling::new(budget, &out, every, (count, dim * r)));
        }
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
    /// average's root at the passes' relaxed D. Beside a QD `[nevpt2]`
    /// (`docs/nevpt2_hessian.md`, "Steps") the root's weights are the
    /// state's mix ρ and z is `nevpt2_response`'s (Z, z, Θ), so the one
    /// explicit pass gives E_ρ's E_xy with the Z terms' L_AB folded in, and
    /// after it ζ's skeleton and mixed shares
    /// ([`body_with_zeta`](fb_mcscf::df_hessian::body_with_zeta)); the
    /// root's Θ stack is laid out over every pair after it. Its scopes
    /// `integrals`, `derivative`, `field`, `explicit` and `connection`, a
    /// state average's root's `explicit` holding `z_c`, `connection` and
    /// `z_o`, and beside a QD `[nevpt2]` `zeta`.
    /// At [`CouplingPairs`] each pair's parts first, the `coupling`
    /// module's.
    ///
    /// # Errors
    /// `Numerical` for a pair of equal weights under 1e-8 hartree apart
    /// ([`root_rotation::gaps`](fb_mcscf::root_rotation::gaps)), before any
    /// device work. An enqueue's, a copy's or a read's failure, and the
    /// manager calls'. `InvalidConfig` for a state average's root with no
    /// `casscf_response` in the plan, and beside a QD `[nevpt2]` with no
    /// `nevpt2_response`. With dynamic weights, before any
    /// device work, `Numerical` for a converged weight under 1e-6, naming
    /// the root and β, and `Unsupported` where two converged weights
    /// agree, by design.
    fn compute(
        out: &mut DfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        body::compute(out, view, held, scratch)
    }

    /// The files, and the root's one-hot weights from the config, beside
    /// a QD `[nevpt2]` the state's mix ρ from `nevpt2_response`.
    fn load(
        out: &mut DfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        set_one_hot(out, view)?;
        files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &DfHessianOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        files::write(out, view, held, streams, scratch)
    }
}

/// The module doc's "Its files", and the run's width, with dynamic
/// weights whether the roots' stacks were walked, and the pieces' largest
/// element.
impl Entry for DfHessian<Casscf> {
    type Options = DfHessianTable;
    const METHOD: Option<&'static str> = Some(Casscf::ENERGY);

    /// `casscf_response`'s z beside a `[casscf]` of more roots, which
    /// `casscf_hessian_response` reads too; none beside a QD `[nevpt2]`
    /// ([`beside_qd`]), whose `nevpt2_response` takes its place
    /// (`docs/nevpt2_hessian.md`, "Steps"), so a refusal of its divisions
    /// leaves no CP solve of the CASSCF's run beside it.
    fn requests(shared: &Shared) -> Vec<&'static str> {
        let roots = shared.options::<CasscfStep>().nroots;
        let wanted = roots > 1 && !beside_qd(&shared.config);
        Vec::from_iter(wanted.then_some(CasscfResponseStep::NAME))
    }

    fn gauge(_: &Config) -> &'static [&'static str] {
        &[CasscfStep::NAME]
    }

    fn files(config: &Config, dims: &Dims) -> Vec<File<DfHessianOutput>> {
        hessian_files(config, dims)
    }

    fn lines(out: &DfHessianOutput, shared: &Shared) -> Vec<String> {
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
        // Beside a QD [nevpt2], ζ's shares' largest.
        let zeta = match out.zeta() {
            [skeleton, mixed] if !skeleton.is_empty() => {
                format!(
                    "; at the QD state's ρ, max |ζ's ∂²T/∂R∂R| = {:.6e} hartree/bohr², \
                     max |ζ's ∂²T/∂R∂λ| = {:.6e}",
                    max_abs(skeleton),
                    max_abs(mixed)
                )
            }
            _ => String::new(),
        };
        Vec::from([format!(
            "{}: the derivative in runs of {} of the {} atoms{roots}; max |E_xy device piece| \
             = {largest:.6e} hartree/bohr²{zeta}",
            Self::NAME,
            out.atoms,
            shared.dims.n_atom
        )])
    }
}
