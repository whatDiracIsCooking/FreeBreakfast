//! `nevpt2_eigenvector_response` (`docs/nevpt2_hessian.md`, "The QD
//! Hessian", "Steps"; `docs/nevpt2_cubic.md`, "Steps"):
//! term (ii) of a QD state's Hessian, every coupling h_PQ through the
//! gradient's coupling path one pair at a time and the closed forms on
//! the host, under [`PairRequest::every_pair`] each state's gradient h_QQ
//! through the same path, and under [`PairRequest::coupling_pairs`] each
//! pair's multipliers, adjoint and densities kept. The step's spec is on
//! [`Nevpt2EigenvectorResponseStep`]'s page.
//!
//! **Its files** (`docs/step_files.md`, "Files"), off by default:
//! `nevpt2_eigenvector_response.npy`, term (ii), `3 n_atom × 3 n_atom`;
//! `nevpt2_couplings.npy`, every pair's h_PQ, `n (n − 1) / 2 × n_atom × 3`,
//! each in C order; and `nevpt2_eigenvector_response.json`, whose
//! `state`, `contraction`, `perturbers` (where it is `"uniform"`), `eigenvalues`, `eigenvectors` (R, column Q at
//! `Q n`), `dr`, `residuals`, `sum_rule`, `qd_gap` and `largest` a load
//! reads, and under [`PairRequest::every_pair`] `gradients`, every h_QQ,
//! `n × 3 n_atom` in C order. Under [`PairRequest::coupling_pairs`] the
//! record says so, and each kept quantity is a file of its own,
//! `nevpt2_pair_<name>.npy`, a pair's row after another in row order, C
//! order, `<name>` a field of [`CouplingPair`]. A record of
//! another state, contraction or perturber space, over another count of
//! states or atoms, or of another request, is refused.

mod files;
mod pairs;
mod weights;

use fb_core::error_handling::{Result, Status};
use fb_core::primitives::strict_index;
use fb_core_gpu::budget::{Budget, Kind, Lease};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::scope;
use fb_integrals::df_eri::{EriManager, PassSize};
use fb_mcscf::gradient;
use fb_mrpt::intermediates::Lowerings;
use fb_mrpt::nevpt2::divisions::{Order, mixing};
use fb_mrpt::nevpt2::hessian::eigenvector_response;
use files::Scalars;
pub use files::{CouplingPair, Nevpt2EigenvectorResponseOutput};
use pairs::{Reads, couplings, layout};
pub use weights::PairWeights;

use crate::bus::{Config, Dims, MainBus, Shared};
use crate::files::{self as step_files, File};
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::eri::EriStep;
use crate::steps::nevpt2::Nevpt2Step;
use crate::steps::nevpt2::options::Contraction;
use crate::steps::nevpt2::response::{Nevpt2ResponseStep, derivative_state, order};
use crate::steps::nevpt2::tenants::space;
use crate::steps::{Entry, GPU0, aux_basis, lock_eri_and_every_gpu};

/// The `nevpt2_eigenvector_response` step runs for `[hessian]` beside
/// `[nevpt2] quasi_degenerate` at QD state P = `[hessian] root`, or a cubic's
/// `[cubic] root`.
///
/// It runs on gpu0 under the manager's lock and every GPU's, at the CASSCF's
/// canonical C and roots,
///
/// 1. `nevpt2_response`'s point (`prelude::prelude`) and `df_gradient`'s
///    prelude (`passes::prelude`), once; with `[casscf]
///    dynamic_weights_beta`, G and every root's Z-vector, once;
/// 2. for each pair P < Q of the n QD states in row order, h_PQ's
///    Z-vector at W^PQ = ½ (R_P R_Qᵀ + R_Q R_Pᵀ) at the gap-scaled
///    tolerance (`numerator`), PC's walks at `[hessian] pc_floor`
///    ([`HessianTable::floor`](crate::HessianTable::floor)), under `[nevpt2]
///    perturbers = "uniform"` the uniform space's Lagrangian at W^PQ
///    (`docs/nevpt2_gradient.md`, "The coupling"), with dynamic weights the dynamically
///    weighted coupling's (its q and u, the mix ρ + q + u), the core-off derivative pass at its
///    multipliers and the Lagrangian's extra MO adjoint
///    ([`gradient::Tenants::with_adjoint`]) and h_PQ on the host
///    ([`fb_mcscf::nac::numerator`]), every h_PQ kept on the host in the
///    sign of the first pair's R (s_P s_Q, R_P's and R_Q's signs against
///    it, applied to each later pair's);
///    and under [`PairRequest::coupling_pairs`] the pair's multipliers,
///    the pass's adjoint and its densities kept on the host
///    ([`Nevpt2EigenvectorResponseOutput::pair`]), the term (i) at W^PQ
///    of `nevpt2_hessian_response`'s couplings reads;
/// 3. under [`PairRequest::every_pair`], for each state Q in H_eff's order, h_QQ the
///    same way at W^Q = R_Q R_Qᵀ (the pair (Q, Q), its Z-vector at
///    `[casscf] response_tolerance`, the core on at tr W^Q = 1), plus the
///    nuclear repulsion's gradient: the QD gradient of state Q;
/// 4. [`eigenvector_response`]: term (ii) and dR_P of P, the sum rule's
///    largest element over every state and the smallest QD gap, refused
///    under 1e-8 Eh, `Numerical` naming both states.
///
/// `nevpt2_hessian_response` reads this step's R_P, and the sum
/// `Hessian<Casscf>` its term (ii); the cubic's eq. qd3 every element of
/// h_A, at its request.
///
/// | Exploit | Answer |
/// |---|---|
/// | Other steps beside it | declined: it runs after `nevpt2_response`, a read for the order alone, so the table of divisions refuses a run before this step's pairs start |
/// | Host compute beside its device work | declined: a pair's host terms read its pass, and the next pair's solve shares the scratch |
/// | Transfers beside compute | declined: the manager's passes ring their own |
/// | More cards | the manager's passes span every GPU; the solve is gpu0's |
/// | Lower precision | declined: fp64 alone |
/// | An inner graph | the manager's |
#[derive(Clone, Copy)]
pub struct Nevpt2EigenvectorResponseStep;

impl Step<MainBus> for Nevpt2EigenvectorResponseStep {
    const NAME: &'static str = "nevpt2_eigenvector_response";
    type Output = Nevpt2EigenvectorResponseOutput;
    // `nevpt2_response` for the order alone: its table of divisions
    // refuses the QD Hessian before this step's pairs run.
    type Reads = (EriStep, CoreHamiltonianStep, CasscfStep, Nevpt2ResponseStep);
    type Request = PairRequest;

    fn slot(bus: &MainBus) -> &Slot<Nevpt2EigenvectorResponseOutput> {
        &bus.nevpt2_eigenvector_response
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// Its calls' least: `nevpt2_response`'s (the active-space integrals',
    /// the Fock's pass over the occupied orbitals, B's transform and Λ's
    /// half-transform over every orbital) and the pass's at the extra
    /// adjoint ([`gradient::adjoint_least`]).
    fn demands(shared: &Shared, gpus: usize, on: &mut Demands<'_, MainBus, Self>) {
        let (Ok((space, _)), Some(aux)) = (space(shared), &shared.aux) else {
            return;
        };
        let (eri, d) = (shared.options::<EriStep>(), &shared.dims.eri);
        let (m, o) = (d.n_ao, space.n_core + space.n_act);
        let calls = [
            EriManager::active_space_least(d, (m, space.n_act), eri.ring),
            EriManager::jk_least(d, (Some(o), 1), PassSize::new(2, eri.ring)),
            EriManager::transform_least(d, (m, m)),
            EriManager::lambda_least(d, (m, m)),
            gradient::adjoint_least(d, aux, (o, m), gpus),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)));
        on.bytes(EriStep, device, pinned);
    }

    /// On the heap term (ii), every pair's h_PQ, under
    /// [`PairRequest::every_pair`] every state's h_QQ, dR_P, H_eff's
    /// spectrum and the residuals, a pair's then a state's, and under
    /// [`PairRequest::coupling_pairs`] each pair's kept quantities past
    /// them. Its scratch on gpu0 (the `pairs` module's
    /// layout), the pass's manager tenants on every other GPU, the files'
    /// staging, the manager's lock and every GPU's.
    ///
    /// # Errors
    /// `Unsupported` beside `[eri] mode = "conventional"`, past a 32-bit
    /// extent and [`gradient::adjoint_fits`]'; `InvalidConfig` with no
    /// `[eri]`, `[casscf]`'s refusals, and the layouts'.
    fn mem_budget(shared: &Shared, budget: &Budget<'_>) -> Result<Nevpt2EigenvectorResponseOutput> {
        let _lowerings = Lowerings::scope();
        shared.config.refuse_conventional(Self::NAME)?;
        let aux = aux_basis::<Self>(shared)?;
        let (space, _) = space(shared)?;
        let d = &shared.dims;
        let contraction = shared.options::<Nevpt2Step>().contraction;
        let caps = (shared.options::<EriStep>().mem_per_gpu, shared.host_cap);
        let o = space.n_core + space.n_act;
        gradient::adjoint_fits(&d.eri, aux, (o, d.n_ao), budget.gpus(), caps, 1)?;
        let t = layout(shared, contraction == Contraction::Pc, |k| {
            shared.syevd_lwork(budget, k)
        })?;
        let (device, pinned) = t.gpu0();
        budget.scratch(GPU0, Kind::Device, device);
        budget.scratch(GPU0, Kind::Pinned, pinned);
        let (device, pinned) = t.df.body.others();
        for gpu in 1..budget.gpus() {
            budget.scratch(gpu, Kind::Device, device);
            budget.scratch(gpu, Kind::Pinned, pinned);
        }
        step_files::declare_staging::<Self>(shared, budget);
        lock_eri_and_every_gpu(budget);
        let (n, k) = (shared.options::<CasscfStep>().nroots, 3 * d.n_atom);
        let request = budget.request::<PairRequest>();
        let (pairs, states) = (n * (n - 1) / 2, n * usize::from(request.every_pair));
        let kept = pairs * usize::from(request.coupling_pairs);
        let lens = files::kept_lens(&shared.config, d)?;
        let out = Nevpt2EigenvectorResponseOutput {
            term: budget.heap(k * k),
            couplings: budget.heap(pairs * k),
            dr: budget.heap(n * k),
            gradients: budget.heap(states * k),
            eigenvalues: budget.heap(n),
            eigenvectors: budget.heap(n * n),
            residuals: budget.heap(pairs + states),
            kept: lens.map(|len| budget.heap(kept * len)),
            weights: weights::budget(shared, budget, request),
            scalars: Scalars {
                state: derivative_state(&shared.config),
                contraction,
                perturbers: shared.options::<Nevpt2Step>().perturbers,
                coupling_pairs: request.coupling_pairs,
                ..Scalars::default()
            },
        };
        step_files::check_kept::<Self>(&out, shared)?;
        Ok(out)
    }

    /// The class doc's stages; its scopes `point`, `the pass's prelude`,
    /// with dynamic weights `the roots' Z-vectors`, `h_PQ` a pair, under
    /// [`PairRequest::every_pair`] `h_QQ` a state, and `term (ii)`.
    ///
    /// # Errors
    /// `InvalidConfig` with no `[eri]`; the preludes', each pair's solve's
    /// and pass's, an enqueue's, a copy's or a read's failure; in a cubic's
    /// run [`mixing`]'s (`Numerical` for P mixing past 0.5 per bohr), before
    /// any CP column, `casscf_hessian_response` reading this step; and
    /// [`eigenvector_response`]'s `Numerical` for two QD states under
    /// 1e-8 Eh apart.
    fn compute(
        out: &mut Nevpt2EigenvectorResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let _lowerings = Lowerings::scope();
        let shared = view.shared();
        let aux = aux_basis::<Self>(shared)?;
        let pc = out.scalars.contraction == Contraction::Pc;
        let t = layout(shared, pc, |k| held.gpu(GPU0).syevd_lwork(k))?;
        let (casscf, h, eri) = (
            view.read(CasscfStep),
            view.read(CoreHamiltonianStep),
            view.read(EriStep),
        );
        let n = shared.dims.n_ao;
        let reads = Reads {
            shared,
            manager: eri.fitted()?,
            aux,
            casscf: &casscf,
            h: part(h.h(), 0, n * n),
            pc,
        };
        couplings(out, held, &reads, t, scratch)?;
        let _closed = scope!(info, "term (ii)");
        let k = 3 * shared.dims.n_atom;
        // The cubic's bound on φ, where every h_PQ is first formed.
        if order(&shared.config) == Some(Order::Cubic) {
            let (n, p) = (out.eigenvalues.len(), out.scalars.state);
            let row = |q: usize| strict_index(n, p.min(q), p.max(q));
            mixing(&out.eigenvalues, p, k, |q, a| out.couplings[row(q) * k + a])?;
        }
        let got = eigenvector_response(
            &out.eigenvalues,
            &out.eigenvectors,
            (&out.couplings, k),
            out.scalars.state,
        )?;
        out.term.copy_from_slice(&got.term);
        out.dr.copy_from_slice(&got.dr);
        out.scalars = Scalars {
            sum_rule: got.sum_rule,
            qd_gap: got.qd_gap,
            largest: got.largest,
            ..out.scalars
        };
        for line in report(out) {
            log::info!("{line}");
        }
        Ok(())
    }

    fn load(
        out: &mut Nevpt2EigenvectorResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        step_files::load(out, view, held, streams, scratch)
    }

    fn write(
        out: &Nevpt2EigenvectorResponseOutput,
        view: &View<'_, MainBus, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &WriteScratch<'_>,
    ) -> Status {
        step_files::write(out, view, held, streams, scratch)
    }
}

/// What a reader asks of `nevpt2_eigenvector_response`
/// (`docs/nevpt2_cubic.md`, "Steps", "A QD state"), each part folded by
/// union; absent, the step is as without a reader, bytes and files
/// included.
///
/// ```
/// use fb_core_gpu::flow::Request;
/// use fb_steps::PairRequest;
///
/// let mut folded = PairRequest::default();
/// folded.fold(PairRequest { every_pair: true, coupling_pairs: false });
/// folded.fold(PairRequest { every_pair: false, coupling_pairs: true });
/// assert_eq!(folded, PairRequest { every_pair: true, coupling_pairs: true });
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PairRequest {
    /// Every state's gradient h_QQ beside every pair's h_PQ, the full h_A
    /// eq. qd3 reads ([`Nevpt2EigenvectorResponseOutput::gradients`]).
    pub every_pair: bool,
    /// Each pair's multipliers, adjoint and densities, which h^AB_PQ's
    /// term (i) at W^PQ reads ([`Nevpt2EigenvectorResponseOutput::pair`]).
    pub coupling_pairs: bool,
}

impl fb_core_gpu::flow::Request for PairRequest {
    fn fold(&mut self, other: Self) {
        self.every_pair |= other.every_pair;
        self.coupling_pairs |= other.coupling_pairs;
    }
}

/// The run's line: the state, the largest term, the sum rule, the
/// smallest gap and the residuals.
fn report(out: &Nevpt2EigenvectorResponseOutput) -> Vec<String> {
    let s = &out.scalars;
    let worst = out.residuals.iter().fold(0.0_f64, |m, r| m.max(*r));
    Vec::from([format!(
        "{}: QD state {} term (ii) max |H| {:.6e}, sum rule {:.1e}, smallest QD gap {:.6e} \
         hartree, the couplings' largest residual {worst:.1e}",
        Nevpt2EigenvectorResponseStep::NAME,
        s.state,
        s.largest,
        s.sum_rule,
        s.qd_gap
    )])
}

/// `nevpt2_eigenvector_response.json`, `.npy` and `nevpt2_couplings.npy`
/// (the module doc's "Its files").
impl Entry for Nevpt2EigenvectorResponseStep {
    type Options = crate::StepTable;

    fn gauge(_: &Config) -> &'static [&'static str] {
        &[CasscfStep::NAME]
    }

    fn files(config: &Config, dims: &Dims) -> Vec<File<Nevpt2EigenvectorResponseOutput>> {
        let n = config.options::<CasscfStep>().nroots;
        let mut files = files::files(config, dims, n * n.saturating_sub(1) / 2);
        files.extend(weights::files(n));
        files
    }

    fn lines(out: &Nevpt2EigenvectorResponseOutput, _: &Shared) -> Vec<String> {
        report(out)
    }
}
