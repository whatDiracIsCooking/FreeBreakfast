//! The NEVPT2 nuclear gradient over the parent's reference
//! (`docs/nevpt2_gradient.md`, "Steps"), as `nevpt2_response`,
//! the CASSCF's `df_gradient` and `gradient` sequence it, from crate
//! functions alone and with no SCF in the plan. [`run`] lays out
//! one step beside the manager's, [`GradientS`], whose body is five
//! stages, each a function:
//!
//! 1. **The reference**, the parent's `casscf`: `fb_mcscf::solve` from the
//!    system's start, then its canonicalization, as the `[casscf]` step.
//! 2. **The point** ([`point`]), as `nevpt2_response` builds it: Cᵀ h C
//!    (`common::water::host_h_mo`) and B over every orbital
//!    (`EriManager::transform`), the active-space integrals and H₀ in the
//!    sigma, the root's RDMs (`rdm12`), the Fock matrices and g
//!    (`fock::build`), H (`Hessian::new`) and H̃ over it
//!    (`RelaxedHessian`) at `[casscf] response_tolerance`'s default.
//! 3. **The Lagrangian** ([`lagrangian`]) at the variant: the
//!    state-specific SC or PC one, `nevpt2::lagrangian::Tenants::lagrangian`
//!    over the class walk backwards at the energy's floor, 0
//!    (`common::water::walk_at`), its lowest `frozen` core orbitals
//!    frozen. It leaves the [`Multipliers`] the pass takes: the mix, ζ's
//!    pairs, Z, z and Θ, and the extra MO adjoint (h̄, Λ, X).
//! 4. **The pass** ([`pass`]), `gradient::Tenants::with_adjoint` at the
//!    multipliers (`common::point_lagrangian::pass`): D, W, the
//!    three-center term and the metric weight.
//! 5. **The sum** (`common::point_lagrangian::sum`),
//!    `fb_integrals_host::df_gradient`'s one-electron terms at D and W,
//!    its two-electron term at the pass's W_PQ, and their total, as the
//!    CASSCF's `gradient` sums them.
//!
//! **A QD state** at fixed weights ([`qd`]) runs the same stages
//! but the third, which is [`qd_lagrangians`]: over a state average's
//! roots, the point at the weights, E\[W\]'s elements forward
//! (`lagrangian::Tenants::qd_forward` over `nevpt2::qd`'s SC or PC call at
//! the energy's floor, 0), H_eff's eigenpairs (`nevpt2::qd::heff`), then
//! per state K its W (`lagrangian::state`) and `qd_lagrangian` at it over
//! the QD walk backwards (`common::water::qd_walk_at`), its mix ρ, ζ's pair
//! matrix and Θ every pair handed to the pass, as `nevpt2_response` hands
//! them to the CASSCF's `df_gradient`. Its tenants are [`lagrangian_spans`]' QD
//! arm, `Spans::qd` over the QD walks' scratch. The variant's lowest
//! `frozen` core orbitals are frozen on this arm as on the state-specific
//! one, through the same [`functional`].
//!
//! **An open shell** (`docs/nevpt2_gradient.md`, "Open shells")
//! runs [`run`] and [`qd`] as they are: nothing in the equations changes,
//! and every stage is over the system's α and β string sets, which
//! `System::scf` takes apart from an ROHF row's N_α and N_β.
//!
//! **At dynamic weights** (a [`Reference::Casscf`] at `beta`), the
//! QD state's third stage takes first, as `nevpt2_response`'s dynamic path
//! sequences them, G and the roots' Z-vectors ([`roots_solve`]): each
//! root's orbital gradient g_r at its own RDMs (`rdm12` at e_r, then
//! `fock::build`), then `dynamic_response::Tenants::solve` on H̃ at G; and
//! each state's Lagrangian is `qd_lagrangian_dynamic` over them, its mix
//! ρ + q + u. [`qd_without_q_and_u`] is the steps' control: the same with
//! `Tenants::without_q_and_u` set, W′ = 0: q and u dropped and the
//! Z-vector the fixed-weight solve's.
//!
//! **A coupling** at fixed weights ([`couplings`]) is the QD
//! state's stages as `nevpt2_response`, the CASSCF's `df_gradient` and
//! the NEVPT2's `nac` sequence `[nac]` with `pieces = true`, every pair P < Q of
//! one run: its third is [`couple`], the forward and H_eff's eigenpairs
//! once, then per pair `nevpt2::nac::pair`, h_PQ's `qd_lagrangian` at W^PQ
//! and `Pair::tolerance`, D^PT2 at T^PQ (the QD walk forward over the
//! diagonal pairs, then `nevpt2::nac`'s SC or PC transition density) and
//! d^CAS's and d^PT2's combinations (`fb_mcscf::nac::Tenants::combination`); its fourth
//! h_PQ's pass ([`pass`]) and d^CAS's and d^PT2's (`combination`,
//! [`piece_pass`]); its fifth `nevpt2::nac::coupling` over the three. The
//! step is [`CouplingS`], the gradient's buffers and body with the
//! combination's tenants beside the Lagrangian's. At dynamic weights
//! the roots' Z-vectors come first, as above, h_PQ's Lagrangian
//! is `qd_lagrangian_dynamic` and each piece is moved by its own u
//! (`dynamic_response::Tenants::correct`), as `nevpt2_response` calls
//! them. [`couplings_with`] adds `[nac] pieces = false`'s one pass over
//! the summed functional (`nevpt2::nac::sum_pieces`, d^CAS + d^PT2 one
//! combination at T^PQ with D^X = D^PT2, as the step solves it) and each
//! pair's reverse (Q, P).
//!
//! **The uniform perturber space** ([`uniform`], `docs/nevpt2.md`, "The
//! uniform perturber space") is PC-QD's streamed arm, its step
//! [`UniformS`]: the reference and the point as above, then E\[W\]'s
//! elements forward over the streamed tenants (`lagrangian::Spans::streamed`,
//! laid at the uniform reverse's scratch,
//! `qd_adjoint::uniform_streamed_scratch`, the gate's active-space scratch
//! lent and B down on a host end of its own), `Tenants::qd_forward_rows`
//! over `qd_adjoint::uniform_f3s` and `qd::pc_effective_hamiltonian_uniform`
//! at the model space's h whole (`qd_adjoint::active_hamiltonian`) and the energy's floor, 0,
//! then H_eff's eigenpairs, closed and open shells alike.
//! [`uniform_gradient`] goes on, as the QD state's stages do: at dynamic
//! weights the roots' Z-vectors first, then per state K
//! `Tenants::qd_lagrangian_uniform_rows` at its W over
//! `qd_adjoint::pc_effective_hamiltonian_uniform_adjoint`
//! (`docs/nevpt2_gradient.md`, "The uniform perturber space"), its pass
//! and its sum; and at equal weights E\[W\]'s elements again at roots 0 and
//! 1 turned by [`TURN`] at fixed orbitals, H_eff over the turned reference
//! block, each eigenvalue less its value at the point.
//! [`uniform_couplings`] goes on instead to each pair P < Q's h_PQ, as
//! [`couple`] forms a coupling's: `qd_lagrangian_uniform_rows` at W^PQ
//! (`nevpt2::nac::pair`) and `Pair::tolerance`, its pass, and the pass's
//! terms by `fb_mcscf::nac::numerators`.

use std::ops::DerefMut;

use fb_ci::rdm;
use fb_ci::rdm::Parity;
use fb_ci::sigma::{Layout as CiLayout, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, HostSliceMut, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View};
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriManager, GradientInto};
use fb_mcscf::dynamic_response;
use fb_mcscf::dynamic_weights::DynamicWeights;
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::gradient::{self, MoAdjoint};
use fb_mcscf::hessian::{Hessian, host_len, store_len};
use fb_mcscf::nac;
use fb_mcscf::nevpt2::adjoint::{Functional, TILE_BYTES};
use fb_mcscf::nevpt2::integrals::{Counts, Streamed};
use fb_mcscf::nevpt2::qd as qd_calls;
use fb_mcscf::nevpt2::qd::heff;
use fb_mcscf::nevpt2::qd_adjoint::{self, QdBuilt};
use fb_mcscf::nevpt2::{lagrangian as nevpt2_lagrangian, nac as nevpt2_nac, pc, pc_adjoint};
use fb_mcscf::nevpt2::{sc, sc_adjoint};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Responding, Response};
use fb_mcscf::solve;
use fb_mcscf::zvector::{Dynamic, response_tolerance_for, rotating_pairs};

use super::{Ask, EriS, RING, Reference, Run, Shared, Variant, casscf, lock_eri_and_every_gpu};
use crate::common::point_lagrangian::{self, Passed};
use crate::common::water::{self, BATCH, Contraction, TOLERANCE};
use crate::common::{Carved, Tables};

/// One variant's nuclear gradient and what its Lagrangian reports.
#[derive(Clone, Debug)]
pub struct Gradient {
    /// dE/dR, `n_atom × 3` at `3 A + k`, hartree/bohr.
    pub total: Vec<f64>,
    /// E_corr at the reference.
    pub e_corr: f64,
    /// z^c, `n_mo²` column-major.
    pub zc: Vec<f64>,
    /// The Z-vector's unreduced residual and its products of H̃.
    pub residual: f64,
    pub products: usize,
    /// The gate's six blocks, `Lagrangian::asymmetry`'s order.
    pub asymmetry: [f64; 6],
    /// The reference's roots' energies, hartree.
    pub roots: Vec<f64>,
    /// Of a QD state, H_eff's eigenvalues ascending, hartree; empty
    /// otherwise.
    pub eigenvalues: Vec<f64>,
    /// Of a state-specific SC walk, each class's perturbers the energy's
    /// guard dropped (|N| ≤ 1e-14, its amplitude 0), `Class::ALL`'s
    /// order; zeros under PC and for a QD state.
    pub guarded: [usize; 8],
    /// Of a QD state at dynamic weights its Lagrangian's weight terms p,
    /// a = Gᵀ Z, q = W′ᵀ p and u = W′ᵀ a, a root each; empty otherwise.
    pub weight_terms: [Vec<f64>; 4],
    /// Of a uniform QD state, `QdLagrangian::tau`: max |τ| over the
    /// equal-weight pairs, of the largest |ȳ|; 0 otherwise.
    pub tau: f64,
}

/// `ask`'s nuclear gradient on gpu0: its one variant's, over a one-root
/// [`Reference::Casscf`] at weight 1.
///
/// # Panics
/// If `ask` holds other than one variant, or another reference, or a QD
/// state (an arm [`lagrangian`] has not yet).
pub fn run(ask: Ask) -> Gradient {
    assert_eq!(ask.variants.len(), 1, "one variant a run");
    assert!(!ask.qd, "the state-specific Lagrangian alone");
    assert!(
        matches!(
            &ask.reference,
            Reference::Casscf {
                roots: 1,
                beta: None,
                ..
            }
        ),
        "a one-root CASSCF"
    );
    let plan = super::plan(ask, GradientS::<false>);
    let answer = plan.output(GradientS::<false>).answer.clone();
    answer.expect("the run's gradient")
}

/// `ask`'s QD-NEVPT2 gradients on gpu0 (the module's "A QD state"): its
/// one variant's, of every state K of H_eff in ascending order, over a
/// [`Reference::Casscf`] of two or more roots at fixed weights, or at
/// dynamic ones (the module's "At dynamic weights").
///
/// # Panics
/// If `ask` holds other than one variant, is not QD, or its reference is
/// another or of one root.
pub fn qd(ask: Ask) -> Vec<Gradient> {
    qd_states::<false>(ask)
}

/// [`qd`] at dynamic weights with W′ = 0 (`Tenants::without_q_and_u`,
/// the steps' control): q and u dropped and the Z-vector the fixed-weight
/// solve's, the fixed-weight Lagrangian at the converged weights, its gate
/// reported, not refused.
///
/// # Panics
/// As [`qd`]'s, and if `ask`'s reference is at fixed weights.
pub fn qd_without_q_and_u(ask: Ask) -> Vec<Gradient> {
    assert!(
        matches!(&ask.reference, Reference::Casscf { beta: Some(_), .. }),
        "a dynamically weighted state average"
    );
    qd_states::<true>(ask)
}

/// [`qd`]'s run, q and u dropped at `WITHOUT_Q_AND_U`.
fn qd_states<const WITHOUT_Q_AND_U: bool>(ask: Ask) -> Vec<Gradient> {
    assert_eq!(ask.variants.len(), 1, "one variant a run");
    assert!(ask.qd, "a QD state's Lagrangian");
    assert!(
        matches!(&ask.reference, Reference::Casscf { roots, .. } if *roots > 1),
        "a state average"
    );
    let plan = super::plan(ask, GradientS::<WITHOUT_Q_AND_U>);
    plan.output(GradientS::<WITHOUT_Q_AND_U>).states.clone()
}

/// What the uniform arm ([`uniform`]) gives at the reference's point.
#[derive(Clone, Debug)]
pub struct Uniform {
    /// The reference's roots' energies and weights.
    pub roots: Vec<f64>,
    pub weights: Vec<f64>,
    /// H_eff's eigenvalues ascending, hartree.
    pub eigenvalues: Vec<f64>,
    /// Each class's dropped count of the union solve, `Class::ALL`'s
    /// order, root 0's diagonal element's (every element's is the same
    /// solve's).
    pub dropped: [usize; 8],
    /// Of [`uniform_gradient`], each QD state's gradient, ascending; empty
    /// otherwise.
    pub states: Vec<Gradient>,
    /// Of [`uniform_gradient`] at equal weights, each eigenvalue at roots 0
    /// and 1 turned by [`TURN`] at fixed orbitals, less its value at the
    /// point, hartree; empty otherwise.
    pub turned: Vec<f64>,
    /// Of [`uniform_couplings`], H_eff's eigenvectors, column k at `k n`,
    /// and each pair P < Q's h_PQ; empty otherwise.
    pub vectors: Vec<f64>,
    pub couplings: Vec<UniformCoupling>,
}

/// One pair's h_PQ under the uniform perturber space (the module's "The
/// uniform perturber space") and what its solve reports.
#[derive(Clone, Debug)]
pub struct UniformCoupling {
    /// (P, Q), bra and ket.
    pub states: (usize, usize),
    /// h_PQ = G(W^PQ), `n_atom × 3` at `3 A + k`, hartree/bohr.
    pub h_pq: Vec<f64>,
    /// Its Z-vector's unreduced residual and the tolerance it was solved
    /// at.
    pub residual: f64,
    pub tolerance: f64,
}

/// The rotation of [`Uniform::turned`], 30°.
const TURN: f64 = std::f64::consts::FRAC_PI_6;

/// `ask`'s uniform PC-QD-NEVPT2 on gpu0 (the module's "The uniform
/// perturber space"): its one PC variant over a [`Reference::Casscf`] of
/// two or more roots, at fixed or dynamic weights.
///
/// # Panics
/// If `ask` holds other than one PC variant, is not QD, or its reference
/// is another or of one root.
pub fn uniform(ask: Ask) -> Uniform {
    assert!(
        ask.variants.len() == 1 && ask.variants[0].pc,
        "one PC variant a run"
    );
    assert!(ask.qd, "a QD run");
    assert!(
        matches!(&ask.reference, Reference::Casscf { roots, .. } if *roots > 1),
        "a state average"
    );
    let plan = super::plan(ask, UniformS::<false, false>);
    plan.output(UniformS::<false, false>)
        .uniform
        .clone()
        .expect("the run's answer")
}

/// [`uniform`] with each QD state's gradient (the module's "The uniform
/// perturber space") and, at equal weights, the eigenvalues along a
/// rotation of two roots.
///
/// # Panics
/// [`uniform`]'s.
pub fn uniform_gradient(ask: Ask) -> Uniform {
    assert!(
        ask.variants.len() == 1 && ask.variants[0].pc,
        "one PC variant a run"
    );
    assert!(ask.qd, "a QD run");
    assert!(
        matches!(&ask.reference, Reference::Casscf { roots, .. } if *roots > 1),
        "a state average"
    );
    let plan = super::plan(ask, UniformS::<true, false>);
    plan.output(UniformS::<true, false>)
        .uniform
        .clone()
        .expect("the run's answer")
}

/// [`uniform`] with each pair P < Q's h_PQ (the module's "The uniform
/// perturber space"), at fixed or dynamic weights.
///
/// # Panics
/// [`uniform`]'s.
pub fn uniform_couplings(ask: Ask) -> Uniform {
    assert!(
        ask.variants.len() == 1 && ask.variants[0].pc,
        "one PC variant a run"
    );
    assert!(ask.qd, "a QD run");
    assert!(
        matches!(&ask.reference, Reference::Casscf { roots, .. } if *roots > 1),
        "a state average"
    );
    let plan = super::plan(ask, UniformS::<false, true>);
    plan.output(UniformS::<false, true>)
        .uniform
        .clone()
        .expect("the run's answer")
}

/// The roots' parity as `nevpt2_response` declares it, over the system's
/// sets.
fn declared(s: &Shared) -> Parity {
    fb_mcscf::nevpt2::state::Reference::parity_of((&s.alpha, &s.beta))
}

/// The reference's `dynamic_weights_beta` of a QD run, none otherwise.
fn beta(s: &Shared) -> Option<f64> {
    match &s.ask.reference {
        Reference::Casscf { beta, .. } if s.ask.qd => *beta,
        _ => None,
    }
}

/// One pair's QD-NEVPT2 coupling d_PQ (the module's "A coupling") and
/// what its solves report.
#[derive(Clone, Debug)]
pub struct Coupling {
    /// (P, Q), bra and ket.
    pub states: (usize, usize),
    /// d_PQ at the default options, `n_atom × 3` at `3 A + k`, bohr⁻¹.
    pub total: Vec<f64>,
    /// `nevpt2::nac::coupling`'s numerator, h_PQ + (E_Q − E_P) (d^CAS +
    /// d^PT2) before the CSF terms, and both CSF terms' sum, which
    /// `fb_mcscf::nac::combine` takes at the other options.
    pub numerator: Vec<f64>,
    pub csf: Vec<f64>,
    /// h_PQ, then d^CAS and d^PT2, each with its CSF term.
    pub pieces: [Vec<f64>; 3],
    /// With [`couplings_with`]'s `summed`, d_PQ by `[nac] pieces = false`'s one pass
    /// over the summed functional (`nevpt2::nac::sum_pieces`); none
    /// otherwise.
    pub summed: Option<Vec<f64>>,
    /// h_PQ's mix ρ^PQ (with dynamic weights + q + u), then d^CAS's and
    /// d^PT2's u (zero at fixed weights), a root each.
    pub mixes: [Vec<f64>; 3],
    /// E_Q − E_P, H_eff's eigenvalues.
    pub ediff: f64,
    /// h_PQ's, d^CAS's and d^PT2's unreduced residuals, and the tolerance
    /// each was solved at.
    pub residuals: [f64; 3],
    pub tolerances: [f64; 3],
    /// The reference's roots' energies and H_eff's eigenvalues, hartree.
    pub roots: Vec<f64>,
    pub eigenvalues: Vec<f64>,
    /// The reference's weights, at dynamic weights the converged ones.
    pub weights: Vec<f64>,
}

/// `ask`'s QD-NEVPT2 couplings on gpu0 (the module's "A coupling"): its one
/// variant's, of every pair P < Q of H_eff's states in ascending order,
/// over a [`Reference::Casscf`] of two or more roots at fixed weights, or
/// at dynamic ones (the module's "At dynamic weights").
///
/// # Panics
/// As [`qd`]'s.
pub fn couplings(ask: Ask) -> Vec<Coupling> {
    couplings_with(ask, (false, false))
}

/// [`couplings`], with `summed` each pair's [`Coupling::summed`] too (the
/// one combination of d^CAS's and d^PT2's sum, its multipliers summed into
/// h_PQ's at E_Q − E_P, `nevpt2::nac::sum_pieces`, and one more pass, as `[nac] pieces =
/// false` sequences it), and with `reversed` each pair (P, Q) followed by
/// (Q, P), bra and ket swapped.
///
/// # Panics
/// As [`qd`]'s.
pub fn couplings_with(ask: Ask, (summed, reversed): (bool, bool)) -> Vec<Coupling> {
    assert_eq!(ask.variants.len(), 1, "one variant a run");
    assert!(ask.qd, "a QD state's coupling");
    assert!(
        matches!(&ask.reference, Reference::Casscf { roots, .. } if *roots > 1),
        "a state average"
    );
    match (summed, reversed) {
        (false, false) => pairs::<false, false>(ask),
        (false, true) => pairs::<false, true>(ask),
        (true, false) => pairs::<true, false>(ask),
        (true, true) => pairs::<true, true>(ask),
    }
}

/// [`couplings_with`]'s run at (`SUMMED`, `REVERSED`).
fn pairs<const SUMMED: bool, const REVERSED: bool>(ask: Ask) -> Vec<Coupling> {
    let plan = super::plan(ask, CouplingS::<SUMMED, REVERSED>);
    plan.output(CouplingS::<SUMMED, REVERSED>).couplings.clone()
}

/// The functional's shape at the variant: every orbital an AO's, its
/// lowest `frozen` core orbitals frozen and the rest the walk's
/// correlated core.
fn functional(s: &Shared, v: Variant) -> Functional {
    let y = &s.ask.system;
    let (n, nc, a) = (s.dims.n_ao, y.n_core, y.n_act);
    Functional {
        counts: Counts {
            aux: s.dims.n_aux,
            core: nc - v.frozen,
            act: a,
            virt: n - nc - a,
        },
        frozen: v.frozen,
        electrons: y.electrons.0 + y.electrons.1,
        tile_bytes: TILE_BYTES,
    }
}

/// The Lagrangian's tenants at the variant, after what `device` and
/// `pinned` hold: the state-specific layout, its walk's scratch the
/// contraction's whole walk backwards; of a QD run `Spans::qd`, its walk's
/// scratch the most of the QD walk backwards, the forward elements' and,
/// of a `coupling`, D^PT2's.
fn lagrangian_spans(
    s: &Shared,
    (v, coupling): (Variant, bool),
    (device, pinned): (&mut Layout, &mut Layout),
) -> Result<nevpt2_lagrangian::Spans> {
    let f = functional(s, v);
    if s.ask.qd {
        let (c, roots) = (&f.counts, s.roots);
        let (back, forward, density) = match v.pc {
            false => (
                sc_adjoint::sc_effective_hamiltonian_adjoint_scratch(c, BATCH)?,
                sc::class_energies_scratch(c, BATCH)?,
                nevpt2_nac::sc_scratch(c, roots, BATCH)?,
            ),
            true => (
                pc_adjoint::pc_effective_hamiltonian_adjoint_scratch(c, roots, BATCH, s.lwork)?,
                pc::class_energies_scratch(c, BATCH, s.lwork)?,
                nevpt2_nac::pc_scratch(c)?,
            ),
        };
        // A coupling's D^PT2 walks forward over the same scratch.
        let density = if coupling { density } else { (0, 0) };
        let walk = (
            back.0.max(forward.0).max(density.0),
            back.1.max(forward.1).max(density.1),
        );
        let sets = (&s.alpha, &s.beta);
        let at = (&s.dims, roots);
        return nevpt2_lagrangian::Spans::qd(device, pinned, &f, sets, at, walk, false);
    }
    let walk = match v.pc {
        false => sc_adjoint::class_energies_adjoint_scratch(&f.counts, BATCH)?,
        true => pc_adjoint::class_energies_adjoint_scratch(&f.counts, BATCH, s.lwork)?,
    };
    let sets = (&s.alpha, &s.beta);
    nevpt2_lagrangian::Spans::new(device, pinned, &f, sets, (&s.dims, s.roots), walk)
}

/// The uniform arm's tenants after what `device` and `pinned` hold: the
/// streamed layout at one seed, its walk's scratch the uniform reverse's
/// whole (`qd_adjoint::uniform_streamed_scratch` over the more of the
/// class walks' backwards and forward), which holds the forward's pairs'
/// f3s beside the forward's own; the gate's active-space scratch it is
/// lent, and B's host end.
#[allow(
    clippy::type_complexity,
    reason = "the layout and the two tenants it lends"
)]
fn uniform_spans(
    s: &Shared,
    v: Variant,
    (device, pinned): (&mut Layout, &mut Layout),
) -> Result<(
    nevpt2_lagrangian::Spans,
    (ActiveSpaceScratch<Span<f64>>, Span<f64>),
)> {
    let f = functional(s, v);
    let (c, roots) = (&f.counts, s.roots);
    let back = pc_adjoint::uniform_adjoint_scratch(c, roots, BATCH, s.lwork)?;
    let forward = pc::uniform_scratch(c, roots, BATCH, s.lwork)?;
    let walk = (back.0.max(forward.0), back.1.max(forward.1));
    let parity = declared(s);
    let whole = qd_adjoint::uniform_streamed_scratch(&f, roots, (s.dim(), parity), walk)?;
    let spans = nevpt2_lagrangian::Spans::streamed(
        device,
        pinned,
        &f,
        ((&s.alpha, &s.beta), parity),
        (&s.dims, roots),
        whole,
        (1, true),
        false,
    )?;
    let m = f.n_mo();
    let active = EriManager::active_space_scratch(device, &s.dims, (m, c.act));
    Ok((spans, (active, pinned.span(c.aux * m * m))))
}

/// The point's buffers on gpu0: h and B over every orbital, the root's
/// RDMs, the active-space integrals, `fock::build`'s matrices and
/// scratch, `rdm12`'s scratch and H's store.
struct PointBufs {
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    /// h_eff, the active ERIs, ppaa and papa.
    integrals: [DeviceBuf<f64>; 4],
    /// F^I, F^A, F and g over the packed pairs.
    matrices: [DeviceBuf<f64>; 4],
    fock: DeviceBuf<f64>,
    rdm: DeviceBuf<f64>,
    store: DeviceBuf<f64>,
}

/// What [`point`] hands the Lagrangian: h and B over every orbital on
/// gpu0, E_core and the active-space integrals, the strings, g and H's
/// diagonal over the packed pairs on the host, and H̃.
struct At<'p, 'a, 't> {
    h_mo: Part<'p, f64>,
    b_mo: Part<'p, f64>,
    space: (f64, &'p ActiveSpaceInto<'p>),
    sets: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    gradient: Vec<f64>,
    diagonal: Vec<f64>,
    relaxed: &'p mut RelaxedHessian<'a, 't>,
}

/// What the Lagrangian leaves the pass, on the host: the mix, ζ's pair
/// matrix (none at one root), Z over the packed pairs, z every root's, Θ,
/// and the extra MO adjoint; and the run's report.
#[derive(Clone)]
struct Multipliers {
    mix: Vec<f64>,
    pairs: Option<Vec<f64>>,
    z_o: Vec<f64>,
    z_c: Vec<f64>,
    theta: Vec<f64>,
    h_bar: Vec<f64>,
    lambda: Vec<f64>,
    x: Vec<f64>,
    report: Gradient,
}

/// The layouts `mem_budget` makes and the body carves.
struct Layouts {
    pass: gradient::Spans,
    tables: Tables,
    solve: solve::Spans,
    response: Response,
    lagrangian: nevpt2_lagrangian::Spans,
    /// At dynamic weights, the roots' Z-vectors'.
    dynamic: Option<dynamic_response::Spans>,
    /// Of a coupling run, d^CAS's and d^PT2's combination.
    combination: Option<nac::Spans>,
    /// Of the uniform arm, the active-space scratch its tenants are lent
    /// and B's host end.
    uniform: Option<(ActiveSpaceScratch<Span<f64>>, Span<f64>)>,
}

/// At dynamic weights, the roots' buffers on gpu0 (the module's "At
/// dynamic weights"): a root's γ and Γ, `rdm12`'s scratch, `fock::build`'s
/// matrices and scratch, G (`count` a root), the roots' z_o (`count` a
/// root) and z_c (`roots · dim` a root).
struct RootsBufs {
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    rdm: DeviceBuf<f64>,
    /// F^I, F^A, F and g over the packed pairs.
    matrices: [DeviceBuf<f64>; 4],
    fock: DeviceBuf<f64>,
    gradients: DeviceBuf<f64>,
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
}

/// The step's buffers, its layouts and its answer.
pub(super) struct Out {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    vectors: DeviceBuf<f64>,
    /// The CASSCF's CI guess, its committed point's roots.
    guess: DeviceBuf<f64>,
    point: PointBufs,
    /// The sums' h̄, Λ and X.
    adjoint: [DeviceBuf<f64>; 3],
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
    d: DeviceBuf<f64>,
    w: DeviceBuf<f64>,
    info: DeviceBuf<i32>,
    host_info: Option<PinnedBuf<i32>>,
    staging: Option<PinnedBuf<f64>>,
    strings: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    layouts: Option<Layouts>,
    answer: Option<Gradient>,
    /// Of a QD run, the host end each state's h̄, Λ and X come down
    /// through, `n_aux n_mo²` (one double otherwise), and the states'
    /// answers.
    qd_end: Option<PinnedBuf<f64>>,
    states: Vec<Gradient>,
    /// At dynamic weights, the roots' buffers.
    roots: Option<RootsBufs>,
    /// Of a coupling run, its buffers and every pair's answer.
    pieces: Option<PieceBufs>,
    couplings: Vec<Coupling>,
    /// The uniform arm's answer.
    uniform: Option<Uniform>,
}

/// A coupling run's buffers on gpu0: D^PT2 and d^CAS's then d^PT2's Z,
/// z and basis-motion matrix.
struct PieceBufs {
    d_pt2: DeviceBuf<f64>,
    z_o: [DeviceBuf<f64>; 2],
    z_c: [DeviceBuf<f64>; 2],
    motion: [DeviceBuf<f64>; 2],
}

/// The gradient's step: the module's five stages, of a dynamically
/// weighted QD run with q and u dropped at `WITHOUT_Q_AND_U`.
#[derive(Clone, Copy)]
pub(super) struct GradientS<const WITHOUT_Q_AND_U: bool>;

impl<const WITHOUT_Q_AND_U: bool> Step<Run> for GradientS<WITHOUT_Q_AND_U> {
    const NAME: &'static str = "nevpt2_gradient";
    type Output = Out;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Out> {
        &bus.gradient
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let least = least(s, gpus);
        on.bytes(EriS, least.0, least.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Out> {
        laid_out(s, budget, (false, false))
    }

    fn compute(
        out: &mut Out,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let at = (view.shared(), &view.read(EriS).manager);
        body(out, at, held, (lease, (WITHOUT_Q_AND_U, (false, false))))
    }

    fn load(
        _: &mut Out,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Out,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The uniform arm's step (the module's "The uniform perturber space"):
/// the gradient's buffers with the uniform tenants, and [`uniform_body`],
/// each state's gradient with `GRADIENT` and each pair's h_PQ with
/// `COUPLING`.
#[derive(Clone, Copy)]
pub(super) struct UniformS<const GRADIENT: bool, const COUPLING: bool>;

impl<const GRADIENT: bool, const COUPLING: bool> Step<Run> for UniformS<GRADIENT, COUPLING> {
    const NAME: &'static str = "nevpt2_uniform";
    type Output = Out;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Out> {
        &bus.gradient
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let least = least(s, gpus);
        on.bytes(EriS, least.0, least.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Out> {
        laid_out(s, budget, (false, true))
    }

    fn compute(
        out: &mut Out,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        uniform_body(
            out,
            (view.shared(), &view.read(EriS).manager),
            held,
            (lease, (GRADIENT, COUPLING)),
        )
    }

    fn load(
        _: &mut Out,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Out,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The uniform arm's body over the manager: the reference and the point,
/// then B down onto its host end, E\[W\]'s elements forward over the
/// streamed tenants ([`uniform_elements`]) and H_eff's eigenpairs; with
/// `gradient`, at dynamic weights the roots' Z-vectors ([`roots_at`]),
/// each state's Lagrangian ([`uniform_multipliers`]), at equal weights
/// the eigenvalues along a rotation of roots 0 and 1
/// ([`turned_eigenvalues`]), and
/// each state's pass and sum; with `coupling`, after the roots' Z-vectors,
/// each pair P < Q's Lagrangian at W^PQ, its pass and its numerator.
#[allow(
    clippy::too_many_lines,
    reason = "the reference, the point, the forward, each state, then the passes"
)]
fn uniform_body(
    out: &mut Out,
    (s, manager): (&Shared, &EriManager),
    held: &mut Held<'_>,
    (lease, (gradient, coupling)): (&Lease<'_>, (bool, bool)),
) -> Status {
    let (n, dim, roots) = (s.dims.n_ao, s.dim(), s.roots);
    let v = s.ask.variants[0];
    let f = functional(s, v);
    let Layouts {
        pass: pass_spans,
        tables,
        solve: solve_spans,
        response,
        lagrangian: lagrangian_spans,
        dynamic,
        uniform,
        ..
    } = out.layouts.take().expect("laid out once");
    let (active, b_end) = uniform.expect("the uniform arm's tenants");
    let mut t = tables.carve(lease, (&s.alpha, &s.beta));
    let ends = (&mut out.strings, &mut out.staging);
    super::start(s, held, &mut t, ends, (&mut out.h, &mut out.c))?;
    let h = part(&out.h, 0, n * n);
    let at = (
        &mut out.c,
        &mut out.vectors,
        &mut out.guess,
        &mut out.staging,
    );
    let (energies, weights) = casscf(s, manager, held, (solve_spans, lease), &mut t, h, at)?;
    let (c, h) = (part(&out.c, 0, n * n), part(&out.h, 0, n * n));
    let vectors = part(&out.vectors, 0, roots * dim);
    let host = download(held, &mut out.staging, &vectors, roots * dim)?;
    let miss = super::swap_miss(&host, s.alpha.count(), declared(s));
    assert!(
        miss <= super::PARITY_BAR,
        "the roots declared {:?} miss it by {miss:e}",
        declared(s)
    );
    let mut tenants = lagrangian_spans.carve_lent(lease, active.carve(lease));
    let mut b = Some(lease.pinned(0, b_end));
    let mut dynamic = (dynamic.map(|d| d.carve(lease)))
        .zip(out.roots.as_mut())
        .zip(beta(s));
    let (host_info, info) = (&mut out.host_info, &mut out.info);
    let (adjoint, end, guess) = (&mut out.adjoint, &mut out.qd_end, &mut out.guess);
    let ends = (&mut out.staging, &mut out.slab[..]);
    let (elements, (eigenvalues, eigenvectors), (states, pairs), turned) = point(
        s,
        (manager, held),
        &mut out.point,
        (&mut t, response.carve(lease)),
        (h, c, vectors),
        (&energies, &weights),
        ends,
        |held, at| {
            let At {
                h_mo,
                b_mo,
                space,
                sets,
                diagonal,
                relaxed,
                ..
            } = at;
            let up = b.take().expect("B's host end is home");
            b = Some((held.gpu(0).stream()).download(up, &b_mo)?.sync()?);
            let parity = declared(s);
            let flags = (&mut *host_info, &mut *info);
            let at_roots = (sets, (vectors, parity));
            let elements = uniform_elements(
                held.gpu(0),
                &mut tenants,
                (&f, h_mo, &mut b),
                at_roots,
                &weights,
                flags,
            )?;
            let totals: Vec<f64> = elements.iter().map(|e| e.total).collect();
            let (eigenvalues, eigenvectors) = heff(&energies, &totals);
            println!("uniform PC: H_eff's eigenvalues {eigenvalues:?}");
            let spectrum = (eigenvalues.clone(), eigenvectors.clone());
            if !gradient && !coupling {
                return Ok((elements, spectrum, (Vec::new(), Vec::new()), Vec::new()));
            }
            let point = ((c, h), (sets, vectors), space);
            let at = (&mut *relaxed, &diagonal[..]);
            let solved = roots_at(
                s,
                Contraction::Pc,
                (manager, held),
                point,
                at,
                dynamic.as_mut(),
                end,
            )?;
            let dynamic =
                (solved.as_ref()).map(|(_, b, theta, w)| weights_term(b, theta, *w, &energies));
            if coupling {
                let mut pairs = Vec::new();
                for p in 0..roots {
                    for q in p + 1..roots {
                        let pq = nevpt2_nac::pair(&eigenvalues, &eigenvectors, (p, q), false)?;
                        let tolerance = pq.tolerance(TOLERANCE);
                        let h_pq = uniform_multipliers(
                            s,
                            &f,
                            (manager, held),
                            ((h_mo, &mut b), sets, &mut *relaxed, &diagonal),
                            &mut tenants,
                            ((c, h, vectors), (&energies, &weights)),
                            (&pq.w, tolerance, dynamic.as_ref()),
                            (&mut *adjoint, &mut *end, (&mut *host_info, &mut *info)),
                        )?;
                        println!(
                            "uniform PC: <{p}|d{q}>'s h_PQ residual {:.1e} at {tolerance:.1e}",
                            h_pq.report.residual
                        );
                        pairs.push(((p, q), tolerance, h_pq));
                    }
                }
                return Ok((elements, spectrum, (Vec::new(), pairs), Vec::new()));
            }
            let mut states = Vec::new();
            for k in 0..roots {
                let (w, _) = nevpt2_lagrangian::state(&eigenvalues, &eigenvectors, k)?;
                let mut state = uniform_multipliers(
                    s,
                    &f,
                    (manager, held),
                    ((h_mo, &mut b), sets, &mut *relaxed, &diagonal),
                    &mut tenants,
                    ((c, h, vectors), (&energies, &weights)),
                    (&w, TOLERANCE, dynamic.as_ref()),
                    (&mut *adjoint, &mut *end, (&mut *host_info, &mut *info)),
                )?;
                let e_rho: f64 = (0..roots).map(|r| w[r + roots * r] * energies[r]).sum();
                state.report.e_corr = eigenvalues[k] - e_rho;
                state.report.eigenvalues.clone_from(&eigenvalues);
                println!(
                    "uniform PC: state {k}'s max |τ| of max |ȳ| {:.1e}",
                    state.report.tau
                );
                states.push(state);
            }
            let turned = match rotating_pairs(&weights).any(|r| r) {
                true => Vec::new(),
                false => {
                    let (cos, sin) = (TURN.cos(), TURN.sin());
                    let mut rotated = host.clone();
                    for i in 0..dim {
                        let (x0, x1) = (host[i], host[dim + i]);
                        rotated[i] = cos * x0 - sin * x1;
                        rotated[dim + i] = sin * x0 + cos * x1;
                    }
                    upload(held, end, &rotated, guess)?;
                    let turned_roots = (sets, (part(guess, 0, roots * dim), parity));
                    let flags = (&mut *host_info, &mut *info);
                    let elements = uniform_elements(
                        held.gpu(0),
                        &mut tenants,
                        (&f, h_mo, &mut b),
                        turned_roots,
                        &weights,
                        flags,
                    )?;
                    let at_turn = turned_eigenvalues(&energies, &elements, (cos, sin));
                    (at_turn.iter().zip(&eigenvalues))
                        .map(|(t, e)| t - e)
                        .collect()
                }
            };
            Ok((elements, spectrum, (states, Vec::new()), turned))
        },
    )?;
    let mut answers = Vec::new();
    let mut couplings = Vec::new();
    if coupling {
        let mut pass_tenants = pass_spans.carve(lease)?;
        for ((p, q), tolerance, multipliers) in pairs {
            let passed = pass(
                s,
                (manager, held),
                &mut pass_tenants,
                ((c, vectors, &weights), (&t.sets.0, &t.sets.1)),
                &out.point,
                &multipliers,
                (&mut out.z_o, &mut out.z_c, &mut out.d, &mut out.w),
                &mut out.staging,
            )?;
            let one = [(
                &passed.d[..],
                &passed.w[..],
                &passed.w_pq[..],
                &passed.three_center[..],
            )];
            let mut h_pq = vec![0.0; passed.three_center.len()];
            let sets = (&s.basis, &s.aux, &s.ask.system.molecule);
            nac::numerators(sets, &one, None, &mut h_pq);
            couplings.push(UniformCoupling {
                states: (p, q),
                h_pq,
                residual: multipliers.report.residual,
                tolerance,
            });
        }
    } else if gradient {
        let mut pass_tenants = pass_spans.carve(lease)?;
        for multipliers in states {
            let passed = pass(
                s,
                (manager, held),
                &mut pass_tenants,
                ((c, vectors, &weights), (&t.sets.0, &t.sets.1)),
                &out.point,
                &multipliers,
                (&mut out.z_o, &mut out.z_c, &mut out.d, &mut out.w),
                &mut out.staging,
            )?;
            let mut answer = multipliers.report;
            answer.total =
                point_lagrangian::sum((&s.basis, &s.aux, &s.ask.system.molecule), &passed);
            answer.roots.clone_from(&energies);
            answers.push(answer);
        }
    }
    out.uniform = Some(Uniform {
        roots: energies,
        weights,
        eigenvalues,
        dropped: elements[0].classes.each_ref().map(|c| c.dropped),
        states: answers,
        turned,
        vectors: match coupling {
            true => eigenvectors,
            false => Vec::new(),
        },
        couplings,
    });
    Ok(())
}

/// E\[W\]'s elements over the uniform tenants at `at_roots`, the
/// orbitals' h `h_mo` and B on its host end `b`: `qd_forward_rows` over
/// [`uniform_forward`].
#[allow(
    clippy::type_complexity,
    reason = "the forward's operands, as qd_forward_rows takes them"
)]
fn uniform_elements<'a>(
    gpu: &GpuResources,
    tenants: &mut nevpt2_lagrangian::Tenants<'a>,
    (f, h_mo, b): (
        &Functional,
        Part<'_, f64>,
        &mut Option<PinnedScratch<'a, f64>>,
    ),
    at_roots: (
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        (Part<'_, f64>, Parity),
    ),
    weights: &[f64],
    (host_info, info): (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
) -> Result<Vec<pc::ClassEnergies>> {
    tenants.qd_forward_rows(
        gpu,
        (h_mo, b),
        at_roots,
        weights,
        |gpu, built, source, host, scratch| {
            let flags = (host_info, info);
            uniform_forward(gpu, f, built, source, at_roots, (host, scratch), flags)
        },
    )
}

/// H_eff's eigenvalues ascending at the roots turned by R, roots 0 and 1
/// to c₀ cos − c₁ sin and c₀ sin + c₁ cos at (`cos`, `sin`), from the
/// turned roots' `elements`: the reference block h′ = Rᵀ diag(E) R over
/// the CASSCF `energies`, its diagonal in [`heff`]'s energies and the rest
/// with the couplings.
fn turned_eigenvalues(
    energies: &[f64],
    elements: &[pc::ClassEnergies],
    (cos, sin): (f64, f64),
) -> Vec<f64> {
    let n = energies.len();
    let r = |m: usize, k: usize| match (m, k) {
        (0, 0) | (1, 1) => cos,
        (1, 0) => -sin,
        (0, 1) => sin,
        _ => f64::from(u8::from(m == k)),
    };
    let reference =
        |i: usize, j: usize| -> f64 { (0..n).map(|m| r(m, i) * energies[m] * r(m, j)).sum() };
    let diagonal: Vec<f64> = (0..n).map(|i| reference(i, i)).collect();
    let totals: Vec<f64> = (0..n * n)
        .map(|at| {
            let (i, j) = (at / n, at % n);
            let off = if i == j {
                0.0
            } else {
                reference(i.min(j), i.max(j))
            };
            elements[at].total + off
        })
        .collect();
    heff(&diagonal, &totals).0
}

/// One uniform QD state's or pair's Lagrangian at the point, at W `w` (a
/// state's or a coupling's W^PQ) and the Z-vector's `tolerance`, over the
/// `roots` at `weights` with their CASSCF `energies`:
/// `qd_lagrangian_uniform_rows` over `qd_adjoint::
/// pc_effective_hamiltonian_uniform_adjoint` at H̄ = W and the energy's
/// floor, 0, with `dynamic`'s weights term; packed as [`qd_multipliers`]'
/// ([`packed`]), Λ on the host and h̄ and X down through `end`.
#[allow(
    clippy::too_many_arguments,
    reason = "the Lagrangian's call, spelled out"
)]
#[allow(
    clippy::type_complexity,
    reason = "the point's fields, the sums' tenants, their host end and the walk's flags"
)]
fn uniform_multipliers<'a>(
    s: &Shared,
    f: &Functional,
    (manager, held): (&EriManager, &mut Held<'_>),
    ((h_mo, b), sets, relaxed, diagonal): (
        (Part<'_, f64>, &mut Option<PinnedScratch<'a, f64>>),
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        &mut RelaxedHessian<'_, '_>,
        &[f64],
    ),
    tenants: &mut nevpt2_lagrangian::Tenants<'a>,
    ((c, h, roots), (energies, weights)): (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (&[f64], &[f64]),
    ),
    (w, tolerance, dynamic): (&[f64], f64, Option<&Dynamic<'_>>),
    (adjoint, end, (host_info, info)): (
        &mut [DeviceBuf<f64>; 3],
        &mut Option<PinnedBuf<f64>>,
        (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
    ),
) -> Result<Multipliers> {
    let (m, q, dim, n) = (s.dims.n_ao, s.dims.n_aux, s.dim(), s.roots);
    let count = diagonal.len();
    let rotating: Vec<bool> = rotating_pairs(weights).collect();
    let (mut zc, mut z_o, mut z_c) = (vec![0.0; m * m], vec![0.0; count], vec![0.0; n * dim]);
    let rotated = rotating.iter().filter(|&&r| r).count();
    let (mut theta, mut zeta) = (vec![0.0; rotated], vec![0.0; n * (n - 1) / 2]);
    let mut lambda = vec![0.0; q * m * m];
    let [h_bar, _, x] = adjoint;
    let got = tenants.qd_lagrangian_uniform_rows(
        manager,
        (&s.dims, &s.basis),
        held,
        (c, h, h_mo, b),
        (sets, (roots, declared(s))),
        (weights, energies, w),
        |gpu, _, pairs, source, bars, target, host, scratch| {
            qd_adjoint::pc_effective_hamiltonian_uniform_adjoint(
                gpu,
                &f.counts,
                source,
                pairs,
                w,
                BATCH,
                0.0,
                bars,
                target,
                (host, &mut *host_info),
                scratch,
                &mut *info,
            )
        },
        (relaxed, diagonal, tolerance),
        (
            &mut part_mut(h_bar, 0, m * m),
            &mut lambda[..],
            &mut part_mut(x, 0, m * m),
        ),
        (
            &mut zc[..],
            &mut z_o[..],
            &mut z_c[..],
            &mut theta[..],
            &mut zeta[..],
        ),
        dynamic,
        None,
        None,
    )?;
    let sums = (
        download(held, end, h_bar, m * m)?,
        lambda,
        download(held, end, x, m * m)?,
    );
    Ok(packed(
        (n, &rotating),
        (&zeta, &theta),
        (z_o, z_c, zc),
        sums,
        &got,
        dynamic.is_some(),
    ))
}

/// E\[W\]'s elements under the uniform perturber space, the arm's
/// forward walk over `built`'s pairs (`qd_forward_rows`' walk): every
/// ordered pair's f3s by `qd_adjoint::uniform_f3s` in the front of
/// `scratch`, over the roots `vectors` of `sets` at their declared parity,
/// then `qd::pc_effective_hamiltonian_uniform` over `source`'s blocks at
/// the model space's h whole (`qd_adjoint::active_hamiltonian`) and the
/// energy's floor, 0, in the rest. Its elements n × n row-major.
#[allow(
    clippy::type_complexity,
    reason = "the walk's operands, as qd_forward_rows hands them"
)]
fn uniform_forward<H>(
    gpu: &GpuResources,
    f: &Functional,
    built: &QdBuilt<'_>,
    source: &Streamed<'_, H>,
    (sets, (vectors, parity)): (
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        (Part<'_, f64>, Parity),
    ),
    (host, scratch): (&mut Option<H>, &mut PartMut<'_, f64>),
    (host_info, info): (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
) -> Result<Vec<pc::ClassEnergies>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let dim = sets.0.strings().len() * sets.1.strings().len();
    let n = vectors.len() / dim;
    let pairs_len = n * (n - 1) * 2 * f.counts.act.pow(6);
    let (mut f3s, mut work) = split_at_mut(scratch, pairs_len);
    qd_adjoint::uniform_f3s(gpu, f, built, sets, (&vectors, parity), &mut f3s, &mut work)?;
    let pairs = built.uniform_pairs(&f3s);
    let model = qd_adjoint::active_hamiltonian(gpu, &pairs, host)?;
    let given: Vec<_> = pairs.into_iter().map(Some).collect();
    qd_calls::pc_effective_hamiltonian_uniform(
        gpu,
        &f.counts,
        source,
        &given,
        (&model, false),
        BATCH,
        0.0,
        host,
        host_info,
        &mut work,
        info,
    )
}

/// The manager's least bytes, device and pinned, of the calls the body
/// makes over `gpus`.
fn least(s: &Shared, gpus: usize) -> (usize, usize) {
    let (d, y) = (&s.dims, &s.ask.system);
    let (n, o, a) = (d.n_ao, y.n_core + y.n_act, y.n_act);
    let calls = [
        EriManager::active_space_least(d, (n, a), RING),
        EriManager::jk_least(d, (Some(o), 1), (2, RING)),
        EriManager::transform_least(d, (n, n)),
        EriManager::lambda_least(d, (n, n)),
        gradient::adjoint_least(d, &s.aux, (o, n), gpus),
    ];
    (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)))
}
/// The step's `Output` on gpu0 (the module's "A coupling" with
/// `coupling`): the pass's tenants first, where its manager calls take
/// them, then the tables, the solve's, H̃'s response, the Lagrangian's, the
/// roots' at dynamic weights and a coupling's combination.
#[allow(
    clippy::too_many_lines,
    reason = "the step's layout and buffers, in order"
)]
fn laid_out(s: &Shared, budget: &Budget<'_>, (coupling, uniform): (bool, bool)) -> Result<Out> {
    let y = &s.ask.system;
    let (n, q, nc, a) = (s.dims.n_ao, s.dims.n_aux, y.n_core, y.n_act);
    let (m, roots, dim) = (n, s.roots, s.dim());
    let count = Pairs::new(m, nc, a)?.count();
    gradient::adjoint_fits(
        &s.dims,
        &s.aux,
        (nc + a, m),
        budget.gpus(),
        (None, u64::MAX),
        1,
    )?;
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let pass = gradient::Spans::lagrangian(
        &s.dims,
        s.basis.natoms() as usize,
        (m, nc, a),
        (roots, dim),
        1,
    );
    let (d, p) = pass.gpu0();
    let _: Span<u8> = device.span(d);
    let _: Span<u8> = pinned.span(p);
    let tables = Tables::new(&mut device, &s.dims, (&s.alpha, &s.beta), (m, a))?;
    let sigma: &SigmaSpans = &tables.sigmas.0;
    let solve = solve::Spans::new(
        &mut device,
        &mut pinned,
        &s.dims,
        (sigma, &s.alpha, &s.beta),
        (n, nc, a),
        roots,
        |o| s.lwork(o),
    )?;
    let sets = (&s.alpha, &s.beta);
    let response = Response::new(
        &mut device,
        &mut pinned,
        sigma,
        sets,
        (m, nc, a),
        (roots, 1),
    );
    let v = s.ask.variants[0];
    let (lagrangian, uniform) = match uniform {
        true => {
            let (spans, lent) = uniform_spans(s, v, (&mut device, &mut pinned))?;
            (spans, Some(lent))
        }
        false => (
            lagrangian_spans(s, (v, coupling), (&mut device, &mut pinned))?,
            None,
        ),
    };
    let combination = coupling
        .then(|| nac::Spans::new(&mut device, &mut pinned, (n, m, nc, a), (roots, dim)))
        .transpose()?;
    let dynamic =
        beta(s).map(|_| dynamic_response::Spans::new(&mut device, &mut pinned, count, roots));
    budget.scratch(0, Kind::Device, device.bytes());
    budget.scratch(0, Kind::Pinned, pinned.bytes());
    let staging = [
        n * n,
        q * m * m,
        host_len(m, nc, a),
        sigma.staging_len(),
        count,
        roots * dim,
        a.pow(4),
    ]
    .into_iter()
    .max()
    .unwrap_or(1);
    let strings = |set: &StringSet| DeviceStringSet::staging_len(set);
    let strings = strings(&s.alpha).max(strings(&s.beta));
    lock_eri_and_every_gpu(budget);
    let dev = |len: usize| budget.device(0, len.max(1));
    let (m2a2, a4) = (m * m * a * a, a.pow(4));
    Ok(Out {
        c: dev(n * n),
        h: dev(n * n),
        vectors: dev(roots * dim),
        guess: dev(roots * dim),
        point: PointBufs {
            h_mo: dev(m * m),
            b_mo: dev(q * m * m),
            gamma: dev(a * a),
            gamma2: dev(a4),
            integrals: [a * a, a4, m2a2, m2a2].map(dev),
            matrices: [m * m, m * m, m * m, count].map(dev),
            fock: dev(fock::scratch_len(n, m, a)),
            rdm: dev(rdm::scratch_len(a, dim)),
            store: dev(store_len(n, m, nc, a)),
        },
        adjoint: [m * m, q * m * m, m * m].map(dev),
        z_o: dev(count),
        z_c: dev(roots * dim),
        d: dev(n * n),
        w: dev(n * n),
        info: budget.device::<i32>(0, 1),
        host_info: Some(budget.pinned::<i32>(0, 1)),
        staging: Some(budget.pinned(0, staging)),
        strings: Some(budget.pinned(0, strings)),
        slab: vec![f64::NAN; q * a * m],
        layouts: Some(Layouts {
            pass,
            tables,
            solve,
            response,
            lagrangian,
            dynamic,
            combination,
            uniform,
        }),
        answer: None,
        qd_end: Some(budget.pinned(0, if s.ask.qd { q * m * m } else { 1 })),
        states: Vec::new(),
        roots: beta(s).map(|_| RootsBufs {
            gamma: dev(a * a),
            gamma2: dev(a4),
            rdm: dev(rdm::scratch_len(a, dim)),
            matrices: [m * m, m * m, m * m, count].map(dev),
            fock: dev(fock::scratch_len(n, m, a)),
            gradients: dev(count * roots),
            z_o: dev(count * roots),
            z_c: dev(roots * dim * roots),
        }),
        pieces: coupling.then(|| PieceBufs {
            d_pt2: dev(m * m),
            z_o: [count; 2].map(dev),
            z_c: [roots * dim; 2].map(dev),
            motion: [n * n; 2].map(dev),
        }),
        couplings: Vec::new(),
        uniform: None,
    })
}

/// The step's body (the module's doc) over the manager: the reference,
/// then a coupling run's every pair ([`couple`]), a QD run's every state,
/// or the state-specific gradient, q and u dropped at `without_q_and_u`.
#[allow(clippy::too_many_lines, reason = "the stages, in order, of each arm")]
fn body(
    out: &mut Out,
    (s, manager): (&Shared, &EriManager),
    held: &mut Held<'_>,
    (lease, (without_q_and_u, couplings)): (&Lease<'_>, (bool, (bool, bool))),
) -> Status {
    let (n, dim, roots) = (s.dims.n_ao, s.dim(), s.roots);
    let v = s.ask.variants[0];
    let Layouts {
        pass: pass_spans,
        tables,
        solve: solve_spans,
        response,
        lagrangian: lagrangian_spans,
        dynamic,
        combination,
        uniform: _,
    } = out.layouts.take().expect("laid out once");
    let mut t = tables.carve(lease, (&s.alpha, &s.beta));
    let ends = (&mut out.strings, &mut out.staging);
    super::start(s, held, &mut t, ends, (&mut out.h, &mut out.c))?;

    let h = part(&out.h, 0, n * n);
    let at = (
        &mut out.c,
        &mut out.vectors,
        &mut out.guess,
        &mut out.staging,
    );
    let (energies, weights) = casscf(s, manager, held, (solve_spans, lease), &mut t, h, at)?;

    let (c, h) = (part(&out.c, 0, n * n), part(&out.h, 0, n * n));
    let vectors = part(&out.vectors, 0, roots * dim);
    // The parity `nevpt2_response` declares of these roots, held against
    // them on the host.
    let host = download(held, &mut out.staging, &vectors, roots * dim)?;
    let miss = super::swap_miss(&host, s.alpha.count(), declared(s));
    println!(
        "the roots declared {:?}: max |c - s c^T| / max |c| = {miss:.1e}",
        declared(s)
    );
    assert!(
        miss <= super::PARITY_BAR,
        "the roots declared {:?} miss it by {miss:e}",
        declared(s)
    );
    let mut tenants = lagrangian_spans.carve(lease);
    tenants.without_q_and_u = without_q_and_u;
    let mut dynamic = (dynamic.map(|d| d.carve(lease)))
        .zip(out.roots.as_mut())
        .zip(beta(s));
    if let Some(combination) = combination {
        let mut bufs = out.pieces.take().expect("a coupling's buffers");
        let mut combining = combination.carve(lease);
        let walk_info = (&mut out.host_info, &mut out.info);
        let ends = (&mut out.staging, &mut out.slab[..]);
        let solved = point(
            s,
            (manager, held),
            &mut out.point,
            (&mut t, response.carve(lease)),
            (h, c, vectors),
            (&energies, &weights),
            ends,
            |held, at| {
                couple(
                    s,
                    v,
                    (manager, held),
                    at,
                    (&mut tenants, &mut combining),
                    ((c, h, vectors), (&energies, &weights)),
                    (&mut out.adjoint, &mut out.qd_end, walk_info),
                    (&mut bufs, dynamic.as_mut(), couplings),
                )
            },
        )?;
        let mut pass_tenants = pass_spans.carve(lease)?;
        let sets = (&s.basis, &s.aux, &s.ask.system.molecule);
        for got in solved {
            let solution = ((c, vectors, &weights[..]), (&t.sets.0, &t.sets.1));
            let into = (&mut out.z_o, &mut out.z_c, &mut out.d, &mut out.w);
            let at = (manager, &mut *held);
            let mut passes = Vec::from([pass(
                s,
                at,
                &mut pass_tenants,
                solution,
                &out.point,
                &got.h_pq,
                into,
                &mut out.staging,
            )?]);
            for piece in &got.pieces {
                let into = (&mut out.z_o, &mut out.z_c, &mut out.d, &mut out.w);
                passes.push(piece_pass(
                    s,
                    (manager, held),
                    &mut pass_tenants,
                    solution,
                    &out.point,
                    piece,
                    into,
                    &mut out.staging,
                )?);
            }
            let terms: Vec<_> = (passes.iter())
                .map(|p| (&p.d[..], &p.w[..], &p.w_pq[..], &p.three_center[..]))
                .collect();
            let len = 3 * s.basis.natoms() as usize;
            let (mut total, mut numerator, mut csf) =
                (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
            let mut pieces = vec![0.0; 3 * len];
            nevpt2_nac::coupling(
                sets,
                &terms,
                None,
                (&got.motion[0], &got.motion[1]),
                (got.ediff, (false, false)),
                (&mut total, &mut numerator, &mut csf, &mut pieces),
            );
            let mut each = pieces.chunks(len).map(<[f64]>::to_vec);
            let summed = match &got.summed {
                Some(mult) => {
                    let into = (&mut out.z_o, &mut out.z_c, &mut out.d, &mut out.w);
                    let at = (manager, &mut *held);
                    let passed = pass(
                        s,
                        at,
                        &mut pass_tenants,
                        solution,
                        &out.point,
                        mult,
                        into,
                        &mut out.staging,
                    )?;
                    let one = [(
                        &passed.d[..],
                        &passed.w[..],
                        &passed.w_pq[..],
                        &passed.three_center[..],
                    )];
                    let (mut total, mut numerator, mut csf) =
                        (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
                    nevpt2_nac::coupling(
                        sets,
                        &one,
                        None,
                        (&got.motion[0], &got.motion[1]),
                        (got.ediff, (false, false)),
                        (&mut total, &mut numerator, &mut csf, &mut []),
                    );
                    Some(total)
                }
                None => None,
            };
            out.couplings.push(Coupling {
                states: got.states,
                total,
                numerator,
                csf,
                pieces: [(); 3].map(|()| each.next().expect("three pieces")),
                summed,
                mixes: [
                    got.h_pq.mix.clone(),
                    got.pieces[0].mix.clone(),
                    got.pieces[1].mix.clone(),
                ],
                ediff: got.ediff,
                residuals: got.residuals,
                tolerances: got.tolerances,
                roots: energies.clone(),
                eigenvalues: got.eigenvalues,
                weights: weights.clone(),
            });
        }
        return Ok(());
    }
    if s.ask.qd {
        let walk_info = (&mut out.host_info, &mut out.info);
        let ends = (&mut out.staging, &mut out.slab[..]);
        let states = point(
            s,
            (manager, held),
            &mut out.point,
            (&mut t, response.carve(lease)),
            (h, c, vectors),
            (&energies, &weights),
            ends,
            |held, at| {
                qd_lagrangians(
                    s,
                    v,
                    (manager, held),
                    at,
                    &mut tenants,
                    ((c, h, vectors), (&energies, &weights)),
                    (&mut out.adjoint, &mut out.qd_end, walk_info),
                    dynamic.as_mut(),
                )
            },
        )?;
        let mut pass_tenants = pass_spans.carve(lease)?;
        for multipliers in states {
            let passed = pass(
                s,
                (manager, held),
                &mut pass_tenants,
                ((c, vectors, &weights), (&t.sets.0, &t.sets.1)),
                &out.point,
                &multipliers,
                (&mut out.z_o, &mut out.z_c, &mut out.d, &mut out.w),
                &mut out.staging,
            )?;
            let mut answer = multipliers.report;
            answer.total =
                point_lagrangian::sum((&s.basis, &s.aux, &s.ask.system.molecule), &passed);
            answer.roots.clone_from(&energies);
            out.states.push(answer);
        }
        return Ok(());
    }
    let walk_info = (&mut out.host_info, &mut out.info);
    let ends = (&mut out.staging, &mut out.slab[..]);
    let multipliers = point(
        s,
        (manager, held),
        &mut out.point,
        (&mut t, response.carve(lease)),
        (h, c, vectors),
        (&energies, &weights),
        ends,
        |held, at| {
            lagrangian(
                s,
                v,
                (manager, held),
                at,
                &mut tenants,
                (c, h, vectors),
                (&mut out.adjoint, walk_info),
            )
        },
    )?;
    let [h_bar, lambda, x] = &out.adjoint;
    let mut multipliers = multipliers;
    let (m, q) = (n, s.dims.n_aux);
    multipliers.h_bar = download(held, &mut out.staging, h_bar, m * m)?;
    multipliers.lambda = download(held, &mut out.staging, lambda, q * m * m)?;
    multipliers.x = download(held, &mut out.staging, x, m * m)?;

    let passed = pass(
        s,
        (manager, held),
        &mut pass_spans.carve(lease)?,
        ((c, vectors, &weights), (&t.sets.0, &t.sets.1)),
        &out.point,
        &multipliers,
        (&mut out.z_o, &mut out.z_c, &mut out.d, &mut out.w),
        &mut out.staging,
    )?;
    let mut answer = multipliers.report;
    answer.total = point_lagrangian::sum((&s.basis, &s.aux, &s.ask.system.molecule), &passed);
    answer.roots = energies;
    out.answer = Some(answer);
    Ok(())
}

/// The coupling's step (the module's "A coupling"): the gradient's
/// buffers with the combination's tenants and [`body`]'s coupling arm, the
/// summed pass at `SUMMED` and every pair's reverse at `REVERSED`.
#[derive(Clone, Copy)]
pub(super) struct CouplingS<const SUMMED: bool, const REVERSED: bool>;

impl<const SUMMED: bool, const REVERSED: bool> Step<Run> for CouplingS<SUMMED, REVERSED> {
    const NAME: &'static str = "nevpt2_coupling";
    type Output = Out;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Out> {
        &bus.gradient
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    /// The gradient's: the combination's are the same calls.
    fn demands(s: &Shared, gpus: usize, on: &mut Demands<'_, Run, Self>) {
        let least = least(s, gpus);
        on.bytes(EriS, least.0, least.1);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Out> {
        laid_out(s, budget, (true, false))
    }

    fn compute(
        out: &mut Out,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let at = (view.shared(), &view.read(EriS).manager);
        body(out, at, held, (lease, (false, (SUMMED, REVERSED))))
    }

    fn load(
        _: &mut Out,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }

    fn write(
        _: &Out,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The head `len` of `from` down through `staging`.
fn download(
    held: &mut Held<'_>,
    staging: &mut Option<PinnedBuf<f64>>,
    from: &impl DeviceSlice<f64>,
    len: usize,
) -> Result<Vec<f64>> {
    let end = staging.take().expect("the staging is home");
    let end = (held.gpu(0).stream())
        .download(end, &part(from, 0, len))?
        .sync()?;
    let got = end[..len].to_vec();
    *staging = Some(end);
    Ok(got)
}

/// `host` into the head of `device` through `staging`.
fn upload(
    held: &mut Held<'_>,
    staging: &mut Option<PinnedBuf<f64>>,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
) -> Status {
    let mut end = staging.take().expect("the staging is home");
    end[..host.len()].copy_from_slice(host);
    let end = (held.gpu(0).stream())
        .upload(&mut part_mut(device, 0, host.len()), end)?
        .sync()?;
    *staging = Some(end);
    Ok(())
}

/// Stage 2, the point (the module's doc), at the canonical `c` and the
/// roots `vectors` of `energies` and `weights`; then `then` over it.
#[allow(clippy::too_many_arguments, reason = "the point's inputs and tenants")]
#[allow(clippy::too_many_lines, reason = "the point, step by step")]
fn point<'a, T>(
    s: &Shared,
    (manager, held): (&EriManager, &mut Held<'_>),
    b: &mut PointBufs,
    (t, response): (&mut Carved<'a>, Responding<'a>),
    (h, c, vectors): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (energies, weights): (&[f64], &[f64]),
    (staging, slab): (&mut Option<PinnedBuf<f64>>, &mut [f64]),
    then: impl FnOnce(&mut Held<'_>, At<'_, '_, '_>) -> Result<T>,
) -> Result<T> {
    let y = &s.ask.system;
    let (n, q, nc, a) = (s.dims.n_ao, s.dims.n_aux, y.n_core, y.n_act);
    let (m, dim, roots) = (n, s.dim(), s.roots);
    let count = Pairs::new(m, nc, a)?.count();

    // h and B over every orbital.
    let host_c = download(held, staging, &c, n * m)?;
    upload(
        held,
        staging,
        &water::host_h_mo(n, &s.h, &host_c, m),
        &mut b.h_mo,
    )?;
    let mut host_b = vec![0.0; q * m * m];
    manager.transform(&s.dims, &s.basis, held, (c, m), (c, m), (None, &mut host_b))?;
    upload(held, staging, &host_b, &mut b.b_mo)?;

    // The active space and H₀ in the sigma.
    let [h_eff, eri, ppaa, papa] = &mut b.integrals;
    let mut into = ActiveSpaceInto {
        h_eff: part_mut(h_eff, 0, a * a),
        eri: part_mut(eri, 0, a.pow(4)),
        ppaa: part_mut(ppaa, 0, m * m * a * a),
        papa: part_mut(papa, 0, m * m * a * a),
    };
    let e_core = manager.active_space(
        &s.dims,
        &s.basis,
        held,
        (h, c, m),
        (nc, a),
        s.e_nuc,
        (&mut t.work, slab),
        &mut into,
    )?;
    let host_h_eff = download(held, staging, &into.h_eff, a * a)?;
    let host_eri = download(held, staging, &into.eri, a.pow(4))?;
    let end = staging.take().expect("the staging is home");
    let end = (t.sigma)
        .set_integrals(held.gpu(0).stream(), e_core, &host_h_eff, &host_eri, end)?
        .sync()?;
    *staging = Some(end);

    // The roots' RDMs at the weights, the Fock and g, H and H̃.
    let len = b.rdm.len();
    rdm::rdm12(
        held.gpu(0),
        (&t.sets.0, &t.sets.1),
        CiLayout::Full,
        weights,
        &part(&vectors, 0, roots * dim),
        &mut part_mut(&mut b.gamma, 0, a * a),
        &mut part_mut(&mut b.gamma2, 0, a.pow(4)),
        &mut part_mut(&mut b.rdm, 0, len),
    )?;
    let [inactive, active, generalized, g_packed] = &mut b.matrices;
    let matrices = Matrices {
        inactive: part_mut(inactive, 0, m * m),
        active: part_mut(active, 0, m * m),
        generalized: part_mut(generalized, 0, m * m),
        gradient: part_mut(g_packed, 0, count),
    };
    let mut matrices = matrices;
    let end = staging.take().expect("the staging is home");
    let (_, end) = fock::build(
        manager,
        (&s.dims, &s.basis),
        held,
        (h, c, m),
        (nc, a),
        (e_core, &into),
        (part(&b.gamma, 0, a * a), part(&b.gamma2, 0, a.pow(4))),
        (&mut b.fock, end),
        &mut matrices,
    )?;
    *staging = Some(end);
    let gradient = download(held, staging, &matrices.gradient, count)?;
    let end = staging.take().expect("the staging is home");
    let (hessian, end) = Hessian::new(
        manager,
        (&s.dims, &s.basis),
        held,
        (h, c, m),
        (nc, a),
        &into,
        (part(&b.gamma, 0, a * a), part(&b.gamma2, 0, a.pow(4))),
        &matrices,
        (&mut b.store, end),
    )?;
    let diagonal = end[..count].to_vec();
    *staging = Some(end);
    let mut response = response;
    let mut relaxed = RelaxedHessian::new(
        hessian,
        held,
        (&t.sigma, &mut t.response),
        (&t.sets.0, &t.sets.1),
        (energies, weights, vectors),
        (
            part(&matrices.inactive, 0, m * m),
            part(&into.ppaa, 0, m * m * a * a),
            part(&into.papa, 0, m * m * a * a),
        ),
        &mut response,
    )?
    .response_tolerance(response_tolerance_for(TOLERANCE));
    then(
        held,
        At {
            h_mo: part(&b.h_mo, 0, m * m),
            b_mo: part(&b.b_mo, 0, q * m * m),
            space: (e_core, &into),
            sets: (&t.sets.0, &t.sets.1),
            gradient,
            diagonal,
            relaxed: &mut relaxed,
        },
    )
}

/// Stage 3, the variant's Lagrangian at the point `at`: the
/// state-specific SC or PC one (`Tenants::lagrangian`) over the
/// contraction's walk backwards at the energy's floor, 0, at the
/// orbitals `c`, the AO core Hamiltonian `h` and the root `vector`, the
/// walk's flags through `walk_info`. Its sums h̄, Λ and X are left in
/// `adjoint` on gpu0, which the body reads down into the multipliers.
#[allow(
    clippy::type_complexity,
    reason = "the sums' tenants and the walk's flags, as the walk takes them"
)]
fn lagrangian(
    s: &Shared,
    v: Variant,
    (manager, held): (&EriManager, &mut Held<'_>),
    at: At<'_, '_, '_>,
    tenants: &mut nevpt2_lagrangian::Tenants<'_>,
    (c, h, vector): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (adjoint, (host_info, info)): (
        &mut [DeviceBuf<f64>; 3],
        (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
    ),
) -> Result<Multipliers> {
    let f = functional(s, v);
    let (m, q, dim) = (s.dims.n_ao, s.dims.n_aux, s.dim());
    let count = at.gradient.len();
    let contraction = contraction_of(v);
    let (mut zc, mut z_o, mut z_c) = (vec![0.0; m * m], vec![0.0; count], vec![0.0; dim]);
    let [h_bar, lambda, x] = adjoint;
    let got = tenants.lagrangian(
        manager,
        (&s.dims, &s.basis),
        held,
        (c, h, at.h_mo, at.b_mo),
        (at.sets, (part(&vector, 0, dim), declared(s))),
        |gpu, built, bars, lambda, host, scratch| {
            let walked = (built, bars, lambda, host, scratch);
            water::walk_at((contraction, 0.0), gpu, &f, walked, (host_info, info))
        },
        (at.relaxed, &at.gradient, &at.diagonal, TOLERANCE),
        (
            &mut part_mut(h_bar, 0, m * m),
            &mut part_mut(lambda, 0, q * m * m),
            &mut part_mut(x, 0, m * m),
        ),
        (&mut zc, &mut z_o, &mut z_c),
    )?;
    Ok(Multipliers {
        mix: vec![1.0],
        pairs: None,
        z_o,
        z_c,
        theta: Vec::new(),
        h_bar: Vec::new(),
        lambda: Vec::new(),
        x: Vec::new(),
        report: Gradient {
            total: Vec::new(),
            e_corr: got.energies.total,
            zc,
            residual: got.residual,
            products: got.products,
            asymmetry: got.asymmetry,
            roots: Vec::new(),
            eigenvalues: Vec::new(),
            guarded: (got.energies.classes.each_ref())
                .map(|c| c.amplitudes.iter().filter(|&&a| a == 0.0).count()),
            weight_terms: Default::default(),
            tau: 0.0,
        },
    })
}

/// E\[W\]'s elements' totals `C_MN` at `M n + N`, `contraction`'s QD
/// walk forward over `built`'s pairs at the energy's floor, 0, as
/// `nevpt2_response` runs it: the qd_forward's walk.
#[allow(
    clippy::type_complexity,
    reason = "the walk's operands, as qd_forward hands them"
)]
fn forward<H>(
    contraction: Contraction,
    gpu: &GpuResources,
    f: &Functional,
    built: &QdBuilt<'_>,
    (host, scratch): (&mut Option<H>, &mut PartMut<'_, f64>),
    (host_info, info): (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
) -> Result<Vec<f64>>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let blocks = built.blocks();
    let pairs: Vec<_> = built.pairs().into_iter().map(Some).collect();
    Ok(match contraction {
        Contraction::Sc => {
            let got = qd_calls::sc_effective_hamiltonian(
                gpu,
                &f.counts,
                &blocks,
                &pairs,
                &[],
                BATCH,
                host,
                scratch,
            )?;
            (got.iter())
                .map(|e| e.as_ref().map_or(0.0, |e| e.total))
                .collect()
        }
        Contraction::Pc => {
            let got = qd_calls::pc_effective_hamiltonian(
                gpu,
                &f.counts,
                &blocks,
                &pairs,
                &[],
                BATCH,
                0.0,
                host,
                host_info,
                scratch,
                info,
            )?;
            (got.iter())
                .map(|e| e.as_ref().map_or(0.0, |e| e.total))
                .collect()
        }
    })
}

/// At dynamic weights, G and the roots' Z-vectors (the module's "At
/// dynamic weights"), as `nevpt2_response`'s `Roots::solve` sequences
/// them: root r's g_r at its own RDMs over `sets` from `vectors` (`rdm12`
/// at e_r, then `fock::build` at the CASSCF's `c` and the AO core
/// Hamiltonian `h` over the point's `space`, its energy through `end`),
/// into `b`'s G, then `dynamic_response::Tenants::solve` on `relaxed` at G,
/// H's diagonal over the pairs `diagonal`, to [`TOLERANCE`]; the roots' Θ
/// and each solve's true residual.
#[allow(
    clippy::type_complexity,
    reason = "the point's fields, as the calls take them"
)]
fn roots_solve(
    s: &Shared,
    (manager, held): (&EriManager, &mut Held<'_>),
    ((c, h), (sets, vectors), space): (
        (Part<'_, f64>, Part<'_, f64>),
        ((&DeviceStringSet<'_>, &DeviceStringSet<'_>), Part<'_, f64>),
        (f64, &ActiveSpaceInto<'_>),
    ),
    (relaxed, diagonal): (&mut RelaxedHessian<'_, '_>, &[f64]),
    (tenants, b): (&mut dynamic_response::Tenants<'_>, &mut RootsBufs),
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let y = &s.ask.system;
    let (n, nc, a, roots, dim) = (s.dims.n_ao, y.n_core, y.n_act, s.roots, s.dim());
    let count = diagonal.len();
    let [inactive, active, generalized, gradient] = &mut b.matrices;
    let mut matrices = Matrices {
        inactive: part_mut(inactive, 0, n * n),
        active: part_mut(active, 0, n * n),
        generalized: part_mut(generalized, 0, n * n),
        gradient: part_mut(gradient, 0, count),
    };
    let len = b.rdm.len();
    for r in 0..roots {
        let one_hot: Vec<f64> = (0..roots).map(|t| f64::from(u8::from(t == r))).collect();
        rdm::rdm12(
            held.gpu(0),
            sets,
            CiLayout::Full,
            &one_hot,
            &part(&vectors, 0, roots * dim),
            &mut part_mut(&mut b.gamma, 0, a * a),
            &mut part_mut(&mut b.gamma2, 0, a.pow(4)),
            &mut part_mut(&mut b.rdm, 0, len),
        )?;
        let host = end.take().expect("the host end is home");
        let (_, host) = fock::build(
            manager,
            (&s.dims, &s.basis),
            held,
            (h, c, n),
            (nc, a),
            space,
            (part(&b.gamma, 0, a * a), part(&b.gamma2, 0, a.pow(4))),
            (&mut b.fock, host),
            &mut matrices,
        )?;
        *end = Some(host);
        let into = &mut part_mut(&mut b.gradients, r * count, count);
        (held.gpu(0).stream()).copy_device(into, &matrices.gradient)?;
    }
    let mut theta = vec![0.0; roots * roots * (roots - 1) / 2];
    let solved = tenants.solve(
        held,
        relaxed,
        (&part(&b.gradients, 0, count * roots), diagonal),
        TOLERANCE,
        (
            &mut part_mut(&mut b.z_o, 0, count * roots),
            &mut part_mut(&mut b.z_c, 0, roots * dim * roots),
        ),
        &mut theta,
    )?;
    Ok((theta, solved.iter().map(|r| r.residual).collect()))
}

/// Stage 3 of a QD run (the module's "A QD state"), at the point `at` over
/// the roots `vectors` at `weights` with their CASSCF `energies`: the
/// forward ([`forward`]), H_eff's eigenpairs, then each state's Lagrangian
/// at its W ([`qd_multipliers`]). With `dynamic`, the roots' tenants and
/// buffers at β, G and the roots' Z-vectors first ([`roots_solve`]) and
/// each state's `qd_lagrangian_dynamic` over them.
#[allow(
    clippy::type_complexity,
    reason = "the sums' tenants, their host end and the walk's flags"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the roots' solve, the forward, then each state"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the point, the walk and the weights"
)]
fn qd_lagrangians(
    s: &Shared,
    v: Variant,
    (manager, held): (&EriManager, &mut Held<'_>),
    at: At<'_, '_, '_>,
    tenants: &mut nevpt2_lagrangian::Tenants<'_>,
    ((c, h, vectors), (energies, weights)): (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (&[f64], &[f64]),
    ),
    (adjoint, end, (host_info, info)): (
        &mut [DeviceBuf<f64>; 3],
        &mut Option<PinnedBuf<f64>>,
        (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
    ),
    dynamic: Option<&mut ((dynamic_response::Tenants<'_>, &mut RootsBufs), f64)>,
) -> Result<Vec<Multipliers>> {
    let f = functional(s, v);
    let (dim, n) = (s.dim(), s.roots);
    let contraction = contraction_of(v);
    let At {
        h_mo,
        b_mo,
        space,
        sets,
        diagonal,
        relaxed,
        ..
    } = at;
    let roots = part(&vectors, 0, n * dim);
    let point = ((c, h), (sets, roots), space);
    let at = (&mut *relaxed, &diagonal[..]);
    let solved = roots_at(s, contraction, (manager, held), point, at, dynamic, end)?;
    let dynamic = (solved.as_ref()).map(|(_, b, theta, w)| weights_term(b, theta, *w, energies));
    let totals = tenants.qd_forward(
        held.gpu(0),
        (h_mo, b_mo),
        (sets, (roots, declared(s))),
        weights,
        |gpu, built, host, scratch| {
            let flags = (&mut *host_info, &mut *info);
            forward(contraction, gpu, &f, built, (host, scratch), flags)
        },
    )?;
    let (eigenvalues, eigenvectors) = heff(energies, &totals);
    println!("{contraction:?}: H_eff's eigenvalues {eigenvalues:?}");
    let mut states = Vec::new();
    for k in 0..n {
        let (w, _) = nevpt2_lagrangian::state(&eigenvalues, &eigenvectors, k)?;
        let mut state = qd_multipliers(
            s,
            (&f, contraction),
            (manager, held),
            ((h_mo, b_mo), sets, &mut *relaxed, &diagonal),
            tenants,
            ((c, h, roots), (energies, weights)),
            (&w, TOLERANCE, dynamic.as_ref()),
            (&mut *adjoint, &mut *end, (&mut *host_info, &mut *info)),
        )?;
        let e_rho: f64 = (0..n).map(|r| w[r + n * r] * energies[r]).sum();
        state.report.e_corr = eigenvalues[k] - e_rho;
        state.report.eigenvalues.clone_from(&eigenvalues);
        states.push(state);
    }
    Ok(states)
}

/// At dynamic weights (`dynamic`, the roots' tenants and buffers at β),
/// G and the roots' Z-vectors at the point ([`roots_solve`]): the roots'
/// tenants, their buffers, Θ and β's weights; none at fixed weights.
#[allow(
    clippy::type_complexity,
    reason = "the point's fields and the roots' tenants, as roots_solve takes them"
)]
fn roots_at<'d, 't>(
    s: &Shared,
    contraction: Contraction,
    (manager, held): (&EriManager, &mut Held<'_>),
    point: (
        (Part<'_, f64>, Part<'_, f64>),
        ((&DeviceStringSet<'_>, &DeviceStringSet<'_>), Part<'_, f64>),
        (f64, &ActiveSpaceInto<'_>),
    ),
    at: (&mut RelaxedHessian<'_, '_>, &[f64]),
    dynamic: Option<&'d mut ((dynamic_response::Tenants<'t>, &mut RootsBufs), f64)>,
    end: &mut Option<PinnedBuf<f64>>,
) -> Result<
    Option<(
        &'d mut dynamic_response::Tenants<'t>,
        &'d RootsBufs,
        Vec<f64>,
        DynamicWeights,
    )>,
> {
    let Some(((tenants, b), beta)) = dynamic else {
        return Ok(None);
    };
    let (theta, residuals) = roots_solve(s, (manager, held), point, at, (tenants, b), end)?;
    println!("{contraction:?}: the roots' Z-vectors at {residuals:?}");
    Ok(Some((tenants, &**b, theta, DynamicWeights::new(*beta)?)))
}

/// The weights' term the Lagrangian takes at dynamic weights: `weights`
/// at the roots' `energies`, G and the roots' z_o and z_c of `b`, and
/// their Θ `theta`.
fn weights_term<'d>(
    b: &'d RootsBufs,
    theta: &'d [f64],
    weights: DynamicWeights,
    energies: &'d [f64],
) -> Dynamic<'d> {
    Dynamic {
        weights: (weights, energies),
        gradients: part(&b.gradients, 0, b.gradients.len()),
        z: (
            part(&b.z_o, 0, b.z_o.len()),
            part(&b.z_c, 0, b.z_c.len()),
            theta,
        ),
    }
}

/// The SC or PC walk of the variant.
fn contraction_of(v: Variant) -> Contraction {
    match v.pc {
        false => Contraction::Sc,
        true => Contraction::Pc,
    }
}

/// One QD Lagrangian at the point over the `roots` at `weights` with
/// their CASSCF `energies`, at the root matrix `w` (a state's W, or a
/// coupling's W^PQ) and Z-vector `tolerance`, over the QD walk backwards
/// (`common::water::qd_walk_at`): `qd_lagrangian`, or with `dynamic`
/// `qd_lagrangian_dynamic` over it. Its sums h̄, Λ and X come down through
/// `end` from `adjoint`, and its mix, ζ's pair matrix (ζ_sr at `r + n s`,
/// r < s) and Θ every pair r < s (0 at a pair of equal weights) as the
/// pass takes them. The report's residual, products and gate are the
/// solve's; its energy and eigenvalues the caller's.
#[allow(
    clippy::too_many_arguments,
    reason = "the Lagrangian's call, spelled out"
)]
#[allow(
    clippy::type_complexity,
    reason = "the point's fields, the sums' tenants, their host end and the walk's flags"
)]
fn qd_multipliers(
    s: &Shared,
    (f, contraction): (&Functional, Contraction),
    (manager, held): (&EriManager, &mut Held<'_>),
    ((h_mo, b_mo), sets, relaxed, diagonal): (
        (Part<'_, f64>, Part<'_, f64>),
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
        &mut RelaxedHessian<'_, '_>,
        &[f64],
    ),
    tenants: &mut nevpt2_lagrangian::Tenants<'_>,
    ((c, h, roots), (energies, weights)): (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (&[f64], &[f64]),
    ),
    (w, tolerance, dynamic): (&[f64], f64, Option<&Dynamic<'_>>),
    (adjoint, end, (host_info, info)): (
        &mut [DeviceBuf<f64>; 3],
        &mut Option<PinnedBuf<f64>>,
        (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
    ),
) -> Result<Multipliers> {
    let (m, q, dim, n) = (s.dims.n_ao, s.dims.n_aux, s.dim(), s.roots);
    let count = diagonal.len();
    let rotating: Vec<bool> = rotating_pairs(weights).collect();
    let (mut zc, mut z_o, mut z_c) = (vec![0.0; m * m], vec![0.0; count], vec![0.0; n * dim]);
    let rotated = rotating.iter().filter(|&&r| r).count();
    let (mut theta, mut zeta) = (vec![0.0; rotated], vec![0.0; n * (n - 1) / 2]);
    let [h_bar, lambda, x] = adjoint;
    // The walk, spelled at each call so that its closure takes the
    // Lagrangian's higher-ranked signature.
    macro_rules! walk {
        () => {
            |gpu, built, bars, lambda, handoff, host, scratch| {
                let flags = (&mut *host_info, &mut *info);
                water::qd_walk_at(
                    0.0,
                    contraction,
                    gpu,
                    f,
                    w,
                    built,
                    bars,
                    lambda,
                    handoff,
                    host,
                    scratch,
                    flags,
                )
            }
        };
    }
    let sums = (
        &mut part_mut(h_bar, 0, m * m),
        &mut part_mut(lambda, 0, q * m * m),
        &mut part_mut(x, 0, m * m),
    );
    let into = (
        &mut zc[..],
        &mut z_o[..],
        &mut z_c[..],
        &mut theta[..],
        &mut zeta[..],
    );
    let solve = (relaxed, diagonal, tolerance);
    let got = match dynamic {
        Some(d) => tenants.qd_lagrangian_dynamic(
            manager,
            (&s.dims, &s.basis),
            held,
            (c, h, h_mo, b_mo),
            (sets, (roots, declared(s))),
            (weights, energies, w),
            walk!(),
            solve,
            sums,
            into,
            d,
            None,
            None,
        )?,
        None => tenants.qd_lagrangian(
            manager,
            (&s.dims, &s.basis),
            held,
            (c, h, h_mo, b_mo),
            (sets, (roots, declared(s))),
            (weights, energies, w),
            walk!(),
            solve,
            sums,
            into,
            None,
            None,
        )?,
    };
    let sums = (
        download(held, end, h_bar, m * m)?,
        download(held, end, lambda, q * m * m)?,
        download(held, end, x, m * m)?,
    );
    Ok(packed(
        (n, &rotating),
        (&zeta, &theta),
        (z_o, z_c, zc),
        sums,
        &got,
        dynamic.is_some(),
    ))
}

/// A QD Lagrangian's answer `got` packed as the pass takes it: ζ's pair
/// matrix (ζ_sr at `r + n s`, r < s) from `zeta` and Θ every pair r < s
/// from `theta` over the `rotating` pairs (0 at a pair of equal weights),
/// the multipliers, the sums h̄, Λ and X on the host, and the report, its
/// weight terms with `dynamic`.
fn packed<T>(
    (n, rotating): (usize, &[bool]),
    (zeta, theta): (&[f64], &[f64]),
    (z_o, z_c, zc): (Vec<f64>, Vec<f64>, Vec<f64>),
    (h_bar, lambda, x): (Vec<f64>, Vec<f64>, Vec<f64>),
    got: &nevpt2_lagrangian::QdLagrangian<T>,
    dynamic: bool,
) -> Multipliers {
    let mut pairs = vec![0.0; n * n];
    let mut every = vec![0.0; n * (n - 1) / 2];
    let (mut at, mut taken) = (0, 0);
    for r in 0..n {
        for t in r + 1..n {
            pairs[r + n * t] = zeta[at];
            if rotating[at] {
                every[at] = theta[taken];
                taken += 1;
            }
            at += 1;
        }
    }
    Multipliers {
        mix: got.mix.clone(),
        pairs: Some(pairs),
        z_o,
        z_c,
        theta: every,
        h_bar,
        lambda,
        x,
        report: Gradient {
            total: Vec::new(),
            e_corr: 0.0,
            zc,
            residual: got.residual,
            products: got.products,
            asymmetry: got.asymmetry,
            roots: Vec::new(),
            eigenvalues: Vec::new(),
            guarded: [0; 8],
            weight_terms: match dynamic {
                true => [&got.p, &got.a, &got.q, &got.u].map(Clone::clone),
                false => Default::default(),
            },
            tau: got.tau,
        },
    }
}

/// What a coupling's Lagrangians leave its passes, on the host: h_PQ's
/// multipliers, d^CAS's then d^PT2's (P their pair coefficients, u zero,
/// no MO adjoint) and basis-motion matrices, and the pair's report.
struct Solved {
    states: (usize, usize),
    h_pq: Multipliers,
    pieces: [Multipliers; 2],
    /// With `summed`, h_PQ's with the pieces' summed in.
    summed: Option<Multipliers>,
    motion: [Vec<f64>; 2],
    ediff: f64,
    residuals: [f64; 3],
    tolerances: [f64; 3],
    eigenvalues: Vec<f64>,
}

/// D^PT2 at T `t` into `d_pt2`, `n_mo²` (`docs/nevpt2_gradient.md`, "The
/// coupling"): `contraction`'s QD walk forward over `built`'s diagonal
/// pairs alone at the energy's floor, 0, whose first-order kets
/// `nevpt2::nac`'s SC or PC transition density then takes over every pair.
#[allow(
    clippy::type_complexity,
    reason = "the walk's operands, as qd_forward hands them"
)]
fn density<H>(
    (contraction, gpu, f, built, t): (
        Contraction,
        &GpuResources,
        &Functional,
        &QdBuilt<'_>,
        &[f64],
    ),
    (host, scratch): (&mut Option<H>, &mut PartMut<'_, f64>),
    (host_info, info): (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
    d_pt2: &mut PartMut<'_, f64>,
) -> Status
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
{
    let (blocks, all) = (built.blocks(), built.pairs());
    let n = t.len().isqrt();
    let every: Vec<_> = all.iter().copied().map(Some).collect();
    let diagonal: Vec<_> = (0..n * n)
        .map(|at| (at / n == at % n).then_some(all[at]))
        .collect();
    let counts = &f.counts;
    match contraction {
        Contraction::Sc => {
            let kets: Vec<_> = qd_calls::sc_effective_hamiltonian(
                gpu,
                counts,
                &blocks,
                &diagonal,
                &[],
                BATCH,
                host,
                scratch,
            )?
            .into_iter()
            .flatten()
            .flat_map(|k| k.classes)
            .flat_map(|c| c.amplitudes)
            .collect();
            nevpt2_nac::sc_pt2_transition_density(
                gpu, counts, &blocks, &every, &kets, t, BATCH, host, scratch, d_pt2,
            )
        }
        Contraction::Pc => nevpt2_nac::pc_pt2_transition_density(
            gpu, counts, &blocks, &every, t, BATCH, 0.0, host, host_info, scratch, info, d_pt2,
        ),
    }
}

/// Stage 3 of a coupling run (the module's "A coupling"), at the point
/// `at` over the roots `vectors` at `weights` with their CASSCF
/// `energies`: with `dynamic` G and the roots' Z-vectors first
/// ([`roots_at`]); the forward ([`forward`]), H_eff's eigenpairs, then
/// every pair P < Q: `nevpt2::nac::pair`, h_PQ's `qd_lagrangian` at W^PQ
/// and its `Pair::tolerance` ([`qd_multipliers`], with `dynamic` its q and
/// u), D^PT2 at T^PQ ([`density`]), and d^CAS's combination at T^PQ and
/// d^PT2's at T = 0, D^X = D^PT2 (`nac::Tenants::combination` at
/// `nac::tolerance` of the root gap, as `nevpt2_response` calls them),
/// through `bufs` and read down, with `dynamic` each moved by its own u
/// (`dynamic_response::Tenants::correct`). With `summed`, h_PQ's
/// multipliers with d^CAS + d^PT2's summed in at E_Q − E_P
/// (`nevpt2::nac::sum_pieces`), `[nac] pieces = false`'s functional, as
/// the step solves it: one combination at T^PQ with D^X = D^PT2, its
/// residual under the tolerance and its basis motion the pieces' sum
/// within 1e-12 of their largest element. With
/// `reversed`, each pair (P, Q) followed by (Q, P).
#[allow(clippy::too_many_arguments, reason = "the QD stage's, and the pieces'")]
#[allow(
    clippy::type_complexity,
    reason = "the sums' tenants, their host end and the walk's flags"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the forward, then each pair's three solves"
)]
fn couple(
    s: &Shared,
    v: Variant,
    (manager, held): (&EriManager, &mut Held<'_>),
    at: At<'_, '_, '_>,
    (tenants, combining): (&mut nevpt2_lagrangian::Tenants<'_>, &mut nac::Tenants<'_>),
    ((c, h, vectors), (energies, weights)): (
        (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
        (&[f64], &[f64]),
    ),
    (adjoint, end, (host_info, info)): (
        &mut [DeviceBuf<f64>; 3],
        &mut Option<PinnedBuf<f64>>,
        (&mut Option<PinnedBuf<i32>>, &mut DeviceBuf<i32>),
    ),
    (bufs, dynamic, (summed, reversed)): (
        &mut PieceBufs,
        Option<&mut ((dynamic_response::Tenants<'_>, &mut RootsBufs), f64)>,
        (bool, bool),
    ),
) -> Result<Vec<Solved>> {
    let f = functional(s, v);
    let y = &s.ask.system;
    let (m, dim, n, nc, a) = (s.dims.n_ao, s.dim(), s.roots, y.n_core, y.n_act);
    let count = at.gradient.len();
    let contraction = contraction_of(v);
    let roots = part(&vectors, 0, n * dim);
    let At {
        h_mo,
        b_mo,
        sets,
        diagonal,
        relaxed,
        space,
        ..
    } = at;
    let point = ((c, h), (sets, roots), space);
    let at = (&mut *relaxed, &diagonal[..]);
    let (mut roots_tenants, roots_solved) =
        match roots_at(s, contraction, (manager, held), point, at, dynamic, end)? {
            Some((t, b, theta, w)) => (Some(t), Some((b, theta, w))),
            None => (None, None),
        };
    let dynamic = (roots_solved.as_ref()).map(|(b, theta, w)| weights_term(b, theta, *w, energies));
    let totals = tenants.qd_forward(
        held.gpu(0),
        (h_mo, b_mo),
        (sets, (roots, declared(s))),
        weights,
        |gpu, built, host, scratch| {
            let flags = (&mut *host_info, &mut *info);
            forward(contraction, gpu, &f, built, (host, scratch), flags)
        },
    )?;
    let (eigenvalues, eigenvectors) = heff(energies, &totals);
    println!("{contraction:?}: H_eff's eigenvalues {eigenvalues:?}");
    let mut solved = Vec::new();
    let ordered = (0..n).flat_map(|p| (p + 1..n).map(move |q| (p, q)));
    let ordered = ordered.flat_map(|(p, q)| [Some((p, q)), reversed.then_some((q, p))]);
    for (p, q) in ordered.flatten() {
        let pq = nevpt2_nac::pair(&eigenvalues, &eigenvectors, (p, q), false)?;
        let h_pq = qd_multipliers(
            s,
            (&f, contraction),
            (manager, held),
            ((h_mo, b_mo), sets, &mut *relaxed, &diagonal),
            tenants,
            ((c, h, roots), (energies, weights)),
            (&pq.w, pq.tolerance(TOLERANCE), dynamic.as_ref()),
            (&mut *adjoint, &mut *end, (&mut *host_info, &mut *info)),
        )?;
        let d_pt2 = &mut part_mut(&mut bufs.d_pt2, 0, m * m);
        tenants.qd_forward(
            held.gpu(0),
            (h_mo, b_mo),
            (sets, (roots, declared(s))),
            weights,
            |gpu, built, host, scratch| {
                let flags = (&mut *host_info, &mut *info);
                density(
                    (contraction, gpu, &f, built, &pq.t),
                    (host, scratch),
                    flags,
                    d_pt2,
                )
            },
        )?;
        let root_gap = pq.root_gap(energies)?;
        let tolerance = nac::tolerance(TOLERANCE, root_gap);
        let zero = vec![0.0; pq.t.len()];
        let mut pieces = Vec::new();
        let mut residuals = [h_pq.report.residual; 3];
        for (k, (t, d_x)) in [
            (&pq.t[..], None),
            (&zero[..], Some(part(&bufs.d_pt2, 0, m * m))),
        ]
        .into_iter()
        .enumerate()
        {
            let mut theta = vec![0.0; n * (n - 1) / 2];
            let (z_o, z_c) = (
                &mut part_mut(&mut bufs.z_o[k], 0, count),
                &mut part_mut(&mut bufs.z_c[k], 0, n * dim),
            );
            let got = combining.combination(
                manager,
                (&s.dims, &s.basis),
                held,
                (h, c, m),
                (nc, a),
                space,
                ((sets, roots), energies),
                (t, d_x),
                (&mut *relaxed, &diagonal, tolerance),
                (&mut *z_o, &mut *z_c, &mut theta[..]),
                &mut part_mut(&mut bufs.motion[k], 0, m * m),
            )?;
            let mut u = vec![0.0; n];
            if let (Some(rt), Some((b, roots_theta, w))) = (roots_tenants.as_mut(), &roots_solved) {
                let roots_z = (
                    part(&b.z_o, 0, b.z_o.len()),
                    part(&b.z_c, 0, b.z_c.len()),
                    &roots_theta[..],
                );
                u = rt.correct(
                    held,
                    (*w, energies),
                    (&part(&b.gradients, 0, b.gradients.len()), &combining.rhs()),
                    roots_z,
                    (z_o, z_c, &mut theta[..]),
                )?;
            }
            residuals[k + 1] = got.residual;
            pieces.push(Multipliers {
                mix: u,
                pairs: Some(got.pairs),
                z_o: download(held, end, &bufs.z_o[k], count)?,
                z_c: download(held, end, &bufs.z_c[k], n * dim)?,
                theta,
                h_bar: Vec::new(),
                lambda: Vec::new(),
                x: Vec::new(),
                report: h_pq.report.clone(),
            });
        }
        let motion = [
            download(held, end, &bufs.motion[0], m * m)?,
            download(held, end, &bufs.motion[1], m * m)?,
        ];
        // `[nac] pieces = false`'s: d^CAS's and d^PT2's sum as the step
        // solves it, one combination at T^PQ with D^X = D^PT2, in d^CAS's
        // buffers (its pieces read down above), summed into h_PQ's.
        let mut sum = summed.then(|| h_pq.clone());
        if let Some(sum) = sum.as_mut() {
            let mut theta = vec![0.0; n * (n - 1) / 2];
            let (z_o, z_c) = (
                &mut part_mut(&mut bufs.z_o[0], 0, count),
                &mut part_mut(&mut bufs.z_c[0], 0, n * dim),
            );
            let got = combining.combination(
                manager,
                (&s.dims, &s.basis),
                held,
                (h, c, m),
                (nc, a),
                space,
                ((sets, roots), energies),
                (&pq.t[..], Some(part(&bufs.d_pt2, 0, m * m))),
                (&mut *relaxed, &diagonal, tolerance),
                (&mut *z_o, &mut *z_c, &mut theta[..]),
                &mut part_mut(&mut bufs.motion[0], 0, m * m),
            )?;
            let mut u = vec![0.0; n];
            if let (Some(rt), Some((b, roots_theta, w))) = (roots_tenants.as_mut(), &roots_solved) {
                let roots_z = (
                    part(&b.z_o, 0, b.z_o.len()),
                    part(&b.z_c, 0, b.z_c.len()),
                    &roots_theta[..],
                );
                u = rt.correct(
                    held,
                    (*w, energies),
                    (&part(&b.gradients, 0, b.gradients.len()), &combining.rhs()),
                    roots_z,
                    (z_o, z_c, &mut theta[..]),
                )?;
            }
            println!(
                "{contraction:?} <{p}|d{q}>: d^CAS + d^PT2 summed, one solve at {:.3e} in {} \
                 products (apart {:.3e}, {:.3e})",
                got.residual, got.products, residuals[1], residuals[2]
            );
            assert!(
                got.residual <= tolerance,
                "the summed solve's residual {:e}",
                got.residual
            );
            let device = (part(&bufs.z_o[0], 0, count), part(&bufs.z_c[0], 0, n * dim));
            let into = (
                (&mut sum.z_o[..], &mut sum.z_c[..]),
                (
                    &mut sum.theta[..],
                    &mut sum.pairs.as_mut().expect("ζ's pair matrix")[..],
                    &mut sum.mix[..],
                ),
            );
            let host = end.take().expect("the host end is home");
            *end = Some(nevpt2_nac::sum_pieces(
                held.gpu(0),
                pq.ediff,
                (device, (&theta[..], &got.pairs[..], &u[..])),
                host,
                into,
            )?);
            // The summed basis motion is the pieces' sum, one addition
            // reassociated.
            let one = download(held, end, &bufs.motion[0], m * m)?;
            let largest = (motion.iter().flatten()).fold(0.0_f64, |l, x| l.max(x.abs()));
            let off = (one.iter().enumerate()).fold(0.0_f64, |l, (i, x)| {
                l.max((x - motion[0][i] - motion[1][i]).abs())
            });
            assert!(
                off <= 1e-12 * largest,
                "the summed motion off by {off:e} of {largest:e}"
            );
        }
        let [cas, pt2] = <[Multipliers; 2]>::try_from(pieces)
            .ok()
            .expect("two pieces");
        solved.push(Solved {
            states: (p, q),
            residuals,
            tolerances: [pq.tolerance(TOLERANCE), tolerance, tolerance],
            h_pq,
            pieces: [cas, pt2],
            summed: sum,
            motion,
            ediff: pq.ediff,
            eigenvalues: eigenvalues.clone(),
        });
    }
    Ok(solved)
}

/// Stage 4 of a coupling's piece, d^CAS's or d^PT2's derivative pass
/// (`gradient::Tenants::combination`) at its multipliers `mult`, P its
/// pair coefficients and u its mix, as the CASSCF's `df_gradient` runs it past
/// h_PQ's; every other argument [`pass`]'s.
#[allow(clippy::too_many_arguments, reason = "the pass's inputs and tenants")]
#[allow(
    clippy::type_complexity,
    reason = "the solution, as combination takes it"
)]
fn piece_pass(
    s: &Shared,
    (manager, held): (&EriManager, &mut Held<'_>),
    tenants: &mut gradient::Tenants<'_>,
    ((c, vectors, weights), sets): (
        (Part<'_, f64>, Part<'_, f64>, &[f64]),
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    b: &PointBufs,
    mult: &Multipliers,
    (z_o, z_c, d, w): (
        &mut DeviceBuf<f64>,
        &mut DeviceBuf<f64>,
        &mut DeviceBuf<f64>,
        &mut DeviceBuf<f64>,
    ),
    staging: &mut Option<PinnedBuf<f64>>,
) -> Result<Passed> {
    let y = &s.ask.system;
    let (n, q, nc, a) = (s.dims.n_ao, s.dims.n_aux, y.n_core, y.n_act);
    let m = n;
    upload(held, staging, &mult.z_o, z_o)?;
    upload(held, staging, &mult.z_c, z_c)?;
    let occupied = q * (nc + a) * m;
    let (mut store, mut partner) = (vec![f64::NAN; occupied], vec![f64::NAN; occupied]);
    let mut three_center = vec![f64::NAN; 3 * s.basis.natoms() as usize];
    let mut w_pq = vec![f64::NAN; q * q];
    tenants.combination(
        manager,
        (&s.dims, (&s.basis, &s.aux)),
        held,
        (c, m),
        (nc, a),
        (sets, vectors, weights),
        (mult.pairs.as_deref().expect("P"), &mult.mix),
        (
            part(z_o, 0, mult.z_o.len()),
            part(z_c, 0, mult.z_c.len()),
            &mult.theta,
        ),
        (
            part(&b.matrices[0], 0, m * m),
            part(&b.integrals[2], 0, m * m * a * a),
            part(&b.integrals[3], 0, m * m * a * a),
        ),
        (&mut store, &mut partner),
        (&mut part_mut(d, 0, n * n), &mut part_mut(w, 0, n * n)),
        GradientInto {
            three_center: &mut three_center,
            w: &mut w_pq,
            exchange: None,
        },
    )?;
    Ok(Passed {
        d: download(held, staging, d, n * n)?,
        w: download(held, staging, w, n * n)?,
        three_center,
        w_pq,
    })
}

/// Stage 4, the derivative pass at the multipliers `mult` over the
/// orbitals `c` and the roots `vectors` at `weights` on `sets`, the Fock
/// the point's (`b`): `common::point_lagrangian::pass`, Z and z up through
/// `staging` into `z_o` and `z_c`, D and W into `d` and `w` and down.
#[allow(clippy::too_many_arguments, reason = "the pass's inputs and tenants")]
#[allow(
    clippy::type_complexity,
    reason = "the solution, as with_adjoint takes it"
)]
fn pass(
    s: &Shared,
    at: (&EriManager, &mut Held<'_>),
    tenants: &mut gradient::Tenants<'_>,
    ((c, vectors, weights), sets): (
        (Part<'_, f64>, Part<'_, f64>, &[f64]),
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    b: &PointBufs,
    mult: &Multipliers,
    (z_o, z_c, d, w): (
        &mut DeviceBuf<f64>,
        &mut DeviceBuf<f64>,
        &mut DeviceBuf<f64>,
        &mut DeviceBuf<f64>,
    ),
    staging: &mut Option<PinnedBuf<f64>>,
) -> Result<Passed> {
    let y = &s.ask.system;
    let (m, nc, a) = (s.dims.n_ao, y.n_core, y.n_act);
    point_lagrangian::pass(
        at,
        tenants,
        (&s.dims, &s.basis, &s.aux),
        ((c, m), (nc, a)),
        (sets, vectors, weights),
        (
            part(&b.matrices[0], 0, m * m),
            part(&b.integrals[2], 0, m * m * a * a),
            part(&b.integrals[3], 0, m * m * a * a),
        ),
        (
            (&mult.mix, mult.pairs.as_deref()),
            (&mult.z_o, &mult.z_c, &mult.theta),
            &MoAdjoint {
                h_bar: &mult.h_bar,
                lambda: ([None, None], &mult.lambda),
                x: &mult.x,
            },
        ),
        [z_o, z_c, d, w],
        staging,
    )
}
