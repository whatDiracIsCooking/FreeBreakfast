//! Builds the single-state NEVPT2 Lagrangian of a one-root DF-CASSCF and
//! its Z-vector (`docs/nevpt2_gradient.md`, "The single-state Lagrangian",
//! "The Z-vector's right-hand sides").
//!
//! It is the port of the Lagrangian half of
//! `cpp-final:src/nevpt2/gradient/lagrangian.cpp`'s `lagrangian_gradient`,
//! as `sc_gradient` and `pc_gradient` call it, up to the gate (its
//! README's "The nuclear gradient", "The Z-vector's floor", "PC-NEVPT2").
//!
//! ```text
//! L = E_cas + E_corr + Z · g_orb + z · g_ci + ⟨z^c, f⟩        g_ci = 2 (H₀ − E) c
//! ```
//!
//! The tenants, [`Tenants`], are carved from one layout, [`Spans`], and every
//! form runs on gpu0 over them. Each part is a child module, and its header
//! holds the section the items' comments cite as the module's:
//!
//! - `single`: [`Tenants::lagrangian`] and its steps, the single state's.
//! - `qd`: "The QD Lagrangian in the W form", [`Tenants::qd_lagrangian`] and
//!   the forms beside it.
//! - `qd_steps`: "Dynamic weights", and the W form's steps behind `qd`'s
//!   entry points.
//! - `downstream`: "The downstream", [`Tenants::inactive`] and
//!   [`Tenants::respond`], what follows any functional's adjoint.
//! - `forward`: "The state form", [`Tenants::qd_forward`].
//! - `gate`: "The symmetry gate", [`Tenants::gate`].
//! - `spans`: the layout and its carve, [`Spans`].
//! - `w_checks`: W's refusals, and [`state`], a QD state's W.

use fb_basis::BasisSet;
use fb_ci::rdm::Parity;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Error;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, ForkStream, Part, part};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::coupled;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, ResponseCounts};
use fb_mcscf::zvector::{BlockTenants, Dynamic};

use super::qd_adjoint::QdAdjoint;
use super::sc::ClassEnergies;
use crate::functional::Functional;
use crate::integrals::BRead;
use crate::zc;

mod forward;
mod gate;
mod qd;
mod qd_steps;
mod single;
mod spans;
mod w_checks;

use gate::Gate;
pub use qd_steps::downstream::{
    CasPart, FockSeed, FockTerms, Inactive, Lent, PairRule, Responded, Shape,
};
pub use qd_steps::own_fock::{OwnBars, OwnFock, OwnFocks, OwnInactive};
pub use spans::Spans;
pub(crate) use w_checks::check_w;
pub use w_checks::state;
#[cfg(test)]
use w_checks::{uniform_pairs, uniform_w};

/// The GPU the Lagrangian runs on: the privileged one.
const GPU0: usize = 0;

/// What one Z-vector cost H̃'s CI response, at info: its column's
/// products, every column of H̃ the solve applied (the probe's among
/// them), and the response's block solves, sweeps and sigmas over them,
/// the difference of `relaxed`'s counts `before` and `after` the solve.
fn log_zvector(what: &str, products: usize, before: ResponseCounts, after: ResponseCounts) {
    let solves = after.solves - before.solves;
    let sweeps = after.sweeps - before.sweeps;
    #[expect(clippy::cast_precision_loss, reason = "counts")]
    let mean = sweeps as f64 / solves.max(1) as f64;
    log::info!(
        "{what}: the Z-vector: {products} products, {} columns of H̃; CI response: solves {solves}  \
         sweeps {sweeps} (mean {mean:.1}, most {})  sigmas {} in the solves + {} for H'c",
        after.columns - before.columns,
        after.most_sweeps,
        after.solve_sigmas - before.solve_sigmas,
        after.derivative_sigmas - before.derivative_sigmas,
    );
}

/// What [`Tenants::lagrangian`] returns beside the sums it leaves.
#[derive(Clone, Debug)]
pub struct Lagrangian {
    /// The walk's class energies.
    pub energies: ClassEnergies,
    /// ε over every orbital, the builders'.
    pub epsilon: Vec<f64>,
    /// max |z^c| and the smallest inactive gap.
    pub multipliers: zc::Multipliers,
    /// Φ = ⟨z^c, f⟩ at the point.
    pub phi: f64,
    /// The products of H̃ the solve took.
    pub products: usize,
    /// Its unreduced residual, at or under the tolerance.
    pub residual: f64,
    /// The gate's largest |A^L_pq| a block: core–core, active–active,
    /// virtual–virtual, active–core, virtual–core and virtual–active;
    /// zeros with the gate off.
    pub asymmetry: [f64; 6],
}

/// What [`Tenants::qd_lagrangian`] returns beside the sums and the
/// multipliers it leaves.
#[derive(Clone, Debug)]
pub struct QdLagrangian<T> {
    /// The QD walk's, as `qd_adjoint` returns it.
    pub walked: T,
    /// ε_SA over every orbital.
    pub epsilon: Vec<f64>,
    /// The mix the derivative pass takes, at ω: ρ = diag W, plus q + u
    /// with dynamic weights.
    pub mix: Vec<f64>,
    /// p_r = ∂(E\[W\] + Φ^SA)/∂w_r = ⟨γ̄_SA + 𝒲, γ_r⟩, the explicit
    /// derivative in each root's weight.
    pub p: Vec<f64>,
    /// a = Gᵀ Z, the solve's Z against each root's orbital gradient;
    /// empty at fixed weights.
    pub a: Vec<f64>,
    /// q = W′ᵀ p, the explicit weights' share of the mix, summing to 0;
    /// zero at fixed weights.
    pub q: Vec<f64>,
    /// u = W′ᵀ Gᵀ Z, the CASSCF condition's share of the mix, summing to
    /// 0; zero at fixed weights.
    pub u: Vec<f64>,
    /// ω = tr W, 1 or 0: the core's weight in the mix.
    pub omega: f64,
    /// max |z^c| and the smallest inactive gap.
    pub multipliers: zc::Multipliers,
    /// Φ^SA = ⟨z^c, f^SA⟩ at the point.
    pub phi: f64,
    /// The products of H̃ the solve took.
    pub products: usize,
    /// Its unreduced residual, at or under the tolerance.
    pub residual: f64,
    /// The gate's largest |A^L_pq| a block, [`Lagrangian::asymmetry`]'s
    /// order.
    pub asymmetry: [f64; 6],
    /// Under the uniform perturber space at a state's W, max |τ_sr| over
    /// the equal-weight pairs, which take no multiplier of their own, of
    /// the largest |ȳ| element; 0 otherwise, a coupling's W^PQ among them.
    pub tau: f64,
}

/// The sums a Lagrangian's steps add onto: a functional's h̄ and Λ, and X.
///
/// Λ is a [`LambdaMo`](crate::functional::LambdaMo).
pub struct Adjoints<'s, H, L, X> {
    /// h̄, `n_mo²` on gpu0.
    pub h_bar: &'s mut H,
    /// Λ, `n_aux n_mo²`, on gpu0 or by its rows.
    pub lambda: L,
    /// X, `n_mo²` column-major on gpu0.
    pub x: &'s mut X,
}

/// The manager's call and the point a Lagrangian is taken at: the
/// orbitals, the core Hamiltonian and Cᵀ h C on gpu0, and the average's
/// roots.
#[derive(Clone, Copy)]
pub struct Point<'p> {
    /// The manager B is transformed by.
    pub manager: &'p EriManager,
    /// Its dimensions.
    pub dims: &'p EriDims,
    /// The orbital basis.
    pub basis: &'p BasisSet,
    /// The orbitals C, `n_ao × n_mo` column-major.
    pub c: Part<'p, f64>,
    /// The core Hamiltonian over the AOs, `n_ao²`.
    pub h_ao: Part<'p, f64>,
    /// Cᵀ h C, `n_mo²`.
    pub h_mo: Part<'p, f64>,
    /// The roots' α and β string sets.
    pub strings: (&'p DeviceStringSet<'p>, &'p DeviceStringSet<'p>),
    /// The roots, unit vectors side by side in the full layout.
    pub roots: Part<'p, f64>,
    /// A weight a root.
    pub weights: &'p [f64],
    /// An energy a root.
    pub energies: &'p [f64],
}

/// The multipliers a Lagrangian writes.
pub struct Solved<'o> {
    /// z^c, `n_mo²`, symmetric.
    pub inactive: &'o mut [f64],
    /// Z over the packed pairs.
    pub z_o: &'o mut [f64],
    /// z, every root's in the full layout.
    pub z_c: &'o mut [f64],
    /// Θ, one a rotating pair.
    pub theta: &'o mut [f64],
    /// ζ, one a pair r < s.
    pub zeta: &'o mut [f64],
}

/// The Z-vector's solve.
pub struct Response<'r, 'h, 'i, 'd> {
    /// H̃ at the weights.
    pub relaxed: &'r mut RelaxedHessian<'h, 'i>,
    /// diag(H) over the packed pairs.
    pub diagonal: &'r [f64],
    /// The bar on the unreduced residual, `[casscf] response_tolerance`.
    pub tolerance: f64,
    /// The dynamic weights' term.
    pub dynamic: Option<&'r Dynamic<'d>>,
    /// An earlier (Z, z, Θ) to start from.
    pub start: Option<(&'r [f64], &'r [f64], &'r [f64])>,
    /// The folded solve's (e, s): s e joins the orbital rows, and no gate.
    pub extra: Option<(&'r [f64], f64)>,
}

/// The state average's roots: their string sets, the vectors side by side,
/// the parity they declare to the builders, and their weights.
#[derive(Clone, Copy)]
struct States<'s> {
    strings: (&'s DeviceStringSet<'s>, &'s DeviceStringSet<'s>),
    roots: Part<'s, f64>,
    parity: Parity,
    weights: &'s [f64],
}

/// What a QD Lagrangian is taken at: the GPUs' hold, the point, B over
/// every orbital and W.
struct QdGiven<'g, 'h, 'p, 'r, 'b, 'a> {
    held: &'g mut Held<'h>,
    point: Point<'p>,
    b: BRead<'r, 'b, PinnedScratch<'a, f64>>,
    w: &'p [f64],
}

/// The seed a QD Lagrangian's rest is taken at: its place among the walk's
/// seeds, E\[W\] backwards there, ω = tr W, and whether its pairs are the
/// uniform perturber space's.
struct Seed<T> {
    at: usize,
    backwards: QdAdjoint<T>,
    omega: f64,
    uniform: bool,
}

/// The streamed walk's four stage slots on gpu0, the source's two then
/// the bars' two, their two pinned ends, the source's then the bars', and
/// the streams their copies run beside the walk on ([`Tenants::copies_beside`]).
struct Stage<'a> {
    slots: DeviceScratch<'a, f64>,
    ends: [Option<PinnedScratch<'a, f64>>; 2],
    beside: Option<[&'a ForkStream; 2]>,
}

/// The Lagrangian's tenants carved from a lease for one body
/// ([`Spans::carve`]).
pub struct Tenants<'a> {
    /// The method its messages name ([`Shape::method`]).
    method: &'static str,
    f: Functional,
    roots: usize,
    /// The seeds E\[W\] backwards takes at once ([`Spans::streamed`]'s), a
    /// set of bars and a ȳ each.
    seeds: usize,
    dim: usize,
    count: usize,
    overlaps: Option<DeviceScratch<'a, f64>>,
    arrays: DeviceScratch<'a, f64>,
    bars: DeviceScratch<'a, f64>,
    y: DeviceScratch<'a, f64>,
    a: DeviceScratch<'a, f64>,
    z: DeviceScratch<'a, f64>,
    w_act: DeviceScratch<'a, f64>,
    packed: DeviceScratch<'a, f64>,
    /// The second seed's h̄ from [`Self::qd_backwards_rows`] until its
    /// [`Self::qd_rest_rows`], [`Spans::streamed`]' at two seeds.
    h_held: Option<DeviceScratch<'a, f64>>,
    scratch: DeviceScratch<'a, f64>,
    sigma: Sigma<'a>,
    block: BlockTenants<'a>,
    /// [`Spans`]' `coupled`, carved: step 6 takes the coupled solve.
    coupled: Option<(coupled::Tenants<'a>, DeviceScratch<'a, f64>)>,
    host: Option<PinnedScratch<'a, f64>>,
    work: PinnedScratch<'a, f64>,
    /// [`Spans`]' `gated`.
    gated: bool,
    /// Whether a folded solve has said it skips the gate.
    folded: bool,
    gate: Option<Gate<'a>>,
    /// The streamed walk's stage slots and their host ends, the streamed
    /// layout's alone.
    stage: Option<Stage<'a>>,
    /// What the last QD forward left in `arrays`, until a QD Lagrangian
    /// reads it (unless held, [`Tenants::hold_forward`]) or another build
    /// writes them.
    forward: Option<Forward>,
    /// A control for the steps' tests, false when carved: true takes
    /// W′ = 0 in [`Tenants::qd_lagrangian_dynamic`], q and u zero and the
    /// Z-vector the fixed-weight solve's (no `Dynamic` term in H̃; p and a
    /// still reported), the fixed-weight Lagrangian at the converged
    /// weights, which misses a dynamically weighted reference
    /// (`docs/nevpt2_gradient.md`, "The bars"); its gate's blocks are
    /// returned, not refused.
    #[doc(hidden)]
    pub without_q_and_u: bool,
}

/// A QD forward's build in the tenants' arrays ([`Tenants::qd_forward`]):
/// where its inputs lay, h, B, both string sets and the roots, each its
/// address and length, its weights, the ε_SA it came down with, and
/// whether the caller holds it ([`Tenants::hold_forward`]).
struct Forward {
    at: [(usize, usize); 5],
    weights: Vec<f64>,
    epsilon: Vec<f64>,
    held: bool,
}

impl<'a> Tenants<'a> {
    /// The streamed walk's copies on `streams`, B's up then the bars'
    /// down, beside its gemms ([`WalkStage`]): the step's own streams, on
    /// gpu0 and otherwise idle. Nothing of the resident layout's changes.
    ///
    /// [`WalkStage`]: super::adjoint::WalkStage
    pub fn copies_beside(&mut self, streams: [&'a ForkStream; 2]) {
        if let Some(stage) = &mut self.stage {
            stage.beside = Some(streams);
        }
    }

    /// A of E_corr + Φ, `n_mo²` column-major on gpu0, A_pq at
    /// `p + n_mo q`, after [`Self::lagrangian`].
    #[must_use]
    pub fn a(&self) -> Part<'_, f64> {
        part(&self.a, 0, self.a.len())
    }

    /// y + y^c, raw, the root's CI vector's layout on gpu0, after
    /// [`Self::lagrangian`]; of a QD Lagrangian every root's, the first
    /// seed's.
    #[must_use]
    pub fn y(&self) -> Part<'_, f64> {
        part(&self.y, 0, self.roots * self.dim)
    }
}

/// The refusal of the streamed layout handed B or Λ whole on gpu0.
fn on_the_host() -> Error {
    Error::config("nevpt2 Lagrangian: the streamed layout takes B and Λ on the host")
}

/// The refusal of a streamed form called on tenants laid out resident.
fn not_streamed() -> Error {
    Error::config(
        "nevpt2 Lagrangian: a streamed form over tenants not the streamed layout, \
         Spans::streamed's",
    )
}

#[cfg(test)]
#[expect(clippy::float_cmp, reason = "a test module")]
mod tests {
    use fb_core::error_handling::ErrorKind;

    use super::check_w;

    /// The W form's refusals (`docs/nevpt2_gradient.md`, "The QD
    /// functional and its Lagrangian", its rules row's check): each constructed W or weight is
    /// `InvalidConfig`, naming what is wrong; a W of trace 1 and one of
    /// trace 0 are taken at ω 1 and 0.
    /// A QD state within 1e-8 hartree of another is refused, naming both
    /// (`docs/nevpt2_gradient.md`, "The QD functional and its
    /// Lagrangian"): a constructed H_eff spectrum 5e-9 apart.
    #[test]
    fn a_qd_state_within_the_floor_of_another_is_refused_naming_both() {
        let u = [1.0, 0.0, 0.0, 1.0];
        for k in [0, 1] {
            let e = super::state(&[-1.0, -1.0 + 5e-9], &u, k).expect_err("a degenerate pair");
            assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
            assert!(e.to_string().contains("states 0 and 1"), "{e}");
        }
        let (w, gap) = super::state(&[-1.0, -1.0 + 2e-8], &u, 0).unwrap();
        assert_eq!(
            (w.as_slice(), gap > 1e-8),
            (&[1.0, 0.0, 0.0, 0.0][..], true)
        );
    }

    #[test]
    fn a_wrong_w_or_weight_is_refused() {
        let weights = [0.5, 0.5];
        let good = [0.6, 0.2, 0.2, 0.4];
        assert_eq!(check_w(&good, &weights).unwrap(), 1.0);
        assert_eq!(check_w(&[0.3, 0.1, 0.1, -0.3], &weights).unwrap(), 0.0);
        let cases: [(&[f64], &[f64], &str); 5] = [
            (&[1.2, 0.2, 0.2, 0.8], &weights, "tr W is 2"),
            (&good[..3], &weights, "W holds 3 elements"),
            (&[0.6, 0.2, 0.2 + 1e-11, 0.4], &weights, "not symmetric"),
            (&[0.6, f64::NAN, f64::NAN, 0.4], &weights, "not finite"),
            (&good, &[1.0 - 1e-9, 1e-9], "under 1e-8"),
        ];
        for (w, weights, why) in cases {
            let e = check_w(w, weights).expect_err(why);
            assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}");
            assert!(e.to_string().contains(why), "{why}: {e}");
        }
    }

    /// The uniform Lagrangian's W and pairs (`docs/nevpt2_gradient.md`,
    /// "The uniform perturber space", its rules row's check): a W of
    /// trace ½, and one of trace 1 not a state's, are `InvalidConfig`; at
    /// a coupling's W^PQ an equal-weight pair 5e-9 hartree apart is
    /// `Numerical`, naming both roots, which a state's W takes, and a pair
    /// 0.25 apart's ζ is 2 W_rs − τ_sr / (E_s − E_r).
    #[test]
    fn a_uniform_w_of_neither_kind_and_a_degenerate_pair_at_a_coupling_are_refused() {
        let weights = [0.5, 0.5];
        // u = (0.8, 0.6) and v = (−0.6, 0.8): u uᵀ and ½ (u vᵀ + v uᵀ).
        let (state, coupling) = ([0.64, 0.48, 0.48, 0.36], [-0.48, 0.14, 0.14, 0.48]);
        assert_eq!(super::uniform_w(&state, &weights).unwrap(), 1.0);
        assert_eq!(super::uniform_w(&coupling, &weights).unwrap(), 0.0);
        for (w, why) in [
            ([0.25, 0.1, 0.1, 0.25], "tr W is 0.5"),
            ([0.6, 0.2, 0.2, 0.4], "a state's W"),
        ] {
            let e = super::uniform_w(&w, &weights).expect_err(why);
            assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}");
            assert!(e.to_string().contains(why), "{why}: {e}");
        }
        // M_10 − M_01 = τ^C = 0.2.
        let overlaps = [0.0, 0.3, 0.1, 0.0];
        let (mut tau, mut zeta) = ([0.0], [0.0]);
        let close = [-1.0, -1.0 + 5e-9];
        let at = (&weights[..], &close[..], &coupling[..], true);
        let e = super::uniform_pairs(&overlaps, at.0, at.1, at.2, at.3, &mut tau, &mut zeta)
            .expect_err("a degenerate pair at W^PQ");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(e.to_string().contains("roots 0 and 1"), "{e}");
        let at = (&weights[..], &close[..], &state[..], false);
        let worst =
            super::uniform_pairs(&overlaps, at.0, at.1, at.2, at.3, &mut tau, &mut zeta).unwrap();
        assert!(
            (worst - 0.2).abs() < 1e-8 && zeta[0] == 0.96,
            "{worst} {zeta:?}"
        );
        // τ = 0.2 + 0.28 · 0.25, ζ = 0.28 − τ / 0.25 = −τ^C / 0.25.
        let at = (&weights[..], &[-1.0, -0.75][..], &coupling[..], true);
        let worst =
            super::uniform_pairs(&overlaps, at.0, at.1, at.2, at.3, &mut tau, &mut zeta).unwrap();
        assert_eq!(worst, 0.0);
        assert!((tau[0] - 0.27).abs() < 1e-15, "{tau:?}");
        assert!((zeta[0] + 0.8).abs() < 1e-14, "{zeta:?}");
    }
}
