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
//! form runs on gpu0 over them: the downstream's ([`lagrangian`]) and the
//! builders' beside them. Each part is a child module, and
//! its header holds the section the items' comments cite as the module's:
//!
//! - `single`: [`Tenants::lagrangian`] and its steps, the single state's.
//! - `qd`: "The QD Lagrangian in the W form", [`Tenants::qd_lagrangian`] and
//!   the forms beside it.
//! - `qd_steps`: "Dynamic weights", and the W form's steps behind `qd`'s
//!   entry points.
//! - `forward`: "The state form", [`Tenants::qd_forward`].
//! - `spans`: NEVPT2's layout and its carve, [`Spans`].

use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Error;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{ForkStream, Part};
use fb_core_gpu::flow::Held;

use super::qd_adjoint::QdAdjoint;
use super::sc::ClassEnergies;
use crate::integrals::BRead;
use crate::lagrangian::{self, Point};
use crate::zc;

mod forward;
mod qd;
mod qd_steps;
mod single;
mod spans;

pub use spans::Spans;

/// The GPU the Lagrangian runs on: the privileged one.
const GPU0: usize = 0;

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

/// NEVPT2's tenants carved from a lease for one body ([`Spans::carve`]): the
/// downstream's, and what its builders and its forward take beside them.
pub struct Tenants<'a> {
    /// What follows E\[W\]'s adjoint, and the walk's scratch and host end.
    pub downstream: lagrangian::Tenants<'a>,
    arrays: DeviceScratch<'a, f64>,
    bars: DeviceScratch<'a, f64>,
    /// The second seed's h̄ from [`Self::qd_backwards_rows`] until its
    /// [`Self::qd_rest_rows`], [`Spans::streamed`]' at two seeds.
    h_held: Option<DeviceScratch<'a, f64>>,
    /// The streamed walk's stage slots and their host ends, the streamed
    /// layout's alone.
    stage: Option<Stage<'a>>,
    /// What the last QD forward left in `arrays`, until a QD Lagrangian
    /// reads it (unless held, [`Tenants::hold_forward`]) or another build
    /// writes them.
    forward: Option<Forward>,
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

    use super::qd_steps::uniform_w;
    use crate::lagrangian::uniform_pairs;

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
        assert_eq!(uniform_w(&state, &weights).unwrap(), 1.0);
        assert_eq!(uniform_w(&coupling, &weights).unwrap(), 0.0);
        for (w, why) in [
            ([0.25, 0.1, 0.1, 0.25], "tr W is 0.5"),
            ([0.6, 0.2, 0.2, 0.4], "a state's W"),
        ] {
            let e = uniform_w(&w, &weights).expect_err(why);
            assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}");
            assert!(e.to_string().contains(why), "{why}: {e}");
        }
        // M_10 − M_01 = τ^C = 0.2.
        let overlaps = [0.0, 0.3, 0.1, 0.0];
        let (mut tau, mut zeta) = ([0.0], [0.0]);
        let close = [-1.0, -1.0 + 5e-9];
        let at = (&weights[..], &close[..], &coupling[..], true);
        let e = uniform_pairs(&overlaps, at.0, at.1, at.2, at.3, &mut tau, &mut zeta)
            .expect_err("a degenerate pair at W^PQ");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(e.to_string().contains("roots 0 and 1"), "{e}");
        let at = (&weights[..], &close[..], &state[..], false);
        let worst = uniform_pairs(&overlaps, at.0, at.1, at.2, at.3, &mut tau, &mut zeta).unwrap();
        assert!(
            (worst - 0.2).abs() < 1e-8 && zeta[0] == 0.96,
            "{worst} {zeta:?}"
        );
        // τ = 0.2 + 0.28 · 0.25, ζ = 0.28 − τ / 0.25 = −τ^C / 0.25.
        let at = (&weights[..], &[-1.0, -0.75][..], &coupling[..], true);
        let worst = uniform_pairs(&overlaps, at.0, at.1, at.2, at.3, &mut tau, &mut zeta).unwrap();
        assert_eq!(worst, 0.0);
        assert!((tau[0] - 0.27).abs() < 1e-15, "{tau:?}");
        assert!((zeta[0] + 0.8).abs() < 1e-14, "{zeta:?}");
    }
}
