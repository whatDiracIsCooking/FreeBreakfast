//! Strongly contracted NEVPT2's second order, class by class: the
//! Hessian-vector product of a class energy, the tangent of
//! [`super::sc_adjoint`]'s bars along a direction of the class walk's
//! inputs, forward over the reverse pass. The port of `class_energies_hvp`'s
//! slab half (`cpp-final:src/nevpt2/energy/reverse.cpp`; the energy README's
//! "The SC Hessian-vector product"), for the Hessian
//! (`docs/nevpt2_hessian.md`, "The Hessian-vector product"). One class's
//! product is [`class_energy_hvp`], over the scratch [`hvp_scratch`] sizes,
//! and the whole walk's, every class in [`Class::ALL`]'s order, is
//! [`class_energies_hvp`], over [`class_energies_hvp_scratch`]'s.
//!
//! # The two terms
//!
//! A class's bars are Σ_t P_t ∂N_t + Q_t ∂H_t + R_t ∂Δ_t, (P, Q, R) the
//! finish's derivatives at the perturber's norm N_t, its H_t and its
//! denominator's Δ_t, so their tangent along ẋ is
//!
//! - **the multipliers' tangent**: in the (N, d) form, d = N Δ + H and E =
//!   −N² / d (no removable 1/N), the finish's 3 × 3 Hessian
//!
//!   ```text
//!   E_NN = −2/d + 4NΔ/d² − 2N²Δ²/d³    E_NH = 2N/d² − 2N²Δ/d³    E_NΔ = 3N²/d² − 2N³Δ/d³
//!   E_HH = −2N²/d³                     E_HΔ = −2N³/d³            E_ΔΔ = −2N⁴/d³
//!   ```
//!
//!   times (Ṅ, Ḣ, Δ̇) gives (Ṗ, Q̇, Ṙ) per perturber, written analytically,
//!   and one reverse pass at those multipliers
//!   ([`Seed::Fixed`](super::sc_adjoint)) takes them onto every bar;
//! - **the bars at fixed multipliers, differentiated**: the reverse at the
//!   base point's (P, Q) held, along ẋ.
//!
//! A perturber the energy's guard drops (|N| ≤ 1e-14) takes neither, as the
//! energy leaves it; one that the direction populates takes the ray's
//! limit (below, "Empty perturbers").
//!
//! **A one-function class** (Srs at two active electrons, Sij at two active
//! holes; [`super::sc`], "The walk") has E = Σ_t N_t c_t, c_t = −1 / (Δ_t +
//! η), η = ⟨X, Y⟩ / S and S = ⟨Y, Y⟩: P_t = c_t, Q_t = 0, R_t = N_t c_t²,
//! and η̄ = Σ R_t on its blocks as `a (Y ∂X + X ∂Y) + b Y ∂Y`, a = η̄ / S and
//! b = −2η a. Its tangent: ċ_t = c_t² (Δ̇_t + η̇), Ṗ_t = ċ_t, Ṙ_t = Ṅ_t c_t²
//! + 2 N_t c_t ċ_t, and (ȧ, ḃ) from η̄̇ = Σ Ṙ_t, η̇ = (⟨X, Y⟩˙ − η Ṡ) / S and
//!   Ṡ; the blocks' own tangent is the fixed-multiplier term's, at (a, b) held.
//!
//! # Exact by degree, not a difference
//!
//! Along a line of the walk's inputs ([`EnergyInputs`] and the five B
//! blocks) with the multipliers held, every N and H table is a polynomial
//! of degree at most six (two slabs, each quadratic in B, around a block of
//! degree at most two), Δ is linear, ⟨X, Y⟩ and S are polynomials, and the
//! bars are of degree at most five. Sr's, Si's and Sir's n⁶ intermediates
//! are such blocks: each Dyall block and metric is linear in the RDMs and
//! in `f3ca` and `f3ac` (each an input, never rebuilt from h2e) times at
//! most one of `h1e` and `h2e`, so its tangent, and the tangent of the
//! Dyall sweep that takes its bar back onto the inputs, is in the same
//! shifted passes: each pass builds the intermediates from its own shifted
//! inputs and sweeps them back at the rung's multipliers. Their Δ is the
//! orbital energies' alone (ε_r, −ε_i, ε_r − ε_i), as every finished
//! class's. So the derivative along ẋ of each of them is
//!
//! ```text
//! Σ_k w_k (A(x + k s ẋ) − A(x − k s ẋ)) / 2ks,   k = 1, 2, 3,   w = (3/2, −3/5, 1/10)
//! ```
//!
//! **exactly**: the weights cancel the s² and s⁴ terms of the odd part, and
//! nothing past s⁴ is there. It is a derivative, not a finite-difference
//! approximation, so it has no truncation and no generated reference; `s`
//! is chosen for rounding alone, the power of two nearest a 64th of the
//! smallest ‖x‖ / ‖ẋ‖ over the groups ẋ moves (B; `h1e`, `h2e` and the
//! `h1e_v`; the RDMs; the orbital energies), so the widest rung moves no
//! group past a twentieth of its size. The six reverse passes at the shifted
//! inputs, each at its rung's share of the base multipliers (the bars are
//! linear in them), give the bars' term and, from what each finish read,
//! Ṅ, Ḣ, Δ̇, ⟨X, Y⟩˙ and Ṡ. The orbital energies are read by R alone, a
//! constant ∂Δ/∂ε, so the shifted passes leave R out. It does **not** hold
//! for anything that recomputes the multipliers, which is why the
//! multipliers' tangent is written analytically.
//!
//! Eight reverse passes a direction: the base point's (its finish's reads,
//! at zero multipliers), the six shifted, and the multipliers' tangent's.
//!
//! # Sijrs
//!
//! Sijrs has no finish to differentiate: E = Σ g θ / D, g = (ia|jb) from
//! B and D = ε_i + ε_j − ε_a − ε_b, and its bars are 2 θ / D on the slab,
//! hence Λ, and −g θ / D² on the orbital energies. Its tangent along (Ḃ,
//! ε̇) is the sum of the two parts, the tangent being linear in the
//! direction:
//!
//! - **along Ḃ at fixed ε**, the six shifted passes of its reverse at
//!   B ± k s Ḃ by the same weights, each at its rung's coefficient: Λ's
//!   bar is cubic in B and the orbital energies' quartic, so the stencil is
//!   **exact** here too, `s` the power of two nearest a 64th of ‖B‖ / ‖Ḃ‖;
//! - **along ε̇ at fixed B**, analytically, since the bars are rational in
//!   D: one walk of the reverse's own permutes, gemms and `divide_t1`
//!   with each 1/D's tangent −Ḋ / D², Ḋ applied by a scale per j and one
//!   per (i, a, b) (`sijrs_along` in [`super::sc_adjoint`]). No difference
//!   is taken, and no kernel of its own.
//!
//! Seven reverse walks a direction, the analytic one giving the class's
//! norm and energy.
//!
//! # Empty perturbers
//!
//! **Empty** is the energy's guard, |N| ≤ 1e-14 at the point
//! (`docs/nevpt2_gradient.md`, "Perturbers empty by symmetry"): a null-norm
//! perturber the guard keeps is not empty, and its conditioning is the
//! Hessian's refusal, not this rule's. A one-function class has no guard.
//! At a symmetric point a perturber can be empty by symmetry, N, H and
//! their gradients zero, and a direction that breaks the symmetry
//! populates it at second order, where its energy is homogeneous of degree
//! two (`docs/nevpt2_hessian.md`, "SC"). The rule is in the finish every
//! finished class shares, so it holds for each but Sijrs, which has none.
//!
//! - **The second tables**, N^uu and H^uu along the direction u, are the
//!   seven-point second difference of what the base point's and the six
//!   shifted passes' finishes read, `(Σ_k w_k (A(k s) + A(−k s)) − 490
//!   A(0)) / 180 s²`, `w = (270, −27, 2)`: exact, since N and H are
//!   polynomials of degree at most six along a line (above), and the
//!   stencil is exact through degree seven; so, as the first derivative's,
//!   no generated reference holds them. Across a pair (u, v), N^vv and
//!   H^vv come from six passes along v at its own step, and N^uv = (N^ww −
//!   N^uu − N^vv) / 2 by polarization over w = u + v, six passes at
//!   min(s_u, s_v) / 2, which keeps the widest rung within a twentieth of
//!   each group; H^uv likewise. Those passes are at zero multipliers.
//! - **Populated**: N^uu above [`POPULATED`] of the direction's population
//!   scale, the larger of its largest |N^uu| and the largest |N| over (8
//!   s)² over every finished perturber ([`EmptyReport::scale`]; one class's
//!   alone in [`class_energy_hvp`]). A perturber empty by spin stays empty
//!   along every direction of that spin, its N^uu round-off under the
//!   floor: it is never populated, takes no partner and is not refused.
//! - **The ray's limit** along u: the finish's multipliers at their limit,
//!   P̄ = 2T̄ + ΔT̄² and Q̄ = T̄², T̄ = −1 / (Δ + η) at η = H^uu / N^uu
//!   (`cpp-final`'s K6), in six more shifted passes along u at those
//!   multipliers alone; the bars are linear in them, so this is the
//!   fixed-multiplier term's share at the combined multipliers. Its share
//!   of ½ ⟨u, HVP u⟩ is ½ N^uu T̄, the quadratic form there: E along the
//!   ray is −(s² N^uu / 2) / (Δ + η) to second order. No multipliers'
//!   tangent is taken on it, its N, Ṅ and Ḣ zero.
//! - **Partners** ([`class_energies_hvp_partnered`]): along a pair (u, v)
//!   both populating a perturber, it takes the mean η (over u and every
//!   partner populating it), and is scored, at unit populations c = N^uv /
//!   √(N^uu N^vv), κ = H^uv / √(N^uu N^vv), η_w = H^ww / N^ww and η their
//!   mean, by ρ_τ = max(|η_u − η_v|, 2 |κ − c η|) / |Δ + η|, zero exactly
//!   when H is proportional to N on the pair, weighted by its share of the
//!   pair's Hessian, √(N^uu N^vv) / |Δ + η| over S, the largest such share
//!   over every finished perturber (a kept one's η its own). Past 1e-6 the
//!   pair is refused, every refused perturber of the call named in one
//!   error. Sijrs is in neither scale: it has no finish to read.
//!
//! Deciding which coordinates break the symmetry, against the largest
//! scale over the coordinates, and taking breaking pairs again as each
//! other's partners, is the assembly's.
//!
//! | C++ (`free_breakfast::nevpt2`) | Here |
//! |---|---|
//! | `class_energies_hvp` along one direction, one class | [`class_energy_hvp`] |
//! | `class_energies_hvp` along one direction, the eight classes | [`class_energies_hvp`] |
//! | its Sr, Si and Sir tangent kernels over the n⁶ intermediates, the Dyall sweep's tangent | the shifted passes, each building the intermediates at its rung and sweeping them back |
//! | `sijrs_tangent_kernel`, `sijrs_adjoint_tangent_kernel` | Sijrs's shifted reverse passes along Ḃ and its analytic walk along ε̇ |
//! | its footprint | [`hvp_scratch`]: the shifted inputs beside [`adjoint_scratch`] |
//! | `ScMultipliers`, `fixed_adjoint` | `Seed::Fixed` through the reverse's own walk |
//! | `class_energies_tangent`'s (Ṅ, Ḣ, Δ̇) | the shifted passes' reads, by the exact weights |
//! | `fixed_adjoint_tangent`, `line_derivative`, `line_step`, `kLineWeights` | the shifted passes at the rungs' multipliers |
//! | `single_function_ratio_dot`, the block bars' tangent | the one-function class's (a, b) and (ȧ, ḃ) |
//! | `class_energies_hvp` with `partners`, `ClassEnergiesHvp` | [`class_energies_hvp_partnered`], [`EmptyReport`] |
//! | `ClassEnergiesHvp`'s `rounding`, `rounding_at` and `rounding_norm`, `norm_rounding` | [`EmptyReport::rounding`], [`Rounding`] |
//! | `second_tables`, `empty_defect`, `kEmptyPopulationFloor`, `kEmptyDefectTolerance` | the shifted passes' reads by the seven-point second difference, ρ_τ, [`POPULATED`], 1e-6 |

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::{scope, turn_read};
use fb_recipes::einsum::{Block, permute};

use super::integrals::{Counts, MoBlocks};
use super::qd::eight;
use super::sc::{Batch, Class, ClassEnergies, ClassEnergy, EnergyInputs, NUMERICAL_ZERO, walked};
use super::sc_adjoint::{
    EnergyBars, Report, Seed, adjoint_scratch, fixed, reverse, sijrs_along, sijrs_along_scratch,
};
use crate::OP_N;

/// The rungs k and their weights w_k: Σ_k w_k (A(k s) − A(−k s)) / 2ks is
/// A's derivative, exact for A a polynomial of degree at most six.
pub(super) const LINE: [(f64, f64); 3] = [(1.0, 1.5), (2.0, -0.6), (3.0, 0.1)];

/// The classes [`class_energy_hvp`] takes through a finish at fixed
/// multipliers; Sijrs's is its own (the module's "Sijrs").
/// The device lengths of the shifted inputs over `counts`: the fields of
/// [`EnergyInputs`] on the device but δ at their whole lengths, then the
/// five B blocks.
pub(super) fn shifted_lens(c: &Counts) -> [usize; 15] {
    let (n, nc, nv, q) = (c.act, c.core, c.virt, c.aux);
    let (n2, n4, n6) = (n * n, n.pow(4), n.pow(6));
    [
        n2,
        n4,
        nv * n,
        n * nc,
        nv * nc,
        n2,
        n4,
        n6,
        n6,
        n6,
        n * n * q,
        nc * n * q,
        nv * n * q,
        nc * nv * q,
        nv * nc * q,
    ]
}

/// The `(device, pinned)` doubles of scratch [`class_energy_hvp`] takes for
/// `class` over `counts` at `batch`: the shifted inputs (every device field
/// of [`EnergyInputs`] but δ at its whole length, and the five B blocks)
/// beside [`adjoint_scratch`]'s (Sijrs's with its orbital energies'
/// direction beside it), and a host end of the reverse's, or the eight
/// doubles the step's sizes are read through.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::sc::{Batch, Class};
/// use fb_mcscf::nevpt2::sc_adjoint::adjoint_scratch;
/// use fb_mcscf::nevpt2::sc_hvp::hvp_scratch;
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let (reverse, _) = adjoint_scratch(Class::Sijr, &counts, Batch::Budget).unwrap();
/// let (hvp, pinned) = hvp_scratch(Class::Sijr, &counts, Batch::Budget).unwrap();
/// assert!(hvp > reverse && pinned >= 8);
/// ```
///
/// # Errors
/// [`adjoint_scratch`]'s.
pub fn hvp_scratch(class: Class, counts: &Counts, batch: Batch) -> Result<(usize, usize)> {
    let (device, pinned) = if class == Class::Sijrs {
        sijrs_along_scratch(counts, batch)?
    } else {
        adjoint_scratch(class, counts, batch)?
    };
    let shifted: usize = shifted_lens(counts).iter().sum();
    Ok((shifted + device.max(8), pinned.max(8)))
}

/// The tangent of `class`'s bars at the state `inputs` over the MO blocks
/// `blocks` on gpu0 along `direction`, its blocks' and its inputs' tangents
/// (δ's unread), [`class_energy_hvp`] the module's two terms: the tangent of
/// every bar [`class_energy_adjoint`](super::sc_adjoint::class_energy_adjoint)
/// gives, added onto `bars`, and of Λ's, added onto `lambda` (Λ's layout,
/// the frozen orbitals before the correlated frame). An empty perturber the
/// direction populates takes the ray's limit (the module's "Empty
/// perturbers"), against the class's own population scale. Its slabs are
/// walked `batch` of the batch axis at a time; `scratch` and `host` hold
/// [`hvp_scratch`]'s doubles. It returns the class's norm, energy and
/// amplitudes at `inputs`, as the forward's, from the base point's reads.
/// It synchronizes a few times a slab, eight walks a call (Sijrs's
/// seven), and six more when an empty perturber is populated.
///
/// # Errors
/// `InvalidConfig` for `scratch`
/// or `host` under [`hvp_scratch`]'s; `Numerical` when a one-function class
/// is one at some rung and not at another (the step moved dm1's trace past
/// its rounding); the reverse's errors.
///
/// # Panics
/// If `host` is not home: an earlier read failed and took it.
#[debug_requires(eq!(inputs.e_core.len(), counts.core), "e_core is n_core long")]
#[debug_requires(eq!(inputs.e_virt.len(), counts.virt), "e_virt is n_virt long")]
#[debug_requires(
    direction.1.e_core.len() == counts.core && direction.1.e_virt.len() == counts.virt,
    "the direction's orbital energies are n_core and n_virt long"
)]
#[debug_requires(
    direction.1.h1e.len() == inputs.h1e.len()
        && direction.1.h2e.len() == inputs.h2e.len()
        && direction.1.h1e_v_sr.len() == inputs.h1e_v_sr.len()
        && direction.1.h1e_v_si.len() == inputs.h1e_v_si.len()
        && direction.1.h1e_v_sir.len() == inputs.h1e_v_sir.len()
        && direction.1.dm1.len() == inputs.dm1.len()
        && direction.1.dm2.len() == inputs.dm2.len()
        && direction.1.dm3.len() == inputs.dm3.len()
        && direction.1.f3ca.len() == inputs.f3ca.len()
        && direction.1.f3ac.len() == inputs.f3ac.len(),
    "each of the direction's fields is its input's length"
)]
#[debug_requires(
    direction.0.aa.len() == blocks.aa.len()
        && direction.0.ca.len() == blocks.ca.len()
        && direction.0.va.len() == blocks.va.len()
        && direction.0.cv.len() == blocks.cv.len()
        && direction.0.vc.len() == blocks.vc.len(),
    "each of the direction's blocks is its block's length"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy_adjoint's and the direction"
)]
#[track_caller]
pub fn class_energy_hvp<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    direction: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    batch: Batch,
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergy> {
    let (energy, line, _) = class_hvp(
        gpu,
        class,
        counts,
        (blocks, inputs),
        direction,
        batch,
        bars,
        (&mut *lambda, frozen),
        host,
        scratch,
    )?;
    let lines: Vec<(Class, Line)> = line.map(|l| (class, l)).into_iter().collect();
    empties(
        gpu,
        counts,
        (blocks, inputs),
        (direction, &[]),
        batch,
        &lines,
        bars,
        (lambda, frozen),
        host,
        scratch,
    )?;
    Ok(energy)
}

/// What one direction's product did with the empty perturbers (the
/// module's "Empty perturbers"), the walk's per-direction report, and the
/// kept ones' rounding bound.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EmptyReport {
    /// Per class in [`Class::ALL`]'s order, the empty perturbers the
    /// direction populated, each given the ray's limit, by its index in
    /// the amplitudes' order.
    pub populated: [Vec<usize>; 8],
    /// The largest N^uu over those, 0 when none.
    pub population: f64,
    /// The direction's population scale: the larger of its largest
    /// |N^uu| over every finished perturber and the largest |N| over
    /// (8 s)², `s` its step; 0 when nothing is empty. A perturber is
    /// populated past [`POPULATED`] of it.
    pub scale: f64,
    /// Per partner, in the order given, the weighted defect: max ρ_τ w_t
    /// / S over the empty perturbers both populate, 0 when none do.
    pub defects: Vec<f64>,
    /// The largest [`Rounding`] over the walk's kept perturbers, the same
    /// along every direction (the tables are the point's): none where no
    /// finished class keeps one, and on a ket W does not weigh in a QD
    /// product.
    pub rounding: Option<Rounding>,
}

/// A kept perturber's relative rounding bound on its norm, ρ_t = σ_t /
/// |N_t| (`docs/nevpt2_hessian.md`, "SC", Conditioning; `cpp-final`'s
/// `norm_rounding`): Sr's, Si's and Sir's N and H are einsums whose O(1)
/// terms cancel, the device's sums leaving half a unit round-off of them
/// absolute, σ = ε/2; every other finished class's terms do not cancel, σ
/// = 4ε |N|. Sijrs, which has no finish, and a one-function class, whose
/// amplitudes do not read N, take none.
///
/// ```
/// use fb_mcscf::nevpt2::sc::Class;
/// use fb_mcscf::nevpt2::sc_hvp::Rounding;
///
/// let si = Rounding::of(Class::Si, 7, 2.9e-11);
/// assert!((si.rho - 0.5 * f64::EPSILON / 2.9e-11).abs() < 1e-20);
/// assert_eq!(Rounding::of(Class::Srs, 0, 2.9e-11).rho, 4.0 * f64::EPSILON);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rounding {
    /// The perturber's class.
    pub class: Class,
    /// Its index in the class's amplitudes' order.
    pub perturber: usize,
    /// Its N_t.
    pub norm: f64,
    /// ρ_t.
    pub rho: f64,
}

impl Rounding {
    /// The bound of `class`'s perturber `perturber` of norm `norm`.
    #[must_use]
    pub fn of(class: Class, perturber: usize, norm: f64) -> Rounding {
        let rho = match class {
            Class::Sr | Class::Si | Class::Sir => 0.5 * f64::EPSILON / norm.abs(),
            _ => 4.0 * f64::EPSILON,
        };
        Rounding {
            class,
            perturber,
            norm,
            rho,
        }
    }

    /// The largest over `class`'s kept perturbers in the tables `read`:
    /// none for Sijrs, a one-function class, or nothing kept.
    pub(super) fn largest(class: Class, read: &Report) -> Option<Rounding> {
        if class == Class::Sijrs || read.eta.is_some() {
            return None;
        }
        (read.norm.iter().enumerate())
            .filter(|(_, n)| n.abs() > NUMERICAL_ZERO)
            .map(|(t, &n)| Rounding::of(class, t, n))
            .fold(None, |m, r| Rounding::larger(m, Some(r)))
    }

    /// The larger ρ of `a` and `b`, the first on a tie.
    pub(super) fn larger(a: Option<Rounding>, b: Option<Rounding>) -> Option<Rounding> {
        match (a, b) {
            (Some(x), Some(y)) => Some(if y.rho > x.rho { y } else { x }),
            (x, y) => x.or(y),
        }
    }
}

/// An empty perturber is populated by a direction when its N^uu is above
/// this fraction of the direction's population scale ([`EmptyReport`]):
/// between the round-off a direction that keeps the symmetry leaves on it
/// and the smallest real population (`cpp-final`'s
/// `kEmptyPopulationFloor`).
pub const POPULATED: f64 = 1e-10;

/// A pair is refused past this weighted defect (`docs/nevpt2_hessian.md`,
/// "SC").
pub(super) const DEFECT: f64 = 1e-6;

/// The whole walk's product with its partners: [`class_energy_hvp`] of
/// each of the eight classes in [`Class::ALL`]'s order along `direction`,
/// over the one `scratch` and `host`, which hold
/// [`class_energies_hvp_scratch`]'s doubles, the tangent of the SC
/// correlation energy's bars added onto `bars` and onto Λ, the empty
/// perturbers read against the walk's one population scale, and each of
/// `partners` scored against `direction` on the empty perturbers both
/// populate (the module's "Empty perturbers"). It returns the forward's
/// [`class_energies`](super::sc::class_energies) at `inputs` and the
/// direction's [`EmptyReport`]. Each partner costs twelve walks of each
/// finished class when an empty perturber is populated, none otherwise.
///
/// # Errors
/// [`class_energy_hvp`]'s, the first class's to fail; `Numerical` naming
/// every partner, class, perturber and ρ_τ whose weighted defect is past
/// 1e-6, in one error, with no ray's limit taken.
///
/// # Panics
/// [`class_energy_hvp`]'s.
#[allow(
    clippy::too_many_arguments,
    reason = "class_energies_hvp's and the partners"
)]
#[allow(
    clippy::disallowed_methods,
    reason = "eight class energies and their lines' reads, a double a perturber"
)]
#[track_caller]
pub fn class_energies_hvp_partnered<
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    direction: (&MoBlocks<D>, &EnergyInputs<'_>),
    partners: &[(&MoBlocks<D>, &EnergyInputs<'_>)],
    batch: Batch,
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergies, EmptyReport)> {
    let mut classes = Vec::with_capacity(Class::ALL.len());
    let (mut lines, mut rounding) = (Vec::new(), None);
    for &class in &Class::ALL {
        let (energy, line, largest) = class_hvp(
            gpu,
            class,
            counts,
            (blocks, inputs),
            direction,
            batch,
            bars,
            (&mut *lambda, frozen),
            host,
            scratch,
        )?;
        classes.push(energy);
        lines.extend(line.map(|l| (class, l)));
        rounding = Rounding::larger(rounding, largest);
    }
    let report = empties(
        gpu,
        counts,
        (blocks, inputs),
        (direction, partners),
        batch,
        &lines,
        bars,
        (lambda, frozen),
        host,
        scratch,
    )?;
    Ok((eight(classes)?, EmptyReport { rounding, ..report }))
}

/// The `(device, pinned)` doubles of scratch [`class_energies_hvp`] takes
/// over `counts` at `batch`: the most of the eight classes'
/// [`hvp_scratch`], since each class takes the one scratch in turn.
///
/// ```
/// use fb_mcscf::nevpt2::integrals::Counts;
/// use fb_mcscf::nevpt2::sc::{Batch, Class};
/// use fb_mcscf::nevpt2::sc_hvp::{class_energies_hvp_scratch, hvp_scratch};
///
/// let counts = Counts { aux: 10, core: 2, act: 3, virt: 4 };
/// let all = class_energies_hvp_scratch(&counts, Batch::Budget).unwrap();
/// let sir = hvp_scratch(Class::Sir, &counts, Batch::Budget).unwrap();
/// assert!(sir.0 <= all.0 && sir.1 <= all.1);
/// ```
///
/// # Errors
/// [`hvp_scratch`]'s.
pub fn class_energies_hvp_scratch(counts: &Counts, batch: Batch) -> Result<(usize, usize)> {
    Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = hvp_scratch(class, counts, batch)?;
        Ok((d.max(cd), p.max(cp)))
    })
}

/// The whole walk's product: [`class_energies_hvp_partnered`] along
/// `direction` with no partner, over the one `scratch` and `host`, which
/// hold [`class_energies_hvp_scratch`]'s doubles, the tangent of the SC
/// correlation energy's bars added onto `bars` and onto Λ; it returns the
/// forward's [`class_energies`](super::sc::class_energies) at `inputs`.
///
/// # Errors
/// [`class_energy_hvp`]'s, the first class's to fail.
///
/// # Panics
/// [`class_energy_hvp`]'s.
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy_hvp's but the class"
)]
#[track_caller]
pub fn class_energies_hvp<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    blocks: &MoBlocks<impl DeviceSlice<f64>>,
    inputs: &EnergyInputs<'_>,
    direction: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    batch: Batch,
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ClassEnergies> {
    class_energies_hvp_partnered(
        gpu,
        counts,
        blocks,
        inputs,
        direction,
        &[],
        batch,
        bars,
        (lambda, frozen),
        host,
        scratch,
    )
    .map(|(energies, _)| energies)
}

/// One finished class's reads along a line: the base point's, each rung's
/// in [`LINE`]'s order (+ then −), and the step.
pub(super) struct Line {
    pub(super) base: Report,
    pub(super) rungs: Vec<Report>,
    pub(super) step: f64,
}

impl Line {
    /// Whether perturber `t` is one the energy's guard drops: |N| ≤ 1e-14,
    /// never a one-function class's.
    pub(super) fn guarded(&self, t: usize) -> bool {
        self.base.eta.is_none() && self.base.norm[t].abs() <= NUMERICAL_ZERO
    }

    /// η at perturber `t` where it is kept: its H / N, or a one-function
    /// class's ⟨X, Y⟩ / S.
    pub(super) fn eta(&self, t: usize) -> f64 {
        match self.base.eta {
            Some((xy, s)) => xy / s,
            None => self.base.h[t] / self.base.norm[t],
        }
    }

    /// The second derivatives along the line, (N's, H's), every perturber.
    pub(super) fn second(&self) -> (Vec<f64>, Vec<f64>) {
        (
            second(&self.base.norm, &self.rungs, |r| &r.norm, self.step),
            second(&self.base.h, &self.rungs, |r| &r.h, self.step),
        )
    }
}

/// The seven-point second difference over a line's reads, `(Σ_k w_k (A(k
/// s) + A(−k s)) − 490 A(0)) / 180 s²`, `w = (270, −27, 2)`, exact for A a
/// polynomial of degree at most seven, so for N and H (the module's
/// "Empty perturbers").
#[allow(
    clippy::disallowed_macros,
    reason = "a table a perturber, as the reverse's own finish"
)]
fn second(at: &[f64], rungs: &[Report], of: impl Fn(&Report) -> &Vec<f64>, s: f64) -> Vec<f64> {
    const W: [f64; 3] = [270.0, -27.0, 2.0];
    let mut out: Vec<f64> = at.iter().map(|x| -490.0 * x).collect();
    for (k, w) in W.iter().enumerate() {
        for r in &rungs[2 * k..2 * k + 2] {
            for (o, x) in out.iter_mut().zip(of(r)) {
                *o += w * x;
            }
        }
    }
    let scale = 180.0 * s * s;
    out.iter_mut().for_each(|o| *o /= scale);
    out
}

/// One empty perturber's second tables along a pair (u, v): N^ww and H^ww
/// for w = u, v, and the cross N^uv and H^uv.
#[derive(Clone, Copy)]
pub(super) struct Pair {
    pub(super) nuu: f64,
    pub(super) huu: f64,
    pub(super) nvv: f64,
    pub(super) hvv: f64,
    pub(super) nuv: f64,
    pub(super) huv: f64,
}

impl Pair {
    /// ρ_τ = max(|η_u − η_v|, 2 |κ − c η|) / |Δ + η| at unit populations,
    /// c = N^uv / √(N^uu N^vv), κ = H^uv / √(N^uu N^vv), η_w = H^ww / N^ww
    /// and η their mean: zero exactly when H is proportional to N on the
    /// pair, and the same under a rescaling of either direction.
    pub(super) fn defect(&self, delta: f64) -> f64 {
        let root = (self.nuu * self.nvv).sqrt();
        let (eta_u, eta_v) = (self.huu / self.nuu, self.hvv / self.nvv);
        let eta = 0.5 * (eta_u + eta_v);
        let off = (self.huv / root - self.nuv / root * eta).abs();
        (eta_u - eta_v).abs().max(2.0 * off) / (delta + eta).abs()
    }
}

/// The largest |N| over `lines`' base reads.
fn largest_norm(lines: &[(Class, Line)]) -> f64 {
    lines
        .iter()
        .flat_map(|(_, l)| &l.base.norm)
        .fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// A direction's population scale ([`EmptyReport::scale`]) over `lines`
/// at the step `s`, its second tables of N `n`.
pub(super) fn population_scale(lines: &[(Class, Line)], n: &[Vec<f64>], s: f64) -> f64 {
    n.iter()
        .flatten()
        .fold(largest_norm(lines) / (64.0 * s * s), |m, x| m.max(x.abs()))
}

/// The empty perturbers of the finished classes' `lines` along `direction`
/// (the module's "Empty perturbers"): the population, each partner's
/// score and refusal, then the ray's limit's six shifted passes of each
/// class with a populated one, onto `bars` and Λ.
#[allow(
    clippy::too_many_arguments,
    reason = "the walk's point, its direction and partners, and the reverse's"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the population, the partners' scores and the ray's limit, in the order they gate"
)]
#[allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "the tables and the multipliers, a double a perturber, as the reverse's own finish"
)]
#[allow(
    clippy::type_complexity,
    reason = "the direction and its partners, as the walk takes them"
)]
#[track_caller]
fn empties<D: DeviceSlice<f64>, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    point: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    (direction, partners): (
        (&MoBlocks<D>, &EnergyInputs<'_>),
        &[(&MoBlocks<D>, &EnergyInputs<'_>)],
    ),
    batch: Batch,
    lines: &[(Class, Line)],
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<EmptyReport> {
    let mut report = EmptyReport {
        defects: vec![0.0; partners.len()],
        ..EmptyReport::default()
    };
    let any = lines
        .iter()
        .any(|(_, l)| (0..l.base.norm.len()).any(|t| l.guarded(t)));
    let Some(s_u) = lines.first().map(|(_, l)| l.step) else {
        return Ok(report);
    };
    if !any {
        return Ok(report);
    }
    let (n_u, h_u): (Vec<Vec<f64>>, Vec<Vec<f64>>) = lines.iter().map(|(_, l)| l.second()).unzip();
    report.scale = population_scale(lines, &n_u, s_u);
    let populated = |k: usize, t: usize, n: &[Vec<f64>], scale: f64| {
        lines[k].1.guarded(t) && n[k][t] > POPULATED * scale
    };
    // η's sum and count on each populated perturber: u's, then each
    // partner's that populates it too.
    let mut eta: Vec<Vec<(f64, f64)>> = lines
        .iter()
        .map(|(_, l)| vec![(0.0, 0.0); l.base.norm.len()])
        .collect();
    for (k, (class, l)) in lines.iter().enumerate() {
        let at = Class::ALL.iter().position(|c| c == class).unwrap_or(0);
        for t in 0..l.base.norm.len() {
            if populated(k, t, &n_u, report.scale) {
                report.populated[at].push(t);
                report.population = report.population.max(n_u[k][t]);
                eta[k][t] = (h_u[k][t] / n_u[k][t], 1.0);
            }
        }
    }
    if report.population == 0.0 {
        return Ok(report);
    }

    // Each partner's score on the perturbers both populate; the mean η
    // over u and every partner that populates it.
    let mut refused = Vec::new();
    for (j, &v) in partners.iter().enumerate() {
        let Some(scores) = partner_scores(
            gpu,
            counts,
            point,
            (direction, v),
            batch,
            (lines, &n_u, &h_u, report.scale),
            bars,
            (&mut *lambda, frozen),
            host,
            scratch,
        )?
        else {
            continue;
        };
        for (((class, _), eta), scores) in lines.iter().zip(&mut eta).zip(&scores) {
            for (t, (e, score)) in eta.iter_mut().zip(scores).enumerate() {
                let Some(score) = score else { continue };
                let (rho, weighted) = (score.rho, score.weighted);
                report.defects[j] = report.defects[j].max(weighted);
                if weighted > DEFECT {
                    refused.push(format!(
                        "partner {j}, {class:?} perturber {t}: rho_tau {rho:.3e}, weighted \
                         {weighted:.3e}"
                    ));
                }
                *e = (e.0 + score.eta_v, e.1 + 1.0);
            }
        }
    }
    if !refused.is_empty() {
        return Err(Error::numerical(format!(
            "nevpt2 SC Hessian-vector product: {} empty perturber(s) (|N| <= 1e-14) the \
             direction and a partner both populate have H not proportional to N on the pair, \
             their weighted defect past {DEFECT:e}; the energy has no Hessian on those pairs: \
             {}",
            refused.len(),
            refused.join("; ")
        )));
    }

    // The ray's limit: P̄ = 2T̄ + ΔT̄², Q̄ = T̄², T̄ = −1 / (Δ + η), at
    // fixed multipliers along u.
    for (k, (class, l)) in lines.iter().enumerate() {
        let count = l.base.norm.len();
        let (mut p, mut q) = (vec![0.0; count], vec![0.0; count]);
        let mut any = false;
        for t in 0..count {
            let (sum, n) = eta[k][t];
            if n == 0.0 {
                continue;
            }
            let delta = l.base.delta[t];
            let tbar = -1.0 / (delta + sum / n);
            p[t] = 2.0 * tbar + delta * tbar * tbar;
            q[t] = tbar * tbar;
            any = true;
        }
        if any {
            rungs(
                gpu,
                *class,
                counts,
                point,
                &[(direction, 1.0)],
                (batch, s_u),
                Some((&p, &q, (0.0, 0.0))),
                bars,
                (&mut *lambda, frozen),
                host,
                scratch,
            )?;
        }
    }
    Ok(report)
}

/// One partner's score on an empty perturber the direction and it both
/// populate (the module's "Empty perturbers", Partners).
#[derive(Clone, Copy)]
pub(super) struct Score {
    /// ρ_τ at unit populations.
    pub(super) rho: f64,
    /// ρ_τ weighted by the perturber's share of the pair's Hessian over S.
    pub(super) weighted: f64,
    /// The pair's mean η, ½ (η_u + η_v).
    pub(super) eta: f64,
    /// The partner's own η_v = H^vv / N^vv.
    pub(super) eta_v: f64,
}

/// Partner `v`'s score against `direction` over the finished classes'
/// `lines` at `point` (the module's "Empty perturbers", Partners): its
/// second tables and (u + v)'s, by six zero-multiplier passes of each class
/// along each, and per class and perturber its [`Score`] where both
/// populate it, `None` elsewhere; `None` for a partner that does not move
/// the walk's inputs. `n_u` and `h_u` are the direction's second tables and
/// `scale` its population scale.
#[allow(
    clippy::too_many_arguments,
    reason = "the walk's point, the pair and the direction's tables, and the reverse's"
)]
#[allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "the tables and the scores, a double a perturber, as the reverse's own finish"
)]
#[allow(
    clippy::type_complexity,
    reason = "the direction's tables and its population scale, as the walk reads them"
)]
#[track_caller]
pub(super) fn partner_scores<
    D: DeviceSlice<f64>,
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
>(
    gpu: &GpuResources,
    counts: &Counts,
    point: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    (direction, v): (
        (&MoBlocks<D>, &EnergyInputs<'_>),
        (&MoBlocks<D>, &EnergyInputs<'_>),
    ),
    batch: Batch,
    (lines, n_u, h_u, scale): (&[(Class, Line)], &[Vec<f64>], &[Vec<f64>], f64),
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Option<Vec<Vec<Option<Score>>>>> {
    let Some(s_u) = lines.first().map(|(_, l)| l.step) else {
        return Ok(None);
    };
    let populated = |k: usize, t: usize, n: &[Vec<f64>], scale: f64| {
        lines[k].1.guarded(t) && n[k][t] > POPULATED * scale
    };
    // Its second tables and (u + v)'s, by zero-multiplier passes; N^uv =
    // (N^(u+v)(u+v) − N^uu − N^vv) / 2, H^uv likewise.
    let s_v = {
        let (_, mut work) = split_at_mut(scratch, 0);
        line_step(gpu, point, v, false, host, &mut work)?
    };
    let Some(s_v) = s_v else { return Ok(None) };
    let s_uv = s_u.min(s_v) / 2.0;
    let mut n_v = Vec::with_capacity(lines.len());
    let mut h_v = Vec::with_capacity(lines.len());
    let mut n_x = Vec::with_capacity(lines.len());
    let mut h_x = Vec::with_capacity(lines.len());
    for (class, l) in lines {
        for (along, s, n, h) in [
            (&[(v, 1.0)][..], s_v, &mut n_v, &mut h_v),
            (&[(direction, 1.0), (v, 1.0)][..], s_uv, &mut n_x, &mut h_x),
        ] {
            let rungs = rungs(
                gpu,
                *class,
                counts,
                point,
                along,
                (batch, s),
                None,
                bars,
                (&mut *lambda, frozen),
                host,
                scratch,
            )?;
            let line = Line {
                base: Report {
                    norm: l.base.norm.clone(),
                    h: l.base.h.clone(),
                    delta: l.base.delta.clone(),
                    eta: l.base.eta,
                },
                rungs,
                step: s,
            };
            let (nn, hh) = line.second();
            n.push(nn);
            h.push(hh);
        }
    }
    let scale_v = population_scale(lines, &n_v, s_v);
    let pair = |k: usize, t: usize| Pair {
        nuu: n_u[k][t],
        huu: h_u[k][t],
        nvv: n_v[k][t],
        hvv: h_v[k][t],
        nuv: 0.5 * (n_x[k][t] - n_u[k][t] - n_v[k][t]),
        huv: 0.5 * (h_x[k][t] - h_u[k][t] - h_v[k][t]),
    };
    let both = |k: usize, t: usize| populated(k, t, n_u, scale) && populated(k, t, &n_v, scale_v);
    // S: the largest share √|N^uu N^vv| / |Δ + η| over every finished
    // perturber, η its own, or an empty one's mean.
    let mut share_scale = 0.0_f64;
    for (k, (_, l)) in lines.iter().enumerate() {
        for t in 0..l.base.norm.len() {
            let p = pair(k, t);
            let eta = if !l.guarded(t) {
                l.eta(t)
            } else if both(k, t) {
                0.5 * (p.huu / p.nuu + p.hvv / p.nvv)
            } else {
                continue;
            };
            share_scale =
                share_scale.max((p.nuu * p.nvv).abs().sqrt() / (l.base.delta[t] + eta).abs());
        }
    }
    let scores = lines
        .iter()
        .enumerate()
        .map(|(k, (_, l))| {
            (0..l.base.norm.len())
                .map(|t| {
                    if !both(k, t) {
                        return None;
                    }
                    let p = pair(k, t);
                    let delta = l.base.delta[t];
                    let mean = 0.5 * (p.huu / p.nuu + p.hvv / p.nvv);
                    let rho = p.defect(delta);
                    Some(Score {
                        rho,
                        weighted: rho * (p.nuu * p.nvv).sqrt() / (delta + mean).abs() / share_scale,
                        eta: mean,
                        eta_v: p.hvv / p.nvv,
                    })
                })
                .collect()
        })
        .collect();
    Ok(Some(scores))
}

/// The six shifted passes of `class`'s reverse at fixed multipliers along
/// the line Σ_i c_i ẋ_i of `along`'s directions `ẋ_i` and coefficients
/// `c_i`, at the step `s`: at the rung's share of `multipliers` (`(p, q,
/// (a, b))`, the bars at fixed multipliers differentiated by the exact
/// weights, onto `bars` and Λ), or at none (the reads alone). It returns
/// each rung's reads in [`LINE`]'s order, + then −.
#[allow(
    clippy::too_many_arguments,
    reason = "the reverse's, the line and the multipliers"
)]
#[allow(
    clippy::type_complexity,
    reason = "the multipliers as the fixed seed takes them"
)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "six reads and the rung's multipliers, a double a perturber, as the reverse's own finish"
)]
#[track_caller]
pub(super) fn rungs<D: DeviceSlice<f64>, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    along: &[((&MoBlocks<D>, &EnergyInputs<'_>), f64)],
    (batch, s): (Batch, f64),
    multipliers: Option<(&[f64], &[f64], (f64, f64))>,
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<Vec<Report>> {
    let lens = shifted_lens(counts);
    let shifted_len: usize = lens.iter().sum();
    let (mut held, mut work) = split_at_mut(scratch, shifted_len);
    let mut out = Vec::with_capacity(2 * LINE.len());
    for (k, w) in LINE {
        for sign in [1.0, -1.0] {
            let t = sign * k * s;
            let c = sign * w / (2.0 * k * s);
            let scaled = |x: &[f64]| -> Vec<f64> { x.iter().map(|x| c * x).collect() };
            let (p, q, eta) = multipliers.map_or_else(
                || (Vec::new(), Vec::new(), (0.0, 0.0)),
                |(p, q, (a, b))| (scaled(p), scaled(q), (c * a, c * b)),
            );
            let seed = Seed::Fixed {
                p: &p,
                q: &q,
                r: &[],
                eta,
            };
            let e_core = moved(inputs.e_core, along, t, |d| d.e_core);
            let e_virt = moved(inputs.e_virt, along, t, |d| d.e_virt);
            let shifted = scope!(trace, "rung shift");
            let (at_inputs, at_blocks) = shift(
                gpu,
                &lens,
                (blocks, inputs),
                along,
                t,
                &mut held,
                (&e_core, &e_virt),
            )?;
            drop(shifted);
            let _walk = scope!(trace, "rung walk");
            out.push(fixed(
                gpu,
                class,
                counts,
                &at_blocks,
                &at_inputs,
                batch,
                seed,
                bars,
                (&mut *lambda, frozen),
                host,
                &mut work,
            )?);
        }
    }
    Ok(out)
}

/// [`class_energy_hvp`] but the empty perturbers' ray's limit: the
/// module's two terms with every empty perturber at zero multipliers, and
/// the class's line (its reads, for the empty perturbers), none for Sijrs,
/// a class not walked, or a direction that moves nothing. Its errors are
/// [`class_energy_hvp`]'s.
#[allow(clippy::too_many_arguments, reason = "class_energy_hvp's")]
#[allow(
    clippy::disallowed_macros,
    reason = "the multipliers and the reads' tangents, a double a perturber, as the reverse's own finish"
)]
#[track_caller]
fn class_hvp<D: DeviceSlice<f64>, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    direction: (&MoBlocks<D>, &EnergyInputs<'_>),
    batch: Batch,
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<(ClassEnergy, Option<Line>, Option<Rounding>)> {
    if !walked(class, counts) {
        return Ok((ClassEnergy::none(), None, None));
    }
    let shifted_len: usize = shifted_lens(counts).iter().sum();
    let host_len = host.as_ref().map_or(0, |h| h.len());
    if scratch.len() < shifted_len + 8 || host_len < 8 {
        return Err(Error::config(format!(
            "nevpt2 {class:?} Hessian-vector product: its scratch is {} doubles and its host end \
             {host_len}, under the {} and 8 it takes before the reverse's",
            scratch.len(),
            shifted_len + 8
        )));
    }
    let (dot_blocks, dot_inputs) = direction;
    let sijrs = class == Class::Sijrs;
    let step = {
        let (_, mut work) = split_at_mut(scratch, shifted_len);
        line_step(
            gpu,
            (blocks, inputs),
            (dot_blocks, dot_inputs),
            sijrs,
            host,
            &mut work,
        )?
    };
    if sijrs {
        let (mut held, mut work) = split_at_mut(scratch, shifted_len);
        let energy = sijrs_hvp(
            gpu,
            counts,
            (blocks, inputs),
            (dot_blocks, dot_inputs),
            (batch, step),
            bars,
            (lambda, frozen),
            host,
            (&mut held, &mut work),
        )?;
        return Ok((energy, None, None));
    }

    // The base point's reads, at zero multipliers.
    let none = Seed::Fixed {
        p: &[],
        q: &[],
        r: &[],
        eta: (0.0, 0.0),
    };
    let base = {
        let (_, mut work) = split_at_mut(scratch, shifted_len);
        fixed(
            gpu,
            class,
            counts,
            blocks,
            inputs,
            batch,
            none,
            bars,
            (&mut *lambda, frozen),
            host,
            &mut work,
        )?
    };
    let m = Multipliers::at(&base);

    // The shifted passes: the bars at fixed (P, Q, a, b), and the reads'
    // derivatives, both by the exact weights.
    let count = base.norm.len();
    let mut dot = Report {
        norm: vec![0.0; count],
        h: vec![0.0; count],
        delta: vec![0.0; count],
        eta: base.eta.map(|_| (0.0, 0.0)),
    };
    let mut line = None;
    if let Some(s) = step {
        let reads = rungs(
            gpu,
            class,
            counts,
            (blocks, inputs),
            &[(direction, 1.0)],
            (batch, s),
            Some((&m.p, &m.q, m.eta)),
            bars,
            (&mut *lambda, frozen),
            host,
            scratch,
        )?;
        for ((k, w), pair) in LINE.iter().zip(reads.chunks(2)) {
            for (sign, read) in [1.0, -1.0].iter().zip(pair) {
                let t = sign * k * s;
                let c = sign * w / (2.0 * k * s);
                if read.norm.len() != count || read.eta.is_some() != base.eta.is_some() {
                    return Err(Error::numerical(format!(
                        "nevpt2 {class:?} Hessian-vector product: the walk at the rung {t:e} \
                         read {} perturbers{} where the base point read {count}{}",
                        read.norm.len(),
                        if read.eta.is_some() {
                            " as one function"
                        } else {
                            ""
                        },
                        if base.eta.is_some() {
                            " as one function"
                        } else {
                            ""
                        },
                    )));
                }
                for (to, from) in [
                    (&mut dot.norm, &read.norm),
                    (&mut dot.h, &read.h),
                    (&mut dot.delta, &read.delta),
                ] {
                    for (d, x) in to.iter_mut().zip(from) {
                        *d += c * x;
                    }
                }
                if let (Some(d), Some(x)) = (dot.eta.as_mut(), read.eta) {
                    d.0 += c * x.0;
                    d.1 += c * x.1;
                }
            }
        }
        line = Some(reads);
    }

    // The multipliers' tangent at the base point, R's included.
    let tangent = m.tangent(&base, &dot);
    let seed = Seed::Fixed {
        p: &tangent.p,
        q: &tangent.q,
        r: &tangent.r,
        eta: tangent.eta,
    };
    {
        let (_, mut work) = split_at_mut(scratch, shifted_len);
        fixed(
            gpu,
            class,
            counts,
            blocks,
            inputs,
            batch,
            seed,
            bars,
            (&mut *lambda, frozen),
            host,
            &mut work,
        )?;
    }
    let rounding = Rounding::largest(class, &base);
    let line = line
        .zip(step)
        .map(|(rungs, step)| Line { base, rungs, step });
    Ok((m.energy, line, rounding))
}

/// [`class_energy_hvp`] of Sijrs (the module's "Sijrs"): the six shifted
/// passes of its reverse along Ḃ at fixed ε at the step `step`, none when
/// the direction moves no B, then its bars' tangent along ε̇, analytic,
/// which gives its norm and energy. The shifted inputs go into `held`.
#[allow(
    clippy::too_many_arguments,
    reason = "class_energy_hvp's, the step and the shifted inputs"
)]
#[track_caller]
fn sijrs_hvp<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    counts: &Counts,
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    (dot_blocks, dot_inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    (batch, step): (Batch, Option<f64>),
    bars: &mut EnergyBars<'_>,
    (lambda, frozen): (&mut impl DeviceSliceMut<f64>, usize),
    host: &mut Option<H>,
    (held, work): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>),
) -> Result<ClassEnergy> {
    let lens = shifted_lens(counts);
    if let Some(s) = step {
        for (k, w) in LINE {
            for sign in [1.0, -1.0] {
                let t = sign * k * s;
                let (at_inputs, at_blocks) = shift(
                    gpu,
                    &lens,
                    (blocks, inputs),
                    &[((dot_blocks, dot_inputs), 1.0)],
                    t,
                    held,
                    (inputs.e_core, inputs.e_virt),
                )?;
                let seed = Seed::Own {
                    weight: sign * w / (2.0 * k * s),
                    a: &[],
                };
                reverse(
                    gpu,
                    Class::Sijrs,
                    counts,
                    &at_blocks,
                    &at_inputs,
                    batch,
                    seed,
                    bars,
                    (&mut *lambda, frozen),
                    host,
                    work,
                )?;
            }
        }
    }
    sijrs_along(
        gpu,
        counts,
        blocks,
        inputs,
        batch,
        (dot_inputs.e_core, dot_inputs.e_virt),
        bars,
        (lambda, frozen),
        host,
        work,
    )
}

/// The finish's multipliers at one point, in the amplitudes' order, a
/// one-function class's block coefficients (a, b), and the class's energy
/// there.
struct Multipliers {
    p: Vec<f64>,
    q: Vec<f64>,
    r: Vec<f64>,
    eta: (f64, f64),
    energy: ClassEnergy,
}

impl Multipliers {
    /// The finish's at what `base` read (the module's "The two terms"):
    /// zero on a guarded perturber.
    #[allow(
        clippy::disallowed_macros,
        reason = "the multipliers and the reads' tangents, a double a perturber, as the reverse's own finish"
    )]
    fn at(base: &Report) -> Multipliers {
        let count = base.norm.len();
        let mut m = Multipliers {
            p: vec![0.0; count],
            q: vec![0.0; count],
            r: vec![0.0; count],
            eta: (0.0, 0.0),
            energy: ClassEnergy {
                norm: base.norm.iter().sum(),
                energy: 0.0,
                amplitudes: vec![0.0; count],
            },
        };
        if let Some((xy, s)) = base.eta {
            let eta = xy / s;
            let mut eta_bar = 0.0;
            for t in 0..count {
                let (n, c) = (base.norm[t], -1.0 / (base.delta[t] + eta));
                m.p[t] = c;
                m.r[t] = n * c * c;
                eta_bar += m.r[t];
                m.energy.energy += n * c;
                m.energy.amplitudes[t] = c;
            }
            let a = eta_bar / s;
            m.eta = (a, -2.0 * eta * a);
            return m;
        }
        for t in 0..count {
            let (n, h, delta) = (base.norm[t], base.h[t], base.delta[t]);
            if n.abs() <= NUMERICAL_ZERO {
                continue;
            }
            let d = n * delta + h;
            m.p[t] = -2.0 * n / d + n * n * delta / (d * d);
            m.q[t] = n * n / (d * d);
            m.r[t] = n * n * n / (d * d);
            m.energy.energy -= n * n / d;
            m.energy.amplitudes[t] = -n / d;
        }
        m
    }

    /// The multipliers' tangent at the reads `base` along the reads'
    /// derivatives `dot`: the finish's 3 × 3 Hessian times (Ṅ, Ḣ, Δ̇), or
    /// a one-function class's through η (the module's "The two terms").
    #[allow(
        clippy::disallowed_macros,
        reason = "the multipliers and the reads' tangents, a double a perturber, as the reverse's own finish"
    )]
    fn tangent(&self, base: &Report, dot: &Report) -> Tangent {
        let count = base.norm.len();
        let mut out = Tangent {
            p: vec![0.0; count],
            q: vec![0.0; count],
            r: vec![0.0; count],
            eta: (0.0, 0.0),
        };
        if let (Some((xy, s)), Some((xy_dot, s_dot))) = (base.eta, dot.eta) {
            let eta = xy / s;
            let eta_dot = (xy_dot - eta * s_dot) / s;
            let mut eta_bar_dot = 0.0;
            for t in 0..count {
                let (n, c) = (base.norm[t], self.p[t]);
                let c_dot = c * c * (dot.delta[t] + eta_dot);
                out.p[t] = c_dot;
                out.r[t] = dot.norm[t] * c * c + 2.0 * n * c * c_dot;
                eta_bar_dot += out.r[t];
            }
            let eta_bar = self.eta.0 * s;
            let a_dot = eta_bar_dot / s - eta_bar * s_dot / (s * s);
            out.eta = (a_dot, -2.0 * (eta_dot * self.eta.0 + eta * a_dot));
            return out;
        }
        for t in 0..count {
            let (n, h, delta) = (base.norm[t], base.h[t], base.delta[t]);
            if n.abs() <= NUMERICAL_ZERO {
                continue;
            }
            let d = n * delta + h;
            let (d2, d3) = (d * d, d * d * d);
            let e_nn = -2.0 / d + 4.0 * n * delta / d2 - 2.0 * n * n * delta * delta / d3;
            let e_nh = 2.0 * n / d2 - 2.0 * n * n * delta / d3;
            let e_nd = 3.0 * n * n / d2 - 2.0 * n * n * n * delta / d3;
            let e_hh = -2.0 * n * n / d3;
            let e_hd = -2.0 * n * n * n / d3;
            let e_dd = -2.0 * n * n * n * n / d3;
            let (n_dot, h_dot, d_dot) = (dot.norm[t], dot.h[t], dot.delta[t]);
            out.p[t] = e_nn * n_dot + e_nh * h_dot + e_nd * d_dot;
            out.q[t] = e_nh * n_dot + e_hh * h_dot + e_hd * d_dot;
            out.r[t] = e_nd * n_dot + e_hd * h_dot + e_dd * d_dot;
        }
        out
    }
}

/// The multipliers' tangent, as [`Multipliers`]' fields.
struct Tangent {
    p: Vec<f64>,
    q: Vec<f64>,
    r: Vec<f64>,
    eta: (f64, f64),
}

/// B_aa, B_ca, B_va and B_cv whole (B_vc is B_cv's swap).
fn whole_blocks(b: &MoBlocks<impl DeviceSlice<f64>>) -> [Part<'_, f64>; 4] {
    [&b.aa, &b.ca, &b.va, &b.cv].map(|x| part(x, 0, x.len()))
}

/// `x + Σ_i t c_i ẋ_i` on the host, `ẋ_i` each of `along`'s directions'
/// field `of`, in `along`'s order.
pub(super) fn moved<D: DeviceSlice<f64>>(
    x: &[f64],
    along: &[((&MoBlocks<D>, &EnergyInputs<'_>), f64)],
    t: f64,
    of: impl for<'a> Fn(&'a EnergyInputs<'_>) -> &'a [f64],
) -> Vec<f64> {
    let mut out = x.to_vec();
    for &((_, d), c) in along {
        for (a, b) in out.iter_mut().zip(of(d)) {
            *a += c * t * b;
        }
    }
    out
}

/// The fields [`shift`] moves, in its order: [`EnergyInputs`]' on the
/// device but δ, then the five B blocks whole.
fn fields<'a>(b: &'a MoBlocks<impl DeviceSlice<f64>>, i: &EnergyInputs<'a>) -> [Part<'a, f64>; 15] {
    [
        i.h1e,
        i.h2e,
        i.h1e_v_sr,
        i.h1e_v_si,
        i.h1e_v_sir,
        i.dm1,
        i.dm2,
        i.dm3,
        i.f3ca,
        i.f3ac,
        part(&b.aa, 0, b.aa.len()),
        part(&b.ca, 0, b.ca.len()),
        part(&b.va, 0, b.va.len()),
        part(&b.cv, 0, b.cv.len()),
        part(&b.vc, 0, b.vc.len()),
    ]
}

/// The inputs and blocks moved by `t` along the line Σ_i c_i ẋ_i of
/// `along`'s directions and coefficients, into `held` (laid as `lens`,
/// each field at its whole length, the input's own length used), with the
/// moved orbital energies `e`; δ is the inputs'.
#[allow(
    clippy::type_complexity,
    reason = "the moved inputs and the moved blocks, as the reverse takes them"
)]
#[track_caller]
pub(super) fn shift<'h, 'i, D: DeviceSlice<f64>>(
    gpu: &GpuResources,
    lens: &[usize; 15],
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'i>),
    along: &[((&MoBlocks<D>, &EnergyInputs<'_>), f64)],
    t: f64,
    held: &'h mut PartMut<'_, f64>,
    (e_core, e_virt): (&'h [f64], &'h [f64]),
) -> Result<(EnergyInputs<'h>, MoBlocks<Part<'h, f64>>)>
where
    'i: 'h,
{
    let from = fields(blocks, inputs);
    let dots: Vec<([Part<'_, f64>; 15], f64)> =
        along.iter().map(|&((b, i), c)| (fields(b, i), c)).collect();
    let mut at = 0;
    let mut runs = [(0, 0); 15];
    for (k, x) in from.iter().enumerate() {
        let len = x.len().min(lens[k]);
        runs[k] = (at, len);
        if len > 0 {
            let mut to = part_mut(held, at, len);
            let whole = Block::whole(&[len]);
            permute(gpu, 1.0, (x, &whole), 0.0, (&mut to, &whole))?;
            for (d, c) in &dots {
                permute(gpu, c * t, (&d[k], &whole), 1.0, (&mut to, &whole))?;
            }
        }
        at += lens[k];
    }
    let held: &'h PartMut<'_, f64> = held;
    let get = |k: usize| part(held, runs[k].0, runs[k].1);
    Ok((
        EnergyInputs {
            h1e: get(0),
            h2e: get(1),
            h1e_v_sr: get(2),
            h1e_v_si: get(3),
            h1e_v_sir: get(4),
            dm1: get(5),
            dm2: get(6),
            dm3: get(7),
            f3ca: get(8),
            f3ac: get(9),
            delta: inputs.delta,
            e_core,
            e_virt,
        },
        MoBlocks {
            aa: get(10),
            ca: get(11),
            va: get(12),
            cv: get(13),
            vc: get(14),
        },
    ))
}

/// The step the line is taken at (the module's "Exact by degree"): the
/// power of two nearest a 64th of the smallest ‖x‖ / ‖ẋ‖ over the groups
/// the direction moves, B's alone when `b_only`, or none when it moves
/// none of them. Its squares are summed on the device into `work`'s head
/// and read through the host end.
#[track_caller]
pub(super) fn line_step<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    point: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    along: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    b_only: bool,
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Result<Option<f64>> {
    let pairs = group_squares(gpu, point, along, host, work)?;
    Ok(nearest(
        &pairs[..if b_only { 1 } else { pairs.len() }],
        64.0,
    ))
}

/// The step PC's class metrics S and K are differenced at, by their central
/// polarization (`pc_hvp`'s "Exact by degree"): the power of two nearest
/// the smallest ‖x‖ / ‖ẋ‖ over the integrals and the RDMs the direction
/// moves, which they read, or none when it moves neither.
#[track_caller]
pub(super) fn metric_step<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    point: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    along: (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Result<Option<f64>> {
    let pairs = group_squares(gpu, point, along, host, work)?;
    Ok(nearest(&pairs[1..3], 1.0))
}

/// The power of two nearest a `divisor`-th of the smallest ‖x‖ / ‖ẋ‖ over
/// `pairs`' (Σ x², Σ ẋ²), those ẋ moves; none when it moves none.
fn nearest(pairs: &[(f64, f64)], divisor: f64) -> Option<f64> {
    let ratio = pairs
        .iter()
        .filter(|(_, d)| *d > 0.0)
        .map(|&(x, d)| {
            let x = if x > 0.0 { x } else { 1.0 };
            (x / d).sqrt()
        })
        .fold(f64::INFINITY, f64::min);
    ratio
        .is_finite()
        .then(|| (ratio / divisor).log2().round().exp2())
}

/// Per group (B, the integrals, the RDMs, the orbital energies), the point's
/// Σ x² and the direction's Σ ẋ², summed on the device into `work`'s head
/// and read through the host end.
#[track_caller]
fn group_squares<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (blocks, inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    (dot_blocks, dot_inputs): (&MoBlocks<impl DeviceSlice<f64>>, &EnergyInputs<'_>),
    host: &mut Option<H>,
    work: &mut PartMut<'_, f64>,
) -> Result<[(f64, f64); 4]> {
    let (mut acc, _) = split_at_mut(work, 6);
    gpu.stream().zero(&mut acc)?;
    // [v][g]: v = 0 the point, 1 the direction; g = 0 B, 1 the integrals,
    // 2 the RDMs.
    let (bx, bd) = (whole_blocks(blocks), whole_blocks(dot_blocks));
    let (i, d) = (inputs, dot_inputs);
    let groups: [[&[Part<'_, f64>]; 3]; 2] = [
        [
            &bx,
            &[i.h1e, i.h2e, i.h1e_v_sr, i.h1e_v_si, i.h1e_v_sir],
            &[i.dm1, i.dm2, i.dm3, i.f3ca, i.f3ac],
        ],
        [
            &bd,
            &[d.h1e, d.h2e, d.h1e_v_sr, d.h1e_v_si, d.h1e_v_sir],
            &[d.dm1, d.dm2, d.dm3, d.f3ca, d.f3ac],
        ],
    ];
    for (v, gs) in groups.iter().enumerate() {
        for (g, xs) in gs.iter().enumerate() {
            for x in xs.iter().filter(|x| x.len() > 0) {
                let k = i32::try_from(x.len()).map_err(|_| {
                    Error::config(format!(
                        "nevpt2 SC Hessian-vector product: an input of {} is past the BLAS's \
                         32-bit dispatch",
                        x.len()
                    ))
                })?;
                let mut to = part_mut(&mut acc, 3 * v + g, 1);
                gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, x, 1, x, k, 1.0, &mut to, 1)?;
            }
        }
    }
    let end = crate::home(host, "nevpt2 SC Hessian-vector product's");
    let end = turn_read!(gpu.stream().download(end, &part(&acc, 0, 6))?)?;
    let mut sq = [0.0; 8];
    sq[..6].copy_from_slice(&end[..6]);
    *host = Some(end);
    let host_sq = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>();
    sq[6] = host_sq(inputs.e_core) + host_sq(inputs.e_virt);
    sq[7] = host_sq(dot_inputs.e_core) + host_sq(dot_inputs.e_virt);
    Ok([
        (sq[0], sq[3]),
        (sq[1], sq[4]),
        (sq[2], sq[5]),
        (sq[6], sq[7]),
    ])
}

#[cfg(test)]
mod tests {
    use super::Pair;

    /// The tables of (u, k u): N and H scale by k² along k u and by k
    /// across the pair.
    fn proportional(nuu: f64, huu: f64, k: f64) -> Pair {
        Pair {
            nuu,
            huu,
            nvv: k * k * nuu,
            hvv: k * k * huu,
            nuv: k * nuu,
            huv: k * huu,
        }
    }

    /// ρ_τ is zero on a proportional pair (u, 2u) and positive on a
    /// generic one (the module's "Empty perturbers", Partners).
    #[test]
    fn the_partner_score_is_zero_on_a_proportional_pair_and_positive_on_a_generic_one() {
        let delta = 0.75;
        assert_eq!(proportional(0.5, -0.125, 2.0).defect(delta), 0.0);
        let rounded = proportional(0.37, 0.051, 2.0).defect(delta);
        assert!(rounded <= 4.0 * f64::EPSILON, "{rounded:e}");
        let generic = Pair {
            nuu: 0.5,
            huu: -0.125,
            nvv: 0.3,
            hvv: 0.2,
            nuv: 0.1,
            huv: 0.05,
        };
        let rho = generic.defect(delta);
        assert!(rho > 0.1, "{rho:e}");
    }
}
