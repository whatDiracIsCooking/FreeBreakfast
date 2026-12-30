//! Computes the second line tangent of the gradient's adjoint, forward
//! over forward over the reverse pass (`docs/nevpt2_cubic.md`, "The second
//! line tangent").
//!
//! It is, along a line I + s d of the functional's inputs, the second
//! derivative at s = 0 of E_corr + Φ's adjoint at fixed multipliers z^c
//! and of the orbital source term, one order past
//! [`super::hessian_product`], for the cubic's N‴ by polarization.
//! [`sc_cubic_product`] is SC's, over [`sc_cubic_product_scratch`]'s
//! scratch, and [`pc_cubic_product`] PC's, over
//! [`pc_cubic_product_scratch`]'s and [`pc_cubic_product_pool`]'s;
//! [`qd_sc_cubic_product`] and [`qd_pc_cubic_product`] a QD state's.
//!
//! # The line on the bars
//!
//! The adjoint is Jᵀ Ē, Ē the class walk's bars on the builders' outputs
//! and J their Jacobian, so along a straight line e of (h, B, c) its second
//! derivative is J̈ᵀ Ē + 2 J̇ᵀ Ė + Jᵀ Ë (eq. `line`). All three are the second
//! derivative at 0 of one function,
//!
//! ```text
//! g(t) = J(I + t e)ᵀ (Ē + t Ė + ½ t² Ë)
//! ```
//!
//! [`sc_adjoint`]'s reverse pass at the shifted inputs seeded with the bars'
//! Taylor line in the walk's place. Ė is the walk's second order
//! ([`class_energies_hvp_partnered`]) and Ë [`class_energy_second`] of every
//! class along [`builders_tangent`]'s and [`builders_second`]'s outputs, the
//! class multipliers differentiated analytically there. At fixed bars J is a
//! polynomial of degree at most four along the line (the builders' outputs
//! are of degree five, [`builders_second`]), so g is of degree six and the
//! even stencil
//!
//! ```text
//! Σ_k w_k [g(k t) + g(−k t) − 2 g(0)] / (k t)²,   k = 1, 2, 3,   w = (3/2, −3/5, 1/10)
//! ```
//!
//! exact through degree seven, is its second derivative exactly, not a
//! difference: the step is chosen for rounding alone, the power of two
//! nearest an eighth of the smallest of ‖h‖ / ‖ḣ‖, ‖B‖ / ‖Ḃ‖ and 1 / ‖u‖.
//! Seven reverse passes, the centre's at Ē. The walk's bars on B's blocks
//! reach Λ by a constant map, so their second derivative is Ë's alone,
//! which [`class_energy_second`] adds onto Λ̈ before the passes.
//!
//! **Φ's share** at fixed z^c is a cubic along the same line, Φ reading no
//! h, so the same stencil over [`zc::adjoint`] at the shifted (B, c) is its
//! second derivative exactly, each rung at z scaled by its weight, since
//! Φ's adjoint is linear in z; h̄^Φ = z does not move.
//!
//! # On the sphere
//!
//! The product is the Rayleigh-normalized functional F(h, B, c) =
//! (E_corr + Φ)(h, B, c / |c|)'s, as [`sc_hessian_product`](super::hessian_product::sc_hessian_product)'s, at the unit
//! `vector` along d = (ḣ, Ḃ, ċ) with ċ raw: the inputs run along the curve
//! (h + s ḣ, B + s Ḃ, ĉ(s)), ĉ = (c + s ċ) / |c + s ċ|, whose CI tangents at
//! 0 are u = ċ − α c and ĉ″ = −2 α u − |u|² c, α = c·ċ. So the raw
//! adjoint's second derivative along the curve is the line's above along
//! e = (ḣ, Ḃ, u) plus the raw first tangent along (0, 0, ĉ″), which
//! [`adjoint_tangent`] and [`phi_tangent`] take beside e's. h̄, Λ and the
//! source term are of degree 0 in c and read the curve's; F's c-gradient
//! P(ĉ) y(ĉ) / |c + s ċ| at second order is
//!
//! ```text
//! Ÿ = ỹ″ − 2 α ẏ + (2 α² − |u|²) y + k_u u + k_c c
//! k_u = 4 α (c·y) − 2 (u·y) − 2 (c·ẏ)
//! k_c = (3 |u|² − 2 α²) (c·y) + 4 α (u·y) + 2 α (c·ẏ) − 2 (u·ẏ) − c·ỹ″
//! ```
//!
//! y, ẏ and ỹ″ the raw y^corr + y^c and its first and second derivatives
//! along the curve, the Hessian's sphere terms one order up.
//!
//! # X and A
//!
//! The orbital source term X = 2 h h̄ + 2 Σ_L B^L Λ_L at the summed adjoint
//! has the second derivative
//!
//! ```text
//! Ẍ = 2 h ḧ̄ + 2 Σ_L B^L Λ̈_L + 4 ḣ ḣ̄ + 4 Σ_L Ḃ^L Λ̇_L,    Ä = Ẍ − Ẍᵀ
//! ```
//!
//! along the straight (h, B) of the line, which is [`source_tangent`] at
//! the first tangents doubled in the adjoint's place.
//!
//! # A QD state
//!
//! [`qd_sc_cubic_product`] is SC-QD's, of E\[W\] + Φ^SA at the weights
//! and any symmetric W, over [`qd_sc_cubic_product_scratch`]'s scratch,
//! along a straight line of the raw inputs (h, B, {c_r}): no generator and
//! no exponential, the root set's jets being the cubic's rotation terms'
//! (`docs/nevpt2_cubic.md`, eqs. nabc and rot3). The body is SC's line
//! for line over the QD pieces: [`qd_adjoint_tangent`] at the pair walks
//! with Ē, Ė and each ordered pair's transition bars of each kept as the
//! walks hand them over, Ë by [`sc_effective_hamiltonian_second`] along
//! [`qd_builders_tangent`]'s and [`qd_builders_second`]'s outputs, and the
//! seven passes [`qd_adjoint::qd_adjoint`]'s reverse at the shifted inputs
//! seeded with the bars' Taylor line, every pair's transition bars handed
//! over at it. Φ^SA's share is the same stencil over [`zc::adjoint`] at the
//! weights and every root, and its first tangent, which Ẍ reads, the odd
//! five-point stencil, exact on Φ^SA's cubic adjoint. The roots are
//! orthonormal within 1e-10. The call reports the pair walk's
//! [`QdEmptyReport`] along the line and the bars' second tangent's
//! [`QdSecondEmpty`].
//!
//! **The weight slot** is the line's fourth entry ẇ, summing to 0, as
//! [`qd_sc_hessian_product`](super::hessian_product::qd_sc_hessian_product)
//! takes a direction's: the line is (h + s ḣ, B + s Ḃ, c + s ċ, w + s ẇ), so
//! γ_SA moves in the builders' first and second tangents, whose Ė and Ë
//! run back as any line's, and every pass and Φ^SA's stencils run at the
//! weights at their rung, the step under an eighth of min_r w_r / |ẇ_r|
//! too. Beside the product the call returns **p̈**, the second line tangent
//! of
//!
//! ```text
//! p_r = ⟨γ̄_SA + 𝒲, γ_r⟩
//! ```
//!
//! by the same even stencil over each pass's ⟨γ̄_SA, γ_r⟩ and ⟨𝒲, γ_r⟩ at
//! its rung, 𝒲 = ∂Φ/∂γ_SA [`zc::adjoint`]'s and γ_r the pass's own. With
//! no ẇ, or ẇ = 0, it is the fixed-weight line bitwise.
//!
//! # PC-QD
//!
//! [`qd_pc_cubic_product`] is SC-QD's pair walk for pair walk, as
//! [`qd_pc_hessian_product`](super::hessian_product::qd_pc_hessian_product)
//! is [`qd_sc_hessian_product`](super::hessian_product::qd_sc_hessian_product)'s,
//! over [`qd_pc_cubic_product_scratch`]'s scratch and
//! [`qd_pc_cubic_product_pool`]'s slabs: the walk backwards each ket's
//! classes with a solve with its bras at the caller's floor, each report on
//! the pool and its S, K and S₁ and its bras' transition metrics kept; Ė
//! by [`pc_effective_hamiltonian_hvp`] over those base walks, the line's
//! Schur lifts on every model state taken first; and Ë by
//! [`pc_effective_hamiltonian_second`] over them, the kept span's rotation
//! taken. The passes, Φ^SA's share, the weight slot and X and A are
//! SC-QD's. The cubic takes no partners, so a block the line's own lifts
//! refuse is refused
//! (`docs/nevpt2_cubic.md`, "Where there is no cubic"), before the line's
//! second-order walk.
//!
//! **Which lifts a refusal reads.** The page's Schur-lift refusal is the
//! Hessian's, which stands: a step reads it from
//! [`qd_pc_hessian_product`](super::hessian_product::qd_pc_hessian_product)'s
//! lifts along its generator u, never from this product's. The lifts here
//! are the raw line's, the path the stencil walks, and guard that walk
//! alone. The two share a path where every ċ_r is off the roots' span; ċ's
//! part in the span turns and rescales the root set, which E\[W\] does
//! not see, yet it lifts the raw line's kets (0.08–0.30 at the water point
//! against 1e-15 along u).
//!
//! # Empty perturbers
//!
//! A cubic has no ray's limit: a coordinate that populates an empty
//! perturber is refused by its caller (`docs/nevpt2_cubic.md`, "Where there
//! is no cubic"). The product reports, as the Hessian's does, the walk's
//! [`EmptyReport`] along the line (each empty perturber's population, the
//! scale and each kept perturber's ρ_t) and each class's empty perturbers'
//! N̈ along it.
//!
//! # PC
//!
//! PC's is SC's walk for walk, as
//! [`pc_hessian_product`](super::hessian_product::pc_hessian_product) is
//! [`sc_hessian_product`](super::hessian_product::sc_hessian_product)'s:
//! the walk backwards at the caller's floor, each class with a solve
//! walked with its report on the pool and its S, K and S₁ kept; Ė by
//! [`class_energy_hvp_at`] over those base walks; and Ë by
//! [`pc_second::class_energy_second`] over them, the solve's second
//! tangent in SC's finish's place, both with the kept span's rotation
//! taken ([`Rotation::In`]). Sijrs, with no solve, is SC's throughout. The
//! passes, Φ's share, X and A and the sphere are SC's, the bars' Taylor
//! line being the class walks' alone. A class whose base walk is kept
//! below [`KEPT`](super::pc_lift::KEPT) of its metric's largest eigenvalue
//! has no second derivative and is refused right after that walk, as
//! [`pc_second::class_energy_second`] would refuse it later. It reports,
//! as the Hessian's product reports a direction, each class's Schur lift
//! along the line's CI part u, and PC has no empty perturbers.

use std::cell::RefCell;
use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::Parity;
use fb_ci::sigma::{Sigma, SigmaSpans};
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, OP_T, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_recipes::einsum::{Block, permute};

use super::adjoint::{Built, Field, Functional, Shape, cut, read, sc_adjoint, symmetrize};
use super::hessian_product::{
    adjoint_tangent, class_lifts, pc_hessian_product_pool, pc_qd_walk_back, pc_walks, phi_tangent,
    phi_tangent_scratch, product_len, qd_adjoint_tangent, qd_adjoint_tangent_scratch,
    qd_orthonormal, source_tangent, store_len,
};
use super::pc_adjoint::{
    Held, HeldPool, Pooled, class_couplings_walk_pooled, matrices_len,
    pc_effective_hamiltonian_adjoint_scratch,
};
use super::pc_hvp::{Rotation, class_energy_hvp_at};
use super::pc_lift::{LIFT_OVERLAP, Lift, kept_refusal};
use super::qd_adjoint::{self, Handoff, QdAdjoint, QdBuilt, off_diagonal};
use super::qd_hvp::{
    PcQdLifts, QdEmptyReport, pc_effective_hamiltonian_hvp, pc_effective_hamiltonian_hvp_scratch,
    pc_effective_hamiltonian_lifts, pc_effective_hamiltonian_lifts_scratch,
    sc_effective_hamiltonian_hvp_partnered, sc_effective_hamiltonian_hvp_scratch,
};
use super::qd_second::{
    QdSecondEmpty, pc_effective_hamiltonian_second, pc_effective_hamiltonian_second_scratch,
    sc_effective_hamiltonian_second, sc_effective_hamiltonian_second_scratch,
};
use super::sc::{ClassEnergies, ClassEnergy, EnergyInputs};
use super::sc_adjoint::{
    EnergyBars, class_energies_adjoint, class_energies_adjoint_scratch,
    sc_effective_hamiltonian_adjoint, sc_effective_hamiltonian_adjoint_scratch, transition_len,
};
use super::sc_hvp::{EmptyReport, class_energies_hvp_partnered, class_energies_hvp_scratch};
use super::sc_second::{class_energy_second, second_scratch};
use super::tangent::{
    builders_second, builders_tangent, qd_builders_second, qd_builders_tangent, qd_outputs_len,
};
use super::{pc, pc_adjoint, pc_second, sc_hvp, zc};
use crate::class::{Batch, Class};
use crate::integrals::{Counts, MoBlocks};

/// [`sc_cubic_product`]'s name in its errors.
const WHO: &str = "nevpt2::sc_cubic_product";

/// How far |c|² may sit from 1, [`sc_hessian_product`](super::hessian_product::sc_hessian_product)'s bound.
const UNIT: f64 = 1e-10;

/// The even stencil's weights, rung k = 1, 2, 3 (the module's "The line on
/// the bars").
const WEIGHTS: [f64; 3] = [1.5, -0.6, 0.1];

/// The walk's bars' fields in [`EnergyBars`]' order.
const WALK: [Field; 10] = [
    Field::H1e,
    Field::H2e,
    Field::Sr,
    Field::Si,
    Field::Sir,
    Field::Dm1,
    Field::Dm2,
    Field::Dm3,
    Field::F3ca,
    Field::F3ac,
];

/// What [`sc_cubic_product`] returns beside the product.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ScCubicProduct {
    /// SC's class energies at the point, as `sc_energy`'s.
    pub energies: ClassEnergies,
    /// Φ = ⟨z, f⟩ at the point.
    pub phi: f64,
    /// The walk's report of its empty perturbers along the line.
    pub report: EmptyReport,
    /// Per class in [`Class::ALL`]'s order, each empty perturber's index in
    /// the amplitudes' order with its N̈ along the line.
    pub empty: [Vec<(usize, f64)>; 8],
}

/// Each walk field's run in a set of the walk's bars, laid one after
/// another in [`WALK`]'s order.
fn runs(s: &Shape) -> [(usize, usize); 10] {
    let mut at = 0;
    WALK.map(|field| {
        let len = s.run(field).1;
        at += len;
        (at - len, len)
    })
}

/// The doubles of one set of the walk's bars.
fn walk_len(s: &Shape) -> usize {
    runs(s).iter().map(|r| r.1).sum()
}

/// The held head over `n_det` determinants: the two stacked directions
/// (the line and the curve's (0, 0, ĉ″)), the builders' value and two
/// sets of outputs, the bars and their tangent, the base adjoint and its
/// two first tangents, the three sets of the walk's bars, the shifted
/// point and a pass's adjoint, z's rung, a sink each for h̄^Φ and 𝒲, and a
/// dot.
fn held_len(f: &Functional, n_det: usize) -> usize {
    let (m2, a) = (f.n_mo() * f.n_mo(), f.counts.act);
    let set = m2 + f.counts.aux * m2 + n_det;
    7 * set
        + 3 * f.outputs_len()
        + 2 * f.arrays_len()
        + 3 * walk_len(&Shape::of(f))
        + 2 * m2
        + a * a
        + 1
}

/// The `(device, pinned, host work)` doubles of the line's scratch at `f`'s
/// shape over the sigma `sigma` lays out: the held head beside the most of
/// [`adjoint_tangent`]'s at the walks' `walks`, [`builders_tangent`]'s, the
/// bars' second tangent's `second`, [`sc_adjoint`]'s, [`zc::adjoint`]'s and
/// [`phi_tangent`]'s, which take the rest in turn; the host end the most of
/// theirs, and the host work [`zc::adjoint`]'s.
fn line_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    walks: (usize, usize),
    second: (usize, usize),
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let at = f.adjoint_tangent_scratch(n_det, walks)?;
    let tangent = f.tangent_scratch(n_det)?;
    let adjoint = f.adjoint_scratch(n_det)?;
    let zc = zc::adjoint_scratch(f, 1, sigma);
    let phi = phi_tangent_scratch(f, sigma);
    let device = [at.0, tangent.0, second.0, adjoint.0, zc.0, phi.0]
        .into_iter()
        .fold(0, usize::max);
    let pinned = [at.1, tangent.1, second.1, adjoint.1, zc.1, phi.1]
        .into_iter()
        .fold(0, usize::max);
    Ok((held_len(f, n_det) + device, pinned, zc.2.max(phi.2)))
}

/// Returns the `(device, pinned, host work)` doubles of scratch
/// [`sc_cubic_product`] takes at `f`'s shape over the sigma `sigma` lays
/// out, the walks at `batch`.
///
/// They are the held head beside the most of [`adjoint_tangent`]'s at SC's
/// walks, [`builders_tangent`]'s, every class's [`second_scratch`],
/// [`sc_adjoint`]'s, [`zc::adjoint`]'s and [`phi_tangent`]'s, which take
/// the rest in turn; the host end the most of theirs, and the host work
/// [`zc::adjoint`]'s.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::cubic_product::sc_cubic_product_scratch;
/// use fb_mrpt::nevpt2::hessian_product::sc_hessian_product_scratch;
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::Batch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let cubic = sc_cubic_product_scratch(&f, &sigma, Batch::Width(0)).unwrap();
/// let hessian = sc_hessian_product_scratch(&f, &sigma, 2, Batch::Width(0)).unwrap();
/// assert!(cubic.0 > hessian.0);
/// assert_eq!(cubic.2, hessian.2);
/// ```
///
/// # Errors
/// The walks' scratch's, [`Functional::adjoint_tangent_scratch`]'s,
/// [`Functional::tangent_scratch`]'s and [`Functional::adjoint_scratch`]'s.
pub fn sc_cubic_product_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    batch: Batch,
) -> Result<(usize, usize, usize)> {
    let (ad, ap) = class_energies_adjoint_scratch(&f.counts, batch)?;
    let (hd, hp) = class_energies_hvp_scratch(&f.counts, batch)?;
    let second = Class::ALL.iter().try_fold((0, 0), |(d, p), &class| {
        let (cd, cp) = second_scratch(class, &f.counts, batch)?;
        Ok::<_, Error>((d.max(cd), p.max(cp)))
    })?;
    line_scratch(f, sigma, (ad.max(hd), ap.max(hp)), second)
}

/// Returns SC-NEVPT2's second line tangent of E_corr + Φ's adjoint in (h,
/// B, c) at the point `(h_mo, b_mo, vector)` and the fixed multipliers `z`
/// along one `line`.
///
/// The line is (ḣ, Ḃ, ċ), ċ raw (the module's "On the sphere"), one root
/// of weight 1, all-electron, the class walks SC's at `batch`. It is the
/// second derivative at 0 of
/// [`sc_hessian_product`](super::hessian_product::sc_hessian_product)'s
/// adjoint and source term at the inputs moved by s along the line, and so
/// of its product along the line at them.
///
/// `vector` is the unit root over `strings` in the sigma's full layout,
/// `sigma` the caller's over the same strings (its integrals are left
/// [`zc::adjoint`]'s), and the line laid out as
/// [`sc_hessian_product`](super::hessian_product::sc_hessian_product)
/// lays a direction out. The product goes into `product`, [`product_len`]
/// doubles laid out as one direction's of that product: ḧ̄, Λ̈, Ÿ, Ẍ and
/// Ä. It returns the class
/// energies, Φ, the walk's report along the line and each class's empty
/// perturbers (the module's "Empty perturbers"). The host end and `work`
/// hold [`sc_cubic_product_scratch`]'s, and so does `scratch`.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a scratch under its
/// held head or an extent past the BLAS's 32-bit dispatch, and before the
/// adjoint runs for a `vector` whose |c|² is more than 1e-10 from 1; then
/// [`adjoint_tangent`]'s, the walks', [`zc::adjoint`]'s, [`phi_tangent`]'s,
/// [`builders_tangent`]'s, [`builders_second`]'s, [`class_energy_second`]'s,
/// [`sc_adjoint`]'s and [`source_tangent`]'s; a gemv's, a read's, a copy's,
/// a zero's or a permute's failure.
///
/// # Panics
/// [`adjoint_tangent`]'s and [`class_energy_second`]'s; if the host end is
/// not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the product is all-electron")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(z.len(), f.n_mo() * f.n_mo()),
    "h and z are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()),
    "B is n_aux n_mo²"
)]
#[debug_requires(
    eq!(line.0.len(), h_mo.len()) && eq!(line.1.len(), b_mo.len()) && eq!(line.2.len(), vector.len()),
    "ḣ, Ḃ and ċ are h's, B's and the vector's lengths"
)]
#[debug_requires(
    eq!(product.len(), product_len(f, vector.len())),
    "product is one direction's"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the integrals, the strings and sigma, the root, z, the batch, the line, the product and the three scratches"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the class's empty perturbers, a row each"
)]
#[track_caller]
pub fn sc_cubic_product<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    vector: Part<'_, f64>,
    z: Part<'_, f64>,
    batch: Batch,
    line: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<ScCubicProduct> {
    let counts = f.counts;
    let mut empty: [Vec<(usize, f64)>; 8] = std::array::from_fn(|_| vec![]);
    let (energies, phi, report) = line_product(
        gpu,
        f,
        (h_mo, b_mo),
        (sigma, strings),
        (vector, z, WHO),
        line,
        product,
        (host, work),
        scratch,
        (
            |x: &Built<'_>, bars: &mut EnergyBars<'_>, lambda, host: &mut Option<H>, scratch| {
                class_energies_adjoint(
                    gpu,
                    &counts,
                    &x.blocks(),
                    &x.inputs(),
                    batch,
                    bars,
                    lambda,
                    host,
                    scratch,
                )
            },
            |x: &Built<'_>,
             dot: &Built<'_>,
             _: Option<Part<'_, f64>>,
             bars: &mut EnergyBars<'_>,
             lambda,
             host: &mut Option<H>,
             scratch| {
                class_energies_hvp_partnered(
                    gpu,
                    &counts,
                    &x.blocks(),
                    &x.inputs(),
                    (&dot.blocks(), &dot.inputs()),
                    &[],
                    batch,
                    bars,
                    lambda,
                    host,
                    scratch,
                )
                .map(|(_, report)| report)
            },
            |(blocks, inputs): At<'_, '_>,
             line,
             bars: &mut EnergyBars<'_>,
             lambda: (&mut PartMut<'_, f64>, usize),
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                for (k, &class) in Class::ALL.iter().enumerate() {
                    let (_, got) = class_energy_second(
                        gpu,
                        class,
                        &counts,
                        blocks,
                        inputs,
                        line,
                        batch,
                        bars,
                        (&mut *lambda.0, lambda.1),
                        host,
                        scratch,
                    )?;
                    empty[k] = got;
                }
                Ok(())
            },
        ),
    )?;
    Ok(ScCubicProduct {
        energies,
        phi,
        report,
        empty,
    })
}

/// What [`pc_cubic_product`] returns beside the product.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct PcCubicProduct {
    /// PC's class energies at the point, as
    /// [`pc_hessian_product`](super::hessian_product::pc_hessian_product)'s.
    pub energies: pc::ClassEnergies,
    /// Φ = ⟨z, f⟩ at the point.
    pub phi: f64,
    /// Each class's Schur lift in [`Class::ALL`]'s order along the line's CI
    /// part, as [`pc_hessian_product`](super::hessian_product::pc_hessian_product)
    /// reports a direction's.
    pub lifts: [Lift; 8],
}

/// [`pc_cubic_product`]'s name in its errors.
const PC_WHO: &str = "nevpt2::pc_cubic_product";

/// Returns the `(device, pinned, host work)` doubles of scratch
/// [`pc_cubic_product`] takes at `f`'s shape over the sigma `sigma` lays
/// out.
///
/// The walks are at `batch` and `lwork` is syevd's work, as
/// [`pc_hessian_product_scratch`](super::hessian_product::pc_hessian_product_scratch)
/// takes them. They are the base walks' S, K and S₁ (one store, every
/// class with a solve) before [`sc_cubic_product_scratch`]'s with PC's
/// walks in SC's places, Sijrs's second tangent [`second_scratch`]'s. The
/// caller adds one `i32` on the device and one pinned.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::cubic_product::pc_cubic_product_scratch;
/// use fb_mrpt::nevpt2::hessian_product::pc_hessian_product_scratch;
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::Batch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let cubic = pc_cubic_product_scratch(&f, &sigma, (Batch::Width(0), 64)).unwrap();
/// let hessian = pc_hessian_product_scratch(&f, &sigma, 2, (Batch::Width(0), 64)).unwrap();
/// assert!(cubic.0 > hessian.0);
/// assert_eq!(cubic.2, hessian.2);
/// ```
///
/// # Errors
/// The walks' scratch's, [`Functional::adjoint_tangent_scratch`]'s,
/// [`Functional::tangent_scratch`]'s and [`Functional::adjoint_scratch`]'s.
pub fn pc_cubic_product_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    (batch, lwork): (Batch, usize),
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let walks = pc_walks(&f.counts, n_det, batch, lwork)?;
    let second = second_scratch(Class::Sijrs, &f.counts, batch)?;
    let (device, pinned, work) = line_scratch(f, sigma, walks, second)?;
    Ok((store_len(&f.counts, 1) + device, pinned, work))
}

/// Returns the slabs, in doubles, of the [`HeldPool`] [`pc_cubic_product`]
/// holds its base walks' reports on over `counts`.
///
/// They are [`pc_hessian_product_pool`]'s at one root, and a second of its
/// last, the rows a class's second tangent carries ([`pc_second`]'s "On
/// the device, and what it holds") two of. A step's `mem_budget` makes
/// each through its `Budget`; every call hands them back by its return.
///
/// ```
/// use fb_mrpt::nevpt2::cubic_product::pc_cubic_product_pool;
/// use fb_mrpt::nevpt2::hessian_product::pc_hessian_product_pool;
/// use fb_mrpt::integrals::Counts;
///
/// let counts = Counts { aux: 10, core: 2, act: 4, virt: 5 };
/// let hessian: Vec<usize> = pc_hessian_product_pool(&counts, 1).collect();
/// let cubic: Vec<usize> = pc_cubic_product_pool(&counts).collect();
/// assert_eq!(cubic.len(), hessian.len() + 1);
/// assert_eq!(cubic[cubic.len() - 2..], [2 * 50 * 4 + 50; 2]);
/// ```
pub fn pc_cubic_product_pool(counts: &Counts) -> impl Iterator<Item = usize> {
    let rows = pc_hessian_product_pool(counts, 1).last();
    pc_hessian_product_pool(counts, 1).chain(rows)
}

/// Returns PC-NEVPT2's second line tangent of E_corr + Φ's adjoint, as
/// [`sc_cubic_product`]'s with PC's walks in SC's places (the module's
/// "PC").
///
/// It runs at the conditioning floor `floor` (`[hessian] pc_floor`):
/// `vector`, `sigma`, the line and `product` are as there. It returns PC's
/// class energies, Φ and the line's lifts. The host end and `work` hold
/// [`pc_cubic_product_scratch`]'s, and so does `scratch`; `info` and
/// `host_info` one `i32` each, and `pool` [`pc_cubic_product_pool`]'s
/// slabs, every one back in it by the return.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a scratch under the
/// base walks' store and its held head or an extent past the BLAS's 32-bit
/// dispatch, and before the adjoint runs for a `vector` whose |c|² is more
/// than 1e-10 from 1; `Numerical` for a class whose base walk is kept
/// below [`KEPT`](super::pc_lift::KEPT) of its metric's largest
/// eigenvalue, before any walk past it; then [`sc_cubic_product`]'s, the
/// walks' in SC's (`InvalidConfig` for a `pool` with no free slab to hold
/// a field) and the lifts'.
///
/// # Panics
/// [`adjoint_tangent`]'s and [`class_energy_second`]'s; if the host end is
/// not home: an earlier read failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the product is all-electron")]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(z.len(), f.n_mo() * f.n_mo()),
    "h and z are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()),
    "B is n_aux n_mo²"
)]
#[debug_requires(
    eq!(line.0.len(), h_mo.len()) && eq!(line.1.len(), b_mo.len()) && eq!(line.2.len(), vector.len()),
    "ḣ, Ḃ and ċ are h's, B's and the vector's lengths"
)]
#[debug_requires(
    eq!(product.len(), product_len(f, vector.len())),
    "product is one direction's"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "sc_cubic_product's, with the floor, the pool and the solver's flag"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the three walks' closures: the walk backwards, its second order and the bars' second tangent"
)]
#[expect(
    clippy::disallowed_methods,
    reason = "eight class energies and their base walks"
)]
#[track_caller]
pub fn pc_cubic_product<H, I>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    vector: Part<'_, f64>,
    z: Part<'_, f64>,
    (batch, floor): (Batch, f64),
    line: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, host_info, work, pool): (&mut Option<H>, &mut Option<I>, &mut [f64], &HeldPool),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<PcCubicProduct>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let counts = f.counts;
    let held = store_len(&counts, 1);
    if scratch.len() < held {
        return Err(Error::config(format!(
            "{PC_WHO}: the scratch is {} doubles, under the {held} the base walks' store holds",
            scratch.len()
        )));
    }
    let (store, mut rest) = split_at_mut(scratch, held);
    let walks = RefCell::new((
        store,
        Vec::<Held<Pooled>>::with_capacity(Class::ALL.len()),
        None::<pc::ClassEnergies>,
        part_mut(info, 0, 1),
        host_info,
    ));
    let (_, phi, lifts) = line_product(
        gpu,
        f,
        (h_mo, b_mo),
        (sigma, strings),
        (vector, z, PC_WHO),
        line,
        product,
        (host, work),
        &mut rest,
        (
            |x: &Built<'_>,
             bars: &mut EnergyBars<'_>,
             (lambda, frozen): (&mut PartMut<'_, f64>, usize),
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let mut held = walks.borrow_mut();
                let (store, bases, energies, info, host_info) = &mut *held;
                let (blocks, inputs) = (x.blocks(), x.inputs());
                let mut classes = Vec::with_capacity(Class::ALL.len());
                let mut at = 0;
                for &class in &Class::ALL {
                    if class == Class::Sijrs {
                        classes.push(pc_adjoint::class_energy_adjoint(
                            gpu,
                            class,
                            &counts,
                            &blocks,
                            &inputs,
                            batch,
                            floor,
                            bars,
                            (&mut *lambda, frozen),
                            host,
                            host_info,
                            scratch,
                            info,
                        )?);
                        bases.push(Held::empty());
                        continue;
                    }
                    let len = matrices_len(class, &counts);
                    let (mut no_bras, mut scratch) = split_at_mut(scratch, 0);
                    let (energy, _, base) = class_couplings_walk_pooled(
                        gpu,
                        class,
                        &counts,
                        &blocks,
                        (&inputs, 1.0),
                        &[],
                        (batch, floor),
                        None::<(&Held, _)>,
                        bars,
                        &mut no_bras,
                        (&mut *lambda, frozen),
                        (Some(&mut part_mut(store, at, len)), pool),
                        (host, host_info),
                        &mut scratch,
                        info,
                    )?;
                    // A class kept too thin has no second derivative:
                    // refused before any walk past its own.
                    kept_refusal(class, &base, None).map_err(|e| e.with_context(PC_WHO))?;
                    bases.push(base);
                    at += len;
                    classes.push(energy);
                }
                let total = classes.iter().map(|c| c.energy).sum();
                let classes = <[pc::ClassEnergy; 8]>::try_from(classes)
                    .map_err(|_| Error::config(format!("{PC_WHO}: not eight classes")))?;
                let sc = classes.clone().map(|c| ClassEnergy {
                    norm: 0.0,
                    energy: c.energy,
                    amplitudes: Vec::new(),
                });
                *energies = Some(pc::ClassEnergies { classes, total });
                Ok(ClassEnergies { classes: sc, total })
            },
            |x: &Built<'_>,
             dot: &Built<'_>,
             u: Option<Part<'_, f64>>,
             bars: &mut EnergyBars<'_>,
             (lambda, frozen): (&mut PartMut<'_, f64>, usize),
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let mut held = walks.borrow_mut();
                let (store, bases, _, info, host_info) = &mut *held;
                let (blocks, inputs) = (x.blocks(), x.inputs());
                let direction = (&dot.blocks(), &dot.inputs());
                let mut at = 0;
                for (&class, base) in Class::ALL.iter().zip(&*bases) {
                    if class == Class::Sijrs {
                        sc_hvp::class_energy_hvp(
                            gpu,
                            class,
                            &counts,
                            &blocks,
                            &inputs,
                            direction,
                            batch,
                            bars,
                            (&mut *lambda, frozen),
                            host,
                            scratch,
                        )?;
                        continue;
                    }
                    let len = matrices_len(class, &counts);
                    class_energy_hvp_at(
                        gpu,
                        class,
                        &counts,
                        &blocks,
                        &inputs,
                        direction,
                        (batch, floor, Rotation::In),
                        (base, part(&*store, at, len)),
                        bars,
                        (&mut *lambda, frozen),
                        (host, host_info),
                        scratch,
                        info,
                    )?;
                    at += len;
                }
                u.map(|u| {
                    class_lifts(
                        gpu,
                        (&counts, strings),
                        (&inputs, direction.1, u),
                        (bases, floor),
                        (host, host_info),
                        scratch,
                        info,
                    )
                })
                .transpose()
            },
            |(blocks, inputs): At<'_, '_>,
             line,
             bars: &mut EnergyBars<'_>,
             (lambda, frozen): (&mut PartMut<'_, f64>, usize),
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let mut held = walks.borrow_mut();
                let (store, bases, _, info, host_info) = &mut *held;
                let mut at = 0;
                for (&class, base) in Class::ALL.iter().zip(&*bases) {
                    if class == Class::Sijrs {
                        class_energy_second(
                            gpu,
                            class,
                            &counts,
                            blocks,
                            inputs,
                            line,
                            batch,
                            bars,
                            (&mut *lambda, frozen),
                            host,
                            scratch,
                        )?;
                        continue;
                    }
                    let len = matrices_len(class, &counts);
                    pc_second::class_energy_second(
                        gpu,
                        class,
                        &counts,
                        blocks,
                        inputs,
                        line,
                        (batch, floor, Rotation::In),
                        (base, part(&*store, at, len)),
                        bars,
                        (&mut *lambda, frozen),
                        (host, host_info),
                        scratch,
                        info,
                    )?;
                    at += len;
                }
                Ok(())
            },
        ),
    )?;
    let (_, _, energies, _, _) = walks.into_inner();
    match (energies, lifts) {
        (Some(energies), Some(lifts)) => Ok(PcCubicProduct {
            energies,
            phi,
            lifts,
        }),
        _ => Err(Error::config(format!("{PC_WHO}: the line took no walk"))),
    }
}

/// The builders' value at a point or along a line, as the class walks
/// take it: its MO blocks and its energy inputs.
type At<'b, 'i> = (&'b MoBlocks<Part<'b, f64>>, &'b EnergyInputs<'i>);

/// The second line tangent's one body over the walks `walks` (the module's
/// "The line on the bars"): the class walk backwards, its second order
/// (given the line's CI part u along the line, none along the curve's
/// (0, 0, ĉ″)) and every class's bars' second tangent along the builders'
/// first and second tangents, onto the bars and Λ̈. It returns the walk's
/// energies, Φ and the second order's along the line; `who` names the
/// product in its errors.
#[expect(
    clippy::too_many_arguments,
    reason = "the public products', and the walks"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the curve, the first tangents, the bars' second tangent, the passes, Φ's, X and A, and the sphere's terms, in order"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the orbital energies' bars, a double an orbital"
)]
#[track_caller]
fn line_product<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, R>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (vector, z, who): (Part<'_, f64>, Part<'_, f64>, &str),
    line: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
    (walk, mut hvp, mut second): (
        impl FnOnce(
            &Built<'_>,
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<ClassEnergies>,
        impl FnMut(
            &Built<'_>,
            &Built<'_>,
            Option<Part<'_, f64>>,
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<R>,
        impl FnMut(
            At<'_, '_>,
            (At<'_, '_>, At<'_, '_>),
            &mut EnergyBars<'_>,
            (&mut PartMut<'_, f64>, usize),
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Status,
    ),
) -> Result<(ClassEnergies, f64, R)> {
    let s = Shape::of(f);
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    let (m2, bq, n_det) = (m * m, q * m * m, vector.len());
    let (outputs, arrays, walk_set) = (f.outputs_len(), f.arrays_len(), walk_len(&s));
    let held = held_len(f, n_det);
    if scratch.len() < held {
        return Err(Error::config(format!(
            "{who}: the scratch is {} doubles, under the {held} its head holds",
            scratch.len()
        )));
    }
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "{who}: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (ni, mi, bqi) = (
        blas("n_det", n_det)?,
        blas("n_mo²", m2)?,
        blas("n_aux n_mo²", bq)?,
    );
    let stream = gpu.stream();

    let (mut h2, mut rest) = split_at_mut(scratch, 2 * m2);
    let (mut b2, mut rest) = split_at_mut(&mut rest, 2 * bq);
    let (mut c2, mut rest) = split_at_mut(&mut rest, 2 * n_det);
    let (mut value, mut rest) = split_at_mut(&mut rest, outputs);
    let (mut tangents, mut rest) = split_at_mut(&mut rest, 2 * outputs);
    let (mut bars, mut rest) = split_at_mut(&mut rest, arrays);
    let (mut bar_dot, mut rest) = split_at_mut(&mut rest, arrays);
    let (mut h_bar, mut rest) = split_at_mut(&mut rest, m2);
    let (mut lambda, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut h_t, mut rest) = split_at_mut(&mut rest, 2 * m2);
    let (mut lambda_t, mut rest) = split_at_mut(&mut rest, 2 * bq);
    let (mut y_t, mut rest) = split_at_mut(&mut rest, 2 * n_det);
    let (mut e0, mut rest) = split_at_mut(&mut rest, walk_set);
    let (mut e1, mut rest) = split_at_mut(&mut rest, walk_set);
    let (mut e2, mut rest) = split_at_mut(&mut rest, walk_set);
    let (mut h_s, mut rest) = split_at_mut(&mut rest, m2);
    let (mut b_s, mut rest) = split_at_mut(&mut rest, bq);
    let (mut c_s, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut h_p, mut rest) = split_at_mut(&mut rest, m2);
    let (mut lambda_p, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y_p, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut z_s, mut rest) = split_at_mut(&mut rest, m2);
    let (mut sink, mut rest) = split_at_mut(&mut rest, m2);
    let (mut w_act, mut rest) = split_at_mut(&mut rest, a * a);
    let (mut dot, mut work_d) = split_at_mut(&mut rest, 1);
    let mut inner = |x: &Part<'_, f64>, v: &Part<'_, f64>, n: i32, host: &mut Option<H>| {
        inner_product(gpu, (x, v, n), &mut dot, host)
    };

    // The curve: u = ċ − α c and ĉ″ = −2 α u − |u|² c, the two stacked
    // directions (ḣ, Ḃ, u) and (0, 0, ĉ″).
    let norm2 = inner(&vector, &vector, ni, host)?;
    if (norm2 - 1.0).abs() > UNIT {
        return Err(Error::config(format!(
            "{who}: |c|² is {norm2:.17}: the vector must be a unit vector within {UNIT:e}"
        )));
    }
    let (h_dot, b_dot, c_dot) = line;
    let alpha = inner(&vector, &c_dot, ni, host)?;
    let (whole_m, whole_b, whole_c) = (
        Block::whole(&[m2]),
        Block::whole(&[bq]),
        Block::whole(&[n_det]),
    );
    stream.zero(&mut h2)?;
    stream.zero(&mut b2)?;
    stream.copy_device(&mut part_mut(&mut h2, 0, m2), &h_dot)?;
    stream.copy_device(&mut part_mut(&mut b2, 0, bq), &b_dot)?;
    {
        let (mut u, mut curve) = split_at_mut(&mut c2, n_det);
        stream.copy_device(&mut u, &c_dot)?;
        permute(gpu, -alpha, (&vector, &whole_c), 1.0, (&mut u, &whole_c))?;
        stream.zero(&mut curve)?;
        permute(
            gpu,
            -2.0 * alpha,
            (&u, &whole_c),
            0.0,
            (&mut curve, &whole_c),
        )?;
    }
    let u = part(&c2, 0, n_det);
    let uu = inner(&u, &u, ni, host)?;
    {
        let mut curve = part_mut(&mut c2, n_det, n_det);
        permute(gpu, -uu, (&vector, &whole_c), 1.0, (&mut curve, &whole_c))?;
    }
    let u = part(&c2, 0, n_det);

    // E_corr's adjoint and its first tangents along both, the walk's bars
    // Ē and the line's Ė kept as they are handed over.
    let mut energy_host = [0, 1, 2].map(|_| (vec![0.0; s.c], vec![0.0; s.v]));
    let mut next = 0;
    let mut along = None;
    let (energies, _) = {
        let [h0, h1, _] = &mut energy_host;
        adjoint_tangent(
            gpu,
            f,
            (h_mo, b_mo),
            strings,
            &vector,
            (
                part(&h2, 0, 2 * m2),
                part(&b2, 0, 2 * bq),
                part(&c2, 0, 2 * n_det),
            ),
            (
                |x: &Built<'_>,
                 bars: &mut EnergyBars<'_>,
                 lambda,
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    let energies = walk(x, bars, lambda, host, scratch)?;
                    keep(gpu, &s, bars, &mut e0, h0)?;
                    Ok(energies)
                },
                |x: &Built<'_>,
                 dot: &Built<'_>,
                 bars: &mut EnergyBars<'_>,
                 lambda,
                 host: &mut Option<H>,
                 scratch: &mut PartMut<'_, f64>| {
                    let first = next == 0;
                    next += 1;
                    let got = hvp(x, dot, first.then_some(u), bars, lambda, host, scratch)?;
                    if first {
                        keep(gpu, &s, bars, &mut e1, h1)?;
                        along = Some(got);
                    }
                    Ok(())
                },
            ),
            (&mut value, &mut tangents, &mut bars, &mut bar_dot),
            (&mut h_bar, &mut lambda, &mut y),
            (&mut h_t, &mut lambda_t, &mut y_t),
            host,
            &mut work_d,
        )?
    };
    let along = along.ok_or_else(|| Error::config(format!("{who}: the line took no walk")))?;

    // Φ's adjoint onto E_corr's and its first tangents onto theirs.
    let phi = zc::adjoint(
        gpu,
        f,
        (h_mo, b_mo),
        (&mut *sigma, strings),
        (&[1.0], vector),
        z,
        (&mut h_bar, &mut lambda, &mut y, &mut w_act),
        (&mut *host, &mut *work),
        &mut work_d,
    )?;
    phi_tangent(
        gpu,
        f,
        (h_mo, b_mo),
        (&mut *sigma, strings),
        vector,
        z,
        (part(&b2, 0, 2 * bq), part(&c2, 0, 2 * n_det)),
        (&mut lambda_t, &mut y_t),
        (&mut *host, &mut *work),
        &mut work_d,
    )?;

    // Ë along the line: every class's bars' second tangent, its blocks'
    // onto Λ̈ symmetrized.
    let (mut h_out, mut rest) = split_at_mut(product, m2);
    let (mut lambda_out, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y_out, mut rest) = split_at_mut(&mut rest, n_det);
    let (mut x_out, mut a_out) = split_at_mut(&mut rest, m2);
    stream.zero(&mut lambda_out)?;
    stream.zero(&mut e2)?;
    {
        let (mut first_set, mut second_set) = split_at_mut(&mut tangents, outputs);
        let (v, firsts) = builders_tangent(
            gpu,
            f,
            (h_mo, b_mo),
            strings,
            &vector,
            (part(&h2, 0, m2), part(&b2, 0, bq), u),
            (&mut value, &mut first_set),
            host,
            &mut work_d,
        )?;
        let seconds = builders_second(
            gpu,
            f,
            b_mo,
            strings,
            &vector,
            (part(&b2, 0, bq), u),
            (&v, &firsts),
            &mut second_set,
            host,
            &mut work_d,
        )?;
        let (first, second_built) = (&firsts[0].built, &seconds[0].built);
        let (dot_blocks, dot_inputs) = (first.blocks(), first.inputs());
        let (ddot_blocks, ddot_inputs) = (second_built.blocks(), second_built.inputs());
        let (blocks, inputs) = (v.built.blocks(), v.built.inputs());
        let [_, _, (core, virt)] = &mut energy_host;
        let mut lens = runs(&s).map(|r| r.1).into_iter();
        let mut rest = part_mut(&mut e2, 0, walk_set);
        cut!(rest, lens; h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac);
        let mut bars2 = EnergyBars {
            h1e,
            h2e,
            h1e_v_sr: sr,
            h1e_v_si: si,
            h1e_v_sir: sir,
            dm1,
            dm2,
            dm3,
            f3ca,
            f3ac,
            e_core: core,
            e_virt: virt,
        };
        second(
            (&blocks, &inputs),
            ((&dot_blocks, &dot_inputs), (&ddot_blocks, &ddot_inputs)),
            &mut bars2,
            (&mut lambda_out, f.frozen),
            host,
            &mut work_d,
        )?;
    }
    symmetrize(gpu, &mut lambda_out, (m, q), &mut work_d, f.tile_bytes)?;

    // The passes along the line at the bars' Taylor line, and Φ's at z by
    // the rung's weight, onto ḧ̄, Λ̈ and ỹ″.
    stream.zero(&mut h_out)?;
    stream.zero(&mut y_out)?;
    let step = {
        let mut ratio = |d: &Part<'_, f64>, x: &Part<'_, f64>, n: i32| -> Result<f64> {
            let dd = inner(d, d, n, host)?;
            Ok(match dd {
                0.0 => 0.0,
                _ => (dd / inner(x, x, n, host)?).sqrt(),
            })
        };
        let r = ratio(&h_dot, &h_mo, mi)?
            .max(ratio(&b_dot, &b_mo, bqi)?)
            .max(uu.sqrt());
        (r > 0.0).then(|| (1.0 / (8.0 * r)).log2().round().exp2())
    };
    if let Some(t) = step {
        let rungs = WEIGHTS.iter().enumerate().flat_map(|(k, &w)| {
            let at = (k + 1) as f64 * t;
            [(at, w / (at * at)), (-at, w / (at * at))]
        });
        let centre: f64 = WEIGHTS
            .iter()
            .enumerate()
            .map(|(k, &w)| -2.0 * w / ((k + 1) as f64 * t).powi(2))
            .sum();
        for (at, weight) in std::iter::once((0.0, centre)).chain(rungs) {
            stream.copy_device(&mut h_s, &h_mo)?;
            permute(gpu, at, (&h_dot, &whole_m), 1.0, (&mut h_s, &whole_m))?;
            stream.copy_device(&mut b_s, &b_mo)?;
            permute(gpu, at, (&b_dot, &whole_b), 1.0, (&mut b_s, &whole_b))?;
            stream.copy_device(&mut c_s, &vector)?;
            permute(gpu, at, (&u, &whole_c), 1.0, (&mut c_s, &whole_c))?;
            let line_bars = [(&e0, 1.0), (&e1, at), (&e2, 0.5 * at * at)];
            let [h0, h1, h2] = &energy_host;
            sc_adjoint(
                gpu,
                f,
                (part(&h_s, 0, m2), part(&b_s, 0, bq)),
                strings,
                (&c_s, Parity::None),
                |_: &Built<'_>,
                 to: &mut EnergyBars<'_>,
                 _,
                 _: &mut Option<H>,
                 _: &mut PartMut<'_, f64>| {
                    seed(gpu, &s, &line_bars, [h0, h1, h2], to)?;
                    Ok(ClassEnergies {
                        classes: std::array::from_fn(|_| ClassEnergy::none()),
                        total: 0.0,
                    })
                },
                (&mut part_mut(&mut value, 0, arrays), &mut bars),
                (&mut h_p, &mut lambda_p, &mut y_p),
                host,
                &mut work_d,
            )?;
            permute(gpu, weight, (&h_p, &whole_m), 1.0, (&mut h_out, &whole_m))?;
            permute(
                gpu,
                weight,
                (&lambda_p, &whole_b),
                1.0,
                (&mut lambda_out, &whole_b),
            )?;
            permute(gpu, weight, (&y_p, &whole_c), 1.0, (&mut y_out, &whole_c))?;
            stream.zero(&mut z_s)?;
            permute(gpu, weight, (&z, &whole_m), 0.0, (&mut z_s, &whole_m))?;
            zc::adjoint(
                gpu,
                f,
                (h_mo, part(&b_s, 0, bq)),
                (&mut *sigma, strings),
                (&[1.0], part(&c_s, 0, n_det)),
                part(&z_s, 0, m2),
                (&mut sink, &mut lambda_out, &mut y_out, &mut w_act),
                (&mut *host, &mut *work),
                &mut work_d,
            )?;
        }
    }

    // The curve's raw first tangent along (0, 0, ĉ″).
    permute(
        gpu,
        1.0,
        (&part(&h_t, m2, m2), &whole_m),
        1.0,
        (&mut h_out, &whole_m),
    )?;
    permute(
        gpu,
        1.0,
        (&part(&lambda_t, bq, bq), &whole_b),
        1.0,
        (&mut lambda_out, &whole_b),
    )?;
    permute(
        gpu,
        1.0,
        (&part(&y_t, n_det, n_det), &whole_c),
        1.0,
        (&mut y_out, &whole_c),
    )?;

    // Ẍ and Ä: the source tangent at the first tangents doubled.
    permute(
        gpu,
        2.0,
        (&part(&h_t, 0, m2), &whole_m),
        0.0,
        (&mut h_p, &whole_m),
    )?;
    permute(
        gpu,
        2.0,
        (&part(&lambda_t, 0, bq), &whole_b),
        0.0,
        (&mut lambda_p, &whole_b),
    )?;
    source_tangent(
        gpu,
        f,
        (h_mo, b_mo),
        (part(&h_p, 0, m2), part(&lambda_p, 0, bq)),
        (h_dot, b_dot),
        (part(&h_out, 0, m2), part(&lambda_out, 0, bq)),
        (&mut x_out, &mut a_out),
    )?;

    // The sphere's terms (the module's "On the sphere").
    let (yv, ydot) = (part(&y, 0, n_det), part(&y_t, 0, n_det));
    let cy = inner(&vector, &yv, ni, host)?;
    let uy = inner(&u, &yv, ni, host)?;
    let c_ydot = inner(&vector, &ydot, ni, host)?;
    let u_ydot = inner(&u, &ydot, ni, host)?;
    let c_yddot = inner(&vector, &part(&y_out, 0, n_det), ni, host)?;
    let k_u = 4.0 * alpha * cy - 2.0 * uy - 2.0 * c_ydot;
    let k_c = (3.0 * uu - 2.0 * alpha * alpha) * cy + 4.0 * alpha * uy + 2.0 * alpha * c_ydot
        - 2.0 * u_ydot
        - c_yddot;
    for (scale, from) in [
        (-2.0 * alpha, ydot),
        (2.0 * alpha * alpha - uu, yv),
        (k_u, u),
        (k_c, vector),
    ] {
        permute(gpu, scale, (&from, &whole_c), 1.0, (&mut y_out, &whole_c))?;
    }
    Ok((energies, phi, along))
}

/// ⟨x, v⟩ over `n` doubles, through `dot` and the host end.
fn inner_product<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    (x, v, n): (&Part<'_, f64>, &Part<'_, f64>, i32),
    dot: &mut PartMut<'_, f64>,
    host: &mut Option<H>,
) -> Result<f64> {
    // Not fb_recipes::dot: the BLAS's gemv sums in its own order, so it rounds otherwise.
    gpu.gemv(OP_T, n, 1, 1.0, x, n, v, 0.0, dot)?;
    Ok(read(gpu, host, &*dot)?[0])
}

/// The walk's bars `bars` into one set `to` laid out by [`runs`], the
/// orbital energies' into `host`.
fn keep(
    gpu: &GpuResources,
    s: &Shape,
    bars: &EnergyBars<'_>,
    to: &mut PartMut<'_, f64>,
    host: &mut (Vec<f64>, Vec<f64>),
) -> Status {
    let from = [
        &bars.h1e,
        &bars.h2e,
        &bars.h1e_v_sr,
        &bars.h1e_v_si,
        &bars.h1e_v_sir,
        &bars.dm1,
        &bars.dm2,
        &bars.dm3,
        &bars.f3ca,
        &bars.f3ac,
    ];
    for ((at, len), from) in runs(s).into_iter().zip(from) {
        if len > 0 {
            gpu.stream().copy_device(&mut part_mut(to, at, len), from)?;
        }
    }
    host.0.copy_from_slice(bars.e_core);
    host.1.copy_from_slice(bars.e_virt);
    Ok(())
}

/// The walk's bars `to` seeded with Σ_k c_k E_k over the sets and scales
/// `sets` and their orbital energies' `host`, a set of zero scale skipped.
fn seed(
    gpu: &GpuResources,
    s: &Shape,
    sets: &[(&PartMut<'_, f64>, f64); 3],
    host: [&(Vec<f64>, Vec<f64>); 3],
    to: &mut EnergyBars<'_>,
) -> Status {
    let into = [
        &mut to.h1e,
        &mut to.h2e,
        &mut to.h1e_v_sr,
        &mut to.h1e_v_si,
        &mut to.h1e_v_sir,
        &mut to.dm1,
        &mut to.dm2,
        &mut to.dm3,
        &mut to.f3ca,
        &mut to.f3ac,
    ];
    for ((at, len), into) in runs(s).into_iter().zip(into) {
        if len == 0 {
            continue;
        }
        let whole = Block::whole(&[len]);
        let mut beta = 0.0;
        for &(set, scale) in sets.iter().filter(|(_, scale)| *scale != 0.0) {
            permute(
                gpu,
                scale,
                (&part(set, at, len), &whole),
                beta,
                (&mut *into, &whole),
            )?;
            beta = 1.0;
        }
    }
    for (i, e) in to.e_core.iter_mut().enumerate() {
        *e = sets.iter().zip(host).map(|((_, c), h)| c * h.0[i]).sum();
    }
    for (i, e) in to.e_virt.iter_mut().enumerate() {
        *e = sets.iter().zip(host).map(|((_, c), h)| c * h.1[i]).sum();
    }
    Ok(())
}

/// What [`qd_sc_cubic_product`] returns beside the product.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct QdScCubicProduct {
    /// [`qd_adjoint()`](super::qd_adjoint::qd_adjoint)'s at the point: the
    /// pair walk's n² elements, ε_SA, γ̄_SA and the weights' bars.
    pub adjoint: QdAdjoint<Vec<ClassEnergies>>,
    /// Φ^SA = ⟨z, f^SA⟩ at the point.
    pub phi: f64,
    /// p̈_r a root, the second line tangent of p_r = ⟨γ̄_SA + 𝒲, γ_r⟩.
    pub p_ddot: Vec<f64>,
    /// The pair walk's report of its empty tuples along the line.
    pub report: QdEmptyReport,
    /// The bars' second tangent's empty perturbers along the line.
    pub empty: QdSecondEmpty,
}

/// [`qd_sc_cubic_product`]'s name in its errors.
const QD_WHO: &str = "nevpt2::qd_sc_cubic_product";

/// The odd five-point stencil's rungs and weights, exact through degree
/// four: f′(0) = Σ_k w_k [f(k t) − f(−k t)] / t.
const ODD: [(f64, f64); 2] = [(1.0, 2.0 / 3.0), (2.0, -1.0 / 12.0)];

/// [`qd_sc_cubic_product`]'s held head over `n` roots of `n_det`: the
/// builders' value and two tangents, the base adjoint's bars and its
/// tangent's, the adjoint and its first tangent, the bars' Taylor line
/// (Ē, Ė and Ë, each with every ordered pair's transition bars) and one
/// pair's combination, the shifted inputs, one pass's adjoint, z's rung,
/// two sinks and the roots' overlaps.
fn qd_held_len(f: &Functional, n: usize, n_det: usize) -> usize {
    let (m, q, a) = (f.n_mo(), f.counts.aux, f.counts.act);
    let (m2, bq, ny) = (m * m, q * m * m, n * n_det);
    let bars = qd_adjoint::arrays_len(f, n).1;
    let pairs = n * n.saturating_sub(1) * transition_len(a);
    3 * qd_outputs_len(f, n)
        + 5 * bars
        + 3 * pairs
        + transition_len(a)
        + 4 * (m2 + bq + ny)
        + 3 * m2
        + a * a
        + 4 * n * n
        + 1
}

/// The `(device, pinned, host work)` doubles of the QD line's scratch at
/// `f`'s shape over `roots` roots and the sigma `sigma` lays out: its held
/// head beside the most of [`qd_adjoint_tangent_scratch`]'s at the pair
/// walks' `walks`, the bars' second tangent's `second`, the builders'
/// second tangent's ([`Functional::tangent_scratch`]), a seeded pass's and
/// Φ^SA's at the roots ([`zc::adjoint_scratch`]), which take the rest in
/// turn; the host end the most of theirs, and the host work Φ^SA's.
fn qd_line_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    roots: usize,
    walks: (usize, usize),
    (sd, sp): (usize, usize),
) -> Result<(usize, usize, usize)> {
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let (td, tp) = qd_adjoint_tangent_scratch(f, roots, n_det, walks)?;
    let (bd, bp) = f.tangent_scratch(n_det)?;
    let (pd, pp) = qd_adjoint::adjoint_scratch(f, n_det, (0, 0))?;
    let zc = zc::adjoint_scratch(f, roots, sigma);
    Ok((
        qd_held_len(f, roots, n_det) + td.max(sd).max(bd).max(pd).max(zc.0),
        tp.max(sp).max(bp).max(pp).max(zc.1),
        zc.2,
    ))
}

/// Returns the `(device, pinned, host work)` doubles of scratch
/// [`qd_sc_cubic_product`] takes at `f`'s shape over `roots` roots, the
/// sigma `sigma` lays out and the walks' `batch`.
///
/// They are its held head beside the more of
/// [`qd_adjoint_tangent_scratch`]'s at SC's pair walks, the bars' second
/// tangent's ([`sc_effective_hamiltonian_second_scratch`]), the builders'
/// second tangent's ([`Functional::tangent_scratch`]), a seeded pass's and
/// Φ^SA's at the roots ([`zc::adjoint_scratch`]), which take the rest in
/// turn; the host end the more of theirs, and the host work Φ^SA's.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::cubic_product::qd_sc_cubic_product_scratch;
/// use fb_mrpt::nevpt2::hessian_product::qd_sc_hessian_product_scratch;
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::Batch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let cubic = qd_sc_cubic_product_scratch(&f, &sigma, 2, Batch::Width(0)).unwrap();
/// let hessian = qd_sc_hessian_product_scratch(&f, &sigma, 2, 1, Batch::Width(0)).unwrap();
/// // The bars' Taylor line holds every ordered pair's transition bars three times.
/// assert!(cubic.0 > hessian.0 + 3 * 2 * 4usize.pow(6));
/// assert_eq!(cubic.2, hessian.2);
/// ```
///
/// # Errors
/// The walks' scratch's, [`qd_adjoint_tangent_scratch`]'s,
/// [`sc_effective_hamiltonian_second_scratch`]'s,
/// [`Functional::tangent_scratch`]'s and
/// [`qd_adjoint::adjoint_scratch`]'s.
pub fn qd_sc_cubic_product_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    roots: usize,
    batch: Batch,
) -> Result<(usize, usize, usize)> {
    let (ad, ap) = sc_effective_hamiltonian_adjoint_scratch(&f.counts, batch)?;
    let (hd, hp) = sc_effective_hamiltonian_hvp_scratch(&f.counts, batch)?;
    let second = sc_effective_hamiltonian_second_scratch(&f.counts, batch, 0)?;
    qd_line_scratch(f, sigma, roots, (ad.max(hd), ap.max(hp)), second)
}

/// Returns SC-QD-NEVPT2's second line tangent of E\[W\] + Φ^SA's adjoint
/// at the fixed multipliers `z`.
///
/// It is taken along the straight line (ḣ, Ḃ, {ċ_r}, ẇ) of the raw inputs
/// at the point `(h_mo, b_mo, vectors)` and the weights `weights`, any
/// symmetric `w` (trace 0 included), all-electron, the pair walks SC's at
/// `batch` (the module's "A QD state").
///
/// `vectors` are the roots over `strings` in the sigma's full layout,
/// stacked root r at `r n_det`, orthonormal; `sigma` the caller's over the
/// same strings (its integrals are left [`zc::adjoint`]'s). The line's ċ_r
/// is at `r n_det` of its third entry, raw: no generator, no exponential,
/// the root set's jets being the cubic's rotation terms'
/// (`docs/nevpt2_cubic.md`, eqs. nabc and rot3); its fourth is the
/// weights' tangent ẇ, or none (the module's "A QD state"). The product
/// goes into `product`, [`product_len`] at `n n_det`: ḧ̄, Λ̈, every root's
/// raw Ÿ_r, Ẍ and Ä, in [`qd_sc_hessian_product`](super::hessian_product::qd_sc_hessian_product)'s
/// layouts, and p̈ is returned. The host end and `work` hold
/// [`qd_sc_cubic_product_scratch`]'s, and so does `scratch`.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a scratch under its
/// held head, a weight slot moving a weight of 0 or an extent past the
/// BLAS's 32-bit dispatch, and before the adjoint runs for two roots whose
/// overlap is more than 1e-10 from δ_rs;
/// then [`qd_adjoint_tangent`]'s, the pair walks', the builders' first and
/// second tangents', [`sc_effective_hamiltonian_second`]'s, the seeded
/// passes', [`zc::adjoint`]'s and [`source_tangent`]'s; a gemm's, a read's,
/// a copy's or a permute's failure.
///
/// # Panics
/// [`qd_adjoint_tangent`]'s; if the host end is not home: an earlier read
/// failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the product is all-electron")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(z.len(), f.n_mo() * f.n_mo()),
    "h and z are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()),
    "B is n_aux n_mo²"
)]
#[debug_requires(
    le!(1, weights.len())
        && eq!(vectors.len(), weights.len() * sigma.dim(fb_ci::sigma::Layout::Full))
        && eq!(w.len(), weights.len() * weights.len()),
    "a vector a weight, and W n × n"
)]
#[debug_requires(
    (0..weights.len()).all(|i| (0..i).all(|j| {
        w[i * weights.len() + j] == w[j * weights.len() + i]
    })),
    "W is symmetric"
)]
#[debug_requires(
    eq!(line.0.len(), h_mo.len()) && eq!(line.1.len(), b_mo.len()) && eq!(line.2.len(), vectors.len()),
    "ḣ, Ḃ and every ċ_r are h's, B's and the roots' lengths"
)]
#[debug_requires(
    eq!(line.3.map_or(weights.len(), <[f64]>::len), weights.len()),
    "ẇ is one number a root"
)]
#[debug_requires(
    line.3.is_none_or(|d| {
        d.iter().sum::<f64>().abs() <= 1e-12 * d.iter().map(|x| x.abs()).sum::<f64>()
    }),
    "ẇ sums to 0, so the weights stay an average"
)]
#[debug_requires(
    eq!(product.len(), product_len(f, vectors.len())),
    "product is one direction's"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "qd_sc_hessian_product's, one line in the directions' place"
)]
#[expect(
    clippy::type_complexity,
    reason = "the line's four entries, as qd_sc_hessian_product's directions"
)]
#[track_caller]
#[expect(
    clippy::float_cmp,
    reason = "the contract asks the exact symmetry its caller builds, element copied to element"
)]
pub fn qd_sc_cubic_product<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors): (&[f64], Part<'_, f64>),
    (w, z): (&[f64], Part<'_, f64>),
    batch: Batch,
    line: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdScCubicProduct> {
    let counts = f.counts;
    let (adjoint, phi, p_ddot, report, empty) = qd_line_product(
        gpu,
        f,
        (h_mo, b_mo),
        (sigma, strings),
        (weights, vectors),
        (z, QD_WHO),
        line,
        product,
        (host, work),
        scratch,
        (
            |qd: &QdBuilt<'_>,
             sets: &mut [EnergyBars<'_>],
             lambda: (&mut PartMut<'_, f64>, usize),
             transition: &mut Handoff<'_>,
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                sc_effective_hamiltonian_adjoint(
                    gpu,
                    &counts,
                    &qd.blocks(),
                    &qd.pairs(),
                    w,
                    batch,
                    sets,
                    lambda,
                    |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| transition(bra, ket, got),
                    host,
                    scratch,
                )
            },
            |x: &QdBuilt<'_>,
             along: &QdBuilt<'_>,
             sets: &mut [EnergyBars<'_>],
             (lambda, frozen): (&mut PartMut<'_, f64>, usize),
             transition: &mut Handoff<'_>,
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let (blocks, pairs) = (along.blocks(), along.pairs());
                let (_, mut got) = sc_effective_hamiltonian_hvp_partnered(
                    gpu,
                    &counts,
                    &x.blocks(),
                    &x.pairs(),
                    w,
                    batch,
                    &[(&blocks, &pairs[..])],
                    &[],
                    sets,
                    (std::slice::from_mut(lambda), frozen),
                    |_, bra, ket, got| transition(bra, ket, got),
                    host,
                    scratch,
                )?;
                got.pop()
                    .ok_or_else(|| Error::config(format!("{QD_WHO}: the walk reported no line")))
            },
            |v: &QdBuilt<'_>,
             (first, second): (&QdBuilt<'_>, &QdBuilt<'_>),
             sets: &mut [EnergyBars<'_>],
             lambda: (&mut PartMut<'_, f64>, usize),
             transition: &mut Handoff<'_>,
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let (dot_blocks, dot_pairs) = (first.blocks(), first.pairs());
                let (ddot_blocks, ddot_pairs) = (second.blocks(), second.pairs());
                sc_effective_hamiltonian_second(
                    gpu,
                    &counts,
                    &v.blocks(),
                    &v.pairs(),
                    w,
                    batch,
                    ((&dot_blocks, &dot_pairs), (&ddot_blocks, &ddot_pairs)),
                    sets,
                    lambda,
                    transition,
                    host,
                    scratch,
                )
                .map(|(_, empty)| empty)
            },
        ),
    )?;
    Ok(QdScCubicProduct {
        adjoint,
        phi,
        p_ddot,
        report,
        empty,
    })
}

/// What [`qd_pc_cubic_product`] returns beside the product.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct QdPcCubicProduct {
    /// [`qd_adjoint()`](super::qd_adjoint::qd_adjoint)'s at the point: PC's
    /// pair walk's n² elements at the floor, ε_SA, γ̄_SA and the weights'
    /// bars.
    pub adjoint: QdAdjoint<Vec<pc::ClassEnergies>>,
    /// Φ^SA = ⟨z, f^SA⟩ at the point.
    pub phi: f64,
    /// p̈_r a root, as [`QdScCubicProduct::p_ddot`].
    pub p_ddot: Vec<f64>,
    /// The line's Schur lifts on every model state, as
    /// [`qd_pc_hessian_product`](super::hessian_product::qd_pc_hessian_product)
    /// reports a direction's.
    pub lifts: PcQdLifts,
}

/// [`qd_pc_cubic_product`]'s name in its errors.
const QD_PC_WHO: &str = "nevpt2::qd_pc_cubic_product";

/// Returns the `(device, pinned, host work)` doubles of scratch
/// [`qd_pc_cubic_product`] takes at `f`'s shape over `roots` roots and the
/// sigma `sigma` lays out.
///
/// The walks are at `batch` and `lwork` is syevd's work at every order up
/// to the largest basis, as
/// [`qd_pc_hessian_product_scratch`](super::hessian_product::qd_pc_hessian_product_scratch)
/// takes them. They are every root's base walks' S, K and S₁ and its bras'
/// transition metrics (one store, ket after ket) before
/// [`qd_sc_cubic_product_scratch`]'s with PC's pair walks and lifts in
/// SC's places, the bars' second tangent
/// [`pc_effective_hamiltonian_second_scratch`]'s. The caller adds one
/// `i32` on the device and one pinned.
///
/// ```
/// use fb_ci::sigma::SigmaSpans;
/// use fb_ci::strings::StringSet;
/// use fb_core_gpu::budget::Layout;
/// use fb_mrpt::nevpt2::adjoint::{Functional, TILE_BYTES};
/// use fb_mrpt::nevpt2::cubic_product::qd_pc_cubic_product_scratch;
/// use fb_mrpt::nevpt2::hessian_product::qd_pc_hessian_product_scratch;
/// use fb_mrpt::integrals::Counts;
/// use fb_mrpt::class::Batch;
///
/// let set = StringSet::new(4, 2).unwrap();
/// let sigma = SigmaSpans::new(&mut Layout::new(), &set, &set).unwrap();
/// let f = Functional { counts: Counts { aux: 10, core: 2, act: 4, virt: 5 }, frozen: 0, electrons: 4, tile_bytes: TILE_BYTES };
/// let cubic = qd_pc_cubic_product_scratch(&f, &sigma, 2, (Batch::Width(0), 64)).unwrap();
/// let hessian = qd_pc_hessian_product_scratch(&f, &sigma, 2, 1, (Batch::Width(0), 64)).unwrap();
/// // The bars' Taylor line holds every ordered pair's transition bars three times.
/// assert!(cubic.0 > hessian.0 + 3 * 2 * 4usize.pow(6));
/// assert_eq!(cubic.2, hessian.2);
/// ```
///
/// # Errors
/// The walks' scratch's and [`qd_sc_cubic_product_scratch`]'s.
pub fn qd_pc_cubic_product_scratch(
    f: &Functional,
    sigma: &SigmaSpans,
    roots: usize,
    (batch, lwork): (Batch, usize),
) -> Result<(usize, usize, usize)> {
    let c = &f.counts;
    let n_det = sigma.dim(fb_ci::sigma::Layout::Full);
    let (ad, ap) = pc_effective_hamiltonian_adjoint_scratch(c, roots, batch, lwork)?;
    let (hd, hp) = pc_effective_hamiltonian_hvp_scratch(c, roots, batch, lwork)?;
    let (ld, lp) = pc_effective_hamiltonian_lifts_scratch(c, n_det, roots, lwork)?;
    let second = pc_effective_hamiltonian_second_scratch(c, roots, batch, lwork, 0)?;
    let walks = (ad.max(hd).max(ld), ap.max(hp).max(lp));
    let (device, pinned, work) = qd_line_scratch(f, sigma, roots, walks, second)?;
    Ok((roots * store_len(c, roots) + device, pinned, work))
}

/// Returns the slabs, in doubles, of the [`HeldPool`]
/// [`qd_pc_cubic_product`] holds its base walks' reports on over `counts`
/// at `roots` roots.
///
/// They are [`pc_hessian_product_pool`]'s at the roots, and a second of
/// its last, the rows a class's second tangent carries two of, as
/// [`pc_cubic_product_pool`]'s at one root.
///
/// ```
/// use fb_mrpt::nevpt2::cubic_product::{pc_cubic_product_pool, qd_pc_cubic_product_pool};
/// use fb_mrpt::nevpt2::hessian_product::pc_hessian_product_pool;
/// use fb_mrpt::integrals::Counts;
///
/// let counts = Counts { aux: 10, core: 2, act: 4, virt: 5 };
/// let hessian: Vec<usize> = pc_hessian_product_pool(&counts, 2).collect();
/// let cubic: Vec<usize> = qd_pc_cubic_product_pool(&counts, 2).collect();
/// assert_eq!(cubic.len(), hessian.len() + 1);
/// assert_eq!(cubic[cubic.len() - 2..], [2 * 25 * 16 + 25; 2]);
/// assert!(qd_pc_cubic_product_pool(&counts, 1).eq(pc_cubic_product_pool(&counts)));
/// ```
pub fn qd_pc_cubic_product_pool(counts: &Counts, roots: usize) -> impl Iterator<Item = usize> {
    let rows = pc_hessian_product_pool(counts, roots).last();
    pc_hessian_product_pool(counts, roots).chain(rows)
}

/// Returns PC-QD-NEVPT2's second line tangent of E\[W\] + Φ^SA's adjoint,
/// as [`qd_sc_cubic_product`]'s with PC's pair walks in SC's places (the
/// module's "PC-QD").
///
/// Every pair is at the conditioning floor `floor` (`[hessian] pc_floor`):
/// the point, W, z, the line and `product` are as there. It returns
/// [`qd_adjoint()`](super::qd_adjoint::qd_adjoint)'s result over PC's
/// elements, Φ^SA, p̈ and the line's lifts. The host end and `work` hold
/// [`qd_pc_cubic_product_scratch`]'s, and so does `scratch`; `info` and
/// `host_info` one `i32` each, and `pool` [`qd_pc_cubic_product_pool`]'s
/// slabs at the roots, every one back in it by the return.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for a scratch under the
/// base walks' store and its held head or an extent past the BLAS's 32-bit
/// dispatch, and before the adjoint runs for two roots whose overlap is
/// more than 1e-10 from δ_rs; then the walks' (a class the energy refuses,
/// `InvalidConfig` for a `pool` with no free slab to hold a field), the
/// lifts' (`Numerical` for a ket kept below
/// [`KEPT`](super::pc_lift::KEPT), naming the state), **`Numerical` for a
/// line whose lifts refuse a block** (`docs/nevpt2_cubic.md`, "Where there
/// is no cubic": a ket's null modes past
/// [`LIFT_OVERLAP`] units of first-order
/// overlap with another state along it, the cubic taking no partners),
/// naming every block with its coupling, class and t*, before the line's
/// second-order walk; and [`qd_sc_cubic_product`]'s past its walks.
///
/// # Panics
/// [`qd_adjoint_tangent`]'s; if the host end is not home: an earlier read
/// failed and took it.
#[debug_requires(eq!(f.frozen, 0), "the product is all-electron")]
#[debug_requires(le!(0.0, floor), "the floor is not negative")]
#[debug_requires(le!(1, info.len()), "info holds the flag")]
#[debug_requires(
    eq!(h_mo.len(), f.n_mo() * f.n_mo()) && eq!(z.len(), f.n_mo() * f.n_mo()),
    "h and z are n_mo²"
)]
#[debug_requires(
    eq!(b_mo.len(), f.counts.aux * f.n_mo() * f.n_mo()),
    "B is n_aux n_mo²"
)]
#[debug_requires(
    le!(1, weights.len())
        && eq!(vectors.len(), weights.len() * sigma.dim(fb_ci::sigma::Layout::Full))
        && eq!(w.len(), weights.len() * weights.len()),
    "a vector a weight, and W n × n"
)]
#[debug_requires(
    (0..weights.len()).all(|i| (0..i).all(|j| {
        w[i * weights.len() + j] == w[j * weights.len() + i]
    })),
    "W is symmetric"
)]
#[debug_requires(
    eq!(line.0.len(), h_mo.len()) && eq!(line.1.len(), b_mo.len()) && eq!(line.2.len(), vectors.len()),
    "ḣ, Ḃ and every ċ_r are h's, B's and the roots' lengths"
)]
#[debug_requires(
    eq!(line.3.map_or(weights.len(), <[f64]>::len), weights.len()),
    "ẇ is one number a root"
)]
#[debug_requires(
    line.3.is_none_or(|d| {
        d.iter().sum::<f64>().abs() <= 1e-12 * d.iter().map(|x| x.abs()).sum::<f64>()
    }),
    "ẇ sums to 0, so the weights stay an average"
)]
#[debug_requires(
    eq!(product.len(), product_len(f, vectors.len())),
    "product is one direction's"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "qd_sc_cubic_product's, with the floor, the pool and the solver's flag"
)]
#[expect(
    clippy::type_complexity,
    reason = "the line's four entries, as qd_sc_hessian_product's directions"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the three pair walks' closures: the walk backwards, the lifts and its second order, and the bars' second tangent"
)]
#[track_caller]
#[expect(
    clippy::float_cmp,
    reason = "the contract asks the exact symmetry its caller builds, element copied to element"
)]
pub fn qd_pc_cubic_product<H, I>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors): (&[f64], Part<'_, f64>),
    (w, z): (&[f64], Part<'_, f64>),
    (batch, floor): (Batch, f64),
    line: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, host_info, work, pool): (&mut Option<H>, &mut Option<I>, &mut [f64], &HeldPool),
    scratch: &mut impl DeviceSliceMut<f64>,
    info: &mut impl DeviceSliceMut<i32>,
) -> Result<QdPcCubicProduct>
where
    H: HostSliceMut<f64> + DerefMut<Target = [f64]>,
    I: HostSliceMut<i32> + DerefMut<Target = [i32]>,
{
    let counts = f.counts;
    let held = weights.len() * store_len(&counts, weights.len());
    if scratch.len() < held {
        return Err(Error::config(format!(
            "{QD_PC_WHO}: the scratch is {} doubles, under the {held} the base walks' store holds",
            scratch.len()
        )));
    }
    let (store, mut rest) = split_at_mut(scratch, held);
    let walks = RefCell::new((
        store,
        Vec::<Held<Pooled>>::new(),
        part_mut(info, 0, 1),
        host_info,
    ));
    let c_dot = line.2;
    let (adjoint, phi, p_ddot, lifts, ()) = qd_line_product(
        gpu,
        f,
        (h_mo, b_mo),
        (sigma, strings),
        (weights, vectors),
        (z, QD_PC_WHO),
        line,
        product,
        (host, work),
        &mut rest,
        (
            |qd: &QdBuilt<'_>,
             sets: &mut [EnergyBars<'_>],
             lambda: (&mut PartMut<'_, f64>, usize),
             transition: &mut Handoff<'_>,
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let mut held = walks.borrow_mut();
                let (store, bases, info, host_info) = &mut *held;
                let (elements, walked) = pc_qd_walk_back(
                    gpu,
                    &counts,
                    qd,
                    (w, batch, floor),
                    sets,
                    lambda,
                    transition,
                    (host, &mut **host_info, pool),
                    (&[], store, scratch, info),
                )
                .map_err(|e| e.with_context(QD_PC_WHO))?;
                *bases = walked;
                Ok(elements)
            },
            |x: &QdBuilt<'_>,
             along: &QdBuilt<'_>,
             sets: &mut [EnergyBars<'_>],
             (lambda, frozen): (&mut PartMut<'_, f64>, usize),
             transition: &mut Handoff<'_>,
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let mut held = walks.borrow_mut();
                let (store, bases, info, host_info) = &mut *held;
                let (pairs, entries) = (x.pairs(), along.pairs());
                // The Schur lift on every model state along the line,
                // before its walk; with no partner, the line is its own.
                let lifts = pc_effective_hamiltonian_lifts(
                    gpu,
                    (&counts, strings),
                    &pairs,
                    (&bases[..], floor),
                    vectors,
                    &[(&entries[..], c_dot)],
                    (&mut *host, &mut **host_info),
                    (&mut *scratch, &mut *info),
                )?
                .pop()
                .ok_or_else(|| Error::config(format!("{QD_PC_WHO}: the lifts gave no line")))?;
                let blocks = lifts.refused(&lifts);
                if !blocks.is_empty() {
                    let named: Vec<String> = blocks
                        .iter()
                        .map(|b| {
                            format!(
                                "the coupling ({}, {})'s {:?}, ket {}'s null modes lifting with \
                                 t* {:.3e}",
                                b.bra, b.ket, b.class, b.ket, b.steps[0]
                            )
                        })
                        .collect();
                    return Err(Error::numerical(format!(
                        "{QD_PC_WHO}: the line has no cubic on {} block(s), each ket's null \
                         modes past {LIFT_OVERLAP} units of first-order overlap with the bra \
                         along it, with no partner (Eq. qd-pcfail): {}",
                        blocks.len(),
                        named.join("; ")
                    )));
                }
                let len = store.len();
                pc_effective_hamiltonian_hvp(
                    gpu,
                    &counts,
                    &x.blocks(),
                    &pairs,
                    w,
                    (batch, floor),
                    (&bases[..], part(&*store, 0, len)),
                    &[(&along.blocks(), &entries[..])],
                    sets,
                    (std::slice::from_mut(lambda), frozen),
                    |_, j, i, got| transition(j, i, got),
                    (&mut *host, &mut **host_info),
                    (&mut *scratch, &mut *info),
                )?;
                Ok(lifts)
            },
            |v: &QdBuilt<'_>,
             (first, second): (&QdBuilt<'_>, &QdBuilt<'_>),
             sets: &mut [EnergyBars<'_>],
             lambda: (&mut PartMut<'_, f64>, usize),
             transition: &mut Handoff<'_>,
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let mut held = walks.borrow_mut();
                let (store, bases, info, host_info) = &mut *held;
                let (dot_blocks, dot_pairs) = (first.blocks(), first.pairs());
                let (ddot_blocks, ddot_pairs) = (second.blocks(), second.pairs());
                let len = store.len();
                pc_effective_hamiltonian_second(
                    gpu,
                    &counts,
                    &v.blocks(),
                    &v.pairs(),
                    w,
                    (batch, floor),
                    (&bases[..], part(&*store, 0, len)),
                    (
                        (&dot_blocks, &dot_pairs[..]),
                        (&ddot_blocks, &ddot_pairs[..]),
                    ),
                    sets,
                    lambda,
                    transition,
                    (host, &mut **host_info),
                    (scratch, info),
                )
            },
        ),
    )?;
    Ok(QdPcCubicProduct {
        adjoint,
        phi,
        p_ddot,
        lifts,
    })
}

/// The QD second line tangent's one body over the pair walks `walks` (the
/// module's "A QD state"): the pair walk backwards, its second order along
/// the line and the bars' second tangent along the builders' first and
/// second tangents onto zeroed sets and Λ̈, each handed every ordered
/// pair's transition bars' hand-off, which keeps them. It returns
/// [`qd_adjoint()`](super::qd_adjoint::qd_adjoint)'s result, Φ^SA, the
/// second order's along the line and the bars' second tangent's; `who`
/// names the product in its errors.
#[expect(
    clippy::too_many_arguments,
    reason = "the public products', and the walks"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the first tangents with the bars kept, Φ^SA's, the bars' second tangent, the passes, and X and A, in order"
)]
#[expect(
    clippy::type_complexity,
    reason = "the three walks' closures, their arguments spelled out once"
)]
#[expect(
    clippy::disallowed_macros,
    reason = "the bars' sets' lengths and orbital energies' bars, a few doubles a set and orbital"
)]
#[track_caller]
fn qd_line_product<H: HostSliceMut<f64> + DerefMut<Target = [f64]>, T, R, S>(
    gpu: &GpuResources,
    f: &Functional,
    (h_mo, b_mo): (Part<'_, f64>, Part<'_, f64>),
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (weights, vectors): (&[f64], Part<'_, f64>),
    (z, who): (Part<'_, f64>, &str),
    line: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Option<&[f64]>),
    product: &mut impl DeviceSliceMut<f64>,
    (host, work): (&mut Option<H>, &mut [f64]),
    scratch: &mut impl DeviceSliceMut<f64>,
    (walk, mut hvp, second): (
        impl FnOnce(
            &QdBuilt<'_>,
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<T>,
        impl FnMut(
            &QdBuilt<'_>,
            &QdBuilt<'_>,
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<R>,
        impl FnOnce(
            &QdBuilt<'_>,
            (&QdBuilt<'_>, &QdBuilt<'_>),
            &mut [EnergyBars<'_>],
            (&mut PartMut<'_, f64>, usize),
            &mut Handoff<'_>,
            &mut Option<H>,
            &mut PartMut<'_, f64>,
        ) -> Result<S>,
    ),
) -> Result<(QdAdjoint<T>, f64, Vec<f64>, R, S)> {
    let (m, q, a, n) = (f.n_mo(), f.counts.aux, f.counts.act, weights.len());
    let (m2, bq, ny) = (m * m, q * m * m, vectors.len());
    let n_det = ny / n;
    let held = qd_held_len(f, n, n_det);
    if scratch.len() < held {
        return Err(Error::config(format!(
            "{who}: the scratch is {} doubles, under the {held} its head holds",
            scratch.len()
        )));
    }
    let (h_dot, b_dot, c_dot, w_dot) = line;
    // ẇ = 0 is no weight slot: the fixed-weight path, bitwise.
    let w_dot = w_dot.filter(|d| d.iter().any(|&x| x != 0.0));
    // How far the line moves each weight, max_r |ẇ_r| / w_r, so every
    // stencil point's weights stay an average (ẇ sums to 0).
    let moved = w_dot.map_or(&[][..], |d| d).iter().zip(weights).try_fold(
        0.0_f64,
        |most, (&d, &w)| match d {
            0.0 => Ok(most),
            _ if w > 0.0 => Ok(most.max(d.abs() / w)),
            _ => Err(Error::config(format!(
                "{who}: the weight slot moves a weight of {w}, which the line would take \
                 negative"
            ))),
        },
    )?;
    // The weights at s along the line, w + s ẇ.
    let weights_at = |at: f64| -> Vec<f64> {
        match w_dot {
            Some(d) => weights.iter().zip(d).map(|(w, d)| w + at * d).collect(),
            None => weights.to_vec(),
        }
    };
    // Not blas_extent: this refusal is InvalidConfig, blas_extent's Unsupported.
    let blas = |what: &str, extent: usize| {
        i32::try_from(extent).map_err(|_| {
            Error::config(format!(
                "{who}: {what} of {extent} is past the BLAS's 32-bit dispatch"
            ))
        })
    };
    let (n32, d32, y32, mi, bqi) = (
        blas("n", n)?,
        blas("n_det", n_det)?,
        blas("n n_det", ny)?,
        blas("n_mo²", m2)?,
        blas("n_aux n_mo²", bq)?,
    );
    let stream = gpu.stream();
    let (outputs, (arrays, bars_len)) = (qd_outputs_len(f, n), qd_adjoint::arrays_len(f, n));
    let (tl, pairs) = (transition_len(a), n * (n - 1));

    let (mut value, mut rest) = split_at_mut(scratch, outputs);
    let (mut tangents, mut rest) = split_at_mut(&mut rest, 2 * outputs);
    let (mut bars, mut rest) = split_at_mut(&mut rest, bars_len);
    let (mut bar_dot, mut rest) = split_at_mut(&mut rest, bars_len);
    let (mut h_bar, mut rest) = split_at_mut(&mut rest, m2);
    let (mut lambda, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y, mut rest) = split_at_mut(&mut rest, ny);
    let (mut h_t, mut rest) = split_at_mut(&mut rest, m2);
    let (mut lambda_t, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y_t, mut rest) = split_at_mut(&mut rest, ny);
    let (mut e0, mut rest) = split_at_mut(&mut rest, bars_len);
    let (mut e1, mut rest) = split_at_mut(&mut rest, bars_len);
    let (mut e2, mut rest) = split_at_mut(&mut rest, bars_len);
    let (mut p0, mut rest) = split_at_mut(&mut rest, pairs * tl);
    let (mut p1, mut rest) = split_at_mut(&mut rest, pairs * tl);
    let (mut p2, mut rest) = split_at_mut(&mut rest, pairs * tl);
    let (mut one_pair, mut rest) = split_at_mut(&mut rest, tl);
    let (mut h_s, mut rest) = split_at_mut(&mut rest, m2);
    let (mut b_s, mut rest) = split_at_mut(&mut rest, bq);
    let (mut c_s, mut rest) = split_at_mut(&mut rest, ny);
    let (mut h_p, mut rest) = split_at_mut(&mut rest, m2);
    let (mut lambda_p, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y_p, mut rest) = split_at_mut(&mut rest, ny);
    let (mut z_s, mut rest) = split_at_mut(&mut rest, m2);
    let (mut sink, mut rest) = split_at_mut(&mut rest, m2);
    let (mut w_act, mut rest) = split_at_mut(&mut rest, a * a);
    let (mut gram, mut rest) = split_at_mut(&mut rest, 4 * n * n);
    let (mut dot, mut work_d) = split_at_mut(&mut rest, 1);
    let mut inner = |x: &Part<'_, f64>, v: &Part<'_, f64>, len: i32, host: &mut Option<H>| {
        inner_product(gpu, (x, v, len), &mut dot, host)
    };

    qd_orthonormal(gpu, &vectors, (n32, d32), &mut gram, host, who)?;
    let (whole_m, whole_b, whole_c) = (
        Block::whole(&[m2]),
        Block::whole(&[bq]),
        Block::whole(&[ny]),
    );

    // E[W]'s adjoint and its first tangent along the line, the walk's bars
    // Ē and the line's Ė, and every ordered pair's transition bars of
    // each, kept as they are handed over.
    let mut lens: Vec<[usize; 12]> = Vec::new();
    let (mut host0, mut host1) = (Vec::new(), Vec::new());
    let (adjoint, mut reports, _) = qd_adjoint_tangent(
        gpu,
        f,
        weights,
        (h_mo, b_mo),
        strings,
        &vectors,
        (h_dot, b_dot, c_dot, w_dot),
        (
            |qd: &QdBuilt<'_>,
             sets: &mut [EnergyBars<'_>],
             lambda: (&mut PartMut<'_, f64>, usize),
             transition: &mut Handoff<'_>,
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let mut kept = |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| -> Status {
                    keep_transition(gpu, (n, bra, ket), got, &mut p0)?;
                    transition(bra, ket, got)
                };
                let walked = walk(qd, sets, lambda, &mut kept, host, scratch)?;
                lens = keep_sets(gpu, sets, &mut e0, &mut host0)?;
                Ok(walked)
            },
            |x: &QdBuilt<'_>,
             along: &QdBuilt<'_>,
             sets: &mut [EnergyBars<'_>],
             lambda: (&mut PartMut<'_, f64>, usize),
             transition: &mut Handoff<'_>,
             host: &mut Option<H>,
             scratch: &mut PartMut<'_, f64>| {
                let mut kept = |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| -> Status {
                    keep_transition(gpu, (n, bra, ket), got, &mut p1)?;
                    transition(bra, ket, got)
                };
                let got = hvp(x, along, sets, lambda, &mut kept, host, scratch)?;
                keep_sets(gpu, sets, &mut e1, &mut host1)?;
                Ok(got)
            },
        ),
        (
            &mut value,
            &mut part_mut(&mut tangents, 0, outputs),
            &mut bars,
            &mut bar_dot,
        ),
        (&mut h_bar, &mut lambda, &mut y),
        (&mut h_t, &mut lambda_t, &mut y_t),
        host,
        &mut work_d,
    )?;
    let report = reports
        .pop()
        .ok_or_else(|| Error::config(format!("{who}: the line took no walk")))?;

    // The step: the power of two nearest an eighth of the smallest of
    // ‖h‖ / ‖ḣ‖, ‖B‖ / ‖Ḃ‖, ‖C‖ / ‖Ċ‖ and w_r / |ẇ_r|.
    let step = {
        let mut ratio = |d: &Part<'_, f64>, x: &Part<'_, f64>, len: i32| -> Result<f64> {
            let dd = inner(d, d, len, host)?;
            Ok(match dd {
                0.0 => 0.0,
                _ => (dd / inner(x, x, len, host)?).sqrt(),
            })
        };
        let r = ratio(&h_dot, &h_mo, mi)?
            .max(ratio(&b_dot, &b_mo, bqi)?)
            .max(ratio(&c_dot, &vectors, y32)?)
            .max(moved);
        (r > 0.0).then(|| (1.0 / (8.0 * r)).log2().round().exp2())
    };
    // The inputs at s along the line.
    let shift = |at: f64, to: [&mut PartMut<'_, f64>; 3]| -> Status {
        let [h, b, c] = to;
        moved_onto(gpu, at, (&h_mo, &h_dot), h)?;
        moved_onto(gpu, at, (&b_mo, &b_dot), b)?;
        moved_onto(gpu, at, (&vectors, &c_dot), c)
    };

    // Φ^SA's adjoint onto E[W]'s, and its first tangent onto theirs by the
    // odd stencil over the rungs, z at each rung's weight.
    let phi = zc::adjoint(
        gpu,
        f,
        (h_mo, b_mo),
        (&mut *sigma, strings),
        (weights, vectors),
        z,
        (&mut h_bar, &mut lambda, &mut y, &mut w_act),
        (&mut *host, &mut *work),
        &mut work_d,
    )?;
    if let Some(t) = step {
        for (k, weight) in ODD {
            for sign in [1.0, -1.0] {
                let at = sign * k * t;
                shift(at, [&mut h_s, &mut b_s, &mut c_s])?;
                stream.zero(&mut z_s)?;
                permute(
                    gpu,
                    sign * weight / t,
                    (&z, &whole_m),
                    0.0,
                    (&mut z_s, &whole_m),
                )?;
                zc::adjoint(
                    gpu,
                    f,
                    (h_mo, part(&b_s, 0, bq)),
                    (&mut *sigma, strings),
                    (&weights_at(at), part(&c_s, 0, ny)),
                    part(&z_s, 0, m2),
                    (&mut sink, &mut lambda_t, &mut y_t, &mut w_act),
                    (&mut *host, &mut *work),
                    &mut work_d,
                )?;
            }
        }
    }

    // Ë along the line: the builders' first and second tangents, then the
    // pair walks' bars' second tangent onto a zeroed set laid as Ē's, its
    // blocks' onto Λ̈ symmetrized, each pair's transition bars kept.
    let (mut h_out, mut rest) = split_at_mut(product, m2);
    let (mut lambda_out, mut rest) = split_at_mut(&mut rest, bq);
    let (mut y_out, mut rest) = split_at_mut(&mut rest, ny);
    let (mut x_out, mut a_out) = split_at_mut(&mut rest, m2);
    stream.zero(&mut lambda_out)?;
    stream.zero(&mut e2)?;
    let mut host2: EnergyHost = lens
        .iter()
        .map(|l| (vec![0.0; l[10]], vec![0.0; l[11]]))
        .collect();
    let empty = {
        let (mut first_set, mut second_set) = split_at_mut(&mut tangents, outputs);
        let (v, firsts) = qd_builders_tangent(
            gpu,
            f,
            weights,
            (h_mo, b_mo),
            strings,
            &vectors,
            (h_dot, b_dot, c_dot),
            w_dot,
            (&mut value, &mut first_set),
            host,
            &mut work_d,
        )?;
        let seconds = qd_builders_second(
            gpu,
            f,
            weights,
            b_mo,
            strings,
            &vectors,
            (b_dot, c_dot),
            w_dot,
            (&v, &firsts),
            &mut second_set,
            host,
            &mut work_d,
        )?;
        let runs: Vec<usize> = lens.iter().flat_map(|l| l[..10].to_vec()).collect();
        let mut hosts = host2.iter_mut();
        fb_mcscf::cut(
            part_mut(&mut e2, 0, bars_len),
            &runs,
            Vec::new(),
            |runs: &mut [PartMut<'_, f64>]| {
                let mut sets: Vec<EnergyBars<'_>> = runs
                    .chunks_mut(10)
                    .zip(&mut hosts)
                    .map(|(r, (core, virt))| {
                        let [h1e, h2e, sr, si, sir, dm1, dm2, dm3, f3ca, f3ac] =
                            <&mut [PartMut<'_, f64>; 10]>::try_from(r)
                                .map_err(|_| {
                                    Error::config(format!("{who}: a set is not ten fields"))
                                })?
                                .each_mut()
                                .map(|x| {
                                    let len = x.len();
                                    part_mut(x, 0, len)
                                });
                        Ok(EnergyBars {
                            h1e,
                            h2e,
                            h1e_v_sr: sr,
                            h1e_v_si: si,
                            h1e_v_sir: sir,
                            dm1,
                            dm2,
                            dm3,
                            f3ca,
                            f3ac,
                            e_core: core,
                            e_virt: virt,
                        })
                    })
                    .collect::<Result<_>>()?;
                let mut kept = |bra: usize, ket: usize, got: [Part<'_, f64>; 3]| -> Status {
                    keep_transition(gpu, (n, bra, ket), got, &mut p2)
                };
                second(
                    &v.qd,
                    (&firsts[0].qd, &seconds[0].qd),
                    &mut sets,
                    (&mut lambda_out, 0),
                    &mut kept,
                    host,
                    &mut work_d,
                )
            },
        )?
    };
    symmetrize(gpu, &mut lambda_out, (m, q), &mut work_d, f.tile_bytes)?;

    // The passes along the line at the bars' Taylor line, each pair's
    // transition bars handed over at it, and Φ^SA's at z by the rung's
    // weight, onto ḧ̄, Λ̈ and Ÿ, at the weights there; p̈ the same stencil
    // over p_r = ⟨γ̄_SA + 𝒲, γ_r⟩, γ_r the pass's own at the rung.
    stream.zero(&mut h_out)?;
    stream.zero(&mut y_out)?;
    let mut p_ddot = vec![0.0; n];
    if let Some(t) = step {
        let rungs = WEIGHTS.iter().enumerate().flat_map(|(k, &w)| {
            let at = (k + 1) as f64 * t;
            [(at, w / (at * at)), (-at, w / (at * at))]
        });
        let centre: f64 = WEIGHTS
            .iter()
            .enumerate()
            .map(|(k, &w)| -2.0 * w / ((k + 1) as f64 * t).powi(2))
            .sum();
        for (at, weight) in std::iter::once((0.0, centre)).chain(rungs) {
            shift(at, [&mut h_s, &mut b_s, &mut c_s])?;
            let scales = [1.0, at, 0.5 * at * at];
            let (stores, kept, hosts) =
                ([&e0, &e1, &e2], [&p0, &p1, &p2], [&host0, &host1, &host2]);
            let one = &mut one_pair;
            let weights_s = weights_at(at);
            let mut gammas = Vec::new();
            let pass = qd_adjoint::qd_adjoint(
                gpu,
                f,
                &weights_s,
                (part(&h_s, 0, m2), part(&b_s, 0, bq)),
                strings,
                (&c_s, Parity::None),
                |qd: &QdBuilt<'_>,
                 sets: &mut [EnergyBars<'_>],
                 _: (&mut PartMut<'_, f64>, usize),
                 transition: &mut Handoff<'_>,
                 host: &mut Option<H>,
                 _: &mut PartMut<'_, f64>| {
                    let pairs = qd.pairs();
                    gammas = (0..n)
                        .map(|r| read(gpu, host, &pairs[r * n + r].dm1))
                        .collect::<Result<_>>()?;
                    seed_sets(gpu, (stores, scales, hosts), sets)?;
                    for (k, (bra, ket)) in off_diagonal(n).enumerate() {
                        let whole = Block::whole(&[tl]);
                        let mut beta = 0.0;
                        for (from, &scale) in kept.iter().zip(&scales) {
                            if scale != 0.0 {
                                permute(
                                    gpu,
                                    scale,
                                    (&part(*from, k * tl, tl), &whole),
                                    beta,
                                    (&mut *one, &whole),
                                )?;
                                beta = 1.0;
                            }
                        }
                        transition(
                            bra,
                            ket,
                            [
                                part(&*one, 0, a * a),
                                part(&*one, a * a, a.pow(4)),
                                part(&*one, a * a + a.pow(4), a.pow(6)),
                            ],
                        )?;
                    }
                    Ok(())
                },
                (&mut part_mut(&mut value, 0, arrays), &mut bars),
                (&mut h_p, &mut lambda_p, &mut y_p),
                host,
                &mut work_d,
            )?;
            permute(gpu, weight, (&h_p, &whole_m), 1.0, (&mut h_out, &whole_m))?;
            permute(
                gpu,
                weight,
                (&lambda_p, &whole_b),
                1.0,
                (&mut lambda_out, &whole_b),
            )?;
            permute(gpu, weight, (&y_p, &whole_c), 1.0, (&mut y_out, &whole_c))?;
            stream.zero(&mut z_s)?;
            permute(gpu, weight, (&z, &whole_m), 0.0, (&mut z_s, &whole_m))?;
            zc::adjoint(
                gpu,
                f,
                (h_mo, part(&b_s, 0, bq)),
                (&mut *sigma, strings),
                (&weights_s, part(&c_s, 0, ny)),
                part(&z_s, 0, m2),
                (&mut sink, &mut lambda_out, &mut y_out, &mut w_act),
                (&mut *host, &mut *work),
                &mut work_d,
            )?;
            // 𝒲 at z by the rung's weight: its share of p̈ is weighted.
            let w_now = read(gpu, host, &w_act)?;
            for ((p, bar), gamma) in p_ddot.iter_mut().zip(&pass.weight_bars).zip(&gammas) {
                let along: f64 = w_now.iter().zip(gamma).map(|(x, g)| x * g).sum();
                *p += weight * bar + along;
            }
        }
    }

    // Ẍ and Ä: the source tangent at the first tangents doubled.
    permute(gpu, 2.0, (&h_t, &whole_m), 0.0, (&mut h_p, &whole_m))?;
    permute(
        gpu,
        2.0,
        (&lambda_t, &whole_b),
        0.0,
        (&mut lambda_p, &whole_b),
    )?;
    source_tangent(
        gpu,
        f,
        (h_mo, b_mo),
        (part(&h_p, 0, m2), part(&lambda_p, 0, bq)),
        (h_dot, b_dot),
        (part(&h_out, 0, m2), part(&lambda_out, 0, bq)),
        (&mut x_out, &mut a_out),
    )?;
    Ok((adjoint, phi, p_ddot, report, empty))
}

/// One ordered pair's transition bars `got` (dm1, dm2, dm3) of `n` roots
/// into its run of `store`, the pairs in [`off_diagonal`]'s order.
fn keep_transition(
    gpu: &GpuResources,
    (n, bra, ket): (usize, usize, usize),
    got: [Part<'_, f64>; 3],
    store: &mut PartMut<'_, f64>,
) -> Status {
    let len: usize = got.iter().map(DeviceSlice::len).sum();
    let mut at = (bra * (n - 1) + ket - usize::from(ket > bra)) * len;
    for g in got {
        gpu.stream()
            .copy_device(&mut part_mut(store, at, g.len()), &g)?;
        at += g.len();
    }
    Ok(())
}

/// A set's ten device fields, in [`EnergyBars`]' order.
fn fields<'s>(b: &'s EnergyBars<'_>) -> [&'s PartMut<'s, f64>; 10] {
    [
        &b.h1e,
        &b.h2e,
        &b.h1e_v_sr,
        &b.h1e_v_si,
        &b.h1e_v_sir,
        &b.dm1,
        &b.dm2,
        &b.dm3,
        &b.f3ca,
        &b.f3ac,
    ]
}

/// Each kept set's orbital energies' bars, ε_core's and ε_virt's.
type EnergyHost = Vec<(Vec<f64>, Vec<f64>)>;

/// The walk's bars `sets` into `store`, set after set and field after
/// field, their orbital energies' into `host`; it returns each set's
/// field lengths and its orbital energies' two.
///
/// # Errors
/// `InvalidConfig` for sets past `store`; a copy's failure.
fn keep_sets(
    gpu: &GpuResources,
    sets: &[EnergyBars<'_>],
    store: &mut PartMut<'_, f64>,
    host: &mut EnergyHost,
) -> Result<Vec<[usize; 12]>> {
    host.clear();
    let mut at = 0;
    #[expect(
        clippy::disallowed_methods,
        reason = "twelve lengths and the orbital energies' bars a set"
    )]
    let mut lens = Vec::with_capacity(sets.len());
    for set in sets {
        let mut len = [0; 12];
        for (k, from) in fields(set).into_iter().enumerate() {
            len[k] = from.len();
            if at + from.len() > store.len() {
                return Err(Error::config(format!(
                    "{QD_WHO}: the walk's bars are past the {} doubles held for them",
                    store.len()
                )));
            }
            if !from.is_empty() {
                gpu.stream().copy_device(
                    &mut part_mut(store, at, from.len()),
                    &part(from, 0, from.len()),
                )?;
            }
            at += from.len();
        }
        (len[10], len[11]) = (set.e_core.len(), set.e_virt.len());
        host.push((set.e_core.to_vec(), set.e_virt.to_vec()));
        lens.push(len);
    }
    Ok(lens)
}

/// The walk's bars `sets` seeded with Σ_k c_k E_k over the stores
/// [`keep_sets`] wrote, their scales and orbital energies' bars, a store of
/// zero scale skipped.
fn seed_sets(
    gpu: &GpuResources,
    (stores, scales, hosts): ([&PartMut<'_, f64>; 3], [f64; 3], [&EnergyHost; 3]),
    sets: &mut [EnergyBars<'_>],
) -> Status {
    let mut at = 0;
    for (r, set) in sets.iter_mut().enumerate() {
        let into = [
            &mut set.h1e,
            &mut set.h2e,
            &mut set.h1e_v_sr,
            &mut set.h1e_v_si,
            &mut set.h1e_v_sir,
            &mut set.dm1,
            &mut set.dm2,
            &mut set.dm3,
            &mut set.f3ca,
            &mut set.f3ac,
        ];
        for into in into {
            let len = into.len();
            if len == 0 {
                continue;
            }
            let whole = Block::whole(&[len]);
            let mut beta = 0.0;
            for (store, &scale) in stores.iter().zip(&scales) {
                if scale != 0.0 {
                    permute(
                        gpu,
                        scale,
                        (&part(*store, at, len), &whole),
                        beta,
                        (&mut *into, &whole),
                    )?;
                    beta = 1.0;
                }
            }
            at += len;
        }
        for (i, e) in set.e_core.iter_mut().enumerate() {
            *e = (0..3).map(|k| scales[k] * hosts[k][r].0[i]).sum();
        }
        for (i, e) in set.e_virt.iter_mut().enumerate() {
            *e = (0..3).map(|k| scales[k] * hosts[k][r].1[i]).sum();
        }
    }
    Ok(())
}

/// `to = from + at along`, all of `from`'s length.
fn moved_onto(
    gpu: &GpuResources,
    at: f64,
    (from, along): (&Part<'_, f64>, &Part<'_, f64>),
    to: &mut PartMut<'_, f64>,
) -> Status {
    let whole = Block::whole(&[from.len()]);
    gpu.stream().copy_device(to, from)?;
    permute(gpu, at, (along, &whole), 1.0, (to, &whole))
}
