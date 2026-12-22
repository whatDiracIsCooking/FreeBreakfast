//! One root's Lagrange multipliers in a state-averaged CASSCF, on gpu0: the
//! single-column `zvector` of `cpp-final:src/response/zvector`
//! (`docs/casscf_gradient.md`, "The state-averaged Lagrangian"). The
//! averaged energy is stationary in the orbitals and the CI, root I's is
//! not, so its gradient takes the multipliers (z_o, z_c) of
//!
//! ```text
//! H z_o + H_oc z_c = −b        (H₀ − E_r) z_c,r + P H′(z_o) c_r = 0
//! ```
//!
//! b an orbital right-hand side over the packed pairs (root I's g_I at the
//! averaged orbitals), `P = 1 − Σ_s c_s c_sᵀ`. Eliminating z_c leaves the
//! CI-relaxed Hessian, [`RelaxedHessian`]: H̃ z_o = −b, then z_c is the
//! response to z_o.
//!
//! 1. **The solve.** `fb_recipes::pcg` on H̃'s one-column product from
//!    zero, preconditioned by `1 / diag(H)` (a pair under 1e-8 left
//!    unscaled: at a minimum `diag(H) ≥ diag(H̃) > 0`, so the floor guards
//!    rounding alone), to `‖r‖ ≤ tolerance` in at most 200 products. A
//!    direction H̃ is not positive along is `pcg`'s `Divergence`, the cap
//!    its `MaxIterationsExceeded`, each passed up.
//! 2. **The true residual**, `‖H̃ z_o + b‖`, from `pcg`'s one more product
//!    at z_o: the recurrence's r drifts from it, H̃'s products being H̃'s
//!    only to the CI response's tolerance, so the caller builds H̃ with its
//!    response at [`response_tolerance_for`] the Z-vector's, which each
//!    `pcg` here relaxes as its directions shrink ("Inexact products").
//! 3. **One restart.** A true residual above `tolerance` t but at most
//!    1.5 t restarts once, from that residual: `H̃ Δ = −(H̃ z_o + b)` to
//!    t / 2 within what is left of the 200 products, `z_o += Δ`, and one
//!    more product for the true residual. Above 1.5 t the gap between the
//!    recurrence and the truth is a floor a restart would not clear, and the
//!    solve returns as it is; the caller judges the residual.
//! 4. **z_c** is the last product's δ ([`RelaxedHessian::delta`]) with
//!    every root projected out, in PySCF's `gen_g_hop` coordinates,
//!    **unweighted**: root r's CI row above.
//! 5. **Θ**, the multipliers of the rotations among the roots: at unequal
//!    weights each pair r < s whose weights differ past
//!    [`ROTATION_WEIGHT_TOLERANCE`] of the larger is a parameter of the
//!    averaged energy that H̃ already eliminates (its response carries the
//!    other roots' part), and `Θ_sr = ½ (c_s · z_c,r − c_r · z_c,s)` is
//!    read off δ's part along the roots before the projection; zero for
//!    every other pair ([`rotating_pairs`]).
//!
//! **Its scratch is the caller's step scratch**, past H̃'s own: laid out by
//! [`Spans::new`] in `mem_budget`, the footprint `zvector_footprint` was,
//! and carved once a body ([`Spans::carve`]). z_o and z_c are the caller's
//! buffers, Θ its host slice.
//!
//! # The block solve
//!
//! The CP-CASSCF's columns λ^x of the Hessian (`docs/casscf_hessian.md`,
//! "The state-averaged Hessian"), [`BlockTenants::solve`]: `A λ = −b` for
//! a block of right-hand sides with all three kinds of rows, the energy's
//! ([`derivative::Stacks`](crate::derivative::Stacks)'), taken into the
//! single solve's coordinates above: the orbital rows b_o as they are, the
//! CI rows `y_r = b_c,r / (2 w_r)` (the energy's `2 w_r Q H^x c_r` halved
//! and unweighted) and the rotation rows `t_sr = b_Θ,sr / (2 (w_r − w_s))`.
//! The CI and rotation rows are eliminated into the orbital ones (Schur):
//!
//! ```text
//! w_r = −(H₀ − E_r)⁻¹ P y_r        Θ^w_sr = −t_sr / (E_s − E_r)
//! H̃ λ_o = −(b_o + H_oc (w + Θ^w))
//! λ_c = δ(λ_o) + w                 Θ = Θ(λ_o) + Θ^w
//! ```
//!
//! 1. **The gaps** E_s − E_r of the rotating pairs, the rotation rows'
//!    diagonal, from one [`RelaxedHessian::apply_coupled`] at Θ = 1 and
//!    x_o, x_c zero, which makes no J/K call; none when no pair rotates.
//! 2. **The probe column** (`cpp-final:src/hessian`, "A singular
//!    H̃"): H̃ u = −s for a fixed unit s over the pairs (splitmix64 from
//!    seed 978) with no CI part, by the columns' `pcg` from zero to its
//!    own stop, a residual of 1e-2 / √n, n the pairs (the looser of that
//!    and `tolerance`): from zero the iterate's Rayleigh quotient is a
//!    bound `ρ_k = −u_k·s / u_k·u_k ≥ λ_min(H̃)` at every sweep, and it
//!    reaches the near-null direction, whose share of a random unit s is
//!    about 1 / √n, once the residual is under that share
//!    (`PROBE_RESIDUAL`). ρ at or under 1e-8 max diag(H), what each
//!    product's CI response resolves, or its solve meeting a direction H̃
//!    is not positive along or the cap, is a `Divergence` calling H̃
//!    singular. Its products' CI response is solved to 1e-8 of each
//!    right-hand side, that resolution, or H̃'s own stop where looser
//!    (`PROBE_RESPONSE`): a tighter one resolves ρ past what its bar
//!    reads. ρ is returned and its products said at debug; the column
//!    is in no result, and H̃'s products keep no state, so the solves
//!    after it are what they are without it. **One probe an H̃**: a
//!    probe that passes leaves ρ on H̃, and every later probe on it, a
//!    block solve's or [`Tenants::probe`], is the same solve on the same
//!    operator, so it hands that ρ back with no product and says so at
//!    debug; the deflation its first product harvested stays on H̃ too
//!    ("Deflation"). A new H̃, or one at other weights
//!    ([`RelaxedHessian::at_weights`]), probes again, unless the caller
//!    hands it a ρ ([`RelaxedHessian::probed`]): a dynamics step's last,
//!    on the H̃ one step away, which ρ moves 1 to 3 % across. Then no
//!    probe runs, and the columns' first product harvests the deflation.
//! 3. **The columns in batches** of the layout's k, the last one shorter.
//!    w by [`RelaxedHessian::respond`], the coupled product's CI rows at
//!    x_o = 0 solved with no J/K call, to half `tolerance` (skipped for a
//!    batch with no CI rows); H_oc (w + Θ^w) by one coupled product at
//!    x_o = 0, with no J/K call (its orbital half is zero); then `pcg` on H̃'s block product, preconditioned by
//!    `1 / diag(H)` as the single solve is, to half `tolerance` per
//!    column, each column's products counted and at the relaxed stop
//!    ("Inexact products") within the bound; λ_c and Θ off the last
//!    product's δ per column ([`RelaxedHessian::delta`]). The halves are
//!    what hold the unreduced residual, which adds the two in quadrature,
//!    under `tolerance` at fixed weights (`UNREDUCED_SHARE`), with the
//!    room they leave the inner CI responses' error, (√3 − 1) / 2 of
//!    `tolerance`, the bound H̃'s products hold it to during this solve at
//!    each column's own size (`INNER_SHARE`).
//! 4. **Dynamic weights** ([`Dynamic`]): the operator is `A + G W′ Gᵀ`
//!    and λ by Woodbury from the fixed-weight λ₀ above and the roots'
//!    z_r = −Y_r = −A⁻¹ g_r the caller has: `(1 + M W′) β = Gᵀ λ₀`,
//!    `M = GᵀY`, by an LU on the host a column
//!    (`crate::dynamic_response::woodbury`: a pivot at or under 1e-12 of
//!    the largest is `Numerical`, naming β), and `λ = λ₀ + Z W′ β`.
//!
//!    [`BlockTenants::solve_transposed`] is the gradient's orientation,
//!    `A + G W′ᵀ Gᵀ` (`docs/nevpt2_gradient.md`, "Dynamic weights": a
//!    functional's multipliers solve the transpose of the CP-CASSCF's
//!    system): W′ᵀ in W′'s place throughout, `(1 + M W′ᵀ) a = Gᵀ λ₀` and
//!    `λ = λ₀ + Z W′ᵀ a`; then `Gᵀ λ_o = a` and the mix's correction is
//!    `u = W′ᵀ a`, which a caller reads off λ_o.
//! 5. **The unreduced equations**, one coupled product at λ a batch (plus
//!    `G W′ Gᵀ λ_o`, or `G W′ᵀ Gᵀ λ_o`, with dynamic weights): each column's residual over
//!    every row, the solve's coordinates, back in [`Lambda`]; above 1e-6
//!    it is a `Divergence` naming the column: an inner CI solve can stop
//!    on a direction `H₀ − E_r` is not positive along, and the rows are
//!    what nothing else checks.
//! 6. **Refinement**, at fixed weights and with dynamic weights in either
//!    orientation. The rotation rows of step 5's coupled product take
//!    `c_s · (H₀ − E_r) λ_c,r = (P H₀ c_s) · λ_c,r`, the roots' own
//!    residual against λ_c, which H̃'s elimination (Θ read off δ's part
//!    along the roots) does not see: λ_c,r carries y_r / 2 w_r, so at a
//!    root of small weight the term passes `tolerance` at any weights
//!    (skew H₂CO's SA3 at β = 10, its third root at weight 1.3e-4,
//!    a QD Lagrangian's fixed-weight Z-vector at 2.1e-10 against 1e-10,
//!    all of it on the rotation rows, 5.9e-14 after one refinement). And
//!    Woodbury's λ is exact only for exact z_r, and the roots' residual
//!    E_Z = A Z + G, held to the caller's tolerance for them, reaches λ's
//!    as E_Z W′ᵀ a (E_Z W′ β in [`BlockTenants::solve`]'s), past any
//!    tolerance of λ₀'s (skew H₂CO's SA3 at β = 10, 3.1e-11 against
//!    a coupling's gap-scaled 1.7e-11; the water's SA3 at β = 3 with
//!    the roots at 1e-7, 7.1e-9 against the CP solve's 1e-10). A batch with a
//!    column above `tolerance` is solved again, steps 3 to 5, for its
//!    unreduced residual r as the right-hand side (r_o, r_c and r_Θ in the
//!    solve's coordinates), and `λ += Δ`: Δ's own residual is its λ₀'s,
//!    under `tolerance` by step 3, plus E_Z W′ᵀ a_Δ, a_Δ of r's order, so
//!    each refinement shrinks the roots' share by about ‖E_Z‖ times W′'s
//!    and G's order. At most three, the products counted with the first
//!    pass's; the residual left is the caller's to judge. A batch whose
//!    columns all meet `tolerance` on the first pass takes none.
//!
//!    What a refinement leaves is its own solve's: the orbital rows at
//!    H̃'s stop, `tolerance` / 2, the rotation rows at the roots' residual
//!    against Δ_c, and the CI rows at their rounding, about
//!    `ε ‖H₀ − E_r‖ ‖λ_c,r‖`, E_r inside the sigma's constant
//!    (`Sigma::apply_shifted`; outside it the rows rounded at
//!    `ε |E_r| ‖λ_c,r‖`, past a coupling's gap-scaled `tolerance` at a root
//!    of small weight). In quadrature that is under `tolerance` after one
//!    refinement whenever the CI rows' rounding is under `√3 / 2` of it,
//!    and no later refinement lowers a rounding. Each pass's largest
//!    column, its residual and the three rows' parts, is said at debug.
//!
//! **A start** λ₀ (the last MD step's λ carried by the MO overlap,
//! [`crate::transport`]) enters as a refinement's correction: its pass
//! makes no solve, λ is λ₀ and step 5's coupled product gives its
//! unreduced residual r₀, of any size, and the passes after it are
//! step 6's, `A Δ = −r₀` to `tolerance` absolute and `λ = λ₀ + Δ`, one
//! more than from zero. A start that meets `tolerance` takes no product
//! of H̃.
//!
//! It ports `zvectors` with `CpSolver::Schur`; `CpSolver::PerColumn`,
//! `Coupled` and `coupling` are not ported.
//!
//! # Inexact products
//!
//! H̃'s product along a direction p is H̃ p + g, g the image under H_oc of
//! the inner CI response's error, and `pcg`'s recurrence
//! `r_(k+1) = r_k − α_k (H̃ p_k + g_k)` leaves its iterate's true residual
//! off the recurrence's by the gap `Σ_k α_k g_k` (Simoncini and Szyld,
//! SIAM J. Sci. Comput. 25, 454 (2003); van den Eshof and Sleijpen, SIAM
//! J. Matrix Anal. Appl. 26, 125 (2004)). A response solved to τ of its
//! right-hand side along the unit direction p̂ leaves `‖g_k‖ ≤ c τ ‖p_k‖`,
//! so at a fixed τ the gap is at most `c τ Σ_k ‖α_k p_k‖`, c τ times the
//! iterate's path; `response_tolerance_for` sets τ for that gap. The terms
//! fall as the directions do, and the inexact-Krylov argument lets the
//! later products be looser: `τ_k = τ ½ √(ν / ‖p_k‖)`, ν the column's
//! first direction's norm (`RelaxedHessian::relax`), makes the k-th term
//! `½ c τ √(ν ‖p_k‖) α_k`. With ‖p_k‖ falling as `ν q^k`, q < 1 the
//! solve's rate per product and α_k of one size, the fixed sum is
//! `c τ α ν / (1 − q)` and the relaxed one `c τ α ν / (2 (1 − √q))`, at
//! most the fixed one since `(1 − q) / (2 (1 − √q)) = (1 + √q) / 2 ≤ 1`:
//! the true residual is as near the recurrence's as at the fixed τ, while
//! a product whose direction has fallen by 10⁸ solves its response
//! 5·10³ times looser. The exponent ½ is what keeps the sum geometric:
//! `τ_k ∝ ν / ‖p_k‖`, the rate the argument allows when every term may
//! take an equal share, makes each term `c τ α ν` and the sum grow with the
//! number of products (the water's block solve then left a column at
//! 1.2e-10 against 1e-10). The product at the solution, pcg's last, whose
//! δ is z_c (λ_c), takes the same rule at its own norm, and the block
//! solve's bound still caps every stop. What holds the Z-vector to t is
//! still its check: the single solve's true residual and restart (2., 3.),
//! the block solve's unreduced residual from a coupled product, which
//! solves nothing (5.). The probe column and w's solve keep their own
//! fixed stops.
//!
//! # Deflation
//!
//! Every product of a Z-vector solves its CI response on one operator a
//! root, `P (H₀ − E_r) P` preconditioned by its diagonal, whose low
//! spectrum is graded with no gap (L-RSB's root 1, 0.0595 0.0991
//! 0.127 0.149 0.166 under a largest 2.56, κ 43, 46 sweeps a solve), so
//! vectors found once pay at every later product. When the caller's
//! tenants are [`Response::deflating`](crate::relaxed_hessian::Response::deflating)'s,
//! the solve asks H̃ to deflate (`RelaxedHessian::deflate`) before its
//! first product, the single solve's first or the block solve's probe
//! column's: that product's response harvests, from each root's first
//! vector and with no sigma, the root's m = 4 smallest Ritz vectors of
//! `M A` (`fb_recipes::pcg`, "Harvest"), AW follows by m sigmas a root,
//! counted with the solves', and every later response, a product's or
//! [`RelaxedHessian::respond`]'s, is deflated by them (`fb_recipes::pcg`,
//! "Deflation"), at the condition of `M A` without them. The stops, the
//! relaxed ones among them, and every check of the solve are as they
//! were: deflation changes the iterates on the way, not what a product
//! is held to. A root of weight that harvests fewer than m, its solve
//! shorter than m sweeps, leaves the response undeflated.
//!
//! Its scratch is laid out by [`BlockSpans::new`] and carved once a body;
//! w's solve runs in H̃'s own tenants.

use contracts::debug_requires;
use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::LinearOperator;
use fb_recipes::pcg::{Pcg, Solver};

use crate::dynamic_response::woodbury;
use crate::dynamic_weights::DynamicWeights;
use crate::relaxed_hessian::RelaxedHessian;
use crate::{OP_N, OP_T, home};

/// The GPU the solve runs on: the privileged one.
const GPU0: usize = 0;

/// Two weights this close, relative to the larger, are equal, and their
/// pair of roots does not rotate.
pub const ROTATION_WEIGHT_TOLERANCE: f64 = 1e-8;

/// The most products of H̃ a solve takes, the restart's among them.
const MAX_PRODUCTS: usize = 200;
/// A pair whose diag(H) is under this is left unscaled by the
/// preconditioner.
const DIAGONAL_FLOOR: f64 = 1e-8;
/// The restart's tolerance, as a share f of the solve's: it meets the
/// solve's when the gap between recurrence and truth is at most
/// `(1 − f) t`, so a true residual past `(2 − f) t` is not restarted.
const RESTART: f64 = 0.5;
/// [`response_tolerance_for`]'s share of the Z-vector's tolerance, and
/// its floor.
const RESPONSE_PER_TOLERANCE: f64 = 1e-2;
const RESPONSE_FLOOR: f64 = 1e-10;

/// The CI response's tolerance inside H̃
/// ([`RelaxedHessian::response_tolerance`]) for a Z-vector whose true
/// residual is held to `tolerance`: 1e-2 of it, at least 1e-10. Each
/// product's error is about 0.04 ‖z‖ times the response's, and it goes
/// into z as well as into the check (`cpp-final:src/response/zvector`, "The
/// solve"). The solves here relax it product by product as their
/// directions shrink (the module's "Inexact products").
///
/// ```
/// use fb_mcscf::zvector::response_tolerance_for;
/// assert!((response_tolerance_for(1e-6) - 1e-8).abs() < 1e-22);
/// assert_eq!(response_tolerance_for(1e-10), 1e-10);
/// ```
#[must_use]
pub fn response_tolerance_for(tolerance: f64) -> f64 {
    (RESPONSE_PER_TOLERANCE * tolerance).max(RESPONSE_FLOOR)
}

/// Whether each pair r < s of roots at `weights` rotates, in (r, s)
/// lexicographic order, Θ's: their weights differ past
/// [`ROTATION_WEIGHT_TOLERANCE`] of the larger.
///
/// ```
/// use fb_mcscf::zvector::rotating_pairs;
/// let pairs: Vec<bool> = rotating_pairs(&[0.4, 0.4, 0.2]).collect();
/// assert_eq!(pairs, [false, true, true]);
/// ```
pub fn rotating_pairs(weights: &[f64]) -> impl Iterator<Item = bool> + '_ {
    (0..weights.len()).flat_map(move |r| {
        (r + 1..weights.len()).map(move |s| {
            let scale = weights[r].abs().max(weights[s].abs());
            (weights[r] - weights[s]).abs() > ROTATION_WEIGHT_TOLERANCE * scale
        })
    })
}

/// What a solve reports beside z_o, z_c and Θ.
#[derive(Clone, Copy, Debug)]
pub struct Solved {
    /// The products of H̃ taken, the true residuals' among them.
    pub products: usize,
    /// The true residual `‖H̃ z_o + b‖`, from the last product.
    pub residual: f64,
}

/// The solve's tenants of the caller's scratch past H̃'s own: the one
/// layout `mem_budget` declares and the body carves.
pub struct Spans {
    count: usize,
    roots: usize,
    pcg: Pcg,
    rhs: Span<f64>,
    inverse: Span<f64>,
    step: Span<f64>,
    product: Span<f64>,
    h_pairs: Span<f64>,
    h_probe: Span<f64>,
    h_along: Span<f64>,
}

/// The solve's tenants carved from a lease for one body
/// ([`Spans::carve`]): it solves column after column in them.
pub struct Tenants<'a> {
    count: usize,
    roots: usize,
    solver: Solver<'a>,
    rhs: DeviceScratch<'a, f64>,
    inverse: DeviceScratch<'a, f64>,
    step: DeviceScratch<'a, f64>,
    product: DeviceScratch<'a, f64>,
    /// The preconditioner's upload, the restart's residual read and the
    /// probe column's reads.
    h_pairs: Option<PinnedScratch<'a, f64>>,
    /// The probe column's s.
    h_probe: PinnedScratch<'a, f64>,
    /// δ's part along the roots.
    h_along: PinnedScratch<'a, f64>,
}

impl Spans {
    /// The solve's tenants after what `device` and `pinned` already hold,
    /// for `count` packed pairs and `n_roots` roots: on gpu0 −b, the
    /// preconditioner, the restart's step and its product (`count` each),
    /// then [`Pcg::new`]'s at order `count` and one column; pinned, a
    /// host end of `count`, the probe column's s (`count`) and δ's part
    /// along the roots (`n_roots²`). H̃'s
    /// own are [`Response::new`](crate::relaxed_hessian::Response::new)'s
    /// for one column.
    #[debug_requires(le!(1, count) && le!(1, n_roots), "a pair and a root")]
    pub fn new(device: &mut Layout, pinned: &mut Layout, count: usize, n_roots: usize) -> Spans {
        Spans {
            count,
            roots: n_roots,
            pcg: Pcg::new(device, pinned, count, 1),
            rhs: device.span(count),
            inverse: device.span(count),
            step: device.span(count),
            product: device.span(count),
            h_pairs: pinned.span(count),
            h_probe: pinned.span(count),
            h_along: pinned.span(n_roots * n_roots),
        }
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Tenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        Tenants {
            count: self.count,
            roots: self.roots,
            solver: self.pcg.carve(scratch),
            rhs: dev(self.rhs),
            inverse: dev(self.inverse),
            step: dev(self.step),
            product: dev(self.product),
            h_pairs: Some(scratch.pinned(GPU0, self.h_pairs)),
            h_probe: scratch.pinned(GPU0, self.h_probe),
            h_along: scratch.pinned(GPU0, self.h_along),
        }
    }
}

impl Tenants<'_> {
    /// The probe column of H̃, the block solve's
    /// ([`BlockTenants::solve`], the module's "The block solve", 2.), on
    /// `relaxed` with `diagonal` H's diagonal over the pairs, to
    /// its own stop, the looser of 1e-2 / √n over the n pairs and
    /// `tolerance`, each product's CI response at 1e-8 of its right-hand
    /// side or `relaxed`'s own stop if looser, the bar's resolution:
    /// H̃ u = −s for a fixed unit s, its Rayleigh quotient
    /// `ρ = −u·s / u·u ≥ λ_min(H̃)` back, or with no product the ρ an
    /// earlier probe on `relaxed` left (the module's "The block solve", 2.).
    /// A Z-vector on H̃ is [`Tenants::solve`]'s after it, the caller's to
    /// run once an H̃: a
    /// state average's saddle point has an H̃ with a negative direction
    /// the Z-vector's own Krylov space need not meet, and there its PCG
    /// has no convergence guarantee (`docs/casscf_gradient.md`, "The
    /// state-averaged Lagrangian"). A loose solve's products.
    ///
    /// # Errors
    /// `Divergence` for a singular or saddle H̃: ρ at or under 1e-8 of max
    /// diag(H), or the solve meeting a direction H̃ is not positive along
    /// (naming its `p·Ap` and column) or 200 products; a product's, an
    /// enqueue's or a read's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host
    /// end with it.
    #[debug_requires(le!(self.count, diagonal.len()), "the diagonal holds the pairs")]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    pub fn probe(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        diagonal: &[f64],
        tolerance: f64,
    ) -> Result<f64> {
        let n = self.count;
        precondition(held, &mut self.inverse, &mut self.h_pairs, &diagonal[..n])?;
        probe_column(
            &mut self.solver,
            held,
            relaxed,
            (
                &mut part_mut(&mut self.rhs, 0, n),
                &self.inverse,
                &mut part_mut(&mut self.step, 0, n),
            ),
            (&diagonal[..n], tolerance),
            (&mut self.h_probe[..n], &mut self.h_pairs),
        )
    }

    /// z_o, z_c and Θ for the orbital right-hand side `gradient` over the
    /// packed pairs (the module's steps), into `z_o`, `z_c` (the full
    /// layout, root r's from `r L`) and `theta` (Θ_sr for r < s in
    /// [`rotating_pairs`]' order), on `relaxed`, H̃ over the roots and
    /// weights it was built at, with `diagonal` H's diagonal over the
    /// pairs (the head of [`Hessian::new`](crate::hessian::Hessian::new)'s
    /// host), until the true residual is at or under `tolerance`, or the
    /// restart's floor.
    ///
    /// # Errors
    /// `pcg`'s `Divergence` when H̃ is not positive along a direction, its
    /// `MaxIterationsExceeded` past 200 products, or a product's, an
    /// enqueue's or a read's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host
    /// end with it.
    #[debug_requires(
        le!(self.count, gradient.len())
            && le!(self.count, diagonal.len())
            && le!(self.count, z_o.len()),
        "the gradient, the diagonal and z_o hold the pairs"
    )]
    #[debug_requires(
        eq!(relaxed.weights.len(), self.roots)
            && eq!(theta.len(), self.roots * (self.roots - 1) / 2),
        "H̃ is over the layout's roots, and theta holds a rotation a pair"
    )]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[allow(
        clippy::too_many_arguments,
        reason = "the system, its stop and its three results"
    )]
    pub fn solve(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        (gradient, diagonal): (&Part<'_, f64>, &[f64]),
        tolerance: f64,
        (z_o, z_c): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>),
        theta: &mut [f64],
    ) -> Result<Solved> {
        let Tenants {
            count,
            roots,
            solver,
            rhs,
            inverse,
            step,
            product,
            h_pairs,
            h_along,
            ..
        } = self;
        let (n, r) = (*count, *roots);
        // `Pcg::new`'s contract held `count` within an i32.
        let ni = n as i32;
        let mut residual = [0.0];

        // −b, and the preconditioner from the host's diagonal.
        let gpu = held.gpu(GPU0);
        let b = part(gradient, 0, n);
        gpu.geam(OP_N, OP_N, ni, 1, -1.0, &b, ni, 0.0, &b, ni, rhs, ni)?;
        precondition(held, inverse, h_pairs, &diagonal[..n])?;

        // H̃'s products at the relaxed stop while a `pcg` runs, the last
        // one's at z among them (the module's "Inexact products"), its
        // response deflated after the first ("Deflation").
        let mut z = part_mut(z_o, 0, n);
        relaxed.deflate();
        relaxed.relax(true);
        let solved = solver.solve(
            held,
            "the Z-vector",
            (&*rhs, &*inverse),
            &mut z,
            (tolerance, MAX_PRODUCTS, false),
            &mut residual,
            relaxed,
        );
        relaxed.relax(false);
        let (sweeps, _) = solved?;
        let mut products = sweeps + 1;

        // The restart: H̃ Δ = −(H̃ z + b) to f t, z += Δ, and the true
        // residual from one more product.
        let left = MAX_PRODUCTS.saturating_sub(sweeps);
        if residual[0] > tolerance && residual[0] <= (2.0 - RESTART) * tolerance && left > 0 {
            let gpu = held.gpu(GPU0);
            let missed = solver.residual(1);
            gpu.geam(
                OP_N, OP_N, ni, 1, -1.0, &missed, ni, 0.0, &missed, ni, product, ni,
            )?;
            relaxed.relax(true);
            let solved = solver.solve(
                held,
                "the Z-vector's restart",
                (&*product, &*inverse),
                step,
                (RESTART * tolerance, left, false),
                &mut residual,
                relaxed,
            );
            relaxed.relax(false);
            let (more, _) = solved?;
            let gpu = held.gpu(GPU0);
            gpu.geam(OP_N, OP_N, ni, 1, 1.0, &z, ni, 1.0, &*step, ni, product, ni)?;
            gpu.stream().copy_device(&mut z, &*product)?;
            relaxed.apply(
                held,
                &[0],
                &part(&z, 0, n),
                &mut part_mut(product, 0, n),
                false,
            )?;
            let gpu = held.gpu(GPU0);
            gpu.geam(
                OP_N, OP_N, ni, 1, 1.0, &*product, ni, -1.0, &*rhs, ni, step, ni,
            )?;
            let host = h_pairs.take().expect("the host end is home");
            let host = turn_read!(gpu.stream().download(host, &part(&*step, 0, n))?)?;
            residual[0] = host[..n].iter().map(|v| v * v).sum::<f64>().sqrt();
            *h_pairs = Some(host);
            products += more + 2;
        }

        // z_c, and Θ from δ's part along the roots.
        relaxed.delta(held, 0, z_c, &mut h_along[..r * r])?;
        let along = |s: usize, of: usize| h_along[s + r * of];
        for ((at, (low, high)), rotates) in (0..r)
            .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
            .enumerate()
            .zip(rotating_pairs(relaxed.weights))
        {
            theta[at] = match rotates {
                true => 0.5 * (along(high, low) - along(low, high)),
                false => 0.0,
            };
        }
        Ok(Solved {
            products,
            residual: residual[0],
        })
    }
}

/// A column's unreduced residual above this is refused: the inner CI
/// solves inside H̃ can stop on a direction `H₀ − E_r` is not positive
/// along, and the CP equations are checked on what nothing inner stands
/// in for.
const UNREDUCED_CEILING: f64 = 1e-6;
/// The share of the block solve's tolerance t that each of its two solves,
/// the CI rows' w and H̃'s λ_o, stops at. A column's unreduced residual is
/// `‖r‖² = r_o² + ‖e_w + e_δ‖² + r_Θ²`: the orbital rows are H̃'s true
/// residual r_o, the CI rows w's e_w plus the inner CI responses' e_δ, and
/// the rotation rows r_Θ the roots' own residual against λ_c, which the
/// refinements remove (the module's "The block solve", 6.). Each at t the
/// norm reaches
/// √2 t; at t / 2 it is under t while ‖e_δ‖ ≤ (√3 − 1) t / 2, about
/// 0.37 t (`docs/casscf_hessian.md`, "The bound on the response
/// tolerance").
const UNREDUCED_SHARE: f64 = 0.5;
/// That room for e_δ, `(√3 − 1) / 2` of t: H̃'s products bound each
/// column's inner CI responses' error by it, at the column's own size,
/// while the columns solve (`RelaxedHessian`'s bound), so it holds by
/// construction for a column of any norm.
const INNER_SHARE: f64 = 0.366_025_403_784_438_6;
/// The probe's Rayleigh quotient at or under this share of max diag(H)
/// calls H̃ singular: each product's CI response leaves H̃ known to about
/// 1e-8 of ‖H‖ ≥ max diag(H) (`cpp-final:src/hessian`, "A
/// singular H̃").
const PROBE_BAR: f64 = 1e-8;
/// The refinements of the block solve past its first pass, at fixed
/// weights and in either dynamic orientation (the module's "The block
/// solve", 6.): each is the solve again for the unreduced residual r,
/// `λ += Δ`, and removes the rotation rows' share of the roots' own
/// residual (all of it in one), and with dynamic weights shrinks
/// the roots'
/// Z-vectors' share of λ's residual by `‖E_Z W′ᵀ (1 + M W′ᵀ)⁻¹ Gᵀ A⁻¹‖`
/// (W′ in W′ᵀ's place in the CP orientation), about ‖E_Z‖ times
/// W′'s and G's order (7.0e-9 to 8.6e-12 in one, the water with the
/// roots at 1e-7); the rest are for a residual the first leaves above the
/// tolerance.
const REFINEMENTS: usize = 3;
/// The probe's seed: s is the same on every run.
const PROBE_SEED: u64 = 978;
/// The probe column's stop: its residual at or under this over `√n`, n
/// the pairs, of its unit s (the module's "The block solve", 2.). From
/// zero, PCG's residual is orthogonal to the space its iterate lies in,
/// so `u_kᵀ H̃ u_k = −u_kᵀ s` and ρ_k is a Rayleigh quotient of H̃ at
/// every iterate, at least λ_min(H̃). It comes down to λ_min only once
/// u_k holds the near-null direction v, whose coefficient in s is about
/// `1 / √n` for a random unit s: with the residual within 1e-2 of that,
/// u_k's part along v is within about 1e-2 of the solution's, and ρ_k
/// within about that share of the converged one, ample against a bar at
/// 1e-8 of max diag(H).
const PROBE_RESIDUAL: f64 = 1e-2;
/// The probe column's CI response inside each product of H̃, relative to
/// each right-hand side ([`RelaxedHessian::response_tolerance`]'s
/// sense), where H̃'s own is tighter. A response solved to τ of its
/// right-hand side leaves each product H̃'s within about τ ‖H‖, so ρ, a
/// Rayleigh quotient of the products, within about τ ‖H‖ of H̃'s; the bar
/// is 1e-8 of max diag(H) ≤ ‖H‖ because that is what the default
/// response, 1e-8, resolves ([`PROBE_BAR`]). At τ = 1e-8 ρ is known to
/// the bar's own resolution, and a tighter τ (the Z-vector's 1e-2 of its
/// tolerance, 1e-10 at the floor) buys digits of ρ no decision reads.
/// The solve's own stop, 1e-2 / √n of a unit s, is far above that error.
const PROBE_RESPONSE: f64 = 1e-8;

/// The probe's fixed unit right-hand side over `n` pairs, into `into`:
/// splitmix64's uniform numbers in [−1, 1), normalized.
fn probe(into: &mut [f64]) {
    let mut state = PROBE_SEED;
    for v in into.iter_mut() {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        // The top 53 bits as a double in [0, 1), then [−1, 1).
        *v = 2.0 * ((z >> 11) as f64 / (1_u64 << 53) as f64) - 1.0;
    }
    let norm = into.iter().map(|v| v * v).sum::<f64>().sqrt();
    for v in into.iter_mut() {
        *v /= norm;
    }
}

/// The probe column (the module's "The block solve", 2.), the one check
/// of H̃'s curvature both solves run: H̃ u = −s for [`probe`]'s s over
/// the `s.len()` pairs, by `solver` on `relaxed` from zero, preconditioned
/// by `inverse`, to the looser of [`PROBE_RESIDUAL`] over `√n` and
/// `tolerance`, each product's CI response at [`PROBE_RESPONSE`] or
/// H̃'s own stop if looser, −s in `minus` and u in `u`, the reads through `h_io`;
/// ρ = −u·s / u·u back, over `diagonal` H's over the pairs, its
/// products said at debug and ρ left on `relaxed`; with ρ already there,
/// that ρ back and no product.
///
/// # Errors
/// `Divergence` for a singular or saddle H̃: ρ at or under 1e-8 of max
/// diag(H), or the solve meeting a direction H̃ is not positive along
/// (naming its `p·Ap` and column) or 200 products; a product's, an
/// enqueue's or a read's failure.
///
/// # Panics
/// If an earlier read through `h_io` failed, which took the host end
/// with it.
fn probe_column(
    solver: &mut Solver<'_>,
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    (minus, inverse, u): (
        &mut PartMut<'_, f64>,
        &impl DeviceSlice<f64>,
        &mut PartMut<'_, f64>,
    ),
    (diagonal, tolerance): (&[f64], f64),
    (s, h_io): (&mut [f64], &mut Option<PinnedScratch<'_, f64>>),
) -> Result<f64> {
    let n = s.len();
    // H̃ probed once already: the same solve on the same operator.
    if let Some(rho) = relaxed.rho {
        log::debug!("H̃'s probe column: ρ {rho:.3e} reused, no products");
        return Ok(rho);
    }
    probe(s);
    // The probe's first product harvests the response's deflation
    // ("Deflation").
    relaxed.deflate();
    let gpu = held.gpu(GPU0);
    let mut host = home(h_io, "probe column's reads");
    for (to, v) in host.iter_mut().zip(s.iter()) {
        *to = -v;
    }
    host = turn_read!(gpu.stream().upload(&mut part_mut(minus, 0, n), host)?)?;
    *h_io = Some(host);
    let singular = |e: Error| match e.kind {
        ErrorKind::Divergence | ErrorKind::MaxIterationsExceeded => Error::divergence(format!(
            "mcscf: the CI-relaxed Hessian H̃ is singular or not positive, a saddle of the \
             averaged energy: {}",
            e.message
        )),
        _ => e,
    };
    let stop = (PROBE_RESIDUAL / (n as f64).sqrt()).max(tolerance);
    // The products' CI response at the bar's resolution, H̃'s own back after.
    let response = relaxed.tolerance;
    relaxed.tolerance = response.max(PROBE_RESPONSE);
    let solved = solver.solve(
        held,
        "H̃'s probe column",
        (&part(minus, 0, n), inverse),
        &mut part_mut(u, 0, n),
        (stop, MAX_PRODUCTS, false),
        &mut [0.0],
        relaxed,
    );
    relaxed.tolerance = response;
    let (sweeps, _) = solved.map_err(singular)?;
    let gpu = held.gpu(GPU0);
    let host = home(h_io, "probe column's reads");
    let host = turn_read!(gpu.stream().download(host, &part(u, 0, n))?)?;
    let (us, uu) = (host[..n].iter().zip(s.iter()))
        .fold((0.0, 0.0), |(us, uu), (u, s)| (us + u * s, uu + u * u));
    *h_io = Some(host);
    let rho = -us / uu;
    let bar = PROBE_BAR * diagonal[..n].iter().fold(0.0_f64, |l, d| l.max(*d));
    if rho.is_nan() || rho <= bar {
        return Err(Error::divergence(format!(
            "mcscf: the CI-relaxed Hessian H̃ is singular: the probe column's Rayleigh quotient \
             {rho:.3e} is not above the bar {bar:.3e}, 1e-8 of max diag(H)"
        )));
    }
    log::debug!(
        "H̃'s probe column: ρ {rho:.3e} over the bar {bar:.3e} after {} products, its stop \
         {stop:.1e}",
        sweeps + 1
    );
    relaxed.rho = Some(rho);
    Ok(rho)
}

/// The preconditioner `1 / diag(H)` (a pair under 1e-8 left unscaled)
/// from `diagonal` into `inverse`, through the host end `h_io`.
///
/// # Errors
/// The upload's failure.
///
/// # Panics
/// If an earlier read through `h_io` failed, which took the host end
/// with it.
fn precondition(
    held: &mut Held<'_>,
    inverse: &mut DeviceScratch<'_, f64>,
    h_io: &mut Option<PinnedScratch<'_, f64>>,
    diagonal: &[f64],
) -> Status {
    let mut host = home(h_io, "preconditioner's upload");
    for (to, d) in host.iter_mut().zip(diagonal) {
        *to = if *d > DIAGONAL_FLOOR { 1.0 / d } else { 1.0 };
    }
    *h_io = Some(turn_read!(held.gpu(GPU0).stream().upload(inverse, host)?)?);
    Ok(())
}

/// The pairs r < s of `weights`' roots, in [`rotating_pairs`]' order, with
/// their place among every pair: (place, r, s) for each rotating one.
fn rotations(weights: &[f64]) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    let r = weights.len();
    (0..r)
        .flat_map(move |low| (low + 1..r).map(move |high| (low, high)))
        .zip(rotating_pairs(weights))
        .enumerate()
        .filter_map(|(at, ((low, high), rotates))| rotates.then_some((at, low, high)))
}

/// The caller's right-hand side for the columns `start..start + kb` in
/// the solve's coordinates (the module's "The block solve"): `b` over the
/// `n` pairs and −y = −b_c,r / (2 w_r) over the CI rows, roots `full`
/// long, up through `h_io`, and t_sr = b_Θ,sr / (2 (w_r − w_s)) into `t`.
///
/// # Errors
/// An upload's failure.
///
/// # Panics
/// If an earlier read through `h_io` failed, which took the host end
/// with it.
fn rows(
    held: &mut Held<'_>,
    h_io: &mut Option<PinnedScratch<'_, f64>>,
    (b, minus_y): (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    rhs: (&[f64], &[f64], &[f64]),
    (start, kb, n, full): (usize, usize, usize, usize),
    weights: &[f64],
    t: &mut [f64],
) -> Status {
    let (l, p) = (weights.len() * full, rotations(weights).count());
    let (nk, lk) = (n * kb, l * kb);
    let gpu = held.gpu(GPU0);
    let mut host = home(h_io, "block solve's reads");
    host[..nk].copy_from_slice(&rhs.0[start * n..][..nk]);
    host = turn_read!(gpu.stream().upload(&mut part_mut(b, 0, nk), host)?)?;
    for (at, (to, v)) in host[..lk].iter_mut().zip(&rhs.1[start * l..]).enumerate() {
        *to = -v / (2.0 * weights[(at % l) / full]);
    }
    host = turn_read!(gpu.stream().upload(&mut part_mut(minus_y, 0, lk), host)?)?;
    *h_io = Some(host);
    for j in 0..kb {
        for (place, (_, low, high)) in rotations(weights).enumerate() {
            let at = j * p + place;
            t[at] = rhs.2[start * p + at] / (2.0 * (weights[low] - weights[high]));
        }
    }
    Ok(())
}

/// The block solve's host work: Θ's inputs, products and results (five
/// of `P k`, P the pairs of roots), the rotations' gaps (P), δ's part
/// along the roots (R²), the probe (`count`), a residual a column (k),
/// and Woodbury's matrices and vectors (`3 R² + R + 2 R k`).
fn block_work_len(count: usize, roots: usize, k: usize) -> usize {
    let p = roots * (roots - 1) / 2;
    5 * p * k + p + roots * roots + count + k + 3 * roots * roots + roots + 2 * roots * k
}

/// The block solve's tenants of the caller's scratch past H̃'s own, for
/// batches of at most `k` columns: the one layout `mem_budget` declares
/// and the body carves ([`BlockSpans::carve`]).
pub struct BlockSpans {
    count: usize,
    roots: usize,
    full: usize,
    k: usize,
    pcg: Pcg,
    orbital: [Span<f64>; 5],
    ci: [Span<f64>; 4],
    inverse: Span<f64>,
    dots: Span<f64>,
    h_io: Span<f64>,
    h_work: Span<f64>,
}

/// The block solve's tenants carved from a lease for one body
/// ([`BlockSpans::carve`]): it solves batch after batch in them.
pub struct BlockTenants<'a> {
    count: usize,
    roots: usize,
    full: usize,
    k: usize,
    solver: Solver<'a>,
    /// Over the pairs, `count k` each: b, −b̃ (then the orbital
    /// residual), λ_o, zeros and a product's orbital rows.
    orbital: [DeviceScratch<'a, f64>; 5],
    /// Over the CI rows, `R L k` each: −y, w (then the CI residual), λ_c
    /// and a product's CI rows.
    ci: [DeviceScratch<'a, f64>; 4],
    inverse: DeviceScratch<'a, f64>,
    dots: DeviceScratch<'a, f64>,
    h_io: Option<PinnedScratch<'a, f64>>,
    h_work: PinnedScratch<'a, f64>,
}

/// What a dynamically weighted average adds to the CP operator, the
/// rank-R `G W′ Gᵀ` (`docs/casscf_hessian.md`, "Dynamic weights"): the
/// weights and the roots' energies W′ is taken at, G the roots' orbital
/// gradients over the pairs side by side (`count R`), and the roots'
/// Z-vectors z_r = −Y_r = −A⁻¹ g_r as
/// [`dynamic_response::Tenants::solve`](crate::dynamic_response::Tenants::solve)
/// leaves them: z_o (`count R`), z_c (a root's `R L` block a root) and Θ
/// (`R (R − 1) / 2` a root, every pair).
pub struct Dynamic<'d> {
    /// The weight function and the energies at which W′ is taken.
    pub weights: (DynamicWeights, &'d [f64]),
    /// G, the roots' orbital gradients.
    pub gradients: Part<'d, f64>,
    /// The roots' z_o, z_c and Θ.
    pub z: (Part<'d, f64>, Part<'d, f64>, &'d [f64]),
}

/// The block solve's results, the caller's host stacks over its columns:
/// λ_o over the pairs (`count` a column), λ_c (`R L` a column, root r's
/// from `r L`, the full layout), Θ (a rotating pair a column, in
/// [`rotating_pairs`]' order), and each column's products of H̃ and its
/// unreduced residual.
pub struct Lambda<'s> {
    /// λ_o.
    pub orbital: &'s mut [f64],
    /// λ_c.
    pub ci: &'s mut [f64],
    /// Θ.
    pub theta: &'s mut [f64],
    /// The products of H̃ each column took, its true residual's among them.
    pub products: &'s mut [usize],
    /// Each column's unreduced residual.
    pub residuals: &'s mut [f64],
}

impl BlockSpans {
    /// The block solve's tenants after what `device` and `pinned` already
    /// hold, for `count` packed pairs, `n_roots` roots whose CI vectors
    /// are `full` long in the full layout, and batches of at most `k`
    /// columns. On gpu0: five blocks of `count k` and four of `R L k`
    /// (`L = full`), the preconditioner (`count`) and the dots (`2 k + R²
    /// + 2 R k`), then [`Pcg::new`]'s at order `count` and `k` columns.
    /// w's solve takes H̃'s ([`RelaxedHessian::respond`]). Pinned: the
    /// reads' host end and the host's work. H̃'s own are
    /// [`Response::new`](crate::relaxed_hessian::Response::new)'s at `k`
    /// columns.
    #[debug_requires(
        le!(1, count) && le!(1, n_roots) && le!(1, full) && le!(1, k),
        "a pair, a root, a determinant and a column"
    )]
    pub fn new(
        device: &mut Layout,
        pinned: &mut Layout,
        (count, n_roots, full): (usize, usize, usize),
        k: usize,
    ) -> BlockSpans {
        let rows = n_roots * full;
        let dots = 2 * k + n_roots * n_roots + 2 * n_roots * k;
        BlockSpans {
            count,
            roots: n_roots,
            full,
            k,
            pcg: Pcg::new(device, pinned, count, k),
            orbital: [(); 5].map(|()| device.span(count * k)),
            ci: [(); 4].map(|()| device.span(rows * k)),
            inverse: device.span(count),
            dots: device.span(dots),
            h_io: pinned.span((count * k).max(rows * k).max(dots)),
            h_work: pinned.span(block_work_len(count, n_roots, k)),
        }
    }

    /// The tenants carved from `scratch` on gpu0, once for the body.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[must_use]
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> BlockTenants<'a> {
        let dev = |span| scratch.device(GPU0, span);
        BlockTenants {
            count: self.count,
            roots: self.roots,
            full: self.full,
            k: self.k,
            solver: self.pcg.carve(scratch),
            orbital: self.orbital.map(dev),
            ci: self.ci.map(dev),
            inverse: dev(self.inverse),
            dots: dev(self.dots),
            h_io: Some(scratch.pinned(GPU0, self.h_io)),
            h_work: scratch.pinned(GPU0, self.h_work),
        }
    }
}

impl BlockTenants<'_> {
    /// λ for the columns of the CP-CASSCF's right-hand side `rhs` (the
    /// module's "The block solve"), on `relaxed`, H̃ at the weights it was
    /// built at, each positive, laid out for at least the layout's `k`
    /// columns, with `diagonal` H's diagonal over the pairs; each column's
    /// CI rows' solve and H̃'s to half `tolerance` on their true residuals,
    /// and H̃'s inner CI responses meanwhile to the room that leaves them,
    /// (√3 − 1) / 2 of `tolerance` at the column's own size, so that at
    /// fixed weights its unreduced residual is under `tolerance` for a
    /// column of any norm, then checked on the unreduced equations, a
    /// column above `tolerance` refined on its residual at most three
    /// times (the module's "The block solve", 6.). `rhs` is the
    /// energy's rows, as [`derivative::Stacks`](crate::derivative::Stacks)
    /// holds them, a column after another: over the pairs (`count`), each
    /// root's CI rows `2 w_r Q H^x c_r` off every root in the full layout
    /// (`R L`), and `2 (w_r − w_s) H^x_rs` a rotating pair ([`rotating_pairs`]); the
    /// solve's rows are those over `2 w_r` and `2 (w_r − w_s)`. With
    /// `dynamic` the operator is `A + G W′ Gᵀ`, by Woodbury, and the
    /// refinements also shrink the roots' Z-vectors' share, which may
    /// stand above `tolerance`. From `start`, λ₀ laid out as `rhs` in the
    /// solve's coordinates (`into`'s), when given (the module's "The block
    /// solve", a start). Into `into`'s stacks; the
    /// probe column's Rayleigh quotient ρ back, an earlier solve's on
    /// `relaxed`, or the one handed to it, with no product (the module's
    /// "The block solve", 2.).
    ///
    /// # Errors
    /// `Divergence` for a singular H̃ (the probe's ρ at or under 1e-8 of
    /// max diag(H), or its solve meeting a direction H̃ is not positive
    /// along or 200 products), for a column's solve meeting such a
    /// direction (a saddle), or for a column whose unreduced residual is
    /// above 1e-6, naming it; `MaxIterationsExceeded` for a column past 200
    /// products; `Numerical` naming β for a singular `1 + M W′`; a
    /// product's, an enqueue's or a read's failure.
    ///
    /// # Panics
    /// If an earlier read through the tenants failed, which took a host
    /// end with it.
    #[debug_requires(
        eq!(relaxed.weights.len(), self.roots) && relaxed.weights.iter().all(|w| *w > 0.0),
        "H̃ is over the layout's roots, each of positive weight"
    )]
    #[debug_requires(
        le!(1, into.products.len())
            && eq!(rhs.0.len(), into.products.len() * self.count)
            && eq!(rhs.1.len(), into.products.len() * self.roots * self.full)
            && eq!(
                rhs.2.len(),
                into.products.len() * rotating_pairs(relaxed.weights).filter(|&p| p).count()
            )
            && eq!(into.orbital.len(), rhs.0.len())
            && eq!(into.ci.len(), rhs.1.len())
            && eq!(into.theta.len(), rhs.2.len())
            && eq!(into.residuals.len(), into.products.len()),
        "a column of pairs, CI rows and rotations a column, in and out"
    )]
    #[debug_requires(le!(self.count, diagonal.len()), "the diagonal holds the pairs")]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        start.is_none_or(|(o, c, t)| o.len() == rhs.0.len()
            && c.len() == rhs.1.len()
            && t.len() == rhs.2.len()),
        "a start is laid out as the right-hand side"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the system, its stop, the dynamic weights' term, the start and the results"
    )]
    pub fn solve(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        rhs: (&[f64], &[f64], &[f64]),
        diagonal: &[f64],
        tolerance: f64,
        dynamic: Option<&Dynamic<'_>>,
        start: Option<(&[f64], &[f64], &[f64])>,
        into: &mut Lambda<'_>,
    ) -> Result<f64> {
        let oriented = dynamic.map(|d| (d, false));
        self.oriented(
            held,
            relaxed,
            rhs,
            (diagonal, tolerance),
            oriented,
            start,
            into,
        )
    }

    /// [`Self::solve`] with the dynamic weights' term in the gradient's
    /// orientation, `A + G W′ᵀ Gᵀ` (the module's "The block solve", step
    /// 4): the multipliers of a functional whose orbital rows `rhs` holds,
    /// b̃ = b + G q with q the functional's explicit weight derivative
    /// contracted with W′ᵀ, at a dynamically weighted average. Gᵀ λ_o is
    /// then a of `(1 + M W′ᵀ) a = Gᵀ λ₀`, and the mix's correction u = W′ᵀ a.
    /// A column whose unreduced residual is above `tolerance` is refined
    /// on it, at most three times (the module's "The block solve", 6.), so
    /// the roots' Z-vectors may stand above `tolerance`.
    ///
    /// # Errors
    /// [`Self::solve`]'s, `Numerical` naming β for a singular `1 + M W′ᵀ`.
    ///
    /// # Panics
    /// [`Self::solve`]'s.
    #[debug_requires(
        eq!(relaxed.weights.len(), self.roots) && relaxed.weights.iter().all(|w| *w > 0.0),
        "H̃ is over the layout's roots, each of positive weight"
    )]
    #[debug_requires(
        le!(1, into.products.len())
            && eq!(rhs.0.len(), into.products.len() * self.count)
            && eq!(rhs.1.len(), into.products.len() * self.roots * self.full)
            && eq!(
                rhs.2.len(),
                into.products.len() * rotating_pairs(relaxed.weights).filter(|&p| p).count()
            )
            && eq!(into.orbital.len(), rhs.0.len())
            && eq!(into.ci.len(), rhs.1.len())
            && eq!(into.theta.len(), rhs.2.len())
            && eq!(into.residuals.len(), into.products.len()),
        "a column of pairs, CI rows and rotations a column, in and out"
    )]
    #[debug_requires(le!(self.count, diagonal.len()), "the diagonal holds the pairs")]
    #[debug_requires(tolerance > 0.0, "a positive tolerance")]
    #[debug_requires(
        start.is_none_or(|(o, c, t)| o.len() == rhs.0.len()
            && c.len() == rhs.1.len()
            && t.len() == rhs.2.len()),
        "a start is laid out as the right-hand side"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the system, its stop, the dynamic weights' term, the start and the results"
    )]
    pub fn solve_transposed(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        rhs: (&[f64], &[f64], &[f64]),
        diagonal: &[f64],
        tolerance: f64,
        dynamic: &Dynamic<'_>,
        start: Option<(&[f64], &[f64], &[f64])>,
        into: &mut Lambda<'_>,
    ) -> Result<f64> {
        let oriented = Some((dynamic, true));
        self.oriented(
            held,
            relaxed,
            rhs,
            (diagonal, tolerance),
            oriented,
            start,
            into,
        )
    }

    /// [`Self::solve`]'s and [`Self::solve_transposed`]'s body, the
    /// dynamic weights' term W′ᵀ in W′'s place when `dynamic`'s flag is
    /// set, from `start` when given.
    #[allow(clippy::too_many_lines, reason = "the solve, step by step")]
    #[allow(
        clippy::too_many_arguments,
        reason = "the system, its stop, the dynamic weights' term, the start and the results"
    )]
    fn oriented(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        rhs: (&[f64], &[f64], &[f64]),
        (diagonal, tolerance): (&[f64], f64),
        dynamic: Option<(&Dynamic<'_>, bool)>,
        start: Option<(&[f64], &[f64], &[f64])>,
        into: &mut Lambda<'_>,
    ) -> Result<f64> {
        let BlockTenants {
            count,
            roots,
            full,
            k,
            solver,
            orbital,
            ci,
            inverse,
            dots,
            h_io,
            h_work,
        } = self;
        let [b, minus, lambda_o, zeros, y_o] = orbital;
        let [minus_y, w, lambda_c, y_c] = ci;
        let (n, r, k) = (*count, *roots, *k);
        let l = r * *full;
        let weights: &[f64] = relaxed.weights;
        let p = rotating_pairs(weights).filter(|&q| q).count();
        let columns = into.products.len();
        // `Pcg::new`'s contracts held count k and R L k within an i32.
        let (ni, li, ri) = (n as i32, l as i32, r as i32);

        let pk = p * k;
        let (zero_theta, rest) = h_work.split_at_mut(pk);
        let (y_theta, rest) = rest.split_at_mut(pk);
        let (t, rest) = rest.split_at_mut(pk);
        let (theta_w, rest) = rest.split_at_mut(pk);
        let (theta, rest) = rest.split_at_mut(pk);
        let (gaps, rest) = rest.split_at_mut(p);
        let (along, rest) = rest.split_at_mut(r * r);
        let (s, rest) = rest.split_at_mut(n);
        let (residuals, rest) = rest.split_at_mut(k);
        let (m, rest) = rest.split_at_mut(r * r);
        let (lu, rest) = rest.split_at_mut(r * r);
        let (x, rest) = rest.split_at_mut(r);
        let (w_prime, rest) = rest.split_at_mut(r * r);
        let (gl, c) = rest.split_at_mut(r * k);
        zero_theta.fill(0.0);

        // The preconditioner and the zeros.
        precondition(held, inverse, h_io, &diagonal[..n])?;
        let gpu = held.gpu(GPU0);
        gpu.stream().zero(zeros)?;

        // The rotations' gaps E_s − E_r, the rotation rows' diagonal: one
        // coupled product at Θ = 1, x_o and x_c zero.
        if p > 0 {
            gpu.stream().zero(&mut part_mut(w, 0, l))?;
            let ones_theta = &mut theta_w[..p];
            ones_theta.fill(1.0);
            relaxed.apply_coupled(
                held,
                1,
                (&part(zeros, 0, n), &part(w, 0, l), ones_theta),
                (
                    &mut part_mut(y_o, 0, n),
                    &mut part_mut(y_c, 0, l),
                    &mut gaps[..p],
                ),
            )?;
        }

        // The probe column: H̃ u = −s, its Rayleigh quotient ρ.
        let rho = probe_column(
            solver,
            held,
            relaxed,
            (
                &mut part_mut(minus, 0, n),
                &*inverse,
                &mut part_mut(lambda_o, 0, n),
            ),
            (&diagonal[..n], tolerance),
            (s, h_io),
        )?;
        // With ρ handed in no probe product ran: the columns' first
        // harvests the deflation ("Deflation").
        relaxed.deflate();

        // W′, or W′ᵀ transposed, at the dynamic weights.
        if let Some((d, transposed)) = dynamic {
            let jacobian = d.weights.0.jacobian(d.weights.1);
            for (at, to) in w_prime.iter_mut().enumerate() {
                let (row, col) = (at % r, at / r);
                *to = if transposed {
                    jacobian[col + r * row]
                } else {
                    jacobian[at]
                };
            }
        }

        // From a start, its pass makes no solve and the corrections after
        // it are refinements, one more than from zero.
        let passes = REFINEMENTS + usize::from(start.is_some());
        for first in (0..columns).step_by(k) {
            let kb = k.min(columns - first);
            let (nk, lk, pb) = (n * kb, l * kb, p * kb);
            let kbi = kb as i32;
            into.products[first..first + kb].fill(0);
            for pass in 0..=passes {
                let started = pass == 0 && start.is_some();
                // b and −y up, t on the host: the caller's rows on the first
                // pass, the unreduced residual's after it (b = r_o, −y = −r_c,
                // t = r_Θ, the solve's coordinates); Θ^w = −t / (E_s − E_r).
                if pass == 0 {
                    rows(
                        held,
                        h_io,
                        (b, minus_y),
                        rhs,
                        (first, kb, n, *full),
                        weights,
                        t,
                    )?;
                } else {
                    let stream = held.gpu(GPU0).stream();
                    stream.copy_device(&mut part_mut(b, 0, nk), &part(minus, 0, nk))?;
                    held.gpu(GPU0).geam(
                        OP_N,
                        OP_N,
                        li,
                        kbi,
                        -1.0,
                        &part(w, 0, lk),
                        li,
                        0.0,
                        &part(w, 0, lk),
                        li,
                        &mut part_mut(minus_y, 0, lk),
                        li,
                    )?;
                    for (to, rotated) in t[..pb].iter_mut().zip(&y_theta[..pb]) {
                        *to += rotated;
                    }
                }
                for j in 0..kb {
                    for place in 0..p {
                        theta_w[j * p + place] = -t[j * p + place] / gaps[place];
                    }
                }

                if started {
                    // λ = the start, its unreduced residual below.
                    let (orbital, ci, rotation) = start.expect("a start");
                    let gpu = held.gpu(GPU0);
                    let mut host = home(h_io, "block solve's reads");
                    host[..nk].copy_from_slice(&orbital[first * n..][..nk]);
                    host = turn_read!(gpu.stream().upload(&mut part_mut(lambda_o, 0, nk), host)?)?;
                    host[..lk].copy_from_slice(&ci[first * l..][..lk]);
                    host = turn_read!(gpu.stream().upload(&mut part_mut(lambda_c, 0, lk), host)?)?;
                    *h_io = Some(host);
                    theta[..pb].copy_from_slice(&rotation[first * p..][..pb]);
                } else {
                    // w = −(H₀ − E_r)⁻¹ P y_r: the coupled product's CI rows at
                    // x_o = 0 solved for −y, with no J/K call.
                    let any_ci = pass > 0 || rhs.1[first * l..][..lk].iter().any(|v| *v != 0.0);
                    if any_ci {
                        relaxed.respond(
                            held,
                            kb,
                            &part(minus_y, 0, lk),
                            &mut part_mut(w, 0, lk),
                            UNREDUCED_SHARE * tolerance,
                        )?;
                    } else {
                        held.gpu(GPU0).stream().zero(&mut part_mut(w, 0, lk))?;
                    }

                    // −b̃ = −(b + H_oc (w + Θ^w)).
                    if any_ci || theta_w[..pb].iter().any(|v| *v != 0.0) {
                        relaxed.apply_coupled(
                            held,
                            kb,
                            (&part(zeros, 0, nk), &part(w, 0, lk), &theta_w[..pb]),
                            (
                                &mut part_mut(y_o, 0, nk),
                                &mut part_mut(y_c, 0, lk),
                                &mut y_theta[..pb],
                            ),
                        )?;
                    } else {
                        held.gpu(GPU0).stream().zero(&mut part_mut(y_o, 0, nk))?;
                    }
                    held.gpu(GPU0).geam(
                        OP_N,
                        OP_N,
                        ni,
                        kbi,
                        -1.0,
                        &part(b, 0, nk),
                        ni,
                        -1.0,
                        &part(y_o, 0, nk),
                        ni,
                        &mut part_mut(minus, 0, nk),
                        ni,
                    )?;

                    // λ_o: H̃ λ_o = −b̃, each column's products counted, H̃'s
                    // products bounding e_δ meanwhile (the last one's δ is λ_c's).
                    relaxed.bound = INNER_SHARE * tolerance;
                    relaxed.relax(true);
                    let products = &mut into.products[first..first + kb];
                    let mut counted = |held: &mut Held<'_>,
                                       block: &[usize],
                                       input: &Part<'_, f64>,
                                       output: &mut PartMut<'_, f64>,
                                       fp32: bool|
                     -> Status {
                        for &j in block {
                            products[j] += 1;
                        }
                        relaxed.apply(held, block, input, output, fp32)
                    };
                    let solved = solver.solve(
                        held,
                        "the CP-CASSCF's columns",
                        (&part(minus, 0, nk), &*inverse),
                        &mut part_mut(lambda_o, 0, nk),
                        (UNREDUCED_SHARE * tolerance, MAX_PRODUCTS, false),
                        &mut residuals[..kb],
                        &mut counted,
                    );
                    relaxed.bound = f64::INFINITY;
                    relaxed.relax(false);
                    solved?;

                    // λ_c = δ + w, and Θ off δ's part along the roots plus Θ^w:
                    // the last product was at λ_o, every column.
                    for j in 0..kb {
                        relaxed.delta(held, j, &mut part_mut(y_c, j * l, l), along)?;
                        for (place, (_, low, high)) in rotations(weights).enumerate() {
                            let at = j * p + place;
                            theta[at] =
                                0.5 * (along[high + r * low] - along[low + r * high]) + theta_w[at];
                        }
                    }
                    held.gpu(GPU0).geam(
                        OP_N,
                        OP_N,
                        li,
                        kbi,
                        1.0,
                        &part(y_c, 0, lk),
                        li,
                        1.0,
                        &part(w, 0, lk),
                        li,
                        &mut part_mut(lambda_c, 0, lk),
                        li,
                    )?;

                    // Dynamic weights: λ = λ₀ − Y W′ β, (1 + M W′) β = Gᵀ λ₀, M =
                    // GᵀY, Y = −Z; transposed, W′ᵀ in W′'s place.
                    if let Some((d, _)) = dynamic {
                        let (z_o, z_c, z_theta) = d.z;
                        let gpu = held.gpu(GPU0);
                        gpu.gemm(
                            OP_T,
                            OP_N,
                            ri,
                            kbi,
                            ni,
                            1.0,
                            &d.gradients,
                            ni,
                            &part(lambda_o, 0, nk),
                            ni,
                            0.0,
                            &mut part_mut(dots, 0, r * kb),
                            ri,
                        )?;
                        gpu.gemm(
                            OP_T,
                            OP_N,
                            ri,
                            ri,
                            ni,
                            -1.0,
                            &d.gradients,
                            ni,
                            &z_o,
                            ni,
                            0.0,
                            &mut part_mut(dots, r * k, r * r),
                            ri,
                        )?;
                        let host = home(h_io, "block solve's reads");
                        let host = turn_read!(
                            gpu.stream().download(host, &part(dots, 0, r * k + r * r))?
                        )?;
                        gl[..r * kb].copy_from_slice(&host[..r * kb]);
                        m.copy_from_slice(&host[r * k..][..r * r]);
                        *h_io = Some(host);
                        woodbury(
                            (&*m, &*w_prime),
                            d.weights.0.beta(),
                            &gl[..r * kb],
                            (&mut *lu, &mut *x),
                            &mut c[..r * kb],
                        )?;
                        for j in 0..kb {
                            let all = r * (r - 1) / 2;
                            for (place, (pair, _, _)) in rotations(weights).enumerate() {
                                theta[j * p + place] += (0..r)
                                    .map(|q| z_theta[q * all + pair] * c[j * r + q])
                                    .sum::<f64>();
                            }
                        }
                        let gpu = held.gpu(GPU0);
                        let mut host = home(h_io, "block solve's reads");
                        host[..r * kb].copy_from_slice(&c[..r * kb]);
                        host =
                            turn_read!(gpu.stream().upload(&mut part_mut(dots, 0, r * kb), host)?)?;
                        *h_io = Some(host);
                        let correction = part(dots, 0, r * kb);
                        gpu.gemm(
                            OP_N,
                            OP_N,
                            ni,
                            kbi,
                            ri,
                            1.0,
                            &z_o,
                            ni,
                            &correction,
                            ri,
                            1.0,
                            &mut part_mut(lambda_o, 0, nk),
                            ni,
                        )?;
                        gpu.gemm(
                            OP_N,
                            OP_N,
                            li,
                            kbi,
                            ri,
                            1.0,
                            &z_c,
                            li,
                            &correction,
                            ri,
                            1.0,
                            &mut part_mut(lambda_c, 0, lk),
                            li,
                        )?;
                    }
                }

                // A refinement's λ is its correction's plus the passes' before,
                // in the caller's stacks; the unreduced equations are the
                // caller's rows again.
                if pass > 0 {
                    let gpu = held.gpu(GPU0);
                    let mut host = home(h_io, "block solve's reads");
                    host[..nk].copy_from_slice(&into.orbital[first * n..][..nk]);
                    host = turn_read!(gpu.stream().upload(&mut part_mut(y_o, 0, nk), host)?)?;
                    gpu.geam(
                        OP_N,
                        OP_N,
                        ni,
                        kbi,
                        1.0,
                        &part(lambda_o, 0, nk),
                        ni,
                        1.0,
                        &part(y_o, 0, nk),
                        ni,
                        &mut part_mut(minus, 0, nk),
                        ni,
                    )?;
                    gpu.stream()
                        .copy_device(&mut part_mut(lambda_o, 0, nk), &part(minus, 0, nk))?;
                    host[..lk].copy_from_slice(&into.ci[first * l..][..lk]);
                    host = turn_read!(gpu.stream().upload(&mut part_mut(y_c, 0, lk), host)?)?;
                    *h_io = Some(host);
                    gpu.geam(
                        OP_N,
                        OP_N,
                        li,
                        kbi,
                        1.0,
                        &part(lambda_c, 0, lk),
                        li,
                        1.0,
                        &part(y_c, 0, lk),
                        li,
                        &mut part_mut(w, 0, lk),
                        li,
                    )?;
                    gpu.stream()
                        .copy_device(&mut part_mut(lambda_c, 0, lk), &part(w, 0, lk))?;
                    for (to, before) in theta[..pb].iter_mut().zip(&into.theta[first * p..]) {
                        *to += before;
                    }
                    rows(
                        held,
                        h_io,
                        (b, minus_y),
                        rhs,
                        (first, kb, n, *full),
                        weights,
                        t,
                    )?;
                }

                // The unreduced equations at λ: A λ + b (with G W′ Gᵀ λ_o),
                // each column's norm.
                relaxed.apply_coupled(
                    held,
                    kb,
                    (&part(lambda_o, 0, nk), &part(lambda_c, 0, lk), &theta[..pb]),
                    (
                        &mut part_mut(y_o, 0, nk),
                        &mut part_mut(y_c, 0, lk),
                        &mut y_theta[..pb],
                    ),
                )?;
                if let Some((d, _)) = dynamic {
                    let gpu = held.gpu(GPU0);
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        ri,
                        kbi,
                        ni,
                        1.0,
                        &d.gradients,
                        ni,
                        &part(lambda_o, 0, nk),
                        ni,
                        0.0,
                        &mut part_mut(dots, 0, r * kb),
                        ri,
                    )?;
                    let mut host = home(h_io, "block solve's reads");
                    host = turn_read!(gpu.stream().download(host, &part(dots, 0, r * kb))?)?;
                    for j in 0..kb {
                        for row in 0..r {
                            c[j * r + row] =
                                (0..r).map(|q| w_prime[row + r * q] * host[j * r + q]).sum();
                        }
                    }
                    host[..r * kb].copy_from_slice(&c[..r * kb]);
                    host = turn_read!(gpu.stream().upload(&mut part_mut(dots, 0, r * kb), host)?)?;
                    *h_io = Some(host);
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        ni,
                        kbi,
                        ri,
                        1.0,
                        &d.gradients,
                        ni,
                        &part(dots, 0, r * kb),
                        ri,
                        1.0,
                        &mut part_mut(y_o, 0, nk),
                        ni,
                    )?;
                }
                let gpu = held.gpu(GPU0);
                gpu.geam(
                    OP_N,
                    OP_N,
                    ni,
                    kbi,
                    1.0,
                    &part(y_o, 0, nk),
                    ni,
                    1.0,
                    &part(b, 0, nk),
                    ni,
                    &mut part_mut(minus, 0, nk),
                    ni,
                )?;
                gpu.geam(
                    OP_N,
                    OP_N,
                    li,
                    kbi,
                    1.0,
                    &part(y_c, 0, lk),
                    li,
                    -1.0,
                    &part(minus_y, 0, lk),
                    li,
                    &mut part_mut(w, 0, lk),
                    li,
                )?;
                for (at, (of, len)) in [(&*minus, n), (&*w, l)].into_iter().enumerate() {
                    let every = part(of, 0, len * kb);
                    gpu.gemm_strided_batched(
                        OP_T,
                        OP_N,
                        1,
                        1,
                        len as i32,
                        1.0,
                        &every,
                        len as i32,
                        len as i64,
                        &every,
                        len as i32,
                        len as i64,
                        0.0,
                        &mut part_mut(dots, at * kb, kb),
                        1,
                        1,
                        kbi,
                    )?;
                }
                let host = home(h_io, "block solve's reads");
                let host = turn_read!(gpu.stream().download(host, &part(dots, 0, 2 * kb))?)?;
                // The largest column and its rows' parts, orbital, CI and
                // rotation, for the pass's line.
                let mut largest = (first, f64::NEG_INFINITY, [0.0; 3]);
                for j in 0..kb {
                    let rotation: f64 = (0..p)
                        .map(|q| (y_theta[j * p + q] + t[j * p + q]).powi(2))
                        .sum();
                    let residual = (host[j] + host[kb + j] + rotation).sqrt();
                    if residual > largest.1 {
                        largest = (first + j, residual, [host[j], host[kb + j], rotation]);
                    }
                    into.residuals[first + j] = residual;
                    // A start's residual is r₀, the correction's right-hand
                    // side, of any size.
                    if residual.is_nan() || (!started && residual > UNREDUCED_CEILING) {
                        *h_io = Some(host);
                        return Err(Error::divergence(format!(
                            "mcscf: the CP-CASSCF's column {}: its unreduced residual {residual:.3e} \
                         is above {UNREDUCED_CEILING:.0e}, H̃'s true residual {:.3e} (a saddle \
                         an inner CI solve stopped on, or a singular H̃)",
                            first + j,
                            residuals[j]
                        )));
                    }
                }

                // λ down into the caller's stacks.
                let host = turn_read!(gpu.stream().download(host, &part(lambda_o, 0, nk))?)?;
                into.orbital[first * n..][..nk].copy_from_slice(&host[..nk]);
                let host = turn_read!(gpu.stream().download(host, &part(lambda_c, 0, lk))?)?;
                into.ci[first * l..][..lk].copy_from_slice(&host[..lk]);
                *h_io = Some(host);
                into.theta[first * p..][..pb].copy_from_slice(&theta[..pb]);
                let (column, residual, [orbital_rows, ci_rows, rotation_rows]) = largest;
                log::debug!(
                    "the CP-CASSCF's columns {first}..{}, pass {pass}: column {column}'s unreduced \
                     residual {residual:.3e} (orbital rows {:.3e}, CI {:.3e}, rotation {:.3e}) \
                     after {} products, against {tolerance:.3e}",
                    first + kb,
                    orbital_rows.sqrt(),
                    ci_rows.sqrt(),
                    rotation_rows.sqrt(),
                    into.products[column]
                );
                let met = into.residuals[first..first + kb]
                    .iter()
                    .all(|r| *r <= tolerance);
                if met {
                    break;
                }
            }
        }
        Ok(rho)
    }
}
