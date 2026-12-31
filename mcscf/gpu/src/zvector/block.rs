//! Lays out the block solve of the CP-CASSCF's columns λ^x, a block of right-hand sides on
//! H̃ with all three kinds of rows, and holds what it takes and returns.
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
//!    every row, the solve's coordinates, back in [`Lambda`]; above the
//!    ceiling (`docs/casscf_hessian.md`, "The bound on the response
//!    tolerance") it is a `Divergence` naming the column: an inner CI solve
//!    can stop on a direction `H₀ − E_r` is not positive along.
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
//! Its scratch is laid out by [`BlockSpans::new`] and carved once a body;
//! w's solve runs in H̃'s own tenants.

use contracts::debug_requires;
use fb_core::le;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::Part;
use fb_recipes::pcg::{Pcg, Solver};

use super::GPU0;
#[cfg(doc)]
use super::{Tenants, rotating_pairs};
use crate::dynamic_weights::DynamicWeights;
#[cfg(doc)]
use crate::relaxed_hessian::RelaxedHessian;

mod solve;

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

/// Holds what a dynamically weighted average adds to the CP operator, the
/// rank-R `G W′ Gᵀ` (`docs/casscf_hessian.md`, "Dynamic weights").
///
/// That is the weights and the roots' energies W′ is taken at, G the roots'
/// orbital gradients over the pairs side by side (`count R`), and the roots'
/// Z-vectors z_r = −Y_r = −A⁻¹ g_r as
/// [`dynamic_response::Tenants::solve`](crate::dynamic_response::Tenants::solve)
/// leaves them: z_o (`count R`), z_c (a root's `R L` block a root) and Θ (`R
/// (R − 1) / 2` a root, every pair).
pub struct Dynamic<'d> {
    /// The weight function and the energies at which W′ is taken.
    pub weights: (DynamicWeights, &'d [f64]),
    /// G, the roots' orbital gradients.
    pub gradients: Part<'d, f64>,
    /// The roots' z_o, z_c and Θ.
    pub z: (Part<'d, f64>, Part<'d, f64>, &'d [f64]),
}

/// Holds the block solve's results, the caller's host stacks over its
/// columns.
///
/// They are λ_o over the pairs (`count` a column), λ_c (`R L` a column, root
/// r's from `r L`, the full layout), Θ (a rotating pair a column, in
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
    ) -> Self {
        let rows = n_roots * full;
        let dots = 2 * k + n_roots * n_roots + 2 * n_roots * k;
        Self {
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
