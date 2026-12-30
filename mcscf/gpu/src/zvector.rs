//! Solves for one root's Lagrange multipliers in a state-averaged CASSCF, on
//! gpu0 (`docs/casscf_gradient.md`, "The state-averaged Lagrangian").
//!
//! It is the single-column `zvector` of `cpp-final:src/response/zvector`.
//! The averaged energy is stationary in the orbitals and the CI, root I's is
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

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::LinearOperator;
use fb_recipes::pcg::{Pcg, Solver};

pub use self::block::{BlockSpans, BlockTenants, Dynamic, Lambda};
use self::probe::{Column, precondition, probe_column};
use crate::relaxed_hessian::RelaxedHessian;
use crate::{OP_N, as_i32};

mod block;
mod probe;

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

/// Returns the CI response's tolerance inside H̃
/// ([`RelaxedHessian::response_tolerance`]) for a Z-vector whose true
/// residual is held to `tolerance`: 1e-2 of it, at least 1e-10.
///
/// Each product's error is about 0.04 ‖z‖ times the response's, and it goes
/// into z as well as into the check (`cpp-final:src/response/zvector`, "The
/// solve"). The solves here relax it product by product as their directions
/// shrink (the module's "Inexact products").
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
    pub fn new(device: &mut Layout, pinned: &mut Layout, count: usize, n_roots: usize) -> Self {
        Self {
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
    /// ([`BlockTenants::solve`], `block`'s "The block solve", 2.), on
    /// `relaxed` with `diagonal` H's diagonal over the pairs, to
    /// its own stop, the looser of 1e-2 / √n over the n pairs and
    /// `tolerance`, each product's CI response at 1e-8 of its right-hand
    /// side or `relaxed`'s own stop if looser, the bar's resolution:
    /// H̃ u = −s for a fixed unit s, its Rayleigh quotient
    /// `ρ = −u·s / u·u ≥ λ_min(H̃)` back, or with no product the ρ an
    /// earlier probe on `relaxed` left (`block`'s "The block solve", 2.).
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
        let column = Column {
            minus: part_mut(&mut self.rhs, 0, n),
            inverse: &self.inverse,
            u: part_mut(&mut self.step, 0, n),
            s: &mut self.h_probe[..n],
            h_io: &mut self.h_pairs,
        };
        probe_column(
            &mut self.solver,
            held,
            relaxed,
            column,
            &diagonal[..n],
            tolerance,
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
        let ni = as_i32(n)?;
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
