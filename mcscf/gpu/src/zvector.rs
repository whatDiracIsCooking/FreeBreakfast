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
//!    response at [`response_tolerance_for`] the Z-vector's.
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
//! | C++ (`cpp-final:src/response/zvector`) | Rust |
//! |---|---|
//! | `zvector` | [`Tenants::solve`], over [`Spans::carve`]'s tenants |
//! | `ZVector` | the caller's z_o, z_c and Θ, and [`Solved`] |
//! | `zvector_footprint` | [`Spans::new`] |
//! | `kRotationWeightTolerance`, `rotating_pairs`, `response_tolerance_for` | [`ROTATION_WEIGHT_TOLERANCE`], [`rotating_pairs`], [`response_tolerance_for`] |
//! | `zvector`'s `max_iterations` | fixed at the default, 200; the restart's cap is an error too, where the C++ tree's stopped silently |
//! | a CI right-hand side y, a rotation one t (`couple`, `coupling`), `zvectors`, `CpSolver`, `zvectors_footprint` | not ported (`docs/casscf_gradient.md`, "The decisions"): several columns are several solves |

use contracts::debug_requires;
use fb_core::error_handling::Result;
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::LinearOperator;
use fb_recipes::pcg::{Pcg, Solver};

use crate::OP_N;
use crate::relaxed_hessian::RelaxedHessian;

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
/// solve").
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
    /// The preconditioner's upload and the restart's residual read.
    h_pairs: Option<PinnedScratch<'a, f64>>,
    /// δ's part along the roots.
    h_along: PinnedScratch<'a, f64>,
}

impl Spans {
    /// The solve's tenants after what `device` and `pinned` already hold,
    /// for `count` packed pairs and `n_roots` roots: on gpu0 −b, the
    /// preconditioner, the restart's step and its product (`count` each),
    /// then [`Pcg::new`]'s at order `count` and one column; pinned, a
    /// host end of `count` and δ's part along the roots (`n_roots²`). H̃'s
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
            h_along: scratch.pinned(GPU0, self.h_along),
        }
    }
}

impl Tenants<'_> {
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
        } = self;
        let (n, r) = (*count, *roots);
        // `Pcg::new`'s contract held `count` within an i32.
        let ni = n as i32;
        let mut residual = [0.0];

        // −b, and the preconditioner from the host's diagonal.
        let gpu = held.gpu(GPU0);
        let b = part(gradient, 0, n);
        gpu.geam(OP_N, OP_N, ni, 1, -1.0, &b, ni, 0.0, &b, ni, rhs, ni)?;
        let mut host = h_pairs.take().expect("the host end is home");
        for (to, d) in host.iter_mut().zip(&diagonal[..n]) {
            *to = if *d > DIAGONAL_FLOOR { 1.0 / d } else { 1.0 };
        }
        *h_pairs = Some(turn_read!(gpu.stream().upload(inverse, host)?)?);

        let mut z = part_mut(z_o, 0, n);
        let (sweeps, _) = solver.solve(
            held,
            "the Z-vector",
            (&*rhs, &*inverse),
            &mut z,
            (tolerance, MAX_PRODUCTS, false),
            &mut residual,
            relaxed,
        )?;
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
            let (more, _) = solver.solve(
                held,
                "the Z-vector's restart",
                (&*product, &*inverse),
                step,
                (RESTART * tolerance, left, false),
                &mut residual,
                relaxed,
            )?;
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
