//! The trust-region augmented Hessian (Helmich-Paris, J. Chem. Phys.
//! 154, 164104 (2021)) over the caller's variables.
//!
//! The variables are the closed-shell SCF's
//! orbital rotations, `[scf] algorithm = "trah"` from the guess's Roothaan
//! step or `"diis+trah"` after a DIIS phase (`fb-scf`'s crate doc's
//! "`[scf] algorithm`"), and the CASSCF's (`docs/casscf.md`, "The step").
//! It knows nothing of either: the caller hands it the count of its
//! variables, and at each reference their gradient, the preconditioner's
//! tail and the Hessian's product, and forms and judges the trials itself.
//!
//! **A macro-iteration** is taken at a reference, whose energy's
//! second-order model in the variables x is `q(x) = gᵀx + ½ xᵀ M x`, g
//! the caller's gradient and M its Hessian, each up to a factor of the
//! caller's own that the model carries none of (the SCF's energy is
//! `E_ref + 4 q(κ)` in GDM's κ, `C = C_ref exp(K)`, g there `F_ai` in the
//! pseudo-canonical orbitals of [`GdmTenants::canonical`](crate::gdm::GdmTenants::canonical)).
//! M is the caller's: a [`LinearOperator`], and the preconditioner's tail
//! on gpu0, its inverted diagonal (the SCF's `(ε_a − ε_i)⁻¹`, 0 at a pair
//! at or under [`DENOMINATOR_FLOOR`](crate::DENOMINATOR_FLOOR)), which it
//! hands [`Trah::solve`]. The augmented Hessian `[[0, gᵀ], [g, M]]`, of
//! order the variables' count + 1, is applied by one product of M a
//! column, plus the gradient's row and column, and the [`Davidson`] finds
//! its lowest eigenpair `(μ, (v₀, v))` from the unit vector of the head,
//! preconditioned by `[1, the tail]`, or, from a caller that hands M's
//! diagonal on the host instead (the CASSCF), by the augmented Hessian's
//! diagonal `[0, M's]` shifted by each iteration's Ritz value θ (the
//! recipe's [`Preconditioner::Shifted`]), to a residual `MICRO_SHARE` of the
//! caller's residual norm in at most `MAX_MICRO` products: the
//! micro-iterations. `μ ≤ 0`, and below M's lowest eigenvalue, so
//! `x = v / v₀ = −(M − μ)⁻¹ g` descends whatever M's inertia: past a
//! saddle point, along its negative curvature.
//!
//! **The step is searched inside the Davidson's subspace** (the paper's
//! level-shifted step): the augmented Hessian with its gradient scaled,
//! `[[0, α gᵀ], [α g, M]]`, has the lowest eigenpair `(μ, (u₀, u))` with
//! `x = u / (α u₀) = −(M − μ)⁻¹ g`, the Newton step level-shifted by μ,
//! which falls and shortens the step as α grows. In the subspace V the
//! Davidson leaves (its [`Eigensolver::projected`]: `G = Vᵀ A V` and V's
//! head row h), the scaled problem is `G + (α − 1)(h ĝᵀ + ĝ hᵀ)`,
//! `ĝ = G h` the gradient's column projected (V holds the head's unit
//! vector, its start, and never collapses), an `m × m` matrix on the
//! host, m at most `MAX_MICRO`. When the α = 1 step `‖x‖` is within
//! the trust radius h it is the step; otherwise α is bisected until
//! `‖x‖ = h`, `‖x‖ = ‖y − u₀ h‖ / |α u₀|` of the unit Ritz vector,
//! `u₀ = hᵀy`: the tail is `V (y − u₀ h)` since V holds the head's unit
//! vector, and formed so it does not cancel as `(1 − u₀²)` does for a
//! step near rounding, which [`updated`] would make a radius of 0.
//! The step x is that Ritz vector's tail over `α u₀`,
//! formed on gpu0 as `V y` by host scalars
//! ([`Eigensolver::combine`]), and the model's change `q(x)` is the
//! subspace's: `gᵀx = ĝᵀy / (α u₀)` and `xᵀMx = (yᵀGy − 2 u₀ ĝᵀy) /
//! (α u₀)²`, with no further product. (Scaling the α = 1 step into the
//! radius instead, `x = x₁ / α`, took the same macro-iterations and J/K
//! calls on every case of `tools/scf_hard_cases.py`.)
//! A trial is the caller's: the SCF's is one J/K call at `C_ref exp(K)`
//! (GDM's exact rotation). A trial whose energy rises above the
//! reference's by more than its rounding (the SCF's GDM's `rise_bar`) is
//! rejected and the step searched again in the same subspace at
//! [`SHRINK`] of its length, no Davidson again; an accepted one updates h
//! by the ratio `r` of the actual to the predicted change ([`updated`]),
//! [`SHRINK`] of the step under `POOR`, `GROW` above `GOOD` to at most
//! `MAX_RADIUS`, and is the next reference. A caller leaves h where the
//! predicted change is within the energy's rounding, its ratio noise, as the
//! SCF and the CASSCF do.
//!
//! **Host reads**: a Davidson's one an iteration (its own); and one after
//! it, of the projected problem the step is searched in
//! ([`Eigensolver::read_projected`]). Every BLAS coefficient is a host
//! scalar; the one upload is the preconditioner's head, 1.0, once a run
//! (a shifted one is the Davidson's own, an iteration).

use contracts::debug_requires;
use fb_core::dense::{ascending, jacobi};
use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_recipes::LinearOperator;
use fb_recipes::davidson::{Davidson, Eigensolver, Preconditioner, Start};

use crate::{GPU0, OP_N, OP_T};

/// The trust radius of the first step, `‖κ‖_F` in radians: under GDM's
/// largest rotation of 0.5 rad in κ's largest singular value.
pub const INITIAL_RADIUS: f64 = 0.4;

/// The largest trust radius: three-quarters of the rotation's series'
/// accurate range of 1.5 rad in κ's largest singular value, which `‖κ‖_F`
/// bounds.
const MAX_RADIUS: f64 = 1.0;

/// A rejected step, and an accepted one under `POOR`, leave the radius
/// at this share of the step's length.
pub const SHRINK: f64 = 0.7;

/// An accepted step above `GOOD` grows the radius by this factor.
const GROW: f64 = 1.2;

/// The ratio of the actual to the predicted change under which the model
/// is poor and the radius shrinks.
const POOR: f64 = 0.25;

/// The ratio above which the model is good and the radius grows.
const GOOD: f64 = 0.75;

/// The most micro-iterations, products of the augmented Hessian, in a
/// macro-iteration's Davidson; at the cap the step is the last Ritz
/// pair's. The subspace holds them all, so it never collapses.
const MAX_MICRO: usize = 16;

/// The Davidson's residual tolerance as a share of the turn's `‖e‖`:
/// the step is solved to a tenth of the gradient it removes, so the
/// micro-iterations tighten as the loop converges.
const MICRO_SHARE: f64 = 0.1;

/// The bisection of α stops when its bracket is this narrow relative to
/// α: the step's length is then the radius to about as much.
const ALPHA_TOLERANCE: f64 = 1e-10;

/// TRAH's tenants of the caller's layout over `variables` variables.
///
/// On gpu0 the Davidson's at one root over `variables + 1`, the eigenvector
/// and the preconditioner; pinned, the eigenvalue's and the
/// preconditioner's head's host ends. M's product and its diagonal are
/// the caller's.
pub struct TrahSpans {
    variables: usize,
    davidson: Davidson,
    vectors: Span<f64>,
    prec: Span<f64>,
    h_values: Span<f64>,
    h_one: Span<f64>,
}

impl TrahSpans {
    /// TRAH's spans over `variables` variables, after the caller's in
    /// `dev` and `pin`. The Davidson's contract holds its subspace,
    /// `min(MAX_MICRO, variables + 1)` vectors of `variables + 1`, to the
    /// BLAS's `i32`, and with it every extent here. The subspace, at most
    /// `MAX_MICRO`, is under the Davidson's syevd path, so `lwork` is
    /// asked for nothing.
    ///
    /// # Errors
    /// The Davidson's layout's: `lwork`'s failure.
    #[debug_requires(le!(1, variables), "a variable to step along")]
    pub fn new(
        dev: &mut Layout,
        pin: &mut Layout,
        variables: usize,
        lwork: impl FnOnce(usize) -> Result<usize>,
    ) -> Result<Self> {
        let order = variables + 1;
        let subspace = MAX_MICRO.min(order);
        Ok(TrahSpans {
            variables,
            davidson: Davidson::new(dev, pin, order, 1, subspace, lwork)?,
            vectors: dev.span(order),
            prec: dev.span(order),
            h_values: pin.span(1),
            h_one: pin.span(1),
        })
    }

    /// The spans with what a shifted preconditioner's solve needs, after
    /// the caller's in `dev` and `pin`: the Davidson's
    /// ([`Davidson::shifted`]).
    #[must_use]
    pub fn shifted(mut self, dev: &mut Layout, pin: &mut Layout) -> Self {
        self.davidson = self.davidson.shifted(dev, pin);
        self
    }

    /// The tenants, carved from `scratch` once a run.
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Trah<'a> {
        let dev = |span| scratch.device(GPU0, span);
        Trah {
            variables: self.variables,
            label: "",
            solver: self.davidson.carve(scratch),
            vectors: dev(self.vectors),
            prec: dev(self.prec),
            h_values: scratch.pinned(GPU0, self.h_values),
            h_one: Some(scratch.pinned(GPU0, self.h_one)),
            diagonal: {
                #[expect(
                    clippy::disallowed_macros,
                    reason = "the augmented Hessian's diagonal's host copy, variables + 1 doubles"
                )]
                let diagonal = vec![0.0; self.variables + 1];
                diagonal
            },
        }
    }
}

/// TRAH's tenants for one run ([`TrahSpans::carve`]).
pub struct Trah<'a> {
    variables: usize,
    /// The last [`Trah::solve`]'s label, which [`Trah::within`]'s
    /// messages carry too.
    label: &'static str,
    solver: Eigensolver<'a>,
    /// The step's Ritz vector, `(u₀, u)` ([`Trah::within`]): the step's
    /// direction is its tail.
    pub vectors: DeviceScratch<'a, f64>,
    prec: DeviceScratch<'a, f64>,
    /// The eigenvalue and its residual.
    h_values: PinnedScratch<'a, f64>,
    /// The preconditioner's head's host end, until the run's first solve
    /// uploads its 1.0.
    h_one: Option<PinnedScratch<'a, f64>>,
    /// The augmented Hessian's diagonal, `[0, M's]`, on the host: a
    /// shifted solve's.
    diagonal: Vec<f64>,
}

/// A macro-iteration's Davidson, on the host; its subspace, which the
/// step is searched in, stays in the solver ([`Trah::within`]).
#[derive(Clone, Copy, Debug)]
pub struct Newton {
    /// The augmented Hessian's lowest eigenvalue μ, in M's units.
    pub mu: f64,
    /// The micro-iterations.
    pub micro: usize,
    /// The eigenpair's residual.
    pub residual: f64,
}

/// A step in a trust radius ([`Trah::within`]).
#[derive(Clone, Copy, Debug)]
pub struct Scaled {
    /// The factor on the Ritz vector's tail: `κ = t u`.
    pub t: f64,
    /// `‖κ‖`.
    pub length: f64,
    /// The model's change `q(x)` along the step, with no factor of the
    /// caller's (the SCF's energy changes by `4 q`).
    pub predicted: f64,
}

/// The step at the trust radius `radius` from a subspace's projected
/// augmented Hessian: its order `m`, `G` (`m × m`, column-major) and V's
/// head row `head`; the Ritz vector's coefficients into `y` (the module
/// doc's "The step is searched"). `label` begins its messages.
///
/// # Errors
/// `Numerical` for a Ritz vector with no head, which no step divides, or
/// a radius no finite α reaches.
#[debug_requires(
    le!(1, m) && le!(m, MAX_MICRO) && eq!(g.len(), m * m) && eq!(head.len(), m) && le!(m, y.len()),
    "a subspace of 1 to MAX_MICRO vectors, its G and head row, y holds its coefficients"
)]
fn step(
    label: &str,
    (m, g, head): (usize, &[f64], &[f64]),
    radius: f64,
    y: &mut [f64],
) -> Result<Scaled> {
    const S: usize = MAX_MICRO;
    // The gradient's column projected, g = G h.
    let mut grad = [0.0; S];
    for r in 0..m {
        grad[r] = (0..m).map(|c| g[r + m * c] * head[c]).sum();
    }
    // The lowest pair at α: its head u₀ and the step's length, its
    // coefficients into `y`.
    let lowest = |alpha: f64, y: &mut [f64]| -> Result<(f64, f64)> {
        let (mut a, mut vectors) = ([0.0; S * S], [0.0; S * S]);
        for c in 0..m {
            for r in 0..m {
                a[r + m * c] =
                    g[r + m * c] + (alpha - 1.0) * (head[r] * grad[c] + grad[r] * head[c]);
            }
        }
        jacobi(&mut a[..m * m], &mut vectors[..m * m], m);
        let e = ascending(&a[..m * m], m)[0];
        y[..m].copy_from_slice(&vectors[m * e..m * (e + 1)]);
        let u0: f64 = (0..m).map(|r| head[r] * y[r]).sum();
        if u0.abs() <= f64::EPSILON || !u0.is_finite() {
            return Err(Error::numerical(format!(
                "{label}: the augmented Hessian's lowest Ritz vector at α = {alpha:.3e} has \
                 head {u0:.3e}: no step along it"
            )));
        }
        // The tail V (y − u₀ h), V orthonormal and holding the head's unit
        // vector: no `‖y‖² − u₀²`, which cancels for a step under ~1e-8.
        let tail: f64 = (0..m)
            .map(|r| (y[r] - u0 * head[r]).powi(2))
            .sum::<f64>()
            .sqrt();
        let length = tail / (alpha * u0.abs());
        Ok((u0, length))
    };
    let (u0, length) = lowest(1.0, y)?;
    let (alpha, u0, length) = if length <= radius {
        (1.0, u0, length)
    } else {
        // The bracket: the step shortens as α grows.
        let (mut lo, mut hi) = (1.0, 2.0);
        loop {
            let (_, at) = lowest(hi, y)?;
            if at <= radius {
                break;
            }
            if hi > 1e30 {
                return Err(Error::numerical(format!(
                    "{label}: no level shift brings the step under the trust radius \
                     {radius:.3e}: {at:.3e} at α = {hi:.1e}"
                )));
            }
            (lo, hi) = (hi, 2.0 * hi);
        }
        while hi - lo > ALPHA_TOLERANCE * hi {
            let mid = 0.5 * (lo + hi);
            if lowest(mid, y)?.1 > radius {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        // The pair at the bracket's top, within the radius.
        let (u0, length) = lowest(hi, y)?;
        (hi, u0, length)
    };
    // The model's change, the subspace's own: fᵀu = gᵀy and
    // uᵀMu = yᵀGy − 2 u₀ gᵀy, u the Ritz vector's tail.
    let gy: f64 = (0..m).map(|r| grad[r] * y[r]).sum();
    let ygy: f64 = (0..m)
        .map(|c| y[c] * (0..m).map(|r| g[r + m * c] * y[r]).sum::<f64>())
        .sum();
    let t = 1.0 / (alpha * u0);
    let q = t * gy + 0.5 * t * t * (ygy - 2.0 * u0 * gy);
    Ok(Scaled {
        t,
        length,
        predicted: q,
    })
}

/// The trust radius after an accepted step `step` of ratio `ratio`, from
/// `radius` (the module doc's "The step is searched").
pub fn updated(radius: f64, step: &Scaled, ratio: f64) -> f64 {
    if ratio < POOR {
        SHRINK * step.length
    } else if ratio > GOOD {
        (GROW * radius).min(MAX_RADIUS)
    } else {
        radius
    }
}

impl Trah<'_> {
    /// The macro-iteration at a reference at the caller's residual norm
    /// `norm`: its variables' `gradient` g on gpu0, M there the caller's
    /// `op`, and `diagonal` the preconditioner's tail: a reference to M's
    /// inverted diagonal on gpu0, the Davidson preconditioned by
    /// `[1, diagonal]`; or [`Preconditioner::Shifted`] with M's diagonal on
    /// the host, by `([0, diagonal] − θ)⁻¹` at each iteration's Ritz value
    /// θ, the augmented Hessian's own diagonal shifted (a layout made
    /// [`TrahSpans::shifted`]). The Davidson is over the augmented Hessian,
    /// each product one of `op`'s, fp64, a column at a time (the module
    /// doc's "A macro-iteration"). `label` begins its
    /// messages and [`Trah::within`]'s. The eigenpair's scalars; its
    /// subspace, which [`Trah::within`] searches, read into the solver.
    ///
    /// # Errors
    /// An enqueue's, a read's or `op`'s failure; and the Davidson's
    /// stagnation, `Numerical`.
    #[debug_requires(
        eq!(gradient.len(), self.variables) && eq!(diagonal.into().len(), self.variables),
        "the gradient and the preconditioner's tail hold every variable"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one macro-iteration: the augmented system's upload, its solve and the step cut from it"
    )]
    pub fn solve<'p>(
        &mut self,
        held: &mut Held<'_>,
        label: &'static str,
        op: &mut impl LinearOperator,
        (gradient, diagonal): (&Part<'_, f64>, impl Into<Preconditioner<'p>> + Copy),
        norm: f64,
    ) -> Result<Newton> {
        self.label = label;
        let vo = self.variables;
        let order = vo + 1;
        // In range: the Davidson's contract held its `order` vectors' to
        // the i32.
        let voi = vo as i32;
        // Fixed, [1, the caller's tail]: the head's 1.0 uploaded once a
        // run, the tail copied each macro-iteration. Shifted, [0, M's
        // diagonal] on the host, the augmented Hessian's.
        let shifted = match diagonal.into() {
            Preconditioner::Fixed(tail) => {
                let gpu = held.gpu(GPU0);
                if let Some(mut h_one) = self.h_one.take() {
                    h_one[0] = 1.0;
                    drop(
                        gpu.stream()
                            .upload(&mut part_mut(&mut self.prec, 0, 1), h_one)?,
                    );
                }
                gpu.stream()
                    .copy_device(&mut part_mut(&mut self.prec, 1, vo), &tail)?;
                None
            }
            Preconditioner::Shifted(tail, floor) => {
                self.diagonal[0] = 0.0;
                self.diagonal[1..].copy_from_slice(&tail[..vo]);
                Some(floor)
            }
        };
        let preconditioner = match shifted {
            Some(floor) => Preconditioner::Shifted(&self.diagonal, floor),
            None => Preconditioner::from(&self.prec),
        };

        let f = gradient;
        let mut residual = [0.0];
        let tolerance = MICRO_SHARE * norm;
        let solved = self.solver.solve(
            held,
            &format!("{label}'s micro-iterations"),
            preconditioner,
            Start::Units(&[0], None),
            (tolerance, MAX_MICRO, f64::NEG_INFINITY),
            (&mut self.h_values[..1], &mut residual),
            &mut self.vectors,
            |held, input, output| {
                for c in 0..input.len() / order {
                    let at = c * order;
                    let tail = part(input, at + 1, vo);
                    op.apply(
                        held,
                        std::slice::from_ref(&c),
                        &tail,
                        &mut part_mut(output, at + 1, vo),
                        false,
                    )?;
                    let gpu = held.gpu(GPU0);
                    // The gradient's column, f u₀, and row, fᵀ u.
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        voi,
                        1,
                        1,
                        1.0,
                        f,
                        voi,
                        &part(input, at, 1),
                        1,
                        1.0,
                        &mut part_mut(output, at + 1, vo),
                        voi,
                    )?;
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        1,
                        1,
                        voi,
                        1.0,
                        f,
                        voi,
                        &tail,
                        voi,
                        0.0,
                        &mut part_mut(output, at, 1),
                        1,
                    )?;
                }
                Ok(())
            },
        );
        let micro = match solved {
            Ok(micro) => micro,
            // The cap: the step from the last Ritz pair, its residual
            // above the tolerance; the trust region still guards it.
            Err(e) if e.kind == ErrorKind::MaxIterationsExceeded => {
                log::info!(
                    "{label}: the micro-iterations' cap, {MAX_MICRO}: |r| = {:.3e} against \
                     {tolerance:.1e}; the step from the last Ritz pair",
                    residual[0]
                );
                MAX_MICRO
            }
            Err(e) => return Err(e),
        };
        // The subspace the step is searched in, read once a
        // macro-iteration.
        self.solver.read_projected(held.gpu(GPU0))?;
        Ok(Newton {
            mu: self.h_values[0],
            micro,
            residual: residual[0],
        })
    }

    /// The step from the last [`Trah::solve`]'s subspace at the trust
    /// radius `radius` (the module doc's "The step is searched"), its Ritz
    /// vector formed in [`Trah::vectors`] on gpu0; no read. `newton` is
    /// that solve's.
    ///
    /// # Errors
    /// An enqueue's failure; `Numerical` for a Ritz vector with no head,
    /// which no step divides, or a radius no finite level shift reaches.
    pub fn within(&mut self, gpu: &GpuResources, newton: &Newton, radius: f64) -> Result<Scaled> {
        let mut y = [0.0; MAX_MICRO];
        let s = step(self.label, self.solver.projected(), radius, &mut y)?;
        let (m, _, _) = self.solver.projected();
        self.solver.combine(gpu, &y[..m], &mut self.vectors)?;
        log::debug!(
            "{}: the step {:.3e} at the trust radius {radius:.3e}, mu = {:.6e}",
            self.label,
            s.length,
            newton.mu
        );
        Ok(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An accepted step's ratio sets the radius: under `POOR` it shrinks to
    /// `SHRINK` of the step, above `GOOD` it grows by `GROW` to at most
    /// `MAX_RADIUS`, and between it stays.
    #[test]
    fn the_ratio_sets_the_trust_radius() {
        let step = Scaled {
            t: 1.0,
            length: 0.2,
            predicted: -1e-3,
        };
        assert_eq!(updated(0.4, &step, 0.1), SHRINK * 0.2);
        assert_eq!(updated(0.4, &step, 0.5), 0.4);
        assert_eq!(updated(0.4, &step, 0.9), GROW * 0.4);
        assert_eq!(updated(0.9, &step, 0.9), MAX_RADIUS);
    }

    /// A step of norm 1e-10, a gradient at rounding against a positive
    /// definite M, has its length `‖κ‖` to 1e-12 relative, where
    /// `√(‖y‖² − u₀²)` cancels to nothing; and a poor ratio leaves a radius
    /// above zero, `SHRINK` of it.
    #[test]
    fn a_step_at_rounding_keeps_its_length_and_the_radius() {
        let m = [[0.5, 0.1], [0.1, 0.3]];
        // M⁻¹ f along f's direction, scaled so ‖M⁻¹ f‖ is 1e-10.
        let dir = [0.3, -0.4];
        let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        let x: [f64; 2] = [
            (m[1][1] * dir[0] - m[0][1] * dir[1]) / det,
            (m[0][0] * dir[1] - m[1][0] * dir[0]) / det,
        ];
        let scale = 1e-10 / x[0].hypot(x[1]);
        let f = [scale * dir[0], scale * dir[1]];
        #[rustfmt::skip]
        let a = [
            0.0, f[0], f[1],
            f[0], m[0][0], m[1][0],
            f[1], m[0][1], m[1][1],
        ];
        let mut y = [0.0; 3];
        let s = step("test", (3, &a, &[1.0, 0.0, 0.0]), INITIAL_RADIUS, &mut y).expect("a step");
        let norm = (s.t * y[1]).hypot(s.t * y[2]);
        assert!(
            (s.length - norm).abs() <= 1e-12 * norm,
            "the length {:.6e} against ‖κ‖ {norm:.6e}",
            s.length
        );
        // Jacobi's rotations leave the tail's entries to about ε ‖A‖, 1e-16
        // of a 1e-10 step: 1e-6 relative, held at 1e-5.
        assert!((norm - 1e-10).abs() <= 1e-5 * 1e-10, "‖κ‖ {norm:.6e}");
        let radius = updated(INITIAL_RADIUS, &s, 0.0);
        assert!(radius > 0.0, "the radius {radius:e}");
        assert_eq!(radius, SHRINK * s.length);
    }

    /// A subspace whose lowest Ritz vector has no head, the gradient
    /// orthogonal to it (f = 0 here, the augmented Hessian `diag(0, M)`
    /// with M's lowest under 0), gives no step: `Numerical`, naming α.
    #[test]
    fn a_ritz_vector_with_no_head_gives_no_step() {
        #[rustfmt::skip]
        let a = [
            0.0, 0.0,
            0.0, -0.5,
        ];
        let e = step("test", (2, &a, &[1.0, 0.0]), 1.0, &mut [0.0; 2]).expect_err("no step");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(e.message.contains("at α = 1.000e0 has head"), "{e}");
    }

    /// The model's change along the step is `q = fᵀκ + ½ κᵀ M κ`, with no
    /// factor, on a 2 × 2 M and its augmented Hessian `A` as the whole
    /// subspace (V the unit vectors, so G = A and the head row e₀): within
    /// the radius, and at the radius when it binds; and the step is
    /// `−(M − λ)⁻¹ f` for one λ under M's lowest eigenvalue, the paper's
    /// level-shifted step.
    #[test]
    fn the_level_shifted_steps_change_is_the_models() {
        let (m, f) = ([[0.5, 0.1], [0.1, -0.2]], [0.3, -0.4]);
        #[rustfmt::skip]
        let a = [
            0.0, f[0], f[1],
            f[0], m[0][0], m[1][0],
            f[1], m[0][1], m[1][1],
        ];
        let head = [1.0, 0.0, 0.0];
        // M's lowest eigenvalue.
        let (tr, det): (f64, f64) = (m[0][0] + m[1][1], m[0][0] * m[1][1] - m[0][1] * m[1][0]);
        let lowest = 0.5 * (tr - (tr * tr - 4.0 * det).sqrt());
        let full = step("test", (3, &a, &head), 1e3, &mut [0.0; 3])
            .expect("a step")
            .length;
        for radius in [10.0, 0.5 * full, 0.1 * full] {
            let mut y = [0.0; 3];
            let s = step("test", (3, &a, &head), radius, &mut y).expect("a step");
            let kappa = [s.t * y[1], s.t * y[2]];
            let mk = [
                m[0][0] * kappa[0] + m[0][1] * kappa[1],
                m[1][0] * kappa[0] + m[1][1] * kappa[1],
            ];
            let q = f[0] * kappa[0] + f[1] * kappa[1] + 0.5 * (kappa[0] * mk[0] + kappa[1] * mk[1]);
            assert!(
                (s.predicted - q).abs() < 1e-12,
                "radius {radius}: {} against {q}",
                s.predicted
            );
            assert!(s.predicted < 0.0, "radius {radius}: a descent");
            let norm = kappa[0].hypot(kappa[1]);
            assert!(
                (norm - s.length).abs() < 1e-12,
                "radius {radius}: its length"
            );
            assert!(
                s.length <= radius * (1.0 + 1e-12),
                "radius {radius}: within it"
            );
            if radius < full {
                assert!(
                    (s.length - radius).abs() < 1e-8 * radius,
                    "radius {radius}: at it, {}",
                    s.length
                );
            }
            // M κ + f = λ κ, λ under M's spectrum.
            let r = [mk[0] + f[0], mk[1] + f[1]];
            let shift = (r[0] * kappa[0] + r[1] * kappa[1]) / (norm * norm);
            let off = (r[0] - shift * kappa[0]).hypot(r[1] - shift * kappa[1]);
            assert!(
                off < 1e-10 * r[0].hypot(r[1]),
                "radius {radius}: a level shift, {off:.3e}"
            );
            assert!(
                shift < lowest,
                "radius {radius}: the shift {shift} under {lowest}"
            );
        }
    }
}
