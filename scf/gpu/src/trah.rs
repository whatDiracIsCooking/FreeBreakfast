//! The trust-region augmented Hessian SCF (Helmich-Paris, J. Chem. Phys.
//! 154, 164104 (2021)) of the closed-shell energy: `[scf] algorithm =
//! "trah"` from the guess's Roothaan step, or `"diis+trah"` after a DIIS
//! phase (the crate doc's "`[scf] algorithm`").
//!
//! **A macro-iteration** is taken at a reference: orbitals made
//! pseudo-canonical in their own Fock build, so the orbital Hessian's
//! one-electron part is the diagonal `ε_a − ε_i` (GDM's
//! [`GdmTenants::canonical`]), and the gradient `4 f`, `f = F_ai` in them.
//! In GDM's variables κ (`C = C_ref exp(K)`) the energy's second-order
//! model is `E_ref + 4 q(κ)`, `q(κ) = fᵀκ + ½ κᵀ M κ`, M the
//! [`OrbitalHessian`] at those orbitals, whose Hessian in κ is `4M`. The
//! augmented Hessian `[[0, fᵀ], [f, M]]`, of order `n_vir n_occ + 1`, is
//! applied by one J/K pass a column (the product's, plus the gradient's
//! row and column), and the [`Davidson`] finds its lowest eigenpair
//! `(μ, (v₀, v))` from the unit vector of the head, preconditioned by
//! `[1, (ε_a − ε_i)⁻¹]` (a pair at or under `DENOMINATOR_FLOOR` given
//! 0), to a residual [`MICRO_SHARE`] of the turn's `‖e‖` in at most
//! [`MAX_MICRO`] products: the micro-iterations. `μ ≤ 0`, and below M's
//! lowest eigenvalue, so `x = v / v₀ = −(M − μ)⁻¹ f` descends whatever
//! M's inertia: past a saddle point, along its negative curvature.
//!
//! **The step is searched inside the Davidson's subspace** (the paper's
//! level-shifted step): the augmented Hessian with its gradient scaled,
//! `[[0, α fᵀ], [α f, M]]`, has the lowest eigenpair `(μ, (u₀, u))` with
//! `x = u / (α u₀) = −(M − μ)⁻¹ f`, the Newton step level-shifted by μ,
//! which falls and shortens the step as α grows. In the subspace V the
//! Davidson leaves (its [`Eigensolver::projected`]: `G = Vᵀ A V` and V's
//! head row h), the scaled problem is `G + (α − 1)(h gᵀ + g hᵀ)`,
//! `g = G h` the gradient's column projected (V holds the head's unit
//! vector, its start, and never collapses), an `m × m` matrix on the
//! host, m at most [`MAX_MICRO`]. When the α = 1 step `‖x‖` is within
//! the trust radius h it is the step; otherwise α is bisected until
//! `‖x‖ = h`, `‖x‖² = (1 − u₀²) / (α u₀)²` of the unit Ritz vector,
//! `u₀ = hᵀy`. The step κ is that Ritz vector's tail over `α u₀`,
//! formed on gpu0 as `V y` by host scalars
//! ([`Eigensolver::combine`]), and the model's change `4 q(κ)` is the
//! subspace's: `fᵀκ = gᵀy / (α u₀)` and `κᵀMκ = (yᵀGy − 2 u₀ gᵀy) /
//! (α u₀)²`, with no further product. (Scaling the α = 1 step into the
//! radius instead, `κ = x / α`, took the same macro-iterations and J/K
//! passes on every case of `tools/scf_hard_cases.py`, #2499.)
//! A trial is one J/K pass at `C_ref exp(K)` (GDM's exact
//! rotation): a trial whose energy rises above the reference's by more
//! than the pass's rounding (GDM's `rise_bar`) is rejected and the step
//! searched again in the same subspace at [`SHRINK`] of its length, no
//! Davidson again; an accepted one updates h by the ratio `r` of the
//! actual to the predicted change, [`SHRINK`] of the step under
//! [`POOR`], [`GROW`] above [`GOOD`] to at most [`MAX_RADIUS`], and is
//! the next reference.
//!
//! **Host reads**: a trial's one, its energy, residual and GDM's flags;
//! a Davidson's one an iteration (its own); and one after it, of the
//! projected problem the step is searched in
//! ([`Eigensolver::read_projected`]). Every BLAS coefficient is a host
//! scalar; nothing is uploaded.

use contracts::debug_requires;
use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core::{eq, le, lt};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{Density, JkSum};
use fb_recipes::davidson::{Davidson, Eigensolver, ascending, jacobi};

use crate::gdm::{GdmTenants, preconditioner};
use crate::orbital_hessian::OrbitalHessian;
use crate::{GPU0, OP_N, OP_T};

/// The trust radius of the first step, `‖κ‖_F` in radians: under GDM's
/// largest rotation of 0.5 rad in κ's largest singular value.
pub(crate) const INITIAL_RADIUS: f64 = 0.4;

/// The largest trust radius: three-quarters of the rotation's series'
/// accurate range of 1.5 rad in κ's largest singular value, which `‖κ‖_F`
/// bounds.
const MAX_RADIUS: f64 = 1.0;

/// A rejected step, and an accepted one under [`POOR`], leave the radius
/// at this share of the step's length.
pub(crate) const SHRINK: f64 = 0.7;

/// An accepted step above [`GOOD`] grows the radius by this factor.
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

/// TRAH's tenants of the loop's layout at `n` AOs and `o` occupied
/// orbitals: on gpu0 the Davidson's at one root over `n_vir n_occ + 1`,
/// the eigenvector, the gaps, the preconditioner, the product's left
/// factor, `G C_o` block and sum at a pass of one density; pinned, the
/// eigenvalue's, the residual's, the pass's J/K weights' and the
/// trial's flags' host ends.
pub(crate) struct TrahSpans {
    dims: (usize, usize),
    davidson: Davidson,
    vectors: Span<f64>,
    gap: Span<f64>,
    prec: Span<f64>,
    left: Span<f64>,
    half: Span<f64>,
    sum: Span<f64>,
    h_values: Span<f64>,
    h_weights: Span<f64>,
    h_info: Span<i32>,
}

impl TrahSpans {
    /// TRAH's spans at `n` AOs and `o` occupied orbitals, after the loop's
    /// in `dev` and `pin`. Its extents fit the BLAS's `i32` wherever GDM's
    /// do, which [`layout`](crate::layout) lays out first: the subspace's
    /// `16 (n_vir n_occ + 1)` is under GDM's history's `18 n_vir n_occ`
    /// from 8 rotations on, and at most 64 below. The subspace, at most
    /// [`MAX_MICRO`], is under the Davidson's syevd path, so `lwork` is
    /// asked for nothing.
    ///
    /// # Errors
    /// The Davidson's layout's: `lwork`'s failure.
    #[debug_requires(
        lt!(0, o) && lt!(o, n),
        "an occupied and a virtual orbital, as GDM's spans refused"
    )]
    pub(crate) fn new(
        dev: &mut Layout,
        pin: &mut Layout,
        (n, o): (usize, usize),
        lwork: impl FnOnce(usize) -> Result<usize>,
    ) -> Result<Self> {
        let v = n - o;
        let order = v * o + 1;
        let subspace = MAX_MICRO.min(order);
        Ok(TrahSpans {
            dims: (n, o),
            davidson: Davidson::new(dev, pin, order, 1, subspace, lwork)?,
            vectors: dev.span(order),
            gap: dev.span(v * o),
            prec: dev.span(order),
            left: dev.span(n * o),
            half: dev.span(n * o),
            sum: dev.span(n * n),
            h_values: pin.span(1),
            h_weights: pin.span(2),
            h_info: pin.span(3),
        })
    }

    /// The tenants, carved from `scratch` once a run.
    pub(crate) fn carve<'a>(self, scratch: &'a Lease<'_>) -> Trah<'a> {
        let dev = |span| scratch.device(GPU0, span);
        let pin = |span| scratch.pinned(GPU0, span);
        let mut h_weights = pin(self.h_weights);
        OrbitalHessian::weights(&mut h_weights, 1);
        Trah {
            dims: self.dims,
            solver: self.davidson.carve(scratch),
            vectors: dev(self.vectors),
            gap: dev(self.gap),
            prec: dev(self.prec),
            left: dev(self.left),
            half: dev(self.half),
            sum: dev(self.sum),
            h_values: pin(self.h_values),
            h_weights,
            h_info: Some(scratch.pinned(GPU0, self.h_info)),
        }
    }
}

/// TRAH's tenants for one run ([`TrahSpans::carve`]).
pub(crate) struct Trah<'a> {
    dims: (usize, usize),
    solver: Eigensolver<'a>,
    /// The step's Ritz vector, `(u₀, u)` ([`Trah::within`]): the step's
    /// direction is its tail.
    pub(crate) vectors: DeviceScratch<'a, f64>,
    gap: DeviceScratch<'a, f64>,
    prec: DeviceScratch<'a, f64>,
    left: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    sum: DeviceScratch<'a, f64>,
    /// The eigenvalue and its residual.
    h_values: PinnedScratch<'a, f64>,
    h_weights: PinnedScratch<'a, f64>,
    h_info: Option<PinnedScratch<'a, i32>>,
}

/// A macro-iteration's Davidson, on the host; its subspace, which the
/// step is searched in, stays in the solver ([`Trah::within`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Newton {
    /// The augmented Hessian's lowest eigenvalue μ, in M's units.
    pub(crate) mu: f64,
    /// The micro-iterations, and the eigenpair's residual.
    pub(crate) micro: usize,
    pub(crate) residual: f64,
}

/// A step in a trust radius ([`Trah::within`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scaled {
    /// The factor on the Ritz vector's tail: `κ = t u`.
    pub(crate) t: f64,
    /// `‖κ‖`.
    pub(crate) length: f64,
    /// The model's change of the energy along κ, hartree.
    pub(crate) predicted: f64,
}

/// The step at the trust radius `radius` from a subspace's projected
/// augmented Hessian: its order `m`, `G` (`m × m`, column-major) and V's
/// head row `head`; the Ritz vector's coefficients into `y` (the module
/// doc's "The step is searched").
///
/// # Errors
/// `Numerical` for a Ritz vector with no head, which no step divides, or
/// a radius no finite α reaches.
#[debug_requires(
    le!(1, m) && le!(m, MAX_MICRO) && eq!(g.len(), m * m) && eq!(head.len(), m) && le!(m, y.len()),
    "a subspace of 1 to MAX_MICRO vectors, its G and head row, y holds its coefficients"
)]
fn step((m, g, head): (usize, &[f64], &[f64]), radius: f64, y: &mut [f64]) -> Result<Scaled> {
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
                "scf: TRAH: the augmented Hessian's lowest Ritz vector at α = {alpha:.3e} has \
                 head {u0:.3e}: no step along it"
            )));
        }
        let norm2: f64 = y[..m].iter().map(|c| c * c).sum();
        let length = (norm2 - u0 * u0).max(0.0).sqrt() / (alpha * u0.abs());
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
                    "scf: TRAH: no level shift brings the step under the trust radius \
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
        predicted: 4.0 * q,
    })
}

/// The trust radius after an accepted step `step` of ratio `ratio`, from
/// `radius` (the module doc's "The step is searched").
pub(crate) fn updated(radius: f64, step: &Scaled, ratio: f64) -> f64 {
    if ratio < POOR {
        SHRINK * step.length
    } else if ratio > GOOD {
        (GROW * radius).min(MAX_RADIUS)
    } else {
        radius
    }
}

impl Trah<'_> {
    /// A trial's one read, after its last enqueue: the loop's `scalars`,
    /// E and `‖e‖²`, into `h_scalars` and GDM's three flags, joined, one
    /// wait. `h_scalars`, handed back.
    ///
    /// # Errors
    /// An enqueue's or the read's failure; `Numerical` for a failed
    /// eigensolve.
    ///
    /// # Panics
    /// If an earlier read failed, which took the flags' host end with it.
    pub(crate) fn read<'q>(
        &mut self,
        gpu: &mut GpuResources,
        g: &GdmTenants<'_>,
        (h_scalars, scalars): (PinnedScratch<'q, f64>, &impl DeviceSlice<f64>),
    ) -> Result<PinnedScratch<'q, f64>> {
        let h_info = self
            .h_info
            .take()
            .expect("the flags' host end is home: no earlier read failed");
        let on = gpu.stream();
        let read = on
            .download(h_scalars, scalars)?
            .join(on.download(h_info, g.info())?)?;
        let (h_scalars, info) = turn_read!(read)?;
        let failed = info.iter().position(|&i| i != 0).map(|at| (at, info[at]));
        self.h_info = Some(info);
        if let Some((at, flag)) = failed {
            let which = [
                "the rotation's κᵀκ",
                "F's occupied block",
                "F's virtual block",
            ][at];
            return Err(Error::numerical(format!(
                "scf: TRAH's syevd of {which}: info = {flag}"
            )));
        }
        Ok(h_scalars)
    }

    /// The macro-iteration at the reference `g` made pseudo-canonical
    /// ([`GdmTenants::canonical`]) at the turn's residual `norm`: the gaps
    /// and the preconditioner formed on gpu0 from its orbital energies,
    /// the Davidson over the augmented Hessian, each product a J/K pass by
    /// `jk` (the module doc's "A macro-iteration"). The eigenpair's
    /// scalars; its subspace, which [`Trah::within`] searches, read into
    /// the solver.
    ///
    /// # Errors
    /// An enqueue's, a read's or `jk`'s failure; and the Davidson's
    /// stagnation, `Numerical`.
    pub(crate) fn solve<F>(
        &mut self,
        held: &mut Held<'_>,
        jk: &mut F,
        g: &GdmTenants<'_>,
        norm: f64,
    ) -> Result<Newton>
    where
        F: FnMut(&mut Held<'_>, (&[Density<'_>], bool), &mut [JkSum<'_, '_>]) -> Status,
    {
        let (n, o) = self.dims;
        let v = n - o;
        let (no, vo) = (n * o, v * o);
        let order = vo + 1;
        // In range: the layout refused an n² past i32.
        let (vi, oi, voi) = (v as i32, o as i32, vo as i32);
        let (c_pc, epsilon, gradient, constants) = g.frame();
        let gpu = &*held.gpu(GPU0);
        // ε_a − ε_i at `a + n_vir i`, by two rank-one gemms.
        let (e_o, e_v) = (part(epsilon, 0, o), part(epsilon, o, v));
        let (ones_o, ones_v) = (part(constants, 0, o), part(constants, 0, v));
        gpu.gemm(
            OP_N,
            OP_T,
            vi,
            oi,
            1,
            1.0,
            &e_v,
            vi,
            &ones_o,
            oi,
            0.0,
            &mut self.gap,
            vi,
        )?;
        gpu.gemm(
            OP_N,
            OP_T,
            vi,
            oi,
            1,
            -1.0,
            &ones_v,
            vi,
            &e_o,
            oi,
            1.0,
            &mut self.gap,
            vi,
        )?;
        // [1, (ε_a − ε_i)⁻¹]: GDM's 1 / 4(ε_a − ε_i), times 4.
        let gpu = held.gpu(GPU0);
        preconditioner(
            gpu,
            (v, o),
            (epsilon, constants),
            &mut part_mut(&mut self.half, 0, vo),
            &mut part_mut(&mut self.left, 0, vo),
        )?;
        gpu.geam(
            OP_N,
            OP_N,
            voi,
            1,
            4.0,
            &part(&self.half, 0, vo),
            voi,
            0.0,
            &part(&self.half, 0, vo),
            voi,
            &mut part_mut(&mut self.prec, 1, vo),
            voi,
        )?;
        gpu.stream()
            .copy_device(&mut part_mut(&mut self.prec, 0, 1), &part(constants, 0, 1))?;

        let hessian = OrbitalHessian::new(
            (n, o),
            (part(c_pc, 0, no), part(c_pc, no, n * v)),
            part(&self.gap, 0, vo),
            &self.h_weights,
        );
        let f = part(gradient, 0, vo);
        let (left, half, sum) = (&mut self.left, &mut self.half, &mut self.sum);
        let mut residual = [0.0];
        let tolerance = MICRO_SHARE * norm;
        let solved = self.solver.solve(
            held,
            "scf: TRAH's micro-iterations",
            &self.prec,
            (&[0], None),
            (tolerance, MAX_MICRO, f64::NEG_INFINITY),
            (&mut self.h_values[..1], &mut residual),
            &mut self.vectors,
            |held, input, output| {
                for c in 0..input.len() / order {
                    let at = c * order;
                    let tail = part(input, at + 1, vo);
                    hessian.apply(
                        held,
                        jk,
                        (&mut *left, &mut *half, std::slice::from_mut(&mut *sum)),
                        (&tail, 1),
                        &mut part_mut(output, at + 1, vo),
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
                        &f,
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
                        &f,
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
                    "scf: TRAH: the micro-iterations' cap, {MAX_MICRO}: |r| = {:.3e} against \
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
    pub(crate) fn within(
        &mut self,
        gpu: &GpuResources,
        newton: &Newton,
        radius: f64,
    ) -> Result<Scaled> {
        let mut y = [0.0; MAX_MICRO];
        let s = step(self.solver.projected(), radius, &mut y)?;
        let (m, _, _) = self.solver.projected();
        self.solver.combine(gpu, &y[..m], &mut self.vectors)?;
        log::debug!(
            "scf: TRAH: the step {:.3e} at the trust radius {radius:.3e}, mu = {:.6e}",
            s.length,
            newton.mu
        );
        Ok(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The model's change along the step is `fᵀκ + ½ κᵀ M κ`, four times,
    /// on a 2 × 2 M and its augmented Hessian `A` as the whole subspace
    /// (V the unit vectors, so G = A and the head row e₀): within the
    /// radius, and at the radius when it binds; and the step is
    /// `−(M − λ)⁻¹ f` for one λ under M's lowest eigenvalue, the paper's
    /// level-shifted step.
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
        let e = step((2, &a, &[1.0, 0.0]), 1.0, &mut [0.0; 2]).expect_err("no step");
        assert_eq!(e.kind, ErrorKind::Numerical, "{e}");
        assert!(e.message.contains("at α = 1.000e0 has head"), "{e}");
    }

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
        let full = step((3, &a, &head), 1e3, &mut [0.0; 3])
            .expect("a step")
            .length;
        for radius in [10.0, 0.5 * full, 0.1 * full] {
            let mut y = [0.0; 3];
            let s = step((3, &a, &head), radius, &mut y).expect("a step");
            let kappa = [s.t * y[1], s.t * y[2]];
            let mk = [
                m[0][0] * kappa[0] + m[0][1] * kappa[1],
                m[1][0] * kappa[0] + m[1][1] * kappa[1],
            ];
            let q = f[0] * kappa[0] + f[1] * kappa[1] + 0.5 * (kappa[0] * mk[0] + kappa[1] * mk[1]);
            assert!(
                (s.predicted - 4.0 * q).abs() < 1e-12,
                "radius {radius}: {} against {}",
                s.predicted,
                4.0 * q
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
