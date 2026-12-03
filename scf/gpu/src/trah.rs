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
//! **The step is scaled into the trust radius h**: `κ = x / α`, α the
//! least at or above 1 for which `‖κ‖ ≤ h`. From the eigenpair's two
//! rows, `fᵀx = μ` and `M x = μ x − f`, so the model's change along it is
//! `4 q(x / α) = 4 (μ/α + μ (‖x‖² − 1) / 2α²)`, read off μ and v₀ with
//! no further product, and `‖x‖² = (1 − v₀²) / v₀²` of the unit Ritz
//! vector. A trial is one J/K pass at `C_ref exp(K)` (GDM's exact
//! rotation): a trial whose energy rises above the reference's by more
//! than the pass's rounding (GDM's `rise_bar`) is rejected and the step
//! shortened to [`SHRINK`] of its length along the same eigenvector, no
//! Davidson again; an accepted one updates h by the ratio `r` of the
//! actual to the predicted change, [`SHRINK`] of the step under
//! [`POOR`], [`GROW`] above [`GOOD`] to at most [`MAX_RADIUS`], and is
//! the next reference. The paper rescales α inside the Davidson's
//! subspace; scaling the α = 1 step instead keeps the Davidson the
//! stability check's, the operator a closure, at the cost of a step off
//! the level-shifted one when the radius binds.
//!
//! **Host reads**: a trial's one, its energy, residual and GDM's flags; a
//! Davidson's two an iteration (its own); and the step's, v₀ after the
//! Davidson's last enqueue, before the rotation it scales. Every BLAS
//! coefficient is a host scalar; nothing is uploaded.

use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{Density, JkSum, PassTimes};

use crate::davidson::{Davidson, Eigensolver};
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

/// TRAH's tenants of the loop's layout at `n` AOs and `o` occupied
/// orbitals: on gpu0 the Davidson's at one root over `n_vir n_occ + 1`,
/// the eigenvector, the gaps, the preconditioner, the product's left
/// factor, `G C_o` block and sum at a pass of one density; pinned, the
/// eigenvalue's, the residual's, v₀'s, the pass's J/K weights' and the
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
    h_head: Span<f64>,
    h_weights: Span<f64>,
    h_info: Span<i32>,
}

impl TrahSpans {
    /// TRAH's spans at `n` AOs and `o` occupied orbitals, after the loop's
    /// in `dev` and `pin`.
    ///
    /// # Errors
    /// `Unsupported` for no virtual or no occupied orbital, and for a
    /// subspace past the BLAS's i32.
    pub(crate) fn new(dev: &mut Layout, pin: &mut Layout, (n, o): (usize, usize)) -> Result<Self> {
        let v = n.saturating_sub(o);
        if o == 0 || v == 0 {
            return Err(Error::unsupported(format!(
                "scf: TRAH rotates occupied into virtual orbitals, and {o} of {n} are occupied"
            )));
        }
        let order = v * o + 1;
        let subspace = MAX_MICRO.min(order);
        if order
            .checked_mul(subspace)
            .is_none_or(|e| i32::try_from(e).is_err())
        {
            return Err(Error::unsupported(format!(
                "scf: TRAH's augmented Hessian of order {order} in a subspace of {subspace} is \
                 past the BLAS's i32"
            )));
        }
        Ok(TrahSpans {
            dims: (n, o),
            davidson: Davidson::new(dev, pin, order, 1, subspace),
            vectors: dev.span(order),
            gap: dev.span(v * o),
            prec: dev.span(order),
            left: dev.span(n * o),
            half: dev.span(n * o),
            sum: dev.span(n * n),
            h_values: pin.span(1),
            h_head: pin.span(1),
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
            h_head: Some(pin(self.h_head)),
            h_weights,
            h_info: Some(scratch.pinned(GPU0, self.h_info)),
        }
    }
}

/// TRAH's tenants for one run ([`TrahSpans::carve`]).
pub(crate) struct Trah<'a> {
    dims: (usize, usize),
    solver: Eigensolver<'a>,
    /// The augmented Hessian's lowest eigenvector, `(v₀, v)`: the step's
    /// direction is its tail.
    pub(crate) vectors: DeviceScratch<'a, f64>,
    gap: DeviceScratch<'a, f64>,
    prec: DeviceScratch<'a, f64>,
    left: DeviceScratch<'a, f64>,
    half: DeviceScratch<'a, f64>,
    sum: DeviceScratch<'a, f64>,
    /// The eigenvalue and its residual.
    h_values: PinnedScratch<'a, f64>,
    /// The host ends of copies, home between them.
    h_head: Option<PinnedScratch<'a, f64>>,
    h_weights: PinnedScratch<'a, f64>,
    h_info: Option<PinnedScratch<'a, i32>>,
}

/// A macro-iteration's eigenpair, on the host: what scales its step.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Newton {
    /// The augmented Hessian's lowest eigenvalue μ, in M's units.
    pub(crate) mu: f64,
    /// The eigenvector's head v₀.
    head: f64,
    /// `‖x‖`, `x = v / v₀`, the unscaled step.
    length: f64,
    /// The micro-iterations, and the eigenpair's residual.
    pub(crate) micro: usize,
    pub(crate) residual: f64,
}

/// A step scaled into a trust radius ([`Newton::within`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scaled {
    /// The factor on the eigenvector's tail: `κ = t v`.
    pub(crate) t: f64,
    /// `‖κ‖`.
    pub(crate) length: f64,
    /// The model's change of the energy along κ, hartree.
    pub(crate) predicted: f64,
}

impl Newton {
    /// The step at the trust radius `radius`: `κ = x / α`, `α = max(1,
    /// ‖x‖ / radius)`, its length and the model's change `4 q(κ)` (the
    /// module doc's "The step is scaled").
    pub(crate) fn within(&self, radius: f64) -> Scaled {
        let s = (radius / self.length).min(1.0);
        let q = s * self.mu + 0.5 * s * s * self.mu * (self.length * self.length - 1.0);
        Scaled {
            t: s / self.head,
            length: s * self.length,
            predicted: 4.0 * q,
        }
    }
}

/// The trust radius after an accepted step `step` of ratio `ratio`, from
/// `radius` (the module doc's "The step is scaled").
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
    /// `jk` (the module doc's "A macro-iteration"), then v₀ read, one
    /// wait. The eigenpair's scalars; its vector in [`Trah::vectors`].
    ///
    /// # Errors
    /// An enqueue's, a read's or `jk`'s failure; the Davidson's
    /// stagnation, `Numerical`; and `Numerical` for an eigenvector with no
    /// head, which no step scales.
    ///
    /// # Panics
    /// If an earlier read failed, which took v₀'s host end with it.
    pub(crate) fn solve<F>(
        &mut self,
        held: &mut Held<'_>,
        jk: &mut F,
        g: &GdmTenants<'_>,
        norm: f64,
    ) -> Result<Newton>
    where
        F: FnMut(
            &mut Held<'_>,
            (&[Density<'_>], bool),
            &mut [JkSum<'_, '_>],
            Option<&mut PassTimes>,
        ) -> Status,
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
        let h_head = self
            .h_head
            .take()
            .expect("v₀'s host end is home: no earlier read failed");
        let on = held.gpu(GPU0).stream();
        let h_head = turn_read!(on.download(h_head, &part(&self.vectors, 0, 1))?)?;
        let head = h_head[0];
        self.h_head = Some(h_head);
        if head.abs() <= f64::EPSILON || !head.is_finite() {
            return Err(Error::numerical(format!(
                "scf: TRAH: the augmented Hessian's lowest eigenvector has head {head:.3e}: no \
                 step along it"
            )));
        }
        Ok(Newton {
            mu: self.h_values[0],
            head,
            length: ((1.0 - head * head).max(0.0)).sqrt() / head.abs(),
            micro,
            residual: residual[0],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The model's change along the scaled step is `fᵀκ + ½ κᵀ M κ`, four
    /// times, on a 2 × 2 M and its augmented Hessian's lowest pair, found
    /// in closed form; and the step's length is the radius when it binds.
    #[test]
    fn the_scaled_steps_change_is_the_models() {
        let (m, f) = ([[0.5, 0.1], [0.1, -0.2]], [0.3, -0.4]);
        // The lowest eigenpair of [[0, fᵀ], [f, M]] by inverse iteration on
        // the 3 × 3 matrix, shifted under its spectrum.
        let a = [
            [0.0, f[0], f[1]],
            [f[0], m[0][0], m[0][1]],
            [f[1], m[1][0], m[1][1]],
        ];
        let mut w = [1.0, 0.0, 0.0];
        let mut mu = 0.0;
        for _ in 0..200 {
            // Power iteration on (c I − A), c above the spectrum.
            let c = 3.0;
            let mut next = [0.0; 3];
            for r in 0..3 {
                next[r] = c * w[r] - (0..3).map(|k| a[r][k] * w[k]).sum::<f64>();
            }
            let norm = next.iter().map(|x| x * x).sum::<f64>().sqrt();
            w = next.map(|x| x / norm);
            mu = (0..3)
                .map(|r| w[r] * (0..3).map(|k| a[r][k] * w[k]).sum::<f64>())
                .sum();
        }
        let x = [w[1] / w[0], w[2] / w[0]];
        let length = (x[0] * x[0] + x[1] * x[1]).sqrt();
        let newton = Newton {
            mu,
            head: w[0],
            length,
            micro: 0,
            residual: 0.0,
        };
        for radius in [10.0, 0.5 * length] {
            let step = newton.within(radius);
            let kappa = [step.t * w[1], step.t * w[2]];
            let mk = [
                m[0][0] * kappa[0] + m[0][1] * kappa[1],
                m[1][0] * kappa[0] + m[1][1] * kappa[1],
            ];
            let q = f[0] * kappa[0] + f[1] * kappa[1] + 0.5 * (kappa[0] * mk[0] + kappa[1] * mk[1]);
            assert!(
                (step.predicted - 4.0 * q).abs() < 1e-12,
                "radius {radius}: {} against {}",
                step.predicted,
                4.0 * q
            );
            assert!(step.predicted < 0.0, "a descent");
            let norm = (kappa[0] * kappa[0] + kappa[1] * kappa[1]).sqrt();
            assert!((norm - step.length).abs() < 1e-12);
            assert!(step.length <= radius * (1.0 + 1e-12));
        }
    }
}
