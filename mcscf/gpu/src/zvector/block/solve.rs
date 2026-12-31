//! Solves the block's columns batch by batch: the Schur elimination, H̃'s `pcg`, the dynamic
//! weights' Woodbury step, the unreduced residual and its refinements.

use contracts::debug_requires;
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::Held;
use fb_recipes::pcg::Solver;

use super::super::probe::{Column, precondition, probe_column};
use super::super::{GPU0, rotating_pairs};
use super::{BlockTenants, Dynamic, Lambda};
use crate::as_i32;
use crate::relaxed_hessian::RelaxedHessian;

mod dynamic;
mod schur;
mod unreduced;

/// A column's unreduced residual above this is refused at a tolerance at
/// or under it: the inner CI solves inside H̃ can stop on a direction
/// `H₀ − E_r` is not positive along, and the CP equations are checked on
/// what nothing inner stands in for.
const UNREDUCED_CEILING: f64 = 1e-6;
/// The share of the block solve's tolerance t that each of its two solves,
/// the CI rows' w and H̃'s λ_o, stops at. A column's unreduced residual is
/// `‖r‖² = r_o² + ‖e_w + e_δ‖² + r_Θ²`: the orbital rows are H̃'s true
/// residual r_o, the CI rows w's e_w plus the inner CI responses' e_δ, and
/// the rotation rows r_Θ the roots' own residual against λ_c, which the
/// refinements remove (`block`'s "The block solve", 6.). Each at t the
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
/// The refinements of the block solve past its first pass, at fixed
/// weights and in either dynamic orientation (`block`'s "The block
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

/// The unreduced residual above which a pass's column solved to
/// `tolerance` t is refused, `last` when no refinement is left:
///
/// - at a t at or under [`UNREDUCED_CEILING`], that ceiling, at every pass;
/// - past it, `t + UNREDUCED_CEILING` at the last pass and none before. The
///   stops hold a pass's own rows under t ([`UNREDUCED_SHARE`],
///   [`INNER_SHARE`]), factor 1. What they do not hold can grow with t (the
///   roots' Z-vectors, solved to the same t, through `W′ᵀ a`), so a first
///   pass can stand past any fixed room, and each refinement shrinks it
///   ([`REFINEMENTS`]): the ceiling's own room is for what is left. A
///   residual past the sum is one the refinements do not reduce.
fn unreduced_ceiling(tolerance: f64, last: bool) -> f64 {
    if tolerance <= UNREDUCED_CEILING {
        UNREDUCED_CEILING
    } else if last {
        tolerance + UNREDUCED_CEILING
    } else {
        f64::INFINITY
    }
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

/// Holds a block of rows a column after another, the caller's right-hand side or a start's λ₀:
/// over the pairs, the CI rows and the rotating pairs.
#[derive(Clone, Copy)]
struct Rows<'s> {
    orbital: &'s [f64],
    ci: &'s [f64],
    rotation: &'s [f64],
}

/// Holds the system one block solve takes: its rows, its stop, the dynamic weights' term and
/// its orientation, and the start.
#[derive(Clone, Copy)]
struct System<'s> {
    rhs: Rows<'s>,
    tolerance: f64,
    dynamic: Option<&'s Dynamic<'s>>,
    /// W′ᵀ in W′'s place, the gradient's orientation.
    transposed: bool,
    start: Option<Rows<'s>>,
}

/// Holds the solve's extents: the pairs n, the CI rows `l = R L`, the roots r, the rotating
/// pairs p, the layout's k and a root's length, and n, l and r as BLAS takes them.
#[derive(Clone, Copy)]
struct Extents {
    n: usize,
    l: usize,
    r: usize,
    p: usize,
    k: usize,
    full: usize,
    ni: i32,
    li: i32,
    ri: i32,
}

/// Holds one batch of columns: its first, its count kb, and the pairs, CI rows and rotations
/// over it.
#[derive(Clone, Copy)]
struct Batch {
    first: usize,
    kb: usize,
    nk: usize,
    lk: usize,
    pb: usize,
    kbi: i32,
}

/// Holds a pass's largest column: its unreduced residual and its orbital, CI and rotation
/// rows' squared parts.
struct Largest {
    column: usize,
    residual: f64,
    rows: [f64; 3],
}

/// Holds the tenants by role for one stage, the host work cut into its pieces.
struct Parts<'t, 'a> {
    solver: &'t mut Solver<'a>,
    /// Over the pairs: b, −b̃ (then the orbital residual), λ_o, zeros and a product's rows.
    b: &'t mut DeviceScratch<'a, f64>,
    minus: &'t mut DeviceScratch<'a, f64>,
    lambda_o: &'t mut DeviceScratch<'a, f64>,
    zeros: &'t mut DeviceScratch<'a, f64>,
    y_o: &'t mut DeviceScratch<'a, f64>,
    /// Over the CI rows: −y, w (then the CI residual), λ_c and a product's rows.
    minus_y: &'t mut DeviceScratch<'a, f64>,
    w: &'t mut DeviceScratch<'a, f64>,
    lambda_c: &'t mut DeviceScratch<'a, f64>,
    y_c: &'t mut DeviceScratch<'a, f64>,
    inverse: &'t mut DeviceScratch<'a, f64>,
    dots: &'t mut DeviceScratch<'a, f64>,
    h_io: &'t mut Option<PinnedScratch<'a, f64>>,
    /// The host work, in `block_work_len`'s order.
    zero_theta: &'t mut [f64],
    y_theta: &'t mut [f64],
    t: &'t mut [f64],
    theta_w: &'t mut [f64],
    theta: &'t mut [f64],
    gaps: &'t mut [f64],
    along: &'t mut [f64],
    s: &'t mut [f64],
    residuals: &'t mut [f64],
    m: &'t mut [f64],
    lu: &'t mut [f64],
    x: &'t mut [f64],
    w_prime: &'t mut [f64],
    gl: &'t mut [f64],
    c: &'t mut [f64],
}

impl BlockTenants<'_> {
    /// λ for the columns of the CP-CASSCF's right-hand side `rhs`
    /// (`block`'s "The block solve"), on `relaxed`, H̃ at the weights it was
    /// built at, each positive, laid out for at least the layout's `k`
    /// columns, with `diagonal` H's diagonal over the pairs; each column's
    /// CI rows' solve and H̃'s to half `tolerance` on their true residuals,
    /// and H̃'s inner CI responses meanwhile to the room that leaves them,
    /// (√3 − 1) / 2 of `tolerance` at the column's own size, so that at
    /// fixed weights its unreduced residual is under `tolerance` for a
    /// column of any norm, then checked on the unreduced equations, a
    /// column above `tolerance` refined on its residual at most three
    /// times (`block`'s "The block solve", 6.). `rhs` is the
    /// energy's rows, as [`derivative::Stacks`](crate::derivative::Stacks)
    /// holds them, a column after another: over the pairs (`count`), each
    /// root's CI rows `2 w_r Q H^x c_r` off every root in the full layout
    /// (`R L`), and `2 (w_r − w_s) H^x_rs` a rotating pair ([`rotating_pairs`]); the
    /// solve's rows are those over `2 w_r` and `2 (w_r − w_s)`. With
    /// `dynamic` the operator is `A + G W′ Gᵀ`, by Woodbury, and the
    /// refinements also shrink the roots' Z-vectors' share, which may
    /// stand above `tolerance`. From `start`, λ₀ laid out as `rhs` in the
    /// solve's coordinates (`into`'s), when given (`block`'s "The block
    /// solve", a start). Into `into`'s stacks; the
    /// probe column's Rayleigh quotient ρ back, an earlier solve's on
    /// `relaxed`, or the one handed to it, with no product (`block`'s
    /// "The block solve", 2.).
    ///
    /// # Errors
    /// `Divergence` for a singular H̃ (the probe's ρ at or under 1e-8 of
    /// max diag(H), or its solve meeting a direction H̃ is not positive
    /// along or 200 products), for a column's solve meeting such a
    /// direction (a saddle), or for a column whose unreduced residual is
    /// above 1e-6, or for a `tolerance` past 1e-6 above `tolerance` + 1e-6
    /// once the refinements are spent, naming it; `MaxIterationsExceeded` for a column past 200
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
    #[expect(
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
        let system = System {
            rhs: Rows {
                orbital: rhs.0,
                ci: rhs.1,
                rotation: rhs.2,
            },
            tolerance,
            dynamic,
            transposed: false,
            start: start.map(|(orbital, ci, rotation)| Rows {
                orbital,
                ci,
                rotation,
            }),
        };
        self.oriented(held, relaxed, system, diagonal, into)
    }

    /// [`Self::solve`] with the dynamic weights' term in the gradient's
    /// orientation, `A + G W′ᵀ Gᵀ` (`block`'s "The block solve", step
    /// 4): the multipliers of a functional whose orbital rows `rhs` holds,
    /// b̃ = b + G q with q the functional's explicit weight derivative
    /// contracted with W′ᵀ, at a dynamically weighted average. Gᵀ λ_o is
    /// then a of `(1 + M W′ᵀ) a = Gᵀ λ₀`, and the mix's correction u = W′ᵀ a.
    /// A column whose unreduced residual is above `tolerance` is refined
    /// on it, at most three times (`block`'s "The block solve", 6.), so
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
    #[expect(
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
        let system = System {
            rhs: Rows {
                orbital: rhs.0,
                ci: rhs.1,
                rotation: rhs.2,
            },
            tolerance,
            dynamic: Some(dynamic),
            transposed: true,
            start: start.map(|(orbital, ci, rotation)| Rows {
                orbital,
                ci,
                rotation,
            }),
        };
        self.oriented(held, relaxed, system, diagonal, into)
    }
}

impl<'a> BlockTenants<'a> {
    /// [`Self::solve`]'s and [`Self::solve_transposed`]'s body, the
    /// dynamic weights' term W′ᵀ in W′'s place when `system` is transposed,
    /// from its start when given.
    fn oriented(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        system: System<'_>,
        diagonal: &[f64],
        into: &mut Lambda<'_>,
    ) -> Result<f64> {
        let (n, r, k) = (self.count, self.roots, self.k);
        let l = r * self.full;
        let weights: &[f64] = relaxed.weights;
        let p = rotating_pairs(weights).filter(|&q| q).count();
        let columns = into.products.len();
        // `Pcg::new`'s contracts held count k and R L k within an i32.
        let (ni, li, ri) = (as_i32(n)?, as_i32(l)?, as_i32(r)?);
        let full = self.full;
        let at = Extents {
            n,
            l,
            r,
            p,
            k,
            full,
            ni,
            li,
            ri,
        };
        let tolerance = system.tolerance;
        self.parts(at).zero_theta.fill(0.0);

        self.prepare(held, diagonal, at)?;
        self.rotation_gaps(held, relaxed, at)?;

        // The probe column: H̃ u = −s, its Rayleigh quotient ρ.
        let rho = self.curvature(held, relaxed, diagonal, tolerance, at)?;
        // With ρ handed in no probe product ran: the columns' first
        // harvests the deflation ("Deflation").
        relaxed.deflate();

        self.weight_jacobian(&system, at);

        // From a start, its pass makes no solve and the corrections after
        // it are refinements, one more than from zero.
        let passes = REFINEMENTS + usize::from(system.start.is_some());
        for first in (0..columns).step_by(k) {
            let kb = k.min(columns - first);
            let (nk, lk, pb) = (n * kb, l * kb, p * kb);
            let kbi = as_i32(kb)?;
            let batch = Batch {
                first,
                kb,
                nk,
                lk,
                pb,
                kbi,
            };
            into.products[first..first + kb].fill(0);
            for pass in 0..=passes {
                let started = pass == 0 && system.start.is_some();
                self.pass_rows(held, system.rhs, weights, at, batch, pass)?;

                if started {
                    self.take_start(held, system.start, at, batch)?;
                } else {
                    let any_ci = self.schur_rows(held, relaxed, &system, at, batch, pass)?;
                    self.reduced(held, relaxed, any_ci, at, batch)?;
                    self.orbital_columns(held, relaxed, tolerance, at, batch, into)?;
                    self.back_substitute(held, relaxed, at, batch)?;
                    if let Some(d) = system.dynamic {
                        self.woodbury_beta(held, d, weights, at, batch)?;
                        self.add_roots(held, d, at, batch)?;
                    }
                }

                if pass > 0 {
                    self.accumulate(held, system.rhs, weights, at, batch, into)?;
                }

                self.unreduced(held, relaxed, system.dynamic, at, batch)?;
                self.norms(held, at, batch)?;
                // A start's residual is r₀, the correction's right-hand
                // side, of any size.
                let ceiling = if started {
                    f64::INFINITY
                } else {
                    unreduced_ceiling(tolerance, pass == passes)
                };
                let (host, largest) = self.judge(held, at, batch, ceiling, into)?;
                self.lambda_down(held, host, at, batch, into)?;
                let Largest {
                    column,
                    residual,
                    rows: [orbital_rows, ci_rows, rotation_rows],
                } = largest;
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

    /// The tenants by role, the host work cut into its pieces at `at`.
    fn parts(&mut self, at: Extents) -> Parts<'_, 'a> {
        let BlockTenants {
            solver,
            orbital,
            ci,
            inverse,
            dots,
            h_io,
            h_work,
            ..
        } = self;
        let [b, minus, lambda_o, zeros, y_o] = orbital;
        let [minus_y, w, lambda_c, y_c] = ci;
        let Extents { n, r, p, k, .. } = at;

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
        Parts {
            solver,
            b,
            minus,
            lambda_o,
            zeros,
            y_o,
            minus_y,
            w,
            lambda_c,
            y_c,
            inverse,
            dots,
            h_io,
            zero_theta,
            y_theta,
            t,
            theta_w,
            theta,
            gaps,
            along,
            s,
            residuals,
            m,
            lu,
            x,
            w_prime,
            gl,
            c,
        }
    }

    /// The preconditioner and the zeros.
    fn prepare(&mut self, held: &mut Held<'_>, diagonal: &[f64], at: Extents) -> Status {
        let Parts {
            inverse,
            h_io,
            zeros,
            ..
        } = self.parts(at);
        let n = at.n;
        precondition(held, inverse, h_io, &diagonal[..n])?;
        let gpu = held.gpu(GPU0);
        gpu.stream().zero(zeros)?;
        Ok(())
    }

    /// The rotations' gaps E_s − E_r, the rotation rows' diagonal: one
    /// coupled product at Θ = 1, x_o and x_c zero.
    fn rotation_gaps(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        at: Extents,
    ) -> Status {
        let Parts {
            zeros,
            w,
            y_o,
            y_c,
            theta_w,
            gaps,
            ..
        } = self.parts(at);
        let Extents { n, l, p, .. } = at;
        let gpu = held.gpu(GPU0);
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
        Ok(())
    }

    /// The probe column on the block's tenants, its ρ back.
    fn curvature(
        &mut self,
        held: &mut Held<'_>,
        relaxed: &mut RelaxedHessian<'_, '_>,
        diagonal: &[f64],
        tolerance: f64,
        at: Extents,
    ) -> Result<f64> {
        let Parts {
            solver,
            minus,
            inverse,
            lambda_o,
            s,
            h_io,
            ..
        } = self.parts(at);
        let n = at.n;
        let column = Column {
            minus: part_mut(minus, 0, n),
            inverse: &*inverse,
            u: part_mut(lambda_o, 0, n),
            s,
            h_io,
        };
        probe_column(solver, held, relaxed, column, &diagonal[..n], tolerance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At or under 1e-6 the ceiling is 1e-6 at every pass, the default's;
    /// past it, the tolerance plus 1e-6 at the last pass alone, over the
    /// tolerance and of its order.
    #[test]
    fn the_unreduced_ceiling_follows_a_tolerance_past_it() {
        for tolerance in [1e-12, 1e-10, 5e-7, 1e-6] {
            for last in [false, true] {
                let ceiling = unreduced_ceiling(tolerance, last);
                assert_eq!(ceiling.to_bits(), 1e-6_f64.to_bits());
            }
        }
        for tolerance in [1.1e-6, 1e-5, 1e-4] {
            assert!(unreduced_ceiling(tolerance, false).is_infinite());
            let ceiling = unreduced_ceiling(tolerance, true);
            assert!((ceiling - tolerance - 1e-6).abs() < 1e-18);
            assert!(tolerance < ceiling && ceiling < 2.1 * tolerance);
        }
    }
}
