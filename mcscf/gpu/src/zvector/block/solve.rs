//! Solves the block's columns batch by batch: the Schur elimination, H̃'s `pcg`, the dynamic
//! weights' Woodbury step, the unreduced residual and its refinements.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_recipes::LinearOperator;

use super::super::probe::{precondition, probe_column};
use super::super::{GPU0, MAX_PRODUCTS, rotating_pairs};
use super::{BlockTenants, Dynamic, Lambda};
use crate::dynamic_response::woodbury;
use crate::relaxed_hessian::RelaxedHessian;
use crate::{OP_N, OP_T, as_i32, as_i64, home};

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
    #[expect(clippy::too_many_lines, reason = "the solve, step by step")]
    #[expect(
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
        let (ni, li, ri) = (as_i32(n)?, as_i32(l)?, as_i32(r)?);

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
            let kbi = as_i32(kb)?;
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
                        as_i32(len)?,
                        1.0,
                        &every,
                        as_i32(len)?,
                        as_i64(len)?,
                        &every,
                        as_i32(len)?,
                        as_i64(len)?,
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
