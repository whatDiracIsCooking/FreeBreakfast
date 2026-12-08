//! A preconditioned conjugate gradient over a block of right-hand sides on
//! gpu0, every column in lockstep: the CPHF's solver (`docs/hessian.md`,
//! "The solver"). A port of `cpp-final:src/recipes/pcg` as
//! `cpp-final:src/response/cphf` drives it: from zero, the preconditioner a
//! diagonal on the device, and a direction with `p·Ap ≤ 0` an error.
//!
//! It solves `A X = B` for the columns of B, each by its own recurrence,
//! `A` symmetric positive definite and known only as the caller's
//! operator, `M` a diagonal. From `x = 0`, `r = b`, `p = s = M r`, a sweep:
//!
//! 1. applies `A` once, to the directions of the **active** columns, those
//!    whose `‖r‖` is above the tolerance, gathered side by side, and reads
//!    their `p·Ap`;
//! 2. steps each: `α = r·s / p·Ap`, `x += α p`, `r −= α Ap`;
//! 3. applies `M` to their residuals, gathered the same way, reads `‖r‖`
//!    and `r·s`, and sets `p = s + β p`, `β = r·s / (r·s)_old`, for each
//!    column another sweep can read.
//!
//! A column below the tolerance is never read or written again, so its X
//! is what it was when it stopped. At the end one more product over every
//! column gives the true residuals `‖A x − b‖`, which the recurrence's
//! `r` drifts from in rounding.
//!
//! **fp32 sweeps, then fp64 from a restart.** When the caller allows
//! them, the sweeps' products are asked of the operator in fp32 while
//! some column's `‖r‖` is above `ρ ‖b‖`, `ρ = 1e-7`, for at most
//! half the sweeps allowed.
//! An fp32 product is not A's: its error, a few `ε_f32` of it, enters
//! the recurrence's `r` as drift, so `r` no longer tracks `b − A x`
//! below about that error. At the first sweep past the fp32 phase the
//! recurrence restarts from the x it has, every column, with one fp64
//! product: `r = b − A x`, `p = s = M r`. Every later product is fp64,
//! the true residuals' too, so what the solve stops on and returns is the
//! fp64 recurrence's, whose drift is from the restart alone. Without
//! them every product is fp64 and the solve is the one above. A bound
//! early or late costs sweeps, never the stopping rule. The policy is
//! the solve's alone ([`Solver::solve`], the one entry): its callers say
//! whether their operator's fp32 product may be asked, and read back how
//! many were.
//!
//! **Two turns a sweep.** The host decides twice a sweep, on `p·Ap` (the
//! step) and on `‖r‖` and `r·s` (the stop and the next direction); each
//! decision reads its turn's scalars through one download after the turn's
//! last enqueue (`turn_read!`, `docs/gpu_layer.md`, "The runtime"), and
//! enqueues nothing before it has read them. The dots are one batched
//! GEMM each, and every `x`, `r` and `p` update a one-column GEMM against
//! a device `1.0`: every scalar a BLAS call takes is a host value.
//!
//! **Its vectors are the caller's step scratch**, laid out by [`Pcg::new`]
//! in `mem_budget` and again in `run`: on gpu0, `r` and `p`, `n × k` each,
//! the operator's gathered input and its output, `n × k` each at most, the
//! `2k` scalars and the `1.0`; pinned, the scalars' host end and the
//! `1.0`'s. A lease's spans are carved once a run, so `run` carves them
//! once ([`Pcg::carve`]) and the [`Solver`] it gets solves as many blocks
//! of at most `k` columns as the caller has, one after another, in them.

#![forbid(unsafe_code)]

use contracts::{debug_requires, requires};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{fits_i32, le};
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut, wwr_blas_operation,
    wwr_blas_side_mode,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use crate::LinearOperator;

/// The GPU the solver runs on: the privileged one.
const GPU0: usize = 0;

/// BLAS's untransposed operand.
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
/// BLAS's transposed operand.
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
/// `dgmm`'s diagonal on the left: `diag(x) A`.
const LEFT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;

/// The bound ρ of the module's "fp32 sweeps", where a solve allows them:
/// fp32 products while some column's `‖r‖` is above `ρ ‖b‖` and the
/// tolerance. Under the CPHF's tolerance over a right-hand side's norm,
/// so its fp32 phase ends on the tolerance, the cheapest switch
/// (`docs/hessian.md`, "fp32 early sweeps").
const FP32_UNTIL: f64 = 1e-7;

/// A lockstep solve's tenants of the caller's scratch, for blocks of at
/// most `k` columns of order `n`: the one layout `mem_budget` declares and
/// `run` carves.
pub struct Pcg {
    n: usize,
    k: usize,
    r: Span<f64>,
    p: Span<f64>,
    gathered: Span<f64>,
    product: Span<f64>,
    scalars: Span<f64>,
    one: Span<f64>,
    h_scalars: Span<f64>,
    h_one: Span<f64>,
}

/// The solve's tenants carved from a lease for one `run`
/// ([`Pcg::carve`]): it solves block after block in them.
pub struct Solver<'a> {
    n: usize,
    k: usize,
    r: DeviceScratch<'a, f64>,
    p: DeviceScratch<'a, f64>,
    gathered: DeviceScratch<'a, f64>,
    product: DeviceScratch<'a, f64>,
    scalars: DeviceScratch<'a, f64>,
    one: DeviceScratch<'a, f64>,
    /// The scalars' host end, home between turns; `None` once a read has
    /// failed, which ends the solver.
    h: Option<PinnedScratch<'a, f64>>,
    /// The `1.0`'s host end, likewise.
    h_one: Option<PinnedScratch<'a, f64>>,
}

impl Pcg {
    /// The solve's tenants, after what `device` and `pinned` already hold:
    /// `4 n k + 2 k + 1` doubles of gpu0's device scratch and `2 k + 1` of
    /// its pinned.
    #[requires(fits_i32!(n.checked_mul(k)), "a block of k columns of order n fits a 32-bit index")]
    #[debug_requires(le!(1, n) && le!(1, k), "a column, and an unknown")]
    pub fn new(device: &mut Layout, pinned: &mut Layout, n: usize, k: usize) -> Pcg {
        Pcg {
            n,
            k,
            r: device.span(n * k),
            p: device.span(n * k),
            gathered: device.span(n * k),
            product: device.span(n * k),
            scalars: device.span(2 * k),
            one: device.span(1),
            h_scalars: pinned.span(2 * k),
            h_one: pinned.span(1),
        }
    }

    /// The tenants carved from `scratch` on gpu0, once for the `run`.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    pub fn carve<'a>(self, scratch: &'a Lease<'_>) -> Solver<'a> {
        Solver {
            n: self.n,
            k: self.k,
            r: scratch.device(GPU0, self.r),
            p: scratch.device(GPU0, self.p),
            gathered: scratch.device(GPU0, self.gathered),
            product: scratch.device(GPU0, self.product),
            scalars: scratch.device(GPU0, self.scalars),
            one: scratch.device(GPU0, self.one),
            h: Some(scratch.pinned(GPU0, self.h_scalars)),
            h_one: Some(scratch.pinned(GPU0, self.h_one)),
        }
    }
}

impl Solver<'_> {
    /// X from zero for the `k` columns of `b` into `x`, each `n` long and
    /// one after another, `k` at most the layout's, the preconditioner
    /// `diag(diagonal)`, until every column's `‖r‖` is at or below
    /// `tolerance`; the true residuals `‖A x − b‖` into `residuals`, one a
    /// column, and the sweeps run with, of those, the sweeps whose product
    /// was asked in fp32.
    ///
    /// `op` is A ([`LinearOperator::apply`]): once a sweep, over the
    /// active columns, and once at the end over every column with `x` as
    /// its input. With `fp32` its fp32 product is asked in the module's
    /// "fp32 sweeps", until their bound `ρ` or half `max_iterations` ends
    /// them; the restart's product and every later one are fp64. Without
    /// it every product is fp64 and the fp32 sweeps are none.
    ///
    /// # Errors
    /// `MaxIterationsExceeded`, naming `step`, when a column is still above
    /// the tolerance after `max_iterations` sweeps; `Divergence`, naming
    /// `step`, when a direction has `p·Ap ≤ 0` (or NaN), so `A` is not
    /// positive definite; or the operator's, an enqueue's or a read's
    /// failure. After an error, `x` holds the iterate as far as it got.
    ///
    /// # Panics
    /// If an earlier solve's read failed, which took the scalars' host end
    /// with it.
    #[debug_requires(
        le!(1, residuals.len())
            && le!(residuals.len(), self.k)
            && le!(self.n * residuals.len(), b.len())
            && le!(self.n, diagonal.len())
            && le!(self.n * residuals.len(), x.len()),
        "a column and at most k, b and x hold them, diagonal one"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "the system, its stop, its result and its operator"
    )]
    pub fn solve(
        &mut self,
        held: &mut Held<'_>,
        step: &str,
        (b, diagonal): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        x: &mut impl DeviceSliceMut<f64>,
        (tolerance, max_iterations, fp32): (f64, usize, bool),
        residuals: &mut [f64],
        op: &mut impl LinearOperator,
    ) -> Result<(usize, usize)> {
        let mut fp32_sweeps = 0;
        let sweeps = self.recurrence(
            held,
            step,
            (b, diagonal),
            x,
            (tolerance, max_iterations, fp32.then_some(FP32_UNTIL)),
            residuals,
            |held, columns, input, output, fp32| {
                fp32_sweeps += usize::from(fp32);
                op.apply(held, columns, input, output, fp32)
            },
        )?;
        Ok((sweeps, fp32_sweeps))
    }

    /// [`Solver::solve`]'s recurrence, the fp32 phase's bound `ρ` given
    /// (`fp32_until`), `op` the operator; its contracts are the entry's.
    #[allow(
        clippy::too_many_arguments,
        reason = "the system, its stop, its result and its operator"
    )]
    #[allow(clippy::too_many_lines, reason = "the recurrence, turn for turn")]
    fn recurrence(
        &mut self,
        held: &mut Held<'_>,
        step: &str,
        (b, diagonal): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        x: &mut impl DeviceSliceMut<f64>,
        (tolerance, max_iterations, fp32_until): (f64, usize, Option<f64>),
        residuals: &mut [f64],
        mut op: impl FnMut(
            &mut Held<'_>,
            &[usize],
            &Part<'_, f64>,
            &mut PartMut<'_, f64>,
            bool,
        ) -> Status,
    ) -> Result<usize> {
        let Solver {
            n,
            r,
            p,
            gathered,
            product,
            scalars,
            one,
            h: home,
            h_one: home_one,
            ..
        } = self;
        let (n, k) = (*n, residuals.len());
        let mut h = home
            .take()
            .expect("the scalars' host end is home: no earlier read failed");
        let h_one = home_one
            .take()
            .expect("the 1.0's host end is home: no earlier read failed");
        // In range: `new` refused an n k past i32, and k is at most its.
        let (ni, ki, nk) = (n as i32, k as i32, n * k);
        #[allow(
            clippy::disallowed_macros,
            reason = "per column of the batch, ‖r‖ and r·s: 2 k doubles"
        )]
        let (mut norm, mut rs) = (vec![0.0; k], vec![0.0; k]);
        #[allow(
            clippy::disallowed_methods,
            reason = "the batch's column indices, k of them"
        )]
        let mut active = Vec::with_capacity(k);

        // x = 0, r = b, p = s = M r, and the device 1.0.
        let gpu = held.gpu(GPU0);
        gpu.stream().zero(&mut part_mut(x, 0, nk))?;
        gpu.stream()
            .copy_device(&mut part_mut(r, 0, nk), &part(b, 0, nk))?;
        gpu.dgmm(LEFT, ni, ki, &*r, ni, diagonal, &mut part_mut(p, 0, nk), ni)?;
        dots(gpu, n, k, (&*r, &*r), &mut part_mut(scalars, 0, k))?;
        dots(gpu, n, k, (&*r, &*p), &mut part_mut(scalars, k, k))?;
        let mut h_one = h_one;
        h_one[0] = 1.0;
        let staged_one = gpu.stream().upload(one, h_one)?;
        let read = gpu.stream().download(h, &part(&*scalars, 0, 2 * k))?;
        let (read, h_one) = turn_read!(read.join(staged_one)?)?;
        h = read;
        *home_one = Some(h_one);
        for j in 0..k {
            (norm[j], rs[j]) = (h[j].sqrt(), h[k + j]);
        }

        // ‖b‖ of each column, which the fp32 phase's bound ρ scales.
        #[allow(
            clippy::disallowed_methods,
            reason = "per column of the batch, ‖b‖: k doubles"
        )]
        let b_norm = norm.clone();
        let mut fp32 = fp32_until.is_some();
        let rho = fp32_until.unwrap_or(0.0);
        let mut sweeps = 0;
        loop {
            // The fp32 phase ends at its cap, or once every column is at
            // or under ρ ‖b‖ or the tolerance: a column the fp32
            // recurrence stopped is restarted too.
            if fp32
                && (sweeps >= max_iterations / 2
                    || (0..k).all(|j| norm[j] <= rho * b_norm[j] || norm[j] <= tolerance))
            {
                // The restart: r = b − A x by an fp64 product over every
                // column, p = s = M r, and their ‖r‖ and r·s.
                let largest =
                    |norm: &[f64]| (0..k).fold(0.0_f64, |l, j| l.max(norm[j] / b_norm[j]));
                let fp32_ratio = largest(&norm);
                fp32 = false;
                active.clear();
                active.extend(0..k);
                op(
                    held,
                    &active,
                    &part(&*x, 0, nk),
                    &mut part_mut(product, 0, nk),
                    false,
                )?;
                let gpu = held.gpu(GPU0);
                gpu.geam(
                    OP_N,
                    OP_N,
                    ni,
                    ki,
                    1.0,
                    &part(b, 0, nk),
                    ni,
                    -1.0,
                    &part(&*product, 0, nk),
                    ni,
                    &mut part_mut(r, 0, nk),
                    ni,
                )?;
                gpu.dgmm(LEFT, ni, ki, &*r, ni, diagonal, &mut part_mut(p, 0, nk), ni)?;
                dots(gpu, n, k, (&*r, &*r), &mut part_mut(scalars, 0, k))?;
                dots(gpu, n, k, (&*r, &*p), &mut part_mut(scalars, k, k))?;
                h = turn_read!(gpu.stream().download(h, &part(&*scalars, 0, 2 * k))?)?;
                for j in 0..k {
                    (norm[j], rs[j]) = (h[j].sqrt(), h[k + j]);
                }
                log::info!(
                    "{step}: fp32 products end after {sweeps} sweeps at the largest |r| / |b| \
                     {fp32_ratio:.3e} against {rho:.1e}; fp64 from a restart at x, its true \
                     |r| / |b| {:.3e}",
                    largest(&norm)
                );
            }
            // A NaN norm is not at or below the tolerance: its column stays
            // active, and its NaN curvature then stops the solve.
            active.clear();
            active.extend((0..k).filter(|&j| norm[j] > tolerance || norm[j].is_nan()));
            if active.is_empty() {
                break;
            }
            if sweeps == max_iterations {
                let largest = active.iter().fold(0.0_f64, |l, &j| l.max(norm[j]));
                *home = Some(h);
                return Err(Error::max_iterations_exceeded(format!(
                    "{step}: {} of {k} columns above the tolerance {tolerance:.1e} after \
                     {max_iterations} sweeps, the largest |r| {largest:.3e}",
                    active.len()
                )));
            }
            sweeps += 1;
            let (m, every) = (active.len(), active.len() == k);
            // In range: m is at most k.
            let mi = m as i32;

            // A p over the active columns, gathered unless they are all, and
            // their p·Ap.
            let gpu = held.gpu(GPU0);
            if !every {
                gather(gpu, n, &active, &*p, gathered)?;
            }
            {
                let directions = part(if every { &*p } else { &*gathered }, 0, n * m);
                op(
                    held,
                    &active,
                    &directions,
                    &mut part_mut(product, 0, n * m),
                    fp32,
                )?;
                let gpu = held.gpu(GPU0);
                dots(
                    gpu,
                    n,
                    m,
                    (&directions, &*product),
                    &mut part_mut(scalars, 0, m),
                )?;
            }
            let gpu = held.gpu(GPU0);
            h = turn_read!(gpu.stream().download(h, &part(&*scalars, 0, m))?)?;
            if let Some((i, &j)) = active
                .iter()
                .enumerate()
                .find(|&(i, _)| h[i] <= 0.0 || h[i].is_nan())
            {
                let curvature = h[i];
                *home = Some(h);
                return Err(Error::divergence(format!(
                    "{step}: p·Ap = {curvature:.3e} in column {j} at sweep {sweeps}: the \
                     operator is not positive definite"
                )));
            }
            for (i, &j) in active.iter().enumerate() {
                let alpha = rs[j] / h[i];
                axpy(
                    gpu,
                    n,
                    alpha,
                    &part(&*p, j * n, n),
                    one,
                    (1.0, &mut part_mut(x, j * n, n)),
                )?;
                axpy(
                    gpu,
                    n,
                    -alpha,
                    &part(&*product, i * n, n),
                    one,
                    (1.0, &mut part_mut(r, j * n, n)),
                )?;
            }

            // s = M r over the same columns into the product (A p is spent),
            // and their ‖r‖² and r·s.
            if !every {
                gather(gpu, n, &active, &*r, gathered)?;
            }
            {
                let residual = part(if every { &*r } else { &*gathered }, 0, n * m);
                let mut s = part_mut(product, 0, n * m);
                gpu.dgmm(LEFT, ni, mi, &residual, ni, diagonal, &mut s, ni)?;
                dots(
                    gpu,
                    n,
                    m,
                    (&residual, &residual),
                    &mut part_mut(scalars, 0, m),
                )?;
                dots(gpu, n, m, (&residual, &s), &mut part_mut(scalars, m, m))?;
            }
            h = turn_read!(gpu.stream().download(h, &part(&*scalars, 0, 2 * m))?)?;
            // p = s + β p for each column another sweep can read: not one
            // at the tolerance, and none after the last sweep.
            let last = sweeps == max_iterations;
            for (i, &j) in active.iter().enumerate() {
                norm[j] = h[i].sqrt();
                if last || norm[j] <= tolerance {
                    continue;
                }
                let beta = h[m + i] / rs[j];
                axpy(
                    gpu,
                    n,
                    1.0,
                    &part(&*product, i * n, n),
                    one,
                    (beta, &mut part_mut(p, j * n, n)),
                )?;
                rs[j] = h[m + i];
            }
        }

        // The true residuals: A x − b over every column, by one more
        // product, into the gathered block.
        active.clear();
        active.extend(0..k);
        op(
            held,
            &active,
            &part(&*x, 0, nk),
            &mut part_mut(product, 0, nk),
            false,
        )?;
        let gpu = held.gpu(GPU0);
        gpu.geam(
            OP_N,
            OP_N,
            ni,
            ki,
            1.0,
            &part(&*product, 0, nk),
            ni,
            -1.0,
            &part(b, 0, nk),
            ni,
            &mut part_mut(gathered, 0, nk),
            ni,
        )?;
        dots(
            gpu,
            n,
            k,
            (&*gathered, &*gathered),
            &mut part_mut(scalars, 0, k),
        )?;
        h = turn_read!(gpu.stream().download(h, &part(&*scalars, 0, k))?)?;
        for (residual, square) in residuals.iter_mut().zip(&h[..k]) {
            *residual = square.sqrt();
        }
        *home = Some(h);
        Ok(sweeps)
    }

    /// `A x − b` of the last solve's first `columns` columns, side by side,
    /// `n` each: the vectors whose norms are its true residuals, held
    /// until the next solve. The stationary forms that read a solution's
    /// error at second order take it (`docs/hessian.md`, "The equations").
    #[debug_requires(le!(columns, self.k), "at most the layout's k columns")]
    pub fn residual(&self, columns: usize) -> Part<'_, f64> {
        part(&self.gathered, 0, self.n * columns)
    }
}

/// `into[i] = u_i · v_i` for the `m` columns of order `n` of `u` and `v`,
/// side by side: one batched GEMM of `1 × 1` products.
fn dots(
    gpu: &mut GpuResources,
    n: usize,
    m: usize,
    (u, v): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    // In range: `new` refused an n k past i32, and m is at most k.
    let (ni, mi, stride) = (n as i32, m as i32, n as i64);
    gpu.gemm_strided_batched(
        OP_T, OP_N, 1, 1, ni, 1.0, u, ni, stride, v, ni, stride, 0.0, into, 1, 1, mi,
    )
}

/// `y = alpha u + beta y`, one column of order `n`: a GEMM of `u` by the
/// device `1 × 1` `one`, which holds 1.0.
fn axpy(
    gpu: &mut GpuResources,
    n: usize,
    alpha: f64,
    u: &impl DeviceSlice<f64>,
    one: &DeviceScratch<'_, f64>,
    (beta, y): (f64, &mut impl DeviceSliceMut<f64>),
) -> Status {
    // In range: `new` refused an n k past i32.
    let ni = n as i32;
    gpu.gemm(OP_N, OP_N, ni, 1, 1, alpha, u, ni, one, 1, beta, y, ni)
}

/// The listed `columns` of `from`, each of order `n`, copied side by side
/// into the head of `into`.
fn gather(
    gpu: &GpuResources,
    n: usize,
    columns: &[usize],
    from: &DeviceScratch<'_, f64>,
    into: &mut DeviceScratch<'_, f64>,
) -> Status {
    for (i, &j) in columns.iter().enumerate() {
        gpu.stream()
            .copy_device(&mut part_mut(into, i * n, n), &part(from, j * n, n))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! The solve on gpu0 (tier 4), its operator a GEMM by a dense matrix A
    //! on the device: `A = H Λ H`, H a Householder reflector, so its
    //! eigenvalues are Λ's exactly, from `λ_min = 1` to `κ = 100`, the
    //! preconditioner the inverse of A's diagonal. A probe step on a bus of
    //! its own uploads the case, solves and downloads X.
    //!
    //! **The bar, by analysis, one run.** A column's error is at most its
    //! true residual over `λ_min`, and the true residual is the recurrence's
    //! stopping `‖r‖ ≤ TOL` plus its drift, at most `n ε κ ‖b‖`; the host
    //! Cholesky reference is backward stable, so its own error is at most
    //! `n ε κ ‖x‖`. Each column is held within `TOL / λ_min` plus those two.
    #![allow(
        clippy::disallowed_methods,
        reason = "a test reads its results back, outside any step's run"
    )]
    #![allow(
        clippy::disallowed_macros,
        reason = "a test's host data, outside any step's run"
    )]

    use super::*;
    use std::sync::Arc;

    use fb_core::error_handling::ErrorKind;
    use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Kind, Ledger, LockId, PinnedBuf};
    use fb_core_gpu::flow::{Bus, Dag, Executor, Locks, Placement, Slot, Step, StepStreams, View};

    /// The order of A.
    const N: usize = 300;
    /// The right-hand sides.
    const K: usize = 8;
    /// The absolute tolerance on each column's residual norm.
    const TOL: f64 = 1e-10;
    /// A's condition number; its smallest eigenvalue is 1.
    const KAPPA: f64 = 100.0;

    /// What the probe solves.
    struct Case {
        /// A, `N × N`, column-major.
        a: Vec<f64>,
        /// B, `N × k`.
        b: Vec<f64>,
        /// The preconditioner's diagonal.
        diagonal: Vec<f64>,
        k: usize,
        max_iterations: usize,
        /// The operator the fp32 products are by, A perturbed, `N × N`:
        /// empty when the solve allows none.
        fp32: Vec<f64>,
    }

    struct Run {
        ledger: Ledger,
        locks: Locks,
        case: Case,
        probe: Slot<Solved>,
    }

    impl Bus for Run {
        type Shared = Case;
        fn shared(&self) -> &Case {
            &self.case
        }
        fn ledger(&self) -> &Ledger {
            &self.ledger
        }
        fn locks(&self) -> &Locks {
            &self.locks
        }
    }

    /// The probe's buffers and what the solve left.
    struct Solved {
        a: DeviceBuf<f64>,
        a_fp32: DeviceBuf<f64>,
        b: DeviceBuf<f64>,
        diagonal: DeviceBuf<f64>,
        x: DeviceBuf<f64>,
        staging: Option<PinnedBuf<f64>>,
        /// The sweeps and the fp32 sweeps, or the solve's error.
        result: Option<Result<(usize, usize)>>,
        /// X on the host, as the solve left it.
        x_host: Vec<f64>,
        residuals: Vec<f64>,
        /// The columns of each product, the last the true residuals'.
        trace: Vec<Vec<usize>>,
        /// Whether each product was asked in fp32.
        fp32: Vec<bool>,
    }

    #[derive(Clone, Copy)]
    struct Probe;

    /// The solve's layouts for `k` columns.
    fn layouts(k: usize) -> (Layout, Layout, Pcg) {
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let pcg = Pcg::new(&mut device, &mut pinned, N, k);
        (device, pinned, pcg)
    }

    impl Step<Run> for Probe {
        const NAME: &'static str = "pcg probe";
        type Output = Solved;
        type Reads = ();
        type Request = ();

        fn slot(bus: &Run) -> &Slot<Solved> {
            &bus.probe
        }

        fn placement(_: &Case) -> Placement {
            Placement::Gpu0
        }

        fn mem_budget(case: &Case, budget: &Budget<'_>) -> Result<Solved> {
            let (device, pinned, _) = layouts(case.k);
            budget.scratch(GPU0, Kind::Device, device.bytes());
            budget.scratch(GPU0, Kind::Pinned, pinned.bytes());
            budget.locks([LockId::Gpu(GPU0)]);
            Ok(Solved {
                a: budget.device(GPU0, N * N),
                a_fp32: budget.device(GPU0, if case.fp32.is_empty() { 1 } else { N * N }),
                b: budget.device(GPU0, N * case.k),
                diagonal: budget.device(GPU0, N),
                x: budget.device(GPU0, N * case.k),
                staging: Some(budget.pinned(GPU0, N * N)),
                result: None,
                x_host: Vec::new(),
                residuals: vec![0.0; case.k],
                trace: Vec::new(),
                fp32: Vec::new(),
            })
        }

        fn compute(
            out: &mut Solved,
            view: &View<'_, Run, Self>,
            held: &mut Held<'_>,
            _: &StepStreams,
            scratch: &Lease<'_>,
        ) -> Status {
            let case = view.shared();
            let k = case.k;
            let mut staging = out.staging.take().expect("the staging is home");
            for (dst, src) in [
                (&mut out.a, &case.a),
                (&mut out.a_fp32, &case.fp32),
                (&mut out.b, &case.b),
                (&mut out.diagonal, &case.diagonal),
            ] {
                if src.is_empty() {
                    continue;
                }
                staging[..src.len()].copy_from_slice(src);
                staging = held.gpu(GPU0).stream().upload(dst, staging)?.sync()?;
            }
            let (_, _, pcg) = layouts(k);
            let (a, a_fp32) = (&out.a, &out.a_fp32);
            let (trace, asked) = (&mut out.trace, &mut out.fp32);
            let ni = N as i32;
            out.result = Some(pcg.carve(scratch).solve(
                held,
                Probe::NAME,
                (&out.b, &out.diagonal),
                &mut out.x,
                (TOL, case.max_iterations, !case.fp32.is_empty()),
                &mut out.residuals,
                &mut |held: &mut Held<'_>,
                      columns: &[usize],
                      input: &Part<'_, f64>,
                      output: &mut PartMut<'_, f64>,
                      fp32: bool| {
                    trace.push(columns.to_vec());
                    asked.push(fp32);
                    let m = columns.len() as i32;
                    let by = if fp32 { a_fp32 } else { a };
                    held.gpu(GPU0).gemm(
                        OP_N, OP_N, ni, m, ni, 1.0, by, ni, input, ni, 0.0, output, ni,
                    )
                },
            ));
            let staging = held.gpu(GPU0).stream().download(staging, &out.x)?.sync()?;
            out.x_host = staging[..N * k].to_vec();
            out.staging = Some(staging);
            Ok(())
        }
        fn load(
            _: &mut Self::Output,
            _: &View<'_, Run, Self>,
            _: &mut Held<'_>,
            _: &StepStreams,
            _: &Lease<'_>,
        ) -> Status {
            unreachable!("the bus never loads {}", Self::NAME)
        }
        fn write(
            _: &Self::Output,
            _: &View<'_, Run, Self>,
            _: &mut Held<'_>,
            _: &StepStreams,
            _: &Lease<'_>,
        ) -> Status {
            Ok(())
        }
    }

    /// What a solve left: its sweeps and fp32 sweeps or error, X, the true
    /// residuals, the columns of each product and whether each was asked
    /// in fp32.
    type Left = (
        Result<(usize, usize)>,
        Vec<f64>,
        Vec<f64>,
        Vec<Vec<usize>>,
        Vec<bool>,
    );

    /// The solve of `case` on device 0.
    fn solve(case: Case) -> Left {
        let devices = [0];
        let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
        let bus = Arc::new(Run {
            ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
            locks: Locks::new(&devices),
            case,
            probe: Slot::new(),
        });
        let mut dag = Dag::new();
        dag.add(Probe);
        let plan = dag.build(bus).unwrap();
        let executor = Executor::new(2);
        plan.budget(&executor).unwrap();
        plan.execute(&executor).unwrap();
        let out = plan.output(Probe);
        (
            out.result.clone().unwrap(),
            out.x_host.clone(),
            out.residuals.clone(),
            out.trace.clone(),
            out.fp32.clone(),
        )
    }

    /// A fixed pseudo-random vector of `len`, from `seed`.
    fn noise(len: usize, seed: f64) -> Vec<f64> {
        (0..len)
            .map(|i| (seed + 1.618 * i as f64).sin() + 0.5 * (seed * 2.3 + 0.37 * i as f64).cos())
            .collect()
    }

    /// The Householder reflector `H = I − 2 v vᵀ / vᵀv`, column-major.
    fn reflector() -> Vec<f64> {
        let v = noise(N, 0.7);
        let vv: f64 = v.iter().map(|e| e * e).sum();
        let mut h = vec![0.0; N * N];
        for c in 0..N {
            for r in 0..N {
                h[r + N * c] = f64::from(u8::from(r == c)) - 2.0 * v[r] * v[c] / vv;
            }
        }
        h
    }

    /// `H diag(lambda) H`, exactly symmetric.
    fn operator(h: &[f64], lambda: &[f64]) -> Vec<f64> {
        let mut a = vec![0.0; N * N];
        for c in 0..N {
            for r in 0..=c {
                let e: f64 = (0..N)
                    .map(|i| h[r + N * i] * lambda[i] * h[c + N * i])
                    .sum();
                a[r + N * c] = e;
                a[c + N * r] = e;
            }
        }
        a
    }

    /// The SPD case: Λ geometric from 1 to κ, the inverse of A's diagonal,
    /// and the `K` right-hand sides, column j of norm `10⁻ʲ`.
    fn spd(max_iterations: usize) -> Case {
        let lambda: Vec<f64> = (0..N)
            .map(|i| KAPPA.powf(i as f64 / (N - 1) as f64))
            .collect();
        let a = operator(&reflector(), &lambda);
        let diagonal = (0..N).map(|i| 1.0 / a[i + N * i]).collect();
        let mut b = Vec::new();
        for j in 0..K {
            let col = noise(N, 3.1 + j as f64);
            let scale = 10f64.powi(-(j as i32)) / col.iter().map(|e| e * e).sum::<f64>().sqrt();
            b.extend(col.iter().map(|e| e * scale));
        }
        Case {
            a,
            b,
            diagonal,
            k: K,
            max_iterations,
            fp32: Vec::new(),
        }
    }

    /// `A x = b` by a host Cholesky factor `A = L Lᵀ`, column-major.
    fn cholesky_solve(a: &[f64], b: &[f64]) -> Vec<f64> {
        let mut l = vec![0.0; N * N];
        for j in 0..N {
            let d = a[j + N * j] - (0..j).map(|p| l[j + N * p] * l[j + N * p]).sum::<f64>();
            l[j + N * j] = d.sqrt();
            for i in j + 1..N {
                let s = a[i + N * j] - (0..j).map(|p| l[i + N * p] * l[j + N * p]).sum::<f64>();
                l[i + N * j] = s / l[j + N * j];
            }
        }
        let mut y = b.to_vec();
        for i in 0..N {
            y[i] = (y[i] - (0..i).map(|p| l[i + N * p] * y[p]).sum::<f64>()) / l[i + N * i];
        }
        for i in (0..N).rev() {
            y[i] = (y[i] - (i + 1..N).map(|p| l[p + N * i] * y[p]).sum::<f64>()) / l[i + N * i];
        }
        y
    }

    fn norm2(v: &[f64]) -> f64 {
        v.iter().map(|e| e * e).sum::<f64>().sqrt()
    }

    /// The sweeps column `j` was active in: the products it took, the true
    /// residuals' left out.
    fn sweeps_of(trace: &[Vec<usize>], j: usize) -> usize {
        trace[..trace.len() - 1]
            .iter()
            .filter(|c| c.contains(&j))
            .count()
    }

    /// Eight columns of a dense SPD system of 300 unknowns, their norms
    /// from 1 down to 1e-7, against a host Cholesky solve, each within the
    /// tolerance over the smallest eigenvalue (the module's bar). The
    /// easier columns stop in fewer sweeps, and each stopped column is
    /// bitwise what a solve capped at its last sweep leaves it: nothing
    /// writes it after it stops. That cap's solve, and a cap of one sweep,
    /// return the iteration error naming the step. Catches a wrong α or β,
    /// a column stepped by another's scalars after a gather, a stopped
    /// column still written, and a sweep cap not enforced. Needs a GPU.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn lockstep_columns_match_a_host_cholesky_solve_and_stop_untouched() {
        let case = spd(1000);
        let reference: Vec<Vec<f64>> = (0..K)
            .map(|j| cholesky_solve(&case.a, &case.b[j * N..(j + 1) * N]))
            .collect();
        let b_norms: Vec<f64> = (0..K).map(|j| norm2(&case.b[j * N..(j + 1) * N])).collect();
        let (result, x, residuals, trace, fp32) = solve(case);
        assert!(
            !fp32.contains(&true),
            "no fp32 product when none is allowed"
        );
        let (sweeps, fp32_sweeps) = result.unwrap();
        assert_eq!(fp32_sweeps, 0, "none is reported");
        let eps = f64::EPSILON;
        for j in 0..K {
            let col = &x[j * N..(j + 1) * N];
            let off: Vec<f64> = col.iter().zip(&reference[j]).map(|(a, b)| a - b).collect();
            let error = norm2(&off);
            let drift = N as f64 * eps * KAPPA * b_norms[j];
            let bar = TOL + drift + N as f64 * eps * KAPPA * norm2(&reference[j]);
            println!(
                "column {j}: |b| {:.1e}, {} sweeps, true |r| {:.2e}, |x - x_ref| {error:.2e} \
                 against {bar:.2e}",
                b_norms[j],
                sweeps_of(&trace, j),
                residuals[j]
            );
            assert!(
                residuals[j] <= TOL + drift,
                "column {j}: true |r| {}",
                residuals[j]
            );
            assert!(
                error <= bar,
                "column {j}: |x - x_ref| {error:e} against {bar:e}"
            );
        }

        // The easiest column stops first; cap a solve at its last sweep.
        let easy = sweeps_of(&trace, K - 1);
        let hard = sweeps_of(&trace, 0);
        println!("{sweeps} sweeps; the easiest column took {easy}, the hardest {hard}");
        assert!(easy < hard, "easy {easy}, hard {hard}, sweeps {sweeps}");
        let (capped, x_capped, _, _, _) = solve(spd(easy));
        let error = capped.unwrap_err();
        assert_eq!(error.kind, ErrorKind::MaxIterationsExceeded, "{error}");
        assert!(error.message.starts_with(Probe::NAME), "{error}");
        for j in (0..K).filter(|&j| sweeps_of(&trace, j) <= easy) {
            let (full, at_stop) = (&x[j * N..(j + 1) * N], &x_capped[j * N..(j + 1) * N]);
            assert!(
                full.iter()
                    .zip(at_stop)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "column {j}, stopped at sweep {}, moved after it",
                sweeps_of(&trace, j)
            );
        }

        let (once, _, _, trace, _) = solve(spd(1));
        let error = once.unwrap_err();
        assert_eq!(error.kind, ErrorKind::MaxIterationsExceeded, "{error}");
        assert!(error.message.starts_with(Probe::NAME), "{error}");
        assert_eq!(
            trace.len(),
            1,
            "one sweep's product, and no true residuals'"
        );
    }

    /// The SPD case's eight columns with fp32 sweeps allowed, the bound ρ
    /// the solve's ([`FP32_UNTIL`]), their products by A perturbed,
    /// `H diag(λ (1 + 1e-4 sin i)) H`, an fp32 product's stand-in whose
    /// error is about 1e-4 of A's: the fp32
    /// recurrence's `r` tracks A perturbed's residual, which is about
    /// 1e-4 ‖b‖ off A's. The solve asks fp32 products first and fp64
    /// ones after, the first of these over every column (the restart from
    /// x), the true residuals' fp64; and each column's true residual is
    /// within the plain solve's bar, `TOL` plus `n ε κ ‖b‖`, which the
    /// perturbation's 1e-4 ‖b‖ would break without the restart. The
    /// check of `docs/rules.md`'s row for the CPHF's fp32 sweeps. Needs a
    /// GPU.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn fp32_sweeps_finish_in_fp64_from_a_restart() {
        let mut case = spd(1000);
        let lambda: Vec<f64> = (0..N)
            .map(|i| KAPPA.powf(i as f64 / (N - 1) as f64) * (1.0 + 1e-4 * (i as f64).sin()))
            .collect();
        case.fp32 = operator(&reflector(), &lambda);
        let b_norms: Vec<f64> = (0..K).map(|j| norm2(&case.b[j * N..(j + 1) * N])).collect();
        let (result, _, residuals, trace, fp32) = solve(case);
        let (sweeps, fp32_sweeps) = result.unwrap();
        let first = fp32.iter().position(|f| !f).expect("an fp64 product");
        assert_eq!(
            fp32_sweeps, first,
            "the fp32 sweeps reported are those asked"
        );
        println!(
            "{sweeps} sweeps, {first} fp32 products, then {} fp64 ones",
            fp32.len() - first
        );
        assert!(first >= 1, "the first sweeps' products are fp32");
        assert!(
            fp32[first..].iter().all(|f| !f),
            "no fp32 product after the first fp64 one"
        );
        assert_eq!(
            trace[first],
            (0..K).collect::<Vec<_>>(),
            "the restart's product is over every column"
        );
        for j in 0..K {
            let bar = TOL + N as f64 * f64::EPSILON * KAPPA * b_norms[j];
            println!(
                "column {j}: |b| {:.1e}, true |r| {:.2e} against {bar:.2e}",
                b_norms[j], residuals[j]
            );
            assert!(residuals[j] <= bar, "column {j}: true |r| {}", residuals[j]);
        }
    }

    /// An indefinite A, one eigenvalue −1, its eigenvector the first
    /// right-hand side and the preconditioner the identity: that column's
    /// first direction has `p·Ap = −‖b‖²`, and the solve returns the
    /// divergence error naming the step and the column. Needs a GPU.
    #[test]
    #[ignore = "tier 4: needs a GPU"]
    fn an_indefinite_operator_is_a_divergence() {
        let mut lambda: Vec<f64> = (0..N).map(|i| 1.0 + i as f64).collect();
        lambda[0] = -1.0;
        let h = reflector();
        let mut b = h[..N].to_vec();
        b.extend(noise(N, 5.0));
        let case = Case {
            a: operator(&h, &lambda),
            b,
            diagonal: vec![1.0; N],
            k: 2,
            max_iterations: 100,
            fp32: Vec::new(),
        };
        let (result, _, _, trace, _) = solve(case);
        let error = result.unwrap_err();
        println!("{error}");
        assert_eq!(error.kind, ErrorKind::Divergence, "{error}");
        assert!(
            error.message.starts_with(Probe::NAME) && error.message.contains("column 0 at sweep 1"),
            "{error}"
        );
        assert_eq!(trace.len(), 1, "it stops at the first sweep's p·Ap");
    }
}
