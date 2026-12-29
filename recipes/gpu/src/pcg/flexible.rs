//! The flexible solve ([`Solver::solve_flexible`], the module's
//! "Flexible"): its tenants, its two loops and what it counts.

use contracts::requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use super::{GPU0, OP_N, Pcg, Solver, axpy, dots, gather};
use crate::LinearOperator;

/// What [`Solver::solve_flexible`] did: both levels' sweeps and
/// product-columns, a product over m columns counting m, by precision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlexibleCounts {
    /// The outer sweeps.
    pub sweeps: usize,
    /// The inner sweeps, over every preconditioning.
    pub inner_sweeps: usize,
    /// The outer operator's product-columns, every one fp64: a column for
    /// every sweep it was active in, and every column's closing product.
    pub exact: usize,
    /// The inner operator's product-columns asked in fp64.
    pub inner_fp64: usize,
    /// The inner operator's product-columns asked in fp32.
    pub inner_fp32: usize,
}

/// A flexible solve's tenants of the caller's device scratch, `n × k`
/// each: the outer's `r`, `p` and `r` before the sweep, the inner's
/// solution `s` and its right-hand side, the outer's residuals scaled to
/// a unit norm.
pub(super) struct Spans {
    r: Span<f64>,
    p: Span<f64>,
    r_old: Span<f64>,
    s: Span<f64>,
    rhs: Span<f64>,
}

/// [`Spans`] carved.
pub(super) struct Carved<'a> {
    r: DeviceScratch<'a, f64>,
    p: DeviceScratch<'a, f64>,
    r_old: DeviceScratch<'a, f64>,
    s: DeviceScratch<'a, f64>,
    rhs: DeviceScratch<'a, f64>,
}

impl Spans {
    /// The tenants carved from `scratch` on gpu0.
    pub(super) fn carve<'a>(self, scratch: &'a Lease<'_>) -> Carved<'a> {
        Carved {
            r: scratch.device(GPU0, self.r),
            p: scratch.device(GPU0, self.p),
            r_old: scratch.device(GPU0, self.r_old),
            s: scratch.device(GPU0, self.s),
            rhs: scratch.device(GPU0, self.rhs),
        }
    }
}

impl Pcg {
    /// These tenants and a flexible solve's for
    /// [`Solver::solve_flexible`], after what `device` already holds:
    /// `5 n k` doubles more of gpu0's device scratch, and no pinned (the
    /// module's "Flexible").
    #[must_use]
    pub fn flexible(mut self, device: &mut Layout) -> Pcg {
        let nk = self.n * self.k;
        self.flexible = Some(Spans {
            r: device.span(nk),
            p: device.span(nk),
            r_old: device.span(nk),
            s: device.span(nk),
            rhs: device.span(nk),
        });
        self
    }
}

/// The scalars' host end is home between turns.
const HOME: &str = "the scalars' host end is home: no earlier read failed";

/// The first `len` of `scalars` read into `home` after the turn's last
/// enqueue.
fn read<'a>(
    gpu: &GpuResources,
    scalars: &DeviceScratch<'_, f64>,
    home: &mut Option<PinnedScratch<'a, f64>>,
    len: usize,
) -> Status {
    let h = home.take().expect(HOME);
    *home = Some(turn_read!(
        gpu.stream().download(h, &part(scalars, 0, len))?
    )?);
    Ok(())
}

impl Solver<'_> {
    /// X from zero for the `k` columns of `b` into `x` by the flexible
    /// outer recurrence on `exact`, its preconditioner a lockstep solve on
    /// `inner` (the module's "Flexible"), until every column's recurrence
    /// `‖r‖` is at or below `tolerance`; the true residuals
    /// `‖A x − b‖` by `exact` into `residuals`, one a column, and what
    /// both levels did.
    ///
    /// The preconditioner of the outer residuals `r` is [`Solver::solve`]'s
    /// recurrence from zero on `inner`, its diagonal `diag(diagonal)`,
    /// each column stopped once its `‖r‖` is at or below `relative` of its
    /// right-hand side's, every product asked in fp32 when `fp32` does and
    /// none after its last sweep; at most `inner_max` sweeps a call.
    /// `exact` is asked for every product in fp64. Each operator is handed
    /// the columns' indices in `b`.
    ///
    /// # Errors
    /// `MaxIterationsExceeded`, naming `step`, when a column is still above
    /// the tolerance after `max_iterations` outer sweeps, or naming
    /// `step`'s preconditioner after `inner_max` inner ones; `Divergence`
    /// when a direction of either level has `p·Ap ≤ 0` (or NaN); or an
    /// operator's, an enqueue's or a read's failure. After an error, `x`
    /// holds the iterate as far as it got.
    ///
    /// # Panics
    /// If an earlier solve's read failed, which took the scalars' host end
    /// with it.
    #[requires(
        le!(1, residuals.len())
            && le!(residuals.len(), self.k)
            && le!(self.n * residuals.len(), b.len())
            && le!(self.n, diagonal.len())
            && le!(self.n * residuals.len(), x.len()),
        "a column and at most k, b and x hold them, diagonal one"
    )]
    #[debug_requires(self.flexible.is_some(), "the layout is Pcg::flexible's")]
    #[expect(
        clippy::too_many_arguments,
        reason = "the system, both stops, its result and both operators"
    )]
    pub fn solve_flexible(
        &mut self,
        held: &mut Held<'_>,
        step: &str,
        (b, diagonal): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        x: &mut impl DeviceSliceMut<f64>,
        (tolerance, max_iterations): (f64, usize),
        (relative, inner_max, fp32): (f64, usize, bool),
        residuals: &mut [f64],
        (exact, inner): (&mut impl LinearOperator, &mut impl LinearOperator),
    ) -> Result<FlexibleCounts> {
        let mut f = self.flexible.take().expect("the layout is Pcg::flexible's");
        let result = self.outer(
            held,
            step,
            (b, diagonal),
            x,
            (tolerance, max_iterations),
            (relative, inner_max, fp32),
            residuals,
            (exact, inner),
            &mut f,
        );
        self.flexible = Some(f);
        result
    }

    /// [`Solver::solve_flexible`]'s outer loop, in its tenants `f`; its
    /// contracts are the entry's.
    #[expect(
        clippy::too_many_arguments,
        reason = "the system, both stops, its result and both operators"
    )]
    #[expect(clippy::too_many_lines, reason = "the outer loop, turn for turn")]
    fn outer(
        &mut self,
        held: &mut Held<'_>,
        step: &str,
        (b, diagonal): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
        x: &mut impl DeviceSliceMut<f64>,
        (tolerance, max_iterations): (f64, usize),
        inner_stop: (f64, usize, bool),
        residuals: &mut [f64],
        (exact, inner): (&mut impl LinearOperator, &mut impl LinearOperator),
        f: &mut Carved<'_>,
    ) -> Result<FlexibleCounts> {
        let (n, k) = (self.n, residuals.len());
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Pcg::new's contracts, and solve_flexible's: k is at most its"
        )]
        let (ni, ki) = (n as i32, k as i32);
        let nk = n * k;
        let mut counts = FlexibleCounts::default();
        let (mut norm, mut rs, mut inner_norm) = (vec![0.0; k], vec![0.0; k], vec![0.0; k]);
        let (mut active, mut going, mut original) = (
            Vec::with_capacity(k),
            Vec::with_capacity(k),
            Vec::with_capacity(k),
        );
        let inner_step = format!("{step}'s preconditioner");

        // x = 0, r = b and the device 1.0, and ‖r‖.
        let gpu = held.gpu(GPU0);
        gpu.stream().zero(&mut part_mut(x, 0, nk))?;
        gpu.stream()
            .copy_device(&mut part_mut(&mut f.r, 0, nk), &part(b, 0, nk))?;
        dots(
            gpu,
            n,
            k,
            (&f.r, &f.r),
            &mut part_mut(&mut self.scalars, 0, k),
        )?;
        let mut h_one = self.h_one.take().expect(HOME);
        h_one[0] = 1.0;
        let staged_one = gpu.stream().upload(&mut self.one, h_one)?;
        let h = self.h.take().expect(HOME);
        let read_norms = gpu.stream().download(h, &part(&self.scalars, 0, k))?;
        let (h, h_one) = turn_read!(read_norms.join(staged_one)?)?;
        for j in 0..k {
            norm[j] = h[j].sqrt();
        }
        self.h = Some(h);
        self.h_one = Some(h_one);

        // A NaN norm is not at or below the tolerance: its column stays
        // active, and its NaN curvature then stops the solve.
        active.extend((0..k).filter(|&j| norm[j] > tolerance || norm[j].is_nan()));
        if !active.is_empty() {
            // s = the inner's r, p = s, and r·s = ‖r‖ (r / ‖r‖)·s.
            let m = active.len();
            let s_of = (&active[..], &norm[..], &mut inner_norm[..m]);
            self.precondition(
                held,
                &inner_step,
                diagonal,
                s_of,
                inner_stop,
                (inner, &mut original),
                f,
                &mut counts,
            )?;
            let gpu = held.gpu(GPU0);
            for (i, &j) in active.iter().enumerate() {
                gpu.stream()
                    .copy_device(&mut part_mut(&mut f.p, j * n, n), &part(&f.s, i * n, n))?;
            }
            dots(
                gpu,
                n,
                m,
                (&f.rhs, &f.s),
                &mut part_mut(&mut self.scalars, 0, m),
            )?;
            read(gpu, &self.scalars, &mut self.h, m)?;
            let h = self.h.as_deref().expect(HOME);
            for (i, &j) in active.iter().enumerate() {
                rs[j] = norm[j] * h[i];
            }
        }

        while !active.is_empty() {
            if counts.sweeps == max_iterations {
                let largest = active.iter().fold(0.0_f64, |l, &j| l.max(norm[j]));
                return Err(Error::max_iterations_exceeded(format!(
                    "{step}: {} of {k} columns above the tolerance {tolerance:.1e} after \
                     {max_iterations} outer sweeps, the largest |r| {largest:.3e}",
                    active.len()
                )));
            }
            counts.sweeps += 1;
            let m = active.len();

            // A p over the active columns, gathered, and their p·Ap.
            gather(held.gpu(GPU0), n, &active, &f.p, &mut self.gathered)?;
            exact.apply(
                held,
                &active,
                &part(&self.gathered, 0, n * m),
                &mut part_mut(&mut self.product, 0, n * m),
                false,
            )?;
            counts.exact += m;
            let gpu = held.gpu(GPU0);
            dots(
                gpu,
                n,
                m,
                (&self.gathered, &self.product),
                &mut part_mut(&mut self.scalars, 0, m),
            )?;
            read(gpu, &self.scalars, &mut self.h, m)?;
            let h = self.h.as_deref().expect(HOME);
            if let Some((i, &j)) = active
                .iter()
                .enumerate()
                .find(|&(i, _)| h[i] <= 0.0 || h[i].is_nan())
            {
                return Err(Error::divergence(format!(
                    "{step}: p·Ap = {:.3e} in column {j} at outer sweep {}: the operator is \
                     not positive definite",
                    h[i], counts.sweeps
                )));
            }
            // x += α p, r_old = r, r −= α A p.
            for (i, &j) in active.iter().enumerate() {
                let alpha = rs[j] / h[i];
                axpy(
                    gpu,
                    n,
                    alpha,
                    &part(&f.p, j * n, n),
                    &self.one,
                    (1.0, &mut part_mut(x, j * n, n)),
                )?;
                gpu.stream()
                    .copy_device(&mut part_mut(&mut f.r_old, j * n, n), &part(&f.r, j * n, n))?;
                axpy(
                    gpu,
                    n,
                    -alpha,
                    &part(&self.product, i * n, n),
                    &self.one,
                    (1.0, &mut part_mut(&mut f.r, j * n, n)),
                )?;
            }
            gather(gpu, n, &active, &f.r, &mut self.gathered)?;
            dots(
                gpu,
                n,
                m,
                (&self.gathered, &self.gathered),
                &mut part_mut(&mut self.scalars, 0, m),
            )?;
            read(gpu, &self.scalars, &mut self.h, m)?;
            let h = self.h.as_deref().expect(HOME);
            for (i, &j) in active.iter().enumerate() {
                norm[j] = h[i].sqrt();
            }
            going.clear();
            going.extend(
                active
                    .iter()
                    .copied()
                    .filter(|&j| norm[j] > tolerance || norm[j].is_nan()),
            );

            // s = the inner's r over the columns going on, and
            // p = s + β p, β = (r − r_old)·s / (r·s)_old, Polak-Ribière's.
            // None after the last sweep.
            if !going.is_empty() && counts.sweeps < max_iterations {
                let g = going.len();
                let s_of = (&going[..], &norm[..], &mut inner_norm[..g]);
                self.precondition(
                    held,
                    &inner_step,
                    diagonal,
                    s_of,
                    inner_stop,
                    (inner, &mut original),
                    f,
                    &mut counts,
                )?;
                // r − r_old into the inner's right-hand side, spent.
                let gpu = held.gpu(GPU0);
                gather(gpu, n, &going, &f.r, &mut self.gathered)?;
                gather(gpu, n, &going, &f.r_old, &mut self.product)?;
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_possible_wrap,
                    reason = "Pcg::new's contracts, and g is at most k"
                )]
                let gi = g as i32;
                gpu.geam(
                    OP_N,
                    OP_N,
                    ni,
                    gi,
                    1.0,
                    &part(&self.gathered, 0, n * g),
                    ni,
                    -1.0,
                    &part(&self.product, 0, n * g),
                    ni,
                    &mut part_mut(&mut f.rhs, 0, n * g),
                    ni,
                )?;
                dots(
                    gpu,
                    n,
                    g,
                    (&self.gathered, &f.s),
                    &mut part_mut(&mut self.scalars, 0, g),
                )?;
                dots(
                    gpu,
                    n,
                    g,
                    (&f.rhs, &f.s),
                    &mut part_mut(&mut self.scalars, g, g),
                )?;
                read(gpu, &self.scalars, &mut self.h, 2 * g)?;
                let h = self.h.as_deref().expect(HOME);
                for (i, &j) in going.iter().enumerate() {
                    let beta = h[g + i] / rs[j];
                    axpy(
                        gpu,
                        n,
                        1.0,
                        &part(&f.s, i * n, n),
                        &self.one,
                        (beta, &mut part_mut(&mut f.p, j * n, n)),
                    )?;
                    rs[j] = h[i];
                }
            }
            std::mem::swap(&mut active, &mut going);
        }

        // The true residuals: A x − b over every column, by one more exact
        // product, into the gathered block.
        active.clear();
        active.extend(0..k);
        exact.apply(
            held,
            &active,
            &part(&*x, 0, nk),
            &mut part_mut(&mut self.product, 0, nk),
            false,
        )?;
        counts.exact += k;
        let gpu = held.gpu(GPU0);
        gpu.geam(
            OP_N,
            OP_N,
            ni,
            ki,
            1.0,
            &part(&self.product, 0, nk),
            ni,
            -1.0,
            &part(b, 0, nk),
            ni,
            &mut part_mut(&mut self.gathered, 0, nk),
            ni,
        )?;
        dots(
            gpu,
            n,
            k,
            (&self.gathered, &self.gathered),
            &mut part_mut(&mut self.scalars, 0, k),
        )?;
        read(gpu, &self.scalars, &mut self.h, k)?;
        let h = self.h.as_deref().expect(HOME);
        for (residual, square) in residuals.iter_mut().zip(&h[..k]) {
            *residual = square.sqrt();
        }
        Ok(counts)
    }

    /// The inner solve for the outer's `columns`, their `r` in `f.r` and
    /// their `‖r‖` in `norm`: each `r / ‖r‖` into `f.rhs`'s head side by
    /// side, and [`Solver::recurrence`] from zero on `inner` to
    /// `relative`, no closing product, its solution into `f.s`'s head
    /// and its `‖r‖` into `inner_norm`. `original` is the outer's indices
    /// of the inner's columns, handed to `inner`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the columns, the inner's stop and operator, the tenants and the counts"
    )]
    fn precondition(
        &mut self,
        held: &mut Held<'_>,
        inner_step: &str,
        diagonal: &impl DeviceSlice<f64>,
        (columns, norm, inner_norm): (&[usize], &[f64], &mut [f64]),
        (relative, inner_max, fp32): (f64, usize, bool),
        (inner, original): (&mut impl LinearOperator, &mut Vec<usize>),
        f: &mut Carved<'_>,
        counts: &mut FlexibleCounts,
    ) -> Status {
        let n = self.n;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Pcg::new's contracts"
        )]
        let ni = n as i32;
        let gpu = held.gpu(GPU0);
        for (i, &j) in columns.iter().enumerate() {
            gpu.geam(
                OP_N,
                OP_N,
                ni,
                1,
                1.0 / norm[j],
                &part(&f.r, j * n, n),
                ni,
                0.0,
                &part(&f.r, j * n, n),
                ni,
                &mut part_mut(&mut f.rhs, i * n, n),
                ni,
            )?;
        }
        let asked = if fp32 {
            &mut counts.inner_fp32
        } else {
            &mut counts.inner_fp64
        };
        let sweeps = self.recurrence(
            held,
            inner_step,
            (&f.rhs, diagonal, &|_| 0),
            &mut f.s,
            (relative, inner_max, None),
            (inner_norm, false, None, false),
            |held, at, input, output, _| {
                *asked += at.len();
                original.clear();
                original.extend(at.iter().map(|&i| columns[i]));
                inner.apply(held, original, input, output, fp32)
            },
        )?;
        counts.inner_sweeps += sweeps;
        Ok(())
    }
}
