//! The plain and grouped solves in the carved tenants: [`Solver::solve`],
//! [`Solver::solve_grouped`] and the recurrence both run, the module's
//! sweep turn for turn.

use contracts::{debug_requires, requires};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, OP_N, Part, PartMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use super::{
    Deflation, FP32_UNTIL, GPU0, Harvest, Solver, Window, axpy, deflate, dots, gather, invert,
    precondition, ritz_values, start,
};
use crate::LinearOperator;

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
    #[requires(
        le!(1, residuals.len())
            && le!(residuals.len(), self.k)
            && le!(self.n * residuals.len(), b.len())
            && le!(self.n, diagonal.len())
            && le!(self.n * residuals.len(), x.len()),
        "a column and at most k, b and x hold them, diagonal one"
    )]
    #[expect(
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
            (b, diagonal, &|_| 0),
            x,
            (tolerance, max_iterations, fp32.then_some(FP32_UNTIL)),
            (residuals, false, None, true),
            |held, columns, input, output, fp32| {
                fp32_sweeps += usize::from(fp32);
                op.apply(held, columns, input, output, fp32)
            },
        )?;
        Ok((sweeps, fp32_sweeps))
    }

    /// [`Solver::solve`] with a diagonal of the preconditioner for each
    /// group of columns: column `j`'s is `diagonals[of(j) n..][..n]`, so
    /// one solve takes systems that differ in their preconditioner as well
    /// as in their operator (a shift a column the operator reads from the
    /// `columns` it is given), and each sweep's two reads are shared by
    /// all of them. Every product is fp64. Each column's recurrence is its
    /// own, as in [`Solver::solve`]: a column solved here takes the
    /// arithmetic it takes in a solve of its group alone, but for the
    /// operator's. It returns the sweeps run with. At the debug level it
    /// says each column's Ritz values of `M A` at the end, from the α
    /// and β it read (whether a deflation would cut the sweeps),
    /// which costs no product and moves nothing.
    ///
    /// With [`Deflation::By`] `(W, AW)` the solve is deflated (the
    /// module's "Deflation"): group g's m vectors `W_g` at `g n m` of W,
    /// n each, and their images under the group's A at the same place of
    /// AW, the layout's m and groups ([`Pcg::deflating`]). With
    /// [`Deflation::Harvest`] it is the plain solve, and each group's
    /// first column harvests its m smallest Ritz vectors of `M A` into
    /// the slice at `g n m` when it ends (the module's "Harvest").
    ///
    /// # Errors
    /// [`Solver::solve`]'s, and a `Divergence` naming `step` and the
    /// group when the `WᵀAW` of a group with a column is not positive
    /// definite.
    ///
    /// # Panics
    /// If an earlier solve's read failed, which took the scalars' host end
    /// with it.
    #[requires(
        le!(1, residuals.len())
            && le!(residuals.len(), self.k)
            && le!(self.n * residuals.len(), b.len())
            && le!(self.n * residuals.len(), x.len()),
        "a column and at most k, b and x hold them"
    )]
    #[debug_requires(
        (0..residuals.len()).all(|j| self.n * (of(j) + 1) <= diagonals.len()),
        "diagonals holds each column's"
    )]
    #[debug_requires(
        deflation.is_none() || self.deflation.as_ref().is_some_and(|d| {
            let whole = self.n * d.m * d.groups;
            let held = match &deflation {
                Some(Deflation::By(w, aw)) => whole <= w.len() && whole <= aw.len(),
                Some(Deflation::Harvest(w, counts)) => whole <= w.len() && d.groups <= counts.len(),
                None => true,
            };
            held && (0..residuals.len()).all(|j| of(j) < d.groups)
        }),
        "a deflation takes the layout's, its spaces hold every group's, a harvest's counts every \
         group's, and each column's group is one"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the system, its stop, its result and its operator"
    )]
    pub fn solve_grouped(
        &mut self,
        held: &mut Held<'_>,
        step: &str,
        (b, diagonals, of): (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &dyn Fn(usize) -> usize,
        ),
        x: &mut impl DeviceSliceMut<f64>,
        (tolerance, max_iterations): (f64, usize),
        (residuals, deflation): (&mut [f64], Option<Deflation<'_, '_>>),
        op: &mut impl LinearOperator,
    ) -> Result<usize> {
        self.recurrence(
            held,
            step,
            (b, diagonals, of),
            x,
            (tolerance, max_iterations, None),
            (residuals, true, deflation, true),
            |held, columns, input, output, fp32| op.apply(held, columns, input, output, fp32),
        )
    }

    /// [`Solver::solve`]'s recurrence, the fp32 phase's bound `ρ` given
    /// (`fp32_until`), column `j`'s diagonal at `of(j) n` of `diagonal`,
    /// `op` the operator; its contracts are the entries'. With `ritz` and
    /// the debug level on, each column's Ritz values are said at the end
    /// ([`ritz_values`]). With `deflation` it is the module's
    /// "Deflation", over the layout's. Without `closing` no product is
    /// made after the last sweep, and `residuals` take the recurrence's
    /// `‖r‖` (the flexible solve's preconditioner, the module's
    /// "Flexible").
    #[expect(
        clippy::too_many_arguments,
        reason = "the system, its stop, its result and its operator"
    )]
    #[expect(clippy::too_many_lines, reason = "the recurrence, turn for turn")]
    pub(super) fn recurrence(
        &mut self,
        held: &mut Held<'_>,
        step: &str,
        (b, diagonal, of): (
            &impl DeviceSlice<f64>,
            &impl DeviceSlice<f64>,
            &dyn Fn(usize) -> usize,
        ),
        x: &mut impl DeviceSliceMut<f64>,
        (tolerance, max_iterations, fp32_until): (f64, usize, Option<f64>),
        (residuals, ritz, deflation, closing): (&mut [f64], bool, Option<Deflation<'_, '_>>, bool),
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
            deflation: tenants,
            ..
        } = self;
        let (n, k) = (*n, residuals.len());
        let mut h = home
            .take()
            .expect("the scalars' host end is home: no earlier read failed");
        let h_one = home_one
            .take()
            .expect("the 1.0's host end is home: no earlier read failed");
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Pcg::new's contracts, and the entry's: k is at most its"
        )]
        let (ni, ki) = (n as i32, k as i32);
        let nk = n * k;
        let (mut norm, mut rs) = (vec![0.0; k], vec![0.0; k]);
        let mut active = Vec::with_capacity(k);
        active.extend(0..k);
        let m_of = (diagonal, of);
        // Each column's α and β, host scalars the recurrence already
        // reads, kept for its Ritz values when they are said.
        let ritz = ritz && log::log_enabled!(log::Level::Debug);
        let mut lanczos: Vec<(Vec<f64>, Vec<f64>)> =
            vec![(Vec::new(), Vec::new()); if ritz { k } else { 0 }];

        // x = 0, r = b, p = s = M r, and the device 1.0; deflated,
        // x = W (WᵀAW)⁻¹ Wᵀ b, r = b − A x and p = s − W (WᵀAW)⁻¹ (AW)ᵀ s.
        let gpu = held.gpu(GPU0);
        gpu.stream().zero(&mut part_mut(x, 0, nk))?;
        gpu.stream()
            .copy_device(&mut part_mut(r, 0, nk), &part(b, 0, nk))?;
        let (mut deflation, mut harvest) = match (deflation, tenants.as_mut()) {
            (Some(Deflation::By(w, aw)), Some(d)) => (Some(((w, aw), d)), None),
            (Some(Deflation::Harvest(into, counts)), Some(d)) => {
                let windows = (0..d.groups)
                    .map(|g| Window::new((0..k).find(|&j| of(j) == g).unwrap_or(k), d.m))
                    .collect();
                (
                    None,
                    Some(Harvest {
                        into,
                        counts,
                        d,
                        windows,
                    }),
                )
            }
            _ => (None, None),
        };
        if let Some((spaces, d)) = deflation.as_mut() {
            if let Err(error) = invert(gpu, step, n, *spaces, d, &|g| (0..k).any(|j| of(j) == g)) {
                *home = Some(h);
                *home_one = Some(h_one);
                return Err(error);
            }
            for j in 0..k {
                start(
                    gpu,
                    n,
                    (*spaces, &mut **d, of(j)),
                    &part(b, j * n, n),
                    (&mut part_mut(x, j * n, n), &mut part_mut(r, j * n, n)),
                )?;
            }
        }
        precondition(gpu, n, m_of, &active, &*r, &mut part_mut(p, 0, nk))?;
        dots(gpu, n, k, (&*r, &*r), &mut part_mut(scalars, 0, k))?;
        dots(gpu, n, k, (&*r, &*p), &mut part_mut(scalars, k, k))?;
        if let Some((spaces, d)) = deflation.as_mut() {
            // s again, into the gathered block, which nothing holds yet.
            precondition(gpu, n, m_of, &active, &*r, &mut part_mut(gathered, 0, nk))?;
            for j in 0..k {
                deflate(
                    gpu,
                    n,
                    (*spaces, &mut **d, of(j)),
                    &part(&*gathered, j * n, n),
                    &mut part_mut(p, j * n, n),
                )?;
            }
        }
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
        if let Some(harvest) = harvest.as_mut() {
            for g in 0..harvest.windows.len() {
                let j = harvest.windows[g].column;
                if j == k {
                    continue;
                }
                harvest.append(gpu, n, g, &part(&*p, j * n, n), (rs[j], None))?;
            }
        }

        // ‖b‖ of each column, which the fp32 phase's bound ρ scales.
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
                precondition(gpu, n, m_of, &active, &*r, &mut part_mut(p, 0, nk))?;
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
                if let Some((alphas, _)) = lanczos.get_mut(j) {
                    alphas.push(alpha);
                }
                if let Some(harvest) = harvest.as_mut() {
                    harvest.step(gpu, n, j, alpha)?;
                }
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
                precondition(gpu, n, m_of, &active, &residual, &mut s)?;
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
                if let Some((_, betas)) = lanczos.get_mut(j) {
                    betas.push(beta);
                }
                axpy(
                    gpu,
                    n,
                    1.0,
                    &part(&*product, i * n, n),
                    one,
                    (beta, &mut part_mut(p, j * n, n)),
                )?;
                if let Some((spaces, d)) = deflation.as_mut() {
                    deflate(
                        gpu,
                        n,
                        (*spaces, &mut **d, of(j)),
                        &part(&*product, i * n, n),
                        &mut part_mut(p, j * n, n),
                    )?;
                }
                if let Some(harvest) = harvest.as_mut()
                    && let Some(g) = harvest.windows.iter().position(|w| w.column == j)
                {
                    harvest.append(
                        gpu,
                        n,
                        g,
                        &part(&*product, i * n, n),
                        (h[m + i], Some(beta)),
                    )?;
                }
                rs[j] = h[m + i];
            }
        }

        if let Some(harvest) = harvest {
            harvest.finish(held.gpu(GPU0), step, n)?;
        }

        for (j, (alphas, betas)) in lanczos.iter().enumerate() {
            let values = ritz_values(alphas, betas);
            if let (Some(&least), Some(&most)) = (values.first(), values.last()) {
                let shown: Vec<String> =
                    values.iter().take(20).map(|v| format!("{v:.4e}")).collect();
                log::debug!(
                    "{step}: column {j}'s Ritz values of M A over its {} sweeps, |r| {:.3e}: \
                     the largest {most:.4e}, the ratio {:.3e}, the smallest [{}]",
                    alphas.len(),
                    norm[j],
                    most / least,
                    shown.join(", ")
                );
            }
        }

        // Without the closing product, the recurrence's ‖r‖ a column.
        if !closing {
            residuals.copy_from_slice(&norm);
            *home = Some(h);
            return Ok(sweeps);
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
