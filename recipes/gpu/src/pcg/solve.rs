//! The plain and grouped solves in the carved tenants: [`Solver::solve`],
//! [`Solver::solve_grouped`] and the recurrence both run, the module's
//! sweep turn for turn.

use contracts::{debug_requires, requires};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::le;
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, OP_N, Part, PartMut, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use super::{
    By, Columns, Deflated, Deflating, Deflation, FP32_UNTIL, GPU0, Harvest, Lanczos, Solution,
    Solver, System, Window, axpy, deflate, dots, gather, invert, precondition, ritz_values, start,
};
use crate::LinearOperator;

impl<'a> Solver<'a> {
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
        reason = "its callers are outside this file group"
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
        let system = System {
            step,
            b,
            diagonal,
            of: &|_| 0,
            tolerance,
            max_iterations,
            fp32_until: fp32.then_some(FP32_UNTIL),
            ritz: false,
            closing: true,
        };
        let sweeps = self.recurrence(
            held,
            &system,
            Solution { x, residuals },
            None,
            &mut |held, columns, input, output, fp32| {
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
        reason = "its callers are outside this file group"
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
        let system = System {
            step,
            b,
            diagonal: diagonals,
            of,
            tolerance,
            max_iterations,
            fp32_until: None,
            ritz: true,
            closing: true,
        };
        self.recurrence(
            held,
            &system,
            Solution { x, residuals },
            deflation,
            &mut |held, columns, input, output, fp32| op.apply(held, columns, input, output, fp32),
        )
    }

    /// [`Solver::solve`]'s recurrence over `system`, `op` the operator; its
    /// contracts are the entries'.
    ///
    /// Column `j`'s diagonal is at `of(j) n` of the system's. With
    /// `deflation` it is the module's "Deflation", over the layout's
    /// tenants, which are the solver's again when it returns. Without the
    /// system's `closing` no product is made after the last sweep, and
    /// the residuals are the recurrence's `‖r‖` (the flexible solve's
    /// preconditioner, the module's "Flexible").
    pub(super) fn recurrence(
        &mut self,
        held: &mut Held<'_>,
        system: &System<'_, impl DeviceSlice<f64>, impl DeviceSlice<f64>>,
        out: Solution<'_, impl DeviceSliceMut<f64>>,
        deflation: Option<Deflation<'_, '_>>,
        op: &mut impl FnMut(
            &mut Held<'_>,
            &[usize],
            &Part<'_, f64>,
            &mut PartMut<'_, f64>,
            bool,
        ) -> Status,
    ) -> Result<usize> {
        let k = out.residuals.len();
        let mut tenants = self.deflation.take();
        let deflating = Deflating::new(deflation, tenants.as_mut(), k, system.of);
        let result = self.sweeps(held, system, out, deflating, op);
        self.deflation = tenants;
        result
    }

    /// The recurrence's sweeps, turn for turn: the start, then a sweep's
    /// two reads until no column is above the tolerance, and the closing
    /// product.
    fn sweeps(
        &mut self,
        held: &mut Held<'_>,
        system: &System<'_, impl DeviceSlice<f64>, impl DeviceSlice<f64>>,
        out: Solution<'_, impl DeviceSliceMut<f64>>,
        mut deflating: Deflating<'_, '_, '_>,
        op: &mut impl FnMut(
            &mut Held<'_>,
            &[usize],
            &Part<'_, f64>,
            &mut PartMut<'_, f64>,
            bool,
        ) -> Status,
    ) -> Result<usize> {
        let Solution { x, residuals } = out;
        let h = self
            .h
            .take()
            .expect("the scalars' host end is home: no earlier read failed");
        // Each column's α and β, host scalars the recurrence already
        // reads, kept for its Ritz values when they are said.
        let ritz = system.ritz && log::log_enabled!(log::Level::Debug);
        let mut columns = Columns::new(residuals.len(), ritz, system.fp32_until.is_some());
        let mut h = self.begin(held.gpu(GPU0), system, x, &mut columns, &mut deflating, h)?;
        loop {
            if columns.fp32_ends(system.tolerance, system.max_iterations, system.fp32_until) {
                h = self.restart(held, system, x, &mut columns, h, op)?;
            }
            columns.activate(system.tolerance);
            if columns.active.is_empty() {
                break;
            }
            if columns.sweeps == system.max_iterations {
                self.h = Some(h);
                return Err(columns.exhausted(system.step, system.tolerance));
            }
            columns.sweeps += 1;
            h = self.curvature(held, &columns, h, op)?;
            if let Some(error) = columns.indefinite(system.step, &h) {
                self.h = Some(h);
                return Err(error);
            }
            let gpu = held.gpu(GPU0);
            self.advance(gpu, x, &mut columns, deflating.harvest.as_mut(), &h)?;
            h = self.residual_turn(gpu, system, &columns, h)?;
            self.directions(gpu, system, &mut columns, &mut deflating, &h)?;
        }

        if let Some(harvest) = deflating.harvest {
            harvest.finish(held.gpu(GPU0), system.step, self.n)?;
        }
        columns.say_ritz(system.step);

        // Without the closing product, the recurrence's ‖r‖ a column.
        if !system.closing {
            residuals.copy_from_slice(&columns.norm);
            self.h = Some(h);
            return Ok(columns.sweeps);
        }
        h = self.close(held, system.b, x, residuals, h, op)?;
        self.h = Some(h);
        Ok(columns.sweeps)
    }

    /// The start: x = 0, r = b, p = s = M r, and the device 1.0; their
    /// `‖r‖` and `r·s` read.
    ///
    /// Deflated, x = W (WᵀAW)⁻¹ Wᵀ b, r = b − A x and
    /// p = s − W (WᵀAW)⁻¹ (AW)ᵀ s.
    ///
    /// # Errors
    /// The `Divergence` of a group's `WᵀAW`, both host ends home; an
    /// enqueue's or the read's failure.
    ///
    /// # Panics
    /// If an earlier solve's read failed, which took the 1.0's host end
    /// with it.
    fn begin(
        &mut self,
        gpu: &GpuResources,
        system: &System<'_, impl DeviceSlice<f64>, impl DeviceSlice<f64>>,
        x: &mut impl DeviceSliceMut<f64>,
        columns: &mut Columns,
        deflating: &mut Deflating<'_, '_, '_>,
        h: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let (n, k, of) = (self.n, columns.k, system.of);
        let nk = n * k;
        let mut h_one = self
            .h_one
            .take()
            .expect("the 1.0's host end is home: no earlier read failed");
        gpu.stream().zero(&mut part_mut(x, 0, nk))?;
        gpu.stream()
            .copy_device(&mut part_mut(&mut self.r, 0, nk), &part(system.b, 0, nk))?;
        if let Some(by) = deflating.by.as_mut() {
            if let Err(error) = invert(gpu, system.step, n, by, &|g| (0..k).any(|j| of(j) == g)) {
                self.h = Some(h);
                self.h_one = Some(h_one);
                return Err(error);
            }
            for j in 0..k {
                start(
                    gpu,
                    n,
                    by,
                    of(j),
                    &part(system.b, j * n, n),
                    &mut part_mut(x, j * n, n),
                    &mut part_mut(&mut self.r, j * n, n),
                )?;
            }
        }
        let (active, diagonal) = (&columns.active, system.diagonal);
        precondition(
            gpu,
            n,
            diagonal,
            of,
            active,
            &self.r,
            &mut part_mut(&mut self.p, 0, nk),
        )?;
        dots(
            gpu,
            n,
            k,
            (&self.r, &self.r),
            &mut part_mut(&mut self.scalars, 0, k),
        )?;
        dots(
            gpu,
            n,
            k,
            (&self.r, &self.p),
            &mut part_mut(&mut self.scalars, k, k),
        )?;
        if let Some(by) = deflating.by.as_mut() {
            // s again, into the gathered block, which nothing holds yet.
            let s = &mut part_mut(&mut self.gathered, 0, nk);
            precondition(gpu, n, diagonal, of, active, &self.r, s)?;
            for j in 0..k {
                deflate(
                    gpu,
                    n,
                    by,
                    of(j),
                    &part(&self.gathered, j * n, n),
                    &mut part_mut(&mut self.p, j * n, n),
                )?;
            }
        }
        h_one[0] = 1.0;
        let staged_one = gpu.stream().upload(&mut self.one, h_one)?;
        let read = gpu.stream().download(h, &part(&self.scalars, 0, 2 * k))?;
        let (h, h_one) = turn_read!(read.join(staged_one)?)?;
        self.h_one = Some(h_one);
        columns.read_start(&h);
        if let Some(harvest) = deflating.harvest.as_mut() {
            for g in 0..harvest.windows.len() {
                let j = harvest.windows[g].column;
                if j == k {
                    continue;
                }
                harvest.append(gpu, n, g, &part(&self.p, j * n, n), columns.rs[j], None)?;
            }
        }
        // ‖b‖ of each column, which the fp32 phase's bound ρ scales.
        columns.b_norm = columns.norm.clone();
        Ok(h)
    }

    /// The fp32 phase's restart: r = b − A x by an fp64 product over
    /// every column, p = s = M r, and their `‖r‖` and `r·s` read.
    fn restart(
        &mut self,
        held: &mut Held<'_>,
        system: &System<'_, impl DeviceSlice<f64>, impl DeviceSlice<f64>>,
        x: &impl DeviceSlice<f64>,
        columns: &mut Columns,
        h: PinnedScratch<'a, f64>,
        op: &mut impl FnMut(
            &mut Held<'_>,
            &[usize],
            &Part<'_, f64>,
            &mut PartMut<'_, f64>,
            bool,
        ) -> Status,
    ) -> Result<PinnedScratch<'a, f64>> {
        let (n, k) = (self.n, columns.k);
        let nk = n * k;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Pcg::new's contracts, and the entry's: k is at most its"
        )]
        let (ni, ki) = (n as i32, k as i32);
        let fp32_ratio = columns.largest_ratio();
        columns.fp32 = false;
        columns.active.clear();
        columns.active.extend(0..k);
        let product = &mut part_mut(&mut self.product, 0, nk);
        op(held, &columns.active, &part(x, 0, nk), product, false)?;
        let gpu = held.gpu(GPU0);
        gpu.geam(
            OP_N,
            OP_N,
            ni,
            ki,
            1.0,
            &part(system.b, 0, nk),
            ni,
            -1.0,
            &part(&self.product, 0, nk),
            ni,
            &mut part_mut(&mut self.r, 0, nk),
            ni,
        )?;
        let p = &mut part_mut(&mut self.p, 0, nk);
        precondition(
            gpu,
            n,
            system.diagonal,
            system.of,
            &columns.active,
            &self.r,
            p,
        )?;
        dots(
            gpu,
            n,
            k,
            (&self.r, &self.r),
            &mut part_mut(&mut self.scalars, 0, k),
        )?;
        dots(
            gpu,
            n,
            k,
            (&self.r, &self.p),
            &mut part_mut(&mut self.scalars, k, k),
        )?;
        let h = turn_read!(gpu.stream().download(h, &part(&self.scalars, 0, 2 * k))?)?;
        columns.read_start(&h);
        log::info!(
            "{}: fp32 products end after {} sweeps at the largest |r| / |b| {fp32_ratio:.3e} \
             against {:.1e}; fp64 from a restart at x, its true |r| / |b| {:.3e}",
            system.step,
            columns.sweeps,
            system.fp32_until.unwrap_or(0.0),
            columns.largest_ratio()
        );
        Ok(h)
    }

    /// A p over the active columns, gathered unless they are all, and
    /// their p·Ap read.
    fn curvature(
        &mut self,
        held: &mut Held<'_>,
        columns: &Columns,
        h: PinnedScratch<'a, f64>,
        op: &mut impl FnMut(
            &mut Held<'_>,
            &[usize],
            &Part<'_, f64>,
            &mut PartMut<'_, f64>,
            bool,
        ) -> Status,
    ) -> Result<PinnedScratch<'a, f64>> {
        let (n, active) = (self.n, &columns.active);
        let (m, every) = (active.len(), active.len() == columns.k);
        let gpu = held.gpu(GPU0);
        if !every {
            gather(gpu, n, active, &self.p, &mut self.gathered)?;
        }
        let directions = part(if every { &self.p } else { &self.gathered }, 0, n * m);
        let product = &mut part_mut(&mut self.product, 0, n * m);
        op(held, active, &directions, product, columns.fp32)?;
        let gpu = held.gpu(GPU0);
        let to = &mut part_mut(&mut self.scalars, 0, m);
        dots(gpu, n, m, (&directions, &self.product), to)?;
        turn_read!(gpu.stream().download(h, &part(&self.scalars, 0, m))?)
    }

    /// Each active column's step α: x += α p and r −= α A p, and a
    /// harvest's window told.
    fn advance(
        &mut self,
        gpu: &GpuResources,
        x: &mut impl DeviceSliceMut<f64>,
        columns: &mut Columns,
        mut harvest: Option<&mut Harvest<'_, '_, '_>>,
        h: &[f64],
    ) -> Status {
        let n = self.n;
        for (i, &j) in columns.active.iter().enumerate() {
            let alpha = columns.rs[j] / h[i];
            if let Some(lanczos) = columns.lanczos.get_mut(j) {
                lanczos.alphas.push(alpha);
            }
            if let Some(harvest) = harvest.as_deref_mut() {
                harvest.step(gpu, n, j, alpha)?;
            }
            let (p, to) = (part(&self.p, j * n, n), &mut part_mut(x, j * n, n));
            axpy(gpu, n, alpha, &p, &self.one, 1.0, to)?;
            let (ap, to) = (
                part(&self.product, i * n, n),
                &mut part_mut(&mut self.r, j * n, n),
            );
            axpy(gpu, n, -alpha, &ap, &self.one, 1.0, to)?;
        }
        Ok(())
    }

    /// s = M r over the active columns into the product (A p is spent),
    /// and their `‖r‖²` and `r·s` read.
    fn residual_turn(
        &mut self,
        gpu: &GpuResources,
        system: &System<'_, impl DeviceSlice<f64>, impl DeviceSlice<f64>>,
        columns: &Columns,
        h: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let (n, active) = (self.n, &columns.active);
        let (m, every) = (active.len(), active.len() == columns.k);
        if !every {
            gather(gpu, n, active, &self.r, &mut self.gathered)?;
        }
        {
            let residual = part(if every { &self.r } else { &self.gathered }, 0, n * m);
            let mut s = part_mut(&mut self.product, 0, n * m);
            precondition(
                gpu,
                n,
                system.diagonal,
                system.of,
                active,
                &residual,
                &mut s,
            )?;
            let to = &mut part_mut(&mut self.scalars, 0, m);
            dots(gpu, n, m, (&residual, &residual), to)?;
            dots(
                gpu,
                n,
                m,
                (&residual, &s),
                &mut part_mut(&mut self.scalars, m, m),
            )?;
        }
        turn_read!(gpu.stream().download(h, &part(&self.scalars, 0, 2 * m))?)
    }

    /// p = s + β p for each column another sweep can read: not one at the
    /// tolerance, and none after the last sweep.
    ///
    /// A deflated direction is made A-orthogonal to W, and a harvest's
    /// window takes its column's s.
    fn directions(
        &mut self,
        gpu: &GpuResources,
        system: &System<'_, impl DeviceSlice<f64>, impl DeviceSlice<f64>>,
        columns: &mut Columns,
        deflating: &mut Deflating<'_, '_, '_>,
        h: &[f64],
    ) -> Status {
        let (n, m) = (self.n, columns.active.len());
        let last = columns.sweeps == system.max_iterations;
        for (i, &j) in columns.active.iter().enumerate() {
            columns.norm[j] = h[i].sqrt();
            if last || columns.norm[j] <= system.tolerance {
                continue;
            }
            let beta = h[m + i] / columns.rs[j];
            if let Some(lanczos) = columns.lanczos.get_mut(j) {
                lanczos.betas.push(beta);
            }
            let s = part(&self.product, i * n, n);
            axpy(
                gpu,
                n,
                1.0,
                &s,
                &self.one,
                beta,
                &mut part_mut(&mut self.p, j * n, n),
            )?;
            if let Some(by) = deflating.by.as_mut() {
                deflate(
                    gpu,
                    n,
                    by,
                    (system.of)(j),
                    &s,
                    &mut part_mut(&mut self.p, j * n, n),
                )?;
            }
            if let Some(harvest) = deflating.harvest.as_mut()
                && let Some(g) = harvest.windows.iter().position(|w| w.column == j)
            {
                harvest.append(gpu, n, g, &s, h[m + i], Some(beta))?;
            }
            columns.rs[j] = h[m + i];
        }
        Ok(())
    }

    /// The true residuals: A x − b over every column, by one more
    /// product, into the gathered block, and their norms read.
    fn close(
        &mut self,
        held: &mut Held<'_>,
        b: &impl DeviceSlice<f64>,
        x: &impl DeviceSlice<f64>,
        residuals: &mut [f64],
        h: PinnedScratch<'a, f64>,
        op: &mut impl FnMut(
            &mut Held<'_>,
            &[usize],
            &Part<'_, f64>,
            &mut PartMut<'_, f64>,
            bool,
        ) -> Status,
    ) -> Result<PinnedScratch<'a, f64>> {
        let (n, k) = (self.n, residuals.len());
        let nk = n * k;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Pcg::new's contracts, and the entry's: k is at most its"
        )]
        let (ni, ki) = (n as i32, k as i32);
        let every: Vec<usize> = (0..k).collect();
        let product = &mut part_mut(&mut self.product, 0, nk);
        op(held, &every, &part(x, 0, nk), product, false)?;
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
        let to = &mut part_mut(&mut self.scalars, 0, k);
        dots(gpu, n, k, (&self.gathered, &self.gathered), to)?;
        let h = turn_read!(gpu.stream().download(h, &part(&self.scalars, 0, k))?)?;
        for (residual, square) in residuals.iter_mut().zip(&h[..k]) {
            *residual = square.sqrt();
        }
        Ok(h)
    }
}

impl<'s, 'p, 'a> Deflating<'s, 'p, 'a> {
    /// The use `deflation` asks of the layout's `tenants`, for `k`
    /// columns in the groups `of` names; neither without both.
    fn new(
        deflation: Option<Deflation<'s, 'p>>,
        tenants: Option<&'s mut Deflated<'a>>,
        k: usize,
        of: &dyn Fn(usize) -> usize,
    ) -> Self {
        match (deflation, tenants) {
            (Some(Deflation::By(w, aw)), Some(d)) => Self {
                by: Some(By { w, aw, d }),
                harvest: None,
            },
            (Some(Deflation::Harvest(into, counts)), Some(d)) => {
                let windows = (0..d.groups)
                    .map(|g| Window::new((0..k).find(|&j| of(j) == g).unwrap_or(k), d.m))
                    .collect();
                let harvest = Some(Harvest {
                    into,
                    counts,
                    d,
                    windows,
                });
                Self { by: None, harvest }
            }
            _ => Self {
                by: None,
                harvest: None,
            },
        }
    }
}

impl Columns {
    /// The record of `k` columns before the start, every one active.
    fn new(k: usize, ritz: bool, fp32: bool) -> Self {
        Self {
            k,
            norm: vec![0.0; k],
            rs: vec![0.0; k],
            b_norm: Vec::new(),
            active: (0..k).collect(),
            lanczos: vec![Lanczos::default(); if ritz { k } else { 0 }],
            fp32,
            sweeps: 0,
        }
    }

    /// Every column's `‖r‖` and `r·s` from a read of all `2 k`.
    fn read_start(&mut self, h: &[f64]) {
        let k = self.k;
        for j in 0..k {
            (self.norm[j], self.rs[j]) = (h[j].sqrt(), h[k + j]);
        }
    }

    /// The largest `‖r‖ / ‖b‖` of the columns.
    fn largest_ratio(&self) -> f64 {
        (0..self.k).fold(0.0_f64, |l, j| l.max(self.norm[j] / self.b_norm[j]))
    }

    /// Whether the fp32 phase ends here: at its cap, or once every column
    /// is at or under ρ ‖b‖ or the tolerance.
    ///
    /// A column the fp32 recurrence stopped is restarted too.
    fn fp32_ends(&self, tolerance: f64, max_iterations: usize, fp32_until: Option<f64>) -> bool {
        let rho = fp32_until.unwrap_or(0.0);
        let (norm, b_norm) = (&self.norm, &self.b_norm);
        self.fp32
            && (self.sweeps >= max_iterations / 2
                || (0..self.k).all(|j| norm[j] <= rho * b_norm[j] || norm[j] <= tolerance))
    }

    /// The active columns: those above the tolerance.
    ///
    /// A NaN norm is not at or below the tolerance: its column stays
    /// active, and its NaN curvature then stops the solve.
    fn activate(&mut self, tolerance: f64) {
        let norm = &self.norm;
        self.active.clear();
        self.active
            .extend((0..self.k).filter(|&j| norm[j] > tolerance || norm[j].is_nan()));
    }

    /// The error of a solve whose sweeps ran out.
    fn exhausted(&self, step: &str, tolerance: f64) -> Error {
        let largest = self
            .active
            .iter()
            .fold(0.0_f64, |l, &j| l.max(self.norm[j]));
        Error::max_iterations_exceeded(format!(
            "{step}: {} of {} columns above the tolerance {tolerance:.1e} after {} sweeps, the \
             largest |r| {largest:.3e}",
            self.active.len(),
            self.k,
            self.sweeps
        ))
    }

    /// The error of an active column whose `p·Ap`, read into `h`, is not
    /// positive, if one is.
    fn indefinite(&self, step: &str, h: &[f64]) -> Option<Error> {
        let mut active = self.active.iter().enumerate();
        let (i, &j) = active.find(|&(i, _)| h[i] <= 0.0 || h[i].is_nan())?;
        let (curvature, sweeps) = (h[i], self.sweeps);
        Some(Error::divergence(format!(
            "{step}: p·Ap = {curvature:.3e} in column {j} at sweep {sweeps}: the operator is not \
             positive definite"
        )))
    }

    /// Each column's Ritz values of `M A` said at the debug level, where
    /// its α and β were kept.
    fn say_ritz(&self, step: &str) {
        for (j, Lanczos { alphas, betas }) in self.lanczos.iter().enumerate() {
            let values = ritz_values(alphas, betas);
            if let (Some(&least), Some(&most)) = (values.first(), values.last()) {
                let shown: Vec<String> =
                    values.iter().take(20).map(|v| format!("{v:.4e}")).collect();
                log::debug!(
                    "{step}: column {j}'s Ritz values of M A over its {} sweeps, |r| {:.3e}: \
                     the largest {most:.4e}, the ratio {:.3e}, the smallest [{}]",
                    alphas.len(),
                    self.norm[j],
                    most / least,
                    shown.join(", ")
                );
            }
        }
    }
}

impl Solver<'_> {
    /// `A x − b` of the last solve's first `columns` columns, side by side,
    /// `n` each: the vectors whose norms are its true residuals, held
    /// until the next solve. The stationary forms that read a solution's
    /// error at second order take it (`docs/hessian.md`, "The equations").
    #[debug_requires(le!(columns, self.k), "at most the layout's k columns")]
    pub fn residual(&self, columns: usize) -> Part<'_, f64> {
        part(&self.gathered, 0, self.n * columns)
    }
}
