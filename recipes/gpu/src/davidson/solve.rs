//! The symmetric solve in the carved tenants: [`Eigensolver::solve`], the
//! module's iteration turn for turn, and what reads its subspace after.
//!
//! [`Eigensolver::read_projected`] and [`Eigensolver::projected`] bring
//! the last solve's projected problem to the host, and
//! [`Eigensolver::combine`] combines its subspace's vectors on gpu0.

use contracts::{debug_requires, requires};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, LEFT, OP_N, OP_T, Part, PartMut, RIGHT, part,
    part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use super::{Eigensolver, GPU0, Preconditioner, Start, corrections, new_block};
use crate::pcg::dots;

impl Eigensolver<'_> {
    /// The lowest `values.len()` eigenpairs of the operator: the
    /// eigenvalues ascending into `values`, each pair's residual norm
    /// `‖A x − λ x‖` into `residuals`, the eigenvectors (orthonormal) into
    /// `vectors`, `n` each side by side; and the iterations run. It starts
    /// from the block [`Start`] names. The block, at
    /// most the layout's k and at least the pairs reported, is carried
    /// whole (its Ritz vectors in `vectors`, each expanded while above the
    /// tolerance), and only the reported pairs must converge. It stops
    /// when every reported residual is at
    /// or below `tolerance`, or when the lowest Ritz value is below `below`
    /// (`f64::NEG_INFINITY` never): by Cauchy interlacing a Ritz value
    /// bounds the lowest eigenvalue from above, so the operator has an
    /// eigenvalue below `below` too. A converged eigenvalue is within
    /// `‖r‖² / gap` of the operator's, `gap` its distance to the rest of
    /// the spectrum.
    ///
    /// `op(held, input, output)` is `output = A input`, both `n × m` on
    /// gpu0 side by side, `m` at most k; `diagonal` the [`Preconditioner`],
    /// `n` long: a reference to a fixed diagonal on gpu0, or the shifted
    /// one. Everything is on gpu0's stream; the operator orders
    /// whatever else it runs before its output's last write there.
    ///
    /// # Errors
    /// `MaxIterationsExceeded`, naming `step`, when a pair is still above
    /// the tolerance after `max_iterations` iterations; `Numerical`, naming
    /// `step`, when every correction of an unconverged pair, and then
    /// every residual, lies in the subspace already (it has stagnated: the
    /// operator's products disagree with each other past the tolerance),
    /// when a start of vectors spans
    /// fewer directions than the pairs asked for, or when the large path's
    /// `syevd` of the projected problem reports a nonzero flag; or the
    /// operator's, an enqueue's or a read's failure.
    ///
    /// # Panics
    /// If an earlier solve's read failed, which took a host end with it.
    #[requires(
        le!(1, values.len())
            && le!(values.len(), start.width(self.n))
            && le!(start.width(self.n), self.k)
            && eq!(values.len(), residuals.len())
            && le!(self.n * start.width(self.n), vectors.len())
            && le!(self.n, diagonal.into().len()),
        "a pair and at most the block, a block of at most k, a residual a pair, vectors and \
         diagonal hold them"
    )]
    #[debug_requires(start.fits(self.n), "the start lies within the operator")]
    #[debug_requires(
        matches!(diagonal.into(), Preconditioner::Fixed(_))
            || (self.shift.is_some() && !matches!(start, Start::Units(_, Some(_)))),
        "a shifted preconditioner has the layout's shifted tenants, and a dense start only from the \
         caller's column"
    )]
    #[debug_requires(self.hessenberg.is_none(), "the layout is Davidson::new's")]
    #[expect(
        clippy::too_many_arguments,
        reason = "the problem, its start, its stop, its results and its operator"
    )]
    #[expect(clippy::too_many_lines, reason = "the iteration, turn for turn")]
    pub fn solve<'p>(
        &mut self,
        held: &mut Held<'_>,
        step: &str,
        diagonal: impl Into<Preconditioner<'p>> + Copy,
        start: Start<'_>,
        (tolerance, max_iterations, below): (f64, usize, f64),
        (values, residuals): (&mut [f64], &mut [f64]),
        vectors: &mut impl DeviceSliceMut<f64>,
        mut op: impl FnMut(&mut Held<'_>, &Part<'_, f64>, &mut PartMut<'_, f64>) -> Status,
    ) -> Result<usize> {
        let Eigensolver {
            n,
            k: layout_k,
            subspace,
            v,
            av,
            ax,
            w,
            t,
            projection,
            g,
            y,
            scalars,
            z,
            one,
            vendor,
            hessenberg: _,
            shift,
            h_shift: home_shift,
            h: home,
            h_z: home_z,
            h_info: home_info,
            h_one: home_one,
            projected: _,
            m: kept_m,
        } = self;
        let (n, s, want, lk) = (*n, *subspace, values.len(), *layout_k);
        let diagonal = diagonal.into();
        // The scalars' layout: the residuals' and corrections' squared
        // norms, `lk` each, S, `lk × lk`, and G's eigenvalues, ascending,
        // whose first k the read takes with them.
        let (at_t, at_s, at_l) = (lk, 2 * lk, 2 * lk + lk * lk);
        let mut h = home
            .take()
            .expect("the scalars' host end is home: no earlier read failed");
        let mut h_z = home_z
            .take()
            .expect("Z's host end is home: no earlier read failed");
        let mut h_info = vendor.as_ref().map(|_| {
            home_info
                .take()
                .expect("the flag's host end is home: no earlier read failed")
        });
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Davidson::new's contracts, and solve's on the start's width"
        )]
        let (ni, ki0) = (n as i32, start.width(n) as i32);
        let (mut gram, mut basis) = (vec![0.0; lk * lk], vec![0.0; lk * lk]);

        // The 1.0 goes up at the run's first solve from a tenant nothing
        // rewrites, so its `Pending` is dropped (the bytes stay carved to
        // the step-end sync) and the device 1.0 serves every later solve.
        let gpu = &*held.gpu(GPU0);
        if let Some(mut h_one) = home_one.take() {
            h_one[0] = 1.0;
            drop(gpu.stream().upload(one, h_one)?);
        }
        // The start's block, k wide: V and AV filled, m of it; or, for a
        // start of vectors, none yet and its kept columns waiting as a new
        // block, Z in h_z over the first c columns of T, whose products
        // are AX's first c.
        let (k, mut m, mut c, mut b) = match start {
            Start::Units(..) | Start::Dense(..) => {
                // V = the unit vectors and the dense column; their
                // products.
                let k = start
                    .units_into(gpu, n, diagonal, &*one, v)?
                    .expect("a start of unit vectors");
                let nk = n * k;
                op(held, &part(&*v, 0, nk), &mut part_mut(av, 0, nk))?;
                (k, k, 0, 0)
            }
            Start::Vectors(block) => {
                // The vectors into T and their Gram matrix read, in the
                // read's S; on the host, orthonormalized as a new block's
                // corrections are, a nearly dependent one dropped; the
                // kept ones' products, so the loop's first step appends
                // them to the empty V.
                let k0 = block.len() / n;
                let nk0 = n * k0;
                gpu.stream()
                    .copy_device(&mut part_mut(t, 0, nk0), &part(&block, 0, nk0))?;
                let tk = part(&*t, 0, nk0);
                gpu.gemm(
                    OP_T,
                    OP_N,
                    ki0,
                    ki0,
                    ni,
                    1.0,
                    &tk,
                    ni,
                    &tk,
                    ni,
                    0.0,
                    &mut part_mut(scalars, at_s, k0 * k0),
                    ki0,
                )?;
                let read = gpu
                    .stream()
                    .download(h, &part(&*scalars, 0, at_s + k0 * k0))?;
                h = turn_read!(read)?;
                gram[..k0 * k0].copy_from_slice(&h[at_s..at_s + k0 * k0]);
                let diagonal: Vec<f64> = (0..k0).map(|j| gram[j + k0 * j]).collect();
                let open = vec![f64::INFINITY; k0];
                let (candidates, kept) = new_block(
                    (&gram[..k0 * k0], &diagonal, &open),
                    (tolerance, k0),
                    &mut basis,
                    &mut h_z[..k0 * k0],
                );
                if kept < want {
                    *home = Some(h);
                    *home_z = Some(h_z);
                    *home_info = h_info;
                    return Err(Error::numerical(format!(
                        "{step}: the Davidson's {k0} starting vectors span {kept} directions, \
                         fewer than the {want} pairs asked for"
                    )));
                }
                for (p, &j) in candidates.iter().enumerate() {
                    if p != j {
                        // p < j: the column moves down into one already
                        // moved or dropped.
                        let (mut head, tail) = split_at_mut(t, n * j);
                        gpu.stream()
                            .copy_device(&mut part_mut(&mut head, n * p, n), &part(&tail, 0, n))?;
                    }
                }
                let c = candidates.len();
                op(held, &part(&*t, 0, n * c), &mut part_mut(ax, 0, n * c))?;
                (kept, 0, c, kept)
            }
        };
        let nk = n * k;
        let (mut lambda, mut r2, mut t2, mut norms) =
            (vec![0.0; k], vec![0.0; k], vec![0.0; k], vec![0.0; k]);

        let mut iterations = 0;
        loop {
            // 1. Z up and the new block appended, V's next columns T Z and
            // AV's (A T) Z; G = Vᵀ AV, diagonalized on gpu0, its
            // eigenvalues ascending.
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_possible_wrap,
                reason = "Davidson::new's contracts: each is at most the subspace"
            )]
            let (ki, ci, bi, mi) = (k as i32, c as i32, b as i32, (m + b) as i32);
            let gpu = &*held.gpu(GPU0);
            let staged = gpu.stream().upload(&mut part_mut(z, 0, c * b), h_z)?;
            if b > 0 {
                let nb = n * b;
                let z_dev = part(&*z, 0, c * b);
                for (from, to) in [(&*t, &mut *v), (&*ax, &mut *av)] {
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        ni,
                        bi,
                        ci,
                        1.0,
                        &part(from, 0, n * c),
                        ni,
                        &z_dev,
                        ci,
                        0.0,
                        &mut part_mut(to, n * m, nb),
                        ni,
                    )?;
                }
                m += b;
            }
            let mm = m * m;
            gpu.gemm(
                OP_T,
                OP_N,
                mi,
                mi,
                ni,
                1.0,
                &part(&*v, 0, n * m),
                ni,
                &part(&*av, 0, n * m),
                ni,
                0.0,
                &mut part_mut(g, 0, mm),
                mi,
            )?;
            *kept_m = m;
            let all = &mut part_mut(scalars, at_l, m);
            let eigenvectors = &mut part_mut(y, 0, mm);
            match vendor.as_mut() {
                Some((work, info)) => {
                    // syevd works in place: over a copy, so G stays.
                    gpu.stream().copy_device(eigenvectors, &part(&*g, 0, mm))?;
                    gpu.syevd(m, eigenvectors, all, work, info)?;
                }
                None => crate::jacobi(gpu, mi, &part(&*g, 0, mm), mi, all, eigenvectors, mi)?,
            }
            iterations += 1;

            // 2. The lowest k pairs, the leading ones: X, AX, the
            // residuals, the corrections projected off V, and their norms
            // and Gram matrix, read with the Ritz values, the large path's
            // flag and Z's upload.
            let y_dev = part(&*y, 0, m * k);
            let (v_m, av_m) = (part(&*v, 0, n * m), part(&*av, 0, n * m));
            let x = &mut part_mut(vectors, 0, nk);
            gpu.gemm(
                OP_N, OP_N, ni, ki, mi, 1.0, &v_m, ni, &y_dev, mi, 0.0, x, ni,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                ki,
                mi,
                1.0,
                &av_m,
                ni,
                &y_dev,
                mi,
                0.0,
                &mut part_mut(ax, 0, nk),
                ni,
            )?;
            gpu.dgmm(
                RIGHT,
                ni,
                ki,
                &*x,
                ni,
                &part(&*scalars, at_l, k),
                &mut part_mut(w, 0, nk),
                ni,
            )?;
            gpu.geam(
                OP_N,
                OP_N,
                ni,
                ki,
                1.0,
                &part(&*ax, 0, nk),
                ni,
                -1.0,
                &part(&*w, 0, nk),
                ni,
                &mut part_mut(t, 0, nk),
                ni,
            )?;
            dots(gpu, n, k, (&*t, &*t), &mut part_mut(scalars, 0, k))?;
            // A shifted preconditioner waits for θ: its corrections are
            // formed after the read, in a turn of their own.
            if let Preconditioner::Fixed(diagonal) = diagonal {
                gpu.dgmm(
                    LEFT,
                    ni,
                    ki,
                    &part(&*t, 0, nk),
                    ni,
                    &diagonal,
                    &mut part_mut(w, 0, nk),
                    ni,
                )?;
                corrections(gpu, (n, m, k), &v_m, w, projection, scalars, (at_t, at_s))?;
            }
            let read = gpu
                .stream()
                .download(h, &part(&*scalars, 0, at_l + k))?
                .join(staged)?;
            let flag = if let (Some((_, info)), Some(host)) = (vendor.as_ref(), h_info) {
                let flag = gpu.stream().download(host, &part(info, 0, 1))?;
                let host;
                ((h, h_z), host) = turn_read!(read.join(flag)?)?;
                let flag = host[0];
                h_info = Some(host);
                flag
            } else {
                (h, h_z) = turn_read!(read)?;
                h_info = None;
                0
            };
            if flag != 0 {
                *home = Some(h);
                *home_z = Some(h_z);
                *home_info = h_info;
                return Err(Error::numerical(format!(
                    "{step}: the Davidson's syevd of its projected problem, of order {m}, at \
                     iteration {iterations}: info = {flag}"
                )));
            }
            for j in 0..k {
                (r2[j], t2[j], lambda[j]) = (h[j], h[at_t + j], h[at_l + j]);
                norms[j] = r2[j].max(0.0).sqrt();
            }
            residuals.copy_from_slice(&norms[..want]);
            values.copy_from_slice(&lambda[..want]);
            for q in 0..k {
                gram[k * q..k * (q + 1)].copy_from_slice(&h[at_s + k * q..at_s + k * (q + 1)]);
            }
            // A NaN residual is not at or below the tolerance: its pair
            // stays unconverged, and stagnates.
            let open: usize = residuals
                .iter()
                .filter(|&&r| r > tolerance || r.is_nan())
                .count();
            if open == 0 || lambda[0] < below {
                *home = Some(h);
                *home_z = Some(h_z);
                *home_info = h_info;
                return Ok(iterations);
            }
            if iterations == max_iterations {
                let largest = residuals.iter().fold(0.0_f64, |l, &r| l.max(r));
                *home = Some(h);
                *home_z = Some(h_z);
                *home_info = h_info;
                return Err(Error::max_iterations_exceeded(format!(
                    "{step}: {open} of {want} eigenpairs above the tolerance {tolerance:.1e} after \
                     {max_iterations} iterations, the largest |r| {largest:.3e}"
                )));
            }

            // 2'. The shifted preconditioner's corrections, at this
            // iteration's θ: `(d − θ_j)⁻¹` formed on the host, uploaded and
            // applied a column a pair, and the corrections' norms and Gram
            // matrix read with the upload.
            if let Preconditioner::Shifted(d, floor) = diagonal {
                let gpu = &*held.gpu(GPU0);
                let p = shift
                    .as_mut()
                    .expect("a shifted solve has the layout's shifted tenants");
                let mut h_p = home_shift
                    .take()
                    .expect("the shift's host end is home: no earlier read failed");
                for j in 0..k {
                    for (to, &di) in h_p[n * j..n * (j + 1)].iter_mut().zip(&d[..n]) {
                        let e = di - lambda[j];
                        *to = 1.0 / e.abs().max(floor).copysign(e);
                    }
                }
                let up = gpu.stream().upload(&mut part_mut(p, 0, nk), h_p)?;
                for j in 0..k {
                    gpu.dgmm(
                        LEFT,
                        ni,
                        1,
                        &part(&*t, n * j, n),
                        ni,
                        &part(&*p, n * j, n),
                        &mut part_mut(w, n * j, n),
                        ni,
                    )?;
                }
                let v_m = part(&*v, 0, n * m);
                corrections(gpu, (n, m, k), &v_m, w, projection, scalars, (at_t, at_s))?;
                let read = gpu
                    .stream()
                    .download(h, &part(&*scalars, 0, at_l))?
                    .join(up)?;
                let h_p;
                (h, h_p) = turn_read!(read)?;
                *home_shift = Some(h_p);
                t2.copy_from_slice(&h[at_t..at_t + k]);
                for q in 0..k {
                    gram[k * q..k * (q + 1)].copy_from_slice(&h[at_s + k * q..at_s + k * (q + 1)]);
                }
            }

            // 3. The new block: the unconverged corrections orthonormalized
            // on the host into Z, kept in h_z for the next iteration's
            // upload; the candidates' corrections gathered into T's first
            // c columns and the operator applied to them, so AX's first c
            // hold A T and V's next columns' products are (A T) Z, with no
            // operator between Z's upload and its read.
            let (mut candidates, mut kept) = new_block(
                (&gram, &t2, &norms),
                (tolerance, k),
                &mut basis,
                &mut h_z[..k * k],
            );
            let gpu = &*held.gpu(GPU0);
            // Every open pair's correction lies in V: the residuals in its
            // place, projected off V and their Gram matrix read in a turn
            // of its own (the module doc's step 3).
            let residual = kept == 0;
            if residual {
                let v_m = part(&*v, 0, n * m);
                for _ in 0..2 {
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        mi,
                        ki,
                        ni,
                        1.0,
                        &v_m,
                        ni,
                        &part(&*t, 0, nk),
                        ni,
                        0.0,
                        &mut part_mut(projection, 0, m * k),
                        mi,
                    )?;
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        ni,
                        ki,
                        mi,
                        -1.0,
                        &v_m,
                        ni,
                        &part(&*projection, 0, m * k),
                        mi,
                        1.0,
                        &mut part_mut(t, 0, nk),
                        ni,
                    )?;
                }
                gpu.gemm(
                    OP_T,
                    OP_N,
                    ki,
                    ki,
                    ni,
                    1.0,
                    &part(&*t, 0, nk),
                    ni,
                    &part(&*t, 0, nk),
                    ni,
                    0.0,
                    &mut part_mut(scalars, at_s, k * k),
                    ki,
                )?;
                let read = gpu
                    .stream()
                    .download(h, &part(&*scalars, 0, at_s + k * k))?;
                h = turn_read!(read)?;
                for q in 0..k {
                    gram[k * q..k * (q + 1)].copy_from_slice(&h[at_s + k * q..at_s + k * (q + 1)]);
                }
                (candidates, kept) = new_block(
                    (&gram, &r2, &norms),
                    (tolerance, k),
                    &mut basis,
                    &mut h_z[..k * k],
                );
            }
            if m + kept > s {
                // The subspace is full: collapse it to X and AX.
                gpu.stream()
                    .copy_device(&mut part_mut(v, 0, nk), &part(&*vectors, 0, nk))?;
                gpu.stream()
                    .copy_device(&mut part_mut(av, 0, nk), &part(&*ax, 0, nk))?;
                m = k;
            }
            (c, b) = (candidates.len(), kept.min(s - m));
            if b == 0 {
                *home = Some(h);
                *home_z = Some(h_z);
                *home_info = h_info;
                return Err(Error::numerical(format!(
                    "{step}: the Davidson stagnated at iteration {iterations}: {open} of {k} \
                     eigenpairs above the tolerance {tolerance:.1e} and neither a correction nor \
                     a residual outside the subspace"
                )));
            }
            for (p, &j) in candidates.iter().enumerate() {
                if !residual {
                    gpu.stream()
                        .copy_device(&mut part_mut(t, n * p, n), &part(&*w, n * j, n))?;
                } else if p != j {
                    // p < j: the residual moves down into one already
                    // moved or dropped.
                    let (mut head, tail) = split_at_mut(t, n * j);
                    gpu.stream()
                        .copy_device(&mut part_mut(&mut head, n * p, n), &part(&tail, 0, n))?;
                }
            }
            op(held, &part(&*t, 0, n * c), &mut part_mut(ax, 0, n * c))?;
        }
    }

    /// Read the last solve's projected problem for
    /// [`Eigensolver::projected`]: V's head row formed after G on gpu0,
    /// and both brought down in one host read of its own, G symmetrized.
    /// On gpu0's stream, after the solve, while V and G are still its
    /// last iteration's: before the next solve, and not after a solve
    /// that stagnated, which may have collapsed V.
    ///
    /// # Errors
    /// An enqueue's or the read's failure, which takes the scalars' host
    /// end with it and so ends the solver.
    ///
    /// # Panics
    /// If an earlier read failed, which took the host end with it.
    #[debug_requires(le!(1, self.m), "a solve has run")]
    pub fn read_projected(&mut self, gpu: &GpuResources) -> Status {
        let (n, m) = (self.n, self.m);
        let mm = m * m;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Davidson::new's contracts, and m is at most the subspace"
        )]
        let (ni, mi) = (n as i32, m as i32);
        let h = self
            .h
            .take()
            .expect("the scalars' host end is home: no earlier read failed");
        let v_m = part(&self.v, 0, n * m);
        gpu.geam(
            OP_N,
            OP_N,
            1,
            mi,
            1.0,
            &v_m,
            ni,
            0.0,
            &v_m,
            ni,
            &mut part_mut(&mut self.g, mm, m),
            1,
        )?;
        let read = gpu.stream().download(h, &part(&self.g, 0, mm + m))?;
        let h = turn_read!(read)?;
        for c in 0..m {
            for r in 0..m {
                self.projected[r + m * c] = 0.5 * (h[r + m * c] + h[c + m * r]);
            }
        }
        self.projected[mm..mm + m].copy_from_slice(&h[mm..mm + m]);
        self.h = Some(h);
        Ok(())
    }

    /// The last solve's projected problem, as
    /// [`Eigensolver::read_projected`] last read it: its order m, G
    /// (`m × m`, column-major, symmetrized) and V's head row, each
    /// vector's first entry, at its last iteration, whose lowest pairs are
    /// the solve's Ritz pairs. With V's first column the unit vector of
    /// index 0 and no collapse, `Vᵀ A e₀ = G h`, h the head row: the
    /// operator's first column, projected.
    #[must_use]
    pub fn projected(&self) -> (usize, &[f64], &[f64]) {
        let (m, mm) = (self.m, self.m * self.m);
        (m, &self.projected[..mm], &self.projected[mm..mm + m])
    }

    /// `out = V y`: the last solve's subspace combined by the host
    /// coefficients `y`, one per vector of it, each a BLAS scalar on the
    /// device 1.0, so nothing is uploaded. On gpu0's stream, after the
    /// solve.
    ///
    /// # Errors
    /// An enqueue's failure.
    #[debug_requires(
        le!(y.len(), self.m) && le!(self.n, out.len()),
        "a coefficient a vector of the last subspace, out holds one vector"
    )]
    pub fn combine(
        &self,
        gpu: &GpuResources,
        y: &[f64],
        out: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let n = self.n;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Davidson::new's contracts"
        )]
        let ni = n as i32;
        let out = &mut part_mut(out, 0, n);
        gpu.stream().zero(out)?;
        for (j, &c) in y.iter().enumerate() {
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                1,
                1,
                c,
                &part(&self.v, n * j, n),
                ni,
                &part(&self.one, 0, 1),
                1,
                1.0,
                out,
                ni,
            )?;
        }
        Ok(())
    }
}
