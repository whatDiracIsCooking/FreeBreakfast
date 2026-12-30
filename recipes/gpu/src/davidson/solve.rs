//! The symmetric solve in the carved tenants: [`Eigensolver::solve`], the
//! module's iteration turn for turn, and what reads its subspace after.
//!
//! [`Eigensolver::read_projected`] and [`Eigensolver::projected`] bring
//! the last solve's projected problem to the host, and
//! [`Eigensolver::combine`] combines its subspace's vectors on gpu0.

use contracts::{debug_requires, requires};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, LEFT, OP_N, OP_T, Part, PartMut, Pending, RIGHT,
    part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use super::{Directions, Eigensolver, Ends, GPU0, Preconditioner, Problem, Start, Turn, new_block};
use crate::pcg::dots;

impl<'a> Eigensolver<'a> {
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
        reason = "its callers are outside this file group"
    )]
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
        let problem = Problem {
            step,
            diagonal: diagonal.into(),
            tolerance,
            max_iterations,
            below,
            want: values.len(),
        };
        let mut ends = self.take_ends(self.vendor.is_some());
        let mut turn = Turn::new(self.k, false);
        self.upload_one(&*held.gpu(GPU0))?;
        ends = self.start_block(held, &problem, start, &mut turn, ends, &mut op)?;
        loop {
            let gpu = &*held.gpu(GPU0);
            let Ends { scalars, z, info } = ends;
            let staged = self.diagonalize(gpu, &mut turn, z)?;
            self.ritz_pairs(gpu, &turn, problem.diagonal, vectors)?;
            ends = self.read_pairs(gpu, &problem, &mut turn, staged, scalars, info)?;
            turn.report(&problem, values, residuals);
            if turn.open == 0 || turn.lambda[0] < problem.below {
                self.home(ends);
                return Ok(turn.iterations);
            }
            if turn.iterations == max_iterations {
                self.home(ends);
                return Err(turn.exhausted(&problem, residuals));
            }
            if let Preconditioner::Shifted(d, floor) = problem.diagonal {
                ends.scalars = self.shifted_corrections(gpu, &mut turn, d, floor, ends.scalars)?;
            }
            ends = self.next_block(gpu, tolerance, &mut turn, ends)?;
            if turn.m + turn.kept > self.subspace {
                self.collapse(gpu, &mut turn, &*vectors)?;
            }
            (turn.c, turn.b) = (turn.candidates.len(), turn.kept.min(self.subspace - turn.m));
            if turn.b == 0 {
                self.home(ends);
                return Err(turn.stagnated(&problem));
            }
            self.gather(gpu, &turn)?;
            let (n, c) = (self.n, turn.c);
            op(
                held,
                &part(&self.t, 0, n * c),
                &mut part_mut(&mut self.ax, 0, n * c),
            )?;
        }
    }

    /// The host ends taken for a solve, the flag's with them where the
    /// layout's solver reports one.
    ///
    /// # Panics
    /// If an earlier solve's read failed, which took a host end with it.
    pub(super) fn take_ends(&mut self, info: bool) -> Ends<'a> {
        let scalars = self
            .h
            .take()
            .expect("the scalars' host end is home: no earlier read failed");
        let z = self
            .h_z
            .take()
            .expect("Z's host end is home: no earlier read failed");
        let info = info.then(|| {
            self.h_info
                .take()
                .expect("the flag's host end is home: no earlier read failed")
        });
        Ends { scalars, z, info }
    }

    /// The host ends put home, at a solve's every exit but a failed
    /// enqueue's or read's.
    pub(super) fn home(&mut self, ends: Ends<'a>) {
        self.h = Some(ends.scalars);
        self.h_z = Some(ends.z);
        self.h_info = ends.info;
    }

    /// The device 1.0 uploaded, at the run's first solve only.
    ///
    /// Nothing rewrites its tenant, so its `Pending` is dropped (the bytes
    /// stay carved to the step-end sync) and the device 1.0 serves every
    /// later solve.
    pub(super) fn upload_one(&mut self, gpu: &GpuResources) -> Status {
        if let Some(mut h_one) = self.h_one.take() {
            h_one[0] = 1.0;
            drop(gpu.stream().upload(&mut self.one, h_one)?);
        }
        Ok(())
    }

    /// The start's block, k wide, and the per-pair host copies sized to it.
    ///
    /// V and AV are filled, m of it; or, for a start of vectors, none yet
    /// and its kept columns wait as a new block ([`Self::vector_start`]).
    pub(super) fn start_block(
        &mut self,
        held: &mut Held<'_>,
        problem: &Problem<'_>,
        start: Start<'_>,
        turn: &mut Turn,
        mut ends: Ends<'a>,
        op: &mut impl FnMut(&mut Held<'_>, &Part<'_, f64>, &mut PartMut<'_, f64>) -> Status,
    ) -> Result<Ends<'a>> {
        match start {
            Start::Units(..) | Start::Dense(..) => {
                // V = the unit vectors and the dense column; their
                // products.
                let gpu = &*held.gpu(GPU0);
                let k = start
                    .units_into(gpu, self.n, problem.diagonal, &self.one, &mut self.v)?
                    .expect("a start of unit vectors");
                let nk = self.n * k;
                op(
                    held,
                    &part(&self.v, 0, nk),
                    &mut part_mut(&mut self.av, 0, nk),
                )?;
                (turn.k, turn.m, turn.c, turn.b) = (k, k, 0, 0);
            }
            Start::Vectors(block) => {
                ends = self.vector_start(held, problem, &block, turn, ends, op)?;
            }
        }
        turn.pairs();
        Ok(ends)
    }

    /// A start of the caller's vectors: its kept columns in T as a new
    /// block, Z in the host end over them, and their products in AX.
    ///
    /// The vectors go into T and their Gram matrix is read, in the read's
    /// S; on the host they are orthonormalized as a new block's
    /// corrections are, a nearly dependent one dropped; then the kept
    /// ones' products, so the loop's first step appends them to the empty
    /// V.
    fn vector_start(
        &mut self,
        held: &mut Held<'_>,
        problem: &Problem<'_>,
        block: &Part<'_, f64>,
        turn: &mut Turn,
        mut ends: Ends<'a>,
        op: &mut impl FnMut(&mut Held<'_>, &Part<'_, f64>, &mut PartMut<'_, f64>) -> Status,
    ) -> Result<Ends<'a>> {
        let (n, want, at_s) = (self.n, problem.want, turn.at_s);
        let gpu = &*held.gpu(GPU0);
        let k0 = block.len() / n;
        let nk0 = n * k0;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Davidson::new's contracts or Davidson::nonsymmetric's, and the solve's on the start's width"
        )]
        let (ni, ki0) = (n as i32, k0 as i32);
        gpu.stream()
            .copy_device(&mut part_mut(&mut self.t, 0, nk0), &part(block, 0, nk0))?;
        let tk = part(&self.t, 0, nk0);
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
            &mut part_mut(&mut self.scalars, at_s, k0 * k0),
            ki0,
        )?;
        let read = gpu
            .stream()
            .download(ends.scalars, &part(&self.scalars, 0, at_s + k0 * k0))?;
        ends.scalars = turn_read!(read)?;
        turn.gram[..k0 * k0].copy_from_slice(&ends.scalars[at_s..at_s + k0 * k0]);
        let diagonal: Vec<f64> = (0..k0).map(|j| turn.gram[j + k0 * j]).collect();
        let open = vec![f64::INFINITY; k0];
        let directions = Directions {
            gram: &turn.gram[..k0 * k0],
            before: &diagonal,
            residuals: &open,
            k: k0,
        };
        let (candidates, kept) = new_block(
            &directions,
            problem.tolerance,
            &mut turn.basis,
            &mut ends.z[..k0 * k0],
        );
        if kept < want {
            self.home(ends);
            return Err(Error::numerical(format!(
                "{}: the Davidson's {k0} starting vectors span {kept} directions, fewer than the \
                 {want} pairs asked for",
                problem.step
            )));
        }
        for (p, &j) in candidates.iter().enumerate() {
            if p != j {
                // p < j: the column moves down into one already
                // moved or dropped.
                let (mut head, tail) = split_at_mut(&mut self.t, n * j);
                gpu.stream()
                    .copy_device(&mut part_mut(&mut head, n * p, n), &part(&tail, 0, n))?;
            }
        }
        let c = candidates.len();
        op(
            held,
            &part(&self.t, 0, n * c),
            &mut part_mut(&mut self.ax, 0, n * c),
        )?;
        (turn.k, turn.m, turn.c, turn.b) = (kept, 0, c, kept);
        Ok(ends)
    }

    /// The new block appended, if the last iteration made one: V's next
    /// columns `T Z` and AV's `(A T) Z`.
    pub(super) fn append(&mut self, gpu: &GpuResources, turn: &mut Turn) -> Status {
        let (n, m, c, b) = (self.n, turn.m, turn.c, turn.b);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Davidson::new's contracts or Davidson::nonsymmetric's: each is at most the subspace"
        )]
        let (ni, ci, bi) = (n as i32, c as i32, b as i32);
        if b > 0 {
            let nb = n * b;
            let z_dev = part(&self.z, 0, c * b);
            for (from, to) in [(&self.t, &mut self.v), (&self.ax, &mut self.av)] {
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
            turn.m += b;
        }
        Ok(())
    }

    /// Step 1: Z up and the new block appended, then `G = Vᵀ AV`
    /// diagonalized on gpu0, its eigenvalues ascending; Z's upload, open.
    fn diagonalize<'g>(
        &mut self,
        gpu: &'g GpuResources,
        turn: &mut Turn,
        h_z: PinnedScratch<'a, f64>,
    ) -> Result<Pending<'g, PinnedScratch<'a, f64>>> {
        let n = self.n;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Davidson::new's contracts: each is at most the subspace"
        )]
        let (ni, mi) = (n as i32, (turn.m + turn.b) as i32);
        let staged = gpu
            .stream()
            .upload(&mut part_mut(&mut self.z, 0, turn.c * turn.b), h_z)?;
        self.append(gpu, turn)?;
        let m = turn.m;
        let mm = m * m;
        gpu.gemm(
            OP_T,
            OP_N,
            mi,
            mi,
            ni,
            1.0,
            &part(&self.v, 0, n * m),
            ni,
            &part(&self.av, 0, n * m),
            ni,
            0.0,
            &mut part_mut(&mut self.g, 0, mm),
            mi,
        )?;
        self.m = m;
        let all = &mut part_mut(&mut self.scalars, turn.at_l, m);
        let eigenvectors = &mut part_mut(&mut self.y, 0, mm);
        match self.vendor.as_mut() {
            Some((work, info)) => {
                // syevd works in place: over a copy, so G stays.
                gpu.stream()
                    .copy_device(eigenvectors, &part(&self.g, 0, mm))?;
                gpu.syevd(m, eigenvectors, all, work, info)?;
            }
            None => crate::jacobi(gpu, mi, &part(&self.g, 0, mm), mi, all, eigenvectors, mi)?,
        }
        turn.iterations += 1;
        Ok(staged)
    }

    /// Step 2 before its read: the lowest k pairs, the leading ones, as X
    /// and AX, the residuals and their squared norms, and a fixed
    /// preconditioner's corrections.
    fn ritz_pairs(
        &mut self,
        gpu: &GpuResources,
        turn: &Turn,
        diagonal: Preconditioner<'_>,
        vectors: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (n, m, k) = (self.n, turn.m, turn.k);
        let nk = n * k;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Davidson::new's contracts: each is at most the subspace"
        )]
        let (ni, ki, mi) = (n as i32, k as i32, m as i32);
        let y_dev = part(&self.y, 0, m * k);
        let (v_m, av_m) = (part(&self.v, 0, n * m), part(&self.av, 0, n * m));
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
            &mut part_mut(&mut self.ax, 0, nk),
            ni,
        )?;
        gpu.dgmm(
            RIGHT,
            ni,
            ki,
            &*x,
            ni,
            &part(&self.scalars, turn.at_l, k),
            &mut part_mut(&mut self.w, 0, nk),
            ni,
        )?;
        gpu.geam(
            OP_N,
            OP_N,
            ni,
            ki,
            1.0,
            &part(&self.ax, 0, nk),
            ni,
            -1.0,
            &part(&self.w, 0, nk),
            ni,
            &mut part_mut(&mut self.t, 0, nk),
            ni,
        )?;
        dots(
            gpu,
            n,
            k,
            (&self.t, &self.t),
            &mut part_mut(&mut self.scalars, 0, k),
        )?;
        self.fixed_corrections(gpu, turn, diagonal)
    }

    /// A fixed preconditioner's corrections, formed before the read.
    ///
    /// A shifted preconditioner waits for θ: its corrections are formed
    /// after the read, in a turn of their own
    /// ([`Self::shifted_corrections`]).
    pub(super) fn fixed_corrections(
        &mut self,
        gpu: &GpuResources,
        turn: &Turn,
        diagonal: Preconditioner<'_>,
    ) -> Status {
        if let Preconditioner::Fixed(diagonal) = diagonal {
            let (n, k) = (self.n, turn.k);
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_possible_wrap,
                reason = "Davidson::new's contracts or Davidson::nonsymmetric's: k is at most the subspace"
            )]
            let (ni, ki) = (n as i32, k as i32);
            gpu.dgmm(
                LEFT,
                ni,
                ki,
                &part(&self.t, 0, n * k),
                ni,
                &diagonal,
                &mut part_mut(&mut self.w, 0, n * k),
                ni,
            )?;
            self.corrections(gpu, turn)?;
        }
        Ok(())
    }

    /// Step 2's read: the norms, S and the Ritz values, with the large
    /// path's flag and Z's upload, and the host's copies of them.
    ///
    /// # Errors
    /// `Numerical` for a nonzero flag, the host ends home; an enqueue's or
    /// the read's failure.
    fn read_pairs<'g>(
        &mut self,
        gpu: &'g GpuResources,
        problem: &Problem<'_>,
        turn: &mut Turn,
        staged: Pending<'g, PinnedScratch<'a, f64>>,
        h: PinnedScratch<'a, f64>,
        h_info: Option<PinnedScratch<'a, i32>>,
    ) -> Result<Ends<'a>> {
        let (k, at_t, at_l) = (turn.k, turn.at_t, turn.at_l);
        let read = gpu
            .stream()
            .download(h, &part(&self.scalars, 0, at_l + k))?
            .join(staged)?;
        let (ends, flag) = if let (Some((_, info)), Some(host)) = (self.vendor.as_ref(), h_info) {
            let flag = gpu.stream().download(host, &part(info, 0, 1))?;
            let ((scalars, z), host) = turn_read!(read.join(flag)?)?;
            let flag = host[0];
            let info = Some(host);
            (Ends { scalars, z, info }, flag)
        } else {
            let (scalars, z) = turn_read!(read)?;
            let info = None;
            (Ends { scalars, z, info }, 0)
        };
        if flag != 0 {
            self.home(ends);
            return Err(Error::numerical(format!(
                "{}: the Davidson's syevd of its projected problem, of order {}, at iteration {}: \
                 info = {flag}",
                problem.step, turn.m, turn.iterations
            )));
        }
        let h = &ends.scalars;
        for j in 0..k {
            (turn.r2[j], turn.t2[j], turn.lambda[j]) = (h[j], h[at_t + j], h[at_l + j]);
            turn.norms[j] = turn.r2[j].max(0.0).sqrt();
        }
        turn.read_gram(h);
        Ok(ends)
    }

    /// Step 2': the shifted preconditioner's corrections, at this
    /// iteration's θ, in a turn of their own.
    ///
    /// `(d − θ_j)⁻¹`, held off zero at `floor`, is formed on the host,
    /// uploaded and applied a column a pair, and the corrections' norms
    /// and Gram matrix are read with the upload.
    ///
    /// # Panics
    /// If the layout has no shifted tenants (the solve's contract), or an
    /// earlier solve's read failed, which took the shift's host end.
    pub(super) fn shifted_corrections(
        &mut self,
        gpu: &GpuResources,
        turn: &mut Turn,
        d: &[f64],
        floor: f64,
        h: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let (n, k, at_t) = (self.n, turn.k, turn.at_t);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Davidson::new's contracts, or Davidson::nonsymmetric's"
        )]
        let ni = n as i32;
        let p = self
            .shift
            .as_mut()
            .expect("a shifted solve has the layout's shifted tenants");
        let mut h_p = self
            .h_shift
            .take()
            .expect("the shift's host end is home: no earlier read failed");
        for j in 0..k {
            for (to, &di) in h_p[n * j..n * (j + 1)].iter_mut().zip(&d[..n]) {
                let e = di - turn.lambda[j];
                *to = 1.0 / e.abs().max(floor).copysign(e);
            }
        }
        let up = gpu.stream().upload(&mut part_mut(p, 0, n * k), h_p)?;
        for j in 0..k {
            gpu.dgmm(
                LEFT,
                ni,
                1,
                &part(&self.t, n * j, n),
                ni,
                &part(&*p, n * j, n),
                &mut part_mut(&mut self.w, n * j, n),
                ni,
            )?;
        }
        self.corrections(gpu, turn)?;
        let read = gpu
            .stream()
            .download(h, &part(&self.scalars, 0, turn.at_l))?
            .join(up)?;
        let (h, h_p) = turn_read!(read)?;
        self.h_shift = Some(h_p);
        turn.t2.copy_from_slice(&h[at_t..at_t + k]);
        turn.read_gram(&h);
        Ok(h)
    }

    /// Step 3's new block: the unconverged corrections orthonormalized on
    /// the host into Z, kept in its host end for the next iteration's
    /// upload.
    ///
    /// When every open pair's correction lies in V, the residuals take
    /// their place ([`Self::project_residuals`]).
    pub(super) fn next_block(
        &mut self,
        gpu: &GpuResources,
        tolerance: f64,
        turn: &mut Turn,
        mut ends: Ends<'a>,
    ) -> Result<Ends<'a>> {
        let k = turn.k;
        let corrections = Directions {
            gram: &turn.gram,
            before: &turn.t2,
            residuals: &turn.norms,
            k,
        };
        (turn.candidates, turn.kept) = new_block(
            &corrections,
            tolerance,
            &mut turn.basis,
            &mut ends.z[..k * k],
        );
        turn.residual = turn.kept == 0;
        if turn.residual {
            ends.scalars = self.project_residuals(gpu, turn, ends.scalars)?;
            let residuals = Directions {
                gram: &turn.gram,
                before: &turn.r2,
                residuals: &turn.norms,
                k,
            };
            (turn.candidates, turn.kept) =
                new_block(&residuals, tolerance, &mut turn.basis, &mut ends.z[..k * k]);
        }
        Ok(ends)
    }

    /// The residuals projected off V twice and their Gram matrix read, in
    /// a turn of its own (the module doc's step 3).
    fn project_residuals(
        &mut self,
        gpu: &GpuResources,
        turn: &mut Turn,
        h: PinnedScratch<'a, f64>,
    ) -> Result<PinnedScratch<'a, f64>> {
        let (n, m, k, at_s) = (self.n, turn.m, turn.k, turn.at_s);
        let nk = n * k;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Davidson::new's contracts or Davidson::nonsymmetric's: each is at most the subspace"
        )]
        let (ni, ki, mi) = (n as i32, k as i32, m as i32);
        let v_m = part(&self.v, 0, n * m);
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
                &part(&self.t, 0, nk),
                ni,
                0.0,
                &mut part_mut(&mut self.projection, 0, m * k),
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
                &part(&self.projection, 0, m * k),
                mi,
                1.0,
                &mut part_mut(&mut self.t, 0, nk),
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
            &part(&self.t, 0, nk),
            ni,
            &part(&self.t, 0, nk),
            ni,
            0.0,
            &mut part_mut(&mut self.scalars, at_s, k * k),
            ki,
        )?;
        let read = gpu
            .stream()
            .download(h, &part(&self.scalars, 0, at_s + k * k))?;
        let h = turn_read!(read)?;
        turn.read_gram(&h);
        Ok(h)
    }

    /// The full subspace collapsed to X and AX.
    fn collapse(
        &mut self,
        gpu: &GpuResources,
        turn: &mut Turn,
        vectors: &impl DeviceSlice<f64>,
    ) -> Status {
        let nk = self.n * turn.k;
        gpu.stream()
            .copy_device(&mut part_mut(&mut self.v, 0, nk), &part(vectors, 0, nk))?;
        gpu.stream()
            .copy_device(&mut part_mut(&mut self.av, 0, nk), &part(&self.ax, 0, nk))?;
        turn.m = turn.k;
        Ok(())
    }

    /// The candidates' vectors gathered into T's first c columns, which
    /// the operator is applied to next.
    ///
    /// AX's first c then hold `A T` and V's next columns' products are
    /// `(A T) Z`, with no operator between Z's upload and its read.
    pub(super) fn gather(&mut self, gpu: &GpuResources, turn: &Turn) -> Status {
        let n = self.n;
        for (p, &j) in turn.candidates.iter().enumerate() {
            if !turn.residual {
                gpu.stream().copy_device(
                    &mut part_mut(&mut self.t, n * p, n),
                    &part(&self.w, n * j, n),
                )?;
            } else if p != j {
                // p < j: the residual moves down into one already
                // moved or dropped.
                let (mut head, tail) = split_at_mut(&mut self.t, n * j);
                gpu.stream()
                    .copy_device(&mut part_mut(&mut head, n * p, n), &part(&tail, 0, n))?;
            }
        }
        Ok(())
    }
}

impl Turn {
    /// A solve's host state before its start, for a layout of `lk` pairs.
    pub(super) fn new(lk: usize, nonsymmetric: bool) -> Self {
        let square = || vec![0.0; lk * lk];
        let (ritz, transform) = match nonsymmetric {
            true => (square(), square()),
            false => (Vec::new(), Vec::new()),
        };
        Self {
            k: 0,
            m: 0,
            c: 0,
            b: 0,
            collapsed: 0,
            iterations: 0,
            open: 0,
            at_t: lk,
            at_s: 2 * lk,
            at_l: 2 * lk + lk * lk,
            at_y: 4 * lk + lk * lk,
            gram: square(),
            basis: square(),
            lambda: Vec::new(),
            eta: Vec::new(),
            r2: Vec::new(),
            t2: Vec::new(),
            norms: Vec::new(),
            ritz,
            transform,
            candidates: Vec::new(),
            kept: 0,
            residual: false,
        }
    }

    /// The per-pair copies sized to the block the start settled.
    fn pairs(&mut self) {
        let k = self.k;
        let pair = || vec![0.0; k];
        (self.lambda, self.eta) = (pair(), pair());
        (self.r2, self.t2, self.norms) = (pair(), pair(), pair());
    }

    /// S as the read brought it, the block's `k × k` of it.
    pub(super) fn read_gram(&mut self, h: &[f64]) {
        let (k, at_s) = (self.k, self.at_s);
        for q in 0..k {
            self.gram[k * q..k * (q + 1)].copy_from_slice(&h[at_s + k * q..at_s + k * (q + 1)]);
        }
    }

    /// The reported pairs' values and residual norms to the caller, and
    /// the count of those still open.
    ///
    /// A NaN residual is not at or below the tolerance: its pair stays
    /// unconverged, and stagnates.
    pub(super) fn report(
        &mut self,
        problem: &Problem<'_>,
        values: &mut [f64],
        residuals: &mut [f64],
    ) {
        residuals.copy_from_slice(&self.norms[..problem.want]);
        values.copy_from_slice(&self.lambda[..problem.want]);
        self.open = residuals
            .iter()
            .filter(|&&r| r > problem.tolerance || r.is_nan())
            .count();
    }

    /// The error of a solve whose iterations ran out.
    pub(super) fn exhausted(&self, problem: &Problem<'_>, residuals: &[f64]) -> Error {
        let largest = residuals.iter().fold(0.0_f64, |l, &r| l.max(r));
        let Problem {
            step,
            tolerance,
            max_iterations,
            want,
            ..
        } = *problem;
        Error::max_iterations_exceeded(format!(
            "{step}: {} of {want} eigenpairs above the tolerance {tolerance:.1e} after \
             {max_iterations} iterations, the largest |r| {largest:.3e}",
            self.open
        ))
    }

    /// The error of a solve with neither a correction nor a residual
    /// outside its subspace.
    pub(super) fn stagnated(&self, problem: &Problem<'_>) -> Error {
        Error::numerical(format!(
            "{}: the Davidson stagnated at iteration {}: {} of {} eigenpairs above the tolerance \
             {:.1e} and neither a correction nor a residual outside the subspace",
            problem.step, self.iterations, self.open, self.k, problem.tolerance
        ))
    }
}

impl Eigensolver<'_> {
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
