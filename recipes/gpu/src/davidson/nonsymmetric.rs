//! The nonsymmetric multi-root Davidson: [`Davidson::nonsymmetric`]'s
//! layout and [`Eigensolver::solve_nonsymmetric`], the lowest k real
//! eigenvalues of an operator known only as the caller's product, by right
//! vectors (the left problem is the caller passing the transpose's
//! product). EOM-CCSD's solver (`docs/eom_ccsd.md`, "The solver").
//!
//! It shares the symmetric solve's [`Start`], [`Preconditioner`] and device
//! layout, V and AV on gpu0 within the caller's lease, and its turn: one
//! iteration
//!
//! 1. appends the new block (after the collapse's transform, when the last
//!    iteration collapsed), forms `G = Vᵀ A V` and hands it to
//!    [`hessenberg_qr`] on gpu0, whose k eigenpairs of least real part,
//!    real parts ascending, a complex pair `θ ± iη` adjacent as its
//!    eigenvector's real and imaginary parts `u` and `v`, are the iteration's
//!    selection. G never comes down;
//! 2. forms the Ritz vectors `X = V Y`, `AX = AV Y` and the residuals
//!    `R = AX − V (G Y)`, which is `AX − X diag(θ)` for a real pair and the
//!    pair's own `A u − θ u + η v`, `A v − θ v − η u` for a complex one,
//!    with no θ on the device; their norms, the corrections and their Gram
//!    matrix S as the symmetric solve forms them, and the Ritz vectors' Gram
//!    matrix `XᵀX = YᵀY`; reads, in the turn's one host read, the norms, S,
//!    the k Ritz values' real and imaginary parts, `YᵀY` and the kernel's
//!    flag (a [`Preconditioner::Shifted`] solve's corrections in a turn of
//!    their own after it, at the real parts, as the symmetric solve's);
//! 3. orthonormalizes the corrections on the host into Z as the symmetric
//!    solve does. When the subspace is full it collapses to X, which,
//!    unlike a symmetric operator's, is not orthonormal: V's and AV's
//!    first columns take X and AX, and the next iteration's upload carries,
//!    after Z, the transform C orthonormalizing them, from `YᵀY` as a new
//!    block's from S, which V and AV take before the new block is appended.
//!    The corrections were projected off a V that held X, so `[X C, T Z]`
//!    is orthonormal.
//!
//! No `m²` object comes down and no coefficients of V go up. Its order cap
//! is the kernel's, [`FB_HESSENBERG_QR_MAX_ORDER`], refused at the layout:
//! there is no host solver and no vendor path, since neither backend has a
//! portable `geev`.

use contracts::requires;
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::{Layout, PinnedScratch};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, Pending, part, part_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use super::{
    Davidson, Directions, Eigensolver, Ends, GPU0, OP_N, OP_T, Preconditioner, Problem, Start,
    Turn, new_block,
};
use crate::pcg::dots;
use crate::{
    FB_DEVICE_ALIGNMENT, FB_HESSENBERG_QR_MAX_ORDER, hessenberg_qr, hessenberg_qr_workspace_bytes,
};

/// A selected pair's imaginary part, relative to its real part, above
/// which a converged solve is a status: the pair is complex.
const REAL: f64 = 1e-10;

impl Davidson {
    /// The nonsymmetric solve's tenants ([`Eigensolver::solve_nonsymmetric`]),
    /// after what `device` and `pinned` already hold: [`Davidson::new`]'s V,
    /// AV, X's products, the residuals, the corrections, the projection's
    /// coefficients (also `G Y`), G and the 1.0; the eigenvectors, `subspace
    /// × k`; the scalars (the norms, S, the Ritz values' real and imaginary
    /// parts and `YᵀY`); Z and the collapse's transform, `2 k²`;
    /// [`hessenberg_qr`]'s workspace, [`hessenberg_qr_workspace_bytes`] at
    /// the subspace and [`FB_DEVICE_ALIGNMENT`] more, which the solve aligns
    /// it by, its flag and the flag's pinned end; pinned, the scalars', Z's
    /// and the 1.0's host ends. [`Davidson::shifted`] adds a shifted
    /// preconditioner's, as to the symmetric layout.
    ///
    /// # Errors
    /// `InvalidConfig` for a subspace past the kernel's order,
    /// [`FB_HESSENBERG_QR_MAX_ORDER`], naming it.
    #[requires(fits_i32!(n.checked_mul(subspace)), "the subspace's vectors fit a 32-bit index")]
    #[requires(
        le!(1, k) && le!(k, subspace) && le!(subspace, n),
        "a pair, a subspace that holds k, an operator that holds the subspace"
    )]
    pub fn nonsymmetric(
        device: &mut Layout,
        pinned: &mut Layout,
        n: usize,
        k: usize,
        subspace: usize,
    ) -> Result<Self> {
        let s = subspace;
        let cap = FB_HESSENBERG_QR_MAX_ORDER;
        let Some(order) = i32::try_from(s).ok().filter(|&order| order <= cap) else {
            return Err(Error::config(format!(
                "a nonsymmetric Davidson's subspace of {s} vectors passes its projected \
                 problem's device solver, of order at most FB_HESSENBERG_QR_MAX_ORDER = {cap}"
            )));
        };
        // The read: the norms, S, the Ritz values' two parts and YᵀY.
        let read = 4 * k + 2 * k * k;
        let (v, av) = (device.span(n * s), device.span(n * s));
        let (ax, w, t) = (device.span(n * k), device.span(n * k), device.span(n * k));
        let projection = device.span(s * k);
        let (g, y) = (device.span(s * s + s), device.span(s * k));
        let scalars = device.span(read);
        let (z, one) = (device.span(2 * k * k), device.span(1));
        let bytes = hessenberg_qr_workspace_bytes(order) + FB_DEVICE_ALIGNMENT;
        let work = device.span(bytes.div_ceil(size_of::<f64>()));
        let hessenberg = Some((work, device.span(1), pinned.span(1)));
        Ok(Self {
            n,
            k,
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
            vendor: None,
            hessenberg,
            shift: None,
            h_scalars: pinned.span(read.max(s * s + s)),
            h_z: pinned.span(2 * k * k),
            h_one: pinned.span(1),
        })
    }
}

impl<'a> Eigensolver<'a> {
    /// The lowest `values.len()` real eigenvalues of a nonsymmetric
    /// operator, by real part, and their right vectors: the eigenvalues
    /// into `values`, each pair's residual norm `‖A x − θ x‖` into
    /// `residuals`, the Ritz vectors into `vectors`, `n` each side by side,
    /// a real pair's of unit norm; and the iterations run. The start, the
    /// block, the operator and the preconditioner are
    /// [`Eigensolver::solve`]'s, and so are the
    /// corrections and the collapse but for the module doc's step 3. It
    /// stops when every reported residual is at or below `tolerance`. A
    /// converged eigenvalue is within about `‖r‖ ‖s‖ / |lᵀx|` of the
    /// operator's, `s` the left residual of the subspace's left Ritz vector
    /// and `l` the left eigenvector: of the residual's order times the
    /// eigenvalue's condition, and of its square where V holds the left
    /// vector as well as the right one.
    ///
    /// # Errors
    /// `Numerical`, naming `step`, when a reported pair has converged with
    /// an imaginary part above `1e-10 |θ|` (a complex pair, named with its
    /// parts), when [`hessenberg_qr`]'s flag is nonzero, when the solve
    /// stagnates or a start of vectors spans fewer directions than the
    /// pairs asked for (as [`Eigensolver::solve`]), or when a collapse
    /// leaves fewer than k directions; `MaxIterationsExceeded`, naming
    /// `step` and the largest residual, when a pair is still above the
    /// tolerance after `max_iterations` iterations; or the operator's, an
    /// enqueue's or a read's failure.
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
    #[debug_requires(self.hessenberg.is_some(), "the layout is Davidson::nonsymmetric's")]
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    pub fn solve_nonsymmetric<'p>(
        &mut self,
        held: &mut Held<'_>,
        step: &str,
        diagonal: impl Into<Preconditioner<'p>> + Copy,
        start: Start<'_>,
        (tolerance, max_iterations): (f64, usize),
        (values, residuals): (&mut [f64], &mut [f64]),
        vectors: &mut impl DeviceSliceMut<f64>,
        mut op: impl FnMut(&mut Held<'_>, &Part<'_, f64>, &mut PartMut<'_, f64>) -> Status,
    ) -> Result<usize> {
        let problem = Problem {
            step,
            diagonal: diagonal.into(),
            tolerance,
            max_iterations,
            below: f64::NEG_INFINITY,
            want: values.len(),
        };
        let mut ends = self.take_ends(true);
        let mut turn = Turn::new(self.k, true);
        // The 1.0 and the start, as the symmetric solve's.
        self.upload_one(&*held.gpu(GPU0))?;
        ends = self.start_block(held, &problem, start, &mut turn, ends, &mut op)?;
        loop {
            let gpu = &*held.gpu(GPU0);
            let Ends { scalars, z, info } = ends;
            let staged = self.solve_projected(gpu, &mut turn, z)?;
            self.ritz_pairs_nonsymmetric(gpu, &turn, problem.diagonal, vectors)?;
            ends = self.read_pairs_nonsymmetric(gpu, &problem, &mut turn, staged, scalars, info)?;
            turn.report(&problem, values, residuals);
            if turn.open == 0 {
                self.home(ends);
                return turn.real(&problem);
            }
            if turn.iterations == max_iterations {
                self.home(ends);
                return Err(turn.exhausted(&problem, residuals));
            }
            // 2'. The shifted preconditioner's corrections at the real
            // parts, in a turn of their own, as the symmetric solve's.
            if let Preconditioner::Shifted(d, floor) = problem.diagonal {
                ends.scalars = self.shifted_corrections(gpu, &mut turn, d, floor, ends.scalars)?;
            }
            // 3. The new block, as the symmetric solve's; YᵀY kept before
            // a residual turn reuses the read's host end.
            turn.read_ritz(&ends.scalars);
            ends = self.next_block(gpu, tolerance, &mut turn, ends)?;
            if turn.m + turn.kept > self.subspace {
                self.collapse_to_ritz(gpu, tolerance, &mut turn, &*vectors, &mut ends.z)?;
            }
            (turn.c, turn.b) = (turn.candidates.len(), turn.kept.min(self.subspace - turn.m));
            if turn.b == 0 {
                self.home(ends);
                return Err(turn.stagnated(&problem));
            }
            if turn.m + turn.b < turn.k {
                self.home(ends);
                return Err(turn.short(&problem));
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

    /// Step 1: Z (and C) up, V and AV collapsed by C, the new block
    /// appended, then `G = Vᵀ AV` and its k eigenpairs of least real part
    /// by the kernel, on gpu0; the upload, open.
    ///
    /// # Panics
    /// If the layout is not the nonsymmetric one (the solve's contract).
    fn solve_projected<'g>(
        &mut self,
        gpu: &'g GpuResources,
        turn: &mut Turn,
        h_z: PinnedScratch<'a, f64>,
    ) -> Result<Pending<'g, PinnedScratch<'a, f64>>> {
        let (n, k) = (self.n, turn.k);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Davidson::nonsymmetric's contracts: each is at most the subspace"
        )]
        let (ni, ki, mi) = (n as i32, k as i32, (turn.m + turn.b) as i32);
        let up = if turn.collapsed > 0 {
            k * k + k * turn.collapsed
        } else {
            turn.c * turn.b
        };
        let staged = gpu
            .stream()
            .upload(&mut part_mut(&mut self.z, 0, up), h_z)?;
        self.transform_collapsed(gpu, turn)?;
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
        let (work, flag) = self
            .hessenberg
            .as_mut()
            .expect("the layout is the nonsymmetric one: the contract");
        // The workspace aligned for the kernel: the layout gave it
        // FB_DEVICE_ALIGNMENT bytes more than the query at the subspace.
        let address = work.as_ptr().addr();
        let skip = (address.next_multiple_of(FB_DEVICE_ALIGNMENT) - address) / size_of::<f64>();
        let work = &mut part_mut(work, skip, work.len() - skip);
        hessenberg_qr(
            gpu,
            mi,
            &part(&self.g, 0, mm),
            mi,
            ki,
            &mut part_mut(&mut self.scalars, turn.at_l, 2 * k),
            &mut part_mut(&mut self.y, 0, m * k),
            mi,
            flag,
            work,
        )?;
        turn.iterations += 1;
        Ok(staged)
    }

    /// V and AV taken through the last collapse's transform C, if one
    /// waits after Z on the device.
    fn transform_collapsed(&mut self, gpu: &GpuResources, turn: &mut Turn) -> Status {
        let (n, k, collapsed) = (self.n, turn.k, turn.collapsed);
        if collapsed > 0 {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_possible_wrap,
                reason = "Davidson::nonsymmetric's contracts: each is at most the subspace"
            )]
            let (ni, ki, kc) = (n as i32, k as i32, collapsed as i32);
            let (nk, nc) = (n * k, n * collapsed);
            let c_dev = part(&self.z, k * k, k * collapsed);
            for to in [&mut self.v, &mut self.av] {
                gpu.gemm(
                    OP_N,
                    OP_N,
                    ni,
                    kc,
                    ki,
                    1.0,
                    &part(&*to, 0, nk),
                    ni,
                    &c_dev,
                    ki,
                    0.0,
                    &mut part_mut(&mut self.w, 0, nc),
                    ni,
                )?;
                gpu.stream()
                    .copy_device(&mut part_mut(to, 0, nc), &part(&self.w, 0, nc))?;
            }
            turn.collapsed = 0;
        }
        Ok(())
    }

    /// Step 2 before its read: `X = V Y`, `AX = AV Y`, the residuals
    /// `R = AX − V (G Y)` and their squared norms, `YᵀY`, and a fixed
    /// preconditioner's corrections.
    fn ritz_pairs_nonsymmetric(
        &mut self,
        gpu: &GpuResources,
        turn: &Turn,
        diagonal: Preconditioner<'_>,
        vectors: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (n, m, k) = (self.n, turn.m, turn.k);
        let (nk, mm) = (n * k, m * m);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Davidson::nonsymmetric's contracts: each is at most the subspace"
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
        gpu.gemm(
            OP_N,
            OP_N,
            mi,
            ki,
            mi,
            1.0,
            &part(&self.g, 0, mm),
            mi,
            &y_dev,
            mi,
            0.0,
            &mut part_mut(&mut self.projection, 0, m * k),
            mi,
        )?;
        gpu.stream()
            .copy_device(&mut part_mut(&mut self.t, 0, nk), &part(&self.ax, 0, nk))?;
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
        dots(
            gpu,
            n,
            k,
            (&self.t, &self.t),
            &mut part_mut(&mut self.scalars, 0, k),
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            ki,
            ki,
            mi,
            1.0,
            &y_dev,
            mi,
            &y_dev,
            mi,
            0.0,
            &mut part_mut(&mut self.scalars, turn.at_y, k * k),
            ki,
        )?;
        self.fixed_corrections(gpu, turn, diagonal)
    }

    /// Step 2's one read: the norms, S, the Ritz values' two parts and
    /// `YᵀY`, with the kernel's flag and Z's upload, and the host's copies
    /// of them.
    ///
    /// # Errors
    /// `Numerical` for a nonzero flag, the host ends home; an enqueue's or
    /// the read's failure.
    ///
    /// # Panics
    /// If the layout is not the nonsymmetric one (the solve's contract).
    fn read_pairs_nonsymmetric<'g>(
        &mut self,
        gpu: &'g GpuResources,
        problem: &Problem<'_>,
        turn: &mut Turn,
        staged: Pending<'g, PinnedScratch<'a, f64>>,
        h: PinnedScratch<'a, f64>,
        h_flag: Option<PinnedScratch<'a, i32>>,
    ) -> Result<Ends<'a>> {
        let (k, at_t, at_l) = (turn.k, turn.at_t, turn.at_l);
        let (_, flag) = self
            .hessenberg
            .as_ref()
            .expect("the layout is the nonsymmetric one: the contract");
        let h_flag = h_flag.expect("a nonsymmetric solve took the flag's host end");
        let read = gpu
            .stream()
            .download(h, &part(&self.scalars, 0, turn.at_y + k * k))?
            .join(staged)?;
        let flagged = gpu.stream().download(h_flag, &part(flag, 0, 1))?;
        let ((scalars, z), h_flag) = turn_read!(read.join(flagged)?)?;
        let unconverged = h_flag[0];
        let info = Some(h_flag);
        let ends = Ends { scalars, z, info };
        if unconverged != 0 {
            self.home(ends);
            return Err(Error::numerical(format!(
                "{}: the Davidson's hessenberg_qr of its projected problem, of order {}, at \
                 iteration {}: unconverged = {unconverged}",
                problem.step, turn.m, turn.iterations
            )));
        }
        let h = &ends.scalars;
        for j in 0..k {
            (turn.r2[j], turn.t2[j]) = (h[j], h[at_t + j]);
            (turn.lambda[j], turn.eta[j]) = (h[at_l + j], h[at_l + k + j]);
            turn.norms[j] = turn.r2[j].max(0.0).sqrt();
        }
        turn.read_gram(h);
        Ok(ends)
    }

    /// The full subspace collapsed to the Ritz vectors: V and AV take X
    /// and AX, and C, orthonormalizing X from `YᵀY`, waits in `h_z` after
    /// Z for the next iteration's upload.
    fn collapse_to_ritz(
        &mut self,
        gpu: &GpuResources,
        tolerance: f64,
        turn: &mut Turn,
        vectors: &impl DeviceSlice<f64>,
        h_z: &mut [f64],
    ) -> Status {
        let k = turn.k;
        let nk = self.n * k;
        gpu.stream()
            .copy_device(&mut part_mut(&mut self.v, 0, nk), &part(vectors, 0, nk))?;
        gpu.stream()
            .copy_device(&mut part_mut(&mut self.av, 0, nk), &part(&self.ax, 0, nk))?;
        let lengths: Vec<f64> = (0..k).map(|j| turn.ritz[j + k * j]).collect();
        let open = vec![f64::INFINITY; k];
        let ritz = Directions {
            gram: &turn.ritz,
            before: &lengths,
            residuals: &open,
            k,
        };
        let (columns, kc) = new_block(&ritz, tolerance, &mut turn.basis, &mut turn.transform);
        let to = &mut h_z[k * k..k * k + k * kc];
        to.fill(0.0);
        let cc = columns.len();
        for q in 0..kc {
            for (p, &j) in columns.iter().enumerate() {
                to[j + k * q] = turn.transform[p + cc * q];
            }
        }
        (turn.m, turn.collapsed) = (kc, kc);
        Ok(())
    }
}

impl Turn {
    /// `YᵀY` as the read brought it, kept for a collapse.
    fn read_ritz(&mut self, h: &[f64]) {
        let (k, at_y) = (self.k, self.at_y);
        for q in 0..k {
            self.ritz[k * q..k * (q + 1)].copy_from_slice(&h[at_y + k * q..at_y + k * (q + 1)]);
        }
    }

    /// A converged solve's iterations, or the error of a reported pair
    /// that converged complex.
    fn real(&self, problem: &Problem<'_>) -> Result<usize> {
        let (lambda, eta) = (&self.lambda, &self.eta);
        if let Some(j) = (0..problem.want).find(|&j| eta[j].abs() > REAL * lambda[j].abs()) {
            return Err(Error::numerical(format!(
                "{}: the Davidson's pair {j} converged complex, θ = {:.12e} {} {:.3e} i, at \
                 iteration {}",
                problem.step,
                lambda[j],
                if eta[j] < 0.0 { '−' } else { '+' },
                eta[j].abs(),
                self.iterations
            )));
        }
        Ok(self.iterations)
    }

    /// The error of a collapse that, with the new block, leaves fewer
    /// directions than the block's pairs.
    fn short(&self, problem: &Problem<'_>) -> Error {
        let (m, k, b) = (self.m, self.k, self.b);
        Error::numerical(format!(
            "{}: the Davidson's collapse at iteration {} kept {m} directions of its {k} Ritz \
             vectors, and the new block {b}: fewer than its {k} pairs",
            problem.step, self.iterations
        ))
    }
}
