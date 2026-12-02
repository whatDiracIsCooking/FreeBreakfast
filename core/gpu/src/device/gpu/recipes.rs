//! [`GpuResources`]' recipes, on the guard's one stream: the recipes
//! library's kernel launches (`inverse_sqrt`, `diis_solve`,
//! `mirror_triangle`, `cast`, `axpy`) and the tree's blocked `trsm` and Cholesky
//! drivers over its diagonal kernels and the BLAS. A new recipe lands here.

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le};
use fb_recipes_sys::{FB_TRSM_TILE, fb_cholesky_diagonal, fb_trsm_diagonal_f64};
use wwr_sys::{
    wwr_blas_diag_type, wwr_blas_fill_mode, wwr_blas_operation, wwr_blas_side_mode, wwr_half,
};

use crate::device::gpu::{CHOLESKY_TILE, GpuResources, OP_N, OP_T, check_matrix, extent, order};
use crate::device::launch_status;
use crate::device::slice::{DeviceSlice, DeviceSliceMut, part, part_mut, split_at_mut};

/// The precisions [`GpuResources::cast`] converts `Self` to: `f64` to and
/// from `f32` and [`wwr_half`], an IEEE half as its bits. Sealed: each
/// pair is a launch wrapper of the recipes library, and no other pair has
/// one.
pub trait Cast<To>: sealed::Launch<To> {}

mod sealed {
    use fb_recipes_sys::{fb_launch_status, wwr_stream};

    /// The wrapper that casts `Self` to `To`, and its name for a status.
    pub trait Launch<To>: Sized {
        const NAME: &'static str;
        const LAUNCH: unsafe extern "C" fn(
            wwr_stream,
            u32,
            *const Self,
            *mut To,
        ) -> fb_launch_status;
    }
}

macro_rules! cast {
    ($($from:ty => $to:ty: $launch:ident),* $(,)?) => {$(
        impl sealed::Launch<$to> for $from {
            const NAME: &'static str = stringify!($launch);
            const LAUNCH: unsafe extern "C" fn(
                fb_recipes_sys::wwr_stream,
                u32,
                *const $from,
                *mut $to,
            ) -> fb_recipes_sys::fb_launch_status = fb_recipes_sys::$launch;
        }
        impl Cast<$to> for $from {}
    )*};
}
cast!(
    f64 => f32: fb_cast_f64_f32,
    f32 => f64: fb_cast_f32_f64,
    f64 => wwr_half: fb_cast_f64_f16,
    wwr_half => f64: fb_cast_f16_f64,
);

impl GpuResources {
    /// Each element of `data` replaced by `1 / sqrt(x)` in place on the
    /// GPU's stream, or by 0 at or below `floor`: the recipes'
    /// `fb_inverse_sqrt` kernel, the floor tested before the root, so no
    /// Inf comes out and no NaN that was not one already. An empty `data`
    /// enqueues nothing.
    ///
    /// # Errors
    /// The launch's failure; a fault inside the kernel surfaces at the next
    /// sync.
    #[requires(le!(data.len(), u32::MAX as usize), "data's length fits the launch's u32")]
    #[track_caller]
    pub fn inverse_sqrt(&mut self, data: &mut impl DeviceSliceMut<f64>, floor: f64) -> Status {
        let _current = self.current();
        let count = data.len() as u32;
        let data = data.as_mut_ptr();
        // SAFETY: `data` is `count` doubles of device memory with no other
        // user until the work enqueued here finishes (DeviceSliceMut's
        // promise), on the guard's live stream; the floor's scale is null,
        // which the kernel reads as none.
        let status = unsafe {
            fb_recipes_sys::fb_inverse_sqrt(self.stream.raw(), count, data, floor, std::ptr::null())
        };
        launch_status("fb_inverse_sqrt", status)
    }

    /// Each element of `src` converted to `D` into the same place of `dst`
    /// on the GPU's stream: the recipes' `fb_cast_*` kernels, one thread an
    /// element. A widening is exact. A narrowing rounds once to nearest
    /// even, from the double itself for a half (rounding through `f32` to
    /// nearest twice would not), and a magnitude past the narrow type's
    /// range becomes an infinity; a NaN stays a NaN. An empty `src`
    /// enqueues nothing.
    ///
    /// Only the pairs [`Cast`] lists build:
    ///
    /// ```compile_fail,E0277
    /// use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, wwr_half};
    ///
    /// fn narrow(
    ///     gpu: &mut GpuResources,
    ///     src: &impl DeviceSlice<f32>,
    ///     dst: &mut impl DeviceSliceMut<wwr_half>,
    /// ) {
    ///     gpu.cast(src, dst).unwrap();
    /// }
    /// ```
    ///
    /// # Errors
    /// The launch's failure; a fault inside the kernel surfaces at the next
    /// sync.
    #[requires(eq!(src.len(), dst.len()), "src and dst are one length")]
    #[requires(le!(src.len(), u32::MAX as usize), "src's length fits the launch's u32")]
    #[track_caller]
    pub fn cast<S: Cast<D>, D>(
        &mut self,
        src: &impl DeviceSlice<S>,
        dst: &mut impl DeviceSliceMut<D>,
    ) -> Status {
        let _current = self.current();
        let count = src.len() as u32;
        let dst = dst.as_mut_ptr();
        // SAFETY: `src` and `dst` are `count` elements of device memory
        // each, by the contracts, `dst` with no other user, so apart from
        // `src`, until the work enqueued here finishes (DeviceSliceMut's
        // promise), on the guard's live stream; the wrapper is the one
        // `S::LAUNCH` names for these two element types.
        let status = unsafe { S::LAUNCH(self.stream.raw(), count, src.as_ptr(), dst) };
        launch_status(S::NAME, status)
    }

    /// `y ← alpha x + y` on the GPU's stream, `x` an `f32`: the recipes'
    /// `fb_axpy_f32_f64`, one thread an element, each `x[i]` widened to
    /// `f64`, which is exact, and folded in by one fused multiply-add, so
    /// each element is rounded once, the host's
    /// `alpha.mul_add(f64::from(x[i]), y[i])` bit for bit. An empty `x`
    /// enqueues nothing.
    ///
    /// # Errors
    /// The launch's failure; a fault inside the kernel surfaces at the next
    /// sync.
    #[requires(eq!(x.len(), y.len()), "x and y are one length")]
    #[requires(le!(x.len(), u32::MAX as usize), "x's length fits the launch's u32")]
    #[track_caller]
    pub fn axpy(
        &mut self,
        alpha: f64,
        x: &impl DeviceSlice<f32>,
        y: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let _current = self.current();
        let count = x.len() as u32;
        let y = y.as_mut_ptr();
        // SAFETY: `x` and `y` are `count` elements of device memory each, by
        // the contracts, `y` with no other user, so apart from `x`, until
        // the work enqueued here finishes (DeviceSliceMut's promise), on the
        // guard's live stream.
        let status = unsafe {
            fb_recipes_sys::fb_axpy_f32_f64(self.stream.raw(), count, alpha, x.as_ptr(), y)
        };
        launch_status("fb_axpy_f32_f64", status)
    }

    /// The `m` DIIS extrapolation coefficients into `coeff` on the GPU's
    /// stream: the recipes' `fb_diis_solve`, one block solving the bordered
    /// system
    ///
    /// ```text
    /// [ <e_i|e_j>  -1 ] [ c ]   [ 0  ]
    /// [   -1^T      0 ] [ l ] = [ -1 ]
    /// ```
    ///
    /// over the residual Gram `gram` at leading dimension `ld`, of which
    /// the upper triangle of the first `m` columns is read. A pivot below
    /// `1e-14` makes the subspace singular: `coeff` is then the unit
    /// selector at `newest` and `singular[0]` 1; otherwise 0, on the device.
    ///
    /// # Errors
    /// The launch's failure; the launcher's refusal (`m` of 0, `ld` under
    /// `m` or at the kernel's largest order, `newest` outside the subspace)
    /// as an error, before anything is read. A fault inside the kernel
    /// surfaces at the next sync.
    #[requires(le!(extent(m as i32, m as i32, ld as i32), gram.len() as u64), "gram holds the m × m Gram at ld")]
    #[requires(le!(m, coeff.len()), "coeff holds the m coefficients")]
    #[requires(le!(1, singular.len()), "singular holds the flag")]
    #[track_caller]
    pub fn diis_solve(
        &mut self,
        m: usize,
        ld: usize,
        newest: usize,
        gram: &impl DeviceSlice<f64>,
        coeff: &mut impl DeviceSliceMut<f64>,
        singular: &mut impl DeviceSliceMut<i32>,
    ) -> Status {
        // Past the system's largest order the launcher refuses before
        // reading anything; clamped so each fits the C ABI's i32, and so
        // the extent the contract checked is the one the kernel reads.
        let bound = fb_recipes_sys::FB_DIIS_SOLVE_MAX_DIM as usize;
        let (m, ld, newest) = (m.min(bound), ld.min(bound), newest.min(bound));
        let _current = self.current();
        let (coeff, singular) = (coeff.as_mut_ptr(), singular.as_mut_ptr());
        // SAFETY: the guard's stream is live; gram covers the m × m Gram at
        // ld, coeff m doubles and singular one flag, by the contracts, each
        // until the enqueued work finishes and the two written ones their
        // memory's only users (DeviceSliceMut's promise); m, ld and newest
        // are at most the bound, an i32, and the launcher refuses any the
        // kernel cannot take before it reads a pointer.
        let status = unsafe {
            fb_recipes_sys::fb_diis_solve(
                self.stream.raw(),
                m as i32,
                ld as i32,
                newest as i32,
                gram.as_ptr(),
                coeff,
                singular,
            )
        };
        launch_status("fb_diis_solve", status)
    }

    /// The strict triangle opposite `fill` of the column-major n × n block
    /// of `a` at `lda` overwritten with the transpose of `fill`'s, in place
    /// on the GPU's stream: the recipes' `fb_mirror_triangle`, what fills
    /// the other half of a [`Self::syrk`]'s result, whose `fill` passes
    /// straight through. The `fill` triangle and the diagonal are not
    /// written and no value of the other triangle is read, so it may hold
    /// anything, NaN included; the result is exactly symmetric. An `n` of
    /// 0 enqueues nothing.
    ///
    /// # Errors
    /// The launch's failure; a fault inside the kernel surfaces at the next
    /// sync.
    ///
    /// # Panics
    /// If `a` is no n × n matrix at `lda` or its slice is shorter than
    /// that, before anything is enqueued.
    #[track_caller]
    pub fn mirror_triangle(
        &mut self,
        fill: wwr_blas_fill_mode,
        n: i32,
        a: &mut impl DeviceSliceMut<f64>,
        lda: i32,
    ) -> Status {
        check_matrix("mirror_triangle", "A", a.len(), n, n, lda);
        let from_lower = fill == wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER;
        let _current = self.current();
        let a = a.as_mut_ptr();
        // SAFETY: the guard's stream is live; `a` holds the n × n block at
        // lda, checked above, with no other user until the enqueued work
        // finishes (DeviceSliceMut's promise).
        let status =
            unsafe { fb_recipes_sys::fb_mirror_triangle(self.stream.raw(), from_lower, n, a, lda) };
        launch_status("fb_mirror_triangle", status)
    }

    /// BLAS's triangular solve on the GPU's stream, the tree's own and never
    /// the library's (`docs/gpu_layer.md`, "Layering"): `B ← alpha
    /// op(A)⁻¹ B` (`side` `WWR_BLAS_SIDE_LEFT`) or `B ← alpha B op(A)⁻¹`
    /// (`_RIGHT`), in place. B is m × n at `ldb`; A is triangular of order
    /// k, m on the left and n on the right, at `lda`, its `fill` triangle
    /// alone read, and its diagonal taken as 1 and not read under
    /// `WWR_BLAS_DIAG_UNIT`. With `alpha` zero B becomes zero and neither A
    /// nor B is read; a singular A is not detected, and gives Inf or NaN.
    ///
    /// Blocked, [`FB_TRSM_TILE`] rows of `op(A)` (on the right, of its
    /// transpose) at a time, from the top for a lower one and from the
    /// bottom for an upper one: each diagonal block by the recipes'
    /// shared-memory kernel, then one gemm that takes that block's solution
    /// out of the rows still to come, `alpha` applied once, by the first of
    /// each. Kernels and gemms land on the one stream the guard has, and
    /// take no memory beyond the handle workspace. The C++
    /// `cpp-final:src/recipes/trsm` is the reference design.
    ///
    /// The guard is the only way in: a stream of a step's own is no
    /// receiver.
    ///
    /// ```compile_fail,E0308
    /// use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, Stream};
    /// use wwr_sys::{
    ///     wwr_blas_diag_type, wwr_blas_fill_mode, wwr_blas_operation, wwr_blas_side_mode,
    /// };
    ///
    /// fn fit(
    ///     own: &mut Stream,
    ///     l: &impl DeviceSlice<f64>,
    ///     b: &mut impl DeviceSliceMut<f64>,
    ///     n: i32,
    /// ) {
    ///     GpuResources::trsm(
    ///         own,
    ///         wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT,
    ///         wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER,
    ///         wwr_blas_operation::WWR_BLAS_OP_N,
    ///         wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT,
    ///         n,
    ///         n,
    ///         1.0,
    ///         l,
    ///         n,
    ///         b,
    ///         n,
    ///     )
    ///     .unwrap();
    /// }
    /// ```
    ///
    /// # Errors
    /// The first launch's or gemm's failure; what was enqueued before it
    /// stays enqueued.
    #[allow(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[requires(le!(0, m) && le!(0, n), "m and n are not negative")]
    #[requires(
        le!(order(side, m, n).max(1), lda),
        "A's leading dimension is at least max(1, k)"
    )]
    #[requires(le!(m.max(1), ldb), "B's leading dimension is at least max(1, m)")]
    #[requires(
        le!(extent(order(side, m, n), order(side, m, n), lda), a.len() as u64),
        "a holds the k × k triangle at lda"
    )]
    #[requires(
        le!(extent(m, n, ldb), b.len() as u64),
        "b holds the m × n matrix at ldb"
    )]
    #[track_caller]
    pub fn trsm(
        &mut self,
        side: wwr_blas_side_mode,
        fill: wwr_blas_fill_mode,
        op: wwr_blas_operation,
        diag: wwr_blas_diag_type,
        m: i32,
        n: i32,
        alpha: f64,
        a: &impl DeviceSlice<f64>,
        lda: i32,
        b: &mut impl DeviceSliceMut<f64>,
        ldb: i32,
    ) -> Status {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let left = side == wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
        let trans = op != OP_N;
        let zero = alpha == 0.0;
        let lower_fill = fill == wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER;
        // Every case in one frame, M Y = alpha C: on the left M is op(A) and
        // C is B, on the right M is op(A)ᵀ and C is Bᵀ. op(A) is lower for
        // (lower, N) and (upper, T).
        let lower = if left {
            lower_fill != trans
        } else {
            lower_fill == trans
        };
        // M(p, q) is A(q, p) where M is op(A)ᵀ on the right or Aᵀ on the left.
        let a_trans = if left { trans } else { !trans };
        let unit = diag == wwr_blas_diag_type::WWR_BLAS_DIAG_UNIT;
        let a_op = if trans { OP_T } else { OP_N };
        // The contracts hold every count non-negative, so each is its own
        // usize.
        let (block, order, la, lb) = (
            FB_TRSM_TILE as usize,
            order(side, m, n) as usize,
            lda as usize,
            ldb as usize,
        );
        let ncols = if left { n } else { m };
        let blocks = order.div_ceil(block);
        let (pa, pb) = (a.as_ptr(), b.as_mut_ptr());
        for step in 0..blocks {
            let k0 = block * if lower { step } else { blocks - 1 - step };
            let jb = block.min(order - k0);
            // alpha is applied once per row of C: the first diagonal block
            // takes it, and the first gemm scales every other row by its
            // beta. alpha = 0 keeps s = 0 on every block, which zeroes it
            // unread.
            let first = step == 0;
            let scale = if first || zero { alpha } else { 1.0 };
            {
                let _current = self.current();
                // `wrapping_add`, as in `part`: the block at (k0, k0) of A
                // and row k0 of C (row k0 of B on the left, column k0 on the
                // right) are inside the extents the contracts checked.
                let (triangle, tile) = (
                    pa.wrapping_add(k0 + k0 * la),
                    pb.wrapping_add(if left { k0 } else { k0 * lb }),
                );
                // SAFETY: the kernel reads the jb × jb triangle at lda and
                // writes jb rows of C's ncols at ldb (transposed on the
                // right, where ldb >= m = ncols), all inside A's and B's
                // checked extents, which stay valid with B's only user this
                // call until the enqueued work finishes. jb is 1 to the tile;
                // ncols, lda and ldb are the caller's i32s.
                let status = unsafe {
                    fb_trsm_diagonal_f64(
                        self.stream.raw(),
                        jb as i32,
                        ncols,
                        scale,
                        triangle,
                        lda,
                        a_trans,
                        !lower,
                        unit,
                        tile,
                        ldb,
                        !left,
                    )
                };
                launch_status("fb_trsm_diagonal_f64", status)?;
            }
            // alpha = 0 zeroed this block without reading it, and zeroes the
            // rest block by block the same way: no gemm, which would read A.
            if zero {
                continue;
            }
            // The rows still to come: below the block for a lower M, above
            // it for an upper one.
            let r0 = if lower { k0 + jb } else { 0 };
            let rows = if lower { order - r0 } else { k0 };
            if rows == 0 {
                continue;
            }
            // M(rest, block) in A's storage. On the left it is
            // op(A)(rest, block): A at (rest, block) under N, at (block,
            // rest) transposed under T. On the right it is op(A)(block,
            // rest)ᵀ, so the gemm multiplies by op(A)(block, rest): A at
            // (block, rest) under N, at (rest, block) transposed under T.
            let off = pa.wrapping_add(if left != trans {
                r0 + k0 * la
            } else {
                k0 + r0 * la
            });
            let beta = if first { alpha } else { 1.0 };
            // Each count is at most k, an i32.
            let (jb, rows) = (jb as i32, rows as i32);
            let status = if left {
                // B(rest, :) = beta B(rest, :) - op(A)(rest, block) B(block, :)
                let (solved, rest) = (pb.wrapping_add(k0), pb.wrapping_add(r0));
                // SAFETY: A's block and B's two sets of rows are inside the
                // checked extents; the rows solved and the rows updated are
                // apart, rows of the same columns.
                unsafe {
                    self.gemm_raw(
                        a_op, OP_N, rows, n, jb, -1.0, off, lda, solved, ldb, beta, rest, ldb,
                    )
                }
            } else {
                // B(:, rest) = beta B(:, rest) - B(:, block) op(A)(block, rest)
                let (solved, rest) = (pb.wrapping_add(k0 * lb), pb.wrapping_add(r0 * lb));
                // SAFETY: as on the left, the two sets of B's columns apart.
                unsafe {
                    self.gemm_raw(
                        OP_N, a_op, m, rows, jb, -1.0, solved, ldb, off, lda, beta, rest, ldb,
                    )
                }
            };
            status?;
        }
        Ok(())
    }

    /// The C++ tree's blocked right-looking Cholesky (`cpp-final:src/recipes`) on
    /// the GPU's stream, in place of a vendor `potrf`: `A = L Lᵀ` in the
    /// lower triangle of the n × n `a` at leading dimension n, its strict
    /// upper triangle neither read nor written. Each diagonal tile by the
    /// recipes' kernel, which also writes it packed into `tile`
    /// ([`CHOLESKY_TILE`]² doubles of the caller's scratch), the panel below
    /// it by [`Self::trsm`] against that copy, the trailing matrix by
    /// the library's syrk, native under fp64 emulation too
    /// ([`Self::emulate_fp64`]). `flag` is zeroed here and then holds the 1-based
    /// leading minor that is not positive definite, or 0, on the device;
    /// past one, the factor is not meaningful.
    ///
    /// # Errors
    /// The first launch's or library call's failure; what was enqueued
    /// before it stays enqueued.
    #[requires(
        fits_i32!(n.checked_mul(n)) && le!(n * n, a.len()),
        "a holds the n × n matrix, n² within the calls' i32"
    )]
    #[requires(
        le!(CHOLESKY_TILE * CHOLESKY_TILE, tile.len()),
        "tile holds a whole tile"
    )]
    #[requires(le!(1, flag.len()), "flag holds the flag")]
    #[track_caller]
    pub fn cholesky(
        &mut self,
        n: usize,
        a: &mut impl DeviceSliceMut<f64>,
        tile: &mut impl DeviceSliceMut<f64>,
        flag: &mut impl DeviceSliceMut<i32>,
    ) -> Status {
        self.stream.zero(flag)?;
        // n² fits an i32, so every count and offset below does.
        let ni = n as i32;
        let span = |rows: usize, cols: usize| n * (cols - 1) + rows;
        for j in (0..n).step_by(CHOLESKY_TILE) {
            let jb = CHOLESKY_TILE.min(n - j);
            {
                let mut diagonal = part_mut(a, j * (n + 1), span(jb, jb));
                let _current = self.current();
                let (d, t, f) = (diagonal.as_mut_ptr(), tile.as_mut_ptr(), flag.as_mut_ptr());
                // SAFETY: `diagonal` is the jb × jb tile at (j, j) at lda n,
                // `tile` a whole tile and `flag` one int (the cut and the
                // contracts), each its memory's only user until the enqueued
                // work finishes, so the three are apart.
                let status = unsafe {
                    fb_cholesky_diagonal(self.stream.raw(), jb as i32, j as i32, d, ni, t, f)
                };
                launch_status("fb_cholesky_diagonal", status)?;
            }
            let rest = n - j - jb;
            if rest == 0 {
                break;
            }
            // Columns [0, j + jb) hold the panel, rows [j + jb, n) of
            // columns [j, j + jb); the rest hold the trailing matrix.
            let (mut head, mut tail) = split_at_mut(a, (j + jb) * n);
            let mut panel = part_mut(&mut head, j * n + j + jb, span(rest, jb));
            let mut trailing = part_mut(&mut tail, j + jb, span(rest, rest));
            let l11 = part(tile, 0, jb * jb);
            let (jbi, resti) = (jb as i32, rest as i32);
            // The panel: X L11ᵀ = A21.
            self.trsm(
                wwr_blas_side_mode::WWR_BLAS_SIDE_RIGHT,
                wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER,
                OP_T,
                wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT,
                resti,
                jbi,
                1.0,
                &l11,
                jbi,
                &mut panel,
                ni,
            )?;
            // The trailing matrix: A22 -= L21 L21ᵀ, its lower triangle,
            // by the library's syrk even under fp64 emulation, so the
            // strict upper triangle stays unread and unwritten.
            self.native_syrk(
                wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER,
                OP_N,
                resti,
                jbi,
                -1.0,
                &panel,
                ni,
                1.0,
                &mut trailing,
                ni,
            )?;
        }
        Ok(())
    }
}
