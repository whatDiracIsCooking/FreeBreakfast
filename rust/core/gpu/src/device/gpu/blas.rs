//! [`GpuResources`]' checked BLAS calls: each holds its operands against
//! the call's own extents before it enqueues, and `gemm_raw`, the gemm
//! over pointers the recipes' blocked drivers call.

use fb_core::error_handling::Status;
use wwr_sys::{wwr_blas_fill_mode, wwr_blas_operation, wwr_blas_side_mode};

use crate::device::gpu::{GpuResources, OP_N, blas_status, check_matrix, extent, order};
use crate::device::slice::{DeviceSlice, DeviceSliceMut};

/// The rows and columns an operand of `op` is stored as, `op(X)` being
/// `rows × cols`: as they are under `WWR_BLAS_OP_N`, swapped under a transpose.
fn stored(op: wwr_blas_operation, rows: i32, cols: i32) -> (i32, i32) {
    if op == OP_N {
        (rows, cols)
    } else {
        (cols, rows)
    }
}

/// Panic unless `batch` operands of [`check_matrix`]'s shape, the `i`-th
/// `i · stride` elements past the first, fit `len` elements; `stride` is
/// non-negative, and at least one operand's extent when `apart`, an operand
/// the call writes.
#[allow(
    clippy::too_many_arguments,
    reason = "one operand's shape and its batch"
)]
#[track_caller]
fn check_batch(
    routine: &str,
    name: &str,
    len: usize,
    rows: i32,
    cols: i32,
    ld: i32,
    stride: i64,
    batch: i32,
    apart: bool,
) {
    assert!(
        rows >= 0 && cols >= 0 && ld >= rows.max(1) && batch >= 0,
        "{routine}: {name} is {batch} × ({rows} × {cols}) at leading dimension {ld}, which is no batch"
    );
    let one = extent(rows, cols, ld);
    if batch == 0 || one == 0 {
        return;
    }
    let stride_ok = stride >= 0 && (!apart || stride as u64 >= one);
    assert!(
        stride_ok,
        "{routine}: {name}'s stride {stride} is negative or, for an operand written, under \
         one operand's {one} elements"
    );
    let need = (batch as u64 - 1)
        .checked_mul(stride as u64)
        .and_then(|s| s.checked_add(one));
    assert!(
        need.is_some_and(|need| need <= len as u64),
        "{routine}: {name} is {batch} operands at stride {stride}, {need:?} elements, but its \
         slice holds {len}"
    );
}

impl GpuResources {
    /// `C = alpha op_a(A) op_b(B) + beta C`, column-major, `op_a(A)` m × k,
    /// `op_b(B)` k × n, C m × n, each at its leading dimension; A is stored
    /// m × k under `WWR_BLAS_OP_N` and k × m transposed, B likewise. With
    /// `beta` zero, C need not be initialised.
    ///
    /// # Errors
    /// The library's refusal.
    ///
    /// # Panics
    /// If an operand is no matrix (a negative dimension, or a leading
    /// dimension under its rows or 1) or its slice is shorter than its
    /// extent, naming it; before anything is enqueued.
    #[allow(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    pub fn gemm(
        &mut self,
        op_a: wwr_blas_operation,
        op_b: wwr_blas_operation,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: &impl DeviceSlice<f64>,
        lda: i32,
        b: &impl DeviceSlice<f64>,
        ldb: i32,
        beta: f64,
        c: &mut impl DeviceSliceMut<f64>,
        ldc: i32,
    ) -> Status {
        let (ra, ca) = stored(op_a, m, k);
        let (rb, cb) = stored(op_b, k, n);
        check_matrix("gemm", "A", a.len(), ra, ca, lda);
        check_matrix("gemm", "B", b.len(), rb, cb, ldb);
        check_matrix("gemm", "C", c.len(), m, n, ldc);
        let c = c.as_mut_ptr();
        // SAFETY: each operand covers its extent, checked above, and stays
        // so until the enqueued work finishes (the slices' promise); C is
        // its memory's only user, so apart from A and B.
        unsafe {
            self.gemm_raw(
                op_a,
                op_b,
                m,
                n,
                k,
                alpha,
                a.as_ptr(),
                lda,
                b.as_ptr(),
                ldb,
                beta,
                c,
                ldc,
            )
        }
    }

    /// [`Self::gemm`] over pointers, for the recipes' blocks of one matrix.
    ///
    /// # Safety
    /// Each pointer is device memory of this GPU covering its operand at
    /// its leading dimension until the work enqueued here finishes, and no
    /// element of C is an element of A or B.
    #[allow(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    pub(super) unsafe fn gemm_raw(
        &mut self,
        op_a: wwr_blas_operation,
        op_b: wwr_blas_operation,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    ) -> Status {
        let _current = self.current();
        // SAFETY: the caller's; the handle is live and on the stream, the
        // scalars host values in its default pointer mode.
        blas_status("gemm", unsafe {
            wwr_sys::wwr_blas_dgemm(
                self.blas, op_a, op_b, m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc,
            )
        })
    }

    /// `batch` gemms at fixed strides: `C_i = alpha op_a(A_i) op_b(B_i) +
    /// beta C_i`, the `i`-th operand of each `i · stride` elements past its
    /// first, shaped as [`Self::gemm`]'s.
    ///
    /// # Errors
    /// The library's refusal.
    ///
    /// # Panics
    /// If an operand's batch is no batch (as [`Self::gemm`]'s, or a negative
    /// count), a stride is negative, C's is under one C, or a slice is
    /// shorter than its batch's extent, naming it; before anything is
    /// enqueued.
    #[allow(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    pub fn gemm_strided_batched(
        &mut self,
        op_a: wwr_blas_operation,
        op_b: wwr_blas_operation,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: &impl DeviceSlice<f64>,
        lda: i32,
        stride_a: i64,
        b: &impl DeviceSlice<f64>,
        ldb: i32,
        stride_b: i64,
        beta: f64,
        c: &mut impl DeviceSliceMut<f64>,
        ldc: i32,
        stride_c: i64,
        batch: i32,
    ) -> Status {
        let (ra, ca) = stored(op_a, m, k);
        let (rb, cb) = stored(op_b, k, n);
        let routine = "gemm_strided_batched";
        check_batch(routine, "A", a.len(), ra, ca, lda, stride_a, batch, false);
        check_batch(routine, "B", b.len(), rb, cb, ldb, stride_b, batch, false);
        check_batch(routine, "C", c.len(), m, n, ldc, stride_c, batch, true);
        let _current = self.current();
        let c = c.as_mut_ptr();
        // SAFETY: each batch covers its extent, checked above, the C
        // operands apart from one another by their stride, and stays so
        // until the enqueued work finishes; C is its memory's only user.
        blas_status(routine, unsafe {
            wwr_sys::wwr_blas_dgemm_strided_batched(
                self.blas,
                op_a,
                op_b,
                m,
                n,
                k,
                &alpha,
                a.as_ptr(),
                lda,
                stride_a,
                b.as_ptr(),
                ldb,
                stride_b,
                &beta,
                c,
                ldc,
                stride_c,
                batch,
            )
        })
    }

    /// `y = alpha op(A) x + beta y`, A m × n at `lda`, `x` and `y`
    /// contiguous: n and m long under `WWR_BLAS_OP_N`, m and n transposed.
    ///
    /// # Errors
    /// The library's refusal.
    ///
    /// # Panics
    /// If an operand is no matrix or its slice is shorter than its extent,
    /// naming it; before anything is enqueued.
    #[allow(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    pub fn gemv(
        &mut self,
        op: wwr_blas_operation,
        m: i32,
        n: i32,
        alpha: f64,
        a: &impl DeviceSlice<f64>,
        lda: i32,
        x: &impl DeviceSlice<f64>,
        beta: f64,
        y: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let (nx, ny) = if op == OP_N { (n, m) } else { (m, n) };
        check_matrix("gemv", "A", a.len(), m, n, lda);
        check_matrix("gemv", "x", x.len(), nx, 1, nx.max(1));
        check_matrix("gemv", "y", y.len(), ny, 1, ny.max(1));
        let _current = self.current();
        let y = y.as_mut_ptr();
        // SAFETY: as `gemm`'s, the vectors at stride 1.
        blas_status("gemv", unsafe {
            wwr_sys::wwr_blas_dgemv(
                self.blas,
                op,
                m,
                n,
                &alpha,
                a.as_ptr(),
                lda,
                x.as_ptr(),
                1,
                &beta,
                y,
                1,
            )
        })
    }

    /// `C = alpha op_a(A) + beta op_b(B)`, C m × n at `ldc`; A is stored
    /// m × n under `WWR_BLAS_OP_N` and n × m transposed, B likewise.
    ///
    /// # Errors
    /// The library's refusal.
    ///
    /// # Panics
    /// If an operand is no matrix or its slice is shorter than its extent,
    /// naming it; before anything is enqueued.
    #[allow(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    pub fn geam(
        &mut self,
        op_a: wwr_blas_operation,
        op_b: wwr_blas_operation,
        m: i32,
        n: i32,
        alpha: f64,
        a: &impl DeviceSlice<f64>,
        lda: i32,
        beta: f64,
        b: &impl DeviceSlice<f64>,
        ldb: i32,
        c: &mut impl DeviceSliceMut<f64>,
        ldc: i32,
    ) -> Status {
        let (ra, ca) = stored(op_a, m, n);
        let (rb, cb) = stored(op_b, m, n);
        check_matrix("geam", "A", a.len(), ra, ca, lda);
        check_matrix("geam", "B", b.len(), rb, cb, ldb);
        check_matrix("geam", "C", c.len(), m, n, ldc);
        let _current = self.current();
        let c = c.as_mut_ptr();
        // SAFETY: as `gemm`'s.
        blas_status("geam", unsafe {
            wwr_sys::wwr_blas_dgeam(
                self.blas,
                op_a,
                op_b,
                m,
                n,
                &alpha,
                a.as_ptr(),
                lda,
                &beta,
                b.as_ptr(),
                ldb,
                c,
                ldc,
            )
        })
    }

    /// `C = diag(x) A` (`side` `WWR_BLAS_SIDE_LEFT`) or `C = A diag(x)`
    /// (`_RIGHT`), A and C m × n at their leading dimensions, `x`
    /// contiguous, m or n long.
    ///
    /// # Errors
    /// The library's refusal.
    ///
    /// # Panics
    /// If an operand is no matrix or its slice is shorter than its extent,
    /// naming it; before anything is enqueued.
    #[allow(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    pub fn dgmm(
        &mut self,
        side: wwr_blas_side_mode,
        m: i32,
        n: i32,
        a: &impl DeviceSlice<f64>,
        lda: i32,
        x: &impl DeviceSlice<f64>,
        c: &mut impl DeviceSliceMut<f64>,
        ldc: i32,
    ) -> Status {
        let nx = order(side, m, n);
        check_matrix("dgmm", "A", a.len(), m, n, lda);
        check_matrix("dgmm", "x", x.len(), nx, 1, nx.max(1));
        check_matrix("dgmm", "C", c.len(), m, n, ldc);
        let _current = self.current();
        let c = c.as_mut_ptr();
        // SAFETY: as `gemm`'s, `x` at stride 1.
        blas_status("dgmm", unsafe {
            wwr_sys::wwr_blas_ddgmm(
                self.blas,
                side,
                m,
                n,
                a.as_ptr(),
                lda,
                x.as_ptr(),
                1,
                c,
                ldc,
            )
        })
    }

    /// `C = alpha op(A) op(A)ᵀ + beta C` in C's `fill` triangle, C n × n
    /// at `ldc`; A is stored n × k under `WWR_BLAS_OP_N` and k × n
    /// transposed. The other triangle of C is left as it was.
    ///
    /// # Errors
    /// The library's refusal.
    ///
    /// # Panics
    /// If an operand is no matrix or its slice is shorter than its extent,
    /// naming it; before anything is enqueued.
    #[allow(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    pub fn syrk(
        &mut self,
        fill: wwr_blas_fill_mode,
        op: wwr_blas_operation,
        n: i32,
        k: i32,
        alpha: f64,
        a: &impl DeviceSlice<f64>,
        lda: i32,
        beta: f64,
        c: &mut impl DeviceSliceMut<f64>,
        ldc: i32,
    ) -> Status {
        let (ra, ca) = if op == OP_N { (n, k) } else { (k, n) };
        check_matrix("syrk", "A", a.len(), ra, ca, lda);
        check_matrix("syrk", "C", c.len(), n, n, ldc);
        let _current = self.current();
        let c = c.as_mut_ptr();
        // SAFETY: as `gemm`'s.
        blas_status("syrk", unsafe {
            wwr_sys::wwr_blas_dsyrk(
                self.blas,
                fill,
                op,
                n,
                k,
                &alpha,
                a.as_ptr(),
                lda,
                &beta,
                c,
                ldc,
            )
        })
    }
}
