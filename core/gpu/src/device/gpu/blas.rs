//! [`GpuResources`]' checked BLAS calls: each holds its operands against
//! the call's own extents before it enqueues, and `gemm_raw`, the gemm
//! over pointers `fb-recipes`' blocked drivers call.

use fb_core::error_handling::Status;
use wwr_sys::{wwr_blas_fill_mode, wwr_blas_operation, wwr_blas_side_mode};

use crate::device::gpu::{GpuResources, OP_N, OP_T, blas_status, extent, order};
use crate::device::slice::{DeviceSlice, DeviceSliceMut, part, part_mut, write_address};

/// The element types the BLAS calls of [`GpuResources`] take: `f64`, the
/// library's `d` routines, and `f32`, its `s` ones.
///
/// The calls are [`GpuResources::gemm`], [`GpuResources::gemm_strided_batched`],
/// [`GpuResources::gemv`], [`GpuResources::symv`], [`GpuResources::symm`],
/// [`GpuResources::syrk`] and [`GpuResources::syr2k`]. Sealed: each is a
/// routine family of the library, and no other element has one.
pub trait Blas: sealed::Routines {}

mod sealed;

impl Blas for f64 {}
impl Blas for f32 {}

/// The rows and columns an operand of `op` is stored as, `op(X)` being
/// `rows × cols`: as they are under `WWR_BLAS_OP_N`, swapped under a transpose.
fn stored(op: wwr_blas_operation, rows: i32, cols: i32) -> (i32, i32) {
    if op == OP_N {
        (rows, cols)
    } else {
        (cols, rows)
    }
}

/// The output extent within which a gemm with a long inner dimension runs
/// as gemvs ([`by_columns`]): one 32 × 32 tile, the smallest macro tile
/// rocBLAS's fp64 solutions take, at most this many gemvs a call.
const ONE_TILE: i32 = 32;

/// The inner dimension from which [`by_columns`] takes a one-tile product:
/// past it the gfx1200's one-workgroup walk loses to gemv by over 50×,
/// and below it the product is short wherever it runs.
const LONG_K: i32 = 1024;

/// A gemm `C = alpha op_a(A) op_b(B) + beta C` whose C lies within
/// [`ONE_TILE`] and whose inner dimension is at least [`LONG_K`], with
/// `op_a(A)`'s columns and `op_b(B)`'s columns each contiguous: A's and B's
/// operations and leading dimensions as `n` gemvs `c_j = alpha Aᵀ b_j +
/// beta c_j` read them, or `None` for a product that stays one gemm.
///
/// rocBLAS's library solution for such a product is one workgroup that
/// walks the whole inner dimension alone (`GSU1`, no split of k): on the
/// gfx1200 a `1 × 1 × 31878` gemm takes 22 ms and a `1 × 1 × 24295041` one
/// 47 s, where gemv's transposed kernel, which reduces across the device,
/// takes 0.016 ms and 1.4 ms. A row of A one element apart (`m` 1,
/// `lda` 1) is the same memory as A's column, and a column of B transposed
/// at `ldb` 1 the same as B's.
fn by_columns(
    op_a: wwr_blas_operation,
    op_b: wwr_blas_operation,
    Extents { m, n, k }: Extents,
    lda: i32,
    ldb: i32,
) -> Option<(i32, i32)> {
    if !((1..=ONE_TILE).contains(&m) && (1..=ONE_TILE).contains(&n) && k >= LONG_K) {
        return None;
    }
    let lda = match op_a {
        _ if op_a == OP_T => lda,
        _ if m == 1 && lda == 1 => k,
        _ => return None,
    };
    let ldb = match op_b {
        _ if op_b == OP_N => ldb,
        _ if n == 1 && ldb == 1 => k,
        _ => return None,
    };
    Some((lda, ldb))
}

/// A product's extents: `op_a(A)` `m × k`, `op_b(B)` `k × n`, C `m × n`.
#[derive(Clone, Copy)]
struct Extents {
    m: i32,
    n: i32,
    k: i32,
}

/// The operands of a [`by_columns`] product, as [`GpuResources::columns`]
/// reads them: A stored `k × m` at `lda`, B `k × n` at `ldb`, and the two
/// scalars.
struct ByColumns<'a, T, A, B> {
    alpha: T,
    a: &'a A,
    lda: i32,
    b: &'a B,
    ldb: i32,
    beta: T,
}

/// A batch's strides: the elements between two operands of A, of B and
/// of C.
#[derive(Clone, Copy)]
struct Strides {
    a: i64,
    b: i64,
    c: i64,
}

/// One matrix of a batch's operand as it is stored,
/// [`GpuResources::check_matrix`]'s shape.
struct Stored {
    rows: i32,
    cols: i32,
    ld: i32,
}

/// The most columns of C one library gemm is given: past 2²¹ columns
/// (65,536 tiles of 32) rocBLAS's own fp64 solutions on the gfx1200 (ROCm
/// 7.2.4) compute every column beyond the 2²¹st wrong, with no error: a
/// `6 × 2200000 × 6` Dgemm misses 617,088 elements by up to 1.9, where
/// hipBLASLt's and cuBLAS's are right. Half that limit, a round
/// bound any card's grid holds.
const WIDE: i32 = 1 << 20;

/// Where column `j` of `op(X)`, `X` stored at `ld`, begins: column `j` of
/// X under `WWR_BLAS_OP_N`, its row `j` transposed.
fn column_at(op: wwr_blas_operation, j: i32, ld: i32) -> usize {
    #[expect(
        clippy::cast_sign_loss,
        reason = "the caller steps j up from 0, at a leading dimension its operand checks held to one or more"
    )]
    let (j, ld) = (j as usize, ld as usize);
    if op == OP_N { j * ld } else { j }
}

/// Panic unless `batch` operands of [`GpuResources::check_matrix`]'s shape, the `i`-th
/// `i · stride` elements past the first, fit `len` elements; `stride` is
/// non-negative, and at least one operand's extent when `apart`, an operand
/// the call writes.
#[track_caller]
fn check_batch(
    routine: &str,
    batch: i32,
    name: &str,
    len: usize,
    Stored { rows, cols, ld }: Stored,
    stride: i64,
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
    let stride_ok = stride >= 0 && (!apart || stride.unsigned_abs() >= one);
    assert!(
        stride_ok,
        "{routine}: {name}'s stride {stride} is negative or, for an operand written, under \
         one operand's {one} elements"
    );
    let need = (u64::from(batch.unsigned_abs()) - 1)
        .checked_mul(stride.unsigned_abs())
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
    /// `beta` zero, C need not be initialised. Every operand and scalar is
    /// one element type, `f64` or `f32` ([`Blas`]), as for the other
    /// generic calls here.
    ///
    /// A C within one 32 × 32 tile over an inner dimension of 1024 or more,
    /// with `op_a(A)`'s and `op_b(B)`'s columns contiguous (`op_a`
    /// transposed or A one row at `lda` 1, `op_b` plain or B one column at
    /// `ldb` 1), runs as one gemv a column of C, the dot products a gemv
    /// reduces across the device: the library's one-tile gemm walks k in
    /// one workgroup, over 1000× slower on the gfx1200. Its sums
    /// then lie in gemv's order, which moves C by roundoff alone. A C of
    /// more than 2²⁰ columns runs as gemms of 2²⁰ columns at most, each
    /// column's sums unchanged: past 2²¹ the gfx1200's library computes
    /// the columns wrong.
    ///
    /// # Errors
    /// The library's refusal.
    ///
    /// # Panics
    /// If an operand is no matrix (a negative dimension, or a leading
    /// dimension under its rows or 1), or its slice is shorter than its
    /// extent or on another device, naming it; before anything is enqueued.
    #[expect(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    pub fn gemm<T: Blas>(
        &self,
        op_a: wwr_blas_operation,
        op_b: wwr_blas_operation,
        m: i32,
        n: i32,
        k: i32,
        alpha: T,
        a: &impl DeviceSlice<T>,
        lda: i32,
        b: &impl DeviceSlice<T>,
        ldb: i32,
        beta: T,
        c: &mut impl DeviceSliceMut<T>,
        ldc: i32,
    ) -> Status {
        let (ra, ca) = stored(op_a, m, k);
        let (rb, cb) = stored(op_b, k, n);
        self.check_matrix("gemm", "A", a, ra, ca, lda);
        self.check_matrix("gemm", "B", b, rb, cb, ldb);
        self.check_matrix("gemm", "C", c, m, n, ldc);
        if n > WIDE && m > 0 && k > 0 {
            for j in (0..n).step_by(WIDE as usize) {
                let (bj, cj) = (column_at(op_b, j, ldb), column_at(OP_N, j, ldc));
                let b_j = part(b, bj, b.len() - bj);
                let mut c_j = part_mut(c, cj, c.len() - cj);
                let n_j = WIDE.min(n - j);
                self.gemm(
                    op_a, op_b, m, n_j, k, alpha, a, lda, &b_j, ldb, beta, &mut c_j, ldc,
                )?;
            }
            return Ok(());
        }
        let extents = Extents { m, n, k };
        if let Some((lda, ldb)) = by_columns(op_a, op_b, extents, lda, ldb) {
            let product = ByColumns {
                alpha,
                a,
                lda,
                b,
                ldb,
                beta,
            };
            return self.columns(extents, &product, c, ldc);
        }
        // SAFETY: each operand covers its extent, checked above.
        unsafe { self.library_gemm(op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) }
    }

    /// The `n` gemvs of a [`by_columns`] product, `c_j = alpha Aᵀ b_j +
    /// beta c_j`, A stored `k × m` at `lda` and B `k × n` at `ldb`, both
    /// as [`by_columns`] reads them, C `m × n` at `ldc`; its operands
    /// already held to their extents by the gemm that calls it.
    #[track_caller]
    fn columns<T: Blas>(
        &self,
        Extents { m, n, k }: Extents,
        product: &ByColumns<'_, T, impl DeviceSlice<T>, impl DeviceSlice<T>>,
        c: &mut impl DeviceSliceMut<T>,
        ldc: i32,
    ) -> Status {
        let &ByColumns {
            alpha,
            a,
            lda,
            b,
            ldb,
            beta,
        } = product;
        #[expect(
            clippy::cast_sign_loss,
            reason = "the caller's operand checks held each to zero or more"
        )]
        let (m_u, k_u, n_u, ldb_u, ldc_u) = (
            m as usize,
            k as usize,
            n as usize,
            ldb as usize,
            ldc as usize,
        );
        for j in 0..n_u {
            let b_j = part(b, j * ldb_u, k_u);
            let mut c_j = part_mut(c, j * ldc_u, m_u);
            self.gemv(OP_T, k, m, alpha, a, lda, &b_j, beta, &mut c_j)?;
        }
        Ok(())
    }

    /// A batch of [`by_columns`] products as their gemvs, operand `i` of
    /// A, B and C `i` of its strides in; each operand already held to its
    /// batch's extent by the call that hands it here.
    #[track_caller]
    fn batched_columns<T: Blas>(
        &self,
        extents: Extents,
        product: &ByColumns<'_, T, impl DeviceSlice<T>, impl DeviceSlice<T>>,
        strides: Strides,
        c: &mut impl DeviceSliceMut<T>,
        ldc: i32,
        batch: i32,
    ) -> Status {
        let (a, b) = (product.a, product.b);
        // Each operand i of each batch lies `i · stride` in, its extent
        // within the slice, checked by the caller.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "check_batch held each operand's reach within its slice"
        )]
        let (at, count) = (|i: usize, stride: i64| i * stride as usize, batch as usize);
        for i in 0..count {
            let a_i = part(a, at(i, strides.a), a.len() - at(i, strides.a));
            let b_i = part(b, at(i, strides.b), b.len() - at(i, strides.b));
            let rest = c.len() - at(i, strides.c);
            let mut c_i = part_mut(c, at(i, strides.c), rest);
            let one = ByColumns {
                alpha: product.alpha,
                a: &a_i,
                lda: product.lda,
                b: &b_i,
                ldb: product.ldb,
                beta: product.beta,
            };
            self.columns(extents, &one, &mut c_i, ldc)?;
        }
        Ok(())
    }

    /// The library's gemm, as [`Self::gemm`] takes it, with no rewrite.
    ///
    /// # Safety
    /// Each operand's slice covers its extent at its leading dimension, as
    /// [`GpuResources::check_matrix`] holds it.
    #[expect(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    unsafe fn library_gemm<T: Blas>(
        &self,
        op_a: wwr_blas_operation,
        op_b: wwr_blas_operation,
        m: i32,
        n: i32,
        k: i32,
        alpha: T,
        a: &impl DeviceSlice<T>,
        lda: i32,
        b: &impl DeviceSlice<T>,
        ldb: i32,
        beta: T,
        c: &mut impl DeviceSliceMut<T>,
        ldc: i32,
    ) -> Status {
        let _current = self.current();
        let c = write_address(c, self.stream());
        // SAFETY: each operand covers its extent, the caller's promise, and
        // stays so until the enqueued work finishes (the slices' promise); C
        // is its memory's only user, so apart from A and B. The handle is
        // live and on the stream, the scalars host values in its default
        // pointer mode.
        blas_status("gemm", || unsafe {
            T::GEMM(
                self.blas,
                op_a,
                op_b,
                m,
                n,
                k,
                &alpha,
                a.as_ptr().on(self.stream()),
                lda,
                b.as_ptr().on(self.stream()),
                ldb,
                &beta,
                c,
                ldc,
            )
        })
    }

    /// [`Self::gemm`] over pointers, for the blocks of one matrix a blocked
    /// driver of `fb-recipes` solves and updates (its `trsm`), which no two
    /// slices can name apart.
    ///
    /// # Errors
    /// The library's refusal.
    ///
    /// # Safety
    /// Each pointer is device memory of this GPU covering its operand at
    /// its leading dimension until the work enqueued here finishes, and no
    /// element of C is an element of A or B.
    #[expect(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    pub unsafe fn gemm_raw(
        &self,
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
        blas_status("gemm", || unsafe {
            wwr_sys::wwr_blas_dgemm(
                self.blas, op_a, op_b, m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc,
            )
        })
    }

    /// `batch` gemms at fixed strides: `C_i = alpha op_a(A_i) op_b(B_i) +
    /// beta C_i`, the `i`-th operand of each `i · stride` elements past its
    /// first, shaped as [`Self::gemm`]'s. A batch of [`Self::gemm`]'s
    /// one-tile products whose C columns number 32 or fewer in all runs as
    /// their gemvs, and a C of more than 2²⁰ columns by column blocks, as
    /// [`Self::gemm`]'s does. At `alpha` and `beta` both zero, a C whose
    /// batch lies in one contiguous run (`ldc` m, `stride_c` m n) is zeroed
    /// in one enqueue, A and B unread: the library zeroes it one batch
    /// matrix at a time, a host launch each.
    ///
    /// # Errors
    /// The library's refusal, or the zero's enqueue's.
    ///
    /// # Panics
    /// If an operand's batch is no batch (as [`Self::gemm`]'s, or a negative
    /// count), a stride is negative, C's is under one C, or a slice is
    /// shorter than its batch's extent or on another device, naming it;
    /// before anything is enqueued.
    #[expect(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    pub fn gemm_strided_batched<T: Blas>(
        &self,
        op_a: wwr_blas_operation,
        op_b: wwr_blas_operation,
        m: i32,
        n: i32,
        k: i32,
        alpha: T,
        a: &impl DeviceSlice<T>,
        lda: i32,
        stride_a: i64,
        b: &impl DeviceSlice<T>,
        ldb: i32,
        stride_b: i64,
        beta: T,
        c: &mut impl DeviceSliceMut<T>,
        ldc: i32,
        stride_c: i64,
        batch: i32,
    ) -> Status {
        let (ra, ca) = stored(op_a, m, k);
        let (rb, cb) = stored(op_b, k, n);
        let routine = "gemm_strided_batched";
        let shape = |rows, cols, ld| Stored { rows, cols, ld };
        self.check_device(routine, "A", a);
        self.check_device(routine, "B", b);
        self.check_device(routine, "C", c);
        for (name, len, stored, stride, apart) in [
            ("A", a.len(), shape(ra, ca, lda), stride_a, false),
            ("B", b.len(), shape(rb, cb, ldb), stride_b, false),
            ("C", c.len(), shape(m, n, ldc), stride_c, true),
        ] {
            check_batch(routine, batch, name, len, stored, stride, apart);
        }
        let zero = T::default();
        if alpha == zero && beta == zero && ldc == m && i64::from(m) * i64::from(n) == stride_c {
            // The batch's C is `batch · stride_c` elements from its first,
            // within the slice, checked above.
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "check_batch above held the batch's reach within c"
            )]
            let len = batch as usize * stride_c as usize;
            return self.stream().zero(&mut part_mut(c, 0, len));
        }
        if n > WIDE && m > 0 && k > 0 && batch > 0 {
            for j in (0..n).step_by(WIDE as usize) {
                let (bj, cj) = (column_at(op_b, j, ldb), column_at(OP_N, j, ldc));
                let b_j = part(b, bj, b.len() - bj);
                let mut c_j = part_mut(c, cj, c.len() - cj);
                self.gemm_strided_batched(
                    op_a,
                    op_b,
                    m,
                    WIDE.min(n - j),
                    k,
                    alpha,
                    a,
                    lda,
                    stride_a,
                    &b_j,
                    ldb,
                    stride_b,
                    beta,
                    &mut c_j,
                    ldc,
                    stride_c,
                    batch,
                )?;
            }
            return Ok(());
        }
        let extents = Extents { m, n, k };
        if let Some((lda, ldb)) = by_columns(op_a, op_b, extents, lda, ldb)
            .filter(|_| batch.checked_mul(n).is_some_and(|gemvs| gemvs <= ONE_TILE))
        {
            let product = ByColumns {
                alpha,
                a,
                lda,
                b,
                ldb,
                beta,
            };
            let strides = Strides {
                a: stride_a,
                b: stride_b,
                c: stride_c,
            };
            return self.batched_columns(extents, &product, strides, c, ldc, batch);
        }
        let _current = self.current();
        let c = write_address(c, self.stream());
        // SAFETY: each batch covers its extent, checked above, the C
        // operands apart from one another by their stride, and stays so
        // until the enqueued work finishes; C is its memory's only user.
        blas_status(routine, || unsafe {
            T::GEMM_STRIDED_BATCHED(
                self.blas,
                op_a,
                op_b,
                m,
                n,
                k,
                &alpha,
                a.as_ptr().on(self.stream()),
                lda,
                stride_a,
                b.as_ptr().on(self.stream()),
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
    /// If an operand is no matrix or its slice is shorter than its extent
    /// or on another device, naming it; before anything is enqueued.
    #[expect(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    pub fn gemv<T: Blas>(
        &self,
        op: wwr_blas_operation,
        m: i32,
        n: i32,
        alpha: T,
        a: &impl DeviceSlice<T>,
        lda: i32,
        x: &impl DeviceSlice<T>,
        beta: T,
        y: &mut impl DeviceSliceMut<T>,
    ) -> Status {
        let (nx, ny) = if op == OP_N { (n, m) } else { (m, n) };
        self.check_matrix("gemv", "A", a, m, n, lda);
        self.check_matrix("gemv", "x", x, nx, 1, nx.max(1));
        self.check_matrix("gemv", "y", y, ny, 1, ny.max(1));
        let _current = self.current();
        let y = write_address(y, self.stream());
        // SAFETY: as `gemm`'s, the vectors at stride 1.
        blas_status("gemv", || unsafe {
            T::GEMV(
                self.blas,
                op,
                m,
                n,
                &alpha,
                a.as_ptr().on(self.stream()),
                lda,
                x.as_ptr().on(self.stream()),
                1,
                &beta,
                y,
                1,
            )
        })
    }

    /// `y = alpha A x + beta y`, A symmetric n × n at `lda`, of which only
    /// its `fill` triangle and diagonal are read, so the other triangle may
    /// hold anything, NaN included; `x` and `y` contiguous, n long.
    ///
    /// # Errors
    /// The library's refusal.
    ///
    /// # Panics
    /// If an operand is no matrix or its slice is shorter than its extent
    /// or on another device, naming it; before anything is enqueued.
    #[expect(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    pub fn symv<T: Blas>(
        &self,
        fill: wwr_blas_fill_mode,
        n: i32,
        alpha: T,
        a: &impl DeviceSlice<T>,
        lda: i32,
        x: &impl DeviceSlice<T>,
        beta: T,
        y: &mut impl DeviceSliceMut<T>,
    ) -> Status {
        self.check_matrix("symv", "A", a, n, n, lda);
        self.check_matrix("symv", "x", x, n, 1, n.max(1));
        self.check_matrix("symv", "y", y, n, 1, n.max(1));
        let _current = self.current();
        let y = write_address(y, self.stream());
        // SAFETY: as `gemm`'s, the vectors at stride 1.
        blas_status("symv", || unsafe {
            T::SYMV(
                self.blas,
                fill,
                n,
                &alpha,
                a.as_ptr().on(self.stream()),
                lda,
                x.as_ptr().on(self.stream()),
                1,
                &beta,
                y,
                1,
            )
        })
    }

    /// `C = alpha A B + beta C` (`side` `WWR_BLAS_SIDE_LEFT`, A m × m) or
    /// `C = alpha B A + beta C` (`_RIGHT`, A n × n), A symmetric at `lda`,
    /// of which only its `fill` triangle and diagonal are read, as
    /// [`Self::symv`]'s; B and C m × n at their leading dimensions.
    ///
    /// # Errors
    /// The library's refusal.
    ///
    /// # Panics
    /// If an operand is no matrix or its slice is shorter than its extent
    /// or on another device, naming it; before anything is enqueued.
    #[expect(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    pub fn symm<T: Blas>(
        &self,
        side: wwr_blas_side_mode,
        fill: wwr_blas_fill_mode,
        m: i32,
        n: i32,
        alpha: T,
        a: &impl DeviceSlice<T>,
        lda: i32,
        b: &impl DeviceSlice<T>,
        ldb: i32,
        beta: T,
        c: &mut impl DeviceSliceMut<T>,
        ldc: i32,
    ) -> Status {
        let na = order(side, m, n);
        self.check_matrix("symm", "A", a, na, na, lda);
        self.check_matrix("symm", "B", b, m, n, ldb);
        self.check_matrix("symm", "C", c, m, n, ldc);
        let _current = self.current();
        let c = write_address(c, self.stream());
        // SAFETY: as `gemm`'s.
        blas_status("symm", || unsafe {
            T::SYMM(
                self.blas,
                side,
                fill,
                m,
                n,
                &alpha,
                a.as_ptr().on(self.stream()),
                lda,
                b.as_ptr().on(self.stream()),
                ldb,
                &beta,
                c,
                ldc,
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
    /// If an operand is no matrix or its slice is shorter than its extent
    /// or on another device, naming it; before anything is enqueued.
    #[expect(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    pub fn geam(
        &self,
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
        self.check_matrix("geam", "A", a, ra, ca, lda);
        self.check_matrix("geam", "B", b, rb, cb, ldb);
        self.check_matrix("geam", "C", c, m, n, ldc);
        let _current = self.current();
        let c = write_address(c, self.stream());
        // SAFETY: as `gemm`'s.
        blas_status("geam", || unsafe {
            wwr_sys::wwr_blas_dgeam(
                self.blas,
                op_a,
                op_b,
                m,
                n,
                &alpha,
                a.as_ptr().on(self.stream()),
                lda,
                &beta,
                b.as_ptr().on(self.stream()),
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
    /// If an operand is no matrix or its slice is shorter than its extent
    /// or on another device, naming it; before anything is enqueued.
    #[expect(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    pub fn dgmm(
        &self,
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
        self.check_matrix("dgmm", "A", a, m, n, lda);
        self.check_matrix("dgmm", "x", x, nx, 1, nx.max(1));
        self.check_matrix("dgmm", "C", c, m, n, ldc);
        let _current = self.current();
        let c = write_address(c, self.stream());
        // SAFETY: as `gemm`'s, `x` at stride 1.
        blas_status("dgmm", || unsafe {
            wwr_sys::wwr_blas_ddgmm(
                self.blas,
                side,
                m,
                n,
                a.as_ptr().on(self.stream()),
                lda,
                x.as_ptr().on(self.stream()),
                1,
                c,
                ldc,
            )
        })
    }

    /// `C = alpha op(A) op(A)ᵀ + beta C` in C's `fill` triangle, C n × n
    /// at `ldc`; A is stored n × k under `WWR_BLAS_OP_N` and k × n
    /// transposed. The other triangle of C is left as it was, but for an
    /// `f64` syrk under fp64 emulation ([`Self::emulate_fp64`]): the
    /// library emulates no syrk, so that one is the gemm `alpha op(A)
    /// op(A)ᵀ + beta C`, which writes the other triangle too and, with
    /// `beta` nonzero, reads it.
    ///
    /// # Errors
    /// The library's refusal.
    ///
    /// # Panics
    /// If an operand is no matrix or its slice is shorter than its extent
    /// or on another device, naming it; before anything is enqueued.
    #[expect(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    pub fn syrk<T: Blas>(
        &self,
        fill: wwr_blas_fill_mode,
        op: wwr_blas_operation,
        n: i32,
        k: i32,
        alpha: T,
        a: &impl DeviceSlice<T>,
        lda: i32,
        beta: T,
        c: &mut impl DeviceSliceMut<T>,
        ldc: i32,
    ) -> Status {
        let bits = self.fp64_emulation();
        if !(T::EMULABLE && bits > 0) {
            return self.native_syrk(fill, op, n, k, alpha, a, lda, beta, c, ldc);
        }
        let (ra, ca) = stored(op, n, k);
        self.check_matrix("syrk", "A", a, ra, ca, lda);
        self.check_matrix("syrk", "C", c, n, n, ldc);
        let op_b = if op == OP_N { OP_T } else { OP_N };
        // Emulated for this one call: the mode is the handle's, read at
        // enqueue, so switching it back at once leaves the call emulated.
        self.set_fp64_emulation(bits)?;
        // The library's gemm, never by_columns' gemvs, which it does not
        // emulate.
        // SAFETY: A and C cover their extents, checked above.
        let product =
            unsafe { self.library_gemm(op, op_b, n, n, k, alpha, a, lda, a, lda, beta, c, ldc) };
        self.set_fp64_emulation(0)?;
        product
    }

    /// [`Self::syrk`] by the library's own syrk whatever the handle's
    /// math mode, so C's other triangle is neither read nor written: the
    /// Cholesky's trailing update, whose strict upper triangle is not the
    /// caller's to lose.
    ///
    /// # Errors
    /// The library's refusal.
    #[expect(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    pub fn native_syrk<T: Blas>(
        &self,
        fill: wwr_blas_fill_mode,
        op: wwr_blas_operation,
        n: i32,
        k: i32,
        alpha: T,
        a: &impl DeviceSlice<T>,
        lda: i32,
        beta: T,
        c: &mut impl DeviceSliceMut<T>,
        ldc: i32,
    ) -> Status {
        let (ra, ca) = stored(op, n, k);
        self.check_matrix("syrk", "A", a, ra, ca, lda);
        self.check_matrix("syrk", "C", c, n, n, ldc);
        let _current = self.current();
        let c = write_address(c, self.stream());
        // SAFETY: as `gemm`'s.
        blas_status("syrk", || unsafe {
            T::SYRK(
                self.blas,
                fill,
                op,
                n,
                k,
                &alpha,
                a.as_ptr().on(self.stream()),
                lda,
                &beta,
                c,
                ldc,
            )
        })
    }

    /// `C = alpha (op(A) op(B)ᵀ + op(B) op(A)ᵀ) + beta C` in C's `fill`
    /// triangle, C n × n at `ldc`, the other triangle neither read nor
    /// written; A and B are each stored n × k under `WWR_BLAS_OP_N` and
    /// k × n transposed, at their leading dimensions. The library's own
    /// syr2k under any math mode: fp64 emulation reaches [`Self::syrk`]
    /// alone.
    ///
    /// # Errors
    /// The library's refusal.
    ///
    /// # Panics
    /// If an operand is no matrix or its slice is shorter than its extent
    /// or on another device, naming it; before anything is enqueued.
    #[expect(clippy::too_many_arguments, reason = "the BLAS signature")]
    #[track_caller]
    pub fn syr2k<T: Blas>(
        &self,
        fill: wwr_blas_fill_mode,
        op: wwr_blas_operation,
        n: i32,
        k: i32,
        alpha: T,
        a: &impl DeviceSlice<T>,
        lda: i32,
        b: &impl DeviceSlice<T>,
        ldb: i32,
        beta: T,
        c: &mut impl DeviceSliceMut<T>,
        ldc: i32,
    ) -> Status {
        let (rows, cols) = stored(op, n, k);
        self.check_matrix("syr2k", "A", a, rows, cols, lda);
        self.check_matrix("syr2k", "B", b, rows, cols, ldb);
        self.check_matrix("syr2k", "C", c, n, n, ldc);
        let _current = self.current();
        let c = write_address(c, self.stream());
        // SAFETY: as `gemm`'s.
        blas_status("syr2k", || unsafe {
            T::SYR2K(
                self.blas,
                fill,
                op,
                n,
                k,
                &alpha,
                a.as_ptr().on(self.stream()),
                lda,
                b.as_ptr().on(self.stream()),
                ldb,
                &beta,
                c,
                ldc,
            )
        })
    }
}
