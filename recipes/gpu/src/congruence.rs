//! The triple product `out = α op(L) A op(R) + β out` by two of the
//! guard's gemms through the caller's half-transformed scratch, `half = A
//! op(R)` first and then `op(L) half`: an AO matrix to the MOs (`Cᵀ X C`),
//! an MO one back (`C X Cᵀ`), and any rectangular or distinct pair of
//! factors, one matrix or a strided stack of them against one pair.
//!
//! Every operand is column-major at its rows as its leading dimension:
//! `op(L)` `m × p`, A `p × q`, `op(R)` `q × n`, `half` `p × n` and `out`
//! `m × n`, a factor stored `k × j` under `WWR_BLAS_OP_T` for its `j × k`.
//! The rounding of each entry is two gemms', about `(p + q) u` of
//! `|α| (|op(L)| |A| |op(R)|)_ij` (u the unit roundoff), in either
//! order of association; the half's order is fixed so its size is the
//! caller's to know, `p n` a matrix.

#![forbid(unsafe_code)]

use contracts::requires;
use fb_core::error_handling::{Error, Status};
use fb_core::fits_i32;
use fb_core_gpu::device::OP_N;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, wwr_blas_operation};

/// The leading dimension of a matrix of `rows` rows, the gemm's least.
fn ld(rows: i32) -> i32 {
    rows.max(1)
}

/// The leading dimension of a factor whose `op` is `rows × cols`.
fn stored(op: wwr_blas_operation, rows: i32, cols: i32) -> i32 {
    ld(if op == OP_N { rows } else { cols })
}

/// `out = α op(L) A op(R) + β out` for the `(m, p, q, n)` of the module's
/// shapes, through `half`'s first `p n`. With β zero, `out` need not be
/// initialised. Only enqueues.
///
/// # Errors
/// A gemm's refusal; the first gemm's work stays enqueued.
///
/// # Panics
/// If a slice is shorter than its operand, as [`GpuResources::gemm`]'s;
/// before anything is enqueued for that gemm.
#[expect(clippy::too_many_arguments, reason = "the triple product's operands")]
#[requires(
    fits_i32!(m) && fits_i32!(p) && fits_i32!(q) && fits_i32!(n),
    "each extent fits a 32-bit index"
)]
#[track_caller]
pub fn congruence(
    gpu: &GpuResources,
    (m, p, q, n): (usize, usize, usize, usize),
    (op_l, l): (wwr_blas_operation, &impl DeviceSlice<f64>),
    a: &impl DeviceSlice<f64>,
    (op_r, r): (wwr_blas_operation, &impl DeviceSlice<f64>),
    (alpha, beta): (f64, f64),
    half: &mut impl DeviceSliceMut<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "congruence's contract"
    )]
    let (mi, pi, qi, ni) = (m as i32, p as i32, q as i32, n as i32);
    let (ldl, ldr) = (stored(op_l, mi, pi), stored(op_r, qi, ni));
    let (ldp, ldm) = (ld(pi), ld(mi));
    gpu.gemm(OP_N, op_r, pi, ni, qi, 1.0, a, ldp, r, ldr, 0.0, half, ldp)?;
    gpu.gemm(
        op_l, OP_N, mi, ni, pi, alpha, l, ldl, &*half, ldp, beta, out, ldm,
    )
}

/// [`congruence`] of each of `batch` matrices `A_i` against the one pair
/// of factors.
///
/// `A_i` is the `i`-th,
/// `i · stride` elements past `a`'s first, and `out_i`, `m × n`, the `i`-th
/// of `out`'s stack at `m n` apart,
/// through `half`'s first `batch p n`. One strided-batched gemm takes
/// every half, and one gemm of `n · batch` columns every `out_i`.
///
/// # Errors
/// As [`congruence`]'s.
///
/// # Panics
/// If a slice is shorter than its operand's stack, as
/// [`GpuResources::gemm_strided_batched`]'s and [`GpuResources::gemm`]'s.
#[expect(clippy::too_many_arguments, reason = "the triple product's operands")]
#[requires(
    fits_i32!(m) && fits_i32!(p) && fits_i32!(q) && fits_i32!(n),
    "each extent fits a 32-bit index"
)]
#[requires(
    fits_i32!(batch) && fits_i32!(n.checked_mul(batch)),
    "the stack and its columns fit a 32-bit index"
)]
#[requires(fits_i32!(p.checked_mul(n)), "a half's stride fits")]
#[track_caller]
pub fn congruence_strided(
    gpu: &GpuResources,
    (m, p, q, n): (usize, usize, usize, usize),
    (op_l, l): (wwr_blas_operation, &impl DeviceSlice<f64>),
    (a, stride, batch): (&impl DeviceSlice<f64>, usize, usize),
    (op_r, r): (wwr_blas_operation, &impl DeviceSlice<f64>),
    (alpha, beta): (f64, f64),
    half: &mut impl DeviceSliceMut<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let stride = i64::try_from(stride)
        .map_err(|_| Error::unsupported(format!("a stride of {stride} is past the gemm's i64")))?;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "congruence_strided's contracts"
    )]
    let (mi, pi, qi, ni) = (m as i32, p as i32, q as i32, n as i32);
    let (ldl, ldr) = (stored(op_l, mi, pi), stored(op_r, qi, ni));
    let (ldp, ldm) = (ld(pi), ld(mi));
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "congruence_strided's contracts"
    )]
    let (pn, columns, batch) = ((p * n) as i64, (n * batch) as i32, batch as i32);
    gpu.gemm_strided_batched(
        OP_N, op_r, pi, ni, qi, 1.0, a, ldp, stride, r, ldr, 0, 0.0, half, ldp, pn, batch,
    )?;
    gpu.gemm(
        op_l, OP_N, mi, columns, pi, alpha, l, ldl, &*half, ldp, beta, out, ldm,
    )
}
