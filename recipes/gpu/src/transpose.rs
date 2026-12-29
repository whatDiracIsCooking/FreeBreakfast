//! A matrix against its transpose by the guard's `geam`: its symmetric or
//! antisymmetric part `α (A ± Aᵀ)`, into another matrix or back in place
//! through the caller's scratch, and the transpose of each matrix of a
//! stack.
//!
//! Every matrix is column-major at its rows as its leading dimension, a
//! stack's matrices one after another. An entry of `α (A ± Aᵀ)` is one
//! rounding of `α a_ij ± α a_ji` past the products' own, none at an α a
//! power of two, and a transpose rounds nothing.

#![forbid(unsafe_code)]

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{fits_i32, le};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, OP_N, OP_T, part, part_mut};

/// The sign of `Aᵀ` in `α (A ± Aᵀ)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parity {
    /// `α (A + Aᵀ)`.
    Symmetric,
    /// `α (A − Aᵀ)`, its diagonal zero.
    Antisymmetric,
}

/// `out = α (A ± Aᵀ)`, A and `out` `n × n`. Only enqueues.
///
/// # Errors
/// The library's refusal.
///
/// # Panics
/// If a slice is shorter than its matrix, as [`GpuResources::geam`]'s;
/// before anything is enqueued.
#[requires(fits_i32!(n), "n fits a 32-bit index")]
#[track_caller]
pub fn symmetrize(
    gpu: &GpuResources,
    n: usize,
    (alpha, parity): (f64, Parity),
    a: &impl DeviceSlice<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "symmetrize's contract"
    )]
    let ni = n as i32;
    let ld = ni.max(1);
    let beta = match parity {
        Parity::Symmetric => alpha,
        Parity::Antisymmetric => -alpha,
    };
    gpu.geam(OP_N, OP_T, ni, ni, alpha, a, ld, beta, a, ld, out, ld)
}

/// [`symmetrize`] of A into its own first `n²`, through `scratch`'s first
/// `n²` and a copy back. Only enqueues.
///
/// # Errors
/// The library's refusal, or the copy's.
///
/// # Panics
/// If `scratch` or A is shorter than `n²`, as [`GpuResources::geam`]'s;
/// before anything is enqueued.
#[requires(fits_i32!(n), "n fits a 32-bit index")]
#[track_caller]
pub fn symmetrize_in_place(
    gpu: &GpuResources,
    n: usize,
    (alpha, parity): (f64, Parity),
    a: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    symmetrize(gpu, n, (alpha, parity), &*a, scratch)?;
    gpu.stream().copy_device(a, &part(&*scratch, 0, n * n))
}

/// `out_k = A_kᵀ` for each of the `batch` matrices of the stack A, each
/// `rows × cols`, `out_k` the `cols × rows` at the same place in `out`'s
/// stack; one `geam` a matrix. Only enqueues.
///
/// # Errors
/// The library's refusal; the matrices before it stay enqueued.
#[requires(
    fits_i32!(rows) && fits_i32!(cols) && fits_i32!(batch),
    "each extent fits a 32-bit index"
)]
#[requires(fits_i32!(rows.checked_mul(cols)), "a matrix fits a 32-bit index")]
#[requires(
    le!(rows * cols * batch, a.len()) && le!(rows * cols * batch, out.len()),
    "each slice holds the stack"
)]
#[track_caller]
pub fn transpose(
    gpu: &GpuResources,
    (rows, cols, batch): (usize, usize, usize),
    a: &impl DeviceSlice<f64>,
    out: &mut impl DeviceSliceMut<f64>,
) -> Status {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "transpose's contract"
    )]
    let (ri, ci) = (rows as i32, cols as i32);
    let (lda, ldo) = (ri.max(1), ci.max(1));
    let size = rows * cols;
    for k in 0..batch {
        let from = part(a, k * size, size);
        gpu.geam(
            OP_T,
            OP_T,
            ci,
            ri,
            1.0,
            &from,
            lda,
            0.0,
            &from,
            lda,
            &mut part_mut(out, k * size, size),
            ldo,
        )?;
    }
    Ok(())
}
