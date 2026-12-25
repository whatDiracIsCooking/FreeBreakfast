//! The recipes' safe calls, each on a GPU's guard and its one stream
//! (`docs/gpu_layer.md`, "The runtime"): the recipes library's kernel
//! launches ([`inverse_sqrt`], [`mirror_triangle`], [`cast`], [`axpy`],
//! [`axpby`], [`dot`], [`column_dots`], [`identity`], [`jacobi`],
//! [`hessenberg_qr`], [`orient_columns`], [`divide_t1`], [`divide_t2`]) and the tree's blocked [`trsm`] and [`cholesky`] drivers
//! over its diagonal kernels and the guard's BLAS. A new recipe lands here.

use contracts::requires;
use fb_core::error_handling::Status;
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, ScopedDevice, extent, launch_status, part, part_mut,
    split_at_mut, write_address, wwr_blas_diag_type, wwr_blas_fill_mode, wwr_blas_operation,
    wwr_blas_side_mode, wwr_half,
};

pub mod diis;
pub mod einsum;

use crate::{
    FB_CHOLESKY_TILE, FB_HESSENBERG_QR_MAX_ORDER, FB_JACOBI_MAX_ORDER, FB_TRSM_TILE,
    fb_cholesky_diagonal, fb_column_dots_f64, fb_hessenberg_qr, fb_hessenberg_qr_workspace_bytes,
    fb_identity_f64, fb_inverse_sqrt, fb_jacobi, fb_mirror_triangle, fb_orient_columns,
    fb_recipes_divide_t1, fb_recipes_divide_t2, fb_trsm_diagonal_f64,
};

/// The order of [`cholesky`]'s tile, whose scratch is its square.
pub const CHOLESKY_TILE: usize = FB_CHOLESKY_TILE as usize;

/// The largest order [`jacobi`] diagonalizes: its kernel holds the matrix
/// in one block's shared memory.
pub const JACOBI_MAX_ORDER: usize = FB_JACOBI_MAX_ORDER as usize;

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// The order of a triangular solve's A: m on the left, n on the right.
fn order(side: wwr_blas_side_mode, m: i32, n: i32) -> i32 {
    match side {
        wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT => m,
        wwr_blas_side_mode::WWR_BLAS_SIDE_RIGHT => n,
    }
}

/// The precisions [`cast`] converts `Self` to: `f64` to and
/// from `f32` and [`wwr_half`], an IEEE half as its bits. Sealed: each
/// pair is a launch wrapper of the recipes library, and no other pair has
/// one.
pub trait Cast<To>: sealed::Launch<To> {}

mod sealed {
    use crate::{fb_launch_status, wwr_stream};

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
                crate::wwr_stream,
                u32,
                *const $from,
                *mut $to,
            ) -> crate::fb_launch_status = crate::$launch;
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

/// Each element of `data` replaced by `1 / sqrt(x)` in place on `gpu`'s
/// stream, or by 0 at or below `floor`: the recipes'
/// [`fb_inverse_sqrt`] kernel, the floor tested before the root, so no
/// Inf comes out and no NaN that was not one already. An empty `data`
/// enqueues nothing.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(le!(data.len(), u32::MAX as usize), "data's length fits the launch's u32")]
#[track_caller]
pub fn inverse_sqrt(gpu: &GpuResources, data: &mut impl DeviceSliceMut<f64>, floor: f64) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let count = data.len() as u32;
    let data = write_address(data);
    // SAFETY: `data` is `count` doubles of device memory with no other
    // user until the work enqueued here finishes (DeviceSliceMut's
    // promise), on the guard's live stream; the floor's scale is null,
    // which the kernel reads as none.
    let launch =
        || unsafe { fb_inverse_sqrt(gpu.stream().raw(), count, data, floor, std::ptr::null()) };
    launch_status("fb_inverse_sqrt", launch)
}

/// Each element of `src` converted to `D` into the same place of `dst`
/// on `gpu`'s stream: the recipes' `fb_cast_*` kernels, one thread an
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
///     gpu: &GpuResources,
///     src: &impl DeviceSlice<f32>,
///     dst: &mut impl DeviceSliceMut<wwr_half>,
/// ) {
///     fb_recipes::cast(gpu, src, dst).unwrap();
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
    gpu: &GpuResources,
    src: &impl DeviceSlice<S>,
    dst: &mut impl DeviceSliceMut<D>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let count = src.len() as u32;
    let dst = write_address(dst);
    // SAFETY: `src` and `dst` are `count` elements of device memory
    // each, by the contracts, `dst` with no other user, so apart from
    // `src`, until the work enqueued here finishes (DeviceSliceMut's
    // promise), on the guard's live stream; the wrapper is the one
    // `S::LAUNCH` names for these two element types.
    let launch = || unsafe { S::LAUNCH(gpu.stream().raw(), count, src.as_ptr(), dst) };
    launch_status(S::NAME, launch)
}

/// The precisions [`axpy`] and [`axpby`] take `x` in, `f32` and `f64`,
/// into an `f64` `y`. Sealed: each is a launch wrapper of the recipes
/// library, and no other precision has one.
pub trait Axpby: axpby_sealed::Launch {}

mod axpby_sealed {
    use crate::{fb_launch_status, wwr_stream};

    /// The wrapper that folds a `Self` `x` into an `f64` `y`, and its name
    /// for a status.
    pub trait Launch: Sized {
        const NAME: &'static str;
        const LAUNCH: unsafe extern "C" fn(
            wwr_stream,
            u64,
            f64,
            *const Self,
            f64,
            *mut f64,
        ) -> fb_launch_status;
    }
}

macro_rules! axpby {
    ($($x:ty: $launch:ident),* $(,)?) => {$(
        impl axpby_sealed::Launch for $x {
            const NAME: &'static str = stringify!($launch);
            const LAUNCH: unsafe extern "C" fn(
                crate::wwr_stream,
                u64,
                f64,
                *const $x,
                f64,
                *mut f64,
            ) -> crate::fb_launch_status = crate::$launch;
        }
        impl Axpby for $x {}
    )*};
}
axpby!(f32: fb_axpby_f32_f64, f64: fb_axpby_f64_f64);

/// `y ← alpha x + y` on `gpu`'s stream: [`axpby`] at a `beta` of 1, so
/// each element is rounded once, the host's
/// `alpha.mul_add(f64::from(x[i]), y[i])` bit for bit.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(eq!(x.len(), y.len()), "x and y are one length")]
#[track_caller]
pub fn axpy<X: Axpby>(
    gpu: &GpuResources,
    alpha: f64,
    x: &impl DeviceSlice<X>,
    y: &mut impl DeviceSliceMut<f64>,
) -> Status {
    launch_axpby(gpu, alpha, x, 1.0, y)
}

/// `y ← alpha x + beta y` on `gpu`'s stream, `x` an `f32` or an `f64`:
/// the recipes' [`fb_axpby_f32_f64`] and [`fb_axpby_f64_f64`], each
/// `x[i]` widened to `f64`, which is exact, and folded in by one fused
/// multiply-add, `fma(alpha, x[i], beta y[i])`. A `beta` of 0 reads no
/// `y`, so a NaN there does not survive. An empty `x` enqueues nothing.
///
/// Only the precisions [`Axpby`] lists build:
///
/// ```compile_fail,E0277
/// use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, GpuResources, wwr_half};
///
/// fn fold(
///     gpu: &GpuResources,
///     x: &impl DeviceSlice<wwr_half>,
///     y: &mut impl DeviceSliceMut<f64>,
/// ) {
///     fb_recipes::axpby(gpu, 1.0, x, 0.5, y).unwrap();
/// }
/// ```
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(eq!(x.len(), y.len()), "x and y are one length")]
#[track_caller]
pub fn axpby<X: Axpby>(
    gpu: &GpuResources,
    alpha: f64,
    x: &impl DeviceSlice<X>,
    beta: f64,
    y: &mut impl DeviceSliceMut<f64>,
) -> Status {
    launch_axpby(gpu, alpha, x, beta, y)
}

/// The launch [`axpy`] and [`axpby`] share, on their contracts.
#[track_caller]
fn launch_axpby<X: Axpby>(
    gpu: &GpuResources,
    alpha: f64,
    x: &impl DeviceSlice<X>,
    beta: f64,
    y: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let count = x.len() as u64;
    let y = write_address(y);
    // SAFETY: `x` and `y` are `count` elements of device memory each, by
    // the callers' contracts, `y` with no other user, so apart from `x`,
    // until the work enqueued here finishes (DeviceSliceMut's promise), on
    // the guard's live stream; the wrapper is the one `X::LAUNCH` names for
    // `x`'s element type.
    let launch = || unsafe { X::LAUNCH(gpu.stream().raw(), count, alpha, x.as_ptr(), beta, y) };
    launch_status(X::NAME, launch)
}

/// `into[0] ← x · y` on `gpu`'s stream, summed in `f64` in an order
/// fixed by the length: [`column_dots`] of one column, through the
/// recipes' [`fb_column_dots_f64`]. The read-back is the caller's.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(eq!(x.len(), y.len()), "x and y are one length")]
#[requires(eq!(into.len(), 1), "into is one slot")]
#[track_caller]
pub fn dot(
    gpu: &GpuResources,
    x: &impl DeviceSlice<f64>,
    y: &impl DeviceSlice<f64>,
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    launch_column_dots(gpu, x.len(), (x, y), into)
}

/// `into[j] ← x_j · y_j` on `gpu`'s stream for the `into.len()` columns
/// of order `n` of `x` and `y`, side by side: the recipes'
/// [`fb_column_dots_f64`], one block a column, summed in `f64` in an
/// order fixed by `n`, so a run repeats its bits, and an `n` of 0 writes
/// zeros. `x` and `y` may be one buffer. The read-back is the caller's.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(eq!(x.len(), y.len()), "x and y are one length")]
#[requires(
    eq!(n.checked_mul(into.len()), Some(x.len())),
    "x holds into's columns of order n"
)]
#[track_caller]
pub fn column_dots(
    gpu: &GpuResources,
    n: usize,
    x: &impl DeviceSlice<f64>,
    y: &impl DeviceSlice<f64>,
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    launch_column_dots(gpu, n, (x, y), into)
}

/// The launch [`dot`] and [`column_dots`] share, on their contracts.
#[track_caller]
fn launch_column_dots(
    gpu: &GpuResources,
    n: usize,
    (x, y): (&impl DeviceSlice<f64>, &impl DeviceSlice<f64>),
    into: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let m = into.len() as u64;
    let into = write_address(into);
    // SAFETY: `x` and `y` are `n m` doubles of device memory each and
    // `into` `m`, by the callers' contracts, `into` with no other user, so
    // apart from both, until the work enqueued here finishes
    // (DeviceSliceMut's promise), on the guard's live stream.
    let launch = || unsafe {
        fb_column_dots_f64(
            gpu.stream().raw(),
            n as u64,
            m,
            x.as_ptr(),
            y.as_ptr(),
            into,
        )
    };
    launch_status("fb_column_dots_f64", launch)
}

/// `into ← I`, the `n × n` identity, on `gpu`'s stream: the recipes'
/// [`fb_identity_f64`], every element written, 1 on the diagonal and 0
/// off it, so `into` need hold nothing beforehand. An `n` of 0 enqueues
/// nothing.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(eq!(n.checked_mul(n), Some(into.len())), "into is n × n")]
#[track_caller]
pub fn identity(gpu: &GpuResources, n: usize, into: &mut impl DeviceSliceMut<f64>) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let into = write_address(into);
    // In range: n² is into's length, by the contract, so n is at most
    // 2³², far inside an i64.
    let n = n as i64;
    // SAFETY: `into` is `n²` doubles of device memory, by the contract,
    // with no other user until the work enqueued here finishes
    // (DeviceSliceMut's promise), on the guard's live stream.
    let launch = || unsafe { fb_identity_f64(gpu.stream().raw(), n, into) };
    launch_status("fb_identity_f64", launch)
}

/// The strict triangle opposite `fill` of the column-major n × n block
/// of `a` at `lda` overwritten with the transpose of `fill`'s, in place
/// on `gpu`'s stream: the recipes' [`fb_mirror_triangle`], what fills
/// the other half of a [`GpuResources::syrk`]'s result, whose `fill` passes
/// straight through. The `fill` triangle and the diagonal are not
/// written and no value of the other triangle is read, so it may hold
/// anything, NaN included; the result is exactly symmetric. An `n` of
/// 0 enqueues nothing.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(le!(0, n), "n is not negative")]
#[requires(le!(n.max(1), lda), "a's leading dimension is at least max(1, n)")]
#[requires(
    le!(extent(n, n, lda), a.len() as u64),
    "a holds the n × n matrix at lda"
)]
#[track_caller]
pub fn mirror_triangle(
    gpu: &GpuResources,
    fill: wwr_blas_fill_mode,
    n: i32,
    a: &mut impl DeviceSliceMut<f64>,
    lda: i32,
) -> Status {
    let from_lower = fill == wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER;
    let _current = ScopedDevice::new(gpu.physical());
    let a = write_address(a);
    // SAFETY: the guard's stream is live; `a` holds the n × n block at
    // lda, by the contracts, with no other user until the enqueued work
    // finishes (DeviceSliceMut's promise).
    let launch = || unsafe { fb_mirror_triangle(gpu.stream().raw(), from_lower, n, a, lda) };
    launch_status("fb_mirror_triangle", launch)
}

/// The eigendecomposition of a small symmetric matrix on `gpu`'s stream,
/// so a loop that needs a projected problem's eigenpairs need not read it
/// to the host: the recipes' [`fb_jacobi`], cyclic Jacobi in one block of
/// one warp. `a` is n × n at `lda`, read as `0.5 (a + aᵀ)` and not
/// written; `values` takes the n eigenvalues, ascending, and column k of
/// `vectors`, n × n at `ldv`, the eigenvector of the k-th of them, the
/// columns orthonormal. The full spectrum: a caller wanting the lowest k
/// takes the leading k columns.
///
/// Sweeps run to round-off, until the off-diagonal squared norm is at or
/// under `1e-32` of the matrix's, or 100 of them have; each rotation is
/// accurate to ε and a converged run applies O(n) of them to an element,
/// so an eigenpair's residual and the vectors' departure from orthonormal
/// are a small multiple of `n ε ‖a‖` and of `n ε`. Enqueue-only: nothing
/// is read back, so nothing says whether the sweeps converged, and a NaN
/// in `a` comes back as NaNs. An `n` of 0 enqueues nothing.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(
    le!(0, n) && le!(n, FB_JACOBI_MAX_ORDER),
    "n is 0 to JACOBI_MAX_ORDER"
)]
#[requires(
    le!(n.max(1), lda) && le!(n.max(1), ldv),
    "the leading dimensions are at least max(1, n)"
)]
#[requires(
    le!(extent(n, n, lda), a.len() as u64),
    "a holds the n × n matrix at lda"
)]
#[requires(le!(n as i64, values.len() as i64), "values holds n eigenvalues")]
#[requires(
    le!(extent(n, n, ldv), vectors.len() as u64),
    "vectors holds the n × n matrix at ldv"
)]
#[track_caller]
pub fn jacobi(
    gpu: &GpuResources,
    n: i32,
    a: &impl DeviceSlice<f64>,
    lda: i32,
    values: &mut impl DeviceSliceMut<f64>,
    vectors: &mut impl DeviceSliceMut<f64>,
    ldv: i32,
) -> Status {
    if n == 0 {
        return Ok(());
    }
    let _current = ScopedDevice::new(gpu.physical());
    let (values, vectors) = (write_address(values), write_address(vectors));
    // SAFETY: `a` holds the n × n matrix at lda, `values` n doubles and
    // `vectors` the n × n matrix at ldv, n within the kernel's order (the
    // contracts); `values` and `vectors` have no other user until the work
    // enqueued here finishes (DeviceSliceMut's promise), so the three are
    // apart, on the guard's live stream.
    let launch =
        || unsafe { fb_jacobi(gpu.stream().raw(), n, a.as_ptr(), lda, values, vectors, ldv) };
    launch_status("fb_jacobi", launch)
}

/// The bytes of [`hessenberg_qr`]'s workspace at order `m`: the recipes'
/// [`fb_hessenberg_qr_workspace_bytes`], three m × m matrices of doubles,
/// each rounded up to [`FB_DEVICE_ALIGNMENT`](crate::FB_DEVICE_ALIGNMENT).
/// Pure in `m`, so a `mem_budget` asks it with no device; 0 for an `m`
/// outside 1 to [`FB_HESSENBERG_QR_MAX_ORDER`].
pub fn hessenberg_qr_workspace_bytes(m: i32) -> usize {
    // SAFETY: a plain host function of its argument: it reads no memory
    // and calls no runtime.
    unsafe { fb_hessenberg_qr_workspace_bytes(m) }
}

/// The `k` eigenpairs of least real part of a small real nonsymmetric
/// matrix on `gpu`'s stream, so a nonsymmetric Davidson's projected
/// problem need not be read to the host: the recipes'
/// [`fb_hessenberg_qr`], EISPACK's Householder reduction to Hessenberg
/// form and real double-shift QR with the Schur vectors accumulated, then
/// the selected eigenvectors by back-substitution, in one block. `a` is
/// m × m at `lda`, read and not written.
///
/// The eigenvalues are ordered by real part, a complex pair adjacent with
/// its positive imaginary part first, and `values` takes the first `k`:
/// their real parts in `values[..k]`, their imaginary parts in
/// `values[k..2k]`. Column c of `vectors`, m × k at `ldv`, is the c-th
/// one's right eigenvector, of unit 2-norm; a complex pair `θ ± iη` has
/// at its two columns the real and imaginary parts `u` and `v` of the
/// eigenvector `u + iv` of `θ + iη`, scaled together to
/// `‖u‖² + ‖v‖² = 1`, and a pair cut by `k` keeps `u` alone. Rows of
/// `vectors` past m are neither read nor written.
///
/// `unconverged` takes 0, or 1 when the QR ran past `30 max(10, m)`
/// iterations or `a` holds a NaN or an Inf, when nothing written is an
/// eigenpair. A converged run is backward stable: each pair's residual
/// `‖A y − θ y‖` is a small multiple of `m ε ‖A‖_F`. `workspace` holds
/// [`hessenberg_qr_workspace_bytes`]`(m)` bytes, aligned to
/// [`FB_DEVICE_ALIGNMENT`](crate::FB_DEVICE_ALIGNMENT), what it holds
/// after of no meaning. Enqueue-only: nothing is read back.
///
/// # Errors
/// The launch's failure; the launcher's refusal of a `workspace` not
/// aligned to [`FB_DEVICE_ALIGNMENT`](crate::FB_DEVICE_ALIGNMENT), before
/// anything is enqueued. A fault inside the kernel surfaces at the next
/// sync.
#[allow(clippy::too_many_arguments, reason = "the C ABI's signature")]
#[requires(
    le!(1, k) && le!(k, m) && le!(m, FB_HESSENBERG_QR_MAX_ORDER),
    "k is 1 to m, and m at most FB_HESSENBERG_QR_MAX_ORDER"
)]
#[requires(le!(m, lda) && le!(m, ldv), "the leading dimensions are at least m")]
#[requires(
    le!(extent(m, m, lda), a.len() as u64),
    "a holds the m × m matrix at lda"
)]
#[requires(le!(2 * k as i64, values.len() as i64), "values holds 2k doubles")]
#[requires(
    le!(extent(m, k, ldv), vectors.len() as u64),
    "vectors holds the m × k block at ldv"
)]
#[requires(le!(1, unconverged.len()), "unconverged holds the flag")]
#[requires(
    le!(hessenberg_qr_workspace_bytes(m), size_of::<f64>() * workspace.len()),
    "workspace holds hessenberg_qr_workspace_bytes(m)"
)]
#[track_caller]
pub fn hessenberg_qr(
    gpu: &GpuResources,
    m: i32,
    a: &impl DeviceSlice<f64>,
    lda: i32,
    k: i32,
    values: &mut impl DeviceSliceMut<f64>,
    vectors: &mut impl DeviceSliceMut<f64>,
    ldv: i32,
    unconverged: &mut impl DeviceSliceMut<i32>,
    workspace: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let bytes = size_of::<f64>() * workspace.len();
    let (values, vectors) = (write_address(values), write_address(vectors));
    let (unconverged, workspace) = (write_address(unconverged), write_address(workspace));
    // SAFETY: `a` holds the m × m matrix at lda, `values` 2k doubles,
    // `vectors` the m × k block at ldv, `unconverged` one int and
    // `workspace` `bytes`, at least the query's, m within the kernel's
    // order (the contracts); each written buffer has no other user until
    // the work enqueued here finishes (DeviceSliceMut's promise), so the
    // five are apart, on the guard's live stream.
    let launch = || unsafe {
        fb_hessenberg_qr(
            gpu.stream().raw(),
            m,
            a.as_ptr(),
            lda,
            k,
            values,
            vectors,
            ldv,
            unconverged,
            workspace.cast(),
            bytes,
        )
    };
    launch_status("fb_hessenberg_qr", launch)
}

/// The sign convention of a block of eigenvectors, or of anything defined
/// only up to each column's sign, in place on `gpu`'s stream: the recipes'
/// [`fb_orient_columns`], one block a column. Each column of the
/// column-major m × n block of `a` at `lda` is negated where its sign
/// element is negative, so that element is positive after. The sign
/// element is the column's first row, in ascending order, whose magnitude
/// is at least `1 − 10⁻⁶` times the column's largest: its largest element,
/// unless an earlier one is tied with it. A tie of magnitudes equal but
/// for round-off, two symmetry-equivalent atoms' coefficients of opposite
/// sign, so resolves to the earlier row on every run, and the window is
/// wide against the round-off two runs of one SCF differ by: only an
/// element within that round-off of the window's edge, `1 − 10⁻⁶` of the
/// largest, can resolve by it. A column of zeros, or whose sign element is
/// a zero, is left as it is; a NaN is never the largest. An `m` or `n` of
/// 0 enqueues nothing.
///
/// What it fixes is a sign alone: the columns of a degenerate eigenvalue
/// are any orthonormal basis of its space, which no sign convention makes
/// unique.
///
/// # Errors
/// The launch's failure; a fault inside the kernel surfaces at the next
/// sync.
#[requires(le!(0, m) && le!(0, n), "m and n are not negative")]
#[requires(le!(m.max(1), lda), "a's leading dimension is at least max(1, m)")]
#[requires(
    le!(extent(m, n, lda), a.len() as u64),
    "a holds the m × n block at lda"
)]
#[track_caller]
pub fn orient_columns(
    gpu: &GpuResources,
    m: i32,
    n: i32,
    a: &mut impl DeviceSliceMut<f64>,
    lda: i32,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let a = write_address(a);
    // SAFETY: the guard's stream is live; `a` holds the m × n block at
    // lda, by the contracts, with no other user until the enqueued work
    // finishes (DeviceSliceMut's promise).
    let launch = || unsafe { fb_orient_columns(gpu.stream().raw(), m, n, a, lda) };
    launch_status("fb_orient_columns", launch)
}

/// BLAS's triangular solve on `gpu`'s stream, the tree's own and never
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
/// shared-memory kernel ([`fb_trsm_diagonal_f64`]), then one gemm that
/// takes that block's solution
/// out of the rows still to come, `alpha` applied once, by the first of
/// each. Kernels and gemms land on the one stream the guard has, and
/// take no memory beyond the handle workspace. The C++
/// `cpp-final:src/recipes/trsm` is the reference design.
///
/// The guard is the only way in: a stream of a step's own is no first
/// argument.
///
/// ```compile_fail,E0308
/// use fb_core_gpu::device::{
///     DeviceSlice, DeviceSliceMut, Stream, wwr_blas_diag_type, wwr_blas_fill_mode,
///     wwr_blas_operation, wwr_blas_side_mode,
/// };
///
/// fn fit(
///     own: &mut Stream,
///     l: &impl DeviceSlice<f64>,
///     b: &mut impl DeviceSliceMut<f64>,
///     n: i32,
/// ) {
///     fb_recipes::trsm(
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
    gpu: &GpuResources,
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
    let (pa, pb) = (a.as_ptr(), write_address(b));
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
            let _current = ScopedDevice::new(gpu.physical());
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
            let launch = || unsafe {
                fb_trsm_diagonal_f64(
                    gpu.stream().raw(),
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
            launch_status("fb_trsm_diagonal_f64", launch)?;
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
                gpu.gemm_raw(
                    a_op, OP_N, rows, n, jb, -1.0, off, lda, solved, ldb, beta, rest, ldb,
                )
            }
        } else {
            // B(:, rest) = beta B(:, rest) - B(:, block) op(A)(block, rest)
            let (solved, rest) = (pb.wrapping_add(k0 * lb), pb.wrapping_add(r0 * lb));
            // SAFETY: as on the left, the two sets of B's columns apart.
            unsafe {
                gpu.gemm_raw(
                    OP_N, a_op, m, rows, jb, -1.0, solved, ldb, off, lda, beta, rest, ldb,
                )
            }
        };
        status?;
    }
    Ok(())
}

/// The C++ tree's blocked right-looking Cholesky (`cpp-final:src/recipes`) on
/// `gpu`'s stream, in place of a vendor `potrf`: `A = L Lᵀ` in the
/// lower triangle of the n × n `a` at leading dimension n, its strict
/// upper triangle neither read nor written. Each diagonal tile by the
/// recipes' kernel ([`fb_cholesky_diagonal`]), which also writes it packed into `tile`
/// ([`CHOLESKY_TILE`]² doubles of the caller's scratch), the panel below
/// it by [`trsm`] against that copy, the trailing matrix by
/// the library's syrk, native under fp64 emulation too
/// ([`GpuResources::emulate_fp64`]). `flag` is zeroed here and then holds the 1-based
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
    gpu: &GpuResources,
    n: usize,
    a: &mut impl DeviceSliceMut<f64>,
    tile: &mut impl DeviceSliceMut<f64>,
    flag: &mut impl DeviceSliceMut<i32>,
) -> Status {
    gpu.stream().zero(flag)?;
    // n² fits an i32, so every count and offset below does.
    let ni = n as i32;
    let span = |rows: usize, cols: usize| n * (cols - 1) + rows;
    for j in (0..n).step_by(CHOLESKY_TILE) {
        let jb = CHOLESKY_TILE.min(n - j);
        {
            let mut diagonal = part_mut(a, j * (n + 1), span(jb, jb));
            let _current = ScopedDevice::new(gpu.physical());
            let (d, t, f) = (
                write_address(&mut diagonal),
                write_address(tile),
                write_address(flag),
            );
            // SAFETY: `diagonal` is the jb × jb tile at (j, j) at lda n,
            // `tile` a whole tile and `flag` one int (the cut and the
            // contracts), each its memory's only user until the enqueued
            // work finishes, so the three are apart.
            let launch = || unsafe {
                fb_cholesky_diagonal(gpu.stream().raw(), jb as i32, j as i32, d, ni, t, f)
            };
            launch_status("fb_cholesky_diagonal", launch)?;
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
        trsm(
            gpu,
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
        gpu.native_syrk(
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

/// The singles divided in place by their denominators, on `gpu`'s stream:
/// the library's [`fb_recipes_divide_t1`], one thread an amplitude. With `n_occ`
/// active occupied energies `eps_occ` and `n_vir` virtual ones `eps_vir`,
/// over `t1`, `n_occ × n_vir` row-major,
///
/// ```text
/// t1[i, a] ← t1[i, a] / (eps_occ[i] − eps_vir[a])
/// ```
///
/// A zero denominator is not detected, and gives an Inf or a NaN.
/// Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal of an empty `eps_occ` or
/// `eps_vir`; a fault inside the kernel surfaces at the next sync.
#[requires(
    fits_i32!(eps_occ.len()) && fits_i32!(eps_vir.len()),
    "the orbital counts fit the kernel's 32-bit ones"
)]
#[requires(
    eq!(Some(t1.len()), eps_occ.len().checked_mul(eps_vir.len())),
    "t1 holds an amplitude a pair of an occupied and a virtual orbital"
)]
#[track_caller]
pub fn divide_t1(
    gpu: &GpuResources,
    eps_occ: &impl DeviceSlice<f64>,
    eps_vir: &impl DeviceSlice<f64>,
    t1: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let t1 = write_address(t1);
    // SAFETY: `t1` holds n_occ n_vir doubles, `eps_occ` n_occ and `eps_vir`
    // n_vir (the contracts); `t1` has no other user until the work enqueued
    // here finishes (DeviceSliceMut's promise), so it is apart from the two
    // it reads, on the guard's live stream.
    let launch = || unsafe {
        fb_recipes_divide_t1(
            gpu.stream().raw(),
            eps_occ.len() as i32,
            eps_vir.len() as i32,
            eps_occ.as_ptr(),
            eps_vir.as_ptr(),
            t1,
        )
    };
    launch_status("fb_recipes_divide_t1", launch)
}

/// The doubles divided in place by their denominators, on `gpu`'s stream:
/// the library's [`fb_recipes_divide_t2`], one thread an amplitude. With the
/// energies as [`divide_t1`]'s, over `t2`, `n_occ × n_occ × n_vir × n_vir`
/// row-major,
///
/// ```text
/// t2[i, j, a, b] ← t2[i, j, a, b] / (eps_occ[i] + eps_occ[j] − eps_vir[a] − eps_vir[b])
/// ```
///
/// A zero denominator is not detected, and gives an Inf or a NaN.
/// Enqueue-only.
///
/// # Errors
/// The launch's failure, or its refusal of an empty `eps_occ` or
/// `eps_vir`, or of more amplitudes than `2³¹ − 1` blocks of threads hold;
/// a fault inside the kernel surfaces at the next sync.
#[requires(
    fits_i32!(eps_occ.len()) && fits_i32!(eps_vir.len()),
    "the orbital counts fit the kernel's 32-bit ones"
)]
#[requires(
    eq!(Some(t2.len()), pairs(eps_occ.len(), eps_vir.len())),
    "t2 holds an amplitude a pair of occupied and a pair of virtual orbitals"
)]
#[track_caller]
pub fn divide_t2(
    gpu: &GpuResources,
    eps_occ: &impl DeviceSlice<f64>,
    eps_vir: &impl DeviceSlice<f64>,
    t2: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let _current = ScopedDevice::new(gpu.physical());
    let t2 = write_address(t2);
    // SAFETY: `t2` holds n_occ² n_vir² doubles, `eps_occ` n_occ and
    // `eps_vir` n_vir (the contracts); `t2` has no other user until the work
    // enqueued here finishes (DeviceSliceMut's promise), so it is apart from
    // the two it reads, on the guard's live stream.
    let launch = || unsafe {
        fb_recipes_divide_t2(
            gpu.stream().raw(),
            eps_occ.len() as i32,
            eps_vir.len() as i32,
            eps_occ.as_ptr(),
            eps_vir.as_ptr(),
            t2,
        )
    };
    launch_status("fb_recipes_divide_t2", launch)
}

/// `(n_occ n_vir)²`, `None` past a `usize`.
fn pairs(n_occ: usize, n_vir: usize) -> Option<usize> {
    n_occ.checked_mul(n_vir).and_then(|ov| ov.checked_mul(ov))
}
