/* The small symmetric eigensolve's launch wrapper. jacobi.cu defines it;
 * fb_recipes.h includes this, and devtools/rust-bindings.py reads it into
 * fb-recipes. Plain C: no templates, no vendor types. */
#pragma once

#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The largest order fb_jacobi diagonalizes: the matrix is held in the one
/// block's static shared memory, and 64^2 doubles is 32 KiB of it.
#define FB_JACOBI_MAX_ORDER ((int32_t)64)

/// The eigendecomposition of the symmetric n x n matrix at a (column-major,
/// leading dimension lda), on stream, in doubles: the eigenvalues, ascending,
/// into values (n of them), and the eigenvector of the k-th of them into
/// column k of vectors (column-major n x n, leading dimension ldv), the
/// columns orthonormal.
///
/// a is read once, as 0.5 (a + a^T), and is not written. The method is
/// cyclic Jacobi in one block of one warp, the rotations of a round's
/// disjoint pairs one to a lane: sweeps run until the off-diagonal squared
/// norm is at or under 1e-32 of the matrix's, or 100 of them have. Nothing
/// reports which: a matrix with a NaN or an Inf takes the 100 sweeps and
/// comes back NaN, its columns in no order. Rows of vectors past n are
/// neither read nor written. a, values and vectors are device pointers, and
/// no two may overlap.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n outside
/// 1..FB_JACOBI_MAX_ORDER, an lda or an ldv below n, or a null a, values or
/// vectors; otherwise the launch's status. Launch errors only: a fault
/// inside the kernel surfaces at the next synchronization.
fb_launch_status fb_jacobi(wwr_stream stream, int32_t n, const double *a, int32_t lda,
                           double *values, double *vectors, int32_t ldv);

#ifdef __cplusplus
}
#endif
