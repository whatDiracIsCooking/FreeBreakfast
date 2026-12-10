/* The small nonsymmetric eigensolve's launch wrapper and its workspace
 * query. hessenberg_qr.cu defines both; fb_recipes.h includes this, and
 * devtools/rust-bindings.py reads it into fb-recipes. Plain C: no
 * templates, no vendor types. */
#pragma once

#include <stddef.h>
#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The largest order fb_hessenberg_qr solves: a nonsymmetric Davidson's
/// projected matrix, roots x space of an EOM run (space 8 by default, so
/// 64 roots). The working matrices are the caller's device workspace, not
/// shared memory, whose 48 KiB would hold two 54 x 54 matrices; what bounds
/// the order is the one block's time, which grows as its cube: 1.9 s at
/// 512 on an RTX A6000, a Davidson iteration's at the cap alone.
#define FB_HESSENBERG_QR_MAX_ORDER ((int32_t)512)

/// The bytes of fb_hessenberg_qr's workspace at order m: three m x m
/// matrices of doubles (the Hessenberg and then Schur form, the Schur
/// vectors, and the triangular eigenvectors), each rounded up to
/// FB_DEVICE_ALIGNMENT. Pure in m: no runtime call, no device. Returns 0
/// for an m outside 1..FB_HESSENBERG_QR_MAX_ORDER.
size_t fb_hessenberg_qr_workspace_bytes(int32_t m);

/// The k eigenpairs of least real part of the real m x m matrix at a
/// (column-major, leading dimension lda), on stream, in doubles.
///
/// a is read once and not written. The method is EISPACK's: a Householder
/// reduction to Hessenberg form, then the real double-shift QR to the real
/// Schur form T = Z^T A Z with the Schur vectors Z accumulated (a complex
/// pair stays a 2 x 2 block, in real arithmetic), all in one block, every
/// row and column update spread over its threads; then each selected
/// eigenvector of T by back-substitution, one thread a vector, and Z times
/// it.
///
/// The eigenvalues are ordered by real part, a complex pair adjacent with
/// its positive imaginary part first. values takes the k first: their
/// real parts at values[0..k), their imaginary parts at values[k..2k).
/// Column c of vectors (column-major m x k, leading dimension ldv) is the
/// c-th one's right eigenvector, of unit 2-norm; for a complex pair
/// theta +- i eta, the columns of the first and the second are the real
/// part u and the imaginary part v of the eigenvector u + i v of
/// theta + i eta, scaled together so that |u|^2 + |v|^2 = 1. A pair cut by
/// k keeps only u.
///
/// unconverged takes 0, or 1 when the QR took more than 30 max(10, m)
/// iterations in all or the matrix holds a NaN or an Inf; then values and
/// vectors are not eigenpairs. Rows of vectors past m are neither read nor
/// written.
///
/// workspace is fb_hessenberg_qr_workspace_bytes(m) bytes or more,
/// aligned to FB_DEVICE_ALIGNMENT; what it holds after has no meaning. a, values,
/// vectors, unconverged and workspace are device pointers, and no two may
/// overlap.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an m outside
/// 1..FB_HESSENBERG_QR_MAX_ORDER, a k outside 1..m, an lda or an ldv below
/// m, a null pointer, a workspace not aligned to FB_DEVICE_ALIGNMENT or
/// shorter than its query; otherwise the launch's status. Launch errors
/// only: a fault inside the kernel surfaces at the next synchronization.
fb_launch_status fb_hessenberg_qr(wwr_stream stream, int32_t m, const double *a, int32_t lda,
                                  int32_t k, double *values, double *vectors, int32_t ldv,
                                  int32_t *unconverged, void *workspace, size_t workspace_bytes);

#ifdef __cplusplus
}
#endif
