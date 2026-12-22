/* Square matrices of short vectors transposed in place on the device: the
 * DF-RHF Hessian's X, (nabla_k m n|P), comes from ssxeri3 with m, the
 * differentiated index, outermost, and its cross terms contract n, so one
 * launch puts n outermost and the contraction is one gemm (docs/hessian.md,
 * "The passes"). The workspace's own:
 * the C++ tree contracted X as a strided batch. fb_integrals.h includes
 * this, and devtools/rust-bindings.py reads it into fb-integrals-sys. Plain
 * C: no templates, no vendor types.
 *
 * THE LAYOUT. n_mat squares of n x n blocks of nb doubles, contiguous:
 * element (k, r, c, p) at ((k n + r) n + c) nb + p. Every index is
 * computed in 64 bits, so no product of the extents is held to an int32. */
#pragma once

#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Transposes each of x's n_mat squares in place on stream: its block
/// (r, c), nb doubles, exchanged with its block (c, r), the diagonal
/// blocks left as they are. x is device memory, n_mat n n nb doubles.
///
/// Returns FB_LAUNCH_SUCCESS, enqueueing nothing, when any extent is 0,
/// whatever the pointer; FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing,
/// for a negative extent or a null x with every extent positive;
/// otherwise the launch's status. Launch errors only: a fault inside the
/// kernel surfaces at the next synchronization.
fb_launch_status fb_transpose_squares(wwr_stream stream, int32_t n_mat, int32_t n, int32_t nb,
                                      double *x);

#ifdef __cplusplus
}
#endif
