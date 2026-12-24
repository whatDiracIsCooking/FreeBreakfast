/* A square packed into a lower triangle on the device as the conventional
 * ERI's packed pairs, each pair's two elements summed, one launch for its
 * density and its product. Its inverse without the sum, the unpack, is the
 * runtime's own (core/kernels/triangle/unpack_lower.h). No C++ bridge to
 * fork: the C++ tree builds these on the device square, so this header and
 * pack_lower_launch.cu are the workspace's own. fb_integrals.h includes
 * this, and devtools/rust-bindings.py reads it into fb-integrals-sys. Plain
 * C: no templates, no vendor types.
 *
 * THE LAYOUT. Element (p, q), q <= p, of the triangle at p (p + 1) / 2 + q;
 * the full matrix n x n, contiguous (leading dimension n), column-major.
 * Every index is computed in 64 bits, so no product of n is held to an
 * int32. */
#pragma once

#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Writes packed, the n (n + 1) / 2 doubles of a packed lower triangle,
/// from full, n x n doubles, on stream: element (p, q), q < p, set to
/// full's (p, q) plus its (q, p), and (p, p) to full's (p, p), so a sum
/// over every ordered pair is a sum over packed pairs (the conventional
/// ERI's Dp). A non-symmetric full packs its symmetric part, twice it off
/// the diagonal. Every element of packed is written and none read. Both
/// arrays are device memory and must not overlap.
///
/// Returns FB_LAUNCH_SUCCESS, enqueueing nothing, for n 0, whatever the
/// pointers; FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a negative
/// n or a null array with n positive; otherwise the launch's status.
/// Launch errors only: a fault inside the kernel surfaces at the next
/// synchronization.
fb_launch_status fb_pack_lower(wwr_stream stream, int32_t n, const double *full, double *packed);

#ifdef __cplusplus
}
#endif
