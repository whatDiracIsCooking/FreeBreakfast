/* The packed lower triangle unpacked into the full symmetric matrix on the
 * device: what the host integrals write (S, T + V, the fitting metric) is
 * that triangle, so a host step uploads half the bytes and the device
 * writes the square. And a square packed into that triangle as the
 * conventional ERI's packed pairs, each pair's two elements summed, one
 * launch each way for its density and its product. No C++ bridge to fork: the C++ tree builds these on
 * the device square, so this header and unpack_lower_launch.cu are the workspace's
 * own. fb_integrals.h includes this, and devtools/rust-bindings.py reads it
 * into fb-integrals-sys. Plain C: no templates, no vendor types.
 *
 * THE LAYOUT. Element (p, q), q <= p, of the triangle at p (p + 1) / 2 + q,
 * as fb-integrals-host's *_into write it; the full matrix n x n, contiguous
 * (leading dimension n), and symmetric, so row- and column-major are one.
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

/// Writes full, n x n doubles, from packed, the n (n + 1) / 2 doubles of
/// the packed lower triangle, on stream: element (i, j) of full set to
/// element (max(i, j), min(i, j)) of the triangle, so (i, j) and (j, i)
/// are the same bits. Out of place: every element of full is written and
/// none read, so it may hold anything, NaN included. Both arrays are
/// device memory and must not overlap.
///
/// Returns FB_LAUNCH_SUCCESS, enqueueing nothing, for n 0, whatever the
/// pointers; FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a negative
/// n or a null array with n positive; otherwise the launch's status.
/// Launch errors only: a fault inside the kernel surfaces at the next
/// synchronization.
fb_launch_status fb_unpack_lower(wwr_stream stream, int32_t n, const double *packed, double *full);

/// Writes packed, the n (n + 1) / 2 doubles of a packed lower triangle,
/// from full, n x n doubles, on stream: element (p, q), q < p, set to
/// full's (p, q) plus its (q, p), and (p, p) to full's (p, p), so a sum
/// over every ordered pair is a sum over packed pairs (the conventional
/// ERI's Dp). A non-symmetric full packs its symmetric part, twice it off
/// the diagonal. Every element of packed is written and none read. Both
/// arrays are device memory and must not overlap.
///
/// Returns as fb_unpack_lower does.
fb_launch_status fb_pack_lower(wwr_stream stream, int32_t n, const double *full, double *packed);

#ifdef __cplusplus
}
#endif
