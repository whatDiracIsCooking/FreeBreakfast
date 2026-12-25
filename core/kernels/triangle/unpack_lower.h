/* Packed lower triangles unpacked into the full symmetric matrices on the
 * device: what the host integrals write (S, T + V, the fitting metric) is
 * that triangle, so a host step uploads half the bytes and the device
 * writes the square (fb_core_gpu::flow::upload_triangle), and the CCSD
 * dress phase's batch of the MO store's (ij|Q) and (ab|Q) rows crosses the
 * link packed and is unpacked into blocks of its dense rows. No C++ bridge
 * to fork: the C++ tree builds these on the device square, so this header
 * and unpack_lower_launch.cu are the workspace's own. fb_core.h includes
 * this, and devtools/rust-bindings.py reads it into fb-core-gpu. Plain C:
 * no templates, no vendor types.
 *
 * THE LAYOUT. Element (p, q), q <= p, of a triangle at p (p + 1) / 2 + q,
 * as fb-integrals-host's *_into write it, and triangle r of a batch
 * r d (d + 1) / 2 past the first. Every index is computed in 64 bits, so
 * no product of d is held to an int32. */
#pragma once

#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Writes an m x d x d block of out from packed, m packed lower triangles
/// of symmetric d x d matrices, on stream, in doubles: for each r of m and
/// p, q of d,
///
///   `out[r s_r + p s_p + q s_q] <- packed[r d (d + 1) / 2 + p' (p' + 1) / 2 + q']`,
///
/// p' = max(p, q) and q' = min(p, q), so (p, q) and (q, p) are the same
/// bits; a tight d x d matrix is m 1 with (s_p, s_q) (d, 1). A copy: every
/// element of the block is one of packed, bit for bit, written and none
/// read, so it may hold anything, NaN included. Both arrays are device
/// memory, and out overlaps no element of packed. One thread an element of
/// the block, consecutive threads along q.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a negative
/// m, d or stride, or an m d^2 past INT64_MAX; FB_LAUNCH_SUCCESS,
/// enqueueing nothing, for an empty block, whatever the pointers;
/// FB_LAUNCH_INVALID_ARGUMENT for a null array otherwise; else the
/// launch's status. Launch errors only: a fault inside the kernel surfaces
/// at the next synchronization.
fb_launch_status fb_unpack_lower(wwr_stream stream, int64_t m, int32_t d, const double *packed,
                                 int64_t s_r, int64_t s_p, int64_t s_q, double *out);

#ifdef __cplusplus
}
#endif
