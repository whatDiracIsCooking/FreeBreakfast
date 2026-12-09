/* The coupled-cluster unpack of packed symmetric triangles into dense
 * blocks, the dress phase's: the MO store's (ij|Q) and (ab|Q) rows go up
 * packed and are unpacked on the device. unpack.cu defines it; fb_cc.h
 * includes this, and devtools/rust-bindings.py reads it into fb-cc. Plain
 * C: no templates, no vendor types. */
#pragma once

#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// m packed triangles of symmetric d x d matrices unpacked into a dense
/// block, on stream, in doubles: for each row r of m and p, q of d,
///
///   out(r, p, q) <- packed[r d (d + 1) / 2 + p' (p' + 1) / 2 + q'],
///
/// p' = max(p, q) and q' = min(p, q), out(r, p, q) the element
/// r s_r + p s_p + q s_q past out, (s_r, s_p, s_q) the three of strides in
/// that order: row r of packed is
/// its lower triangle row by row, and the block gets both triangles. A
/// copy: every element is one of packed, bit for bit. strides is a host
/// array of three elements, read before the call returns; packed and out
/// are device pointers, out overlaps no element of packed, and no two
/// (r, p, q) reach one element of out. One thread an element of the block.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a negative
/// m, d or stride, a null strides, packed or out, or an m d^2 needing more
/// than 2^31 - 1 blocks of threads; enqueues nothing and returns
/// FB_LAUNCH_SUCCESS for an empty block; otherwise the launch's status.
/// Launch errors only: a fault inside the kernel surfaces at the next
/// synchronization.
fb_launch_status fb_cc_unpack(wwr_stream stream, int64_t m, int32_t d, const double *packed,
                              const int64_t *strides, double *out);

#ifdef __cplusplus
}
#endif
