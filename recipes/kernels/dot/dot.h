/* The column dot products' launch wrapper: the workspace's own, with no
 * C++ ancestor. dot.cu defines it; fb_recipes.h includes this, and
 * devtools/rust_bindings.py reads it into fb-recipes. Plain C: no
 * templates, no vendor types. */
#pragma once

#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Writes `into[j]`, for each `j` below m, the dot product of the columns j of
/// x and y, each n contiguous doubles at j n, on stream: an n of 0 writes
/// zeros. Each column is summed in double by one block, each thread's
/// share by fused multiply-adds and the shares by a tree, in an order
/// fixed by n and the warp's width, so a run repeats its bits. x and y may
/// be the same array; into is a device pointer to m doubles apart from
/// both.
///
/// Returns FB_LAUNCH_SUCCESS, enqueueing nothing, for m 0;
/// FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a null into with m
/// positive or a null x or y with n and m positive; otherwise the launch's status. Launch errors only: a
/// fault inside the kernel surfaces at the next synchronization.
fb_launch_status fb_column_dots_f64(wwr_stream stream, uint64_t n, uint64_t m, const double *x,
                                    const double *y, double *into);

#ifdef __cplusplus
}
#endif
