/* The permute-add's launch wrapper, a pairwise contraction's layout step,
 * ported from the CCSD prototype's experimental/ccsd/ccsd.cu and hoisted
 * from the coupled-cluster library. permute.cu defines it; fb_recipes.h
 * includes this, and devtools/rust-bindings.py reads it into fb-recipes.
 * Plain C: no templates, no vendor types. */
#pragma once

#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The highest rank fb_recipes_permute takes.
#define FB_RECIPES_PERMUTE_MAX_RANK ((int32_t)4)

/// out = alpha permute(input) + beta out over a block, on stream, in doubles:
/// for each of the n multi-indices x of the block, n the product of dims, the
/// block taken row-major over dims,
///
///   out(dst) <- alpha input(src) + beta out(dst),
///
/// dst the sum over k of x_k out_strides at k and src that of x_k
/// in_strides at k, both offsets in elements from out and from input. With out_strides the
/// row-major strides of dims and in_strides an input's strides taken in
/// another order it is a transpose into a whole tensor; with out_strides a
/// larger tensor's it adds into a block of it, out pointing at the block's
/// first element. At beta zero out is written and never read, so it need
/// not be initialised. rank 0 is one element. dims, in_strides and
/// out_strides are host arrays of rank elements, read before the call
/// returns; input and out are device pointers, and no two multi-indices reach
/// one element of out. One thread an element of the block.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a rank
/// outside 0 to FB_RECIPES_PERMUTE_MAX_RANK, a negative extent or stride, a null
/// array of a positive rank, a null input or out, or a block whose n needs more
/// than 2^31 - 1 blocks of threads; enqueues nothing and returns
/// FB_LAUNCH_SUCCESS for an empty block; otherwise the launch's status.
/// Launch errors only: a fault inside the kernel surfaces at the next
/// synchronization.
fb_launch_status fb_recipes_permute(wwr_stream stream, int32_t rank, const int64_t *dims,
                                    const int64_t *in_strides, const int64_t *out_strides,
                                    double alpha, const double *input, double beta, double *out);

#ifdef __cplusplus
}
#endif
