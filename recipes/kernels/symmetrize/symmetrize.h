/* The symmetrize launch wrapper: the C header forked from
 * cpp-final:src/recipes/symmetrize/symmetrize_bridge.h, its mirror alone (the
 * average, symmetrize, had no Rust caller). symmetrize.cu defines it;
 * fb_recipes.h includes this, and devtools/rust_bindings.py reads it into
 * fb-recipes-sys. Plain C: no templates, no vendor types. */
#pragma once

#include <stdbool.h>
#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Overwrites the strict upper triangle of the column-major n x n a
/// (leading dimension lda) with the transpose of its strict lower one when
/// from_lower, or the strict lower with the transpose of the strict upper
/// when not, in place, on stream.
///
/// The source triangle and the diagonal are not written, and no value of
/// the destination reaches the result, so it may hold anything, NaN
/// included. Rows past n are neither read nor written. a is a device
/// pointer.
///
/// Returns FB_LAUNCH_SUCCESS, enqueueing nothing, for n 0, whatever lda;
/// FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a negative n, an lda
/// below n, a null a with n positive, or an n of 2,097,121 or more (past
/// the launch grid); otherwise the launch's status. Launch errors only: a
/// fault inside the kernel surfaces at the next synchronization.
fb_launch_status fb_mirror_triangle(wwr_stream stream, bool from_lower, int32_t n, double *a,
                                    int32_t lda);

#ifdef __cplusplus
}
#endif
