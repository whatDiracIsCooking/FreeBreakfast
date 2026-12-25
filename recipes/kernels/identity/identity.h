/* The identity's launch wrapper: the workspace's own, with no C++
 * ancestor. identity.cu defines it; fb_recipes.h includes this, and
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

/// Writes the n x n identity over the n n contiguous doubles of matrix, on
/// stream: 1 on the diagonal, every (n + 1)th element from the first, and
/// 0 everywhere else, in column-major and row-major alike. Every element
/// is written and none is read, so matrix need hold nothing beforehand.
/// matrix is a device pointer.
///
/// Returns FB_LAUNCH_SUCCESS, enqueueing nothing, for n 0;
/// FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a negative n, an n
/// whose square passes int64_t, or a null matrix with n positive;
/// otherwise the launch's status. Launch errors only: a fault inside the
/// kernel surfaces at the next synchronization.
fb_launch_status fb_identity_f64(wwr_stream stream, int64_t n, double *matrix);

#ifdef __cplusplus
}
#endif
