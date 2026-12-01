/* The mixed-precision axpy's launch wrapper: the workspace's own, with no
 * C++ ancestor, carried from experimental/mixed_precision_axpy. axpy.cu
 * defines it; fb_recipes.h includes this, and devtools/rust_bindings.py
 * reads it into fb-recipes-sys. Plain C: no templates, no vendor types. The
 * element types are named by a suffix, x's first (docs/gpu_layer.md, "From
 * bridge to C ABI"). */
#pragma once

#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Replaces each of the first count doubles of y with alpha times the
/// float of x at the same place plus itself, on stream: the float widened
/// to double, which is exact, and folded in by one fused multiply-add, so
/// each element is rounded once, to nearest even. x and y are device
/// pointers to memory that does not overlap.
///
/// Returns FB_LAUNCH_SUCCESS, enqueueing nothing, for count 0;
/// FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a null x or y with
/// count positive; otherwise the launch's status. Launch errors only: a
/// fault inside the kernel surfaces at the next synchronization.
fb_launch_status fb_axpy_f32_f64(wwr_stream stream, uint32_t count, double alpha, const float *x,
                                 double *y);

#ifdef __cplusplus
}
#endif
