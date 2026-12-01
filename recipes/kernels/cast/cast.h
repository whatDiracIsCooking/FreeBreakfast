/* The precision casts' launch wrappers: the workspace's own, with no C++
 * ancestor. cast.cu defines them; fb_recipes.h includes this, and
 * devtools/rust_bindings.py reads it into fb-recipes-sys. Plain C: no
 * templates, no vendor types. One kernel template in cast.cu, one entry per
 * instantiation, the two element types named by a suffix, source first
 * (docs/gpu_layer.md, "From bridge to C ABI"). */
#pragma once

#include <stdint.h>

/* wwr_stream and wwr_half, the C ABI's stream handle and half
 * (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Writes each of the first count doubles of src to dst as a float, rounded
/// to nearest even, on stream: a magnitude past the largest float becomes
/// an infinity, a NaN stays a NaN. src and dst are device pointers to
/// memory that does not overlap.
///
/// Returns FB_LAUNCH_SUCCESS, enqueueing nothing, for count 0;
/// FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a null src or dst
/// with count positive; otherwise the launch's status. Launch errors only: a
/// fault inside the kernel surfaces at the next synchronization.
fb_launch_status fb_cast_f64_f32(wwr_stream stream, uint32_t count, const double *src, float *dst);

/// Writes each of the first count floats of src to dst as a double, exactly,
/// on stream. src and dst are device pointers to memory that does not
/// overlap.
///
/// Returns as fb_cast_f64_f32 does.
fb_launch_status fb_cast_f32_f64(wwr_stream stream, uint32_t count, const float *src, double *dst);

/// Writes each of the first count doubles of src to dst as an IEEE half,
/// rounded once to nearest even from the double, on stream: a magnitude at
/// or past 65520 becomes an infinity, one at or under 2^-25 a signed zero, a NaN
/// stays a NaN. src and dst are device pointers to memory that does not
/// overlap.
///
/// Returns as fb_cast_f64_f32 does.
fb_launch_status fb_cast_f64_f16(wwr_stream stream, uint32_t count, const double *src,
                                 wwr_half *dst);

/// Writes each of the first count IEEE halves of src to dst as a double,
/// exactly, on stream. src and dst are device pointers to memory that does
/// not overlap.
///
/// Returns as fb_cast_f64_f32 does.
fb_launch_status fb_cast_f16_f64(wwr_stream stream, uint32_t count, const wwr_half *src,
                                 double *dst);

#ifdef __cplusplus
}
#endif
