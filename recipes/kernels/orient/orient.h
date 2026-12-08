/* The column sign convention's launch wrapper: the workspace's own, with no
 * C++ ancestor (#1144). orient.cu defines it; fb_recipes.h includes this,
 * and devtools/rust_bindings.py reads it into fb-recipes. Plain C: no
 * templates, no vendor types. */
#pragma once

#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Negates, in place on stream, each column of the column-major m x n a
/// (leading dimension lda) whose sign element is negative, so that element
/// is positive after. A column's sign element is its first row, in
/// ascending order, whose magnitude is at least (1 - 1e-6) times
/// the column's largest: its largest element, unless an earlier one is
/// tied with it. A tie of magnitudes equal but for round-off, such as two
/// symmetry-equivalent atoms' coefficients of opposite sign, so resolves
/// to the earlier row on every run; only a magnitude within round-off of
/// the window's edge can resolve by round-off. A column of zeros, or whose
/// sign element is a zero of either sign, is left as it is; a NaN is
/// never the largest. Rows past m are neither read nor written. a is a
/// device pointer.
///
/// Returns FB_LAUNCH_SUCCESS, enqueueing nothing, for m or n 0, whatever
/// lda; FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a negative m
/// or n, an lda below m, or a null a with m and n positive; otherwise the
/// launch's status. Launch errors only: a fault inside the kernel surfaces
/// at the next synchronization.
fb_launch_status fb_orient_columns(wwr_stream stream, int32_t m, int32_t n, double *a, int32_t lda);

#ifdef __cplusplus
}
#endif
