/* The coupled-cluster t1-dressing of a batch of three-index rows, the
 * dress phase's: B~_Q = (1 - t) B_Q (1 + t) by its blocks. dress.cu defines
 * it; fb_cc.h includes this, and devtools/rust-bindings.py reads it into
 * fb-cc. Plain C: no templates, no vendor types. */
#pragma once

#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// m rows B_Q, each n x n row-major, n = n_frz + n_act + n_vir in the
/// order frozen, active occupied, virtual, dressed into bt on stream, in
/// doubles, by the blocks of B~_Q = (1 - t) B_Q (1 + t), t's one block
/// t_j^a at row n_frz + n_act + a and column n_frz + j:
///
///   X_Q,pj  = B_Q,pj + sum_b B_Q,pb t_j^b      (j active, any p)
///   X_Q,pq  = B_Q,pq                           (q not active)
///   B~_Q,aq = X_Q,aq - sum_k t_k^a X_Q,kq      (a virtual, k active)
///   B~_Q,pq = X_Q,pq                           (p not virtual)
///
/// t_j^b at t[b ld_t + j]. Each sum runs in ascending order on one thread,
/// so an element's arithmetic is fixed by its row alone, whatever m. b and
/// bt hold m n^2 elements, row Q at Q n^2; t, b and bt are device pointers,
/// and bt overlaps neither t nor b. Two launches, one thread an element:
/// X over every element, then B~ over the virtual rows, in place.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a negative
/// m or count, an ld_t under n_act, a null t, b or bt, or m n^2 needing
/// more than 2^31 - 1 blocks of threads; enqueues nothing and returns
/// FB_LAUNCH_SUCCESS for no element; otherwise the launches' status.
/// Launch errors only: a fault inside a kernel surfaces at the next
/// synchronization.
fb_launch_status fb_cc_dress(wwr_stream stream, int64_t m, int32_t n_frz, int32_t n_act,
                             int32_t n_vir, const double *t, int64_t ld_t, const double *b,
                             double *bt);

#ifdef __cplusplus
}
#endif
