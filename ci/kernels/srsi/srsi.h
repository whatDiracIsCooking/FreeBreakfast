/* PC-NEVPT2's Srsi reverse walk, a batch's two host loops on the device: the
 * forward's finish over y (the energy, the live count and the poles) and the
 * multipliers' seed-free terms, written where the seeds' gemms read them.
 * Ported from experimental/srsi_reverse (kernels/finish.cu, kernels/terms.cu);
 * srsi.cu defines them, fb_ci.h includes this, and devtools/rust-bindings.py
 * reads it into fb-ci. Plain C: no templates, no vendor types.
 *
 * A batch [b0, b0 + nb) of the virtual index r holds nb nv nc tuples
 * t = (r nv + s) nc + i of m modes, row-major: y is the direct rows, the
 * exchange rows after them in the same order, and ys each bra's direct rows,
 * bra I's at I nb nv nc m. Over every tuple and mode k,
 * D = lambda_k + (e_r + e_s - e_i), summed in that order. */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The doubles of fb_ci_srsi_finish's out, and of each row of its partials:
/// sum (2 y^2 - y y_x) / D, sum (2 y^2 + |y y_x|) / |D| (the scale of its
/// bar), the live modes' count, the nearest pole's D and amplitude y / D,
/// the strongest amplitude's D and amplitude, and the largest |D|.
#define FB_CI_SRSI_FINISH_FIELDS ((int32_t)8)

/// The bytes of fb_ci_srsi_finish's partials over a batch of nb nv nc
/// tuples: a row of the FB_CI_SRSI_FINISH_FIELDS doubles a block it
/// launches. Pure in its dimensions: no runtime call, no device. Returns 0
/// for a negative dimension.
size_t fb_ci_srsi_finish_workspace_bytes(int32_t nb, int32_t nv, int32_t nc);

/// The forward's finish over one batch of y, on stream, into the
/// FB_CI_SRSI_FINISH_FIELDS doubles of out. With has_dead, a mode whose y and
/// exchange y are both at most dead times its tuple's largest |y|, and not a
/// NaN, is skipped (the uniform walk's); otherwise every mode counts. The
/// nearest pole is the smallest |D|, the strongest amplitude the largest
/// |y / D|, either a NaN where one was. lambda is m doubles, ev nv and ec nc;
/// partials is partials_bytes,
/// fb_ci_srsi_finish_workspace_bytes(nb, nv, nc) or more. One thread a
/// tuple, each block's sums folded in shared memory and the blocks' rows by
/// one block, in a fixed order: nothing is atomic. Every pointer is a device
/// pointer, and partials and out overlap nothing.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a negative nb,
/// m or b0, an nv or nc under 1, b0 + nb past nv, a null pointer, or
/// partials_bytes under the query's; otherwise the launch's status. Launch
/// errors only: a fault inside the kernel surfaces at the next
/// synchronization.
fb_launch_status fb_ci_srsi_finish(wwr_stream stream, int32_t nb, int32_t nv, int32_t nc, int32_t m,
                                   int32_t b0, const double *y, const double *lambda,
                                   const double *ev, const double *ec, bool has_dead, double dead,
                                   double *partials, size_t partials_bytes, double *out);

/// The multipliers' seed-free terms of one batch, on stream: with
/// g = y / D, g_x the exchange row's, g_I = y_I / D,
///
///   a_terms = g, then each g_I;  y_terms = -(4 g - g_x), then each -2 g_I;
///   w = 2 g - g_x;               delta_t = e_r + e_s - e_i,
///
/// each (1 + nbra) nb nv nc m doubles but w's nb nv nc m and delta's
/// nb nv nc; and added onto the (1 + nbra) (nc + nv) + nbra doubles of sums
/// (their absolute sums onto as many after them): the ket's then each bra's
/// core orbital bars -sum_{r,s} g.w, their virtual orbitals'
/// sum_{s,i} g.w at r plus sum_{r,i} g.w at s (g_I.w for a bra), then each
/// bra's coupling -sum_t y_I.w. dots is 2 (1 + 2 nbra) nb nv nc doubles of
/// scratch, each tuple's dots and their absolute sums. One thread a tuple,
/// then one block a sum, folded in a fixed order: nothing is atomic. Every
/// pointer is a device pointer, ys unread with no bra, and the outputs
/// overlap nothing.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a negative nb,
/// m, b0 or nbra, an nv or nc under 1, b0 + nb past nv, or a null pointer
/// but ys with no bra; otherwise the launch's status. Launch errors only.
fb_launch_status fb_ci_srsi_terms(wwr_stream stream, int32_t nb, int32_t nv, int32_t nc, int32_t m,
                                  int32_t b0, int32_t nbra, const double *y, const double *ys,
                                  const double *lambda, const double *ev, const double *ec,
                                  double *a_terms, double *y_terms, double *w, double *delta,
                                  double *dots, double *sums);

#ifdef __cplusplus
}
#endif
