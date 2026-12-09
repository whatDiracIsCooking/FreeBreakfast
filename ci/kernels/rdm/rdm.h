/* The determinant CI's state-averaged 2-RDM: the gather of the one-replacement
 * intermediate D, unpacked over the orbital pairs, and Gamma's assembly from
 * M = sum w D^T D and gamma. Forked from cpp-final:src/ci/rdm/ci_rdm.cu;
 * rdm.cu defines them, fb_ci.h includes this, and devtools/rust-bindings.py
 * reads it into fb-ci. Plain C: no templates, no vendor types.
 *
 * The layout and the link tables are the sigma's (sigma/sigma.h), but for
 * the pairs: D's column of the pair (p, q) is p n + q, every ordered pair, as
 * Gamma's q and v are not symmetric in a contraction with integrals. */
#pragma once

#include <stdbool.h>
#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// D of rows row_begin to row_begin + rows - 1 of the vector c, on stream,
/// in doubles: for row K, D_K(p n + q) = <c| E_pq |K> = sum s c_J over K's
/// alpha links (its beta string held) and its beta links (its alpha string
/// held), each a+_p a_q |K> = s |J>. d is rows x n^2, column-major at leading
/// dimension rows, and is added to: it is zero on entry for D alone. c is
/// n_alpha n_beta doubles, or m (m + 1) / 2 with symmetric, where a link to a
/// determinant below the triangle reads its mirror, divided by sqrt(2) off
/// the diagonal, and each off-diagonal row is multiplied by sqrt(2), so that
/// a sum over the triangle's rows of D_K D_K^T, or of D_K times the packed
/// c, gives each the weight of itself and its mirror. One thread a row,
/// writing its own row alone. alpha_links holds n_alpha alpha_per words and
/// beta_links n_beta beta_per; every pointer is a device pointer, and d
/// overlaps none of the others.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 64, an n_alpha or n_beta below 1, a symmetric layout over
/// n_alpha other than n_beta, a negative alpha_per, beta_per, row_begin or
/// rows, rows that end past the vector's, or a null pointer; nothing for no
/// rows; otherwise the launch's status. Launch errors only: a fault inside
/// the kernel surfaces at the next synchronization.
fb_launch_status fb_ci_rdm_gather_d(wwr_stream stream, bool symmetric, int32_t n, int32_t n_alpha,
                                    int32_t n_beta, const uint64_t *alpha_links, int32_t alpha_per,
                                    const uint64_t *beta_links, int32_t beta_per, int32_t row_begin,
                                    int32_t rows, const double *c, double *d);

/// Gamma_tuvw = M(tu, wv) - delta_uv gamma_tw into gamma2, n^4 row-major
/// (t, u, v, w), on stream, in doubles: m is n^2 x n^2, column-major, its
/// lower triangle alone read (a syrk's), M(tu, wv) taken across the diagonal
/// where wv > tu; gamma is n x n row-major. One thread an element. Every
/// pointer is a device pointer, and gamma2 overlaps neither of the others.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 64 or a null pointer; otherwise the launch's status. Launch
/// errors only.
fb_launch_status fb_ci_rdm_assemble(wwr_stream stream, int32_t n, const double *m,
                                    const double *gamma, double *gamma2);

#ifdef __cplusplus
}
#endif
