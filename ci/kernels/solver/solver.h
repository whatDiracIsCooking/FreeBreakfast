/* The determinant CI solver's spin: S^2 on a block of CI vectors, which the
 * spin penalty adds into the sigma's output, the penalized diagonal, and the
 * preconditioner over it.
 * Forked from cpp-final:src/ci/solver/ci_solver.cu; solver.cu defines them,
 * fb_ci.h includes this, and devtools/rust-bindings.py reads it into fb-ci.
 * Plain C: no templates, no vendor types.
 *
 * The layout and the link tables are the sigma's (sigma/sigma.h). S^2 is
 *
 *   S^2 = constant - sum_pq E^beta_qp E^alpha_pq,
 *
 * constant = S_z (S_z + 1) + N_beta, its p = q terms the doubly occupied
 * orbitals. A beta list is read by position, as fb_ci::strings lays it out:
 * the N diagonal links over the occupied orbitals ascending, then for the
 * k-th occupied q each of the n - N empty p ascending, at N + k (n - N) + the
 * rank of p among the empty ones.
 *
 * Over a restricted space (docs/rasscf.md, "The space"), a launch takes an
 * fb_ci_space as the sigma's do: its rows and the vector it reads are both
 * over the space itself, since S^2 leaves every orbital's occupation and so
 * maps the space into itself. A NULL space is the plain layout. */
#pragma once

#include <stdbool.h>
#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

/* fb_ci_space, a restricted space's tables. */
#include "sigma/sigma.h"

#ifdef __cplusplus
extern "C" {
#endif

/// For each of the k vectors of the block x, side by side, y = (accumulate ?
/// y : 0) + scale ((S^2 - shift) x), on stream, in doubles. One thread a row
/// of the block, gathering over its own alpha links and each one's beta
/// partner a+_q a_p, found by position in its beta string's list (beta_strings
/// the beta set's bit patterns by address): S^2 is real symmetric, so a row's
/// own links reach every element it couples to. Nothing is atomic, and the
/// sum's order is fixed. With symmetric, the vectors are in the sigma's
/// symmetric layout over one set for both spins, and a link below the
/// triangle reads its mirror. The tables are as fb_ci_gather_d's; every
/// pointer is a device pointer, and y overlaps none of the others.
///
/// With a space, each vector is row_dimension doubles over its blocks, the
/// rows are its row_pairs', a link's target is read through its read tables,
/// which are the same space's, and a target it does not hold is skipped.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n, an
/// n_alpha or n_beta, a layout or a space as fb_ci_gather_d refuses, a space
/// whose read_dimension is not its row_dimension, a negative alpha_per,
/// beta_per or k, k vectors past 2^31 - 1 rows, or a null pointer but space;
/// nothing for no rows; otherwise the launch's status. A link outside its set,
/// the orbitals or its list is skipped. Launch errors only: a fault inside the
/// kernel surfaces at the next synchronization.
fb_launch_status fb_ci_spin_square(wwr_stream stream, bool symmetric, int32_t n, int32_t n_alpha,
                                   int32_t n_beta, const uint64_t *alpha_links, int32_t alpha_per,
                                   const uint64_t *beta_strings, const uint64_t *beta_links,
                                   int32_t beta_per, const fb_ci_space *space, double constant,
                                   double shift, double scale, bool accumulate, int32_t k,
                                   const double *x, double *y);

/// shifted = diagonal + scale (diag(S^2) - shift) for every row of a vector,
/// on stream, in doubles: diag(S^2) of determinant (a, b) is constant less
/// the orbitals occupied in both strings. diagonal is the full layout's,
/// n_alpha n_beta doubles; shifted is in the layout, the triangle's
/// determinants with symmetric, unscaled. strings_alpha and strings_beta are
/// the two sets' bit patterns by address. Every pointer is a device pointer,
/// and shifted overlaps neither of the others.
///
/// With a space, the rows are its row_pairs', and diagonal and shifted are
/// both row_dimension doubles, fb_ci_diagonal's over the same space; its read
/// tables are not read.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n, an
/// n_alpha or n_beta, a layout or a space as fb_ci_gather_d refuses, rows past
/// 2^31 - 1, or a null pointer but space; nothing for no rows; otherwise the
/// launch's status. Launch errors only.
fb_launch_status fb_ci_spin_diagonal(wwr_stream stream, bool symmetric, int32_t n, int32_t n_alpha,
                                     int32_t n_beta, const uint64_t *strings_alpha,
                                     const uint64_t *strings_beta, const fb_ci_space *space,
                                     double constant, double shift, double scale,
                                     const double *diagonal, double *shifted);

/// The preconditioner of the n elements of shifted, on stream, in doubles:
/// out_i = 1 / max(shifted_i - shift, floor), shift at or under every
/// shifted_i, so each factor is positive and at most 1 / floor. Both are
/// device pointers and do not overlap.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a negative n,
/// a floor not above zero, or a null pointer; nothing for n zero; otherwise
/// the launch's status. Launch errors only.
fb_launch_status fb_ci_precondition(wwr_stream stream, int32_t n, double shift, double floor,
                                    const double *shifted, double *out);

#ifdef __cplusplus
}
#endif
