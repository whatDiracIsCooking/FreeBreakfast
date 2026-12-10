/* The determinant CI's sigma: its two gathers, the diagonal of H, the
 * 1-RDM's unpacking, and the symmetric layout's pack and unpack. Forked from
 * cpp-final:src/ci/sigma/ci_sigma.cu; sigma.cu defines them, fb_ci.h
 * includes this, and devtools/rust-bindings.py reads it into fb-ci. Plain C:
 * no templates, no vendor types.
 *
 * The layout every wrapper shares:
 *
 * - A determinant (I_a, I_b) is element I_a n_beta + I_b of a CI vector,
 *   n_alpha n_beta long. A row is one determinant.
 * - An orbital pair (t, u) is packed as hi (hi + 1) / 2 + lo, lo = min(t, u),
 *   hi = max(t, u): n_pairs = n (n + 1) / 2.
 * - A link table is a set's replacement lists, `per` links a string, each
 *   one uint64_t word: the target string's address in bits 0-31, the sign
 *   as an int16_t in bits 32-47, the orbital p created in bits 48-55 and the
 *   orbital q annihilated in bits 56-63 (fb_ci::strings::Replacement::word).
 *   A link whose target is not a string of its set, or whose p or q is not
 *   one of the n orbitals, is skipped, so no table's contents can send a
 *   read or a write outside the buffers its counts name.
 * - With symmetric, a vector is over one set for both spins (n_alpha =
 *   n_beta = m) and symmetric under the swap of the two strings, and holds
 *   only the triangle I_a >= I_b, element I_a (I_a + 1) / 2 + I_b, each
 *   off-diagonal element scaled by sqrt(2): m (m + 1) / 2 rows.
 * - Over a restricted space (docs/rasscf.md, "The space"), a vector is the
 *   concatenation of the allowed class-pair blocks, each alpha-major over its
 *   two classes' strings, and a launch takes an fb_ci_space: the space its
 *   rows run over and the one the vector it reads through the links is over.
 *   A NULL space is the plain layout above, one block of every determinant.
 *   A link whose target determinant is not in the read space is skipped, and
 *   so is one the tables place outside it, so no table's contents send a
 *   read or a write past the dimensions the space names. */
#pragma once

#include <stdbool.h>
#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The tables of a restricted space a launch walks, host memory handed to a
/// wrapper by address; every array is device memory, a tenant of the alpha
/// set's copy (fb_ci::strings::DeviceStringSet). A block is an allowed pair of
/// classes, and a block table, row_pairs or read_pairs, is n_blocks x
/// 5 int32_t, row-major: the block's first row, its alpha class's first
/// string and count, its beta class's first string and count, the blocks by
/// first row. A lookup is n_classes_alpha x n_classes_beta int32_t,
/// row-major: the block of a class pair, or -1 for a pair the space does not
/// allow.
typedef struct fb_ci_space {
  /// Each alpha string's class, by address; NULL for a set of one class.
  const uint8_t *alpha_classes;
  /// Each beta string's class, by address; NULL for a set of one class.
  const uint8_t *beta_classes;
  /// The classes of the alpha set, 1 to 256.
  int32_t n_classes_alpha;
  /// The classes of the beta set, 1 to 256.
  int32_t n_classes_beta;
  /// The block table of the space the launch's rows run over.
  const int32_t *row_pairs;
  /// Its blocks, at least one.
  int32_t n_row_pairs;
  /// Its dimension, the rows of a vector over it.
  int32_t row_dimension;
  /// The block table of the space the vector read through the links is over.
  const int32_t *read_pairs;
  /// Its lookup.
  const int32_t *read_lookup;
  /// Its blocks, at least one.
  int32_t n_read_pairs;
  /// Its dimension.
  int32_t read_dimension;
} fb_ci_space;

/// The packed D of rows row_begin to row_begin + rows - 1 of the vector c,
/// on stream, in doubles: for row K, D_K(pair(v, w)) = (E_vw c)_K + (E_wv c)_K
/// off the diagonal and (E_vv c)_K on it, gathered over K's alpha links (its
/// beta string held) and its beta links (its alpha string held). d is rows x
/// n_pairs, column-major at leading dimension rows, n_pairs = n (n + 1) / 2,
/// and is added to: it is zero on entry for D alone. c is n_det = n_alpha
/// n_beta doubles, or m (m + 1) / 2 with symmetric, where a link to a
/// determinant below the triangle reads its mirror, divided by sqrt(2) off
/// the diagonal; and with scale_off_diagonal too, each off-diagonal row is
/// multiplied by sqrt(2), so that a sum over the packed c gives each the
/// weight of itself and its mirror. Without symmetric, scale_off_diagonal is
/// ignored. One thread a row. alpha_links holds n_alpha alpha_per words and
/// beta_links n_beta beta_per; every pointer is a device pointer, and d
/// overlaps none of the others.
///
/// With a space, the rows are the space's row_pairs run over (D over the
/// extended space's rows for the sigma, the space's own for the 1-RDM), c
/// is over its read space, read_dimension doubles, and symmetric is
/// refused.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 64, an n_alpha or n_beta below 1, a symmetric layout over
/// n_alpha other than n_beta or over a space, a space whose counts are out
/// of their ranges, a negative alpha_per, beta_per, row_begin or rows, rows
/// that end past the vector's, or a null pointer but space; nothing for no
/// rows; otherwise the launch's status. Launch errors only: a fault inside
/// the kernel surfaces at the next synchronization.
fb_launch_status fb_ci_gather_d(wwr_stream stream, bool symmetric, int32_t n, int32_t n_alpha,
                                int32_t n_beta, const uint64_t *alpha_links, int32_t alpha_per,
                                const uint64_t *beta_links, int32_t beta_per,
                                const fb_ci_space *space, int32_t row_begin, int32_t rows,
                                bool scale_off_diagonal, const double *c, double *d);

/// sigma = H c from G, on stream, in doubles: for every row I of the vector,
///
///   sigma_I = e_core c_I + G_I(n_pairs) + sum s G_J(pair(p, q))
///
/// over I's alpha and beta links (p, q, J, s), since <I|E_qp|J> = <J|E_pq|I>.
/// g is rows x (n_pairs + 1), column-major at leading dimension rows, the
/// vector's every row: column pair(t, u) is G_K(tu) = 1/2 sum_vw (tu|vw)
/// D_K(vw), and the last column the one-electron term sum_vw k_vw D_K(vw).
/// With symmetric, G_J of a J below the triangle is read from its mirror's
/// row, and sigma_I is multiplied by sqrt(2) off the diagonal. sigma has c's
/// layout and length. One thread a row, each writing its own element alone.
/// The tables are as fb_ci_gather_d's; every pointer is a device pointer,
/// and sigma overlaps none of the others.
///
/// With a space, the rows are the space's row_pairs run over (the space's),
/// c and sigma are row_dimension doubles, and g is over the read space (the
/// extended space's rows): read_dimension x (n_pairs + 1) at leading
/// dimension read_dimension, G_I itself read at I's row there.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n, an
/// n_alpha or n_beta, a layout or a space as fb_ci_gather_d refuses, a
/// negative alpha_per or beta_per, or a null pointer but space; otherwise
/// the launch's status. Launch errors only: a fault inside the kernel
/// surfaces at the next synchronization.
fb_launch_status fb_ci_sigma_from_g(wwr_stream stream, bool symmetric, int32_t n, int32_t n_alpha,
                                    int32_t n_beta, const uint64_t *alpha_links, int32_t alpha_per,
                                    const uint64_t *beta_links, int32_t beta_per,
                                    const fb_ci_space *space, double e_core, const double *c,
                                    const double *g, double *sigma);

/// diag(H) of the n_alpha n_beta determinants, on stream, in doubles, by
/// Slater-Condon's rule over each determinant's occupied spin orbitals,
/// alpha ascending then beta ascending, i before j:
///
///   e_core + sum_i h_ii + sum_{i<j} ((ii|jj) - delta_{spin i, spin j} (ij|ji))
///
/// summed in that order, one thread a determinant. strings_alpha and
/// strings_beta are the two sets' bit patterns, by address, bits at or past
/// n not read. terms is n + 2 n^2 doubles: h_ii, then (ii|jj) and (ij|ji),
/// each n x n row-major over (i, j). Every pointer is a device pointer, and
/// diagonal, n_alpha n_beta doubles, overlaps none of the others.
///
/// With a space, the determinants are the rows of its row_pairs, and
/// diagonal is row_dimension doubles; its read tables are not read.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 64, an n_alpha or n_beta below 1, a space as fb_ci_gather_d
/// refuses, or a null pointer but space; otherwise the launch's status.
/// Launch errors only.
fb_launch_status fb_ci_diagonal(wwr_stream stream, int32_t n, int32_t n_alpha, int32_t n_beta,
                                const uint64_t *strings_alpha, const uint64_t *strings_beta,
                                const fb_ci_space *space, double e_core, const double *terms,
                                double *diagonal);

/// gamma, n x n, from its packed sums, on stream, in doubles:
/// packed(pair(t, u)) is sum_K c_K D_K(pair(t, u)), gamma_tt on the diagonal
/// and gamma_tu + gamma_ut = 2 gamma_tu off it. gamma is symmetric, so row-
/// and column-major agree. Both are device pointers and do not overlap.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n below 1
/// or past 64 or a null pointer; otherwise the launch's status. Launch
/// errors only.
fb_launch_status fb_ci_unpack_rdm1(wwr_stream stream, int32_t n, const double *packed,
                                   double *gamma);

/// The k symmetric-layout vectors x, m (m + 1) / 2 doubles each for
/// n_strings = m, unpacked into the k full-layout ones y, m^2 each, on
/// stream: element (a, b) of y is x's triangle element of (max, min),
/// divided by sqrt(2) off the diagonal. Both blocks are contiguous columns,
/// device pointers that do not overlap.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n_strings
/// below 1, a negative k, a grid past 2^31 - 1 blocks, or a null pointer;
/// nothing for k zero; otherwise the launch's status. Launch errors
/// only.
fb_launch_status fb_ci_unpack(wwr_stream stream, int32_t n_strings, int32_t k, const double *x,
                              double *y);

/// The k full-layout vectors x, m^2 doubles each for n_strings = m, packed
/// into the k symmetric-layout ones y, m (m + 1) / 2 each, on stream:
/// element (a, b), a > b, of y is (x(a, b) + x(b, a)) / sqrt(2), and (a, a)
/// is x(a, a). fb_ci_unpack's inverse on vectors symmetric under the swap of
/// the two strings, and its adjoint, so any x goes to the packing of its
/// symmetric part. Both blocks are contiguous columns, device pointers that
/// do not overlap.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, as fb_ci_unpack
/// does, counting y's elements; otherwise the launch's status. Launch errors
/// only.
fb_launch_status fb_ci_pack(wwr_stream stream, int32_t n_strings, int32_t k, const double *x,
                            double *y);

#ifdef __cplusplus
}
#endif
