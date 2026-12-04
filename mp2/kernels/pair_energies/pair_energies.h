/* The DF-MP2 pair energies' launch wrapper: the workspace's own, with no
 * C++ ancestor. pair_energies.cu defines it; fb_mp2.h includes this, and
 * devtools/rust-bindings.py reads it into fb-mp2. Plain C: no templates, no
 * vendor types. */
#pragma once

#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The closed-shell MP2 pair energies of one block pair of occupied
/// orbitals, on stream, in doubles: for each occupied i of the ni from i0
/// and each occupied j of the nj from j0,
///
///   e_os(i, j) = sum_ab T_ab^2 / D_ab,
///   e_ss(i, j) = sum_ab T_ab (T_ab - T_ba) / D_ab,
///   D_ab = e_i + e_j - e_a - e_b,
///
/// over the n_vir virtuals a and b, e_i and e_j the entries i and j of
/// eps_occ and e_a and e_b the entries a and b of eps_vir, where T_ab = (ia|jb) is the pair's
/// n_vir x n_vir tile of v, which holds its own exchange partner,
/// (ib|ja) = T_ba. v is the block pair's integrals, column-major
/// (ni n_vir) x (nj n_vir) with leading dimension ni n_vir: (ia|jb) at row
/// a + n_vir (i - i0), column b + n_vir (j - j0). eps_occ holds n_occ
/// orbital energies and eps_vir n_vir. e_os(i, j) is written to
/// pairs[i + n_occ j] and e_ss(i, j) to pairs[n_occ^2 + i + n_occ j], pairs
/// holding 2 n_occ^2 doubles; no other element of pairs is written, and
/// neither is weighted by how often the pair counts in an energy. One
/// block of threads reduces each tile. A zero D_ab is not detected, and
/// gives an Inf or a NaN. v, eps_occ, eps_vir and pairs are device
/// pointers, and pairs overlaps none of the others.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n_occ,
/// n_vir, ni or nj below 1, a negative i0 or j0, a block that ends past
/// n_occ, ni nj past 2^31 - 1, or a null v, eps_occ, eps_vir or pairs;
/// otherwise the launch's status. Launch errors only: a fault inside the
/// kernel surfaces at the next synchronization.
fb_launch_status fb_mp2_pair_energies(wwr_stream stream, int32_t n_occ, int32_t n_vir, int32_t i0,
                                      int32_t ni, int32_t j0, int32_t nj, const double *v,
                                      const double *eps_occ, const double *eps_vir, double *pairs);

#ifdef __cplusplus
}
#endif
