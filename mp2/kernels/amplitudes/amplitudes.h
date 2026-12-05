/* The DF-MP2 density and response phases' launch wrappers, a row of tiles
 * turned in place: the workspace's own, with no C++ ancestor. amplitudes.cu defines
 * them; fb_mp2.h includes this, and devtools/rust-bindings.py reads it into
 * fb-mp2. Plain C: no templates, no vendor types. */
#pragma once

#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// A block pair of a row of (ia|jb) turned in place into the closed-shell
/// MP2 amplitudes' spin-adapted form, on stream, in doubles: for each
/// occupied i of the ni from i0 and each occupied j of the nj from j0,
///
///   T_ab <- (2 T_ab - T_ba) / D_ab,   D_ab = e_i + e_j - e_a - e_b,
///
/// over the n_vir virtuals a and b, e_i and e_j the entries i and j of
/// eps_occ and e_a and e_b the entries a and b of eps_vir, where T_ab =
/// (ia|jb) is the pair's n_vir x n_vir tile of row, which holds its own
/// exchange partner, (ib|ja) = T_ba. row is the ni orbitals' integrals
/// against every occupied orbital, ni n_occ tiles, each contiguous and
/// column-major: (ia|jb) at a + n_vir (b + n_vir (j + n_occ (i - i0))).
/// eps_occ holds n_occ orbital energies and eps_vir n_vir. Only the tiles
/// of the nj orbitals from j0 are read or written. One block of threads
/// turns each tile. A zero D_ab is not detected, and gives an Inf or a NaN.
/// row, eps_occ and eps_vir are device pointers, and row overlaps neither
/// of the others.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n_occ,
/// n_vir, ni or nj below 1, a negative i0 or j0, a block that ends past
/// n_occ, ni nj past 2^31 - 1, or a null eps_occ, eps_vir or row;
/// otherwise the launch's status. Launch errors only: a fault inside the
/// kernel surfaces at the next synchronization.
fb_launch_status fb_mp2_amplitudes(wwr_stream stream, int32_t n_occ, int32_t n_vir, int32_t i0,
                                   int32_t ni, int32_t j0, int32_t nj, const double *eps_occ,
                                   const double *eps_vir, double *row);

/// n_tiles tiles of spin-adapted amplitudes turned in place into the
/// factors of the unrelaxed density, on stream, in doubles: with
/// c = sqrt(3) / 6,
///
///   X_ab <- (1/2 + c) T_ab + (1/2 - c) T_ba
///
/// over the n_vir virtuals a and b of each tile, so that with t the
/// amplitudes the tiles were made from, T = 2 t - t^T, the sums over a
/// tile's elements obey sum_ab X_ab X'_ab = sum_ab t_ab T'_ab for any two
/// tiles, and X X^T is t T^T less a term that changes sign with the tile's
/// transpose. tiles holds n_tiles contiguous n_vir x n_vir tiles, element
/// (a, b) of tile k at a + n_vir (b + n_vir k). One block of threads turns
/// each tile. tiles is a device pointer.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n_vir or
/// n_tiles below 1 or a null tiles; otherwise the launch's status. Launch
/// errors only: a fault inside the kernel surfaces at the next
/// synchronization.
fb_launch_status fb_mp2_density_factors(wwr_stream stream, int32_t n_vir, int32_t n_tiles,
                                        double *tiles);

/// A block pair of a row of tiles turned in place into a combination of
/// each tile and its transpose, on stream, in doubles: for each occupied i
/// of the ni from i0 and each occupied j of the nj from j0,
///
///   T_ab <- (direct T_ab + exchange T_ba) / D_ab
///
/// over the n_vir virtuals a and b of the pair's n_vir x n_vir tile of
/// row, laid out as fb_mp2_amplitudes' row: ni n_occ contiguous
/// column-major tiles, element (a, b) of the tile of i and j at
/// a + n_vir (b + n_vir (j + n_occ (i - i0))). With eps_occ and eps_vir
/// both device pointers, D_ab = e_i + e_j - e_a - e_b as in
/// fb_mp2_amplitudes, eps_occ holding n_occ orbital energies and eps_vir
/// n_vir; with both null, D_ab is one and no energy is read. Only the
/// tiles of the nj orbitals from j0 are read or written. One block of
/// threads turns each tile, by the kernel fb_mp2_amplitudes launches at
/// direct 2 and exchange -1. A zero D_ab is not detected, and gives an Inf
/// or a NaN. row is a device pointer, and overlaps neither energy.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n_occ,
/// n_vir, ni or nj below 1, a negative i0 or j0, a block that ends past
/// n_occ, ni nj past 2^31 - 1, one energy null and the other not, or a
/// null row; otherwise the launch's status. Launch errors only: a fault
/// inside the kernel surfaces at the next synchronization.
fb_launch_status fb_mp2_combine_tiles(wwr_stream stream, int32_t n_occ, int32_t n_vir, int32_t i0,
                                      int32_t ni, int32_t j0, int32_t nj, double direct,
                                      double exchange, const double *eps_occ, const double *eps_vir,
                                      double *row);

#ifdef __cplusplus
}
#endif
