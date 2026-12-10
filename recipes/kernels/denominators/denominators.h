/* Amplitudes' division by their orbital-energy denominators, a
 * perturbative or Jacobi step's, ported from the CCSD prototype's
 * experimental/ccsd/ccsd.cu and hoisted from the coupled-cluster library.
 * denominators.cu defines them; fb_recipes.h includes this, and
 * devtools/rust-bindings.py reads it into fb-recipes. Plain C: no
 * templates, no vendor types. */
#pragma once

#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The singles divided in place by their denominators, on stream, in
/// doubles: for each active occupied i of n_occ and virtual a of n_vir,
///
///   t1[i, a] <- t1[i, a] / (e_i - e_a),
///
/// e_i entry i of eps_occ and e_a entry a of eps_vir, t1 n_occ x n_vir
/// row-major. A zero denominator is not detected, and gives an Inf or a NaN.
/// eps_occ, eps_vir and t1 are device pointers, and t1 overlaps neither
/// energy. One thread an element.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n_occ or
/// n_vir below 1, a null eps_occ, eps_vir or t1, or n_occ n_vir elements
/// needing more than 2^31 - 1 blocks of threads; otherwise the launch's
/// status. Launch errors only: a fault inside the kernel surfaces at the
/// next synchronization.
fb_launch_status fb_recipes_divide_t1(wwr_stream stream, int32_t n_occ, int32_t n_vir,
                                      const double *eps_occ, const double *eps_vir, double *t1);

/// The doubles divided in place by their denominators, on stream, in
/// doubles: for each active occupied i and j of n_occ and virtual a and b of
/// n_vir,
///
///   t2[i, j, a, b] <- t2[i, j, a, b] / (e_i + e_j - e_a - e_b),
///
/// the energies as fb_recipes_divide_t1's, t2 n_occ x n_occ x n_vir x n_vir
/// row-major. A zero denominator is not detected, and gives an Inf or a NaN.
/// eps_occ, eps_vir and t2 are device pointers, and t2 overlaps neither
/// energy. One thread an element.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n_occ or
/// n_vir below 1, a null eps_occ, eps_vir or t2, or n_occ^2 n_vir^2 elements
/// needing more than 2^31 - 1 blocks of threads; otherwise the launch's
/// status. Launch errors only: a fault inside the kernel surfaces at the
/// next synchronization.
fb_launch_status fb_recipes_divide_t2(wwr_stream stream, int32_t n_occ, int32_t n_vir,
                                      const double *eps_occ, const double *eps_vir, double *t2);

#ifdef __cplusplus
}
#endif
