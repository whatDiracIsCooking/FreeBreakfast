/* The EDIIS coefficient solve and its blend with CDIIS's: the launch
 * wrapper ediis_solve.cu defines; fb_recipes.h includes this, and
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

/// The largest history fb_ediis_solve takes. The solve enumerates the
/// 2^m - 1 faces of the simplex, each a bordered system of order at most
/// m + 1 in a thread's registers and local memory, so its cost doubles with
/// each pair: 65,535 faces at 16.
#define FB_EDIIS_SOLVE_MAX_HISTORY ((int32_t)16)

/// The EDIIS coefficients and their blend with the CDIIS ones, on stream,
/// in one block.
///
/// EDIIS (Kudin, Scuseria and Cances 2002) minimises the model energy of
/// a history of m densities D_i, their Fock matrices F_i and electronic
/// energies E_i,
///
///   E(c) = sum_i c_i E_i - 1/4 sum_ij c_i c_j tr[(F_i - F_j)(D_i - D_j)],
///
/// over the simplex c_i >= 0, sum_i c_i = 1: exact for RHF at
/// D = sum_i c_i D_i, whose energy is quadratic in D (D = 2 C C^T,
/// E = tr D (H + F) / 2), and for spin densities and their Fock matrices
/// stacked, D_i = (Da_i, Db_i) and F_i = (Fa_i, Fb_i) with each F the
/// energy's gradient in its spin's D, the trace summed over the spins.
/// energies holds the m E_i; traces the m x m tr(F_i D_j) at
/// traces[i + j ld], column-major. The minimum is found
/// exactly, by solving the stationary point of every face of the simplex
/// (2^m - 1 bordered systems, each face's coefficients summing to 1) and
/// keeping the least E(c) of those inside it; a vertex is always inside,
/// so the result is a point of the simplex. Its coefficients are written
/// to ediis, every one at least 0, and E(c) to *model.
///
/// Then the blend by the newest residual's norm, eps = sqrt(gram[newest
/// ld + newest]) / scale, the Frobenius norm of the residual a DIIS ring
/// stores scaled by scale (gram is that ring's residual Gram, of which the
/// one diagonal element is read): above ediis_above coeff becomes the
/// EDIIS coefficients, below cdiis_below it is left as it is (the CDIIS
/// coefficients it holds on entry), and between it becomes
/// w ediis + (1 - w) coeff, w = eps / ediis_above (Garza and Scuseria
/// 2012's 10 eps at their 1e-1). energies, traces, gram, coeff, ediis and
/// model are device pointers.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an m below
/// 1, an ld below m or above FB_EDIIS_SOLVE_MAX_HISTORY, a newest outside
/// 0..m-1, a scale that is not positive, thresholds not ordered
/// 0 < cdiis_below <= ediis_above, or a null pointer; otherwise the
/// launch's status. Launch errors only: a fault inside the kernel surfaces
/// at the next synchronization.
fb_launch_status fb_ediis_solve(wwr_stream stream, int32_t m, int32_t ld, int32_t newest,
                                const double *energies, const double *traces, const double *gram,
                                double scale, double cdiis_below, double ediis_above, double *coeff,
                                double *ediis, double *model);

#ifdef __cplusplus
}
#endif
