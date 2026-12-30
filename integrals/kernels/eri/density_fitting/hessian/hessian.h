// The DF three-center integrals' second derivative: the launch wrapper over
// the fully spherical ssd2eri3<la, lb, lP> kernels and their several-density
// form ssd2eri3_d6<la, lb, lP>, the workspace's own
// (tools/emit/df_hessian_kernels.py), its shape gradient.h's
// fb_three_center_gradient_class one derivative up. hessian_launch.cu
// defines it; fb_integrals.h includes this, and devtools/rust-bindings.py
// reads it into fb-integrals-sys. Plain C: no templates, no vendor types.
#pragma once

#include <stdint.h>

// wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen).
#include "common.h"

#include "fb_launch.h"
#include "primitive_pair_class_view.h"

#ifdef __cplusplus
extern "C" {
#endif

/// One ssd2eri3 launch is cut toward this many sub-cells, one warp a
/// sub-cell: 3,125 warps, the same ~100,000 threads as
/// FB_THREE_CENTER_GRADIENT_CELL_TARGET.
///
/// A caller cuts a launch's deep cells as that constant says
/// (docs/gpu_layer.md, "Deep contractions"); the kernel adds, so a cell's
/// sub-cells sum to it.
#define FB_THREE_CENTER_HESSIAN_CELL_TARGET ((int32_t)3125)

/// One fb_three_center_hessian_class launch takes at most this many
/// densities.
///
/// The bound is that of the generated ssd2eri3_d6<la, lb, lP>, whose table
/// hessian_launch.cu reads by that name (tools/emit/df_hessian_kernels.py's
/// MAX_DENS, the gradient's).
#define FB_THREE_CENTER_HESSIAN_MAX_DENSITIES ((int32_t)6)

/// Adds class (cls->la, cls->lb, lp)'s share of
/// sum_mnP gamma_mnP d2(mn|P)/dR_x dR_y into h, 3 n_atom x 3 n_atom at
/// x 3 n_atom + y with x = 3 A + k, on stream, for each of n_dens
/// densities: gamma's d-th slab, n_ao * n_ao * n_aux long, into h's,
/// (3 n_atom)^2 long. One density is the generated ssd2eri3<la, lb, lp>,
/// and two to FB_THREE_CENTER_HESSIAN_MAX_DENSITIES the generated
/// ssd2eri3_d6<la, lb, lp>, which forms each element's contractions once
/// for every density. One warp per cell, each warp reducing its 45 sums a
/// density (the bra's, the ket's and the aux shell's atom, per pair of
/// axes) and adding them, and their mirrors, atomically. Each of the three centres is
/// differentiated by its own rule and none is inferred from the others, so
/// a row of h summed over the atoms is zero only to the rounding of the
/// adds.
///
/// Its arguments are fb_three_center_gradient_class's, g replaced by h:
/// gamma in real solid harmonics on all three indices, density d's element
/// (m, n, P) at ((d n_ao + m) n_ao + n) n_aux + P, and h's (x, y) at
/// (d 3 n_atom + x) 3 n_atom + y; the bra records cls's, read in place; aux
/// FB_THREE_CENTER_AUX_FIELDS segments of n_aux_rec doubles; and cells
/// FB_THREE_CENTER_GRADIENT_CELL_FIELDS segments of n_cell int32s, each cell
/// a shell pair of cls's class with an aux shell of lp, its record ranges
/// inside [0, cls->n_rec) and [0, n_aux_rec), its spherical blocks inside
/// gamma and its atoms inside [0, n_atom). A cell of two distinct shells
/// stands for both orders. h is only added to: it is zeroed by the caller
/// before the first launch of a sum. Every array is device memory.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT for a null cls, a null array (one of
/// cls's thirteen it reads among them), a count not positive (cls->n_rec
/// among them), an n_dens past FB_THREE_CENTER_HESSIAN_MAX_DENSITIES, or an
/// n_dens, n_ao and n_aux whose n_dens * n_ao * n_ao * n_aux, or an n_dens
/// and n_atom whose n_dens * (3 n_atom)^2, does not fit the kernels' 32-bit
/// index, and
/// FB_LAUNCH_UNSUPPORTED for a class with no kernel
/// (0 <= la <= lb <= FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM with
/// 0 <= lp <= FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM has one), each enqueueing
/// nothing; otherwise the launch status. Launch errors only: the kernel's
/// own faults surface at the next synchronization.
fb_launch_status fb_three_center_hessian_class(wwr_stream stream,
                                               const fb_primitive_pair_class_view *cls, int32_t lp,
                                               int32_t n_aux_rec, const double *aux, int32_t n_cell,
                                               const int32_t *cells, int32_t n_ao, int32_t n_aux,
                                               int32_t n_atom, int32_t n_dens, const double *gamma,
                                               double *h);

/// Writes into *bytes the per-lane stack of the kernel fb_three_center_hessian_class
/// launches for class (la, lb, lp) at n_dens densities,
/// on the current device: what a caller orders the launches of a pass by, largest
/// first, since the runtime grows a context's stack to each new largest at
/// that launch, at a cost that rises with the size (docs/memory.md, "Caps and
/// margins"). Returns FB_LAUNCH_INVALID_ARGUMENT for a null bytes or an n_dens
/// outside [1, FB_THREE_CENTER_HESSIAN_MAX_DENSITIES] and
/// FB_LAUNCH_UNSUPPORTED for a class with no kernel (as for fb_three_center_hessian_class),
/// writing nothing; otherwise the runtime's status.
fb_launch_status fb_three_center_hessian_stack(int32_t la, int32_t lb, int32_t lp, int32_t n_dens,
                                               size_t *bytes);

#ifdef __cplusplus
}
#endif
