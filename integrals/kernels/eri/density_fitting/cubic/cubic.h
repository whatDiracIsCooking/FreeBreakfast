// The DF three-center integrals' third derivative: the launch wrapper over
// the fully spherical ssd3eri3<la, lb, lP> kernels
// (tools/emit/df_cubic_kernels.py), its shape hessian.h's
// fb_three_center_hessian_class one derivative up. cubic_launch.cu defines
// it; fb_integrals.h includes this, and devtools/rust-bindings.py reads it
// into fb-integrals-sys. Plain C: no templates, no vendor types.
#pragma once

#include <stdint.h>

// wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen).
#include "common.h"

#include "fb_launch.h"
#include "primitive_pair_class_view.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The largest momentum of an orbital shell mu or nu that the
/// third-derivative kernels have a kernel for is g.
///
/// It is the la and lb extents of the ssd3eri3 table
/// tools/emit/df_cubic_kernels.py writes, FelizJueves's DN_ERI3_L_MAX, which
/// cubic_launch.cu static_asserts against it. The gradient's and the
/// Hessian's (FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM, gradient/gradient.h).
#define FB_THREE_CENTER_CUBIC_MAX_MOMENTUM ((int32_t)4)
/// The largest momentum of an auxiliary shell P the third-derivative kernels
/// have a kernel for, l = 8: the lP extent of the same table, FelizJueves's
/// DN_ERI3_AUX_L_MAX.
#define FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM ((int32_t)8)

/// Adds class (cls->la, cls->lb, lp)'s share of
/// sum_mnP gamma_mnP d3(mn|P)/dR_x dR_y dR_z into t, (3 n_atom)^3 at
/// (x 3 n_atom + y) 3 n_atom + z with x = 3 A + k, on stream: the generated
/// ssd3eri3<la, lb, lp>, one warp per cell, each warp reducing the 56 sums
/// of the sorted triples over the bra's and the ket's atom and axis, forming
/// the other 109 (those with an aux slot) by d/dC = -(d/dA + d/dB), and
/// adding each of the 165, at every ordering of its triple, atomically, so t
/// is the full tensor, symmetric under any permutation of its indices. The
/// aux centre is inferred from the bra's, so t summed over the atoms on an
/// index is zero to the rounding of the adds.
///
/// Its arguments are fb_three_center_hessian_class's, h replaced by t, its
/// cells FB_THREE_CENTER_GRADIENT_CELL_FIELDS segments of n_cell int32s,
/// cut as FB_THREE_CENTER_HESSIAN_CELL_TARGET says, a cell of two distinct
/// shells standing for both orders. t is only added to: it is zeroed by the
/// caller before the first launch of a sum. Every array is device memory.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT for a null cls, a null array (one of
/// cls's thirteen it reads among them), a count not positive (cls->n_rec
/// among them), an n_ao and n_aux whose n_ao * n_ao * n_aux, or an n_atom
/// whose (3 n_atom)^3, does not fit the kernels' 32-bit index, and
/// FB_LAUNCH_UNSUPPORTED for a class with no kernel
/// (0 <= la <= lb <= FB_THREE_CENTER_CUBIC_MAX_MOMENTUM with
/// 0 <= lp <= FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM has one), each
/// enqueueing nothing; otherwise the launch status. Launch errors only: the
/// kernel's own faults surface at the next synchronization.
fb_launch_status fb_three_center_cubic_class(wwr_stream stream,
                                             const fb_primitive_pair_class_view *cls, int32_t lp,
                                             int32_t n_aux_rec, const double *aux, int32_t n_cell,
                                             const int32_t *cells, int32_t n_ao, int32_t n_aux,
                                             int32_t n_atom, const double *gamma, double *t);

/// Writes into *bytes the per-lane stack of the kernel fb_three_center_cubic_class
/// launches for class (la, lb, lp),
/// on the current device: what a caller orders the launches of a pass by, largest
/// first, since the runtime grows a context's stack to each new largest at
/// that launch, at a cost that rises with the size (docs/memory.md, "Caps and
/// margins"). Returns FB_LAUNCH_INVALID_ARGUMENT for a null bytes and
/// FB_LAUNCH_UNSUPPORTED for a class with no kernel (as for fb_three_center_cubic_class),
/// writing nothing; otherwise the runtime's status.
fb_launch_status fb_three_center_cubic_stack(int32_t la, int32_t lb, int32_t lp, size_t *bytes);

#ifdef __cplusplus
}
#endif
