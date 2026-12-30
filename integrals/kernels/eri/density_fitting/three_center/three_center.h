// The DF three-center integrals' fully spherical launch wrapper, its shape
// the C header forked from
// cpp-final:src/integrals/eri/density_fitting/three_center/three_center_bridge.h.
// three_center_launch.cu defines it; fb_integrals.h includes this, and
// devtools/rust-bindings.py reads it into fb-integrals-sys. Plain C: no
// templates, no vendor types.
#pragma once

#include <stdint.h>

// wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen).
#include "common.h"

#include "fb_launch.h"
#include "primitive_pair_class_view.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The largest momentum of an orbital shell mu or nu that
/// fb_three_center_spherical_class has a kernel for is g.
///
/// It is the la and lb extents of the ssperi3 table
/// tools/emit/packed_three_center_kernels.py writes, which
/// three_center_launch.cu static_asserts against it and against the orbital
/// basis's limit. The derivatives' limits are their own and equal
/// (FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM, gradient/gradient.h).
#define FB_THREE_CENTER_MAX_MOMENTUM ((int32_t)4)

/// The largest momentum of an auxiliary shell P that
/// fb_three_center_spherical_class has a kernel for is l = 8.
///
/// It is the lP extent of the ssperi3 table, the aux basis's limit. It is
/// above the orbital limit on purpose.
#define FB_THREE_CENTER_AUX_MAX_MOMENTUM ((int32_t)8)

/// The fields of one aux record, each a segment of n_aux_rec doubles, in this
/// order: the centre's x, y and z, the exponent alpha, and the weight
/// s = c (pi / alpha)^{3/2}.
#define FB_THREE_CENTER_AUX_FIELDS ((int32_t)5)

/// One packed cell (an AO shell pair crossed with an aux shell) has this
/// many fields, each a segment of n_cell int32s.
///
/// In order, they are the pair's bra record range [ab_rec0, ab_rec1) among
/// its class's records, the aux shell's record range [p_rec0, p_rec1), the
/// cell's destination offset dst, and its diagonal flag diag, 1 for a
/// shell's pair with itself and 0 otherwise.
#define FB_THREE_CENTER_PACKED_CELL_FIELDS ((int32_t)6)

/// One ssperi3 launch is cut toward this many sub-cells, one thread a
/// sub-cell: about the RTX 3080's 104,448 resident threads, as
/// FB_THREE_CENTER_GRADIENT_CELL_TARGET.
///
/// A caller cuts a launch's deep cells into sub-cells of at most W = max(1,
/// ceil(sum n_bra n_aux / T)) record products, the aux record range first,
/// then the bra range, dst and diag copied (docs/gpu_layer.md, "Deep
/// contractions"); the kernel adds, so a cell's sub-cells sum to it. The
/// launch shape stays here, with the kernel.
#define FB_THREE_CENTER_PACKED_CELL_TARGET ((int32_t)100000)

/// Writes class (cls->la, cls->lb, lp) of the (mu nu|Q) into the packed eri3,
/// all three indices real solid harmonics, n_col spherical bra columns of
/// n_aux doubles, n_aux the aux basis's spherical functions, on stream: the
/// generated ssperi3<la, lb, lp>, one thread per cell, each
/// cell's whole block of (2 la + 1)(2 lb + 1)(2 lp + 1) elements at its
/// destination, element (mu, nu, q) at dst + n_aux (mu (2 lb + 1) + nu) + q,
/// mu the bra shell's solid harmonic, nu the ket's and q the aux shell's,
/// each in the order m = -l ..= l (fb_basis::spherical_transform_matrix's
/// block of l, transposed). A pair whose block opens at spherical column c,
/// crossed with an aux shell whose first spherical function is off_p, has
/// dst = c n_aux + off_p. A diagonal cell (diag = 1, read only when
/// la == lb) adds its full square block, each mu > nu element into its
/// (nu, mu) mirror with the same add; any other adds its block once, with no
/// (mu, nu) mirror.
///
/// The bra records are cls's, read in place: its zeta, p_*, pa_*, pb_* and
/// s, each cls->n_rec long. aux is FB_THREE_CENTER_AUX_FIELDS segments of
/// n_aux_rec doubles, and cells FB_THREE_CENTER_PACKED_CELL_FIELDS segments
/// of n_cell int32s, each cell a shell pair of cls's class, its bra record
/// range inside [0, cls->n_rec), with an aux shell of lp, its block inside
/// eri3. Each element is an atomicAdd into eri3, which the caller zeroes first
/// (FelizJueves's THE PACKED ACCUMULATION): a cell may be launched as sub-cells,
/// sub-ranges of its bra and aux record ranges with dst and diag copied, in one
/// launch or several, and they sum to it (FB_THREE_CENTER_PACKED_CELL_TARGET).
/// A cell launched whole is one thread's adds onto zero, so a run of whole
/// cells is bit-reproducible. Every array is device memory.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT for a null cls, a null array (one of
/// cls's eleven it reads among them), a count not positive (cls->n_rec among
/// them) or an n_col and n_aux whose n_col * n_aux does not fit the kernels'
/// 32-bit index, and FB_LAUNCH_UNSUPPORTED for a class with no kernel
/// (0 <= la <= lb <= FB_THREE_CENTER_MAX_MOMENTUM with
/// 0 <= lp <= FB_THREE_CENTER_AUX_MAX_MOMENTUM has one), each enqueueing
/// nothing; otherwise the launch status. Launch errors only: the kernel's
/// own faults surface at the next synchronization.
fb_launch_status fb_three_center_spherical_class(wwr_stream stream,
                                                 const fb_primitive_pair_class_view *cls,
                                                 int32_t lp, int32_t n_aux_rec, const double *aux,
                                                 int32_t n_cell, const int32_t *cells,
                                                 int32_t n_col, int32_t n_aux, double *eri3);

#ifdef __cplusplus
}
#endif
