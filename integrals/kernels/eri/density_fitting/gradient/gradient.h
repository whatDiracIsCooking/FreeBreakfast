// The DF three-center integrals' gradient: the launch wrappers over the fully
// spherical ssgeri3<la, lb, lP> kernels and their several-density form
// ssgeri3_d6<la, lb, lP>, the workspace's own
// (tools/emit/df_gradient_kernels.py), its shape that of
// cpp-final:src/integrals/eri/density_fitting/gradient/gradient_launch.cu's
// Cartesian three_center_gradient_class as three_center.h forks its energy
// launcher, and over their uncontracted twins ssxeri3<la, lb, lP>, which the
// Hessian reads (docs/hessian.md). gradient_launch.cu defines them;
// fb_integrals.h includes this, and devtools/rust-bindings.py reads it into
// fb-integrals-sys. Plain C: no templates, no vendor types.
#pragma once

#include <stdint.h>

// wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen).
#include "common.h"

#include "fb_launch.h"
#include "primitive_pair_class_view.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The largest momentum of an orbital shell mu or nu that the derivative
/// kernels have a kernel for is g.
///
/// It is the la and lb extents of the ssgeri3, ssxeri3 and ssd2eri3 tables
/// tools/emit/df_gradient_kernels.py and tools/emit/df_hessian_kernels.py
/// write, which gradient_launch.cu and hessian_launch.cu static_assert
/// against it. The energy's FB_THREE_CENTER_MAX_MOMENTUM: every basis with
/// an energy has a gradient and a Hessian.
#define FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM ((int32_t)4)

/// The largest momentum of an auxiliary shell P the derivative kernels have a
/// kernel for, l = 8: the lP extent of the same tables, the energy's
/// FB_THREE_CENTER_AUX_MAX_MOMENTUM.
#define FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM ((int32_t)8)

/// One gradient cell (an AO shell pair crossed with an aux shell) has this
/// many fields, each a segment of n_cell int32s.
///
/// In order, they are the pair's bra record range [ab_rec0, ab_rec1) among
/// its class's records, the aux shell's record range [p_rec0, p_rec1), the
/// bra shell's, the ket shell's and the aux shell's first spherical function
/// (off_a and off_b among the n_ao, off_p among the n_aux), and the atoms of
/// the bra, the ket and the aux shell.
#define FB_THREE_CENTER_GRADIENT_CELL_FIELDS ((int32_t)10)

/// One ssgeri3 launch is cut toward this many sub-cells, one thread a
/// sub-cell: about the RTX 3080's 104,448 resident threads.
///
/// A caller cuts a launch's deep cells into sub-cells of at most W = max(1,
/// ceil(sum n_bra n_aux / T)) record products, the aux record range first,
/// then the bra range (docs/gpu_layer.md, "Deep contractions"); the kernel
/// adds, so a cell's sub-cells sum to it. The launch shape stays here, with
/// the kernel.
#define FB_THREE_CENTER_GRADIENT_CELL_TARGET ((int32_t)100000)

/// One fb_three_center_gradient_class launch takes at most this many
/// densities.
///
/// The bound is that of the generated ssgeri3_d6<la, lb, lP>, whose table
/// gradient_launch.cu reads by that name
/// (tools/emit/df_gradient_kernels.py's MAX_DENS).
#define FB_THREE_CENTER_GRADIENT_MAX_DENSITIES ((int32_t)6)

/// Adds class (cls->la, cls->lb, lp)'s share of
/// sum_mnP gamma_mnP d(mn|P)/dR into g, n_atom x 3 at 3 A + k, on stream,
/// for each of n_dens densities: gamma's d-th slab, n_ao * n_ao * n_aux
/// long, into g's, n_atom * 3 long. One density is the generated
/// ssgeri3<la, lb, lp>, and two to FB_THREE_CENTER_GRADIENT_MAX_DENSITIES
/// the generated ssgeri3_d6<la, lb, lp>, which forms each element's
/// derivative sums once for every density. One thread per cell, each
/// adding its nine sums a density (the bra's, the ket's and the aux
/// shell's atom, per axis) atomically. Each of the three centres is differentiated by its own rule
/// and none is inferred from the others, so g summed over the atoms is zero
/// only to the rounding of the adds.
///
/// gamma is in real solid harmonics on all three indices, density d's
/// element (m, n, P) at ((d n_ao + m) n_ao + n) n_aux + P, and g's (A, k)
/// at (d n_atom + A) 3 + k, n_ao the orbital basis's spherical functions
/// and n_aux the rows of the aux batch gamma holds, each cell's off_p
/// relative to that batch. A cell of two distinct shells reads both
/// gamma_mnP and gamma_nmP, and stands for both orders; a shell's pair with
/// itself reads its square block once.
///
/// The bra records are cls's, read in place: its zeta, p_*, pa_*, pb_*, s,
/// ea and eb, each cls->n_rec long. aux is FB_THREE_CENTER_AUX_FIELDS
/// segments of n_aux_rec doubles, and cells
/// FB_THREE_CENTER_GRADIENT_CELL_FIELDS segments of n_cell int32s, each cell
/// a shell pair of cls's class with an aux shell of lp, its record ranges
/// inside [0, cls->n_rec) and [0, n_aux_rec), its spherical blocks inside
/// gamma and its atoms inside [0, n_atom). g is only added to: it is zeroed
/// by the caller before the first launch of a sum. Every array is device
/// memory.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT for a null cls, a null array (one of
/// cls's thirteen it reads among them), a count not positive (cls->n_rec
/// among them), an n_dens past FB_THREE_CENTER_GRADIENT_MAX_DENSITIES or an
/// n_dens, n_ao and n_aux whose n_dens * n_ao * n_ao * n_aux, or an n_dens
/// and n_atom whose n_dens * n_atom * 3, does not fit the kernels' 32-bit
/// index, and FB_LAUNCH_UNSUPPORTED for a class with no
/// kernel (0 <= la <= lb <= FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM with
/// 0 <= lp <= FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM has one), each enqueueing
/// nothing; otherwise the launch status. Launch errors only: the kernel's
/// own faults surface at the next synchronization.
fb_launch_status fb_three_center_gradient_class(wwr_stream stream,
                                                const fb_primitive_pair_class_view *cls, int32_t lp,
                                                int32_t n_aux_rec, const double *aux,
                                                int32_t n_cell, const int32_t *cells, int32_t n_ao,
                                                int32_t n_aux, int32_t n_atom, int32_t n_dens,
                                                const double *gamma, double *g);

/// One derivative cell (an AO shell pair crossed with an aux shell) has this
/// many fields, each a segment of n_cell int32s.
///
/// They are a gradient cell's first seven, in its order
/// (FB_THREE_CENTER_GRADIENT_CELL_FIELDS), with no atoms.
#define FB_THREE_CENTER_DERIVATIVE_CELL_FIELDS ((int32_t)7)

/// One ssxeri3 launch is cut toward this many sub-cells, one thread a
/// sub-cell: about the RTX 3080's 104,448 resident threads.
///
/// A caller cuts a launch's deep cells into sub-cells of at most W = max(1,
/// ceil(sum n_bra n_aux / T)) record products, the aux record range first,
/// then the bra range (docs/gpu_layer.md, "Deep contractions"); the kernel
/// adds, so a cell's sub-cells sum to it. The launch shape stays here, with
/// the kernel.
#define FB_THREE_CENTER_DERIVATIVE_CELL_TARGET ((int32_t)100000)

/// Writes class (cls->la, cls->lb, lp)'s first-derivative three-center
/// integrals into x on stream, x(k, m, n, P) = (nabla_k m n|P), the
/// derivative on m's centre (libcint's int3c2e_ip1, -d(mn|P)/dA_k), k the
/// Cartesian axis: the generated ssxeri3<la, lb, lp>, one thread per cell.
/// The derivative on n's centre is the (n, m) slot, and the aux centre's is
/// -x(k, m, n, P) - x(k, n, m, P), which the caller forms.
///
/// x is 3 x n_row x n_ao x n_blk in real solid harmonics on all three
/// indices, the rows m in [row0, row0 + n_row) alone, element (k, m, n, P)
/// at ((k n_row + m - row0) n_ao + n) n_blk + P, n_ao the orbital basis's
/// spherical functions and n_blk the aux block's columns, each cell's off_p
/// relative to the block. row0 = 0, n_row = n_ao is the whole block. A
/// cell's (m, n) slots are written only where its m shell starts in the
/// window, its (n, m) slots only where its n shell does, so the window must
/// cut no cell's shell. A cell adds into its
/// (m, n) and (n, m) slots over its aux shell's columns with atomicAdd and
/// never zeroes them: the caller zeroes every slot it reads first. A
/// shell's pair with itself adds into its square block once. A cell may be
/// passed as sub-cells, sub-ranges of its bra and aux records with its
/// other fields copied, which sum to it (FB_THREE_CENTER_DERIVATIVE_CELL_TARGET);
/// whole cells sharing a slot would sum too. No slot outside the cells' is
/// written.
///
/// The bra records are cls's, read in place, and aux is
/// FB_THREE_CENTER_AUX_FIELDS segments of n_aux_rec doubles, as for
/// fb_three_center_gradient_class; cells is
/// FB_THREE_CENTER_DERIVATIVE_CELL_FIELDS segments of n_cell int32s, each
/// cell a shell pair of cls's class with an aux shell of lp, its record
/// ranges inside [0, cls->n_rec) and [0, n_aux_rec) and its spherical
/// blocks inside x. Every array is device memory.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT for a null cls, a null array (one of
/// cls's thirteen it reads among them), a count not positive (cls->n_rec
/// among them), a window not inside [0, n_ao) or an n_row, n_ao and n_blk
/// whose 3 * n_row * n_ao * n_blk does not fit the kernels' 32-bit index, and FB_LAUNCH_UNSUPPORTED for a class with
/// no kernel (as for fb_three_center_gradient_class), each enqueueing
/// nothing; otherwise the launch status. Launch errors only: the kernel's
/// own faults surface at the next synchronization.
fb_launch_status fb_three_center_derivative_class(wwr_stream stream,
                                                  const fb_primitive_pair_class_view *cls,
                                                  int32_t lp, int32_t n_aux_rec, const double *aux,
                                                  int32_t n_cell, const int32_t *cells,
                                                  int32_t n_ao, int32_t n_blk, int32_t row0,
                                                  int32_t n_row, double *x);

/// Writes into *bytes the per-lane stack of the kernel fb_three_center_gradient_class
/// launches for class (la, lb, lp) at n_dens densities,
/// on the current device: what a caller orders the launches of a pass by, largest
/// first, since the runtime grows a context's stack to each new largest at
/// that launch, at a cost that rises with the size (docs/memory.md, "Caps and
/// margins"). Returns FB_LAUNCH_INVALID_ARGUMENT for a null bytes or an n_dens
/// outside [1, FB_THREE_CENTER_GRADIENT_MAX_DENSITIES] and
/// FB_LAUNCH_UNSUPPORTED for a class with no kernel (as for fb_three_center_gradient_class),
/// writing nothing; otherwise the runtime's status.
fb_launch_status fb_three_center_gradient_stack(int32_t la, int32_t lb, int32_t lp, int32_t n_dens,
                                                size_t *bytes);

/// Writes into *bytes the per-lane stack of the kernel fb_three_center_derivative_class
/// launches for class (la, lb, lp),
/// on the current device: what a caller orders the launches of a pass by, largest
/// first, since the runtime grows a context's stack to each new largest at
/// that launch, at a cost that rises with the size (docs/memory.md, "Caps and
/// margins"). Returns FB_LAUNCH_INVALID_ARGUMENT for a null bytes and
/// FB_LAUNCH_UNSUPPORTED for a class with no kernel (as for fb_three_center_derivative_class),
/// writing nothing; otherwise the runtime's status.
fb_launch_status fb_three_center_derivative_stack(int32_t la, int32_t lb, int32_t lp,
                                                  size_t *bytes);

#ifdef __cplusplus
}
#endif
