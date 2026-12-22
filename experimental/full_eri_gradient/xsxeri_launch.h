/* The scatter passes on the device: the launch wrappers over the emitted
 * xsxeri<la, lb, lc, ld> (layout A) and rxsxeri<la, lb, lc, ld> (layout B)
 * of kernels/, one class of one pass of G into one tile, in the shape of
 * fb_conventional_eri_pass
 * (integrals/kernels/eri/conventional/conventional.h), whose arguments
 * they take with a column window and the tile's rectangles in place of the
 * batch. src/launch.rs declares and wraps them. Plain C. */
#pragma once

#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"
#include "primitive_pair_class_view.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The largest momentum of a shell fb_xsxeri_pass and fb_rxsxeri_pass have
/// a kernel for, f: the extents of kernels/xsxeri.h's and rxsxeri.h's
/// tables, which xsxeri_launch.cu static_asserts against it.
#define FB_XSXERI_MAX_MOMENTUM ((int32_t)3)

/// The values an element of a tile holds: four slots (m, n, l, s), three
/// directions each.
#define FB_XSXERI_VALUES ((int32_t)12)

/// The values an element of a layout B tile holds: the row pair's two
/// slots (m, n), three directions each.
#define FB_RXSXERI_VALUES ((int32_t)6)

/// One pass of class (bra->la, bra->lb | ket->la, ket->lb) into the tile
/// of packed rows [row0, row0 + n_row) by columns [col0, col0 + n_col), on
/// stream: the generated xsxeri<la, lb, lc, ld>. Each task's whole
/// spherical quartet block is differentiated by its four centres, and each
/// element its roles own adds scale times its 12 values atomically at
/// out[(3 X + k) n_row n_col + (r - row0) n_col + (c - col0)], slot X, axis
/// k, and nowhere outside the tile. On a diagonal tile (row0 == col0,
/// n_row == n_col) slots l and s are left (kernels/emit.py has the rest).
/// The caller zeroes out before a tile's first pass.
///
/// bra, ket, bra_pairs, ket_pairs, tasks, roles and pidx are
/// fb_conventional_eri_pass's, except that each view's ea and eb (the
/// records' exponents) are read too: thirteen fields a side.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT for a null bra, ket or array (one of
/// the thirteen record fields each side reads among them), a count not
/// positive (each side's n_rec, n_row and n_col among them), an n_ao whose
/// n_pp does not fit an int32, a row0 or col0 negative, a row or column
/// range past n_pp, an FB_XSXERI_VALUES n_row n_col or a thread count
/// (n_task times the class's threads per task) that does not fit an int32,
/// and FB_LAUNCH_UNSUPPORTED for a class with no kernel (0 <= la <= lb <=
/// FB_XSXERI_MAX_MOMENTUM and 0 <= lc <= ld <= FB_XSXERI_MAX_MOMENTUM with
/// (la, lb) not after (lc, ld) has one), each enqueueing nothing; otherwise
/// the launch status. Launch errors only: the kernel's own faults surface at
/// the next synchronization.
fb_launch_status fb_xsxeri_pass(wwr_stream stream, const fb_primitive_pair_class_view *bra,
                                const fb_primitive_pair_class_view *ket, int32_t n_bpair,
                                const int32_t *bra_pairs, int32_t n_kpair, const int32_t *ket_pairs,
                                int32_t n_task, const int32_t *tasks, const int32_t *roles,
                                int32_t n_ao, const int32_t *pidx, int32_t row0, int32_t n_row,
                                int32_t col0, int32_t n_col, double scale, double *out);

/// fb_xsxeri_pass in layout B: the generated rxsxeri<la, lb, lc, ld>, the
/// tile's window anywhere in the whole n_pp x n_pp square, above the
/// diagonal too. Each element its roles own, at (pidx(m, n), pidx(l, s)) as
/// the roles name m, n, l, s, adds scale times its row pair's 6 values
/// atomically at out[(3 X + k) n_row n_col + (r - row0) n_col + (c - col0)],
/// slot X of m and n, axis k, and nowhere outside the tile; the l and s
/// derivatives are not formed and diag is not read. Its arguments, and its
/// refusals with FB_RXSXERI_VALUES n_row n_col in place of
/// FB_XSXERI_VALUES's, are fb_xsxeri_pass's.
fb_launch_status fb_rxsxeri_pass(wwr_stream stream, const fb_primitive_pair_class_view *bra,
                                 const fb_primitive_pair_class_view *ket, int32_t n_bpair,
                                 const int32_t *bra_pairs, int32_t n_kpair,
                                 const int32_t *ket_pairs, int32_t n_task, const int32_t *tasks,
                                 const int32_t *roles, int32_t n_ao, const int32_t *pidx,
                                 int32_t row0, int32_t n_row, int32_t col0, int32_t n_col,
                                 double scale, double *out);

#ifdef __cplusplus
}
#endif
