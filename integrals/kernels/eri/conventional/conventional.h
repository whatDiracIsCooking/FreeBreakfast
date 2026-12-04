/* The conventional ERI's launch wrappers: one class of the full four-index
 * (mn|ls), spherical on all four indices, into a row batch of the packed
 * lower triangle, and one class of a scatter pass of G or X into one
 * (docs/conventional_eri.md, "The packing", "The layout", "The build").
 * No C++ bridge to fork: the C++ tree has no conventional mode, so this
 * header and conventional_launch.cu are the workspace's own, over
 * FelizJueves's eri/full_eri units (tools/emit/conventional_kernels.py).
 * fb_integrals.h includes this, and devtools/rust-bindings.py reads it into
 * fb-integrals-sys. Plain C: no templates, no vendor types.
 *
 * THE PACKING. Spherical AO pairs m >= n are numbered
 * pidx(m, n) = m (m + 1) / 2 + n, symmetric in its arguments, and
 * n_pp = n_ao (n_ao + 1) / 2 of them. A row batch [row0, row0 + n_row) of
 * the packed matrix A[pidx(m, n)][pidx(l, s)] = (mn|ls) is the dense
 * n_row x n_col rectangle, row-major, element (r, c), c <= r, at
 * (r - row0) n_col + c, n_col at least row0 + n_row; the upper half of its
 * diagonal square is neither written nor read. */
#pragma once

#include <stdint.h>

/* wwr_stream, the C ABI's stream handle (deps/WarpWraps/src/capi/gen). */
#include "common.h"

#include "fb_launch.h"
#include "primitive_pair_class_view.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The largest momentum of a shell fb_conventional_eri_class has a kernel
/// for, g: the extents of the seri table tools/emit/conventional_kernels.py
/// writes (FelizJueves's ERI_L_MAX), which conventional_launch.cu
/// static_asserts against it.
#define FB_CONVENTIONAL_MAX_MOMENTUM ((int32_t)4)

/// The fields of one shell pair, each a segment of n_pair int32s, in this
/// order: the pair's record range [rec0, rec1) among its class's records,
/// and the first spherical AO of its two shells, off_a (the shell of la)
/// and off_b (the shell of lb).
#define FB_CONVENTIONAL_PAIR_FIELDS ((int32_t)4)

/// The fields of one task (a bra shell pair crossed with a ket shell pair),
/// each a segment of n_task int32s, in this order: the bra pair's index
/// among bra_pairs and the ket pair's among ket_pairs.
#define FB_CONVENTIONAL_TASK_FIELDS ((int32_t)2)

/// The sub-tasks a launch of a deep contraction is cut toward: a launch's
/// pairs are split into sub-pairs until its tasks' work (bra records times
/// ket records) is about this many sub-tasks' worth, and a split adds at
/// most this many sub-tasks to it (docs/gpu_layer.md, "Deep
/// contractions"). Measured on the RTX 3080, ZnH2 in cc-pVDZ (#2538): its
/// Coulomb pass 34.6 s whole, 3.7 s at 10,000, 3.2 s at 30,000 and 3.1 s
/// at 100,000; each sub-task the bound adds is staged in pinned memory
/// beside every launch of a batch, so the bound is the knee.
#define FB_CONVENTIONAL_SPLIT_TARGET ((int32_t)10000)

/// Writes class (bra->la, bra->lb | ket->la, ket->lb) of the packed ERI,
/// every index a real solid harmonic, into the row batch
/// [row0, row0 + n_row) of eri, n_row x n_col doubles, on stream: the
/// generated seri<la, lb, lc, ld> (FelizJueves#768, #770), each task's
/// elements whose row is in the batch, the rest skipped.
///
/// The bra and ket records are bra's and ket's, read in place: each one's
/// zeta, p_*, pa_*, pb_* and s, n_rec long; ket's P, P - A and P - B are the
/// kernel's Q, Q - C and Q - D. bra_pairs is FB_CONVENTIONAL_PAIR_FIELDS
/// segments of n_bpair int32s, each pair's record range inside
/// [0, bra->n_rec) and its two shells' spherical blocks inside n_ao;
/// ket_pairs likewise over ket. tasks is FB_CONVENTIONAL_TASK_FIELDS
/// segments of n_task int32s, indices into the two pair tables. pidx is
/// n_ao x n_ao int32s, element m n_ao + n holding pidx(m, n). Each element
/// is added into atomically, with no bra-ket mirror, so the caller zeroes
/// the batch first; a diagonal pair (off_a == off_b) writes its lower
/// triangle alone, and a task pairing a shell pair with itself each element
/// once. Ownership is by the pairs' offsets, never their record ranges, so a
/// pair may be several rows of a table, each a sub-range of its records
/// (a sub-pair), and a task named once per sub-pair of each side adds its
/// share (FelizJueves's THE ACCUMULATION). A set of tasks that names every
/// unordered pair of shell pairs once, whole or by its sub-pairs, owns every
/// element of the batch once, so classes launched into one batch need no
/// ordering among them; a launch of whole pairs is bit-reproducible, one of
/// sub-pairs adds in the card's order. The elements no task owns are
/// untouched. Every array is device memory.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT for a null bra, ket or array (one of
/// the eleven record fields each side reads among them), a count not
/// positive (each side's n_rec among them), an n_ao whose n_pp does not
/// fit an int32, a row0 negative, a batch past n_pp, an n_col under
/// row0 + n_row, an n_row n_col or a thread count (n_task times the class's
/// threads per task) that does not fit an int32, and FB_LAUNCH_UNSUPPORTED
/// for a class with no kernel (0 <= la <= lb <= FB_CONVENTIONAL_MAX_MOMENTUM
/// and 0 <= lc <= ld <= FB_CONVENTIONAL_MAX_MOMENTUM with (la, lb) not after
/// (lc, ld) has one), each enqueueing nothing; otherwise the launch status.
/// Launch errors only: the kernel's own faults surface at the next
/// synchronization.
fb_launch_status fb_conventional_eri_class(wwr_stream stream,
                                           const fb_primitive_pair_class_view *bra,
                                           const fb_primitive_pair_class_view *ket, int32_t n_bpair,
                                           const int32_t *bra_pairs, int32_t n_kpair,
                                           const int32_t *ket_pairs, int32_t n_task,
                                           const int32_t *tasks, int32_t n_ao, const int32_t *pidx,
                                           int32_t row0, int32_t n_row, int32_t n_col, double *eri);

/// The roles of one task of a scatter pass, task-major, FB_CONVENTIONAL_ROLE_FIELDS
/// int32s a task, in this order: the block position (0..3: the bra pair's
/// shell of la, its shell of lb, the ket pair's of lc, its of ld) of the
/// target's m, n, l and s, and diag, 1 when the target's row block is its
/// column block and 0 otherwise.
#define FB_CONVENTIONAL_ROLE_FIELDS ((int32_t)5)

/// One scatter pass of class (bra->la, bra->lb | ket->la, ket->lb) into the
/// row batch [row0, row0 + n_row) of eri, n_row x n_col doubles, on stream:
/// the generated sxeri<la, lb, lc, ld> (FelizJueves#772). Each task's whole
/// shell-quartet block is evaluated, every index a real solid harmonic, and
/// its element (a, b, c, d) goes to the target ((m n), (l s)) its roles
/// name, at (max, min) of (pidx(m, n), pidx(l, s)), when m >= n, l >= s,
/// on a diag task pidx(m, n) >= pidx(l, s), and its row is in the batch:
/// scale times the integral, added atomically onto the batch, which the
/// caller zeroes before a slab's first pass. The tasks a pass's staging
/// lists (one per target block, whole or by sub-pairs as
/// fb_conventional_eri_class takes them) own every element of the batch
/// once, so its classes need no ordering among them; the passes of a slab
/// add in order.
///
/// bra, ket, bra_pairs, ket_pairs, the tasks' two index segments, pidx and
/// the batch are fb_conventional_eri_class's; roles is
/// FB_CONVENTIONAL_ROLE_FIELDS int32s per task, task-major. Every array is
/// device memory.
///
/// Returns FB_LAUNCH_INVALID_ARGUMENT and FB_LAUNCH_UNSUPPORTED as
/// fb_conventional_eri_class does, a null roles among the first, each
/// enqueueing nothing; otherwise the launch status.
/// Launch errors only: the kernel's own faults surface at the next
/// synchronization.
fb_launch_status fb_conventional_eri_pass(wwr_stream stream,
                                          const fb_primitive_pair_class_view *bra,
                                          const fb_primitive_pair_class_view *ket, int32_t n_bpair,
                                          const int32_t *bra_pairs, int32_t n_kpair,
                                          const int32_t *ket_pairs, int32_t n_task,
                                          const int32_t *tasks, const int32_t *roles, int32_t n_ao,
                                          const int32_t *pidx, int32_t row0, int32_t n_row,
                                          int32_t n_col, double scale, double *eri);

#ifdef __cplusplus
}
#endif
