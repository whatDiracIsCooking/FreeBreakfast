// The conventional ERI's launch wrappers over the generated seri<la, lb, lc,
// ld> kernels (FelizJueves#768, #770), the A pass, and sxeri<la, lb, lc, ld>
// (FelizJueves#772), the scatter passes of G and X. One source for both
// backends -- nvcc under CUDA, clang -x hip under HIP.
//
// The workspace's own, with no C++ launcher to fork (conventional.h has
// why), in the shape of the forked ones (docs/gpu_layer.md, "Layering",
// "Statuses"): extern "C", enqueue-only, a refusal split into
// FB_LAUNCH_INVALID_ARGUMENT and FB_LAUNCH_UNSUPPORTED, and the 32-bit
// extents the kernels index by refused rather than assumed. The records are
// read in place from each class's record rows (fb_primitive_pair_class_view).
// The generated kernels are sources of this library of their own
// (kernels/): kernels/seri.h declares the template, every specialization
// and seri_kernels, their [la][lb][lc][ld] table, nullptr where a class is
// not emitted, so nothing here names a class; kernels/seri_threads.h is each
// class's threads per task, FelizJueves's choice of form; kernels/sxeri.h
// and kernels/sxeri_threads.h are the same for the scatter pass. Launching a
// specialization another TU defines wants relocatable device code under
// nvcc (CMakeLists.txt).

// Standard headers, and ours (which include only standard headers), before the
// wwr headers below: under HIP the vendor runtime header they pull in must not
// precede libc++ (primitives.h has why). The kernels' header brings the
// runtime in through felizjueves/runtime.h.
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "block_params.h"
#include "primitives.h"

#include "eri/conventional/conventional.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

#include <runtime.h>

#include "eri/conventional/kernels/seri.h"
#include "eri/conventional/kernels/seri_threads.h"
#include "eri/conventional/kernels/sxeri.h"
#include "eri/conventional/kernels/sxeri_threads.h"

namespace {

// The table's extent along each of its four momenta.
constexpr size_t kExtent = FB_CONVENTIONAL_MAX_MOMENTUM + 1;

// A launch both entry points share, checked: each side's eleven record
// fields in the kernels' parameter order, the class, and the grid.
struct Checked {
  const double *b[11];
  const double *k[11];
  int32_t la, lb, lc, ld;
  uint32_t blocks;
};

// The refusals both entry points share (conventional.h), into `out`, the
// threads a task taken from `per_task`, the family's table. FB_LAUNCH_SUCCESS
// when the launch may go ahead.
fb_launch_status check(const fb_primitive_pair_class_view *bra,
                       const fb_primitive_pair_class_view *ket, const int32_t n_bpair,
                       const int32_t *bra_pairs, const int32_t n_kpair, const int32_t *ket_pairs,
                       const int32_t n_task, const int32_t *tasks, const int32_t n_ao,
                       const int32_t *pidx, const int32_t row0, const int32_t n_row,
                       const int32_t n_col, const double *eri,
                       const int32_t (&per_task)[kExtent][kExtent][kExtent][kExtent],
                       Checked &out) {
  if (bra == nullptr || ket == nullptr || bra_pairs == nullptr || ket_pairs == nullptr ||
      tasks == nullptr || pidx == nullptr || eri == nullptr || n_bpair < 1 || n_kpair < 1 ||
      n_task < 1 || n_ao < 1 || row0 < 0 || n_row < 1) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // Widened, so none of these wraps.
  const int64_t n_pp = int64_t{n_ao} * (int64_t{n_ao} + 1) / 2;
  const int64_t end = int64_t{row0} + n_row;
  if (n_pp > INT32_MAX || end > n_pp || n_col < end || int64_t{n_row} * n_col > INT32_MAX) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const double *const b[] = {bra->zeta, bra->p_x,  bra->p_y,  bra->p_z,  bra->pa_x, bra->pa_y,
                             bra->pa_z, bra->pb_x, bra->pb_y, bra->pb_z, bra->s};
  const double *const k[] = {ket->zeta, ket->p_x,  ket->p_y,  ket->p_z,  ket->pa_x, ket->pa_y,
                             ket->pa_z, ket->pb_x, ket->pb_y, ket->pb_z, ket->s};
  for (int32_t f = 0; f < 11; ++f) {
    if (b[f] == nullptr || k[f] == nullptr) {
      return FB_LAUNCH_INVALID_ARGUMENT;
    }
    out.b[f] = b[f];
    out.k[f] = k[f];
  }
  if (bra->n_rec < 1 || ket->n_rec < 1) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  out.la = bra->la;
  out.lb = bra->lb;
  out.lc = ket->la;
  out.ld = ket->lb;
  if (out.la < 0 || out.lb < out.la || out.lb > FB_CONVENTIONAL_MAX_MOMENTUM || out.lc < 0 ||
      out.ld < out.lc || out.ld > FB_CONVENTIONAL_MAX_MOMENTUM) {
    return FB_LAUNCH_UNSUPPORTED;
  }
  const int32_t threads_a_task = per_task[out.la][out.lb][out.lc][out.ld];
  if (threads_a_task < 1) {
    return FB_LAUNCH_UNSUPPORTED;
  }
  const int64_t threads = int64_t{n_task} * threads_a_task;
  if (threads > INT32_MAX) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // threads_a_task threads a task, kFourWarps to a block.
  out.blocks =
      free_breakfast::math::idivup(static_cast<uint32_t>(threads), free_breakfast::kFourWarps);
  return FB_LAUNCH_SUCCESS;
}

// Field `field` of a field-major table of `n` int32s a field.
const int32_t *field_of(const int32_t *table, const int32_t n, const int32_t field) {
  return table + (static_cast<size_t>(field) * static_cast<size_t>(n));
}

} // namespace

static_assert(std::extent_v<decltype(seri_kernels), 0> == kExtent &&
                  std::extent_v<decltype(seri_kernels), 1> == kExtent &&
                  std::extent_v<decltype(seri_kernels), 2> == kExtent &&
                  std::extent_v<decltype(seri_kernels), 3> == kExtent,
              "kernels/'s [la][lb][lc][ld] extents and FB_CONVENTIONAL_MAX_MOMENTUM disagree: "
              "rerun tools/emit/conventional_kernels.py");
static_assert(std::extent_v<decltype(seri_task_threads), 0> == kExtent &&
                  std::extent_v<decltype(seri_task_threads), 1> == kExtent &&
                  std::extent_v<decltype(seri_task_threads), 2> == kExtent &&
                  std::extent_v<decltype(seri_task_threads), 3> == kExtent,
              "kernels/seri_threads.h and FB_CONVENTIONAL_MAX_MOMENTUM disagree: "
              "rerun tools/emit/conventional_kernels.py");
static_assert(std::extent_v<decltype(sxeri_kernels), 0> == kExtent &&
                  std::extent_v<decltype(sxeri_kernels), 1> == kExtent &&
                  std::extent_v<decltype(sxeri_kernels), 2> == kExtent &&
                  std::extent_v<decltype(sxeri_kernels), 3> == kExtent,
              "kernels/sxeri.h's [la][lb][lc][ld] extents and FB_CONVENTIONAL_MAX_MOMENTUM "
              "disagree: rerun tools/emit/conventional_kernels.py");
static_assert(std::extent_v<decltype(sxeri_task_threads), 0> == kExtent &&
                  std::extent_v<decltype(sxeri_task_threads), 1> == kExtent &&
                  std::extent_v<decltype(sxeri_task_threads), 2> == kExtent &&
                  std::extent_v<decltype(sxeri_task_threads), 3> == kExtent,
              "kernels/sxeri_threads.h and FB_CONVENTIONAL_MAX_MOMENTUM disagree: "
              "rerun tools/emit/conventional_kernels.py");

extern "C" fb_launch_status
fb_conventional_eri_class(const wwr_stream stream, const fb_primitive_pair_class_view *bra,
                          const fb_primitive_pair_class_view *ket, const int32_t n_bpair,
                          const int32_t *bra_pairs, const int32_t n_kpair, const int32_t *ket_pairs,
                          const int32_t n_task, const int32_t *tasks, const int32_t n_ao,
                          const int32_t *pidx, const int32_t row0, const int32_t n_row,
                          const int32_t n_col, double *eri) {
  Checked c{};
  const fb_launch_status refused =
      check(bra, ket, n_bpair, bra_pairs, n_kpair, ket_pairs, n_task, tasks, n_ao, pidx, row0,
            n_row, n_col, eri, seri_task_threads, c);
  if (refused != FB_LAUNCH_SUCCESS) {
    return refused;
  }
  const auto kernel = seri_kernels[c.la][c.lb][c.lc][c.ld];
  if (kernel == nullptr) {
    return FB_LAUNCH_UNSUPPORTED;
  }
  const auto bp = [&](const int32_t f) { return field_of(bra_pairs, n_bpair, f); };
  const auto kp = [&](const int32_t f) { return field_of(ket_pairs, n_kpair, f); };
  const auto t = [&](const int32_t f) { return field_of(tasks, n_task, f); };
  // The C ABI's stream is the runtime's, behind a void *.
  kernel<<<c.blocks, free_breakfast::kFourWarps, 0, static_cast<wwr::wwrStream_t>(stream)>>>(
      n_task, bra->n_rec, ket->n_rec, n_bpair, n_kpair, n_ao, row0, n_row, n_col, c.b[0], c.b[1],
      c.b[2], c.b[3], c.b[4], c.b[5], c.b[6], c.b[7], c.b[8], c.b[9], c.b[10], c.k[0], c.k[1],
      c.k[2], c.k[3], c.k[4], c.k[5], c.k[6], c.k[7], c.k[8], c.k[9], c.k[10], bp(0), bp(1), bp(2),
      bp(3), kp(0), kp(1), kp(2), kp(3), t(0), t(1), pidx, eri);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_conventional_eri_pass(
    const wwr_stream stream, const fb_primitive_pair_class_view *bra,
    const fb_primitive_pair_class_view *ket, const int32_t n_bpair, const int32_t *bra_pairs,
    const int32_t n_kpair, const int32_t *ket_pairs, const int32_t n_task, const int32_t *tasks,
    const int32_t *roles, const int32_t n_ao, const int32_t *pidx, const int32_t row0,
    const int32_t n_row, const int32_t n_col, const double scale, const int32_t add, double *eri) {
  if (roles == nullptr || add < 0 || add > 1) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  Checked c{};
  const fb_launch_status refused =
      check(bra, ket, n_bpair, bra_pairs, n_kpair, ket_pairs, n_task, tasks, n_ao, pidx, row0,
            n_row, n_col, eri, sxeri_task_threads, c);
  if (refused != FB_LAUNCH_SUCCESS) {
    return refused;
  }
  const auto kernel = sxeri_kernels[c.la][c.lb][c.lc][c.ld];
  if (kernel == nullptr) {
    return FB_LAUNCH_UNSUPPORTED;
  }
  const auto bp = [&](const int32_t f) { return field_of(bra_pairs, n_bpair, f); };
  const auto kp = [&](const int32_t f) { return field_of(ket_pairs, n_kpair, f); };
  const auto t = [&](const int32_t f) { return field_of(tasks, n_task, f); };
  kernel<<<c.blocks, free_breakfast::kFourWarps, 0, static_cast<wwr::wwrStream_t>(stream)>>>(
      n_task, bra->n_rec, ket->n_rec, n_bpair, n_kpair, n_ao, row0, n_row, n_col, add, scale,
      c.b[0], c.b[1], c.b[2], c.b[3], c.b[4], c.b[5], c.b[6], c.b[7], c.b[8], c.b[9], c.b[10],
      c.k[0], c.k[1], c.k[2], c.k[3], c.k[4], c.k[5], c.k[6], c.k[7], c.k[8], c.k[9], c.k[10],
      bp(0), bp(1), bp(2), bp(3), kp(0), kp(1), kp(2), kp(3), t(0), t(1), roles, pidx, eri);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
