// The launch wrappers over the emitted xsxeri<la, lb, lc, ld> (kernels/,
// FelizJueves#811) and rxsxeri<la, lb, lc, ld> (FelizJueves#813), in the
// shape of the workspace's conventional_launch.cu: extern "C",
// enqueue-only, a refusal split into FB_LAUNCH_INVALID_ARGUMENT and
// FB_LAUNCH_UNSUPPORTED, and the 32-bit extents the kernels index by
// refused rather than assumed. kernels/xsxeri.h and rxsxeri.h declare every
// specialization and xsxeri_kernels and rxsxeri_kernels, their
// [la][lb][lc][ld] tables, whose kernels take the same arguments, so one
// body serves both and nothing here names a class; each specialization is
// defined in its own unit, whose host stub nvcc's
// -static-global-template-stub=false makes visible here (build.rs).

// Standard headers, and ours, before the wwr headers below (the
// workspace's primitives.h has why).
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "block_params.h"
#include "primitives.h"

#include "xsxeri_launch.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

#include <runtime.h>

#include "rxsxeri.h"
#include "xsxeri.h"
#include "xsxeri_threads.h"

namespace {

// The table's extent along each of its four momenta.
constexpr size_t kExtent = FB_XSXERI_MAX_MOMENTUM + 1;

// The record fields each side reads, in the kernel's parameter order.
constexpr int32_t kFields = 13;

// Field `field` of a field-major table of `n` int32s a field.
const int32_t *field_of(const int32_t *table, const int32_t n, const int32_t field) {
  return table + (static_cast<size_t>(field) * static_cast<size_t>(n));
}

} // namespace

static_assert(std::extent_v<decltype(xsxeri_kernels), 0> == kExtent &&
                  std::extent_v<decltype(xsxeri_kernels), 1> == kExtent &&
                  std::extent_v<decltype(xsxeri_kernels), 2> == kExtent &&
                  std::extent_v<decltype(xsxeri_kernels), 3> == kExtent,
              "kernels/xsxeri.h's [la][lb][lc][ld] extents and FB_XSXERI_MAX_MOMENTUM "
              "disagree: rerun kernels/emit.py");
static_assert(std::extent_v<decltype(xsxeri_task_threads), 0> == kExtent &&
                  std::extent_v<decltype(xsxeri_task_threads), 1> == kExtent &&
                  std::extent_v<decltype(xsxeri_task_threads), 2> == kExtent &&
                  std::extent_v<decltype(xsxeri_task_threads), 3> == kExtent,
              "kernels/xsxeri_threads.h and FB_XSXERI_MAX_MOMENTUM disagree: "
              "rerun kernels/emit.py");
// One table type, so one body launches either form.
static_assert(std::is_same_v<decltype(rxsxeri_kernels), decltype(xsxeri_kernels)>,
              "kernels/rxsxeri.h's table and xsxeri.h's disagree: rerun kernels/emit.py");

namespace {

// Either entry's whole body: kernels is its form's table and values the
// doubles an element of its tile holds.
fb_launch_status scatter_pass(decltype(xsxeri_kernels) &kernels, const int32_t values,
                              const wwr_stream stream, const fb_primitive_pair_class_view *bra,
                              const fb_primitive_pair_class_view *ket, const int32_t n_bpair,
                              const int32_t *bra_pairs, const int32_t n_kpair,
                              const int32_t *ket_pairs, const int32_t n_task, const int32_t *tasks,
                              const int32_t *roles, const int32_t n_ao, const int32_t *pidx,
                              const int32_t row0, const int32_t n_row, const int32_t col0,
                              const int32_t n_col, const double scale, double *out) {
  if (bra == nullptr || ket == nullptr || bra_pairs == nullptr || ket_pairs == nullptr ||
      tasks == nullptr || roles == nullptr || pidx == nullptr || out == nullptr || n_bpair < 1 ||
      n_kpair < 1 || n_task < 1 || n_ao < 1 || row0 < 0 || n_row < 1 || col0 < 0 || n_col < 1) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // Widened, so none of these wraps.
  const int64_t n_pp = int64_t{n_ao} * (int64_t{n_ao} + 1) / 2;
  if (n_pp > INT32_MAX || int64_t{row0} + n_row > n_pp || int64_t{col0} + n_col > n_pp ||
      int64_t{values} * n_row * n_col > INT32_MAX) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const double *const b[kFields] = {bra->zeta, bra->p_x,  bra->p_y,  bra->p_z,  bra->pa_x,
                                    bra->pa_y, bra->pa_z, bra->pb_x, bra->pb_y, bra->pb_z,
                                    bra->s,    bra->ea,   bra->eb};
  const double *const k[kFields] = {ket->zeta, ket->p_x,  ket->p_y,  ket->p_z,  ket->pa_x,
                                    ket->pa_y, ket->pa_z, ket->pb_x, ket->pb_y, ket->pb_z,
                                    ket->s,    ket->ea,   ket->eb};
  for (int32_t f = 0; f < kFields; ++f) {
    if (b[f] == nullptr || k[f] == nullptr) {
      return FB_LAUNCH_INVALID_ARGUMENT;
    }
  }
  if (bra->n_rec < 1 || ket->n_rec < 1) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int32_t la = bra->la;
  const int32_t lb = bra->lb;
  const int32_t lc = ket->la;
  const int32_t ld = ket->lb;
  if (la < 0 || lb < la || lb > FB_XSXERI_MAX_MOMENTUM || lc < 0 || ld < lc ||
      ld > FB_XSXERI_MAX_MOMENTUM) {
    return FB_LAUNCH_UNSUPPORTED;
  }
  const auto kernel = kernels[la][lb][lc][ld];
  const int32_t threads_a_task = xsxeri_task_threads[la][lb][lc][ld];
  if (kernel == nullptr || threads_a_task < 1) {
    return FB_LAUNCH_UNSUPPORTED;
  }
  const int64_t threads = int64_t{n_task} * threads_a_task;
  if (threads > INT32_MAX) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // threads_a_task threads a task, kFourWarps to a block.
  const uint32_t blocks =
      free_breakfast::math::idivup(static_cast<uint32_t>(threads), free_breakfast::kFourWarps);
  const auto bp = [&](const int32_t f) { return field_of(bra_pairs, n_bpair, f); };
  const auto kp = [&](const int32_t f) { return field_of(ket_pairs, n_kpair, f); };
  const auto t = [&](const int32_t f) { return field_of(tasks, n_task, f); };
  // The C ABI's stream is the runtime's, behind a void *.
  kernel<<<blocks, free_breakfast::kFourWarps, 0, static_cast<wwr::wwrStream_t>(stream)>>>(
      n_task, bra->n_rec, ket->n_rec, n_bpair, n_kpair, n_ao, row0, n_row, n_col, col0, scale, b[0],
      b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], k[0], k[1], k[2],
      k[3], k[4], k[5], k[6], k[7], k[8], k[9], k[10], k[11], k[12], bp(0), bp(1), bp(2), bp(3),
      kp(0), kp(1), kp(2), kp(3), t(0), t(1), roles, pidx, out);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

} // namespace

extern "C" fb_launch_status
fb_xsxeri_pass(const wwr_stream stream, const fb_primitive_pair_class_view *bra,
               const fb_primitive_pair_class_view *ket, const int32_t n_bpair,
               const int32_t *bra_pairs, const int32_t n_kpair, const int32_t *ket_pairs,
               const int32_t n_task, const int32_t *tasks, const int32_t *roles, const int32_t n_ao,
               const int32_t *pidx, const int32_t row0, const int32_t n_row, const int32_t col0,
               const int32_t n_col, const double scale, double *out) {
  return scatter_pass(xsxeri_kernels, FB_XSXERI_VALUES, stream, bra, ket, n_bpair, bra_pairs,
                      n_kpair, ket_pairs, n_task, tasks, roles, n_ao, pidx, row0, n_row, col0,
                      n_col, scale, out);
}

extern "C" fb_launch_status
fb_rxsxeri_pass(const wwr_stream stream, const fb_primitive_pair_class_view *bra,
                const fb_primitive_pair_class_view *ket, const int32_t n_bpair,
                const int32_t *bra_pairs, const int32_t n_kpair, const int32_t *ket_pairs,
                const int32_t n_task, const int32_t *tasks, const int32_t *roles,
                const int32_t n_ao, const int32_t *pidx, const int32_t row0, const int32_t n_row,
                const int32_t col0, const int32_t n_col, const double scale, double *out) {
  return scatter_pass(rxsxeri_kernels, FB_RXSXERI_VALUES, stream, bra, ket, n_bpair, bra_pairs,
                      n_kpair, ket_pairs, n_task, tasks, roles, n_ao, pidx, row0, n_row, col0,
                      n_col, scale, out);
}
