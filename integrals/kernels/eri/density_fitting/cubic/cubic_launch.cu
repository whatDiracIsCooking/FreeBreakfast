// The DF three-center third derivative's launch wrapper over the fully
// spherical ssd3eri3<la, lb, lP> kernels (tools/emit/df_cubic_kernels.py).
// One source for both backends -- nvcc under CUDA, clang -x hip under HIP.
//
// Its shape is hessian/hessian_launch.cu's one derivative up: the same
// refusals (docs/gpu_layer.md, "Statuses"), the same cells and bra records
// read in place from the class's own record rows, the accumulator
// (3 n_atom)^3 instead of (3 n_atom)^2, and the 32-bit extents the kernels
// index by refused rather than assumed. The kernels take one warp per cell,
// the block cubic/kernels/ssd3eri3.h names as ssd3eri3_block_dim, and a grid
// of n_cell blocks. That header declares the template, every specialization
// and ssd3eri3_kernels, their [la][lb][lP] table, nullptr where la > lb, so
// nothing here names a class: a class the table names but no unit defines
// fails to link.

// Standard headers, and ours (which include only standard headers), before the
// wwr headers below: under HIP the vendor runtime header they pull in must not
// precede libc++ (primitives.h has why). The kernels' header brings the
// runtime in through felizjueves/runtime.h.
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "eri/density_fitting/cubic/cubic.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

#include <runtime.h>

#include "eri/density_fitting/cubic/kernels/ssd3eri3.h"

// The emitter asserts FelizJueves's d3 limits; the table it wrote is held to
// this library's here.
static_assert(
    std::extent_v<decltype(ssd3eri3_kernels), 0> == FB_THREE_CENTER_CUBIC_MAX_MOMENTUM + 1 &&
        std::extent_v<decltype(ssd3eri3_kernels), 1> == FB_THREE_CENTER_CUBIC_MAX_MOMENTUM + 1 &&
        std::extent_v<decltype(ssd3eri3_kernels), 2> == FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM + 1,
    "cubic/kernels/'s [la][lb][lP] extents and the cubic limits disagree: "
    "rerun tools/emit/df_cubic_kernels.py");

extern "C" fb_launch_status fb_three_center_cubic_class(
    const wwr_stream stream, const fb_primitive_pair_class_view *cls, const int32_t lp,
    const int32_t n_aux_rec, const double *aux, const int32_t n_cell, const int32_t *cells,
    const int32_t n_ao, const int32_t n_aux, const int32_t n_atom, const double *gamma, double *t) {
  if (cls == nullptr || aux == nullptr || cells == nullptr || gamma == nullptr || t == nullptr ||
      n_aux_rec < 1 || n_cell < 1 || n_ao < 1 || n_aux < 1 || n_atom < 1 ||
      int64_t{n_ao} * n_ao * n_aux > INT32_MAX ||
      int64_t{3} * n_atom * 3 * n_atom * 3 * n_atom > INT32_MAX) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // The bra fields the kernels read, in their parameter order.
  const double *const bra[] = {cls->zeta, cls->p_x,  cls->p_y,  cls->p_z,  cls->pa_x,
                               cls->pa_y, cls->pa_z, cls->pb_x, cls->pb_y, cls->pb_z,
                               cls->s,    cls->ea,   cls->eb};
  for (const double *field : bra) {
    if (field == nullptr) {
      return FB_LAUNCH_INVALID_ARGUMENT;
    }
  }
  if (cls->n_rec < 1) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int32_t la = cls->la;
  const int32_t lb = cls->lb;
  if (la < 0 || lb < la || lb > FB_THREE_CENTER_CUBIC_MAX_MOMENTUM || lp < 0 ||
      lp > FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM) {
    return FB_LAUNCH_UNSUPPORTED;
  }
  const auto a = [&](const int32_t field) {
    return aux + (static_cast<size_t>(field) * static_cast<size_t>(n_aux_rec));
  };
  const auto c = [&](const int32_t field) {
    return cells + (static_cast<size_t>(field) * static_cast<size_t>(n_cell));
  };
  const auto kernel = ssd3eri3_kernels[la][lb][lp];
  // One warp per cell, one cell a block.
  const dim3 block(ssd3eri3_block_dim[0], ssd3eri3_block_dim[1]);
  kernel<<<static_cast<uint32_t>(n_cell), block, 0, static_cast<wwr::wwrStream_t>(stream)>>>(
      n_cell, cls->n_rec, n_aux_rec, n_ao, n_aux, n_atom, bra[0], bra[1], bra[2], bra[3], bra[4],
      bra[5], bra[6], bra[7], bra[8], bra[9], bra[10], bra[11], bra[12], a(0), a(1), a(2), a(3),
      a(4), c(0), c(1), c(2), c(3), c(4), c(5), c(6), c(7), c(8), c(9), gamma, t);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_three_center_cubic_stack(const int32_t la, const int32_t lb,
                                                        const int32_t lp, size_t *bytes) {
  if (bytes == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (la < 0 || lb < la || lb > FB_THREE_CENTER_CUBIC_MAX_MOMENTUM || lp < 0 ||
      lp > FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM) {
    return FB_LAUNCH_UNSUPPORTED;
  }
  const void *const kernel = reinterpret_cast<const void *>(ssd3eri3_kernels[la][lb][lp]);
  wwr::wwrFuncAttributes attr{};
  const wwr_status status = wwr_func_get_attributes(&attr, kernel);
  *bytes = attr.localSizeBytes;
  return static_cast<fb_launch_status>(status);
}
