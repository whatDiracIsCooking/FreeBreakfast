// The DF three-center second derivative's launch wrapper over the fully
// spherical ssd2eri3<la, lb, lP> kernels and their several-density form
// ssd2eri3_d6: the workspace's own, which the C++
// tree does not have (tools/emit/df_hessian_kernels.py). One source for both
// backends -- nvcc under CUDA, clang -x hip under HIP.
//
// Its shape is forked from
// cpp-final:src/integrals/eri/density_fitting/hessian/hessian_launch.cu's
// three_center_hessian_class, rewritten as gradient/gradient_launch.cu
// rewrote the gradient's, one derivative up: the same refusals
// (docs/gpu_layer.md, "Statuses"), the same cells, the bra records read in
// place from the class's own record rows, the accumulator (3 n_atom)^2
// instead of 3 n_atom, and the 32-bit extents the kernels index by refused
// rather than assumed. The kernels take one warp per cell, the
// block hessian/kernels/ssd2eri3.h names as ssd2eri3_block_dim, and a grid of
// n_cell blocks. That header declares the template, every specialization and
// ssd2eri3_kernels, their [la][lb][lP] table, nullptr where la > lb, so
// nothing here names a class: a class the table names but no unit defines
// fails to link.

// Standard headers, and ours (which include only standard headers), before the
// wwr headers below: under HIP the vendor runtime header they pull in must not
// precede libc++ (primitives.h has why). The kernels' header brings the
// runtime in through felizjueves/runtime.h.
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "eri/density_fitting/gradient/gradient.h"
#include "eri/density_fitting/hessian/hessian.h"
#include "eri/density_fitting/three_center/three_center.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

#include <runtime.h>

#include "eri/density_fitting/hessian/kernels/ssd2eri3.h"
#include "eri/density_fitting/hessian/kernels/ssd2eri3_d6.h"

// The emitter reads no limit of its own: the table it wrote is held to the
// derivative limits here (gradient/gradient.h), so the second derivative
// covers every class the gradient does, and the energy's.
static_assert(std::extent_v<decltype(ssd2eri3_kernels), 0> ==
                      FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM + 1 &&
                  std::extent_v<decltype(ssd2eri3_kernels), 1> ==
                      FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM + 1 &&
                  std::extent_v<decltype(ssd2eri3_kernels), 2> ==
                      FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM + 1,
              "hessian/kernels/'s [la][lb][lP] extents and the three-center limits disagree: "
              "rerun tools/emit/df_hessian_kernels.py");
static_assert(std::extent_v<decltype(ssd2eri3_d6_kernels), 0> ==
                      std::extent_v<decltype(ssd2eri3_kernels), 0> &&
                  std::extent_v<decltype(ssd2eri3_d6_kernels), 1> ==
                      std::extent_v<decltype(ssd2eri3_kernels), 1> &&
                  std::extent_v<decltype(ssd2eri3_d6_kernels), 2> ==
                      std::extent_v<decltype(ssd2eri3_kernels), 2>,
              "hessian/kernels/'s ssd2eri3_d6 and ssd2eri3 tables have different extents: rerun "
              "tools/emit/df_hessian_kernels.py");
// The several-density table is named after its cap.
static_assert(FB_THREE_CENTER_HESSIAN_MAX_DENSITIES == 6,
              "FB_THREE_CENTER_HESSIAN_MAX_DENSITIES names ssd2eri3_d6: rerun "
              "tools/emit/df_hessian_kernels.py at its MAX_DENS and include that table");

extern "C" fb_launch_status
fb_three_center_hessian_class(const wwr_stream stream, const fb_primitive_pair_class_view *cls,
                              const int32_t lp, const int32_t n_aux_rec, const double *aux,
                              const int32_t n_cell, const int32_t *cells, const int32_t n_ao,
                              const int32_t n_aux, const int32_t n_atom, const int32_t n_dens,
                              const double *gamma, double *h) {
  if (cls == nullptr || aux == nullptr || cells == nullptr || gamma == nullptr || h == nullptr ||
      n_aux_rec < 1 || n_cell < 1 || n_ao < 1 || n_aux < 1 || n_atom < 1 || n_dens < 1 ||
      n_dens > FB_THREE_CENTER_HESSIAN_MAX_DENSITIES ||
      int64_t{n_dens} * n_ao * n_ao * n_aux > INT32_MAX ||
      int64_t{n_dens} * 3 * n_atom * 3 * n_atom > INT32_MAX) {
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
  if (la < 0 || lb < la || lb > FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM || lp < 0 ||
      lp > FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM) {
    return FB_LAUNCH_UNSUPPORTED;
  }
  const auto a = [&](const int32_t field) {
    return aux + (static_cast<size_t>(field) * static_cast<size_t>(n_aux_rec));
  };
  const auto c = [&](const int32_t field) {
    return cells + (static_cast<size_t>(field) * static_cast<size_t>(n_cell));
  };
  // One warp per cell, one cell a block.
  const dim3 block(ssd2eri3_block_dim[0], ssd2eri3_block_dim[1]);
  const auto s = static_cast<wwr::wwrStream_t>(stream);
  const auto grid = static_cast<uint32_t>(n_cell);
  if (n_dens == 1) {
    ssd2eri3_kernels[la][lb][lp]<<<grid, block, 0, s>>>(
        n_cell, cls->n_rec, n_aux_rec, n_ao, n_aux, n_atom, bra[0], bra[1], bra[2], bra[3], bra[4],
        bra[5], bra[6], bra[7], bra[8], bra[9], bra[10], bra[11], bra[12], a(0), a(1), a(2), a(3),
        a(4), c(0), c(1), c(2), c(3), c(4), c(5), c(6), c(7), c(8), c(9), gamma, h);
  } else {
    ssd2eri3_d6_kernels[la][lb][lp]<<<grid, block, 0, s>>>(
        n_cell, cls->n_rec, n_aux_rec, n_ao, n_aux, n_atom, n_dens, bra[0], bra[1], bra[2], bra[3],
        bra[4], bra[5], bra[6], bra[7], bra[8], bra[9], bra[10], bra[11], bra[12], a(0), a(1), a(2),
        a(3), a(4), c(0), c(1), c(2), c(3), c(4), c(5), c(6), c(7), c(8), c(9), gamma, h);
  }
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_three_center_hessian_stack(const int32_t la, const int32_t lb,
                                                          const int32_t lp, const int32_t n_dens,
                                                          size_t *bytes) {
  if (bytes == nullptr || n_dens < 1 || n_dens > FB_THREE_CENTER_HESSIAN_MAX_DENSITIES) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (la < 0 || lb < la || lb > FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM || lp < 0 ||
      lp > FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM) {
    return FB_LAUNCH_UNSUPPORTED;
  }
  const void *const kernel = n_dens == 1
                                 ? reinterpret_cast<const void *>(ssd2eri3_kernels[la][lb][lp])
                                 : reinterpret_cast<const void *>(ssd2eri3_d6_kernels[la][lb][lp]);
  wwr::wwrFuncAttributes attr{};
  const wwr_status status = wwr_func_get_attributes(&attr, kernel);
  *bytes = attr.localSizeBytes;
  return static_cast<fb_launch_status>(status);
}
