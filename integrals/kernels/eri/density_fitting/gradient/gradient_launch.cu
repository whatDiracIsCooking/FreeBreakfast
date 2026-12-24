// The DF three-center gradient's launch wrappers over the fully spherical
// ssgeri3<la, lb, lP> kernels, their several-density form ssgeri3_d6, and their uncontracted twins ssxeri3<la, lb,
// lP>: the workspace's own, which the C++ tree does not have
// (tools/emit/df_gradient_kernels.py). One source for both backends -- nvcc
// under CUDA, clang -x hip under HIP.
//
// Its shape is forked from
// cpp-final:src/integrals/eri/density_fitting/gradient/gradient_launch.cu's
// three_center_gradient_class, rewritten as gradient.h's extern "C",
// enqueue-only launch wrappers (docs/gpu_layer.md, "Layering"), their
// refusals split into FB_LAUNCH_INVALID_ARGUMENT and FB_LAUNCH_UNSUPPORTED
// ("Statuses"), and the 32-bit extent the kernels index gamma or x by
// refused rather than assumed. The bra records are read in place, from the
// class's own record rows (fb_primitive_pair_class_view), as
// three_center_launch.cu reads them for ssperi3. gradient/kernels/ssgeri3.h
// declares the template, every specialization and ssgeri3_kernels, their
// [la][lb][lP] table, nullptr where la > lb, and ssxeri3.h ssxeri3_kernels
// likewise, so nothing here names a class: a class the table names but no
// unit defines fails to link. Launching a specialization another TU defines
// wants relocatable device code under nvcc (CMakeLists.txt).

// Standard headers, and ours (which include only standard headers), before the
// wwr headers below: under HIP the vendor runtime header they pull in must not
// precede libc++ (primitives.h has why). The kernels' header brings the
// runtime in through felizjueves/runtime.h.
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "block_params.h"
#include "primitives.h"

#include "eri/density_fitting/gradient/gradient.h"
#include "eri/density_fitting/three_center/three_center.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

#include <runtime.h>

#include "eri/density_fitting/gradient/kernels/ssgeri3.h"
#include "eri/density_fitting/gradient/kernels/ssgeri3_d6.h"
#include "eri/density_fitting/gradient/kernels/ssxeri3.h"

// The emitter reads no limit of its own: the table it wrote is held to the
// derivative limits here, g orbitals and l = 8 aux, the energy's
// (FB_THREE_CENTER_MAX_MOMENTUM, FB_THREE_CENTER_AUX_MAX_MOMENTUM).
static_assert(std::extent_v<decltype(ssgeri3_kernels), 0> ==
                      FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM + 1 &&
                  std::extent_v<decltype(ssgeri3_kernels), 1> ==
                      FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM + 1 &&
                  std::extent_v<decltype(ssgeri3_kernels), 2> ==
                      FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM + 1,
              "gradient/kernels/'s [la][lb][lP] extents and the three-center limits disagree: "
              "rerun tools/emit/df_gradient_kernels.py");
static_assert(sizeof(ssxeri3_kernels) / sizeof(ssxeri3_kernels[0][0][0]) ==
                      sizeof(ssgeri3_kernels) / sizeof(ssgeri3_kernels[0][0][0]) &&
                  std::extent_v<decltype(ssxeri3_kernels), 0> ==
                      std::extent_v<decltype(ssgeri3_kernels), 0> &&
                  std::extent_v<decltype(ssxeri3_kernels), 1> ==
                      std::extent_v<decltype(ssgeri3_kernels), 1>,
              "gradient/kernels/'s ssxeri3 and ssgeri3 tables have different extents: rerun "
              "tools/emit/df_gradient_kernels.py");
static_assert(std::extent_v<decltype(ssgeri3_d6_kernels), 0> ==
                      std::extent_v<decltype(ssgeri3_kernels), 0> &&
                  std::extent_v<decltype(ssgeri3_d6_kernels), 1> ==
                      std::extent_v<decltype(ssgeri3_kernels), 1> &&
                  std::extent_v<decltype(ssgeri3_d6_kernels), 2> ==
                      std::extent_v<decltype(ssgeri3_kernels), 2>,
              "gradient/kernels/'s ssgeri3_d6 and ssgeri3 tables have different extents: rerun "
              "tools/emit/df_gradient_kernels.py");
// The several-density table is named after its cap.
static_assert(FB_THREE_CENTER_GRADIENT_MAX_DENSITIES == 6,
              "FB_THREE_CENTER_GRADIENT_MAX_DENSITIES names ssgeri3_d6: rerun "
              "tools/emit/df_gradient_kernels.py at its MAX_DENS and include that table");

extern "C" fb_launch_status
fb_three_center_gradient_class(const wwr_stream stream, const fb_primitive_pair_class_view *cls,
                               const int32_t lp, const int32_t n_aux_rec, const double *aux,
                               const int32_t n_cell, const int32_t *cells, const int32_t n_ao,
                               const int32_t n_aux, const int32_t n_atom, const int32_t n_dens,
                               const double *gamma, double *g) {
  if (cls == nullptr || aux == nullptr || cells == nullptr || gamma == nullptr || g == nullptr ||
      n_aux_rec < 1 || n_cell < 1 || n_ao < 1 || n_aux < 1 || n_atom < 1 || n_dens < 1 ||
      n_dens > FB_THREE_CENTER_GRADIENT_MAX_DENSITIES ||
      int64_t{n_dens} * n_ao * n_ao * n_aux > INT32_MAX ||
      int64_t{n_dens} * n_atom * 3 > INT32_MAX) {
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
  // One thread per cell, kFourWarps to a block.
  const uint32_t blocks =
      free_breakfast::math::idivup(static_cast<uint32_t>(n_cell), free_breakfast::kFourWarps);
  const auto s = static_cast<wwr::wwrStream_t>(stream);
  if (n_dens == 1) {
    ssgeri3_kernels[la][lb][lp]<<<blocks, free_breakfast::kFourWarps, 0, s>>>(
        n_cell, cls->n_rec, n_aux_rec, n_ao, n_aux, n_atom, bra[0], bra[1], bra[2], bra[3], bra[4],
        bra[5], bra[6], bra[7], bra[8], bra[9], bra[10], bra[11], bra[12], a(0), a(1), a(2), a(3),
        a(4), c(0), c(1), c(2), c(3), c(4), c(5), c(6), c(7), c(8), c(9), gamma, g);
  } else {
    ssgeri3_d6_kernels[la][lb][lp]<<<blocks, free_breakfast::kFourWarps, 0, s>>>(
        n_cell, cls->n_rec, n_aux_rec, n_ao, n_aux, n_atom, n_dens, bra[0], bra[1], bra[2], bra[3],
        bra[4], bra[5], bra[6], bra[7], bra[8], bra[9], bra[10], bra[11], bra[12], a(0), a(1), a(2),
        a(3), a(4), c(0), c(1), c(2), c(3), c(4), c(5), c(6), c(7), c(8), c(9), gamma, g);
  }
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_three_center_derivative_class(
    const wwr_stream stream, const fb_primitive_pair_class_view *cls, const int32_t lp,
    const int32_t n_aux_rec, const double *aux, const int32_t n_cell, const int32_t *cells,
    const int32_t n_ao, const int32_t n_blk, const int32_t row0, const int32_t n_row, double *x) {
  if (cls == nullptr || aux == nullptr || cells == nullptr || x == nullptr || n_aux_rec < 1 ||
      n_cell < 1 || n_ao < 1 || n_blk < 1 || row0 < 0 || n_row < 1 || n_row > n_ao - row0 ||
      int64_t{3} * n_row * n_ao * n_blk > INT32_MAX) {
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
  const auto kernel = ssxeri3_kernels[la][lb][lp];
  // One thread per cell, kFourWarps to a block; each cell's off_p is relative
  // to the block, so the kernels' aux0 is 0.
  const uint32_t blocks =
      free_breakfast::math::idivup(static_cast<uint32_t>(n_cell), free_breakfast::kFourWarps);
  kernel<<<blocks, free_breakfast::kFourWarps, 0, static_cast<wwr::wwrStream_t>(stream)>>>(
      n_cell, cls->n_rec, n_aux_rec, n_ao, n_blk, 0, row0, n_row, bra[0], bra[1], bra[2], bra[3],
      bra[4], bra[5], bra[6], bra[7], bra[8], bra[9], bra[10], bra[11], bra[12], a(0), a(1), a(2),
      a(3), a(4), c(0), c(1), c(2), c(3), c(4), c(5), c(6), x);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_three_center_gradient_stack(const int32_t la, const int32_t lb,
                                                           const int32_t lp, const int32_t n_dens,
                                                           size_t *bytes) {
  if (bytes == nullptr || n_dens < 1 || n_dens > FB_THREE_CENTER_GRADIENT_MAX_DENSITIES) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (la < 0 || lb < la || lb > FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM || lp < 0 ||
      lp > FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM) {
    return FB_LAUNCH_UNSUPPORTED;
  }
  const void *const kernel = n_dens == 1
                                 ? reinterpret_cast<const void *>(ssgeri3_kernels[la][lb][lp])
                                 : reinterpret_cast<const void *>(ssgeri3_d6_kernels[la][lb][lp]);
  wwr::wwrFuncAttributes attr{};
  const wwr_status status = wwr_func_get_attributes(&attr, kernel);
  *bytes = attr.localSizeBytes;
  return static_cast<fb_launch_status>(status);
}

extern "C" fb_launch_status fb_three_center_derivative_stack(const int32_t la, const int32_t lb,
                                                             const int32_t lp, size_t *bytes) {
  if (bytes == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (la < 0 || lb < la || lb > FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM || lp < 0 ||
      lp > FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM) {
    return FB_LAUNCH_UNSUPPORTED;
  }
  const void *const kernel = reinterpret_cast<const void *>(ssxeri3_kernels[la][lb][lp]);
  wwr::wwrFuncAttributes attr{};
  const wwr_status status = wwr_func_get_attributes(&attr, kernel);
  *bytes = attr.localSizeBytes;
  return static_cast<fb_launch_status>(status);
}
