// One launch entry per class over its four emitted kernels (emit.py):
// dps_launch_<la><lb><lP>(stream, form, ...), form 0 `one`, 1 `d3`, 2 `d6`,
// 3 `floor`. The arguments are fb_three_center_gradient_class's
// (integrals/kernels/eri/density_fitting/gradient/gradient.h), the
// records, aux records and cells each one field-major block: field k of
// the bra records at bra + k n_bra_rec (13 fields, mmd_records' order),
// of the aux records at aux + k n_aux_rec (5), of the cells at
// cells + k n_cell (10). One thread a cell, four warps a block, as the
// workspace's launcher. Returns the launch's wwr_status as an int; a form
// outside 0..3 or n_dens past its kernel's cap is -1, launching nothing.
#pragma once

#include <cstddef>
#include <cstdint>

#include "block_params.h"
#include "primitives.h"

#include "runtime_api/wwr_capi_runtime_api.h"

#include <runtime.h>

#define DPS_BRA(k) (bra + static_cast<size_t>(k) * static_cast<size_t>(n_bra_rec))
#define DPS_AUX(k) (aux + static_cast<size_t>(k) * static_cast<size_t>(n_aux_rec))
#define DPS_CELL(k) (cells + static_cast<size_t>(k) * static_cast<size_t>(n_cell))
#define DPS_FIELDS                                                                                 \
  DPS_BRA(0), DPS_BRA(1), DPS_BRA(2), DPS_BRA(3), DPS_BRA(4), DPS_BRA(5), DPS_BRA(6), DPS_BRA(7),  \
      DPS_BRA(8), DPS_BRA(9), DPS_BRA(10), DPS_BRA(11), DPS_BRA(12), DPS_AUX(0), DPS_AUX(1),       \
      DPS_AUX(2), DPS_AUX(3), DPS_AUX(4), DPS_CELL(0), DPS_CELL(1), DPS_CELL(2), DPS_CELL(3),      \
      DPS_CELL(4), DPS_CELL(5), DPS_CELL(6), DPS_CELL(7), DPS_CELL(8), DPS_CELL(9), gamma, g

#define DPS_LAUNCHER(tag)                                                                          \
  extern "C" int32_t dps_launch_##tag(                                                             \
      void *stream, int32_t form, int32_t n_cell, int32_t n_bra_rec, int32_t n_aux_rec,            \
      int32_t n_ao, int32_t n_aux, int32_t n_atom, int32_t n_dens, const double *bra,              \
      const double *aux, const int32_t *cells, const double *gamma, double *g) {                   \
    const uint32_t threads = free_breakfast::kFourWarps;                                           \
    const uint32_t blocks = free_breakfast::math::idivup(static_cast<uint32_t>(n_cell), threads);  \
    const auto s = static_cast<wwr::wwrStream_t>(stream);                                          \
    switch (form) {                                                                                \
    case 0:                                                                                        \
      dps_one_##tag<<<blocks, threads, 0, s>>>(n_cell, n_bra_rec, n_aux_rec, n_ao, n_aux, n_atom,  \
                                               DPS_FIELDS);                                        \
      break;                                                                                       \
    case 1:                                                                                        \
      if (n_dens < 1 || n_dens > 3) {                                                              \
        return -1;                                                                                 \
      }                                                                                            \
      dps_d3_##tag<<<blocks, threads, 0, s>>>(n_cell, n_bra_rec, n_aux_rec, n_ao, n_aux, n_atom,   \
                                              n_dens, DPS_FIELDS);                                 \
      break;                                                                                       \
    case 2:                                                                                        \
      if (n_dens < 1 || n_dens > 6) {                                                              \
        return -1;                                                                                 \
      }                                                                                            \
      dps_d6_##tag<<<blocks, threads, 0, s>>>(n_cell, n_bra_rec, n_aux_rec, n_ao, n_aux, n_atom,   \
                                              n_dens, DPS_FIELDS);                                 \
      break;                                                                                       \
    case 3:                                                                                        \
      dps_floor_##tag<<<blocks, threads, 0, s>>>(n_cell, n_bra_rec, n_aux_rec, n_ao, n_aux,        \
                                                 n_atom, DPS_FIELDS);                              \
      break;                                                                                       \
    default:                                                                                       \
      return -1;                                                                                   \
    }                                                                                              \
    return static_cast<int32_t>(wwr_get_last_error());                                             \
  }
