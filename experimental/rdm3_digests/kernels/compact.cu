// rdm3's column compaction (#4209, lever 5 of the acceleration page), between
// fused.cu's two tile gathers: once B = [R | W_ca | W_ac] of a tile is built
// (fb_fused_gather_b), a determinant K whose row has max |B[K, :]| < tol adds
// at most tol |L2[K]| to any element of Out, so it is dropped. The kept
// determinants' rows of B are packed in tile order, their offsets listed, and
// L2 is gathered for them alone before the bin's one gemm over the kept width.
//
// The flags are one thread a determinant; the scan that numbers the kept ones
// is one block, so the list is in ascending order and the same every run;
// nothing is atomic. Φ's max norm, the bound's max |L2| / 2, is one partial
// per block, maxed on the host. One source for both backends.

#include "block_params.h"
#include "primitives.h"

// wwr_stream and fb_launch_status.
#include "rdm/rdm.h"

#include "runtime_api/wwr_capi_runtime_api.h"

#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::rdm3_compact {

namespace {

// fused.cu's limit: B's row is 3 n² doubles.
constexpr int32_t kMaxOrbitals = 16;

__device__ uint32_t link_target(const uint64_t word) {
  return static_cast<uint32_t>(word & 0xffffffffU);
}
__device__ double link_sign(const uint64_t word) {
  return static_cast<double>(static_cast<int16_t>((word >> 32) & 0xffffU));
}

// keep[k] = 1 when max |B[k, :]| >= tol, else 0: one thread a determinant
// of the tile, B row-major width × row.
__global__ void __launch_bounds__(kFourWarps)
    flags_kernel(const int64_t row, const int32_t width, const double tol, const double *const b,
                 int32_t *const keep) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t k = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; k < width;
       k += stride) {
    const double *const from = b + (k * row);
    double big = 0.0;
    for (int64_t i = 0; i < row; ++i) {
      big = fmax(big, fabs(from[i]));
    }
    keep[k] = big >= tol ? 1 : 0;
  }
}

// index[0, kept) = the kept k in ascending order and *kept their count, by
// one block's scan over chunks of its width.
__global__ void __launch_bounds__(kFourWarps)
    scan_kernel(const int32_t width, const int32_t *const keep, int32_t *const index,
                int32_t *const kept) {
  __shared__ int32_t sums[kFourWarps];
  int32_t base = 0;
  for (int32_t chunk = 0; chunk < width; chunk += static_cast<int32_t>(blockDim.x)) {
    const int32_t k = chunk + static_cast<int32_t>(threadIdx.x);
    const int32_t mine = k < width ? keep[k] : 0;
    sums[threadIdx.x] = mine;
    __syncthreads();
    // Hillis-Steele: sums becomes the inclusive prefix of the chunk.
    for (uint32_t offset = 1; offset < blockDim.x; offset *= 2) {
      const int32_t add = threadIdx.x >= offset ? sums[threadIdx.x - offset] : 0;
      __syncthreads();
      sums[threadIdx.x] += add;
      __syncthreads();
    }
    if (mine != 0) {
      index[base + sums[threadIdx.x] - 1] = k;
    }
    base += sums[blockDim.x - 1];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    *kept = base;
  }
}

// packed[j, :] = b[index[j], :], j < *kept: one thread an element of a grid
// sized for every row, the count read on the device.
__global__ void __launch_bounds__(kFourWarps)
    pack_kernel(const int64_t row, const int32_t *const kept, const int32_t *const index,
                const double *const b, double *const packed) {
  const int64_t items = row * *kept;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < items;
       at += stride) {
    const int64_t j = at / row;
    packed[at] = b[(static_cast<int64_t>(index[j]) * row) + (at % row)];
  }
}

// fused.cu's gather_l2_kernel over the kept determinants: L2[j, rs, pq] of
// determinant begin + index[j], j < kept, the same sum in the same order.
__global__ void __launch_bounds__(kFourWarps)
    gather_l2_kernel(const int32_t n, const int32_t n_beta, const uint64_t *const alpha_links,
                     const int32_t alpha_per, const int32_t *const alpha_index,
                     const uint64_t *const beta_links, const int32_t beta_per,
                     const int32_t *const beta_index, const int32_t begin, const int32_t kept,
                     const int32_t *const index, const double *const phi, double *const l2) {
  const int64_t nn = static_cast<int64_t>(n) * n;
  const int64_t n4 = nn * nn;
  const int64_t items = n4 * kept;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < items;
       at += stride) {
    const int64_t j = at / n4;
    const int64_t rs = (at / nn) % nn;
    const int64_t pq = at % nn;
    const int64_t det = begin + static_cast<int64_t>(index[j]);
    const int64_t ka = det / n_beta;
    const int64_t kb = det % n_beta;
    double v = 0.0;
    const int32_t ea = alpha_index[(ka * nn) + rs];
    if (ea >= 0) {
      const uint64_t l = alpha_links[(ka * alpha_per) + ea];
      v += link_sign(l) * phi[(((static_cast<int64_t>(link_target(l)) * n_beta) + kb) * nn) + pq];
    }
    const int32_t eb = beta_index[(kb * nn) + rs];
    if (eb >= 0) {
      const uint64_t l = beta_links[(kb * beta_per) + eb];
      v += link_sign(l) * phi[(((ka * n_beta) + link_target(l)) * nn) + pq];
    }
    l2[at] = v;
  }
}

// partial[block] = max |x| over the block's grid-stride share of x.
__global__ void __launch_bounds__(kFourWarps)
    max_abs_kernel(const int64_t len, const double *const x, double *const partial) {
  __shared__ double big[kFourWarps];
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  double mine = 0.0;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < len;
       at += stride) {
    mine = fmax(mine, fabs(x[at]));
  }
  big[threadIdx.x] = mine;
  __syncthreads();
  for (uint32_t half = blockDim.x / 2; half > 0; half /= 2) {
    if (threadIdx.x < half) {
      big[threadIdx.x] = fmax(big[threadIdx.x], big[threadIdx.x + half]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    partial[blockIdx.x] = big[0];
  }
}

uint32_t capped(const int64_t items) {
  const int64_t wanted = math::idivup(items, int64_t{kFourWarps});
  return static_cast<uint32_t>(wanted < 1 ? 1 : (wanted > kMaxBlocks ? kMaxBlocks : wanted));
}

fb_launch_status last() {
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

} // namespace

} // namespace free_breakfast::rdm3_compact

using namespace free_breakfast::rdm3_compact;

// The tile's kept list: keep (width int32, scratch), index (width int32) and
// kept (one int32), overwritten, from B (width × 3 n² row-major); then the
// kept rows of B packed into packed (width × 3 n²) in index order. kept stays
// on the device: the caller reads it before it gathers L2.
extern "C" fb_launch_status fb_compact_columns(const wwr_stream stream, const int32_t n,
                                               const int32_t width, const double tol,
                                               const double *const b, int32_t *const keep,
                                               int32_t *const index, int32_t *const kept,
                                               double *const packed) {
  if (n < 1 || n > kMaxOrbitals || width < 1 || !(tol >= 0.0) || b == nullptr || keep == nullptr ||
      index == nullptr || kept == nullptr || packed == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const auto raw = static_cast<::wwr::wwrStream_t>(stream);
  const int64_t row = int64_t{3} * n * n;
  flags_kernel<<<capped(width), free_breakfast::kFourWarps, 0, raw>>>(row, width, tol, b, keep);
  const fb_launch_status flagged = last();
  if (flagged != FB_LAUNCH_SUCCESS) {
    return flagged;
  }
  scan_kernel<<<1, free_breakfast::kFourWarps, 0, raw>>>(width, keep, index, kept);
  const fb_launch_status scanned = last();
  if (scanned != FB_LAUNCH_SUCCESS) {
    return scanned;
  }
  // Every row may be kept, so the grid is sized by width.
  pack_kernel<<<capped(row * width), free_breakfast::kFourWarps, 0, raw>>>(row, kept, index, b,
                                                                           packed);
  return last();
}

// L2 of the kept determinants begin + index[j], j < kept, kept × n⁴
// row-major (j, rs, pq), overwritten.
extern "C" fb_launch_status
fb_compact_gather_l2(const wwr_stream stream, const int32_t n, const int32_t n_alpha,
                     const int32_t n_beta, const uint64_t *const alpha_links,
                     const int32_t alpha_per, const int32_t *const alpha_index,
                     const uint64_t *const beta_links, const int32_t beta_per,
                     const int32_t *const beta_index, const int32_t begin, const int32_t kept,
                     const int32_t *const index, const double *const phi, double *const l2) {
  if (n < 1 || n > kMaxOrbitals || n_alpha < 1 || n_beta < 1 || alpha_per < 0 || beta_per < 0 ||
      begin < 0 || kept < 0 || int64_t{begin} + kept > int64_t{n_alpha} * n_beta ||
      alpha_links == nullptr || alpha_index == nullptr || beta_links == nullptr ||
      beta_index == nullptr || index == nullptr || phi == nullptr || l2 == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (kept == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const int64_t items = int64_t{n} * n * n * n * kept;
  gather_l2_kernel<<<capped(items), free_breakfast::kFourWarps, 0,
                     static_cast<::wwr::wwrStream_t>(stream)>>>(
      n, n_beta, alpha_links, alpha_per, alpha_index, beta_links, beta_per, beta_index, begin, kept,
      index, phi, l2);
  return last();
}

// partial[0, blocks) = per-block max |x| over len doubles, overwritten;
// blocks in [1, kMaxBlocks].
extern "C" fb_launch_status fb_compact_max_abs(const wwr_stream stream, const int64_t len,
                                               const double *const x, const int32_t blocks,
                                               double *const partial) {
  if (len < 1 || x == nullptr || blocks < 1 ||
      static_cast<uint32_t>(blocks) > free_breakfast::kMaxBlocks || partial == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  max_abs_kernel<<<static_cast<uint32_t>(blocks), free_breakfast::kFourWarps, 0,
                   static_cast<::wwr::wwrStream_t>(stream)>>>(len, x, partial);
  return last();
}
