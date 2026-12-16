// The combined forward pipeline (#4210): the glue that lets levers 1 to 5 sit
// in one rdm3 and one trans_rdm3. fused.cu's one-hop gathers and scatter,
// reshaped where a second lever changes them; everything else the bin calls
// from the merged prototypes by its own name.
//
// - combined_gather_b: fused.cu's B = [R | W_ca | W_ac] gather, with column k
//   either determinant begin + k or, under the spin fold (lever 1), triangle
//   element begin + k (ci_symmetric.h's order), each off-diagonal column
//   times sqrt(2); and for trans_rdm3, R alone (n² rows, from the ket), since
//   it has no W.
// - combined_gather_l2: fused.cu's one-hop L2 gather from Φ's rows, over the
//   fold's triangle or the determinants, over a kept list (lever 5) or the
//   whole tile, and under the pair wedge (lever 2) writing only the rows
//   (pq) >= (rs), rs-major (row o(rs) + pq - rs, o(rs) = rs n² - rs (rs - 1)
//   / 2), so a warp still reads a contiguous run of one of Φ's rows. That is
//   pair_wedge.cu's pack folded into the gather: no full L2 is written.
// - combined_scatter: Out's columns into the n⁶ tensors (no wedge) or into
//   pair_wedge.cu's pq-major packed wedge (row pq (pq + 1) / 2 + rs), for one
//   or three row blocks of Out; pair_wedge.cu's dm2 and rebuild take it from
//   there.
// - combined_compact_columns: compact.cu's flags, scan and pack over a row of
//   any length, for trans_rdm3's n²-row B (compact.cu's takes 3 n²).
//
// Nothing is atomic and every element's sum has one order: the alpha links
// in table order, then the beta links. One source for both backends.

#include "block_params.h"
#include "primitives.h"

#include "ci_symmetric.h"

// wwr_stream and fb_launch_status.
#include "rdm/rdm.h"

#include "runtime_api/wwr_capi_runtime_api.h"

#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::rdm3_combined {

namespace {

using free_breakfast::ci::device::kSqrt2;
using free_breakfast::ci::device::triangle_strings;

// fused.cu's limit: B's row of one determinant, 3 n² doubles, four warps' of
// it in shared memory.
constexpr int32_t kMaxOrbitals = 16;

__device__ uint32_t link_target(const uint64_t word) {
  return static_cast<uint32_t>(word & 0xffffffffU);
}
__device__ double link_sign(const uint64_t word) {
  return static_cast<double>(static_cast<int16_t>((word >> 32) & 0xffffU));
}
__device__ int32_t link_p(const uint64_t word) {
  return static_cast<int32_t>((word >> 48) & 0xffU);
}
__device__ int32_t link_q(const uint64_t word) {
  return static_cast<int32_t>(word >> 56);
}
__device__ bool link_inside(const uint64_t word, const int32_t count, const int32_t n) {
  return link_target(word) < static_cast<uint32_t>(count) && link_p(word) < n && link_q(word) < n;
}

// The triangle index of the pair (w, u), either order.
__device__ int64_t tri(const int64_t w, const int64_t u) {
  return w >= u ? ((w * (w + 1)) / 2) + u : ((u * (u + 1)) / 2) + w;
}

// The strings (ka, kb) of column element e, and the column's weight: the
// determinant e over m beta strings, or the fold's triangle element e.
__device__ double strings_of(const bool fold, const int32_t m, const int32_t e, int32_t &ka,
                             int32_t &kb) {
  if (fold) {
    triangle_strings(e, ka, kb);
    return ka != kb ? kSqrt2 : 1.0;
  }
  ka = e / m;
  kb = e % m;
  return 1.0;
}

// The rs-major wedge row of (pq, rs), pq >= rs, over nn = n² pairs.
__device__ int64_t rs_major(const int64_t nn, const int64_t pq, const int64_t rs) {
  return (rs * nn) - ((rs * (rs - 1)) / 2) + (pq - rs);
}

// fused.cu's gather_b_kernel over one set of m strings for both spins, its
// column k element begin + k (the fold's triangle, scaled), with W or R
// alone: rows = 3 n² or n².
__global__ void __launch_bounds__(kFourWarps)
    gather_b_kernel(const int32_t n, const int32_t m, const uint64_t *const links,
                    const int32_t per, const int32_t begin, const int32_t width, const bool fold,
                    const bool with_w, const double *const c, const double *const phi_tilde,
                    double *const b) {
  extern __shared__ double rows[]; // dynamic-smem-ok: n is known at run time
  const int64_t nn = static_cast<int64_t>(n) * n;
  const int64_t row_len = with_w ? 3 * nn : nn;
  const int64_t t_pairs = (static_cast<int64_t>(n) * (n + 1)) / 2;
  const int32_t lane = static_cast<int32_t>(threadIdx.x % kWarpSize);
  const int32_t warp_in_block = static_cast<int32_t>(threadIdx.x / kWarpSize);
  double *const row = rows + (warp_in_block * row_len);
  const int64_t warps = (static_cast<int64_t>(gridDim.x) * blockDim.x) / kWarpSize;
  // R's term is the last of 2 n + 1 with W, the only one without.
  const int32_t first = with_w ? 0 : 2 * n;
  const int32_t terms = (2 * n) + 1;
  for (int64_t k = ((static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x) / kWarpSize;
       k < width; k += warps) {
    for (int64_t i = lane; i < row_len; i += kWarpSize) {
      row[i] = 0.0;
    }
    __syncwarp();
    int32_t ka = 0;
    int32_t kb = 0;
    const double scale = strings_of(fold, m, begin + static_cast<int32_t>(k), ka, kb);
    const auto add = [&](const uint64_t l, const int64_t target) {
      const double s = link_sign(l);
      const int64_t p = link_p(l);
      const int64_t q = link_q(l);
      const double *const tilde = phi_tilde + (target * t_pairs);
      for (int32_t i = first + lane; i < terms; i += static_cast<int32_t>(kWarpSize)) {
        if (i < n) {
          row[nn + (q * n) + i] += s * tilde[tri(i, p)];
        } else if (i < 2 * n) {
          const int64_t t = i - n;
          row[(2 * nn) + (t * n) + p] += s * tilde[tri(t, q)];
        } else {
          row[(q * n) + p] += s * c[target];
        }
      }
    };
    const uint64_t *const a = links + (static_cast<int64_t>(ka) * per);
    for (int32_t e = 0; e < per; ++e) {
      const uint64_t l = a[e];
      if (link_inside(l, m, n)) {
        add(l, (static_cast<int64_t>(link_target(l)) * m) + kb);
      }
    }
    const uint64_t *const bl = links + (static_cast<int64_t>(kb) * per);
    for (int32_t e = 0; e < per; ++e) {
      const uint64_t l = bl[e];
      if (link_inside(l, m, n)) {
        add(l, (static_cast<int64_t>(ka) * m) + link_target(l));
      }
    }
    __syncwarp();
    double *const out = b + (k * row_len);
    for (int64_t i = lane; i < row_len; i += kWarpSize) {
      out[i] = scale * row[i];
    }
    __syncwarp();
  }
}

// fused.cu's gather_l2_kernel: L2[j, row(rs, pq)] = <c| E_pq E_rs |K> of
// column element begin + (list ? list[j] : j), j < count, times the fold's
// weight; the row rs n² + pq of n⁴, or under the wedge, for pq >= rs alone,
// the rs-major wedge row. One thread an element, pq fastest.
__global__ void __launch_bounds__(kFourWarps)
    gather_l2_kernel(const int32_t n, const int32_t m, const uint64_t *const links,
                     const int32_t per, const int32_t *const index, const int32_t begin,
                     const int32_t count, const int32_t *const list, const bool fold,
                     const bool wedge, const double *const phi, double *const l2) {
  const int64_t nn = static_cast<int64_t>(n) * n;
  const int64_t n4 = nn * nn;
  const int64_t row_len = wedge ? (nn * (nn + 1)) / 2 : n4;
  const int64_t items = n4 * count;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < items;
       at += stride) {
    const int64_t j = at / n4;
    const int64_t rs = (at / nn) % nn;
    const int64_t pq = at % nn;
    if (wedge && pq < rs) {
      continue;
    }
    const int32_t e = begin + (list != nullptr ? list[j] : static_cast<int32_t>(j));
    int32_t ka = 0;
    int32_t kb = 0;
    const double scale = strings_of(fold, m, e, ka, kb);
    double v = 0.0;
    const int32_t ea = index[(static_cast<int64_t>(ka) * nn) + rs];
    if (ea >= 0) {
      const uint64_t l = links[(static_cast<int64_t>(ka) * per) + ea];
      v += link_sign(l) * phi[(((static_cast<int64_t>(link_target(l)) * m) + kb) * nn) + pq];
    }
    const int32_t eb = index[(static_cast<int64_t>(kb) * nn) + rs];
    if (eb >= 0) {
      const uint64_t l = links[(static_cast<int64_t>(kb) * per) + eb];
      v += link_sign(l) * phi[(((static_cast<int64_t>(ka) * m) + link_target(l)) * nn) + pq];
    }
    l2[(j * row_len) + (wedge ? rs_major(nn, pq, rs) : (rs * nn) + pq)] = scale * v;
  }
}

// Out (column-major blocks × n² rows, one column per L2 row) into blocks
// tensors: element (pq, rs, tu) of block x is Out's row x n² + tu of column
// rs n² + pq, or under the wedge, for pq >= rs, of the rs-major wedge column,
// written to the pq-major packed row pq (pq + 1) / 2 + rs.
__global__ void __launch_bounds__(kFourWarps)
    scatter_kernel(const int64_t n, const int32_t blocks, const bool wedge, const double *const out,
                   double *const x0, double *const x1, double *const x2) {
  const int64_t nn = n * n;
  const int64_t n6 = nn * nn * nn;
  const int64_t ld = blocks * nn;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < n6;
       at += stride) {
    const int64_t pq = at / (nn * nn);
    const int64_t rs = (at / nn) % nn;
    const int64_t tu = at % nn;
    if (wedge && pq < rs) {
      continue;
    }
    const int64_t column = wedge ? rs_major(nn, pq, rs) : (rs * nn) + pq;
    const int64_t to = wedge ? (((pq * (pq + 1)) / 2 + rs) * nn) + tu : at;
    const double *const from = out + (column * ld) + tu;
    x0[to] = from[0];
    if (blocks == 3) {
      x1[to] = from[nn];
      x2[to] = from[2 * nn];
    }
  }
}

// compact.cu's three kernels with the row's length an argument.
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

uint32_t capped(const int64_t items) {
  const int64_t wanted = math::idivup(items, int64_t{kFourWarps});
  return static_cast<uint32_t>(wanted < 1 ? 1 : (wanted > kMaxBlocks ? kMaxBlocks : wanted));
}

fb_launch_status last() {
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

} // namespace

} // namespace free_breakfast::rdm3_combined

using namespace free_breakfast::rdm3_combined;

// B of column elements [begin, begin + width) over one set of m strings for
// both spins (the fold's triangle, or the determinants), width × rows
// row-major, rows 3 n² with W (phi_tilde n_det × T) or n² without (phi_tilde
// unread), overwritten.
extern "C" fb_launch_status combined_gather_b(const wwr_stream stream, const int32_t n,
                                              const int32_t m, const uint64_t *const links,
                                              const int32_t per, const int32_t begin,
                                              const int32_t width, const bool fold,
                                              const bool with_w, const double *const c,
                                              const double *const phi_tilde, double *const b) {
  const int64_t columns = fold ? (int64_t{m} * (m + 1)) / 2 : int64_t{m} * m;
  if (n < 1 || n > kMaxOrbitals || m < 1 || per < 0 || begin < 0 || width < 0 ||
      int64_t{begin} + width > columns || links == nullptr || c == nullptr ||
      (with_w && phi_tilde == nullptr) || b == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (width == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  constexpr int64_t kWarps = free_breakfast::kFourWarps / free_breakfast::kWarpSize;
  const int64_t row = (with_w ? 3 : 1) * int64_t{n} * n;
  const auto shared = static_cast<size_t>(kWarps * row) * sizeof(double);
  gather_b_kernel<<<capped(int64_t{width} * free_breakfast::kWarpSize), free_breakfast::kFourWarps,
                    shared, static_cast<::wwr::wwrStream_t>(stream)>>>(
      n, m, links, per, begin, width, fold, with_w, c, phi_tilde, b);
  return last();
}

// L2 of column elements begin + (list ? list[j] : j), j < count, count × n⁴
// row-major (j, rs, pq), or under the wedge count × n² (n² + 1) / 2 (j,
// rs-major wedge row), overwritten. index is fb_fused_pair_index's, m × n².
extern "C" fb_launch_status
combined_gather_l2(const wwr_stream stream, const int32_t n, const int32_t m,
                   const uint64_t *const links, const int32_t per, const int32_t *const index,
                   const int32_t begin, const int32_t count, const int32_t *const list,
                   const bool fold, const bool wedge, const double *const phi, double *const l2) {
  const int64_t columns = fold ? (int64_t{m} * (m + 1)) / 2 : int64_t{m} * m;
  if (n < 1 || n > kMaxOrbitals || m < 1 || per < 0 || begin < 0 || count < 0 ||
      (list == nullptr && int64_t{begin} + count > columns) || links == nullptr ||
      index == nullptr || phi == nullptr || l2 == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (count == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const int64_t items = int64_t{n} * n * n * n * count;
  gather_l2_kernel<<<capped(items), free_breakfast::kFourWarps, 0,
                     static_cast<::wwr::wwrStream_t>(stream)>>>(n, m, links, per, index, begin,
                                                                count, list, fold, wedge, phi, l2);
  return last();
}

// Out (blocks n² × columns, column-major; columns n⁴, or the wedge's rows
// rs-major) into blocks (1 or 3) tensors x0, x1, x2: n⁶ row-major each, or
// under the wedge pq-major packed, n² (n² + 1) / 2 × n². x1 and x2 are unread
// for one block. Overwritten.
extern "C" fb_launch_status combined_scatter(const wwr_stream stream, const int32_t n,
                                             const int32_t blocks, const bool wedge,
                                             const double *const out, double *const x0,
                                             double *const x1, double *const x2) {
  if (n < 1 || n > kMaxOrbitals || (blocks != 1 && blocks != 3) || out == nullptr ||
      x0 == nullptr || (blocks == 3 && (x1 == nullptr || x2 == nullptr))) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t n6 = int64_t{n} * n * n * n * n * n;
  scatter_kernel<<<capped(n6), free_breakfast::kFourWarps, 0,
                   static_cast<::wwr::wwrStream_t>(stream)>>>(n, blocks, wedge, out, x0, x1, x2);
  return last();
}

// fb_compact_columns with the row's length an argument: keep (width int32,
// scratch), index (width int32) and kept (one int32) from B (width × row
// row-major), then B's kept rows packed into packed in index order.
extern "C" fb_launch_status combined_compact_columns(const wwr_stream stream, const int64_t row,
                                                     const int32_t width, const double tol,
                                                     const double *const b, int32_t *const keep,
                                                     int32_t *const index, int32_t *const kept,
                                                     double *const packed) {
  if (row < 1 || width < 1 || !(tol >= 0.0) || b == nullptr || keep == nullptr ||
      index == nullptr || kept == nullptr || packed == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const auto raw = static_cast<::wwr::wwrStream_t>(stream);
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
  pack_kernel<<<capped(row * width), free_breakfast::kFourWarps, 0, raw>>>(row, kept, index, b,
                                                                           packed);
  return last();
}
