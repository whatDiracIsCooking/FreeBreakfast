// The eigenpairs of least real part of a small real nonsymmetric matrix, in
// one block: a Householder reduction to Hessenberg form, the real
// double-shift QR to the real Schur form with the Schur vectors accumulated,
// and the selected eigenvectors by back-substitution.
// One source for both backends -- nvcc under CUDA, clang -x hip under HIP.
//
// Nothing of the C++ tree: the method is EISPACK's orthes, ortran and hqr2
// (Smith et al., Matrix Eigensystem Routines -- EISPACK Guide, 1976), in
// the public-domain JAMA's reading of them, put on the device so a
// nonsymmetric Davidson's projected problem need not be read to the host.
// What differs from the serial routines: every row and column update of
// the reduction and of a QR step is spread over the block's threads, the
// scalar control flow run by every thread alike on the same values, so
// every branch is uniform; the iterations are capped; the eigenvectors are
// back-substituted for the selected eigenvalues alone, one thread each; and
// the deflation test is `<=`, so a zero matrix deflates at once. The
// launcher is hessenberg_qr.h's extern "C", enqueue-only launch wrapper
// (docs/gpu_layer.md, "From bridge to C ABI").

// Standard headers, and ours (which include only standard headers), before the
// wwr headers below: under HIP the vendor runtime header they pull in must not
// precede libc++ (primitives.h has why).
#include <cfloat>

#include "block_params.h"
#include "primitives.h"

#include "hessenberg_qr/hessenberg_qr.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::device {

namespace {

// The largest order, the header's constant: the shared arrays are sized by it.
constexpr int32_t kQrOrder = FB_HESSENBERG_QR_MAX_ORDER;

// LAPACK dlahqr's iteration cap, over the whole solve.
constexpr int32_t kQrSweeps = 30;

static_assert((3 * kQrOrder + kFourWarps) * sizeof(double) + 2 * kQrOrder * sizeof(int32_t) <=
                  48 * 1024,
              "the kernel's arrays within CUDA's 48 KiB of static shared memory");

// One of the three m x m matrices of the workspace, in bytes.
size_t piece_bytes(const int32_t m) {
  const size_t bytes = static_cast<size_t>(m) * static_cast<size_t>(m) * sizeof(double);
  return math::idivup(bytes, FB_DEVICE_ALIGNMENT) * FB_DEVICE_ALIGNMENT;
}

// The block's sum of each thread's `mine`, folded in thread order: every
// thread gets the same double, so a branch on it is uniform. The leading
// barrier keeps a thread from overwriting a partial another still folds.
__device__ double block_sum(const double mine, double *const partial) {
  const auto tid = static_cast<int32_t>(threadIdx.x);
  const auto threads = static_cast<int32_t>(blockDim.x);
  __syncthreads();
  partial[tid] = mine;
  __syncthreads();
  double sum = 0.0;
  for (int32_t t = 0; t < threads; ++t) {
    sum += partial[t];
  }
  return sum;
}

// Smith's complex division, (xr + i xi) / (yr + i yi).
__device__ void cdiv(const double xr, const double xi, const double yr, const double yi, double &cr,
                     double &ci) {
  if (fabs(yr) > fabs(yi)) {
    const double r = yi / yr;
    const double d = yr + (r * yi);
    cr = (xr + (r * xi)) / d;
    ci = (xi - (r * xr)) / d;
  } else {
    const double r = yr / yi;
    const double d = yi + (r * yr);
    cr = ((r * xr) + xi) / d;
    ci = ((r * xi) - xr) / d;
  }
}

// Every matrix is column-major at leading dimension n: `h` the Hessenberg
// and then the Schur form T (row i, column j at h[i + j n]), `z` the Schur
// vectors, `y` the eigenvectors of T, one column a selected eigenvalue.
// `wr` and `wi` are the eigenvalues' real and imaginary parts by their
// place on T's diagonal: a complex pair's two places hold +eta and then
// -eta.
//
// The scalar arithmetic between updates is every thread's alike, on values
// read after a barrier, and a barrier separates those reads from the next
// write to what they read. Only thread 0 writes a single element.
__global__ void hessenberg_qr_kernel(const int32_t n, const double *__restrict__ a,
                                     const int64_t lda, const int32_t count,
                                     double *__restrict__ values, double *__restrict__ vectors,
                                     const int64_t ldv, int32_t *__restrict__ unconverged,
                                     double *__restrict__ h, double *__restrict__ z,
                                     double *__restrict__ y) {
  __shared__ double ort[kQrOrder];
  __shared__ double wr[kQrOrder];
  __shared__ double wi[kQrOrder];
  __shared__ double partial[kFourWarps];
  __shared__ int32_t chosen[kQrOrder];
  __shared__ int32_t top[kQrOrder];

  const auto tid = static_cast<int32_t>(threadIdx.x);
  const auto threads = static_cast<int32_t>(blockDim.x);
  const int32_t elements = n * n;
  const auto at = [n](const int32_t i, const int32_t j) { return i + (j * n); };

  for (int32_t e = tid; e < elements; e += threads) {
    const int32_t i = e % n;
    const int32_t j = e / n;
    h[e] = a[i + (j * lda)];
    z[e] = i == j ? 1.0 : 0.0;
  }
  __syncthreads();

  // orthes: column c - 1 reduced below its subdiagonal by the reflector
  // I - u u^T / hh, u = scale (ort[c..n)), applied from both sides. u's
  // tail stays in column c - 1 below the subdiagonal, for the
  // accumulation, and its head in ort[c].
  for (int32_t c = 1; c < n - 1; ++c) {
    double mine = 0.0;
    for (int32_t i = c + tid; i < n; i += threads) {
      mine += fabs(h[at(i, c - 1)]);
    }
    const double scale = block_sum(mine, partial);
    if (scale == 0.0) {
      continue;
    }
    mine = 0.0;
    for (int32_t i = c + tid; i < n; i += threads) {
      const double u = h[at(i, c - 1)] / scale;
      ort[i] = u;
      mine += u * u;
    }
    double hh = block_sum(mine, partial);
    double g = sqrt(hh);
    if (ort[c] > 0.0) {
      g = -g;
    }
    hh -= ort[c] * g;
    __syncthreads();
    if (tid == 0) {
      ort[c] -= g;
    }
    __syncthreads();
    for (int32_t j = c + tid; j < n; j += threads) {
      double f = 0.0;
      for (int32_t i = c; i < n; ++i) {
        f += ort[i] * h[at(i, j)];
      }
      f /= hh;
      for (int32_t i = c; i < n; ++i) {
        h[at(i, j)] -= f * ort[i];
      }
    }
    __syncthreads();
    for (int32_t i = tid; i < n; i += threads) {
      double f = 0.0;
      for (int32_t j = c; j < n; ++j) {
        f += ort[j] * h[at(i, j)];
      }
      f /= hh;
      for (int32_t j = c; j < n; ++j) {
        h[at(i, j)] -= f * ort[j];
      }
    }
    __syncthreads();
    if (tid == 0) {
      ort[c] *= scale;
      h[at(c, c - 1)] = scale * g;
    }
    __syncthreads();
  }

  // ortran: Z = the product of the reflectors, last first.
  for (int32_t c = n - 2; c >= 1; --c) {
    const double sub = h[at(c, c - 1)];
    if (sub == 0.0) {
      continue;
    }
    for (int32_t i = c + 1 + tid; i < n; i += threads) {
      ort[i] = h[at(i, c - 1)];
    }
    __syncthreads();
    for (int32_t j = c + tid; j < n; j += threads) {
      double g = 0.0;
      for (int32_t i = c; i < n; ++i) {
        g += ort[i] * z[at(i, j)];
      }
      // Two divisions, not one by the product, which can underflow.
      g = (g / ort[c]) / sub;
      for (int32_t i = c; i < n; ++i) {
        z[at(i, j)] += g * ort[i];
      }
    }
    __syncthreads();
  }

  // The Hessenberg part's 1-norm, the deflation test's floor.
  double mine = 0.0;
  for (int32_t e = tid; e < elements; e += threads) {
    if (e % n <= (e / n) + 1) {
      mine += fabs(h[e]);
    }
  }
  const double norm = block_sum(mine, partial);
  // A NaN or an Inf would run the QR to its cap.
  bool failed = !(norm <= DBL_MAX);

  // hqr2: the active block is rows and columns l..hi; T is formed whole
  // (every row and column update reaches the full width), for the
  // back-substitution.
  const double eps = DBL_EPSILON;
  double exshift = 0.0;
  int32_t iter = 0;
  int32_t total = 0;
  const int32_t cap = kQrSweeps * (n > 10 ? n : 10);
  int32_t hi = failed ? -1 : n - 1;
  while (hi >= 0) {
    int32_t l = hi;
    while (l > 0) {
      double s = fabs(h[at(l - 1, l - 1)]) + fabs(h[at(l, l)]);
      if (s == 0.0) {
        s = norm;
      }
      if (fabs(h[at(l, l - 1)]) <= eps * s) {
        break;
      }
      --l;
    }

    if (l == hi) {
      // One root.
      const double root = h[at(hi, hi)] + exshift;
      __syncthreads();
      if (tid == 0) {
        h[at(hi, hi)] = root;
        wr[hi] = root;
        wi[hi] = 0.0;
      }
      __syncthreads();
      --hi;
      iter = 0;
      continue;
    }

    if (l == hi - 1) {
      // Two roots: a real pair is rotated to triangular, a complex pair
      // stays a 2 x 2 block.
      const double w = h[at(hi, hi - 1)] * h[at(hi - 1, hi)];
      double p = 0.5 * (h[at(hi - 1, hi - 1)] - h[at(hi, hi)]);
      double q = (p * p) + w;
      double zz = sqrt(fabs(q));
      const double x = h[at(hi, hi)] + exshift;
      const double upper = h[at(hi - 1, hi - 1)] + exshift;
      const double sub = h[at(hi, hi - 1)];
      __syncthreads();
      if (q >= 0.0) {
        zz = p >= 0.0 ? p + zz : p - zz;
        if (tid == 0) {
          h[at(hi, hi)] = x;
          h[at(hi - 1, hi - 1)] = upper;
          wr[hi - 1] = x + zz;
          wr[hi] = zz != 0.0 ? x - (w / zz) : x + zz;
          wi[hi - 1] = 0.0;
          wi[hi] = 0.0;
        }
        const double s = fabs(sub) + fabs(zz);
        p = sub / s;
        q = zz / s;
        const double r = sqrt((p * p) + (q * q));
        p /= r;
        q /= r;
        __syncthreads();
        for (int32_t j = hi - 1 + tid; j < n; j += threads) {
          const double t = h[at(hi - 1, j)];
          h[at(hi - 1, j)] = (q * t) + (p * h[at(hi, j)]);
          h[at(hi, j)] = (q * h[at(hi, j)]) - (p * t);
        }
        __syncthreads();
        for (int32_t i = tid; i <= hi; i += threads) {
          const double t = h[at(i, hi - 1)];
          h[at(i, hi - 1)] = (q * t) + (p * h[at(i, hi)]);
          h[at(i, hi)] = (q * h[at(i, hi)]) - (p * t);
        }
        for (int32_t i = tid; i < n; i += threads) {
          const double t = z[at(i, hi - 1)];
          z[at(i, hi - 1)] = (q * t) + (p * z[at(i, hi)]);
          z[at(i, hi)] = (q * z[at(i, hi)]) - (p * t);
        }
      } else if (tid == 0) {
        h[at(hi, hi)] = x;
        h[at(hi - 1, hi - 1)] = upper;
        wr[hi - 1] = x + p;
        wr[hi] = x + p;
        wi[hi - 1] = zz;
        wi[hi] = -zz;
      }
      __syncthreads();
      hi -= 2;
      iter = 0;
      continue;
    }

    // No convergence yet: a double-shift QR step on rows and columns
    // m..hi, after the exceptional shifts at the 10th and 30th iteration.
    if (total == cap) {
      failed = true;
      break;
    }
    double x = h[at(hi, hi)];
    double ys = h[at(hi - 1, hi - 1)];
    double w = h[at(hi, hi - 1)] * h[at(hi - 1, hi)];
    double shift = 0.0;
    if (iter == 10) {
      shift = x;
      exshift += x;
      const double s = fabs(h[at(hi, hi - 1)]) + fabs(h[at(hi - 1, hi - 2)]);
      x = 0.75 * s;
      ys = x;
      w = -0.4375 * s * s;
    }
    if (iter == 30) {
      double s = 0.5 * (ys - x);
      s = (s * s) + w;
      if (s > 0.0) {
        s = sqrt(s);
        if (ys < x) {
          s = -s;
        }
        s = x - (w / ((0.5 * (ys - x)) + s));
        shift = s;
        exshift += s;
        x = 0.964;
        ys = x;
        w = x;
      }
    }
    ++iter;
    ++total;
    if (shift != 0.0) {
      __syncthreads();
      for (int32_t i = tid; i <= hi; i += threads) {
        h[at(i, i)] -= shift;
      }
      __syncthreads();
    }

    // Two consecutive small subdiagonal elements.
    int32_t m = hi - 2;
    double p = 0.0;
    double q = 0.0;
    double r = 0.0;
    while (m >= l) {
      const double zz = h[at(m, m)];
      r = x - zz;
      double s = ys - zz;
      p = (((r * s) - w) / h[at(m + 1, m)]) + h[at(m, m + 1)];
      q = h[at(m + 1, m + 1)] - zz - r - s;
      r = h[at(m + 2, m + 1)];
      s = fabs(p) + fabs(q) + fabs(r);
      p /= s;
      q /= s;
      r /= s;
      if (m == l) {
        break;
      }
      if (fabs(h[at(m, m - 1)]) * (fabs(q) + fabs(r)) <
          eps * (fabs(p) * (fabs(h[at(m - 1, m - 1)]) + fabs(zz) + fabs(h[at(m + 1, m + 1)])))) {
        break;
      }
      --m;
    }
    __syncthreads();
    for (int32_t i = m + 2 + tid; i <= hi; i += threads) {
      h[at(i, i - 2)] = 0.0;
      if (i > m + 2) {
        h[at(i, i - 3)] = 0.0;
      }
    }
    __syncthreads();

    for (int32_t k = m; k < hi; ++k) {
      const bool notlast = k != hi - 1;
      double scale = 1.0;
      if (k != m) {
        p = h[at(k, k - 1)];
        q = h[at(k + 1, k - 1)];
        r = notlast ? h[at(k + 2, k - 1)] : 0.0;
        scale = fabs(p) + fabs(q) + fabs(r);
        if (scale == 0.0) {
          continue;
        }
        p /= scale;
        q /= scale;
        r /= scale;
      }
      double s = sqrt((p * p) + (q * q) + (r * r));
      if (p < 0.0) {
        s = -s;
      }
      if (s == 0.0) {
        continue;
      }
      // The subdiagonal element the reflector leaves, which a step from
      // the active block's first row leaves alone.
      const bool lead = k != m || l != m;
      double led = 0.0;
      if (lead) {
        led = k != m ? -s * scale : -h[at(k, k - 1)];
      }
      p += s;
      const double rx = p / s;
      const double ry = q / s;
      const double rz = r / s;
      q /= p;
      r /= p;
      __syncthreads();
      if (tid == 0 && lead) {
        h[at(k, k - 1)] = led;
      }
      for (int32_t j = k + tid; j < n; j += threads) {
        double t = h[at(k, j)] + (q * h[at(k + 1, j)]);
        if (notlast) {
          t += r * h[at(k + 2, j)];
          h[at(k + 2, j)] -= t * rz;
        }
        h[at(k, j)] -= t * rx;
        h[at(k + 1, j)] -= t * ry;
      }
      __syncthreads();
      const int32_t rows = (k + 3 < hi ? k + 3 : hi) + 1;
      for (int32_t i = tid; i < rows; i += threads) {
        double t = (rx * h[at(i, k)]) + (ry * h[at(i, k + 1)]);
        if (notlast) {
          t += rz * h[at(i, k + 2)];
          h[at(i, k + 2)] -= t * r;
        }
        h[at(i, k)] -= t;
        h[at(i, k + 1)] -= t * q;
      }
      for (int32_t i = tid; i < n; i += threads) {
        double t = (rx * z[at(i, k)]) + (ry * z[at(i, k + 1)]);
        if (notlast) {
          t += rz * z[at(i, k + 2)];
          z[at(i, k + 2)] -= t * r;
        }
        z[at(i, k)] -= t;
        z[at(i, k + 1)] -= t * q;
      }
      __syncthreads();
    }
  }

  // A failed solve's unfound eigenvalues are its diagonal's, so what
  // follows stays in bounds; nothing of it is an eigenpair.
  if (failed) {
    for (int32_t i = tid; i <= hi; i += threads) {
      wr[i] = h[at(i, i)];
      wi[i] = 0.0;
    }
  }
  if (tid == 0) {
    *unconverged = failed ? 1 : 0;
  }
  for (int32_t c = tid; c < n; c += threads) {
    chosen[c] = c;
    top[c] = -1;
  }
  __syncthreads();

  // The order: by real part, then by the place of a pair's first member,
  // then the first member before the second, so a pair stays adjacent.
  for (int32_t j = tid; j < n; j += threads) {
    const int32_t base = wi[j] < 0.0 ? j - 1 : j;
    int32_t before = 0;
    for (int32_t i = 0; i < n; ++i) {
      const int32_t other = wi[i] < 0.0 ? i - 1 : i;
      if (wr[i] < wr[j] || (wr[i] == wr[j] && (other < base || (other == base && i < j)))) {
        ++before;
      }
    }
    if (before < count) {
      chosen[before] = j;
    }
  }
  __syncthreads();
  for (int32_t c = tid; c < count; c += threads) {
    values[c] = wr[chosen[c]];
    values[count + c] = wi[chosen[c]];
  }

  // The eigenvectors of T by back-substitution, hqr2's, one thread a
  // selected eigenvalue; a pair's first member writes the pair's two
  // columns, the second member nothing. A zero pivot is replaced by
  // eps norm, floored at DBL_MIN so a zero matrix has no 0 / 0.
  const double tiny = eps * norm > DBL_MIN ? eps * norm : DBL_MIN;
  for (int32_t c = tid; c < count; c += threads) {
    const int32_t j = chosen[c];
    const double p = wr[j];
    if (wi[j] == 0.0) {
      double *const v = y + (static_cast<int64_t>(c) * n);
      top[c] = j;
      v[j] = 1.0;
      int32_t l = j;
      double zs = 0.0;
      double ss = 0.0;
      for (int32_t i = j - 1; i >= 0; --i) {
        const double w = h[at(i, i)] - p;
        double r = 0.0;
        for (int32_t t = l; t <= j; ++t) {
          r += h[at(i, t)] * v[t];
        }
        if (wi[i] < 0.0) {
          zs = w;
          ss = r;
          continue;
        }
        l = i;
        if (wi[i] == 0.0) {
          v[i] = -r / (w != 0.0 ? w : tiny);
        } else {
          const double xx = h[at(i, i + 1)];
          const double yy = h[at(i + 1, i)];
          const double qq = ((wr[i] - p) * (wr[i] - p)) + (wi[i] * wi[i]);
          const double t = ((xx * ss) - (zs * r)) / qq;
          v[i] = t;
          v[i + 1] = fabs(xx) > fabs(zs) ? (-r - (w * t)) / xx : (-ss - (yy * t)) / zs;
        }
        // Overflow control.
        const double t = fabs(v[i]);
        if ((eps * t) * t > 1.0) {
          for (int32_t u = i; u <= j; ++u) {
            v[u] /= t;
          }
        }
      }
    } else if (wi[j] > 0.0 && j + 1 < n && c + 1 < n) {
      // The pair (j, j + 1), solved at its second member's eigenvalue
      // p - i eta as hqr2 does; u + i v is then the eigenvector of
      // p + i eta.
      const int32_t nn = j + 1;
      const double q = wi[nn];
      double *const u = y + (static_cast<int64_t>(c) * n);
      double *const v = u + n;
      top[c] = nn;
      top[c + 1] = nn;
      if (fabs(h[at(nn, nn - 1)]) > fabs(h[at(nn - 1, nn)])) {
        u[nn - 1] = q / h[at(nn, nn - 1)];
        v[nn - 1] = -(h[at(nn, nn)] - p) / h[at(nn, nn - 1)];
      } else {
        cdiv(0.0, -h[at(nn - 1, nn)], h[at(nn - 1, nn - 1)] - p, q, u[nn - 1], v[nn - 1]);
      }
      u[nn] = 0.0;
      v[nn] = 1.0;
      int32_t l = nn - 1;
      double zs = 0.0;
      double rs = 0.0;
      double ss = 0.0;
      for (int32_t i = nn - 2; i >= 0; --i) {
        double ra = 0.0;
        double sa = 0.0;
        for (int32_t t = l; t <= nn; ++t) {
          ra += h[at(i, t)] * u[t];
          sa += h[at(i, t)] * v[t];
        }
        const double w = h[at(i, i)] - p;
        if (wi[i] < 0.0) {
          zs = w;
          rs = ra;
          ss = sa;
          continue;
        }
        l = i;
        if (wi[i] == 0.0) {
          cdiv(-ra, -sa, w, q, u[i], v[i]);
        } else {
          const double xx = h[at(i, i + 1)];
          const double yy = h[at(i + 1, i)];
          double vr = ((wr[i] - p) * (wr[i] - p)) + (wi[i] * wi[i]) - (q * q);
          const double vi = (wr[i] - p) * 2.0 * q;
          if (vr == 0.0 && vi == 0.0) {
            vr = tiny * (fabs(w) + fabs(q) + fabs(xx) + fabs(yy) + fabs(zs));
          }
          cdiv((xx * rs) - (zs * ra) + (q * sa), (xx * ss) - (zs * sa) - (q * ra), vr, vi, u[i],
               v[i]);
          if (fabs(xx) > fabs(zs) + fabs(q)) {
            u[i + 1] = (-ra - (w * u[i]) + (q * v[i])) / xx;
            v[i + 1] = (-sa - (w * v[i]) - (q * u[i])) / xx;
          } else {
            cdiv(-rs - (yy * u[i]), -ss - (yy * v[i]), zs, q, u[i + 1], v[i + 1]);
          }
        }
        // Overflow control.
        const double t = fabs(u[i]) > fabs(v[i]) ? fabs(u[i]) : fabs(v[i]);
        if ((eps * t) * t > 1.0) {
          for (int32_t s = i; s <= nn; ++s) {
            u[s] /= t;
            v[s] /= t;
          }
        }
      }
    }
  }
  __syncthreads();

  // Z times them, into h, whose T is read no more: a pair cut by count
  // still has its v formed, at column count, for the pair's norm.
  const int32_t formed = count < n ? count + 1 : n;
  for (int32_t e = tid; e < n * formed; e += threads) {
    const int32_t i = e % n;
    const int32_t c = e / n;
    double sum = 0.0;
    for (int32_t t = 0; t <= top[c]; ++t) {
      sum += z[at(i, t)] * y[at(t, c)];
    }
    h[e] = sum;
  }
  __syncthreads();

  // Each column's scale, a pair's two columns together, into ort.
  for (int32_t c = tid; c < count; c += threads) {
    const int32_t j = chosen[c];
    int32_t first = c;
    int32_t last = c;
    if (wi[j] > 0.0 && c + 1 < formed) {
      last = c + 1;
    } else if (wi[j] < 0.0 && c > 0) {
      first = c - 1;
    }
    double square = 0.0;
    for (int32_t col = first; col <= last; ++col) {
      for (int32_t i = 0; i < n; ++i) {
        square += h[at(i, col)] * h[at(i, col)];
      }
    }
    ort[c] = square > 0.0 ? sqrt(square) : 1.0;
  }
  __syncthreads();
  for (int32_t e = tid; e < n * count; e += threads) {
    const int32_t i = e % n;
    const int32_t c = e / n;
    vectors[i + (c * ldv)] = h[e] / ort[c];
  }
}

} // namespace

} // namespace free_breakfast::device

extern "C" size_t fb_hessenberg_qr_workspace_bytes(const int32_t m) {
  using namespace free_breakfast::device;
  if (m < 1 || m > kQrOrder) {
    return 0;
  }
  return 3 * piece_bytes(m);
}

extern "C" fb_launch_status fb_hessenberg_qr(const wwr_stream stream, const int32_t m,
                                             const double *a, const int32_t lda, const int32_t k,
                                             double *values, double *vectors, const int32_t ldv,
                                             int32_t *unconverged, void *workspace,
                                             const size_t workspace_bytes) {
  using namespace free_breakfast;
  using namespace free_breakfast::device;
  if (m < 1 || m > kQrOrder || k < 1 || k > m || lda < m || ldv < m || a == nullptr ||
      values == nullptr || vectors == nullptr || unconverged == nullptr || workspace == nullptr ||
      reinterpret_cast<uintptr_t>(workspace) % FB_DEVICE_ALIGNMENT != 0 ||
      workspace_bytes < fb_hessenberg_qr_workspace_bytes(m)) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // Three pieces, each at a multiple of FB_DEVICE_ALIGNMENT.
  const size_t piece = piece_bytes(m);
  auto *const base = static_cast<unsigned char *>(workspace);
  auto *const h = reinterpret_cast<double *>(base);
  auto *const z = reinterpret_cast<double *>(base + piece);
  auto *const y = reinterpret_cast<double *>(base + (2 * piece));
  // The C ABI's stream is the runtime's, behind a void *. One block: the
  // QR is a chain of small updates, each spread over its threads.
  hessenberg_qr_kernel<<<1, kFourWarps, 0, static_cast<wwr::wwrStream_t>(stream)>>>(
      m, a, int64_t{lda}, k, values, vectors, int64_t{ldv}, unconverged, h, z, y);
  // The launch just enqueued, as a status: the C ABI's own wwr_get_last_error(),
  // whose wwr_status values are fb_launch_status's positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
