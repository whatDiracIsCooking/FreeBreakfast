// Times the committed seri<0,0,1,1> and seri<2,2,2,2> (v0) against their
// hand-edited variants on one synthetic molecule, and checks each variant's
// output against v0's on the same input. See README.md.
//
//   ./bench 2222 [atoms] [reps]    d shells only, every unordered pair of pairs
//   ./bench 4444 [atoms] [reps]    g shells only, likewise (the committed
//                                  kernel, its folds unrolled, and the
//                                  warp-shared tower)
//   ./bench 0011 [atoms] [reps]    (ss|pp): two s shells and one p a centre
//
// The molecule: `atoms` centres placed at random (fixed seed) in a cube at a
// density of about one centre per 14 bohr^3, no two closer than 1.8 bohr;
// every shell three primitives. Nothing is screened, so every task runs.
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "primitives.h"
#include "seri_params.h"

#define CK(x)                                                                                      \
  do {                                                                                             \
    cudaError_t e_ = (x);                                                                          \
    if (e_ != cudaSuccess) {                                                                       \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));      \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

namespace {

struct Shell {
  double A[3];
  int32_t l;
  double alpha[3];
  double c[3];
  int32_t off; // first spherical AO
};

// One side's record and pair tables, host and device.
struct Side {
  std::vector<double> f[12]; // zeta, p xyz, pa xyz, pb xyz, s, s folded
  std::vector<int32_t> rec0, rec1, off_a, off_b;
  double *d[12] = {};
  int32_t *d_rec0 = nullptr, *d_rec1 = nullptr, *d_off_a = nullptr, *d_off_b = nullptr;
  int32_t n_rec() const { return static_cast<int32_t>(f[0].size()); }
  int32_t n_pair() const { return static_cast<int32_t>(rec0.size()); }
};

void add_pair(Side &s, const Shell &a, const Shell &b) {
  s.rec0.push_back(s.n_rec());
  for (int32_t i = 0; i < 3; ++i) {
    for (int32_t j = 0; j < 3; ++j) {
      double za = a.alpha[i], zb = b.alpha[j], z = za + zb;
      double P[3], PA[3], PB[3], dot = 0.0;
      for (int32_t x = 0; x < 3; ++x) {
        P[x] = (za * a.A[x] + zb * b.A[x]) / z;
        PA[x] = P[x] - a.A[x];
        PB[x] = P[x] - b.A[x];
        dot += PA[x] * PB[x];
      }
      // s: the contraction coefficients and pi^3/(zeta eta)^{3/2}'s bra half,
      // so that with W0 = (2/sqrt(pi)) theta the record pair carries
      // 2 pi^{5/2} / (zeta eta sqrt(zeta + eta)); the folded s carries E^{00}_0.
      double sv = a.c[i] * b.c[j] * std::pow(M_PI / z, 1.5);
      s.f[0].push_back(z);
      for (int32_t x = 0; x < 3; ++x)
        s.f[1 + x].push_back(P[x]);
      for (int32_t x = 0; x < 3; ++x)
        s.f[4 + x].push_back(PA[x]);
      for (int32_t x = 0; x < 3; ++x)
        s.f[7 + x].push_back(PB[x]);
      s.f[10].push_back(sv);
      s.f[11].push_back(sv * std::exp(z * dot));
    }
  }
  s.rec1.push_back(s.n_rec());
  s.off_a.push_back(a.off);
  s.off_b.push_back(b.off);
}

template <class T>
T *upload(const std::vector<T> &v) {
  T *p = nullptr;
  CK(cudaMalloc(&p, std::max<size_t>(1, v.size()) * sizeof(T)));
  CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

void upload(Side &s) {
  for (int32_t i = 0; i < 12; ++i)
    s.d[i] = upload(s.f[i]);
  s.d_rec0 = upload(s.rec0);
  s.d_rec1 = upload(s.rec1);
  s.d_off_a = upload(s.off_a);
  s.d_off_b = upload(s.off_b);
}

std::vector<std::array<double, 3>> place(int32_t atoms, std::mt19937_64 &rng) {
  double side = std::cbrt(14.0 * atoms);
  std::uniform_real_distribution<double> u(0.0, side);
  std::vector<std::array<double, 3>> at;
  while (static_cast<int32_t>(at.size()) < atoms) {
    std::array<double, 3> p = {u(rng), u(rng), u(rng)};
    bool ok = true;
    for (auto &q : at) {
      double d2 = 0;
      for (int32_t x = 0; x < 3; ++x)
        d2 += (p[x] - q[x]) * (p[x] - q[x]);
      ok = ok && d2 > 1.8 * 1.8;
    }
    if (ok)
      at.push_back(p);
  }
  return at;
}

Shell make_shell(const std::array<double, 3> &A, int32_t l, const double (&alpha)[3],
                 const double (&c)[3], double scale, int32_t &off) {
  Shell s{};
  for (int32_t x = 0; x < 3; ++x)
    s.A[x] = A[x];
  s.l = l;
  for (int32_t i = 0; i < 3; ++i) {
    s.alpha[i] = alpha[i] * scale;
    s.c[i] = c[i];
  }
  s.off = off;
  off += 2 * l + 1;
  return s;
}

struct Variant {
  const char *name;
  seri_kernel fn;
  int32_t threads_a_task;
  bool folded;   // candidate 4: s carries E^{00}_0
  int32_t block; // threads a block: 128, as the tree launches, or a warp
};

} // namespace

// int-type-ok: the signature main must have
int main(int argc, char **argv) {
  std::string cls = argc > 1 ? argv[1] : "2222";
  int32_t atoms = argc > 2 ? std::atoi(argv[2]) : (cls == "2222" ? 24 : 40);
  int32_t reps = argc > 3 ? std::atoi(argv[3]) : 5;
  std::mt19937_64 rng(2858);
  auto at = place(atoms, rng);
  std::uniform_real_distribution<double> jitter(0.85, 1.15);

  Side bra, ket;
  std::vector<int32_t> pidx;
  std::vector<int32_t> task_bra, task_ket;
  int32_t n_ao = 0, row0 = 0, n_row = 0, n_col = 0;
  std::vector<Variant> variants;

  if (cls == "2222" || cls == "4444") {
    const int32_t l = cls == "2222" ? 2 : 4;
    const double al[3] = {2.5, 0.8, 0.27}, cc[3] = {0.25, 0.55, 0.40};
    std::vector<Shell> d;
    for (auto &A : at)
      d.push_back(make_shell(A, l, al, cc, jitter(rng), n_ao));
    for (size_t a = 0; a < d.size(); ++a)
      for (size_t b = 0; b <= a; ++b)
        add_pair(bra, d[a], d[b]);
    for (int32_t i = 0; i < bra.n_pair(); ++i)
      for (int32_t k = 0; k <= i; ++k) {
        task_bra.push_back(i);
        task_ket.push_back(k);
      }
    // the tree's packing, pidx(m, n) = m (m + 1) / 2 + n, every row in one batch
    pidx.resize(static_cast<size_t>(n_ao) * n_ao);
    for (int32_t m = 0; m < n_ao; ++m)
      for (int32_t n = 0; n < n_ao; ++n) {
        int32_t hi = std::max(m, n), lo = std::min(m, n);
        pidx[static_cast<size_t>(m) * n_ao + n] = hi * (hi + 1) / 2 + lo;
      }
    n_row = n_ao * (n_ao + 1) / 2;
    n_col = n_row;
    if (l == 4) {
      variants = {
          {"v0 committed", seri_4444_v0, 81, false, 128},
          {"v3u unrolled folds", seri_4444_v3u, 81, false, 128},
          {"t0 tower", seri_4444_t0, 32, false, 32},
          {"t1 +scatter once", seri_4444_t1, 32, false, 32},
          {"t2 +Er hoist", seri_4444_t2, 32, false, 32},
      };
    } else {
      variants = {
          {"v0 committed", seri_2222_v0, 25, false, 128},
          {"v1 scatter once", seri_2222_v1, 25, false, 128},
          {"v2 +Er hoist", seri_2222_v2, 25, false, 128},
          {"v3 +unrolled folds", seri_2222_v3, 25, false, 128},
          {"v4 +exp folded", seri_2222_v4, 25, true, 128},
          {"v5 +dead-row exit", seri_2222_v5, 25, true, 128},
          {"v6 +5 rows/thread", seri_2222_v6r5, 5, true, 128},
          {"v6 +25 rows/thread", seri_2222_v6r25, 1, true, 128},
      };
    }
  } else if (cls == "0011") {
    const double s1[3] = {13.0, 2.0, 0.45}, c1[3] = {0.03, 0.2, 0.5};
    const double s2[3] = {0.9, 0.3, 0.1}, c2[3] = {0.2, 0.5, 0.4};
    const double pa[3] = {3.0, 0.7, 0.2}, pc[3] = {0.2, 0.5, 0.5};
    std::vector<Shell> s, p;
    for (auto &A : at) {
      double f = jitter(rng);
      s.push_back(make_shell(A, 0, s1, c1, f, n_ao));
      s.push_back(make_shell(A, 0, s2, c2, f, n_ao));
    }
    for (auto &A : at)
      p.push_back(make_shell(A, 1, pa, pc, jitter(rng), n_ao));
    for (size_t a = 0; a < s.size(); ++a)
      for (size_t b = 0; b <= a; ++b)
        add_pair(bra, s[a], s[b]);
    for (size_t a = 0; a < p.size(); ++a)
      for (size_t b = 0; b <= a; ++b)
        add_pair(ket, p[a], p[b]);
    for (int32_t i = 0; i < bra.n_pair(); ++i)
      for (int32_t k = 0; k < ket.n_pair(); ++k) {
        task_bra.push_back(i);
        task_ket.push_back(k);
      }
    // A compact numbering, for memory: the (s,s) AO pairs first, then the
    // (p,p) ones, so every element's row is a (p,p) pair and its column an
    // (s,s) one, and the batch is the n_pp x n_ss block below the (s,s) rows.
    int32_t n_s = static_cast<int32_t>(s.size());
    pidx.assign(static_cast<size_t>(n_ao) * n_ao, -1);
    int32_t k = 0;
    for (int32_t m = 0; m < n_s; ++m)
      for (int32_t n = 0; n <= m; ++n)
        pidx[m * n_ao + n] = pidx[n * n_ao + m] = k++;
    int32_t n_ss = k;
    for (int32_t m = n_s; m < n_ao; ++m)
      for (int32_t n = n_s; n <= m; ++n)
        pidx[m * n_ao + n] = pidx[n * n_ao + m] = k++;
    row0 = n_ss;
    n_row = k - n_ss;
    n_col = n_ss;
    variants = {
        {"v0 committed", seri_0011_v0, 1, false, 128},
        {"v4 exp folded", seri_0011_v4, 1, true, 128},
    };
  } else {
    std::fprintf(stderr, "class: 2222, 4444 or 0011\n");
    return 2;
  }
  const bool same = (cls != "0011");
  int32_t n_task = static_cast<int32_t>(task_bra.size());
  upload(bra);
  if (!same)
    upload(ket);
  Side &K = same ? bra : ket;
  int32_t *d_tb = upload(task_bra), *d_tk = upload(task_ket), *d_pidx = upload(pidx);
  size_t n_eri = static_cast<size_t>(n_row) * n_col;
  double *d_eri = nullptr;
  CK(cudaMalloc(&d_eri, n_eri * sizeof(double)));

  int64_t quartets = 0;
  for (int32_t t = 0; t < n_task; ++t)
    quartets += static_cast<int64_t>(bra.rec1[task_bra[t]] - bra.rec0[task_bra[t]]) *
                (K.rec1[task_ket[t]] - K.rec0[task_ket[t]]);
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  std::printf("class (%c%c|%c%c) on %s: %d atoms, n_ao %d, %d bra pairs, %d ket pairs, %d tasks, "
              "%" PRId64 " record quartets, eri %d x %d (%.0f MB)\n",
              cls[0], cls[1], cls[2], cls[3], prop.name, atoms, n_ao, bra.n_pair(), K.n_pair(),
              n_task, quartets, n_row, n_col, n_eri * 8.0 / 1e6);

  std::vector<double> ref(n_eri), out(n_eri);
  double t0 = 0.0;
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  std::printf("%-20s %10s %10s %8s %12s %12s\n", "variant", "min ms", "median ms", "speedup",
              "max |dev|", "dev / max|v0|");
  for (size_t vi = 0; vi < variants.size(); ++vi) {
    const Variant &v = variants[vi];
    int64_t threads = static_cast<int64_t>(n_task) * v.threads_a_task;
    uint32_t block = static_cast<uint32_t>(v.block);
    uint32_t blocks = static_cast<uint32_t>(free_breakfast::math::idivup<int64_t>(threads, block));
    int32_t sb = v.folded ? 11 : 10;
    auto launch = [&] {
      v.fn<<<blocks, block>>>(n_task, bra.n_rec(), K.n_rec(), bra.n_pair(), K.n_pair(), n_ao, row0,
                              n_row, n_col, bra.d[0], bra.d[1], bra.d[2], bra.d[3], bra.d[4],
                              bra.d[5], bra.d[6], bra.d[7], bra.d[8], bra.d[9], bra.d[sb], K.d[0],
                              K.d[1], K.d[2], K.d[3], K.d[4], K.d[5], K.d[6], K.d[7], K.d[8],
                              K.d[9], K.d[sb], bra.d_rec0, bra.d_rec1, bra.d_off_a, bra.d_off_b,
                              K.d_rec0, K.d_rec1, K.d_off_a, K.d_off_b, d_tb, d_tk, d_pidx, d_eri);
      CK(cudaGetLastError());
    };
    std::vector<float> ms;
    for (int32_t r = 0; r <= reps; ++r) { // the first run is a warm-up and the checked output
      CK(cudaMemset(d_eri, 0, n_eri * sizeof(double)));
      CK(cudaDeviceSynchronize());
      CK(cudaEventRecord(e0));
      launch();
      CK(cudaEventRecord(e1));
      CK(cudaEventSynchronize(e1));
      float t;
      CK(cudaEventElapsedTime(&t, e0, e1));
      if (r == 0) {
        CK(cudaMemcpy(out.data(), d_eri, n_eri * sizeof(double), cudaMemcpyDeviceToHost));
      } else {
        ms.push_back(t);
      }
    }
    std::sort(ms.begin(), ms.end());
    double med = ms[ms.size() / 2];
    if (vi == 0) {
      ref = out;
      t0 = med;
    }
    double dev = 0.0, mx = 0.0;
    size_t nz_ref = 0, nz_out = 0;
    for (size_t i = 0; i < n_eri; ++i) {
      dev = std::max(dev, std::fabs(out[i] - ref[i]));
      mx = std::max(mx, std::fabs(ref[i]));
      nz_ref += ref[i] != 0.0;
      nz_out += out[i] != 0.0;
    }
    std::printf("%-20s %10.2f %10.2f %8.2f %12.3e %12.3e%s\n", v.name, ms.front(), med, t0 / med,
                dev, dev / mx, nz_ref == nz_out ? "" : "  NONZERO COUNT DIFFERS");
    if (vi == 0)
      std::printf("  (v0: max |element| %.6e, %zu nonzero)\n", mx, nz_ref);
  }
  return 0;
}
