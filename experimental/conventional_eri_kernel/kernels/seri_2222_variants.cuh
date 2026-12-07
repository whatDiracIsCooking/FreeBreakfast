// seri<2,2,2,2> with issue #2858's candidates applied cumulatively, by hand.
// V is the last candidate applied (1..6); NR is the bra rows a thread owns,
// 1 until candidate 6. The generated blocks (the per-axis E tables, Boys and
// R) are the committed kernel's text, included from kernels/*.inc; what is
// written out here is everything around them that a candidate changes. The
// rolled loops below (V < 3) are the committed loops, with the tetrahedral
// index written as tet() in place of its expansion.
//
//   V >= 1  scatter once a task: w Vk accumulates over the records into
//           Vacc, transformed and scattered after the loops
//   V >= 2  Er is formed once per bra record, not once per record quartet
//   V >= 3  the G and Vk folds unrolled, so every index is a constant
//   V >= 4  E^{00}_0 = 1: exp(zeta PA.PB) is folded into s_ab/s_cd on the host
//   V >= 5  a thread whose rows are all dead (the upper half of a diagonal
//           bra pair) exits before the loops
//   V == 6  NR rows a thread (25 / NR threads a task): Boys, R and the ket
//           tables are shared by NR rows
#pragma once
#include "eval_boys.h"
#include "felizjueves/runtime.h"
#include "seri_params.h"

namespace {

// seri_2222_hc2_*: the committed kernel's d solid-harmonic CSR tables.
__device__ const int32_t hc2_off[6] = {0, 1, 2, 5, 6, 8};
__device__ const int32_t hc2_idx[8] = {1, 4, 0, 3, 5, 2, 0, 3};
__device__ const double hc2_val[8] = {
    1.7320508075688772, 1.7320508075688772,    (-0.5), (-0.5), 1.0, 1.7320508075688772,
    0.8660254037844386, (-0.8660254037844386),
};

// The Hermite index of (x, y, z) in hermite_targets order.
__host__ __device__ constexpr int32_t tet(int32_t x, int32_t y, int32_t z) {
  return ((x + y + z) * (x + y + z + 1) * (x + y + z + 2)) / 6 + ((y + z) * (y + z + 1)) / 2 + z;
}

// The spherical bra row (ra, rb)'s E^{mu nu}_p, every |p| <= 4: the committed
// loop, unchanged.
__device__ __forceinline__ void form_er(int32_t ra, int32_t rb, const double *Ebx,
                                        const double *Eby, const double *Ebz, double *Er) {
  for (int32_t e_z = 0; e_z < 35; e_z += 1) {
    Er[e_z] = 0.0;
  }
  for (int32_t sa_k = hc2_off[ra]; sa_k < hc2_off[(ra + 1)]; sa_k += 1) {
    int32_t ia = hc2_idx[sa_k];
    int32_t a_u = ((0 < ia) + (2 < ia));
    int32_t a_w = (ia - ((a_u * (a_u + 1)) / 2));
    int32_t ax = (2 - a_u);
    int32_t ay = (a_u - a_w);
    int32_t az = a_w;
    double ca = hc2_val[sa_k];
    for (int32_t sb_k = hc2_off[rb]; sb_k < hc2_off[(rb + 1)]; sb_k += 1) {
      int32_t ib_ = hc2_idx[sb_k];
      int32_t b_u = ((0 < ib_) + (2 < ib_));
      int32_t b_w = (ib_ - ((b_u * (b_u + 1)) / 2));
      int32_t bx = (2 - b_u);
      int32_t by = (b_u - b_w);
      int32_t bz = b_w;
      double cab = (ca * hc2_val[sb_k]);
      for (int32_t e_tx = 0; e_tx < ((ax + bx) + 1); e_tx += 1) {
        for (int32_t e_ty = 0; e_ty < ((ay + by) + 1); e_ty += 1) {
          for (int32_t e_tz = 0; e_tz < ((az + bz) + 1); e_tz += 1) {
            Er[tet(e_tx, e_ty, e_tz)] =
                (Er[tet(e_tx, e_ty, e_tz)] + (cab * ((Ebx[((((ax * 3) + bx) * 5) + e_tx)] *
                                                      Eby[((((ay * 3) + by) * 5) + e_ty)]) *
                                                     Ebz[((((az * 3) + bz) * 5) + e_tz)])));
          }
        }
      }
    }
  }
}

// G[q] = SUM_p Er[p] [p+q]^(0), |q| <= 4, |p| <= 4.
template <bool UNROLL>
__device__ __forceinline__ void fold_g(const double *Er, const double *R, double *G) {
  if constexpr (UNROLL) {
#pragma unroll
    for (int32_t q_x = 0; q_x < 5; q_x += 1) {
#pragma unroll
      for (int32_t q_y = 0; q_y < ((4 - q_x) + 1); q_y += 1) {
#pragma unroll
        for (int32_t q_z = 0; q_z < (((4 - q_x) - q_y) + 1); q_z += 1) {
          double g = 0.0;
#pragma unroll
          for (int32_t hp_x = 0; hp_x < 5; hp_x += 1) {
#pragma unroll
            for (int32_t hp_y = 0; hp_y < ((4 - hp_x) + 1); hp_y += 1) {
#pragma unroll
              for (int32_t hp_z = 0; hp_z < (((4 - hp_x) - hp_y) + 1); hp_z += 1) {
                g = (g + (Er[tet(hp_x, hp_y, hp_z)] * R[tet(hp_x + q_x, hp_y + q_y, hp_z + q_z)]));
              }
            }
          }
          G[tet(q_x, q_y, q_z)] = g;
        }
      }
    }
  } else {
    for (int32_t q_x = 0; q_x < 5; q_x += 1) {
      for (int32_t q_y = 0; q_y < ((4 - q_x) + 1); q_y += 1) {
        for (int32_t q_z = 0; q_z < (((4 - q_x) - q_y) + 1); q_z += 1) {
          double g = 0.0;
          for (int32_t hp_x = 0; hp_x < 5; hp_x += 1) {
            for (int32_t hp_y = 0; hp_y < ((4 - hp_x) + 1); hp_y += 1) {
              for (int32_t hp_z = 0; hp_z < (((4 - hp_x) - hp_y) + 1); hp_z += 1) {
                g = (g + (Er[tet(hp_x, hp_y, hp_z)] * R[tet(hp_x + q_x, hp_y + q_y, hp_z + q_z)]));
              }
            }
          }
          G[tet(q_x, q_y, q_z)] = g;
        }
      }
    }
  }
}

// Vacc[c nD + d] += w SUM_q E^{cd}_q(-X) G[q], per Cartesian column (c, d).
template <bool UNROLL>
__device__ __forceinline__ void fold_v(const double *Ekx, const double *Eky, const double *Ekz,
                                       const double *G, double w, double *Vacc) {
#define FOLD_V_BODY                                                                                \
  int32_t cx = (2 - c_u);                                                                          \
  int32_t cy = (c_u - c_w);                                                                        \
  int32_t cz = c_w;                                                                                \
  int32_t dx = (2 - d_u);                                                                          \
  int32_t dy = (d_u - d_w);                                                                        \
  int32_t dz = d_w;                                                                                \
  int32_t f_bx = (((cx * 3) + dx) * 5);                                                            \
  int32_t f_by = (((cy * 3) + dy) * 5);                                                            \
  int32_t f_bz = (((cz * 3) + dz) * 5);                                                            \
  double v = 0.0;                                                                                  \
  PRAGMA_U for (int32_t f_tx = 0; f_tx < ((cx + dx) + 1); f_tx += 1) {                             \
    double f_sy = 0.0;                                                                             \
    PRAGMA_U for (int32_t f_ty = 0; f_ty < ((cy + dy) + 1); f_ty += 1) {                           \
      double f_sz = 0.0;                                                                           \
      PRAGMA_U for (int32_t f_tz = 0; f_tz < ((cz + dz) + 1); f_tz += 1) {                         \
        f_sz = (f_sz + (Ekz[(f_bz + f_tz)] * G[tet(f_tx, f_ty, f_tz)]));                           \
      }                                                                                            \
      f_sy = (f_sy + (Eky[(f_by + f_ty)] * f_sz));                                                 \
    }                                                                                              \
    v = (v + (Ekx[(f_bx + f_tx)] * f_sy));                                                         \
  }                                                                                                \
  Vacc[(((((c_u * (c_u + 1)) / 2) + c_w) * 6) + (((d_u * (d_u + 1)) / 2) + d_w))] += w * v;
  if constexpr (UNROLL) {
#define PRAGMA_U _Pragma("unroll")
#pragma unroll
    for (int32_t c_u = 0; c_u < 3; c_u += 1) {
#pragma unroll
      for (int32_t c_w = 0; c_w < (c_u + 1); c_w += 1) {
#pragma unroll
        for (int32_t d_u = 0; d_u < 3; d_u += 1) {
#pragma unroll
          for (int32_t d_w = 0; d_w < (d_u + 1); d_w += 1) {
            FOLD_V_BODY
          }
        }
      }
    }
#undef PRAGMA_U
  } else {
#define PRAGMA_U
    for (int32_t c_u = 0; c_u < 3; c_u += 1) {
      for (int32_t c_w = 0; c_w < (c_u + 1); c_w += 1) {
        for (int32_t d_u = 0; d_u < 3; d_u += 1) {
          for (int32_t d_w = 0; d_w < (d_u + 1); d_w += 1) {
            FOLD_V_BODY
          }
        }
      }
    }
#undef PRAGMA_U
  }
#undef FOLD_V_BODY
}

// The ket onto solid harmonics and the scatter of one row's 25 elements: the
// committed loop, over the accumulated Vacc, whose w is already applied.
__device__ __forceinline__ void scatter_row(int32_t pr, const double *Vk, int32_t oc, int32_t od,
                                            int32_t other, int32_t n_ao, int32_t row0,
                                            int32_t n_row, int32_t n_col, const int32_t *pidx,
                                            double *eri) {
  double Tl[6];
  for (int32_t lam = 0; lam < 5; lam += 1) {
    for (int32_t td = 0; td < 6; td += 1) {
      double tl = 0.0;
      for (int32_t tl_k = hc2_off[lam]; tl_k < hc2_off[(lam + 1)]; tl_k += 1) {
        tl = (tl + (hc2_val[tl_k] * Vk[((hc2_idx[tl_k] * 6) + td)]));
      }
      Tl[td] = tl;
    }
    for (int32_t sig = 0; sig < 5; sig += 1) {
      int32_t pc = pidx[((oc + lam) * n_ao + (od + sig))];
      int32_t hi = (pr < pc) ? pc : pr;
      int32_t lo = (pr < pc) ? pr : pc;
      if ((((oc < od) + (od < oc)) + (sig < (lam + 1))) *
          ((row0 < (hi + 1)) * (hi < (row0 + n_row))) * (other + (pc < (pr + 1)))) {
        double sv = 0.0;
        for (int32_t sv_k = hc2_off[sig]; sv_k < hc2_off[(sig + 1)]; sv_k += 1) {
          sv = (sv + (hc2_val[sv_k] * Tl[hc2_idx[sv_k]]));
        }
        atomicAdd(&eri[((hi - row0) * n_col + lo)], sv);
      }
    }
  }
}

template <int32_t V, int32_t NR>
__device__ __forceinline__ void seri_2222_body(SERI_PARAMS) {
  static_assert(V >= 1 && V <= 6, "the candidates");
  static_assert(V == 6 || NR == 1, "rows a thread change at candidate 6 only");
  static_assert(25 % NR == 0, "a task's 25 rows in whole chunks");
  (void)n_brec;
  (void)n_krec;
  (void)n_bpair;
  (void)n_kpair;
  constexpr int32_t NCHUNK = 25 / NR;
  int32_t item = static_cast<int32_t>(threadIdx.x + blockIdx.x * blockDim.x);
  int32_t chunk = (item / n_task);
  int32_t task = (item - (chunk * n_task));
  if (chunk >= NCHUNK) {
    return;
  }
  int32_t tb = task_bra[task];
  int32_t tk = task_ket[task];
  int32_t b0 = brec0[tb];
  int32_t b1 = brec1[tb];
  int32_t k0 = krec0[tk];
  int32_t k1 = krec1[tk];
  int32_t oa = off_a[tb];
  int32_t ob = off_b[tb];
  int32_t oc = off_c[tk];
  int32_t od = off_d[tk];
  int32_t other = (((oa < oc) + (oc < oa)) + ((ob < od) + (od < ob)));
  int32_t bra_offdiag = ((oa < ob) + (ob < oa));
  int32_t r0 = (chunk * NR);

  // The thread's rows; before candidate 5 every row is kept and tested in the
  // loop, as committed. From candidate 5 a dead row is dropped here.
  int32_t nl = 0;
  int32_t row_x[NR];
  for (int32_t j = 0; j < NR; j += 1) {
    int32_t xr = r0 + j;
    int32_t ra = (xr / 5);
    int32_t rb = (xr - (ra * 5));
    if (V < 5 || bra_offdiag + (rb < (ra + 1))) {
      row_x[nl] = xr;
      nl += 1;
    }
  }
  if (nl == 0) {
    return;
  }

  double Ebx[45];
  double Eby[45];
  double Ebz[45];
  double Ekx[45];
  double Eky[45];
  double Ekz[45];
  double R[165];
  double G[35];
  double Er[NR][35];
  double Vacc[NR][36];
  for (int32_t j = 0; j < NR; j += 1) {
    for (int32_t i = 0; i < 36; i += 1) {
      Vacc[j][i] = 0.0;
    }
  }

  for (int32_t ib = b0; ib < b1; ib += 1) {
    double ze = zeta_ab[ib];
    double P0 = p_x[ib];
    double P1 = p_y[ib];
    double P2 = p_z[ib];
    double sb = s_ab[ib];
    {
      const auto zeta = ze;
      const auto half_inv_zeta = (0.5 / ze);
      const auto PA_x = pa_x[ib];
      const auto PB_x = pb_x[ib];
      const auto PA_y = pa_y[ib];
      const auto PB_y = pb_y[ib];
      const auto PA_z = pa_z[ib];
      const auto PB_z = pb_z[ib];
      auto *const Ex = Ebx;
      auto *const Ey = Eby;
      auto *const Ez = Ebz;
      if constexpr (V >= 4) {
#include "e_axis_22_noexp.inc"
      } else {
#include "e_axis_22.inc"
      }
    }
    if constexpr (V >= 2) {
#pragma unroll 1
      for (int32_t j = 0; j < nl; j += 1) {
        int32_t ra = (row_x[j] / 5);
        int32_t rb = (row_x[j] - (ra * 5));
        form_er(ra, rb, Ebx, Eby, Ebz, Er[j]);
      }
    }
    for (int32_t ik = k0; ik < k1; ik += 1) {
      double et = zeta_cd[ik];
      double PQ_x = (P0 - q_x[ik]);
      double PQ_y = (P1 - q_y[ik]);
      double PQ_z = (P2 - q_z[ik]);
      double theta = sqrt(((ze * et) / (ze + et)));
#include "r_8.inc"
      {
        const auto zeta = et;
        const auto half_inv_zeta = (0.5 / et);
        const auto PA_x = (0.0 - qc_x[ik]);
        const auto PB_x = (0.0 - qd_x[ik]);
        const auto PA_y = (0.0 - qc_y[ik]);
        const auto PB_y = (0.0 - qd_y[ik]);
        const auto PA_z = (0.0 - qc_z[ik]);
        const auto PB_z = (0.0 - qd_z[ik]);
        auto *const Ex = Ekx;
        auto *const Ey = Eky;
        auto *const Ez = Ekz;
        if constexpr (V >= 4) {
#include "e_axis_22_noexp.inc"
        } else {
#include "e_axis_22.inc"
        }
      }
      double w = (sb * s_cd[ik]);
#pragma unroll 1
      for (int32_t j = 0; j < nl; j += 1) {
        int32_t ra = (row_x[j] / 5);
        int32_t rb = (row_x[j] - (ra * 5));
        if constexpr (V < 5) {
          // the committed placement of the row's live test: after Boys, R and
          // the ket tables
          if (!(bra_offdiag + (rb < (ra + 1)))) {
            continue;
          }
        }
        if constexpr (V < 2) {
          form_er(ra, rb, Ebx, Eby, Ebz, Er[j]);
        }
        fold_g<(V >= 3)>(Er[j], R, G);
        fold_v<(V >= 3)>(Ekx, Eky, Ekz, G, w, Vacc[j]);
      }
    }
  }

  for (int32_t j = 0; j < nl; j += 1) {
    int32_t ra = (row_x[j] / 5);
    int32_t rb = (row_x[j] - (ra * 5));
    if (bra_offdiag + (rb < (ra + 1))) {
      int32_t pr = pidx[((oa + ra) * n_ao + (ob + rb))];
      scatter_row(pr, Vacc[j], oc, od, other, n_ao, row0, n_row, n_col, pidx, eri);
    }
  }
}

} // namespace

#define SERI_ARGS                                                                                  \
  n_task, n_brec, n_krec, n_bpair, n_kpair, n_ao, row0, n_row, n_col, zeta_ab, p_x, p_y, p_z,      \
      pa_x, pa_y, pa_z, pb_x, pb_y, pb_z, s_ab, zeta_cd, q_x, q_y, q_z, qc_x, qc_y, qc_z, qd_x,    \
      qd_y, qd_z, s_cd, brec0, brec1, off_a, off_b, krec0, krec1, off_c, off_d, task_bra,          \
      task_ket, pidx, eri
