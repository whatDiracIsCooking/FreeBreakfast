// seri<4,4,4,4> in a warp-shared tower, by hand: one warp a task, a block of
// one warp. Lane 0 forms the bra record's per-axis E tables once per bra
// record, and the ket record's tables, Boys and R[969] once per record
// quartet, into shared memory; then every lane runs the committed per-row
// code for the task's rows it owns (lane, lane + 32, lane + 64 of the 81),
// reading R and the tables from shared memory, where the committed kernel
// gives each of the 81 row threads its own copy of all of it on its stack.
// The generated blocks are the committed kernel's text (kernels/*.inc); the
// row code is the committed loops, with tet() for the tetrahedral index.
//
//   V == 0  the tower alone: a row's elements are scattered every record
//           quartet, as committed
//   V >= 1  scatter once: w Vk accumulates over the records, per owned row
//   V >= 2  Er is formed once per bra record, per owned row
#pragma once
#include "eval_boys.h"
#include "felizjueves/runtime.h"
#include "seri_params.h"

namespace tower {

// seri_4444_hc4_*: the committed kernel's g solid-harmonic CSR tables.
__device__ const int32_t hc4_off[10] = {
    0, 2, 4, 7, 10, 16, 19, 23, 25, 28,
};
__device__ const int32_t hc4_idx[28] = {
    1, 6, 4, 11, 1, 6, 8, 4, 11, 13, 0, 3, 5, 10, 12, 14, 2, 7, 9, 0, 5, 10, 12, 2, 7, 0, 3, 10,
};
__device__ const double hc4_val[28] = {
    2.9580398915498085,
    (-2.9580398915498085),
    6.274950199005567,
    (-2.091650066335189),
    (-1.1180339887498947),
    (-1.1180339887498947),
    6.7082039324993685,
    (-2.3717082451262845),
    (-2.3717082451262845),
    3.162277660168379,
    0.375,
    0.75,
    (-3.0),
    0.375,
    (-3.0),
    1.0,
    (-2.3717082451262845),
    (-2.3717082451262845),
    3.162277660168379,
    (-0.5590169943749473),
    3.3541019662496843,
    0.5590169943749473,
    (-3.3541019662496843),
    2.091650066335189,
    (-6.274950199005567),
    0.7395099728874521,
    (-4.437059837324712),
    0.7395099728874521,
};

constexpr int32_t kRows = 81;  // a task's spherical bra rows, 9 x 9
constexpr int32_t kOwn = 3;    // rows a lane owns at most, ceil(81 / 32)
constexpr int32_t kHerm = 165; // |p| <= 8
constexpr int32_t kR = 969;    // |t| <= 16
constexpr int32_t kAxis = 225; // (la + 1)(lb + 1)(la + lb + 1)
constexpr int32_t kCart = 15;  // Cartesian g components

__host__ __device__ constexpr int32_t tet(int32_t x, int32_t y, int32_t z) {
  return ((x + y + z) * (x + y + z + 1) * (x + y + z + 2)) / 6 + ((y + z) * (y + z + 1)) / 2 + z;
}

// The spherical bra row (ra, rb)'s E^{mu nu}_p, every |p| <= 8: the committed
// loop, over the shared per-axis tables.
__device__ __forceinline__ void form_er(int32_t ra, int32_t rb, const double *Ebx,
                                        const double *Eby, const double *Ebz, double *Er) {
  for (int32_t e_z = 0; e_z < kHerm; e_z += 1) {
    Er[e_z] = 0.0;
  }
  for (int32_t sa_k = hc4_off[ra]; sa_k < hc4_off[(ra + 1)]; sa_k += 1) {
    int32_t ia = hc4_idx[sa_k];
    int32_t a_u = ((((0 < ia) + (2 < ia)) + (5 < ia)) + (9 < ia));
    int32_t a_w = (ia - ((a_u * (a_u + 1)) / 2));
    int32_t ax = (4 - a_u);
    int32_t ay = (a_u - a_w);
    int32_t az = a_w;
    double ca = hc4_val[sa_k];
    for (int32_t sb_k = hc4_off[rb]; sb_k < hc4_off[(rb + 1)]; sb_k += 1) {
      int32_t ib_ = hc4_idx[sb_k];
      int32_t b_u = ((((0 < ib_) + (2 < ib_)) + (5 < ib_)) + (9 < ib_));
      int32_t b_w = (ib_ - ((b_u * (b_u + 1)) / 2));
      int32_t bx = (4 - b_u);
      int32_t by = (b_u - b_w);
      int32_t bz = b_w;
      double cab = (ca * hc4_val[sb_k]);
      for (int32_t e_tx = 0; e_tx < ((ax + bx) + 1); e_tx += 1) {
        for (int32_t e_ty = 0; e_ty < ((ay + by) + 1); e_ty += 1) {
          for (int32_t e_tz = 0; e_tz < ((az + bz) + 1); e_tz += 1) {
            Er[tet(e_tx, e_ty, e_tz)] =
                (Er[tet(e_tx, e_ty, e_tz)] + (cab * ((Ebx[((((ax * 5) + bx) * 9) + e_tx)] *
                                                      Eby[((((ay * 5) + by) * 9) + e_ty)]) *
                                                     Ebz[((((az * 5) + bz) * 9) + e_tz)])));
          }
        }
      }
    }
  }
}

// G[q] = SUM_p Er[p] [p+q]^(0), |q| <= 8, |p| <= 8: the committed fold.
__device__ __forceinline__ void fold_g(const double *Er, const double *R, double *G) {
  for (int32_t q_x = 0; q_x < 9; q_x += 1) {
    for (int32_t q_y = 0; q_y < ((8 - q_x) + 1); q_y += 1) {
      for (int32_t q_z = 0; q_z < (((8 - q_x) - q_y) + 1); q_z += 1) {
        double g = 0.0;
        for (int32_t hp_x = 0; hp_x < 9; hp_x += 1) {
          for (int32_t hp_y = 0; hp_y < ((8 - hp_x) + 1); hp_y += 1) {
            for (int32_t hp_z = 0; hp_z < (((8 - hp_x) - hp_y) + 1); hp_z += 1) {
              g = (g + (Er[tet(hp_x, hp_y, hp_z)] * R[tet(hp_x + q_x, hp_y + q_y, hp_z + q_z)]));
            }
          }
        }
        G[tet(q_x, q_y, q_z)] = g;
      }
    }
  }
}

// Per Cartesian column (c, d): v = SUM_q E^{cd}_q(-X) G[q], the committed
// fold; ACC adds w v into Vk, else stores v.
template <bool ACC>
__device__ __forceinline__ void fold_v(const double *Ekx, const double *Eky, const double *Ekz,
                                       const double *G, double w, double *Vk) {
  for (int32_t c_u = 0; c_u < 5; c_u += 1) {
    for (int32_t c_w = 0; c_w < (c_u + 1); c_w += 1) {
      int32_t cx = (4 - c_u);
      int32_t cy = (c_u - c_w);
      int32_t cz = c_w;
      for (int32_t d_u = 0; d_u < 5; d_u += 1) {
        for (int32_t d_w = 0; d_w < (d_u + 1); d_w += 1) {
          int32_t dx = (4 - d_u);
          int32_t dy = (d_u - d_w);
          int32_t dz = d_w;
          int32_t f_bx = (((cx * 5) + dx) * 9);
          int32_t f_by = (((cy * 5) + dy) * 9);
          int32_t f_bz = (((cz * 5) + dz) * 9);
          double v = 0.0;
          for (int32_t f_tx = 0; f_tx < ((cx + dx) + 1); f_tx += 1) {
            double f_sy = 0.0;
            for (int32_t f_ty = 0; f_ty < ((cy + dy) + 1); f_ty += 1) {
              double f_sz = 0.0;
              for (int32_t f_tz = 0; f_tz < ((cz + dz) + 1); f_tz += 1) {
                f_sz = (f_sz + (Ekz[(f_bz + f_tz)] * G[tet(f_tx, f_ty, f_tz)]));
              }
              f_sy = (f_sy + (Eky[(f_by + f_ty)] * f_sz));
            }
            v = (v + (Ekx[(f_bx + f_tx)] * f_sy));
          }
          int32_t at =
              (((((c_u * (c_u + 1)) / 2) + c_w) * kCart) + (((d_u * (d_u + 1)) / 2) + d_w));
          if constexpr (ACC) {
            Vk[at] += w * v;
          } else {
            Vk[at] = v;
          }
        }
      }
    }
  }
}

// The ket onto solid harmonics and the scatter of one row's 81 elements, each
// scaled by w: the committed loop.
__device__ __forceinline__ void scatter_row(int32_t pr, const double *Vk, double w, int32_t oc,
                                            int32_t od, int32_t other, int32_t n_ao, int32_t row0,
                                            int32_t n_row, int32_t n_col, const int32_t *pidx,
                                            double *eri) {
  double Tl[kCart];
  for (int32_t lam = 0; lam < 9; lam += 1) {
    for (int32_t td = 0; td < kCart; td += 1) {
      double tl = 0.0;
      for (int32_t tl_k = hc4_off[lam]; tl_k < hc4_off[(lam + 1)]; tl_k += 1) {
        tl = (tl + (hc4_val[tl_k] * Vk[((hc4_idx[tl_k] * kCart) + td)]));
      }
      Tl[td] = tl;
    }
    for (int32_t sig = 0; sig < 9; sig += 1) {
      int32_t pc = pidx[((oc + lam) * n_ao + (od + sig))];
      int32_t hi = (pr < pc) ? pc : pr;
      int32_t lo = (pr < pc) ? pr : pc;
      if ((((oc < od) + (od < oc)) + (sig < (lam + 1))) *
          ((row0 < (hi + 1)) * (hi < (row0 + n_row))) * (other + (pc < (pr + 1)))) {
        double sv = 0.0;
        for (int32_t sv_k = hc4_off[sig]; sv_k < hc4_off[(sig + 1)]; sv_k += 1) {
          sv = (sv + (hc4_val[sv_k] * Tl[hc4_idx[sv_k]]));
        }
        atomicAdd(&eri[((hi - row0) * n_col + lo)], (w * sv));
      }
    }
  }
}

template <int32_t V>
__device__ __forceinline__ void body(SERI_PARAMS) {
  static_assert(V >= 0 && V <= 2, "the tower's variants");
  (void)n_brec;
  (void)n_krec;
  (void)n_bpair;
  (void)n_kpair;
  // the shared tower: the bra record's tables, the ket record's tables and R
  __shared__ double sEb[3 * kAxis];
  __shared__ double sEk[3 * kAxis];
  __shared__ double sR[kR];
  // a block is one warp and one task, so the exit is uniform over the warp
  const int32_t task = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (task >= n_task) {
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

  // the lane's live rows: lane, lane + 32, lane + 64, the upper half of a
  // diagonal bra pair dropped
  int32_t nl = 0;
  int32_t row_x[kOwn];
  for (int32_t j = 0; j < kOwn; j += 1) {
    int32_t xr = lane + 32 * j;
    int32_t ra = (xr / 9);
    int32_t rb = (xr - (ra * 9));
    if ((xr < kRows) * (bra_offdiag + (rb < (ra + 1)))) {
      row_x[nl] = xr;
      nl += 1;
    }
  }

  double Er[(V >= 2) ? kOwn : 1][kHerm];
  double G[kHerm];
  double Vk[(V >= 1) ? kOwn : 1][kCart * kCart];
  if constexpr (V >= 1) {
    for (int32_t j = 0; j < kOwn; j += 1) {
      for (int32_t i = 0; i < kCart * kCart; i += 1) {
        Vk[j][i] = 0.0;
      }
    }
  }

  for (int32_t ib = b0; ib < b1; ib += 1) {
    double ze = zeta_ab[ib];
    double P0 = p_x[ib];
    double P1 = p_y[ib];
    double P2 = p_z[ib];
    double sb = s_ab[ib];
    if (lane == 0) {
      const auto zeta = ze;
      const auto half_inv_zeta = (0.5 / ze);
      const auto PA_x = pa_x[ib];
      const auto PB_x = pb_x[ib];
      const auto PA_y = pa_y[ib];
      const auto PB_y = pb_y[ib];
      const auto PA_z = pa_z[ib];
      const auto PB_z = pb_z[ib];
      auto *const Ex = sEb;
      auto *const Ey = sEb + kAxis;
      auto *const Ez = sEb + 2 * kAxis;
#include "e_axis_44.inc"
    }
    __syncwarp();
    if constexpr (V >= 2) {
      for (int32_t j = 0; j < nl; j += 1) {
        int32_t ra = (row_x[j] / 9);
        int32_t rb = (row_x[j] - (ra * 9));
        form_er(ra, rb, sEb, sEb + kAxis, sEb + 2 * kAxis, Er[j]);
      }
    }
    for (int32_t ik = k0; ik < k1; ik += 1) {
      if (lane == 0) {
        double et = zeta_cd[ik];
        double PQ_x = (P0 - q_x[ik]);
        double PQ_y = (P1 - q_y[ik]);
        double PQ_z = (P2 - q_z[ik]);
        double theta = sqrt(((ze * et) / (ze + et)));
        {
          double *const R = sR;
#include "r_16.inc"
        }
        {
          const auto zeta = et;
          const auto half_inv_zeta = (0.5 / et);
          const auto PA_x = (0.0 - qc_x[ik]);
          const auto PB_x = (0.0 - qd_x[ik]);
          const auto PA_y = (0.0 - qc_y[ik]);
          const auto PB_y = (0.0 - qd_y[ik]);
          const auto PA_z = (0.0 - qc_z[ik]);
          const auto PB_z = (0.0 - qd_z[ik]);
          auto *const Ex = sEk;
          auto *const Ey = sEk + kAxis;
          auto *const Ez = sEk + 2 * kAxis;
#include "e_axis_44.inc"
        }
      }
      __syncwarp();
      double w = (sb * s_cd[ik]);
      for (int32_t j = 0; j < nl; j += 1) {
        int32_t ra = (row_x[j] / 9);
        int32_t rb = (row_x[j] - (ra * 9));
        double *er = Er[0];
        if constexpr (V >= 2) {
          er = Er[j];
        } else {
          form_er(ra, rb, sEb, sEb + kAxis, sEb + 2 * kAxis, er);
        }
        fold_g(er, sR, G);
        if constexpr (V >= 1) {
          fold_v<true>(sEk, sEk + kAxis, sEk + 2 * kAxis, G, w, Vk[j]);
        } else {
          fold_v<false>(sEk, sEk + kAxis, sEk + 2 * kAxis, G, w, Vk[0]);
          int32_t pr = pidx[((oa + ra) * n_ao + (ob + rb))];
          scatter_row(pr, Vk[0], w, oc, od, other, n_ao, row0, n_row, n_col, pidx, eri);
        }
      }
      // every lane is done with this quartet's R and ket tables before lane 0
      // overwrites them
      __syncwarp();
    }
    // and with this bra record's tables before the next one's
    __syncwarp();
  }

  if constexpr (V >= 1) {
    for (int32_t j = 0; j < nl; j += 1) {
      int32_t ra = (row_x[j] / 9);
      int32_t rb = (row_x[j] - (ra * 9));
      int32_t pr = pidx[((oa + ra) * n_ao + (ob + rb))];
      scatter_row(pr, Vk[j], 1.0, oc, od, other, n_ao, row0, n_row, n_col, pidx, eri);
    }
  }
}

} // namespace tower
