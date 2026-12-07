// The parameter list every seri kernel here takes: the committed seri<...>'s,
// unchanged, so the harness launches each variant with the same arguments.
#pragma once
#include <stdint.h>

#define SERI_PARAMS                                                                                \
  int32_t n_task, int32_t n_brec, int32_t n_krec, int32_t n_bpair, int32_t n_kpair, int32_t n_ao,  \
      int32_t row0, int32_t n_row, int32_t n_col, const double *zeta_ab, const double *p_x,        \
      const double *p_y, const double *p_z, const double *pa_x, const double *pa_y,                \
      const double *pa_z, const double *pb_x, const double *pb_y, const double *pb_z,              \
      const double *s_ab, const double *zeta_cd, const double *q_x, const double *q_y,             \
      const double *q_z, const double *qc_x, const double *qc_y, const double *qc_z,               \
      const double *qd_x, const double *qd_y, const double *qd_z, const double *s_cd,              \
      const int32_t *brec0, const int32_t *brec1, const int32_t *off_a, const int32_t *off_b,      \
      const int32_t *krec0, const int32_t *krec1, const int32_t *off_c, const int32_t *off_d,      \
      const int32_t *task_bra, const int32_t *task_ket, const int32_t *pidx, double *eri

// The same list as arguments, for a kernel that hands its parameters on.
#define SERI_ARGS                                                                                  \
  n_task, n_brec, n_krec, n_bpair, n_kpair, n_ao, row0, n_row, n_col, zeta_ab, p_x, p_y, p_z,      \
      pa_x, pa_y, pa_z, pb_x, pb_y, pb_z, s_ab, zeta_cd, q_x, q_y, q_z, qc_x, qc_y, qc_z, qd_x,    \
      qd_y, qd_z, s_cd, brec0, brec1, off_a, off_b, krec0, krec1, off_c, off_d, task_bra,          \
      task_ket, pidx, eri

typedef void (*seri_kernel)(SERI_PARAMS);

__global__ void seri_0011_v0(SERI_PARAMS);
__global__ void seri_0011_v4(SERI_PARAMS);
__global__ void seri_2222_v0(SERI_PARAMS);
__global__ void seri_2222_v1(SERI_PARAMS);
__global__ void seri_2222_v2(SERI_PARAMS);
__global__ void seri_2222_v3(SERI_PARAMS);
__global__ void seri_2222_v4(SERI_PARAMS);
__global__ void seri_2222_v5(SERI_PARAMS);
__global__ void seri_2222_v6r5(SERI_PARAMS);
__global__ void seri_2222_v6r25(SERI_PARAMS);
__global__ void seri_4444_v0(SERI_PARAMS);
__global__ void seri_4444_v3u(SERI_PARAMS);
__global__ void seri_4444_t0(SERI_PARAMS);
__global__ void seri_4444_t1(SERI_PARAMS);
__global__ void seri_4444_t2(SERI_PARAMS);
