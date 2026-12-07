#include "seri_4444_tower.cuh"
__global__ void seri_4444_t1(SERI_PARAMS) {
  tower::body<1>(SERI_ARGS);
}
