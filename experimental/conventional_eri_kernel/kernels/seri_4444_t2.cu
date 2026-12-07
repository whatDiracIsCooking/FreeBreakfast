#include "seri_4444_tower.cuh"
__global__ void seri_4444_t2(SERI_PARAMS) {
  tower::body<2>(SERI_ARGS);
}
