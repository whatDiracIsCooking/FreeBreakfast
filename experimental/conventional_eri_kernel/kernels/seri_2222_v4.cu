#include "seri_2222_variants.cuh"
__global__ void seri_2222_v4(SERI_PARAMS) {
  seri_2222_body<4, 1>(SERI_ARGS);
}
