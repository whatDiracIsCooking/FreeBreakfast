#include "seri_2222_variants.cuh"
__global__ void seri_2222_v2(SERI_PARAMS) {
  seri_2222_body<2, 1>(SERI_ARGS);
}
