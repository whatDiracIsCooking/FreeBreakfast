#include "seri_2222_variants.cuh"
__global__ void seri_2222_v1(SERI_PARAMS) {
  seri_2222_body<1, 1>(SERI_ARGS);
}
