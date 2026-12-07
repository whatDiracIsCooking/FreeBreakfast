#include "seri_2222_variants.cuh"
__global__ void seri_2222_v5(SERI_PARAMS) {
  seri_2222_body<5, 1>(SERI_ARGS);
}
