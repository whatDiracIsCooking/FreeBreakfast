#include "seri_2222_variants.cuh"
__global__ void seri_2222_v6r5(SERI_PARAMS) {
  seri_2222_body<6, 5>(SERI_ARGS);
}
