#!/usr/bin/env bash
# Build both reproducers and run each with the tree's ROCBLAS_USE_HIPBLASLT=0
# and with the library's default, on the gfx1200, under the card's lock, from
# the repository root (in the HIP devcontainer):
#
#   experimental/rocblas_gfx1200/run.sh
set -euo pipefail
d=experimental/rocblas_gfx1200
out=$(mktemp -d)
for p in issue4118_wide issue4104_dot; do
    /opt/rocm/bin/hipcc -O2 "$d/$p.cpp" -lhipblas -o "$out/$p"
done
bash -c "source devtools/lib.sh && with_gpu_card hip bash -c '
    ROCBLAS_USE_HIPBLASLT=0 $out/issue4118_wide; $out/issue4118_wide'" | tee "$d/issue4118_wide.out"
bash -c "source devtools/lib.sh && with_gpu_card hip bash -c '
    ROCBLAS_USE_HIPBLASLT=0 $out/issue4104_dot; echo ---; $out/issue4104_dot'" | tee "$d/issue4104_dot.out"
