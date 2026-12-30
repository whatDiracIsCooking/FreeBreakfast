#!/usr/bin/env bash
# Builds ./bench: the committed kernels (v0, copied at c01ce73d) and the hand
# variants, for one CUDA arch (ARCH, default sm_86, the RTX 3080), and prints
# each kernel's registers and stack frame (all of ptxas's output is in
# build/ptxas.txt). `eval_boys.h` is an emitted file: devtools/emit-kernels.py
# prints the generation cache entry that holds it (docs/build.md, "Build and
# test"), a hit in seconds and a miss in minutes.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
arch=${ARCH:-sm_86}
out=$here/build
entry=$(python3 "$root/devtools/emit-kernels.py")
mkdir -p "$out"
flags=(-std=c++20 -O3 -arch="$arch" -DFJ_WAVEFRONT=32
       -I"$root/deps/FelizJueves/include" -I"$entry/integrals/kernels/shared"
       -I"$root/device_headers" -I"$root/deps/WarpWraps/src" -I"$here/kernels")
objs=()
for src in "$here"/kernels/seri_*.cu "$here"/bench.cu; do
  obj=$out/$(basename "${src%.cu}").o
  objs+=("$obj")
  rm -f "$obj"
  nvcc "${flags[@]}" -Xptxas -v -c "$src" -o "$obj" 2> "$obj.log" &
done
wait
: > "$out/ptxas.txt"
for obj in "${objs[@]}"; do
  [ -f "$obj" ] || { cat "$obj.log"; exit 1; }
  cat "$obj.log" >> "$out/ptxas.txt"
done
nvcc "${flags[@]}" "${objs[@]}" -o "$here/bench"
# one line a kernel: name, registers, stack frame, spill loads. The name is
# read off its mangling, _Z<length><name>.
awk '/Compiling entry/ { if (match($0, /_Z[0-9]+seri/)) {
         n = substr($0, RSTART + 2, RLENGTH - 6) + 0; k = substr($0, RSTART + RLENGTH - 4, n) } }
     /stack frame/ { st = $1; sl = $(NF - 3) }
     /Used [0-9]+ registers/ && k != "" {
       match($0, /Used [0-9]+ registers/); r = substr($0, RSTART + 5, RLENGTH - 15)
       printf "%-16s %4s regs %6s B stack %6s B spill loads\n", k, r, st, sl; k = "" }' "$out/ptxas.txt"
