#!/usr/bin/env bash
# Issue #2225's fallback: an nsys trace of a gly10 DF-RHF run, native and
# emulated, holding both of the card's locks.
#   experimental/gemm/emulation/profile.sh BINARY DIR
# DIR holds native/gly10.toml and emu/gly10.toml; each run writes its outputs,
# log, trace and nsys stats beside its config.
set -euo pipefail
bin=$(realpath "$1")
dir=$(realpath "$2")
lockdir=${GPU_LOCK_DIR:-/home/lostica/projects/FreeBreakfast/main/.sccache/gpu-locks}

exec {l0}>"$lockdir/cuda.0.lock"
exec {l1}>"$lockdir/cuda.1.lock"
echo "waiting for both cuda locks" >&2
flock "$l0"
flock "$l1"
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
  echo "card busy, waiting" >&2
  sleep 5
done

for m in native emu; do
  cd "$dir/$m"
  echo "+ $m" >&2
  nsys profile -t cuda,cublas --cuda-memory-usage=false -o prof --force-overwrite true \
    "$bin" gly10.toml >run.log 2>&1 || echo "$m: exit $?" >&2
  nsys stats -q -r cuda_gpu_kern_sum,cuda_api_sum,cublas_api_sum -f csv -o stats prof.nsys-rep \
    >/dev/null 2>&1 || echo "$m: nsys stats exit $?" >&2
done
