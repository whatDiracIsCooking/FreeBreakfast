#!/usr/bin/env bash
# Issue #2225's two experiments, one configuration per process, holding both
# of the card's cross-session locks so no other run shares the GPU.
#   experimental/gemm/emulation/run.sh [OUT [PARTS]]
# OUT defaults to results.txt, PARTS to "1 2 3" (the experiments to run).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/results.txt}
parts=${2:-1 2 3}
want() { [[ " $parts " == *" $1 "* ]]; }
probe=$here/target/release/emulation-probe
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

: >"$out"
run() {
  echo "+ $*" >&2
  "$probe" "$@" | tee -a "$out"
}

# 1. How much workspace emulation needs, per shape: synced after each call.
want 1 && for shape in k9920 k31000 h64 h200; do
  if [[ $shape == k* ]]; then
    run shape=$shape mode=native op=syrk sync=each
    run shape=$shape mode=native op=gemm sync=each
  else
    run shape=$shape mode=native sync=each
  fi
  for ws in none 128 512 1024 2048 4096; do
    run shape=$shape mode=emu ws=$ws sync=each
  done
done

# 2. The run's conditions, alone and together, from the probe as merged.
want 2 && for shape in k31000 h64; do
  run shape=$shape mode=emu
  run shape=$shape mode=emu ws=128
  run shape=$shape mode=emu free=2048
  run shape=$shape mode=emu sync=each
  run shape=$shape mode=emu beta=1
  run shape=$shape mode=emu ws=128 free=2048 sync=each beta=1
  run shape=$shape mode=emu ws=128 free=2048 sync=each beta=1 threshold=max
  if [[ $shape == k* ]]; then
    run shape=$shape mode=native op=syrk ws=128 free=2048 sync=each beta=1
  else
    run shape=$shape mode=native ws=128 free=2048 sync=each beta=1
  fi
done

# 3. The pass's two gemvs, which the trace (profile.sh) shows the emulated
# math mode reaching: J's n² × 62 (beta 1) and γ's (n · 155) × 62.
want 3 && for shape in jn62 jt62; do
  for mode in native emu; do
    for ws in none 4096; do
      run shape=$shape mode=$mode ws=$ws sync=each beta=1
    done
  done
done
nvidia-smi --query-compute-apps=pid,used_memory --format=csv >&2
