#!/usr/bin/env bash
# The whole set of #4354, in order, from the repository root, on one card. It ran
# on the gfx1200 (HIP), each command its own hold of the card's lock, so the other
# runs on the card could interleave between batches:
#
#   cmake --preset hip && cmake --build --preset hip -j 8
#   FB_RUST_BUILD_DIR=$PWD/build-hip cargo build --release --locked -j 8 -p fb-steps --bin free-breakfast
#   experimental/invariant_nevpt2/systems/psb3_meci/run_all.sh
set -euo pipefail
d=experimental/invariant_nevpt2/systems
py() { uv run --frozen --group tools python "$d/ethylene_meci/driver.py" "$@" --system psb3; }
held() { bash -c 'source devtools/lib.sh && with_gpu_card hip "$@"' _ "$@"; }
export OMP_NUM_THREADS=8

# The CASSCF intersection, from Park's QD-NEVPT2 one, along g
held uv run --frozen --group tools python "$d/ethylene_meci/driver.py" close --system psb3 --steps 10
py geoms
for set in loop0.002 loop0.02 cutg cuth; do
    held uv run --frozen --group tools python "$d/ethylene_meci/driver.py" sweep --system psb3 --only "$set"
done
py tables
# The active space's character at the point and at each loop's extremes
for r in close5.grad0:close5 loop0.002_21.energy:loop0.002_21 loop0.002_03.energy:loop0.002_03 \
    loop0.02_21.energy:loop0.02_21 loop0.02_15.energy:loop0.02_15; do
    uv run --frozen --group tools python "$d/psb3_meci/pi.py" "$d/psb3_meci/runs/${r%%:*}" \
        "$d/psb3_meci/geoms/${r##*:}.xyz"
done
# The artifact's measure, ethylene's tables beside PSB3's
uv run --frozen --group tools python "$d/fit.py" "$d/ethylene_meci/tables" \
    "$d/ethylene_meci/cas44/tables" "$d/psb3_meci/tables"
