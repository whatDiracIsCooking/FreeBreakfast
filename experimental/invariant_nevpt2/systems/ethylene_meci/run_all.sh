#!/usr/bin/env bash
# The whole set of #4332, in order, from the repository root, on one card:
#
#   cmake --preset cuda && cmake --build --preset cuda -j 8
#   FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --release --locked -j 8 -p fb-steps --bin free-breakfast
#   bash -c 'source devtools/lib.sh && with_gpu_card cuda \
#       experimental/invariant_nevpt2/systems/ethylene_meci/run_all.sh'
set -euo pipefail
d=experimental/invariant_nevpt2/systems/ethylene_meci
py() { uv run --frozen --group tools python "$d/driver.py" "$@"; }

# CAS(2,2): confirm the intersection at the tree's point, the plane, the sweep
py close --cas 2 --steps 4
py geoms --cas 2
py sweep --cas 2
py tables --cas 2

# CAS(4,4), the issue's fallback: re-close from the CAS(2,2) point, the same again
py close --cas 4 --steps 12 --start "$d/meci.xyz"
py geoms --cas 4
py sweep --cas 4
py tables --cas 4
