#!/usr/bin/env bash
# run.sh: the whole check, over each case: water.toml (water) and
# water_skew.toml (a water with no symmetry). For each:
#
#   1. free-breakfast runs the DF-RHF and its gradient, and writes the MO
#      store, to .run/<case>;
#   2. reference/ccsd_reference.py solves the same integrals with PySCF's
#      RCCSD and takes the finite-difference gradient of PySCF's own
#      DF-CCSD energy, into .run/<case>/reference.json (about a minute a
#      case);
#   3. ccsd runs the energy and the gradient on the GPU and is checked
#      against that JSON, and its SCF gradient against the run's.
#
# FB_BINARY is the free-breakfast binary (default: the repository's
# target/release/free-breakfast, `cargo build --release -p fb-steps`);
# PYTHON one with PySCF (default python3: /opt/venv's in the container).
# CASES the cases to run (default: both).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
fb=${FB_BINARY:-$root/target/release/free-breakfast}
python=${PYTHON:-python3}
cd "$here"
mkdir -p .run
for case in ${CASES:-water water_skew}; do
    rm -rf ".run/$case"
    "$fb" "$case.toml"
    "$python" -I reference/ccsd_reference.py ".run/$case" "$case.xyz" \
        ".run/$case/reference.json" --gradient
    cargo run --release --bin ccsd -- ".run/$case" --gradient "$case.xyz" \
        --check ".run/$case/reference.json"
done
