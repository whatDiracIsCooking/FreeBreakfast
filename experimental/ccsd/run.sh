#!/usr/bin/env bash
# run.sh: the whole check, over each case: water.toml (water) and
# water_skew.toml (a water with no symmetry). For each:
#
#   1. free-breakfast runs the DF-RHF, its gradient and its Hessian, and
#      writes the MO store, to .run/<case>;
#   2. reference/ccsd_reference.py solves the same integrals with PySCF's
#      RCCSD and takes the finite-difference gradient of PySCF's own
#      DF-CCSD energy, into .run/<case>/reference.json (about a minute a
#      case);
#   3. reference/hessian_reference.py adds the Richardson difference of
#      ccsd's own analytic gradient, 36 runs of free-breakfast and
#      `ccsd --gradient --tight` (about two minutes a case);
#   4. ccsd runs the energy, the gradient and the Hessian on the GPU and is
#      checked against that JSON, and its SCF gradient and Hessian against
#      the run's.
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
cargo build --release --bin ccsd
for case in ${CASES:-water water_skew}; do
    rm -rf ".run/$case"
    "$fb" "$case.toml"
    "$python" -I reference/ccsd_reference.py ".run/$case" "$case.xyz" \
        ".run/$case/reference.json" --gradient
    FB_BINARY="$fb" "$python" -I reference/hessian_reference.py "$case.toml" \
        ".run/$case/reference.json"
    ./target/release/ccsd ".run/$case" --gradient "$case.xyz" --hessian \
        --check ".run/$case/reference.json"
done
