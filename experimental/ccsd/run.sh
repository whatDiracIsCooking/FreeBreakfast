#!/usr/bin/env bash
# run.sh: the whole check, from this directory's water.toml.
#
#   1. free-breakfast runs the DF-RHF and writes the MO store to .run/water;
#   2. reference/ccsd_reference.py solves the same integrals with PySCF's
#      RCCSD and writes .run/water/reference.json (and prints PySCF's own
#      end-to-end DF-CCSD beside it);
#   3. ccsd runs on the GPU and is checked against that JSON.
#
# FB_BINARY is the free-breakfast binary (default: the repository's
# target/release/free-breakfast, `cargo build --release -p fb-steps`);
# PYTHON one with PySCF (default python3: /opt/venv's in the container).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
fb=${FB_BINARY:-$root/target/release/free-breakfast}
python=${PYTHON:-python3}
cd "$here"
rm -rf .run/water
mkdir -p .run
"$fb" water.toml
"$python" -I reference/ccsd_reference.py .run/water water.xyz .run/water/reference.json
cargo run --release --bin ccsd -- .run/water --check .run/water/reference.json
