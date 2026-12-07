#!/usr/bin/env bash
# Runs ./bench for both classes with the CUDA card held (with_gpu_card, the
# gates' own lock), so no other session's run shares it. Build first.
#   ./run.sh [atoms_2222] [atoms_0011] [reps]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=../../devtools/lib.sh
. "$here/../../devtools/lib.sh"
both() {
  "$here/bench" 2222 "${1:-24}" "${3:-5}"
  "$here/bench" 0011 "${2:-40}" "${3:-5}"
}
with_gpu_card cuda both "$@"
