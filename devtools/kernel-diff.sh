#!/usr/bin/env bash
# Print what a change does to the emitted kernels, `diff -ru` of the
# FelizJueves units of two revisions: they are no files of the checkout
# (docs/build.md, "Build and test"), so no PR's diff shows them.
#
#   devtools/kernel-diff.sh <rev-a> [<rev-b>]
#
#   devtools/kernel-diff.sh origin/main          # main against this tree
#   devtools/kernel-diff.sh HEAD~1 HEAD | less   # the last commit alone
#
# <rev-b> is this checkout as it stands, uncommitted edits included, when it
# is not given. Each revision named is checked out in a temporary worktree,
# with deps/FelizJueves at the commit it pins (read from this checkout's
# submodule, which must hold it; nothing is fetched), and emitted by its own
# devtools/emit-kernels.py into the generation cache: seconds when the cache
# holds its entry, minutes when not, on the CPUs this process may run on
# (`taskset -c 0-11 devtools/kernel-diff.sh ...` for twelve of them). The
# worktrees are removed on the way out.
#
# The two trees are `a/` and `b/` in the output. stderr carries each
# driver's own `hit` or `miss` line.
#
# Exit status, diff's: 0 the same units, 1 they differ, 2 the comparison
# could not run (an unknown revision, one older than the driver, a
# FelizJueves commit this checkout does not hold, a generator that failed).
set -euo pipefail

# shellcheck source=./lib.sh
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
cd "$REPO_ROOT"

usage() { usage_from_header "${BASH_SOURCE[0]}"; }
refuse() {
  echo "kernel-diff: cannot run -- $*" >&2
  exit 2
}

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
esac
{ [ $# -eq 1 ] || [ $# -eq 2 ]; } || { usage >&2; exit 2; }
for rev in "$@"; do
  case "$rev" in
    -*) refuse "unknown flag: $rev" ;;
  esac
  git rev-parse --verify --quiet "$rev^{commit}" >/dev/null ||
    refuse "$rev is no commit of this repository"
done

scratch=$(mktemp -d)
# shellcheck disable=SC2329 # the EXIT trap calls it
cleanup() {
  local side
  for side in a b; do
    [ ! -e "$scratch/tree-$side" ] ||
      git worktree remove --force "$scratch/tree-$side" >/dev/null 2>&1 || true
  done
  rm -rf "$scratch"
  git worktree prune
}
trap cleanup EXIT

# Check <rev> out at $scratch/tree-<side>, its FelizJueves beside it. The
# submodule is an archive of its commit, not `git submodule update`, which
# would clone it again from its remote.
checkout() {
  local rev=$2 tree=$scratch/tree-$1 pin
  git worktree add --quiet --detach "$tree" "$rev" ||
    refuse "no worktree of $rev"
  [ -f "$tree/devtools/emit-kernels.py" ] ||
    refuse "$rev has no devtools/emit-kernels.py"
  pin=$(git rev-parse --verify --quiet "$rev:deps/FelizJueves") ||
    refuse "$rev has no deps/FelizJueves"
  git -C deps/FelizJueves cat-file -e "$pin^{commit}" 2>/dev/null ||
    refuse "deps/FelizJueves does not hold $pin, which $rev pins:" \
      "git submodule update --init deps/FelizJueves, or fetch in it"
  mkdir -p "$tree/deps/FelizJueves"
  git -C deps/FelizJueves archive "$pin" |
    tar -x -C "$tree/deps/FelizJueves" ||
    refuse "no FelizJueves $pin for $rev"
}

# Emit the kernels of the tree at <dir> and name their cache entry <side>.
emit() {
  local side=$1 dir=$2 entry
  entry=$(python3 "$dir/devtools/emit-kernels.py") ||
    refuse "the driver of side $side failed"
  ln -s "$entry" "$scratch/$side"
}

checkout a "$1"
emit a "$scratch/tree-a"
if [ $# -eq 2 ]; then
  checkout b "$2"
  emit b "$scratch/tree-b"
else
  emit b "$REPO_ROOT"
fi

cd "$scratch"
rc=0
diff -ru a b || rc=$?
cd "$REPO_ROOT"
exit "$rc"
