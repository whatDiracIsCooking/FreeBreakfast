#!/usr/bin/env bash
# Compile the kernel libraries for the backend you are NOT building, to
# catch the class of bug that a green build on one backend cannot see.
#
#   devtools/cross-backend-check.sh [--fresh] [-j N] [--native] [--plan]
#
# WHY THIS EXISTS. A build targets exactly one backend, and the two are
# compiled by different front ends: a .cu goes through nvcc under CUDA and
# through clang's `-x hip` under HIP. nvcc is the more permissive of the two,
# so code that only clang rejects compiles clean, passes every test, and ships
# -- and the first sign of trouble is a ROCm build weeks later.
#
# A concrete example of the class: a functor that carries a `const` member of
# CLASS type is non-trivially-copyable under clang, so it fails the
# device_functor concept WarpWraps's parallel_for requires -- yet nvcc accepts it.
# Such code compiles clean, stays green across the whole CUDA tier, and only
# fails when someone builds ROCm. See WarpWraps's docs/architecture.md for the rule.
#
# WHAT IT BUILDS. The CMake project (CMakeLists.txt): the forked kernel
# libraries and the C ABI library they link, configured with its preset for
# the backend (hip or cuda) into its own build directory.
# build-hip and build-cuda, which cargo links, are not touched.
#
# WHAT IT COSTS. This is a COMPILE-ONLY check -- no tests, no device -- which
# is why it is worth running every time a change touches a .cu. NO TIMINGS
# ARE QUOTED HERE ON PURPOSE: the build compiles WarpWraps's module surface as
# well as the kernels, so the cost tracks the dependency and a number measured
# today would be stale by the next submodule bump.
#
# WHAT IT DOES NOT DO. It proves the other backend COMPILES, not that it runs:
# no kernel is launched and no result is checked. A real ROCm box running
# `devtools/test.py pr --preset hip` (tier 4 on that card) is still the stronger
# statement. This is the cheap check you can afford every time.
#
# Flags:
#   --fresh         wipe the CMake cache first. Needed after changing a
#                   toolchain variable, which a plain reconfigure keeps.
#                   Implied, with a line saying so, when the tree's cached
#                   C++ compiler is gone or reports another version.
#   -j N            parallel compile jobs (default: BUILD_JOBS from
#                   devtools/config.sh, or Ninja's own choice when empty).
#   --native        skip the container and run cmake here. Implied when this
#                   host already has the target backend's toolchain.
#   --plan          print the backend, the preset, the build directory,
#                   the probe and the image this run would use, and exit
#                   without building.
#
# WHICH BACKEND. CROSS_CHECK_BACKEND (CUDA or HIP; devtools/config.sh's
# default is HIP) decides it, and the preset of that name (hip or cuda)
# builds it. Unless set, the probe (hipconfig or nvcc) and the image
# (<PROJECT_NAME>:hip or :cuda) follow the backend, and a CUDA run builds into
# CROSS_CHECK_BUILD_DIR with -cuda appended, so the two backends never
# reconfigure one cache back and forth. The configure emits the FelizJueves
# units through devtools/emit-kernels.py (docs/build.md, "Build and test"),
# so it needs a python3 that is 3.12 or later and the deps/FelizJueves
# submodule: without them the run stops with exit 2 before any cmake. In the
# image the generation cache is the host's, mounted, so a worktree's run
# hits the entry the primary checkout already holds. After configuring, the
# backend in the
# tree's CMakeCache.txt is checked against the one resolved here, and a
# mismatch stops the run with exit 2.
#
# Exit status: 0 the other backend compiles, 1 it does not, 2 the check could
# not be run at all (no toolchain and no usable image) -- never a silent skip,
# because the machines least likely to have ROCm are exactly the ones where
# this is worth knowing.
#: -- help stops here --
#
# Deliberately NOT a git hook. It needs docker and a ~20GB image, so on a host
# without them it can only skip -- and a gate that silently does nothing on the
# machine that most needs it is worse than no gate. Run it before opening a PR
# that touches a .cu.
#
# Deliberately NOT devcontainer.sh --hip either: that brings up a full
# devcontainer with its own volumes and per-worktree state, which is the right
# tool for working IN the HIP backend and far too much machinery for a
# compile-only check.
set -euo pipefail

# What the caller set, before config.sh fills in its defaults.
user_tool=${CROSS_CHECK_TOOL-}
user_image=${CROSS_CHECK_IMAGE-}
user_build_dir=${CROSS_CHECK_BUILD_DIR-}

# shellcheck source=./lib.sh
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
cd "$REPO_ROOT"

usage() { usage_from_header "${BASH_SOURCE[0]}"; }

fresh=0
native=0
plan=0
jobs=$BUILD_JOBS

while [ $# -gt 0 ]; do
  case "$1" in
    --fresh) fresh=1 ;;
    --native) native=1 ;;
    --plan) plan=1 ;;
    -j) shift; jobs=${1:?-j needs a value} ;;
    -j*) jobs=${1#-j} ;;
    -h|--help) usage; exit 0 ;;
    *) echo "cross-backend-check: unknown argument '$1'" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

refuse() {
  echo "cross-backend-check: $*" >&2
  exit 2
}

backend=${CROSS_CHECK_BACKEND^^}
case "$backend" in
  CUDA|HIP) ;;
  *) refuse "CROSS_CHECK_BACKEND='$CROSS_CHECK_BACKEND' is neither CUDA nor HIP" ;;
esac

if [ "$backend" = CUDA ]; then default_probe=nvcc; else default_probe=hipconfig; fi
probe=${user_tool:-$default_probe}
image=${user_image:-${PROJECT_NAME}:${backend,,}}
build_dir=$CROSS_CHECK_BUILD_DIR
if [ -z "$user_build_dir" ] && [ "$backend" = CUDA ]; then
  build_dir=$build_dir-cuda
fi
rust_preset=${backend,,}

if [ "$plan" = 1 ]; then
  echo "backend=$backend"
  echo "rust_preset=$rust_preset"
  echo "build_dir=$build_dir"
  echo "probe=$probe"
  echo "image=$image"
  exit 0
fi

# ---------------------------------------------------------------------------
# Phase 1: run the check, here, with cmake
# ---------------------------------------------------------------------------
run_here() {
  # The root's CMake project, configured from the root, where its presets are.
  local tree=$build_dir drift="" cached
  case "$tree" in /*) ;; *) tree=$REPO_ROOT/$tree ;; esac
  # The key runs no generator: it fails where the configure's emit would,
  # and that is a check that could not run, not a backend that does not
  # compile.
  python3 devtools/emit-kernels.py --key >/dev/null ||
    refuse "devtools/emit-kernels.py cannot run here, and the configure" \
      "calls it: it needs python3 >= 3.12 and deps/FelizJueves"
  local -a cfg=(cmake --preset "$rust_preset" -B "$tree")
  # A tree configured by a compiler that has since changed cannot configure
  # again (#1333; the nightly's build-cross-check failed every night after
  # the image's clang moved, #1556).
  if [ "$fresh" = 1 ]; then
    cfg+=(--fresh)
  elif drift=$(build_tree_compiler_drift "$tree"); then
    echo "cross-backend-check: compiler changed ($drift) in $tree;" \
      "reconfiguring with --fresh"
    cfg+=(--fresh)
  fi
  echo "cross-backend-check: configuring for $backend (preset=$rust_preset) -> $tree"
  "${cfg[@]}"

  # A PASS line naming a backend that was not compiled is what this replaced
  # (#1528).
  cached=$(sed -n 's/^FREE_BREAKFAST_GPU_BACKEND:[A-Z]*=//p' "$tree/CMakeCache.txt")
  [ "$cached" = "$backend" ] ||
    refuse "$tree is configured for '${cached:-nothing}', not $backend"

  # --fresh keeps the objects, and one clang's module files are errors to
  # another, so a drifted tree is cleaned too.
  [ -z "$drift" ] || cmake --build "$tree" --target clean

  local -a bld=(cmake --build "$tree")
  [ -n "$jobs" ] && bld+=(-j "$jobs")
  echo "cross-backend-check: building the kernel libraries"
  "${bld[@]}"
}

# ---------------------------------------------------------------------------
# Phase 0: decide where to run it
# ---------------------------------------------------------------------------
# The toolchain for the OTHER backend is by definition not in the container you
# develop in -- the cuda image has no ROCm, and a HIP build needs no CUDA. So
# the normal path is a one-shot `docker run` against the other backend's image,
# from wherever you are, with no devcontainer involved.
if [ "$native" = 1 ] || command -v "$probe" >/dev/null 2>&1; then
  run_here
  echo "cross-backend-check: PASS ($backend compiles: the kernel" \
    "libraries with preset $rust_preset)"
  exit 0
fi

if ! command -v docker >/dev/null 2>&1; then
  cat >&2 <<EOF
cross-backend-check: cannot run -- no '$probe' on this machine and no docker.

  This needs either the $backend toolchain here, or the image that has it.
  devtools/doctor.sh reports which tools this machine actually has.
EOF
  exit 2
fi

if ! docker image inspect "$image" >/dev/null 2>&1; then
  cat >&2 <<EOF
cross-backend-check: cannot run -- docker image '$image' is not built.

  Build it once (it is large; build.sh walks the chain, since
  docker/Dockerfile.${backend,,} needs docker/Dockerfile.base tagged first):

    docker/build.sh ${backend,,}

  That tags <PROJECT_NAME>:${backend,,}, which is what CROSS_CHECK_IMAGE
  defaults to. Or set CROSS_CHECK_IMAGE to an image with the $backend toolchain.
EOF
  exit 2
fi

# --native inside, so the container does not re-derive any of this. The repo is
# bind-mounted at /workspace; .git is deliberately NOT mounted, since configure
# and build read none of it and a worktree's .git points outside the workspace.
# Running as the caller's uid keeps the build directory host-owned.
# The generation cache is mounted for the same reason: with no .git the
# driver inside takes /workspace for the primary checkout, and a worktree
# would emit an entry of its own.
emit_cache=${FB_EMIT_CACHE_DIR:-${PRIMARY_ROOT:-$REPO_ROOT}/.build-object-cache/emit}
mkdir -p "$emit_cache"
echo "cross-backend-check: no '$probe' here -- running in $image"
declare -a docker_args=(
  run --rm
  -u "$(id -u):$(id -g)"
  -v "$REPO_ROOT:/workspace"
  -v "$emit_cache:/emit-cache"
  -w /workspace
  -e FB_EMIT_CACHE_DIR=/emit-cache
  -e "CROSS_CHECK_BACKEND=$backend"
  -e "CROSS_CHECK_BUILD_DIR=$build_dir"
  "$image"
  devtools/cross-backend-check.sh --native
)
[ "$fresh" = 1 ] && docker_args+=(--fresh)
[ -n "$jobs" ] && docker_args+=(-j "$jobs")

docker "${docker_args[@]}"
