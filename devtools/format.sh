#!/usr/bin/env bash
# The formatters: clang-format over the kernel sources, ruff format over
# Python, and rustfmt over the workspace.
#
#   devtools/format.sh                 rewrite every tracked file in place
#   devtools/format.sh --check         report, rewrite nothing, exit 1 on drift
#   devtools/format.sh [--check] F...  the same, over just these files
#   devtools/format.sh --check --emitted DIR [F...]
#                                      and the kernel sources under DIR
#
# --emitted DIR is the entry devtools/emit-kernels.py prints: the units no
# checkout tracks, at their paths relative to the checkout. Each is checked
# under the .clang-format that governs that path in this checkout (the
# kernels' directories carry a DisableFormat one), which is not the one
# clang-format would find from inside a cache. It is check-only, an entry
# being shared and never rewritten, and it is CI's: the commit hook does not
# pass it, since a hook must not emit. A stderr line per .clang-format counts
# the units read under it. Exit 2 when DIR is no directory or --check is not
# given.
#
# --check is what the pre-commit hook and CI's `lint` job run, so neither ever
# rewrites a file behind your back: they fail, and you run this script without
# --check to fix it. That keeps the rule .pre-commit-config.yaml states -- no
# formatter or linter runs as a fixer from a hook -- while the format itself
# is still enforced.
#
# Both tools are pinned by uv.lock (clang-format is the PyPI wheel, so host and
# image run the identical binary; two clang-format minors can disagree on the
# same file). find_tool, not `command -v`, resolves them: they live in .venv/bin
# on the host and /opt/venv/bin in the image, and only the second is on PATH.
# An image built before the wheel was locked falls back to the apt
# clang-format-23 on PATH -- `devcontainer.sh rebuild` to get the pinned one.
#
# Rust is rewritten here and checked elsewhere: `cargo +<pin> fmt --all` runs
# when the files (every tracked one by default) hold a workspace `.rs`, over
# the whole workspace, cargo formatting crates and not files. <pin> is the
# pinned nightly toolchain, docker/Dockerfile.base's ARG RUST_NIGHTLY, since
# rustfmt.toml's import options are unstable and a stable rustfmt skips them.
# --check leaves Rust to `devtools/test.py cargo-lint` (--fmt-only: the commit
# hook's), which runs the same command with --check on the same pin, so the
# check has one home (tests/pytest/test_test_py.py holds the two to one pin).
#
# cmake-format is deliberately not here: cmake-lint (devtools/cmake-lint.sh)
# covers CMake, and cmakelang's formatter is unmaintained. deps/ is never
# touched -- the submodule's style is its repository's business.
set -euo pipefail

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

check=0
emitted=""
has_emitted=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --check) check=1 ;;
    --emitted)
      [ "$#" -ge 2 ] || { echo "format: --emitted needs a directory" >&2; exit 2; }
      emitted=$2
      has_emitted=1
      shift
      ;;
    --emitted=*)
      emitted=${1#--emitted=}
      has_emitted=1
      ;;
    *) break ;;
  esac
  shift
done
if [ "$has_emitted" = 1 ]; then
  if [ "$check" != 1 ]; then
    echo "format: --emitted is read, never rewritten: pass --check" >&2
    exit 2
  fi
  # Resolved from the caller's directory, before the cd below.
  given=$emitted
  emitted=$([ -n "$given" ] && cd "$given" 2>/dev/null && pwd) || {
    echo "format: --emitted '$given': not a directory" >&2
    exit 2
  }
fi
cd "$REPO_ROOT"

# The kernel sources' extensions (docs/style.md), written here once for the
# shell side. The hooks' `files:` in .pre-commit-config.yaml, CI's `lint`
# globs and .editorconfig cannot source this file, so
# tests/pytest/test_hooks.py holds each equal to it.
KERNEL_EXTS='cu|cuh|h'
# And `.cpp`, which only experimental/'s host programs carry.
CPP_RE="\.(cpp|${KERNEL_EXTS})\$"
PY_RE='\.py$'

if [ "$#" -gt 0 ]; then
  files=("$@")
else
  mapfile -t files < <(git ls-files ':!:deps/**')
fi

cpp=()
py=()
rust=0
for f in "${files[@]}"; do
  [ -f "$f" ] || continue # a staged deletion
  case "$f" in deps/*) continue ;; esac
  if [[ "$f" =~ $CPP_RE ]]; then
    cpp+=("$f")
  elif [[ "$f" =~ $PY_RE ]]; then
    py+=("$f")
  elif [[ "$f" == *.rs ]]; then
    # Cargo.toml's `exclude`: no member lives under these.
    case "$f" in experimental/* | vendor/* | .claude/*) ;; *) rust=1 ;; esac
  fi
done

status=0

# The emitted kernel sources, each list keyed by the .clang-format nearest its
# path relative to the checkout.
declare -A emitted_by_style=()
if [ -n "$emitted" ]; then
  declare -A style_of=()
  while IFS= read -r f; do
    [[ "$f" =~ $CPP_RE ]] || continue
    rel=${f#"$emitted"/}
    dir=$(dirname "$rel")
    if [ -z "${style_of[$dir]:-}" ]; then
      d=$dir
      while [ "$d" != . ] && [ ! -f "$d/.clang-format" ]; do
        d=$(dirname "$d")
      done
      style_of[$dir]=$d/.clang-format
    fi
    emitted_by_style[${style_of[$dir]}]+=$f$'\n'
  done < <(find "$emitted" -type f | sort)
fi

if [ "${#cpp[@]}" -gt 0 ] || [ "${#emitted_by_style[@]}" -gt 0 ]; then
  CLANG_FORMAT=$(find_tool clang-format) || {
    echo "format: clang-format not found in ${VENV_PATHS} or on PATH" >&2
    echo "        run 'uv sync' (it is a dev dependency)" >&2
    exit 1
  }
  if [ "${#cpp[@]}" = 0 ]; then
    :
  elif [ "$check" = 1 ]; then
    "$CLANG_FORMAT" --dry-run -Werror "${cpp[@]}" || status=1
  else
    "$CLANG_FORMAT" -i "${cpp[@]}"
  fi
  mapfile -t styles < <(printf '%s\n' "${!emitted_by_style[@]}" | sort)
  for style in "${styles[@]}"; do
    [ -n "$style" ] || continue # no emitted unit
    mapfile -t units < <(printf '%s' "${emitted_by_style[$style]}")
    off=""
    grep -Eq '^DisableFormat: *true' "$style" 2>/dev/null &&
      off=", which disables the format"
    echo "format: ${#units[@]} emitted file(s) under $style$off" >&2
    "$CLANG_FORMAT" --dry-run -Werror --style="file:$REPO_ROOT/$style" \
      "${units[@]}" || status=1
  done
fi

if [ "${#py[@]}" -gt 0 ]; then
  RUFF=$(find_tool ruff) || {
    echo "format: ruff not found in ${VENV_PATHS} or on PATH; run 'uv sync'" >&2
    exit 1
  }
  if [ "$check" = 1 ]; then
    "$RUFF" format --force-exclude --check "${py[@]}" || status=1
  else
    "$RUFF" format --force-exclude "${py[@]}"
  fi
fi

if [ "$rust" = 1 ] && [ "$check" != 1 ]; then
  RUST_PIN=$(sed -n 's/^ARG RUST_NIGHTLY=//p' docker/Dockerfile.base)
  if ! command -v cargo >/dev/null 2>&1; then
    echo "format: cargo not found -- Rust left as it is (the toolchain is the container's)" >&2
  elif [ -z "$RUST_PIN" ]; then
    echo "format: docker/Dockerfile.base names no ARG RUST_NIGHTLY" >&2
    exit 1
  elif ! cargo "+$RUST_PIN" fmt --version >/dev/null 2>&1; then
    echo "format: rustfmt is not installed for the pinned toolchain $RUST_PIN: run" >&2
    echo "        rustup toolchain install $RUST_PIN --profile minimal --component rustfmt" >&2
    exit 1
  else
    cargo "+$RUST_PIN" fmt --all
  fi
fi

if [ "$status" != 0 ]; then
  echo >&2
  echo "format: files above are not formatted; run devtools/format.sh to fix" >&2
fi
exit "$status"
