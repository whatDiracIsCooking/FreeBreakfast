#!/usr/bin/env bash
# Seed a cloud GPU VM's kernel object cache from this machine's, so its first
# build of the kernel libraries is warm rather than cold. Run it on the
# workstation, against a VM that gpu-vm-setup.sh has already cloned onto:
#
#   devtools/vm-cache-push.sh <ssh-dest> [<remote-root>]
#
# <ssh-dest> is anything ssh and rsync accept (`ubuntu@1.2.3.4`, a Host alias).
# <remote-root> is the VM's primary checkout, ~/fb/main by default.
# docs/gpu-vm.md, "Seeding the kernel object cache", has which hits to expect.
#: --- end of `usage` output; what follows is for a reader of the file --------
#
# THE STORE is .build-object-cache, devtools/gpu-object-cache.sh's: the kernel
# libraries' `.cu` objects, the slow half of a cold build, and a few hundred
# MB. It is keyed on content, the compiler's version and the salt (host
# processor, and the card's arch under `native`; root CMakeLists.txt), never
# on a path. So it hits wherever the VM's processor, CUDA toolkit and card
# arch match the ones that filled it, whatever the checkout's path: a 3080
# store serves an A10 (both 86) but not an H100 (90).
#
# The store is not pruned on the VM (no --delete): this only adds entries.
# Nothing else is sent: cargo's target/ is keyed on absolute paths and is
# rebuilt there, and sccache is in no part of this tree's build.
#
# A different processor (a GH200 against an x86-64 workstation) is refused:
# nothing in the store can hit there.
set -euo pipefail

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

usage() { usage_from_header "${BASH_SOURCE[0]}"; }
say() { echo "vm-cache-push: $*"; }
die() { echo "vm-cache-push: error: $*" >&2; exit 1; }

args=()
while [ $# -gt 0 ]; do
  case $1 in
    -h|--help) usage; exit 0 ;;
    -*) echo "vm-cache-push: unknown option '$1'" >&2; usage >&2; exit 2 ;;
    *) args+=("$1") ;;
  esac
  shift
done
if [ "${#args[@]}" -lt 1 ] || [ "${#args[@]}" -gt 2 ]; then
  usage >&2
  exit 2
fi
dest=${args[0]}
remote_root=${args[1]:-'~/fb/main'}

command -v rsync >/dev/null 2>&1 ||
  die "no rsync here -- run this on the workstation host, not in the container"

root=${PRIMARY_ROOT:-$REPO_ROOT}
object_cache=${FREE_BREAKFAST_OBJECT_CACHE_DIR:-$root/.build-object-cache}

# One round trip for everything the decisions need. The remote path is
# resolved there (~ is the VM user's home), and need not exist yet.
# shellcheck disable=SC2029  # $remote_root is meant to expand on the VM
probe=$(ssh "$dest" "uname -m; command -v rsync >/dev/null && echo rsync; \
  realpath -m $remote_root") || die "cannot reach $dest over ssh"
remote_arch=$(sed -n 1p <<<"$probe")
remote_rsync=$(sed -n 2p <<<"$probe")
remote_abs=$(sed -n 3p <<<"$probe")

[ "$remote_rsync" = rsync ] || die "$dest has no rsync (sudo apt-get install rsync)"
[ "$remote_arch" = "$(uname -m)" ] ||
  die "$dest is $remote_arch, this is $(uname -m): nothing in the store can hit there"

push() {
  local from=$1 to=$2
  shift 2
  # shellcheck disable=SC2029  # $to is resolved here, on purpose
  ssh "$dest" "mkdir -p '$to'"
  rsync -a --info=stats1 "$@" "$from/" "$dest:$to/"
}

if [ -d "$object_cache" ]; then
  say "GPU object cache: $(du -sh "$object_cache" | cut -f1) -> $dest:$remote_abs/.build-object-cache"
  push "$object_cache" "$remote_abs/.build-object-cache"
else
  say "no GPU object cache at $object_cache; nothing to send"
fi
