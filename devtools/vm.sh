#!/usr/bin/env bash
# Bring a cloud GPU VM up, and check it before it is terminated, from the
# workstation host. docs/gpu-vm.md has the walkthrough.
#
#   devtools/vm.sh up <ssh-dest>     a fresh VM, end to end: git identity,
#                                    clone, Claude memory, the object cache
#                                    when the card's arch matches, the GitHub
#                                    token, then devtools/gpu-vm-setup.sh there
#   devtools/vm.sh shell <ssh-dest>  a shell in the VM's devcontainer
#   devtools/vm.sh cache <ssh-dest>  send the kernel object cache alone
#   devtools/vm.sh down <ssh-dest>   before terminating: report the VM's
#                                    unpushed work and copy its Claude memory
#                                    back into .temp/vm-memory-<date>/
#
#   --root <path>   the VM's checkout, ~/fb/main by default
#
# <ssh-dest> is anything ssh and rsync accept (`ubuntu@1.2.3.4`, a Host alias).
# `up` asks for the VM's own fine-grained GitHub token (Enter skips it); set
# VM_GH_TOKEN to skip the prompt. All are rerunnable: `up` clones only when
# the checkout is missing, and copies memory with --update.
#: --- end of `usage` output; what follows is for a reader of the file --------
#
# THE GIT IDENTITY is this checkout's user.name and user.email, written into
# the VM's global config, from which devcontainer.sh hands it to the
# container. The email must be a GitHub noreply address: on the 2026-11-17
# VM the docs' `<id>+<user>` template was pasted literally and beat every
# later `-c user.email`.
#
# THE TOKEN never touches the VM's disk: it goes over ssh's stdin into a 0600
# file on /dev/shm, which the setup's shell reads and deletes before running
# gpu-vm-setup.sh, so the devcontainer is created with GH_TOKEN in its
# environment (`${localEnv:GH_TOKEN}`). It is not on any command line here or
# there. A later `devcontainer.sh rebuild` on the VM needs it exported again.
#
# CLAUDE MEMORY is stored per project path, as the path with every
# non-alphanumeric character a `-`. So this checkout's memory goes to the
# VM's key for its own checkout, and comes back from every key the VM has a
# memory/ under (a worktree session gets its own). Nothing is merged back
# automatically: an older VM copy of a file must not overwrite a newer host
# one, and the host may have deleted files on purpose. `down` lists what the
# VM added or changed, for a reader to merge.
#
# THE OBJECT CACHE is .build-object-cache, devtools/gpu-object-cache.sh's:
# the kernel libraries' `.cu` objects, the slow half of a cold build, and a
# few hundred MB. It is keyed on content, the compiler's version and the salt
# (host processor, and the card's arch under `native`; root CMakeLists.txt),
# never on a path. So it is sent only when the VM's processor and card arch
# are this machine's: a 3080 store serves an A10 (both 8.6), not an A100 (8.0)
# or a GH200. It only adds entries there (no --delete). Nothing else is sent:
# cargo's target/ is keyed on absolute paths and is rebuilt on the VM.
#
# gpu-vm-setup.sh runs under `ssh -t`, so its output (the image build, the
# devcontainer CLI) reaches a terminal rather than a pipe.
# The remote scripts are single-quoted on purpose: they expand on the VM.
# shellcheck disable=SC2016,SC2029 # the remote scripts expand on the VM
set -euo pipefail

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

usage() { usage_from_header "${BASH_SOURCE[0]}"; }
say() { echo "vm: $*"; }
warn() { echo "vm: WARNING -- $*" >&2; }
die() { echo "vm: error: $*" >&2; exit 1; }

# shellcheck disable=SC2088  # the VM's home: realpath expands it there
remote_root='~/fb/main'
args=()
while [ $# -gt 0 ]; do
  case $1 in
    -h|--help) usage; exit 0 ;;
    --root) [ $# -ge 2 ] || die "--root needs a path"; remote_root=$2; shift ;;
    -*) echo "vm: unknown option '$1'" >&2; usage >&2; exit 2 ;;
    *) args+=("$1") ;;
  esac
  shift
done
if [ "${#args[@]}" -ne 2 ]; then
  usage >&2
  exit 2
fi
cmd=${args[0]}
dest=${args[1]}
case $cmd in up|down|shell|cache) ;; *) usage >&2; exit 2 ;; esac

[ ! -e /.dockerenv ] ||
  die "this is a container; run it on the workstation host (it needs ssh and rsync)"
for tool in ssh rsync; do
  command -v "$tool" >/dev/null 2>&1 || die "no $tool on this host"
done

root=${PRIMARY_ROOT:-$REPO_ROOT}
claude_dir=${CLAUDE_CONFIG_DIR:-$HOME/.claude}
project_key() { echo "${1//[^A-Za-z0-9]/-}"; }
local_memory=$claude_dir/projects/$(project_key "$root")/memory

# A first contact accepts the VM's new host key rather than stopping at a
# prompt; a changed key (a recycled IP) still refuses.
ssh_opts=(-o StrictHostKeyChecking=accept-new)
vm() { ssh "${ssh_opts[@]}" "$dest" "$@"; }
vm_tty() { ssh -t "${ssh_opts[@]}" "$dest" "$@"; }
# Run a bash script on the VM, with its arguments quoted for the remote shell.
vm_bash() {
  local script=$1
  shift
  vm "bash -s -- $(printf '%q ' "$@")" <<<"$script"
}

# One round trip for what every command needs: the VM's processor and card,
# its home, the checkout's absolute path (resolved there; need not exist),
# and whether it has rsync.
probe=$(vm "uname -m; nvidia-smi --query-gpu=compute_cap --format=csv,noheader \
  2>/dev/null | head -1; echo \$HOME; realpath -m $remote_root; \
  command -v rsync >/dev/null && echo rsync || echo none") ||
  die "cannot reach $dest over ssh"
remote_arch=$(sed -n 1p <<<"$probe")
remote_cap=$(sed -n 2p <<<"$probe")
remote_home=$(sed -n 3p <<<"$probe")
remote_abs=$(sed -n 4p <<<"$probe")
remote_rsync=$(sed -n 5p <<<"$probe")
remote_memory=$remote_home/.claude/projects/$(project_key "$remote_abs")/memory
say "$dest: $remote_arch, card compute ${remote_cap:-?}, checkout $remote_abs"

need_remote_rsync() {
  [ "$remote_rsync" != rsync ] || return 0
  say "installing rsync on $dest"
  vm 'sudo apt-get update -q && sudo apt-get install -y -q rsync'
  remote_rsync=rsync
}

# --- cache -----------------------------------------------------------------
vm_cache() {
  local store=${FREE_BREAKFAST_OBJECT_CACHE_DIR:-$root/.build-object-cache}
  local local_cap
  local_cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 || true)
  if [ "$remote_arch" != "$(uname -m)" ]; then
    say "object cache: skipped ($remote_arch VM, $(uname -m) here)"
  elif [ -z "$local_cap" ] || [ "$local_cap" != "$remote_cap" ]; then
    say "object cache: skipped (card compute ${remote_cap:-?} there, ${local_cap:-?} here: no entry would hit)"
  elif [ ! -d "$store" ]; then
    say "object cache: none at $store"
  else
    need_remote_rsync
    say "object cache: $(du -sh "$store" | cut -f1) -> $remote_abs/.build-object-cache"
    vm_bash 'mkdir -p "$1"' "$remote_abs/.build-object-cache"
    rsync -a --info=stats1 -e "ssh ${ssh_opts[*]}" "$store/" "$dest:$remote_abs/.build-object-cache/"
  fi
}

# --- up --------------------------------------------------------------------
vm_up() {
  local name email token
  name=${VM_GIT_NAME:-$(git -C "$root" config user.name || true)}
  email=${VM_GIT_EMAIL:-$(git -C "$root" config user.email || true)}
  [ -n "$name" ] || die "no git user.name here; set VM_GIT_NAME"
  case $email in
    *'<'*|*'>'*|'') die "git user.email '$email' is not usable; set VM_GIT_EMAIL to your GitHub noreply address" ;;
    *@users.noreply.github.com) ;;
    *) die "git user.email '$email' is not a GitHub noreply address; set VM_GIT_EMAIL to one" ;;
  esac

  if [ -n "${VM_GH_TOKEN+x}" ]; then
    token=$VM_GH_TOKEN
  else
    read -rsp "vm: the VM's GitHub token (fine-grained, this repo only; Enter skips): " token
    echo
  fi
  [ -n "$token" ] ||
    warn "no token: the container gets no gh auth or git push until you export GH_TOKEN there and rebuild"

  need_remote_rsync
  say "git identity and the clone"
  vm_bash '
    set -euo pipefail
    git config --global user.name "$1"
    git config --global user.email "$2"
    if [ -d "$3/.git" ]; then
      echo "vm: $3 already cloned; leaving it as it is"
    else
      mkdir -p "$(dirname "$3")"
      git clone -q https://github.com/whatDiracIsCooking/FreeBreakfast.git "$3"
    fi
  ' "$name" "$email" "$remote_abs"

  if [ -d "$local_memory" ]; then
    say "Claude memory -> $remote_memory"
    vm_bash 'mkdir -p "$1"' "$remote_memory"
    rsync -a --update -e "ssh ${ssh_opts[*]}" "$local_memory/" "$dest:$remote_memory/"
  else
    warn "no Claude memory at $local_memory; nothing to seed"
  fi

  vm_cache

  if [ -n "$token" ]; then
    vm 'umask 077 && cat >/dev/shm/fb-gh-token' <<<"$token"
  fi
  say "running devtools/gpu-vm-setup.sh on $dest (the first image build takes a while)"
  vm_tty "cd $(printf '%q' "$remote_abs") &&
    GH_TOKEN=\$(cat /dev/shm/fb-gh-token 2>/dev/null || true) &&
    rm -f /dev/shm/fb-gh-token && export GH_TOKEN &&
    devtools/gpu-vm-setup.sh" ||
    die "gpu-vm-setup.sh stopped; fix what it names and rerun \`devtools/vm.sh up $dest\`"

  say "done. Next:"
  say "  devtools/vm.sh shell $dest"
  say "  then inside: devtools/doctor.sh, BUILD_JOBS=24 devtools/test.py pr --preset default, and \`claude\` (log in once)"
}

# --- down ------------------------------------------------------------------
# Every worktree of the VM's checkout: uncommitted changes (submodules
# included), branches with commits upstream does not have (`git cherry`, so a
# rebase-merged branch is not a false alarm), submodule commits on no remote
# branch, and stashes. Prints one line per finding and `CLEAN` when none.
read -r -d '' REPORT <<'EOF' || true
set -uo pipefail
cd "$1" || { echo "no checkout at $1"; exit 1; }
git fetch -q origin || echo "note: git fetch failed; comparing with the last fetched origin"
found=0
flag() { echo "  $*"; found=1; }
while read -r wt; do
  [ -n "$(git -C "$wt" status --porcelain --ignore-submodules=none)" ] &&
    flag "uncommitted: $wt"
  while read -r sm; do
    flag "submodule commit on no remote branch: $wt/$sm"
  done < <(git -C "$wt" submodule foreach --quiet \
    '[ -n "$(git branch -r --contains HEAD 2>/dev/null)" ] || echo "$sm_path"' 2>/dev/null)
done < <(git worktree list --porcelain | sed -n 's/^worktree //p')
while read -r b; do
  [ -n "$(git rev-list -1 "$b" --not --remotes)" ] || continue
  n=$(git cherry origin/main "$b" | grep -c '^+')
  [ "$n" -eq 0 ] || flag "branch $b: $n commit(s) not upstream"
done < <(git for-each-ref --format='%(refname:short)' refs/heads)
n=$(git stash list | wc -l)
[ "$n" -eq 0 ] || flag "$n stash(es)"
[ "$found" = 1 ] || echo "  CLEAN"
EOF

vm_down() {
  need_remote_rsync
  say "unsaved work on $dest:"
  local report
  report=$(vm_bash "$REPORT" "$remote_abs") || die "the report did not run: $report"
  echo "$report"

  local out dir key
  out=$root/.temp/vm-memory-$(date +%F)
  local -a dirs
  mapfile -t dirs < <(vm 'ls -d ~/.claude/projects/*/memory 2>/dev/null' || true)
  if [ "${#dirs[@]}" -eq 0 ]; then
    say "no Claude memory on $dest"
  else
    for dir in "${dirs[@]}"; do
      key=$(basename "$(dirname "$dir")")
      mkdir -p "$out/$key"
      rsync -a -e "ssh ${ssh_opts[*]}" "$dest:$dir/" "$out/$key/"
    done
    say "Claude memory copied to $out/"
    local main_copy
    main_copy=$out/$(basename "$(dirname "$remote_memory")")
    if [ -d "$main_copy" ] && [ -d "$local_memory" ]; then
      say "against $local_memory (merge by hand; a host-only file may be a deliberate delete):"
      diff -rq "$local_memory" "$main_copy" |
        sed -e "s|$local_memory|host|g" -e "s|$main_copy|vm|g" -e 's/^/  /' || true
    fi
  fi

  local host
  host=$(ssh -G "$dest" | sed -n 's/^hostname //p')
  say "left to do by hand:"
  say "  1. /logout in the VM's claude"
  say "  2. terminate in the Lambda console; check it shows no filesystem left attached"
  say "  3. revoke the VM's GitHub token"
  say "  4. ssh-keygen -R $host"
}

case $cmd in
  up) vm_up ;;
  down) vm_down ;;
  cache) vm_cache ;;
  shell) vm_tty "cd $(printf '%q' "$remote_abs") && devtools/devcontainer.sh shell" ;;
esac
