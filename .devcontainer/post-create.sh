#!/usr/bin/env bash
# The devcontainer postCreateCommand, written once. All three variants
# (cuda, hip, combined) ran a byte-identical ~350-char one-liner inline in
# their devcontainer.json; JSON cannot include a shared fragment, so keeping
# them in sync by hand was the same drift trap CLAUDE.md calls out for
# PROJECT_NAME. Each devcontainer.json now just calls this script -- the same
# reasoning that already made seed-claude-config.sh a separate file.
#
# Strict, and still a list of independent steps: a container whose config was
# not seeded or whose hook was not installed is degraded, not unusable, so
# each step that may fail says so with `step_failed` and the next one runs.
# The script's status is its last step's, the gh wiring.
set -euo pipefail

step_failed() { echo "post-create: $1 failed; continuing" >&2; }

# The workspace path. In the JSON this was ${localWorkspaceFolder}, the HOST
# path -- which is also where the workspace is bind-mounted INSIDE the
# container (workspaceMount targets ${localWorkspaceFolder}), so inside here it
# is simply the parent of this script's own .devcontainer/ directory. Deriving
# it from the script location reproduces ${localWorkspaceFolder} without the
# JSON having to pass it in.
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
workspace=$(cd "$here/.." && pwd)
cd "$workspace" || exit 1

# Give the container its own Claude config so it does not come up logged out.
bash "$here/seed-claude-config.sh" || step_failed "seed-claude-config.sh"

# Drop Ubuntu's /etc/bash.bashrc sudo hint, which greets every interactive
# shell with `To run a command as administrator (user "root")...`. It
# advertises an escalation path NO variant of this container has:
# /etc/sudoers.d holds only the stock README and both root and ubuntu have
# LOCKED passwords (`passwd -S` prints `L`), so sudo can authenticate nobody
# -- and base/cuda do not even install the binary, it rides in on ROCm's
# rocm-smi-lib. Nothing in this repo calls sudo inside a container;
# in-container root is `docker exec -u root` from the host, which is how
# devcontainer.sh's name_host_gids does its one privileged step.
#
# This marker is that hint's own documented opt-out, and it is read BEFORE the
# `groups` call the hint makes to test for the sudo group -- so it also stops
# that call reporting an unnamed --group-add gid, belt and braces with
# name_host_gids.
touch "$HOME/.sudo_as_admin_successful" || step_failed "the sudo-hint marker"

# Trust the checkout, pull submodules, and locate the shared pre-commit hook.
#
# THE SUBMODULE STEP IS LOAD-BEARING HERE, not defensive boilerplate: deps/WarpWraps
# is where the crates get their GPU API, so a container whose submodule was never
# initialised cannot build it at all. It needs the `.git` bind mount to work (see
# README.md) -- in a worktree without it, `git` fails, this `&&` chain stops, and
# the missing submodule surfaces much later as a CMake error naming
# CMakeLists.txt.
#
# H stays empty when the chain stops before naming the hook, and the install
# below is then tried, and reported, as for a missing hook.
H=""
{
  git config --global --add safe.directory "$workspace" &&
    git submodule update --init --recursive &&
    H=$(git rev-parse --git-common-dir)/hooks/pre-commit
} ||
  step_failed "the git setup (safe.directory, submodules, the hook's path)"

# Install the pre-commit hook, but leave a HOST-installed one alone: the hook
# bakes in an absolute python, and a host install points at .venv while this
# container's would point at /opt/venv, so reinstalling here silently breaks
# committing from the host. Reinstall only when the hook is missing or is
# already this container's (/opt/venv). See CLAUDE.md.
if [ ! -e "$H" ] || grep -q /opt/venv "$H"; then
  pre-commit install -f || step_failed "pre-commit install"
else
  echo "pre-commit: host-installed hook left as is"
fi

# Wire gh into git so https clones/pushes authenticate, but only with a token.
if [ -n "${GH_TOKEN:-}" ]; then
  gh auth setup-git && git config --global url.https://github.com/.insteadOf git@github.com:
else
  echo "gh: no GH_TOKEN in env, skipping git credential setup"
fi
