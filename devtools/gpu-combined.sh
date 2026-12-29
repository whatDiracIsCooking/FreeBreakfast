#!/usr/bin/env bash
# Setup script of `gpu-combined`, the claude.ai cloud environment (Ubuntu
# 24.04, no GPU) that FelizJueves and the dynamics driver are developed in.
# Paste it into the environment's setup script field. It runs as root and
# uses no git, so it does not matter whether a repo is cloned yet; the
# per-repo steps at the bottom run only for a checkout that is already
# there. Every step is idempotent.
#
# What it installs, and for what:
#
#   FelizJueves      nvcc 13.0 and hipcc (ROCm 7.2.4): the two compilers its
#                    emitted kernels go through, and uv.
#   the dynamics     cargo with clippy and rustfmt, a C linker, and a uv
#   driver           Python with a shared libpython, which PyO3 links; PySCF
#                    arrives with `uv sync --group tools`. The driver is
#                    experimental/aims and experimental/aims-pyscf (and the
#                    toy, experimental/dynamics), and beside it the
#                    relativistic prototypes, experimental/relativistic,
#                    and the host DF-RHF other prototypes are written
#                    against, experimental/host_scf, and the implicit
#                    solvation over it, experimental/solvation:
#                    host-only packages outside the workspace, each checked
#                    by hand with `cargo test --locked` and clippy in its
#                    own directory.
#
# What it does NOT install: clang with libc++, CMake, Ninja and the SDK
# libraries WarpWraps links (cuBLAS, hipBLAS, NCCL, RCCL, ...). So the CMake
# project does not configure here and no crate that links builds; that is
# the devcontainer's job (docs/build.md) or a GPU VM's (docs/gpu-vm.md). The
# crates that link nothing need only cargo.
#
# In a session, once FreeBreakfast is cloned (the repo step below does the
# first line when the checkout was already there at setup):
#
#   uv sync --frozen --group tools --python 3.13
#   export PYO3_PYTHON=$PWD/.venv/bin/python     # the Python PyO3 builds against
#
# No pre-commit hook is installed for FreeBreakfast: its pre-push gate
# builds the CMake project, which this environment cannot, and CI enforces
# what the commit hook mirrors. Its edit guard still applies: work in a
# .claude/worktrees/ checkout (CLAUDE.md, "Agent-specific").
#
# Versions are the image's (docker/Dockerfile.*): bump RUST_VERSION with
# Dockerfile.base's. The ROCm here stays at 7.2.4, the release this
# package subset is known to install from; the image's is a different
# packaging (docker/Dockerfile.base, "LLVM_RELEASE AND ROCM_VERSION ARE ONE
# DECISION") and nothing here is compiled by the image's clang.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

RUST_VERSION=1.99.1
PYTHON_VERSION=3.13

apt-get update
# build-essential is the dynamics driver's: cargo links through `cc`.
apt-get install -y --no-install-recommends \
  ca-certificates curl gnupg pciutils build-essential

# --- CUDA 13.0 (compiler + runtime headers only) ---------------------------
if ! dpkg -s cuda-keyring >/dev/null 2>&1; then
  curl -fsSL -o /tmp/cuda-keyring.deb \
    https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
  dpkg -i /tmp/cuda-keyring.deb
  rm -f /tmp/cuda-keyring.deb
fi

# --- ROCm 7.2.4 (HIP compiler only, not rocm-hip-sdk) ----------------------
install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://repo.radeon.com/rocm/rocm.gpg.key \
  | gpg --batch --yes --dearmor -o /usr/share/keyrings/rocm.gpg
chmod 0644 /usr/share/keyrings/rocm.gpg
echo "deb [arch=amd64 signed-by=/usr/share/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/7.2.4 noble main" \
  > /etc/apt/sources.list.d/rocm.list
printf 'Package: *\nPin: release o=repo.radeon.com\nPin-Priority: 600\n' \
  > /etc/apt/preferences.d/rocm-pin-600

apt-get update
apt-get install -y --no-install-recommends \
  cuda-nvcc-13-0 cuda-cudart-dev-13-0 \
  hipcc hip-dev hip-runtime-amd rocm-llvm rocm-device-libs rocminfo

echo "/opt/rocm/lib" > /etc/ld.so.conf.d/rocm.conf
ldconfig

# Put both compilers on PATH for every later shell.
cat > /etc/profile.d/fj-toolchains.sh <<'PROFILE'
export CUDAToolkit_ROOT=/usr/local/cuda
export CUDACXX=/usr/local/cuda/bin/nvcc
export PATH=/usr/local/cuda/bin:/opt/rocm/bin:$PATH
PROFILE
grep -q fj-toolchains /etc/bash.bashrc || echo '. /etc/profile.d/fj-toolchains.sh' >> /etc/bash.bashrc
# shellcheck source=/dev/null
. /etc/profile.d/fj-toolchains.sh

nvcc --version
hipcc --version

# --- uv ---------------------------------------------------------------------
if ! command -v uv >/dev/null 2>&1 && [ ! -x /root/.local/bin/uv ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH=/root/.local/bin:$PATH
# The installer's home is root's, which a session under another user cannot
# read: a copy where every user's PATH finds it.
if [ ! -x /usr/local/bin/uv ]; then
  install -m 0755 "$(command -v uv)" /usr/local/bin/uv
fi

# --- Rust: the dynamics driver's toolchain ---------------------------------
# /opt, not root's home, as in docker/Dockerfile.base: the session's user
# need not be root.
export RUSTUP_HOME=/opt/rust/rustup CARGO_HOME=/opt/rust/cargo
if ! "$CARGO_HOME/bin/rustc" --version 2>/dev/null |
  grep "$RUST_VERSION" >/dev/null; then
  curl --proto '=https' --tlsv1.2 -fsSL -o /tmp/rustup-init \
    "https://static.rust-lang.org/rustup/dist/$(uname -m)-unknown-linux-gnu/rustup-init"
  chmod +x /tmp/rustup-init
  /tmp/rustup-init -y --no-modify-path --profile minimal \
    --default-toolchain "$RUST_VERSION" --component rustfmt,clippy
  rm -f /tmp/rustup-init
fi

# --- a Python with a shared libpython: what PyO3 links ----------------------
# Ubuntu's python3 has none without python3-dev; uv's builds carry
# libpython3.x.so beside the interpreter. In /opt for the same reason as Rust.
export UV_PYTHON_INSTALL_DIR=/opt/uv/python
uv python install "$PYTHON_VERSION"
python_lib=$(dirname "$(dirname "$(readlink -f "$(uv python find --managed-python "$PYTHON_VERSION")")")")/lib
ls "$python_lib"/libpython"$PYTHON_VERSION"*.so* >/dev/null
# On the loader's path, so a binary with the interpreter embedded starts
# without LD_LIBRARY_PATH.
echo "$python_lib" > /etc/ld.so.conf.d/uv-python.conf
ldconfig
chmod -R a+rX /opt/rust /opt/uv

cat > /etc/profile.d/fb-dynamics.sh <<'PROFILE'
export RUSTUP_HOME=/opt/rust/rustup
export CARGO_HOME=/opt/rust/cargo
export UV_PYTHON_INSTALL_DIR=/opt/uv/python
export PATH=/opt/rust/cargo/bin:/usr/local/bin:$PATH
PROFILE
grep -q fb-dynamics /etc/bash.bashrc || echo '. /etc/profile.d/fb-dynamics.sh' >> /etc/bash.bashrc
# shellcheck source=/dev/null
. /etc/profile.d/fb-dynamics.sh

cargo --version
cargo clippy --version
uv python find --managed-python "$PYTHON_VERSION"

# --- repo steps: only if the checkout is already there ----------------------
REPO=/home/user/FelizJueves
if [ -d "$REPO/.git" ]; then
  (
    cd "$REPO"
    uv sync --frozen
    uv run pre-commit install
    uv run pre-commit install --hook-type pre-push
  )
else
  echo "setup: $REPO not cloned yet; skipping uv sync / pre-commit install"
fi

# FreeBreakfast: the venv with PySCF (the `tools` group), on the Python
# above. No hooks: see the header.
REPO=/home/user/FreeBreakfast
if [ -d "$REPO/.git" ]; then
  (
    cd "$REPO"
    uv sync --frozen --group tools --python "$PYTHON_VERSION"
  )
else
  echo "setup: $REPO not cloned yet; skipping uv sync --group tools"
fi
