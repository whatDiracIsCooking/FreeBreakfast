# free-breakfast

A GPU-first quantum-chemistry codebase in Rust, targeting **either CUDA or
HIP** from one source tree.

The code is the Cargo workspace under [`rust/`](rust/README.md): a TOML
config planned into a step DAG and run as a DF-RHF or DF-ROHF SCF with GPU
integrals, a SAD guess and Pipek-Mezey localization, by the `free-breakfast`
binary. `rust/README.md` has every crate, what it ports, and how to build and
test it; `rust/docs/` has the design.

It is the rebuild of a C++23 tree that is retired: that tree lives on at the
git tag **`cpp-final`**, and the repository cites its files as
`cpp-final:<path>` (`git show cpp-final:src/core/log/README.md`). "Building
the C++ tree" below is how to build it.

The GPU API layer is not written here. [WarpWraps](https://github.com/whatDiracIsCooking/WarpWraps)
is a submodule at `deps/WarpWraps`; `rust/` reaches it through its C ABI crate,
`wwr-sys`, so the crates are written once and build for both backends.

## Quick start

```sh
git clone --recurse-submodules git@github.com:whatDiracIsCooking/FreeBreakfast.git
```

Already cloned without `--recurse-submodules`? `git submodule update --init
--recursive`. Nothing builds without it: `rust/CMakeLists.txt` fails with a
`FATAL_ERROR` naming the submodule.

Interactive, and the one to develop in:

```sh
devtools/devcontainer.sh rebuild
devtools/devcontainer.sh shell -c 'devtools/test.py pr' # the cargo half and the fast pytest tier
devtools/devcontainer.sh shell                         # or just live in it
```

Building and running by hand, inside the container
([`rust/README.md`](rust/README.md), "Build and test"):

```sh
cd rust
cmake --preset cuda && cmake --build --preset cuda    # the C ABI and kernel libraries
cargo run -p fb-steps --release --bin free-breakfast -- examples/rhf.toml
```

`rust/examples/` holds one config per calculation, each run through the binary
by `fb-steps`' tests.

Host-side, for editing and the Python suite:

```sh
uv sync && pre-commit install
pytest -m "not slow" -n auto -rs
devtools/doctor.sh
```

## Requirements

Everything is pinned inside the container, which is the supported path:

- Docker with BuildKit, and the **NVIDIA Container Toolkit** for CUDA device
  access (or a ROCm-capable host with `/dev/kfd` for the HIP backend)
- **An Ampere (sm_80) or newer NVIDIA card** for the CUDA backend. WarpWraps
  wraps bf16 tensor-core WMMA and rejects anything below sm_80 at configure.
- `uv` on the host — the only assumed host tool, and the only thing the Python
  half needs.

A GPU-less claude.ai cloud environment (Ubuntu 24.04, no Docker) gets the
toolchain from `devtools/cloud-env-setup.sh`, pasted in as the environment's
setup script; the crates build and lint there, and no device case runs.

A rented single-GPU cloud VM (a Lambda 1× A100, H100 or A10) runs the CUDA
devcontainer like the workstation. `devtools/gpu-vm-setup.sh` covers what a
fresh one is missing and starts the container; `docs/gpu-vm.md` has the
walkthrough, which instances qualify, and what does not carry over.

`devtools/doctor.sh` tells you which of these you have. Run it on the host and
again inside the container — the difference between the two lists is the point.

---

## Layout

```
rust/                 The Cargo workspace, and the CMake project that builds the
                      C ABI and kernel libraries its crates link (rust/README.md)
deps/
  WarpWraps/          SUBMODULE: the CUDA/HIP layer and its C ABI
  FelizJueves/        SUBMODULE: the integral-kernel generator. Not built -- its
                      kernels are emitted by hand and committed under rust/
data/basis/           BSE JSON basis sets, compiled into the binary
data/aux_basis/       The density-fitting sets, likewise
data/sad/             Per-element SAD densities for each orbital set, likewise
tools/                BSE download, the FelizJueves kernel emitters and the
                      PySCF reference generators (tools/README.md)
test/pytest/          The Python tests: the tooling and the generators
experimental/         Prototypes, each built by hand (experimental/README.md)
docs/                 Testing, resources, style, design notes and studies
docker/ .devcontainer/  The image and the containers over it
devtools/             Container, worktree, gate and doctor scripts
```

---

## Tests

`rust/`'s cargo tests, tiered by what they need (no library, the library, a
card), and the Python suite under `test/pytest/`. The gates are
`devtools/test.py push` (what `git push` runs) and `devtools/test.py pr` (the
gate before a PR); [`docs/testing.md`](docs/testing.md) is how they select,
how to read a run, and what the nightly adds, and
[`rust/docs/testing.md`](rust/docs/testing.md) is the cargo side.

```sh
pytest -m "not slow" -n auto -rs   # the iteration loop
pytest -n auto -rs                 # everything, as the nightly runs it
```

**Always pass `-rs` and read the skip list** — a green run on a laptop mostly
means the GPU cases skipped.

---

## Containers

The image is built by `docker/build.sh`, and `.devcontainer/`, driven by
`devtools/devcontainer.sh`, is the container over it: one per worktree. Use
**`rebuild`**, not `up`, after editing a `Dockerfile` or `devcontainer.json`:
`up` reuses the running container and applies none of the change. See
[`docker/README.md`](docker/README.md) and
[`.devcontainer/README.md`](.devcontainer/README.md).

---

## Basis sets and SAD stamps are build input

`data/basis/*.json` is Basis Set Exchange JSON downloaded by
`tools/basis/bse_download.py` and **compiled into the binary**: `fb-io-basis`
`include_str!`s each file, and `resolve_basis("sto-3g")` parses it back out.
`resolve_basis` takes a **name or a path**, name first, so a basis the build
does not carry is still read from disk with no rebuild.

Only **spherical** sets can be carried: the parser rejects `gto_cartesian` at
any l, and walks the whole document, so one Cartesian shell makes the whole
file unreadable. The Pople sets' d shells are Cartesian (6-31G's from K up,
6-31G* and 6-31G**'s from Li), so all three are carried relabelled spherical
(5D) by `tools/basis/cartesian_to_spherical.py`: different bases from the 6D
ones BSE publishes. Check the harmonic types before adding a set;
[`data/basis/README.md`](data/basis/README.md) has the detail.

`data/sad/<basis>/<Z>.npy` is every element's atomic density in every carried
set, written by `rust/tools/sad` (`free-breakfast-sad-stamps`) and compiled in
by `fb-io-sad`. **Changing `data/basis/` or the atomic SCF means regenerating
`data/sad/`** — `fb-io-sad`'s bitwise check fails until you do, and each 3d
element costs minutes in cc-pVDZ/TZ. Commands in
[`data/sad/README.md`](data/sad/README.md).

---

## Tooling

Everything project-specific lives in **`devtools/config.sh`**: the project
name, which devcontainer variant, worker counts, CPU bounds, marker
expressions, the doctor lists. Edit that file, not the scripts. `doctor.sh`
reports what is degraded, `devcontainer.sh` and `worktree.sh` drive the
containers and worktrees, and `test.py` is the gates.

Formatting is checked, never applied, by a hook: `devtools/format.sh --check`
runs at commit and in CI's `lint` job, and `devtools/format.sh` fixes the
drift. Rust is `cargo fmt` and `cargo clippy` (`devtools/test.py cargo-lint`);
`docs/style.md` is the style of the kernel sources and the Python.

---

## Building the C++ tree

The C++ tree under `src/` is retired in favour of
[`rust/`](rust/README.md). Its last state is the tag **`cpp-final`**, which
carries its own `docker/`, `deps/` pins and presets, so it stays buildable after
later image bumps. Building and testing it is **manual only**: no gate and no
nightly runs it.

```sh
git worktree add ../cpp-final cpp-final
cd ../cpp-final && git submodule update --init --recursive
IMAGE_TAG_SUFFIX=-cpp docker/build.sh cuda      # host side; free-breakfast:cuda-cpp, leaves the current images alone
devtools/test.py pr --cpp --preset default      # in that checkout, inside that image
```

The image step is **host-only** (it drives docker, which the container does
not have) and is not run by any gate. `IMAGE_TAG_SUFFIX` suffixes every tag in
the chain (`base-cpp`, `cuda-cpp`), so the current `free-breakfast:*` images are
untouched.

---

`CLAUDE.md` is the fuller picture: which duplications are load-bearing, what
verifies what, and how to read a test run.
