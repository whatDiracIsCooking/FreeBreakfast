# free-breakfast

[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/whatDiracIsCooking/FreeBreakfast/badges/coverage.json)](https://whatdiraciscooking.github.io/FreeBreakfast/coverage/)
[![push gate](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/whatDiracIsCooking/FreeBreakfast/badges/timing/badge.json)](https://whatdiraciscooking.github.io/FreeBreakfast/timing/)

A GPU-first quantum-chemistry codebase in Rust, targeting **either CUDA or
HIP** from one source tree.

The `free-breakfast` binary reads one TOML config, plans it into a DAG of
steps under a memory budget, and runs a Hartree-Fock calculation with its
integrals, Fock builds and linear algebra on one or more GPUs. The GPU API
layer is not written here: [WarpWraps](https://github.com/whatDiracIsCooking/WarpWraps),
a submodule, wraps CUDA and HIP behind one C ABI, so the crates are written
once and build for both backends.

## Status

Pre-release research code. There is no versioned release, and config keys,
output files and crate APIs change without notice. It is the Rust rebuild
of a C++23 tree, which is retired and kept at the git tag `cpp-final`.

What a config can ask for today, each with a runnable example under
`examples/`:

| Calculation | Example |
|---|---|
| Density-fitted RHF and ROHF energies, from a SAD guess | `rhf.toml`, `rohf.toml` |
| RHF and ROHF over the conventional four-index ERI | `conventional_rhf.toml`, `conventional_rohf.toml` |
| Analytic DF-RHF nuclear gradient | `gradient.toml` |
| Analytic DF-RHF Hessian and harmonic frequencies | `hessian.toml` |
| Analytic DF-RHF cubic force constants, Cartesian and in the normal modes | `cubic.toml` |
| Closed-shell DF-MP2 energy over the SCF's own fit, frozen core by default | `mp2.toml` |
| Closed-shell DF-MP2 analytic nuclear gradient over the SCF's own fit, frozen core included | `mp2_gradient.toml` |
| Closed-shell DF-MP2 analytic Hessian and harmonic frequencies over the SCF's own fit, frozen core included | `mp2_hessian.toml` |
| Closed-shell DF-CCSD energy over the SCF's own fit through the MO store, t1-dressed, frozen core by default | `ccsd.toml` |
| Closed-shell DF-CCSD analytic nuclear gradient over the SCF's own fit, Λ over the t1-dressed blocks, frozen core included | `ccsd_gradient.toml` |
| DF-CASCI over the RHF or ROHF orbitals, an active space by index, the lowest roots of the molecule's spin | `casci.toml` |
| State-specific, state-averaged and dynamically weighted DF-CASSCF from the RHF or ROHF orbitals, or from an earlier run's, an active space by index | `casscf.toml`, `casscf_sa.toml`, `casscf_dw.toml` |
| Analytic nuclear gradient of a state-specific DF-CASSCF over the SCF's own fit, from the RHF or ROHF orbitals | `casscf_gradient.toml` |
| Analytic nuclear gradient of one root of a state-averaged DF-CASSCF at any fixed weights, its Z-vector first | `casscf_sa_gradient.toml` |
| Analytic nuclear gradient of one root of a dynamically weighted DF-CASSCF, one Z-vector a root and the weights' correction | `casscf_dw_gradient.toml` |
| Nonadiabatic coupling ⟨I\|∂J/∂R⟩ between two roots of a state-averaged DF-CASSCF at fixed weights, with PySCF's `mult_ediff` and `use_etfs` | `casscf_nac.toml` |
| Nonadiabatic coupling between two roots of a dynamically weighted DF-CASSCF, the weights' correction in its Z-vector | `casscf_dw_nac.toml` |
| Analytic nuclear Hessian, harmonic frequencies and IR intensities of a state-specific DF-CASSCF over the SCF's own fit, its CP-CASSCF columns and the field's one block solve | `casscf_hessian.toml` |
| Analytic nuclear Hessian, harmonic frequencies and IR intensities of one root of a state-averaged DF-CASSCF at fixed weights, its Z-vector first | `casscf_sa_hessian.toml` |
| Analytic nuclear Hessian and harmonic frequencies of one root of a dynamically weighted DF-CASSCF, its CP columns by Woodbury and the weights' W′ and W″ corrections | `casscf_dw_hessian.toml` |
| SC- and PC-NEVPT2 of every root of a DF-CASSCF or a DF-CASCI, closed or open shell, and the SC- and PC-QD-NEVPT2 effective Hamiltonian of a state-averaged DF-CASSCF's roots, over the SCF's own fit, frozen core optional | `nevpt2.toml`, `nevpt2_casci.toml`, `nevpt2_open_shell.toml`, `qd_nevpt2.toml`, `qd_nevpt2_dw.toml` |
| Analytic nuclear gradient of the SC- or PC-NEVPT2 energy of a one-root DF-CASSCF, or of one SC- or PC-QD-NEVPT2 state of a state-averaged or dynamically weighted DF-CASSCF, closed or open shell, its Lagrangian's one Z-vector and one derivative pass, frozen core optional | `nevpt2_gradient.toml`, `qd_nevpt2_gradient.toml`, `qd_nevpt2_dw_gradient.toml` |
| Analytic nuclear Hessian and harmonic frequencies of the SC- or PC-NEVPT2 energy of a one-root DF-CASSCF, or of one SC- or PC-QD-NEVPT2 state of a state-averaged or dynamically weighted DF-CASSCF, closed or open shell, all-electron, over the gradient's own multipliers and the CASSCF Hessian's CP columns | `nevpt2_hessian.toml`, `qd_nevpt2_hessian.toml`, `qd_nevpt2_dw_hessian.toml` |
| Derivative coupling ⟨P\|∂Q/∂R⟩ between two SC- or PC-QD-NEVPT2 states of a state-averaged or dynamically weighted DF-CASSCF, closed or open shell, h_PQ, d^CAS and d^PT2 apart or summed, with `mult_ediff` and `use_etfs`; beside a QD state's gradient in one run, one Lagrangian point for both | `qd_nevpt2_nac.toml`, `qd_nevpt2_dw_nac.toml`, `qd_nevpt2_gradient_nac.toml` |
| RHF stability check, singlet and triplet | `stability.toml` |
| Multipole moments of the SCF density through the octupole | `multipoles.toml` |
| Pipek-Mezey localization of the occupied orbitals | `localization.toml` |
| Mixed-precision SCF: fp32 J/K passes first, then fp64 | `mixed.toml` |
| A run split over two or more GPUs | `two_gpus.toml` |
| One step alone, its files loadable by a later run | `overlap.toml`, `guess.toml` |

What it does not do:

- The gradient, the Hessian, the cubic force constants, the MP2 and CCSD
  energies and the stability check are closed-shell only.
- Basis sets are spherical only. The density-fitted energy, its gradient,
  its Hessian and its cubic force constants take orbital shells through g
  and aux shells through l = 8.
- The CUDA backend needs an Ampere (sm_80) or newer card.
- CI runs lint and the tests that need no GPU. Device tests run on a card
  when a branch is pushed, so nothing on the server has run them
  ([`testing.md`](docs/testing.md), "Gates").

## A quick look

A calculation is one config file, and every option of a run is a key of
it. The density-fitted RHF energy of water, cut down from
`examples/rhf.toml`, which carries every key with its default:

```toml
[molecule]
xyz = "water.xyz"               # Angstrom, relative to this file

[basis]
name = "cc-pvdz"                # a compiled-in name, or a BSE JSON path

[eri]
aux_basis = "cc-pvdz-jkfit"     # or "acCD", generated from [basis]

[scf]                           # the method: the tables are the request
```

```sh
cargo run -p fb-steps --release --bin free-breakfast -- examples/rhf.toml
```

The run prints the SCF's energy and its loop's times, and writes
`scf.json`, `orbitals.npy`, `orbital_energies.npy`, `budget.txt` and
`timing.json` into `fbf_output` beside the config. `--budget-only` prints
the memory budget and writes nothing.

## Requirements

Everything is pinned inside the container, which is the supported path:

- Docker with BuildKit, and the **NVIDIA Container Toolkit** for CUDA device
  access (or a ROCm-capable host with `/dev/kfd` for the HIP backend).
- **An Ampere (sm_80) or newer NVIDIA card** for the CUDA backend. WarpWraps
  wraps bf16 tensor-core WMMA and rejects anything below sm_80 at configure.
- `uv` on the host, the only assumed host tool.

Two other environments are set up by a script each: a rented single-GPU
cloud VM by `devtools/vm.sh up`, run from the workstation
([`gpu-vm.md`](docs/gpu-vm.md)), and a GPU-less claude.ai cloud environment
by `devtools/cloud-env-setup.sh`, where the crates build and lint and no device case runs.

`devtools/doctor.sh` reports which of these you have. Run it on the host
and again inside the container.

## Quick start

```sh
git clone --recurse-submodules https://github.com/whatDiracIsCooking/FreeBreakfast.git
cd FreeBreakfast
devtools/devcontainer.sh rebuild     # build the image and start the container
devtools/devcontainer.sh shell       # a shell inside it
```

Already cloned without `--recurse-submodules`? Run `git submodule update
--init --recursive`: nothing builds without it.

Inside the container, build the GPU libraries for one backend, then run:

```sh
cmake --preset cuda && cmake --build --preset cuda    # or hip; the backend has no default
cargo run -p fb-steps --release --bin free-breakfast -- examples/rhf.toml
```

And test:

```sh
cargo test --workspace -- --include-ignored --test-threads=1   # every crate, device cases included
devtools/test.py pr                                            # the push gate's device tier, by hand
```

[`build.md`](docs/build.md), "Build and test", has the rest: what the CMake
project builds, which crates need no library, and how a device case is
selected.

## Basis sets

The basis sets are compiled into the binary, so a run needs no data
directory: `cc-pVDZ`, `cc-pVTZ`, their `aug-` forms, the core-valence
`cc-pCVDZ` and `cc-pCVTZ`, `def2-SVP`, `def2-TZVP`, `6-31G`, `6-31G*`,
`6-31G**`, `STO-3G` and `MINAO`, with JKFIT and atomic-Cholesky (acCD)
fitting sets. `[basis] name` also takes the path
of a Basis Set Exchange JSON file, read from disk with no rebuild.

Only spherical sets are read. The three Pople sets are carried relabelled
spherical (5D), so they are not the 6D sets BSE publishes;
[`data/basis/README.md`](data/basis/README.md) has the detail, and
[`data/sad/README.md`](data/sad/README.md) the atomic densities the SAD
guess reads, which are regenerated when a basis changes.

## Layout

```
Cargo.toml Cargo.lock The workspace: its members, their pins and lints
CMakeLists.txt        The CMake project that builds the C ABI and kernel
CMakePresets.json       libraries the crates link, into build-cuda/ or build-hip/
core/ basis/ io/ stamps/ recipes/ integrals/ localization/ scf/ steps/
                      The crates, each module's forked kernels beside the crate
                      that binds them (docs/crates.md)
core/kernel_abi/ device_headers/  What the kernel libraries share
device_check/ doc_check/     The checks of the kernel sources and of the text
tools/stamps/         The SAD stamps' and acCD sets' generators, a member
examples/             One config per calculation, run by fb-steps' tests
tests/data/           Geometries the crates' tests share
deps/
  WarpWraps/          SUBMODULE: the CUDA/HIP layer and its C ABI
  FelizJueves/        SUBMODULE: the integral-kernel generator. Not built -- its
                      kernels are emitted by hand and committed under
                      integrals/kernels/
data/basis/           BSE JSON basis sets, compiled into the binary
data/aux_basis/       The density-fitting sets, likewise
data/sad/             Per-element SAD densities for each orbital set, likewise
tools/                BSE download, the FelizJueves kernel emitters and the
                      PySCF reference generators (tools/README.md)
tests/pytest/         The Python tests: the tooling and the generators
experimental/         Prototypes, each built by hand (experimental/README.md)
docs/                 The design, the crates, building, testing, notes and studies
docker/ .devcontainer/  The image and the containers over it
devtools/             Container, worktree, gate and doctor scripts
```

## Documentation

- [`crates.md`](docs/crates.md): every crate and module, what it ports from
  the C++ tree and what it exports, one file per area under `docs/crates/`.
- [`build.md`](docs/build.md): building and linking by hand, the emitted
  kernels, and building the retired C++ tree.
- [`testing.md`](docs/testing.md): the tiers, the gates, how to read a run,
  and the nightly.
- [`design.md`](docs/design.md): the questions a feature's design answers,
  and the index of the design documents beside it: the
  [programming model](docs/programming_model.md), [memory](docs/memory.md),
  the [GPU layer](docs/gpu_layer.md), [diagnostics](docs/diagnostics.md)
  and [documentation](docs/documentation.md).
- [`rules.md`](docs/rules.md): every rule those documents state, each with
  the check that holds it, one file per area under `docs/rules/`.
- The API reference and the rendered design pages are on the
  [Pages site](https://whatdiraciscooking.github.io/FreeBreakfast/api/).

## Developing

`CLAUDE.md` is the contributor's guide: the conventions of the code, what
verifies what, and how to read a test run. The short version:

- Work in the container. After editing a `Dockerfile` or a
  `devcontainer.json`, use `devtools/devcontainer.sh rebuild`, not `up`
  ([`docker/README.md`](docker/README.md),
  [`.devcontainer/README.md`](.devcontainer/README.md)).
- On the host, `uv sync && pre-commit install` sets up the Python half and
  the hooks, and `pytest -m "not slow" -n auto -rs` is its iteration loop.
  Always pass `-rs` and read the skip list.
- Formatting is checked by a hook, never applied: `devtools/format.sh`
  fixes it, and `devtools/test.py cargo-lint` is `cargo fmt --check` and
  clippy.
- Everything project-specific in the scripts lives in `devtools/config.sh`.

## Licence

MIT; see [`LICENSE`](LICENSE). [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md)
records the basis-set data compiled into the binary and the attribution it
asks for. Bugs and questions go to the
[issue tracker](https://github.com/whatDiracIsCooking/FreeBreakfast/issues).
