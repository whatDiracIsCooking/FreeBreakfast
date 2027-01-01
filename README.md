# There is no free lunch.

[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/whatDiracIsCooking/FreeBreakfast/badges/coverage.json)](https://whatdiraciscooking.github.io/FreeBreakfast/coverage/)
[![push gate](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/whatDiracIsCooking/FreeBreakfast/badges/timing/badge.json)](https://whatdiraciscooking.github.io/FreeBreakfast/timing/)

*Even if the cake wasn't a lie, there is no spoon (or fork) to eat it with. But we should have FreeBreakfast.*

This is a GPU-first quantum-chemistry codebase in Rust. Both AMD and NVIDIA hardware are supported.

## Status

As of December 2026, FreeBreakfast is strictly for research and hobbyist purposes. A proper production release is intended but not yet scheduled.

It runs RHF and ROHF, MP2, CCSD and EOM-CCSD, CASCI, RASCI, CASSCF
(state-specific, state-averaged and dynamically weighted) and RASSCF
(state-specific, state-averaged and dynamically weighted), SC/PC NEVPT2
and QD-NEVPT2, and CASPT2 and RASPT2 (state-specific, XMS, XDW and RMS),
with analytic nuclear gradients, Hessians and nonadiabatic couplings for
most of them, over density fitting on one or more GPUs.
[`examples.md`](docs/examples.md) lists every calculation with its
runnable config under `examples/`.

What it does not do:

- The RHF gradient, Hessian and cubic force constants, MP2, CCSD,
  EOM-CCSD and the stability check are closed-shell only.
- Basis sets are spherical only, with orbital shells through g and
  auxiliary shells through l = 8.
- CI runs lint and the tests that need no GPU. Device tests run on a card
  when a branch is pushed, so nothing on the server has run them
  ([`testing.md`](docs/testing.md), "Gates").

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
by `devtools/gpu-combined.sh`, which holds the two GPU compilers, cargo and
PySCF: enough for the host-only packages under `experimental/`, not for the
crates that link.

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
cargo run -p fb-steps --release --bin fbf -- examples/rhf.toml
```

And test:

```sh
cargo test --workspace -- --include-ignored --test-threads=1   # every crate, device cases included
devtools/test.py pr                                            # the push gate's device tier, by hand
```

[`build.md`](docs/build.md), "Build and test", has the rest: what the CMake
project builds, which crates need no library, and how a device case is
selected.

## Examples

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
cargo run -p fb-steps --release --bin fbf -- examples/rhf.toml
```

The run prints the SCF's energy and its loop's times, and writes
`scf.json`, `orbitals.npy`, `orbital_energies.npy`, `budget.txt` and
`timing.json` into `fbf_output` beside the config. `--budget-only` prints
the memory budget and writes nothing.

A method is a table, and the steps it needs are planned from it. The
derivative coupling between water's two QD-NEVPT2 states, over a
dynamically weighted CAS(4,4) with one O-H bond stretched, cut down from
`examples/qd_nevpt2_dw_nac.toml`:

```toml
[molecule]
xyz = "water_cs.xyz"

[basis]
name = "cc-pvdz"

[eri]
aux_basis = "cc-pvdz-jkfit"

[casscf]
ncas = 4
nelecas = 4
nroots = 2
dynamic_weights_beta = 3.0      # inverse hartree: weights that move with the roots' energies

[nevpt2]
quasi_degenerate = true

[nac]
states = [0, 1]                 # <0|d1/dR>
```

It writes the SCF's and the CASSCF's files, and `nac.json` and `nac.npy`
(n_atom × 3, bohr⁻¹). [`examples.md`](docs/examples.md) has the rest.

## Documentation

- [`overview.md`](docs/overview.md): the first page to read, the model in
  a few pages.
- [`design.md`](docs/design.md): how the code is designed, and the index of
  the design documents.
- [`crates.md`](docs/crates.md): every crate, what it is and why it is one.
- [`build.md`](docs/build.md) and [`testing.md`](docs/testing.md):
  building by hand, the test tiers and the gates.
- The API reference is on the
  [Pages site](https://whatdiraciscooking.github.io/FreeBreakfast/api/).

Contributors start at [`CLAUDE.md`](CLAUDE.md): the conventions of the
code, what verifies what, and how to read a test run.

## Licence

MIT; see [`LICENSE`](LICENSE). [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md)
records the basis-set data compiled into the binary and the attribution it
asks for, and the one file under another licence in `experimental/`, the
LGPL's D3 tables. Bugs and questions go to the
[issue tracker](https://github.com/whatDiracIsCooking/FreeBreakfast/issues).
