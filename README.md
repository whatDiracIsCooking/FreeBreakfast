# free-breakfast

A GPU-first quantum-chemistry codebase in Rust, targeting **either CUDA or
HIP** from one source tree.

The repository root is a Cargo workspace: a TOML config planned into a step
DAG and run as a DF-RHF or DF-ROHF SCF with GPU integrals, a SAD guess and
Pipek-Mezey localization, by the `free-breakfast` binary. This page has
every crate, what it ports, and how to build and test it; `docs/` has the
design.

It is free_breakfast's C++23 tree rebuilt in Rust, one layer at a time,
over WarpWraps' C ABI (`wwr-sys`), keeping each one's contract. That tree
is retired: it lives on at the git tag **`cpp-final`**, and every citation
of it here and in the crates is spelled as git spells a path at that tag:
`cpp-final:src/core/log` is `git show cpp-final:src/core/log`. "Building
the C++ tree" below is how to build it.

The crates' directories mirror the C++ tree's `cpp-final:src/`, and a
directory is a crate of its own where the boundary has a reason, otherwise
a module ([`testing.md`](docs/testing.md), "Selection: the workspace graph
is the selection graph"): `core/host/` is the crate `fb-core` (`fb_core`
in a path), and its module `log` is `cpp-final:src/core/log`. Nothing in
the workspace uses the prototypes under `experimental/`.

The GPU API layer is not written here. [WarpWraps](https://github.com/whatDiracIsCooking/WarpWraps)
is a submodule at `deps/WarpWraps`; the crates reach it through its C ABI
crate, `wwr-sys`, so they are written once and build for both backends.

## Quick start

```sh
git clone --recurse-submodules git@github.com:whatDiracIsCooking/FreeBreakfast.git
```

Already cloned without `--recurse-submodules`? `git submodule update --init
--recursive`. Nothing builds without it: `cargo` cannot load `wwr-sys`, and
`CMakeLists.txt` fails with a `FATAL_ERROR` naming the submodule.

Interactive, and the one to develop in:

```sh
devtools/devcontainer.sh rebuild
devtools/devcontainer.sh shell -c 'devtools/test.py pr' # the push gate's tier 4, over the uncommitted tree
devtools/devcontainer.sh shell                         # or just live in it
```

Building and running by hand, inside the container ("Build and test",
below):

```sh
cmake --preset cuda && cmake --build --preset cuda    # the C ABI and kernel libraries
cargo run -p fb-steps --release --bin free-breakfast -- examples/rhf.toml
```

`examples/` holds one config per calculation, each run through the binary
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

## Layout

```
Cargo.toml Cargo.lock The workspace: its members, their pins and lints
CMakeLists.txt        The CMake project that builds the C ABI and kernel
CMakePresets.json       libraries the crates link, into build-cuda/ or build-hip/
core/ basis/ io/ stamps/ recipes/ integrals/ localization/ diis/ steps/
                      The crates, each module's forked kernels beside its -sys
                      crate ("What is here")
kernel_abi/ device_headers/  What the kernel libraries share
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
docs/                 The design, testing, the kernel style, notes and studies
docker/ .devcontainer/  The image and the containers over it
devtools/             Container, worktree, gate and doctor scripts
```

## What it depends on

Beyond its own directories, the workspace reads six things, and nothing of
the C++ tree:

- **`deps/WarpWraps`**: `wwr-sys`, its C ABI crate, and the sources
  `CMakeLists.txt` here builds `libwwr_capi_runtime_api.so` from.
- **`deps/FelizJueves`' `include/`**: `felizjueves/runtime.h`, which every
  emitted kernel unit includes.
- **`data/basis/`**: the BSE JSON `fb_io::basis` compiles in.
- **`data/aux_basis/`**: the aux bases, BSE JSON too, that
  `fb_io::basis` compiles in as a table of their own.
- **`tools/emit/`**: the FelizJueves generators, run by hand, whose
  defaults emit the kernel units `integrals/kernels/` carries ("Build and
  test").
- **`data/sad/`**: the SAD stamps `fb_io::sad` compiles in, and whose
  `STO-3G/` files `fb_io::npy`'s tests read and write back byte for byte,
  and `fb-tools-stamps`' compare its own output with; `fb-tools-stamps` writes
  them.

The device code the crates call is forked into the workspace
(`device_headers/`, `recipes/kernels/`, `integrals/kernels/`,
`localization/kernels/`, `diis/kernels/`) and built by `CMakeLists.txt`, which configures
nothing of the C++ tree
([`gpu_layer.md`](docs/gpu_layer.md), "What the port changes", "Build").
The fork's origin: its hand-written device code, the launchers, the merge
sort and the shared device headers, was the C++ tree's, which is retired
(tag `cpp-final`). The emitted units come from the one generator, which
writes the workspace's trees by default and the C++ tree's layout under
`--out-root`.
The devtools scripts that drive the gates and the bindings
(`devtools/test.py`, `devtools/rust-bindings.py`) are tooling around the
tree, not inputs to its build.

## What is here

| Crate or module | Ports | What |
|---|---|---|
| `fb_core_gpu::device` | nothing in the C++ tree: the step layer's runtime (`docs/gpu_layer.md`, "The runtime") | Over `wwr-sys`, `fb-recipes-sys`'s raw kernel bindings and the device-free crates: `ScopedDevice` (a device current on this thread, restored on drop, not `Send`), `device_count()`, `memory(physical)` (free and total bytes, for the budget's cap), `launch_status(what, status)` (a kernel library's launch status as a `Status`, the one bridge from `fb_kernel_abi::launch_status` to the runtime's statuses: a launch error under `wwr_status`'s name at the caller, out of memory naming the kernel stack and what to lower), `single_thread_host_blas()` (a linked host OpenBLAS, ROCm's on a HIP build, set to one thread and its load-time pool joined, once per process, by the steps' setup); `Stream` (non-blocking, on one device, `Send` and `Sync`) with `raw`, `physical`, `sync` (counted and timed, `sync_meter()`, as `Event::sync` is), `zero`, `fill`, and the asynchronous copies `upload`, `download` and `copy_device`, each making its stream's device current and each length, the device end's, an always-on contract; `upload` and `download` take the host end by value and return `Pending`, which holds it and an event recorded after the copy (`Pending::sync` waits on the event, counted in `sync_meter`, and hands it back; `join` and `join_all` make one `Pending` of copies on one stream read together, one wait; an upload's, `Pending<'_, H>`, takes `and_upload(side, dst)`, the same host end to a `ForkStream`'s stream, joined into the `Pending`'s through `side`'s join event, so one `Pending` covers every GPU's copy, and `upload_each(host, dsts)` is that chain over a list of fork streams and device ends, `None` for an empty list; a download's or a join's, `Pending<'_, H, false>`, has none); `ForkStream` (`new(physical)`, `stream()`, `fork_from(parent)`, `record_join()`, `join_into(parent)`: a stream and two timing-disabled events, the C++ tree's fork and join protocol, the one way work on one stream is ordered against another's, a `Stream`'s own wait being crate-private); `Event` (`record(stream)`, `sync`: the host's wait on one point of a stream); `DeviceSlice` / `DeviceSliceMut` (each implementor's write address its read address, the trait's debug contract) and the cuts `part`, `part_mut` into `Part` / `PartMut`, each cut an always-on contract; `write_address`, the address a call writes a device end through, a buffer reached whole while a tenant is carved refused at the caller's line; and `HostSlice` / `HostSliceMut`, the host end of a copy, an `unsafe` promise its owner makes that only the value reaches the bytes and a leaked one leaves them valid; `GpuResources::new(gpu, physical)`, a GPU's stream with a BLAS and a dense-solver handle made on it, inside a `Mutex`, its methods reached through the guard: `bind_workspace` (once, `HANDLE_WORKSPACE_BYTES`, by `flow`'s wrapper alone: crate-private), the checked `gemm`, `gemm_strided_batched`, `gemv`, `symv`, `symm`, `geam`, `dgmm`, `syrk` (`gemm`, `gemm_strided_batched`, `gemv`, `symv`, `symm` and `syrk` over `f64` or `f32`, the sealed `Blas`; `symv` and `symm` read one triangle of their symmetric A), `emulate_fp64(bits)` (the handle's fp64 GEMMs emulated at at most `bits` mantissa bits, an `f64` `syrk` then a gemm; whether it took, false on HIP; `flow`'s `Locks::emulate_fp64` over every GPU at setup, from `[resources] fp64_emulation_bits`), `syevd_lwork` and `syevd` (its work held to the repeated query at the caller's line), the recipes `trsm` and `cholesky` (`CHOLESKY_TILE`) and the recipes' `inverse_sqrt` (0 at or below a floor), `mirror_triangle` (the strict triangle opposite a `fill` written from it, a `syrk`'s other half) `cast` (`f64` to and from `f32` and a half element by element, a narrowing rounded once to nearest even, the pairs a sealed trait, `Cast`) and `axpy` (`y ← alpha x + y`, `x` an `f32` and `y` an `f64`, one fma an element) on the guard's one stream, the kernels through `fb-recipes-sys`'s raw bindings; the BLAS mode enums those calls take (`wwr_blas_operation`, `wwr_blas_side_mode`, `wwr_blas_fill_mode`, `wwr_blas_diag_type`) and `cast`'s half, `wwr_half`, re-exported; `GpuResources::in_clique()` and `reduce(gpus, sends, recv, root)`, the collectives' sum (NCCL on CUDA, RCCL on HIP) of every GPU's slice onto GPU `root`, every rank's half issued by the one call in one group on that GPU's stream, no host wait, its lengths and the clique always-on contracts, the run's clique made once by `flow`'s `Locks::new` over two or more distinct devices; `Range` (`push`), a profiler range on this thread popped on drop, not `Send`, over `wwr_tx_range_push`/`wwr_tx_range_pop` under the crate's `tx` feature (forwarding to `wwr-sys/tx`) and zero-sized without it; and under the `test-support` feature (or `cfg(test)`) `fault` (`inject`: the next runtime, BLAS or solver call of a name returns a chosen status without being made). A create aborts; every other runtime failure is a `Status`, naming the call and the status |
| `fb_core_gpu::budget` | the C++ tree's pre-flight and footprints, which it replaces by counting the allocations themselves (`docs/memory.md`, "The budget") | The step layer's memory budget, over `device`, `fb-core`'s `pack` and `wwr-sys`: `Ledger` (per-kind atomic counters, device and pinned per gpu and the heap for the host, the `over` flag, the per-step table, `finish`, the budget DAG's final node, which packs each gpu and kind's scratch by the closure, adds the packed peaks and the handle workspace (`HANDLE_WORKSPACE_BYTES`) per gpu, and refuses the plan with the whole `table` as an `Allocation` error or allocates the slabs and workspaces, `take_workspace` for a `GpuResources` to bind, and `lease`; `remainder(gpu)`, the bytes the final node granted the step that claimed what the gpu's device cap leaves, whole units, never past the cap; `given_back(step)`, the heap bytes the final node found the step's run gives back), `Budget` (`device`, `pinned`, `heap`, `scratch`, `locks`, `remainder(gpu, unit, most)`, the claim, which charges nothing and refuses no plan, and `give_back(bytes)`: heap a step's run gives back once it is at home elsewhere, at most what the remainders it claimed were granted, never out of the sum), the buffers `DeviceBuf`, `PinnedBuf` and `HeapSlab` (a `Box<[T]>`, huge pages asked for and every page touched; `give_back(range)`, the range's pages returned to the system and the slab kept), `PinnedBuf`, `HeapSlab` and `PinnedScratch` each the host end of a copy (`HostSlice`); `Layout` and `Span`, `Lease` (`remainder`, the step's granted remainder moved out for its `Output` on its first `run`; `given_back`, the final node's decision for the step's run; `fill_host`, and `fill_device` on a stream, the wrapper's NaN fill, crate-private) with its tenants `DeviceScratch` and `PinnedScratch`, each carve recorded so no two meet; `PinnedBuf::tenant` and `DeviceBuf::tenant`, typed tenants of an `Output`'s own buffer by a `Span` (`PinnedTenant`, the host end of a copy; `DeviceTenant`), each carve recorded in the buffer and cleared by the tenant's drop, a leaked one's kept, each tenant holding the allocation alive, the whole buffer refusing to be reached while a carve is recorded (`docs/memory.md`, "Tenants of an Output's buffers"); `DeviceBuf::split_at(at)`, one buffer cut at an exact byte offset into two of other element types sharing its allocation, the cut inside it and aligned an always-on contract, nothing charged; `Cap` / `Caps` (`resolve`, `read`, every cap clamped to the reading, `device_margin`; the host's reading cgroup-aware), `Backing` (`Real`, `Host`, `Dry`, `Cards`; `allocates`, `reads_cards`), `Kind`, `Plain` (sealed), `LockId` / `ManagerId` (rank by derived `Ord`), `bytes`; `RegionInfo`, one step's region of a slab for a test or a figure; `AllocationRecord`, the `#[global_allocator]` a test binary installs, `watch` around a `run` and `RECORD_THRESHOLD` (1 MiB), with `Ledger::measure_execute` / `heap_growth`, the table's unbudgeted row; and under the `test-support` feature (or `cfg(test)`) `live_bytes(device)`, the bytes the budget's buffers hold now on a physical device or the host, which the leak cases read (`steps/tests/leak_device.rs`) |
| `fb_core_gpu::flow` | nothing in the C++ tree: the step layer's DAG and its step wrapper (`docs/programming_model.md`, "Steps on rustflow") | The step layer's step DAG on rustflow, the one module of the one member that names rustflow, over `budget` and `device`: `Step` (`NAME`, `Output`, `Reads`, `STREAMS`, `slot`, `placement`, `mem_budget`, `run`), `Slot` (the `Output` behind an `RwLock`, the step's `StepStreams` beside it), `View` (`shared`, `read`, which compiles only for a step in `Reads`: `ReadSet`, `Has`, `At`), `Read`, `Placement` (`Host`, `Gpu0`, `AllGpus`), `Bus` (`shared`, `ledger`, `locks`), `Locks` (each GPU's `GpuResources` in its `Mutex` and each manager's lock, no `Mutex` reachable, `query` given a `Budget`), `Held` (the guards the wrapper took in rank order: `gpu`, `all_gpus`, `taken`), `StepStreams` / `GpuStreams` (a step's streams, `STREAMS` `ForkStream`s on each GPU it spans: `gpus`, `gpu`, `streams`), `Dag` (`add`, `build`, refusing a read the config did not ask for, naming both, a step added twice, a cycle), `Plan` (`budget`, every `mem_budget` then `Ledger::finish`; `execute`, every `run` inside the wrapper (no host wait before it, the NaN fill's stream joined and forked; after it, the step's streams on each GPU joined into that GPU's stream, or into the step's first there when it does not hold that GPU, and one host wait per GPU), a failed flag per node, the first error in topological order, replayable; `output`, `edges`), `StepTime` (a step's times and its lock acquisitions: the locks, whether it waited, when it held and released them), `fan_out` (one scoped thread per GPU, each under the caller's step context tagged with its GPU), `Scope`, what the crate's `scope!` macro opens (`scope!("name")`, `scope!(trace|debug|info, "name")`: a host timer bound to a name, not `Send`, recorded on drop into the step's tree, with a `Range` inside), `ScopeTime` (a row of that tree: `name`, `level`, `parent`, `gpu`, `count`, `total`), `StepTime`'s `scopes`, rustflow's `Executor` re-exported, and under the `test-support` feature `controls` (`skip_step_end_sync`, `delay_host_steps`), the step-end sync's negative control for a dependent's tests |
| `fb_steps` | the C++ tree's `cpp-final:src/pipeline` steps of the same names, `overlap`, `core_hamiltonian`, `metric`, `guess`, `orthogonalizer`, `eri` and `scf` among them (`docs/programming_model.md`, "The MainBus and its steps") | The step layer's MainBus and steps, over `fb_core_gpu::flow`: `Config` (`parse`, `read`, a refusal naming the file and the line, an unknown key among them (the old binary's `[basis_set]`, `num_gpus` and `[memory]` too); `calculation` (`Calculation`: `"overlap"`, `"guess"`, `"rhf"`, `"localization"`, `"gradient"`, `"hessian"`, one row per calculation of the steps it adds, the tables it reads, filled at their defaults, and its products; a table it does not read refused at the table's line, `"rhf"`, `"localization"`, `"gradient"` and `"hessian"` with no `[eri]` at `calculation`'s; absent, the tables present pick the steps); `input` and `output` (the directory a loading step reads from (`docs/step_files.md`), and the one the run writes into, each read against the config's directory, `output` default `fbf_output` and `None` writing nothing; setup refuses an `input` that is `output`, an `output` that exists and an `input` that is not a directory, `InvalidConfig` naming the key); `log_level` (a `fb_core::log::LogLevel` by name, `"trace"` to `"off"`, default `"info"`, which the binary sets before setup; another value `InvalidConfig` naming the key); `[molecule]` (`MoleculeTable`: `xyz`, `charge` and `multiplicity`, default 0 and 1, `occupations(electrons) -> (n_alpha, n_beta)`, an impossible multiplicity `InvalidConfig`), `[basis]` (`BasisTable`: `name`, a set the build carries, by name, or a BSE JSON path, a relative one joined to the config's directory; `[eri] aux_basis` the same, or `"acCD"`, never a path: setup generates the aux basis of each element of the molecule from the orbital shells in hand, compiled in or path-read, through `fb_stamps::accd::contracted_shells` at its defaults, so a carried orbital set's is its committed `*-acCD-6-6`, each element's shells and functions logged at `info`; `tests/steps_host.rs` holds a path-read cc-pVDZ's to cc-pVDZ-acCD-6-6 shell for shell at 1e-12, and `tests/chain_device.rs` water's energy over it to the committed set's at 1e-10 Eh), `[guess]` (`GuessTable`: `type` (`GuessType`, `"sad"` or `"orbitals"`, D formed on gpu0 under its lock by the SCF's own density routine from `input`'s `orbitals.npy` at the config's occupations, setup refusing it with no `input` or the file missing or not square; `tests/guess_orbitals_device.rs` seeds water and its cation from a converged run's orbitals to its energy at 1e-9), `load`, `input`'s `guess.npy` read in place of the SAD density, its staging and budget the SAD guess's, refused in setup beside a spelled `type` (`InvalidConfig` at the table's line), and `write`; `tests/guess_device.rs` restarts water from a converged D saved as `guess.npy`, its first build within `energy_tolerance` of the converged energy), `[eri]` (`EriTable`, its keys under `EriStep` below), `[scf]` (`ScfTable`: `max_iterations`, `energy_tolerance`, `commutator_tolerance`, `diis_history`, `accelerator` (`fb_scf::Accelerator`, `"cdiis"` by default or `"ediis+cdiis"`, EDIIS blended with CDIIS by the residual's norm, refused at an open shell and past a `diis_history` of 16), `cdiis_below` and `ediis_above` (the blend's thresholds, default 1e-5 and 1), `algorithm` (`fb_scf::Algorithm`, `"diis"` by default, `"gdm"` or `"diis+gdm"`, `"trah"` or `"diis+trah"`; GDM and TRAH refused `Unsupported` at an open shell, `"gdm"` and `"trah"` beside `[eri] fp32_copy`, TRAH beside `[eri] mode = "conventional"`), `switch_below` and `max_diis_iterations` (the hand-off's bar and cap, default 1e-2 and 50; a stall of the DIIS residual hands over too), `follow_instability` (default false: after convergence an internal instability's negative orbital Hessian eigenvalue followed to the lower solution, at `[stability]`'s settings, at most three times, each in `scf.json`'s `follows`; refused `Unsupported` at an open shell and beside `[eri] mode = "conventional"`), `stage_sync`, `fp32_until`, `max_fp32_iterations`), `[localization]` (`LocalizationTable`: `mode` (`LocalizationMode`, `"ibo"` refused `Unsupported`), `exponent` 2 or 4, `max_sweeps`, `functional_tolerance`, `rotation_gain_threshold`; each optional table's values checked in setup, a refusal naming the file and its table's line), `[stability]` (`StabilityTable`: `kind` (`StabilityKind`, `"singlet"` by default, RHF → RHF, `"triplet"`, RHF → UHF, or `"both"`); `roots`, default 1, at most `n_vir n_occ`; `tolerance`, default 1e-5, the Davidson's residual tolerance and the stability bar; `max_iterations`, default 100; read by `calculation = "rhf"`, `"localization"`, `"gradient"` and `"hessian"`, planning the step after the SCF when set; an open shell refused `Unsupported` at `[molecule]`'s spin line, the ROHF and UHF checks not built, a key out of range `InvalidConfig`), `[gradient]` (`GradientTable`: `terms`, default false, the terms apart; an open shell refused `Unsupported` in setup at `[molecule]`'s spin line), `[hessian]` (`HessianTable`: `terms`, default false, the five terms apart, which turns on `[gradient] terms`; `tolerance`, default 1e-10, and `max_iterations`, default 100, the CPHF's; an open shell refused `Unsupported` in setup at `[molecule]`'s spin line before `[gradient]`'s, a key out of range `InvalidConfig`), `[resources]` (`ResourcesTable`), and `[<step>]` for every other step (`StepTable`: `load` and `write`), every step's table taking the two, `Config::loads` and `Config::writes` answering for a step), `MainBus::setup(config, backing)` (the geometry and bases on the host, `Dims::count` filling `Dims` (`n_atom`, `n_alpha` and `n_beta`, the latter also the doubly occupied, `n_ao`, and `eri`, `fb-integrals`' `EriDims`, the counts only the ERI reads, `dims.eri.n_aux`, whose `n_ao` is the one `Dims::n_ao` is read from) by a walk that builds no array the host integrals' `HostPool` of `[resources] host_compute_threads`, each GPU's `GpuResources`, the caps), `Shared` (`host_pool`, `syevd_lwork`, 0 with no device), `plan(bus)` (`"overlap"` the overlap alone, `"guess"` the guess alone); the host steps `OverlapStep`, `CoreHamiltonianStep` (`CoreHamiltonianOutput`, H on gpu0), `MetricStep` (`MetricOutput`, (P\|Q) on every GPU, one staging under one `Pending`) and `GuessStep` (the SAD density, with `[guess] type = "orbitals"` the density of `input`'s orbitals on gpu0, or with `[guess] load` `input`'s `guess.npy` read into its staging by `fb_io::npy::read_npy_into`; `guess.npy` written at its end when it writes), each built inside the host pool through `fb-integrals-host` into its pinned staging and uploaded, S, H and (P\|Q) as their packed lower triangles, written out square on each GPU by `fb_integrals_sys::unpack_lower`, no lock; `OrthogonalizerStep`, X = S^(-1/2) on gpu0 under its lock (`EIGENVALUE_FLOOR`; `OrthogonalizerOutput`); `EriStep` (every GPU, `[eri] mem_per_gpu` in bytes, unset the batches of `DEFAULT_MEM_PER_GPU` and every row of B the device cap leaves, `ring`, 2 or 1, and `schwarz_threshold`, default 1e-12, a shell pair under it skipped in B's build and its columns zero, `EriManager::dropped_pairs` and the dropped columns' bound `EriManager::dropped_bound`, and `fp32_copy`, default false, an fp32 copy of B kept beside it, `EriManager::b32`; `EriStep::least_mem_per_gpu`, under which the plan is refused; its `mem_budget` reads the keys, declares the locks and allocates through `EriManager::new`, its `run` hands the metric and the aux basis to `EriManager::build`; `mode`, `EriMode`, `"df"` by default or `"conventional"`, the full four-index ERI through `fb-integrals`' `ConventionalManager` (re-exported), holding `X` exactly when the plan has an open shell, with no aux basis (`aux_basis` required in the DF mode and refused beside this one, as are `[metric]`'s files; `fp32_copy` keeps the slabs' fp32 copies, which the SCF's fp32 early iterations read; the plan's `metric` holding nothing; `write` and `load` write and read `g.npy` and, for an open shell, `x.npy`, the slabs' packed rows, whole on the host with either key, `tests/eri_files_device.rs` their round trip), its gradient and Hessian refused at planning, `Unsupported` naming `df_gradient`; `tests/conventional_device.rs` holds water's RHF and its cation's ROHF to PySCF's exact SCF at 1e-9 hartree on one GPU and two, and `examples/conventional_rhf.toml` and `conventional_rohf.toml` run them) and its `Output`, `Eri`, the mode's manager (`Eri::build_jk`, the SCF's one call in either mode, and `Eri::fitted`, the density-fitted `EriManager` a derivative step reads), `fb-integrals`' `EriManager` re-exported with `Density`, `PassTimes`, `EriDims`, `ClassDim`, `for_each_pair` and `DEFAULT_MEM_PER_GPU`; `ScfStep`, a thin wrapper over `fb_scf`'s loop: the DF-RHF loop with DIIS, DF-ROHF at a multiplicity above 1 (both spins' factors in one J/K pass, the Roothaan effective Fock matrix, the published open orbitals canonical in `(Fa + Fb)/2`), a plain loop in `run` on gpu0 in its scratch, every J/K pass from a factor, the first from the guess's eigen-factor above 1e-12 of its largest eigenvalue with `[eri] fp32_copy` its first J/K passes fp32 until `[scf] fp32_until` or `[scf] max_fp32_iterations` fp32 turns, whichever comes first, then a DIIS reset and fp64 passes to convergence (`docs/programming_model.md`, "The MainBus and its steps") (`ScfOutput`: `energy`, `residual`, `iterations`, `converged`, `guess_rank`, `fp32_iterations`, `gdm_iterations`, `largest_rise`, `macro_iterations` (TRAH's, in `scf.json`), `jk_passes` (the run's, in `scf.json`), `follows` (each follow's eigenvalue and energy drop), `meter` (an `fb_scf::LoopMeter`, with `[scf] stage_sync` its `stages`, the loop's wall time by stage, `fb_scf::StageTimes`), C, ε and D on the host, D on gpu0 and on each GPU that ran the turn (`d_device`, a slice), and an open shell's effective Fock matrix `fock` on gpu0); `LocalizationStep`, Pipek-Mezey on gpu0 under its lock over each block of the SCF's occupied columns, a closed shell's doubly occupied one, an open shell's doubly then singly occupied ones each among itself, each block's arrays sized by its width after the previous block's (`Dims::n_atom` beside the occupations), a plain sweep loop in `run` whose turn read carries L, `C U` and the sort key `diag(Uᵀ diag(ε) U)`, each block's converged columns stably sorted by `<i|F|i>` (`LocalizationOutput`: `c` on the host, `n_cols`, `functional_before`, `functional_after`, `sweeps`, each summed over the blocks; `tests/open_localization_device.rs` holds H₂O⁺ and triplet CH₂ at exponents 2 and 4 to PySCF's DF-ROHF localization, `tests/data/localization_rohf.json`, at the first-order bars of `tests/data/open_localization_reference.py`); `StabilityStep`, with `[stability]`, the RHF solution's stability check after the SCF on gpu0 under the manager's lock and every GPU's: the lowest `roots` eigenvalues of the real singlet orbital Hessian `A + B` (RHF → RHF), of the triplet one with no Coulomb term (RHF → UHF, `OrbitalHessian::triplet_weights`), or of both, at the SCF's orbitals by `fb_scf`'s Davidson over `fb_scf::OrbitalHessian`, the CPHF's product, a pass of at most the left factors the ERI buffer holds at a time, preconditioned by `(ε_a − ε_i)⁻¹`, the solution stable when the lowest is above `−tolerance` and an unstable one a warning; `[eri] mode = "conventional"` refused `Unsupported` (`StabilityOutput`: `singlet` and `triplet`, each a `StabilityCheck` (`eigenvalues`, `residuals`, `stable`, `iterations`, `passes`) when its kind is checked, and `stable`, every check's; `stability.json`, written by default, the kind and an object a kind; `tests/stability_device.rs` holds water's three lowest singlet and triplet to PySCF's dense DF ones, `tests/data/orbital_hessian_reference.py`'s `orbital_hessian.json`, at `‖r‖² / gap` plus the SCFs' orbital error, stretched F2's default solution unstable and `"ediis+cdiis"`'s singlet stable, and that one's triplet instability to PySCF's `stability(external=True)` operator's; `tests/stability_host.rs` its refusals and its scratch); `OneElectronGradientStep`, a host step with no lock after the SCF, at a closed shell, the first of `"gradient"`'s three (`OneElectronGradientOutput`: `kinetic`, `potential`, `overlap` and `nuclear_repulsion`, `Σ D dT`, `Σ D dV`, `−Σ W dS` and `dV_nn`, each `n_atom × 3` on the host, through `fb-integrals-host`'s gradients in the host pool, W in its pinned scratch; `tests/one_electron_gradient_device.rs` holds water's to PySCF's `df.grad.rhf`, `tests/data/gradient.json`, at 1e-8 hartree/bohr); `OneElectronHessianStep`, the same host step a derivative up, the first of `"hessian"`'s four (`OneElectronHessianOutput`: `kinetic`, `potential`, `overlap` and `nuclear_repulsion`, `Σ D d²T`, `Σ D d²V`, `−Σ W d²S` and `d²V_nn`, each `3 n_atom × 3 n_atom`; `tests/one_electron_hessian_device.rs` holds the skew water's to PySCF's `df.hessian.rhf`, `tests/data/one_electron_hessian.json` from `tests/data/one_electron_hessian_reference.py`, at 1e-8 hartree/bohr²); `DfGradientStep`, the `EriManager`'s gradient pass at the SCF's D and occupied C on gpu0 under the manager's lock and every GPU's, its scratch `gradient_scratch`'s on every GPU (`DfGradientOutput`: the three-center term and W, fused or with exchange's apart under `[gradient] terms`, and the fitted pairs' store, on the heap, read by `GradientStep`; an ERI buffer that holds no gradient batch of one aux shell refused `Unsupported` by its `mem_budget`, through `EriManager::gradient_fits`, naming `[eri] mem_per_gpu`; `tests/gradient_gpus.rs` holds the calculation on two logical GPUs and two devices (tier 5) to one GPU's at 1e-11 hartree/bohr, its scratch on every GPU); `GradientStep`, a host step with no lock and no scratch, `fb_integrals_host`'s `metric_gradient` at each W in the host pool and the sum of the six terms (`GradientOutput`: `total`, `n_atom × 3`, and `terms()`, each by PySCF's name under `[gradient] terms`; `tests/gradient_device.rs` holds the five `df_rhf` cases of `tests/data/gradient.json` to PySCF's, every term and the total at 1e-8 hartree/bohr and the sum over atoms at 1e-9); `DfHessianStep`, with `[hessian]`, the `EriManager`'s explicit pass and cross terms (`EriManager::hessian`) at the SCF's occupied C and `df_gradient`'s fitted pairs, M¹ built in the host pool and uploaded to gpu0, on every GPU under the manager's lock (an `[eri] mem_per_gpu` that holds no cross terms' batch of one occupied column refused `Unsupported` naming it; the `eri` step sizes the manager for the widest batch the limit holds) (`DfHessianOutput`: the three-center term, exchange's apart under `[hessian] terms`, and the Coulomb and exchange cross terms, `3 n_atom × 3 n_atom` on the heap); `HessianResponseStep`, with `[hessian]`, the response part of the DF-RHF Hessian on gpu0 under the manager's lock and every GPU's, each GPU over its share of B's rows, a batch of atoms at a time, the batch the widest whose derivative J/K run and pass of its `3 s` response densities the ERI buffer holds (the `eri` step makes the manager for it; none fitting refused `Unsupported` naming `[eri] mem_per_gpu` by its `mem_budget`): S^x and h^x from `fb-integrals-host` into its pinned staging and F^(x) with `EriManager::jk_derivative`'s J^(x) and K^(x), each carried to its MO block inside the one derivative J/K call, then each batch's G(D_S^x) by one `build_jk` over its `C_o S^x_oo` left factors against C_o, B, and the batch's CPHF by the lockstep preconditioned conjugate gradient, each sweep one `build_jk` over the active columns' `2 C_v U`, a direction with `p·Mp ≤ 0` an unstable reference, then `H_resp` from the Gram products of B, U and the occupied blocks a pair of batches at a time, symmetric by construction; the MO stacks, B and U whole on the heap and a batch on the device (`HessianResponseOutput`: `response`, `u`, `residuals`, `sweeps`, `passes`, `atoms`; `tests/hessian_response_device.rs` holds a skew water's and a skew formaldehyde's U at 1e-8 and `H_resp` at 1e-7 hartree/bohr² to PySCF's `df.hessian.rhf` (`tests/data/hessian_response_reference.py`), its asymmetry within 1e-13 of its largest element, one J/K pass a sweep, and one atom a batch against the plain run at 1e-10 of its largest element); `HessianStep`, the last of `"hessian"`'s four, on gpu0 under its lock: `fb_integrals_host`'s `metric_hessian` at each W in the host pool, the five terms and their sum, its asymmetry, its symmetrized form, exactly symmetric, and the translational sum rule, then the harmonic analysis, warning when the gradient's largest component is above 1e-4 hartree/bohr then the dipole derivative from U and `fb-integrals-host`'s dipole integrals and the IR intensities (`HessianOutput`: `total`, `terms()` by PySCF's split under `[hessian] terms`, `frequencies`, `intensities`, `dipole_derivative`, `asymmetry`, `sum_rule`; `tests/hessian_device.rs` holds a skew water and formaldehyde in cc-pVDZ / cc-pVDZ-JKFIT and the water in cc-pVTZ / cc-pVTZ-JKFIT (slow) to PySCF's `df.hessian.rhf` (`tests/data/hessian_reference.py`), the total and each term at 1e-7 hartree/bohr², the asymmetry within 1e-10 of its largest element and the sum rule at 1e-8, and the dipole derivative at 1e-8 e and water's IR intensities at its minimum at 1e-2 km/mol to `tests/data/dipole_derivative_reference.py`'s); `run(config, backing)`, setup, budget mode and, unless dry, execute mode over the run's one executor, into a `Run` (the plan, the table, the times) whose `replay` executes again in the same buffers, with `output` made once budget mode is done, before execute mode, on an allocating backing alone, and the record's first part written into it: `budget.txt` (the table), `config.toml` (the config's text) and the xyz file's copy under its own name; and whose `write()` adds the rest, `timing.json` (the run's and each step's times, each step marked `loaded` or not), alone, on the host after execute mode. Every step names its files (the `Files` trait, which has no default, so a step without them does not compile), writes them at its own end under its table's `write` and loads them from `input` under `load` (`docs/step_files.md`, "Files", whose table lists each step's): by default `scf.json`, `orbitals.npy` and `orbital_energies.npy` (and an open shell's `fock.npy`; the density not written), with `[localization]` `localization.json` and `localized_orbitals.npy`, with `[stability]` `stability.json`, with `[gradient]` `gradient.npy` and `gradient.json`, with `[hessian]` `hessian.npy` and `hessian.json`, and the step `calculation` names (`overlap.npy`, `guess.npy`); every other step's, `b.npy` among them, off by default; a host copy a step writes from or loads into (`OverlapOutput::s_host`, `GuessOutput::d_host`) is budgeted only for a step that writes or loads. The `free-breakfast` binary (`src/main.rs`): `free-breakfast <config.toml>` with `--budget-only`, the run's table on stdout with no buffer allocated and nothing written to disk, read on the configured cards (`Backing::Cards`), or with no card visible on none (`Backing::Dry`, a defaulted cap `none` and a solver's work buffer 0), and nothing else: every option is a key of the config, and any other argument is refused with the usage line (`tests/examples.rs::the_command_line_is_the_config_and_budget_only`); its `main` the one place an error is logged, printing `completed: N errors, N warnings` and exiting with `ErrorKind::exit_code`; no old-layer crate in its graph. `examples/` holds `overlap.toml`, `guess.toml`, `rhf.toml`, `mixed.toml` (the RHF with `[eri] fp32_copy`: fp32 passes, then fp64), `rohf.toml`, `localization.toml`, `stability.toml` (the RHF and its singlet and triplet stability checks), `gradient.toml`, `hessian.toml`, `resources.toml` (the RHF with `[resources]`, `[eri] mem_per_gpu` and `ring` written) and `two_gpus.toml` (the RHF on devices 0 and 1, tier 5), every one run through the binary by `tests/examples.rs`, which also holds that every key of `Config` is set by an example. Private to the crate, `steps::harmonic`, the harmonic analysis the `hessian` step calls on gpu0 (`docs/hessian.md`, "Frequencies"): a Hessian mass-weighted at `fb_core::constants::ISOTOPE_MASSES`, translations and rotations projected out (five for a linear molecule), one `3 n_atom` `syevd`, wavenumbers in cm⁻¹ with an imaginary one negative, its scratch declared by its caller; its unit tests hold it to PySCF's `thermo.harmonic_analysis` of DF-RHF Hessians (`tests/data/frequencies_reference.py`, `frequencies.json`) |
| `fb_core::log` | `cpp-final:src/core/log` | The one backend behind the [`log`](https://crates.io/crates/log) facade: spdlog's line format (local time, OS thread id, `file:line`), `init`, the seven levels (`LogLevel`), `set_level` / `should_log` / `flush`, one file sink (`add_file_sink`), the warning counter (`warning_count`, `reset_warning_count`) and the error counter (`error_count`, a failed destroy or free and the boundary's line, which `main` prints), and `log_at` for a location already held; the value checks `le!`, `lt!`, `eq!` and `fits_i32!` (`check`; they and `critical!` are exported at the crate root, `fb_core::le`), which a contract's condition is written with so the panic hook ends its line with the operands' values |
| `fb_core::error_handling` | `cpp-final:src/core/error_handling` | `ErrorKind` (with the pinned exit codes as `exit_code`), `Error` and its `#[track_caller]` factories, `Result<T>` / `Status`, `check_or_abort` |
| `fb_core::types` | `cpp-final:src/core/types`, what the host modules name | `Double3`, `Vec<double, 3>`: `#[repr(C)]` with the backend's `double3` layout. The fixed-width integers and `make_vec` are the language's |
| `fb_core::primitives` | `cpp-final:src/core/primitives`, what the host modules name | `double_factorial_odd`, `factorial`, `binomial` as `const fn`, bitwise the C++ loops; `lower_index` and `split_rows` (the triangle cut into disjoint `&mut` runs of rows, one per task), the host integrals' packed lower triangle, the rebuild's own. `idivup` / `align_up` are `div_ceil` / `next_multiple_of`, and the element-wise functions `f64`'s methods |
| `fb_core::constants` | `cpp-final:src/core/constants`, what the host modules name | `BOHR_PER_ANGSTROM`, `kBohrPerAngstrom<double>`, asserted against the C++ double's bit pattern; `ELECTRON_MASSES_PER_DALTON`, `WAVENUMBERS_PER_HARTREE` and `KM_PER_MOL_PER_E2_DALTON`, an IR intensity's unit (CODATA 2018), and `ISOTOPE_MASSES`, the most abundant isotope's mass by Z, PySCF's `COMMON_ISOTOPE_MASSES` |
| `fb_core::pack` | nothing: the C++ steps allocate as they go | Step scratch packed by the DAG (`docs/memory.md`, "Step scratch"): `closure` (the transitive closure, a `Reach` bitset of successors per step), `ordered`, `pack` (first fit, largest first and then by step name, each `Region` at the lowest offset clear of every unordered region placed) into a `Packed` with its peak, plain sum and `lower_bound`, the heaviest antichain and the regions that make it. Device-free |
| `fb_basis::molecule` | `cpp-final:src/molecule`, its host half | `Molecule` as host data (atoms, charge, multiplicity; no atoms aborts), `distance`, `nuclear_charge`, `electron_count`, and the nuclear repulsion energy, `nuclear_repulsion_energy`, its gradient, `nuclear_repulsion_gradient` (`n_atom × 3`, which `fb-steps`' one-electron gradient takes), and its Hessian, `nuclear_repulsion_hessian` (`3 n_atom × 3 n_atom`, held to a five-point difference of the gradient at a bar derived from its rounding). The nuclei on the device (`view`, `NucleiView`, `molecule_footprint`) are not ported: the step layer forms V on the host |
| `fb_basis::molecule::atom` | `cpp-final:src/atom` | `Element` (`#[repr(u8)]`, Z as the discriminant, `Sentinel` = 0), `z` / `from_z`, `symbol` / `from_symbol` (case-insensitive, `Sentinel` for none), and `Atom`, a `Double3` position in bohr and an `Element` |
| `fb_basis` | `cpp-final:src/basis` | `Shell` and `Primitive`, the counts (`function_count_cart` / `function_count_sphe`) and `MAX_ANGULAR_MOMENTUM` (4, g, the density-fitted energy's; the C++ `kMaxAngularMomentum` was 3), `cartesian_powers`, `solid_harmonic_block`, `SolidHarmonics` (one momentum's block scaled by `sqrt((2l-1)!!)`, by its nonzero `HarmonicTerm`s, and `through(basis)` for every momentum a basis holds) and `to_spherical` (the dense sandwich `Uaᵀ block Ub` of a Cartesian shell block), the rebuild's own, which the host integrals read, `BasisSet` (its Cartesian and spherical AO layouts, the per-atom shell grouping, the name) and `spherical_transform_matrix(basis, u)`, U written into a slice the caller hands it, `ShellStamp` with `primitive_normalized` and `place`, and `BasisStamp` with `place` onto a `Molecule`. Contractions are not renormalized, as in the C++ |
| `fb_recipes_sys` | `cpp-final:src/recipes/orthogonalize`'s `inverse_sqrt`, `cpp-final:src/recipes/symmetrize`'s mirror tile kernel, `cpp-final:src/recipes/cholesky`'s diagonal-tile kernel and `cpp-final:src/recipes/trsm`'s diagonal-block kernel, forked, and `cpp-final:src/recipes/trsm`'s blocked solve over it, ported to `recipes/kernels/`, and the precision casts and the mixed-precision axpy, new there (with the device headers it includes, trimmed, in `device_headers/`) | The raw FFI over `libfb_recipes_kernels.so`, built by `CMakeLists.txt` here, each an `extern "C"` launch wrapper that only enqueues: `fb_inverse_sqrt` (the eigenvalue map `λ → λ^(-1/2)`, 0 at or below a floor passed in, optionally scaled by a value on the device), `fb_mirror_triangle` (one strict triangle copied onto the other, in place, refusing a negative order, an `lda` below it or a null matrix), `fb_cholesky_diagonal` (one diagonal tile of a blocked Cholesky in shared memory, the flag naming the first non-positive minor, the tile also written packed for the panel's trsm) and its tile order `FB_CHOLESKY_TILE` (64), `fb_trsm_diagonal_f64` (`M X = s B` in place for one triangular diagonal block of a blocked solve and every right-hand side, the triangle packed and 48 columns of B to a thread block in shared memory, either triangle, M or B read transposed, a unit diagonal unread, `s = 0` zeroing B with neither read; refusing a leading dimension under its column and null pointers beside the C++ launcher's arguments) and the block's order `FB_TRSM_TILE` (64), `fb_cast_f64_f32`, `fb_cast_f32_f64`, `fb_cast_f64_f16` and `fb_cast_f16_f64` (an array converted element by element, one kernel template, a narrowing rounded once to nearest even, a half `wwr-sys`'s `wwr_half`; the workspace's own, with no C++ ancestor), `fb_axpy_f32_f64` (`y ← alpha x + y`, `x` a `float` widened and folded into the `double` `y` by one fma an element; the workspace's own, from `experimental/mixed_precision_axpy`), `fb_recipes_hipblaslt_off` (whether the library's HIP build set `ROCBLAS_USE_HIPBLASLT=0` at load, before `main`, which turns off rocBLAS's hipBLASLt routing for the process unless the process named a value; a host query, no launch), the ABI entries `fb_recipes_abi_version` and `fb_recipes_backend`, bound as safe functions, with `FB_RECIPES_ABI_VERSION`, `fb-kernel-abi`'s `fb_launch_status` (`FB_LAUNCH_*`), `fb_backend` (`FB_BACKEND_*`) and `FB_DEVICE_ALIGNMENT` (`docs/gpu_layer.md`, "Layering") and `wwr-sys`'s `wwr_stream` and `wwr_half` re-exported, and `check_library()`, the load check of the library's ABI version and backend, compared by `fb-kernel-abi`. The bindings are generated from `recipes/kernels/fb_recipes.h` by `devtools/rust-bindings.py` and committed. The safe calls over the bindings are `fb_core_gpu::device`'s, which calls them directly (`docs/gpu_layer.md`, "The safe wrapper"). It declares the library's `links` key, so a change under `recipes/kernels/` selects it and every crate above it |
| `fb_integrals_sys` | `cpp-final:src/integrals/mmd`'s launchers (records, dressed bound; not its order, the records left in enumeration order, nor its undressed bound) and its three-center launcher's shape, forked to `integrals/kernels/`, with the FelizJueves units they launch (`record_bound`, and the Boys routine `eval_boys.h` the density-fitting units include, emitted there by `tools/emit/*.py --out-root`; the packed, fully spherical three-center integrals' 135, `ssperi3<la, lb, lP>` through `(gg|8)` (FelizJueves #745), all three indices in real solid harmonics, `tools/emit/packed_three_center_kernels.py`'s, the rebuild's own in `integrals/kernels/eri/density_fitting/three_center/spherical/`) | The raw FFI over `libfb_integrals_kernels.so`: `fb_mmd_records`, `fb_ordered_pair_bound`, `fb_three_center_spherical_class`, `fb_three_center_gradient_class` (the gradient's `ssgeri3<la, lb, lP>`, `tools/emit/df_gradient_kernels.py`'s 70 through `(ff|i)`, Γ spherical in all three indices) (the square tensor's kernels, launchers and symmetrization left in #1725, the metric's, the spherical-aux packed one's and the undressed bound's in #2027), `fb_packed_gather`, `fb_packed_gather_f32`, `fb_unpack_lower`, `fb_conventional_eri_class` (the conventional ERI's `seri<la, lb, lc, ld>`, `tools/emit/conventional_kernels.py`'s 120 through `(gg\|gg)` (FelizJueves #768, #770, #774), one class of the spherical (mn\|ls) into a row batch of the packed lower triangle) and `fb_conventional_eri_pass` (its `sxeri<la, lb, lc, ld>`, the same 120 (FelizJueves #772), one class of a scatter pass of `G` or `X` into one), each an `extern "C"` launch wrapper that only enqueues, a class wrapper refusing a class outside its table as `FB_LAUNCH_UNSUPPORTED`; the tables' limits (`FB_*_MAX_MOMENTUM`, the aux basis's `FB_THREE_CENTER_AUX_MAX_MOMENTUM` among them, and the derivatives' lower `FB_THREE_CENTER_DERIVATIVE_*_MAX_MOMENTUM`); the density-fitting record and cell field counts (`FB_THREE_CENTER_AUX_FIELDS`, `FB_THREE_CENTER_PACKED_CELL_FIELDS` and `FB_THREE_CENTER_GRADIENT_CELL_FIELDS`), read by its safe layer; and the three structs that cross by pointer, `fb_primitive_pair_class_view` (the dressed bound's, and the three-center one's for its bra records), `fb_primitive_pair_source` and `fb_primitive_pair_records`, `#[repr(C)]` with their layout asserted on both sides; the ABI entries `fb_integrals_abi_version` and `fb_integrals_backend` with `FB_INTEGRALS_ABI_VERSION`, the shared `fb_launch_status` (`FB_LAUNCH_*`), `fb_backend` (`FB_BACKEND_*`), `FB_DEVICE_ALIGNMENT` and `wwr_stream` re-exported, and `check_library()`, as in `fb_recipes_sys`. The bindings are generated from `integrals/kernels/fb_integrals.h` and committed. Beside them, the safe layer, the step layer's, over `fb_core_gpu::device`'s `Stream` and slices: `conventional_eri_class`, one class of the packed (mn\|ls) into a row batch's `(end − start) × end` rectangle, the batch's elements within `i32` and every slice's length a `#[requires]`, its pair and task tables checked and uploaded by the call, over the `PairIndex` that `pair_index` alone writes and uploads, the tasks of a run of whole shell row blocks staged by `row_tasks` (water's triangle and hydrogen fluoride's f row block against PySCF's `int2e_sph` at 1e-10, `tests/conventional.rs`); `conventional_eri_pass`, one class of a `Pass` (a `Term`, a scale, a store or an add; `G_PASSES` and `X_PASSES`) into a row batch on the same terms, its tasks one per target block with their roles staged by `pass_tasks` (hydrogen fluoride's `X` and `G` through `(ff\|ff)` in one batch and three against a host gather of the A pass at 1e-10, water's `G` in cc-pVQZ through `(gg\|gg)` in its g shell's rows against PySCF's `int2e_sph` combination at 1e-10, and each pass's staging owning every element once, `tests/conventional.rs`); `three_center_spherical_class`, one class of the fully spherical (μν\|P) into a batch of `n_col · naux` doubles (`n_col` spherical bra columns, aux fastest), every slice's length and `n_col · naux` within `i32` a `#[requires]` naming the kernel, and the cells handed in on the host by value, each one's record ranges and block checked inside the slices it indexes and then uploaded by the call itself, which returns the upload's `Pending`, so no device table a caller fills reaches the launch; held to the experiment `df_batched/single_gpu_spherical`'s output on water at 1e-12 of the largest element (`tests/three_center_spherical.rs`). Beside it, on the same terms, `three_center_gradient_class` (one class's share of `Σ Γ d(mn\|P)/dR` into an `n_atom × 3` accumulator through `fb_three_center_gradient_class`, the class's records all thirteen fields, each cell's record ranges, spherical blocks inside Γ's `n_ao² · n_aux` and atoms checked and uploaded by the call; held to a central difference of `three_center_spherical_class`'s (μν\|P) and to a zero sum over the atoms in `fb-integrals`' `tests/three_center_gradient.rs`), `mmd_records` (one class's records through `fb_mmd_records` into `RECORD_F64_FIELDS` and `RECORD_I32_FIELDS` fields of `n_rec`, field-major, the shell and pair tables handed in on the host, each shell's primitive range, each pair's shells and record prefix checked, and uploaded by the call; the tables' lengths and offsets are `shells_len`, `centre_at`, `tables_len`, `ao_offset_at`, `rank_at`, `rec_begin_at`, `bra_at` and `ket_at`, which `fb-integrals`' records writer and scratch sizer use too) and `packed_gather` (`fb_packed_gather`, or `fb_packed_gather_f32` over floats, the element the sealed `Gathered`, over a `GatherTables` that `gather_tables` alone makes: each column's row and column handed in on the host, checked inside the matrix and uploaded on the stream every gather through them launches on, once for every batch; the slab is not zeroed first, an element no column stands at left as it was, and a map of every shell pair stands on every one), each returning the upload's `Pending` (`gather_tables` for the gather) and each refusing a short slice or a stray index before anything is enqueued (`tests/records_and_gather.rs`); `unpack_lower` (a packed lower triangle written out as the full symmetric matrix through `fb_unpack_lower` on the caller's stream, both lengths contracts; bitwise the host's unpack, its refusals raw and a short slice refused, `tests/unpack_lower.rs`), the host steps' device unpack; and `record_bound` (a class's dressed Schwarz bounds through `fb_ordered_pair_bound` from those records, every length a contract; an s pair's against its closed form, `tests/record_bound.rs`), the eri step's screen. Every launcher has a safe call; the old layer's that had none left with their units (#2027). Every launcher here turns its status into a `Status` through `fb_core_gpu::device::launch_status`, the one spelling across the `-sys` crates' safe layers, naming the wrapper and, for a class, its momenta |
| `fb_device_check` | nothing: a check on the kernel libraries | Tier-3 tests: no launch wrapper of the workspace allocates, synchronizes, touches an event, copies, sets the device or opens a profiler range (a grep of every `.cu`), every `-sys` crate's committed bindings are what the script generates now, and no header the bindings read names a block, grid or warp |
| `fb_kernel_abi` | nothing: what the kernel libraries share above their `-sys` crates | The one Rust copy of `device_headers/fb_launch.h`, generated by `devtools/rust-bindings.py` and re-exported by each `-sys` crate's bindings (`docs/gpu_layer.md`, "From bridge to C ABI"): `fb_launch_status` and its values `FB_LAUNCH_*`, `FB_DEVICE_ALIGNMENT`, `fb_backend` and its values `FB_BACKEND_*`. `LaunchStatus`, the newtype a launch wrapper returns, and `Backend`, a library's `fb_backend` read by value (`TryFrom`, `Display`, the build's name through `const fn named`). `check_library`, the load check: a library's ABI version and `fb_backend` against the ABI version and `Backend` its `-sys` crate expects, a mismatch of either refused naming both values. Each `-sys` crate's `check_library()` reads its library's two exports and calls it. Beside the crate, `abi.cu`, the C half: those two exports, the one source every kernel library compiles with its module's names (`docs/gpu_layer.md`, "What the port changes"). And `launch_status`, the one conversion of a launch wrapper's `fb_launch_status` to a `Status` (`docs/gpu_layer.md`, "Statuses"): a refusal as `Unsupported` or `InvalidConfig`, a positive `wwr_status` handed to the caller's bridge, the out-of-memory one (the code the caller names) also saying the kernel stack is the likely cause and what to lower, any other value `GpuRuntime`, each naming the wrapper and the status. Every safe layer calls it through `fb_core_gpu::device::launch_status`, the one bridge to the runtime's statuses. It links nothing, so its tests are tier 3 |
| `fb_io::xyz` | `cpp-final:src/io/xyz` | `parse_xyz` / `read_xyz`: a standard XYZ geometry into a `Molecule`, Angstrom to bohr by `BOHR_PER_ANGSTROM`, every refusal (too short, a bad count, a malformed line, an unknown symbol, a count the lines disagree with, a file that cannot be read) an `Io` error. A field must parse as a whole token, where the C++'s `operator>>` reads a prefix |
| `fb_io::npy` | `cpp-final:src/io/npy` | `NpyArray` (a shape and its float64 elements, column-major) and `element_count`; `parse_npy` / `read_npy`, versions 1.0 to 3.0, `'<f8'` only, a C-order payload reordered, every refusal of a document (a bad magic, version, length or header field, another dtype, a payload the shape disagrees with, a file that cannot be read) an `Io` error and an overflowing shape `InvalidConfig`; `read_npy_shape(path)`, a file's shape from its header alone, for a check before the data is wanted; `read_npy_into(path, shape, out)`, a file of a known shape streamed into a buffer already held (a step's pinned staging), C order placed element by element, another shape `InvalidConfig` naming the path; `read_npy_lower_into(path, n, out)`, a square file's lower triangle streamed packed row by row into a buffer already held (a host step's pinned staging), either order, no square copy held; `read_npy_c_into` and `write_npy_c`, the same pair for a row-major buffer (`b.npy`), read into and written in C order as it is; `npy_header`, `npy_to_bytes` and `write_npy(path, shape, data)`, the data borrowed so a CPU node writes its row in place, version 1.0 with `np.save`'s canonical header, byte for byte the C++ writer's (the `data/sad/STO-3G/` stamps written back are their files) |
| `fb_io::basis` | `cpp-final:src/io/basis` | `parse_basis` / `read_basis`: a BSE JSON document into a `BasisStamp` (sp blocks and general contractions split, spherical shells only: one Cartesian or ambiguous shell refuses the document), over [`serde_json`](https://crates.io/crates/serde_json); `is_builtin_basis` and `resolve_basis`, a name (spelling folded) or else a path, over the eleven sets of `data/basis/` compiled in with `include_str!`, only that branch naming the stamp; `is_builtin_aux_basis` and `resolve_aux_basis`, the same over the thirteen aux bases of `data/aux_basis/`, a table of its own disjoint from the orbital one (about 16 MB, compiled in for the reason the orbital bases are: nothing is installed, so a name cannot be misplaced) |
| `fb_io::sad` | `cpp-final:src/io/sad` | `builtin_sad_density`, `fb-stamps`' `SadStampLookup`: every `data/sad/<basis>/<Z>.npy` compiled in with `include_bytes!` (the table written by `build.rs`), found by the directory name compared exactly with `BasisSet::name` and the atomic number, parsed by `fb_io::npy`; bytes that are not a square matrix abort. A directory naming no `data/basis` set fails a unit test, a stem that is not a three-digit Z the build; the bitwise check of each stamp against the SCF that wrote it is `fb-stamps`' `tests/baked_stamps.rs` |
| `fb_stamps` | `cpp-final:src/sad`, its serial form | Every per-element thing derived from an orbital basis: the acCD aux shells in `accd` (below), and `sad_density`, and `sad_density_into` into a caller's slice, the SAD guess: one spherically averaged, fractionally occupied atomic RHF per distinct (Z, shells) over closed-form one-center integrals, each density placed on its atoms' diagonal blocks, and `SadStampLookup`, the baked block that skips an element's SCF (checked by size). Every loop but the Fock build's in the C++ order; the Fock build is per l block, from one-center radial integrals and the momenta's Gaunt sums (no n⁴ tensor, no AO cap), so its stamps agree with the C++ generator's to roundoff. |
| `fb_stamps::accd` | the retired Python `tools/atomic_cd`, unscreened: its selection and `contract.py`, and `aux_set.py`'s `--max-l 6`, the default cap raised to l = 8 | `uncontracted_shells(z, shells, primitive_candidate_threshold, max_l, prune_l)`, one element's acCD auxiliary shells from its orbital shells alone: the distinct `(l, exponent)` primitives, one candidate per primitive pair and target l the Gaunt rule couples (Lehtola 2021's Eq. 16 effective exponent), and per l the pivots of a pivoted Cholesky of the closed-form unit-diagonal Coulomb metric `sech(ln(a/b)/2)^(l+1/2)` at `primitive_candidate_threshold` (Python's `--threshold`), each a one-primitive shell, tightest first; the target l through `max_l`, default twice the highest orbital l capped at `MAX_L` (l = 8, the energy's `FB_THREE_CENTER_AUX_MAX_MOMENTUM` read from its header at compile time, since the crate links nothing; each element the cap binds on logged at `info`, `Fe: aux truncated at l=8 (full span 10)`, which no carried set reaches), and capped by Lehtola 2023's Eq. 9 under `prune_l`. `--screen` is not ported. `tests/accd.rs` holds C/cc-pVTZ and Fe/cc-pVDZ at 1e-4 and 1e-7 to the Python tool's pivots (`tests/data/accd_selection.json`, from `tools/emit/accd_reference.py`), each exponent at 1e-14 relative. `contracted_shells(z, shells, primitive_candidate_threshold, contraction_threshold, max_l, prune_l)`, those pivots SVD-contracted against the atom's own exactly normalized orbital products over `one_center`'s integrals (Lehtola 2023): per l one general contraction, a function per singular value of `J = (μν|P) X` with `s² ≥ contraction_threshold` (Python's `--contract-threshold`), `X` from the metric scaled to unit diagonal, Jacobi eigensolver and one-sided Jacobi SVD, each function's largest coefficient positive. Its unit tests hold C, Fe and Zn in three TZ sets to `tests/data/accd_contraction.json` (`tools/emit/accd_contraction_reference.py`, `contract.py` with the metric scaled) at 1e-8 in the Coulomb norm, and, a slow case, every element of the seven committed `*-acCD-6-6` sets to `contracted_shells` at the defaults, `PRIMITIVE_CANDIDATE_THRESHOLD` and `CONTRACTION_THRESHOLD` (both 1e-6) with no `max_l`: the one per-element generator, which `free-breakfast-accd` writes those sets with (function counts, exponents at 1e-12 relative, each function at 1e-8 in the Coulomb norm; bitwise on the machine that wrote them) |
| `fb_tools_stamps`, the `free-breakfast-sad-stamps` binary and the `free-breakfast-accd` one | `tools/stamps`, and `tools/atomic_cd/aux_set.py` | The generator of `data/sad/`: `free-breakfast-sad-stamps <repo>/data (<basis>... \| --all)` resolves each named set through `fb_io::basis`'s compiled-in table (a set the binary does not carry refused `InvalidConfig`; `--all`, every `<data>/basis/*.json` by its document's BSE `name`), runs `fb-stamps`' atomic SCF for each element alone at the origin, each element's serial SCF on the next free one of its own scoped threads (as many as the CPU affinity allows, no more than the elements), with no old-layer crate, and writes `<data>/sad/<basis>/<Z>.npy` through `fb_io::npy` after removing each regenerated set's directory (every one under `--all`); any failure exits with its kind's code before anything is removed. It links `fb-io`, and so the stamps of `fb_io::sad`, but never reads them: it calls `fb-stamps`' SCF directly, so its output is not its input. Its STO-3G output is the committed `data/sad/STO-3G/` byte for byte, `tests/stamps.rs`. `free-breakfast-accd <orbital> <name> [-o <path>] [--max-l <l>] [--primitive-candidate-threshold <τ>] [--contraction-threshold <ε>]` writes the acCD set of every element of an orbital set (resolved as `resolve_basis` resolves it, name first, then path) as one BSE document named `<name>`: each element through `fb_stamps::accd::contracted_shells`, by default at that module's defaults, so a carried set's output is its committed `*-acCD-6-6` (`data/aux_basis/README.md`, "Regenerating"); each l one general contraction, every number its shortest round-trip decimal, the settings in `revision_description`, serial, so a rerun writes the same bytes; a refused option `InvalidConfig` and an unknown set `Io`, each its pinned exit code with nothing written. Its cc-pVDZ output against the committed set, the cap's log line and its refusals, `tests/accd.rs` |
| `fb_localization_sys` | `cpp-final:src/localization/pipek_mezey`'s launchers (`pipek_mezey_bridge.h`, `pipek_mezey_kernels.cu`), forked to `localization/kernels/` (with the block and warp reductions it includes, forked into `device_headers/`) | The raw FFI over `libfb_localization_kernels.so`, built by `CMakeLists.txt` here: `fb_pm_populations`, `fb_pm_pair_angles`, `fb_pm_rotate_populations`, `fb_pm_rotate_columns`, `fb_pm_functional` and `fb_pm_identity`, the C++ launchers as `extern "C"` wrappers that only enqueue and refuse a count below 1, an `n_occ` past `FB_PM_MAX_OCCUPIED` (65535), an exponent other than 2 or 4 and a null pointer; the ABI entries `fb_localization_abi_version` and `fb_localization_backend` with `FB_LOCALIZATION_ABI_VERSION`, the shared `fb_launch_status` (`FB_LAUNCH_*`), `fb_backend` (`FB_BACKEND_*`), `FB_DEVICE_ALIGNMENT` and `wwr_stream` re-exported, and `check_library()`. Three of the launches trust indices in device memory (the atoms' AO offsets, a round's orbital pairs, the partners the pairs give), so each safe call uploads them itself or holds them in a type only it makes. The safe layer is the step layer's, over `fb_core_gpu::device`'s `Stream` and slices, for `fb_steps::LocalizationStep`: `pm_populations` (the offsets checked on the host and uploaded in the call that launches over them), `pm_schedule` (the tournament written into the host end and uploaded into a device slice the returned `Schedule` keeps by value), `pm_sweep` (every round over a `Schedule`, its `Angles` written by the pair kernel in the same call), `pm_functional`, `pm_identity`, `pm_schedule_len`, each length an always-on contract |
| `fb_diis` | `cpp-final:src/recipes/diis`'s bordered solve (`diis_solve_bridge.h`, `diis_solve.cu`), forked to `diis/kernels/`, and the SCF's DIIS history | One crate over its own library, `libfb_diis_kernels.so`, built by `CMakeLists.txt` here, so a DIIS kernel edit selects it and `fb-steps` alone: the raw `fb_diis_solve` (the bordered DIIS system solved by Gauss-Jordan in one block's shared memory, the unit selector at the newest column and a flag when a pivot falls below `1e-14`, refusing the C++ doc comment's bounds and null pointers) and its order `FB_DIIS_SOLVE_MAX_DIM` (65), `fb_ediis_solve` (new: the EDIIS coefficients, the model energy's exact minimum over the simplex by its `2^m − 1` faces in one block, and their blend into the CDIIS ones by the newest residual's Frobenius norm, the ends bitwise) and its `FB_EDIIS_SOLVE_MAX_HISTORY` (16), the ABI entries `fb_diis_abi_version` and `fb_diis_backend` with `FB_DIIS_ABI_VERSION`, the shared `fb_launch_status` (`FB_LAUNCH_SUCCESS`, `FB_LAUNCH_UNSUPPORTED`, `FB_LAUNCH_INVALID_ARGUMENT`), `fb_backend` (`FB_BACKEND_CUDA`, `FB_BACKEND_HIP`), `FB_DEVICE_ALIGNMENT` and `wwr_stream` re-exported, and `check_library()`; the safe `diis_solve` and `ediis_solve` on a `GpuResources` guard's stream, each length an always-on contract; and `fb_steps::ScfStep`'s DIIS: `Diis`, the host cursor over the held pairs, its `DiisTurn`, and `DiisRing`, the ring of a step's scratch whose `extrapolate` is one turn's step, with `[scf] accelerator = "ediis+cdiis"` its `EnergyRing`, the densities, energies and `tr(F_i D_j)` EDIIS solves over, and `Spins`, what a turn files there: an RHF D, or an ROHF build's spin densities and Fock matrices, the traces summed over the spins |
| `fb_integrals_host` | `cpp-final:src/integrals/shared/eval_boys.h`, its host half; otherwise nothing: the rebuild's own host builds | The host integrals, one module each, on one rayon pool, the one member that names rayon (`docs/programming_model.md`, "CPU workers"). `pool`: `HostPool`, the host integrals' rayon pool of a fixed size (`new(threads)`, `threads()`, `install(f)`), its threads named `host-integrals-<i>` and joined when it drops, which `fb-steps` starts in setup: this module starts the threads, the integral modules only submit tasks and never name it. `s_overlap`: `overlap(basis)`, and `overlap_into(basis, s)` into a caller's slice: the spherical AO overlap S, directly spherical by Hobson's theorem, negligible primitive pairs skipped, the lower triangle packed; `overlap_via_cartesian` (Obara-Saika and the sandwich). `t_kinetic`: `kinetic(basis)` and `kinetic_into(basis, t)`, the spherical AO kinetic energy T, the lower triangle packed; `kinetic_via_cartesian`. `v_potential_en`: `potential_en(basis, charges)` and `potential_en_into(basis, charges, v)`, the spherical nuclear attraction V over `point_charges(molecule)`, every nucleus summed into one Hermite table per primitive pair; `potential_en_via_cartesian`, `PointCharge`. `df_metric`: `metric(aux)` and `metric_into(aux, m)`, the spherical Coulomb metric (P\|Q) of a placed aux basis, directly in the solid harmonics, far shell pairs from one table of `1/R` derivatives per center pair, the lower triangle packed at `fb_core::primitives::lower_index`; `metric_via_cartesian`, the route through the Cartesian integrals, kept to check and time against. `s_overlap_gradient`, `t_kinetic_gradient`, `v_potential_en_gradient`, `df_metric_gradient`: `overlap_gradient(basis, m)`, `kinetic_gradient(basis, m)`, `potential_en_gradient(basis, charges, m)` (the nuclei's own motion included) and `metric_gradient(aux, m)`, each the integral's nuclear derivative contracted with a spherical `n × n` matrix's symmetric part into an `n_atom × 3` gradient, each shell pair carrying its own block of the matrix to its Cartesian functions, one task per atom. `df_metric_hessian`: `metric_hessian(aux, w)`, the metric's second derivative contracted with `w`'s symmetric part into a `3 n_atom × 3 n_atom` Hessian by translational invariance, and `metric_derivative_into(aux, out)`, M¹, the first derivative by P's centre uncontracted, three antisymmetric column-major `n_aux²` matrices, the cross terms' input. `s_overlap_hessian`, `t_kinetic_hessian`, `v_potential_en_hessian`: `overlap_hessian(basis, m)`, `kinetic_hessian(basis, m)` and `potential_en_hessian(basis, charges, m)` (the nuclei's own motion included), each the integral's second nuclear derivative contracted with a spherical matrix's symmetric part into a `3 n_atom × 3 n_atom` Hessian, S and T by translational invariance from their bra-bra blocks, V's nuclei's blocks from the basis centers' by translation. `one_electron_derivative`: `overlap_derivative_into(basis, atoms, out)`, `kinetic_derivative_into(basis, atoms, out)` and `potential_en_derivative_into(basis, charges, atoms, out)`, S^x, T^x and V^x (the nuclei's own motion included) for a run of atoms as `3 s` symmetric column-major `n_ao²` matrices in a caller's slice, the gradients' pair maths writing each pair's spherical block, one task per shell's columns, the CPHF's right-hand sides' input. `mu_dipole`, `mu_dipole_gradient`: `dipole_into(basis, origin, out)`, the dipole integrals `<μ| (r − O)_c |ν>` as three symmetric column-major `n_ao²` matrices in a caller's slice, and `dipole_gradient(basis, origin, m)`, their nuclear derivative contracted with a spherical matrix's symmetric part into `3 n_atom × 3`, both centers' derivatives taken, the IR intensities' input. The metric and V start from the crate-private `boys`, the Boys function `F_n(x)` to order 20, the C++ tree's `eval_boys` with its coefficients (`integrals/host/gen_boys_series.py` copies them from the kernels' `eval_boys_M.h`), over `libm`'s `erf`. One FMA guard at the crate root refuses an x86-64 build without the feature. Device-free; S, T and V held to PySCF through f, the metric to PySCF's `int2c2e` through i, the Boys function to quadrature at every order, the four gradients to a central difference of the integrals at 1e-7 hartree/bohr, the metric's Hessian to a five-point difference of its gradient at a bar derived from the gradient's rounding and M¹ contracted to the gradient at 1e-12, S^x, T^x and V^x contracted to their gradients at 1e-12, the dipole and its derivative to PySCF's `int1e_r` and `int1e_irp` at 1e-12 through f, the Hessians of S, T and V to a five-point difference of their gradients in cc-pVDZ and cc-pVTZ at a bar derived from the gradients' rounding and symmetric to 1e-13, each triangle, gradient and Hessian bitwise the same on one thread as on eight |
| `fb_integrals` | nothing as a crate: the rebuild's own method code (`docs/programming_model.md`, "The EriManager") | The integrals built on the GPUs, one module each, the next landing as a module of it. `df_eri`, the density-fitted ERI's method code, over `fb-core-gpu` and `fb-integrals-sys`; `fb-steps` holds the step. `conventional`, the conventional ERI's (`docs/conventional_eri.md`): `ConventionalManager` (`least_mem_per_gpu(dims, basis, ring, products, fp32)`; `new(dims, basis, ring, mem_per_gpu, (schwarz_threshold, fp32, whole), (with_x, sums), budget)`, with `fp32` each slab's fp32 copy, cast in the build and recast by a load, its resident rows at 12 bytes an element, the ERI buffer sized for the plan's widest product, through each slab into `sums` matrices, a `Result` refusing a limit under the least, `InvalidConfig` naming `[eri] mem_per_gpu`, its value and the least, and a shell past the kernels' momentum, `Unsupported` naming it; `build(dims, basis, held, streams, scratch)`, the slabs `Slab::G` and, with `with_x`, `Slab::X` by their scatter passes, each in packed rows on the host heap, each GPU's run of rows cut by the triangle's area into row batches through one ring of the step's streams the slabs share, its first batches of each slab resident within the limit, split between the slabs, the rest streamed, each pass's tasks screened by their pairs' bounds carried to the spherical functions; `n_pp`, `width`, `holds`, `batches`, `resident_rows`, `dropped(slab)`, each pass's dropped tasks and their bound; `build_jk(dims, basis, held, (densities, fp32), sums, times)`, `EriManager::build_jk`'s call, each sum `Σ j J + k K` as `G Dp(Σ j D) + X Dp(Σ (½ j + k) D)`: a closed shell's `J − K/2` through `G` alone, an open shell's spin terms `G Dp(Dt) ∓ ½ X Dp(Ds)`, J and K apart, the densities combined (a factor's D by gemm) and packed on gpu0, every slab weighed in one triangle pass, `y = G x_G + X x_X`, each batch's rectangle by gemv and its transpose left of the diagonal square and symv on it (gemm and symm for several vectors), each GPU's resident rectangles where they lie and the rest streamed through its ring, the vectors broadcast from gpu0 and the fragments reduced onto it, each product unpacked on gpu0; a sum weighing `X` on a manager without it `Unsupported` naming `X`, with `fp32` an fp32 pass over the copies, each batch an `f32` product folded into the fp64 fragment by the mixed axpy, held to `(γ_{n_pp + 2} + 2 γ'_{2 n_pp + n_gpus})` of each element's terms' magnitudes, `Unsupported` naming `[eri] fp32_copy` on a manager without them; with `whole`, for `[eri] write` or `load`, every slab charged whole on the host, nothing given back, and the build's resident rows downloaded into their places; `host(slab)`, a whole slab's packed rows, `g.npy`'s or `x.npy`'s bytes; `load(streams, read)`, each slab read into its host rows and each GPU's resident rows uploaded from them, so a pass gives the writer's J and K to the last bit, `conventional/files_tests.rs`) and `Slab` (`G`, `X`, `passes()`); the config key and the step are #2330's. `EriDims` (`count(basis, aux)`: the counts the manager is sized from, the orbital basis's (`n_ao`, `n_shell`, `n_prim`), its shell pairs' (`n_shell_pair`, `n_col`, the classes) and the aux basis's (`n_aux`, `n_aux_shell`, `n_aux_prim`, `aux_shells_of_l`); `fb-steps`' `Dims` holds it as `eri` and reads its `n_ao` from it; `ClassDim` with `sph()`, by `for_each_pair`, a walk that builds no array; `pair_columns(dims, basis, f)`, the spherical AO pair `(m, n)` and gather weight of each column of B, in that walk); the `EriManager`: `least_mem_per_gpu(dims, densities, ring)`, `new(dims, densities, ring, mem_per_gpu, (schwarz_threshold, fp32), least, budget)` (L on every GPU, the ERI buffer and its staging at least `least`, the `(device, pinned)` bytes a later call of the plan needs, `(0, 0)` for none, B's slab on the host heap, each GPU's ERI buffer, staging and resident rows of B within the limit, or with `mem_per_gpu` `None` the buffer within `DEFAULT_MEM_PER_GPU` and the rows the GPU's claimed remainder, taken by the first `build`, the build's scratch declared, the pair and aux batch widths picked, a width of one logged at `warn`), `build(dims, (basis, aux), metric, held, streams, scratch)` (L by the tree's Cholesky, B built over pair batches through each GPU's ring of `ssperi3` launches and blocked triangular fits, each GPU scattering into its own contiguous columns of B, a shell pair under the Schwarz threshold skipped and its columns zero, `dropped_pairs`, and `dropped_bound`, each dropped pair's screen bound times its spherical columns summed, at least the zeroed columns' 2-norms), and `build_jk(dims, basis, held, (&[Density], fp32), sums, times)`, a J/K pass from D, the occupied C, or a left factor L against a right factor R every such density of the pass shares, `D = L Rᵀ + R Lᵀ`, B half-transformed by R once a batch (`Density::Dense`, `Density::Occupied`, `Density::Shared`), as many densities in one pass as the ERI buffer holds beside them (`new`'s `densities`, each D with its J and K apart, the SCF's one or an open shell's two, at `jk_width`; more at the widest aux width that fits, `pass_width(dims, densities, sums, fp32)`; past one row's, `Unsupported` naming `[eri] mem_per_gpu`, which `jk_densities(dims, (factor, each), (densities, ring), mem_per_gpu, least, n_gpus)` asks of a plan, D or left factors of `factor` columns, each with `each` sums), leaving each `JkSum`'s weighted sum of their J and K (a closed shell's `J - K/2`), each density's J and K contracted straight into the sums on each GPU, one matrix a sum, each GPU's resident rows of B gathered where they lie and the rest through its ring of aux batches on the manager's own streams (the first pass after a build fills the resident rows, and gives back their pages of the host copy of B, the budget's decision, all of B when every GPU holds its whole share), the fragments reduced onto gpu0 by the collectives library (`fb_core_gpu::device::reduce`; through the host on logical GPUs sharing a device), under the manager's lock and every GPU's, which the reader declares, and, handed a `PassTimes` (`[scf] stage_sync`), each stage ended by a sync and timed (`broadcast`, `contract`, `reduce`); `gradient(dims, (basis, aux), held, scratch, coulomb, exchange, pairs, into)`, the gradient pass across every GPU, each GPU's resident rows read where they lie and the rest streamed from B's host copy, its terms summed over the GPUs on the host: at a Coulomb density D and exchange factors (`ExchangeFactor`, `(C, k, scale)`), pass one's u and occupied pairs, the fit against the manager's L, and pass two's Γ by gemms and `ssgeri3` per class, leaving in `GradientInto` the three-center term `Σ Γ d(mn|P)/dR` and the metric's weight W on the host, fused or Coulomb's and exchange's apart, its cells skipping the shell pairs the build's screen dropped, its aux batches whole aux shells the ERI buffer and its staging hold, never past `jk_width` (`gradient_width()`, the last pass's), its records, `Wᴷ`, d and accumulators in the caller's scratch (`gradient_scratch(dims, n_atom)`, the bytes its `mem_budget` declares on every GPU), `Unsupported` when no batch of one aux shell fits, which `gradient_fits(dims, aux, (densities, ring), mem_per_gpu, ks, n_gpus)` asks of a plan at the buffer `new` sizes, every shell pair kept; `derivatives_reach(dims)`, `Unsupported` for an orbital shell past f or an aux shell past i, which `gradient`, `hessian` and `jk_derivative` ask first and the derivative steps' `mem_budget` with them (the energy reaches g and l = 8, `tests/chain_device.rs`'s ZnH2 in cc-pVTZ against PySCF); `jk_derivative(dims, (basis, aux), held, scratch, (c, n_occ), m1, most, carry)`, J^(x) and K^(x) over the fit at `D = 2 C Cᵀ` for every nuclear coordinate, a run of at most `most` atoms at a time, the fit of d and the half-transformed pairs c once over B's rows, each run walking every aux atom's `ssxeri3` block with `M¹` (`m1`, on gpu0) for the metric's terms, each run's two `3 s n_ao²` stacks in the ERI buffer handed to `carry` on gpu0, its passes over B's rows across every GPU (each GPU's share, its resident rows where they lie, the partial sums added onto gpu0 on the host in GPU order; D, C and each run's G crossing from gpu0 through the host), the walk and the solves on gpu0, its records in the caller's `gradient_scratch` on gpu0; `jk_derivative_least(dims, aux, n_occ, atoms)`, the bytes a run of `atoms` atoms needs, which a plan hands `new` as `least`, and `jk_derivative_fits(dims, aux, mem_per_gpu, n_occ, n_gpus)`, the plan's question, `Unsupported` naming `[eri] mem_per_gpu` from the call when it is false; `hessian(dims, (basis, aux), held, scratch, (c, n_occ), pairs, into)`, the Hessian's explicit pass across every GPU, the gradient pass's second pass at `ssd2eri3`: at `D = 2 C Cᵀ` and the fitted pairs the gradient pass left on the host (`d = 2 Σ_i c_ii`), with no first pass and no fit, Γ built a batch of aux rows at a time and `Σ Γ d²(mn|P)/dR_x dR_y` left in `HessianInto`, `3 n_atom × 3 n_atom` on the host, fused or Coulomb's and exchange's apart, and on request the gradient's three-center term at the same Γ (`gradient`), its batches cut as the gradient pass's (`gradient_fits` at one factor of `n_occ` columns asks it of a plan), and with `HessianInto::cross` (`M¹` on gpu0) the cross terms across every GPU (each GPU over its share of the batches of occupied columns, one walk over the aux atoms a batch, against its own L, C and `M¹` crossing from gpu0 through the host, the Gram matrix and t summed onto gpu0), Coulomb's `g^xᵀ M⁻¹ g^y` and exchange's `−2 Σ_ij R^xᵀ_ij M⁻¹ R^y_ij` as Gram matrices of `L⁻¹ R^x`, a batch of atom blocks built by a walk over the aux atoms' `ssxeri3` blocks, every atom in one walk when the ERI buffer holds them, else two batches of slots, `Unsupported` naming `[eri] mem_per_gpu` when it holds no two; its records, D, d, accumulators and Gram blocks in the caller's scratch (`hessian_scratch(dims, n_atom)`); `hessian_least(dims, aux, n_occ, columns)`, the bytes of the cross terms at `columns` occupied columns a batch on any number of GPUs, which a plan hands `new` as `least`; `passes()`, the passes since B was last built; `n_aux`, `n_col`, `b` (the host copy, `None` once its resident rows are given back), `b32` (with `[eri] fp32_copy`, B's fp32 copy, each element B's cast on the GPU in the build, its rows resident where B's are at 12 bytes an element, `None` without the key or whenever `b` is; `build_jk` given `(densities, true)` runs an fp32 pass over it, its batch tenants `f32` at twice the fp64 pass's aux width (`pass_width(dims, densities, sums, fp32)`), each batch's J and K folded into the fp64 sums by `GpuResources::axpy`, `Unsupported` naming the key without it), `width`, `batches`, `jk_width`, `resident_rows` (each GPU's rows of B kept on it); `DEFAULT_MEM_PER_GPU`. The crate's own `clippy.toml` is `fb-steps`' list, since its code runs inside a step's `run`. Feature `test-support`: `DROP_THE_FIT_EVENT`, the negative control of the event before the fit, for `fb-steps`' tests alone. Its unit tests hold the pair batches' partition, the launch order's stack rank, and a pass's densities against its buffer; the device cases are `fb-steps`', the gradient pass's among them: `steps/tests/df_gradient_device.rs` holds it on a skew water against a central difference of `build_jk`'s energy and, at narrow batches and split, against the widest fused pass, over every row and half the rows resident against the streamed pass, and over two logical GPUs and two devices (tier 5) against one; `steps/tests/jk_derivative_device.rs` holds the derivative J/K on a skew water and a skew formaldehyde to PySCF's `df.hessian.rhf` (`steps/tests/data/jk_derivative_reference.py`, its manifest `jk_derivative.json` and `jk_derivative_*.npy`) at 1e-9, `½ tr(D (J^(x) − ½ K^(x)))` to the gradient pass at 1e-10 hartree/bohr, and one atom a run to every atom in one at 1e-11, and over two logical GPUs and two devices (tier 5), streamed, every row resident and at the narrowest, against one GPU at 1e-10 of the largest element; `steps/tests/jk_many_device.rs` holds a pass of six densities on a skew water against six passes of one, at the default limit, at the least `[eri] mem_per_gpu` that holds it, and over two logical GPUs, at 1e-11, and one density more refused, and the six as left factors against a shared right one against the same densities passed whole, then at their least limit and over two logical GPUs against the plain run, at 1e-11; `steps/tests/df_hessian_device.rs` holds the explicit pass on a skew water against a central difference of the gradient's three-center term at the same C and pairs at 1e-7 hartree/bohr², and at the narrowest batches, split, and over two logical GPUs against the widest fused pass on one at 1e-11 of its largest element; and the explicit part's Coulomb and exchange terms (the pass's three-center and cross terms and the host's `metric_hessian`) on a skew water and a skew formaldehyde against PySCF's `df.hessian.rhf._partial_hess_ejk` (`steps/tests/data/df_hessian_reference.py`, its manifest `df_hessian.json` and `df_hessian_*.npy`) at 1e-9 hartree/bohr², and the cross terms at one occupied column a batch against one walk at 1e-10, and the explicit pass and the cross terms over two and three logical GPUs and two devices (tier 5) against one at 1e-10 of each term's largest element |
| `fb_scf` | the C++ tree's `cpp-final:src/pipeline/scf` loop, its open-shell steps among them | The SCF's loop on the GPUs, under the `scf` step of `fb_steps`, which it knows nothing of (`docs/programming_model.md`, "The MainBus and its steps"): `Options` (the `[scf]` keys the loop reads and `[eri] fp32_copy`'s `fp32`), `Accelerator` (`Cdiis`, `EdiisCdiis`, deserialized from `[scf] accelerator`), `Algorithm` (`Diis`, `Gdm`, `DiisGdm`, `Trah`, `DiisTrah`, deserialized from `[scf] algorithm`, `minimises` and `trah`: GDM or the trust-region augmented Hessian over the orbital Hessian product after the guess's Roothaan step or after a DIIS phase, RHF and fp64 only), `DIIS_HISTORY_MAX` and `EDIIS_HISTORY_MAX` (the history's ceilings, `fb-diis`' solves'), `layout` into a `ScfLayout` (gpu0's device and pinned bytes at the dims and options, syevd's work buffer asked of a query; an `n²` or an open shell's EDIIS `2n²` past `i32` refused `Unsupported`, as is GDM or TRAH at an open shell), `Loop` (`carve` from the step's scratch at the layout, with S, H, X, C, ε, D and an open shell's published Fock matrix; `run` from a `Start`, `Density`, `Orbitals` or `Replay`, with the J/K pass as a function, its record into an `Outcome`, C, ε and D on gpu0 and the host; `load`, a loaded run's C, ε and Fock matrix uploaded and D rebuilt), `Outcome` (`energy`, `residual`, `iterations`, `converged`, `guess_rank`, `fp32_iterations`, `gdm_iterations`, `largest_rise`, `macro_iterations`, `jk_passes`, `follows` and `followed`, `follow_unconverged`, `meter`), `davidson_start` and `davidson_block` (the Davidson's start block over the orbital Hessian, the smallest gaps' unit vectors, at least three, and one all-pairs vector `(ε_a − ε_i)⁻¹` off them that no symmetry block misses, and the block's width, the stability check's and the follow's), `Follow` and `MAX_FOLLOWS` (`[scf] follow_instability`'s Davidson settings, `[stability]`'s and the product's pass width, in `Options`; at most three follows a run: the orbital Hessian's lowest eigenpairs at the converged orbitals by the Davidson, a negative one followed along its eigenvector by GDM's rotation and line search, then GDM to convergence; RHF only, its tenants in the layout only with it), `LoopMeter` and `StageTimes` (the loop's wall time, syncs and, with `[scf] stage_sync`, its stages), and the density routines the guess from orbitals shares: `closed_density`, and the open shell's `OpenSpans`, `Open` and `spin_densities`. Beside the loop, the closed shell's orbital Hessian and a Davidson over it: `OrbitalHessian` (M = A + B at C, borrowing C's blocks, the gaps `ε_a − ε_i` and the J/K weights; `apply`, M on a block of `n_vir × n_occ` columns by one J/K pass, given as a function, over their left factors `2 C_v U` against C_o, in buffers the caller lends; `two_electron`, any left factors' G against C_o; `weights`, a pass's J/K weights; `triplet_weights`, the triplet mode's, J's zero, the RHF → UHF Hessian `A + B` with no Coulomb term), which the Hessian's CPHF and the stability check both apply, and `DENOMINATOR_FLOOR` (the CPHF's pair floor, 1e-8, under which `(ε_a − ε_i)⁻¹` leaves a pair unscaled); `Davidson` (the block Davidson's tenants of a step's scratch, `new` in `mem_budget` and `run`, `carve` once a run) and `Eigensolver` (`solve`: the lowest k eigenpairs of a symmetric operator given as a function, preconditioned by a device diagonal, from unit vectors, the projected problem by cyclic Jacobi on the host, the Ritz vectors into the caller's buffer; `MaxIterationsExceeded` past its cap, `Numerical` when it stagnates). Its unit tests hold the cursor with and without EDIIS's dropped guess pair, GDM's backtracking factor, TRAH's predicted change and, on a card, its gradient against a finite difference of the energy along its rotation, and the Davidson's host Jacobi and its new block's orthonormality and drops; the loop's device cases are `fb-steps`' (`chain_device.rs`, `rohf_device.rs`, `ediis_device.rs`, `examples.rs`), the orbital Hessian's and the Davidson's `hessian_response_device.rs` and `stability_device.rs` |

One more crate holds no port:
`fb-doc-check` (`doc_check/`), the checks of the tree's text and package
graph, which its crate doc lists. There is no umbrella crate. The crate graph is the selection graph
([`testing.md`](docs/testing.md), "Selection: the workspace graph is the
selection graph"): `core/host` at the bottom, linking nothing, and
`core/gpu` on it and on `kernel_abi` and `recipes/sys`, its `flow` module
on its `budget` and `device`, and `budget` on `device`; `log`'s macros are
imported from `log` directly and `critical!` lives in `fb-core`. Above
`core`, `basis` (its `molecule` module, and that module's `atom`,
included) stands on `core/host`, and `io` on `basis` and `core/host`;
`recipes/sys` on `kernel_abi`, and `integrals/sys` and
`localization/sys` and `diis/gpu` on `kernel_abi`, `core/gpu` and `core/host`, and
`kernel_abi` on `core/host`; `stamps` on `basis` and `core/host`;
`tools/stamps` on `stamps`, `io`, `basis` and `core/host`; `integrals/host` on
`basis`, `core/host`, `libm` and rayon; `integrals/gpu` on `basis`, `core/gpu`,
`integrals/sys` and `core/host`; and `scf/gpu` on `core/gpu`, `core/host`,
`diis/gpu` and `integrals/gpu`.

Each module's doc comment has the full C++-to-Rust table. Some C++ has no
Rust counterpart, because the language already does what that code exists
to force:

- `NonCopyable`. A Rust type is move-only unless it opts in to `Clone`.
- The error policies (`error_policy`, `policy_map`, `policy_slot`,
  `gpu_check`, the C++ tree's `CreatePolicy` / `DestroyPolicy`) and wwr's
  `kit`. A C++ constructor cannot return a failure, so what it does with
  one is injected as a type parameter. A Rust constructor returns `Result`,
  and this tree's answer is fixed: a wrapper's constructor aborts on an
  `Err` (`check_or_abort`), and a `Drop` logs a failed destroy
  (`fb_core_gpu::device`'s, at `error`).
- The move constructors, `release()`, the moved-from state and the
  null-handle sentinel. A Rust move leaves nothing behind to drop, and a
  failed create yields an `Err`, not an empty handle.
- `device_handle_pool` and `kit::DeviceHandle`, the rung a buffer allocates
  from a stream-ordered pool through. A `Budget` allocates each buffer
  once, in `mem_budget` ([`memory.md`](docs/memory.md), "The budget").
- Dangling views. A view borrows the handle it came from.

- The `FBF_LOG_*` macros, and the rule that formatting goes only through
  them. `log`'s macros check the level before they format.
- `LocatedFormat` and the `err_*` helpers. A `#[track_caller]` factory
  captures its caller even with a format string, so
  `Err(Error::io(format!(...)))` does what `err_io(...)` does.
- `FBF_TRY`. It is `?`, which moves the error's origin through unchanged.

One thing goes the other way, where Rust asks for more than the C++ does:

- wwr's borrow-safe operations (`sync`, `record`, `launch`, ...) are free
  functions on a raw handle. A destroyed handle there is a use-after-free in
  the runtime, so the raw forms are `unsafe fn`, and each owner has methods
  that call them safely.

## Contracts

Preconditions are checked with the [`contracts`](https://crates.io/crates/contracts)
crate, and rustdoc shows each as its item's `§ Contracts` section. A
`#[debug_requires]` runs in debug builds only; a check soundness rests on
is always on, a `#[requires]` on the arguments, its condition written with
`fb_core`'s value checks so a tripped one prints its operands
(`#[requires(le!(count, data.len()), "count is within data")]`), and a
body `assert!` named in `# Panics` only for state the body produces, a
recomputation too long for an attribute, or a helper called once per operand,
naming it ([`testing.md`](docs/testing.md), "Contracts are part of the spec").

Outcomes of GPU calls are deliberately not contracts. A call that can fail
returns a status or a `Result`, and a failure is an expected result, not a
broken promise; a contract would turn it into a panic.

## Build and test

```bash
cmake --preset cuda                    # or hip; the backend has no default
cmake --build --preset cuda            # libwwr_capi_{runtime_api,blas,solver,ccl}.so and the kernel libraries
cargo test --workspace -- --include-ignored --test-threads=1  # debug, device cases (one at a time) and contract tests
cargo test --workspace --release       # the debug contracts' tests are skipped
cargo test -p fb-core-gpu              # one crate
```

`Cargo.lock` is tracked, as the repository's `uv.lock` is: it is the one
place the crates' versions are written down, and every cargo call of the
gates and the commit hook passes `--locked`, so a manifest edit that leaves
the lock behind fails there instead of resolving whatever crates.io serves
that day ([`testing.md`](docs/testing.md), "What runs when"). After
changing a requirement in a `Cargo.toml`, run any cargo command without
`--locked` (`cargo metadata` is the quickest) and commit the lock with it.
A `[workspace.dependencies]` requirement is a plain caret one; the lock,
not an `=` pin, holds the exact version. A git dependency (rustflow) is the
exception: it is pinned there alone by its full commit `rev`, and a
prototype under `experimental/` names the same one
([`testing.md`](docs/testing.md), "What runs when").

A device case is `#[ignore = "tier 4: needs a GPU"]`, so a plain `cargo
test` lists it as ignored, and `-- --include-ignored` runs it; `#[ignore]`
means nothing else here ([`testing.md`](docs/testing.md), "Selecting GPU
tiers in cargo"). Run by hand, device cases take `--test-threads=1` as the
gates pass it: a case may assume it has the card to itself
([`testing.md`](docs/testing.md), "Running on a card: the process model").
The push gate runs it for the crates a diff affects, on the
card it holds, and prints every case that did not run.

Tier 3, everything that needs neither card nor library, builds with no
CMake step at all. Its crates are not listed by hand: `devtools/test.py
link-free`, from the repository root, finds them in the graph and runs
them (below).

`CMakeLists.txt` is the tree's only CMake project: it configures `deps/WarpWraps` alone (its
tests, examples and install rules off, its collectives on) and builds
`wwr.capi.runtime_api`, `wwr.capi.blas`, `wwr.capi.solver` and
`wwr.capi.ccl`, which needs NCCL on CUDA and RCCL on HIP to configure,
so building what the crates link configures nothing of the C++ tree. Its
presets are `cuda` and `hip`, into `build-cuda/` and `build-hip/` at the root,
with WarpWraps' sm_80 floor checked. It also builds the kernel shared
objects, one per module from sources forked into the workspace (nothing of the
C++ tree is compiled or included): `libfb_recipes_kernels.so`, from
`recipes/kernels/` and the trimmed device headers in `device_headers/`, at
`<build>/recipes/kernels`, with its own device link and the shared vendor
runtime, `libfb_integrals_kernels.so`, from `integrals/kernels/`, at
`<build>/integrals/kernels`, which links the first, and
`libfb_localization_kernels.so`, from `localization/kernels/`, at
`<build>/localization/kernels`, and `libfb_diis_kernels.so`, from
`diis/kernels/`, at `<build>/diis/kernels`. The crate that declares its
`links` key (its `-sys` crate, or `fb-diis`) has a `build.rs` that includes `kernel_lib.rs`, which links
it from the same `<build>` `capi_dir.rs` chose, and hands the crate that
build's backend from its `CMakeCache.txt` for the load check. After editing a kernel
library's C header, run `devtools/rust-bindings.py` (stdlib Python, no
bindgen: it reads the header's small plain-C grammar as text, as WarpWraps'
C ABI generator does) and commit the bindings; `fb-device-check` fails
until then. `devtools/cross-backend-check.sh` compiles this project for the
other backend too. `capi_dir.rs`, which each linking crate's `build.rs`
includes, finds `libwwr_capi_runtime_api.so` under
`<build>/deps/WarpWraps/src/capi`, where `<build>` is whichever of the two
holds it. With both built it refuses to choose: set `FB_RUST_BUILD_DIR` to
one, which also takes any other CMake build directory. `devtools/doctor.sh` reports which are
built. Only the `runtime_api`, `blas`, `solver` and `ccl` surfaces of
`wwr-sys` are linked: `blas`, `solver` and `ccl` are asked for by
`fb-core-gpu` (each GPU's BLAS and dense-solver handles, and the
collectives between the run's GPUs), and a workspace build unifies
features, so every crate linking `wwr-sys` in it links against
`libwwr_capi_blas.so`, `libwwr_capi_solver.so` and `libwwr_capi_ccl.so`
(only a binary that calls one keeps it under `NEEDED`).

The GPU tests (the ignored ones) use device 0 and need room on it for a
context; a tier-5 case (`tier 5: needs two GPUs`, named `tier5_*`) uses
devices 0 and 1, or every device it sees, and the gates run it only where
wwr sees two (`docs/testing.md`, "Selecting GPU tiers in cargo"). A run
over two or more distinct devices makes a clique of the collectives
library (NCCL on CUDA, RCCL on HIP), which reduces the J/K sums' fragments
onto gpu0; a run on one GPU makes none and calls nothing of it. A
collective between two cards with no peer path the library will take, as
PCIe through a host bridge, goes through shared memory, a `/dev/shm`
segment of tens of MiB per pair; docker's default 64 MiB is too small,
and the clique's first collective fails with `WWR_CCL_RESULT_SYSTEM_ERROR`,
which the error names `/dev/shm` beside.
The devcontainers and `docker/compose.yaml` start the container with
`--shm-size=1g`, which a container made before that carries only after
`devtools/devcontainer.sh rebuild` on the host; `devtools/doctor.sh` warns
when more than one card is visible and `/dev/shm` is under 512 MiB.
Until the rebuild, `NCCL_P2P_LEVEL=SYS` is the stopgap: it lets NCCL take
the peer path over the bridge, overriding its own judgment of the
topology for every run, so it is not the fix. The host-only
tests (the fake handle kind, error codes and contracts) need no GPU, and
`fb-core`, `fb-basis`, `fb-io`, `fb-doc-check`, `fb-kernel-abi`,
`fb-device-check`, `fb-stamps`, `fb-tools-stamps` and
`fb-integrals-host` do not link the library at all: they build and pass
with it missing.
Only `fb-recipes-sys`, `fb-integrals-sys`, `fb-localization-sys`, `fb-diis`,
`fb-core-gpu`, `fb-integrals`, `fb-scf` and `fb-steps` always
link (`fb-doc-check`'s `doc_lists.rs` holds these two lists to the package
graph). Use a separate `CARGO_TARGET_DIR` per backend: each `build.rs`
bakes the library's path into the rpath.

The chain runs from a config through the `free-breakfast` binary,
`fb-steps`' own: setup, budget mode and execute mode, the SCF's energy and
its loop's times printed, and the run's record and each step's files
written into the config's `output`, a fresh directory (default
`fbf_output` beside the config; an `output` that exists is refused at
setup). A step writes its files at its own end, and a later run whose
`input` is that directory loads them in place of the step's work with
`load = true` in the step's table (`docs/step_files.md`).
`steps/tests/write_device.rs` reads the record back and loads the SCF
through a chain of runs, and `steps/tests/examples.rs` runs every
`examples/` config through the binary, in a copy of `examples/`:

```bash
cargo run -p fb-steps --release --bin free-breakfast -- examples/rhf.toml
cargo run -p fb-steps --release --bin free-breakfast -- steps/examples/gly10.toml
cargo run -p fb-steps --bin free-breakfast -- steps/examples/gly10.toml --budget-only
```

The command line is the config and `--budget-only`, which prints the
budget table and writes nothing, and nothing else: every option of a run,
its output directory among them, is a key of its config. Two logical GPUs
on device 0 with 512 MiB each for the ERI buffer and resident rows of B are `[resources] devices = [0, 0]` and
`[eri] mem_per_gpu = 536870912` (bytes); the executor's width is
`[resources] host_task_threads`, and the SCF's turn timed by stage `[scf]
stage_sync = true` (`examples/resources.toml` sets each), which prints
`scf: the turn by stage` and writes `scf_stages` to `timing.json`.

`steps/tests/chain_device.rs` holds the chain to the v0.0.2 prototype's recorded DF-RHF
energies (water, benzene, ethylene), at forced batches and rings of one, on
two logical GPUs, on one worker and on eight, through a replay, and water's
B to PySCF's (`steps/tests/data/b_reference.py`).
`steps/tests/recorded_device.rs` holds the steps to the old Rust path's
results, recorded once on an RTX 3080 and committed with their provenance
(`steps/tests/data/old_path.json`, water's S, H and metric as
`old_path_h2o_*.npy`), so `fb-steps` names no old-layer crate. Their writer,
the old `pipeline/scf`'s `tests/steps_reference.rs`, went with that crate
(#1873): `old_path.json` names it and the revision it ran at, and nothing
rewrites them now.

The logger is process-global, so `core/host/tests/log.rs` is a
binary of its own too,
and its in-process checks are one test. Its abort and exit cases re-run
that binary as a child and read the child's stdout: what they check (the
critical line flushed before `abort`, the buffered tail flushed at exit) is
what survives the process ending.

The mmd wrappers' refusals and the library's load check are
`integrals/sys/tests/mmd.rs`. S, T and V have no kernel here: the host
crates form them, and the forked overlap, kinetic and nuclear-attraction
launchers left with their tests, as the metric's, the spherical-aux packed
three-center one's and the undressed bound's did (#2027). The steps' calls
are
`integrals/sys/tests/{records_and_gather,record_bound,three_center_spherical}.rs`.
The FelizJueves units in
`integrals/kernels/` are emitted, not written: after bumping
`deps/FelizJueves`, a bare run of each generator with a default writes
exactly what this library carries there, and nothing else
([`gpu_layer.md`](docs/gpu_layer.md), "Build"):

```bash
# from the repository root
export OMP_NUM_THREADS=8
tools/emit/one_electron_kernels.py        # shared/, the Boys routine
tools/emit/coulomb_kernels.py             # shared/ again, the same text
tools/emit/exchange_kernels.py            # mmd/kernels/record_bound/
tools/emit/packed_three_center_kernels.py # eri/density_fitting/three_center/spherical/kernels/
tools/emit/df_gradient_kernels.py         # eri/density_fitting/gradient/kernels/
tools/emit/conventional_kernels.py        # eri/conventional/kernels/
```

`tests/pytest/test_emit_defaults.py`, a slow case, runs them in a scratch
tree and compares what they write with every emitted unit here.

`fb-doc-check`'s checks are listed in one place, its crate doc
(`doc_check/src/lib.rs`), a line per test file, and each rule they hold is
a row of [`rules.md`](docs/rules.md) naming its test. Its crate links
nothing, so `cargo test -p fb-doc-check` needs neither card nor library.

Tests run in parallel, so a capture test must not use global capture mode.
A global capture forbids other threads' unsafe calls, and on the 3080 it
made a neighbouring pool's create abort or its destroy segfault.

Each tier has one gate ([`testing.md`](docs/testing.md), "Gates"). CI's
`link-free` job, `devtools/test.py link-free`, runs tiers 1 to 3 on every
PR: `cargo test` over every member whose graph declares no `links` (found
from `cargo tree`, so a new link-free crate is gated without being named),
then `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps` over the same
members, in `target/link-free`. One feature set serves: no member links a
library only through a default feature. CI's `lint` job runs
`devtools/test.py cargo-lint`, `cargo fmt --check` and clippy with
warnings denied, over the link-free members; a commit touching the
workspace mirrors its `cargo fmt --check`. Tier 4 is the push gate,
`devtools/test.py push`, for a push that touches the workspace
(`devtools/test.py`'s `WORKSPACE_PATHS`), over the crates it affects that
link (above): `cargo clippy --all-targets -- -D warnings` over them in
`target/<backend>`, the one gate of the workspace lints on those crates,
then their rustdoc, then their tests on a card. `devtools/test.py pr` is
the same tier 4 by hand, over the uncommitted tree; no gate requires it.

Every gate builds with the image's pinned stable toolchain (`RUST_VERSION`).
The same toolchain carries `cargo llvm-cov` and `cargo mutants` for the
coverage run and the mutants round. The image also carries the pinned
nightly toolchain, `$FB_RUST_NIGHTLY`, for the two things stable cannot do:
`cargo +$FB_RUST_NIGHTLY miri test` and `-Zsanitizer=address`. It is never
the default, and no gate uses it ([`docker/README.md`](docker/README.md),
"Rust").

## Design

`docs/` holds the design. [`design.md`](docs/design.md) is the questions a
feature's design answers and where each answer lands; the six beside it
hold the mechanics: the [programming model](docs/programming_model.md),
[memory](docs/memory.md), the [GPU layer](docs/gpu_layer.md),
[testing](docs/testing.md), [diagnostics](docs/diagnostics.md) and
[documentation](docs/documentation.md).
The programming model and memory are also rendered as pages on the Pages
site, under `/design/` beside the API at `/api/`
([`documentation.md`](docs/documentation.md), "Publishing"); the `.md` is
the source, and nothing rendered is tracked.
[`rules.md`](docs/rules.md) is the register of the rules they state, each
with what checks it. **A new rule is added to the register in the PR that
states it, with its check or an *unenforced* entry.**
They describe the finished shape. A module ported from `cpp-final` forks
its device code with it, and the fork is the workspace's alone
([`design.md`](docs/design.md), "Porting a module").

## Tests

The workspace's cargo tests, tiered by what they need (no library, the
library, a card), and the Python suite under `tests/pytest/`. The gates are
CI (lint, tiers 1 to 3 and the fast pytest tier) and `devtools/test.py
push` (what `git push` runs: tier 4, on a card);
[`testing.md`](docs/testing.md) is which check lives where, how they
select, how to read a run, and what the nightly adds.

```sh
pytest -m "not slow" -n auto -rs   # the iteration loop
pytest -n auto -rs                 # everything, as the nightly runs it
```

**Always pass `-rs` and read the skip list** — a green run on a laptop mostly
means the GPU cases skipped.

## Containers

The image is built by `docker/build.sh`, and `.devcontainer/`, driven by
`devtools/devcontainer.sh`, is the container over it: one per worktree. Use
**`rebuild`**, not `up`, after editing a `Dockerfile` or `devcontainer.json`:
`up` reuses the running container and applies none of the change. See
[`docker/README.md`](docker/README.md) and
[`.devcontainer/README.md`](.devcontainer/README.md).

## Basis sets and SAD stamps are build input

`data/basis/*.json` is Basis Set Exchange JSON downloaded by
`tools/basis/bse_download.py` and **compiled into the binary**: `fb_io::basis`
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
set, written by `tools/stamps` (`free-breakfast-sad-stamps`) and compiled in
by `fb_io::sad`. **Changing `data/basis/` or the atomic SCF means regenerating
`data/sad/`** — `fb-stamps`' bitwise check of the stamps fails until you do, and each 3d
element costs minutes in cc-pVDZ/TZ. Commands in
[`data/sad/README.md`](data/sad/README.md).

## Tooling

Everything project-specific lives in **`devtools/config.sh`**: the project
name, which devcontainer variant, worker counts, CPU bounds, marker
expressions, the doctor lists. Edit that file, not the scripts. `doctor.sh`
reports what is degraded, `devcontainer.sh` and `worktree.sh` drive the
containers and worktrees, and `test.py` is the gates.

Formatting is checked, never applied: `devtools/format.sh --check`
runs in CI's `lint` job, and at commit as its mirror, and `devtools/format.sh` fixes the
drift. Rust is `cargo fmt` and `cargo clippy` (`devtools/test.py cargo-lint`);
`docs/style.md` is the style of the kernel sources and the Python.

## Building the C++ tree

The C++ tree under `src/` is retired in favour of the workspace above. Its
last state is the tag **`cpp-final`**, which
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

`CLAUDE.md` is the fuller picture: which duplications are load-bearing, what
verifies what, and how to read a test run.
