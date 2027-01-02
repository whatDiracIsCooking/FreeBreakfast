# CLAUDE.md

## What this is

free-breakfast is a GPU-first quantum-chemistry codebase in Rust, targeting
**either CUDA or HIP** from one source tree. The repository root is the Cargo
workspace (`README.md` is the front page, `docs/crates.md` indexes every
crate, what it is and why it is one, its rows in `docs/crates/`, `docs/build.md` how it is built by hand, "Working on
the crates" below how it is worked on, `docs/` the design; `docs/design.md`
indexes the design docs, and `docs/step.md` is the step's home: what a
step is and how one is written); `tests/pytest/`, `tools/` and `devtools/` are a
Python tooling layer around it, not a shippable package. `examples/` holds
one config per calculation for the `fbf` binary, each run through
it by `fb-steps`' tests: `rhf.toml` and `qd_nevpt2_dw_nac.toml` on the push
gate, the rest in the nightly (`docs/testing.md`, "Levels: how much of the
DAG a test covers").

It is the rebuild of a C++23 named-module tree, which is retired: that tree
lives on at the git tag `cpp-final` (cut at 0284a648), and every citation of
it is spelled as git spells a path at that tag, `cpp-final:src/core/log`. `docs/build.md`,
"Building the C++ tree", is how to build it; no gate does.
`experimental/` holds prototypes, each built by hand.

## Working on the crates

**The `rust` agent** (`.claude/agents/rust.md`) is this
section at length: what to read for which task, the design questions, the
checks to run and what to report. Delegate work on the crates to it.
`doc_check/tests/section_citations.rs` checks its section citations, and
this file's, so a renamed heading breaks them.

**Follow the docs over the surrounding code.** Where a neighbour breaks a
rule below, fix the counter-example (or file an issue) rather than copy it.

**Which check is which** (`docs/testing.md`, "Contracts are part of the spec"):

- A caller's precondition that only correctness rests on (a basis has shells,
  `la <= lb`) is a `#[debug_requires]`. rustdoc
  renders it as the item's `§ Contracts` section, so never restate it in the
  doc comment; `fb-doc-check` fails a restatement.
- A check that memory safety rests on (the length an `unsafe` call trusts,
  an `n²` that must fit a 32-bit index) is always on: a `#[requires]` on
  the arguments, rendered in `§ Contracts` and not repeated under
  `# Panics`. Write its condition with `fb_core`'s value checks,
  `le!`, `lt!`, `eq!` and `fits_i32!` (`>=` is `le!(b, a)`), so the panic
  hook prints the operands' values:
  `#[requires(le!(count, data.len()), "count is within data")]`. A
  recomputed product is checked, `fits_i32!(n.checked_mul(n))`. A check is
  a whole `&&` term of the condition, never negated, under `||` or used
  anywhere else. An `assert!` named in `# Panics` is left only for state
  the body produces partway through, a recomputation over about 70
  characters or needing a loop, and a private helper called once per
  operand whose message names it (the BLAS `check_*` helpers); a private
  body a public function hands its work to is no helper, and its checks
  on the arguments are that function's contracts. clippy's
  `missing_panics_doc` is on, and
  `fb-doc-check` fails a leading precondition that should be a
  `#[requires]`, whatever its message: an `assert!`, an `assert_eq!` or
  `assert_ne!`, or an `if … { panic!() }` guard. Beside an `unsafe` block, a `#[debug_requires]` on an
  integer or a `.len()` is always on or carries a `// RELEASE:` comment
  saying what holds it in release (`doc_check/tests/unsafe_contracts.rs`).
- The outcome of a GPU call that can fail is a status or a `Result`, never
  a contract or a panic.
- `debug_assert!` is only for an invariant no caller can break, with an
  `// INVARIANT:` comment above it saying why.
- A postcondition or an invariant (`docs/testing.md`, "Postconditions and
  invariants") is a `#[debug_ensures]` or `#[debug_invariant]`, owed where
  something relies on a promise about host-side state and checking it is
  much cheaper than computing it, never dearer than the function's own
  order; never on a device result. No `#[ensures]`, `#[invariant]` or
  `test_*` contract is written: a `test_*` one fires only in its own
  crate's unit tests (`doc_check/tests/test_contracts.rs`).
- A `should_panic` trip case is kept only as a rule's check, named by its
  row in the register (`docs/testing.md`, "Trip cases"). A missing
  check is a type, else a contract, else a property test, else an example
  test.

**`unsafe`** lives only in the crates and modules `docs/programming_model.md`
("Capabilities are enforced by lints") lists; every other crate root
forbids it, and in a crate with a listed module every other top-level
module does. Each block holds one operation under a `// SAFETY:` comment
(clippy's `undocumented_unsafe_blocks`, `multiple_unsafe_ops_per_block`).

**A crate boundary needs a reason** (`docs/testing.md`, "Selection: the
workspace graph is the selection graph"): a different link footprint
(link-free against linking, or a `links` key), a different `unsafe`
status, or a clearly different set of dependents; a test-only member with
no dependents may instead be selected by different paths. Otherwise the
code is a module of the crate beside it
(`doc_check/tests/workspace_graph.rs` holds each member's reason).

**`core/` is self-contained** (`docs/design.md`, "What it depends on, and
what depends on it"): no workspace member under `core/` depends, by a
normal, build or dev edge, on a member outside it; `wwr-sys` and the
crates.io crates are no members and not its subject
(`doc_check/tests/core_self_contained.rs`).

**Use the safe wrappers, not `wwr-sys`:** copies through
`fb_core_gpu::device::Stream`'s `upload`, `download` and `copy_device`, a device
zero through `Stream::zero`, BLAS and the dense solver through
`fb_core_gpu::device::GpuResources` (`gemm`, `syevd`, …), the recipes
through `fb-recipes`' functions over that guard (`trsm`, `cholesky`,
`inverse_sqrt`, …), a kernel launch through its binding crate's safe API,
and device memory through `fb_core_gpu::budget`'s buffers. The BLAS mode
constants are `fb_core_gpu::device`'s (`OP_N`, `LEFT`, `LOWER`, …), a
packed triangle's index and length `fb_core::primitives`' `lower_index`
and `triangle_len`, a test's seeded stream and comparer
`fb_core::testing`'s `Seeded` and `max_abs_diff`, and a stencil's weights
`fb_core::stencil`'s (`doc_check/tests/absorbed_copies.rs`).

**A new rule joins the register.** `docs/rules.md` and its area files
under `docs/rules/` list every rule these docs state and what checks it; a
rule added to a doc gets a row in its area's file with its check, or
`**unenforced**` if nothing can yet (`docs/rules.md`, "The areas"). `fb-doc-check` fails a
row that names a check that does not exist. A PR that builds a feature whose
row is `**unenforced** (not built: ...)` ships that row's check and flips it
(`docs/rules.md`, "Enforced at birth").

**Gates:** the push gate's tier 4 (`devtools/test.py push`: the tests of
the affected crates that link, on a card), and CI's `lint` (`cargo-lint`:
`cargo fmt --check`, clippy `-D warnings` and `cargo check --lib --bins` on
every member) and `link-free`
(tiers 1 to 3, and `cargo doc -D warnings` on every member), the crates
that link linted and documented under `FB_RUST_DOC_ONLY=1`, with no
library built. The commit hook mirrors
`cargo fmt --check` alone. `devtools/test.py pr` is the same tier 4 by
hand, over the uncommitted tree.

## Setup

```bash
git submodule update --init --recursive   # REQUIRED -- nothing configures without it
uv sync                                   # creates .venv from uv.lock
pre-commit install                        # commit-time lint + pre-push gate
devtools/devcontainer.sh rebuild          # the Rust and GPU toolchains live in here
```

A fresh single-GPU cloud VM (1× A100/H100/A10) is set up by
`devtools/vm.sh up <vm>` from the workstation host instead, which runs
`devtools/gpu-vm-setup.sh` there (`devtools/vm.sh down <vm>` before
terminating); `docs/gpu-vm.md` has the walkthrough. CUDA
only, one card, sm_80 and up.

`uv` is the only assumed host tool. **`uv.lock` is tracked, and it is the only
place Python dependency versions are written down:** `pyproject.toml` says what
is wanted, the lock says which exact versions satisfy it, and
`Dockerfile.base`'s `uv sync --frozen` installs that same lock — so the
container and the host cannot drift. After editing `pyproject.toml`, run
`uv lock` and commit the result. Do not hand-install with `uv pip install`.
`Cargo.lock` is tracked the same way: every cargo call of the gates and
`cargo-lint` passes `--locked`, so a `Cargo.toml` edit committed without its
lock fails them (`docs/build.md`, "Build and test").

`devtools/doctor.sh` reports what is degraded. Run it first when something
behaves oddly — **and run it on both sides**, because this repo has a host half
and a container half and doctor is what tells you which one you are on. On a
bare host, a warning per missing toolchain tool (cmake, ninja, clang, nvcc,
…) is the expected healthy state, not a broken machine.

On the host it also answers a question no test run can: its `gpu kernel
modules` section asks whether each vendor's **DKMS** module is built for the
kernel the *next reboot* will pick, not just the running one. Both drivers here
are out-of-tree, a failed per-kernel rebuild is silent, and the card is lost at
the reboot rather than at the upgrade — so a warning there means *do not reboot
until it is fixed*. It is the host-side half of the GPU plumbing; the
container-side half is the `--device=` lines in `.devcontainer/*/`, which
pin `/dev/nvidia0` there and every further card through
`devtools/devcontainer.sh` at `up`/`rebuild` (the json cannot list cards a
host may not have). Doctor's `gpu devices` section names any card a container
does not pin (on the host, from `docker inspect`) or can no longer open
(inside it).

Doctor resolves the tools it reports through `VENV_PATHS`, not `PATH` — the
cmakelang pair lives in `.venv/bin` on the host and `/opt/venv/bin` in the
image, and a bare `command -v` called them missing on the host while passing in
the container.

## The dependency worlds

They are wired differently and the difference matters.

| World | Where | How it arrives |
| --- | --- | --- |
| **WarpWraps** | `deps/WarpWraps` | git submodule; `CMakeLists.txt` builds its C ABI libraries, and `wwr-sys` is its crate |
| **Crates** | `Cargo.lock` | crates.io, and rustflow by git `rev` |
| **Python** | `.venv` / `/opt/venv` | `uv sync --frozen` from `uv.lock` |

And `deps/FelizJueves`, a submodule that is **not built**: it is the Python
generator the `tools/emit/*_kernels.py` scripts run, all of them through
`devtools/emit-kernels.py`, into a generation cache every worktree shares
(`docs/build.md`, "Build and test"). The CMake configure calls that driver
with `--verify`, so it needs Python 3.12 and the submodule, and compiles
the units from the cache entry: none is a file of the checkout, and
`integrals/kernels/emitted.sha256`, the committed manifest of their hashes,
is what they are held to. After bumping the submodule or editing an emit
script, run `devtools/emit-kernels.py --update-manifest` and commit the
manifest; `devtools/kernel-diff.sh origin/main` prints what changed in the
units, which the PR's diff does not show. The compile takes its `include/`
besides: the
vendor-neutral `felizjueves/runtime.h` every generated kernel includes, with
`FJ_WAVEFRONT` mirrored from `WWR_WARP_SIZE`.

**WarpWraps is the GPU API layer, and this project does not duplicate it.**
The crates reach the GPU through `wwr-sys`, its C ABI, and the kernel
libraries the CMake project builds; `docs/gpu_layer.md` is how.

`CMakeLists.txt` adds wwr with `add_subdirectory` and sets
`WWR_BUILD_TESTS`, `WWR_BUILD_EXAMPLES` and `WWR_INSTALL` **OFF** explicitly,
so this does not depend on a nested-build default staying put. wwr's suites are
wwr's CI's job, not this tree's.

## The backend switch

`FREE_BREAKFAST_GPU_BACKEND` is `CUDA` or `HIP`, and a build of
`CMakeLists.txt` is exactly one of them. It has **no default**: it decides
whether the CUDA language is enabled at all, so a silent one would quietly
require a CUDA toolkit on a HIP-only host, or ROCm on a CUDA-only one. The
presets `cuda` and `hip` carry it, into `build-cuda` and `build-hip`.

`CMakeLists.txt` mirrors it onto `WWR_GPU_BACKEND` before wwr is added.
**Do not set any `WWR_*` variable anywhere else.** A tree built CUDA against a
HIP wwr fails deep inside wwr's own sources with nothing naming the mismatch.

**The architecture floor is sm_80, and it is WarpWraps' floor, not the
toolkit's.** wwr wraps bf16 tensor-core WMMA (Ampere), so it rejects a sub-80
`CMAKE_CUDA_ARCHITECTURES` at configure. CUDA 13's own nvcc floor is lower
(`compute_75`) but never binds. `CMakeLists.txt` checks it too, so the
error names this project. Keep `CUDA_ARCH` in `docker/Dockerfile.cuda` at 80+.

## Sanitizers

The crates' sanitizers run weekly, in `devtools/test.py weekly` on a
systemd timer (`docs/testing.md`, "The weekly run"), after the heavy cases,
the device cases over 300 s that the nightly leaves to it (`docs/testing.md`,
"Heavy cases"): compute-sanitizer memcheck
over tier 4 but `fb-steps`, ASan and LSan over tier 4 on the pinned
nightly, the property tests at `PROPTEST_CASES=100000`, Miri over the
link-free crates it can finish, every PySCF generator rerun, whatever the
nightly's store of their passes holds (`docs/testing.md`, "The generator
reruns"), and the mutant round. CUDA only; each
sanitizer leg proves itself on a planted case first. The C++ tree's runs
are at the `cpp-final` tag.

## Basis sets are build input, not installed data

`data/basis/*.json` is BSE JSON downloaded by `tools/basis/bse_download.py` and
**compiled into the binary**: `fb_io::basis` `include_str!`s each file into its
table, and `resolve_basis("sto-3g")` parses it out of the binary. This tree
installs nothing of its own, so the alternative — a runtime data directory —
would mean inventing an install rule and a search path that can work on one
machine and not the next. `data/aux_basis/` is the fitting sets, the same way,
in a table of their own.

`resolve_basis` takes a **name or a path**, name first, so a basis the build
does not carry is still read from disk with no rebuild. That escape hatch is
what keeps baking from being a restriction, and a name must not be joined to
the config file's directory: only the config parser knows which of the two it
has, via `is_builtin_basis`.

**Only spherical sets can be carried.** `fb_io::basis` rejects
`gto_cartesian` at any l by design, and `parse_basis` walks the whole
document, so one Cartesian shell anywhere makes the entire file unreadable.
The Pople sets' d shells are Cartesian (6-31G's from K up, 6-31G*,
6-31G**, 6-31+G* and 6-31++G*'s from Li, 6-311+G* and 6-311++G**'s on
Na–Ar), so all seven are carried relabelled spherical (5D) by
`tools/basis/cartesian_to_spherical.py` — different bases from BSE's 6D ones,
by decision. Check the harmonic types before adding a set; `data/basis/README.md`
has the detail and the regeneration commands.

**So are the SAD stamps.** `data/sad/<basis>/<Z>.npy` is every element's atomic
density in every carried set, written by `tools/stamps`
(`fbf-sad-stamps`) and compiled in by `fb_io::sad` the same way.
Each 3d element's SCF takes minutes in cc-pVDZ/TZ. The guess takes a stamp
only for a basis resolved by name from the compiled-in table; a path-read
basis computes every element, even if its document claims a carried name.
**Changing `data/basis/` or the atomic SCF means regenerating `data/sad/`**;
`fb-stamps`' `baked_matches_computed_for_hco` (1e-9, the SCF's own
stopping tolerance, on every architecture) fails until you do. The
commands are in `data/sad/README.md`. `fb-stamps` is every per-element
thing derived from an orbital basis: the atomic SCF behind these stamps,
and the acCD aux shells (`fb_stamps::accd`, the port of the retired
Python `tools/atomic_cd`, whose `data/aux_basis/*-acCD-6-6.json` sets
`tools/stamps`' `fbf-accd` writes).

## The two languages, and what verifies which

| | Rust | Python |
|---|---|---|
| Source | the workspace (its crates, kernels and CMake project, `devtools/test.py`'s `WORKSPACE_PATHS`) | `tests/pytest/`, `devtools/hooks/*.py`, `tools/` |
| Tests | each crate's `cargo test` cases, device ones `#[ignore = "tier 4: needs a GPU"]` (`docs/testing.md`) | `tests/pytest/`, run by pytest |
| Driver | `devtools/test.py push` (tier 4) / `link-free` (tiers 1 to 3) / `nightly`, `pr` by hand | `pytest`, `devtools/test.py nightly` |
| Lint | `devtools/test.py cargo-lint` (CI, every member; the commit hook mirrors its `cargo fmt --check`) | `ruff check`, `ruff format --check` (CI; mirrored by the commit hook) |
| Gated by | CI's `lint` and `link-free`; `test.py push`'s tier 4 on a card | CI's `lint` and `test` |

**The C++ tree is not on main** (#2074). It lives on at the `cpp-final` tag,
and that tag's own `devtools/test.py pr --cpp` is how it is built and tested
(docs/build.md, "Building the C++ tree"). Say which suite you ran.

### What is gated, and what is not

Each check has **one enforcing home** (`docs/testing.md` "Gates", whose
table lists them): CI for everything that needs no card, the push gate for
tier 4. The only overlap is a mirror, a seconds-long check the commit hook
runs too to save a CI round trip (ruff, the format checks, `cargo fmt
--check`, cmake-lint, the C++ greps, and pre-commit's whitespace, end of
file, YAML, TOML, merge-marker and large-file hooks); CI is what enforces
it, over the whole tree, so a `--no-verify` commit is still caught.

- **CI** (`.github/workflows/ci.yml`, every PR): `lint` (ruff, the format
  check, cmake-lint, the C++ greps, pre-commit's file-shape hooks over
  every file, and `devtools/test.py cargo-lint`:
  `cargo fmt --check`, clippy `-D warnings` and `cargo check --lib --bins`
  over every member),
  `link-free` (`devtools/test.py link-free`, tiers 1 to 3: `cargo test` in
  debug over the workspace members whose graph declares no `links` (no
  `wwr-sys`, no kernel library's crate; found by `cargo tree`, never listed),
  then `cargo doc -D warnings` over every member; the crates that link
  are linted and documented under `FB_RUST_DOC_ONLY=1`, which links
  nothing) and `test` (the fast
  pytest tier, with the `numeric` group, numpy, synced; a case that needs
  the `tools` group's PySCF skips there and runs in the nightly).
- **The push gate**, `devtools/test.py push`, which `git push` runs by
  pre-commit's pre-push stage: **tier 4 alone**, and only when the pushed
  range touches a workspace path (`devtools/test.py`'s `WORKSPACE_PATHS`:
  each member's module directory, `Cargo.*`, `.cargo/`, the CMake project,
  the kernel sources, `docs/`, `examples/`, `tests/data/`, `data/`,
  `vendor/contracts/`, `README.md` and this file); the gate's line names
  the first such path, and any other push, a Python-only one among them,
  runs nothing. Tier 4:
  the CMake project built for the gate's card, the test binaries of the
  affected crates that link the library (each changed crate and its
  reverse dependents), and every test of those crates: the cases that
  need no device with no card held, then the device cases under the
  card's lock. A device case is `#[ignore = "tier 4: needs a GPU"]`: it runs
  only when wwr sees a device, and the gate prints every case that did
  not run, with its reason (`docs/testing.md` "Selecting GPU tiers in
  cargo"). It selects over the pushed head's commits not on `origin/main`
  (fetched first), so a rebase's force-push tests the rebased combination
  by the branch's own crates and their reverse dependents, not the crates
  `main` changed meanwhile (`docs/testing.md` "Gates", the range rule). After its result line it posts a `tier4` commit
  status on the pushed head (`success`, or `failure`; its description the
  card, crates, counts and seconds), so a PR shows whether the gate ran;
  a post it cannot make is a line, never its verdict, and
  `FB_GATE_STATUS=0` turns it off. Anyone with a token can post one: it
  catches a forgotten gate or a `--no-verify`, which leaves none, and
  proves nothing more (`docs/testing.md` "Gates").

`devtools/test.py pr` is **no gate**: the same tier 4 by hand over
`origin/main...HEAD` and the uncommitted tree (`--all`, every crate's),
for a check before the commit, and posts no status. Nothing requires
it; a PR's evidence is the push gate's `tier4` status and its log. The nightly runs everything unskipped, the slow
pytest tier's one home (CI's `slow` job is its by-hand fallback), and
then compiles the other backend (`docs/testing.md` "The nightly").

`CMakeLists.txt` is the tree's **one CMake project**: it configures
`deps/WarpWraps` alone and
builds the wwr C ABI library and the forked kernel libraries the crates
link, with presets `cuda` and `hip` into `build-cuda` and
`build-hip` (`docs/build.md` "Build and test"). The push gate's tier 4
builds it, for the gate's card.

Nothing on the server builds the CMake project or runs a device test:
the push gate is the whole correctness gate for the crates that link, and
it is a local one (`--no-verify` passes it).

**`docs/testing.md` is the home of the test infrastructure:** the gates, how
to read their runs, the nightly and its records.

## Containers: four files, one front end

`docker/Dockerfile.{base,cuda,hip,combined}` is a diamond, and the four
**chain by tag, not by stage**: each child opens `FROM ${PARENT_IMAGE}`, so the
parent must be built and tagged first. `docker/build.sh <target>` walks the
chain. Building a child by hand with no parent tagged does not fall back to
building one — it tries to *pull*, and fails with `pull access denied for
free-breakfast`, which reads like a registry problem.

`combined` is the bottom of the diamond in intent only: docker has no multiple
inheritance, so it takes `cuda` as its parent and **re-runs**
`docker/install-rocm.sh`. That is why that block is a script rather than an
inline `RUN`.

The front end onto them is **`.devcontainer/{cuda,hip,combined}/`**, driven by
`devtools/devcontainer.sh`: the interactive path, per worktree, with its own
container, volumes and CPU bounds. Pick a variant with `--cuda`/`--hip`/
`--combined`, or `DEVCONTAINER_CONFIG`. The batch front end,
`docker/compose.yaml`, built and tested the C++ tree and went with it (#2075).

**Use `rebuild`, not `up`, after editing a `Dockerfile` or `devcontainer.json`.**
`up` reuses the running container, applies none of the change, and reports
success with the same container id.

**The containers' `/dev/shm` is 1 GiB (`--shm-size=1g`), not docker's
64 MiB.** NCCL/RCCL move a collective between two cards with no
peer path they will take (NVLink pairs joined by a PCIe host bridge) through
`/dev/shm`, and 64 MiB fails a clique across the pairs with a bare
`WWR_CCL_RESULT_SYSTEM_ERROR`. A container made before the flag keeps 64 MiB
until `devtools/devcontainer.sh rebuild` on the host; `devtools/doctor.sh`
warns about it, and `NCCL_P2P_LEVEL=SYS` is the stopgap until then, not the
fix (`docs/build.md`, "Build and test"). The CMake project builds
`wwr.capi.ccl`, and `fb-core-gpu` reduces a J/K call's fragments onto gpu0
through it on a run over two or more devices; a run on one GPU makes no
communicator.

### The duplication that is load-bearing

`PROJECT_NAME` in `devtools/config.sh` and the volume/container names in the
three `.devcontainer/*/devcontainer.json` files **must agree**, because JSON
cannot source shell. It is `free-breakfast` — the hyphenated spelling — in both
places, while the crate and CMake target names use `fb`/`free_breakfast`. Get this
wrong and `worktree.sh rm`/`gc` stop recognising this project's volumes as its
own. `doctor.sh` checks that each file's volume `source=` names carry
`PROJECT_NAME` and warns when they have drifted; it prints one `ok` line per
variant. It does not check the container `name` field.

## Reading a test run

**A green run means nothing until you know what skipped.** `docs/testing.md`
"Reading a gate's run" has the whole of it. The short version:

- Cargo: tier 4 prints every case that did not run, with its reason
  (`tier 4 skipped N case(s) (<why>)`); with no device visible every device
  case is in it, and the gate still passes. Python: always pass `-rs`.
- `FREE_BREAKFAST_FAST_TESTS`, which the push gate and CI's `link-free`
  set, makes the slow cargo cases return at once; `devtools/test.py nightly`, a timer on this box, is
  the un-skipped run (`docs/testing.md` "The nightly").
- **A card can be enumerated and still run nothing**, and then wwr sees no
  device and every device case is ignored: believe `devtools/doctor.sh`'s
  `gpu devices` section over the enumeration. **A card can also wedge mid-run**
  (gfx1200, #477): suspect the card before the case, and rerun on the other
  backend.
- **The push gate has a budget: 300 s of test run on an idle card**, the
  build timed apart; past it is a warning, not a failure (`docs/testing.md`
  "Gates").

### The one portability hole no tier sees

Every tier builds exactly one backend. A `.cu` goes through **nvcc** under CUDA
and **clang `-x hip`** under HIP, and nvcc is the more permissive of the two — a
functor holding a `const` member of class type passes the entire CUDA tier and
only breaks on a ROCm build. `devtools/cross-backend-check.sh` is the
answer: it compiles the kernel libraries for the other backend
(`CROSS_CHECK_BACKEND`). The nightly's CUDA leg runs it on each of its
nights, for HIP; run it by hand too whenever a change touches a `.cu`. It
exits **2**, not 0, when it cannot run, so a skip is never mistaken for a
pass, and the nightly prints that as a skip with its reason.

### What a tier cannot tell you about one kernel: how long it took to compile

`cmake --build` reports a target, not a file, so one emitted kernel that takes
an hour in the back end looks like a build that hung — no file named, and no
way to know whether it will ever land. The cost is not linear in the class
either, and the source size does not order it. `devtools/kernel-compile-watchdog.sh`
compiles each matching kernel **on its own**, deleting the object first and
running its bare command from `compile_commands.json` — no launcher, so the
object cache cannot answer with a ~0.3s hit, and is not
written — so the number is real, under a per-file `timeout` (`--limit`, 300s by
default), and prints every time with the slowest ten. Run it after an edit
to `tools/emit/*.py` or a `deps/FelizJueves` bump, narrowed to what you
touched by its source path, an emitted unit's being the manifest's (the
object's path under `CMakeFiles/` matches too):

```bash
devtools/kernel-compile-watchdog.sh --preset default 'integrals/kernels/'
```

It exits 1 when a kernel goes over or breaks and **2** when it could not run
at all. Like the cross-backend check it is one backend's answer, and not a
hook: a full ladder is minutes of compiler time, the slow tier's budget.

## Conventions worth not rediscovering

- **`CLAUDE.md` and the register, `docs/rules.md` and `docs/rules/`, are
  the conventions of the code.** Each rule there ships with the check that holds it.
- **Formatting is checked, never applied, by a hook.** `devtools/format.sh
  --check` (ruff format and, for the kernel sources, clang-format, pinned by
  `uv.lock`) runs at commit and in CI's `lint` job, and `cargo fmt --check`
  with it; `devtools/format.sh` fixes. `cmake-lint` holds CMake to 80 columns.
- **`docs/style.md` is the style of the code**, a half each for Rust, the
  kernel sources, Python and shell, each opening with what a tool
  enforces. Its Rust half (`docs/style.md`, "Rust") holds the review rules
  for how the crates' code reads; the kernel half is kept from the C++
  tree, its integer types, launch shape and shared-memory rules checked
  over the `.cu` and headers of the kernel libraries.
- **The auxiliary basis's angular-momentum limit is its own, and higher than
  the orbital one.** The density-fitted energy takes orbital shells through g
  and aux shells through l = 8 (`tools/emit/packed_three_center_kernels.py`'s
  `MAX_L` and `AUX_MAX_L`, and `fb-integrals-sys`'s
  `FB_THREE_CENTER_MAX_MOMENTUM` and `FB_THREE_CENTER_AUX_MAX_MOMENTUM`);
  its gradient and Hessian reach as far
  (`tools/emit/df_gradient_kernels.py`'s `MAX_L` and `AUX_MAX_L`,
  `FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM` and
  `FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM`) and refuse a basis past
  them (`EriManager::derivatives_reach`), and so does its cubic
  (`tools/emit/df_cubic_kernels.py`'s `MAX_L` and `AUX_MAX_L`,
  `FB_THREE_CENTER_CUBIC_MAX_MOMENTUM` and
  `FB_THREE_CENTER_CUBIC_AUX_MAX_MOMENTUM`, `EriManager::cubic_reach`).
  The aux ladder runs higher because a JKFIT or RI set carries shells two
  l above the orbital set it fits. The JKFIT cc sets stop at g;
  `def2-universal-JKFIT` and the `*-acCD-6-6` sets reach h and i by name.
  A generated acCD set is capped at the energy kernels' l = 8 (`fb_stamps::accd::MAX_L`, read from
  `FB_THREE_CENTER_AUX_MAX_MOMENTUM`), which a g orbital set reaches
  exactly: the triple-zeta sets' Sc–Zn carry l = 7 and 8, which the
  derivatives, the cubic's among them, take, as they take those elements'
  g orbital shells.

## Agent-specific

`.claude/settings.json` wires `devtools/hooks/protect-main.py` as a PreToolUse
hook on `Write|Edit|NotebookEdit`: it **blocks edits to the primary checkout**,
so work belongs in a `.claude/worktrees/<name>` worktree (the `worktree` skill)
or a container-backed sibling worktree (`devtools/worktree.sh`). The nested
`.claude/worktrees/` subtree is itself allowed, and so is the gitignored
`.temp/` scratch tree. Escape hatch, for deliberate
work on main: `CLAUDE_ALLOW_MAIN_EDITS=1`. The guard fails **open** on any
error — a guard bug must never brick editing.

`devtools/hooks/session-env.py` runs at SessionStart and reports whether you are
on the host or in the container.

### Waiting on a run: never `until ! pgrep -f …`

**Start a long build or tier with `run_in_background` and wait for its exit
notice. Don't poll for it with a `pgrep -f` loop**: such a loop never exits. The
Bash tool runs a command as `bash -c '<the whole script>'`, so that shell's own
command line contains the pattern, and `pgrep -f` matches the full command line
and skips only its own PID, not its parent's. A loop like
`until ! pgrep -f "test.py pr --preset default"; do sleep 5; done` therefore
always finds itself. One sat for hours as the status bar's "1 shell still
running", while a parallel session ran the same bug. If you really must wait on
something you did not start, wait on its PID (`while kill -0 "$pid"; do …`) or
use the bracket trick (`pgrep -f "[c]pp-tier.sh …"`). When hunting a stray shell
with `ps | grep`, don't filter out `pgrep`, which hides exactly this loop.

### Worktrees

There are two kinds, and which one you can make depends on which side you are
on:

- **`.claude/worktrees/<name>`** — a lightweight `git worktree` inside the main
  checkout, made and swept by the `worktree` skill. Works on both sides; the
  only kind available inside the container.
- **Sibling worktrees** (`<root>/<name>`, next to `main/`) — made by
  `devtools/worktree.sh add`, each with its own devcontainer and named volumes
  (the `devbox` skill). **Host-only**: it drives docker, which the container
  does not have. `worktree.sh rm` tears down the container and volumes that
  `git worktree remove` would leak.

The seven skills in `.claude/skills/` are the tooling ones — `audit`, `devbox`,
`doctor`, `milestone`, `pr`, `test`, `worktree` — and they apply to this tree
as written. `milestone run` executes what `milestone create` makes: one
subagent per ready issue, each in a `.claude/worktrees/` checkout, PRs merged
serially by the orchestrator, which assumes the user is away and files every
failure and follow-up into the milestone as more issues.

`.claude/agents/` holds the two subagent definitions, one per side of the
tree. `rust.md` works on the crates by the design docs in `docs/`, and
"Working on the crates" above says how it is kept in step with them.
`devops.md` works on the tooling layer: `devtools/`, `tests/pytest/`,
`.github/workflows/`, the hooks, `docker/` and `.devcontainer/`,
`pyproject.toml` and `uv.lock`, `.claude/skills/`, and their spec,
`docs/testing.md`, `docs/build.md` and `docs/gpu-vm.md`. Delegate work by
which side it changes; a task across both (a gate change that needs a
build-script switch) goes to the side that holds the decision, and the
other's part is named in its report. `milestone run` picks between them by
the issue's area labels. `doc_check/tests/section_citations.rs` checks both
files' section citations.

Three more came across in the hoist and were **removed**: `constants`,
`error-handling` and `memory-buffer` documented the *ancestor* project's
versions of those modules, and described its module tree in detail — which has
no place in a public repo. If you want skills for these, write them against
the crates (`fb_core::constants`, `fb_core::error_handling`) rather than
restoring the old ones.
