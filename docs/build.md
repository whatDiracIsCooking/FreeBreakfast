# Building and testing

How the workspace is built, linked and tested by hand: the CMake project
and what the crates link from it, the `fbf` binary, the emitted
kernels, and what each gate runs. The root [`README.md`](../README.md) has
the quick start, [`testing.md`](testing.md) the gates and how to read a
run, and [`crates.md`](crates.md) what each crate is.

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
that day ([`testing.md`](testing.md), "What runs when"). After
changing a requirement in a `Cargo.toml`, run any cargo command without
`--locked` (`cargo metadata` is the quickest) and commit the lock with it.
A `[workspace.dependencies]` requirement is a plain caret one; the lock,
not an `=` pin, holds the exact version. A git dependency (rustflow) is the
exception: it is pinned there alone by its full commit `rev`, and a
prototype under `experimental/` names the same one
([`testing.md`](testing.md), "What runs when").

A device case is `#[ignore = "tier 4: needs a GPU"]`, so a plain `cargo
test` lists it as ignored, and `-- --include-ignored` runs it; `#[ignore]`
means nothing else here ([`testing.md`](testing.md), "Selecting GPU
tiers in cargo"). Run by hand, device cases take `--test-threads=1` as the
gates pass it: a case may assume it has the card to itself
([`testing.md`](testing.md), "Running on a card: the process model").
The push gate runs it for the crates a diff affects, on the
card it holds, and prints every case that did not run.

The debug build is not wholly unoptimized: the root `Cargo.toml`'s
`[profile.dev.package.*]` sections build `fb-stamps` at opt-level 3, for
its atomic SCF, `fb-core` at 3, for the host Jacobi and product the tests'
references run on, `fb-core-gpu` at 1, for its wrappers' checks (both
below), and the method crates (`fb-scf`, `fb-mp2`, `fb-cc`,
`fb-mcscf`, `fb-mrpt`, `fb-ci`, `fb-integrals`, `fb-integrals-host`,
`fb-recipes`,
`fb-orbital-opt`) at 1, for the host-side numerics every push gate runs:
tier 4 over `fb-steps`' selection on the RTX 3080 took 539 s at 1 against
779 s at 0 (#3610). `fb-steps` and its test binaries stay at 0, so a
one-crate edit's relink costs what it did. Only `opt-level` moves:
`debug-assertions` and `overflow-checks` stay the profile's, so every
contract is on, and since Rust neither contracts nor reassociates at any
opt-level, no tolerance moves with it.

`fb-core` at 3 rather than 1: `fb_core::dense::jacobi` over the 186 × 186
metric of the skew H₂CO's fitting set takes 1.45 s at 0, 0.61 s at 1 and
0.066 s at 3, its eigenpairs the same to the bit (NVIDIA GH200's CPU,
aarch64). `fb-core-gpu` at 1 takes two cases of `fb-steps`'
`nevpt2_hessian_device` from 6.8 to 5.7 s on that box, one run each;
`fb-basis` at 1 beside it gave 5.8 s, and `fb-integrals-sys` at 1 nothing on `fb-mrpt`'s cubic harness, so
both stay at 0. A one-line edit of `fb-core`, `fb-core-gpu` or `fb-basis`
rebuilds `fb-mrpt`'s `device` binary in 15 to 16 s and `fb-steps`' test
binaries in 16 to 19 s, at these levels as at 0, at `-j 16`, uncached.

The profile's debug info is the default, full (`debug = 2`), and nothing
names a linker. On x86-64 Linux rustc already links with its bundled
`rust-lld` (each test binary's `.comment` reads `Linker: LLD`). Nothing
else was set because none of the alternatives was clearly faster (#3694).
Measured on the RTX 3080's box under its lock, `-j 6`, uncached, from a
fresh target directory and after a one-line edit of `fb-scf` and of
`fb-steps`, the 37 links of `cargo test --no-run -p fb-steps` (9 after an
edit) summed 2 to 8 s under every setting: about 2 % of a fresh build's
job-seconds. The builds' wall clocks moved within their noise. The
settings tried were `line-tables-only`, `split-debuginfo = "unpacked"`
and `line-tables-only` with the dependencies at `debug = 0`. Their one
real effect is on disk: fb-steps' test binaries are 1.7 GiB at full, of
which 1.3 GiB is debug info, and 0.8 GiB at `line-tables-only`. At
`line-tables-only` a contract's panic still names its file and line, but
the backtrace's frames lose their paths (`symmetrize` in place of
`fb_core::primitives::symmetrize`). A link's high share in
PR 3643's timings was the load of that box, not the link.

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
C++ tree is compiled or included): `libfb_core_kernels.so`, the runtime's
own, from `core/kernels/`, at `<build>/core/kernels`,
`libfb_recipes_kernels.so`, from
`recipes/kernels/` and the trimmed device headers in `device_headers/`, at
`<build>/recipes/kernels`, each unit its own module and the shared vendor
runtime, `libfb_integrals_kernels.so`, from `integrals/kernels/`, at
`<build>/integrals/kernels`, and
`libfb_localization_kernels.so`, from `localization/kernels/`, at
`<build>/localization/kernels`. The crate that declares its
`links` key (its `-sys` crate, or `fb-core-gpu` or `fb-recipes`) has a `build.rs` that includes `kernel_lib.rs`, which links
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
The devcontainers start the container with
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
Only `fb-recipes`, `fb-integrals-sys`, `fb-localization-sys`,
`fb-core-gpu`, `fb-integrals`, `fb-localization`, `fb-orbital-opt`, `fb-scf`, `fb-mp2`,
`fb-ci`, `fb-cc`, `fb-mcscf`, `fb-mrpt` and `fb-steps` always
link (`fb-doc-check`'s `doc_lists.rs` holds these two lists to the package
graph). Use a separate `CARGO_TARGET_DIR` per backend: each `build.rs`
bakes the library's path into the rpath.

The chain runs from a config through the `fbf` binary,
`fb-steps`' own: setup, budget mode and execute mode, the SCF's energy and
its loop's times printed, and the run's record and each step's files
written into the config's `output`, a fresh directory (default
`fbf_output` beside the config; an `output` that exists is refused at
setup). A step writes its files at its own end, and a later run whose
`input` is that directory loads them in place of the step's work with
`load = true` in the step's table (`docs/step_files.md`).
`steps/tests/device/write_device.rs` reads the record back and loads the SCF
through a chain of runs, and `steps/tests/device/examples.rs` runs every
`examples/` config through the binary, in a copy of `examples/`:

```bash
cargo run -p fb-steps --release --bin fbf -- examples/rhf.toml
cargo run -p fb-steps --release --bin fbf -- steps/examples/gly10.toml
cargo run -p fb-steps --bin fbf -- steps/examples/gly10.toml --budget-only
```

The command line is the config and `--budget-only`, which prints the
budget table and writes nothing, and nothing else: every option of a run,
its output directory among them, is a key of its config. Two logical GPUs
on device 0 with 512 MiB each for the ERI buffer and resident rows of B are `[resources] devices = [0, 0]` and
`[eri] mem_per_gpu = 536870912` (bytes); the executor's width is
`[resources] host_task_threads`, and the stages timed on the device
`sync_stages = true` (`examples/resources.toml` sets each), which prints
`scf: the loop by stage` and makes the stage rows of `timing.json` the
device's time.

`steps/tests/device/chain_device.rs` holds the chain to the v0.0.2 prototype's recorded DF-RHF
energies (water, benzene, ethylene), at forced batches and rings of one, on
two logical GPUs, on one worker and on eight, through a replay, and water's
B to PySCF's (`steps/tests/data/b_reference.py`).
`steps/tests/device/recorded_device.rs` holds the steps to the old Rust path's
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
`integrals/sys/tests/host/mmd.rs`. S, T and V have no kernel here: the host
crates form them, and the forked overlap, kinetic and nuclear-attraction
launchers left with their tests, as the metric's, the spherical-aux packed
three-center one's and the undressed bound's did (#2027). The steps' calls
are
`integrals/sys/tests/{records_and_gather,record_bound,three_center_spherical}.rs`.
The FelizJueves units of `integrals/kernels/` are emitted, not written,
and none is a file of the checkout: the CMake configure takes them from the
generation cache, below. A bare run of a generator with a default writes
its family into the checkout, and nothing else
([`gpu_layer.md`](gpu_layer.md), "Build"), untracked files that are never
committed, so read a unit with `--inspect`:

```bash
# from the repository root
export OMP_NUM_THREADS=8
tools/emit/one_electron_kernels.py        # shared/, the Boys routine
tools/emit/coulomb_kernels.py             # shared/ again, the same text
tools/emit/exchange_kernels.py            # mmd/kernels/record_bound/
tools/emit/packed_three_center_kernels.py # eri/density_fitting/three_center/spherical/kernels/
tools/emit/df_gradient_kernels.py         # eri/density_fitting/gradient/kernels/
tools/emit/df_hessian_kernels.py          # eri/density_fitting/hessian/kernels/
tools/emit/df_cubic_kernels.py            # eri/density_fitting/cubic/kernels/
tools/emit/conventional_kernels.py        # eri/conventional/kernels/
```

Each takes `--workspace-root DIR`, which writes those same units under
`DIR` at their paths relative to the checkout (`DIR/integrals/kernels/…`)
and leaves the checkout alone, and `--inspect`, which is
`--workspace-root <checkout>/.kernels`, a directory git ignores, for
reading a unit by hand. `--out-root` is another argument: on the
generators that have it, it writes the C++ tree's layout.
No test runs them one by one: the driver below runs them all, and its
`--verify` holds what they write.

`devtools/emit-kernels.py` is the one entry point over them: it runs every
generator above with `--workspace-root`, side by side on `--jobs` processes
in all (each of the four that take a `--jobs` of their own gets a share,
which is not in the key), into a
generation cache every worktree shares, and prints the entry's path,
`<cache>/<key>/`, holding `integrals/kernels/…`. The cache is the primary
checkout's `.build-object-cache/emit/`, which every worktree's container
already mounts, or `FB_EMIT_CACHE_DIR`. The key is the sha256 of the bytes
of every Python source the generators import, from `tools/emit/` and from
`deps/FelizJueves`, and of the generator list with its arguments, never the
submodule's revision: a checkout ahead of its pointer misses. A hit runs
nothing. A miss emits into a temporary directory beside the entry and
renames it into place, so an entry that exists is complete and a process
that loses the rename uses the winner's; it then keeps the eight most
recently used entries, about 195 MB each, and sweeps a temporary directory
a killed miss left over a day ago. An entry's use is a call of the driver,
not a build, so a miss in one worktree can prune the entry another's
`build.ninja` names. That build then stops on a missing source under
`.build-object-cache/emit/`: configure again (`cmake --preset cuda`, or
`hip`), which emits the entry back. stderr says `hit` or `miss` with the key and the seconds,
and `--key` prints the key alone.

**The CMake configure calls it, so Python is a requirement of the
configure.** `integrals/kernels/CMakeLists.txt` runs
`devtools/emit-kernels.py --verify` under the Python 3.12 or later that
CMake's `find_package(Python3)` finds (the generators import the standard
library alone, from a checked-out `deps/FelizJueves`), and prints the
driver's `hit` or `miss` line and the entry. It compiles every `.cu` the
manifest lists from the entry's path, the same in every worktree, with the entry's `integrals/kernels/` and its `shared/` on the
include path for the emitted headers. With no such Python, no submodule or
a failed verify the configure stops with the driver's message, and nothing
falls back to a file of the checkout. A hit is seconds; the first configure
after a FelizJueves bump or an emit script's edit is a miss, minutes on
every CPU the configure may run on. The manifest, the driver and every
`.py` under `tools/emit/` and `deps/FelizJueves/src/` are dependencies of
the configure, so the next build after a change to one configures again.
The object cache reads no header outside the checkout: the manifest's
lines for the emitted headers and the bytes of FelizJueves' `include/` are
in this library's salt, so a change to either compiles all of it again.

`integrals/kernels/emitted.sha256` is the committed manifest of what the
generators write, units, headers and tables: a line per file,
`<sha256>  <path relative to the checkout>`, sorted by path, as
`sha256sum` writes it. `devtools/emit-kernels.py --verify` emits, or hits,
and fails, naming each path, when a file's hash differs from its line, a
listed path is not emitted, or an emitted file is not listed; CI's `lint`
runs it on every PR, its cache entry kept by the runner under the driver's
key ([`testing.md`](testing.md), "Gates"). `--update-manifest` emits and
rewrites the manifest: run it after a `deps/FelizJueves` bump or an emit
script's edit, and commit the result.
**A merge conflict in the manifest is resolved by running
`--update-manifest`, never by hand.**

`devtools/kernel-diff.sh <rev-a> [<rev-b>]` is how a change to the units is
read, since a PR shows their hashes alone. It emits each revision from a
temporary worktree, with its own driver and the FelizJueves commit it pins,
and prints `diff -ru` of the two entries; `<rev-b>` is the working tree
unless given. It exits 0 when the units are the same, 1 when they differ
and 2 when it could not compare them.

`fb-doc-check`'s checks are listed in one place, its crate doc
(`doc_check/src/lib.rs`), a line per test file, and each rule they hold is
a row of [`rules.md`](rules.md) naming its test. Its crate links
nothing, so `cargo test -p fb-doc-check` needs neither card nor library.

Tests run in parallel, so a capture test must not use global capture mode.
A global capture forbids other threads' unsafe calls, and on the 3080 it
made a neighbouring pool's create abort or its destroy segfault.

Each tier has one gate ([`testing.md`](testing.md), "Gates"). CI's
`link-free` job, `devtools/test.py link-free`, runs tiers 1 to 3 on every
PR: `cargo test` over every member whose graph declares no `links` (found
from `cargo tree`, so a new link-free crate is gated without being named),
then `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps` over
every member, in `target/link-free`. One feature set serves: no member
links a library only through a default feature. CI's `lint` job runs
`devtools/test.py cargo-lint`, `cargo +<pin> fmt --all --check`, clippy
with warnings denied and `cargo check --lib --bins` over every member; a
commit touching the workspace mirrors its format check, and
`devtools/format.sh` fixes a drift. The clippy, the check and the rustdoc reach the
crates that link with no CMake build: they run under `FB_RUST_DOC_ONLY=1`,
under which every build script that links emits no link line
(`capi_dir.rs`), and neither a check build nor rustdoc links. Tier 4 is
the push gate, `devtools/test.py push`, for a push that touches the
workspace (`devtools/test.py`'s `WORKSPACE_PATHS`), over the crates it
affects that link (above): their test binaries built in
`target/<backend>`, then their tests on a card; it refuses to run with
`FB_RUST_DOC_ONLY=1` set. `devtools/test.py pr` is
the same tier 4 by hand, over the uncommitted tree; no gate requires it.

Every gate builds with the image's pinned stable toolchain (`RUST_VERSION`),
and every workflow's `toolchain:` is that version: a bump moves both.
The same toolchain carries `cargo llvm-cov` and `cargo mutants` for the
coverage run and the mutants round. The image also carries the pinned
nightly toolchain, `$FB_RUST_NIGHTLY`, for the three things stable cannot
do: `cargo +$FB_RUST_NIGHTLY miri test`, `-Zsanitizer=address`, and the
format. `rustfmt.toml`'s import options are unstable
([`style.md`](style.md), "What is enforced in Rust, and where"), so `<pin>`
above is that toolchain, read by `devtools/test.py`, `devtools/format.sh`
and CI's `lint` from the one line that names it, `docker/Dockerfile.base`'s
`ARG RUST_NIGHTLY`, and never from the environment: the format is the
checkout's. It is never the default, and the format check is the one gate on
it ([`docker/README.md`](../docker/README.md), "Rust"). An image built
before the toolchain carried `rustfmt` fails the commit hook with `rustfmt
is not installed for the pinned toolchain <pin>` and the command that mends
it, `rustup toolchain install <pin> --profile minimal --component rustfmt`;
`devtools/devcontainer.sh rebuild` on the host makes it lasting.

Tier 4 runs rustc through sccache: `RUSTC_WRAPPER` in
`devtools/config.sh` is `sccache` by default, over the image's
`SCCACHE_DIR`, and `RUSTC_WRAPPER= devtools/test.py push` (set, and
empty) turns it off for one run. What it buys is a fresh worktree's
crates.io dependencies, whose compiles name no worktree path and hit what
another worktree wrote. The workspace's own crates do not hit across
worktrees: cargo hands each its `CARGO_MANIFEST_DIR`, a path inside the
worktree, and sccache keys a compile on every `CARGO_*` variable; for the
same reason tier 4 names its target directory with `--target-dir`, never
`CARGO_TARGET_DIR`, and a build by hand that wants the hits does too. The
dev profile builds the workspace's crates incrementally, which sccache
passes through uncached, and a link is never cached, so the win is small:
timed on a quiet box (#3644, the 3080's 24-thread host, `-j 12`, the 13
crates that link), a fresh worktree's `cargo test --no-run` took 70 s
through it against 72 s without (49 hits, 6 misses), and a one-crate
rebuild 4.8 s against 4.7 s. It is on because the fresh case won by more
than the warm case lost. A wrapper not on PATH builds uncached and says
so. `link-free` and `cargo-lint` read no `config.sh`, so they use a wrapper
only from the environment, and CI's has none. It is wired there and not
in `.cargo/config.toml`, which every cargo call reads: cargo fails
outright when a configured wrapper is missing, as it is on CI and a bare
host.

## Building the C++ tree

The C++ tree under `src/` is retired in favour of the workspace. Its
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
