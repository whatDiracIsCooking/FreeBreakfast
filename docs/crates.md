# The crates

Every crate of the workspace and every module of one: what it is and why
it is its own crate, and what the workspace reads beyond its own
directories. An item's reference is its doc comment, which rustdoc renders. [`build.md`](build.md) is how to build and test them, and
[`design.md`](design.md) indexes the design.

The workspace is free_breakfast's C++23 tree rebuilt in Rust, one layer at
a time, over WarpWraps' C ABI (`wwr-sys`), keeping each one's contract.
That tree is retired: it lives on at the git tag **`cpp-final`**, and every
citation of it in the crates is spelled as git spells a path at
that tag: `cpp-final:src/core/log` is `git show cpp-final:src/core/log`.
[`build.md`](build.md), "Building the C++ tree", is how to build it.

The crates' directories mirror the C++ tree's `cpp-final:src/`, and a
directory is a crate of its own where the boundary has a reason, otherwise
a module ([`testing.md`](testing.md), "Selection: the workspace graph
is the selection graph"): `core/host/` is the crate `fb-core` (`fb_core`
in a path), and its module `log` is `cpp-final:src/core/log`. Nothing in
the workspace uses the prototypes under `experimental/`.

The GPU API layer is not written here. [WarpWraps](https://github.com/whatDiracIsCooking/WarpWraps)
is a submodule at `deps/WarpWraps`; the crates reach it through its C ABI
crate, `wwr-sys`, so they are written once and build for both backends.

## How a crate is named

A member's name follows from its directory, an area's `_` written `-`:

| Directory | Name | What it is |
|---|---|---|
| `<area>/gpu` | `fb-<area>` | the area's GPU crate: it reaches a library |
| `<area>/host` | `fb-<area>-host` | its link-free crate |
| `<area>/sys` | `fb-<area>-sys` | its FFI crate, which declares `links` |
| `<area>` | `fb-<area>` | the one crate of an area with one, whichever it is |

The unsuffixed name is the GPU crate, since this tree is GPU-first. A
`-sys` crate exists only where the FFI is a crate of its own:
`fb-integrals-sys` and `fb-localization-sys`, whose dependents
`fb-integrals` and `fb-localization` so keep `#![forbid(unsafe_code)]`
crate-wide, a different `unsafe` status
([`programming_model.md`](programming_model.md), "Capabilities are enforced
by lints"). Every other crate over a kernel library declares `links`
itself and keeps its FFI in listed modules. A lone `gpu/` leaf stays, room
for a `host/` beside it.

The `fb-` prefix stays: `core` would shadow Rust's own, `cc` is a crate in
`Cargo.lock`, and the gates and the register match crates by name.

Three names are excepted, each by name with its reason in the check:

- **`fb-core` (`core/host`) and `fb-core-gpu` (`core/gpu`)**: core is
  host-primary, its link-free crate the one every member reads, so there
  the suffix marks the GPU crate.
- **`fb-kernel-abi` (`core/kernel_abi`)**: a third crate of core, named
  for what it holds.
- **`fb-tools-stamps` (`tools/stamps`)**: the one crate under `tools/`,
  which is no area, named by its path.

## What it depends on

Beyond its own directories, the workspace reads six things, and nothing of
the C++ tree:

- **`deps/WarpWraps`**: `wwr-sys`, its C ABI crate, and the sources
  `CMakeLists.txt` here builds `libwwr_capi_runtime_api.so` from.
- **`deps/FelizJueves`**: its `include/`, `felizjueves/runtime.h`, which
  every emitted kernel unit includes, and the generator package the scripts
  of `tools/emit/` import.
- **`data/basis/`**: the BSE JSON `fb_io::basis` compiles in.
- **`data/aux_basis/`**: the aux bases, BSE JSON too, that
  `fb_io::basis` compiles in as a table of their own.
- **`tools/emit/`**: the FelizJueves generators, which the CMake configure
  runs through `devtools/emit-kernels.py` for the kernel units
  `integrals/kernels/emitted.sha256` lists ([`build.md`](build.md), "Build
  and test").
- **`data/sad/`**: the SAD stamps `fb_io::sad` compiles in, and whose
  `STO-3G/` files `fb_io::npy`'s tests read and write back byte for byte,
  and `fb-tools-stamps`' compare its own output with; `fb-tools-stamps` writes
  them.

The device code the crates call is forked into the workspace
(`device_headers/`, `recipes/kernels/`, `integrals/kernels/`,
`localization/kernels/`), or written for it (`mp2/kernels/` and
`cc/kernels/`, with no C++ ancestor), and built by `CMakeLists.txt`, which configures
nothing of the C++ tree
([`gpu_layer.md`](gpu_layer.md), "What the port changes", "Build").
The fork's origin: its hand-written device code, the launchers, the merge
sort and the shared device headers, was the C++ tree's, which is retired
(tag `cpp-final`). The emitted units come from the one generator, which
writes the workspace's trees by default and the C++ tree's layout under
`--out-root`.
The devtools scripts that drive the gates and the bindings
(`devtools/test.py`, `devtools/rust-bindings.py`) are tooling around the
tree, not inputs to its build.

## What is here

One row for each crate or module of one, in one file per area under
`docs/crates/`, each file's "What is here" its table: what it is, and for
a crate why it is its own. `fb-doc-check`'s `doc_lists.rs` fails a member
with no row. A new crate's rows go in the area of the crates beside it.

| File | Crates |
|---|---|
| [`crates/core.md`](crates/core.md) | `fb_core_gpu`, `fb_core`, `fb_kernel_abi`, `fb_recipes`, `fb_device_check` |
| [`crates/basis.md`](crates/basis.md) | `fb_basis`, `fb_io`, `fb_stamps`, `fb_tools_stamps` |
| [`crates/integrals.md`](crates/integrals.md) | `fb_integrals_sys`, `fb_integrals_host`, `fb_integrals` |
| [`crates/scf.md`](crates/scf.md) | `fb_orbital_opt`, `fb_scf`, `fb_localization_sys`, `fb_localization` |
| [`crates/mp2.md`](crates/mp2.md) | `fb_mp2` |
| [`crates/cc.md`](crates/cc.md) | `fb_cc` |
| [`crates/mcscf.md`](crates/mcscf.md) | `fb_ci`, `fb_mcscf` |
| [`crates/mrpt.md`](crates/mrpt.md) | `fb_mrpt` |
| [`crates/steps.md`](crates/steps.md) | `fb_steps` |

One more crate holds no port:
`fb-doc-check` (`doc_check/`), the checks of the tree's text and package
graph, which its crate doc lists. There is no umbrella crate. The crate graph is the selection graph
([`testing.md`](testing.md), "Selection: the workspace graph is the
selection graph"): `core/host` at the bottom, linking nothing, and
`core/gpu` on it and on `core/kernel_abi`, its `flow` module
on its `budget` and `device`, and `budget` on `device`; `log`'s macros are
imported from `log` directly and `critical!` lives in `fb-core`. Above
`core`, `basis` (its `molecule` module, and that module's `atom`,
included) stands on `core/host`, and `io` on `basis` and `core/host`;
`recipes/gpu`, `integrals/sys` and
`localization/sys` on `core/kernel_abi`, `core/gpu` and `core/host`, and
`core/kernel_abi` on `core/host`; `stamps` on `basis` and `core/host`;
`tools/stamps` on `stamps`, `io`, `basis` and `core/host`; `integrals/host` on
`basis`, `core/host`, `libm` and rayon; `integrals/gpu` on `basis`, `core/gpu`,
`recipes/gpu`, `integrals/sys` and `core/host`; `orbital_opt/gpu` on
`core/gpu`, `recipes/gpu` and `core/host`; `scf/gpu` on `basis`,
`core/gpu`, `core/host`, `recipes/gpu`, `integrals/gpu` and
`orbital_opt/gpu`; `mp2/gpu` on `basis`,
`core/kernel_abi`, `core/gpu`, `integrals/gpu` and `core/host`; `cc/gpu`
on `core/kernel_abi`, `core/gpu` and `core/host`; `mcscf/gpu` on `core/gpu` and `core/host`; and `mrpt/gpu` on `mcscf/gpu`, which
takes no edge back.

A ported module's doc comment cites what it ports. Some C++ has no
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
  once, in `mem_budget` ([`memory.md`](memory.md), "The budget").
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
