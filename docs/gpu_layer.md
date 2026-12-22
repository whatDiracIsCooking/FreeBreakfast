# Rust rebuild: the GPU layer

The kernels stay in C++ and CUDA, hand-written and FelizJueves-generated, and
Rust owns everything above a launch. The device code a crate needs is forked
into the workspace, beside the crate that calls it, and built by its CMake
project: the workspace shares no source file and no build with the C++ tree
retired at `cpp-final` ("What the port changes"). This document is the contract between
the two: what a launch wrapper may do, what crosses the C ABI and in which
shape, where the launch shape and the angular-momentum dispatch live, how
scratch is sized, what a status means, and how the libraries are built and
bound. It leans on the programming model's terms, *step*, *`Output`* and
*scratch* ([`programming_model.md`](programming_model.md)), and on the test
tiers ([`testing.md`](testing.md), "Tiers: where a check lives").

## The layer already exists

The C++ tree has had this layer since its first kernel, under the name
*bridge*. A module's host code never includes a `.cu`: it includes a bridge
header, `<name>_bridge.h`, in its global module fragment, and the matching
`<name>_launch.cu` (or `<name>.cu`) defines what the header declares. The
header is the single definition of the launcher's signature and of the
plain-struct views that cross it; `primitive_pair_class_view.h` says so in as
many words, and the module re-exports the very same struct. Counted on
2026-11-12:

| | Count |
|---|---|
| Bridge headers (`*_bridge.h`) | 42 |
| Launcher translation units (a `.cu` outside a `kernels/` directory) | 48 |
| Launch functions the bridges declare | 114 |
| Launchers that allocate, synchronize, record or wait on an event, or set the device | 0 |
| Bridges that pass a struct by `const &` | 18 |
| Bridges that are templates over the element type | 7 (all in `recipes`) |
| Generated kernel units (`kernels/*.cu` under `integrals`) | 1205 |

The zero is the finding that matters. "C++ wraps kernels and nothing else" is
not a rule to impose on the port; it is what the launchers already do. Each
takes a stream first, then integers, device pointers and parameter structs,
launches, and returns the launch status, documented everywhere as "launch
errors only: the kernel's own faults surface at the next synchronization".
The port changes the ABI the bridge is spoken in, not what it says.

The C++ tree is where the layer's shape comes from, not what the workspace
builds on. A port copies the bridges and kernels it needs into the workspace, and the
copy is what the Rust tree compiles; the counts above are the C++ tree's,
and they say how much a full port forks. Forked so far: the inverse
square root, the symmetrization, the Cholesky diagonal tile and the
triangular solve's diagonal block and the DIIS solve
(`recipes/kernels/`), the launchers and emitted units of the
primitive-pair records and density fitting's metric and three-center
integrals (`integrals/kernels/`, with the emitted Boys
routine, `eval_boys.h` and its `eval_boys_<m>.h`, in `shared/` there; the
overlap's, the kinetic energy's and the nuclear attraction's were forked
too and left once S, T and V were formed on the host), and
the Pipek-Mezey localizer's kernels (`localization/kernels/`), over a
trimmed fork of the device headers they include (`device_headers/`,
the block and warp reductions among them).

## What the port changes

**The bridge header is the port line.** Everything above a module's bridge
is Rust's to port; everything below it is forked. In the C++ tree `mmd.cpp` builds
`PrimitivePairSource` on the host, packs the shells' exponents and centres
into device arrays, computes `rec_begin`, and then launches. Under this
design all of that is Rust: the wrapper receives device pointers only, and
the host preparation, the copies that fill them and the budget they come
from belong to the step that calls it. "Porting a module" therefore has a
definition in files, all of them in the workspace:

- its bridge header is copied to `<module>/kernels/` and rewritten as a
  C header ("From bridge to C ABI");
- its launcher `.cu` files are copied beside it, the kernels unchanged and
  the launcher rewritten as an `extern "C"` wrapper;
- its FelizJueves units are emitted again into the workspace ("Build");
- the device headers they include are forked, trimmed to what is used, into
  `device_headers/`;
- its `.cppm` and `.cpp` are rewritten as the Rust crate of the same name.

The C++ tree is read at the `cpp-final` tag and never changed.

**The wrapper lives in the `.cu`.** The layering diagram below shows the
launch wrapper as its own layer, and that is its role, not its file. Every
launcher is a `.cu` (`mmd_launch.cu`, `trsm.cu`), because the launch
syntax is compiled only by nvcc or `clang -x hip`, and the `extern "C"`
wrapper goes into that same unit. There is no `.cpp` that launches, and no
attempt to build one.

**The C++ tree is retired, so the fork is the only copy.** The two trees
coexisted while the port ran, each built and tested by its own gates, and
the hand-written device code a port forked existed twice, kept in step by
hand. The C++ tree left main for the `cpp-final` tag (#2074), and with it
went the second copy: the launchers and shared device headers in the
workspace are its own, and a fix to them is made there alone. The forked
headers are trimmed to what their users include, and a fork's launcher may
differ from the C++ one on purpose (one workspace for two scratch arrays,
refusals of its own); the kernels it launches do not. The emitted units are
the generator's: after a `deps/FelizJueves` bump the workspace's are
emitted again from it, by default ("Build"); its `--out-root` writes the
C++ tree's layout, which only a build of the tag reads.

**Nothing crosses from Rust back into C.** The workspace stands alone
([`crates.md`](crates.md), "What it depends on"): it exports no function to C, so no C or C++ caller can
grow against the Rust and become a second boundary to keep. A port is
therefore "done" when its Rust passes its tiers at its references, with
nothing outside the workspace to keep working.

**Each shared object says what it is, and the crate checks at load.**
Committed bindings and a separately built `.so` can drift at run time, not
only in review. Each library exports two entries,
`fb_<module>_abi_version()` and `fb_<module>_backend()`, defined in
`core/kernel_abi/abi.cu`, the one source every library compiles with its
module's names as definitions: the first returns the `FB_<MODULE>_ABI_VERSION` its C
header defines, bumped by hand with any change to a declaration the header
reaches (`FB_RECIPES_ABI_VERSION` is 20, bumped as the inverse square root,
the symmetrization, the Cholesky diagonal tile and the DIIS solve joined the
merge sort, then as the inverse square root took its floor's factor from the
device, then as the triangular solve's diagonal block joined, then as the
merge sort and that block's `float` entry left, which nothing called, then
as the average `(A + Aᵀ)/2`'s launcher left, which nothing called, then
as the precision casts joined, then as the mixed-precision axpy joined,
then as the hipBLASLt routing's query joined, then as the DIIS solve left
for a library of its own, then as that query left for the runtime's own
library, then as the Jacobi eigensolve joined, then as the DIIS solve came
back with the EDIIS solve and blend, its library folded in, then as the
columns' sign convention joined, then as the permute-add and the
amplitudes' two divisions came from the coupled-cluster library,
`fb_recipes_permute`, `fb_recipes_divide_t1` and `fb_recipes_divide_t2`,
then as the nonsymmetric eigensolve and its workspace query joined,
`fb_hessenberg_qr` and `fb_hessenberg_qr_workspace_bytes`, then as the
permute's rank rose from four to six, `FB_RECIPES_PERMUTE_MAX_RANK` (#4303);
`FB_CORE_ABI_VERSION` is 1, that query, `fb_hipblaslt_off`;
`FB_MP2_ABI_VERSION` is 3, the pair energies' launcher,
`fb_mp2_pair_energies`, then as the density phase's two in-place passes
joined, `fb_mp2_amplitudes` and `fb_mp2_density_factors`, then as the
response phase's general pass joined, `fb_mp2_combine_tiles`;
`FB_CI_ABI_VERSION` is 17, the sigma's, then as the solver's joined,
`fb_ci_spin_square`, `fb_ci_spin_diagonal` and `fb_ci_precondition`, then
as the 2-RDM's joined, `fb_ci_rdm_gather_d` and `fb_ci_rdm_assemble`, then
as the 3-RDM's joined, `fb_ci_rdm3_gather`, `fb_ci_rdm3_consume_eri`,
`fb_ci_rdm3_fdm2` and `fb_ci_rdm3_wedge`, then as `fb_ci_rdm3_gather` took
a bra and a ket for the transition 3-RDM, then as one vector's adjoint
joined, `fb_ci_rdm3_wedge_adjoint`, `fb_ci_rdm3_fdm2_adjoint`,
`fb_ci_rdm3_eri_adjoint` and `fb_ci_rdm3_gather_adjoint`, then as
`fb_ci_rdm3_gather_adjoint` took either bar null for the transition
3-RDM's adjoint, then as `fb_ci_gather_d`, `fb_ci_sigma_from_g` and
`fb_ci_diagonal` took a restricted space's tables, an `fb_ci_space`, then
as `fb_ci_spin_square` and `fb_ci_spin_diagonal` took one too, then as
`fb_ci_rdm3_gather_adjoint` became the gather run backwards over the
tile's own links, both bars given and a target for each, then as
`fb_ci_rdm3_gather` took `folded`, the spin-swap triangle's columns, and
`fb_ci_rdm3_fold_pack` joined (#4234), then as the one-hop build's
joined, `fb_ci_rdm3_gather_phi`, `fb_ci_rdm3_pair_index`,
`fb_ci_rdm3_gather_b`, `fb_ci_rdm3_gather_l2` and `fb_ci_rdm3_scatter`,
then as `fb_ci_rdm3_scatter`'s count of tensors was renamed off a launch
shape's word (#4235), then as the pair wedge's `fb_ci_rdm3_rebuild` and
`fb_ci_rdm3_traced_dm2` replaced `fb_ci_rdm3_scatter` and
`fb_ci_rdm3_fold_pack`, and `fb_ci_rdm3_gather_l2` took the wedge's
rows alone (#4236), then as the sigma's string blocks joined,
`fb_ci_gather_d_strings` and `fb_ci_sigma_from_g_strings` (#3126),
then as `fb_ci_rdm_gather_d` took a restricted space's tables (#3470),
then as `fb_ci_rdm3_fdm2` took `transition`, a transition dm3's ca
order (#4425);
`FB_CC_ABI_VERSION` is 3, the coupled-cluster permute-add and the
amplitudes' two divisions, then as the dress phase's unpack of packed
triangles and its dressing by blocks joined, `fb_cc_unpack` and
`fb_cc_dress`, then as the permute-add and the divisions left for the
recipes' library;
`FB_INTEGRALS_ABI_VERSION` is 35, bumped as the kinetic and
nuclear-attraction wrappers with `fb_nuclei_view`, then density fitting's
metric and three-center launchers, joined the overlap, then as the records'
order left (`fb_mmd_order` and its query removed, `fb_mmd_records` taking
no permutation), then as `fb_three_center_class` took a class view for its
bra records instead of a packed buffer, then as the conventional ERI's
launchers joined, then as the dense conventional ERI's, then as density
fitting's pack and gather over the packed shell-pair map, then as the
packed three-center launcher, then as the square three-center launchers,
their cell field count and the symmetrization left, then as the packed
three-center launcher's aux index became spherical, its declaration the
same but its `n_aux` and `dst` another basis's counts, which an older
library would overrun, then as the fully spherical
`fb_three_center_spherical_class` joined, then as the conventional ERI's
launchers, dense and packed, and density fitting's pack left, then as the
overlap, kinetic and nuclear-attraction wrappers and `fb_nuclei_view` left,
which nothing called, then as the metric's launcher, the packed
spherical-aux three-center one (`speri3`'s) and the undressed Schwarz
bound's left, which nothing called, then as `fb_unpack_lower`, the host
steps' unpack of a packed lower triangle, joined, then as the
three-center gradient's `fb_three_center_gradient_class` joined, then as
its uncontracted first derivative's `fb_three_center_derivative_class`
joined, then as
its second derivative's `fb_three_center_hessian_class` joined, then
as `fb_packed_gather_f32` joined, then as the energy's three-center table
and the record bound's reached g (and the aux l = 8), the derivatives
keeping f and i under limits of their own, so an older library would
refuse a class the bindings promise, then as the conventional ERI's
`fb_conventional_eri_class` joined again, over a row batch of the
spherical packed triangle, then as its scatter passes'
`fb_conventional_eri_pass` joined, then as both reached g, then as
`ssxeri3` began adding into its slots and its launcher's sub-cell target
`FB_THREE_CENTER_DERIVATIVE_CELL_TARGET` joined, then as the gradient's
and the Hessian's (`FB_THREE_CENTER_GRADIENT_CELL_TARGET`,
`FB_THREE_CENTER_HESSIAN_CELL_TARGET`) joined, then as
the conventional pass's `add` left, its kernels adding atomically, and
`FB_CONVENTIONAL_SPLIT_TARGET` joined (#2538), then as the
derivatives' tables reached g and l = 8 with the energy's, then as
`ssperi3` began adding into its slots and
`FB_THREE_CENTER_PACKED_CELL_TARGET` joined (#2537), then as
`fb_three_center_derivative_class` took a row window, `row0` and
`n_row` (#2705), then as `fb_three_center_gradient_class` took `n_dens`
densities a launch, up to `FB_THREE_CENTER_GRADIENT_MAX_DENSITIES`
(#2780), then as the third derivative's `fb_three_center_cubic_class`
joined (#2798), then as its tables reached g and l = 8 (#2803), then
as `fb_three_center_hessian_class` took `n_dens` densities a launch, up
to `FB_THREE_CENTER_HESSIAN_MAX_DENSITIES` (#2840), then as the
conventional ERI's one-launch pack, `fb_pack_lower`, joined (#2358);
`FB_LOCALIZATION_ABI_VERSION` is 1, the Pipek-Mezey launchers; `fb-doc-check`'s
`doc_lists.rs` holds these numbers to the headers). The bump is held:
`devtools/rust-bindings.py` records in each module's bindings, beside the
version, a digest of the declarations the header reaches (its own, its
inlined includes' and `fb_launch.h`'s, comments and the version's own
`#define` left out), and refuses, checking or writing, a header whose
declarations have moved from it while the version has not gone up; so
`fb-device-check`'s `bindings.rs` fails, and nothing regenerates past it.
The second entry returns `FB_BACKEND_CUDA` or `FB_BACKEND_HIP`
(`fb_launch.h`), chosen by the compiler's own `__CUDACC__` or `__HIP__`
rather than a definition the build passes. The binding crate's
`check_library()` checks the version against the constant in its committed
bindings and the backend against the CMake build whose C ABI library
`wwr-sys` links. `kernel_lib.rs`, which every binding crate's
`build.rs` includes, reads that backend once from the build's
`CMakeCache.txt`, since wwr's C ABI has no query naming its backend, and
hands it to the crate as `FB_KERNELS_BACKEND`, which the crate reads as a
`fb_kernel_abi::Backend` at compile time. It refuses a mismatch with a
message naming both values. A library built for
the other backend otherwise fails at its first launch, or deep inside wwr,
with nothing naming the cause.

"At load" is the first call, not the dynamic loader: Rust has no load-time
hook short of a linker section an `rlib` may drop, so `check_library()` is a
plain function that a caller runs once before its first launch. The safe
layer runs it at setup: `fb-steps`' bus calls each library's
`check_library()` that the run's steps launch from before the plan is
made, so a mismatch is setup's `GpuRuntime` error and nothing launches. The binding crates' own device cases also run it against the
library built for their card. The comparison itself is
`fb_kernel_abi::check_library`, a function of values passed in, in `fb-kernel-abi`,
a crate that links nothing, so its tests of a mismatched version and
backend run in tier 3. **Each binding crate keeps its own load check**, a
`check_library() -> Result<(), String>` in its `src/lib.rs` that hands its
library's two exports and its bindings' constant to
`fb_kernel_abi::check_library`: the same few lines in every binding crate,
each over its own library's names, so no copied helper, and no macro
writes them. `doc_check/tests/copied_helpers.rs` excepts such a function,
and judges any other `check_library` as it judges every function.

## Layering

```
 Rust      steps on rustflow: the DAG, fork, join, wait, sync; streams, events, memory
   │
 Rust      safe wrapper: owns the arguments' types and lifetimes, checks contracts
   │
 Rust      -sys: FFI bindings, generated from the C header
   │  C ABI
 C++ .cu   launch wrapper: extern "C", picks the launch shape, launches, returns a status
   │       (forked: <module>/kernels/)
 C++ .cu   kernels: hand-written and FelizJueves-generated
```

**A launch wrapper only enqueues.** It takes a stream, device pointers, sizes
and parameters, picks the grid and block, launches, and returns a status. It
never allocates, synchronizes, waits on or records an event, sets the current
device, reads a device value back to the host, opens a profiler range, or
holds state between calls. Fork, join, wait and sync belong to the Rust
layer above, and every allocation to its `Budget`. A wrapper is therefore safe to
call from any thread, and its whole cost is on the stream it was given. The
rule is cheap to keep: a tier-3 test, `fb-device-check`'s
`launch_wrappers.rs`, greps every forked `.cu` and `.cuh` of the workspace for
the runtime's allocation, synchronization, event, copy and device calls, the
grep that produced the zero above.

**And so it is capture-safe by construction.** A function that only
enqueues on the stream it was given can be captured into a graph and
replayed. The two items the "never" list gained are the two that would
break it: a read-back to the host is a synchronization, and a profiler
range belongs to the caller ([`diagnostics.md`](diagnostics.md)). A wrapper
that launches several kernels returns the first failure; what it enqueued
before stays enqueued, which is harmless, because a launch error is not
sticky and a sticky fault stops everything after it anyway.

**The current device is the stream's, and the caller made it so.** A launch
on a stream of a device that is not current fails at the runtime. The
wrapper does not check, because it cannot without a runtime call of its
own; `fb_core_gpu::device`'s `Stream`, `Event` and `GpuResources` make their
device current around every call ("The runtime"), and a safe launch
takes that stream.

**Library calls go straight from Rust through `wwr-sys`.** BLAS, the
solvers, the collectives: WarpWraps' C ABI already covers them, and the
step layer's `fb_core_gpu::device::GpuResources` calls them that way.
Only this tree's own kernels need a C++ wrapper.

**The library's triangular solves are not called.** rocBLAS's `trsm`
takes workspace that grows with the right-hand sides, about a copy of B
when the order is not a multiple of 128, so no fixed handle workspace
covers it and a call past it allocates outside the budget; the
solvers' `potrs` and `getrs` are that trsm underneath. So
`GpuResources` binds no library `trsm`, and a triangular solve is
`fb_recipes::trsm`, the C++ `cpp-final:src/recipes/trsm`: blocked, each
diagonal block by a shared-memory kernel of `libfb_recipes_kernels.so`
and the update between blocks a gemm, with one right-hand side the
library's `trsv`, which takes no workspace on either backend. It is a
plain call on the handle's stream that enqueues, takes no workspace of
its own, and has the library call's signature. One code path on both
backends, so CUDA runs it too. `fb-doc-check` holds it
(`tests/source_rules.rs`): no source of the workspace names a `wwr-sys`
`trsm`, `potrs` or `getrs`.

**A GPU's library handles are its `GpuResources`, made in setup.** One
per GPU, behind a `Mutex` whose guard a step's body and its `write` are handed,
never made inside a step; its stream is set once, at creation, and its BLAS workspace,
which cuBLAS and hipBLAS would otherwise allocate for themselves, is a
`DeviceBuf` the final node allocates and binds once, kept until the handles
are destroyed, so a run allocates nothing through a library either
([`memory.md`](memory.md), "The budget"; "The runtime" below). A
step that changes a handle's state (its pointer mode) sets it back before
it releases the guard.

**Rust never launches a kernel itself.** The C ABI exports a launch call
(`wwr_launch_kernel_ex_c`), so Rust could take a kernel's address and launch
it. It does not, because the block and the dispatch belong with the kernel
(below), and moving them to Rust would put the generated tables into the ABI.
clippy's `disallowed_methods` holds it: `wwr_launch_kernel_ex_c` is listed
in `clippy.toml`, and no site allows it.

## From bridge to C ABI

What changes when a C++ bridge header is forked into the workspace as the C header
the bindings are generated from. The forked `mmd.h`
and `trsm.h` follow this table:

| The C++ tree's bridge | The forked C header |
|---|---|
| `namespace free_breakfast::device { wwrError_t mmd_records(...) }` | `extern "C" fb_launch_status fb_mmd_records(...)`, the module's name as the prefix |
| `wwr::wwrStream_t`, a vendor type behind a wwr alias | `wwr_stream`, the C ABI's `void *`, which Rust already holds for every stream |
| `wwr::wwrError_t`, the vendor's error enum | `fb_launch_status`, "Statuses" below |
| `const PrimitivePairClassView &` | `const fb_primitive_pair_class_view *` |
| `template <typename Z, typename R> phase_scale(...)` | One entry per instantiation, the element named by a suffix: `fb_phase_scale_c128_f64` |
| `[[nodiscard]]` | Nothing at the ABI; the safe wrapper returns `Result`, which is `#[must_use]` |
| `bool` | `bool`: C99's `_Bool` and Rust's `bool` share an ABI |
| `int32_t` counts and indices | `int32_t`, unchanged; `size_t` is the one other integer, for bytes |
| Scratch arrays whose lengths the doc comment states | One scratch pointer, sized by a workspace query, "Scratch" below |

**One C header per module.** Each module has one header,
`<module>/kernels/fb_<module>.h` (`fb_recipes.h`, `fb_integrals.h`),
that includes its wrappers' C headers, and that is the file
`devtools/rust-bindings.py` reads, so there is one bindings file per shared
object and the two are versioned together. The plain-C vocabulary every
library shares, `fb_launch_status`, its values, `FB_DEVICE_ALIGNMENT` and
`fb_backend`, is `device_headers/fb_launch.h`, and it has one Rust
home: the script binds it once, into `fb-kernel-abi`'s generated
`bindings.rs`, and does not inline it into a module's bindings, which open
with a `pub use fb_kernel_abi::{…}` of its names instead, so each binding
crate still offers them and a new library adds no copy. There
`fb_launch_status` is `LaunchStatus`, a newtype ("Statuses" below), and
`fb_backend` stays the integer a library returns, read by value as
`fb_kernel_abi::Backend`. The two integer types are the bridges'
own: every count, index and momentum is an `int32_t`, and bytes, which only
the workspace queries and the budget speak, are `size_t`.

The seven template bridges, none forked yet, are `recipes`'
element-generic kernels (`abs_at`, `complex_cast`, `expm`, `einsum`, `cg_unitary`, `inverse_sqrt`,
`polynomial_roots`). A C ABI cannot export a template, so each explicit
instantiation becomes its own entry, the pattern WarpWraps' C ABI set for its
own device templates (`extension_random_normal`, `wrappers_*`: one
monomorphised `extern "C"` thunk per instantiation, the type in a suffix).
The instantiation list is the source: the entries are generated from it, so
none is invented and none dropped.

The views and parameter structs cross as they are, by pointer from host
memory. `PrimitivePairClassView`, `PrimitivePairSource` and
`PrimitivePairRecords` are forked as
`fb_primitive_pair_class_view`, `fb_primitive_pair_source` and
`fb_primitive_pair_records`, the same
fields in the same order. The CI `Replacement` and `EinsumPlan` are integers and
pointers already, and `EinsumPlan` already carries the `static_assert` that
it is trivially copyable and standard-layout "because it crosses the bridge
by value". "Shared types" below makes that the rule.

## Launch shape and dispatch

**The launch shape stays with the kernel.** The wrapper picks the grid and
block from the problem's dimensions, because the block belongs next to the
kernel that assumes it: `kFourWarps` is `4 * WWR_WARP_SIZE`, and a
FelizJueves unit emitted with a fixed block has shared arrays sized for
exactly that block, its header saying "launch with exactly that block". The
warp width itself is a configure-time define on both sides of the kernel
(`WWR_WARP_SIZE`, mirrored into `FJ_WAVEFRONT`), chosen when the backend is.
Rust passes dimensions, never a block size, and never learns the warp width.

**Dispatch on angular momentum stays in C++.** FelizJueves emits, for each
kernel family, one unit per class and a header with the template's primary
declared but defined nowhere, each class's specialization declared, and a
dispatch table `<template>_kernels[la][lb]` over them. A class whose unit is
not compiled in fails to link, so the table cannot name a kernel that does
not exist. The launcher indexes the table with the run-time `la` and `lb`,
and refuses a pair outside it. That is the one refusal a wrapper owns
("Statuses"). The alternative, `const` generics in Rust selecting the kernel,
would need one C entry per class, 1205 of them in `integrals` alone, and
would move the emitter's table into the ABI. `const` generics still have a
place above the wrapper: a shell type carrying its `l` at tier 1 is lowered
to an integer at the call.

**The table's limit is a constant the header exports.** The C++ launchers
`static_assert` their table's extent against a constant in the bridge
(`kPairBoundMaxMomentum`, `kRecordBoundMaxMomentum`), because a host module
unit cannot include the `.cu`'s table. The forked C headers export it
instead (`FB_RECORD_BOUND_MAX_MOMENTUM`, `FB_THREE_CENTER_MAX_MOMENTUM`,
`FB_THREE_CENTER_AUX_MAX_MOMENTUM`, and the derivatives' own
`FB_THREE_CENTER_DERIVATIVE_MAX_MOMENTUM` and
`FB_THREE_CENTER_DERIVATIVE_AUX_MAX_MOMENTUM`, equal to the energy's), each
`.cu` asserts it against its table, the
bindings carry it as a Rust `const`, and the safe wrapper can refuse an
unsupported momentum before the call, at tier 2, with the same number the
kernel was built from.

## Deep contractions

A probe (#2527), measured, not decided: the three-center families give a
cell, one shell pair against one aux shell, to one thread (`ssperi3`,
`ssgeri3`, `ssxeri3`) or one warp (`ssd2eri3`), and the conventional ERI
gives a task, one bra pair against one ket pair, to one thread a
spherical bra row (`seri`, `sxeri`). Each loops over its primitive
products in that thread. A deep general contraction, Zn's cc-pVDZ s
shells at 20 primitives against an acCD aux shell of up to 33, puts
400 × 33 record products in one thread, and a molecule with one such atom
has few such cells: the slowest launch is 48 threads on a card of 68 SMs.
The derivative families' tables, the probe and its systems are
[`measured/hessian.md`](measured/hessian.md), "Deep contractions"; the energy's and the
conventional ERI's are here, with the families' writes and the
recommendation. The J/K pass reads B through BLAS and has no cell, so
the cost does not reach it.

**The energy's B build, `ssperi3`**, every class's launch over every
shell pair, unscreened, on the RTX 3080; time only, measured before the
kernel accumulated (below):

| System | Whole | Budget | Slowest launch whole | Its budget |
|---|---|---|---|---|
| ZnH₂, cc-pVDZ / cc-pVDZ-acCD-6-6 | 9.62 s | 0.22 s | `⟨2,2,4⟩`, 48 cells, 0.64 s | 70,656 cells, 0.0043 s |
| Zn(gly)₂, the same sets | 12.2 s | 2.14 s | `⟨2,2,3⟩`, 2,730 cells, 0.67 s | 97,050 cells, 0.012 s |
| gly5, cc-pVDZ / cc-pVDZ-JKFIT | 0.52 s | 0.50 s | `⟨0,0,0⟩`, 1,321,334 cells, 0.076 s | unchanged |

**The conventional ERI**, timed through the binary (`[scf]`, `[eri] mode = "conventional"`, the `eri` step's run in
`timing.json`, which holds the build and its host packing), not a launch
at a time: ZnH₂ in cc-pVDZ, 53 AOs, 90.7 s; Zn(gly)₂, 223 AOs, 628 s;
benzene (`tests/data/benzene.xyz`), 114 AOs and no deep contraction,
5.4 s, the control. A task is one bra pair against one ket pair, a thread
a spherical bra row, and every thread runs the task's whole bra × ket
record products: a Zn s–s pair against itself is one thread over
160,000 primitive quartets. That one thread is a floor no batch width
moves, which is why ZnH₂'s 231 shell pairs take seventeen times
benzene's 1,485.

**Which kernels overwrite.** A split is exact only where a cell adds into
its output; a kernel whose cell zeroes its slots and stores into them
cannot have two sub-cells on one slot.

| Kernel | A cell's write | Split as it is |
|---|---|---|
| `ssgeri3` | `atomicAdd` into G's `3 n_atom` | exact |
| `ssd2eri3` | `atomicAdd` into H's `(3 n_atom)²`, lane 0 after the warp's reduction | exact |
| `ssxeri3` | `atomicAdd` into its `(m, n)` and `(n, m)` slots over its aux columns, which the caller zeroes (#2535) | exact |
| `ssperi3` | `atomicAdd` into its packed slots, a diagonal pair's mirror with each add, which the caller zeroes (#2537) | exact |
| `seri` | `atomicAdd` into the packed rows, which the caller zeroes (#2538) | exact |
| `sxeri` | the same, each pass adding onto the batch zeroed before its slab's first | exact |

**Which starve when split.** `ssd2eri3` alone is a warp a cell, and it
gains 3 times where the thread families gain 75 to 150: split, it is
bound by the FP64 pipe, not starved. Every class holds 255 registers a
thread, so an SM keeps 8 of its one-warp blocks (the register limit, not
the 16-block one), and its FP64 pipe is 63 to 72% busy
([`measured/hessian.md`](measured/hessian.md), "Deep contractions"). Its gly5 launches of
246,030 and 795,497 shallow cells take the 1.7 s a split ZnH₂ launch does.
What moved it is fewer FP64 instructions a cell (item 4, #2541).

**The recommendation.** For the user's scope decision, in the order
that unblocks the most: item 1 is one workspace PR; items 2, 3 and 5 are
a FelizJueves PR each, then a workspace PR that regenerates the kernels
and splits; item 4 is FelizJueves alone. gly5 loses nothing under the
budget split in any family (within 3%, and `ssxeri3` gains 2 times
there), since its cells are shallow and its launches already wide.

1. **The split, in the workspace alone, for `ssgeri3` and `ssd2eri3`**
   (the gradient's and the explicit Hessian's launches,
   `integrals/gpu/src/df_eri/gradient.rs`'s `launch_batch`). Each cell
   `(pair, aux shell)` is written as its sub-cells: over the launch,
   `W = max(1, ⌈Σ n_bra n_aux / T⌉)`; a cell of `n_bra n_aux ≤ W` stays
   whole; otherwise its aux record range is cut into
   `k_a = min(n_aux, ⌈n_bra n_aux / W⌉)` near-equal ranges, then its bra
   range into `k_b = min(n_bra, ⌈n_bra ⌈n_aux / k_a⌉ / W⌉)`, every other
   field copied. `n_bra` is the kept pair's record count (its `[i32; 6]`'s
   first two fields), `n_aux` the aux shell's (`aux_rec[s + 1] -
   aux_rec[s]`). The count is a host function of those two and `W`, and
   a launch's sub-cells are at most `n_cell + 4 T` (measured under
   `n_cell + T`), up to 16 MB of cells at ten fields. Built (#2534) in
   `df_eri/split.rs`, which the other families' splits share, the cells
   do not size the batch: the aux batch width is cut to hold the whole
   cells, as before, and a launch's sub-cells go up and launch in runs of
   as many as the room left at that width holds, up to the largest
   launch's, one after the other on the stream: a small molecule's ERI
   staging is small (water's pinned staging in cc-pVDZ is 0.6 MB, its
   largest launch split 0.8 MB), and a kernel that adds is exact over any
   runs. `T` is the kernel's,
   not Rust's: the launch shape stays with the kernel ("Launch shape and
   dispatch"), so each launcher's header exports its target as a constant
   beside its momentum limits (`FB_THREE_CENTER_GRADIENT_CELL_TARGET`,
   100,000, about the RTX 3080's 104,448 resident threads, and
   `FB_THREE_CENTER_HESSIAN_CELL_TARGET`, 3,125 cells of a warp), and the
   bindings carry it. Measured: the ZnH₂ gradient's kernels 151.6 s to
   2.0 s, Zn(gly)₂'s 158.6 s to 10.8 s, agreeing with the whole cells to
   6e-13 of the largest element; the Hessian's, ZnH₂'s 80 s to 25 s and
   Zn(gly)₂'s 207 s to 155 s, to 2e-10. No FelizJueves change. PR 2530's
   ZnH₂ cc-pVTZ gradient should fall from 340 s to tens of seconds (its
   generator's one-aux-record cells already gave 34 s); its Hessian gains
   at most the 3 times above until item 4.
2. **`ssxeri3` accumulates** (FelizJueves, then the workspace).
   `felizjueves/gradient/kernel_xeri3.py`'s `build_xeri3_kernel` drops
   the cell's zeroing of its slots and stores with `atomicAdd`,
   regenerated by `tools/emit/df_gradient_kernels.py`; its doc's "plain
   stores, no atomic" goes. The caller already zeroes the block
   (`jk_derivative.rs`'s `derivative_block`, `up.zero` over the block or
   its rows), so the workspace adds only item 1's split there, through
   `block_sizes`'s `launches` for its sizing, which reaches the
   derivative J/K and the Hessian's cross terms (`hessian.rs`). Measured,
   time only: ZnH₂'s blocks 204 s to 2.0 s, Zn(gly)₂'s 485 s to 15 s,
   gly5's 5.8 s to 3.0 s. Built (#2535, FelizJueves#783): the launcher
   exports `FB_THREE_CENTER_DERIVATIVE_CELL_TARGET`, and with the atomics
   ZnH₂'s blocks take 2.25 s split and gly5's 2.94 s
   ([`measured/hessian.md`](measured/hessian.md), "Deep contractions").
3. **`ssperi3` accumulates** (FelizJueves, then the workspace).
   `felizjueves/eri/density_fit/kernel_eri3.py`'s packed kernel
   (`_packed_kernel`, `_packed_body`) drops the cell's zeroing, adds with
   `atomicAdd`, and moves a diagonal pair's mirror from the cell's end
   into each sub-cell's own adds (a sub-cell writes both `(a, b)` and
   `(b, a)` of its partial sum, `a > b`), regenerated by
   `tools/emit/packed_three_center_kernels.py`. The build
   (`builder.rs`'s `launch`) then zeroes every batch, not only one with a
   dropped pair, and splits as item 1; `layout.rs`'s `ring_layout` sizes
   each momentum's `h_cells` region by the sub-cells. Measured, time only:
   ZnH₂'s B kernels 9.6 s to 0.22 s, Zn(gly)₂'s 12.2 s to 2.1 s, once a
   calculation. Built (#2537, FelizJueves#785): every packed form adds,
   and the launcher exports `FB_THREE_CENTER_PACKED_CELL_TARGET`. As in
   item 1, the cells do not size the batch: the pair batch width is cut
   to hold the whole cells (`ring_layout` at a slot of 0), and the build
   then takes the largest run of sub-cells the ERI buffer and its pinned
   staging hold at that width (`build_slot`). Each momentum's launch goes
   in runs of at most that many, its pinned region rewritten once the
   run before it has gone up. On the RTX 3080 the `eri` step's run takes
   9.3 s → 0.30 s for ZnH₂ and 1.03 s → 1.00 s for gly5, and the
   energies agree to 1e-12 hartree.
4. **`ssd2eri3`'s mapping: measured, no gain** (#2536). Neither lever
   moves it: the lanes forming a bra record's E tables an axis a lane
   gains 5% at the seven warp-shared classes and nothing on a pass, and
   several cells a block cannot raise occupancy, which 255 registers a
   thread hold at 8 warps an SM whatever the block. Every class in the
   warp-shared tower or the spanning windows is slower
   ([`measured/hessian.md`](measured/hessian.md), "Deep contractions"). Item 1 cannot
   reach this cost either: Zn(gly)₂'s explicit Hessian kernels stay at
   155 s split, its `⟨1,1,2⟩` 13 s at any split. What could is fewer
   FP64 instructions a cell or fewer registers a thread (#2541, built):
   - **A register cap loses.** `-maxrregcount` 192, 168 or 128 on the
     `ssd2eri3` units alone, for 10, 12 or 16 warps an SM against 8, is
     1 to 14% slower split and up to 1.4 times whole, on every system:
     the kernel spills at 255 already, and the cap trades the warps for
     local-memory traffic the FP64 pipe cannot use. Not shipped, and no
     unit of any family carries a register cap.
   - **A record pair a lane wins** (FelizJueves#786, regenerated). The
     per-item form repeats a (bra record, aux record) pair's bra tables
     and tower in each of its `n_q n_a` items; in a cell of at least a
     warp's worth of pairs a lane now takes whole pairs, forms them once
     and loops the rows, and a shallower cell runs as before. The
     emitter chooses by class, `la ≥ 1` or `lb = 0` among the per-item
     classes, 31 of the 135; nothing in the workspace selects it, and
     the kernels' interface and `FB_INTEGRALS_ABI_VERSION` are unchanged.
     The split pass on the RTX 3080: ZnH₂ 25.7 s to 17.9 s, Zn(gly)₂
     152.7 s to 102.0 s, gly5 17.7 s to 17.3 s; the stacks and the
     classes are [`measured/hessian.md`](measured/hessian.md), "Deep contractions".
5. **The conventional ERI accumulates, then its pairs split**
   (#2538, done). `felizjueves/eri/full_eri/kernel_eri.py`'s `seri` and
   its scatter `sxeri` add every term with `atomicAdd` (FelizJueves's
   THE ACCUMULATION), the scatter's `add` gone, regenerated by
   `tools/emit/conventional_kernels.py`; the build already zeroed each
   row batch before its slab's first pass (`integrals/gpu/src/conventional/build.rs`),
   and the triangle pass (`pass.rs`) reads the slabs and launches no
   scatter. The split goes into the pair tables, not the kernel: a
   launch's kept tasks, staged by `pass_tasks` over whole pairs (so
   "each ket pair at or before the bra pair" holds of whole pairs and a
   sub-pair pair is neither lost nor named twice), are planned by
   `build.rs`'s `plan_split`. Over the launch, `W = max(1, ⌈Σ n_bra
   n_ket / T⌉)` at the kernel's target `T`,
   `FB_CONVENTIONAL_SPLIT_TARGET` (10,000 sub-tasks); a pair a kept task
   names with more than `cap = ⌈√W⌉` records is cut into `⌈n / cap⌉`
   near-equal sub-pairs, each a row of `FB_CONVENTIONAL_PAIR_FIELDS` with
   the pair's offsets and a sub-range of its records, `cap` doubled until
   the sub-tasks are at most `T` more than the tasks; each task is then
   named once per sub-pair of its bra and of its ket, its roles copied
   (`write_split`). The sub-pairs of a table are so at most `T` more than
   its pairs, and the build's layout sizes each launch's device tables
   and each batch's pinned ones by that. The probe, the Coulomb pass over
   ZnH₂'s whole triangle a class pair at a time on the RTX 3080 with the
   pairs cut toward `T` (time only, before the kernels added): 34.6 s
   whole, 3.7 s at `T` = 10,000, 3.2 s at 30,000, 3.1 s at 100,000;
   `(sp|pp)` 1.5 s whole and 0.38 s at 10,000.

## Scratch: the workspace query

**The C++ tree has no query.** A launcher that needs scratch takes it as
explicit arrays whose lengths live in its doc comment: the merge sort's
`keys_alt` and `values_alt` are "n long, touched only past one tile";
`pick_lowest`'s scratch is `kCiLowestScratch` 64-bit words; `sort_bounds`
takes four `n_rec`-long arrays. The sizes are correct and unenforced, which is
the footprint problem the programming model names, one level down.

**Every forked launcher that takes scratch gets a query,
`fb_<launcher>_workspace_bytes(dims)`.** None forked so far takes scratch;
the first launcher with a query is the workspace's own `fb_hessenberg_qr`.
The query is a plain host function in the same header, pure in its
dimensions, and it returns the bytes of one buffer the wrapper partitions
internally, with each piece aligned as the kernel
needs. The step's `mem_budget` calls it and declares that amount as
scratch, the body carves it from its `Lease`, and the wrapper receives one pointer and its length. A size that is a fixed
constant is exported as a constant instead, and the bindings carry it across.

**Pure in dimensions means two things.** First, no runtime call inside: the
query runs on the host in budget mode, where a dry budget has no
device. Second, if a kernel's scratch depends on the device, say an SM count
for a persistent grid, that count is one of its dimensions, and Rust passes
it: a step's GPUs are fixed before budget mode. The query is
checked at tier 4 by handing the wrapper exactly the bytes it asked for under
`memcheck` ([`testing.md`](testing.md), "The C++ boundary").

**Alignment is part of the kernel's contract.** In the C++ tree every buffer a
launcher receives came from the pool, whose allocations are 256-byte
aligned, and nothing had to say so. Under a packed scratch region the
packer decides where a carve starts inside a slab ([`memory.md`](memory.md),
"Step scratch"), so the alignment a kernel assumes must be stated. The C
header exports it, one tree-wide `FB_DEVICE_ALIGNMENT` unless a kernel needs
more, and the safe wrapper checks each pointer against it at tier 2. The
workspace query's internal partitioning follows the same constant, so a
wrapper never assumes more of its scratch than it was given.

**A vendor library's query is not pure, so its answer is a dimension.**
cuSOLVER's and hipSOLVER's `*_bufferSize` take a handle, which a
dry budget does not have, and the answer can differ between
backends and library versions. So the orthogonalizer step does what the
C++ `diagonalize_footprint(lwork)` already does: it asks
`GpuResources::syevd_lwork` on GPU 0's handle at budgeting and lays out
its `syevd` work at exactly that many doubles. A number too small is the
solver's refused argument, a negative flag, which the call returns as
`GpuRuntime`.

## Statuses

A launch wrapper returns `fb_launch_status`, an `int32_t` on the wire (a C
enum's width is not fixed), in three ranges:

| Value | Meaning | On the Rust side |
|---|---|---|
| `0` | Success | `Ok(())` |
| `> 0` | The runtime's launch error, as the C ABI's `wwr_status` | The same `GpuRuntime` error as every other wwr call's (`fb_core_gpu::device`'s statuses), with `wwr_status`'s names |
| `< 0` | The wrapper's own refusal: `FB_LAUNCH_UNSUPPORTED` (no kernel for these momenta), `FB_LAUNCH_INVALID_ARGUMENT` (a count not positive, a null pointer) | `ErrorKind::Unsupported`, `ErrorKind::InvalidConfig` |

**The vendor code never crosses.** After the launch the wrapper calls the C
ABI's own `wwr_get_last_error()`, which returns `wwr_status` already mapped,
rather than wwr's C++ `wwrGetLastError()`, which returns the vendor's enum.
The wrapper therefore holds no mapping table, and the names Rust sees are the
ones every other `wwr-sys` call produces.

**Refusals and launch errors are separated.** In the C++ tree both come back as
`wwrErrorInvalidValue`: a launcher refusing a non-positive count returns the
same code the runtime returns for a bad launch. The negative range splits
them, so that an unsupported momentum reaches Rust as `Unsupported` through
the whole stack and is tested as such from Rust.

**Out of memory at a launch names the kernel stack.** A launch allocates
nothing but the kernel's stack, which no budget counts
([`memory.md`](memory.md), "Caps and margins"), so when the positive range
holds `wwr_status`'s out-of-memory member the error says so after the
status's name, on either backend: the kernel stack is the likely cause, and
the remedy is a lower device cap or `[eri] mem_per_gpu`, or
`GPU_MAX_HW_QUEUES` on HIP. The text is `fb_kernel_abi::launch_status`'s,
pinned by its tier-3 test, and no other status carries it.

**One bridge names the positive range.** `fb_core_gpu::device::launch_status`
hands `fb_kernel_abi::launch_status` the runtime's statuses and its
out-of-memory code, and every safe launch calls it: the recipes
(`fb-recipes`) and the other binding crates' safe calls.

**A kernel's own fault is not a launch status.** It surfaces at the next
synchronization, which the step's wrapper owns, and it is sticky: the device
accepts no more launches. [`diagnostics.md`](diagnostics.md) has how a sticky
fault is reported once and stops launches on its device.

On the Rust side the integer is `fb_kernel_abi::LaunchStatus`, a
`#[repr(transparent)]` newtype over it that the extern functions return, so
a launch status cannot be passed where a `wwr_status` or a count is wanted.
It is converted by value, in `fb_kernel_abi::launch_status`, never made into
a Rust `enum`, so a value Rust does not know is an error rather than
undefined behaviour. The Rust list is the C list: its constants are
generated from `fb_launch.h`, the conversion names them rather than their
numbers, and the tier-3 test that regenerates the bindings fails on a
difference.

## Shared types

A type crosses the boundary as data when both sides read its fields: a
primitive-pair view, a shell's exponents and coefficients, a pair list. Such
a type has one source, a C header:

- **The header is plain C.** No templates, no vendor types, no layout that
  depends on the backend. The crate learned the last rule the hard way:
  `wwrDeviceProp` differs between CUDA and ROCm and could not be mirrored,
  and `MemPoolProps` happens to match and had to be checked by hand against
  both vendors' headers.
- **The C++ bridge's view headers are already this,** in C++ spelling.
  `primitive_pair_class_view.h` is included by the `.cu` and by the module's
  global module fragment as "the single definition"; its fork in
  `integrals/kernels/` is the same fields in the same order, as a C
  `typedef struct`, and loses nothing.
- **Rust's `#[repr(C)]` mirror is generated** by `devtools/rust-bindings.py`,
  never written by hand.
- **Layout is checked on both sides.** Rust gets `const` assertions of
  `size_of`, `align_of` and each field's `offset_of` (tier 1); C++ gets the
  `static_assert`s `EinsumPlan` already has.
- **Only some modules need this.** A module whose wrappers take only pointers
  and integers has no shared type and no compatibility layer.

**Constants are the one shared header that is not plain C.** The C++
tree's `constants.h` is included by eleven launchers, and it is templates
over the element type with explicit specializations for the two complex
types, so it cannot be mirrored as it stands. Its fork in
`device_headers/` holds only `kPi<T>` today, which no wrapper passes
across, so nothing is mirrored yet. When a number must cross, the split is: a plain-C `fb_constants.h` of object-like
macros holds the numbers that both sides need (the physical constants, the
unit conversions, `π`), `constants.h` defines its templates from those
macros, and the bindings script turns the same macros into Rust `const`s. One source,
two spellings, no copy. The typed literals (`kOne<T>`, `kImaginaryUnit<T>`)
are a convenience for passing a scalar by address to BLAS and have no Rust
counterpart.

A `.cuh` that is C++ only (templates, device functions, `block_params.h`,
`primitives.h`) stays below the C ABI and is never mirrored.

## The safe wrapper

The generated bindings' functions are `unsafe` because the C side trusts its
pointers and lengths. The safe wrapper above it is where the bridges' doc
comments become checks, and which kind of check each becomes follows
[`testing.md`](testing.md), "Contracts are part of the spec": what the
launch's memory safety rests on is checked in every build, and what only its
correctness rests on is a contract.

- **Buffers are typed slices with lengths, and the lengths are checked in
  every build.** A device slice knows its length and
  element type, so "`bound` is `n_rec` long, written whole" is a check on
  the length, not a sentence. A release build that skipped it would let the
  kernel read or write past the buffer, so it is always on, as is an extent
  that must fit the kernel's 32-bit index (`n²` for an `n × n` matrix): a
  `#[requires]` on the arguments, written with `fb_core`'s value checks
  so a tripped one prints the lengths it compares
  (`#[requires(eq!(dst.len(), src.len()), "the two slices are one length")]`,
  `fits_i32!(n.checked_mul(n))`, checked so it never wraps), and an
  `assert!` named in the wrapper's `# Panics` only for state the body
  produces, a recomputation too long for an attribute, or a private
  helper called once per operand whose message names that operand
  ([`testing.md`](testing.md), "Contracts are part of the spec").
- **What the kernel trusts in device data travels as a type, or is the
  call's own upload.** A kernel that follows indices in device memory (a
  record's shells, a cell's record ranges and destination, a packed
  column's row and column, an atom's AO offsets) cannot have them checked
  there by the host. So the safe call takes them on the host, checks each
  against what it indexes, and uploads them itself before the launch
  (`fb_integrals_sys::mmd_records`, `three_center_spherical_class`,
  `fb_localization_sys::pm_populations`), or a type only
  the call that wrote the device bytes makes holds them, in private fields,
  for the launch that trusts them (`fb_localization_sys::Schedule`, from
  `pm_schedule`, which `pm_sweep`'s pair kernel reads; that kernel then
  writes the partners the rotations read, in the caller's slice, on the
  same stream; `fb_integrals_sys::GatherTables`, from `gather_tables`,
  which holds the stream it uploaded on too, so every `packed_gather`
  through it launches behind the upload, and a J/K pass checks and
  uploads its tables once a ring buffer rather than once a batch). A raw `fb_primitive_pair_class_view`, which anyone can fill
  with any pointers, never reaches a safe call. A call's view carries the
  record fields its kernel reads and null for the rest.
- **Non-overlap is checked from offsets.** "No array may overlap another" is
  decidable from the slices' offsets at tier 2.
- **Correctness-only rules are `debug_requires`.** `la <= lb` for a basis's
  own class, a momentum within the exported table limit (the launcher
  refuses one outside it with a status, so it is never memory-unsafe), a
  count positive. Where such a contract bounds an integer argument or a
  slice's length and the wrapper's body holds the `unsafe` call, a
  `// RELEASE:` comment directly above it names what holds the bound in a
  release build: where a launcher refuses an argument out of range as
  `FB_LAUNCH_INVALID_ARGUMENT`, as `fb-recipes`' `fb_diis_solve` does `m`,
  `ld` and `newest` past `FB_DIIS_SOLVE_MAX_DIM`, the comment names that.
- **The stream's device is current**, a `debug_requires` too.

Nothing the safe wrapper checks costs a device call, and every check it makes
is one the C++ caller today makes by reading the header.

The wrapper lives in the binding crate itself, beside the generated
bindings: that crate is already allowed `unsafe`, and none is published, so
the usual split of a `-sys` crate from its safe one buys nothing. The
recipes' are `fb-recipes`' functions, beside its bindings like any other,
which take the guard for its stream and handles ("The runtime"). A type that
carries what a kernel trusts lives in the crate whose call makes it,
since a type is unforgeable only inside the crate that defines it.

## The runtime

The step layer ([`programming_model.md`](programming_model.md), "Steps
on rustflow"; [`memory.md`](memory.md), "The budget") runs on the layer
above. Its runtime is `fb_core_gpu::device`, written over `wwr-sys`,
`fb-kernel-abi`'s
launch status and the device-free core (`fb-core`), and nothing else of the workspace. It holds the current device (`ScopedDevice`),
`device_count` and `memory` (a device's free and total bytes, read for the
budget's default cap before anything runs), `Stream`, `ForkStream`,
`Event`, the copies and fills a stream enqueues, device slices, each
GPU's `GpuResources`, and `reduce`, the collectives' sum across the run's
GPUs onto one of them.

- **Each call makes its stream's device current.** A `Stream` and an
  `Event` keep their device, and every method holds a `ScopedDevice` on it
  for the call, so the layer above's "the caller made it so" is no
  precondition here: a step's thread, or a GPU's thread of a fan-out, may
  have any device current.
- **A create aborts; an enqueue, a sync or a query is a value.** Making a
  stream, an event or a device current aborts at the caller's line, as
  every create does ([`diagnostics.md`](diagnostics.md), "Allocation is a
  planning-time error"); the rest return the runtime's
  status as a `Status`, a `GpuRuntime` error naming it, out of memory
  included, since an `Allocation` error is a value only where the budget
  refuses a plan.
- **A failed call names itself, and a test can make one fail.** The
  error of a runtime, BLAS or dense-solver call is `<call>: <status>`:
  a runtime call named by its C ABI function (`wwr_memcpy_async: …`,
  `wwr_malloc: …`, with the bytes as its context), a library call by
  its wrapper's name (`gemm: …`, `syevd: …`). No healthy card takes
  those arms, so each such call passes through one seam,
  `fb_core_gpu::device::fault`: `fault::inject(call, status)` makes the
  next call of that name, on any thread, return `status` without being
  made, nothing enqueued, allocated or created, as when the library
  refuses; the fault is the process's and taken once. The seam is in a
  test build alone: `cfg(test)` for the crate's own tests, and
  `fb-core-gpu`'s `test-support` feature, which only a dependent's
  dev-dependency turns on (`fb-steps`'), for theirs. Every other build
  has the plain call in its place and no item of the seam, which a
  test holds over the feature graph of every member's build without
  its dev-dependencies, the binary's release build among them. A kernel
  launch passes through it too, named by its wrapper's C ABI function
  (`fb_inverse_sqrt`, `fb_pm_populations`, the part of the error's name
  before its class): `launch_status` takes the launch as a closure and
  makes it only when no fault stands in, a `LaunchStatus` of the
  header's or, for a launch error, one of a runtime code, which
  `LaunchStatus::from_code` makes behind `fb-kernel-abi`'s own
  `test-support` feature, turned on by `fb-core-gpu`'s dev-dependency
  alone and held out of every other build the same way. So does a collective, named as its error names it (`ccl
  reduce`, `ccl group_start`). A test's own fixtures call the runtime
  directly, so they never take a fault meant for the code under test.
- **The slices are the layer above's, again.** `DeviceSlice` and
  `DeviceSliceMut` carry the same promise; `part` and `part_mut` cut
  runs (`Part`, `PartMut`) from them, and the recipes
  `split_at_mut`, each cut an always-on contract at the caller's line,
  as "The safe wrapper" has it.
  The copies' lengths are always-on contracts too: the device end sets a
  copy's length, so `upload` reads the head of a longer host end,
  `download` writes the head of a longer one, and `copy_device` writes the
  head of a longer destination. `copy_2d`, a column-major matrix copied
  between two leading dimensions, holds each end to the matrix's extent
  at its own leading dimension, each leading dimension to at least the
  rows.
- **The host end of a copy is a `HostSlice`, handed over by value, and
  the copy's `Pending` holds it until its wait.** The scope: only the
  host end of a host↔device copy has a `Pending`, and only for that copy.
  Device buffers never do: kernels, `copy_device`, `copy_2d` and `fill`
  take them by `&` or `&mut`, and the step-end sync keeps them alive.
  Order from one
  stream to another is a `ForkStream`'s fork or join, never a `Pending`.
  The reason: an asynchronous copy keeps a raw pointer into host memory
  after the call returns, so a borrow that ended with the call would let
  safe code rewrite or free memory a copy still reads or writes, which is
  unsound; an event cannot help, since it orders the GPU, not the host.
  So `upload` and `download` take the host end by value and return a
  `Pending`, which holds it and an event recorded on the stream after
  the copy (timing disabled). The wait: `Pending::sync` waits on that
  event, so for the copy and what the stream held before it, never for
  work enqueued after, and hands the host end back. Several copies on one
  stream read together are one wait: `Pending::join` makes one `Pending`
  of two, holding both host ends (`a.join(b)?.sync()` is `(A, B)`), and
  `Pending::join_all` one of a first and a list (`(A, Vec<B>)`), each
  with a fresh event recorded after them all, so it covers every copy
  whatever order they were given in; an always-on contract refuses a join
  of copies on two streams. The cost is an event made, recorded and destroyed
  per `Pending`, a few µs; nothing pools them. Safe code cannot touch the
  bytes mid-copy: the value is the `Pending`'s (a `compile_fail,E0382`
  doctest on `PinnedBuf`). A `Pending` dropped unsynced leaks its host
  end, never freeing memory a copy may use, which for a lease's tenant
  costs nothing, its bytes the step's until the step-end sync;
  `mem::forget` leaks it the same way. A reference is no host end, since its borrow ends when it is
  dropped or forgotten: the memory's owner (the budget's pinned and heap
  buffers, a lease's pinned tenant) promises in an `unsafe impl` that only
  the value reaches the bytes, and that a leaked one leaves them valid and
  unreached until the work enqueued while it lived has finished. A ring
  that rewrites a buffer's host end once the copy that read it has run
  gives each buffer a stream of its own, so the wait on its `Pending` is
  for that buffer's copies and no other's.
- **Order from one stream to another is a `ForkStream`.** A
  `ForkStream` is a `Stream` and two events on its device, timing
  disabled, with the fork/join protocol of the C++ tree's
  (`cpp-final:src/core/wwr/fork_stream.cppm`): `fork_from(parent)` records the fork
  event on `parent` and makes this stream wait on it, so what is enqueued
  here afterwards runs after everything `parent` held; `record_join()`
  records the join event on this stream; `join_into(parent)` makes
  `parent` wait on it, so what is enqueued on `parent` afterwards runs
  after everything this stream held at the record. A wait keeps the point
  recorded when it was enqueued, so the next fork or join moves no wait
  already made. `Stream` has no public `wait`: outside the runtime a
  stream waits for another only through a `ForkStream` (a
  `compile_fail,E0624` doctest), and `Event` is left the host's wait on
  one point. A step's streams are `ForkStream`s (`GpuStreams::streams`), and
  so are a manager's ring streams. The protocol is the one a graph
  capture needs, a side stream joining its parent's capture by waiting on
  the fork event and leaving it when the parent waits on the join; no
  capture is built, and the C++ type's record of both events again before
  their destroy, which a captured fork or join needs, is not ported until
  one is.
- **One host end goes to every GPU in one `Pending`.** A step that uploads
  the same bytes to each GPU (the metric) stages them once:
  `Pending::and_upload(side, dst)` enqueues a second upload of the
  `Pending`'s host end on another `ForkStream`, any device's, and joins
  it into the `Pending`'s stream (`record_join`, `join_into`); the
  `Pending` returned waits on an event its own stream records after that
  wait, so its one wait, or the step-end sync of its stream, is for every
  copy that reads the bytes. One staging rather than
  one per GPU, because the bytes grow with the GPUs otherwise: the
  metric's packed triangle is `n_aux (n_aux + 1) / 2 × 8`, 52 MB at
  gly10's 3606 aux, 156 MB more pinned on four GPUs. Only an upload's `Pending` takes it: it carries
  whether its copies only read the host end (`Pending<'_, H>`, an
  upload's) or write it (`Pending<'_, H, false>`, a download's or a
  join's, which has no `and_upload`: a `compile_fail,E0599` doctest),
  since a second copy
  may read the bytes only while nothing writes them. The cost is an
  order: gpu0's stream waits for the later GPUs' copies before anything
  enqueued on it after the call, which a host step, whose copies are its
  last work, does not see.
- **A host wait counts and times itself.** `sync_meter` reads the host
  waits made so far, every `Stream::sync` and every `Event::sync` (so
  every `Pending::sync`, which is its event's), and the time blocked in
  them, a difference over a span being one step's. In this layer a host
  sync is the step wrapper's, after the body and `write`, a copy's `Pending`'s
  (`Pending::sync`), and a host's wait on one point of a stream
  (`Event::sync`); each call into the runtime's sync carries an
  `allow` of `disallowed_methods` naming that. Inside a step's body a
  host sync is allowed at one site, a step reading a solver's flag after
  its last enqueue (the orthogonalizer's syevd `info`, through its
  download's `Pending`): it waits for no part of the step still to come, and
  the wrapper's own sync follows at once. The call carries an `allow` of
  `disallowed_methods` naming that site. A manager's ring is the second:
  it waits on one ring buffer's copies' `Pending` before it reads or
  rewrites that ring buffer's host end, each ring buffer on a stream of its
  own, so the wait covers that ring buffer's copies alone and never a GPU's stream or the device, and it
  joins its streams before the step's body (or a method such as `build_jk`,
  called from a reader's body) returns (`fb_integrals::df_eri::EriManager`, its build's ring
  and a J/K pass's; `fb_mp2::PairPhase::run_share`, whose one pinned staging
  buffer is a ring of one on the fork stream its caller hands it: each
  block of the host's `B_ia` is copied into it and uploaded there, forked
  from the GPU's stream behind the gemm that last read the block's device
  end (a resident block's, written once, has no such gemm: the first is
  forked and the rest go up beside the block pairs before them) and
  joined back before the next, and the host waits on that copy
  alone before it rewrites the buffer or returns it; over several GPUs
  each GPU's share has a staging buffer and a fork stream of its own, and
  nothing crosses between GPUs: the pair energies come down from each and
  the host's `PairPhase::gather` lays them out by pair;
  `fb_mp2::DensityPhase::run_share`, whose staging buffer goes up the same
  way and whose one pinned landing buffer is a second ring of one on the
  same fork stream: a row's results come down into it forked from the
  GPU's stream behind the row's last gemm and joined back before the next
  row's first write, and the host waits on that copy alone, once the next
  row is enqueued, before it reads the buffer and hands it to the next
  download; and the phases built the same way, a staging ring of one and,
  but for the residual's and the Λ's, a landing on the same fork stream:
  `fb_mp2::ResponsePhase::run_share`,
  `fb_cc::ccsd::ladder::LadderPhase::run` (the body of its `run_share`
  and of `run_share_into`, which lands nothing and writes `Ω^lad` on the
  device),
  `fb_cc::ccsd::dress::DressPhase::run` (the body of its `run_share`
  and of `run_first_order_share`), whose one buffer goes up and then
  down, waited on before the host reads what came down,
  `fb_cc::ccsd::dress::DressPhase::upload_vv`, the same buffer taking
  `B̃_vv`'s host slab up a run at a time to a GPU that holds it,
  `fb_cc::ccsd::residual::ResidualPhase::run_share`,
  `fb_cc::eom::right::RightPhase::run_share`,
  `fb_cc::eom::transition::TransitionPhase::d0k`, whose staging takes
  the occupied diagonal's ones up once and comes home at its end,
  `fb_cc::ccsd::lambda::LambdaPhase::run_share`, and the CCSD density
  phase's `fb_cc::ccsd::density::DensityPhase::run_ladder_share`,
  `fb_cc::ccsd::density::DensityPhase::densities` (the body of its
  `run_share` and `run_lambda_share`) and
  `fb_cc::ccsd::density::DensityPhase::run_fock_share`, through
  `fb_cc::ccsd::density::download`). A ring of one is one type,
  `fb_core_gpu::device::Ring`: its host end home or held by the
  `Pending` of the copy that last used it, `Ring::upload` and
  `Ring::download` its copies, each forked from the GPU's stream (an
  upload, as the caller says) and joined back into it, and `Ring::home`
  its one wait, which carries the one `allow`; every function outside
  `fb-core-gpu` that names it is named in this list. Between a ring buffer's stream and the GPU's the order
  is the ring buffer's `ForkStream`, never a sync and never an event found
  by index: the build's fit runs after the ring buffer is joined into the
  GPU's stream behind the batch's kernels, and the ring buffer's download
  after it is forked from the GPU's behind the fit; a pass's contraction
  after the ring buffer is joined in behind its gather, and its next upload
  or, for a batch of resident rows, its next gather after
  it is forked from the GPU's behind that contraction. Each such call carries an `allow` naming it.
  The eri build's screen is another: once per build, before its first
  batch, each GPU reads its records' Schwarz bounds through their
  downloads' joined `Pending` on its first ring stream, which waits for the records
  and their bounds alone, never the GPU's stream, and decides on the host
  which shell pairs get cells (`fb_integrals::df_eri::EriManager`,
  `[eri] schwarz_threshold`); at a threshold of 0 it reads nothing. The call
  carries an `allow` naming it. A loop
  inside a step's body that decides on the host is the third: once per turn,
  after the turn's last enqueue, it reads that turn's scalars through
  their downloads' joined `Pending` (`Pending::sync`), which waits for the turn it
  reads and for no part of a turn still to come, and enqueues nothing
  more before it has read them (`fb_steps::ScfStep`'s convergence read:
  its energy, residual norm, DIIS flag and syevd flag; and, before its
  first turn, the guess's eigenvalues and syevd flag, whose count above
  the floor is the first J/K pass's width). An upload a turn's calls
  read is no wait of its own: it is enqueued on the GPU's stream ahead of
  them, which orders it, and its `Pending` is joined with the turn's
  downloads, so the turn's one read hands back its host end too
  (`fb_recipes::davidson`: one turn an iteration, the norms, S and the Ritz values with
  the new block's transform, its projected problem diagonalized on gpu0;
  above a subspace of 64, where that is syevd's, the flag's download is
  joined too; with a shifted preconditioner an unconverged iteration's
  corrections take a second turn, the preconditioner formed at the read's
  Ritz values going up joined with it). It stays open across the BLAS
  calls because they take the guard's resources shared ("One handle set
  per GPU, under its lock"); a call that takes the guards mutably, such as
  a J/K pass, ends it, so a loop puts such a call between turns.
  `sync_stages`, a run-wide measurement off by default, syncs the
  streams a stage ran on where that stage ends (`Scope::end`,
  `docs/diagnostics.md`, "Scopes"): every GPU's behind the J/K pass's
  broadcast, contractions and reduce, and gpu0's behind F and the
  residual, the DIIS step, the Roothaan step and the next density. Each
  such call carries an `allow` naming it; the SCF's read of its converged
  orbitals after its last enqueue is the solver-flag site.
- **One handle set per GPU, under its lock.** `GpuResources` is a GPU's
  stream, a BLAS and a dense-solver handle made on that stream, and the
  handle workspace; `GpuResources::new` returns it inside a `Mutex`, so
  every call is a method reached through the guard, held for the length
  of the hold. A call that only enqueues, every BLAS and solver call, takes
  `&self`, and a recipe a shared borrow of the guard: the type is not `Sync`, so a shared borrow keeps
  the handles to one thread as a mutable one would, and a copy's
  `Pending`, which borrows the GPU's stream, stays open across the calls
  that read the copy (a `no_run` doctest on the type). A call that
  changes a handle's lasting state, `emulate_fp64` and the workspace's
  bind, takes `&mut`. The layer above draws the same line: a function takes
  `&GpuResources` unless it makes or reaches such a call, and one that
  takes `&mut GpuResources` names that call in its doc comment. A
  fan-out's work is the exception the type makes: a shared borrow is not
  `Send`, so each GPU's share of a `fan_out` holds its guard as `&mut`.
  `SetStream` is called once, when the handles are made, and
  the workspace, `HANDLE_WORKSPACE_BYTES` (128 MiB) of the budget's, is
  bound once and kept until the handles are destroyed, since the library
  keeps its pointer; no handle manages memory of its own. The order is
  cuBLAS's: a `SetStream` resets its handle to a workspace of its own,
  while hipBLAS keeps the caller's, and binding gives back rocBLAS's own
  pool (`experimental/handle_ring`), so `SetStream` then the bind is
  right on both. Nothing the guard
  lends outlives it, a `compile_fail` doctest on the type.
- **A call takes slices and checks them before it enqueues.** The BLAS
  calls (`gemm`, `gemm_strided_batched`, `gemv`, `symv`, `symm`, `syrk`,
  `syr2k`, `geam`, `dgmm`; the first seven over `f64` or `f32`, the pair a sealed
  trait, `Blas`)
  hold each operand to its extent, the private `check_*` helpers' asserts,
  one per operand; a solver call repeats its size query at the same
  arguments and panics at the caller's line (`#[track_caller]`) on a
  shorter work slice, before anything is enqueued, since the vendor does
  not check `lwork` and writes past a short one. A work buffer is never
  null: a query of 0 is answered 1 (`syevd_lwork`), since on HIP a null
  `work` puts hipSOLVER's handle in library-managed mode.
- **The recipes take the guard.** A recipe is a function of `fb-recipes`
  whose first argument is the guard, `fb_recipes::trsm(gpu, …)`, not a
  method of it: the runtime depends on no kernel library but its own, and
  a recipe reaches the guard's stream through `GpuResources::stream` and
  its handles through the guard's BLAS calls (`gemm_raw`, the gemm over
  pointers for the blocks of one matrix, and `native_syrk`, the library's
  syrk whatever the math mode, are public for them). `fb_recipes::inverse_sqrt` is the
  recipes' kernel (each element `1 / sqrt(x)`, 0 at or below a floor) on
  the guard's stream, `fb_recipes::mirror_triangle` the recipes' copy
  of one strict triangle onto the other, a `syrk`'s `fill` passed
  through, `fb_recipes::cast` the recipes' precision casts, `f64`
  to and from `f32` and a half (`wwr_half`), the pair a sealed trait,
  `Cast`, and `fb_recipes::axpy` the recipes' `y ← alpha x + y` with
  `x` an `f32` and `y` an `f64`, one fma an element.
  `fb_recipes::jacobi` is the recipes' eigensolve of a small symmetric
  matrix, so a loop that needs a projected problem's eigenpairs need not
  read it to the host: the order at most `JACOBI_MAX_ORDER` (64), cyclic
  Jacobi to round-off in one block of one warp, a round's disjoint pairs
  one to a lane, the matrix in the block's static shared memory (32 KiB)
  and the vectors rotated in the caller's buffer; the eigenvalues come
  back ascending with their vectors in that order, every pair's residual
  within `16 n ε ‖A‖_F` and `VᵀV` within `16 n ε` of the identity, and
  the call only enqueues. `fb_recipes::trsm` is the tree's
  blocked triangular solve ("Layering"), and
  `fb_recipes::cholesky` the blocked Cholesky in place of a vendor
  `potrf` (rocSOLVER's raced across processes, #410); their diagonal
  kernels and their gemms and syrks land on the one stream the guard has,
  and so do `fb_recipes::diis::diis_solve` and
  `fb_recipes::diis::ediis_solve`, the bordered DIIS solve and the EDIIS
  solve and blend, which take the guard too,
  so a recipe cannot be handed another (a `compile_fail` doctest hands
  `trsm` a stream). No vendor `trsm`, `potrs` or `getrs` is bound, as
  "Layering" has it.
- **A collective is one call for every rank.** `reduce(gpus, sends, recv,
  root)` sums every GPU's `sends[r]` into `recv` on GPU `root` through
  the C ABI's `wwr_ccl_reduce` (NCCL on CUDA, RCCL on HIP), `f64` and a
  sum alone. It takes every GPU's guard and issues every rank's half
  itself, inside one `wwr_ccl_group_start` / `wwr_ccl_group_end`, each on
  that GPU's stream, so a collective cannot be left half issued, which
  would leave the other ranks' kernels waiting for good; the group's end
  enqueues and returns, and nothing waits on the host. The lengths, the
  root and the clique (whole, in rank order) are always-on contracts; the
  buffers are borrowed for the call, as a kernel's are. The clique is the
  run's: `Locks::new` makes it once (`wwr_ccl_comm_init_all`) over two or
  more distinct devices, aborting if the library refuses as every create
  does, and each `GpuResources` keeps its rank until its drop
  (`GpuResources::in_clique`). One GPU, and logical GPUs sharing a
  device, have none. A failure is a `Status` naming the library's result,
  and a system error names `/dev/shm`, which a collective between cards
  with no peer path goes through ([`build.md`](build.md), "Build and test").
- **A kernel launch on this layer is its library's binding crate's.**
  `fb_integrals_sys::three_center_spherical_class` is the first: one class
  of the fully spherical (μν|P) (`ssperi3<la, lb, lP>`) over a `Stream`
  and device slices, each length an always-on contract naming the kernel.
  The cells, the only indices the kernel follows, are handed in on the host
  (a `HostSlice`, by value), each checked inside the slices it indexes, and
  uploaded by the call before it launches, as "The safe wrapper" asks of
  indices the safe layer forms; the upload's `Pending` comes back, so nothing
  rewrites a checked cell before the copy has run.
  `fb_integrals_sys::mmd_records` (one class's primitive-pair records)
  follows on the same terms: the records' shell and pair tables
  (each shell's primitive range, each pair's shells and record range)
  come in on the host by value, are checked against what they index and
  are uploaded by the call. `fb_integrals_sys::packed_gather` (a packed
  batch into square matrices) reads the gather's per-column row and
  column through a `GatherTables`, which `gather_tables` alone makes:
  the tables come in on the host by value, are checked inside the matrix
  and are uploaded on the stream every gather through them launches on.
  `fb_integrals_sys::unpack_lower` (a packed lower triangle into the full
  symmetric matrix) and `pack_lower` (a square into one, each pair
  summed) follow no index from device memory, so their two lengths are
  their contracts. It is a host step's, which takes no lock
  ([`programming_model.md`](programming_model.md), "The MainBus and its
  steps"), so it takes the step's own stream, and lives with the host
  integrals' layout it reads rather than among the recipes, which take the
  guard.
- **On HIP, rocBLAS's hipBLASLt routing is off.** Unless
  `ROCBLAS_USE_HIPBLASLT` is `0`, rocBLAS sends every fp64 gemm, and
  every off-diagonal block of a `Dsyrk`, through hipBLASLt, which has no
  tuned kernel for a J/K pass's shapes and picks one per process: on the
  gfx1200 usually a slow one (#1575, #2231). At `0` rocBLAS runs its own
  Tensile kernels, fast every time. rocBLAS reads the variable when a
  handle is created, and setting the environment races a read on another
  thread, so `libfb_core_kernels.so`, the runtime's own kernel library,
  which `fb-core-gpu` links and which holds no device code, sets it at
  load, before `main`, from a constructor its HIP build alone compiles
  (`core/kernels/blas_env/blas_env.cu`), and only where the process
  names no value, so a user's `1` stands; `GpuResources::new` calls the
  library's `fb_hipblaslt_off` before its BLAS handle's create, which
  makes every binary that creates handles load it, and
  `fb_core_gpu::check_library` is the library's load check. It was measured on the
  gfx1200 alone and applies on every HIP card, since the card is not known
  before the runtime starts.
- **K's update in a J/K pass from C is a syrk** into the lower triangle,
  at half a gemm's flops, mirrored once the pass is done. gly10 cc-pVDZ
  over cc-pVDZ-JKFIT, release, the SCF's seconds an iteration: on the RTX
  3080, 3.180 with a gemm and 2.775 with the syrk, one run each (#1858);
  on the gfx1200, ROCm 7.15, iterations 0 to 18 of three runs each, every
  one converged in 19 to the same energy (#2233):

  | K's product | `ROCBLAS_USE_HIPBLASLT` unset | `=0` |
  |---|---|---|
  | gemm | 3.969, 4.307, 4.293 | 3.385, 3.390, 3.392 |
  | syrk | 4.666, 4.674, 4.676 | 2.945, 2.936, 2.934 |

  With the routing on, #1858's gemm was the faster on HIP; with it off,
  the syrk is 13% faster than the gemm and 30% faster than what HIP
  shipped, and the whole run's wall fell from 94–99 s to 69 s, the run's
  other GEMMs included.
- **fp64 emulation is K's product alone.** `[resources]
  fp64_emulation_bits` sets, at setup and on every GPU
  (`Locks::emulate_fp64`, `GpuResources::emulate_fp64`), the mantissa
  bits an `f64` `syrk` runs with on cuBLAS's fixed-point emulation, on the
  integer tensor cores. The library emulates no syrk, so that syrk is the
  equivalent gemm, with the handle's emulated mode switched on around that
  one call and off again: it reads and writes C's other triangle too, and
  its callers, K's products in a J/K pass, mirror the triangle they keep.
  The handle's mode is otherwise native, because it is the handle's whole
  fp64 level 2 and 3 that the mode reaches: on the handle, as first
  shipped, it also emulated the pass's memory-bound `Dgemv`s, J's ~170×
  slower, and a gly10 SCF iteration went from 2.81 s to 6.66 s
  (`experimental/gemm/emulation`, #2225). Every other call, the
  Cholesky's trailing update (the library's syrk, whose strict upper
  triangle is the caller's) and every `f32` call stay native. hipBLAS has
  no emulation: the run warns once and is native fp64. At 53 bits it is
  faster: gly10's SCF loop (RTX 3080, cc-pVDZ/cc-pVDZ-JKFIT, one GPU)
  2.90 s per iteration native, 2.00 s emulated (1.45×), the energy within
  1e-12. **It is off by default all the same:** below 53 bits it is a
  different, less accurate product, and its scratch is outside the budget.
  K's product at gly10 needs ~192 MiB of it, past the 128 MiB workspace,
  and cuBLAS then takes all of it from the stream-ordered pool.

## Build

**The workspace builds its own native libraries.** `CMakeLists.txt` is
the tree's one CMake project. It configures `deps/WarpWraps` alone and builds what the crates link: WarpWraps'
C ABI library, `libwwr_capi_runtime_api.so`, and the kernel shared objects,
from the launchers and kernels forked into the workspace and the device headers
in `device_headers/`. It configures nothing of the C++ tree, and no
change to the C++ tree's CMake precedes a port. Its only inputs from outside
the workspace are `deps/WarpWraps` and FelizJueves' `include/` from
`deps/FelizJueves` ([`crates.md`](crates.md), "What it depends on").

**The backend is chosen once.** The project's two presets, `cuda` and `hip`,
build into `build-cuda/` and `build-hip/`, and
`FREE_BREAKFAST_GPU_BACKEND` has no default, for the C++ tree's reason. The
crates' `build.rs` include `capi_dir.rs`, which links whichever of the
two holds the C ABI library and refuses to choose when both do, rather than
defaulting to one: `FB_RUST_BUILD_DIR` names the build then.
`devtools/cross-backend-check.sh` builds this project for its backend too,
because nvcc accepts code that `clang -x hip` rejects.

**A kernel is compiled once per content, not once per checkout.**
`fb_add_kernel_library` sets `devtools/gpu-object-cache.sh` as the compiler
launcher of every kernel library's `.cu`, under either backend. It keys an
object on the content of the source and of every header of the checkout it
includes, the compiler's version, the flags and a salt (the host processor
and the card's resolved arch under CUDA, ROCm's version under HIP), never on
a path, and keeps it in `.build-object-cache` beside the primary checkout.
So a fresh worktree, a second build directory or a seeded VM
([`gpu-vm.md`](gpu-vm.md), "Seeding the kernel object cache") copies a
kernel another build has compiled; a miss runs the compiler as CMake wrote
it, and a failure of the cache itself falls through to that compile. The
launcher fronts those targets alone: wwr's module units write a BMI beside
the object, which a copied object would lack. sccache is in no part of the
build. `devtools/kernel-compile-watchdog.sh` times a kernel past the cache,
from the bare line in `compile_commands.json`.

**One shared object per module.** `<module>/kernels/` builds
`libfb_<module>_kernels.so` at `<build>/<module>/kernels`:
`libfb_core_kernels.so` (the runtime's own, with no device code: the
load-time setting of rocBLAS's hipBLASLt routing, queried by
`fb_hipblaslt_off`),
`libfb_recipes_kernels.so` (the inverse square root, the
triangle mirror, the Cholesky diagonal tile, the
triangular solve's diagonal block, the Jacobi eigensolve of a small
symmetric matrix, the nonsymmetric eigensolve and its workspace query,
the sign convention of its columns, the precision
casts and the mixed-precision axpy:
`fb_inverse_sqrt`, `fb_mirror_triangle`,
`fb_cholesky_diagonal`, `fb_trsm_diagonal_f64`, `fb_jacobi`,
`fb_hessenberg_qr`, `fb_hessenberg_qr_workspace_bytes`,
`fb_orient_columns`, `fb_cast_f64_f32`, `fb_cast_f32_f64`, `fb_cast_f64_f16`,
`fb_cast_f16_f64` and `fb_axpy_f32_f64`, the bordered DIIS solve and
the EDIIS solve and blend: `fb_diis_solve`, `fb_ediis_solve`, and the
permute-add over a block of rank at most six, one thread an element,
and the amplitudes' division by their orbital-energy denominators,
hoisted from the coupled-cluster library: `fb_recipes_permute`,
`fb_recipes_divide_t1`, `fb_recipes_divide_t2`)
and `libfb_integrals_kernels.so` (the
primitive-pair records and their dressed bound, density fitting's fully
spherical packed three-center integrals, their gradient, their
uncontracted first derivative, their second derivative and their third,
density fitting's gather over the packed shell-pair map, the unpack of a
host-built packed lower triangle, and the conventional ERI's class
kernels over a row batch: `fb_mmd_records`,
`fb_ordered_pair_bound`, `fb_three_center_spherical_class`,
`fb_three_center_gradient_class`,
`fb_three_center_derivative_class`, `fb_three_center_hessian_class`,
`fb_three_center_cubic_class`, `fb_packed_gather`, `fb_packed_gather_f32` (the same gather over
floats, an fp32 J/K pass's),
`fb_unpack_lower`, `fb_pack_lower`, `fb_conventional_eri_class` and
`fb_conventional_eri_pass`, the scatter passes of `G` and `X`),
`libfb_localization_kernels.so` (Pipek-Mezey's populations, pair angles,
rotations, functional and identity: `fb_pm_*`) and
`libfb_mp2_kernels.so` (the closed-shell DF-MP2 pair energies of a block
pair of occupied orbitals, one block of threads reducing each pair's
`n_vir × n_vir` tile of `(ia|jb)`, which holds its own exchange partner:
`fb_mp2_pair_energies`; and the density phase's two passes over a row of
such tiles, each turned in place by one block of threads with no shared
memory, `(ia|jb)` into `2 t − tᵀ` and that into the unrelaxed density's
factors: `fb_mp2_amplitudes`, `fb_mp2_density_factors`; and the response
phase's general pass, any two weights, divided by Δ or by one:
`fb_mp2_combine_tiles`),
`libfb_ci_kernels.so` (the determinant CI's sigma, one thread a
determinant: its gather of D over the replacement lists, its gather of σ
from G, diag(H), each over a restricted space's blocks too, the 1-RDM's unpacking and the symmetric layout's pack and
unpack; the solver's S², penalized diagonal and preconditioner, the first
two over a restricted space's blocks too; the 2-RDM's
gather of D over every ordered pair and its assembly of Γ; the 3-RDM's
gather of R and L2, the consume's copy of (tu|vw), fdm2 and the wedge:
`fb_ci_*`) and
`libfb_cc_kernels.so` (the coupled-cluster unpack of packed symmetric
triangles into a dense block, and the t1-dressing of a batch of rows by
its blocks: `fb_cc_unpack`, `fb_cc_dress`)
today, each beside
its two ABI entries; `fb-doc-check`'s `doc_lists.rs` fails a function a
library's bindings declare that this list does not name. Under CUDA each
compiles every `.cu` whole, its own module, with no device link, as a HIP
build does: a launcher launches a specialization another unit defines through
the host stub that unit exports (`-static-global-template-stub=false`),
that unit registers its own code, and the library's link refuses an
undefined symbol (`--no-undefined`), so a specialization no unit defines
fails the build as a device link would have. The runtime loads a module whole at its
first launch in a process, so one device link made the integrals library one
434 MB sm_86 image that cost 0.9 s, and its first function 0.4 s more, in
every process's first integral (#2863); a unit's module is 0.17 MB at the
median and 1.4 MB at most, and loads in milliseconds. The library on disk is
larger, 360 MB against 128 MB, since the units' small images go uncompressed. Each links the shared vendor runtime, not CMake's static
default, so that the
launches inside it and the C ABI's `wwr_get_last_error()` read the same
last error. Under HIP the `.cu` compiles as C++ with `hip::device` private
to the library. A library links no other, and includes none of another's
sources (`libfb_integrals_kernels.so` linked the recipes library for the
records' sort until the fork left that order out), so a file under a
module's `kernels/` reaches the crate that links that module's library
and its dependents alone. What every library shares, its ABI entries, include path, links
and these per-backend properties, is one CMake function,
`fb_add_kernel_library(<module> <source>...)` in `CMakeLists.txt`,
which each `kernels/CMakeLists.txt` calls before adding what is its own.
The generated units find
FelizJueves' runtime header with `FJ_WAVEFRONT` set to `WWR_WARP_SIZE`.

One Rust crate per library declaring its `links` key: the `-sys` crates
`fb-integrals-sys` and `fb-localization-sys`, and
four crates with no `-sys` crate, each holding its bindings and its safe
layer together: `fb-recipes` at `recipes/gpu`, with the recipes and the
DIIS cursor and ring over them (`fb_recipes::diis`),
`fb-mp2` at `mp2/gpu`, with the DF-MP2 pair phase's block walk over its
launch (`fb_mp2::PairPhase`) and the gradient's density phase's over its
two (`fb_mp2::DensityPhase`),
`fb-ci` at `ci/gpu`, with the occupation strings and the sigma over its
launches (`fb_ci::sigma::Sigma`),
and `fb-core-gpu` at `core/gpu`, over the runtime's own
`libfb_core_kernels.so`,
which is the workspace graph the test selection runs on. Their `build.rs`
include `kernel_lib.rs` after `capi_dir.rs`: `link_kernel_lib(module)`
finds the library in the same `<build>` the C ABI library came from, links
it and sets the rpaths: its own library's directory, the C ABI's, and every
other kernel library's of that build, since a crate's link arguments reach
its own targets alone and a test binary can NEED another binding crate's
library through a dependency. A file under a module's `kernels/` re-runs the tier
4 of that module's binding crate and of every crate that depends on it
([`testing.md`](testing.md), "Selecting GPU tiers in cargo"); the push
gate's tier 4 builds this project for its card's backend before it runs, so a
broken device link fails there.

Shared rather than static, because the static route is the harder one and
the reason for it does not apply. `cpp-final:experimental/rust/s_overlap` linked a static
archive, and had to record CMake's whole link line with a probe executable
and replay it from `build.rs`, because `/opt/spdlog`'s archive is not
position-independent and nothing shared can carry it. A kernel library pulls
in none of that: its dependencies are the vendor runtime and the C ABI
library, which the crates load already.

**Bindings are committed.** `devtools/rust-bindings.py` generates each
library's bindings from its one C header and the output is checked
in; `fb-device-check`'s `bindings.rs`, a tier-3 test, regenerates them and
diffs. The script is stdlib Python with no bindgen and no libclang: it reads
a small plain-C grammar (typed `#define`s, scalar `typedef`s, `typedef
struct`s, prototypes and `///` comments) as text, as WarpWraps' C ABI
generator does, and anything outside that grammar is an error, not a guess.
Two precedents in the tree made the same choice: WarpWraps' C ABI commits
its `gen/` snapshot "so the PR is reviewable without running anything", and
FelizJueves' kernels are committed. A reviewer then sees a changed signature
in the diff.

**The emitted units are emitted again, not copied by hand.** A bare run of
a `tools/emit` generator writes exactly the families the workspace carries from
it, and nothing else, each under `integrals/kernels/` at the path it
has under `cpp-final:src/integrals`: the device Boys routine (`one_electron_kernels.py` and `coulomb_kernels.py`, one text), the
dressed record bound (`exchange_kernels.py`), the packed three-center
integrals (`packed_three_center_kernels.py`, FelizJueves #745's fully
spherical `ssperi3`, which the C++ tree does not have) and the gradient's
`ssgeri3` (`df_gradient_kernels.py`, its three-center derivative read in
spherical Γ, the C++ tree's `geri3` directory), and the conventional ERI's
`seri` and its scatter passes' `sxeri` (`conventional_kernels.py`,
FelizJueves #768's and #770's row batches of the spherical packed
triangle and #772's passes, which the C++ tree does not have). After a
`deps/FelizJueves` bump a bare run of each regenerates the workspace's copy
([`build.md`](build.md), "Build and test", has the commands), and
`tests/pytest/test_emit_defaults.py` runs them in a scratch tree and
compares what they write with every emitted unit of the workspace, byte for
byte, both ways. `--out-root DIR` writes a generator's whole tree under
`DIR` in that layout, the families the workspace does not carry yet among them;
the generators that write only such families (the DF and Hessian ones)
have no default and require it. A port that carries a family into
the workspace gives its generator a default that writes it.

**FelizJueves can emit part of the wrappers.** Its header already names the
block a unit was sized for and emits the dispatch table, and for a
fixed-block family the launcher is mechanical: index the table, refuse an
out-of-range pair, `idivup` the count by the block, launch, return
`wwr_get_last_error()`. The pair-bound and record-bound
launchers are this. The launchers that do more stay hand-written: `mmd`'s
record formation with its own kernels, Coulomb's sort and screen, exchange's
helper kernels. Emitting the mechanical ones is a FelizJueves change, so it
is a request to the submodule; until it lands they are written by hand to
the same shape, and the shape is what the request asks for. Every launcher
emitted is one fewer hand-kept copy for the fork to carry ("What the port
changes").

## Open questions

- **The C ABI's own evolution.** This layer leans on three C ABI entries
  beyond the runtime it already used: `wwr_stream`, `wwr_status` and
  `wwr_get_last_error()`. If WarpWraps' C ABI ever grows a launch-wrapper
  convention of its own (its device surface is one unit so far), this
  tree's wrappers should match it.
- **The rest of the workspace sweep**: upper solves, rectangular `syrk`
  and `gemv`, the batched solver calls, hipBLASLt. What a sentinel test of
  the handle workspace would run.
- **cuBLAS and rocBLAS handle thread-safety**: the lock answers it either
  way; verify what each documents.
- **The `cells` work list as a kernel's own**: a dense cross product a
  kernel could derive from two short lists (58,653 and 1,272 entries on
  gly10), a FelizJueves change. It lowers the ERI buffer a batch needs.
