# Coding style

The style of the kernel sources: the `.cu`, `.cuh` and `.h` of the kernel
libraries (`integrals/kernels/`, `recipes/kernels/`, `localization/kernels/`,
`core/kernels/`, `mp2/kernels/`, `cc/kernels/`) and of `device_headers/`, which they share. It is what is left of the C++
tree's style guide; the rest went with that tree and reads on at
`cpp-final:docs/style.md`. `docs/rules.md` is the Rust side, and the layer
between the two (the C header, the launch wrapper, its statuses and its
scratch) is [`gpu_layer.md`](gpu_layer.md)'s.

This page covers what a tool cannot check. Where a tool does check something,
this page links to its config instead of repeating it. If the two ever
disagree, the config is what gets enforced.

## What is enforced, and where

| Rule | Tool | Config | Runs at |
| --- | --- | --- | --- |
| C++ layout (100 columns, 2-space indent, LLVM base) | clang-format 20.1.8 | [`.clang-format`](../.clang-format) | commit hook, CI `lint` |
| Python layout (88 columns) | `ruff format` | `pyproject.toml` `[tool.ruff]` | commit hook, CI `lint` |
| Python lint | `ruff check` | `pyproject.toml` `[tool.ruff.lint]` | commit hook, CI `lint` |
| CMake lint (80 columns) | `cmake-lint` | [`.cmake-format.yaml`](../.cmake-format.yaml) | commit hook, CI `lint` |
| Fixed-width integer types only (see [Integer types](#integer-types)) | `devtools/check-int-types.py` | the script's `EXEMPT_FILES` | commit hook, CI `lint` |
| Statically sized shared memory (see [Shared memory](#shared-memory)) | `devtools/check-shared-mem.py` | the `dynamic-smem-ok:` marker | commit hook, CI `lint` |
| No hand-written ceiling division (see [Launch shape and integer rounding](#launch-shape-and-integer-rounding)) | `devtools/check-ceil-div.py` | the script's `EXEMPT_FILES` | commit hook, CI `lint` |
| Whitespace, line endings, final newline | editor + pre-commit | [`.editorconfig`](../.editorconfig) | commit hook |

The two formatters only ever run in check mode from a hook or in CI, and fail
when a file has drifted. To fix the drift, run them yourself:

```sh
devtools/format.sh              # format every tracked file in place
devtools/format.sh path/to/file # just these files
devtools/format.sh --check      # what the hook and CI run
```

No hook reformats a file. (The `ruff-check` hook does apply ruff's lint
autofixes with `--fix`; formatting is never applied.) A formatter running as a
hook rewrites whole files
without you seeing it, and the real change gets lost among the restyling.
Running it yourself means you see the diff before you commit it. The tool
versions come from `uv.lock`, so the host and the image produce identical
output. Bumping clang-format can reformat the whole tree, so do it as a commit
of its own.

No hook runs clang-tidy. [`.clang-tidy`](../.clang-tidy) is kept because its
naming rules are still the naming rules (see below).

### Escaping the formatter

`// clang-format off` / `// clang-format on` is allowed in one case only: a
table whose column alignment carries meaning. Don't use it to protect a
hand-wrapped line you happen to prefer.

## Naming

| Kind | Style | Example |
| --- | --- | --- |
| Namespace | `lower_case` | `free_breakfast::device` |
| Class, struct, alias, concept | `CamelCase` | `PmPairStats`, `RecordPrimitives` |
| Function, variable, parameter | `lower_case` | `block_reduce`, `diis_solve_kernel` |
| Constant | `kCamelCase` | `kFourWarps`, `kPi<T>` |
| Enum | `enum class`, `CamelCase`; enumerators `CamelCase`, no `k` | |
| Macro | `FBF_UPPER_CASE` | `FBF_HOST_DEVICE` |
| A name of the C ABI (a header the bindings read) | `fb_lower_case`, macros `FB_UPPER_CASE` | `fb_launch_status`, `FB_LAUNCH_SUCCESS` |

**Constants** means every `constexpr` variable (at namespace scope, as a class
static, as a local, or as a variable template) plus every `const` variable at
namespace scope. If it is fixed at compile time, it gets the `k` prefix. The
rule is in `.clang-tidy` as `ConstexprVariable*` and `GlobalConstant*`.

**Macros** all start with `FBF_`. The prefix keeps a macro clear of any name
that an including file, or a third-party header it pulls in, might also
define. CMake options and cache variables (`FREE_BREAKFAST_GPU_BACKEND`) and
environment variables (`FREE_BREAKFAST_FAST_TESTS`) keep the full
`FREE_BREAKFAST_` prefix: they live in a global namespace shared with every
other project.

**The C ABI's names are the exception to all of the above**: a header the
bindings script reads is plain C, so its names carry the prefix no namespace
can (`fb_`, `FB_`), as `device_headers/fb_launch.h`'s do
([`gpu_layer.md`](gpu_layer.md), "From bridge to C ABI").

### Namespaces

- **Launchers and kernels live in a `device` leaf.** A library with no
  namespace of its own uses the flat `free_breakfast::device`; one with a
  method layer's namespace nests the leaf under it
  (`free_breakfast::localization::device`). Never `device::localization`.
- **Inside a nested `X::device`, the flat `free_breakfast::device` is no
  longer an enclosing scope**, so an unqualified `block_reduce`
  (`device_headers/block_reduce.cuh`) does not resolve. Fix it with a
  using-declaration naming what the file borrows, as
  `localization/kernels/pipek_mezey/pipek_mezey.cu` does, not by qualifying
  every call site and not with `using namespace`.
- **A register of generically-named things takes a namespace**:
  `free_breakfast::math` (`math::idivup`).
- **File-local kernels and helpers go in an anonymous namespace.** It is the
  only way to keep them out of the device-link namespace.
- **A header a `.cu` includes is text, so everything it declares is public.**
  Keep helpers out of `device_headers/`, or make the helper a deliberate,
  documented part of it.

## Integer types

**Every integer states its width.** Use `int8_t` … `int64_t`, `uint8_t` …
`uint64_t` or `size_t`. Never use `int`, `unsigned`, `short`, `long` or
`long long`. Choose the width deliberately: `int32_t` where 32 bits is enough
and intended (angular momenta, charges, kernel-side counters), `int64_t` or
`size_t` for anything that can grow with the problem. On a GPU, element counts
of large buffers and pair indices pass 2³¹ sooner than they look like they will.

On every target this tree builds for, `int32_t` *is* `int` and `uint32_t` *is*
`unsigned int`, so the rule changes no ABI, overload or template match. An API
declared with `int`, such as `wwrGetDeviceCount(int *)`, accepts the
fixed-width spelling as is. What the rule buys is that each declaration says
how wide it means to be. `long` is the one that actually differs across
platforms (64 bits on Linux, 32 on Windows), which is why it is banned too.

**Inside `namespace free_breakfast`, write them unqualified**: `int32_t`,
`uint64_t`, `size_t`. `device_headers/integral_types.h` declares them there as
the very same types as `std::int32_t`; include it, not `<cstdint>`. A plain-C
header of the C ABI includes `<stdint.h>`.

Allowed:

- `unsigned char` and `signed char`: character and raw-byte types.
- `long double`, which is a floating-point type.
- `int main(`.
- A line marked `// int-type-ok: <reason>`, or the line after a comment-only
  line carrying that marker, where code must name a distinct fundamental type
  that no fixed-width alias spells (`long long`: `int64_t` is `long` on LP64).

`devtools/check-int-types.py` enforces this. It ignores comments and string
literals, so prose can still say "int", and skips FelizJueves-generated
kernels.

## Launch shape and integer rounding

**Size a launch with `device_headers/`'s names, written as they are.** Before
writing a small helper or a constant, look there. If a second file needs
something that is not there, add it there rather than writing a second copy.
`launch.cuh` has a one-thread-per-item launch's grid (`item_blocks`, and
`strided_blocks` for one that strides), a thread's `item()` and the status
of the launch just enqueued (`launched()`); `primitives.h` has the packed
triangle's two indices, row by row (`math::lower_index`) and column by
column (`math::lower_column_index`).

- **A one-thread-per-item block is `kFourWarps`**, from
  `device_headers/block_params.h`. Use it directly at the launch and in a
  `__shared__` extent. Don't rename it per file
  (`constexpr uint32_t kCiBlock = kFourWarps;`). The alias says nothing that
  `kFourWarps` doesn't, and a reader has to look it up to learn the block is
  four warps. A constant that has a meaning of its own and is only derived
  from the launch shape keeps its name (a tile of `kThreads * kItems`, or a
  warps-per-block count that a template takes).
- **Ceiling division is `math::idivup`**, from `device_headers/primitives.h`.
  Never write `(n + b - 1) / b` by hand. It is a template over a single
  integral type, so give both operands the same type:
  `math::idivup(items, int64_t{kFourWarps})`. `devtools/check-ceil-div.py`
  enforces this half. A renaming alias is left to review, because whether a
  derived constant has a meaning of its own is a judgement call.

## Numeric constants

**A mathematical constant or a typed literal someone has named is
`device_headers/constants.h`'s variable template**, written at the use:
`kPi<double>`, `kHalf<double>`, not a local `constexpr double kMetricHalf =
0.5;`.

- **Don't rename one per file.** A constant whose *meaning* is its own keeps
  its own name, even when its value is 0.5: a tolerance, a trust-region
  fraction.
- **Add one when a second file would define it, not before.** A name with no
  reader is one more for every reader to skip.
- **Write a new one as a literal**, not `std::sqrt(2.0)`, which is not
  `constexpr` until C++26.
- A plain arithmetic `0.5 * x` needs no name.

## Shared memory

**A kernel's shared memory is sized at compile time**: a `__shared__` array
whose extent is a `constexpr` or a template parameter, never
`extern __shared__` with the size passed at launch. When the size depends on the
problem, bound it and size for the bound, as `diis_solve` in
`recipes/kernels/diis/diis_solve.cu` does for the largest DIIS history.

The size is then something the compiler knows. The resource report and the
occupancy calculation include it, an oversized array fails the build instead of
failing a launch on whichever card has less to give, several arrays need no
offsets carved by hand out of one `extern` buffer, and nothing on the host has
to agree with the kernel about a byte count.

There are two exceptions, and each must be stated on the declaration as
`// dynamic-smem-ok: <reason>` (on the line itself or a comment-only line above
it):

- **More than 48 KiB.** That is CUDA's limit for static shared memory. Beyond it
  the memory has to be dynamic and the kernel opted in with
  `FuncAttributeMaxDynamicSharedMemorySize`.
- **A runtime size where the bound would cost occupancy.** For a grid of many
  blocks, sizing every block for the worst case can keep blocks off an SM. A
  single-block launch, like `diis_solve`, never qualifies.

Templating a kernel on its size is the right answer when the sizes are few. It
is not the answer when they are many: each instantiation is another kernel to
compile.

`devtools/check-shared-mem.py` enforces this. It ignores comments and string
literals, and skips FelizJueves-generated kernels.

## Atomics

**Don't point many lanes' fp64 `atomicAdd` at one address.** Fold the
lanes that share an address first, in registers (a warp shuffle) or in shared
memory, and let one lane per address add the fold. On CUDA (sm_80 and up) a
contended fp64 `atomicAdd` is a native atomic resolved in L2, and is cheap.
On gfx12 (this tree's gfx1200) there is no global fp64 atomic add, so
`atomicAdd(double *, double)` compiles to a `global_atomic_cmpswap_b64` retry
loop, and lanes contending for one address each retry until they succeed, one
success at a time. `einsum_contract_kernel` (`cpp-final:src/recipes/einsum/einsum.cu`)
added one term per thread into SC-NEVPT2's 17-element Sr output, 262,144 terms
per address. #811's K6 Hessian-vector test ran there for over ten minutes
without finishing, and took 11 s on CUDA (#916). The same kernel with a warp
fold first takes 12 s on the gfx1200, and halves the test's time on CUDA too.

No tier sees this from the CUDA side. `devtools/cross-backend-check.sh` only
compiles, and the CAS loop compiles cleanly. A CUDA run is fast. Only a HIP run
of a contended call shows it, and it looks like a hang: the card is 100% busy,
there is no memory activity and nothing prints. Under rocgdb, every resident
wave is parked just after the `cmpswap`. Atomics into a large output with few
terms per address, like the diagonal scatters in
`cpp-final:src/nevpt2/energy/nevpt2_energy.cu`, are fine as they are.

## Comments

- Use `///` Doxygen comments with `@brief` on everything a header declares,
  and `//` for everything else. Don't use `/** … */`. In a header of the C
  ABI the `///` comment is the wrapper's contract, and the bindings script
  copies it across ([`documentation.md`](documentation.md), "The C header").
- Explain *why*: the constraint, the failure the code avoids, or the
  alternative that was rejected. Don't restate what the code says.
- When a comment no longer matches the code, fix the comment in the same
  change.
