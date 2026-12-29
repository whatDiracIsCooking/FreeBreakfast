# Coding style

The style of the tree's four kinds of source, a half each: [Rust](#rust),
the [kernel sources](#kernel-sources), [Python](#python) and
[shell](#shell). Each half opens with a table of what a tool enforces
there, with the tool's config and where it runs, and then states what no
tool checks.

This page covers what a tool cannot check. Where a tool does check something,
this page links to its config instead of repeating it. If the two ever
disagree, the config is what gets enforced. Each rule stated here has a row
in the register's [`rules/style.md`](rules/style.md), under its half's
name, with its check or **unenforced**; a rule added to a half adds its row
there.

## Rust

The workspace's crates. What a doc comment holds is
[`documentation.md`](documentation.md)'s, "Code: rustdoc" and "What a
comment and a page hold", and which check is a contract
[`testing.md`](testing.md)'s, "Contracts are part of the spec"; this half
is how the code reads.

### What is enforced in Rust, and where

| Rule | Tool | Config | Runs at |
| --- | --- | --- | --- |
| Layout, and the order and grouping of imports | `cargo +<pin> fmt --all --check` on the pinned nightly toolchain (`devtools/test.py cargo-lint`) | [`rustfmt.toml`](../rustfmt.toml) | commit hook, CI `lint` |
| clippy's default groups, every warning an error | `cargo clippy -D warnings` over every member (`devtools/test.py cargo-lint`) | [`clippy.toml`](../clippy.toml), and a method crate's own beside its manifest | CI `lint` |
| `missing_docs`, `disallowed_methods`, `disallowed_macros`, `undocumented_unsafe_blocks`, `multiple_unsafe_ops_per_block`, `missing_panics_doc`, `allow_attributes`, `allow_attributes_without_reason`, `too_many_lines`, `cast_possible_truncation`, `cast_possible_wrap`, `cast_sign_loss`, `too_long_first_doc_paragraph`, `unwrap_used`, `print_stdout`, `print_stderr`, `dbg_macro`, `use_debug`, `float_cmp`, `panic_in_result_fn`, `missing_errors_doc`, `let_underscore_must_use`, `todo`, `unimplemented` | rustc and clippy, each lint denied | [`Cargo.toml`](../Cargo.toml) `[workspace.lints]` | CI `lint` |
| The lints whose fix is mechanical ([the list](#lints-whose-fix-is-mechanical)) | rustc and clippy, each lint denied | [`Cargo.toml`](../Cargo.toml) `[workspace.lints]` | CI `lint` |
| No broken intra-doc link, no rustdoc warning | `cargo doc` under `RUSTDOCFLAGS=-D warnings` | none | CI `link-free` |
| A contract is written once, as a contract, its condition in the value checks | `doc_check/tests/contracts.rs`, `doc_check/tests/test_contracts.rs` | the scans' own lists | CI `link-free` |
| `unsafe` only where the docs list it, and no debug-only contract on an extent it trusts | `doc_check/tests/unsafe_code.rs`, `doc_check/tests/unsafe_contracts.rs` | [`programming_model.md`](programming_model.md), "Capabilities are enforced by lints" | CI `link-free` |
| The design docs' rules a scan of the sources holds (an error's one logging site, an `#[ignore]`'s reason, a source file's length) | `doc_check/tests/code_rules.rs`, `doc_check/tests/source_rules.rs`, `doc_check/tests/source_length.rs` | each file's header | CI `link-free` |
| A function's shape past the limits is only what each member holds today | `doc_check/tests/shape_ceilings.rs` | its `CEILINGS` | CI `link-free` |
| No history in a comment, in any language here ([`documentation.md`](documentation.md), "What a comment and a page hold") | `doc_check/tests/doc_history.rs` | its `EXEMPT` | CI `link-free` |
| What `core/` holds is not copied outside it, and a helper is written once | `doc_check/tests/absorbed_copies.rs`, `doc_check/tests/copied_helpers.rs` | the scans' own lists | CI `link-free` |
| The clippy bans are configured, each crate's list a superset of the workspace's; no crate suppresses the cast lints but those not yet converted; every `clippy.toml` sets the four `-in-tests` keys, and only test code suppresses a non-test lint widely | `doc_check/tests/lint_config.rs` | [`clippy.toml`](../clippy.toml) | CI `link-free` |
| A file's `//!` header is at most 60 lines, and the members not yet under `too_long_first_doc_paragraph` are listed | `doc_check/tests/doc_header.rs`, `doc_check/tests/lint_config.rs` | the scans' own lists | CI `link-free` |

The format is checked, never applied, as the other formatters are
([What is enforced, and where](#what-is-enforced-and-where), below);
`devtools/format.sh` fixes a drift. [`rustfmt.toml`](../rustfmt.toml) states
it: a line is at most 100 columns, and `style_edition` is the workspace's
edition.

**Imports are three groups, and a module is named once.** A file's `use`
items come in the order std, external crates (the workspace's other members
among them), then the crate's own (`crate`, `self`, `super`), a blank line
between two groups, and every name taken from one module is one `use`:

```rust
use std::collections::BTreeMap;

use fb_core::error_handling::{Error, Result};

use crate::molecule::{Molecule, nuclear_charge};
use crate::{BasisSet, ShellStamp};
```

rustfmt's `group_imports` and `imports_granularity` hold it, and both are
unstable options, which a stable rustfmt skips with a warning. So the format
is one nightly rustfmt's: the check and the fix run `cargo +<pin> fmt --all`,
`<pin>` being the pinned nightly toolchain the weekly's sanitizers run on,
`docker/Dockerfile.base`'s `RUST_NIGHTLY`, and a stable `cargo fmt --check`
is no gate. An option joins `rustfmt.toml` only if its reformat is
idempotent and changes no line outside `use` items and doc-comment code
blocks; `wrap_comments`, `normalize_comments` and
`format_code_in_doc_comments` are not adopted. The submodules under `deps/`
are ignored: their format is their repositories'.

The rules below are review's: no tool holds one yet, and each example is
the tree's own.

### Comments say why

**A comment gives the reason, in sentences a newcomer can parse.** Each
sentence has a subject and a verb, and names what it is about: no
possessive shorthand that leaves the verb out, such as "`n` its two terms
a live mode". What the code does is the code's to say; the comment holds
the constraint, the failure avoided or the alternative refused.
`core/host/src/log.rs`, where the logger registers its flush:

```rust
// Miri cannot make the foreign `atexit` call, so under Miri the
// flush is not registered and the buffered tail is not flushed at
// exit; the rest of the logger is interpreted as it runs.
```

### A doc comment's first paragraph

**The first paragraph of a doc comment is one sentence that stands
alone, at most 200 characters.** rustdoc prints it beside the item's name
in its module's index, where nothing around it explains it. It says what
the item is or does, in plain words; the detail follows after a blank
line, none of it deleted, and no contract is restated to fill the
sentence. clippy's `too_long_first_doc_paragraph` denies a longer first
paragraph on a module, a function, a type, a constant or a macro.
`device_margin` in `core/gpu/src/budget.rs` opened with its whole comment:

```rust
/// The device margin of a defaulted cap: the larger of 4 GiB and 5% of
/// the gpu's total memory. It covers what the budget does not count, the
/// kernels' stack the largest of it (`docs/memory.md`, "Caps and
/// margins").
```

and opens now with the sentence its index line needs:

```rust
/// The device margin of a defaulted cap: the larger of 4 GiB and 5% of
/// the gpu's total memory.
///
/// It covers what the budget does not count, the kernels' stack the
/// largest of it (`docs/memory.md`, "Caps and margins").
```

A member whose openings are not rewritten yet carries one crate-root
`#![expect]` of the lint, and `doc_check/tests/lint_config.rs` lists those
members, a list that only shrinks. The one other `#[expect]` of it is on
a generated `bindings` module, whose comments are its kernel header's.

### A module's header

**A file's leading `//!` block is at most 60 lines, and describes its own
file**: what the module holds and the rules that span its items. A
paragraph about a sibling's contents is the sibling's, an item's detail
its doc comment's, and a method's mathematics its page's
([`documentation.md`](documentation.md), "What a comment and a page
hold"). `doc_check/tests/doc_header.rs` holds the cap: a header longer
today is in its `CEILINGS` at its length, a maximum that only shrinks.

### One name per concept

**Within a file a concept has one name, and a short name one meaning.**
A reader who has learnt `n` or `k` once must not have to learn it again
forty lines on, and two names for one thing read as two things. In
`core/gpu/src/device/gpu/blas.rs` `m`, `n` and `k` are the BLAS's
dimensions in every call, as `gemm`'s doc states them: `op_a(A)` m × k,
`op_b(B)` k × n, C m × n.

### A test's name

**A test's name states the property it checks**, as a clause, so a failed
run's list of names says what no longer holds; `test_gemm_2` and
`it_works` say nothing. `core/host/tests/panic_hook.rs`:

```rust
fn a_tripped_check_ends_the_critical_line_with_its_operands() {
```

### A function's shape

**A function fits on two screens: at most 100 lines**, blank and comment
lines not counted (clippy's `too_many_lines`). **More than seven inputs
are a struct with named fields, never a tuple**, and a return of more than
two values of one type is a struct too. A tuple hides the count from
`too_many_arguments` and leaves its members without names, so two of one
type swap and still compile. `densities` in
`cc/gpu/src/ccsd/density/run.rs` takes its amplitudes so, two inputs that
count as one:

```rust
(t1, t2): (&[f64], &[f64]),
```

The three thresholds are
[`clippy.toml`](../clippy.toml)'s, repeated in each member's own.

What breaks the rule today is counted, not excused.
`doc_check/tests/shape_ceilings.rs` holds, for each member's code and its
test code, the `#[expect]`s and `#[allow]`s of `too_many_lines`,
`too_many_arguments` and `type_complexity` and the parameters that are a
tuple of two or more, each at its count in the test's `CEILINGS`. The
table only shrinks: a new long function is split, not bought with an
`#[expect]`. A PR that lowers a count edits its line, and the failure
prints the line to paste; where two such PRs meet, the later one takes the
line its own run prints.

### An allowed lint's reason

**A lint is suppressed by an `#[expect]` with a `reason`, on the narrowest
item that holds what the lint names.** An `#[expect]` that suppresses
nothing is itself a warning, so a suppression cannot outlive its cause
unseen; an `#[allow]` can, and clippy's `allow_attributes` denies it, as
`allow_attributes_without_reason` denies either attribute without a
`reason`. One case keeps the `#[allow]`: a lint that fires in only some of
the builds that compile the item (the library but not its test build, one
test binary of a module several share, one expansion of a macro, one
architecture, backend or feature), where an `#[expect]` would be
unfulfilled in the others. It stands under an `#[expect]` of the lint that
would refuse it, whose reason names the builds. `run_tenants!` in
`mrpt/gpu/src/nevpt2/adjoint.rs`, which the forward and the reverse both
expand:

```rust
#[expect(
    clippy::allow_attributes,
    reason = "fires only in the forward's expansions"
)]
#[allow(unused_mut, reason = "the forward's bars are not written")]
```

`allow_attributes` reads the outer attributes of a crate's own code: an
inner `#![allow]` that fires in only some builds, and one a macro's
expansion carries into other crates, stand as they are, each with its
reason.

**The `reason` says why the lint is wrong at this site, never what the
code is.** "the phase's inputs and buffers" is no reason: it describes the
arguments and leaves the lint standing. `memory` in
`core/gpu/src/device.rs`, on the one read of free memory:

```rust
#[expect(
    clippy::disallowed_methods,
    reason = "free memory read for the budget's cap, before anything runs: admission, not a width at run time"
)]
```

### Narrowing casts

**An integer cast that can truncate, wrap or lose a sign is checked: a
`try_from`, or an `as` whose bound an always-on check holds.** clippy's
`cast_possible_truncation`, `cast_possible_wrap` and `cast_sign_loss` name
the casts. Which form one takes:

1. A bound no check states, in a function that returns a `Result`: the
   type's `try_from`, its failure mapped to the function's error. A value
   that is clamped is clamped by `try_from` too, and needs no error.
2. A bound an always-on `#[requires]` states, on the function or on the
   constructor that stored the value: the `as` stays, under an `#[expect]`
   on its statement whose reason names the contract. A check that refuses
   the value in every build, as a constructor's returned error does,
   counts as one.
3. A bound only a `#[debug_requires]` or a comment states: the contract is
   made always on, since the value becomes a BLAS dimension or a launch
   size, and the cast is then form 2; or the cast becomes form 1. A product
   bounds a factor only while the others are at least one, so a contract
   that says so is always on too.
4. A widening is `T::from(x)`, never `as`.

A loop's counts are cast once, at its top, and never checked an element at
a time. `Davidson::read_projected` in `recipes/gpu/src/davidson.rs`:

```rust
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "Davidson::new's contracts, and m is at most the subspace"
)]
let (ni, mi) = (n as i32, m as i32);
```

Test code casts freely: its sizes are literals, so a test binary's root and
a `#[cfg(test)]` module carry one `#[expect]` of the lints that fire in
them.

### What non-test code never does

**Outside tests, each of these is refused by a lint, and a site that
keeps one says why in an `#[expect]`.**

- **No `unwrap`** (`unwrap_used`). A failure that can happen is the
  function's error; one that cannot is an `expect` whose message says why
  not. `link_kernel_lib` in `kernel_lib.rs`:

  ```rust
  .expect("capi_dir() is four directories below the build directory");
  ```

- **A library prints nothing** (`print_stdout`, `print_stderr`,
  `dbg_macro`): a line is the logger's, a value is returned. A binary's own
  stdout stays, under an `#[expect]` on the function that writes it.
- **No value is printed by its `Debug` form** (`use_debug`) but one whose
  only form it is, a `Duration` or a name written as a Rust literal.
- **A float is not compared with `==`** (`float_cmp`): the comparison is a
  named tolerance, or `to_bits` equality, or it stands under an `#[expect]`
  whose reason says which exact value is meant, a literal 1.0 or a number
  copied bit for bit.
- **A function that returns a `Result` does not panic on an outcome**
  (`panic_in_result_fn`): a failure of the run is an error. A body
  `assert!` that [`testing.md`](testing.md), "Contracts are part of the
  spec", leaves in place, on state the body produces or a caller's bug
  named under `# Panics`, stands under an `#[expect]` saying which.
- **A public function that returns a `Result` names its errors under
  `# Errors`** (`missing_errors_doc`).
- **No must-use value is dropped by `let _`** unsaid
  (`let_underscore_must_use`): the `#[expect]` on the statement says why
  the result has nowhere to go.
- **No placeholder** (`todo`, `unimplemented`).

Test code is left out. [`clippy.toml`](../clippy.toml), and each member's
own, set `allow-unwrap-in-tests`, `allow-print-in-tests`,
`allow-dbg-in-tests` and `allow-panic-in-tests`, which cover a `#[test]`
and a `#[cfg(test)]` module. A test binary's helpers they do not reach, so
its root carries one `#![expect]` of the lints that fire in it, with the
reason `a test binary`, and a test module one for the lints no key covers.
`doc_check/tests/lint_config.rs` holds the keys and that nothing else
suppresses one of the lints over a crate or module.

### Tolerances

**A tolerance is a named constant whose doc comment says where its value
comes from**: the page and section that fix the bar, or the analysis in
the module's doc. A bare `1e-9` at an assertion is a number nobody can
check against its reason. `mp2/gpu/tests/mp2_density_device.rs`:

```rust
/// The density phase's E_os, E_ss and pair energies against the pair
/// phase's, Eh (`docs/mp2.md`, "The bars", between placements; the module
/// doc).
const ENERGY_BAR: f64 = 1e-11;
```

### A source file's length

**A file does one job, and the first sentence of its module doc names
it.** A file that needs "and" to say what it is for is two files, and it is
split along that line: a phase of the method, a kind of term, a type with
its impls, the tests of one property. The length is the check, since a
scan can count lines and cannot count jobs:

| File | Cap | Counted |
| --- | --- | --- |
| A member's `.rs` | 1,000 lines | all but its `#[cfg(test)]` modules |
| A file of tests: one under a `tests`, `benches` or `examples` directory, or a test module in a file of its own (`tests.rs`, `*_tests.rs`) | 1,500 lines | the whole file |
| A step's file, under `steps/src/steps/` ([`step.md`](step.md), "The step's side and the method crate's") | 400 lines | all but its `#[cfg(test)]` modules |

A generated `bindings.rs` has no cap. The check is a ratchet
(`doc_check/tests/source_length.rs`): a file over its cap today is in
`CEILINGS`, one line each, with its length as its ceiling, and a new file
has its cap from birth. A ceiling is a maximum. A listed file passes at or
under it and fails above it; the PR that brings one to its cap drops its
line, and the check fails until it does. Anyone may lower a ceiling to the
file's length, and nobody has to: a PR that shortens a listed file need
not touch the list. No line is added to it.

### Lints whose fix is mechanical

**A lint whose fix clippy writes itself, and which changes no result, is
denied rather than reviewed.** [`Cargo.toml`](../Cargo.toml)'s
`[workspace.lints]` holds the list, and `cargo clippy --fix` clears a hit:

| Lint | What it asks for |
| --- | --- |
| `assert_is_empty` | `assert!(x.is_empty())` compares with an empty value, so a failure prints what `x` held |
| `cast_lossless` | a widening cast is `T::from(x)`, which stops compiling if a type changes and the cast begins to narrow |
| `elidable_lifetime_names` | a lifetime named once is `'_` |
| `explicit_iter_loop` | a loop is over `&x`, not `x.iter()` |
| `if_not_else` | an `if` with an `else` tests the positive condition |
| `implicit_clone` | a copy of an owned value is `.clone()`, not `.to_vec()` or `.to_owned()` |
| `manual_assert` | `if … { panic!() }` is an `assert!` |
| `map_unwrap_or` | `.map(f).unwrap_or(x)` is one call |
| `range_plus_one` | `a..b + 1` is `a..=b` |
| `redundant_clone` | a value not used again is moved, not cloned |
| `redundant_closure_for_method_calls` | a closure that only calls a method is the method's path |
| `semicolon_if_nothing_returned` | a block's last statement that returns `()` ends in `;` |
| `single_match_else` | a `match` on one pattern and a wildcard is an `if let … else` |
| `str_to_string` | a `&str` becomes a `String` by `.to_owned()` |
| `unnecessary_struct_initialization` | a value is passed on, not rebuilt from its own fields |
| `unreachable_pub` | a `pub` no other crate can reach is `pub(crate)`, so `pub` marks API and nothing else |
| `unused_qualifications` | a name already in scope is written without its path |
| `use_self` | an `impl` names its own type `Self` |

`unreachable_pub` is judged in every build: an item some build's features
re-export stays `pub`. A generated `bindings` file is not edited, so its
`mod` line carries the `#[expect]` where a declaration is not re-exported.

### Considered and not adopted

These lints were run over the tree and are left off; each entry is the
reason, so that a lint is proposed again only with an answer to it.

- `suboptimal_flops`, `imprecise_flops`: they rewrite arithmetic to
  fused and special-function calls, which changes results.
- `manual_midpoint`: almost every site is a symmetrization of `f64`s,
  `0.5 * (a + b)`, which reads as its equation, and no lint here touches
  floating-point arithmetic.
- `doc_markdown`: it takes chemistry's names for identifiers.
- `min_ident_chars`, `many_single_char_names`: index letters are the
  notation.
- `similar_names`: `gamma` and `gamma2`, or `h_x` and `s_x`, are alike
  because the quantities are.
- `module_name_repetitions`: an item is read where it is imported, without
  its module's name beside it.
- `must_use_candidate`: it marks each public function that returns a value, and `Result` and the
  guards are `must_use` already.
- `missing_const_for_fn`: `const` on a public function is a promise, made
  when a constant needs it.
- `redundant_pub_crate`: it asks for `pub` where `unreachable_pub` asks for
  `pub(crate)`.
- `shadow_unrelated`: a rebinding that ends the old name's use is wanted.
- `arithmetic_side_effects`: it fires on index arithmetic, and
  the debug build's overflow checks run in every gate.
- `as_conversions`: it bans the widening casts with the lossy ones; the
  three lints that name a narrowing are denied instead ("Narrowing casts",
  above).

## Kernel sources

The style of the kernel sources: the `.cu`, `.cuh` and `.h` of the kernel
libraries (`integrals/kernels/`, `recipes/kernels/`, `localization/kernels/`,
`core/kernels/`, `mp2/kernels/`, `cc/kernels/`, `ci/kernels/`) and of `device_headers/`, which they share. It is what is left of the C++
tree's style guide; the rest went with that tree and reads on at
`cpp-final:docs/style.md`. The layer
between this half and the Rust one (the C header, the launch wrapper, its statuses and its
scratch) is [`gpu_layer.md`](gpu_layer.md)'s.

### What is enforced, and where

| Rule | Tool | Config | Runs at |
| --- | --- | --- | --- |
| C++ layout (100 columns, 2-space indent, LLVM base) | clang-format 20.1.8 | [`.clang-format`](../.clang-format) | commit hook, CI `lint` |
| Python layout (88 columns) | `ruff format` | `pyproject.toml` `[tool.ruff]` | commit hook, CI `lint` |
| Python lint | `ruff check` | `pyproject.toml` `[tool.ruff.lint]` | commit hook, CI `lint` |
| CMake lint (80 columns) | `cmake-lint` | [`.cmake-format.yaml`](../.cmake-format.yaml) | commit hook, CI `lint` |
| Fixed-width integer types only (see [Integer types](#integer-types)) | `devtools/check-int-types.py` | the script's `EXEMPT_FILES` | commit hook, CI `lint` |
| Statically sized shared memory (see [Shared memory](#shared-memory)) | `devtools/check-shared-mem.py` | the `dynamic-smem-ok:` marker | commit hook, CI `lint` |
| No hand-written ceiling division (see [Launch shape and integer rounding](#launch-shape-and-integer-rounding)) | `devtools/check-ceil-div.py` | the script's `EXEMPT_FILES` | commit hook, CI `lint` |
| `launched()`, the packed triangle's names and no alias of `kFourWarps` (see [Launch shape and integer rounding](#launch-shape-and-integer-rounding)); no `using namespace`, and kernels in a `device` namespace (see [Namespaces](#namespaces)); no block comment, and a header comment's brief (see [Comments](#comments)) | `devtools/check-kernel-style.py` | the script's `EXEMPT_FILES` | commit hook, CI `lint` |
| Names (see [Naming](#naming)) | clang-tidy, the image's, `readability-identifier-naming` | [`.clang-tidy`](../.clang-tidy) | the nightly, `devtools/kernel-tidy.sh` |
| Whitespace, line endings, final newline | editor + pre-commit | [`.editorconfig`](../.editorconfig) | commit hook |

The two formatters only ever run in check mode from a hook or in CI, and fail
when a file has drifted. To fix the drift, run them yourself:

```sh
devtools/format.sh              # format every tracked file in place
devtools/format.sh path/to/file # just these files
devtools/format.sh --check      # what the hook and CI run
```

The emitted kernels are read where they are emitted. `format.sh --check` and
the four `check-*.py` scripts take `--emitted DIR`, the entry
`devtools/emit-kernels.py` prints, and check the kernel sources under it
too; CI's `lint` passes it and the commit hook, which sees tracked files
alone, does not ([`testing.md`](testing.md), "Gates"). clang-format reads an
emitted unit under the `.clang-format` of its directory in the checkout,
which for a directory of generated kernels disables the format, and
`--emitted` never rewrites.

No hook reformats a file. A formatter running as a
hook rewrites whole files
without you seeing it, and the real change gets lost among the restyling.
Running it yourself means you see the diff before you commit it. The tool
versions come from `uv.lock`, so the host and the image produce identical
output. Bumping clang-format can reformat the whole tree, so do it as a commit
of its own.

No hook runs clang-tidy, and CI does not: it replays a compile command, and
no server configures the CMake project. [`.clang-tidy`](../.clang-tidy) is
the naming table below and nothing else, one option per row, and
`devtools/kernel-tidy.sh` runs it over every hand-written translation unit
of a HIP build tree, where a `.cu` is clang's to parse (`-x hip`; nvcc's
command lines are not clang's), with the headers each includes. The
nightly's CUDA leg calls it after the cross-backend compile
([`testing.md`](testing.md), "The nightly"), so a breach is found the night
after it merges; run it by hand after `cmake --preset hip` when a change
adds names. It exits 2, never 0, when it cannot run. A generated kernel's
names are its generator's and are not checked.

#### Escaping the formatter

`// clang-format off` / `// clang-format on` is allowed in one case only: a
table whose column alignment carries meaning. Don't use it to protect a
hand-wrapped line you happen to prefer.

### Naming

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
namespace scope. If it is fixed at compile time, it gets the `k` prefix
(`.clang-tidy`'s `ConstexprVariable*` and `GlobalConstant*`).

**Macros** all start with `FBF_`. The prefix keeps a macro clear of any name
that an including file, or a third-party header it pulls in, might also
define. CMake options and cache variables (`FREE_BREAKFAST_GPU_BACKEND`) and
environment variables (`FREE_BREAKFAST_FAST_TESTS`) keep the full
`FREE_BREAKFAST_` prefix: they live in a global namespace shared with every
other project.

**The C ABI's names are the exception to all of the above**: a header the
bindings script reads is plain C, so its names carry the prefix no namespace
can (`fb_`, `FB_`), as `device_headers/fb_launch.h`'s do
([`gpu_layer.md`](gpu_layer.md), "From bridge to C ABI"). `.clang-tidy`
exempts them by that spelling.

#### Namespaces

- **Launchers and kernels live in a `device` leaf.** A library with no
  namespace of its own uses the flat `free_breakfast::device`; one with a
  method layer's namespace nests the leaf under it
  (`free_breakfast::localization::device`). Never `device::localization`.
  A wrapper's `extern "C"` definition sits inside the leaf too, after its
  anonymous namespace: the name it defines is the header's, whatever
  namespace encloses it, and its body then needs no `using namespace`.
- **Inside a nested `X::device`, the flat `free_breakfast::device` is no
  longer an enclosing scope**, so an unqualified `block_reduce`
  (`device_headers/block_reduce.cuh`) does not resolve. Fix it with a
  using-declaration naming what the file borrows, as
  `localization/kernels/pipek_mezey/pipek_mezey.cu` does, not by qualifying
  every call site and not with `using namespace`, which no kernel source
  writes at any scope.
- **A register of generically-named things takes a namespace**:
  `free_breakfast::math` (`math::idivup`).
- **File-local kernels and helpers go in an anonymous namespace.** It is the
  only way to keep them out of the device-link namespace.
- **A header a `.cu` includes is text, so everything it declares is public.**
  Keep helpers out of `device_headers/`, or make the helper a deliberate,
  documented part of it.

### Integer types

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
kernels, tracked or emitted.

### Launch shape and integer rounding

**Size a launch with `device_headers/`'s names, written as they are.** Before
writing a small helper or a constant, look there. If a second file needs
something that is not there, add it there rather than writing a second copy.
`launch.cuh` has a one-thread-per-item launch's grid (`item_blocks`, and
`strided_blocks` for one that strides), a thread's `item()` and the status
of the launch just enqueued (`launched()`, never a second cast of `wwr_get_last_error()`);
`primitives.h` has the packed triangle's length (`math::triangle_len`) and
its two indices, row by row (`math::lower_index`) and column by column
(`math::lower_column_index`), so no file writes `n * (n + 1) / 2` again.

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
  enforces this half.

`devtools/check-kernel-style.py` holds `launched()`, the triangle's names
and the bare alias (`constexpr <type> kName = kFourWarps;`, cast or not).
Whether a constant derived from the launch shape has a meaning of its own
is left to review.

### Numeric constants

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

### Shared memory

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

### Atomics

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

### Comments

- Use `///` comments on everything a header declares, and `//` for
  everything else, a file's opening comment included. Don't use `/* … */`
  or `/** … */`, in a plain-C header either.
- **The first line of a `///` comment is the brief**: text, before any
  blank line or `@param`. A header that never crosses may tag it `@brief`.
  A plain-C header of the C ABI never does: its `///` comment is the
  wrapper's contract, and the bindings script copies it into rustdoc as
  written, tag and all ([`documentation.md`](documentation.md), "The C
  header").
- Explain *why*: the constraint, the failure the code avoids, or the
  alternative that was rejected. Don't restate what the code says.
- When a comment no longer matches the code, fix the comment in the same
  change.

`devtools/check-kernel-style.py` holds the first two. It ignores comments
and string literals wherever a rule is about code, and skips
FelizJueves-generated kernels.

## Python

`tests/pytest/`, `tools/`, `devtools/*.py` and the hooks under
`devtools/hooks/`.

### The lint families, and a suppression's reason

`ruff check` selects `E`, `F`, `I`, `UP`, `B`, `RUF`, `SIM`, `C4`, `PIE`,
`PTH`, `PLE`, `PLW` and `BLE`, and the rules of "A function's shape and its
annotations". pytest-style (`PT`) and `S101` stay out: an `assert` is how a
test and a generator state their bars.

A rule that is wrong over the whole tree is an entry of `ignore` in
`pyproject.toml`'s `[tool.ruff.lint]`, under a comment that gives the
reason. For these families a file is ignored alone only when its bytes are
an input hash of a committed reference (the reference's `inputs.files`): it
keeps the codes it trips, each still tripped, until that reference is next
regenerated. A rule that is wrong at one site is suppressed on its line, by its code and
the reason after two hyphens:

```python
except Exception:  # noqa: BLE001 -- the guard fails open on any error
```

The reason says why the rule is wrong there, not what the line does. An
`E402` alone needs none: the import sits below the `sys.path` or
`importorskip` line that makes it importable. A suppression that
suppresses nothing fails `ruff check` (`RUF100`). `experimental/` is
linted by the same set, and its suppressions are not held to the form.

### A function's shape and its annotations

A function does one job, and takes what it needs by name and by type:

| A function has at most | Limit | Rule |
| --- | --- | --- |
| independent paths (cyclomatic complexity) | 15 | `C901` |
| branches | 12 | `PLR0912` |
| parameters | 7 | `PLR0913` |
| statements | 60 | `PLR0915` |

More than seven inputs are a dataclass, whose fields carry the names, the
types and the defaults. A boolean is passed by keyword (`FBT`): `True` at a
call says nothing. Every parameter and every return is annotated (`ANN`);
`Any` is allowed, for a PySCF object or parsed JSON. A function returns
what it computes: it fills no caller-supplied list or dict as a second
return value.

A file that breaks one of these rules is one line of
`[tool.ruff.lint.per-file-ignores]`, naming exactly the codes it breaks. The
list only shrinks: a new file meets every rule, and the change that fixes a
file's last finding of a code drops the code, or the line, and lowers the
counts in `tests/pytest/test_ruff_ratchet.py`. Two directories are ignored
whole: `experimental/` for all of these rules (prototypes, built by hand),
and `tests/pytest/` for `ANN` (fixtures and parametrised cases).

### What is enforced in Python, and where

| Rule | Tool | Config | Runs at |
| --- | --- | --- | --- |
| Layout (88 columns, Python 3.11 syntax) | `ruff format --check` (`devtools/format.sh --check`) | `pyproject.toml` `[tool.ruff]` | commit hook, CI `lint` |
| Lint: the families of "The lint families, and a suppression's reason", and "A function's shape and its annotations" | `ruff check` | `pyproject.toml` `[tool.ruff.lint]` | commit hook, CI `lint` |
| Whitespace, line endings, final newline | editor + pre-commit | [`.editorconfig`](../.editorconfig) | commit hook, CI `lint` |

### A Python file's length

**A `.py` under `devtools/`, `tools/` or `tests/pytest/` is at most 1,000
lines**, every line counted, and is split as a Rust file is
([A source file's length](#a-source-files-length)): one job a file, the
module docstring's first sentence naming it. The same ratchet holds it,
`CEILINGS` in `tests/pytest/test_source_length.py`, a ceiling a maximum
there too.

## Shell

Every tracked `.sh` outside the submodules and `experimental/`: the
scripts of `devtools/`, `docker/` and `.devcontainer/`. No formatter
lays a script out: `shfmt` is not adopted, since it would reflow every
script and hold no rule below.

### What is enforced in shell, and where

| Rule | Tool | Config | Runs at |
| --- | --- | --- | --- |
| Lint: every finding of `shellcheck -x`, a sourced file followed | the `shellcheck` hook, by `uv.lock`'s `shellcheck-py` | [`.shellcheckrc`](../.shellcheckrc); which scripts, the hook's `files` and `exclude` in `.pre-commit-config.yaml` | commit hook, CI `lint` |
| Strict mode, and a reason on each silenced finding (below) | pytest (`tests/pytest/test_shell_style.py`) | | CI `test` |
| Whitespace, line endings, final newline | editor + pre-commit | [`.editorconfig`](../.editorconfig) | commit hook, CI `lint` |

### Strict mode

A script that is run sets `set -euo pipefail` within its first 15 lines
of code, so a failed command, an unset variable and a failed stage of a
pipeline each stop it. A step that may fail without stopping the script
says so where it is called (`|| …`), never by leaving `-e` off.

Two kinds of file are exempt, each by a line that says which it is:

- A file that is only sourced sets nothing, because the options would
  become its caller's. Its header carries the line `# sourced, not run`
  (`devtools/lib.sh`, `devtools/config.sh`).
- A script whose job is to keep going past a failing probe
  (`devtools/doctor.sh`) sets `set -uo pipefail # no -e: <the reason>`.

### A silenced finding

A finding is fixed. Where shellcheck is wrong about a line, its
directive carries the reason after a second `#` on the same line:

```bash
# shellcheck disable=SC2034 # the caller reads CONFIG_ARGS
```

A file shellcheck cannot follow is named to it by a `# shellcheck
source=` directive, which silences nothing.
