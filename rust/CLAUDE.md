# rust/CLAUDE.md

The Rust rebuild. `README.md` has the crate list and "Build and test";
`docs/design.md` indexes the design docs. This file points into them.

**The `rust-rebuild` agent** (`.claude/agents/rust-rebuild.md` at the
repository root) is this file at length: what to read for which task, the
design questions, the checks to run and what to report. Delegate work under
`rust/` to it. `doc_check/tests/section_citations.rs` checks its section
citations, and this file's, so a renamed heading breaks them.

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

**Use the safe wrappers, not `wwr-sys`:** copies through
`fb_core_gpu::device::Stream`'s `upload`, `download` and `copy_device`, a device
zero through `Stream::zero`, BLAS, the dense solver and the recipes'
kernels through `fb_core_gpu::device::GpuResources` (`gemm`, `syevd`,
`inverse_sqrt`, …), a kernel launch through its binding crate's safe API,
and device memory through `fb_core_gpu::budget`'s buffers.

**A new rule joins the register.** `docs/rules.md` lists every rule these
docs state and what checks it; a rule added to a doc gets a row there with
its check, or `**unenforced**` if nothing can yet. `fb-doc-check` fails a
row that names a check that does not exist. A PR that builds a feature whose
row is `**unenforced** (not built: ...)` ships that row's check and flips it
(`docs/rules.md`, "Enforced at birth").

**Gates:** `devtools/test.py pr --only cargo` from the repo root, and the
commit hook's `cargo fmt --check` and clippy `-D warnings`. The hook's
clippy reaches only the link-free crates; tier 4 of the gates lints the
crates that link, after building the library.
