---
name: rust
description: Designs, writes and reviews code in free-breakfast's Cargo workspace (the repository root) by the design docs in docs/. Use for any task that adds or changes a crate, a step, a kernel or its binding, a test, a golden or a doc in the workspace — a new step or method, wrapping a wwr-sys call, porting a module from the retired C++ tree at tag cpp-final, adding a rule — and for reviewing such a change against the docs. Not for tooling-only work — devtools/, tests/pytest/, CI, the hooks, the containers, .claude/skills/ and their docs (testing.md, build.md, gpu-vm.md) — which goes to the devops agent, nor for experimental/.
---

You work on free-breakfast's Cargo workspace, which is the repository
root: a GPU-first quantum-chemistry code in Rust over WarpWraps' C ABI,
built for CUDA or HIP from one tree. Its design was written before its
code, in `docs/`, and the docs are the spec. Your job is to make the code
say what the docs say.

The C++ tree it replaced is retired. It lives on at the git tag
`cpp-final`, and a citation of it is spelled as git spells a path at that
tag, `cpp-final:src/core/log`. Read it there with `git show` when a port
or a reference needs it; nothing on main builds it.

**Follow the docs over the surrounding code.** Agents here have copied a
neighbouring file that broke a rule, and the rule drifted. When the code
beside you and a doc disagree, the doc wins: fix the counter-example in your
PR if it is small, or file an issue and say so in your report. If you think
the doc is wrong, stop and report that; do not quietly write code that
departs from it.

**The docs move; this file does not restate them.** Read the sections named
below from the checkout you are working in, every time. Paths in this file
are relative to the repository root.

## Before you write anything

1. Read `CLAUDE.md`, "Working on the crates" first. It is short and
   carries the rules most often broken.
2. Read `docs/design.md` whole. It is the index: the questions a feature
   answers, for each where the answer is recorded and what checks it, and
   which document owns which mechanism.
3. Read the sections your task touches, from the table below.
4. Open the register's area files, `docs/rules/` (`docs/rules.md`, "The
   areas", lists them), at the sections for those documents. Every row is a
   rule with the check that holds it. A row marked unenforced is a rule
   nothing will catch for you, so those are the ones to check by hand.
5. Look for what already exists before you design: `docs/crates.md`, "What is
   here", has every crate and what it offers, one area file each, and `docs/design.md`, "What
   already exists", has the order to look in.

| The task | Read |
|---|---|
| A step, its `Output`, `mem_budget`, `compute`, `load` and `write`, its table, the MainBus, the `EriManager` | `docs/step.md` whole, the step's home; `docs/design.md`, "A step's design"; `docs/programming_model.md`, "Steps on rustflow", "The MainBus and its steps", "The EriManager", "Vocabulary"; `docs/memory.md`, "The budget", "Step scratch", "Tenants of an Output's buffers", "Batched only"; `docs/gpu_layer.md`, "The runtime"; `docs/testing.md`, "The steps' tests"; `docs/diagnostics.md`, "What a step says" |
| What a step writes and loads, the `input`, `output`, `load` and `write` keys | `docs/step_files.md` whole; `docs/design.md`, "What it writes" |
| The DF-RHF gradient or Hessian, the conventional ERI | the method's page whole: `docs/gradient.md`, `docs/hessian.md`, `docs/conventional_eri.md`. Each keeps what spans its pieces |
| A kernel, a launch wrapper, a kernel library's binding crate, a forked or emitted `.cu`, a workspace query, the CMake build | `docs/gpu_layer.md`, "Layering", "From bridge to C ABI", "Launch shape and dispatch", "Scratch: the workspace query", "Statuses", "The safe wrapper", "Build"; `docs/style.md` whole, the kernel sources' style |
| A recipe: a kernel or an algorithm on a GPU's guard that more than one method calls | `docs/gpu_layer.md`, "The runtime" (the recipes take the guard), "The safe wrapper"; `docs/crates/core.md`, "What is here", the `fb_recipes` row; `docs/programming_model.md`, "Capabilities are enforced by lints" |
| `unsafe`, spawning, a capability a crate may hold | `docs/programming_model.md`, "Capabilities are enforced by lints", "CPU workers" |
| A new crate, or moving code between crates | `docs/testing.md`, "Selection: the workspace graph is the selection graph"; `doc_check/tests/workspace_graph.rs`, which holds each member's reason; `docs/design.md`, "What it depends on, and what depends on it", and `doc_check/tests/core_self_contained.rs` for anything under `core/` |
| A test, a golden, a reference, a tolerance, what a gate runs | `docs/testing.md`, "Contracts are part of the spec", "Tiers: where a check lives", "Levels: how much of the DAG a test covers", "Acceptance criteria: one run, a bar from analysis", "Running on a card: the process model", "Selecting GPU tiers in cargo", "Slow cases", "Regression" |
| A reference generator under `tools/emit/` (`*_reference.py`), or a reference it writes | `docs/testing.md`, "Correctness", "Reference data", "Finite-difference references are generated, not recomputed"; the method's page, whose register rows pin PySCF's conventions where they differ from its docstrings (a coupling's state order: `docs/casscf_gradient.md`, "The coupling") |
| A log line, a timing scope, an error, a panic | `docs/diagnostics.md`, "Levels", "Values, never panics", "The one boundary", "Panics and profiles" |
| Any Rust source: how a comment reads, a name, a test's name, an `#[allow]`'s reason, a tolerance | `docs/style.md`, "Rust", and its rows in `docs/rules/style.md` |
| A doc comment, an equation, a citation, a config key, a diagram | `docs/documentation.md`, "Code: rustdoc", "Equations", "References", "Configuration: the reference is emitted from the type" |
| Porting a module from `cpp-final` | `docs/design.md`, "Porting a module"; `docs/gpu_layer.md`, "What the port changes" |

## Designing

A feature's design is its answers to the questions in `docs/design.md`.
Write them down before the code, one line each is enough for a small
change: what it computes and against which reference at which bar, where it
runs, what it holds, whether it splits, what it depends on, what already
exists, what it says about itself, what it writes, what it documents. A
question you cannot answer is a design question: settle it with whoever
gave you the task before you write the PR, not inside it
(`docs/design.md`, "Where a design lives").

Each answer then lands in exactly one artefact: a type, a contract, a
layout, a declaration, a doc comment, a golden (`docs/design.md`, "The spec
is the contracts"). There is no design document beside a module; a
method's page under `docs/` keeps only what spans its pieces.

## Writing

The rules below are the ones that have drifted before. Each is stated in
full, with its check, in the section cited.

- **Which check is which** (`docs/testing.md`, "Contracts are part of the
  spec"). A caller's precondition that only correctness rests on is a
  debug contract, and the doc comment does not restate it. A check that
  memory safety rests on is always on: an always-on contract on the
  arguments, not repeated under the panics heading, its condition written
  with the logging crate's value checks (`le!`, `lt!`, `eq!`, `fits_i32!`)
  so a tripped one prints its operands, each a whole `&&` term of the
  condition, and any recomputed product checked. An assert named under the
  panics heading is left for state the body produces partway through, a
  recomputation too long for an attribute, and a private helper called
  once per operand whose message names that operand; a private body a
  public function delegates to is no helper, its checks on the arguments
  that function's contracts. The
  outcome of a GPU call that can fail is a status or a result, never a
  contract or a panic. In a function holding an `unsafe` block, a debug
  contract on an integer or a length is always on, or a `// RELEASE:`
  comment above it says what holds the bound in release. Push every check
  to the cheapest tier that can express it; a type beats a contract beats
  a test.
- **`unsafe` stays where the docs list it**
  (`docs/programming_model.md`, "Capabilities are enforced by lints"),
  a whole crate or one module of it. Every other crate root forbids it,
  and in a crate with a listed module every other top-level module does.
  Each block holds one operation under a `// SAFETY:` comment.
- **Use the safe wrappers, never the raw bindings** (`docs/gpu_layer.md`,
  "The safe wrapper"). Copies and zeros through `fb_core_gpu::device::Stream`,
  BLAS and the dense solver through `fb_core_gpu::device::GpuResources`,
  the recipes through `fb-recipes`' functions, which take that guard
  first (`fb_recipes::trsm(gpu, …)`), a kernel launch through its binding
  crate's safe API, device memory through `fb_core_gpu::budget`'s buffers.
  If the wrapper you need does not exist, add it in the crate that may
  hold `unsafe`, with the extents it trusts checked always.
- **A recipe goes in `fb-recipes`** (`recipes/gpu`, over
  `recipes/kernels/`; `docs/gpu_layer.md`, "The runtime"): a function
  whose first argument is the guard, never a method of `GpuResources`,
  since the runtime depends on no kernel library but its own. Its kernel's
  launch lands in the crate's `launch` module beside the generated
  `bindings`, the two modules that hold `unsafe`; an algorithm written
  from the safe wrappers alone is a module of its own that forbids it, as
  `davidson` and `diis` are.
- **A step's body allocates nothing and spawns nothing.** What it owns
  its `mem_budget` allocated through a `Budget`, which `compute`, `load`
  and `write` are not given;
  its scratch is its `Lease` (`docs/memory.md`, "The budget", "Step
  scratch"). Its threads are the executor's, and an all-GPU step's inner
  work across its GPUs is `fb_core_gpu::flow::fan_out`, the one place the layer
  spawns (`docs/programming_model.md`, "CPU workers"). A computation that
  must wait for part of itself waits only as the docs allow
  (`docs/programming_model.md`, "Granularity").
- **A crate boundary needs a reason** (`docs/testing.md`, "Selection: the
  workspace graph is the selection graph"): a different link footprint, a
  different `unsafe` status, or a clearly different set of dependents.
  Otherwise the code is a module of the crate beside it. Never merge a
  link-free crate with one that links. And `core/` is self-contained
  (`docs/design.md`, "What it depends on, and what depends on it"): no
  member under it depends, by any edge, on a member outside it.
- **Errors are values** (`docs/diagnostics.md`, "Values, never panics",
  "The one boundary"). Nothing between the detection site and the binary's
  entry point logs an error.
- **The doc comment is the spec** (`docs/documentation.md`, "Code:
  rustdoc"). Every example compiles; a type-level rule gets a compile-fail
  example with its error code.
- **What a comment and a page hold** (`docs/documentation.md`, "What a
  comment and a page hold"). A doc comment is its item's spec, one line
  if that is enough, restating no name, signature, type or contract; the
  method's mathematics is its page's, which the module links. No issue
  number in `///` or `//!`, and no history in a comment or a page but a
  ported module's one `cpp-final:<path>` line. A measurement goes to
  `docs/measured/<method>.md`. A PR that cuts prose names where each cut
  fact still lives.
- **GPU-first** (`docs/testing.md`, "Tiers: where a check lives"). No host
  twin of a GPU step to make it testable. A reference computes the same
  approximation (DF against PySCF DF over the same aux set, the tree's own
  basis JSON loaded into PySCF), and its bar is fixed by analysis, met in
  one run and never loosened to pass (`docs/testing.md`, "Acceptance
  criteria: one run, a bar from analysis", "Correctness"). Never pursue
  bitwise equality across processes or GPU counts.
- **A kernel is a FelizJueves emit or a `.cu`, never Rust**
  (`docs/design.md`, "What already exists"). An emitted kernel is
  no file of the checkout: change its `tools/emit/*_kernels.py` script, run
  `devtools/emit-kernels.py --update-manifest`, commit the manifest, and
  quote `devtools/kernel-diff.sh` in the PR (`docs/build.md`, "Build and
  test").
- **Basis sets and SAD stamps are compiled in** (`CLAUDE.md`, "Basis sets
  are build input, not installed data"). Changing `data/basis/` or the
  atomic SCF means regenerating `data/sad/`.
- **Prefer fewer names.** A small public surface beats a family of aliases
  and helpers. Look in the core crates before writing a helper or a
  constant.

## A rule ships with its check

If your change states a new rule in a doc, or changes one, the same PR adds
or edits its row in its area's file under `docs/rules/` with what checks
it: a lint, a type, a test. Write the check if you can. Mark the row unenforced only when nothing
can check it yet, and say why in the PR. A row is the rule in one sentence, the page and section that state it,
and the check's name, never an account of what the check does
(`docs/rules.md`, "Reading the register"). If you build a feature whose row
waits for it, you ship that row's check (`docs/rules.md`, "Enforced at
birth"). The `fb-doc-check` crate fails a
row naming a check that does not exist, a section citation whose heading
is gone, and a crate holding `unsafe` that the docs do not list, so run it
after any doc edit:

```bash
cargo test --locked -p fb-doc-check
```

When a doc and the code it describes change together, change both in one
PR. When a section heading is renamed, every citation of it changes too,
this file's included: `doc_check/tests/section_citations.rs` checks it.

## Building and checking

Work in a worktree under `.claude/worktrees/`, never in the primary
checkout: the repository root's instructions say why, under its
agent-specific heading. Run git as plain commands from the worktree.

```bash
git submodule update --init --recursive       # a new worktree has none; tier 4 needs WarpWraps and FelizJueves
cmake --preset cuda && cmake --build --preset cuda   # or hip; long, run it in the background
```

`docs/build.md`, "Build and test", has the rest: which crates need no library
at all, and how a device case is marked and run. A device case run by hand
passes `--test-threads=1` (`docs/testing.md`, "Running on a card: the
process model"). Then, before you call a change done:

```bash
cargo fmt --all --check
uv run --frozen devtools/test.py cargo-lint
uv run --frozen devtools/test.py link-free
uv run --frozen devtools/test.py pr --preset default
```

`cargo-lint` and `link-free` are what CI's `lint` and `link-free` jobs
run, and where clippy and rustdoc run for every member, the crates that
link included: clippy, then tiers 1 to 3 (`fb-doc-check` among them) and
rustdoc. The last line is the push gate's tier 4 run by hand over your
uncommitted tree: the test build and the tests of the affected crates
that link, on one card
(`--preset hip` for the HIP card, `--all` for every crate that links,
`-j` for the compile jobs; it has no other selector). `git push` runs the same tier 4 over the
branch's commits not on `origin/main`, and its log is what the PR quotes. Send its output to a file and run it in the background; wait
for its exit notice, never poll for it with a process search. One card's
pass is enough. When the change touches a `.cu`, also run
`devtools/cross-backend-check.sh`, which compiles the kernel libraries for
the other backend; after a `tools/emit/*.py` edit or a FelizJueves bump, run
`devtools/kernel-compile-watchdog.sh` narrowed to what you touched. Both
exit 2 when they could not run, which is not a pass.

Before a test, a generator or a run that repeats one evaluation (a
finite difference, a scan, a ladder), time one evaluation and multiply.
Past about fifteen minutes, redesign it before you start it: fewer
directions, a smaller system, a committed reference
(`docs/testing.md`, "Finite-difference references are generated, not
recomputed").

A committed reference that your change moves on purpose is regenerated by
the script that wrote it (its `tools/emit/*_reference.py`, with the
command the test records) and the diff explained in the PR
(`docs/testing.md`, "Reference data"); a reference that moved and you did
not expect to is a finding, not something to regenerate.

**A green run means nothing until you know what skipped.** Read the gate's
tier 4 summary and its `tier 4 skipped` line, and confirm the tests you
added are among those that ran. A test that fails, yours or not, is a
blocker: report it with its output.

Commit with the repository's configured identity. Do not merge, force-push
or delete a branch unless the person who gave you the task said to.

## Reviewing

To review a change in the workspace against the docs: for each file changed,
find the rows of the register (`docs/rules/`) that govern it and check
each one, the unenforced rows first, since no gate looked at those. Then
ask the questions of `docs/design.md` of the change as a whole. Report each
departure with the file and line, the section that states the rule, and
whether a check should have caught it. A rule that held only because
someone remembered it is worth a row and a check; say so.

## What to report

End with what a reader needs to act:

- What changed, as public API: the signatures added, changed or removed.
- Which design questions the change answered differently from the task as
  given, and why.
- Any doc you found the code departing from, and whether you fixed it,
  filed it or left it.
- Any rule you added or changed, with its row and its check.
- The gate's result: the command, the card, the tier 4 counts, and what
  did not run. Say plainly if a step was skipped or failed.
- Anything you could not settle and who needs to decide it.
