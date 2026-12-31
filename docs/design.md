# Rust rebuild: design

[`overview.md`](overview.md) is the page to read first: the model, with
none of the detail below.

A feature's design is a set of answers. This document is the questions:
what a feature computes, where it runs, what it holds, whether it splits,
what it depends on, what already exists for it, what it says about itself,
what it writes, what it documents, and how its spec is communicated. Each
section has the same three parts: what the designer **answers**, where the
answer is **recorded**, and what **checks** it. The mechanics behind each
answer live in seven documents of their own, cited rather than restated:

| Document | Owns |
|---|---|
| [`programming_model.md`](programming_model.md) | Steps, the MainBus and the step DAG on rustflow, the `EriManager`, threads and capabilities |
| [`memory.md`](memory.md) | The budget, caps and margins, step scratch, finish, batching |
| [`gpu_layer.md`](gpu_layer.md) | The C ABI between Rust and the kernels: the launch wrapper, the workspace query, statuses, shared types, the build; the runtime: streams, events, copies and their `Pending`s, a GPU's handles under its lock |
| [`testing.md`](testing.md) | Contracts, tiers and levels, what runs when, selection, redundancy, regression, fuzzing, sanitizers |
| [`diagnostics.md`](diagnostics.md) | Timing, logging, errors, panics |
| [`documentation.md`](documentation.md) | rustdoc, the C header's comments, equations, references, the config reference, the book, diagrams, publishing |
| [`rules.md`](rules.md) | The register: every rule these documents state, where it is stated, and what checks it, or that nothing does, one file per area under `docs/rules/` |

A method or a layer whose design spans several issues has a page of its
own, kept for what spans its pieces:

| Page | Covers |
|---|---|
| [`step.md`](step.md) | The step: what one is, its design questions, the config tables, the trait item by item, the wrapper and the locks, its side against its method crate's, its tests, how one is written |
| [`step_files.md`](step_files.md) | A step's files: what each step writes, how a later run loads it in place of running it, the `input`, `output`, `load` and `write` keys |
| [`derivatives.md`](derivatives.md) | What every method's derivatives share: the generic property steps, the density contract, the Hessian's and the cubic's layout by integral derivative order, what each method implements itself |
| [`conventional_eri.md`](conventional_eri.md) | The four-index ERI under `[eri] mode = "conventional"`: the packing, the slabs and their build, the triangle pass, the split over GPUs |
| [`gradient.md`](gradient.md) | The DF-RHF gradient: its equations and passes, the screen, which centre of (mn\|P) is derived |
| [`hessian.md`](hessian.md) | The DF-RHF Hessian and its harmonic frequencies: equations, passes, the solver |
| [`cubic.md`](cubic.md) | The DF-RHF cubic force constants under `[cubic]`: the 2n + 1 form over a robust fit, the CPHF's first-order residual |
| [`mp2.md`](mp2.md) | The closed-shell DF-MP2 energy under `[mp2]`: the transform and the pair phase |
| [`mp2_gradient.md`](mp2_gradient.md) | The DF-MP2 gradient: the densities, the Lagrangian, the Z-vector and the store |
| [`mp2_hessian.md`](mp2_hessian.md) | The DF-MP2 Hessian: the 2n+1 form with no derivative Z-vector, the first-order response |
| [`ccsd.md`](ccsd.md) | The closed-shell DF-CCSD energy under `[ccsd]`: the residuals over a t1-dressed B, the dress, ladder and residual phases over the GPUs |
| [`ccsd_gradient.md`](ccsd_gradient.md) | The DF-CCSD gradient: Λ, the densities by block, the Z-vector and the store |
| [`ccsd_hessian.md`](ccsd_hessian.md) | The DF-CCSD Hessian: the symmetric form at t^x and U^x, the cross term once, the first-order amplitudes over EOM's right sigma |
| [`eom_ccsd.md`](eom_ccsd.md) | DF-EOM-CCSD singlet excitation energies and oscillator strengths under `[eom]`: the right and left sigmas, the transition densities, the nonsymmetric Davidson |
| [`casscf.md`](casscf.md) | CASCI and the state-averaged DF-CASSCF energy under `[casci]` and `[casscf]`: the two crates, the orbital order, the loop, the step over the generalized TRAH |
| [`casscf_gradient.md`](casscf_gradient.md) | The CASSCF gradient and the nonadiabatic coupling under `[nac]`: the one store, the state-averaged Lagrangian, the dynamic weights' correction |
| [`casscf_hessian.md`](casscf_hessian.md) | The CASSCF Hessian: the 2n+1 form at the gradient's z, the root rotations, the dynamic weights' corrections |
| [`casscf_cubic.md`](casscf_cubic.md) | The CASSCF cubic force constants under `[cubic]`: the 2n + 1 form over λ^x, z and z^x, the four groups, the equal-weight pairs and the dynamic weights |
| [`rasscf.md`](rasscf.md) | RASCI and RASSCF under `[rasci]` and `[rasscf]`: `casscf.md` with the active space split in three |
| [`nevpt2.md`](nevpt2.md) | SC- and PC-NEVPT2 and QD-NEVPT2 under `[nevpt2]`: the eight classes, the state-specific and quasi-degenerate results |
| [`nevpt2_gradient.md`](nevpt2_gradient.md) | The NEVPT2 gradient and the QD-NEVPT2 coupling: the functional and its reverse pass, the Lagrangians and the Z-vector |
| [`nevpt2_hessian.md`](nevpt2_hessian.md) | The NEVPT2 Hessian: the 2n+1 form over the gradient's Lagrangian, the Hessian-vector product forward over reverse |
| [`nevpt2_cubic.md`](nevpt2_cubic.md) | The NEVPT2 cubic force constants under `[cubic]`: the 2n+1 form over the Hessian's parameter responses and the first-order multipliers, the adjoint's second line tangent, a QD state's eigenvalue at third order, the dynamic weights |
| [`caspt2.md`](caspt2.md) | The DF-CASPT2 energy under `[caspt2]`: the eight classes over the Fock H0, their couplings and the coupled solve, the shifts, XMS, XDW and RMS |
| [`caspt2_gradient.md`](caspt2_gradient.md) | The CASPT2 gradient and derivative coupling: the amplitudes' multiplier, the Fock's bar, the multistate rotation, the Lagrangians |

A method's page also holds its steps and what each holds, its config and
its bars. [`crates.md`](crates.md) and [`build.md`](build.md) are
reference, not design, and the root `README.md` is the front page.
[`glossary.md`](glossary.md) is the tree's words, one a concept.

## Where a design lives

**Before the code, in the issue.** The issue that scopes the feature
answers every question below, in prose, with the steps it adds and the
`Output`s they read drawn as a DAG. A question the issue cannot answer is a
design question to settle before the PR, not during it.

**After the code, in the code.** Each answer lands in one artefact: a
type, a declaration, a contract, a doc comment, a golden. There is no
design document beside a module, because rustdoc renders the doc comment and
a second copy would drift ([`documentation.md`](documentation.md), "Code:
rustdoc"). The PR's description says which answers changed from the issue
and why.

## A step's design

A new feature is a step, or part of one; what a step is is
[`step.md`](step.md)'s, "What a step is", and its own design questions,
with the exploit rows, are that page's, "The design questions". The
sections below are the rest, each as a step answers it. Porting a C++
module is a feature whose answers the C++ counterpart mostly fixes;
"Porting a module" says what differs.

**A step's contract with the wrapper** is [`step.md`](step.md)'s, "The
wrapper and the locks": the body enqueues and the wrapper syncs, at the
named exceptions alone ("What a step is"). A step relies on nothing its
scratch held on entry, which the NaN fill tests, and on nothing a replay
did not carry in an `Output`. Its file holds the wrapper alone, one step a
file under 400 lines ([`step.md`](step.md), "The step's side and the
method crate's").

### What it computes

**Answers.** The `Output`s it reads, its own `Output`, and nothing else it
touches: its boundary. The reference it will be compared against, computing
the same approximation, and the bar, fixed by analysis before the code
exists and never loosened to pass.

**Recorded.** The boundary is `Step::Reads`, the tuple the DAG's edges
are made from, and the `Output` type ([`step.md`](step.md), "The trait,
item by item"); the reference, its version and the command that produced
it are committed with the golden ([`testing.md`](testing.md), "Reference
data").

**Checks.** `View::read` builds only for a declared read. A unit test of
the method code from a fixture, never from the steps upstream of it; the
chain at the integration level; the whole run as an example config `cargo
test` runs ([`testing.md`](testing.md), "Levels: how much of the DAG a
test covers", "The steps' tests"). The comparison is one run at the bar
([`testing.md`](testing.md), "Correctness").

### Where it runs

**Answers.** The host (it builds on rayon's threads and uploads, taking
no lock), gpu0 alone, or every GPU; how many streams of its own it has per
GPU; which library surfaces it reaches (BLAS, a solver), and so takes a
GPU's lock, and which of the tree's own kernels it launches, since that
fixes the binding crates it links ([`gpu_layer.md`](gpu_layer.md),
"Layering", "The runtime").

**Recorded.** `Step::placement`, `Step::STREAMS`, and `Budget::locks` in
`mem_budget`; the binding crates among the dependencies in `Cargo.toml`.

**Checks.** A declared lock the step does not run on is refused in budget
mode; the body reaches a handle only through a guard the wrapper took. The
tier the test lands in: code that touches no device is tier 3 and runs on
every PR; a device case is tier 4 and runs when its crate is affected
([`testing.md`](testing.md), "Tiers: where a check lives", "What runs
when").

### What it holds

**Answers.** Every buffer, as a function of `Dims`, its options and the
caps, per kind: device, pinned and heap, an `Output`'s or scratch
([`memory.md`](memory.md), "The budget", "Step scratch"). A length setup
must count is added to `Dims`. A pageable `Vec` is for structured input
alone (the config, the basis) and small scratch within O(n_ao²). A
kernel's share is its `*_workspace_bytes(dims)` query and a solver's work
buffer is scratch sized by its query ([`gpu_layer.md`](gpu_layer.md),
"Scratch: the workspace query"). A size the dimensions do not fix is
allocated at a bound setup gives ([`memory.md`](memory.md), "Batched
only"). A batch width is chosen in `mem_budget` from the step's own limit,
never at run time from free memory. Threads are a resource too: no step
opens a pool or a thread of its own, the host integrals on rayon's threads
and an all-GPU step's fan-out aside
([`programming_model.md`](programming_model.md), "CPU workers").

**Recorded.** `mem_budget`, which allocates the `Output` through the
`Budget` and declares scratch as one `Layout`; `compute` carves the same
layout from its `Lease`. Nobody writes a footprint: the budget table is
what was allocated.

**Checks.** Only a `Budget` allocates; a carve past the declaration
panics; the allocation record fails a body that takes 1 MiB from the plain
heap; a dry budget of gly10 pins the lengths. The thread count after a
device-free run is counted exactly
([`programming_model.md`](programming_model.md), "CPU workers"). Reading
free memory is clippy's `disallowed_methods` outside the sites that say
why.

### Whether it splits

**Answers.** Every step over an O(N³) or O(N⁴) tensor is batched and
spans every GPU, with no other path: along which axis, the step limit that
picks the width, the least bytes that hold one batch, and the fragments
recombined onto gpu0 by which reduce, in which order
([`memory.md`](memory.md), "Batched only"). Either kind of reduce is held,
one GPU against many, to a tolerance the acceptance rule fixes by
analysis, and bitwise across GPU counts is not promised.

**Recorded.** The step's limit, a config key with a constant default; the
batch axis and width in `mem_budget`; the reduce in the body `compute`
calls.

**Checks.** The limit a byte under the least refused; forced batches, a
ring of one, and one GPU against many, each at a tolerance fixed by
analysis ([`testing.md`](testing.md), "Determinism and placements").

### What it depends on, and what depends on it

**Answers.** Two graphs. In the step DAG: the `Output`s it reads, with
their producers, and the steps that will read its own, which is what
decides whether a buffer is scratch or an `Output`. A computation that
must wait on the host for part of itself splits there
([`step.md`](step.md), "What a step is"). A product with state of its own
that several steps call into is a manager, with a lock its callers declare
([`programming_model.md`](programming_model.md), "The EriManager"). In
the workspace: which crates the feature uses and which will use it, and
whether it is a crate at all; the method code stays in its module's
crate, and `fb-steps` holds the step. A crate boundary needs a reason, one
of a different link footprint (link-free against linking, or a `links`
key), a different `unsafe` status, or a clearly different set of
dependents (as the gate selects them, or over normal edges where one
side's other dependents take it only as a test fixture), and for a
test-only member that depends on no member and has none, being selected by
different paths; otherwise the code is a module of the crate beside it.
Every crate edge costs selection on every PR that touches its target,
there is no umbrella crate, and a crate that only logs must not depend on
the handle types ([`testing.md`](testing.md), "Selection: the workspace
graph is the selection graph"). So every direct dependency is one the
crate's sources name, in code or an intra-doc link: a normal one in
`src/`, a build one in `build.rs`, a dev one in `src/` or the test
targets. A normal dependency only the tests name is a dev-dependency,
since every reverse dependent inherits a normal edge. An edge no source
can show, a `links` crate kept so its link line reaches the binary or a
feature switched on in another crate, is listed with its reason in the
check. And `core/` is self-contained: no member under it has an edge of
any kind to a member outside it, so what every crate stands on never
waits on a crate above it; `wwr-sys` and the crates.io crates, no members,
are not the rule's subject. And `fb-orbital-opt` never depends on
`fb-integrals`, by an edge of any kind or a chain of them: its boundary
with `fb-scf` is its link footprint, the integral kernel library `fb-scf`
reaches and it does not.

**Recorded.** `Step::Reads`; the lock's `LockId`; the crates and their
edges in `Cargo.toml`.

**Checks.** `Dag::build` refuses a read of a step the config left out, a
step added twice and a cycle. The workspace graph is read by a tier-3 test
that fails when a crate's reverse dependents pass a bar, and when a crate
declares a dependency its sources do not name, and holds each member's
reason for its boundary against the graph and the sources, when a
member under `core/` depends on a member outside it, and when
`fb-orbital-opt` reaches `fb-integrals`.

### What already exists

**Answers.** What the feature can use rather than write, looked for before
the design is settled:

- **A WarpWraps library call** bound on `GpuResources`: BLAS, the
  solvers, the collectives ([`gpu_layer.md`](gpu_layer.md), "Layering",
  "The safe wrapper"), and a recipe in `fb-recipes` that takes its guard.
- **A ported crate**, and the tree's rule of looking in `core` before writing
  a helper or a constant; a host integral's `_into` form among them.
- **A forked kernel library** under `<module>/kernels/`, whose
  wrapper may already be there, behind its C header and binding crate.
- **A C++ bridge and its kernels to fork**, at `cpp-final`, hand-written or
  FelizJueves-emitted: copied into the workspace, the launcher rewritten as an
  `extern "C"` wrapper and the emitted units emitted again
  ([`gpu_layer.md`](gpu_layer.md), "The layer already exists", "What the
  port changes"). Forked hand-written device code is the workspace's to
  maintain from then on, so a feature forks what it uses and no more.
- **The C++ implementation** at `cpp-final`, as the reference design of the
  algorithm and the source of its footprint formula, which becomes
  `mem_budget`.

A new kernel is a FelizJueves emit or a `.cu` in the workspace, never Rust
([`gpu_layer.md`](gpu_layer.md), "Launch shape and dispatch").

**Recorded.** The dependencies the answer leaves: `Cargo.toml`, the
binding crate's header, the forked files under `<module>/kernels/` and
`device_headers/`.

**Checks.** Nothing beyond the dependencies' own. A helper is written
once: a free function with the name and signature of one in another file
is a copy, today's copies are listed, and the list only shrinks. So is a
local copy of what `core/` holds, of the kinds
[`crates/core.md`](crates/core.md), "What is here", names, unless a
one-line comment above it says why it differs. Any other duplicate, a
renamed copy among them, is caught in review, which is why the issue names
what it reuses.

### What it says about itself

**Answers.** Usually nothing: the wrapper times every step, records its
locks, and names it on any error ([`diagnostics.md`](diagnostics.md), "What
a step says"). The design says what the step logs and at which level, by
the table in [`diagnostics.md`](diagnostics.md), "Levels": a step starting
and a result at `info`, something a user should look at, such as slow
convergence or a batch width of 1, at `warn`, the wrapper's own lines at
`debug`.

**Recorded.** The log lines in `mem_budget` and `compute`, each naming the
step. Every fallible path returns `Result`; nothing between the detection
site and `main` logs the error ([`diagnostics.md`](diagnostics.md),
"Values, never panics", "The one boundary").

**Checks.** A test that expects a failure asserts on the `Error` value;
one that did not fails with its `Display`, the line `main` would have
written.

### What it writes

**Answers.** The files the feature leaves on disk, and how a later run
loads them in place of the work. A step's files hold what its `Output`
holds and a load cannot rebuild from the rest, named by the step; it
writes them at its own end, blocking it, each under a temporary name then
renamed, under its table's `write`, into the config's `output`, a fresh
directory made once budget mode is done; and with `load` its `load` reads
them from `input` and fills the same buffers its `compute` fills
([`step_files.md`](step_files.md), "Files", "Writing", "Loading"). A
loaded step writes like one that ran, so a run's `output` is the next
run's `input`. The run's record is beside them: `budget.txt` and copies of
the config and the xyz file, written as the directory is made, and
`timing.json` after execute ([`diagnostics.md`](diagnostics.md), "What a
step says").

**Recorded.** Its `impl Entry`, the file list, beside its `impl Step`;
`plan` adds only a step that implements it, and its files have no
default, so a step without files does not compile. The write and the
load are its `write` and `load`, the generic ones over the list but for
what they cannot do ([`step.md`](step.md), "compute, load and write",
"The file list"). `Run::write` writes the run's record alone,
`timing.json`.

**Checks.** The step's round trip through `common::round_trip`: its
`Output` loaded from a run's files equal to that run's bitwise where read,
one downstream product at its bar, the missing and wrong-shaped file
refused at setup ([`step_files.md`](step_files.md), "The round-trip
tests"); `steps/tests/device/write_device.rs` the record and a chain of
three runs; `steps/tests/host/write_host.rs` the run directories with no
device; and the example config that exercises the feature, which runs
through the binary and reads what it wrote.

### What it documents

**Answers.** Which equations the code implements and where they come from,
which configuration keys its table adds, each with default and unit, and
what a reader of the reference needs that the contracts do not say.

**Recorded.** The doc comment is the spec, and every example in it compiles:
plain for host code, `no_run` for anything that touches a device,
`compile_fail` with its error code for a type-level rule
([`documentation.md`](documentation.md), "Code: rustdoc"). A step's are
the doc comments of the step, its `Output` and its options type, the
items rustdoc gives a page (`fb-steps`' step modules are private, so a
module header is on no page). A published
equation is cited by number and bibliography key, one of the tree's own by
label ([`documentation.md`](documentation.md), "Equations", "References"). A
config key is a documented field on the config type, with its default and
unit, and an example config sets it
([`documentation.md`](documentation.md), "Configuration: the reference is
emitted from the type"). A derivation too long for a doc comment is a book
page ([`documentation.md`](documentation.md), "Narrative: mdBook beside the
rustdoc").

**Checks.** `missing_docs` and broken links denied; the doctests; the
bibliography keys matched against citations; the config reference
regenerated and diffed ([`documentation.md`](documentation.md),
"Publishing").

## The spec is the contracts

Every answer above is communicated to the next reader as a check the code
carries, at the cheapest tier that can express it
([`testing.md`](testing.md), "Contracts are part of the spec", "Tiers: where
a check lives"):

| Answer | Becomes |
|---|---|
| A dimension, a buffer's memory kind, a shell's angular momentum | A type: a newtype, a distinct buffer type, a `const` generic. Misuse does not build, and the `compile_fail` doctest is the test |
| What may cross between workers | `Send` and `Sync` |
| A contract: a precondition (shapes agree, an index is in range, `la <= lb`, a carve is in the declared layout), a postcondition on host-side state the function builds (a staging's cells tile its records), an invariant | `#[debug_requires]`, `#[debug_ensures]`, `#[debug_invariant]`; `#[contract_trait]` on a trait every implementation must honour. One memory safety rests on, a condition on the arguments, is the always-on `#[requires]`, its operands' values printed by `fb_core`'s value checks (`le!`, `lt!`, `eq!`, `fits_i32!`) |
| What a step holds | The budget table of a dry budget, its lengths pinned by a test |
| The boundary and the bar | The reference comparison, one run |
| The batch axis and its reduce | One GPU against many |
| What a launch wrapper requires | The C header's `///` comment, carried into the binding crate by `devtools/rust-bindings.py`. In the safe wrapper, every length or extent the launcher trusts is checked in every build, a `#[requires]` written with the value checks or, when the check is on state the body produces or its recomputation would be long, an `assert!` named in `# Panics`, and only the rules a launch's correctness alone rests on (`la <= lb`, a momentum within the table, the stream's device current) are `debug_requires` ([`gpu_layer.md`](gpu_layer.md), "The safe wrapper") |

Three rules hold for all of them. A contract is debug-only, so a release
build pays nothing and the PR gate, a debug build, has every one on, unless
soundness rests on it; then it is always on, a `#[requires]` when it is a
condition on the arguments, whose value checks carry its operands into the
panic's line, and a body `assert!` only for state the body produces, a
recomputation too long for an attribute, or a helper called once per operand,
naming it ([`testing.md`](testing.md), "Contracts are part of the spec"). The
outcome of a GPU call that can fail is not a contract; the call returns a
status or a `Result`, a failure is an expected result, and making it a
contract would turn it into a panic. A
contract's reach is every caller, but its strength is the inputs those
callers happen to pass, so it complements a dedicated test and never
replaces one. rustdoc renders each contract as its item's `§ Contracts`
section, so the doc comment never restates one
([`documentation.md`](documentation.md), "Code: rustdoc"). A postcondition
or an invariant is owed only where something relies on the promise and
checking it is much cheaper than computing it, at no dearer an order than
the function's own, on host-side state; it is debug-only, and no contract
is test-only ([`testing.md`](testing.md), "Postconditions and
invariants").

The capabilities a step may not have are contracts the manifest holds:
`unsafe_code` forbidden outside the core wrappers and the binding crates
with their safe launchers, spawning
disallowed outside the modules that say why
([`programming_model.md`](programming_model.md), "Capabilities are enforced
by lints"). A feature that needs more than the lints allow has found a
design question, not an exception.

## Porting a module

The C++ tree is retired: it lives on at the git tag `cpp-final`, read
with `git show` and built by nothing on main. A module port reads its
counterpart there, and that counterpart fixes most of the questions: what
it computes, its dimensions, and the footprint formula that becomes
`mem_budget`. What differs:

- **The port line is the bridge header.** Everything above it, the host
  preparation, the copies, the allocation, the `.cppm` and `.cpp`, is
  rewritten in Rust, in the crate the boundary rule puts it in, a module of
  the crate beside it unless it has a reason of its own
  ([`testing.md`](testing.md), "Selection: the workspace graph is the
  selection graph"); the launchers and kernels below it are forked into
  `<module>/kernels/`, the bridge as a C header, and built into the
  module's shared object by the workspace's own CMake project
  ([`gpu_layer.md`](gpu_layer.md), "What the port changes", "From bridge to
  C ABI", "Build"). The fork and the Rust can be one PR or two; the cargo
  half of the gates builds the library and runs its tier 4, which is where
  a broken kernel library shows.
- **Its reference is not the C++ tree.** Nothing runs the tag, so a port
  is held to the same references as new work, computing the same
  approximation at a bar fixed by analysis ([`testing.md`](testing.md),
  "Correctness"). A number the C++ tree printed is a hint, not a golden.
- **What is forked is the workspace's own.** Nothing is kept in step with
  the tag: a fix to forked device code is made in the workspace alone, and
  an emitted unit is emitted again from the generator, never copied
  ([`gpu_layer.md`](gpu_layer.md), "What the port changes").
- **Nothing crosses from Rust back into C.** The workspace exports no
  function to C, so nothing outside it can come to call the Rust
  ([`gpu_layer.md`](gpu_layer.md), "What the port changes").
- **The PR description carries a C++-to-Rust table**, with three kinds of
  row: ported, under the Rust name; not ported, because the language does
  it, naming the rule that replaces the code (`NonCopyable`, the move
  constructors, the dangling-view checks); and more than the C++, because
  Rust asks for it (a raw handle operation is `unsafe fn` and each owner
  has the safe method). It is the review's map, and it stays out of the
  doc comment, which describes the Rust alone. "Done" for a port is its
  crate passing its tiers at its references.
