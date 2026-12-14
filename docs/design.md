# Rust rebuild: design

A feature's design is a set of answers. This document is the questions:
what a feature computes, where it runs, what it holds, whether it splits,
what it depends on, what already exists for it, what it says about itself,
what it writes, what it documents, and how its spec is communicated. Each
section has the same three parts: what the designer **answers**, where the
answer is **recorded**, and what **checks** it. The mechanics behind each
answer live in seven documents of their own, cited rather than restated:

| Document | Owns |
|---|---|
| [`programming_model.md`](programming_model.md) | Steps, the MainBus and the step DAG on rustflow, the `EriManager`, the vocabulary, threads and capabilities |
| [`memory.md`](memory.md) | The budget, caps and margins, step scratch, the final node, batching |
| [`gpu_layer.md`](gpu_layer.md) | The C ABI between Rust and the kernels: the launch wrapper, the workspace query, statuses, shared types, the build; the runtime: streams, events, copies and their `Pending`s, a GPU's handles under its lock |
| [`testing.md`](testing.md) | Contracts, tiers and levels, what runs when, selection, redundancy, regression, fuzzing, sanitizers |
| [`diagnostics.md`](diagnostics.md) | Timing, logging, errors, panics |
| [`documentation.md`](documentation.md) | rustdoc, the C header's comments, equations, references, the config reference, the book, diagrams, publishing |
| [`rules.md`](rules.md) | The register: every rule these documents state, where it is stated, and what checks it, or that nothing does, one file per area under `docs/rules/` |

One feature's design spans a milestone of issues and has a page of its
own, kept after it lands for what spans its pieces: [`gradient.md`](gradient.md), the DF-RHF gradient,
its equations and passes, the screen, which centre of (mn|P) is
derived, the prototype's measurements, and "The gradient's landing",
where each piece is built; and [`hessian.md`](hessian.md), the DF-RHF
Hessian and its harmonic frequencies, its equations, passes and solver,
what it holds, and "The Hessian's landing", where each piece was built
and what a run of it measured. [`step_files.md`](step_files.md), a step's
files, load and write, is a design of the same kind, for the step layer
rather than a method: what each step writes, how a later run loads a step
from its files in place of running it, and the `input`, `output`, `load`
and `write` keys, with the issue that built each part.
[`conventional_eri.md`](conventional_eri.md), the full
four-index ERI under `[eri] mode = "conventional"`, is a method's design
written before its milestone: the packing, the slabs `G` and `X` and
their build, the triangle pass, the split over GPUs, what it holds and
what refuses it, with the issue that builds each piece.
[`mp2.md`](mp2.md), the closed-shell DF-MP2 energy under
`[mp2]`, is a method's page of the same kind: the
transform and the pair phase, the two steps, the `[mp2]` table, what it
holds in each regime, and the bars.
[`mp2_gradient.md`](mp2_gradient.md), the DF-MP2 gradient under
`[mp2]` with `[gradient]`, is written before its milestone as the
conventional ERI's was: the densities, the Lagrangian, the Z-vector and
the store with every factor fixed, the five steps and what each holds,
the bars, and the issue that builds each piece.
[`mp2_hessian.md`](mp2_hessian.md), the DF-MP2 Hessian under
`[mp2]` with `[hessian]`, is written the same way: the 2n+1 form
with no derivative Z-vector, the first-order response and the Hessian's
three parts, the steps and what each holds, the bars, the dense script
that checked the equations, and the issue that builds each piece.
[`ccsd.md`](ccsd.md), the closed-shell DF-CCSD energy under
`[ccsd]`, is written the same way: the decisions, the residuals over a
t1-dressed B in three-index form with no four-index tensor past `o² v²`,
the dress, ladder and residual phases and their deal over the GPUs, the
step, the config, what it holds, the bars, the dense script that checked
the equations, and the issue that builds each piece.
[`ccsd_gradient.md`](ccsd_gradient.md), the DF-CCSD gradient under
`[ccsd]` with `[gradient]`, is written the same way: Λ over the
t1-dressed blocks, the densities by block with Γ only as its three-index
contraction, the Z-vector and the store, the steps and what each holds,
the bars, the dense script that checked the equations, and the issue that
builds each piece.
[`eom_ccsd.md`](eom_ccsd.md), the DF-EOM-CCSD singlet excitation
energies and oscillator strengths under `[eom]`, is written the same way:
the plain eigenproblem over the residuals' own Jacobian, the right sigma
in three-index dressed form through the first-order dress, the left sigma
as Λ's homogeneous part, the EOM-CC transition densities, the
nonsymmetric Davidson's use, the steps and what each holds, the config,
the bars, the dense script that checked the equations, and the issue that
builds each piece.
[`cubic.md`](cubic.md), the DF-RHF cubic force constants under
`[scf]` with `[cubic]`, is written the same way: the 2n + 1 form over a
robust fit in four groups by integral derivative order, the CPHF's
residual at first order, the passes, steps and files, the bars, the model
that checked the equations, and the issue that builds each piece.
[`casscf.md`](casscf.md), CASCI and the state-averaged DF-CASSCF
energy under `[casci]` and `[casscf]`, is written before its milestone
too: the two crates and their edges, the orbital order, the packed pairs
and PySCF's conventions, the loop and its CI schedule, the CI-relaxed
Hessian, the step over the generalized TRAH, what runs where, the config,
the bars, and the issue that builds each piece.
[`casscf_gradient.md`](casscf_gradient.md), the CASSCF gradient under
`[gradient]` beside `[casscf]` and the nonadiabatic coupling under
`[nac]`, is written the same way: the functional every case is, the
one store and its pairs, the state-averaged Lagrangian and its orbital
response, the dynamic weights' correction, the coupling, the steps and
what each holds, the config, the bars, the prototype that checked the
store, and the issue that builds each piece.
[`casscf_hessian.md`](casscf_hessian.md), the CASSCF Hessian under
`[hessian]` beside `[casscf]`, is written the same way: the 2n+1 form
at the gradient's z, E_xy and its store forms through the manager, the
state-averaged terms, the root rotations per pair, the dynamic weights'
W′ and W″ corrections, the steps and what each holds, the config, the
bars, the dense prototype that checked every term, and the issue that
builds each piece.
[`nevpt2.md`](nevpt2.md), the SC- and PC-NEVPT2 energy under
`[nevpt2]` over a `[casscf]` or a `[casci]`, and with `quasi_degenerate`
the QD-NEVPT2 effective Hamiltonian, is written the same way: the
decisions, the module and its edges, the layouts, the eight classes and
what each reads, SC against PC, the state-specific and the
quasi-degenerate results, the frozen core, what it holds, the config,
what the derivative milestones read, the bars, and the issue that builds
each piece.
[`nevpt2_gradient.md`](nevpt2_gradient.md), the SC- and PC-NEVPT2
gradient under `[gradient]` beside `[nevpt2]`, of one root or of one
QD-NEVPT2 state, and the QD-NEVPT2 coupling under `[nac]`, is written the
same way: the functional E(h, B, c) and its reverse pass, the inactive
multipliers z^c, the Lagrangians and the Z-vector's right-hand sides in the
block solve's coordinates, the one derivative pass with the extra MO
adjoint, the QD functional E[W], the dynamic weights' derivation, the
coupling's three functionals, the frozen core and open shells, the steps
and what each holds, the config, the bars, and the issue that builds each
piece.
[`nevpt2_hessian.md`](nevpt2_hessian.md), the SC- and PC-NEVPT2
Hessian under `[hessian]` beside `[nevpt2]`, of one root or of one
QD-NEVPT2 state, is written the same way: the 2n+1 form over the
gradient's own Lagrangian along one parametrization, the parameter
response and the total tangent, the Hessian-vector product forward over
reverse, the skeleton's gauge, the rotation cross terms and the κ_oo
rows, a QD state's two terms and the divisions it refuses, the dynamic
weights' derivation, where there is no Hessian, open shells, the steps
and what each holds, the config, the bars, and the issue that builds each
piece.
[`rasscf.md`](rasscf.md), the RASCI and the state-specific and
state-averaged RASSCF energies under `[rasci]` and `[rasscf]`, is written
before its milestone as [`casscf.md`](casscf.md) was, and is that page
with the active space split in three: the decisions, the space's classes
and blocks and the extended space the sigma and the RDMs run over, the
pairs over the active subspaces, the refusals, the config, the
references and the bars, and the issue that builds each piece.

[`step.md`](step.md) is the step's home: what a step is, its
design questions, the config tables as the request, the trait item by
item with each item's state, the wrapper and the locks, the step's side
against its method crate's, what the steps crate tests, and the steps of
writing one. It was written before the refactor's second milestone, which
was built against it, as `docs/step.tmp.md`, and renamed when it described
what was built. "A step's design" below, and the step's other partial
homes, cite it rather than restate it.

[`derivatives.md`](derivatives.md) is what every method's derivatives
share, and a design of the same kind for the step layer above the
methods: the property steps, generic structs over the method with one
registry row an instantiation and one shape of refusal; the density
contract, its argument types in `fb-integrals` and its two slots; the
layout of the Hessian and the cubic by the order of the integral
derivative; and what each method implements with a body of its own, with
the issue that builds each piece. It was written before the refactor's
third milestone finished, as `step.md` was before its second, and the
method pages above keep their mathematics and cite it for what they
share.

Two more documents are reference, not design: [`crates.md`](crates.md),
every crate and module with what it ports and what it exports, one file
per area under `docs/crates/`, and
[`build.md`](build.md), how the workspace is built, linked and tested by
hand. The root `README.md` is the front page over all of them.

A new feature is a step, or part of one
([`step.md`](step.md), "What a step is"), and
"A step's design" below is each question as a step answers it. The
sections after it give each question at length. Porting a C++ module is a
feature whose answers the C++ counterpart mostly fixes; the last section
says what differs.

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

What a step is, and whether a feature is one at all, is
[`step.md`](step.md)'s, "What a step is"; its design questions
are that page's, "The design questions", with the exploit rows every step
answers. The table below is each question of this page as a step answers
it.

| Question | A step answers | Recorded | Checked by |
|---|---|---|---|
| What it computes | Its `Output`, the `Output`s it reads, and nothing else it touches; the reference computing the same approximation, and the bar, fixed by analysis | `Step::Reads`, the tuple the DAG's edges are made from, and the `Output` type | `View::read` builds only for a declared read; one run against the reference at the bar ([`testing.md`](testing.md), "The steps' tests", "Correctness") |
| Where it runs | The host (it builds on rayon's threads and uploads, taking no lock), gpu0 alone, or every GPU; whether it calls a library, and so takes a GPU's lock; how many streams of its own it has per GPU | `Step::placement`, `Step::STREAMS`, and `Budget::locks` in `mem_budget` | A declared lock the step does not run on is refused in budget mode; the body reaches a handle only through a guard the wrapper took |
| What it holds | Per kind, device, pinned and heap: what its `Output` owns, and its scratch, each a function of `Dims`, its options and the caps. A solver's work buffer is scratch, sized by its query. A length setup must count is added to `Dims` | `mem_budget`, which allocates the `Output` through the `Budget` and declares scratch as one `Layout`; `compute` carves the same layout from its `Lease` ([`memory.md`](memory.md), "The budget", "Step scratch") | Only a `Budget` allocates; a carve past the declaration panics; the allocation record fails a body that takes 1 MiB from the plain heap; a dry budget of gly10 pins the lengths |
| Whether it splits | Every step over an O(N³) or O(N⁴) tensor is batched and spans every GPU, with no other path: the batch axis, the step limit that picks the width, the least bytes that hold one batch, and how the GPUs' fragments are reduced onto gpu0 ([`memory.md`](memory.md), "Batched only") | The step's limit, a config key with a constant default; the width in `mem_budget` | The limit a byte under the least refused; forced batches, a ring of one, and two GPUs against one, each at the bar |
| What it depends on, and what depends on it | Which `Output`s it reads and which steps will read its own, which decides `Output` against scratch. A product with state of its own that several steps call into is a manager, with a lock its callers declare ([`programming_model.md`](programming_model.md), "The EriManager"). In the workspace: the method code stays in its module's crate, and `fb-steps` holds the step | `Step::Reads`; the lock's `LockId`; `Cargo.toml` | `Dag::build` refuses a read of a step the config left out, a step added twice and a cycle; the workspace-graph test |
| What already exists | As below, "What already exists": a library call bound on `GpuResources`, a recipe that takes the guard, a kernel's binding in its library's crate, a host integral's `_into` form | `Cargo.toml` | Review |
| What it says about itself | Usually nothing: the wrapper times it, records its locks, and names it on any error ([`diagnostics.md`](diagnostics.md), "What a step says"). A width of one, slow convergence, at `warn`; its result at `info` | The log lines in `mem_budget` and `compute`, each naming the step | A test that expects a failure asserts on the `Error` value |
| What it writes | Its files, by [`step_files.md`](step_files.md)'s rule: what its `Output` holds and a load cannot rebuild, written at its own end, blocking it, each under a temporary name then renamed, under its table's `write`, into the config's `output`, a fresh directory made once budget mode is done; and its load, which reads them from `input` in place of its work under `load`, filling the same buffers. The run's record is beside them: `budget.txt` and copies of the config and the xyz file, written as the directory is made, and `timing.json` after execute ([`diagnostics.md`](diagnostics.md), "What a step says") | Its `impl Entry` beside its `impl Step`, the file list, which `plan` requires; its `load` and `write` ([`step.md`](step.md), "compute, load and write", "The file list"); `Run::write` the record alone | The step's round trip through `common::round_trip`: its `Output` loaded from a run's files equal to that run's bitwise where read, one downstream product at its bar, the missing and wrong-shaped file refused at setup ([`step_files.md`](step_files.md), "The round-trip tests"); `steps/tests/device/write_device.rs` the record and a chain of three runs; `steps/tests/host/write_host.rs` the run directories with no device |
| What it documents | As below, "What it documents": the equations, the config keys of its table, each with default and unit | The doc comments of the step and its `Output`, the items rustdoc gives a page (`fb-steps`' step modules are private, so a module header is on no page), and its options type | `missing_docs`, the doctests |

**A step's contract with the wrapper** is the part no table row holds,
and is [`step.md`](step.md)'s, "The wrapper and the locks":
the body enqueues and the wrapper syncs, at the named exceptions alone
("What a step is"). A step relies on nothing its scratch held on entry,
which the NaN fill tests, and on nothing a replay did not carry in an
`Output`. Its file holds the wrapper alone, one step a file under 400
lines ([`step.md`](step.md), "The step's side and the method
crate's").

## What it computes

**Answers.** The `Output`s it reads, its own `Output`, and nothing else it
touches: its boundary. The reference it will be compared against, computing
the same approximation, and the bar, fixed by analysis before the code
exists and never loosened to pass.

**Recorded.** The boundary is the step's `Reads` and `Output`
([`step.md`](step.md), "The trait, item by item"); the
reference, its version and the command that produced it are committed with
the golden ([`testing.md`](testing.md), "Reference data").

**Checks.** A unit test of the method code from a fixture, never from the
steps upstream of it; the chain at the integration level; the whole run as
an example config `cargo test` runs ([`testing.md`](testing.md), "Levels:
how much of the DAG a test covers"). The comparison is one run at the bar
([`testing.md`](testing.md), "Correctness").

## Where it runs

**Answers.** The host, gpu0 alone, or every GPU, and which library
surfaces it reaches (BLAS, a solver) and which of the tree's own kernels it
launches, since that fixes the binding crates it links
([`gpu_layer.md`](gpu_layer.md), "Layering", "The runtime").

**Recorded.** `Step::placement` and the locks `mem_budget` declares; the
binding crates among the dependencies in `Cargo.toml`.

**Checks.** The tier the test lands in: code that touches no device is
tier 3 and runs on every PR; a device case is tier 4 and runs when its
crate is affected ([`testing.md`](testing.md), "Tiers: where a check
lives", "What runs when").

## What it holds

**Answers.** Every buffer, as a function of `Dims`, its options and the
caps, per kind: device, pinned and heap, an `Output`'s or scratch
([`memory.md`](memory.md), "The budget", "Step scratch"). A pageable `Vec`
is for structured input alone (the config, the basis) and small scratch
within O(n_ao²). A kernel's share is its `*_workspace_bytes(dims)` query
and a solver's its size query ([`gpu_layer.md`](gpu_layer.md), "Scratch:
the workspace query"). A size the dimensions do not fix is allocated at a
bound setup gives ([`memory.md`](memory.md), "Batched only"). A batch width
is chosen in `mem_budget` from the step's own limit, never at run time
from free memory. Threads are a resource too: no step opens a pool or a
thread of its own, the host integrals on rayon's threads and an all-GPU
step's fan-out aside ([`programming_model.md`](programming_model.md), "CPU
workers").

**Recorded.** `mem_budget`, which allocates the `Output` through the
`Budget` and declares scratch as one `Layout`; `compute` carves the same
layout from its `Lease`. Nobody writes a footprint: the budget table is
what was allocated.

**Checks.** Only a `Budget` allocates; a carve past the declaration
panics; a dry budget of gly10 pins the lengths. The thread count after a
device-free run is counted exactly
([`programming_model.md`](programming_model.md), "CPU workers"). Reading
free memory is clippy's `disallowed_methods` outside the sites that say
why.

## Whether it splits

**Answers.** Every step over an O(N³) or O(N⁴) tensor is batched and
spans every GPU: along which axis, recombined onto gpu0 by which reduce, in which
order ([`memory.md`](memory.md), "Batched only"). Either kind of reduce is
held, one GPU against many, to a tolerance the acceptance rule fixes by
analysis, and bitwise across GPU counts is not promised.

**Recorded.** The batch axis and width in `mem_budget`; the reduce in
the body `compute` calls.

**Checks.** One GPU against many, at a tolerance fixed by analysis
([`testing.md`](testing.md), "Determinism and placements").

## What it depends on, and what depends on it

**Answers.** Two graphs. In the step DAG: the `Output`s it reads, with
their producers, and the steps that will read its own, which is what
decides whether a buffer is scratch or an `Output`. A computation that
must wait on the host for part of itself splits there
([`step.md`](step.md), "What a step is"). In
the workspace: which crates the feature uses and which will use it, and
whether it is a crate at all. A crate boundary needs a reason, one of a
different link footprint (link-free against linking, or a `links` key), a
different `unsafe` status, or a clearly different set of dependents (as
the gate selects them, or over normal edges where one side's other
dependents take it only as a test fixture), and for a test-only member
that depends on no member and has none, being selected by different paths;
otherwise the code is a module of the crate beside it. Every crate edge
costs selection on every PR that touches its target, there is no umbrella
crate, and a crate that only logs must not depend on the handle types
([`testing.md`](testing.md), "Selection: the workspace graph is the
selection graph"). So every direct dependency is one the crate's sources
name, in code or an intra-doc link: a normal one in `src/`, a build one in
`build.rs`, a dev one in `src/` or the test targets. A normal dependency
only the tests name is a dev-dependency, since every reverse dependent
inherits a normal edge. An edge no source can show, a `links` crate kept so
its link line reaches the binary or a feature switched on in another crate,
is listed with its reason in the check. And `core/` is self-contained: no
member under it has an edge of any kind to a member outside it, so what
every crate stands on never waits on a crate above it; `wwr-sys` and the
crates.io crates, no members, are not the rule's subject. And
`fb-orbital-opt` never depends on `fb-integrals`, by an edge of any kind
or a chain of them: its boundary with `fb-scf` is its link footprint,
the integral kernel library `fb-scf` reaches and it does not.

**Recorded.** `Step::Reads`; the crates and their edges in `Cargo.toml`.

**Checks.** `Dag::build` refuses a read of a step the config left out, a
step added twice and a cycle. The workspace graph is read by a tier-3 test
that fails when a crate's reverse dependents pass a bar, and when a crate
declares a dependency its sources do not name, and holds each member's
reason for its boundary against the graph and the sources, when a
member under `core/` depends on a member outside it, and when
`fb-orbital-opt` reaches `fb-integrals`.

## What already exists

**Answers.** What the feature can use rather than write, looked for before
the design is settled:

- **A WarpWraps library call**, reached straight through `wwr-sys`: BLAS,
  the solvers, the collectives ([`gpu_layer.md`](gpu_layer.md), "Layering").
- **A ported crate**, and the tree's rule of looking in `core` before writing
  a helper or a constant.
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
is a copy, today's copies are listed, and the list only shrinks. Any other
duplicate, a renamed copy among them, is caught in review, which is why the
issue names what it reuses.

## What it says about itself

**Answers.** Usually nothing: the wrapper times every step, records its
locks, and names it on any error ([`diagnostics.md`](diagnostics.md), "What
a step says"). The design says what the step logs and at which level, by
the table in [`diagnostics.md`](diagnostics.md), "Levels": a step starting
and a result at `info`, something a user should look at, such as slow
convergence or a batch width of 1, at `warn`, the wrapper's own lines at
`debug`.

**Recorded.** The log lines in `mem_budget` and `compute`. Every fallible path
returns `Result`; nothing between the detection site and `main` logs the
error ([`diagnostics.md`](diagnostics.md), "Values, never panics", "The one
boundary").

**Checks.** A test that expects a failure asserts on the `Error` value;
one that did not fails with its `Display`, the line `main` would have
written.

## What it writes

**Answers.** The files the feature leaves on disk, and how a later run
loads them in place of the work. A step's files hold what its `Output`
holds and a load cannot rebuild from the rest, named by the step; it
writes them at its own end, blocking it, each under a temporary name then
renamed, under its table's `write`, and with `load` its `load` reads them
from `input` and fills the same buffers its `compute` fills
([`step_files.md`](step_files.md), "Files", "Writing", "Loading"). A
loaded step writes like one that ran, so a run's `output` is the next
run's `input`.

**Recorded.** Its `impl Entry`, the file list, beside its `impl Step`;
`plan` adds only a step that implements it, and its files have no
default, so a step without files does not compile. The write and the
load are its `write` and `load`, the generic ones over the list but for
what they cannot do ([`step.md`](step.md), "The file list").
`Run::write` writes the run's record alone, `timing.json`.

**Checks.** The step's round trip through `common::round_trip`, and the
example config that exercises the feature, which runs through the binary
and reads what it wrote.

## What it documents

**Answers.** Which equations the code implements and where they come from,
which configuration keys it adds, and what a reader of the reference needs
that the contracts do not say.

**Recorded.** The doc comment is the spec, and every example in it compiles:
plain for host code, `no_run` for anything that touches a device,
`compile_fail` with its error code for a type-level rule
([`documentation.md`](documentation.md), "Code: rustdoc"). A published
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
