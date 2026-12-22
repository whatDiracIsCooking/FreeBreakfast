# Testing

Testing absorbs contracts. A contract is a check the code carries with it, and
every test that reaches the code runs that check. The rest of this document is
where a check lives (tiers), how much of the step DAG a test covers (levels), what
runs when and how a run holds a card, how a PR's run is chosen from the diff,
what keeps the tests few, and the checks no unit test provides: regression,
fuzzing, the C++ boundary's parity checks and sanitizers. "Gates" and the
sections after it are the machinery that runs it, for the crates and the
Python tooling alike: the gates, how to read their runs, the nightly and its
records.

The design has one goal throughout: **the most defects caught for the least
test resource**, where the resource is lines of test code, runtime on a card,
and maintenance. Every rule below is justified by that trade, and most of
them come from a cost the C++ tree's `test/` paid ("What the C++ tree
teaches", below).

**The C++ tree is not tested from here.** It lives on at the `cpp-final` tag
(docs/build.md, "Building the C++ tree"), and that tag's own `devtools/test.py pr
--cpp`, configs and containers build and test it, as they did on the day it
was frozen. Main's gates have no C++ half (#2075): `--cpp` and the options
that acted on the C++ build are argparse errors, not flags that do nothing.

## Contracts are part of the spec

A function's, type's or module's contract is part of its spec. It is written
with the [`contracts`](https://crates.io/crates/contracts) crate, as the crate
already does: `#[debug_requires]`, `#[debug_ensures]`, `#[debug_invariant]`, and
`#[contract_trait]` on a trait, so that every implementation is held to the
trait's contract. The attributes keep the tedious checks (shapes agree, an index
is in range, a matrix is square) out of the function body. The body then says
what the function does, and the attributes say what it assumes and promises.

The rules already in the crate carry over:

- **A contract is debug-only unless memory safety rests on it.** A
  `debug_*` contract costs a release build nothing, and
  `cargo test --release` skips the tests that exist only to trip one. Its
  always-on form, `#[requires]`, is an `assert!` in every build, and its
  failing test runs in release too. A postcondition and an invariant
  have no always-on form, and no contract has a test-only one
  ("Postconditions and invariants", below).
- **The outcome of a GPU call is not a contract.** If a GPU call can fail, it
  returns a status or a `Result`, and failure is an expected result, not a
  broken promise. Making it a contract would turn it into a panic.
- **Which form a check takes follows what rests on it:**

  | Check | Form | Where the reader sees it |
  |---|---|---|
  | A caller's precondition only correctness rests on (a basis has shells, a matrix has a row, a predecessor is in the plan) | `#[debug_requires]` | `§ Contracts`, as `Pre-condition - debug` |
  | A caller's precondition memory safety rests on, a condition on the arguments (the length an `unsafe` copy trusts, an `n²` that must fit a kernel's or BLAS's 32-bit index), its values printed through the value checks | `#[requires]` | `§ Contracts`, as `Pre-condition`; not repeated under `# Panics` |
  | A promise about host-side state the function built, which its callers or the kernels rely on (a staging's runs tile its records) | `#[debug_ensures]` | `§ Contracts`, as `Post-condition - debug` |
  | A relation every method of a type keeps among its fields (a ledger's tenants sum to its charge) | `#[debug_invariant]` on the `impl` | `§ Contracts` of each method |
  | A safety check on state the body produces partway through, one whose recomputation in an attribute would be long, or a private helper's called once per operand whose message names that operand | a body `assert!` | `# Panics` |
  | An invariant no caller can break | `debug_assert!` under an `// INVARIANT:` comment | the source alone |
  | The outcome of a GPU call | a status or a `Result` | `# Errors` |

  A safety check is anything a release build that skipped it could read or
  write out of bounds through.
- **A contract carries its values through the value checks.** A
  contract's message is one string literal, but its condition can be
  written with `fb_core`'s `le!(a, b)`, `lt!(a, b)`, `eq!(a, b)` and
  `fits_i32!(x)` (a `>=` is `le!(b, a)`): each is a `bool`, and when false
  it stores its operands' source text and values for the thread's panic,
  which `fb_core::log`'s panic hook appends to its one line
  ([`diagnostics.md`](diagnostics.md), "Panics and profiles"):
  `Pre-condition of inverse_sqrt violated: count is within data: le! (count, data.len()) [count = 5, data.len() = 4]`.
  So printing runtime values (`count is 5, but data holds 4`) is no longer
  a reason a precondition stays an `assert!`:
  `#[requires(le!(count, data.len()), "count is within data")]`. A body
  `assert!` remains for three things alone:
  - a check on state the body produces partway through, which no
    attribute can see: a value only the body's work yields, not one a
    function of the arguments recomputes, as `syevd`'s work is held to the
    `syevd_lwork(n)` it asks the solver again;
  - a check whose recomputation in an attribute would be long: as a guide,
    a condition over about 70 characters, or one that needs a loop;
  - a private helper's check, the helper called once per operand, whose
    message names that operand (A, B or C), as the BLAS wrappers'
    `check_*` helpers do, which a contract on the helper cannot.

  A public function that hands its work to a private body owns that
  body's preconditions on its arguments: they are its contracts, rendered
  in its `§ Contracts`, even when two public functions share the body and
  so each carries the same ones (`Stream::upload` and
  `Pending::and_upload` over the private `Stream::copy`). A helper whose message would be the same from every caller is
  not the third case but this one.

  Every product or sum a contract recomputes is checked arithmetic,
  `fits_i32!(n.checked_mul(n))` (`None` never fits): unchecked, it wraps in
  a release build and passes. A value check is written only as a whole
  `&&` term of a contract's condition, never negated, under `||`, in a
  closure or anywhere else, since a false one that ends in no panic leaves
  its values for the thread's next.
- **An `unsafe` block never rests on a debug-only contract.** In a function
  whose body holds an `unsafe` block, a `debug_requires` on an integer
  parameter or a parameter's `.len()` is the kind of bound the block may
  trust, and a release build compiles it out. Either it is always on, or a
  `// RELEASE:` comment directly above it says what holds the bound in a
  release build: the body clamps it, the launcher refuses it with a status.
  The marker is the shape of `// SAFETY:` and `// INVARIANT:`.

The rules are held by checks, not by review. clippy's `missing_panics_doc`
fails a public function whose body can panic and whose doc has no
`# Panics`; it sees a body `assert!`, not a contract. rustdoc renders each
contract as the item's `§ Contracts` section, so a doc comment never restates
one, `# Panics` included, and a `debug_assert!` in a body is left for an
invariant of the function's own making, which no caller can break, with an
`// INVARIANT:` comment above it saying why. `fb-doc-check`'s
`tests/contracts.rs` holds both, that a public function's leading
precondition on its arguments is a `#[requires]` whatever its message (an
`assert!`, interpolated or not, an `assert_eq!` or `assert_ne!`, or an
`if … { panic!() }` guard; past any `let` of the arguments, and into the
private function a body that is one call hands its work to), and
that a value check appears only in a contract's condition, as a whole
`&&` term of it;
clippy's `disallowed_macros` cannot, since a `#[debug_requires]` expands to
a `debug_assert!` at the contract's own span. Its `tests/source_rules.rs`
holds that a test tripping a debug contract is
`#[cfg(debug_assertions)]` and one tripping an always-on contract is not,
and its `tests/unsafe_contracts.rs` holds the `// RELEASE:` marker.
`core/host/tests/panic_hook.rs` holds that the hook's line carries a
tripped value check's operands, at level off on stderr too, and that a
check which held leaves nothing for the next panic.

A contract's reach is every caller, but its strength is only as good as the
inputs those callers happen to pass. It complements a dedicated test; it does
not replace one.

### Postconditions and invariants

A postcondition, `#[debug_ensures]`, says what a function promises about
what it returns or leaves behind; an invariant, `#[debug_invariant]` on an
`impl` block, a relation among a type's fields that every method of the
block keeps, checked on entry to each and on exit. One is owed where all
three of these hold, and not elsewhere:

- **Something relies on the promise, and no test pins it in general**, only
  on the inputs it happens to build: a staging's runs tile its records, a
  push keeps every per-shell array in step, a plan's carves tile its
  layout, a ledger's tenants sum to what it charged.
- **The property is much cheaper to check than to compute.** The check
  reads what the function built and tests a relation on it, a tiling, a
  sum, an order, a length kept through a round trip, with `old(…)` for a
  before-and-after relation. A check that redoes the function's work is a
  second implementation, wrong where the first is, and is not written.
- **The state is the host's.** A device result is not one: the host cannot
  read it without a copy, which a check does not make, and its check is a
  test against a reference. Nor is the outcome of a GPU call, which is a
  status or a `Result`.

**Its cost is no dearer than the function's own order** in the size of
what the function is given or builds: an `O(n)` function's postcondition
reads its result in `O(n)`, and never sorts it or compares every pair. An
invariant is checked around every method of its `impl`, so it is held to
the cheapest of them; a relation dearer than that is a postcondition of
the methods that change it instead.

**Both are debug-only.** A broken one is a bug in the function, not a
caller's mistake, and memory safety never rests on one: a bound an
`unsafe` block trusts is checked where it is trusted, by a `#[requires]` of
the function that holds the block or by a type, which guards every
producer at once. So `#[ensures]` and `#[invariant]` are not written.

**The `test_*` forms are not written either.** `#[test_requires]`,
`#[test_ensures]` and `#[test_invariant]` expand to a `debug_assert!` under
`#[cfg(test)]`, and a `cfg` is decided in the crate that defines the
function. The experiment, `fb_doc_check::contract_modes`, settles where
that leaves a library's: its `#[test_ensures]` fires in the library's own
unit tests and nowhere else. From its `tests/` integration test
(`doc_check/tests/test_contracts.rs`) and from its doctest, each a crate
of its own linking the library built without `cfg(test)`, as another
crate's tests are, the broken promise passes unchecked, where the same
promise as a `#[debug_ensures]` fires. The tree's integration tests and
device cases live in `tests/`, so a `test_*` contract would be off where
most of its checking runs; a promise worth checking is a `debug_*` one,
on in every debug build.

A doc comment does not restate a postcondition or an invariant, as it
does not restate a precondition: rustdoc renders each in `§ Contracts`.
`fb-doc-check`'s `tests/contracts.rs` holds that, and that no
`#[ensures]`, `#[invariant]` or `test_*` contract is written.
`#[contract_trait]` holds every implementor of a trait to the trait's
contracts, under the same rules, written on the trait and on each `impl`
of it. It renames each method to a hidden name and calls that through a
provided wrapper carrying the contract. An `impl` without the attribute
then lacks a required method's hidden name and does not compile
(`E0046`), but one that overrides a provided method compiles and skips
its contract, so a trait's contract sits on a required method. The
wrapper keeps only the method's doc and contracts: an implementor's
`#[track_caller]` stops at it, its panic located at the trait and not at
the caller, so no method of an `impl` under the attribute is tracked
(`tests/contracts.rs` holds both); and a `_` parameter, or a generic
one its arguments do not infer, does not expand. Associated types and
consts, an `unsafe trait` and a call through `dyn` compose with it.
So a trait carries one only where its implementors share a relation
something relies on and the wrapper costs no caller's line:
`HostSliceMut` and `DeviceSliceMut`, whose write address is their read
address, which every copy into a host end and every write to a device end
trusts to keep its writes within `len()`: each `unsafe impl` promises it,
and the contract catches one that breaks the promise in a debug build.
A `DeviceBuf` reached whole while a tenant is carved refuses in `as_ptr`
as in `as_mut_ptr`, so a call takes a device end's address through
`fb_core_gpu::device::write_address`, `#[track_caller]`, which asks
`as_ptr` first: the refusal is located at the line that called the
`Stream` copy or the BLAS call, not at the trait's wrapper. The other traits
with more than one implementor promise nothing a contract can read: a
step's `compute`, `load` and `mem_budget` return a GPU outcome and device
buffers; its `Entry` names what its `write` writes and what its
`Output` says, relations to another function no postcondition of theirs
sees; and the sealed launch traits are constants and a kernel's status.

### Trip cases

A trip case is a `#[should_panic(expected = …)]` test that breaks a
contract on purpose. A contract runs in every test that reaches it, so a
case that only trips it pins that the attribute was written, which
rustdoc's `§ Contracts` already shows. A trip case is therefore kept only
where a rule rests on the contract firing, as that rule's check, named by
its row of [`rules.md`](rules.md): a bound memory safety rests on (a part
past a slice's end, a carve past a run's declaration), a trait's contract
that must reach each implementor (one implementor's case), the experiment
above. A postcondition or an invariant has none: a correct function
cannot break its own promise, and a case that makes it would need a seam
in the function for the test's sake. A trait's postcondition is the
exception: its implementors are functions the trait did not write, and a
test's own implementor that breaks it is no seam. A case tripping a
debug contract is `#[cfg(debug_assertions)]`, and one tripping an
always-on contract is not.
`fb-doc-check`'s `tests/source_rules.rs` holds that every contract-tripping
case is named by a row.

## Tiers: where a check lives

Push each check to the cheapest tier that can express it:

| Tier | Catches | Examples |
|---|---|---|
| **1. Compile time** | Misuse that should not build | A view borrows its handle, so it cannot outlive it. A host buffer and a device buffer are different types. Dimensions are newtypes (`Nbf`, `Naux`), so they cannot be swapped. `Send`/`Sync` decide which data may cross between workers (the programming model's sharing question, enforced). `const` generics fix angular momentum. |
| **2. Contract** | Preconditions and invariants the type system cannot express | Shapes agree, an index is in range, a carve meets no live tenant |
| **3. CPU only** | Logic that touches no device | The step DAG's construction, a dry budget and its packed offsets, config parsing, error codes. The executor runs fake steps on several workers. |
| **4. Single GPU** | One step's numbers on one device | One J build against a reference. Logical GPUs on one card. |
| **5. Multi GPU** | What only real separate devices show | Peer transfers, broadcast and reduce across cards, per-device placement |

Each tier down costs more and runs less often. A check that can move up a tier
should.

**A missing check is the first of these that can hold it:** a type, so the
misuse does not build; a contract, so every test that reaches the code
checks it on whatever that test passes; a property test, which drives the
function over generated inputs and checks a relation of the result
(`proptest`, as `fb_core::pack`'s tests do); an example test, one input
and its answer, last. Each later one sees less of the input space for more
test code. A line no test reaches is closed in the same order, and a line
nothing can reach is deleted.

Moving down a tier does not mean a host copy of every kernel. The tree is
GPU-first. Tier 3 is for code that never needed a device in the first place,
mainly the DAG, the budget and the packing, not for CPU twins of the GPU steps.

Tier 3 is also where the expensive tools pay: fuzzing, mutation testing and
Miri all run thousands of times per case, and only a case that never touches a
card can afford that. The more of the layer stays device-free, the more
of it those tools can reach: `fb_core::pack`, `fb_core_gpu::flow` and a dry
budget need no card. Miri runs weekly over the link-free crates that fit
its budget and over the budget's host-only cases, where they are in
`fb-core-gpu` ("The weekly run", under "Sanitizers" below); the rest of
`fb_core_gpu` is out of its reach while its crate links. It needs the pinned nightly
toolchain, which the image carries beside the stable one
(`docker/README.md`, "Rust").

## Levels: how much of the DAG a test covers

| Level | Covers | DAG terms |
|---|---|---|
| **Unit** | One function, type or step | One node |
| **Integration** | Steps wired together | A sub-DAG: the edges, the fork and the sync |
| **End to end** | A whole calculation from its config | Traversing the whole DAG |

A feature is tested in that order: its nodes first, then their wiring, then the
whole run. The tiers and levels are independent axes. A unit test of the
packing is tier 3. A unit test of the J kernel is tier 4.

**The examples are the end-to-end level.** `cargo test` compiles everything
under `examples/`, and one case runs each example config through the binary,
as `cpp-final:test/examples/` does for the C++ tree. An example that stops running is
then a failed test, not a stale document, and the end-to-end level needs no
configs of its own. The push gate runs two of them: `rhf_example`, the
binary end to end through the DF-RHF's chain, and
`qd_nevpt2_dw_nac_example`, the dynamically weighted CASSCF's and
QD-NEVPT2's response and coupling chains, which no other gate case runs
from the steps. Every other example is a slow case, run by the nightly,
each naming the device case on the gate that holds its chain's numbers
("Slow cases", #4250).

Two rules keep the levels apart. They answer where the C++ tree's tests spend
most of their card time:

- **A unit test of a node takes its inputs from a fixture, never by running
  the sub-DAG upstream of it.** A test of the Fock build is handed a density,
  not an SCF. Small inputs are committed goldens; large ones are computed once
  (below) and checked against a committed hash. Running the upstream nodes is
  what the integration level is for, and a unit test that does it retests
  them for free, which is to say for a card's time.
- **One cache per test process serves the fixtures that must be computed.** A
  molecule, its basis and its integrals are built once per binary and shared.
  In the C++ tree every fixture builds its own, and the static caches that
  patch this hold device memory across suites, which is how a case that
  passes alone OOMs in the nightly (#1248). The cache here is one, explicit,
  and its footprint is a number the binary can print.

## The steps' tests

The steps ([`step.md`](step.md), whose "What the steps crate
tests" says what a step's tests cover and where a computation's numbers
are tested instead) are tested at the same tiers and levels, with
facilities of their own. Most of `fb-steps`' test targets say their tier in their name:
`*_host.rs` touches no device and is tier 3, `*_device.rs` is tier 4,
each case `#[ignore = "tier 4: needs a GPU"]`, and a case that needs two
real GPUs is named `tier5_*` ("Selecting GPU tiers in cargo").

| Facility | What it is | What it tests |
|---|---|---|
| A dry budget | Setup and budget mode with `Backing::Dry`: every `mem_budget` runs, nothing is allocated, no device is touched | Tier 3. Every length a step asks for, the table, the packed offsets, the locks declared, and each refusal (a step limit under its least, a step that reads one the config left out), on molecules of any size: gly10's whole budget is exact with no card |
| The NaN fill | `[resources] nan_fill`: the wrapper fills each lease's host and device regions with `0xFF` before the body | A step that relies on what its scratch held on entry, or reads a region before the copy or kernel that writes it has run, gives NaN instead of a stale right answer |
| The allocation record | `fb_core_gpu::budget::AllocationRecord`, a `#[global_allocator]` every test binary of the steps installs, and the `free-breakfast` binary report-only | A body that takes 1 MiB from the plain heap fails the execute, named, in a test binary; the binary only measures ([`memory.md`](memory.md), "The budget") |
| Forced batches | A step limit at its least, or twice it, from the config | Every ring buffer reused many times a pass on a molecule as small as water; the many-batch path against the default run at the energy's bar |
| A ring of one | `[eri] ring = 1` | The rings' events and waits against the unoverlapped order |
| Logical GPUs | `[resources] devices = [0, 0]`: two GPU indices on one device | Tier 4. The all-GPU paths without a second card: the device made current in each thread of a fan-out, the lock order across GPUs, the reduction onto gpu0, a ring per GPU. Real GPUs are tier 5 |
| A negative control | A test-only switch that removes one ordering: the event before the fit (`fb-integrals`' `test-support` feature), the wrapper's step-end sync (`fb-core-gpu`'s `test-support` feature) | That the test for the ordering can fail: under the NaN fill the run without it gives a wrong result, and the first run's with it restored. A control whose failure depends on a race is not kept |
| Recorded references | The first Rust path's results, run once before its crates were deleted and committed under `steps/tests/data/` with their writer, card and revision (`old_path.json`, `old_path_h2o_*.npy`; `old_path.json` names the writer and its revision) | The steps' energies, S, H and the metric against those recorded values (`recorded_device.rs`) |
| A replay | `Run::replay` | The same energy from the carried orbitals, and the allocation count unchanged |
| The executor's width | `[resources] host_task_threads` at 2 and at 8 | The same energy, and no starvation with workers waiting on locks |
| A round trip | `steps/tests/common/mod.rs::round_trip` ([`step_files.md`](step_files.md), "The round-trip tests"): one helper, used by one test per step, every step (the overlap's first). It runs the step's request with its `write` on into a directory, keeping the step's host bytes, then loads the step in a fresh plan with `input` set to that directory | The loaded `Output` against the run's bitwise wherever it is read from a file, since both sides are one run's bytes; what a load rebuilds (the SCF's D) at the step's own bar; one downstream product at its own bar, which shows every reader is satisfied (none for a step nothing reads, `gradient` and `hessian`); a missing file and a wrong shape each a config error at setup |
| A leak case | `steps/tests/leak_device.rs`: one chain, water in STO-3G fitted over STO-3G, run four times in one process, each pass a whole run made and torn down, and what the process holds read after the first complete pass, which pays for the context, the libraries' code and any static cache, and after the last. The budget's live bytes are `fb_core_gpu::budget::live_bytes`, on the host and per device, counted as each buffer is made and dropped, in a test build alone (`fb-core-gpu`'s `test-support` feature) | Tier 4. That a run torn down gives back every byte its budget allocated, exactly, on the host and every device; that this process's VRAM (amdgpu's fdinfo, unread on CUDA) grows at most the driver's 2 MiB allocation granularity, and its resident set at most glibc's 64 MiB retained-arena bound; and that a planted leak, a test-only step forgetting a buffer of each kind, fails the same check. A cache that keeps a run's memory, #1248's, fails it. A leak case is an ordinary assertion, not a trip case, and its chain stays under the gates' 1.5 s |
| Loaded upstream | `steps/tests/data/runs/<case>/`: one run directory per reference case, written by the tree's own binary from `<case>.toml` beside it at the tight convergence the references take (1e-12 Eh, a commutator of 1e-10; a CCSD's update at 1e-10; a CASSCF's ‖g‖ at 1e-10), its card and revision in `provenance.json`; the SCF's files in each, and in a fixture whose config spells a downstream step's table past the SCF's (`[ccsd]`, `[casscf]`) that step's too. `steps/tests/common/mod.rs::loaded(case, tables)` builds the config of the run `tables` request over a case from it, `input` the directory and `load = true` on every step upstream of the one tested whose files it holds: the SCF always, the CCSD where `tables` plan a step that reads it (`[gradient]` or `[eom]` beside `[ccsd]`) at the fixture's `frozen_core`, which `tables` spell, and a reader asked at another frozen count is refused; the CASSCF where `tables` plan a step that reads it (`[gradient]`, `[hessian]` or `[nac]` beside `[casscf]`, or `[nevpt2]`) at the fixture's `ncas`, `nelecas`, `active`, roots, weights and β, which `tables` spell, a reader at another refused | A downstream step's numbers without its upstream's card time: the gradient's, the Hessian's, the localization's, the MP2's and the CCSD's cases load the SCF, and EOM-CCSD's and the CCSD gradient's chain's (`ccsd_lambda`, `ccsd_density`, `ccsd_response`, the gradient) the CCSD too, and the CASSCF gradient's and coupling's the CASSCF, and so do the NEVPT2 energy's, gradient's, coupling's, eigenvector response's and QD Hessian's cases over those fixtures. `steps/tests/device/runs_device.rs` guards each directory against the tree: an SCF seeded from its `orbitals.npy` converges within 2 iterations to its recorded energy at 1e-9 Eh; where it holds the CCSD's amplitudes, the CCSD iterated afresh from its loaded SCF ends within 1e-9 Eh of `ccsd.json`'s energy and 1e-8 of each amplitude (the CCSD takes no seed); where it holds the CASSCF's, the CASSCF restarted from its orbitals and CI (`[casscf] start = "input"`) in the seeded SCF's run takes at most 2 macro iterations, ends within 1e-9 Eh of `casscf.json`'s energy and writes CI vectors within 1e-9 of its file's, each root up to its sign; and a planted copy of each kind, one coefficient, one amplitude or one CI coefficient moved, is found stale, an ordinary assertion |

**A case that tests a step loads every step upstream of it that has
files**, from its run directory, through `common::loaded`: the SCF, for
the gradient's, the Hessian's, the localization's, the MP2's and the
CCSD's cases; and the CCSD beside it for EOM-CCSD's and the CCSD
gradient's chain's, `ccsd_lambda`, `ccsd_density`, `ccsd_response` and
the gradient, which read it (the CCSD reads the SCF and the MO store
alone, never the MP2); and the CASSCF beside it for the CASSCF's
gradient's and coupling's, which read it. The ERI is never
loaded: `b.npy` is larger than the rest, and a load of it changes the host
slab's budget ([`step_files.md`](step_files.md), "B's layout"), so the B
build runs in every case. What runs the chain says why, with a
`// FULL CHAIN: <reason>` comment: one representative a family, the
finite-difference cases (displaced geometries no directory holds), the
round trips, the warm starts from a reference's own orbitals, the cases
whose subject is the SCF itself (its screen, its tolerances, its GPUs, its
host waits) and the examples, and a fixture whose guard would cost more
than its cases' loads save, with the seconds. A missing directory is no
reason: the case gets one and loads, or names what it really is.
`doc_check/tests/full_chain.rs` fails a downstream step's device case that
plans the step with neither, and a reason that says a geometry, fixture
or case has no run directory. A new step with files ships its run
directories and their guards in the PR that adds it; a change to the basis
sets, the integrals or the SCF that moves a directory's orbitals fails its
guard, whose message is the command that writes it again
([`step_files.md`](step_files.md), "The tests' run directories").

**A step's tests cover the wrapper; the numbers are the crate's**
([`step.md`](step.md), "What the steps crate tests"). A test
file that calls a crate's API directly, through a probe step of its own,
belongs to that crate: the `EriManager`'s device cases are
`fb-integrals`' `tests/`, and a file holding both splits, as
`df_gradient_device.rs` did, its two chain runs staying. The check is
`doc_check/tests/step_tests.rs`, over a `KEPT` list that only shrinks.

**The bars are fixed by analysis and compared in one run**, as everywhere
("Correctness"): 1e-9 Eh between two converged energies
(`energy_tolerance` 1e-10 between two builds, and the commutator's 1e-7,
whose square bounds a converged energy's distance from the stationary
point), 1e-10 of the largest element for B between two rings, 1e-12 of
the largest element for a host-built matrix against the device's.

**A type-level rule's test is its `compile_fail` doctest**, with its
error code: a body that keeps a handle past its guard, a recipe handed a
step's stream, a download's `Pending` asked for a second upload, a whole
buffer reached beside its tenant.

### The move list

The rule above, measured: `devtools/step_tests.py` reads every file of
`steps/tests/`, each `#[test]` case with the file-local and `common/`
helpers it calls, and with `--log` takes each file's seconds from a gate's
tier-4 log (libtest's `finished in`), never rerunning one. It is a
measurement, not a check: the check is `doc_check/tests/step_tests.rs`'s,
and the list below was the plan of #3604 to #3608 and their splits, now
each file's outcome.

- **A chain run** is a case that runs a plan on the card (a real
  `Backing`, a plan's `execute`, `fb_steps::run`, a replay). Its target is
  the most specific step table it names or reads past the chain to the
  SCF (`gradient` over `casscf`). A run whose subject is a facility
  of the wrapper (logical GPUs, forced batches, a ring of one, the
  executor's width, a replay, the allocation record, the step's stage
  report, its host-wait count, a device or host cap the budget reads, a
  store batched under that cap), a round trip (`common::round_trip`'s, or
  a case's own through the step's files) and a refusal are not counted,
  nor a `*_host` file's plans, which run no card.
- **A direct call** is a call into `fb-scf`, `fb-mp2`, `fb-cc`,
  `fb-mcscf`, `fb-ci` or `fb-integrals` other than a budget read (a least,
  a length, a fit, a pass's width), which is a step's budget test.
- **A reference load** (`.npy`, `.json`, `tests/data/`, a loaded run
  directory) is counted in the table's Loads, and is no offence.

A file is over the rule where it makes a direct call or holds more than
one chain run for a target. It then **moves as it is** (it calls the
crate), **converts** (its numerics come out of a chain run, so a
crate-side case reads committed arrays: each SCF's C and ε, sized from its
run directory or its geometry in cc-pVDZ, and whether it still builds an
ERI) or **stays**, with why. The ten files the refactor kept as chain
tests (2026-12-08) stay unless they hold a second chain run for a target;
`examples`, `runs_device`, `recorded_device` and `leak_device`, whose
subject is the chain (the facilities above), stay whatever they run.

Measured 2026-12-11 over main at `d7496039`, before the moves, with the
seconds from one tier-4 run of `fb-steps`' selection on the RTX 3080 (CUDA,
`FREE_BREAKFAST_FAST_TESTS=1`, the dev profile as main had it, one test
thread, the card's lock held; #3610's baseline), 681 cases passed. A file
with 0.0 s holds slow cases alone. The files that were over the rule,
slowest first, each with its outcome as `doc_check/tests/step_tests.rs`'s
`KEPT` and `STAYS` read at the milestone's close. *Converted* is a file
whose extra chain runs went to the crate's tests, its one chain run a
target kept; *moved*, a file or its direct-call cases gone whole to the
crate; *STAYS*, a file the check reads for direct calls alone, with its
reason; *KEPT*, a file still over the rule, with the issue that clears it.
Rule 3 (2026-12-12) deferred a conversion that needed a new harness or
generator for under about 5 s of gate time, each to one issue outside the
milestone (the "measured too small to pay" rows):

| File | s | Cases (slow) | Chain runs by target | Direct calls | Loads | Outcome |
|---|---|---|---|---|---|---|
| `qd_nevpt2_gradient_device` | 96.8 | 6 (0) | casscf_gradient ×5, nevpt2 ×1 | - | 3 | converted to fb-mcscf, one chain run kept (#3794, #3795) |
| `hessian_device` | 35.4 | 12 (2) | gradient ×1, hessian_response ×7, scf.stability ×1 | - | 6 | converted, partly: the CPHF's default against a tight solve (#3807) and the skew water's quadrupole and octupole derivatives with `dipole_derivative.json` (#4398) to fb-scf's `cphf_device`; STAYS: measured too small to pay (~0.75 s on the gfx1200 after them, under the 2 s line: the frequencies and the first-order Fock matrix), fixture cost an fb-scf probe over `EriManager::hessian`, `fb_integrals_host::df_hessian` and `fb_scf::hessian_response` (#3807) |
| `nevpt2_gradient_device` | 31.4 | 5 (0) | casscf_gradient ×3, nevpt2 ×1 | - | 10 | converted to fb-mcscf, one chain run kept (#3663, #3792) |
| `ccsd_gradient_device` | 27.1 | 9 (0) | ccsd_df_gradient ×6 | - | 11 | STAYS: its sum is `fb_integrals_host::df_gradient`'s (#3668); three cases measured too small to pay (0.91 s on the gfx1200, 2026-12-17; the carbon monoxide a slow case) (#3823) |
| `mp2_hessian_device` | 23.6 | 12 (5) | mp2_df_hessian ×1, mp2_hessian ×6 | - | 23 | STAYS: measured too small to pay (~0 s since #4103: its reference cases past the chain run are slow cases), fixture cost committed U^x and an fb-mp2 harness (#3831, #3873) |
| `nevpt2_device` | 23.6 | 7 (0) | casci ×3, casscf ×3 | - | 6 | converted to fb-mcscf (#3606) |
| `casscf_hessian_device` | 20.4 | 8 (4) | df_hessian ×1, casscf_hessian_response ×2 | fb_mcscf ×8 (bare) | 6 | converted, partly: its averages with z to fb-mcscf's `casscf_hessian_roots_device` (#3889), its body to `fb_mcscf::df_hessian::body` (#3886); STAYS for the stretched water's state-specific chain run and the state-averaged one, the partly equal average's root 0, whose every root's numbers are fb-mcscf's since its case carries z (#3894), and E_xy with the run width, a slow case, for the step's width at the least `[eri] mem_per_gpu` and its round trip, the width's arithmetic fb-mcscf's (#3875) |
| `nevpt2_qd_device` | 16.3 | 4 (0) | casscf ×4 | - | 3 | converted to fb-mcscf (#3606) |
| `eri_host` | 11.8 | 15 (0) | - | fb_integrals ×4 (bare) | 1 | moved: its direct-call cases to fb-integrals' host binary (#3608) |
| `gradient_device` | 11.7 | 8 (1) | gradient ×6, hessian_response ×2 | - | 2 | STAYS: its subject is the SCF itself, beside the gradient's one chain run (#3640) |
| `ccsd_lambda_device` | 11.4 | 6 (0) | ccsd_lambda ×5 | - | 3 | converted to fb-cc (#3677) |
| `mp2_gradient_device` | 11.0 | 9 (0) | mp2_gradient ×5 | - | 9 | converted to fb-mp2 (#3681) |
| `mp2_device` | 9.4 | 12 (0) | mp2 ×2, mp2_pairs ×5 | - | 5 | converted to fb-mp2 (#3650, #3651) |
| `ccsd_response_device` | 8.4 | 4 (0) | ccsd_density ×1, ccsd_response ×2 | - | 11 | STAYS: its z is fb-scf's (#3783); D_rel and W measured too small to pay (0.36 s on the gfx1200, 2026-12-17) (#3800) |
| `eri_device` | 6.9 | 8 (0) | scf ×3 | - | 0 | STAYS: measured too small to pay (0.84 s on the gfx1200, 2026-12-17), fixture cost a J/K harness at a committed C (#3833) |
| `chain_device` | 6.8 | 25 (6) | scf ×20, stability ×1 | - | 7 | STAYS: its subject is the SCF itself (#3640) |
| `df_cubic_device` | 6.7 | 3 (0) | df_cubic ×2 | - | 5 | converted, partly: its probe, its fit part against the Hessian's difference and the difference's generator to fb-integrals' `rhf_cubic_fit_device` over `EriManager::rhf_cubic_fit` (#3818); one chain run kept, E1's fit terms against the reference and the step's width at the least `[eri] mem_per_gpu` |
| `casscf_device` | 6.7 | 4 (1) | casscf ×3 | - | 6 | converted to fb-mcscf (#3627) |
| `eom_device` | 6.2 | 3 (0) | ccsd ×3 | - | 3 | STAYS: its solve is fb-cc's (#3676), formaldehyde converted there; the water's chain run stays |
| `hessian_response_device` | 5.3 | 5 (0) | hessian_response ×4 | - | 4 | converted to fb-scf (#3605, #3671) |
| `ccsd_density_device` | 4.9 | 5 (0) | ccsd_density ×3 | - | 7 | converted to fb-cc (#3678) |
| `runs_device` | 4.6 | 15 (1) | scf ×15 | - | 4 | STAYS: the guards of fb-steps' own run directories |
| `one_electron_cubic_device` | 4.3 | 2 (0) | one_electron_cubic ×2 | - | 1 | within the rule as the check reads it: a milestone-3 chain test, no direct call |
| `ccsd_device` | 4.2 | 8 (0) | ccsd ×5 | - | 2 | STAYS: its iteration is fb-cc's (#3645); carbon monoxide's MO store 2.2 MiB and still an ERI (decision 6) |
| `casci_device` | 4.0 | 3 (0) | casci ×2 | - | 3 | converted to fb-mcscf (#3627) |
| `casscf_gradient_device` | 3.0 | 5 (2) | casscf_gradient ×4 | - | 4 | STAYS: its sum is `fb_integrals_host::df_gradient`'s (#3668, #3682); three cases measured too small to pay (1.15 s on the gfx1200, 2026-12-17: the SA-2 formaldehyde; the other two slow cases) (#3812) |
| `stability_device` | 2.7 | 9 (1) | scf ×1, stability ×7 | - | 4 | STAYS: its check is fb-scf's (#3738); its cases over it measured too small to pay (1.67 s on the gfx1200, 2026-12-17) (#3789); gly10's C 4.2 MiB and still an ERI (decision 6) |
| `cubic_device` | 2.3 | 3 (2) | cubic ×1, cubic_response ×2 | - | 5 | STAYS: measured too small to pay (~0 s, slow cases) (#3631, #3846) |
| `conventional_device` | 2.2 | 4 (0) | scf ×3 | - | 2 | STAYS: its subject is the SCF itself (#3640) |
| `open_localization_device` | 2.2 | 8 (0) | localization ×8 | - | 5 | STAYS: measured too small to pay (0.37 s on the gfx1200, 2026-12-17, its three gate cases), fixture cost an fb-localization generator for the open shells (#3838, #3869) |
| `casscf_nac_device` | 1.8 | 3 (2) | casscf_nac ×3 | - | 3 | converted to fb-mcscf (#3657) |
| `guess_orbitals_device` | 1.3 | 2 (0) | scf ×2 | - | 1 | STAYS: its subject is the SCF itself (#3640) |
| `rohf_device` | 1.3 | 5 (0) | scf ×3 | - | 3 | STAYS: its subject is the SCF itself (#3640) |
| `scf_limits_device` | 1.1 | 4 (0) | scf ×3 | - | 1 | STAYS: its subject is the SCF itself (#3640) |
| `one_electron_hessian_device` | 1.0 | 2 (0) | one_electron_hessian ×2 | - | 3 | within the rule as the check reads it: a milestone-3 chain test, no direct call |
| `eom_right_device` | 1.0 | 1 (0) | - | fb_cc ×2 (bare) | 0 | moved to fb-cc (#3607) |
| `eom_left_device` | 0.8 | 1 (0) | - | fb_cc ×5 (bare) | 0 | moved to fb-cc (#3607) |
| `eom_first_order_device` | 0.7 | 1 (0) | - | fb_cc ×1 (bare) | 0 | moved to fb-cc (#3607) |
| `eom_mixed_ladder_device` | 0.6 | 1 (0) | - | fb_cc ×2 (bare) | 0 | moved to fb-cc (#3607) |
| `eom_transition_device` | 0.6 | 1 (0) | - | fb_cc ×2 (bare) | 0 | moved to fb-cc (#3607) |
| `steps_device` | 0.6 | 6 (1) | scf ×3 | - | 0 | converted to fb-scf: benzene's X (#3737) |
| `rohf_ediis_device` | 0.6 | 2 (0) | scf ×2 | - | 2 | STAYS: its subject is the SCF itself (#3640) |
| `recorded_device` | 0.4 | 3 (1) | scf ×3 | - | 5 | STAYS: the recorded references, a wrapper facility |
| `casscf_dw_gradient_device` | 0.0 | 4 (4) | casscf_gradient ×2, casscf_nac ×2 | - | 3 | STAYS: measured too small to pay (~0 s, slow cases), fixture cost a dynamically weighted harness arm (#3683, #3878) |
| `casscf_dw_hessian_device` | 0.0 | 3 (3) | df_hessian ×1 | fb_mcscf ×2 (bare) | 9 | converted, partly: its λ₀ controls, the file's direct calls, to fb-mcscf's `casscf_dw_hessian_device` and `casscf_dw_qd_nevpt2_device` (#4396, #4397); STAYS for its chain runs, every case slow (~0 s), the Hessian's sum at each β, the corrections-off control, the walk a root at a time under the cap and the QD case's (#3883) |

Within the rule, with their seconds: `examples` 86.1, `cubic_files_device` 16.8, `step_tables_host` 12.2, `casscf_gradient_files_device` 10.5, `write_host` 9.8, `scf_files_device` 7.0, `mp2_hessian_amplitudes_device` 6.8, `steps_host` 6.5, `multipoles_host` 5.9, `mp2_df_hessian_device` 5.6, `hessian_files_device` 5.2, `cubic_response_device` 5.2, `mp2_hessian_response_device` 5.0, `explicit_orbital_hessian_device` 4.7, `eri_files_device` 4.6, `gradient_files_device` 4.5, `hessian_host` 3.7, `scf_files_host` 3.6, `hessian_response_files_device` 3.4, `mp2_hessian_scopes_device` 3.4, `hessian_shell_device` 3.0, `step_files_host` 3.0, `stability_host` 2.2, `write_device` 2.0, `multipoles_device` 2.0, `orthogonalizer_metric_files_device` 2.0, `rohf_unwritten_device` 1.7, `one_electron_gradient_device` 1.7, `mp2_hessian_host` 1.7, `localization_files_device` 1.7, `casscf_gradient_host` 1.5, `nevpt2_gradient_host` 1.3, `schwarz_device` 1.3, `multipoles_mp2_device` 1.3, `step_files_device` 1.3, `df_gradient_device` 1.2, `guess_device` 1.2, `nevpt2_host` 1.1, `ccsd_host` 1.1, `mp2_host` 1.1, `ccsd_lambda_host` 1.0, `mp2_density_device` 1.0, `gradient_gpus` 0.9, `mp2_gradient_steps_host` 0.8, `orbital_signs_device` 0.8, `mp2_phase_scopes_device` 0.8, `eom_host` 0.8, `host_waits_device` 0.8, `localization_device` 0.8, `chain_host` 0.8, `mp2_df_hessian_host` 0.7, `guess_files_host` 0.6, `mp2_gradient_scopes_device` 0.6, `leak_device` 0.6, `core_hamiltonian_files_device` 0.6, `mp2_density_host` 0.6, `conventional_host` 0.5, `mp2_hessian_amplitudes_host` 0.5, `casscf_hessian_host` 0.4, `ccsd_density_host` 0.4, `chain_vram` 0.4, `ccsd_scopes_device` 0.4, `ccsd_gradient_host` 0.4, `controls_device` 0.3, `casscf_host` 0.2, `mp2_hessian_response_host` 0.2, `casci_host` 0.2, `ccsd_response_host` 0.2, `gradient_files_host` 0.1, `casscf_nac_host` 0.1, `cubic_reference_guard` 0.0, `ccsd_gradient_reference_host` 0.0, `ccsd_reference_host` 0.0, `clique_threads` 0.0, `mp2_gradient_host` 0.0, `steps_threads` -.

By outcome, of the 45: 15 converted (8 to fb-mcscf, 2 each to fb-cc,
fb-mp2 and fb-scf, 1 to fb-integrals: `df_cubic_device`'s probe and fit
part, #3818), 6 moved (`eri_host`'s cases to fb-integrals, the five EOM
phase files to fb-cc), 2 within the rule as the check reads it (the
one-electron Hessian's and cubic's milestone-3 chain tests), no `KEPT`
and 22 `STAYS`. In `STAYS` besides, files that were within the rule: `examples`,
the end-to-end level; `leak_device`, a wrapper facility; the refactor's
chain tests (2026-12-08) `mp2_df_hessian_device`, `cubic_response_device`,
`explicit_orbital_hessian_device` and `one_electron_gradient_device`; and
`mp2_hessian_amplitudes_device` and `mp2_hessian_response_device`, measured
too small to pay (#3831, #3873).

What each common selection was to save, estimated before the moves: a file moved to a crate the selection
also tests still runs in it, so it saves only the seconds of files whose
new crate it does not select (Crates lists `fb-steps` and the files' new
crates among those it selects, by `devtools/test.py`'s selector).

| Selection | Crates | fb-steps s today | after the moves | saved |
|---|---|---|---|---|
| fb-steps alone | fb-steps | 705 | 287 | 418 |
| fb-mcscf and fb-steps | fb-mcscf fb-steps | 705 | 491 | 214 |
| fb-cc and fb-steps | fb-cc fb-steps | 705 | 353 | 352 |
| fb-scf and its dependents | fb-scf fb-steps | 705 | 372 | 333 |

**Re-measured at the milestone's close** (2026-12-12, #3609): four push
gates on the RTX 3080 (CUDA, `FREE_BREAKFAST_FAST_TESTS=1`, the card's
lock held, `--no-cache`, `-j 6`, the box's 1-minute load under 2.1
throughout). Each push was one scratch commit touching one file, read
first through `--dry-run`:

| Push | Selects | Test run | Build | Slowest binaries |
|---|---|---|---|---|
| docs only | none (`fb-doc-check`, CI's) | - | - | - |
| steps only | fb-steps | 202 s | 34 s | fb-steps' device 176 s, host 15 s |
| an `fb-cc` change | fb-cc, fb-steps | 192 s | 7 s | fb-steps' device 156 s, host 15 s |
| an `fb-mcscf` change | fb-mcscf, fb-steps | 505 s | 27 s | fb-mcscf's device 328 s, fb-steps' device 145 s |

Against the 300 s budget, the steps-only and `fb-cc` pushes are under it
and an `fb-mcscf` push is not. fb-mcscf's own device binary is over the
budget on its own, its NEVPT2 files about 260 s of its 328 s (#3895).
Before the milestone, fb-steps' selection ran 779 s at opt-level 0 and
539 s at 1 (#3610), and a method PR's push 480 to 1080 s. The opt-level
bought 240 s of that 779. The fold (#3613) took 123 binaries to 6, which
removed the 74 s of process start and listing and all but 9 links of
fb-steps' test build. The moves and conversions took fb-steps' test
seconds from 705 to about 200.

For #3613: the run took 779 s against 705 s of libtest's `finished in`
over 123 binaries, so process start and listing are 74 s (9%), 0.6 s a
binary. `fb-steps`' test build (`cargo test --no-run -p fb-steps`)
took 1449 s after a touch of `steps/src/lib.rs` and 735 s after one of
`scf/gpu/src/lib.rs`, against 348 s from clean, the same session with
other agents compiling on the box (#3610's summary): a link of every
binary, which no cache answers, at about 12 s each.

**The last forty gates' selections** (#3535 to #3619, each PR's files
replayed through the selector by `devtools/step_tests.py selections`):
16 selected `fb-mcscf` and `fb-steps`, 8 `fb-steps` alone, 5 `fb-cc` and
`fb-steps`, 2 `fb-ci`, `fb-mcscf` and `fb-steps`, and 9 nothing (7 touched
no workspace path, 2 only `docs/`). `docs/` selected `fb-doc-check` alone
in all 31 that touched it, as "Gates" says; the PR bodies that blamed a
`docs/` edit for selecting every crate that links (#3538, #3542, #3578,
#3580) selected `fb-steps` or `fb-mcscf` and `fb-steps` by their crate
edits. Every one of the 31 that ran tier 4 selected `fb-steps`.

## What runs when

| Run | Tiers | Runs |
|---|---|---|
| **PR** (CI's `lint` and `link-free`; `test.py push`) | 1, 2, 3 in full (CI); 4 for the affected crates (push) | CI: `cargo test` of every link-free crate in debug, so every contract is on, and `cargo clippy --all-targets -D warnings` and `cargo doc` with `RUSTDOCFLAGS=-D warnings` over every member, the ones that link included. The push gate: every test of the affected crates that link a library, on the pusher's card ("Selecting GPU tiers in cargo", below). |
| **Nightly** | 4 in full; coverage; performance | Every GPU case. Line coverage merged over tiers 1 to 4 ("Coverage", below). A release build, so the timings it records are real ("Performance", below). |
| **Weekly** | sanitizers, fuzz, mutants, 5 | compute-sanitizer `memcheck` over tier 4, doc-tests included ("Sanitizers", below). Miri over tier 3, the crates that fit its budget ("Sanitizers", below). ASan and LSan over tier 4 on the pinned nightly toolchain ("Sanitizers", below). The fuzzers and property tests with their large case counts. `cargo-mutants` over tier 3. Tier 5 on a multi-GPU VM. |

The PR row is what the gates run today. The nightly runs the PR row with
every crate's tier 4 and the slow cases ("Slow cases", below), in debug on
the nightly's card (#1459; "The nightly", below); its release
build and timings are the finished shape. Of the weekly row,
`devtools/test.py weekly` (#2291) runs the memcheck, ASan (#2296) and Miri
legs today ("Sanitizers", below) and the mutant round over tier 3 (#2298; "The mutant round",
below); the rest of the row is the finished shape. Rules that go with the
table:

- **The push gate keeps the C++ rule: five minutes, 300 s, of tier 4's
  test run on an idle card.** The budget is the run's alone: the test
  binaries are built before the card is taken, and the build's seconds
  are printed beside the run's, `tier 4: ok (Ns run, Ms build)`, since a
  push that touches `core/` relinks every binary and a box shared with
  another agent's compile slows it, neither of which is the tests'. A run
  past 300 s is a warning that names the budget and the slowest test
  binaries, never a failure: a wall-clock bar flakes on a shared box, and
  a flaky local gate is passed with `--no-verify`. The hard checks are
  the per-case bar's and the per-binary budget's, on the nightly's
  recorded times (below). It runs tier 4
  alone, and selection decides how much of it a push spends; tiers 1 to 3
  are CI's, off the card.
- **Debug and release are two runs, not one redundant one.** The PR gate
  wants every contract on, so it builds debug, and the per-case bar ("Slow
  cases", below) guards its budget, so the slow-case times are debug's:
  the record the nightly's cargo half writes, which, like every nightly
  leg today (its coverage run too), passes no `--release`. The step
  timings want the code that ships, so they are to be a release run
  ("Performance", below), not built yet. The same case in both profiles
  answers two different questions.
- **A skip is visible, never a silent pass.** A case that does not run says
  so, in a list the gate prints, as `FBF_REQUIRE_GPU()` and the `[gpu]`
  lines do today ("Selecting GPU tiers in cargo", below).
- **One case gets a bounded share of the gate.** The C++ rule is a case past
  about 1.5 s on an idle RTX 3080 runs in the nightly only, unless it is its
  family's representative (`cpp-final:test/support/slow_test.h`). The same bar holds
  here, read from the recorded times, and the nightly fails on every case
  that breaks it. A five-minute budget with no per-case bar is spent by the
  first case that grows.
- **A run is one backend.** A build is CUDA or HIP, as today, and a gate runs
  on one card. The other backend's cover is the cross-backend compile
  check, every night ("The nightly", below), and a HIP nightly when that
  card is up. Production numbers come from the
  CUDA run, since a bare HIP run has no stall watchdog.
- **Format and lint are CI's `lint` job's, as for the kernel sources and
  Python.** `devtools/test.py cargo-lint` (`cargo fmt --check`, and
  `clippy` with warnings denied) runs there beside clang-format,
  cmake-lint and ruff, and the commit hook mirrors the seconds-long ones
  (`cargo fmt --check` among them, not clippy; "Gates", below). It builds
  no native library, and needs none: its clippy runs over every member
  under `FB_RUST_DOC_ONLY=1`, under which no build script links
  (`capi_dir.rs`), and a check build never links ("Gates", below).
  rustfmt's defaults are the style; `docs/style.md` gains a Rust section the
  first time a rule is needed that rustfmt does not hold.
- **The lock is the build's, and a stale one fails.** `Cargo.lock` is
  tracked, and every cargo call of the gates and of `cargo-lint` passes
  `--locked` (`cargo fmt` alone resolves nothing), so a `Cargo.toml` change
  committed without its lock update fails the gate rather than resolving
  that day's crates.io. A lock change affects every crate ("Selection: the
  workspace graph is the selection graph", below).
- **A git dependency is pinned once, by its commit.** One that is not on
  crates.io (rustflow) is written in `Cargo.toml`'s
  `[workspace.dependencies]` alone, with `rev` its full 40-hex commit,
  never a `branch` or `tag`, which `cargo update` would move; a member
  inherits it with `workspace = true` and never names `git` itself. A
  prototype under `experimental/`, a package of its own outside
  these gates, names the same `rev`, so moving the pin moves or retires
  every prototype on it. Cargo locks a workspace dependency only once a
  member depends on it, and the full `rev` is what makes that first lock
  update deterministic.
- **Each tier has one gate** ("Gates", below). Tiers 1 to 3, over the
  members whose graph declares no `links`, need no card, and are CI's
  `link-free` job on every PR. Tier 4 needs one, and is the push gate's,
  fired by a push that touches a workspace path; a failure is named in
  its result line (`failed=tier4`).

## Gates

A gate is named by **when it runs**, not by what it contains, and **each
check has one enforcing home**. CI has no card, so it is the home of every
check that needs none; the push gate is the one gate on a card, and holds
tier 4 alone. The one overlap allowed is a **mirror**: a check that takes
seconds, run at commit as well, to save a CI round trip. A mirror enforces
nothing; CI does.

| Check | commit hook | push gate (`test.py push`) | CI (`ci.yml`) |
| --- | --- | --- | --- |
| ruff check, the format check (ruff format, clang-format), cmake-lint, int-types, shared-mem, ceil-div | mirror | | ✓ `lint` |
| `cargo fmt --check` | mirror (`cargo-lint --fmt-only`) | | ✓ `lint` (`cargo-lint`) |
| clippy over every member, the crates that link included (`FB_RUST_DOC_ONLY=1`) | | | ✓ `lint` (`cargo-lint`) |
| whitespace, end of file, YAML, TOML, merge markers, large files (pre-commit's own hooks) | mirror | | ✓ `lint` (each hook over every tracked file) |
| tiers 1 to 3 (`cargo test` over the link-free crates), and `cargo doc -D warnings` over every member (`FB_RUST_DOC_ONLY=1`) | | | ✓ `link-free` |
| tier 4 (every test of the affected crates that link, on a card) | | ✓ | |
| fast pytest, the `numeric` group (numpy) synced, so its cases run | | | ✓ `test (3.11)`, `test (3.13)` |
| the pytest cases that need the `tools` group (PySCF) | | | the nightly (`test.py nightly`, whose virtualenv carries the group); CI skips them |
| slow pytest, the slow cargo cases, coverage | | | the nightly (`test.py nightly` on this box); `ci.yml`'s `slow` runs the slow pytest tier by hand alone (`workflow_dispatch`), the fallback for a night the box is down |
| the kernel libraries compile for the other backend (`devtools/cross-backend-check.sh`) | | | the nightly (`test.py nightly` on this box) |

| Gate | When | Runs | Budget |
| --- | --- | --- | --- |
| `push` | `git push`, by pre-commit's pre-push stage | tier 4 of the affected crates (their tests on the card) when the push touches a workspace path; nothing otherwise | 300 s of test run on an idle card, the build timed apart, for a single crate's selection; past it, a warning. A push that changes `core/gpu/` is exempt (below) |
| CI | every PR and every push to main (`ci.yml`) | `lint` (with `cargo-lint`), `link-free` (tiers 1 to 3) and `test` (the fast pytest set), each a required check | a hosted runner's minutes |
| `nightly` | a timer on this box | everything, unskipped: the whole pytest suite, and the cargo half, tiers 1 to 3 and every crate's tier 4, with its slow cases (#1459); then the other backend's compile (`cross-backend-check.sh`) | none; it has the night |

**The push gate's 300 s covers a single crate's selection** (#2830): the
crates one changed crate selects, itself and its reverse dependents that
link, on both cards. The slowest such selection sets the bar, `fb-mcscf`
with `fb-steps` today, since `fb-steps` depends on `fb-mcscf` and every
`fb-mcscf` push selects it (#4103), and a selection past it is cut by
moving cases behind `fast_tests` ("Slow cases"), never by loosening a
bar. **A push that changes `core/gpu/` is exempt**: `fb-core-gpu`
is a dependency of every crate that links, so its push re-tests all of
them, about 700 s on the gfx1200 (2026-12-14). Those pushes are rare and
touch everything, so they keep the whole tier 4 rather than a budget.

**A pytest case's dependency group decides its home** (#2812). `dev` is
every job's; a case that needs numpy alone imports it through
`pytest.importorskip` naming the `numeric` group, which CI's `test` job
(and its by-hand `slow`) syncs (`uv sync --frozen --group numeric`), so it runs on every
PR. A case that needs PySCF names the `tools` group, which
includes `numeric`: its wheels are too heavy for a per-PR job, so CI skips
it, by its reason under `-rs`, and its home is the nightly, which runs the
whole suite in the box's virtualenv, synced `--group tools`. A skip there
is in the nightly's log by its reason.

**`test.py pr` is no gate.** It is push's tier 4 run by hand over
`origin/main...HEAD` and the uncommitted tree, for a check before the
commit (`--all`, every crate's), and nothing requires it, and it posts
no status: it tests an uncommitted tree. A PR's evidence is the push
gate's `tier4` status on its head, and the log the status's description
summarises: tier 4's counts and its skip list.

**The push gate posts its verdict on the pushed head**, so the server sees
what it cannot run. After its own result line, and never instead of it,
`test.py push` posts a commit status with context `tier4` on the head of
the pushed range alone, the commit a PR's checks read, through `gh api
repos/{owner}/{repo}/statuses/<sha>`. Its state is `success` when tier 4
ran and passed, or when the push selected no crate that links (the
description says `tier 4 not run:` and why: `no workspace path changed`,
or `no crate that links` with the path), and `failure` when tier 4
failed. Its description, cut to GitHub's 140 characters, is the push
record's fields ("Metrics"; one function, `push_record`, builds both):
the card and preset, the crates, tier 4's passed, failed and ignored
counts, the run's seconds and the cases that did not run. A tier 4 that
skipped itself whole (no cargo, no cmake) posts nothing. The pre-push
hook runs before git sends the commit, so when GitHub does not have the
head yet, a detached child posts once it lands, for up to ten minutes,
and writes the outcome to the gate's log. No `gh`, no token with
`statuses=write`, no network or a refusal is one line naming what was not
posted, and the gate's exit status is its tests'; `FB_GATE_STATUS=0`
turns the post off (a fork, an offline box). A push that bypasses the
hook (`--no-verify`) leaves no status. The status is honesty, not
security: anyone with a token can post one. It catches the forgotten gate
and the `--no-verify` slip and puts the gate's verdict where the PR shows
it; it does not prove which tree tier 4 ran on beyond the head it names.
It is not a required check of main yet; until it is, a missing `tier4` is
read by hand.

**The single-backend rule holds for every gate on a card.** A gate runs on
one card, and which one is printed in its result line. No gate runs both
backends unless asked. The nightly is **CUDA**, because production numbers
are CUDA and because an unattended HIP run on the gfx1200 can wedge the card
(#477). `devtools/cross-backend-check.sh` is the cover for the other
backend: a compile of the kernel libraries through clang `-x hip`, which is
the one portability hole a single-backend run cannot see. Its home is the
nightly, which runs it every night ("The nightly"); run it by hand too
whenever a change touches a `.cu`, to see it before the night does.

**A workspace path fires the push gate's tier 4**, whatever it is:
Rust, a `.cu`, the CMake project, a doc, a `.py` among them (a by-hand doc
tool, a reference generator). The workspace is the repository root, so its
paths are a list, `WORKSPACE_PATHS` in `devtools/test.py`: each member's
module directory (the first component of its path, which holds its kernels
and the crate that binds them too; a member under `tools/`, beside the Python tools,
its own directory alone), read from the workspace manifest so a new member
is covered unnamed, and the files beside them: `Cargo.toml`, `Cargo.lock`,
`.cargo/`, `clippy.toml`, `CMakeLists.txt`, `CMakePresets.json`,
`capi_dir.rs`, `kernel_lib.rs`, `device_headers/`, `docs/`, `examples/`,
`tests/data/` (the geometries the crates' tests share), `data/` (the
compiled-in bases and stamps), `vendor/contracts/` (the patched
`contracts` every member builds, "Coverage"; the rest of `vendor/` is
pre-commit's exclude and fires nothing), `README.md` and `CLAUDE.md`.
`devtools/rust-bindings.py` fires it too, since `fb-device-check` runs it
(`CARGO_FILES`). `tests/` is the one test root: `tests/pytest/`, the
Python suite beside `tests/data/`, is CI's `test` job's, and nothing is
tracked under a root `test/` or cites the suite there
(`tests/pytest/test_test_root.py`). Any other push, a Python-only one
among them, runs nothing: its checks are CI's. The gate prints the
first path that fired it: `tier 4: yes (<path> and N more)`. A path that
fires it can still select no crate that links (`docs/` selects only
`fb-doc-check`), and then tier 4 says so and builds nothing.

**Tiers 1 to 3 are CI's `link-free` job**, `devtools/test.py link-free`,
and need no card: `cargo test`, in debug so every contract is on, over the
workspace members that build without any native library, with
`FREE_BREAKFAST_FAST_TESTS` set, then `cargo doc --workspace` with
warnings denied over every member, the ones that link included, under
`FB_RUST_DOC_ONLY=1`: every build script that links reads it, emits no
link line and names CUDA for the backend its crate's `env!()` reads
(`capi_dir.rs`, `kernel_lib.rs`), and rustdoc never links. That makes it
the one gate of rustdoc's lints (a broken or redundant intra-doc link,
#1593) on every member. No crate's code differs by backend (no `cfg` reads
it), so the one backend serves both. The list is not written down: a member
qualifies when no package in its own `cargo tree` (normal, dev and build
edges) declares `links`, which `wwr-sys` and every kernel library's binding
crate do. No member links a library only through a default feature
(`fb-doc-check` holds that), so one feature set serves. It builds in
`target/link-free`, prints each test binary's counts, logs to
`target/link-free.log` (the job prints the log when it fails), and skips,
exit 0, where cargo is absent, except under CI, where that fails.

**Tier 4, the push gate, tests on a card.** It builds
the CMake project for the backend of the gate's preset
(`build-<backend>`, configured the first time), then, in
`target/<backend>` with `FB_RUST_BUILD_DIR` set, over the affected
crates that link the library: each changed file's crate and its reverse
dependents, read from `cargo metadata`, less those whose graph declares
no `links` (their tests are tier 3's). A module's `kernels/`
select its own binding crate and that crate's dependents, `docs/` none, and any other
workspace file outside every crate selects them all, `Cargo.lock` and `data/`, `clippy.toml` and the
workspace `Cargo.toml` (its `[workspace.lints]`) among them; `pr --all`
does too. Their clippy and rustdoc are CI's (`cargo-lint` and `link-free`,
above and below), so tier 4 is their tests alone. First the test
binaries, `cargo test --no-run` with the run's own flags, before the
card: it prints `tier 4 build: ok (Ns)`, or `tier 4 build: FAILED` with
the compiler's tail, and a failure runs no test. Then, holding that
card, `cargo test` over the same crates, one test thread. A device case is
declared on the case, `#[ignore = "tier 4: needs a GPU"]`, so a plain
`cargo test` lists it as ignored with that reason. The gate asks wwr
(`wwr_get_device_count`, in a child, under the lock) whether it sees a
device, passes `--include-ignored` only if it does; a case that needs a
second device, `#[ignore = "tier 5: needs two GPUs"]` on a `tier5_` function,
runs only if it sees two, and with one is skipped by that name
(`--skip tier5_`) and listed by a second, build-free `--list` call. After the
counts it prints one list, `tier 4 skipped N case(s) (<why>)`, every case
that did not run with its binary and reason, or `tier 4 skipped: none`. No
device visible is a skip, exit 0; a failing case fails the gate. A pass
ends `tier 4: ok (Ns run, Ms build)`, the run's seconds the budget's
("What runs when"); with the slow cases skipped (every gate and `pr`, not
the nightly), a run past `TIER4_BUDGET`, 300 s, adds `WARNING tier 4: the
test run took Ns, past the push gate's 300 s budget` and the five slowest
test binaries by libtest's `finished in`, and still passes. Where cargo
or cmake is absent, tier 4 is skipped whole with a line saying so. With
`FB_RUST_DOC_ONLY=1` set, under which nothing links, it refuses, exit 2,
before it builds anything: the push gate, `pr` and the nightly never run
under CI's check-only switch, and a test binary built under it fails at
the link, unable to find `-lwwr_capi_runtime_api`, since no build script
names the directory that holds it.
"Selecting GPU tiers in cargo", below, has the rule.

**The range rule.** The push gate tests the pushed range
(`PRE_COMMIT_FROM_REF...PRE_COMMIT_TO_REF`), not the tree, so a rebase's
force-push tests the rebased combination: the three-dot range runs from the
old head's merge base with the new one, so the commits main brought in are
in it beside the branch's own, and tier 4 selects the crates either
changed. The store, below, answers for those of them whose inputs already
passed on this box.

**The push gate skips a crate whose inputs already passed on this box**
(#3615). Each selected crate has a key: a hash over every tracked file
whose change would select it by the rules above (its own directory's,
those of every crate it depends on through any edge, the kernel sources of
the libraries they link, and every workspace path in no crate:
`Cargo.lock`, the workspace `Cargo.toml`, `.cargo/`, `clippy.toml`,
`data/`, `tests/data/`, the CMake project; `examples/` only for
`fb-steps`, `docs/` for none that links), read as git object ids from the
pushed commit's tree (`git ls-tree`, no file read), each submodule's
checked-out commit, the backend, the card's name and driver, the
toolchain the push record reads, `rustc -vV`, and
`FREE_BREAKFAST_FAST_TESTS`. A crate whose key holds a pass younger than
14 days is answered from the store, `tier 4: <crate> answered from the
store: its inputs passed at <sha> on <date> (N passed, M ignored)`, and
tier 4 builds and tests the rest; when the store answers every
crate, nothing is built and the gate says `every crate answered from the
store -- no test run`. The result line names them, `cached=<crate>@<sha>`,
and the `tier4` status says `cached from <sha>` with the stored counts. The
push record names the crates the store answered in `tier4.cached`, and a
push the store answered whole leaves one too, its `tier4` running no crate
("Metrics"). **Only a
pass is stored**: after a tier 4 that passed with a device seen, one file
per crate under its key as the run left the build (a first build
configures the toolchain the key reads), with the commit, the date and
its passed and ignored counts, in
`fb-gate-passes/` in the common git directory, which every worktree of the
box shares; a failure stores nothing, and neither does a run where wwr saw
no device. The store is read only when the checkout is the pushed head with
no workspace path uncommitted (tier 4 tests the checkout), by `test.py
push` alone: `pr`, the nightly and the weekly never read it. A store that
cannot be read (the card unnamed, git or cargo failing) answers nothing,
and the tests run. `--no-cache`, or `FB_GATE_CACHE=0` under `git push`,
reads none. The store is this box's: a pass on another machine answers
nothing here.

CI's `lint` job runs `devtools/test.py cargo-lint`: `cargo fmt --check`,
and `cargo clippy --workspace --all-targets -D warnings` over every member
under `FB_RUST_DOC_ONLY=1`, the crates that link included: a check build
never links, and under the switch no build script needs the CMake build,
so the hosted runner, with no CUDA toolkit, no ROCm and no
`build-<backend>`, lints the whole workspace. It is the one gate of the
workspace lints (`undocumented_unsafe_blocks`, `missing_panics_doc`,
`missing_docs`, `clippy.toml`'s `disallowed_methods`, …) on every member.
At commit, a change to the
workspace runs its mirror, `cargo-lint --fmt-only`, the format check
alone; clippy builds, which is minutes, so it has no mirror. `Cargo.lock`
is tracked, and every one of those cargo calls but `cargo fmt` passes
`--locked`, so a manifest change committed without its lock update fails
the gate, loudly, as `uv sync --frozen` does for `uv.lock`.

## Acceptance criteria: one run, a bar from analysis

This applies to every issue's `## Acceptance`, every test's assertion, and
every flake fix. Comp-chem packages validate the same way.

- **One run against a fixed bar set by analysis.** The algorithms are
  deterministic. The only run-to-run variation on a GPU is the order of atomic
  sums, which is bounded, at about √N·ε. So a bar comes from that bound, a
  solver tolerance, or a conditioning estimate, written down where the bar is
  set. It never comes from a spread measured over repeats.
- **No repeat counts, ever, as acceptance.** That rules out "N consecutive
  passes", "passes 20 times" and "replay 50×". A pass streak is neither
  necessary nor sufficient: a race that fails 1 run in 30 passes 20 runs in a
  row about half the time, and a correct fix needs no streak to show it.
- **Repeated runs are for diagnosis only.** Rerunning a flaky case until it
  fails, to capture a failing instance or its input, is legitimate. It
  belongs in the investigation, and its numbers go in the PR as evidence. It
  never goes in Acceptance.
- **A flake fix is accepted like any other fix.** Find the cause by analysis,
  usually of a captured input. Then assert the fix in one run on that input,
  for example a unit test feeding the captured matrix, plus the suite that
  flaked, plus unchanged goldens.
- **Criteria must be necessary and sufficient.** Drop a check that another
  check implies, and list what was dropped under "Not gated (implied: …)", so
  nobody re-adds it. Close any gap where every check could pass on a wrong
  result.
- **If the bar can't be met, report the numbers. Never move the bar.**

## The entry point: `devtools/test.py`

`devtools/test.py push`, `nightly` (#981, #985), `link-free` and
`cargo-lint`, and `pr`, a hand tool.

```bash
devtools/test.py push       # what the pre-push hook calls: tier 4
devtools/test.py link-free  # what CI's link-free job calls: tiers 1 to 3
devtools/test.py cargo-lint # what CI's lint job calls (--fmt-only: the commit hook's)
devtools/test.py pr         # push's tier 4 over the uncommitted tree, by hand
devtools/test.py nightly    # what the timer calls (#985)
```

`devtools/test.py --help` lists every flag. The ones worth knowing:

```bash
devtools/test.py push --dry-run              # whether this push runs tier 4, over what
devtools/test.py nightly --dry-run           # the night's phases, nothing run
devtools/test.py pr --preset hip             # pin a card
devtools/test.py pr --all                    # every crate's tier 4
devtools/test.py coverage --crate fb-recipes # line coverage, tier 4 over one crate
```

- **`push` dispatches on the diff.** It reads the pushed range from
  pre-commit's `PRE_COMMIT_FROM_REF...PRE_COMMIT_TO_REF` (by hand,
  `origin/main...HEAD` and, when the tree is dirty, its staged, unstaged and
  untracked non-ignored files, with a line saying so (#1502); a submodule is
  its own path, never the files in it), and runs tier 4 when a workspace
  path changed and nothing otherwise. The hook in `.pre-commit-config.yaml`
  is `always_run` with no `files:` filter, so the dispatch is written down
  once, in `test.py`. A push of a whole history carries no range, only
  its local ref, and changes every file of that ref's tree, which `push`
  lists: a branch of the tree's runs tier 4, the nightly's one-file
  `badges` branch ("Coverage") nothing, and a ref it cannot read runs
  tier 4. So does a range git cannot read under the hook (a shallow
  clone), with a line saying so. By hand, a range it cannot read (no `origin/main`)
  exits 2 and names the fetch that fixes it.
- **`pr` is push's tier 4 by hand**, over `origin/main...HEAD` and the
  uncommitted tree, so an edit can be checked on the card before its
  commit; it runs no pytest and no tiers 1 to 3, which are CI's. It logs
  to `.slow-tier-reports/pr-<stamp>-<rev>-<preset>.log` and appends its
  result line, `test.py pr PASS  rev=…  preset=…  stamp=…`, to
  `summary.log`. `push` logs to `push-<stamp>-<rev>-tier4.log`, and its
  result line is `test.py push PASS  rev=…  ran=tier4  preset=…` (`ran=none`
  for a push that fires nothing). `rev` is `+dirty` when tracked files
  differ from HEAD (lib.sh `tree_rev`).
- **The preset names the card.** A `GPU_HIP_PRESETS` name (`hip`) is the HIP
  card, any other (`default`) the CUDA one; tier 4 builds `build-hip` or
  `build-cuda` for it. **Report the preset the run resolved to**, not
  `auto`. `auto` picks the least-loaded live card and prints
  `gpu: auto -> <preset> (<backend>) [ <each card's load> ]`.
- **Standard library only.** It is the push hook on the host and in the
  container, so it must run under a bare `python3`, with neither `.venv` nor
  `/opt/venv` present. The nightly still finds pytest through `VENV_PATHS`,
  as the shell tools' `find_tool` does.
- **`devtools/config.sh` stays the one home of its values.** `test.py` reads it
  by evaluating it in bash and reading back the variables it needs, so a value
  is never written down twice, and an environment override (`BUILD_JOBS=8`)
  still wins as it does for every shell tool.
- **lib.sh's functions are called, not copied:** `gpu_auto_preset`,
  `tree_rev` and `gpu_card_mem` run in bash.
- **The card lock is shared with the shell tools.** `with_gpu_card` in
  `devtools/lib.sh` holds `flock(1)` locks under `GPU_LOCK_DIR`, and the
  one shared with FelizJueves at `GPU_LOCK_PATH`. `test.py` takes the same
  files with `fcntl.flock`, which is the same kernel lock, so a `test.py` run
  and a `kernel-compile-watchdog.sh` run still exclude each other.

## Reading a gate's run

**A green run means nothing until you know what skipped.**

- Cargo: tier 4 prints every case that did not run, with its reason, in one
  list after its counts (`tier 4 skipped N case(s) (<why>)`). With no device
  visible, every device case is in it and the gate still passes: read the
  list, not the PASS.
- Cargo: every gate's `cargo test` runs `--no-fail-fast`, so a failing
  test binary leaves every later binary, and every later crate, run
  (#4317). Beside the counts per binary, tier 4 prints each crate's
  (`crate fb-steps: N passed, F failed, I ignored`), and a crate none of
  whose binaries started is a `crate <name>: NOT RUN` line; a failed run
  names each failed case (`failed <crate> <target>::<case>`) before its
  tail.
- Python: always pass `-rs`. Without it the suite looks identical on a GPU box
  and a laptop. CI's `test` job and the nightly pass it.
- `FREE_BREAKFAST_FAST_TESTS` makes a slow cargo case return at once
  ("Slow cases", below); libtest counts it passed, and the
  `slow cases skipped` line beside each count says so. The push gate,
  `pr` and CI's `link-free` set it, and no flag turns it off; `test.py nightly` is the un-skipped run, and it
  unsets it.
- **A card can be enumerated and still run nothing**, in which case wwr sees
  no device and tier 4 ignores every device case. The AMD one wedges with
  `amdgpu` still bound and the KFD node still listing it, while HIP returns
  `hipErrorNoDevice`; `devtools/doctor.sh`'s `gpu devices` section reads the
  PCI device's runtime-PM state and warns rather than reporting the card `ok`,
  on both sides of the host/container split. The cause is host-side (a reboot
  fixes it), so believe doctor over the enumeration.
- **A card can also wedge mid-run** (gfx1200, #477): every process on it
  spins in a HIP sync and prints nothing. When a gate hangs in a device case,
  suspect the card before the case, and rerun the gate on the other backend.

**The card is held for tier 4's tests**, by the lock files under
`GPU_LOCK_DIR` (`with_gpu_card` in `devtools/lib.sh` for the shell tools,
`fcntl.flock` on the same files in `test.py`). A relative `GPU_LOCK_DIR` sits
under the main checkout and an absolute one is used as given, so a worktree
container can name the shared directory directly (`GPU_LOCK_DIR=/home/...`)
rather than climbing to it with `../`. A gate waits, saying so, while
another run holds the card, and then while the card's VRAM is at or above
`GPU_FOREIGN_VRAM_PCT`, which is memory held by something that takes no lock.
Compute load never makes it wait. The two cards never block each other.

**The card lock is shared with FelizJueves** (#2342): beside the files under
`GPU_LOCK_DIR`, both take `GPU_LOCK_PATH`
(`/tmp/fj-gpu-{backend}.{index}.lock`), which is FelizJueves' own card lock,
with its default and placeholders (`gpu_shared_lock` in `devtools/lib.sh`
fills `{index}` as FJ does: the first entry of `CUDA_VISIBLE_DEVICES`, or of
`HIP_VISIBLE_DEVICES` read through `ROCR_VISIBLE_DEVICES`; 0 when unset). So
a FelizJueves `pytest -m gpu`, run as this tree's submodule or from a
standalone clone, waits for tier 4 (`card lock: cuda -- waiting for
/tmp/fj-gpu-cuda.0.lock ..., held by pid ... (... devtools/test.py pr ...)`),
and tier 4 waits for it (`devtools: waiting for the cuda card -- another run
holds it (<GPU_LOCK_DIR>, /tmp/fj-gpu-cuda.0.lock)`), with no change on FJ's
side. Set `GPU_LOCK_PATH` in the environment and one value reaches both. Like
FJ's, it is only as shared as `/tmp`, which a container does not share with
the host. The gates also run with no core files (`RLIMIT_CORE` 0), so a case
that aborts on purpose leaves no `core` in its crate's directory.

## The nightly

**Today (#985):** `devtools/test.py nightly`, run on this box by a systemd user
timer, `devtools/systemd/free-breakfast-nightly@.timer`. The weekly,
`devtools/test.py weekly`, is built the same way, its checkout, card lock,
issue and timer the nightly's pattern ("Sanitizers", below).

**Both cards run each night (#4105)**, in two legs. The **CUDA leg**, the
steps below, is the whole night on the 3080 (`--preset default`). The **HIP
leg** ("The HIP leg", below) is tier 4 of every crate, unskipped, on the
gfx1200 (`--preset hip`), from a timer of its own: the push gate's budget is
met by moving cases off it to the nightly, and without this leg a case moved
off would never run on HIP again.

1. **Check out `origin/main` clean** in `NIGHTLY_WORKTREE`
   (`.claude/worktrees/nightly` under the primary checkout), after a
   `git fetch origin`. It is a detached worktree, made on the first night. Each
   later night resets it: tracked changes and untracked files go, in the
   submodules too, and ignored files stay, so the build directories are still
   warm. It never runs in the primary checkout, which may be mid-edit.
   `--rev` tests another commit.
2. **Run that checkout's own `test.py`**, so what runs is the code under test,
   not whatever the primary checkout has. Everything below is that run.
3. **Run the whole pytest suite**, `slow` included, with no
   `FREE_BREAKFAST_FAST_TESTS`. Its PySCF generator reruns take turns,
   each bounded and timed ("The generator reruns", below). A hung case
   fails the night by name, never eats it (#3900):
   - **Each case has a timeout of its own**, `pyproject.toml`'s
     `timeout`, pytest-timeout's: 1,200 s, about twice the slowest case
     that is no generator rerun (`test_emit_defaults.py`'s 511 s, the
     night of 2026-12-09). A case past it fails as any case does, in
     the JUnit report and the record, and is named on the summary line
     (`pytest-timeout=`) and in the issue.
   - **Each case's started and finished line** goes to the log as it
     happens, `pytest: started <node id>` and `pytest: finished <outcome>
     <seconds>s <node id>` (`devtools/pytest_plugins/case_lines.py`), so
     a run killed from outside still shows its cases in flight. Both
     plugins are named by `-p`: a virtualenv without one fails the phase
     rather than running the cases unbounded.
   - **The phase has a deadline**, 3 hours (`PYTEST_DEADLINE`), a
     backstop over the generator reruns' own timeouts in turn: past it
     the phase's process group is killed and the phase's status is 124.
     The night goes on, and whether the phase met its deadline or was
     killed from outside (a SIGKILL, 128 + 9), each case started and
     never finished is named on the summary line
     (`pytest-unfinished=`), in the issue, and in the record as a
     `fail` case, the record's pytest cases read from the lines when
     pytest wrote no report.
4. **Run the cargo half** (#1459), `link-free`'s tiers 1 to 3 and then
   `pr --all`'s tier 4, but with no `FREE_BREAKFAST_FAST_TESTS`, so the slow cases run
   ("Slow cases", below): tiers 1 to 3, then every crate's
   tier 4 (its tests on the night's preset's
   card, under its lock; a held card is waited for, never shared).
   Each `cargo test` runs `--no-fail-fast`: a failing binary leaves every
   later binary and every later crate run, so one failure hides no other
   case (#4317; on 2026-12-16 one `fb-mcscf` failure left `fb-mp2` to
   `fb-steps` unrun, 1,295 cases counted of about 2,250). Its counts, per
   test binary, per crate (tier 4's, a crate with no binary started named
   `NOT RUN`) and in total, go to the log beside a
   `slow cases run` line for each `cargo test`; its totals and the count of
   tier-4 cases that did not run go onto the summary line, those cases each
   named with its reason just above it; and every case either `cargo test`
   reported goes into the record (see "Metrics"), timed, with the run's
   peak RSS and each card's peak memory. Its failure fails the
   night. **Each test binary has a deadline**, two hours, about five
   times the slowest binary of the last finished night (`fb-steps`'
   `stability_device`, 1,356 s on 2026-12-09), kept by
   `devtools/case_runner.py`, which runs each (#3900): libtest prints a
   case's line when it ends, so a hung binary says nothing. Past it the
   binary's process group is killed and the runner names each case
   still running (with one test thread, the case whose line has no
   outcome yet; with more, every case the binary lists that did not
   end), each as a libtest failure, so a `fail` case of the record,
   and named on the summary line (`cargo-unfinished=<binary>::<case>`)
   and in the issue.
5. **Compile the other backend**, `devtools/cross-backend-check.sh` with
   `CROSS_CHECK_BACKEND` the backend the night's card is not (HIP on the
   CUDA night), whatever the cargo half's result: the kernel libraries
   through the other front end, the hole no single-backend run sees
   ("Gates"). Its verdict is a `cross-backend=` field of the summary line
   and a case of the record, `devtools/cross-backend-check.sh::HIP`, with
   status `pass`, `fail` or `skip`. A failure fails the night, its tail in
   the log; exit 2, the check could not run (no toolchain and no image),
   is a skip, printed with the script's reason, never a pass.
6. **Run the coverage leg** ("Coverage", under "Redundancy"), once the
   cargo half has passed: `test.py coverage`'s run over every crate,
   every case unskipped as in the cargo half, its
   tier 4 under the same card lock, its table held to the committed
   floors (`devtools/coverage_floor.toml`) and appended to `metrics` as a
   `coverage` record. Its failure, a number under 95 %, or a record not
   written, fails the night, and each number under 95 % is a line of the
   night's issue; a number under its floor, the crate's high-water mark,
   is a warning in the log and on the summary line, and fails nothing.
7. **Record the run** (see "Metrics"), pass or fail, and print the
   record's peaks and the slow-case check's lists ("Slow cases") to the
   log. A case or a binary on them fails the night, the record written
   first.
8. **File the night's issue** ("Failures open an issue" below): a failure
   opens or comments on it, a pass closes it.

It logs to `<primary>/.slow-tier-reports/nightly-<stamp>-<rev>-default.log`,
with pytest's report in `<log>.results/`, and appends
`test.py nightly PASS  rev=…  preset=default  mode=nightly  stamp=…  cargo=P/F/I  cargo-skipped=N  cross-backend=HIP:pass  coverage=NN.N%  coverage-floor=pass  coverage-metrics=…  metrics=…`
to `summary.log`, with `issue=…` after it when the night filed one.
`coverage=none` is a night whose coverage leg wrote no report, or did not
run after a failed cargo half; `coverage-floor=FAIL(N)` is one with N
numbers under 95 % (or no floor), each named in the log as `UNDER`, and
` warn(M)` after `pass` or `FAIL(N)` (`coverage-floor=pass warn(5)`) is M
numbers 0.1 % or more under their floors, their high-water marks, each
named in the log as a `WARNING`; a night with warnings alone passes and
files nothing (`nightly_stale.py` and doctor read it as a PASS). `cargo=`
is the cargo half's passed, failed and ignored over both its `cargo test`
runs (libtest counts a slow case as passed either way; the `slow cases run`
lines say it ran). `cargo-skipped=` is how many tier-4 cases did not run,
which is 0 unless wwr saw no device; the `cargo tier 4 skipped:` lines
printed just above the summary name each. `cross-backend=` is the other
backend's compile, `pass`, `FAIL` or `skip` (its reason on the
`cross-backend … SKIPPED` line of the log). `mode=nightly` names the log
(`nightly_stale.py` rebuilds its path from it). `pytest-timeout=` and
`pytest-unfinished=`, after `stamp=`, name the pytest cases that timed
out and those in flight when the phase ended (step 3), and
`cargo-unfinished=`, after `cargo-skipped=`, the cargo cases still
running when their binary met its deadline (step 4); each is left out
when there are none. The exit status is the first failing phase's. `devtools/test.py nightly --dry-run` prints the phases and
what each runs, and fetches and runs nothing. A `--rev` run's summary line
carries `ref=REF`, so it is never mistaken for the timer's night.

### A reduced run

`devtools/test.py nightly --only PHASE[,PHASE…]` runs some of the night's
phases and nothing else, by hand: `--only coverage,timing` refreshes the
README's two badges, the coverage leg's and the timing page's, without the
hours of the rest. The phases are `pytest` (step 3), `cargo` (step 4),
`cross-backend` (step 5), `coverage` (step 6) and `timing` (the timing
page, "Metrics"), run in the night's order whatever order they are named
in; the HIP leg takes `cargo` alone, and any other phase on it is refused,
exit 2. An unknown phase is argparse's error, exit 2.

- **The outer half is the night's.** Steps 1 and 2 run as ever: the fetch,
  `origin/main` (or `--rev`) checked out clean in `NIGHTLY_WORKTREE`, and
  that checkout's own `test.py` run with `--only` passed on, so what a
  badge shows is `origin/main`'s. A checkout whose `test.py` predates
  `--only` refuses it, exit 2. Each phase takes the card's lock as the
  night's does.
- **A selected phase is the night's phase**, unchanged: `coverage` is step
  6 whole, its `coverage` record appended to `metrics`, its floors held,
  its badge and report pushed and `docs.yml` dispatched; `timing` renders
  the page from this host's records already on `metrics`, since a reduced
  run adds none, and publishes it as the night's last step does. Coverage
  run without `cargo` does not wait on the cargo half.
- **It is no night.** Step 7 (the `nightly` record, and so the slow-case
  check, which reads it) and step 8 (the issue) are a whole night's alone,
  and no selection runs them: a record of some phases would read as a
  night in the series, the slow-case check and the timing page, and a
  reduced pass would close the issue a whole failed night opened. It files,
  comments on and closes nothing, whatever `--issue-title` says, and a
  checkout that cannot be made files nothing either.
- **Its summary line** is the night's, with `run=reduced  only=<phases>`
  after `stamp=` and only the selected phases' fields; the staleness check
  ("How to tell it ran") passes over it, so a reduced run never stands in
  for a night that did not happen. Its exit status is the first failing
  selected phase's, each failure a `failed:` line of its log.
- `--dry-run` with `--only` prints the selected phases and what a
  selection never runs.

### The HIP leg

`devtools/test.py nightly --preset hip`, fired by
`devtools/systemd/free-breakfast-nightly-hip@.timer` at 22:30 local time, four
hours before the CUDA leg, on a box with a HIP card. It is the CUDA leg's
steps 1, 2, 4, 7 and 8, with step 4's tier 4 alone:

- **Its own checkout**, `NIGHTLY_WORKTREE` with `-hip` after it
  (`.claude/worktrees/nightly-hip`), made and reset as step 1's: the two legs
  may overlap, and one must never reset the other's tree mid-run.
- **Tier 4 of every crate**, unskipped (no `FREE_BREAKFAST_FAST_TESTS`),
  under the HIP card's lock, each test binary under `devtools/case_runner.py`
  with its deadline and `--report-time` case times, `--no-fail-fast`, its
  counts per crate and the cases that did not run printed as the CUDA leg's.
  It skips no case.
- **Not run on it:** pytest, tiers 1 to 3, the cross-backend compile (the
  CUDA leg's step 5 compiles HIP), coverage and the timing page. None needs
  the HIP card, and each has its one home on the CUDA leg.
- **Its log** is `nightly-<stamp>-<rev>-hip.log`, and its summary line the
  CUDA leg's with `preset=hip`, less the fields of what it does not run
  (`pytest…=`, `cross-backend=`, `coverage…=`). Its record is a `nightly`
  record with `preset` `hip` and `backend` `hip`; the slow-case check runs
  over it, since the push gate's budget holds on both cards.
- **A failed HIP leg files** as a failed CUDA night does ("Failures open an
  issue"), under its own title, `Nightly fails on origin/main on the HIP
  card`, so a HIP pass never closes the CUDA leg's issue, nor the other way
  round.
- `test.py nightly --preset hip --dry-run` prints its plan.

### The generator reruns

A PySCF reference's test reruns its generator and holds the fresh file
to the committed one (the casscf, NEVPT2, RASSCF and dipole references
under `mcscf/gpu/tests/data/`). Their home is the nightly: the PySCF
cases' home is the box's virtualenv ("Gates"), and each costs seconds to
minutes alone. They stop the night only when they run unbounded, which
is what held the nights from 2026-12-10 for ten hours and more (#3900):
a generator's small matrices with every core's BLAS and OpenMP threads,
several of them at once under pytest's eight workers. One rerun, the
Hessian part's first case, takes 15 s at eight threads; unbounded alone
it did not finish in 300 s, and eight unbounded at once did not finish
in 340 s.

So each runs through `tests/pytest/rerun.py`, and none moves to the
weekly run or to a hand check:

- **One at a time.** The reruns of a pytest run take turns on a lock in
  the temporary directory, whatever the worker count.
- **Eight threads a pool**, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and
  `MKL_NUM_THREADS` alike: the generators' own (each module docstring's
  command), at which the committed files were written, and the count
  the times below are budgeted at. A rerun at another count agrees to
  threaded rounding only, which each test's bar covers by its analysis,
  not by the count: `test_casscf_hessian_reference.py`'s arrays once
  missed 1e-8 of each one's own largest at four threads (1.3e-8) and met
  it at eight (9.8e-9), and now each is held at 1e-8 of its root's
  Hessian's largest, its difference `relaxed_fd` through the Hessian,
  the bar its comment derives, met at one, four and eight (#3907). A
  generator carries up to three OpenBLAS copies (numpy's, scipy's and
  PySCF's), each its own pool, so a rerun keeps up to about fifteen
  cores busy (1,450% CPU measured).
- **A timeout of its own**, about three times the longer of its times
  below; past it the child is killed and the case fails, naming the
  command. The wait for the lock is not counted, nor in the case's own
  timeout (step 3, above): the runner stops that clock while it waits,
  and once it has the lock gives it at least the child's timeout and two
  minutes, so the child's is the one that fires.
- **One thread a pool in the workers.** Every pytest process runs with
  each of the runner's pools at one, however it is launched (CI's job,
  the nightly, a by-hand `-n 8`, no xdist): `pyproject.toml`'s addopts
  loads `devtools/pytest_plugins/worker_pools.py`, which sets them
  before any conftest or test module imports numpy or PySCF, and xdist's
  workers inherit them (#3916). A rerun's child sets its own eight. A
  plugin beside the one config, not a conftest under `tests/pytest/`,
  which stays config-free. A case that runs PySCF in its worker rather
  than in a rerun, as `test_rasci_reference.py`'s FCI cases do,
  otherwise takes every core a pool (70 threads on the box's 24 cores),
  and beside a rerun the two oversubscribe each other: on the night of
  2026-12-13 those cases took 107 to 167 s against under a second alone,
  and the CASSCF gradient's rerun, beside them, missed its 480 s, 186 s
  alone (#3910); under a by-hand `-n 8`, beside each other, 112 to
  173 s (#3916). The workers
  are the suite's parallelism: eight at one core and the one rerun's
  fifteen fit the box.

The reruns' times, one after the other through the runner at four
threads a pool (this box, 2026-12-13, load 4 to 17 beside other
sessions, `-p no:xdist`), and the timeouts set from them and from each
generator's own time alone at eight threads where it was longer (the
CASSCF Hessian's 237 s, the gradient's two generators' 155 s, the
dynamically weighted Hessian's 580 s, the frozen core's 135 s and the
RASSCF guard's 338 s, that one on a box at load 30):

| Test module | Generator (its part) | Seconds | Timeout |
|---|---|---|---|
| `test_dw_casscf_derivative_reference.py` | `dw_casscf_derivative_reference.py` | 881 | 2,700 |
| `test_dw_casscf_hessian_reference.py` | `dw_casscf_hessian_reference.py` | 513 | 1,800 |
| `test_casscf_dipole_derivative_reference.py` | `casscf_dipole_derivative_reference.py`, three cases | 472 | 1,500 |
| `test_casscf_hessian_reference.py` | `casscf_stretched_reference.py`, `--part hessian --part directional` | 225 | 750 |
| `test_casscf_gradient_reference.py` | `casscf_gradient_reference.py`, then `casscf_stretched_reference.py --part gradient` | 138 | 480 |
| `test_casscf_nac_reference.py` | `casscf_nac_reference.py` | 123 | 400 |
| `test_nevpt2_gradient_reference.py` | `nevpt2_gradient_reference.py`, the frozen core | 59 | 420 |
| `test_rasscf_reference.py` | `rasscf_reference.py --check-guard` | 38 | 1,050 |
| `test_nevpt2_reference.py`, two cases | `nevpt2_reference.py --only`, one case each | 13, 17 | 60 each |
| `test_qd_nevpt2_reference.py`, two cases | `qd_nevpt2_reference.py --only`, one case each | 15, 15 | 60 each |
| `test_casscf_dipole_relaxed_reference.py` | `casscf_dipole_derivative_reference.py --relaxed` | 9 | 60 |
| `test_sa_terms_one_root_reference.py` | `casscf_hessian_prototype.py --z-terms` | 5 | 60 |

Together 2,524 s at four threads a pool, 42 minutes, at 5.6 cores on
average (233 CPU-minutes); a timeout under a minute is a minute. All but the four NEVPT2 and
QD-NEVPT2 cases are `slow`, and all need the `tools` group, so CI skips
every one.

`tests/pytest/test_rerun.py` holds the runner to this, and fails a PySCF
test module that starts a process of its own. A generator regenerates
its committed file by its module docstring's command, by hand; the
rerun is that command into a scratch directory.

### How to tell it ran

A passing night makes no noise, and neither does a night that never ran: the
box off at 02:30, the combined devcontainer down, a broken unit (#1120's exited
127 in 6 ms). The signals, cheapest first:

- **The summary line**, the newest `test.py nightly` line in
  `<primary>/.slow-tier-reports/summary.log`.
- **The `metrics` record**, its `metrics=` commit on the box's local `metrics`
  branch ("Metrics" below).
- **systemd, on the host:** `systemctl --user list-timers "$unit.timer"` for
  the last and next fire, and
  `journalctl --user -u "$unit.service" --since yesterday` for what it did.
- **The `nightly` issue**, which is opened only by a night that ran and failed.

**The staleness check** (#1127, `devtools/nightly_stale.py`) reads the first of
these for you, for each leg apart: `--gate nightly` judges the CUDA leg's
lines and `--gate nightly-hip` the HIP leg's (`preset=hip`), so one leg's
passes never hide the other's stop. `devtools/doctor.sh` reports it under `nightly`, and
`test.py push` and `pr` print it as one `WARNING nightly:` (or
`WARNING nightly-hip:`) line at the end, and never fail on it; doctor
reports the HIP leg under `nightly-hip`. It warns when the newest timer night, any result, is older
than `NIGHTLY_STALE_HOURS` (36, `devtools/config.sh`), or is a FAIL, and says
"no nightly has run here" when there is none but the timer is installed. Lines
with `ref=`, or `run=reduced` (a reduced run, `--only`, and the C++ tree's
old reduced night), do not count. With no line
and no timer unit, a VM or another box not meant to run the nightly, it is a
note, not a warning; with no line where the timer cannot be asked (the
container), the note says it cannot be checked from there, never that there
is no timer. On the host, doctor also shows the timer's last and next
trigger, and the service's last result when it is not `success`; in the
container there is no systemd user manager, and it says so.

- **It reads the primary checkout's** `summary.log`, from any worktree, since
  that is where the nightly writes it. A worktree's own reports directory holds
  only its `pr` runs.
- **A night's time is its log's mtime**, the end of the run, where the log is
  still there, else its `stamp=` as local time. The host and the container keep
  different time zones, and the mtime means the same in both.

### Installing the timer (host only)

The timer is a systemd **user** unit on the **host**: the container has no
systemd user session. The service enters this checkout's **combined**
devcontainer with `devtools/devcontainer.sh --combined shell -c`, because the
toolchain lives there. It never starts or rebuilds the container: if it is not
running, `shell` refuses, naming `up`, and the night fails loudly. Both units
are templates whose instance is the primary checkout's path, so nothing in them
names a machine or a user. From the primary checkout, on the host:

```bash
systemctl --user link "$PWD/devtools/systemd/free-breakfast-nightly@.service"
systemctl --user link "$PWD/devtools/systemd/free-breakfast-nightly@.timer"
unit="free-breakfast-nightly@$(systemd-escape --path "$PWD")"
systemctl --user enable --now "$unit.timer"
loginctl enable-linger "$USER"     # run with nobody logged in
systemctl --user list-timers "$unit.timer"
```

- **The HIP leg**, on a box with a HIP card, is installed the same way from
  `free-breakfast-nightly-hip@.service` and `.timer`, its unit
  `free-breakfast-nightly-hip@$(systemd-escape --path "$PWD")`. A box with
  no HIP card installs only the CUDA leg's, and its doctor's `nightly-hip`
  line is a note.
- **A first run by hand**, to see it work before it runs unattended:
  `systemctl --user start "$unit.service"`, then
  `journalctl --user -u "$unit.service" -f`. That is a whole night. To
  see one phase work, or refresh the badges, run a reduced run inside the
  combined devcontainer instead, `devtools/test.py nightly --only
  coverage,timing` ("A reduced run"): no record, no issue, and the timer's
  next night is still the one the staleness check reads.
- **It fires at 02:30** local time (`OnCalendar`), the HIP leg at 22:30. A night missed while the box
  was off is not caught up at boot (`Persistent=false`).
- **The service runs a login shell** (`bash -l`), for the `PATH` that finds
  `npx`, the devcontainer CLI. `TimeoutStartSec=16h` is a backstop only.
- **Stopping the unit stops the CLI, not the run:** `devcontainer exec` is an
  attach, and the run carries on in the container.
- **After editing a unit**, `systemctl --user daemon-reload`. To remove it,
  `systemctl --user disable --now "$unit.timer"`.

### Failures open an issue

**Today (#986):** the nightly's last step, `devtools/nightly_issue.py`, run
through `gh`.

- **A failed night opens an issue** labelled `nightly`, titled
  `Nightly fails on origin/main`, and creates the label first where the
  repository has none. When an open `nightly` issue already has that exact
  title, the night **comments on it instead**, so a failure that persists
  stays one issue. Open issues are *listed*, not searched: GitHub's search
  index lags, and the next night must find this one's issue.
- **The body** carries the summary line, the commit, the host, the **metrics
  commit** (the record's, on the box's local `metrics` branch), the log's path,
  the phases that failed, the **failing cases** (the record's `fail` cases),
  and a **log excerpt**, the log's tail, where a phase says why it stopped.
  GitHub caps a body at 65,536 characters; the excerpt gives way first.
- **The next green night comments that it recovered, and closes the issue.**
  The failure after that opens a new one.
- **The HIP leg files under its own title**, `Nightly fails on origin/main
  on the HIP card`, with the same label and rules.
- **Only a night of `origin/main` files**, by default. A run of another rev
  files nothing unless given `--issue-title`, so a by-hand `--rev` run never
  writes to the repository by surprise. A checkout that cannot be made (the
  fetch, a bad rev) files from the outer half, since no inner half runs.
- **An issue that cannot be filed fails the night**, as `issue=FAILED` on the
  summary line, like a record that could not be written: `gh` missing,
  unauthenticated (it reads `GH_TOKEN`), or refused.

**A nightly failure is a blocker,** like any other test failure on main. It gets
fixed on main first, and any work it paused is rebased onto the fix.

## Metrics

**Today:** `devtools/metrics.py` (#982), the recorder;
`devtools/test.py nightly` (#985), which records every night as `nightly`;
and `devtools/test.py push` (#3611), which records each push gate whose
tier 4 ran and passed, or whose every crate the store answered (#3721), as
`push`.

The agents are measured apart, per milestone, from GitHub's record:
`devtools/agent_metrics.py <milestone>...`, its baseline in
`docs/measured/agents.md` (#4528); no gate reads it.

Every night appends one JSON record, on one line, to the orphan branch
`metrics`, and so does every push that ran tier 4 and passed or that the
store answered whole. The branch shares no history with `main`, never appears in a diff,
and is never merged. It is written through its own worktree by `test.py`,
never by hand. Records go into one file per month, `runs/YYYY-MM.jsonl`
(the month the run started), so no single file grows without bound. The
night's coverage table goes beside them, in `coverage/YYYY-MM.jsonl`, and
the weekly's kill matrices in `mutants/YYYY-MM.jsonl`, each its own schema
("Coverage" and "The mutant round", under "Redundancy").

- **The worktree** is `METRICS_WORKTREE` in `devtools/config.sh`,
  `.claude/worktrees/metrics` under the primary checkout, so every worktree
  records through the one copy. The first record makes it: on the local
  `metrics` branch, else one tracking `origin/metrics`, else a new orphan.
  `git worktree add` writes under the common git directory and into the new
  worktree, and never into `main`'s tree or index.
- **The branch is local to this box.** Nothing pushes it. What a night
  pushes is the README's coverage badge and its report, on a branch of
  their own ("Coverage", under "Redundancy"), and the timing page read
  from these records ("The timing page", below).
- **`host` is the machine, not the hostname** (`host_name` in `metrics.py`):
  `METRICS_HOST` in `devtools/config.sh` when set, else the board's vendor and
  name from `/sys/class/dmi/id` (`board_vendor`, `board_name`; else
  `sys_vendor`, `product_name`), else the hostname where there is no DMI. The
  hostname inside the devcontainer is the container's id, which changes at
  every `rebuild` (#982's first record carries one), and `/etc/machine-id`
  there is the image's. DMI is world-readable in the container and reads the
  same as on the host, so every record from this box carries one name, through
  rebuilds and from either side, with nothing passed in. Two machines with the
  same board would share it, which is why `METRICS_HOST` exists; set it on a
  cloud VM, whose DMI names only its instance type.
- **A record is committed with `git commit-tree` and `git update-ref`**, not
  `git commit`: the hooks in the common git directory are `main`'s
  pre-commit hooks, which have no config on a data branch. Two runs
  appending at once are serialised by `metrics.lock` in the common git
  directory.
- **Where the cases come from:** pytest writes `--junitxml`
  (`junit_family=xunit1`, which carries each case's file) into
  `<log>.results/` beside the night's log, and the cargo half reads its cases
  from each `cargo test`'s own output. With one test thread libtest prints
  a case's name before it runs, and output it does not capture (a step's
  log lines, a child process's) lands between the name and the outcome,
  which then starts a later line of its own; that outcome is the case's,
  so every case a binary's result line counts is a case of the record
  (#4076), and the deadline's runner reads it the same way.
- **Where the times and peaks come from** (#2293): the nightly's two
  `cargo test` runs run each test binary under `devtools/case_runner.py`,
  cargo's runner (`CARGO_TARGET_<triple>_RUNNER`). It passes a cargo test
  target `-Z unstable-options --report-time` with `RUSTC_BOOTSTRAP=1` in
  that process's environment alone, so the stable toolchain's libtest
  prints each case's wall time beside its outcome; in cargo's own
  environment the variable would rerun proc-macro2's build script and
  rebuild the workspace. It reaps each process with `wait4`, whose
  rusage is the peak resident set of the process and of every child it
  reaped, and writes one line per process to `<log>.results/rss.jsonl`.
  Each card's memory is sampled through the vendor tool (`nvidia-smi`, or
  `rocm-smi`), as the record's `gpu` is read, once a second while tier
  4's tests run under the card lock: a peak shorter than that can fall
  between two samples, and the reading is the card's whole use, which
  on the held card is the tests' and the display's.

- **A push record** is the push gate's own point in the series (#3611):
  one per push whose tier 4 ran and passed, of the pushed range's head
  (`PRE_COMMIT_TO_REF`) on the box that pushed, written through the same
  `METRICS_WORKTREE` from any worktree. A push whose every selected crate
  the store answered ("Gates") leaves one too (#3721): `build` `null`, and
  a `tier4` that ran no crate, `crates` and `binaries` empty and `seconds`
  `0`, with the answered crates in `cached`. A push that runs nothing (no
  workspace path, or no affected crate that links), fails, or is run by
  hand (`test.py push` outside `git push`) leaves none. It carries tier 4's
  build and test run, `build` and `tier4`, and no `cases`: the gate does
  not pass `--report-time`, and per-case times are the nightly's. Built by
  one function, `push_record` in `devtools/test.py`, so anything else
  that reports a gate's verdict reads the same fields.
- **A record never stands in a gate's way.** One that cannot be built or
  written is a log line (`push: metrics: not recorded: …`); the gate's
  verdict and its exit status are what they were. Recording takes under
  a second, and the gate's line prints how long.
- **Only `nightly` records are read back.** The slow-case check
  (`test.py slow-cases`, and the night's own) reads the host's latest
  `nightly` record of one leg (`--preset`, the CUDA leg's `default` unless
  given `hip`), and `devtools/nightly_stale.py` reads the nightly's
  summary line, not the branch: a push record changes neither.
- **Where the build comes from** (#3611): tier 4 builds its test binaries
  (`cargo test --no-run`) before it takes the card, recorded
  (`--message-format=json-render-diagnostics`) and with `--timings`. Each
  compiler-artifact message says whether its unit was fresh; a package
  with any unit rebuilt is `compiled`, else `fresh`. `--timings` writes an
  HTML report whose unit data gives each compiled crate's seconds; the
  gate reads it and removes the per-build copy, keeping
  `cargo-timing.html`, the newest. Neither flag changes a fingerprint, so
  the test run that follows builds nothing.

A record, schema version 4 (#3721; schema 3, #3611, has no
`tier4.cached`, and a push the store answered whole left no record; schema
2, #2293, has no `tier4`, a `null` `build` and no `push` kind; schema 1
also has no `peak_rss` or `peak_device` and no cargo case's time):

| Field | Meaning |
| --- | --- |
| `schema` | `4` |
| `kind` | `nightly` or `push`. The series also holds the C++ tree's `weekly` (its clean-build night) and `manual` (`test.py pr --record`) records |
| `started`, `finished` | UTC, ISO 8601 |
| `host` | the machine (`METRICS_HOST`, else its board from DMI); comparisons only ever use one host's records |
| `commit` | the full SHA that was tested; a push's, the pushed range's head |
| `backend`, `preset` | as the gate printed them |
| `gpu` | `name`, `driver` (version), `vram_mib`; `null` where the vendor tool cannot say |
| `toolchain` | `clang`, `cmake`, and `nvcc` or `hipcc`: versions, the compilers' read from `build-<backend>`'s own configure |
| `build` | tier 4's build: `mode` (`clean` when cargo reported no unit fresh, else `incremental`; a push's is incremental, and so is the nightly's, whose checkout keeps its build directories warm), `wrapper` (the `RUSTC_WRAPPER` the crates compiled through, `sccache`, or `null` for none: a cached compile's seconds are not an uncached one's), `cmake_seconds` (the CMake project's build), `cargo_seconds` (`cargo test --no-run`), `compiled` and `fresh` (packages, from cargo's compiler-artifact messages), `crates` (each compiled crate's seconds, the sum of its units' durations in `--timings`' report; `{}` when nothing compiled, `null` when the report could not be read); `null` where tier 4 did not build. Schema 2's is `null`; the C++ tree's records carried its build here: `mode`, `launcher`, `jobs`, `seconds`, and a clean build's per-file `files` |
| `tier4` | tier 4's test run: `crates` (the crates it ran), `path` (the first path that selected them, as the gate's line names it; `null` for every crate's, the nightly's), `seconds` (the test run's, under the card lock, the budget's clock), `binaries` (each test binary that printed libtest's result line: `binary` as `cases` names it, `package`, a doc-test's its crate, `cases` it ran, passed or failed, and `seconds`, libtest's `finished in`), `skipped` (every case that did not run, `<binary>: <case> -- <reason>` as the gate printed it), `cached` (each crate the push gate's store answered instead of a run, "Gates": `crate`, and the `commit`, `date`, `passed` and `ignored` of the stored pass; empty when the store answered none, and always the nightly's); `null` where tier 4's tests did not run and the store answered no crate |
| `cases` | per test case (a push record's is empty): `name` (the pytest node id, or for a cargo case its binary's package and source and the libtest path, `fb-core-arena tests/plan.rs::case`), `binary` (`pytest`, or `cargo <package> <source>`, a doc-test's `cargo <crate> doc-tests`, or the nightly's other-backend compile's `devtools/cross-backend-check.sh`, named `devtools/cross-backend-check.sh::<backend>`), `status` (`pass`, `fail`, `skip`; a cargo case reported ignored is `skip`), `seconds` (a cargo case's is libtest's `--report-time`, its wall time in its binary; `null` for a doc-test and a skipped case, which libtest does not time). From pytest's JUnit XML and the nightly's cargo tests (libtest's output, each binary's package from the compiler-artifact messages of `--message-format=json-render-diagnostics`). The C++ tree's records also carry its gtest cases, with their `slow` |
| `peak_rss` | the largest peak resident set of any cargo test process, with what it spawned and reaped: `mib`, and `binary`, the test binary (its executable's name less cargo's hash, or `doc-tests`); `null` when the runner measured none |
| `peak_device` | per card of the backend, by vendor index: `index`, `name`, `peak_mib` (the most memory in use on the card in any sample while tier 4's tests ran), `total_mib`; `null` when no sample read a card |
| `result` | `pass` or `fail` |

A memory creep shows as a rise in `peak_rss` or a card's `peak_mib`
across one host's nights.

**Only this box's records form a timing series.** Times from different
hardware are not comparable, so every record carries its host, and anything
that reads the series filters on it.

Recording the toolchain and the driver means a step in a series is either a
code change or a recorded environment change, never a mystery.

### The timing page

**Where test and build time goes, and which commits moved it** (#3612),
at `https://whatdiraciscooking.github.io/FreeBreakfast/timing/`. It is
read from this host's `nightly` and `push` records on `metrics` alone
(`metrics.py`'s `timing_records`; schema 2 and up, the ones with times),
says which host, and is rendered by `timing_pages` in the coverage
report's style (dark by default, the same theme toggle), opening on tiles
of the night's totals and the slowest tier-4 selection against the budget.
That selection is also the README's `push gate` badge, `timing/badge.json`
(`timing_badge`, a shields.io endpoint like coverage's): its seconds of
the 300 s, red over it and yellow over 75%. The two reports' indexes link
each other:

- **Now:** the newest nightly's cargo cases per crate: its gate-set
  seconds (the cases the "Slow cases" list does not name, which the gates
  run with `FREE_BREAKFAST_FAST_TESTS` set), its unskipped seconds, its
  binaries and cases counted, and its build seconds (`build.crates` of the
  newest record with them, of the nightly's preset where one has), each
  column's total the sum of the record's cases. Each crate opens to its
  binaries and each binary to its cases, slowest first. A table sets the
  gate-set seconds of each crate that links, with every dependent that
  links (tier 4's selection for a change to it), against the push gate's
  300 s, each a bar with a tick at the budget, slowest first. pytest's
  cases are not on it.
- **Over time:** one point a night, of the newest nightly's preset: the
  gate set's total and the build's on one chart, and each crate's as a
  small one, all inline SVG, with no script or service of anyone else's.
- **What moved it:** for each two consecutive records of one kind and
  one preset, every binary and case whose time changed by more than both
  20% and 1 s (`timing_moves`), new and removed ones (a binary that came
  or went whole is one line, so a rename is one pair of lines), the
  driver and toolchain versions that changed, and the commit range
  between the two, linked, with its `git log`. A nightly's time is every
  case's; a push's is its binaries', compared over the crates both pushes
  ran, and a push the store answered whole, which ran none, is passed
  over. A pair whose total moved while no binary's share of it did is
  marked load, not change: a loaded box moves every binary together.
  The twelve newest pairs are open and the rest folded (`MOVES_SHOWN`),
  and each shows its eight biggest moves and folds the rest
  (`MOVE_ROWS`).

The nightly's last step (or a reduced run's `timing` phase, "A reduced
run") renders it into `<log>.timing/`, pushes it with
`publish_pages` under `timing/` on `badges`, carrying the badge and the
coverage report over so the branch stays one commit, and dispatches
`docs.yml`, which copies it into the site's `/timing/` and links it from
the API index. `devtools/test.py timing` renders it by hand into
`<report>/timing/` and publishes nothing. **It gates nothing:** a render,
push or dispatch that fails is a log line and the night goes on, and the
push gate's budget warning and the slow-case check stay the enforcement.

## Running on a card: the process model

`cargo test` runs a binary's cases on parallel threads by default. That is
right for tier 3 and wrong for tier 4: several GPU cases in one process would
share the card, and the C++ tree measured what sharing costs. The CASSCF case
takes 2.3 s alone and 158 s beside the exchange suite, and two runs on one
card OOMed it. So:

- **Each crate's tier 4 is one test binary, run with one test thread.** The
  cases run serially, in one process, on one card that the run holds whole.
  That is the C++ gates' model since PR #499: one gtest process per GPU
  binary, because a process per case paid the device's context init on every
  case, and that was most of the batch's wall clock. So a by-hand run
  passes `--test-threads=1` as the gates do; without it a binary's cases
  share the card. A case that reads this process's device memory twice and
  takes nothing else of its process to have allocated in between does not
  rest on the flag: its binary's device cases each hold
  `steps/tests/common/mod.rs::hold_the_card`, one at a time, so it passes on
  libtest's parallel threads too (#1988, #2341). No case reads the card's
  free memory twice: other processes move it, and no lock of the
  process keeps them off the card.
- **A crate's cases are modules of a few binaries, not a binary a
  file.** Every binary is a process, which pays the device's context
  start, and a link of the whole workspace and its GPU libraries, which
  no cache keeps. So a crate with many test files keeps them as modules
  of one binary that is a directory, `tests/device/main.rs` with one
  `mod` line a file, and its host cases the same in `tests/host/`; a
  case keeps its file as its module path (`hessian_device::case`). Only
  what must be a process of its own is kept apart: a case that counts the
  process's threads (`harness = false`, or against a baseline), one that
  reads the process's device memory across whole runs, a binary whose
  static caches would OOM beside another's (#1248), and a sanitizer's
  planted self-check, built only under its feature. A child re-run passes
  its case's whole path. `doc_check/tests/test_binaries.rs` lists each held
  crate's binaries and why each is apart, so a new top-level file under
  its `tests/` fails; `fb-steps`, `fb-mcscf`, `fb-integrals`,
  `fb-integrals-sys`, `fb-integrals-host` (link-free, its one binary
  `tests/host/`) and `fb-recipes` are held.
- **Threads within a case are the case's own.** A tier-4 test's plan
  starts its executor and host pool itself, and they are joined when the
  plan drops
  ([`programming_model.md`](programming_model.md), "CPU workers"), so a case
  leaks no thread into the next. The harness never runs two cases
  concurrently on a device.
- **`cargo-nextest`, if adopted, is used for its timeouts, not for its
  process-per-test default.** The skip list needs no nextest
  ("Selecting GPU tiers in cargo"), and the image does not carry it. Its per-test timeout is the stall
  watchdog, and a timed-out case is named, as the `[gpu] hung in <case>` line
  does today. Its retries stay off: a case that passes on the second try is
  a flaky case, and a flaky case is a blocker with an issue filed at once,
  which is the tree's rule for every test failure.
- **A failure reproduces alone, in one command.** Every failure prints what
  recreates it: the seed, the shapes, the step and the GPU. The output
  names the one command that runs that case by itself. A failure that needs
  the whole batch to reproduce is a shared-state bug, and the one cache per
  process ("Levels") is the only shared state a binary may hold.

## Selecting GPU tiers in cargo

**A device case says so once, on the case:
`#[ignore = "tier 4: needs a GPU"]`.** That is libtest's own skip with a
reason, so no runner, feature or harness is needed to see it:

- **A plain `cargo test` never runs a device case**, and lists each one as
  `ignored, tier 4: needs a GPU`, counted as ignored, never as passed. With
  a card, `cargo test --workspace -- --include-ignored` runs them all, and
  `cargo test -p <crate> -- --ignored` a crate's device cases alone, each
  with `--test-threads=1` ("Running on a card: the process model").
- **`#[ignore]` means "needs a device" and nothing else** in this
  workspace, so `--include-ignored` runs exactly the device cases beside the
  rest. A case that needs a second device says
  `#[ignore = "tier 5: needs two GPUs"]` instead, and its name starts
  `tier5_`, the name the gates skip it by (below). A doc block that is not a test is fenced `text`, not `ignore`, and a
  slow case uses the switch of "Slow cases", below. The one other ignore
  is `#[cfg_attr(miri, ignore = "miri: …")]`, a case the weekly's Miri
  leg cannot run, with why ("Sanitizers", below): it ignores the case
  under Miri alone, which no gate runs.
- **The gate decides whether a device is there, not each case.** Tier 4
  (`devtools/test.py push`, and `pr` by hand) builds the libraries
  ([`build.md`](build.md), "Build and test") for the backend of the
  card it holds, then, under that card's lock, asks wwr
  itself (`wwr_get_device_count`, in a child process) whether it sees a
  device. Only then does it pass `--include-ignored`. Either way it prints
  one list of every case that did not run, each with its binary and
  reason, after the counts; with the card the list is `none`.
- **A device case run with no device fails loudly.** Its first create
  aborts ([`diagnostics.md`](diagnostics.md), "Allocation is a
  planning-time error"), so a by-hand `--include-ignored` on a device-less
  machine is a crash, never a pass.
- **A case that re-runs its own binary as a child** (an abort case)
  passes `--include-ignored` to the child, whose case is ignored too, and
  checks the child's stdout says `running 1 test`: a name that matches
  nothing, after a rename, runs no test and exits 0.

The tier 4 the gates run is every test, device cases included, of the
crates the diff affects that link the library (a member whose default
graph declares no `links` has no device case to run, and its tests ran in
tier 3): each changed file's crate and its reverse dependents through any
edge, read from `cargo metadata`, in debug and on one test thread. The
hand-written path rules of "Selection" below are in `devtools/test.py`:
a module's `kernels/` affect the crate beside them that links them
(`<module>/sys/`, or `<module>/gpu/` for `fb-recipes`, `fb-mp2`, `fb-cc`,
`fb-ci` and `fb-core-gpu`, which have no `-sys` crate) and so that crate's reverse dependents, `docs/` and
`README.md` only `fb-doc-check`, `examples/` only `fb-steps`
(whose tests run them through the binary), and any other file outside
every crate the whole workspace (`clippy.toml` and `Cargo.toml` among
them). `pr --all`
runs every crate's tier 4.

Tier 4 runs no clippy and no rustdoc: CI's `cargo-lint` and `link-free`
lint and document every member, the crates that link included, under
`FB_RUST_DOC_ONLY=1`, which needs no card and no library ("Gates",
above).

**Tier 5 needs a second device, and extends the same rule.** Its case
says `#[ignore = "tier 5: needs two GPUs"]` on a function named
`tier5_...`, and `fb-doc-check` holds the pair both ways. The probe's count
decides it: with two devices or more, `--include-ignored` runs it beside
the device cases; with one, tier 4 adds `--skip tier5_`, and a second,
build-free `cargo test -- --list --ignored tier5_` names the cases that
filter left out, each listed in the skip list as `tier 5: needs two GPUs,
one visible`; with none, it is ignored with its reason like every device
case. So a one-card machine skips it visibly and never fails it. The
weekly tier-5 run on a multi-GPU VM is not built ("What runs when").

## Slow cases

**A slow case reads `FREE_BREAKFAST_FAST_TESTS`, the C++ half's switch,
and returns at once when it is set** (non-empty and not starting with
`0`, as `FBF_SKIP_IF_FAST_TESTS()` reads it). The gates set it for both
cargo test runs, tier 3 and tier 4, whatever the caller's shell exported,
and say so on a `slow cases skipped` line beside each one's counts. Unset,
a case runs in full, so what runs the slow cases is any `cargo test` without
the switch: `cargo test -p <crate>` by hand, the nightly's cargo half
("What runs when") and `test.py coverage` ("Coverage"), each of which
clears it and says so on a `slow cases run` line. It is the C++ rule's case, past about 1.5 s
outside its family's representative, and it carries the reason in the
case. A case reads the switch through a function named `fast_tests`, and
the list below names every case that calls it and nothing else, each
item's case its first name after the crate, which `fb-doc-check`'s
`doc_lists.rs` holds both ways:

- `fb-stamps`' `baked_matches_computed_through_argon` (`tests/baked_stamps.rs`),
  every element through argon of every set `fb_io::sad` compiles in
  against the atomic SCF;
  `baked_matches_computed_for_hco` is its fast representative.
- `fb-stamps`' `every_committed_set_is_the_generator_at_its_defaults`
  (`src/accd/tests.rs`), every element of the nine committed acCD sets
  against the generator at its defaults, function for function;
  `contraction_matches_the_scaled_reference` is its fast representative.
- `fb-scf`'s `gly5s_kept_exchange_is_the_stores_product_within_its_screening`
  (`tests/cphf_device.rs`), the kept exchange at τ = 1e-4 on gly5's
  committed orbitals and Pipek-Mezey localization against the MO store's
  exact product, its bar from every pair's block (#4501), some 35 s;
  `waters_inner_outer_solve_is_the_store_solves` there, the kept exchange
  inside the inner-outer CPHF on the skew water, is its fast
  representative.
- `fb-mcscf`'s `the_cc_pvdz_cases_reach_pyscfs_df_casscf`
  (`tests/device/solve_device.rs`), the CASSCF loop on `casscf_df.json`'s six
  cc-pVDZ cases in turn, each to PySCF's DF-CASSCF;
  `h2o_631g_reaches_pyscfs_df_casscf` is its fast representative.
- `fb-mcscf`'s `h2co_dynamic_weights_reach_the_reference`
  (`tests/device/dw_solve_device.rs`), the dynamically weighted loop on H₂CO at
  β = 3 and 10 Eh⁻¹ in turn, each to `dw_casscf.json`;
  `an_open_shell_triplet_under_dynamic_weights_reaches_the_reference`,
  the same loop on a triplet, is its fast representative (#4250).
- `fb-steps`' `dynamic_weights_keep_each_roots_solve_and_the_weight_terms`
  (`tests/device/qd_nevpt2_gradient_device.rs`), the skew H₂CO SA-3's QD
  gradient at β = 3, what `nevpt2_response` keeps of its dynamic weights
  against the identities that built it; `fb-mcscf`'s
  `q_and_u_each_sum_to_zero_at_beta_3_pc`
  (`tests/device/nevpt2_qd_lagrangian_dynamic_device.rs`), the dynamic
  weights' QD Lagrangian both the gradient and the coupling take, is its
  fast representative (#4250).
- `fb-steps`' `the_triplet_from_the_rohf_matches_pyscfs_df_casscf`
  (`tests/device/casscf_gradient_device.rs`), `[casscf]` with `[gradient]` from
  the DF-ROHF of CH₂'s triplet in cc-pVDZ, the chain to the CASSCF's
  gradient against PySCF's `df.grad.casscf`;
  `h2o_gradient_matches_pyscfs_df_casscf` there is its fast
  representative.
- `fb-steps`' `the_stretched_water_root_matches_the_fixture`
  (`tests/device/casscf_gradient_device.rs`), `[casscf]` with `[gradient] root =
  1` over three roots at (0.5, 0.3, 0.2) in 6-31G, started from
  `casscf_stretched.json`'s orbitals and CI, against its exact gradient;
  `formaldehyde_sa2_roots_match_pyscfs_sacasscf` there is its fast
  representative.
- `fb-mcscf`'s `skew_formaldehyde_upper_pair_matches_pyscfs`
  (`tests/device/nac_device.rs`), the pair (1, 2) of the skew H₂CO SA-3
  from this tree's DF-RHF against PySCF's coupling; `fb-steps`'
  `skew_formaldehyde_coupling_matches_pyscfs_and_is_antisymmetric`
  (`tests/device/casscf_nac_device.rs`), the same SA-3's coupling through
  the chain, is its fast representative (#4103).
- `fb-mcscf`'s `unequal_weights_match_the_overlap_difference`
  (`tests/device/nac_device.rs`), three pairs of the skew H₂CO SA-3 at
  (0.5, 0.3, 0.2) from `casscf_nac.json`'s orbitals against its overlap
  difference; `fb-steps`'
  `skew_formaldehyde_coupling_matches_pyscfs_and_is_antisymmetric`
  (`tests/device/casscf_nac_device.rs`) is its fast representative
  (#4103).
- `fb-steps`' `skew_formaldehyde_at_beta_3_matches_the_difference`
  (`tests/device/casscf_dw_gradient_device.rs`), `[casscf] dynamic_weights_beta
  = 3` with `[gradient]` over the skew H₂CO's two roots, each root a run
  from `dw_casscf_derivatives.json`'s orbitals and CI, against its outer
  loop's difference; `fb-mcscf`'s
  `stretched_water_dynamic_weights_correction`
  (`tests/device/dynamic_response_device.rs`), the dynamic weights'
  correction both the gradient and the coupling take, is its fast
  representative (#4250).
- `fb-steps`' `skew_formaldehyde_at_beta_10_matches_the_difference_and_u_matters`
  (`tests/device/casscf_dw_gradient_device.rs`), the same at β = 10, beside each
  root's u = 0 control; `stretched_water_dynamic_weights_correction` is
  its fast representative.
- `fb-steps`' `the_nevpt2_hessians_steps_round_trip_through_their_files`
  (`tests/device/nevpt2_hessian_device.rs`), the round trips of
  `nevpt2_hessian_response`, `nevpt2_hessian_skeleton` and
  `hessian` on `h2co_skew_sto3g`, six chains;
  `the_sc_hessian_of_skew_formaldehyde_in_turned_coordinates_matches_the_reference`
  there is its fast representative.
- `fb-steps`' `the_sc_hessian_of_skew_formaldehyde_matches_the_reference`
  (`tests/device/nevpt2_hessian_device.rs`), the SC-NEVPT2 Hessian's
  chain on `h2co_skew_sto3g` in Cartesians, one chain;
  `the_sc_hessian_of_skew_formaldehyde_in_turned_coordinates_matches_the_reference`,
  the same in coordinates turned a quarter per atom, is its fast
  representative.
- `fb-steps`' `term_p_is_the_second_difference_of_the_eigenvalue_less_e_at_fixed_w`
  (`tests/device/qd_nevpt2_term_p_device.rs`), QD state 0's term (ii) on
  `h2co_skew_ccpvdz_sa3` against the committed displaced-geometry
  difference of H_eff (#4039), one run over the loaded SCF and CASSCF,
  which plans the state's
  `nevpt2_hessian_response` too (#4123): each chain of a QD state's
  `[hessian]` on formaldehyde runs a cc-pVDZ state average's CP solve and
  the QD product, about 80 s on the gfx1200 in debug;
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` there, a
  6-31G H4's in 25 s on the RTX 3080 in debug, is every QD case's fast
  representative (#4124).
- `fb-steps`' `dynamic_term_p_is_the_second_difference_of_the_eigenvalue_less_e_at_fixed_w`
  (`tests/device/qd_nevpt2_dw_term_p_device.rs`), QD state 0's term (ii)
  on `h2co_skew_ccpvdz_sa3_dw` at β = 3 against the committed
  displaced-geometry difference of H_eff (#4230), one chain to
  `nevpt2_eigenvector_response` planned by hand, past its dry budgets of
  the whole Hessian under SC and PC, which the gate runs;
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `h2co_skew_sa3_couplings_are_the_differences_and_the_files_round_trip`
  (`tests/device/qd_nevpt2_eigenvector_device.rs`), QD state 0's every
  coupling h_PQ on `h2co_skew_ccpvdz_sa3` against the carried
  differences and the step's files read back, two runs over the
  loaded SCF and CASSCF, each planning
  the state's `nevpt2_hessian_response` (#4123), about 80 s each on the
  gfx1200 in debug;
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `the_first_qd_states_hessian_of_skew_formaldehyde_matches_the_reference`
  (`tests/device/nevpt2_hessian_device.rs`), QD state 0's SC-QD Hessian
  on `h2co_skew_ccpvdz_sa3` from the config in quarter-turned
  coordinates against its golden's recorded bar, every
  `nevpt2_hessian_response` part symmetric to 1e-9 of its largest
  (#3368), one chain, 83 s on the RTX 3080 in debug;
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `the_second_qd_states_hessian_of_skew_formaldehyde_matches_the_reference`
  (`tests/device/nevpt2_hessian_device.rs`), the same of QD state 1 in
  Cartesians, one chain, 83 s on the RTX 3080 in debug;
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `the_third_qd_states_hessian_of_skew_formaldehyde_matches_the_reference`
  (`tests/device/nevpt2_hessian_device.rs`), the same of QD state 2 in
  Cartesians, one chain, 79 s on the RTX 3080 in debug;
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `every_qd_states_hessian_of_skew_formaldehyde_at_unequal_weights_matches_the_reference`
  (`tests/device/nevpt2_hessian_device.rs`), every QD state's SC-QD
  Hessian on `h2co_skew_ccpvdz_sa3_w424` (0.4/0.2/0.4) from the config
  against its golden's recorded bar (#4124), three chains, 242 s on
  the RTX 3080 in debug;
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `the_qd_hessian_of_h4_matches_the_reference_at_state_one`
  (`tests/device/nevpt2_hessian_device.rs`), QD state 1's SC-QD Hessian
  on `h4_631g_sa2` against its golden's recorded bar (#4124), one chain,
  25 s on the RTX 3080 in debug;
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `the_coupled_qd_state_zero_of_h2nb_matches_its_ladder`
  (`tests/device/nevpt2_hessian_device.rs`), QD state 0's SC-QD Hessian
  on `h2nb_sto3g_sa2` (C2v, its symmetry-adapted coordinates) against
  `h2nb_sto3g_sa2_hessian`'s laddered block at twice its bar, no element
  across irreps and no pair refused (#4153), one chain, 33 s on the
  gfx1200 in debug;
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `sc_qd_refuses_a_degenerate_inactive_pair_naming_it`
  (`tests/device/nevpt2_hessian_device.rs`), QD state 1's SC-QD Hessian
  on `nh3_c3v_631g_sa2_degenerate`'s C3v geometry refused `Numerical` by
  `nevpt2_response`'s z^c for a virtual e pair under 1e-6 Eh with |A_pq|
  past 1e-8, the pair named (#4182), one chain to `nevpt2_response`,
  3.7 s on the RTX 3080 in debug;
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_one`
  (`tests/device/nevpt2_hessian_device.rs`), QD state 1's PC-QD Hessian
  on `h4_631g_sa2` against its golden's recorded PC bar (#3370), one
  chain, 22 s on the gfx1200 in debug;
  `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its
  fast representative.
- `fb-steps`' `the_pc_qd_hessians_of_skew_formaldehyde_match_the_reference`
  (`tests/device/nevpt2_hessian_device.rs`), QD states 1 and 2's PC-QD
  Hessians on `h2co_skew_ccpvdz_sa3` against their golden's recorded PC
  bars (#3370), two chains, 193 s on the gfx1200 in debug;
  `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its
  fast representative.
- `fb-steps`' `the_pc_qd_hessian_of_skew_formaldehyde_at_unequal_weights_matches_the_reference`
  (`tests/device/nevpt2_hessian_device.rs`), QD state 1's PC-QD Hessian
  on `h2co_skew_ccpvdz_sa3_weighted` (0.4/0.4/0.2) against its golden's
  recorded PC bar, its asymmetry under 1e-9 of max ∣H∣ (#4218), one
  chain, 97 s on the gfx1200 in debug;
  `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its
  fast representative.
- `fb-steps`' `the_pc_qd_hessian_of_c3v_ammonia_takes_its_degenerate_pairs`
  (`tests/device/nevpt2_hessian_device.rs`), QD state 1's PC-QD Hessian
  on `qd_nh3_c3v_631g_sa2`, its two exactly degenerate virtual e pairs
  taken, against its ladder's bar (#4215), one chain, 84 s on the gfx1200
  in debug;
  `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its
  fast representative.
- `fb-steps`' `the_pc_qd_hessian_of_near_c3v_ammonia_takes_its_near_degenerate_pairs`
  (`tests/device/nevpt2_hessian_device.rs`), the same on
  `qd_nh3_near_631g_sa2`, its pairs near-degenerate (#4215), one chain,
  82 s on the gfx1200 in debug;
  `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its
  fast representative.
- `fb-steps`' `the_pc_qd_hessian_takes_a_degenerate_cluster_whole`
  (`tests/device/nevpt2_hessian_device.rs`), QD state 1's PC-QD Hessian
  on `ne3_h2_d3h_sto3g_sa2`, its neon shells' clusters taken as recorded
  (#4215), one chain, 95 s on the gfx1200 in debug;
  `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its
  fast representative.
- `fb-steps`' `a_pc_qd_ket_kept_under_1e_10_is_refused`
  (`tests/device/nevpt2_hessian_device.rs`), `h2co_c2v_sto3g` over two
  roots under PC-QD refused for a ket kept under 1e-10 (#3370), one chain
  to the product, 8 s on the gfx1200 in debug;
  `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its
  fast representative.
- `fb-steps`' `the_coupled_qd_state_one_of_h2nb_is_refused_on_root_ones_si`
  (`tests/device/nevpt2_hessian_device.rs`), QD state 1's SC-QD Hessian
  on `h2nb_sto3g_sa2` refused by SC's conditioning rule on root 1's Si
  after the product (#4185), one chain, 34 s on the gfx1200 in debug;
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `the_coupled_pc_qd_states_of_h2nb_refuse_the_expected_blocks`
  (`tests/device/nevpt2_hessian_device.rs`), `h2nb_sto3g_sa2`'s two
  coupled states under PC-QD in its golden's coordinates, each refused on
  exactly #953's blocks, ket 1's Sijr one a pair (#4216), two chains to
  the product, each chunk taken again a direction at a time and in pairs,
  88 s on the gfx1200 in debug;
  `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its
  fast representative.
- `fb-steps`' `the_coupled_pc_qd_states_of_h2nb_match_off_the_refused_coordinates`
  (`tests/device/nevpt2_hessian_device.rs`), `h2nb_sto3g_sa2`'s two
  coupled states under PC-QD in the ten of its golden's coordinates off
  #953's refused blocks, a subset of `[hessian] coordinates` (#4217), two
  chains, 40 s on the RTX 3080 in debug;
  `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its
  fast representative.
- `fb-steps`' `the_coupled_pc_qd_state_zero_of_h2nb_matches_along_the_a1_vibrations`
  (`tests/device/nevpt2_hessian_device.rs`), the same case's state 0 in
  its three A1 vibrations alone (#4217), one chain, 9 s on the RTX 3080
  in debug;
  `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its
  fast representative.
- `fb-steps`' `a_pc_qd_hessian_at_the_default_floor_is_floor_zeros_where_nothing_is_dropped`
  (`tests/device/nevpt2_pc_qd_floor_device.rs`), QD state 0's PC-QD
  Hessian on `h4_631g_sa2` at the default `pc_floor`, 1e-10, against its
  run at `pc_floor = 0`, where the floor drops nothing (#4214), two
  chains, 39 s on the gfx1200 in debug;
  `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its
  fast representative.
- `fb-steps`' `a_schur_lift_within_a_millibohr_is_refused_naming_each_coordinate`
  (`tests/device/nevpt2_hessian_device.rs`), the one-root PC Hessian on
  `hcn_sto3g`'s geometry at CAS(6,6) and `pc_floor = 0` refused for
  Sir's Schur lift within 1e-3 bohr on every x and y coordinate and no z
  (#4081), one chain to the product, 35 s on the gfx1200 in debug;
  `the_pc_hessian_of_cs_ammonia_matches_the_reference` is its fast
  representative.
- `fb-steps`' `the_sc_hessian_of_cs_ammonia_refuses_its_a2_block`
  (`tests/device/nevpt2_sc_nh3_refusal_device.rs`), the one-root SC
  Hessian of `nh3_cs_sto3g` from the config in its golden's
  symmetry-adapted coordinates refused `Numerical` on exactly the
  A″ × A″ off-diagonal block's ten pairs, the golden's failing pairs
  among them (#4049), one chain to the product, 25 s on the RTX 3080 in
  debug;
  `the_sc_hessian_of_skew_formaldehyde_in_turned_coordinates_matches_the_reference`
  is its fast representative.
- `fb-steps`' `overlap_example` (`tests/device/examples.rs`),
  `overlap.toml`, water's S against the same record through the binary
  (#4250); `recorded_device.rs`'
  `waters_s_h_and_metric_match_the_old_paths` is its fast representative.
- `fb-steps`' `guess_example` (`tests/device/examples.rs`), `guess.toml`,
  the SAD density and its load through the binary (#4250);
  `guess_device.rs`' `waters_loaded_guess_gives_the_same_energy` is its
  fast representative.
- `fb-steps`' `mixed_example` (`tests/device/examples.rs`), `mixed.toml`,
  the mixed-precision loop through the binary (#4250); `chain_device.rs`'
  `the_mixed_loop_gives_the_fp64_loops_energy` is its fast representative.
- `fb-steps`' `resources_example` (`tests/device/examples.rs`),
  `resources.toml`, every `[resources]` key set through the binary
  (#4250); `chain_device.rs`'
  `the_worker_count_does_not_move_waters_energy` is its fast
  representative.
- `fb-steps`' `rohf_example` (`tests/device/examples.rs`), `rohf.toml`,
  the water cation's DF-ROHF through the binary (#4250); `rohf_device.rs`'
  `the_water_cations_doublet_matches_pyscfs` is its fast representative.
- `fb-steps`' `conventional_rhf_example` (`tests/device/examples.rs`),
  `conventional_rhf.toml` through the binary (#4250);
  `conventional_device.rs`' `water_rhf_is_pyscfs_exact_rhf` is its fast
  representative.
- `fb-steps`' `conventional_rohf_example` (`tests/device/examples.rs`),
  `conventional_rohf.toml` through the binary (#4250);
  `conventional_device.rs`' `the_water_cations_rohf_is_pyscfs_exact_rohf`
  is its fast representative.
- `fb-steps`' `localization_example` (`tests/device/examples.rs`),
  `localization.toml` through the binary (#4250);
  `localization_device.rs`'
  `waters_localized_orbitals_are_written_in_fock_order` is its fast
  representative.
- `fb-steps`' `stability_example` (`tests/device/examples.rs`),
  `stability.toml` through the binary (#4250); `stability_device.rs`'
  `waters_lowest_eigenvalues_match_pyscf` is its fast representative.
- `fb-steps`' `multipoles_example` (`tests/device/examples.rs`),
  `multipoles.toml` through the binary (#4250); `multipoles_device.rs`'
  `waters_moments_match_pyscfs_df_rhf` is its fast representative.
- `fb-steps`' `gradient_example` (`tests/device/examples.rs`),
  `gradient.toml` through the binary (#4250); `gradient_device.rs`'
  `water_in_cc_pvdz_matches_pyscf` is its fast representative.
- `fb-steps`' `mp2_example` (`tests/device/examples.rs`), `mp2.toml`
  through the binary (#4250); `mp2_device.rs`'
  `the_steps_round_trip_through_their_files` is its fast representative.
- `fb-steps`' `ccsd_example` (`tests/device/examples.rs`), `ccsd.toml`
  through the binary (#4250); `ccsd_device.rs`'
  `water_with_all_electrons_matches_pyscf` is its fast representative.
- `fb-steps`' `eom_ccsd_example` (`tests/device/examples.rs`),
  `eom_ccsd.toml` through the binary (#4250); `eom_device.rs`'
  `water_with_all_electrons_matches_pyscf` is its fast representative.
- `fb-steps`' `eom_ccsd_properties_example` (`tests/device/examples.rs`),
  `eom_ccsd_properties.toml` through the binary (#3491);
  `eom_transition_device.rs`' `water_strengths_match_the_dense_hbar` is
  its fast representative.
- `fb-steps`' `ccsd_gradient_example` (`tests/device/examples.rs`),
  `ccsd_gradient.toml` through the binary (#4250);
  `ccsd_gradient_device.rs`' `waters_gradient_matches_the_reference` is
  its fast representative.
- `fb-steps`' `casci_example` (`tests/device/examples.rs`), `casci.toml`
  through the binary (#4250); `casci_device.rs`'
  `a_start_from_a_casscf_runs_orbitals_gives_its_roots` is its fast
  representative.
- `fb-steps`' `rasci_example` (`tests/device/examples.rs`), `rasci.toml`
  through the binary (#3473); `rasci_device.rs`'
  `the_rasci_gives_the_references_roots_and_its_files_round_trip` is its
  fast representative.
- `fb-steps`' `casscf_examples` (`tests/device/examples.rs`),
  `casscf.toml`, `casscf_sa.toml` and `casscf_dw.toml` through the binary
  (#4250); `casscf_device.rs`'
  `a_start_from_its_own_files_reaches_its_energy` is its fast
  representative.
- `fb-steps`' `nevpt2_example` (`tests/device/examples.rs`), `nevpt2.toml`
  through the binary (#4250); `nevpt2_device.rs`'
  `over_the_casci_sc_is_pyscfs_and_pc_block2s` is its fast representative.
- `fb-steps`' `nevpt2_open_shell_example` (`tests/device/examples.rs`),
  `nevpt2_open_shell.toml` through the binary (#4250); `fb-mcscf`'s
  `the_doublets_sc_and_pc_are_pyscfs_and_block2s`
  (`tests/device/nevpt2_open_shell_device.rs`) is its fast representative.
- `fb-steps`' `nevpt2_casci_example` (`tests/device/examples.rs`),
  `nevpt2_casci.toml` through the binary (#4250); `nevpt2_device.rs`'
  `over_the_casci_sc_is_pyscfs_and_pc_block2s` is its fast representative.
- `fb-steps`' `qd_nevpt2_examples` (`tests/device/examples.rs`),
  `qd_nevpt2.toml` and `qd_nevpt2_dw.toml` through the binary (#4250);
  `fb-mcscf`'s
  `the_skew_formaldehydes_qd_energies_and_states_are_the_goldens`
  (`tests/device/nevpt2_qd_device.rs`) is its fast representative.
- `fb-steps`' `nevpt2_gradient_example` (`tests/device/examples.rs`),
  `nevpt2_gradient.toml` through the binary (#4250);
  `nevpt2_gradient_device.rs`'
  `the_lagrangian_solves_passes_its_gate_and_its_energy_is_nevpt2s` is its
  fast representative.
- `fb-steps`' `qd_nevpt2_gradient_example` (`tests/device/examples.rs`),
  `qd_nevpt2_gradient.toml` through the binary (#4250);
  `qd_nevpt2_gradient_device.rs`'
  `h8_ring_sa3_states_are_the_richardson_values` is its fast
  representative.
- `fb-steps`' `qd_nevpt2_nac_example` (`tests/device/examples.rs`),
  `qd_nevpt2_nac.toml` through the binary (#4250); `fb-mcscf`'s
  `h8_ring_pc_coupling_is_the_brute_force_and_the_differences`
  (`tests/device/nevpt2_coupling_device.rs`) is its fast representative.
- `fb-steps`' `qd_nevpt2_gradient_nac_example` (`tests/device/examples.rs`),
  `qd_nevpt2_gradient_nac.toml` through the binary (#4144);
  `qd_nevpt2_gradient_and_nac_device.rs`'
  `the_gradient_and_the_coupling_in_one_run_are_each_alone` is its fast
  representative.
- `fb-steps`' `qd_nevpt2_dw_gradient_example`
  (`tests/device/examples.rs`), `qd_nevpt2_dw_gradient.toml` through the
  binary (#4250); `fb-mcscf`'s `q_and_u_each_sum_to_zero_at_beta_3_pc`
  (`tests/device/nevpt2_qd_lagrangian_dynamic_device.rs`) is its fast
  representative.
- `fb-steps`' `casscf_gradient_example` (`tests/device/examples.rs`),
  `casscf_gradient.toml` through the binary (#4250);
  `casscf_gradient_device.rs`' `h2o_gradient_matches_pyscfs_df_casscf` is
  its fast representative.
- `fb-steps`' `casscf_sa_gradient_example` (`tests/device/examples.rs`),
  `casscf_sa_gradient.toml` through the binary (#4250);
  `casscf_gradient_device.rs`'
  `formaldehyde_sa2_roots_match_pyscfs_sacasscf` is its fast
  representative.
- `fb-steps`' `casscf_hessian_example` (`tests/device/examples.rs`),
  `casscf_hessian.toml` through the binary (#4250);
  `casscf_hessian_device.rs`'
  `the_stretched_waters_hessian_matches_the_fixture` is its fast
  representative.
- `fb-steps`' `casscf_dw_hessian_example` (`tests/device/examples.rs`),
  `casscf_dw_hessian.toml` through the binary (#4250); `fb-mcscf`'s
  `a_state_averages_root_matches_the_fixture`
  (`tests/device/casscf_hessian_roots_device.rs`) is its fast
  representative.
- `fb-steps`' `casscf_dw_gradient_example` (`tests/device/examples.rs`),
  `casscf_dw_gradient.toml` through the binary (#4250); `fb-mcscf`'s
  `stretched_water_dynamic_weights_correction`
  (`tests/device/dynamic_response_device.rs`) is its fast representative.
- `fb-steps`' `casscf_dw_nac_example` (`tests/device/examples.rs`),
  `casscf_dw_nac.toml` through the binary (#4250); `fb-mcscf`'s
  `stretched_water_dynamic_weights_correction`
  (`tests/device/dynamic_response_device.rs`) is its fast representative.
- `fb-steps`' `casscf_nac_example` (`tests/device/examples.rs`),
  `casscf_nac.toml` through the binary (#4250); `casscf_nac_device.rs`'
  `skew_formaldehyde_coupling_matches_pyscfs_and_is_antisymmetric` is its
  fast representative.
- `fb-steps`' `mp2_gradient_example` (`tests/device/examples.rs`),
  `mp2_gradient.toml` through the binary (#4250);
  `mp2_gradient_device.rs`' `waters_gradient_matches_the_reference` is its
  fast representative.
- `fb-steps`' `cubic_example` (`tests/device/examples.rs`), `cubic.toml`
  through the binary (#4250); `cubic_device.rs`'
  `the_skew_water_matches_the_hessians_difference` is its fast
  representative.
- `fb-steps`' `mp2_hessian_example` (`tests/device/examples.rs`),
  `mp2_hessian.toml` through the binary (#4250); `mp2_hessian_device.rs`'
  `waters_hessian_matches_the_reference` is its fast representative.
- `fb-steps`' `hessian_example` (`tests/device/examples.rs`),
  `hessian.toml` through the binary (#4250); `hessian_device.rs`'
  `the_skew_water_in_cc_pvdz_matches_pyscf` is its fast representative.
- `fb-steps`' `waters_hessian_with_its_core_frozen_matches_the_reference`
  (`tests/device/mp2_hessian_device.rs`), the MP2 Hessian of water with
  oxygen's 1s frozen against its reference, its dense script and its
  polarizability (#4250); `the_three_parts_sum_to_the_total`, which runs
  the same frozen-core chain and holds its total to the same reference,
  is its family's representative.
- `fb-steps`' `the_skew_formaldehyde_in_cc_pvdz_matches_pyscf`
  (`tests/device/hessian_device.rs`), the DF-RHF Hessian of the skew
  formaldehyde against PySCF's (#4250);
  `the_skew_water_in_cc_pvdz_matches_pyscf` is its family's
  representative.
- `fb-steps`' `the_default_cphf_tolerance_keeps_a_tight_solves_quadrupole_and_octupole_derivatives`
  (`tests/device/hessian_device.rs`), the quadrupole's and the octupole's
  derivatives at the CPHF's default against a tight solve, two runs
  (#4250); `fb-scf`'s
  `the_default_cphf_tolerance_keeps_a_tight_solves_hessian_and_dipole_derivative`
  (`tests/cphf_device.rs`), the same two solves' dipole order, is its
  family's representative (#3807).
- `fb-steps`' `waters_cubic_writes_its_groups_apart`
  (`tests/device/cubic_files_device.rs`), water's cubic under `[cubic]
  terms`, its groups' files against `cubic.json`, the chain again
  (#4250); `waters_cubic_round_trips_through_its_files`, the cubic's
  files written and read back, is its family's representative.
- `fb-steps`' `qd_nevpt2_hessian_example` (`tests/device/examples.rs`),
  `examples/qd_nevpt2_hessian.toml` through the binary, QD state 1 of H4
  at 0.4/0.4/0.2 (#4124), one chain, 36 s on the RTX 3080 in debug;
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `nevpt2_hessian_example` (`tests/device/examples.rs`),
  `examples/nevpt2_hessian.toml` through the binary, the SC-NEVPT2
  Hessian of HCN in its symmetry-adapted coordinates (#4050), one chain,
  64 s on the RTX 3080 in debug;
  `the_sc_hessian_of_skew_formaldehyde_in_turned_coordinates_matches_the_reference`
  is its fast representative.
- `fb-steps`' `the_qd_states_casscf_hessian_steps_run_at_rho_and_write_zetas_shares`
  (`tests/device/nevpt2_hessian_device.rs`), QD state 0's
  the CASSCF's `df_hessian` at `nevpt2_response`'s ρ and multipliers with ζ's
  shares, and `casscf_hessian_response`'s CP columns alone, on
  `h2co_skew_ccpvdz_sa3`, each written file within 1e-12 of the step's
  `Output` (#4126), one chain, 77 s on the RTX 3080 in debug; H4's state
  0, as the last, is its fast representative.
- `fb-steps`' `the_sc_hessian_of_hcn_in_its_coordinates_matches_the_reference`
  (`tests/device/nevpt2_hessian_device.rs`), the chain on `hcn_sto3g` in
  its golden's coordinates, one chain, about 85 s on the gfx1200 against
  the formaldehyde's 14 s; the turned formaldehyde's is its fast
  representative.
- `fb-steps`' `the_pc_hessian_of_skew_formaldehyde_matches_the_reference`
  (`tests/device/nevpt2_hessian_device.rs`), the PC-NEVPT2 Hessian's
  chain on `h2co_skew_sto3g` in Cartesians, one chain;
  `the_pc_hessian_of_cs_ammonia_matches_the_reference` is its fast
  representative.
- `fb-steps`' `the_pc_hessian_of_hcn_in_its_coordinates_matches_the_reference`
  (`tests/device/nevpt2_hessian_device.rs`), the same on `hcn_sto3g` in
  its golden's coordinates, one chain;
  `the_pc_hessian_of_cs_ammonia_matches_the_reference` is its fast
  representative.
- `fb-steps`' `the_pc_hessian_of_c3v_ammonia_takes_its_degenerate_pairs`
  (`tests/device/nevpt2_hessian_device.rs`), the PC-NEVPT2 Hessian's
  chain on `nh3_c3v_631g`, its two degenerate e pairs' terms twelve
  products more, one chain, about 65 s on the gfx1200;
  `the_pc_hessian_of_cs_ammonia_matches_the_reference` is its fast
  representative.
- `fb-steps`' `the_pc_hessian_of_td_methane_takes_its_degenerate_clusters`
  (`tests/device/nevpt2_hessian_device.rs`), the PC-NEVPT2 Hessian's
  chain on `ch4_td_631g` at n_act = 8 under the allocation record, its
  two t2 clusters' six pairs' terms their products more (#4166), one
  chain, about 170 s on the gfx1200 in debug;
  `the_pc_hessian_of_cs_ammonia_matches_the_reference` is its fast
  representative.
- `fb-steps`' `the_pc_hessian_of_near_c3v_ammonia_takes_its_near_degenerate_pairs`
  (`tests/device/nevpt2_hessian_device.rs`), the PC-NEVPT2 Hessian's
  chain on `nh3_near_631g`, its two near-degenerate e pairs' terms twelve
  products more (#3369), one chain, about 50 s on the gfx1200 in debug;
  `the_pc_hessian_of_cs_ammonia_matches_the_reference` is its
  fast representative.
- `fb-steps`' `the_pc_hessian_of_split_ammonia_takes_its_pairs_past_the_floor`
  (`tests/device/nevpt2_hessian_device.rs`), the PC-NEVPT2 Hessian's
  chain on `nh3_split_631g`, its two e pairs past the 1e-6 Eh floor taken
  (#3369), one chain, about 45 s on the gfx1200 in debug;
  `the_pc_hessian_of_cs_ammonia_matches_the_reference` is its
  fast representative.
- `fb-steps`' `the_pc_hessian_of_split_methane_takes_its_near_degenerate_cluster`
  (`tests/device/nevpt2_hessian_device.rs`), the PC-NEVPT2 Hessian's
  chain on `ch4_split_631g` at n_act = 8, a near-degenerate triple taken
  whole beside a pair (#3369), one chain, about 120 s on the gfx1200 in
  debug;
  `the_pc_hessian_of_cs_ammonia_matches_the_reference` is its
  fast representative.
- `fb-steps`' `the_pc_hessian_of_hexatriene_takes_its_distant_equivalent_atoms_pairs`
  (`tests/device/nevpt2_hessian_device.rs`), the PC-NEVPT2
  Hessian's chain on `hexatriene_sto3g`, 42 coordinates and two core
  pairs (#3369), one chain, about 140 s on the gfx1200 in debug;
  `the_pc_hessian_of_cs_ammonia_matches_the_reference` is its
  fast representative.
- `fb-steps`' `the_pc_hessian_is_continuous_across_the_reach`
  (`tests/device/nevpt2_hessian_device.rs`), two PC-NEVPT2 Hessian chains on
  `nh3_near_631g`'s family, a pair just under and just over the 1e-4 Eh
  reach (#3369), about 65 s on the gfx1200 in debug;
  `the_pc_hessian_of_cs_ammonia_matches_the_reference` is its
  fast representative.
- `fb-steps`' `the_pc_hessian_of_near_degenerate_formaldehyde_divides_its_pair`
  (`tests/device/nevpt2_hessian_device.rs`), the PC-NEVPT2 Hessian's
  chain on `h2co_neardeg_sto3g`, a virtual pair 6.0e-3 Eh apart, outside
  the reach, divided (#3369), one chain, 13 s on the RTX 3080 in debug
  (#4245); `the_pc_hessian_of_cs_ammonia_matches_the_reference`, the PC
  chain with the tangents' rule, is its fast representative.
- `fb-steps`' `the_qd_divisions_are_refused_before_the_lagrangian_and_any_cp_solve`
  (`tests/device/nevpt2_hessian_device.rs`), SC-QD on `h2co_c2v_sto3g`
  over two roots refused for a QD gap, two CASSCF roots and the
  ensemble's edge under 1e-8 Eh (#4181), a CASSCF, a CASCI and three
  refused chains, each planning the whole Hessian, 4.5 s on the RTX 3080
  in debug (#4245);
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero`, whose
  table of divisions it reads, is its fast representative.
- `fb-steps`' `skew_formaldehyde_coupling_at_beta_3_matches_the_difference`
  (`tests/device/casscf_dw_gradient_device.rs`), `[casscf] dynamic_weights_beta
  = 3` with `[nac] states = [0, 1]` over the skew H₂CO's two roots, a run
  from `dw_casscf_derivatives.json`'s orbitals and CI, against its overlap
  difference; `fb-mcscf`'s `stretched_water_dynamic_weights_correction`
  (`tests/device/dynamic_response_device.rs`), the dynamic weights'
  correction both the gradient and the coupling take, is its fast
  representative (#4250).
- `fb-steps`' `skew_formaldehyde_coupling_at_beta_10_matches_the_difference_and_u_matters`
  (`tests/device/casscf_dw_gradient_device.rs`), the same at β = 10, beside its
  u = 0 control; `stretched_water_dynamic_weights_correction` is its
  fast representative.
- `fb-steps`' `skew_formaldehyde_at_beta_3_has_each_roots_dynamic_gradient`
  (`tests/device/casscf_dw_hessian_device.rs`), the CASSCF's `df_hessian` at
  `[casscf] dynamic_weights_beta = 3` over the skew H₂CO's two roots, each
  root a run from `dw_casscf_derivatives.json`'s orbitals and CI, its
  gradient through z against `dw_casscf_hessian.json`'s;
  `fb-mcscf`'s `a_state_averages_root_matches_the_fixture`
  (`tests/device/casscf_hessian_roots_device.rs`) is its fast
  representative.
- `fb-steps`' `skew_formaldehyde_at_beta_10_has_each_roots_dynamic_gradient`
  (`tests/device/casscf_dw_hessian_device.rs`), the same at β = 10;
  `a_state_averages_root_matches_the_fixture` is its fast representative.
- `fb-steps`' `beside_a_qd_nevpt2_at_beta_3_each_roots_derivative_is_the_energies_difference`
  (`tests/device/casscf_dw_hessian_device.rs`), the CASSCF Hessian's
  steps by hand to `casscf_hessian_response` beside a QD `[nevpt2]` on
  the skew H₂CO SA-3 at β = 3, each root's d · dE_s/dx through the
  Woodbury columns against `dw_casscf_root_gradients.json`'s difference
  of the roots' energies (#4229); `fb-mcscf`'s
  `a_state_averages_root_matches_the_fixture`
  (`tests/device/casscf_hessian_roots_device.rs`) is its fast
  representative.
- `fb-steps`' `the_dw_sc_qd_hessian_matches_the_differences_at_state_zero`
  (`tests/device/nevpt2_dw_hessian_device.rs`), the dynamically weighted
  SC-QD-NEVPT2 Hessian's chain on the skew H₂CO SA-3 at β = 3, state 0's
  H·d along six directions against #3343's differences (#4158);
  `nevpt2_hessian_device.rs`'
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `the_dw_sc_qd_hessian_matches_the_differences_at_state_one`
  (`tests/device/nevpt2_dw_hessian_device.rs`), the same at state 1 (#4158);
  `nevpt2_hessian_device.rs`'
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `the_dw_sc_qd_hessian_matches_the_differences_at_state_two`
  (`tests/device/nevpt2_dw_hessian_device.rs`), the same at state 2 (#4158);
  `nevpt2_hessian_device.rs`'
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `without_the_corrections_it_misses`
  (`tests/device/nevpt2_dw_hessian_device.rs`), the same chain at state 0 with
  `DYNAMIC_CORRECTIONS_OFF` (#4158);
  `nevpt2_hessian_device.rs`'
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `without_the_corrections_it_is_the_fixed_weight_hessian`
  (`tests/device/nevpt2_dw_hessian_device.rs`), the same control against a
  chain at `[casscf] weights` its converged weights (#4251);
  `nevpt2_hessian_device.rs`'
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `without_the_weight_slot_it_misses`
  (`tests/device/nevpt2_dw_hessian_device.rs`), the same chain at state 0 with
  `WEIGHT_SLOT_OFF` (#4158);
  `nevpt2_hessian_device.rs`'
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `the_doublets_sc_hessian_matches_the_differences`
  (`tests/device/nevpt2_open_shell_hessian_device.rs`), the skew water
  cation's one-root SC-NEVPT2 Hessian, CAS(5,4) at N_α = 3, N_β = 2, every
  element against #4157's differences (#3372), about 9 s on the RTX 3080;
  `nevpt2_hessian_device.rs`'
  `the_sc_hessian_of_skew_formaldehyde_in_turned_coordinates_matches_the_reference`
  is its fast representative.
- `fb-steps`' `the_doublets_pc_hessian_matches_the_differences`
  (`tests/device/nevpt2_open_shell_hessian_device.rs`), the same at PC, the
  Schur lift not refused on the quintet modes (#3372);
  `nevpt2_hessian_device.rs`'
  `the_pc_hessian_of_cs_ammonia_matches_the_reference` is its fast
  representative.
- `fb-steps`' `the_doublets_sc_qd_states_match_the_differences`
  (`tests/device/nevpt2_open_shell_hessian_device.rs`), the cation's SA-3,
  each SC-QD state's H·v along six directions (#3372);
  `nevpt2_hessian_device.rs`'
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `the_doublets_pc_qd_states_match_the_differences`
  (`tests/device/nevpt2_open_shell_hessian_device.rs`), the same at PC
  (#3372); `nevpt2_hessian_device.rs`'
  `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `the_dw_pc_qd_hessian_matches_the_differences_at_state_zero`
  (`tests/device/nevpt2_dw_hessian_device.rs`), the same chain under PC,
  state 0's H·d along six directions and its whole Hessian against #3343's
  `full` case (#3371);
  `nevpt2_hessian_device.rs`'
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `the_dw_pc_qd_hessian_matches_the_differences_at_state_one`
  (`tests/device/nevpt2_dw_hessian_device.rs`), the same under PC at
  state 1 (#3371);
  `nevpt2_hessian_device.rs`'
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `the_dw_pc_qd_hessian_matches_the_differences_at_state_two`
  (`tests/device/nevpt2_dw_hessian_device.rs`), the same under PC at
  state 2 (#3371);
  `nevpt2_hessian_device.rs`'
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `qd_nevpt2_dw_hessian_example`
  (`tests/device/examples.rs`), `examples/qd_nevpt2_dw_hessian.toml`'s
  dynamically weighted PC-QD Hessian of H4 in 6-31G through the binary,
  its files read back (#3371);
  `nevpt2_hessian_device.rs`'
  `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its fast
  representative.
- `fb-steps`' `skew_formaldehyde_at_beta_10_walks_a_root_at_a_time_under_the_cap`
  (`tests/device/casscf_dw_hessian_device.rs`), β = 10's root 1 twice, all
  resident and walked a root at a time under a cap on the derivative
  stacks; `dynamic.rs`' `the_stacks_walk_a_root_at_a_time_past_the_cap`
  is its fast representative.
- `fb-mcscf`'s `skew_formaldehyde_at_beta_3_each_roots_gradient_through_z_and_lambda`
  (`tests/device/casscf_dw_hessian_device.rs`), each root's dynamically
  weighted gradient through its Z-vector at `dw_casscf_derivatives.json`'s
  committed fixed point at β = 3, composed from `fb_mcscf::dynamic_response`
  and `fb_mcscf::df_hessian::body`, and through λ^x by
  `fb_mcscf::df_hessian::cp_response_with`'s Woodbury path, against
  `dw_casscf_hessian.json`'s (#4395, #4396); `dynamic_response_device.rs`'
  `stretched_water_dynamic_weights_correction`, the same roots' Z-vectors
  and mix on the stretched water, is its fast representative.
- `fb-mcscf`'s `skew_formaldehyde_at_beta_10_each_roots_gradient_through_z_and_lambda`
  (`tests/device/casscf_dw_hessian_device.rs`), the same at β = 10, and
  the control at λ₀ missing by more than ten bars;
  `stretched_water_dynamic_weights_correction` is its fast representative
  too.
- `fb-mcscf`'s `skew_formaldehyde_sa3_at_beta_3_each_roots_derivative_is_the_energies_difference`
  (`tests/device/casscf_dw_qd_nevpt2_device.rs`), the same composition
  over three roots at `dw_qd_nevpt2_fixed_point.json`'s committed fixed
  point, the skew H₂CO SA-3 of the QD-NEVPT2's references at β = 3:
  each root's d · dE_s/dx through λ^x against
  `dw_casscf_root_gradients.json`'s difference of the roots' energies,
  and the control at λ₀ missing by more than ten bars (#4397);
  `stretched_water_dynamic_weights_correction` is its fast representative
  too.
- `fb-mcscf`'s `every_state_averages_root_matches_the_fixture`
  (`tests/device/casscf_hessian_roots_device.rs`), the CASSCF Hessian
  composed from `fb_mcscf::df_hessian`'s body, CP response and total at
  the other roots of the stretched water's (0.7, 0.3) and (0.5, 0.3, 0.2)
  averages; `a_state_averages_root_matches_the_fixture`, one root of each,
  is its fast representative.
- `fb-steps`' `formaldehyde_hessian_along_the_direction_matches_pyscfs_difference`
  (`tests/device/casscf_hessian_device.rs`), `[casscf]` with `[hessian]` over
  H₂CO CAS(4,3) cc-pVDZ from `casscf_hessian_directional.json`'s
  orbitals and CI, H·d against its difference of PySCF's gradient;
  `the_stretched_waters_hessian_matches_the_fixture` there is its fast
  representative.
- `fb-mcscf`'s `every_equal_pairs_root_matches_the_fixture`
  (`tests/device/casscf_hessian_roots_device.rs`), the same composition at
  the other roots of the stretched water's (0.5, 0.5) and three equal
  averages, the pairs of equal weights' term among them;
  `an_equal_pairs_root_matches_the_fixture`, one root of each, is its fast
  representative.
- `fb-mcscf`'s `the_body_in_runs_of_one_atom_is_one_run_of_every_atom`
  (`tests/device/casscf_hessian_roots_device.rs`),
  `fb_mcscf::df_hessian::body` at (0.5, 0.3, 0.2)'s root 2 in runs of one
  atom against one run of every atom, every stack and piece (#3875);
  `a_state_averages_root_matches_the_fixture` is its fast representative.
- `fb-mcscf`'s `every_partly_equal_averages_total_matches_the_fixture`
  (`tests/device/casscf_hessian_roots_device.rs`), every root of the
  stretched water's (0.4, 0.4, 0.2) average at its committed z, its totals
  (#3894); `a_state_averages_root_matches_the_fixture` is its fast
  representative, and `fb-steps`' `casscf_hessian_device.rs`'
  `a_partly_equal_averages_total_matches_the_fixture`, root 0 through the
  steps, stays in the gate as the state-averaged Hessian's chain run.
- `fb-steps`' `formaldehyde_sa2_hessian_along_the_direction_matches_pyscfs_difference`
  (`tests/device/casscf_hessian_device.rs`), the same H·d at both roots of
  H₂CO's SA-2, a pair of equal weights; `fb-mcscf`'s
  `an_equal_pairs_root_matches_the_fixture`
  (`tests/device/casscf_hessian_roots_device.rs`) is its fast
  representative.
- `fb-recipes`' `trsm_matches_a_host_solve` (`tests/device/launch.rs`),
  the guard's triangular solve at order 512 in four side, triangle and
  operation cases against substitution on the host, most of its time the
  library's first load of each gemm; `cholesky_matches_a_host_factor`,
  whose panels are the right, transposed case, is its family's
  representative.
- `fb-steps`' `gly10s_host_steps_pass_the_allocation_record`, the four
  host steps of gly10 in cc-pVDZ / cc-pVDZ-JKFIT (734 AOs, 3606 aux
  functions) under the allocation record, most of its time the metric's
  host build, twice; `benzenes_host_steps_pass_the_allocation_record` is
  its family's representative.
- `fb-steps`' `benzenes_and_ethylenes_energies_match_the_old_paths`,
  benzene's and ethylene's DF-RHF from the steps against the old Rust
  path's recorded energies, a full SCF run each;
  `waters_energy_matches_the_old_paths` is its family's representative.
- `fb-steps`' `the_default_threshold_keeps_benzenes_energy`
  (`tests/device/schwarz_device.rs`), benzene's DF-RHF at the default `[eri]
  schwarz_threshold` against 0 on the step layer, two full SCF runs;
  `eri_device.rs`'s
  `the_screen_zeroes_only_columns_under_the_threshold_on_benzene` is its
  family's representative.
- `fb-integrals`' `matches_the_difference_of_the_gradient_and_sums_to_zero_at_g_and_l_8`
  (`tests/device/three_center_hessian.rs`), the three-center second derivative
  of a skew ZnH2 in cc-pVTZ / cc-pVTZ-acCD-6-6, the whole ladder through
  `(gg|8)`, against its committed difference of the gradient;
  `matches_the_difference_of_the_gradient_and_sums_to_zero_in_cc_pvdz` is
  its family's representative.
- `fb-steps`' `gly10s_check_converges_at_the_defaults`
  (`tests/device/stability_device.rs`), gly10's stability check at the
  `[scf.stability]` defaults, about 15 s of SCF and Davidson; water's
  `waters_lowest_eigenvalues_match_pyscf` is its family's representative.
- `fb-integrals`' `matches_the_difference_and_sums_to_zero_at_g_and_l_8`
  (`tests/device/three_center_gradient.rs`), the same ZnH2's three-center
  gradient against its committed difference, its guard the whole
  ladder's (mn|P) contracted on the host;
  `matches_the_difference_and_sums_to_zero_in_cc_pvdz` is its family's
  representative.
- `fb-integrals`' `assembled_blocks_match_the_contracted_gradient_at_g_and_l_8`
  (`tests/device/three_center_derivative.rs`), the same ZnH2's uncontracted
  first derivative, every aux atom's block assembled on the host against
  the contracted gradient;
  `assembled_blocks_match_the_contracted_gradient_in_cc_pvdz` is its
  family's representative.
- `fb-integrals`' `matches_the_difference_of_the_hessian_at_g_and_l_8`
  (`tests/device/three_center_cubic.rs`), the same ZnH2's three-center third
  derivative, the whole ladder through `(gg|8)`, against its committed
  difference of the Hessian;
  `matches_the_difference_of_the_hessian_is_symmetric_and_sums_to_zero`,
  the water's, is its family's representative.
- `fb-steps`' `the_skew_water_in_cc_pvtz_matches_pyscf`
  (`tests/device/hessian_device.rs`), `[scf]` with `[hessian]` on the skew water
  in cc-pVTZ / cc-pVTZ-JKFIT against PySCF's `df.hessian.rhf`, the whole
  chain over the larger sets; `the_skew_water_in_cc_pvdz_matches_pyscf` is
  its family's representative.
- `fb-integrals`' `zinc_hydride_in_cc_pvtz_matches_pyscf`
  (`tests/device/gradient_device.rs`), the DF-RHF gradient's two-electron
  terms and total on a skew ZnH2 in cc-pVTZ / cc-pVTZ-acCD-6-6 at its
  committed orbitals against PySCF's `df.grad.rhf`, g orbital shells and
  l = 7 and 8 in the fitting set; `water_in_cc_pvdz_matches_pyscf` is its
  family's representative.
- `fb-steps`' `the_skew_zinc_hydride_in_cc_pvtz_matches_pyscf`
  (`tests/device/hessian_device.rs`), `[scf]` with `[hessian]` on the same ZnH2
  against PySCF's `df.hessian.rhf`, the whole chain over its sets;
  `the_skew_water_in_cc_pvdz_matches_pyscf` is its family's
  representative.
- `fb-integrals`' `zinc_hydride_first_order_slices_match_the_hessians_difference_at_any_run_width`
  (`tests/device/cubic_first_order_device.rs`), `EriManager::cubic_first_order`
  on a skew ZnH2 in def2-SVP / def2-universal-JKFIT against the Hessian's
  committed difference, every coordinate a run and one run of all (#2799);
  `water_first_order_slices_match_the_hessians_difference_at_any_run_width`
  is its family's representative.
- `fb-steps`' `the_skew_formaldehyde_in_cc_pvtz_matches_the_hessians_difference`
  (`tests/device/cubic_device.rs`), `[scf]` with `[cubic]` on the skew
  formaldehyde in cc-pVTZ / cc-pVTZ-JKFIT against #2796's Richardson
  difference of the Hessian along three directions, the whole chain over
  f orbital and g aux shells; `the_skew_water_matches_the_hessians_difference`
  is its family's representative.
- `fb-steps`' `the_default_screen_keeps_the_cubic` (`tests/device/cubic_device.rs`),
  the stretched water dimer's cubic at the default `[eri]
  schwarz_threshold` against the unscreened one, two cubics and two
  Hessians of eighteen coordinates; the same file's
  `the_skew_water_matches_the_hessians_difference` is its family's
  representative.
- `fb-integrals`' `the_fp32_copies_are_the_casts_and_their_products_are_within_the_bound`
  (`src/conventional/build_tests.rs`), every product of water's fp32
  slabs on one GPU and two against its rounding bound (#2615);
  `fb-steps`' `the_fp32_early_iterations_give_the_fp64_energies` is its
  family's representative.
- `fb-integrals`' `with_no_key_the_resident_rows_are_every_row_the_remainder_holds`
  (`src/conventional/build_tests.rs`), the resident rows of each plan at
  three caps against PySCF;
  `water_g_and_x_are_pyscfs_on_one_gpu_and_two_streamed_and_resident` is
  its family's representative.
- `fb-integrals`' `the_screened_slabs_are_within_the_reported_bound_of_the_unscreened`
  (`src/conventional/build_tests.rs`), water's screened slabs against the
  unscreened on one GPU and two; `screen_tests.rs`'
  `the_default_threshold_drops_tasks_within_the_reported_bound` is its
  family's representative.
- `fb-integrals`' `a_loaded_manager_gives_the_writers_j_and_k`
  (`src/conventional/files_tests.rs`), water's slabs written and loaded
  at four caps, on one GPU and two, with and without the fp32 copies;
  `fb-steps`' `the_conventional_slabs_round_trip` is its family's
  representative.
- `fb-integrals-sys`' `the_passes_build_g_of_water_in_cc_pvqz_in_the_g_shells_rows`
  (`tests/device/conventional.rs`), water's g rows in cc-pVQZ against PySCF;
  `the_passes_build_x_and_g_of_hydrogen_fluoride_in_one_batch_and_several`
  is its family's representative.
- `fb-integrals`' `narrowest_and_split_passes_agree_with_the_widest_fused_one`
  (`tests/device/df_hessian_device.rs`), the Hessian's three-center pass at the
  narrowest batches and split, against the widest fused one;
  `the_pass_matches_the_gradients_difference_on_a_skew_water` is its
  family's representative. The check matches a case by its function
  name, so `tests/device/df_gradient_device.rs`' case of the same name, under
  the bar, is passed over with it.
- `fb-integrals`' `two_gpus_of_one_card_give_one_gpus_hessian`
  (`tests/device/df_hessian_device.rs`), the same pass on two logical GPUs of
  one card against one;
  `the_pass_matches_the_gradients_difference_on_a_skew_water` is its
  family's representative.
- `fb-integrals`' `one_occupied_column_a_batch_matches_one_walk`
  (`tests/device/df_hessian_device.rs`), the cross terms a batch for each
  occupied column against one walk;
  `explicit_terms_match_pyscf_on_a_skew_water_and_formaldehyde` is its
  family's representative.
- `fb-integrals`'
  `a_store_and_its_partner_one_column_a_batch_and_on_two_gpus_is_the_plain_run`
  (`tests/device/df_hessian_device.rs`), the cross terms over a store and its
  partner a batch for each of the water's orbitals, and on two logical
  GPUs of one card, against one walk on one;
  `a_store_and_its_partner_of_every_orbital_match_pyscf` is its family's
  representative.
- `fb-integrals`' `gpus_of_one_card_give_one_gpus_explicit_and_cross_terms`
  (`tests/device/df_hessian_device.rs`), the explicit pass and the cross terms
  on two and three logical GPUs of one card against one;
  `explicit_terms_match_pyscf_on_a_skew_water_and_formaldehyde` is its
  family's representative.
- `fb-steps`' `znh2s_g_orbital_energy_matches_pyscf`
  (`tests/device/chain_device.rs`), the linear ZnH2's DF-RHF energy in
  cc-pVTZ over def2-universal-JKFIT with an l = 7 and an l = 8 shell added
  on Zn against PySCF's;
  `the_water_dications_energy_matches_pyscfs` is its family's
  representative.
- `fb-steps`' `the_water_cation_carried_from_a_nearby_geometry_reaches_its_energy`
  (`tests/device/guess_orbitals_device.rs`), the water cation's SCF at the
  oxygen moved 0.02 bohr from its unmoved run's orbitals carried into the
  moved overlap, against the moved SAD SCF;
  `water_carried_from_a_nearby_geometry_reaches_its_energy` is its
  family's representative.
- `fb-steps`' `the_skew_zinc_hydride_in_cc_pvtz_holds`
  (`tests/device/runs_device.rs`), the same ZnH2's committed run directory
  against its fixtures, about 19 s of gradient and Hessian in the gate's
  debug build; `the_skew_water_in_cc_pvdz_holds` is its family's
  representative.
- `fb-steps`' `a_planted_stale_fixture_is_found`
  (`tests/device/runs_device.rs`), a copy of `h2o_skew_ccpvdz`'s directory
  with one orbital coefficient moved, found stale by the SCF's guard: the
  guard's machinery, not a fixture; `the_skew_water_in_cc_pvdz_holds` is
  its fast representative.
- `fb-steps`' `a_planted_stale_ccsd_is_found`
  (`tests/device/runs_device.rs`), a copy of `h2o_ccpvdz`'s directory with
  one amplitude moved, found stale by the CCSD's guard: the guard's
  machinery, not a fixture; `water_in_cc_pvdz_holds` is its fast
  representative.
- `fb-steps`' `a_planted_stale_casscf_is_found`
  (`tests/device/runs_device.rs`), a copy of `h2co_ccpvdz_sa2`'s directory
  with one CI coefficient moved, found stale by the CASSCF's guard: the
  guard's machinery, not a fixture;
  `formaldehyde_with_its_sa2_casscf_holds` is its fast representative.
- `fb-steps`' `h2nb_with_its_sa2_casscf_holds`
  (`tests/device/runs_device.rs`), the guard of `h2nb_sto3g_sa2`'s
  directory, which only the QD Hessian's slow cases read;
  `the_h8_ring_with_its_sa3_casscf_holds` is its fast representative.
- `fb-integrals-host`' `the_potential_hessian_is_the_gradients_central_difference_in_cc_pvtz`
  (`tests/host/one_electron_hessian.rs`), V's second derivative in cc-pVTZ
  against its gradient's committed difference;
  `the_potential_hessian_is_the_gradients_central_difference` is its
  family's representative.
- `fb-mp2`' `gamma_and_the_densities_match_the_hosts_resident_streamed_and_ragged`
  (`tests/density_phase.rs`), Γ, P_ij and P_ab of the density phase,
  resident, streamed and ragged, against the host's, 2.0 s in the
  nightly's debug build (#2670);
  `two_gpus_shares_give_the_one_gpu_runs_gamma_and_densities` is its
  family's representative.
- `fb-integrals`' `pass_two_over_a_store_of_every_orbital_is_the_sum_of_its_pieces`
  (`tests/device/df_gradient_device.rs`), the store's gradient pass split every
  way, at the narrowest batches and on two logical GPUs, against the
  fused one; `the_pass_matches_the_energys_difference_on_a_skew_water` is
  its family's representative.
- `fb-steps`' `several_gpus_give_benzenes_energy_on_one`
  (`tests/device/chain_device.rs`), benzene's loop on every list of GPUs the card
  gives and at forced batches against one GPU's;
  `rohf_device.rs`' `the_water_cation_on_two_gpus_and_replayed_holds_its_energy`
  is its family's representative.
- `fb-steps`' `a_bar_under_the_floor_switches_at_the_cap`
  (`tests/device/chain_device.rs`), benzene's mixed loop switching at the cap,
  against its fp64 loop; `the_mixed_loop_gives_the_fp64_loops_energy` is
  its family's representative.
- `fb-steps`' `ediis_converges_to_the_default_loops_energy`
  (`tests/device/chain_device.rs`), water's and benzene's `"ediis+cdiis"` loops,
  alone and with fp32 copies, against the default loop's;
  `ediis_finds_stretched_f2s_lower_solution` is its family's
  representative.
- `fb-steps`' `gdm_converges_to_the_default_loops_energy`
  (`tests/device/chain_device.rs`), water's and benzene's GDM loops against the
  default loop's; `diis_then_gdm_converges_at_meci_ethylene_and_stretched_f2`
  is its family's representative.
- `fb-steps`' `trah_converges_to_the_default_loops_energy`
  (`tests/device/chain_device.rs`), water's and benzene's TRAH loops against the
  default loop's; `trah_reaches_a_minimum_at_meci_ethylene_and_stretched_f2`
  is its family's representative.
- `fb-steps`' `the_narrowest_batches_and_two_gpus_give_the_plain_explicit_part`
  (`tests/device/mp2_df_hessian_device.rs`), `[mp2]` with `[hessian]`'s
  chain three times, at the least `[eri] mem_per_gpu`
  and on two logical GPUs of one card against the plain run;
  `mp2_hessian_device.rs`' `waters_hessian_matches_the_reference`, the
  total over every part, is its family's representative (#4103).
- `fb-steps`' `one_atom_a_batch_and_two_gpus_give_the_plain_amplitudes_part`
  (`tests/device/mp2_hessian_amplitudes_device.rs`), `[mp2]` with `[hessian]`'s chain three times, at one atom a batch with the
  least `[mp2]` and `[eri] mem_per_gpu` and on two logical GPUs of one
  card against the plain run;
  `mp2_hessian_device.rs`' `waters_hessian_matches_the_reference`, the
  total over every part, is its family's representative (#4103).
- `fb-steps`' `one_atom_a_batch_and_two_gpus_give_the_plain_response_part`
  (`tests/device/mp2_hessian_response_device.rs`), `[mp2]` with `[hessian]`'s chain three times, at the least `[eri] mem_per_gpu`
  and on two logical GPUs of one card against the plain run;
  `mp2_hessian_device.rs`' `waters_hessian_matches_the_reference`, the
  total over every part, is its family's representative (#4103).
- `fb-steps`' `ammoniums_hessian_matches_the_reference`
  (`tests/device/mp2_hessian_device.rs`), `[mp2]` with `[hessian]` over the
  skew ammonium from its SCF; `waters_hessian_matches_the_reference` is
  its family's representative.
- `fb-steps`' `carbon_monoxides_hessian_matches_the_reference`
  (`tests/device/mp2_hessian_device.rs`), `[mp2]` with `[hessian]` over
  carbon monoxide in cc-pVTZ, its f shells through every derivative call;
  `waters_hessian_matches_the_reference` is its family's representative.
- `fb-steps`' `the_narrowest_batches_and_two_gpus_give_the_plain_hessian`
  (`tests/device/mp2_hessian_device.rs`), `[mp2]` with `[hessian]` on water
  three times, at the least `[eri]` and `[mp2] mem_per_gpu` and on two
  logical GPUs of one card against the plain run;
  `waters_hessian_matches_the_reference` is its family's representative.
- `fb-steps`' `a_loaded_hessian_response_gives_the_same_hessian`
  (`tests/device/mp2_hessian_device.rs`), `[mp2]` with `[hessian]` on water
  twice, the second loading `hessian_response` from the first's files;
  `waters_hessian_matches_the_reference` is its
  family's representative.
- `fb-steps`' `the_default_triangle_gives_the_mo_store_s_hessian`
  (`tests/device/mp2_hessian_device.rs`), `[mp2]` with `[hessian]` on water
  twice, its CPHF over the explicit orbital Hessian, the default, and
  over the MO store;
  `waters_hessian_matches_the_reference` is its
  family's representative.
- `fb-integrals-host`' `the_metric_cubic_is_the_hessians_central_difference`
  (`tests/host/df_metric_cubic.rs`), the metric's third derivative of the skew
  ZnH2 in cc-pVTZ-acCD-6-6, aux shells through l = 8, against its
  Hessian's committed difference, and its symmetry and sums over the
  atoms, about 7 s in the nightly's debug build (#2693);
  `the_metric_cubic_is_symmetric_and_translationally_invariant`, the skew
  water's in cc-pVTZ-JKFIT through the same code, is its family's
  representative.
- `fb-integrals`' `zinc_hydrides_cubic_matches_the_difference_of_the_explicit_pass`
  (`tests/device/cubic_explicit_device.rs`), `EriManager::cubic` on a skew ZnH2
  in def2-SVP / def2-universal-JKFIT against the explicit pass's
  committed difference, most of its time the centres' terms of its bars
  on the host; `waters_cubic_matches_the_difference_of_the_explicit_pass`
  is its family's representative.
- `fb-integrals`' `localized_cross_terms_hold_to_the_canonical_ones`
  (`tests/device/df_hessian_device.rs`), the cross terms over localized pairs of
  a water dimer, rotated, dropped, shuffled and with U held, against the
  plain ones, seven plans at five-column batches (#2693);
  `the_held_u_matches_it_formed_every_walk`, the cross terms with U held
  against U formed every walk, is its family's representative (#4250).
- `fb-integrals`' `two_gpus_of_one_card_give_one_gpus_derivative_jk_at_every_other_placement`
  (`tests/device/jk_derivative_device.rs`), the derivative J/K on two logical
  GPUs of one card against one, streamed, every row resident, and at two
  factors streamed and in column blocks;
  `two_gpus_of_one_card_give_one_gpus_derivative_jk`, the placements whose
  runs are dealt to the GPUs, is its family's representative.
- `fb-mcscf`'s `h6_coupling_is_the_brute_force_sc_and_pc`
  (`tests/device/nevpt2_coupling_device.rs`), the QD-NEVPT2 coupling of
  H₆ 6-31G SA-2 from `scf.json`'s row, SC and PC, against the carried
  brute force (#3724, #3754).
- `fb-mcscf`'s `weighted_skew_formaldehyde_coupling_is_the_differences_sc_and_pc`
  (`tests/device/nevpt2_coupling_device.rs`), the same over skew H₂CO
  cc-pVDZ SA-3 at 0.4/0.4/0.2, every pair, against the carried
  differences (#3724, #3754).
- `fb-mcscf`'s `the_options_total_is_the_tables_over_the_pieces`
  (`tests/device/nevpt2_coupling_device.rs`), the ring's pair (0, 1) at
  the three non-default `[nac] mult_ediff` and `use_etfs`;
  `h8_ring_pc_coupling_is_the_brute_force_and_the_differences` is its
  family's representative.
- `fb-mcscf`'s
  `sa3_water_s_coupling_pieces_are_antisymmetric_through_the_pass_sc_and_pc`
  (`tests/device/nevpt2_nac_antisymmetry_device.rs`), the QD-NEVPT2
  coupling's pieces at every ordered pair of the SA3 water, SC beside PC,
  SC's plan a second SA solve and every pair again (#3895);
  `nevpt2_coupling_device.rs`'s
  `h8_ring_pc_coupling_is_the_brute_force_and_the_differences`, PC's
  coupling pieces through the same pass on the H₈ ring, is its fast
  representative (PC's alone is slow too, #4148).
- `fb-mcscf`'s
  `sa3_water_s_d_cas_and_d_pt2_solve_under_the_root_gaps_tolerance_sc_and_pc`
  (`tests/device/nevpt2_nac_device.rs`), d^CAS's and d^PT2's solves at
  each pair of the same run, SC beside PC, over
  `nevpt2_nac_antisymmetry_device.rs`'s plans;
  `nevpt2_coupling_device.rs`'s
  `h8_ring_pc_coupling_is_the_brute_force_and_the_differences` is its
  fast representative (PC's alone is slow too, #4148).
- `fb-mcscf`'s
  `h_pq_s_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_sc_and_pc`
  (`tests/device/nevpt2_qd_coupling_device.rs`), h_PQ's Lagrangian against
  its committed differences at the SA3 water, SC beside PC, the point's SA
  solve again;
  `h_pq_s_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_pc`,
  PC's alone, is its fast representative.
- `fb-mcscf`'s
  `the_qd_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_sc_and_pc`
  (`tests/device/nevpt2_qd_lagrangian_stationarity_device.rs`), the QD
  Lagrangian against its committed differences at the water's SA2 and SA3,
  SC beside PC, both SA solves again;
  `the_qd_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_pc`,
  PC's alone, is its fast representative.
- `fb-mcscf`'s `the_qd_zvectors_residual_is_under_the_tolerance_sc_and_pc`
  (`tests/device/nevpt2_qd_lagrangian_device.rs`), the QD Z-vector's
  residual at the water's SA2 and SA3, SC beside PC, SC's plan both SA
  solves and a one-root point again;
  `the_qd_zvectors_residual_is_under_the_tolerance_pc`, PC's alone, is its
  fast representative.
- `fb-mcscf`'s `the_outputs_are_linear_in_w_sc_and_pc`
  (`tests/device/nevpt2_qd_lagrangian_device.rs`), the same plans' outputs
  linear in W, SC beside PC; `the_outputs_are_linear_in_w_pc`, PC's alone,
  is its fast representative.
- `fb-mcscf`'s `at_one_root_it_is_the_single_state_lagrangian_sc_and_pc`
  (`tests/device/nevpt2_qd_lagrangian_device.rs`), the same plans at one
  root against the single-state Lagrangian, its outputs and its gate, SC
  beside PC; `at_one_root_it_is_the_single_state_lagrangian_pc`, PC's
  alone, is its fast representative.
- `fb-mcscf`'s `the_gate_holds_at_every_qd_state_sc_and_pc`
  (`tests/device/nevpt2_qd_lagrangian_device.rs`), the same plans' gate at
  every QD state, SC beside PC; `the_gate_holds_at_every_qd_state_pc`,
  PC's alone, is its fast representative.
- `fb-mcscf`'s `q_and_u_each_sum_to_zero_at_beta_3_sc_and_pc`
  (`tests/device/nevpt2_qd_lagrangian_dynamic_device.rs`), the dynamic
  weights' q and u at β = 3 on the water's (0.5, 0.3, 0.2), SC beside PC,
  SC's plan the SA solve and the roots' Z-vectors again;
  `q_and_u_each_sum_to_zero_at_beta_3_pc`, PC's alone, is its fast
  representative.
- `fb-mcscf`'s
  `at_beta_to_zero_it_is_the_fixed_weight_lagrangian_sc_and_pc`
  (`tests/device/nevpt2_qd_lagrangian_dynamic_device.rs`), the same plans
  at β → 0 against the fixed weights, SC beside PC;
  `at_beta_to_zero_it_is_the_fixed_weight_lagrangian_pc`, PC's alone, is
  its fast representative.
- `fb-mcscf`'s `the_equal_weight_sa3_reaches_its_committed_point`
  (`tests/device/sa_points_device.rs`), `common::water`'s equal-weight
  SA3 solved in full from the mixed one-root orbitals, a hundred-odd
  macro iterations, against the committed point every gate case starts
  its solve from (#3899);
  `nevpt2_qd_coupling_device.rs`'s
  `h_pq_s_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_pc`,
  which solves from that point under its convergence assert, is its fast
  representative (#4148).
- `fb-mcscf`'s `formaldehyde_s_casscf_reaches_its_committed_point`
  (`tests/device/nevpt2_gradient_device.rs`), the NEVPT2 harness's
  CAS(6,6) of formaldehyde, its slowest CASSCF, solved in full from
  `scf.json`'s orbitals against the committed point every harness case
  starts its solve from (#3904);
  `formaldehyde_sc_and_pc_gradients_are_the_richardson_values`, which
  solves from that point under the solve's convergence, is its fast
  representative.
- `fb-mcscf`'s `dynamically_weighted_pairs_at_beta_10_are_the_differences`
  (`tests/device/nevpt2_coupling_device.rs`), the dynamically weighted
  QD-NEVPT2 coupling of the skew H₂CO SA3 at β = 10, every pair, SC and
  PC, against #3310's differences (#3911); `fb-steps`'
  `qd_nevpt2_dw_nac_example` (`tests/device/examples.rs`), the
  dynamically weighted coupling through the binary, is its fast
  representative (β = 3's is slow too, #4148).
- `fb-mcscf`'s `at_beta_to_zero_every_piece_is_the_fixed_weight_couplings`
  (`tests/device/nevpt2_coupling_device.rs`), the same coupling at
  β = 1e-6 against the fixed weights', SC, two CASSCF solves (#3911);
  `fb-steps`' `qd_nevpt2_dw_nac_example` (`tests/device/examples.rs`) is
  its fast representative (#4148).
- `fb-mcscf`'s `doublet_sa3_pairs_are_the_differences_and_antisymmetric`
  (`tests/device/nevpt2_coupling_device.rs`), the open-shell doublet's
  coupling, every pair and its reverse, SC beside PC (#3911);
  `doublet_sa3_pairs_are_the_differences_and_antisymmetric_pc`, PC's
  alone, is its fast representative.
- `fb-mcscf`'s
  `dynamically_weighted_states_at_beta_10_are_the_differences_and_the_control_misses`
  (`tests/device/nevpt2_qd_device.rs`), every dynamically weighted QD
  state of the skew H₂CO SA3 at β = 10, SC and PC, then again with q and
  u dropped, past its bar (#3911);
  `q_and_u_each_sum_to_zero_at_beta_3_pc`
  (`tests/device/nevpt2_qd_lagrangian_dynamic_device.rs`), the dynamic weights' QD Lagrangian the gradient takes, is its
  fast representative (β = 3's is slow too, #4148; #4250).
- `fb-mcscf`'s `skew_formaldehyde_sa3_states_are_the_richardson_values`
  (`tests/device/nevpt2_qd_device.rs`), every QD state's gradient of the
  skew H₂CO cc-pVDZ SA3 at equal weights, SC and PC (#3911);
  `h8_ring_sa3_states_are_the_richardson_values`, the same path over the
  H₈ ring's SA3 at equal weights, is its fast representative.
- `fb-mcscf`'s `doublet_sa3_states_are_the_differences`
  (`tests/device/nevpt2_qd_device.rs`), every QD state's gradient of the
  open-shell doublet's SA3, SC beside PC (#3911);
  `doublet_sa3_states_are_the_differences_pc`, PC's alone, is its fast
  representative.
- `fb-mcscf`'s `frozen_core_states_are_the_differences`
  (`tests/device/nevpt2_qd_device.rs`), every QD state's gradient of the
  skew H₂CO SA3 with its C and O 1s frozen, SC beside PC (#3911);
  `frozen_core_states_are_the_differences_pc`, PC's alone, is its fast
  representative.
- `fb-mcscf`'s `dynamically_weighted_states_at_beta_3_are_the_differences`
  (`tests/device/nevpt2_qd_device.rs`), every dynamically weighted QD
  state of the skew H₂CO SA3 at β = 3, SC and PC, against #3310's
  differences (#4148); `q_and_u_each_sum_to_zero_at_beta_3_pc` is its
  fast representative (#4250).
- `fb-mcscf`'s
  `zeta_lxy_on_sa3_is_ts_mixed_difference_and_holds_its_four_lines`
  (`tests/device/zeta_terms_device.rs`), ζ's L_xy on `h2o_631g_sa3`
  against T's mixed difference, and its four lines (#4148);
  `zeta_lxy_on_sa2_is_ts_mixed_difference` is its fast representative.
- `fb-mcscf`'s
  `sa3_water_s_coupling_pieces_are_antisymmetric_through_the_pass_pc`
  (`tests/device/nevpt2_nac_antisymmetry_device.rs`), PC's QD-NEVPT2
  coupling pieces at every ordered pair of the SA3 water, its plan the SA
  solve and every pair, shared with `nevpt2_nac_device.rs`'s PC case
  (#4148); `nevpt2_coupling_device.rs`'s
  `h8_ring_pc_coupling_is_the_brute_force_and_the_differences` is its fast
  representative.
- `fb-mcscf`'s
  `sa3_water_s_d_cas_and_d_pt2_solve_under_the_root_gaps_tolerance_pc`
  (`tests/device/nevpt2_nac_device.rs`), PC's d^CAS and d^PT2 solves at
  each pair over `nevpt2_nac_antisymmetry_device.rs`'s PC plan, moved with
  it (#4148); `nevpt2_coupling_device.rs`'s
  `h8_ring_pc_coupling_is_the_brute_force_and_the_differences` is its fast
  representative.
- `fb-mcscf`'s `every_walk_over_streamed_cv_and_vc_is_the_resident_walk`
  (`tests/device/nevpt2_streamed_device.rs`), every reverse walk over B_cv
  and B_vc streamed against the resident walk (#4148);
  `nevpt2_streamed_bars_device.rs`'s
  `the_streamed_bars_are_the_whole_lambda_in_one_slot_and_in_runs` is its
  fast representative.
- `fb-mcscf`'s `the_a2_coordinates_populate_the_goldens_empty_perturbers`
  (`tests/device/nevpt2_sc_empty_nh3_device.rs`), SC's empty perturbers
  across the one-root Hessian of the ammonia golden along its A2
  coordinates (#4148); `nevpt2_sc_hvp_empty_device.rs`'s
  `the_rays_limit_matches_the_second_difference` is its fast
  representative.
- `fb-mcscf`'s `each_classs_product_matches_the_difference_of_its_bars`
  (`tests/device/nevpt2_sc_hvp_device.rs`,
  `tests/device/nevpt2_pc_hvp_device.rs`), each SC class's and each PC
  class's Hessian-vector product against the difference of its bars
  (#4148, PC's #4103); `nevpt2_pc_hvp_walk_device.rs`'
  `the_whole_walk_is_symmetric` stays in the gate for PC's; `fb-steps`'
  `the_sc_hessian_of_skew_formaldehyde_in_turned_coordinates_matches_the_reference`
  is its fast representative.
- `fb-mcscf`'s `each_classs_product_is_symmetric`
  (`tests/device/nevpt2_sc_hvp_device.rs`,
  `tests/device/nevpt2_pc_hvp_device.rs`), each SC and each PC class's
  product symmetric (#4148, PC's #4103); `nevpt2_pc_hvp_walk_device.rs`'
  `the_whole_walk_is_symmetric` stays in the gate for PC's; `fb-steps`'
  `the_sc_hessian_of_skew_formaldehyde_in_turned_coordinates_matches_the_reference`
  is its fast representative.
- `fb-mcscf`'s `the_whole_walk_is_symmetric_and_matches_the_second_difference`
  (`tests/device/nevpt2_sc_hvp_device.rs`), SC's whole walk symmetric and
  against its committed second difference (#4103); `fb-steps`'
  `the_sc_hessian_of_skew_formaldehyde_in_turned_coordinates_matches_the_reference`,
  whose chain walks the same SC product, is its fast representative.
- `fb-mcscf`'s `the_rotations_are_their_central_differences`
  (`tests/device/rotation_device.rs`), the CASSCF Hessian's rotated F^[x],
  E_xy and explicit pieces against their central differences at the
  stretched water's four averages, which `sa_terms`' z_o, held to its
  fixtures there, is built from (#4148); `sa_terms_device.rs`'s
  `lxl_and_lxf_are_the_fixtures_and_linear_in_the_weights` is its fast
  representative.
- `fb-mcscf`'s `the_body_at_rho_is_the_roots_exy_and_affine_in_rho`
  (`tests/device/casscf_hessian_roots_device.rs`),
  `fb_mcscf::df_hessian::body` at a QD state's ρ on (0.5, 0.5)'s point
  against the roots' E_xy, and affine in ρ (#4148);
  `the_cp_columns_alone_are_the_responses_columns` is its fast
  representative.
- `fb-mcscf`'s
  `the_e_rho_share_is_the_roots_response_at_one_hot_and_linear_in_rho`
  (`tests/device/casscf_hessian_roots_device.rs`), E_ρ's share on (0.5,
  0.5)'s point at one-hot ρ against the root's response, and linear in ρ
  (#4148); `the_cp_columns_alone_are_the_responses_columns` is its fast
  representative.
- `fb-mcscf`'s `the_body_takes_zetas_shares_and_nothing_else_sees_zeta`
  (`tests/device/casscf_hessian_roots_device.rs`), ζ's shares from
  `body_with_zeta`'s one pass on `h2o_631g_sa3`'s root 1 against their
  committed differences, and nothing else moved by ζ (#4148);
  `the_cp_columns_alone_are_the_responses_columns` is its fast
  representative.
- `fb-mcscf`'s
  `the_qd_walk_at_one_root_scores_its_partners_as_the_one_state_walk`
  (`tests/device/nevpt2_sc_hvp_empty_device.rs`), SC's QD walk at one root
  scoring its empty-perturber partners as the one-state walk does (#4148);
  `the_rays_limit_matches_the_second_difference` is its fast
  representative.
- `fb-mcscf`'s
  `a_proportional_partner_is_accepted_and_a_generic_one_scored`
  (`tests/device/nevpt2_sc_hvp_empty_device.rs`), a proportional
  empty-perturber partner accepted and a generic one scored (#4148);
  `the_rays_limit_matches_the_second_difference` is its fast
  representative.
- `fb-mcscf`'s `with_no_empty_perturber_a_partner_changes_nothing`
  (`tests/device/nevpt2_sc_hvp_empty_device.rs`), a partner where no
  perturber is empty, changing nothing (#4148);
  `the_rays_limit_matches_the_second_difference` is its fast
  representative.
- `fb-mcscf`'s
  `the_qd_walk_at_one_root_takes_the_rays_limit_as_the_one_state_walk`
  (`tests/device/nevpt2_sc_hvp_empty_device.rs`), SC's QD walk at one root
  taking the ray's limit as the one-state walk does (#4148);
  `the_rays_limit_matches_the_second_difference` is its fast
  representative.
- `fb-mcscf`'s `eight_classes_are_block2s_whole_and_in_batches_of_three`
  (`tests/device/nevpt2_pc_device.rs`), PC's eight classes on the goldens
  against block2's, whole and in batches of three (#4148);
  `nevpt2_qd_device.rs`'s
  `pc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies` is
  its fast representative.
- `fb-mcscf`'s `eight_classes_are_pyscfs_whole_and_in_batches_of_three`
  (`tests/device/nevpt2_sc_device.rs`), SC's eight classes on the goldens
  against PySCF's, whole and in batches of three (#4148);
  `nevpt2_qd_device.rs`'s
  `sc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies` is
  its fast representative.
- `fb-mcscf`'s
  `pcs_product_is_the_difference_of_its_adjoint_and_symmetric`
  (`tests/device/nevpt2_pc_hessian_product_device.rs`), the PC Hessian
  product against the difference of its adjoint, and symmetric (#4148);
  `nevpt2_pc_hvp_walk_device.rs`'s `the_whole_walk_is_symmetric` is its
  fast representative.
- `fb-mcscf`'s `every_chunk_reads_one_store`
  (`tests/device/nevpt2_pc_hessian_product_chunks_device.rs`),
  `pc_hessian_product` taken in three chunks symmetric and the one
  chunk's product, every chunk over one store of the base walks' matrices
  (#4201); `nevpt2_pc_hvp_walk_device.rs`'s `the_whole_walk_is_symmetric`
  is its fast representative.
- `fb-mcscf`'s `every_qd_chunk_reads_one_store`
  (`tests/device/nevpt2_pc_hessian_product_chunks_device.rs`),
  `qd_pc_hessian_product` the same on the water SA2 (#4201);
  `nevpt2_qd_hessian_product_device.rs`'s
  `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` is its
  fast representative.
- `fb-mcscf`'s
  `the_qd_pc_product_is_symmetric_at_unequal_weights_and_a_thin_kept`
  (`tests/device/nevpt2_pc_qd_product_symmetry_device.rs`),
  `qd_pc_hessian_product` on the water SA3 at (0.5, 0.3, 0.2) and a floor
  of 3e-7 symmetric within 1e-12 of its largest pairing (#4218);
  `nevpt2_qd_hessian_product_device.rs`'s
  `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` is its
  fast representative.
- `fb-mcscf`'s
  `the_degenerate_pairs_weight_slot_is_the_products_other_way_round`
  (`tests/device/nevpt2_pc_qd_degenerate_weight_slot_device.rs`),
  `degenerate_terms`' weight slot at a QD state against the product
  along the slot alone at the pair's turned point (#4275);
  `nevpt2_qd_hessian_product_device.rs`'s
  `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` is its
  fast representative.
- `fb-mcscf`'s `the_qd_product_is_the_difference_of_the_adjoint`
  (`tests/device/nevpt2_qd_hessian_product_fd_device.rs`),
  `qd_sc_hessian_product` on the water SA2 against the five-point
  difference of the adjoint (#4090) (#4148);
  `nevpt2_qd_hessian_product_device.rs`'s
  `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` is its
  fast representative.
- `fb-mcscf`'s `the_qd_pc_product_is_the_difference_of_the_adjoint`
  (`tests/device/nevpt2_qd_pc_hessian_product_fd_device.rs`),
  `qd_pc_hessian_product` on the water SA2 against the five-point
  difference of the adjoint over PC's pair walk (#3362);
  `nevpt2_qd_hessian_product_device.rs`'s
  `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` is its
  fast representative.
- `fb-mcscf`'s
  `the_qd_pc_product_is_symmetric_follows_the_root_signs_and_one_root_is_pcs`
  (`tests/device/nevpt2_qd_hessian_product_device.rs`),
  `qd_pc_hessian_product` symmetric over pairs of directions with weight
  slots, covariant in a root's sign, its refusals, and at one root
  `pc_hessian_product` (#3362); the same file's
  `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` is its
  fast representative.
- `fb-mcscf`'s
  `at_the_symmetric_point_the_weight_slot_is_the_difference_with_partners_in_play`
  (`tests/device/nevpt2_qd_partner_weight_device.rs`),
  `qd_sc_hessian_product`'s weight slot on the unmixed, symmetric water
  SA2, partners in play at an empty tuple, against the five-point
  difference along ẇ (#4231); `nevpt2_qd_hessian_product_device.rs`'s
  `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` is its
  fast representative.
- `fb-mcscf`'s
  `the_qd_adjoint_tangent_is_linear_in_w_and_one_root_is_the_single_states`
  (`tests/device/nevpt2_qd_adjoint_tangent_device.rs`), `qd_adjoint_tangent`
  on the water SA2 linear in W, and at one root of weight 1 the one-state
  `adjoint_tangent` (#4242); `qd_sc_hessian_product` takes its tangent
  through the same call, and `nevpt2_qd_hessian_product_device.rs`'s
  `the_qd_product_is_symmetric_and_its_weight_slot_the_difference` is its
  fast representative.
- `fb-mcscf`'s
  `the_dynamic_qd_lagrangian_is_stationary_with_the_weights_moving_sc_and_pc`
  (`tests/device/nevpt2_qd_lagrangian_dynamic_stationarity_device.rs`),
  the dynamically weighted QD Lagrangian stationary with the weights
  moving, SC and PC (#4148);
  `nevpt2_qd_lagrangian_stationarity_device.rs`'s
  `the_qd_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_pc`
  is its fast representative.
- `fb-mcscf`'s `the_product_is_linear_in_w`
  (`tests/device/nevpt2_qd_hvp_device.rs`,
  `tests/device/nevpt2_pc_qd_hvp_device.rs`,
  `tests/device/nevpt2_qd_hvp_empty_device.rs`), the QD products linear in
  W, SC-QD's, PC-QD's and the SC-QD product with empty tuples' (all three
  under one name, which the check matches cases by);
  `nevpt2_pc_qd_hvp_device.rs`'
  `at_one_root_and_unit_weight_it_is_the_class_product` and
  `nevpt2_qd_hvp_empty_device.rs`'
  `the_rays_limit_through_the_couplings_matches_the_second_difference`
  stay in the gate beside (#4148);
  `at_one_root_and_unit_weight_it_is_class_energies_hvp`, in
  `nevpt2_qd_hvp_device.rs`, is its fast representative.
- `fb-mcscf`'s
  `the_products_match_the_difference_of_the_bars_and_are_symmetric`
  (`tests/device/nevpt2_qd_hvp_device.rs`,
  `tests/device/nevpt2_pc_qd_hvp_device.rs`), the SC-QD and PC-QD products
  against the difference of their bars, and symmetric;
  `nevpt2_pc_qd_hvp_device.rs`'
  `at_one_root_and_unit_weight_it_is_the_class_product` stays in the gate
  beside (#4148); `at_one_root_and_unit_weight_it_is_class_energies_hvp`,
  in `nevpt2_qd_hvp_device.rs`, is its fast representative.
- `fb-mcscf`'s `with_no_empty_tuple_the_partnered_call_is_the_call`
  (`tests/device/nevpt2_qd_hvp_device.rs`), the SC-QD partnered call with
  no empty tuple against the plain call (#4148);
  `at_one_root_and_unit_weight_it_is_class_energies_hvp` is its fast
  representative.
- `fb-mcscf`'s
  `the_product_on_the_sphere_is_the_rayleigh_functionals_hessian`
  (`tests/device/nevpt2_hessian_product_device.rs`), `sc_hessian_product`
  on the sphere against the Rayleigh functional's Hessian (#3994) (#4148);
  `the_assembly_is_symmetric_and_its_rotation_terms_are_the_hosts` is its
  fast representative.
- `fb-mcscf`'s `the_adjoints_tangent_is_the_difference_of_the_adjoint`
  (`tests/device/nevpt2_hessian_product_device.rs`), the adjoint's tangent
  against the difference of the adjoint (#4148);
  `the_assembly_is_symmetric_and_its_rotation_terms_are_the_hosts` is its
  fast representative.
- `fb-mcscf`'s
  `the_kept_spans_rotation_matches_the_difference_at_a_raised_floor`
  (`tests/device/nevpt2_pc_hvp_walk_device.rs`), PC's walk with the kept
  span's rotation against the difference at a raised floor (#4148);
  `the_whole_walk_is_symmetric` is its fast representative.
- `fb-mcscf`'s `sir_sr_and_si_match_the_difference_of_their_bars`
  (`tests/device/nevpt2_pc_hvp_walk_device.rs`), PC's Sir, Sr and Si
  products against the difference of their bars (#4148);
  `the_whole_walk_is_symmetric` is its fast representative.
- `fb-mcscf`'s `the_whole_walks_curvature_matches_the_second_difference`
  (`tests/device/nevpt2_pc_hvp_walk_device.rs`), PC's whole walk's
  curvature against its second difference (#4148);
  `the_whole_walk_is_symmetric` is its fast representative.
- `fb-mcscf`'s `h8_ring_sc_pieces_false_is_the_pieces_total`
  (`tests/device/nevpt2_coupling_device.rs`), the ring's SC `[nac] pieces
  = false` total against the three passes' (#4148);
  `h8_ring_pc_coupling_is_the_brute_force_and_the_differences` is its fast
  representative.
- `fb-mcscf`'s `dynamically_weighted_pairs_at_beta_3_are_the_differences`
  (`tests/device/nevpt2_coupling_device.rs`), the dynamically weighted
  QD-NEVPT2 coupling of the skew H₂CO SA3 at β = 3, every pair, SC and PC,
  against #3310's differences (#4148); `fb-steps`'
  `qd_nevpt2_dw_nac_example` (`tests/device/examples.rs`), the dynamically
  weighted coupling's example through the binary, is its fast
  representative.
- `fb-mcscf`'s `each_class_in_batches_of_three_is_itself_whole`
  (`tests/device/nevpt2_pc_adjoint_device.rs`,
  `tests/device/nevpt2_sc_adjoint_device.rs`), each PC and SC class's
  reverse in batches of three against itself whole (one name in both
  files) (#4148);
  `the_whole_calls_bars_match_the_difference_of_the_energy`, in
  `nevpt2_pc_adjoint_device.rs`, is its fast representative.
- `fb-mcscf`'s `the_fixed_walk_at_its_own_multipliers_is_the_reverse`
  (`tests/device/nevpt2_pc_adjoint_device.rs`), PC's fixed walk at its own
  multipliers against the reverse (#3985) (#4148);
  `the_whole_calls_bars_match_the_difference_of_the_energy` is its fast
  representative.
- `fb-mcscf`'s
  `weighted_formaldehyde_sa2_states_are_the_richardson_values`
  (`tests/device/nevpt2_qd_device.rs`), every QD state's gradient of
  H₂CO's SA2 at 0.7/0.3 against the Richardson values (#4148);
  `h8_ring_sa3_states_are_the_richardson_values` is its fast
  representative.
- `fb-mcscf`'s `the_diagonal_then_each_pair_is_the_whole_call`
  (`tests/device/nevpt2_qd_device.rs`), the QD effective Hamiltonian's
  diagonal then each pair against the whole call (#4148);
  `h8_ring_sa3_states_are_the_richardson_values` is its fast
  representative.
- `fb-mcscf`'s
  `pc_bars_match_the_difference_of_e_w_along_the_integrals_and_each_root`
  (`tests/device/nevpt2_qd_functional_device.rs`), E[W]'s PC bars against
  the difference of E[W] along the integrals and each root (#4148);
  `at_one_root_of_weight_one_it_is_sc_adjoint_over_either_walk` is its
  fast representative.
- `fb-mcscf`'s
  `sc_bars_match_the_difference_of_e_w_with_and_without_a_frozen_core`
  (`tests/device/nevpt2_qd_functional_device.rs`), E[W]'s SC bars against
  its difference, with and without a frozen core (#4148);
  `at_one_root_of_weight_one_it_is_sc_adjoint_over_either_walk` is its
  fast representative.
- `fb-mcscf`'s `each_weight_bar_is_the_difference_of_e_w_in_that_weight`
  (`tests/device/nevpt2_qd_functional_device.rs`), each weight's bar
  against the difference of E[W] in that weight (#4148);
  `at_one_root_of_weight_one_it_is_sc_adjoint_over_either_walk` is its
  fast representative.
- `fb-mcscf`'s `lambda_on_the_host_by_row_runs_is_lambda_whole_on_gpu0`
  (`tests/device/nevpt2_lambda_host_device.rs`), Λ on the host by row runs
  against Λ whole on gpu0 (#4148); `nevpt2_lambda_target_device.rs`'s
  `every_walk_onto_the_block_bars_by_rows_is_onto_the_whole_lambda` is its
  fast representative.
- `fb-steps`' `the_narrowest_batches_and_two_gpus_give_the_plain_gradient`
  (`tests/device/ccsd_gradient_device.rs`), `[ccsd]` with `[gradient]` on
  water with its core frozen at the least `[ccsd]` and `[eri]
  mem_per_gpu` and on two logical GPUs of one card against the plain run
  (#2830); `waters_gradient_with_its_core_frozen_matches_the_reference` is
  its family's representative. `tests/device/mp2_gradient_device.rs`'
  case of the same name, the MP2 gradient's placements, reads the switch
  too (#4103), its own representative there the MP2 gradient of water
  against its reference.
- `fb-steps`' `two_logical_gpus_and_the_narrowest_blocks_give_the_plain_runs_lambda`
  (`tests/device/ccsd_lambda_device.rs`), water's λ on two logical GPUs of
  one card and at the least `[ccsd] mem_per_gpu` against the plain run
  (#2830); `water_with_all_electrons_matches_pyscfs_lambda` is its
  family's representative.
- `fb-steps`' `h8_ring_sc_coupling_is_the_brute_force_and_the_differences`
  (`tests/device/qd_nevpt2_nac_device.rs`), the QD-NEVPT2 coupling's chain
  run over the H₈ ring's every pair at SC against both oracles (#2830);
  its numbers are `fb-mcscf`'s, and `fb-mcscf`'s
  `h8_ring_pc_coupling_is_the_brute_force_and_the_differences`
  (`tests/device/nevpt2_coupling_device.rs`), the same ring at PC, is its
  representative (#4250).
- `fb-steps`' `casscf_sa_hessian_example` (`tests/device/examples.rs`),
  `casscf_sa_hessian.toml` through the binary, a root of water's (0.7,
  0.3) average (#2830); `casscf_hessian_device.rs`'
  `a_partly_equal_averages_total_matches_the_fixture`, a state-averaged
  root's Hessian through the same steps, is its representative.
- `fb-steps`' `two_gpus_of_one_card_and_forced_batches_give_one_gpus_hessian`
  (`tests/device/hessian_device.rs`), `[scf]` with `[hessian]` on two
  logical GPUs of one card and at forced batches against one GPU's plain
  run (#2830); `the_skew_water_in_cc_pvdz_matches_pyscf` is its family's
  representative.
- `fb-steps`' `the_default_screen_keeps_the_hessian_and_u_sums_to_zero_over_the_atoms`
  (`tests/device/hessian_device.rs`), the stretched water dimer's Hessian
  at the default `[eri] schwarz_threshold` against the unscreened one, and
  U's sum over the atoms (#2830); `the_skew_water_in_cc_pvdz_matches_pyscf`,
  the Hessian at the default screen, is its representative (#4103).
- `fb-steps`' `the_waters_e1_fit_terms_match_the_reference`
  (`tests/device/df_cubic_device.rs`), the fit's E1 terms against the
  reference and again at the least width found by bisection, several runs
  (#4250, the push gate's trim); `cubic_device.rs`'
  `the_skew_water_matches_the_hessians_difference`, the whole cubic with
  its fit part, is its family's representative (#4103).
- `fb-steps`' `carbon_monoxides_gradient_matches_the_reference`
  (`tests/device/ccsd_gradient_device.rs`), the CCSD gradient of carbon
  monoxide in cc-pVTZ, f shells reached, both cores frozen (#4250);
  `waters_gradient_matches_the_reference` is its family's representative.
- `fb-steps`' `the_key_gives_the_fitted_passes_hessian_on_one_and_two_gpus_and_forced`
  (`tests/device/explicit_orbital_hessian_device.rs`), the MP2 Hessian's
  key on one GPU, two logical GPUs and at the forced limit against the key
  off, four Hessians (#4250); `mp2_hessian_device.rs`'
  `waters_hessian_matches_the_reference`, the total over every part, is
  its family's representative (#4103).
- `fb-steps`' `two_logical_gpus_give_one_gpus_energy`
  (`tests/device/ccsd_device.rs`), water's CCSD on two logical GPUs of one
  card against one, at the widest and the least grant, four CCSDs (#4250);
  `water_with_all_electrons_matches_pyscf` is its family's representative.
- `fb-steps`' `the_default_scf_tolerances_keep_the_gradient`
  (`tests/device/gradient_device.rs`), the stretched water dimer's
  gradient at the default `[scf]` tolerances against the tight ones, two
  runs and a Hessian (#4250); `water_in_cc_pvdz_matches_pyscf` is its
  family's representative (#4103).
- `fb-steps`' `waters_loaded_one_electron_cubic_gives_the_same_cubic`
  (`tests/device/cubic_files_device.rs`), `one_electron_cubic`'s round trip
  (#2830); `waters_cubic_round_trips_through_its_files` is its family's
  representative.
- `fb-steps`' `waters_loaded_cubic_response_gives_the_same_cubic`
  (`tests/device/cubic_files_device.rs`), `cubic_response`'s round trip
  (#2830); `waters_cubic_round_trips_through_its_files` is its family's
  representative.
- `fb-mcscf`'s `a_two_column_block_pass_against_one_column_with_b_mostly_streamed`
  (`tests/device/hessian_block_pass_timing_device.rs`), the orbital
  Hessian's product at one column against two over a lent block on gly5
  in cc-pVDZ / cc-pVDZ-JKFIT with B mostly streamed, a timing printed and
  read by hand (#4164), checking none;
  `relaxed_hessian_blocks_device.rs`'
  `the_block_and_the_coupled_product_are_the_relaxed_hessians`, the block
  against its columns alone, is its family's representative.
- `fb-mcscf`'s `defining_conditions_at_unequal_weights`
  (`tests/device/nevpt2_qd_hessian_tangents_device.rs`), the QD tangent's
  defining conditions at the water's (0.5, 0.3, 0.2), its CP columns a
  block solve at random right-hand sides, a second SA solve (#4015);
  `defining_conditions_at_equal_weights`, the same conditions at equal
  weights, is its fast representative.
- `fb-mcscf`'s `kappa_oo_takes_the_weight_slot`
  (`tests/device/nevpt2_qd_hessian_tangents_device.rs`), the same
  conditions at the water's (0.5, 0.3, 0.2) with a seeded weight slot ẇ,
  f^SA's change along it the ẇ-weighted sum of its values at the roots' one-hot weights (#4158);
  `defining_conditions_at_equal_weights` is its fast representative.
- `fb-mcscf`'s `refusals`
  (`tests/device/nevpt2_qd_hessian_tangents_device.rs`), `qd_tangents`'
  refusals on constructed inputs at the equal-weight point (#4015);
  `defining_conditions_at_equal_weights`, over the same plan, is its fast
  representative.
- `fb-mcscf`'s `the_derivatives_are_the_fixtures`
  (`tests/device/derivative_device.rs`), `fb_mcscf::derivative`'s F^[x]
  and right-hand sides on `casscf_hessian.json`'s stretched water against
  the fixture, every case in one run; the CASSCF Hessian's stacks, which
  hold the same F^[x] and right-hand sides at the same bar, stay in the
  gate (#4103); `casscf_hessian_roots_device.rs`'
  `a_state_averages_root_matches_the_fixture` is its fast representative.
- `fb-mcscf`'s `skew_formaldehyde_sa3_combination_is_the_pairs_couplings`
  (`tests/device/nac_device.rs`), the skew H₂CO SA-3's ordered pairs as
  combinations against each pair's coupling and a random T over three
  roots; the same checks on the SA-2 stay in the gate (#4103);
  `formaldehyde_sa2_combination_is_the_pairs_couplings` is its fast
  representative.
- `fb-mcscf`'s `stretched_water_lambda_matches_the_fixture`
  (`tests/device/zvectors_device.rs`), the CP-CASSCF block solve's λ on
  the stretched water against `casscf_hessian.json`, its Θ by hand and the
  excited root refused, the refusal's only push case; the CASSCF Hessian's
  response, the same solve's λ^x at the same bar, stays in the gate
  (#4103); `casscf_hessian_roots_device.rs`'
  `a_state_averages_root_matches_the_fixture` is its fast representative.
- `fb-mcscf`'s `the_connection_terms_are_the_fixtures`
  (`tests/device/exy_device.rs`), `fb_mcscf::exy`'s connection terms on
  the stretched water against the fixture, root after root in one body;
  the CASSCF Hessian's E_xy, which sums them, stays in the gate (#4103);
  `casscf_hessian_roots_device.rs`'
  `a_state_averages_root_matches_the_fixture` is its fast representative.
- `fb-mcscf`'s
  `nh3_sc_hessians_a1_rows_match_the_golden_and_its_a1_a2_block_is_zero`
  (`tests/device/nevpt2_sc_nh3_rows_device.rs`), the one-root SC-NEVPT2
  Hessian's A′ rows of `nh3_cs_sto3g` composed at the layer against the
  golden, its A′ × A″ block zero; the same single-state assembly through
  the chain stays in the gate (#4103); `fb-steps`'
  `the_sc_hessian_of_skew_formaldehyde_in_turned_coordinates_matches_the_reference`
  is its fast representative.
- `fb-mcscf`'s
  `a_kets_product_with_its_bra_matches_the_difference_of_its_bars`
  (`tests/device/nevpt2_pc_couplings_hvp_device.rs`), PC's class product
  of a ket with its bras on `h6_631g_sa2` against the five-point
  difference of its walk; the PC-QD Hessian's chain, whose product takes
  the same class products with bras, stays in the gate (#4103);
  `fb-steps`'
  `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its
  fast representative.
- `fb-mcscf`'s `builders_by_core_rows_are_the_resident_builders`
  (`tests/device/nevpt2_builders_streamed_device.rs`), the builders and
  SC's adjoint with B_cv, B_vc and B_cc streamed by core rows against the
  resident ones, the only push case of `builders_streamed` and
  `sc_adjoint_streamed`; the streamed bars they write onto stay in the
  gate (#4103); `nevpt2_streamed_bars_device.rs`'
  `the_streamed_bars_are_the_whole_lambda_in_one_slot_and_in_runs` is its
  fast representative.
- `fb-mcscf`'s
  `the_footprint_bounds_the_peak_and_the_budget_gives_the_whole_runs_energies`
  (`tests/device/nevpt2_sc_device.rs`), SC-NEVPT2's footprint against its
  peak behind sentinel doubles and the budget's run against the whole
  run's energies, the footprint's only push case; SC's class energies on
  the goldens stay in the gate (#4103); `nevpt2_qd_device.rs`'
  `sc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies` is
  its fast representative.
- `fb-mcscf`'s `the_skeleton_is_the_second_difference_of_its_functional`
  (`tests/device/adjoint_xy_device.rs`), every element of Φ against the
  committed second difference of its functional; the skeleton's symmetry
  and its value at the CASSCF adjoint stay in the gate (#4103);
  `at_the_casscf_adjoint_the_skeleton_is_e_xy_less_its_curvature` is its
  fast representative.
- `fb-mcscf`'s `the_explicit_pieces_are_the_fixtures`
  (`tests/device/hessian_explicit_device.rs`),
  `fb_mcscf::hessian_explicit`'s pieces on the stretched water against the
  fixture, one step a call; the CASSCF Hessian's explicit pass, which runs
  them, stays in the gate (#4103); `casscf_hessian_roots_device.rs`'
  `a_state_averages_root_matches_the_fixture` is its fast representative.
- `fb-mcscf`'s
  `pc_couplings_bars_match_the_difference_along_the_shared_fields_and_each_root`
  (`tests/device/nevpt2_qd_adjoint_device.rs`), PC's QD couplings' bars
  against the difference along the shared fields and each root (#4103);
  `pc_at_one_root_and_unit_weight_it_is_class_energies_adjoint` is its
  fast representative.
- `fb-mcscf`'s `the_eliminated_pairs_term_is_the_fixtures`
  (`tests/device/root_rotation_device.rs`), the eliminated pairs' term at
  the five state averages against the fixture; the CASSCF Hessian's
  rotation term at equal weights stays in the gate (#4103);
  `casscf_hessian_roots_device.rs`'
  `an_equal_pairs_root_matches_the_fixture` is its fast representative.
- `fb-mcscf`'s `stretched_water_roots_and_mixes_match_the_fixture`
  (`tests/device/lagrangian_device.rs`), the stretched water's roots at
  three averages and two mixes against the fixture (#4103);
  `formaldehyde_sa2_roots_match_pyscfs_sacasscf` is its fast
  representative.
- `fb-mcscf`'s `h6_sa2_states_are_the_richardson_values`
  (`tests/device/nevpt2_qd_device.rs`), H6's SA-2 QD states against their
  Richardson values (#4103);
  `h8_ring_sa3_states_are_the_richardson_values` is its fast
  representative.
- `fb-mcscf`'s `each_classs_bars_match_the_difference_of_its_energy`
  (`tests/device/nevpt2_sc_adjoint_device.rs`), each SC class's bars
  against the difference of its energy (#4103);
  `the_whole_calls_bars_match_the_difference_of_the_energy` is its fast
  representative.
- `fb-mcscf`'s `water_sc_and_pc_gradients_are_the_richardson_values`
  (`tests/device/nevpt2_gradient_device.rs`), water's SC and PC gradients
  against their Richardson values (#4103);
  `formaldehyde_sc_and_pc_gradients_are_the_richardson_values` is its fast
  representative.
- `fb-mcscf`'s
  `water_sc_and_pc_gradients_with_a_frozen_core_are_the_richardson_values`
  (`tests/device/nevpt2_gradient_device.rs`), the same with a frozen core,
  the frozen core's only push case of the gradient (#4103);
  `formaldehyde_sc_and_pc_gradients_are_the_richardson_values` is its fast
  representative.
- `fb-steps`' `the_water_cations_loaded_scf_holds_its_fock_matrix`
  (`tests/device/scf_files_device.rs`), the water cation's doublet SCF
  written and loaded, its `fock.npy` bitwise, the open shell's only push
  load (#4103); `waters_loaded_scf_gives_the_same_gradient` is its fast
  representative.
- `fb-steps`' `waters_loaded_df_cubic_gives_the_same_cubic`
  (`tests/device/cubic_files_device.rs`), water's fit parts written and
  loaded, the cubic after them at its bar (#4103);
  `waters_cubic_round_trips_through_its_files` is its fast representative.
- `fb-steps`' `waters_casscf_gradient_round_trips_through_its_files`
  (`tests/device/casscf_gradient_files_device.rs`), the CASSCF's
  `gradient` written and loaded, and its record refused at another root
  and at `dynamic_weights_beta`, the step's only push round trip (#4103);
  `waters_casscf_response_round_trips_through_its_files` is its fast
  representative.
- `fb-steps`' `waters_casscf_nac_round_trips_through_its_files`
  (`tests/device/casscf_gradient_files_device.rs`), the CASSCF's `nac`
  written and loaded, and its record refused at another `mult_ediff`, the
  step's only push round trip (#4103);
  `waters_casscf_response_round_trips_through_its_files` is its fast
  representative.
- `fb-steps`' `waters_casscf_df_gradient_round_trips_through_its_files`
  (`tests/device/casscf_gradient_files_device.rs`), the CASSCF's
  `df_gradient` written and loaded, the step's only push round trip
  (#4103); `waters_casscf_response_round_trips_through_its_files` is its
  fast representative.
- `fb-steps`' `waters_loaded_orthogonalizer_gives_the_same_energy`
  (`tests/device/orthogonalizer_metric_files_device.rs`), water's X
  written and loaded, the SCF from it at the chain's bar, the
  orthogonalizer's only push round trip (#4103);
  `waters_loads_without_a_write_read_into_the_staging` is its fast
  representative.
- `fb-steps`' `waters_loaded_metric_gives_the_same_energy`
  (`tests/device/orthogonalizer_metric_files_device.rs`), water's (P|Q)
  written and loaded, one file a GPU, the metric's only push round trip
  (#4103); `waters_loads_without_a_write_read_into_the_staging` is its
  fast representative.
- `fb-steps`' `sync_stages_times_the_loop_by_stage`
  (`tests/device/chain_device.rs`), the loop timed by stage under
  synchronized stages against the thread's time, its only push case
  (#4103); `waters_energy_matches_the_recorded_one` is its fast
  representative.
- `fb-steps`'
  `the_skew_waters_response_groups_match_the_reference_and_their_widths`
  (`tests/device/cubic_response_device.rs`), the cubic's response groups
  against the reference and at the least widths (#4103);
  `cubic_device.rs`' `the_skew_water_matches_the_hessians_difference` is
  its fast representative.
- `fb-steps`' `the_hessian_steps_report_their_phases`
  (`tests/device/mp2_hessian_scopes_device.rs`), the MP2 Hessian's steps'
  phase rows, their only push case (#4103); `mp2_hessian_device.rs`'
  `waters_hessian_matches_the_reference` is its fast representative.
- `fb-steps`' `waters_loaded_df_hessian_gives_the_same_hessian`
  (`tests/device/mp2_hessian_device.rs`), the MP2 `df_hessian` written and
  loaded, its only push round trip (#4103);
  `waters_mp2_hessian_round_trips_through_its_files` is its fast
  representative.
- `fb-steps`' `waters_loaded_mp2_hessian_response_gives_the_same_hessian`
  (`tests/device/mp2_hessian_device.rs`), the MP2 Hessian's response part
  written and loaded, its only push round trip (#4103);
  `waters_mp2_hessian_round_trips_through_its_files` is its fast
  representative.
- `fb-steps`'
  `waters_loaded_mp2_hessian_amplitudes_gives_the_same_hessian`
  (`tests/device/mp2_hessian_device.rs`), the MP2 Hessian's amplitudes'
  part written and loaded, its only push round trip (#4103);
  `waters_mp2_hessian_round_trips_through_its_files` is its fast
  representative.
- `fb-steps`' `waters_loaded_store_gives_the_same_hessian`
  (`tests/device/hessian_shell_device.rs`), water's shell store written
  and loaded, its only push round trip (#4103); `hessian_files_device.rs`'
  `waters_hessian_round_trips_through_its_files` is its fast
  representative.
- `fb-steps`' `waters_loaded_hessian_response_gives_the_same_hessian`
  (`tests/device/hessian_response_files_device.rs`), `hessian_response`
  written and loaded and a bad record refused, its only push round trip
  (#4103); `hessian_files_device.rs`'
  `waters_hessian_round_trips_through_its_files` is its fast
  representative.
- `fb-steps`' `waters_loaded_one_electron_hessian_gives_the_same_hessian`
  (`tests/device/hessian_files_device.rs`), water's one-electron Hessian
  terms written and loaded, their only push round trip (#4103);
  `waters_hessian_round_trips_through_its_files` is its fast
  representative.
- `fb-steps`' `waters_loaded_df_hessian_gives_the_same_hessian`
  (`tests/device/hessian_files_device.rs`), water's explicit pass written
  and loaded, and a write and a load beside `[hessian] terms` refused, its
  only push round trip (#4103);
  `waters_hessian_round_trips_through_its_files` is its fast
  representative.
- `fb-steps`' `nevpt2_response_files_round_trip`
  (`tests/device/nevpt2_gradient_device.rs`), `nevpt2_response`'s files
  round-tripped on water's CAS(4,4), its only push round trip (#4103);
  `the_lagrangian_solves_passes_its_gate_and_its_energy_is_nevpt2s` is its
  fast representative.
- `fb-steps`' `two_logical_gpus_give_the_plain_runs_densities`
  (`tests/device/ccsd_density_device.rs`), the CCSD densities on two
  logical GPUs of one card against the plain run (#4103);
  `the_densities_round_trip_through_their_files` is its fast
  representative.
- `fb-steps`' `the_least_grant_gives_the_widest_runs_energy`
  (`tests/device/ccsd_device.rs`), water's CCSD at the least grant,
  `B̃_vv` streamed, against the widest run, the streamed path's only push
  case (#4103); `water_with_all_electrons_matches_pyscf` is its fast
  representative.
- `fb-steps`' `carbon_monoxide_with_its_cores_frozen_matches_pyscf`
  (`tests/device/ccsd_device.rs`), carbon monoxide's CCSD in cc-pVTZ with
  both cores frozen against PySCF's (#4103);
  `water_with_all_electrons_matches_pyscf` is its fast representative.
- `fb-steps`' `the_scf_densities_give_the_scfs_gradient`
  (`tests/device/ccsd_gradient_device.rs`), the CCSD gradient's steps from
  the SCF's densities against the DF-RHF gradient (#4103);
  `waters_gradient_matches_the_reference` is its fast representative.
- `fb-steps`' `the_two_electron_terms_round_trip_through_their_files`
  (`tests/device/ccsd_gradient_device.rs`), CCSD's `df_gradient` written
  and loaded, its only push round trip (#4103);
  `the_gradient_round_trips_through_its_files` is its fast representative.
- `fb-steps`' `water_cation_ibo_p2_localizes_like_pyscf`
  (`tests/device/open_localization_device.rs`), H₂O⁺'s IBOs at exponent 2
  against PySCF's (#4103); `ch2_triplet_ibo_p2_localizes_like_pyscf` is
  its fast representative.
- `fb-steps`' `water_cation_ibo_p4_localizes_like_pyscf`
  (`tests/device/open_localization_device.rs`), H₂O⁺'s IBOs at exponent 4
  against PySCF's (#4103); `ch2_triplet_ibo_p2_localizes_like_pyscf` is
  its fast representative.
- `fb-steps`' `ch2_triplet_ibo_p4_localizes_like_pyscf`
  (`tests/device/open_localization_device.rs`), the CH₂ triplet's IBOs at
  exponent 4 against PySCF's (#4103);
  `ch2_triplet_ibo_p2_localizes_like_pyscf` is its fast representative.
- `fb-steps`' `water_cation_p2_localizes_like_pyscf`
  (`tests/device/open_localization_device.rs`), H₂O⁺'s Pipek–Mezey
  orbitals at exponent 2 against PySCF's (#4103);
  `ch2_triplet_p2_localizes_like_pyscf` is its fast representative.
- `fb-steps`' `water_cation_p4_localizes_like_pyscf`
  (`tests/device/open_localization_device.rs`), H₂O⁺'s Pipek–Mezey
  orbitals at exponent 4 against PySCF's (#4103);
  `ch2_triplet_p2_localizes_like_pyscf` is its fast representative.
- `fb-steps`' `the_water_cation_writing_nothing_matches_pyscfs`
  (`tests/device/rohf_unwritten_device.rs`), the water cation's DF-ROHF
  writing nothing, its only push case (#4103); `rohf_device.rs`'
  `the_water_cations_doublet_matches_pyscfs` is its fast representative.
- `fb-steps`' `an_open_shells_pc_over_the_casscf_is_block2s`
  (`tests/device/nevpt2_device.rs`), an open shell's PC-NEVPT2 over its
  CASSCF through the steps against block2's golden (#4103); `fb-mcscf`'s
  `the_doublets_sc_and_pc_are_pyscfs_and_block2s` is its fast
  representative.
- `fb-steps`'
  `the_stretched_waters_exy_matches_the_fixture_in_runs_of_any_width`
  (`tests/device/casscf_hessian_device.rs`), the stretched water's E_xy
  against the fixture in runs of any width, two runs (#4103);
  `the_stretched_waters_hessian_matches_the_fixture` is its fast
  representative.
- `fb-steps`' `waters_loaded_mo_store_gives_the_same_hessian`
  (`tests/device/explicit_orbital_hessian_device.rs`), water's MO store
  written and loaded, and its load without the SCF refused, its only push
  round trip (#4103); `hessian_files_device.rs`'
  `waters_hessian_round_trips_through_its_files` is its fast
  representative.
- `fb-steps`' `waters_explicit_part_matches_the_dense_script`
  (`tests/device/mp2_df_hessian_device.rs`), the MP2 Hessian's explicit
  part against the dense script; the total, which sums it, stays in the
  gate (#4103); `mp2_hessian_device.rs`'
  `waters_hessian_matches_the_reference` is its fast representative.
- `fb-steps`'
  `waters_first_order_density_and_amplitudes_part_match_the_references`
  (`tests/device/mp2_hessian_amplitudes_device.rs`), the MP2 Hessian's
  first-order density and amplitudes' part against the references; the
  total, which sums it, stays in the gate (#4103);
  `mp2_hessian_device.rs`' `waters_hessian_matches_the_reference` is its
  fast representative.
- `fb-steps`'
  `waters_response_part_matches_the_dense_script_and_sums_symmetric`
  (`tests/device/mp2_hessian_response_device.rs`), the MP2 Hessian's
  response part against the dense script, its sums symmetric; the total,
  which sums it, stays in the gate (#4103); `mp2_hessian_device.rs`'
  `waters_hessian_matches_the_reference` is its fast representative.
- `fb-mcscf`'s `skew_formaldehyde_sa3_coupling_densities_match_pyscf`
  (`tests/device/nac_device.rs`), the skew H₂CO SA-3's six ordered pairs
  against PySCF's DF couplings, which pays for the SA-3's solve the slow
  cases beside it share (#4103); `fb-steps`' `casscf_nac_device.rs`'
  `skew_formaldehyde_coupling_matches_pyscfs_and_is_antisymmetric` is its
  fast representative.
- `fb-steps`' `the_default_screen_keeps_the_gradient`
  (`tests/device/gradient_device.rs`), the stretched water dimer's
  gradient at the default `[eri] schwarz_threshold` against the unscreened
  one, the screen's bound's only push case of a derivative (#4103);
  `water_in_cc_pvdz_matches_pyscf` is its fast representative.
- `fb-integrals`'
  `the_waters_fit_part_is_the_hessians_difference_along_one_coordinate`
  (`tests/device/rhf_cubic_fit_device.rs`), water's fit part of the cubic
  against the Hessian's difference along one coordinate (#4103, #3818);
  `fb-steps`' `cubic_device.rs`'
  `the_skew_water_matches_the_hessians_difference` is its fast
  representative.
- `fb-mcscf`'s `at_two_seeds_it_is_two_one_seed_calls`
  (`tests/device/nevpt2_qd_adjoint_device.rs`,
  `tests/device/nevpt2_qd_functional_device.rs`), SC-QD's couplings and
  E[W] backwards over two seeds in one walk against two one-seed calls
  (#4348 B1a, B1c-1; both under one name, which the check matches cases
  by); the QD chains in `fb-steps`, whose response walks every seed in
  one walk, stay in the gate (the gfx1200's gate, 2026-12-17);
  `nevpt2_qd_adjoint_device.rs`'
  `at_one_root_and_unit_weight_it_is_class_energies_adjoint` is its fast
  representative.
- `fb-mcscf`'s `pc_at_two_seeds_it_is_two_one_seed_calls`
  (`tests/device/nevpt2_qd_adjoint_device.rs`), PC-QD's couplings
  backwards over two seeds in one walk against two one-seed calls (#4348
  B1b); `pc_at_one_root_and_unit_weight_it_is_class_energies_adjoint` is
  its fast representative.
- `fb-mcscf`'s `reaches_the_gap_scaled_bar_past_the_roots_z_vectors`
  (`tests/device/zvector_woodbury_device.rs`), the transposed
  orientation's block solve under a coupling's gap-scaled tolerance past
  the roots' Z-vectors (the gfx1200's gate, 2026-12-17);
  `the_cp_orientation_reaches_its_bar_past_the_roots_z_vectors` is its
  fast representative.
- `fb-mcscf`'s `a_thin_kept_ket_is_refused_naming_its_state`
  (`tests/device/nevpt2_pc_qd_lift_device.rs`), PC-QD's lift refusing a
  ket kept too thin, naming its state (the gfx1200's gate, 2026-12-17);
  `a_block_is_refused_exactly_when_both_directions_pass` is its fast
  representative.
- `fb-mcscf`'s `the_reference_points_tangents_hold`
  (`tests/device/nevpt2_reference_point_device.rs`), the reference
  point's tangents against their differences (the gfx1200's gate,
  2026-12-17); `nevpt2_reference_point_hcn_device.rs`'
  `hcn_sto3gs_point_is_canonical_and_takes_its_tangents` is its fast
  representative.

libtest has no skipped state, so a returned case counts as passed; the
gate's line, not the count, is what says it did not run.

**The bar is read from the record** (#2293). A case's family's
representative is marked by this list, nowhere else: the case an item
names last before the word "representative". Every other cargo case the
list does not name is a gate-set case, and `devtools/test.py slow-cases`
names each one this host's latest nightly record times over 1.5 s
(`SLOW_BAR` in `devtools/metrics.py`; `--bar` moves it; the CUDA leg's
record, or with `--preset hip` the HIP leg's), slowest first,
and exits 1 when there is one (2 when no record carries case times). A
case is matched by its function name, the last part of its libtest
path, and a case whose function this checkout no longer defines is
passed over: renamed or removed since the record, it is no case to
move, and the next night times its successor. The night prints the
same list to its log after the record, and **a case on it fails the
night** (#2615). The times are the nightly's: debug, the slow cases
run, on the nightly's card, beside nothing else on it. A case it names
moves behind `fast_tests` and joins this list, becomes its family's
representative here, or gets faster. `#[ignore]` is
not used for this: tier 4 passes `--include-ignored`, so it would run
every slow case beside the device ones.

**A test binary has a budget too: 150 s of its gate-set cases** (#3897;
`BINARY_BUDGET` in `devtools/metrics.py`), half the push gate's 300 s
("Gates"), so a crate cannot grow past the gate one case under the bar
at a time. A binary's share is the sum of the seconds the same record
gives its gate-set cases, its families' representatives among them
(the gates run them) and the cases this checkout no longer defines
not.

**A method crate's test binary has 200 s** (#3911;
`METHOD_BINARY_BUDGET`, by package name: `fb-scf`, `fb-mp2`, `fb-cc`,
`fb-mcscf` and `fb-ci`, the crates a step's test may not call, the
integrals they wrap aside, `METHOD_CRATES` in `doc_check/tests/step_tests.rs`).
Numerics against a reference live in the crate that computes them
([`step.md`](step.md), "What the steps crate tests"), so its
device binary carries the method's checks. 200 s is two-thirds of the
push gate's 300 s, leaving 100 s for the share of `fb-steps` a
method-crate push runs beside it once #3898 cuts that share to the files
that drive the crate's steps. It holds `fb-mcscf`'s device binary with
about 15 s to spare: the 2026-12-13 night's debug seconds sum to 185 s
over its gate-set cases as this list reads them after #3919, and to 226 s
as it read them before. Every other binary keeps 150 s.

`devtools/test.py slow-cases` names each binary over its budget
with its sum, its budget and its five slowest gate-set cases, greatest sum first,
and exits 1 when there is one; the night prints the same after the
cases over the bar, and **a binary over its budget fails the night**.
It is cut by moving cases behind `fast_tests`, as above, or by making
them faster; the times are the nightly's, so its debug build is what
the budget measures, not the push gate's clock.

## Selection: the workspace graph is the selection graph

The gates run only what the diff can have broken. The C++ tree tried this and
could not: **#988** replayed 50 merged PRs against a dependency graph built
from the module scanner's `.ddi` files, the header deps and the CMake File
API, and the median PR still selected 73% of the fast GPU batch. The one
representative per family that the gate runs instead costs 53% for every PR.
The causes were structural, not the tool's:

- **Adding a file touched a `CMakeLists.txt`, which ran everything.** 17 of
  the 23 run-everything PRs were there only for that.
- **Umbrella imports flattened the graph.** `free_breakfast.core` is imported
  by 154 of the 157 GPU test files, and `pipeline.config` by 48.

Rust removes the first cause and makes the second a design decision, so the
decision is written down here:

- **A crate boundary needs a reason, and a kernel's GPU tests live in the
  crate that wraps it.** Cargo's unit of build and test is the crate, so
  the crate graph is the only graph a selector can read, and "the affected
  crates' tier-4 tests" is then exactly the set to run. A boundary is worth
  its manifest only when one of three things differs across it: the link
  footprint (link-free against linking `wwr-sys` or a kernel library, or a
  `links` key of its own), the `unsafe` status
  ([`programming_model.md`](programming_model.md), "Capabilities are
  enforced by lints"), or a clearly different set of dependents, so that a
  change on one side selects tests the other side would not. Dependents
  are counted as the gate selects, over every edge; where a pair the gate
  selects together builds apart, because one side's other dependents take
  it only as a test fixture, they are counted over normal edges. A fourth
  reason belongs to test-only members alone, which depend on no member and
  have no dependents: being selected by different paths, the files outside
  any crate that `devtools/test.py`'s path rules give each. Otherwise the
  code is a module of its neighbour: a boundary none of these crosses
  buys no selection, and costs a manifest, an edge and a name. A module
  declaration lives in a `.rs`, so adding a file touches no build file.
  Adding a dependency touches one `Cargo.toml`. A `Cargo.lock` change
  affects everything, which is honest. The tree is that workspace, its
  directories mirroring the C++ tree's `cpp-final:src/` ([`crates.md`](crates.md), "What is
  here").
- **No umbrella crate.** No prelude, no crate that re-exports the tree. `core`
  is split so that a crate which only logs does not depend on the handle
  types, and no crate that depends on them re-exports the logging macros,
  which would offer it as a way to log. An edge that exists for convenience costs every PR that touches its
  target, forever.
- **The graph is tested.** A tier-3 test reads the package graph with
  [`guppy`](https://crates.io/crates/guppy) and fails when a crate's reverse
  dependents pass a bar, except the few crates the test names as allowed to
  be global. The bar is two thirds of the other members, and the global
  crate is `fb-core`
  (`doc_check/tests/umbrella.rs` derives the number from the
  distribution). A flattening then shows up in the PR that causes it, not in a
  replay a year later. `doc_check/tests/workspace_graph.rs` holds a table
  of each member's reason for its boundary, and fails a member without
  one, a claim the graph or the sources do not bear out, and two members
  of one directory family alike in link footprint, `unsafe` status and
  dependents.
- **The selector is [`determinator`](https://docs.rs/determinator/) over
  `guppy`**, which marks the packages a git diff affects. Two of its rules
  matter here. A changed file that lies in no package marks everything
  changed unless a path rule covers it, and it does not read a build script's
  `rerun-if-changed`, so the kernel library that a binding crate's `build.rs`
  links needs a path rule mapping its sources under `<module>/kernels/`
  to the crate that wraps them. Those rules are the one hand-written part of
  the graph, kept in `devtools/test.py` until determinator replaces it, and
  the graph test above checks them against the workspace's layout.
- **Representatives are the fallback, not the gate.** Where selection cannot
  place a change (a tool, a shared fixture, the kernel libraries' CMake
  project), the run is every crate's representatives, as today. Selection runs more, never
  fewer.
- **The claim is replayed before it is believed.** Per-case times are recorded
  from the first commit, to the metrics branch as the C++ gates record theirs,
  so that #988's replay can be repeated over this tree's merged PRs with the
  same bar: the median PR's selection costs at most half the fast GPU batch.
  Until that replay passes, the gate is the representatives.

## Redundancy

A test earns its place by catching a defect no other test catches. The rules:

- **A test's doc comment names the defect it alone catches.** If that sentence
  cannot be written, the test is folded into the one that already catches it.
- **Doc examples are tests** (`cargo test` runs them), so a `tests/` case that
  only shows an API call again is deleted.
- **No host and GPU twins.** The C++ tree builds a host and a GPU binary per
  directory and places each case by hand (#1037 is the lint for the ones
  placed wrong). Here a case's tier is declared once, on the case.
- **Redundancy is measured, not argued.**
  [`cargo-mutants`](https://mutants.rs/) mutates the code and records which
  tests kill each mutant. A test whose killed set is a subset of another's is
  redundant by construction, and a surviving mutant is either a test to add or
  code that nothing needs. It runs weekly over tier 3; a mutant round over a
  GPU tier would take days, which is one more reason the DAG and the
  budget stay device-free.
- **Coverage is measured, and it is a bar.** Line coverage from
  `cargo-llvm-cov`, merged over every tier, per crate, is recorded each
  night ("Coverage", below), and held to 95 % at least, with a
  committed floor per crate, its high-water mark, that only goes up
  (#2301) and warns when a number falls under it (#4147). A percentage alone buys tests that reach lines without
  checking them; the guard against that hollow coverage is the mutant
  round: a reached line no test checks is a surviving mutant.
- **A prune reads the matrix for what mutants can say.** A test whose
  killed set is a subset of a kept test's is deleted, the cheaper kept of
  two equal sets, and so is a test that kills nothing and checks only
  what another test or the language already holds. `cargo-mutants`
  replaces bodies and operators; it never changes a string, a literal
  constant or table, a macro's arguments, an attribute or a committed
  file, so a test is kept, whatever its set, when it alone pins one of
  those: a refusal's kind and message, a parser's tolerance, compiled-in
  data, a `#[track_caller]` location, a derived trait. A doc-test, a test
  a doc or a row of [`rules.md`](rules.md) names, a child process's entry
  and a test the round cannot see (a slow case, the scanners
  `fb-doc-check`'s `tests/` files hold) are kept too. A `debug_*`
  contract no mutant trips is deleted only when every caller of its
  function is in the crate the round mutated: a caller in a crate that
  links is never mutated, so the matrix is silent about it, not proof.
  A trip case is judged by its rule ("Trip cases", above), not by its set.
  And the prune leaves every crate at or over its coverage floor
  ("Coverage", below), where an inline unit test's own lines count.

### The mutant round

**Today (#2298):** the weekly's mutant leg ("The weekly run", under
"Sanitizers" below), `devtools/test.py weekly` driving
`devtools/mutants.py`.

- **Which code:** every link-free crate (tier 3, found from `cargo tree` as
  the gates find them), one crate at a time, each mutant tested against
  that crate's own tests, `cargo-mutants`' default: a mutant only a
  dependent crate's test would kill counts as missed in its own crate.
- **How it runs:** `cargo mutants -p <crate> --jobs 2
  --cargo-arg=--locked --cargo-test-arg=--no-fail-fast`, with
  `CARGO_BUILD_JOBS=4` and `RUST_TEST_THREADS=4`, eight threads in all, in
  debug so every contract is on, with `FREE_BREAKFAST_FAST_TESTS` set as in
  the gates' tier 3, so a slow case's kills are not in the matrix.
  `cargo-mutants` sets each crate's test timeout from its unmutated run.
- **Which test kills which mutant:** `--no-fail-fast` runs every test
  binary to its end under every mutant, so libtest names every case that
  failed; a mutant's killers are those cases, read from its log, and no
  test is rerun. A contract's panic is a failed case like any other, so it
  counts as a kill, and the contracts a mutant tripped are named beside its
  killers. A caught mutant with no failed case named killed its binary
  outright (an abort, a stack overflow), which is named instead.
- **The kill rate** is caught over caught, missed and timed out. An
  unviable mutant (one that does not build) is no code a test could check;
  a timed-out one is counted surviving, since no case failed.
- **The record:** each crate's matrix is one JSON line on the `metrics`
  branch, in `mutants/YYYY-MM.jsonl` (the month its round started), beside
  the runs' `runs/` and through the same worktree and lock ("Metrics",
  below). A round's per-mutant logs are deleted once its matrix is
  recorded; the unmutated tree's stays. A round run by hand is recorded by
  `devtools/mutants.py record DIR…`.

A mutants record, schema version 1:

| Field | Meaning |
| --- | --- |
| `schema` | `1` |
| `kind` | `mutants` |
| `started`, `finished` | UTC, ISO 8601, of the crate's round |
| `host` | the machine, as a run's |
| `commit` | the full SHA that was mutated |
| `crate` | the package |
| `tool` | `cargo-mutants` and its version |
| `args` | what the round passed `cargo mutants` beside `-p`, `--jobs` and `-o` |
| `counts` | `caught`, `missed`, `timeout`, `unviable` |
| `tests` | every case the unmutated tree ran or ignored, sorted: the target's source and the libtest path (`src/lib.rs::tests::case`, `tests/plan.rs::case`), a doc-test `doc-tests::` and rustdoc's name without its `(line N)`, which a mutant shortening a body above it moves (a second example of one item `#2`) |
| `mutants` | per mutant: `name` (`cargo-mutants`' own), `file`, `line`, `function`, `genre`, `replacement`, `outcome` (`caught`, `missed`, `timeout`, `unviable`), `killed_by` (indices into `tests`), `killed_by_unlisted` (a failed case the unmutated tree did not run, by name), `died` (a test binary that printed no result), `contracts` (each contract whose panic a failed case's captured output names, its values left out; the panic hook's own line is uncaptured, and an expected panic is no kill) |
| `result` | `complete`; `partial` when fewer mutants were tested than found; `baseline-failed` when the unmutated tree failed, and nothing was tested |

From a record: a surviving mutant is a `missed` row; a test is redundant
when the set of rows whose `killed_by` holds it is a subset of another
test's; a contract is trivial when no row names it.

**The first round** (2026-12-03, this box, eight threads), every
link-free crate with a mutant, 6,456 mutants: six at a9907081 (#2298),
1,752 in 43 minutes, and `fb-stamps` and `fb-integrals-host` at afa863c5
(#2430), 4,704 in 2 hours 37 minutes:

| Crate | Mutants | Caught | Missed | Timeout | Unviable | Kill rate | Wall |
|---|---|---|---|---|---|---|---|
| `fb-kernel-abi` | 17 | 8 | 1 | 0 | 8 | 0.889 | 8 s |
| `fb-tools-stamps` | 49 | 39 | 3 | 0 | 7 | 0.929 | 37 s |
| `fb-core` | 241 | 147 | 35 | 1 | 58 | 0.803 | 2 min |
| `fb-io` | 348 | 289 | 33 | 9 | 17 | 0.873 | 8.5 min |
| `fb-basis` | 548 | 492 | 27 | 0 | 29 | 0.948 | 5.5 min |
| `fb-doc-check` | 549 | 398 | 104 | 36 | 11 | 0.740 | 26 min |
| `fb-stamps` | 1,739 | 1,615 | 77 | 0 | 47 | 0.954 | 25 min |
| `fb-integrals-host` | 2,965 | 2,862 | 83 | 0 | 20 | 0.972 | 2 h 12 min |

`fb-device-check` has none. The whole round is some three hours and
twenty minutes of eight threads, 0.6 to 2.8 s a mutant, so it fits the
weekly beside memcheck. The round's per-crate wall time is on the
weekly's log.

**The prune and its second round** (#2309, this box, eight threads): a
fresh round of the six crates that had changed since, at f62906e4 (the
`fb-stamps` and `fb-integrals-host` rounds at afa863c5 standing, their
sources unchanged), read by "Redundancy" above. The round again over the
pruned tree, every crate, caught every mutant it caught before, and the
prune then met the coverage floors: an inline `#[cfg(test)]` module's
lines count toward its crate's coverage ("Coverage", below), so deleting
a covered unit test lowers the crate's percentage though no line of its
code is lost. `fb-basis` and `fb-core` fell under their floors that way
and kept their tests (pruned since, once their unit tests were moved
into files and their floors measured over code alone: `fb-core`'s 2 by
#2470, `fb-basis`'s 16 by #4472), `fb-doc-check` and `fb-stamps` each lost a line
only a deleted case reached and kept those cases (`fb-stamps` one more, its
floor), so 32 tests and 6 debug
contracts went:

| Crate | Tests before | Tests the round ran | Tests kept | Kill rate before | Kill rate after |
|---|---|---|---|---|---|
| `fb-kernel-abi` | 14 | 12 | 12 | 0.889 | 0.889 |
| `fb-tools-stamps` | 11 | 11 | 11 | 1.000 | 1.000 |
| `fb-core` | 42 | 40 | 42 | 0.837 | 0.837 |
| `fb-io` | 71 | 62 | 62 | 0.885 | 0.885 |
| `fb-basis` | 66 | 49 | 65 | 0.948 | 0.948 |
| `fb-doc-check` | 146 | 144 | 146 | 0.740 | 0.740 |
| `fb-stamps` | 44 | 29 | 32 | 0.954 | 0.954 |
| `fb-integrals-host` | 70 | 63 | 63 | 0.972 | 0.972 |

The tests counted are the round's, doc-tests included; a test kept that
the round did not run can only add kills. The round over
`fb-integrals-host` first found 0.971: `l_max`'s two constant mutants had
been killed only by the Boys-order trip case the prune deleted, so an
ordinary case of `l_max` replaced it, and `shells.rs` alone, mutated again,
caught all 248 it caught before.


### Coverage

**Today (#2295):** `devtools/test.py coverage`, which the nightly runs after
its cargo half.

- **The number** is line coverage from `cargo-llvm-cov`, merged over tiers 1
  to 3 and tier 4 on CUDA, over every workspace member's `src/`, overall and
  per crate. It runs on the stable toolchain the gates build with (the
  image's `RUST_VERSION`, which carries `cargo-llvm-cov`), never the pinned
  nightly, so it describes the compiler that builds the release.
- **How it runs:** the gates' two test commands, instrumented: `cargo
  test --locked --no-fail-fast`, under `cargo llvm-cov show-env`'s
  environment in continuous mode (below), over the link-free
  crates, then over every crate that links on the card, under its lock,
  with one test thread and the device cases included as tier 4 includes
  them. In debug, with `FREE_BREAKFAST_FAST_TESTS` cleared whatever the
  caller's shell exported, so the slow cases run as the nightly's cargo
  half runs them, and a `slow cases run` line says so (#4451). The number
  is what the tree's tests reach, the gate's and the night's together,
  not what one PR's gate runs: the push gate's budget ("Slow cases") puts
  a case past about 1.5 s behind `fast_tests()`, and the trims that held
  it there moved some 110 device cases to the nightly, whose lines a
  fast-only run counted as missed (94.8 % over every crate). A line a
  slow case alone reaches is tested every night, so it counts; adding
  fast cases to the push gate to reach it would spend the budget the
  trims bought back. It costs the night an hour more: at 08839468f on
  this box's RTX 3080, four build jobs, tier 4 ran 1553 cases in 4521 s
  (375 s fast-only the night before) and tiers 1 to 3 536 in 172 s, the
  total 97.5 % against 94.8 %. Both build in
  `target/coverage-<backend>`, the instrumented builds' own, so neither
  gate's cache is touched. `--no-fail-fast` runs every binary to its end,
  so a failing case still leaves every crate measured; it fails the run.
  One `cargo llvm-cov report` then merges the two runs' profiles into one
  LCOV report, `<log>.coverage/llvm-cov.lcov`, beside the run's log
  (`coverage-<stamp>-<rev>-<preset>.log` under `SLOW_TIER_REPORTS`, or the
  night's), and the run rewrites it, with the lines below left out, as
  `<log>.coverage/coverage.lcov`, which the table is read from.
- **The README's badge** is the last night's total (or a reduced run's,
  `nightly --only coverage`, "A reduced run"), and links to the
  night's report on the Pages site, at
  `https://whatdiraciscooking.github.io/FreeBreakfast/coverage/`. Once its
  record is written, the nightly renders the report from `coverage.lcov`
  (`metrics.py`'s `coverage_pages`, into `<log>.coverage/html/`): an
  index per crate, lowest first (a bar against the crate's floor, red
  when short of it, covered over lines, the percentage and the floor)
  under the night's commit and date and the total as a ring, a page per
  crate listing its files the same way, and a page per file with each
  counted line marked hit or missed and its count. Every page is dark by
  default, with a toggle to light that the browser remembers. It is read from the same report as the table, so its
  numbers are the record's, and a crate whose files sum to anything else
  is refused. The nightly then force-pushes `publish_badge`: one
  parentless commit holding `coverage.json`, a shields.io endpoint badge
  (the percentage, coloured green from 95%, yellow from 80%, else red),
  and the report under `coverage/`, to the orphan branch `badges` on
  `origin`, which shields.io reads through raw.githubusercontent.com. Each
  night's replaces the last, so the branch stays one commit. Last, it
  dispatches `.github/workflows/docs.yml` (`gh workflow run`), which
  copies the branch's `coverage/` into the site's `/coverage/` and links
  it from the API index; the runner builds nothing of it. All of it is
  cosmetic: a page that cannot be rendered (the badge goes without it), a
  push or a dispatch that fails is a log line, and the night goes on. A
  by-hand `test.py coverage` publishes nothing.
- **What it prints:** each test binary's counts, every case that did not
  run with its reason (as tier 4 lists them), the lines the line
  exclusions left out per crate, and the per-crate table, covered over
  lines and the percentage, then the total. A by-hand
  `--crate NAME` narrows the run to the crates named, each in its tier
  (a tier none is in does not run), for a partial measure; it records
  nothing. Exit 2 means it could not run (no `cargo-llvm-cov`, no
  `cmake`), never a pass.
- **A child that aborts counts (#4471).** A death test re-runs its own
  binary as a child that ends in `abort()` (`basis/tests/basis_abort.rs`),
  and LLVM's runtime writes a profile only at a clean exit, so the lines
  the child reached (each `check_or_abort` branch) counted as missed. The
  run reads `cargo llvm-cov show-env`'s environment and sets LLVM's
  continuous mode in it: `%c` in `LLVM_PROFILE_FILE`, which has every
  process map its counters onto its profile as it runs, and
  `-Cllvm-args=-runtime-counter-relocation`, which Linux needs for it,
  appended to the flags cargo-llvm-cov's wrapper gives the workspace's
  crates alone, so the dependencies' builds are left as they were.
  cargo-llvm-cov 0.9.2 has no flag for either, so the run drives
  `cargo test` itself under that environment, and a `show-env` it cannot
  set them on is a run that could not run (exit 2). The line is counted,
  not left out: an exclusion is for a line no test can reach. At
  fc220d380 in this box's container (`--crate fb-basis`, tiers 1 to 3
  alone, no card), fb-basis
  went from 1270 to 1298 of 1359 lines (93.5 % to 95.5 %): the 28 lines
  of its `check_or_abort` branches its children reach.
- **Out of the denominator:** what `devtools/coverage_exclude.toml`
  lists, one list, each entry a pattern and its reason. Its files
  (`[[exclude]]`): `experimental/`,
  `deps/`, `vendor/` (the patched `contracts`, below), the generated FFI
  declarations (every `src/bindings.rs`, `devtools/rust-bindings.py`'s
  output) and test code (`tests/`, and a
  unit-test module in its own file, `tests.rs` or `*_tests.rs`). The run
  passes them to llvm-cov as `--ignore-filename-regex`. Its lines
  (`[[exclude_line]]`, #2862), each a pattern matched against the whole of
  a source line's text stripped of its indentation: today one, a line made
  only of closing delimiters and a `?` (`)?;`, `})?;`, `)?);`, `)?,`),
  whose one region of its own is the `?`'s error arm, most often a device
  call's, which no test can make fail; the call is on the lines above and
  counts there, and a line with anything else on it (`)?.len();`) counts.
  llvm-cov has no line filter, so the run rewrites its report: each such
  line's `DA` line dropped, and every file's `LF` and `LH` counted from
  the `DA` lines left. So `coverage.lcov`, the table and the record agree,
  and `llvm-cov.lcov` beside it is llvm-cov's own. A line is counted once:
  llvm-cov's own `LF` and `LH` are its per-function summary's, which can
  count a line in more than one function (a closure and the function
  around it) or a generic function's by one instantiation, where a `DA`
  line is the line once, covered when any instantiation reached it. A
  line pattern stays textual and narrow: a form joins the list only when
  every line of it is shown to carry nothing a test can reach. Two things it cannot leave out on stable: a
  `#[cfg(test)] mod tests { … }` written inline counts (its lines are
  covered whenever it runs), and doc-tests do not run at all
  (`--doctests` is unstable), so a line only an example reaches counts
  as missed. An inline module's lines lift its crate's number and pin
  it: deleting a covered unit test lowers the percentage though no line
  of code loses its coverage, so a prune by the kill matrix ("Redundancy")
  could not delete one. `fb-basis` and `fb-core` keep every unit-test
  module in its own file (`mod tests;` beside the module, `fb-basis`'s
  shared helper in `moments_tests.rs`), so no test line is in their
  count, and their floors were measured again over code alone (#2470,
  #4472); a crate whose modules are still inline counts them.
- **A function with a contract counts (#2539).** The `contracts` crate
  0.6.11 writes a function's new body, its checks around the original
  block, inside braces spanned at the attribute, and rustc's coverage
  instrumentation counts only what lies inside a function's body span: every
  function with a contract left the count whole, its signature line
  included. The workspace builds `contracts` from `vendor/contracts/`, a
  `[patch.crates-io]` of the root `Cargo.toml`, whose expansion keeps the
  original body's braces and leaves each check in the expansion's context,
  so a lint still reads the check as the macro's
  (`vendor/contracts/README.md`). A contract's own condition is in no
  line's count.
- **The record:** the night's table is one JSON line on the `metrics`
  branch, in `coverage/YYYY-MM.jsonl`, through the same worktree and lock
  as the runs' ("Metrics", below). The night's summary line carries
  `coverage=NN.N%`, `coverage-floor=` and the record's
  `coverage-metrics=` commit.
- **The floor (#2301):** `devtools/coverage_floor.toml` holds each
  crate's line-coverage floor and the total's, a percentage with one
  decimal: its high-water mark. The run's table is held to it (#4147): a
  crate or the total under 95 % (`LEAST_FLOOR`, below), a measured crate
  with no floor, or a floor with no crate fails the run (the nightly's
  leg, so the night, and its issue lists each, as `UNDER` lines of the
  log); a crate or the total 0.1 % or more under its floor and not under
  95 % is a warning, a `WARNING` line of the log and the ` warn(N)` of
  the summary line's `coverage-floor=`, which fails nothing and files
  nothing; and every floor the run is 0.1 % or more above is printed as
  a `raise` line, failing nothing. A night that failed only on its
  floors stayed red until a PR raised the tests or lowered the floors, so
  a red night carried no signal; a warning keeps a fall visible without
  it. The mark is the committed floor, never the night before: a
  night-to-night comparison misses a slow drift and fires on a night a
  few cases skipped. The comparisons are exact: under 95 % is covered ×
  1000 under 950 × lines, and under the mark is covered × 1000 at or
  under (the floor's tenths − 1) × lines. A by-hand `--crate` run is held to none. The push gate does not run
  it: an instrumented tier 4 does not fit its five minutes.
  - **Set from a run, rounded down:** a floor is a run's number rounded
    down to 0.1 % (`covered * 1000 // lines / 10`), so the run it was read
    from, and an unchanged tree's rerun, cannot fail it. The first floors
    are a run at f77766e9 (#2301, the same card), which is the baseline
    below rounded down in every row but `fb-diis`'s: #2409's EDIIS at
    ROHF took it from 62/65 to 85/97, 87.6 %. Every floor was set again
    from the run at c74f57d6 (#2862), the first to count each line once
    with the lines' exclusions left out; none fell.
  - **Only up:** a PR that raises a crate's number raises its floor in the
    same PR, to the number its `test.py coverage` run prints (the review
    holds that; the nightly's `raise` lines say what a floor can rise to).
    A floor lowered needs a `reason` on its entry, new with that change:
    `tests/pytest/test_coverage_floor.py` compares the file with its last
    version (the branch's base on `origin/main`, or on main the version
    before the last commit that changed it) and fails a lowering without
    one, in CI's `test` job, whose checkout carries the history
    (`fetch-depth: 0`) for it, and in the nightly's. A checkout that holds
    no last version (a shallow clone) skips it, saying so.
  - **Every member, nothing else:** the same test fails a workspace
    member with no entry, or an entry no member has, at the PR; the
    nightly fails them too. A new crate's PR adds its floor, from its
    own `test.py coverage` run.
  - **95 % at least (#2308):** no floor, a crate's or the total's, may be
    under 95.0 (`devtools/test.py`'s `LEAST_FLOOR`). Reading the file
    refuses one under it, so CI's `test` job
    (`tests/pytest/test_coverage_floor.py`) fails it at the PR and the
    nightly's floor check fails the night; a new crate's entry is born
    at 95 or more. It is also the only number a night fails under: a
    crate or the total measured under 95.0 fails the night whatever its
    floor. A crate with no line to count (`fb-device-check`,
    whose library target is empty: its checks are its tests) is held to
    no number, so its entry is `exempt`, a non-empty reason and nothing
    else, in place of a floor below the least; the total cannot be. The
    nightly fails an exempt crate the moment it has a line, naming it,
    so the exemption cannot outlive its reason. Going exempt, or from
    exempt to a floor, is no lowering. The ratchet reads a last version
    from before the least as it was.

A coverage record, schema version 2 (#2862; the records before it are
schema 1, with no `excluded_lines`, every line llvm-cov maps in their
count, and their counts llvm-cov's own `LF` and `LH`):

| Field | Meaning |
| --- | --- |
| `schema` | `2` |
| `kind` | `coverage` |
| `started`, `finished` | UTC, ISO 8601, of the coverage run |
| `host` | the machine, as a run's |
| `commit` | the full SHA that was measured |
| `backend`, `preset` | the card tier 4 ran on |
| `toolchain` | `rustc` and `cargo-llvm-cov`, each its `--version` line |
| `tier4` | the crates tier 4 ran over |
| `excluded` | the files' exclusions, their patterns as the list held them |
| `excluded_lines` | the lines' exclusions, their patterns as the list held them |
| `lines` | `count` and `covered` over every crate, the sum of `crates` |
| `crates` | per crate, `count` (lines llvm-cov can count, the lines' exclusions left out: the rewritten report's `DA` lines) and `covered` (those reached); every member is a row, one with no instrumented line `0` and `0` |
| `skipped` | every case that did not run, `tiers 1-3 …` or `tier 4 …`, the binary, the case and its reason |
| `result` | `pass`; `fail` when a case failed (the numbers still stand) |

**The baseline** (#2295, at 75a14e14 with the run's tooling of the time,
llvm-cov's own counts with no line left out, 2026-12-03,
this box's RTX 3080, eight build jobs): tiers 1 to 3 passed 424 cases in
43 s, tier 4 386 in 193 s, and 13 tier-5 cases did not run (one device
visible). `fb-device-check`'s library target is empty (its checks are its
tests), so it has no line to count.

| Crate | Covered | Lines | Line coverage |
|---|---|---|---|
| `fb-basis` | 1232 | 1268 | 97.2 % |
| `fb-core` | 512 | 547 | 93.6 % |
| `fb-core-gpu` | 2632 | 2941 | 89.5 % |
| `fb-device-check` | 0 | 0 | - |
| `fb-diis` | 62 | 65 | 95.4 % |
| `fb-doc-check` | 989 | 1014 | 97.5 % |
| `fb-integrals` | 5152 | 5272 | 97.7 % |
| `fb-integrals-host` | 2558 | 2572 | 99.5 % |
| `fb-integrals-sys` | 387 | 396 | 97.7 % |
| `fb-io` | 658 | 692 | 95.1 % |
| `fb-kernel-abi` | 170 | 174 | 97.7 % |
| `fb-localization-sys` | 53 | 56 | 94.6 % |
| `fb-recipes-sys` | 5 | 5 | 100.0 % |
| `fb-stamps` | 1602 | 1643 | 97.5 % |
| `fb-steps` | 6201 | 6429 | 96.5 % |
| `fb-tools-stamps` | 320 | 337 | 95.0 % |
| **total** | 22,533 | 23,411 | **96.2 %** |

### What the C++ tree teaches

The numbers at the commit this document was written against (a66eeffc,
November 2026):

| | Lines | Cases |
|---|---|---|
| Hand-written `src/`, generated kernels excluded | 110,725 | |
| `test/` | 119,459 | 1,594 gtest, 369 pytest |
| Cases behind `FBF_SKIP_IF_FAST_TESTS()` | | 273, in 82 files |
| Cost of one representative per family | | 53% of the fast GPU batch |

Test code outnumbers the source it tests. That alone proves nothing, but the
habits behind it cost card time on every run: fixtures that rebuild their
inputs, step tests that rerun the steps before them, host and GPU binaries
that each need their own placement, and a selection that cannot beat 53%
because the graph is flat. Each rule above is one of those habits, refused.

## Regression

### Correctness

Results are compared against references (PySCF, using the same approximation,
such as density fitting over the same aux basis) at fixed tolerances
derived by analysis. Each comparison is one run, and the tolerance is never
loosened to make a test pass. A reference value is committed with the
reference's version and the command that produced it, so it can be regenerated
and the diff reviewed.

#### Reference data

- **Goldens live beside the crate that reads them**, small enough to commit.
  A large reference is generated by a script under `tools/`, and the test
  holds its hash and the command, so it is one run away. A reference a
  second crate's tests read too is copied beside that crate, its source's
  bytes, and declared by a row of the copy's `tests/data/README.md` whose
  last cell begins ``a copy of `<source>` ``, so a regenerated source cannot
  leave the copy's tests on the old data.
- **The reference's version is pinned.** PySCF comes from `uv.lock`, like
  every Python dependency, so a golden regenerated on another machine is the
  same golden.
- **The reference and the tree compute the same thing.** PySCF's built-in
  basis sets differ from the tree's BSE JSON in contraction, so a comparison
  loads the tree's JSON into PySCF rather than naming the set. The
  contraction norms are not renormalized, so an AO-basis comparison goes
  through the overlap (D S D, not D). The constants are the tree's
  (CODATA 2018). Each of those cost the C++ tree a round of debugging a
  "wrong" result that was a different calculation.

#### Finite-difference references are generated, not recomputed

A derivative checked against a finite difference costs the difference:
four displaced evaluations a direction, each the whole calculation the
derivative is taken of. That difference changes only when the code it
differences does, so a test does not take it again every run. Four parts
hold it:

1. **A generator** computes the difference and writes the reference: a
   case of the test file, `writes_the_difference_references`, that runs
   only under `FB_WRITE_FD_REFERENCES=1` and otherwise returns at once, so
   no gate takes a difference.
2. **A committed reference** it writes beside the crate that reads it,
   `tests/data/<test>_fd.json`, with its provenance: the command that
   wrote it, the card and the revision, and what it was taken at (the
   step, the seeds of the data and of the directions). The card is GPU 0
   as the runtime names it (`fb_core_gpu::device::name`), the card the
   run used whatever vendor tools the host has, and `host` for a host
   crate's; no source names it by a vendor's tool (#3982). A Python
   generator that runs the `free-breakfast` binary (`*/tests/data/*.py`,
   `tools/emit/*.py`) reads it from the run's `timing.json`, its
   `cards[0]`, the same runtime name, and runs neither `nvidia-smi` nor
   `rocm-smi` (#4350); its `backend` is the one whose runtime names
   that card (CUDA's an NVIDIA card, the HIP build's an AMD one), never a
   literal (#4363).
   A `card`
   written before that fix was the first card `nvidia-smi` named,
   whatever the build's backend, so it may name the wrong card: on a
   host with both vendors' cards a reference the gfx1200 wrote says
   "NVIDIA GeForce RTX 3080".
3. **The test compares against the committed data**, never recomputing
   the difference: the analytic derivative, contracted with each direction,
   against the stored difference at the bar its analysis fixed.
4. **A staleness guard** in the same check: the quantity the difference
   was taken of, at the undisplaced geometry, against a stored copy at a
   bar fixed by analysis. When the code the reference was taken from
   changes what it computes, the guard fails, naming the command that
   writes the reference again.

Each crate whose tests take differences keeps the helper in its own
`tests/common/fd.rs`: `fb-integrals`' kernel tests
(`three_center_gradient.rs`, `three_center_hessian.rs`, #2385, and
`three_center_cubic.rs`, #2798), its DF gradient pass, its explicit
Hessian pass (#2506), the cubic's explicit and first-order passes
and its fit part (`df_gradient_device.rs`, `df_hessian_device.rs`,
`cubic_explicit_device.rs`, `cubic_first_order_device.rs`,
`rhf_cubic_fit_device.rs`),
`fb-integrals-host`'s integral gradients, one-electron and metric Hessians
and their third derivatives (`one_electron_cubic.rs`,
`df_metric_cubic.rs`), `fb-steps`' whole Hessian (#2506)
(`hessian_device.rs`), and
`fb-mcscf`'s orbital Hessian at fixed CI and with the CI relaxed and its
blocks (`hessian_device.rs`, `relaxed_hessian_device.rs`,
`relaxed_hessian_blocks_device.rs`), the CASSCF gradient's pass with a
caller's extra MO adjoint (`gradient_device.rs`, #3316) and the X and Y
it reads (`adjoint_xy_device.rs`), and the NEVPT2 gradient's adjoints,
multipliers and Lagrangians: E(h, B, c)'s, SC's and PC's class walks
backwards, E\[W\]'s and the QD functional's, z^c's and Φ's, the
single-state, QD, dynamically weighted and coupling Lagrangians'
stationarity (`nevpt2_adjoint_device.rs`, `nevpt2_sc_adjoint_device.rs`,
`nevpt2_pc_adjoint_device.rs`, `nevpt2_qd_adjoint_device.rs`,
`nevpt2_qd_functional_device.rs`, `nevpt2_zc_device.rs`,
`nevpt2_lagrangian_stationarity_device.rs`,
`nevpt2_qd_lagrangian_stationarity_device.rs`,
`nevpt2_qd_lagrangian_dynamic_stationarity_device.rs`,
`nevpt2_qd_coupling_device.rs`), with the NEVPT2 Hessian's tangent and
product (`nevpt2_tangent_device.rs`, `nevpt2_sc_hvp_device.rs`) and the
dynamic weights' slot ẇ against the weights' own difference
(`nevpt2_weight_tangents_device.rs`, host arithmetic), each a
module of its `device` binary (`mcscf/gpu/tests/device/`). The NEVPT2
gradients' and couplings' whole-calculation differences are generators of
the next paragraph's kind: the frozen-core single-state gradient's over
PySCF (`tools/emit/nevpt2_gradient_reference.py`, #3531), and the
dynamically weighted and open-shell ones over this tree's own energy
(`tools/emit/dw_qd_nevpt2_derivative_reference.py`, #3310, #3761).

Where the difference is of a whole calculation, the binary's run at each
displaced geometry rather than one call or step a test can make, its
generator is a `tools/emit/*_reference.py` script driving the
`free-breakfast` binary, as `tools/emit/rhf_cubic_reference.py` differences
the DF-RHF Hessian for the cubic (#2796): its references sit in the reading
crate's `tests/data/` with their provenance and a bound in their json, the
test that reads them compares against them as point 3 says, and a guard
test hashes the script's inputs against the reference's
(`steps/tests/host/cubic_reference_guard.rs`), and as
`tools/emit/dw_qd_nevpt2_derivative_reference.py` differences the
QD-NEVPT2 energy for `fb-mcscf`'s gradient tests, the frozen-core case's
by `--case frozen_core` (#3794), the test's guard each state's energy at
R0 against the reference's. Where it is of a function, a
manager call or a step a test runs in-process, the generator is the Rust
case above. Five differences are still taken each run, by
decision, each a function too cheap for a reference to save anything:
V_nn's Hessian against its gradient in `fb-basis`, a closed form over
three atoms in microseconds, the GDM model gradient in `fb-orbital-opt`,
a 12-orbital model energy at four rotations in milliseconds (#2643),
the dynamic weights' Jacobian and Hessian in `fb-mcscf`, the sech²
weights' closed form at a few energies in microseconds (#3086, #3102),
and the rotated F^[x], connection terms and explicit two-electron pieces
in `fb-mcscf` (`rotation_device.rs`), a parameter difference at
C exp(±ε K) at one geometry, seconds on the water fixture (#3106, #3266),
and the EOM-CCSD right sigma against the CCSD iteration's residual turn
at `t ± h R` in `fb-cc` (`cc/gpu/tests/eom_sigma_device.rs`), two turns
on the water fixture in milliseconds, the tree against itself at one point
(#3489).
`doc_check/tests/fd_references.rs` fails a committed reference without
its command, provenance, generator case or guard, and a stencil outside a
generator case, its step named anything; each exemption, and each
division of that shape that is no difference (a Jacobi rotation's angle),
carries its reason in the scan's list.
References carried from the retired C++ tree, whole-calculation
differences whose generators are not ported and whose data is frozen, are
read as point 3 says and listed in the same file's `CARRIED`, each with its
generator cited at `cpp-final`, and a file a generator ported since writes
beside them with the port's path in the tree;
`every_carried_reference_names_its_generator` fails a listed file that is
not there, a generator neither cited at the tag nor a file in the tree, or
not named by its crate's
`tests/data/README.md`, and a `.json` beside them the list does not hold.

### Determinism and placements

The step DAG promises the same answer on one GPU and on several, within
a tolerance its analysis fixes; bitwise across GPU counts is not promised,
even where every reduce is ordered. That promise is a test here:

- **One GPU against many.** At tier 4 the many are logical GPUs on one
  card; at tier 5 they are cards. The comparison is at the bar the step's
  analysis fixes, never one loosened to fit.
- **Seeds are fixed and printed.** A test that draws random shapes or data
  seeds its generator from a constant, or from a value it prints on failure.
- **Atomics do not loosen a bar.** A result that varies run to run because a
  kernel reduces with atomics meets the bar its analysis fixed, or the kernel
  gets an ordered reduce. The bar is never raised to make the variation fit.
- **A bitwise bar holds within one process.** A library may choose its
  kernel once per process, and not the same one in every process: on the
  gfx1200, hipBLASLt has no tuned kernel for a small `dgemm` shape (the
  spherical transform's `58 × 58 × 65` with A transposed), falls back to
  the kernels whose predicates match, two that round differently, and takes
  one or the other from one process to the next, with nothing but a log
  setting changed (#1575; the RTX 3080's cuBLASLt picks one kernel every
  time). So two runs, two GPU counts or two versions of a step are compared
  bitwise by running both in one process; a result held across processes,
  as a committed value or another run's, meets a bar fixed by analysis.

### Performance

- **Time.** Each step's host times are recorded per run in `timing.json`
  with no code in the step ([`diagnostics.md`](diagnostics.md), "Timing
  and profiling"). The nightly, built in release, is to write them to the
  metrics branch keyed by host, card, step and molecule, and to flag a step
  that passes a fixed fraction over its rolling median on that key; a PR
  run never times anything, since it is a debug build on a shared card.
- **Memory is a tier-3 number.** A run allocates nothing, so a plan's
  budget table is what it holds, and a dry budget computes it with no card
  (`steps/tests/host/steps_host.rs`'s gly10 case holds it exact). A change that
  grows it is a diff in the PR, read in review.

### Timing a step at molecule scale

A step timed at molecule scale by hand, past the SCF, pays the whole SCF
from SAD first unless the run starts nearer: #2112's gly20 run spent
223 s of SCF to time a 13 s step, and #2120's 431 s for a 125 s gradient
pass with the SCF loosened to stop early. The SCF's own files are the
nearer start ([`step_files.md`](step_files.md), "The guess's paths"):

1. **Converge each molecule once at the defaults**, gly10, gly20 and gly30
   from `tests/data/` in cc-pVDZ / cc-pVDZ-JKFIT, the release binary, its
   `output` a directory outside the tree under the gitignored `.temp/`
   (`.temp/densities/gly20`, say). Its `orbitals.npy`, `n_ao²` float64,
   is 4 MiB at gly10, 16 MiB at gly20 and 35 MiB at gly30, too large to
   commit and the writer's code's alone. Any run whose SCF converged at
   the defaults serves, a SAD-started timing run among them.
2. **Time later runs from it**: `input` that directory and `[guess] type
   = "orbitals"`, every tolerance at its default. The SCF then starts
   from the converged density and stops in a few turns; nothing about the
   step timed changes, since it reads the converged SCF either way.
   Where the run's SCF does not matter at all, `[scf] load = true`
   instead skips it. gly20's gradient on one RTX A6000, the release
   binary, one run each (#2129): from SAD, 19 iterations and 803 s of
   process wall, the SCF's 583 s of it; seeded, 2 iterations, 59 s and
   272 s; loaded, 214 s. `eri` (121 s) and `df_gradient` (88–90 s) were
   the same in all three.

```toml
# .temp/densities/gradient_gly20.toml; paths are the config's directory's
input  = "gly20"                       # the converged run's output
output = "gradient_gly20"

[molecule]
xyz = "../../tests/data/gly20.xyz"

[basis]
name = "cc-pvdz"

[eri]
aux_basis = "cc-pvdz-jkfit"

[guess]
type = "orbitals"                      # D from input's orbitals.npy

[scf]                                  # defaults: no loosened tolerance

[gradient]
```

The seed is held to nothing: a seed from older code still converges, in
more turns, so it is rewritten only when the converged SCF moves (the
basis, the geometry, the SCF's defaults), to keep the turns few. A loaded
SCF is the writer's, so a run that loads it times nothing the SCF's code
changed since. **What it cannot
give** is any number of the SCF from its usual start: the SCF's wall
time, its iteration count, `jk_passes`, the run's wall time as a user
sees it, and a landed row that quotes them, such as `docs/gradient.md`'s
gly10 row ("What the gradient measures"). Those start from SAD, at the
defaults.

## Fuzzing

The best fuzz target in the tree is the packing (`fb_core::pack`). It is
pure, CPU-only, and its invariant is short to state: two steps' scratch
regions share bytes only if the DAG orders them or they hold one lock,
a manager's or a GPU's. Beside it are the
budget's ledger and an `Output` buffer's tenant records, whose promises
are contracts too ("Postconditions and invariants", above). Each is
driven by a [`proptest`](https://crates.io/crates/proptest) property that
draws random shapes and sequences of calls and asserts little itself:
the contracts on the path are the oracle.

| Property | Draws | Its oracle |
|---|---|---|
| `core/host/tests/pack_properties.rs::a_packing_keeps_unordered_regions_apart` | DAGs of up to 40 steps, up to one region each, empty, a few bytes or up to a TiB | `pack`'s postconditions: unordered regions apart, each inside the peak, the peak between the bound and the sum |
| `core/host/tests/pack_properties.rs::the_bound_is_an_antichain_weighing_the_bound` | the same, denser in edges | `lower_bound`'s postcondition: its set an antichain weighing the bound |
| `core/host/tests/pack_properties.rs::random_packings_overlap_only_ordered_steps` | the packing's DAGs | the closure against a depth-first search, exactly, and a packing the same packed twice; `pack`'s postconditions on the way |
| `core/host/tests/pack_properties.rs::steps_holding_one_lock_are_ordered_and_no_others_are` | the packing's DAGs, each step holding one of three locks or none | the relation the packer keeps apart against a depth-first search and the locks, exactly; `pack`'s postconditions on the way |
| `core/host/tests/primitives_properties.rs::split_rows_hands_each_task_its_own_rows` | up to five tasks of up to five rows each, and up to two rows past the last | each task's slice exactly its rows' entries of the packed triangle, asserted by the property |
| `core/gpu/tests/budget_properties.rs::a_plan_keeps_its_counters_and_its_caps` | a dry ledger over one to three gpus and their caps, each of up to eight steps making up to six `mem_budget` calls of every kind, then the final node over a random DAG | each charge's and the final node's postconditions (every counter its rows' sum and what the node added, an accepted plan within every cap), the remainder claim's invariant, the packer's postconditions |
| `core/gpu/tests/budget_properties.rs::a_buffers_tenants_stay_inside_it` | a host-backed device or pinned buffer, a layout of up to a dozen spans over it, some empty, and up to 40 carves, drops and reaches of the whole | the tenant records' invariant: every record a run of the allocation's bytes |

Each fails under a hand mutation of the code its contract holds (the
packer's filter of unordered regions negated, the bound's search
skipping its order check, the remainder granted 8 MiB past what the cap
leaves, an empty carve recorded), shown in the PR that added them. Each
file is `#![cfg(debug_assertions)]`, since with the contracts off it
checks nothing, and the ledger's needs no device, though its crate's
tests run in tier 4 because the crate links.

**Seeds are fixed and printed.** The runner, `core/host/tests/common/property.rs`'s
`check`, included by path in each file, runs each property from seed
2306 over 1024 cases, each property under half a second in a debug build
on this box, well inside the 1.5 s bar ("Slow cases"). proptest's own
`PROPTEST_RNG_SEED` and `PROPTEST_CASES` override them. It prints the
seed, the count and the command running the property alone before the
first case, and a failure panics with them and the shrunk input:

```text
a_packing_keeps_unordered_regions_apart failed from seed 2306 over 1024 cases: Test failed: Post-condition of pack violated: ...
reproduce alone: PROPTEST_RNG_SEED=2306 PROPTEST_CASES=1024 cargo test --locked -p fb-core --test pack_properties -- a_packing_keeps_unordered_regions_apart --exact
```

No regression file is written: the seed and the count reproduce a
failure, and the same seed draws the same cases in every run
(`the_seed_draws_the_same_cases_every_time`). No proptest in the tree
draws a random seed: each goes through the runner, never a `proptest!`
block, whose runner draws a fresh seed each run
(`tests/pytest/test_weekly.py::test_no_proptest_draws_from_a_random_seed`).
The weekly's property leg ("The weekly run", below) runs every file on the
runner at `PROPTEST_CASES=100000` from the same seed: 96 s for the three
files on this box (2026-12-03, debug, eight threads; `pack_properties` 49
s, `budget_properties` 44 s, `primitives_properties` 2 s), a slice of a
week whose memcheck and ASan legs take minutes each.

[`cargo-fuzz`](https://rust-fuzz.github.io/book/) (libFuzzer, nightly only)
fits the parsers: the TOML config, the basis JSON, the status `TryFrom`, and
the compatibility layer's types as they arrive from C. It runs weekly, with
the corpus committed so a crash reproduces as a plain test.

Kernels do not fuzz. A kernel run is milliseconds on a card, so a campaign of
thousands is not a fuzz, and the invariants of an integral are its reference
values. The equivalent at tier 4 is a property test over a handful of random
shapes against the reference, with the shapes' seed printed on failure.

## The C++ boundary

The layer between Rust and the kernels ([`gpu_layer.md`](gpu_layer.md)) is
tested at the cheapest tier that can see each of its promises:

- **Shared types match, at tier 1.** Every `#[repr(C)]` mirror of a header
  type carries `const` assertions of its `size_of`, `align_of` and each
  field's `offset_of`, and the C++ side has the matching `static_assert`s.
  A layout that drifts does not build on either side.
- **The status lists match, at tier 3.** Rust's launch statuses are
  generated from the C header's, and the test that regenerates the bindings
  fails on a difference, so neither side can add a code the other lacks. A
  value Rust does not know is an error, and that path has a test that sends
  one.
- **Bindings do not drift.** The bindings are committed
  ([`gpu_layer.md`](gpu_layer.md), "Build"), so a reviewer sees a changed
  signature in the diff, and a tier-3 test regenerates them and fails on a
  difference.
- **Each wrapper's workspace query is checked against its kernel.** A
  `*_workspace_bytes(dims)` that under-reports is an out-of-bounds write that
  compute-sanitizer finds weekly; a tier-4 test that hands a wrapper exactly
  the bytes it asked for, under `memcheck`, finds it the week it is written.
- **The wrappers' own refusals are tested from Rust.** An angular momentum the
  kernels do not cover must come back as `ErrorKind::Unsupported` through the
  whole stack, not as a launch failure.

## Sanitizers

The C++ tree had both sanitizers in `cpp-final:docker/compose.yaml` and
neither on a schedule. Here they are weekly ("What runs when", above):
`devtools/test.py weekly` (#2291) runs the memcheck leg, the ASan leg
(#2296) and the Miri leg (#2297), beside the property tests' large count
(#2451) and the mutant round.

- **compute-sanitizer is a launcher**, so it wraps a cargo test binary as it
  wraps a ctest one. `CARGO_TARGET_<triple>_RUNNER` is the counterpart of
  `CMAKE_TEST_LAUNCHER`, and two of the C++ tree's lessons carry over:
  `--error-exitcode=1` is load-bearing, since the tool exits 0 by default
  with errors reported, and a flag the runner silently ignores is a run that
  checked nothing. `memcheck` is the weekly run over tier 4. `racecheck`
  sees only shared-memory races and is far slower, so it and `initcheck` and
  `synccheck` run on demand over a named case. HIP has no counterpart; the
  cross-backend compile check stays its cover, as today.
- **ASan runs on the pinned nightly toolchain, until `-Zsanitizer`
  stabilizes** (#2296, deciding what was the open question "ASan on
  stable"). `-Zsanitizer=address` is nightly only; the weekly already
  carries the image's pinned nightly for Miri (`FB_RUST_NIGHTLY`, else
  `docker/Dockerfile.base`'s `ARG RUST_NIGHTLY`), so the leg costs no
  second toolchain, and a pin moves only when the Dockerfile does. The
  Tier 2 target that lets a stable compiler use it is a second target
  triple to install and select for one leg, and is not taken; when the
  [stabilization](https://github.com/rust-lang/rust/pull/123617) lands,
  the leg moves to stable by dropping the `+nightly`. The nightly's LLVM
  is clang's (23), so the Rust runtime and the C ABI's
  `-fsanitize=address` objects agree. Its reach shrinks by design: the C++
  launch wrappers never allocate ([`gpu_layer.md`](gpu_layer.md)), so
  host-side memory errors can only be in their argument handling, and
  device-side errors are compute-sanitizer's. LSan, on by default with
  ASan on x86-64 Linux, is the host half of the leak question.
  `ASAN_OPTIONS=protect_shadow_gap=0` carries over, because the shadow
  gap's collision with the driver's address reservation is the driver's,
  not the language's.
- **Miri is the sanitizer for unsafe Rust.** It runs tier-3 tests under an
  interpreter that catches undefined behaviour in `unsafe` code. It cannot
  cross FFI, so every wwr call is out of its reach, and that is the right
  division: Miri for the budget's and the device wrappers' host-side unsafe code, ASan for the C++ side,
  compute-sanitizer for the device. Miri runs over the link-free crates
  whose source may hold `unsafe` and the budget's host-only cases (the
  weekly's Miri leg, below), so it reaches the budget's unsafe code and
  not yet the device wrappers'; "The weekly run", below, says what it does
  not reach.
- **Miri runs a crate only where the tree's `unsafe` may be** (#3922): a
  link-free crate is in its leg when one of its crate roots, the source
  file of a library or binary target by `cargo metadata`, does not forbid
  `unsafe_code`. Every crate off the list in
  [`programming_model.md`](programming_model.md) ("Capabilities are
  enforced by lints") forbids it at each root, which rustc and
  `doc_check/tests/unsafe_code.rs` hold, so its cases hold none of the
  tree's `unsafe`, and all Miri could find there is in a dependency's,
  which is the dependency's maintainers' to check. Such a crate's cases
  mostly read the tree or compute, which the interpreter makes an hour
  long (`fb-doc-check`'s scan of every helper outlasted the whole leg's
  deadline), so it is left out whole and each of its cases is listed with
  why. The rule is read from the workspace, never kept as a list: a crate
  that gains a listed module drops its root's forbid and joins the leg,
  and one that loses its last `unsafe` leaves it. A `tests/` target is
  no root, and one holding `unsafe` of its own in a crate left out would
  not be interpreted; none does.

### The weekly run

`devtools/test.py weekly`, on this box, by a systemd user timer beside the
nightly's (`devtools/systemd/free-breakfast-weekly@.timer`, Sundays at 06:00).
It runs as the nightly does ("The nightly", above): `git fetch origin`,
`origin/main` checked out clean, then that checkout's own `test.py`. Its
checkout is `WEEKLY_WORKTREE` (`.claude/worktrees/weekly`), not the
nightly's, so a week that overlaps a night never resets the tree under it;
the card lock is the gates', so the two runs take the card in turn.

1. **Build** the CMake project (`build-cuda`) and the test binaries,
   before the card is taken.
2. **The self-check, under the card lock.** `fb-recipes`'
   `tests/planted_oob.rs` casts 64 floats into an allocation one double
   short. Only its `planted-oob` feature builds it, and no gate passes
   that feature, so no gate selects it. It runs under the same runner as
   the leg, and the leg is refused unless memcheck counts errors, the case
   itself passes, and the run exits non-zero: the proof that the runner
   wraps the binary and that `--error-exitcode=1` is not ignored.
3. **The memcheck leg**: the test binaries (libraries', binaries' and
   `tests/` targets') of every tier-4 crate, `fb-steps` included, under
   `CARGO_TARGET_<triple>_RUNNER` set to `compute-sanitizer --tool memcheck
   --error-exitcode=1 --require-cuda-init=no --print-limit 100
   --force-synchronization-limit 1024`, device cases included, one
   test thread, `--no-fail-fast`, with `FREE_BREAKFAST_FAST_TESTS` set so
   the slow cases return at once. `--require-cuda-init=no` because a
   binary that never calls the runtime (one that reads cargo's graph)
   is otherwise an error. `--force-synchronization-limit 1024` because
   memcheck holds each launch's record, in host and device memory both,
   until its stream synchronizes, and a step queues its whole pipeline
   on its stream: unbounded, `fb-mcscf`'s
   `nevpt2_qd_hessian_product_device::the_qd_product_is_symmetric_and_its_weight_slot_the_difference`
   grew the tool's device memory from 0.7 to 4.6 GiB and its host memory
   to 10 GiB in its 139 s alone, against 0.5 GiB for the case without the
   tool; run 184th in its binary, beside the 3 GiB the cases before it
   had left, it took the card past 9 GiB and memcheck tracked none of
   the binary's launches from then on (#3943; 38,820 internal errors in
   that case's first minute). With a sync forced every 1024 launches the
   case holds 0.6 GiB of device memory and 0.6 GiB of host memory
   throughout, in 110 s, and the whole binary's 298 cases ran in
   1,429 s, at most 2.3 GiB on the device and 0.9 GiB on the host, with
   no internal error (the 3080, 2026-12-16). It is a bound, not a
   tuning: 64 measured the same, and a sync costs a queued pipeline its
   overlap with the host, never a result. Then the same crates' doc-tests, under the
   same runner (cargo hands rustdoc its runner, and rustdoc runs the
   merged doc-test binary under it), with `RUSTDOC_DOCTEST_BIN_PATH` set
   to `/proc/self/exe`: rustdoc sets that variable only for a merged
   binary it runs itself, and without it the binary runs every doc-test
   in one process, where a panic in one takes the rest (the nightly's
   `devtools/case_runner.py` sets it for the same reason); with it the
   binary runs each doc-test as a child of its own, which memcheck
   follows. A binary whose `ERROR SUMMARY` counts any error is named.
   The summary counts the sanitizer's own failures with the memory
   errors: an `Internal Sanitizer Error` is a launch it did not track
   (#3943: out of its own memory, it tracked none of a binary's launches
   past one case), so the cases after it ran unchecked. The leg counts
   them apart, per binary, from the memory errors (the summary's count
   less the internal ones, each of which is printed whatever
   `--print-limit` says), and fails on any with a `memcheck FAILED: lost
   coverage: <binary>: N launch(es) memcheck did not track` line: lost
   coverage is no pass, and no error in the tree's code either.
4. **Every tier-4 case it did not wrap is listed**, with why: the
   `tier5_` cases (one card), and each case of a crate in
   `MEMCHECK_LEFT_OUT` or filtered by `MEMCHECK_SKIPS`, both empty
   today.
5. **The ASan leg**, the card taken again in turn. The CMake project is
   built by the `cuda-asan` preset into `build-cuda-asan`, its own
   directory: `FREE_BREAKFAST_ASAN=ON`, which `CMakeLists.txt` mirrors
   onto wwr's `WWR_ENABLE_ASAN` (set there and nowhere else, as the
   backend is), puts the C ABI libraries' C++ and the kernel libraries'
   C++ under `-fsanitize=address`; under CUDA the kernel libraries' `.cu`
   are nvcc's and stay uninstrumented, and Release is kept so the kernel
   object cache serves them. The test binaries of every tier-4 crate
   (libraries', binaries' and `tests/` targets') are built by `cargo
   +$FB_RUST_NIGHTLY test --target <host>` in `target/asan-cuda` with
   `RUSTFLAGS=-Zsanitizer=address -C target-feature=+fma` (a `RUSTFLAGS`
   replaces `.cargo/config.toml`'s, and `fb-integrals-host` refuses to
   compile without FMA; the explicit target keeps the sanitizer off build
   scripts and proc macros) and `FB_RUST_BUILD_DIR=build-cuda-asan`, then
   run on the card under its lock, device cases included, one test
   thread, `--no-fail-fast`, `FREE_BREAKFAST_FAST_TESTS` set, with
   `ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=1` and LSan reading
   `devtools/lsan.supp`. First its two self-checks, `fb-recipes`'
   `tests/planted_overflow.rs` (a read one byte past an eight-byte
   vector) and `tests/planted_leak.rs` (4,242 bytes forgotten), built only
   by the `planted-asan` feature, which no gate passes, each its own
   process: the leg is refused unless ASan reports the heap-buffer-overflow
   and LSan the 4,242 bytes, each run exiting non-zero, and the leak's case
   itself passing. Each `SUMMARY: AddressSanitizer:` line names its binary
   and fails the leg; every case it did not run (doc-tests, `tier5_`
   cases) is listed with its reason. The suppressions file holds one
   `leak:` line per owner under a comment saying why: a GPU library that
   allocates at init and never frees, by its `lib<name>.so`, or a case of
   the tree that leaks on purpose, by its function's or test step's path.
   On the 3080 the driver, the runtime, cuBLAS, cuSOLVER and NCCL leaked
   nothing LSan reports over every tier-4 crate, so the file names no
   library; its three entries are `fb-core-gpu`'s two budget cases that
   drop a `Pending` unsynced, which leaks its tenant by design, and
   `fb-steps`' planted leak step (`leak_device.rs`), which forgets a
   buffer of each kind to fail the steps' own leak check. A leak in the
   tree's own code is a finding, never a suppression.
6. **The property leg**, with no card: each property test file
   (`PROPERTY_TESTS`, every file on the runner, "Fuzzing" above) by
   `cargo test --no-fail-fast` in a debug build, so the contracts that are
   their oracle are on, at `PROPTEST_CASES=100000` from the runner's
   fixed seed, so a failure's printed command reproduces it. `fb-core-gpu`
   links, so its file runs against the memcheck leg's `build-cuda` and
   `target/cuda`, though its properties need no device. Each failing
   property is named and fails the leg.
7. **The Miri leg**, with the card free again: `cargo
   +$FB_RUST_NIGHTLY miri test` (the toolchain the image names, else
   `docker/Dockerfile.base`'s `ARG RUST_NIGHTLY`) over the libraries',
   binaries' and `tests/` targets' test binaries of every link-free crate
   with a root that does not forbid `unsafe_code` ("Sanitizers", above;
   `fb-core` today), in `target/miri`, with
   `MIRIFLAGS=-Zmiri-disable-isolation -Zmiri-deterministic-floats`
   (the cases write files and read the clock and the environment; Miri's
   default noise on transcendental functions fails a case that pins a
   result exactly, which is no undefined behaviour), `PROPTEST_CASES=16`
   and `FREE_BREAKFAST_FAST_TESTS`. First its self-check: `fb-core`'s
   `tests/planted_ub.rs` reads a byte of a vector's capacity that was never
   written, built only by the `planted-ub` feature, which no gate passes;
   the leg is refused unless Miri reports it as undefined behaviour and
   the run exits non-zero. Then the host-only cases of the crates that
   link which `MIRI_LINKED` names, where they are: `fb-core-gpu`'s
   `budget::` unit cases and its `tests/budget_properties.rs`, on the
   plain heap or dry, built with `FB_RUST_DOC_ONLY=1`, which links
   nothing, since Miri never links and stops only at a foreign call
   (#2448). The budget's one call Miri cannot make, `madvise` in
   `release_pages`, is a write of the zeros it leaves under `cfg(miri)`, and
   its huge-page advice is none there. Timed case by case (2026-12-03),
   30 of the budget's cases run and four are ignored under Miri: three
   over 60 s interpreted, and one that forgets a tenant on purpose, a
   leak Miri reports at exit; a 64 KiB slab's case reaches `release_pages`'s
   arm in their stead. The whole leg then took 905 s (290 cases run, 94
   ignored, no finding). Miri stops a test binary at its first finding
   (undefined behaviour, an operation it cannot do, a leak at exit), so
   each finding names its binary and fails the leg; the cases after it in
   that binary do not run. Every case the leg did not run is listed with
   its reason: a case Miri cannot run carries
   `#[cfg_attr(miri, ignore = "miri: …")]` with why (a case that re-runs
   its own binary as a child, which Miri cannot spawn, or one that reaches
   wwr), the doc-tests, each case of a crate left out, and each case of a
   crate that links that its selections do not reach.
8. **The mutant round**, with the card free again: `cargo mutants` over
   every link-free crate, each crate's kill matrix a `metrics` record
   ("The mutant round", under "Redundancy" below). A surviving mutant is
   measured, not failed; the leg fails when a crate's unmutated tree
   fails or a matrix cannot be recorded.
9. **The week's issue**, as the nightly's ("Failures open an issue",
   above), labelled `nightly` and titled `Weekly fails on origin/main`: a
   failure opens or comments on it, the next green week closes it. Each
   binary with memcheck errors or lost coverage, each ASan or LSan report, each failing
   property, each Miri finding, and what each leg past its deadline was
   still running, is a failing case in its body.

**Each leg has a deadline** (#3912), `WEEKLY_DEADLINES`: memcheck 3 h,
ASan 1.5 h, the properties 1 h, Miri 30 min and the mutant round 7 h,
about three times each leg's measured time (below) with room for a cold
build, 13 h together, inside the service's 16-hour `TimeoutStartSec`, so
a hung leg is named before that backstop kills the week unread. A
deadline is the leg's commands' own seconds, its builds, self-checks,
runs and listings summed; a wait on the card lock is no command and is
not counted, so a week that waits out the night's run is not charged for
it. Each command runs in a process group of its own, its output to the
log as it comes; past the deadline the group is killed, and the leg's
line names what was still running: the test binary and the case whose
`test <name> ... ` line has no outcome yet (memcheck's and ASan's runs
take one test thread, and Miri reports one CPU, so libtest names a case
before it runs it), else the binary alone (the properties' threads),
else, in a build, between binaries or in the mutant round, the command
and its last line:
`weekly: miri: past its deadline of 1800 s, killed; still running <binary>: <case>`.
No later command of the leg starts, the leg fails with status 124
whatever it made of the kill, the summary line carries
`deadline=<leg>,…`, and the issue names what was running. The next leg
runs as usual. The checkout's git calls (the fetch, the checkout, the
submodules' update), shared with the nightly, are each held to 30 min
(`GIT_DEADLINE`), past which the run fails at its checkout and files its
issue. The nightly's #3900 protections, the generator reruns' turns and
timeouts, pytest-timeout, the pytest phase's deadline and
`devtools/case_runner.py`, are its inner half's ("The nightly", above):
the weekly shares only the outer half, `test.py nightly`'s fetch and
checkout, and runs no pytest and no cargo test under `case_runner.py`, so
its legs' deadlines are its counterpart.

**A week that has not run is caught** (#3912: the timer was never
installed after #2291, and for ten days nothing said so). The staleness
check, `devtools/nightly_stale.py --gate weekly`, reads the newest timer
`test.py weekly` line of the primary checkout's `summary.log` as the
nightly's ("How to tell it ran", above): a FAIL, or a PASS older than
eight days (`WEEKLY_HOURS`, a week and a day's slack), is a warning, and
so is none at all on a box that runs the nightly, its timer installed or
a nightly line on record (which the container reads too), whether or not
the weekly's timer is installed. A box that runs neither is a note, and
so is none at all where the timers cannot be asked, the container with no
night on record: it says the timer cannot be checked from there, never
that none is installed and never ok.
`test.py push` and `pr` print it as one `WARNING weekly:` line, and never
fail on it; `devtools/doctor.sh` reports it under `weekly`, and on the
host a weekly timer missing beside an installed nightly timer is a
warning of its own, naming the service file that holds the commands.

It is CUDA only (`--preset default`, the 3080): HIP has no memcheck, and
the ASan leg follows the week's card. It
logs to `<primary>/.slow-tier-reports/weekly-<stamp>-<rev>-default.log` and
appends `test.py weekly PASS  rev=…  preset=default  mode=weekly  stamp=…
memcheck=P/F/I  memcheck-errors=N  memcheck-lost=N  unwrapped=N  asan=P/F/I  asan-findings=N
asan-unrun=N  props=P/F/I  miri=P/F/I  miri-findings=N
miri-unrun=N  mutants=C/M/T/U  metrics=…`
to `summary.log`, `mutants=` the round's caught, missed, timed-out and
unviable mutants over every crate and `metrics=` its last record's commit;
`deadline=<leg>,…`, before `metrics=`, names each leg killed at its
deadline, and is left out when there is none.
Memcheck and ASan write no `metrics` record: a time under either is no timing. `--dry-run` prints
the plan. Installing the timer is the nightly's recipe ("Installing the
timer (host only)", above) with `weekly` for `nightly`; the service file
has the commands.

**Memcheck takes all of tier 4.** Memcheck instruments each kernel at
its first launch in a process, and every test binary is a process, so a
binary pays for every kernel family it touches. On the 3080
(2026-12-03), before `fb-steps` was timed, the wrapped crates' test
binaries took 130 s for `fb-core-gpu` and the three binding crates and
about 8 minutes for `fb-integrals`' 26 cases, 40 to 90 s for each device
case that reaches a new kernel family, and `fb-steps` was left out on an
estimate of an hour or more. Timed (#2405, the 3080, 2026-12-03, one
binary a process under the leg's flags and `FREE_BREAKFAST_FAST_TESTS`,
each capped at 10 minutes), its 54 test binaries took 1,092 s together,
none near the cap and none with a memcheck error: `df_hessian_device`
244 s, `hessian_device` 145 s, `gradient_device` 90 s, `chain_device`
88 s, `jk_derivative_device` 84 s, `examples` (the 24 example
calculations) 76 s, `hessian_files_device` 61 s, `df_gradient_device`
42 s, `conventional_device` 40 s, and the other 45 under 30 s each, 18 of
them host-only and under 6 s. So the crate is wrapped whole, and
`MEMCHECK_LEFT_OUT` and `MEMCHECK_SKIPS` are empty. The whole leg, its
self-check, every tier-4 crate's test binaries and doc-tests and the
listing of what it did not wrap, ran in 1,749 s, 29 minutes on the card
(446 cases, 0 errors; 13 cases unwrapped, all `tier5_`). The doc-tests
cost seconds: they touch no device ([`documentation.md`](documentation.md),
"Code: rustdoc"), so memcheck sees no CUDA call
in them, and the run is the proof that a doc-test which ever does is
wrapped. The week is then about four hours, the 29 minutes beside the
ASan leg's five, the property leg's two, the Miri leg's eight (#3922) and the
mutant round's three hours and twenty: inside the service's 16-hour
`TimeoutStartSec` and done long before the next night's 02:30 timer,
with the card held for some 35 minutes of it.

**ASan takes all of tier 4.** ASan instruments the host code at compile
time and costs about twice a plain run; it does not instrument kernels, so
it pays nothing per kernel family as memcheck does. On the 3080
(2026-12-03) the leg ran every tier-4 crate, `fb-steps` included, in
about 300 s (402 cases, the slow ones returning at once; 290 s and 301 s
in two runs), after its two self-checks; `fb-core-gpu`'s 98 cases took
17 s. So `ASAN_LEFT_OUT` and
`ASAN_SKIPS` are empty, and the leg leaves out only the doc-tests and the
`tier5_` cases.

**What Miri reaches.** The leg runs `fb-core`, the one link-free crate
with a root that does not forbid `unsafe_code` ("Sanitizers", above), and
`fb-core-gpu`'s budget's host-only cases. Until #3922 it ran every
link-free crate but `fb-tools-stamps`, each case over 60 s interpreted
ignored under Miri by hand (#2449, 764 s on 2026-12-03); the first timer
week (2026-12-13) showed why a hand-kept ignore cannot hold it: a scan of
the tree's sources added to `fb-doc-check` without the mark,
`copied_helpers`' `a_helper_is_written_once`, ran from 15:34 until the
leg's deadline killed it 81 minutes later, and the crates after it never
ran. Those crates forbid `unsafe_code` at every root, so their cases hold
none of the tree's `unsafe`: `fb-basis`, `fb-device-check`,
`fb-doc-check`, `fb-integrals-host` (and with it the Tree Borrows run
that rayon's crossbeam-epoch needed, #2471), `fb-io`, `fb-kernel-abi`,
`fb-stamps` and `fb-tools-stamps` are left out whole, every case of them
listed. Timed in the container (2026-12-13, beside the weekly's mutant
round, `-j 6`), the leg's commands one by one: the self-check 11 s;
`fb-core`'s test binaries 279 s, 264 s of it `pack_properties`' six cases
at `PROPTEST_CASES=16`, every other binary under 5 s; the budget's unit
cases 48 s (30 run, 5 ignored) and `budget_properties` 84 s; 422 s in
all. The whole leg by `weekly_miri`, its listings included, then took
453 s (63 cases run, 12 ignored under Miri or for want of a card, 691 not
run and listed, no finding), so its deadline is 30 minutes, four times
that. Within the leg, the cases that re-run their own
binary are ignored under Miri. Of the tree's own `unsafe`, the leg reaches
`fb_core::log`'s `gettid`, through the cases that install the logger
(#2447), and not the rest:

- **`fb_core::log`'s `atexit`.** The logger registers its exit flush with
  `atexit` at first use, a foreign call Miri cannot make, so the
  registration is `cfg(not(miri))`: under Miri nothing flushes the
  buffered tail at exit, and the call is not interpreted.
- **`fb_core_gpu::budget` and `fb_core_gpu::device`.** Their crate links
  `wwr-sys`, and the leg runs the link-free crates. The budget's host-side
  `unsafe` (the allocation record's `GlobalAlloc`, the host buffers' raw
  allocation, the pinned tenants' slices) would have a boundary's reason
  to move into a link-free crate, a different link footprint ("Selection:
  the workspace graph is the selection graph", above), but its raw buffer
  holds device and host allocations in one type, so the split is a design
  of its own, left to its own issue.

## What stays out of scope

- **`.github/workflows/ci.yml`** runs lint, `cargo-lint`, tiers 1 to 3
  (`link-free`) and the fast pytest tier. Nothing server-side builds the CMake project or runs a device
  test: getting the toolchain image and a card onto a runner is its own
  project.
- **A HIP nightly.**
## Open questions

- **Tier 5 on this box.** The two cards here run different backends, so no
  single build sees two devices. Can logical GPUs on one card stand in for
  most of tier 5, with true multi-GPU tested only on a multi-GPU VM?
- **Determinator's path rules.** The rules that map a kernel library's
  sources to the crate that wraps them are hand-written. The graph test
  catches a stale one (a `kernels/` no rule covers or no binding crate wraps,
  a rule naming a file or crate that is gone); who regenerates them when a
  module is added?
- **The mutant bar.** What kill rate does a crate need, and is a surviving
  mutant a test to add or code to delete? Proposed from the first round
  ("The mutant round", above; eight crates, 6,259 viable mutants, 0.935
  over all, 0.740 to 0.972 per crate, median 0.91): **a kill rate of 0.90
  per crate**, reached by triage, not by a gate today. Below the bar a
  crate's rate is a ratchet: no round may record it lower than the last.
  A survivor is a test to add when a caller could see the change; an
  equivalent mutant (no caller can, a `>` against `>=` at a value never
  reached) is excluded in `.cargo/mutants.toml` with its reason, so it
  leaves the denominator in the open; code no caller needs is deleted.
  A timeout counts as surviving until a test bounds it. Still open:
  whether the bar becomes a gate on the weekly once every crate has
  crossed it (#2305, #2309 are the triage).
