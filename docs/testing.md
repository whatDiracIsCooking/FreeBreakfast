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
("Slow cases", #4250), or a heavy one, run by the weekly, naming the
nightly's ("Heavy cases").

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
| The allocation record | `fb_core_gpu::budget::AllocationRecord`, a `#[global_allocator]` every test binary of the steps installs, and the `fbf` binary report-only | A body that takes 1 MiB from the plain heap fails the execute, named, in a test binary; the binary only measures ([`memory.md`](memory.md), "The budget") |
| Forced batches | A step limit at its least, or twice it, from the config | Every ring buffer reused many times a pass on a molecule as small as water; the many-batch path against the default run at the energy's bar |
| A ring of one | `[eri] ring = 1` | The rings' events and waits against the unoverlapped order |
| Logical GPUs | `[resources] devices = [0, 0]`: two GPU indices on one device | Tier 4. The all-GPU paths without a second card: the device made current in each thread of a fan-out, the lock order across GPUs, the reduction onto gpu0, a ring per GPU. Real GPUs are tier 5 |
| A negative control | A test-only switch that removes one ordering: the event before the fit (`fb-integrals`' `test-support` feature), the wrapper's step-end sync (`fb-core-gpu`'s `test-support` feature) | That the test for the ordering can fail: under the NaN fill the run without it gives a wrong result, and the first run's with it restored. A control whose failure depends on a race is not kept |
| Recorded references | The first Rust path's results, run once before its crates were deleted and committed under `steps/tests/data/` with their writer, card and revision (`old_path.json`, `old_path_h2o_*.npy`; `old_path.json` names the writer and its revision) | The steps' energies, S, H and the metric against those recorded values (`recorded_device.rs`) |
| A replay | `Run::replay` | The same energy from the carried orbitals, and the allocation count unchanged |
| The executor's width | `[resources] host_task_threads` at 2 and at 8 | The same energy, and no starvation with workers waiting on locks |
| A round trip | `steps/tests/common/mod.rs::round_trip` ([`step_files.md`](step_files.md), "The round-trip tests"): one helper, used by one test per step, every step (the overlap's first). It runs the step's request with its `write` on into a directory, keeping the step's host bytes, then loads the step in a fresh plan with `input` set to that directory | The loaded `Output` against the run's bitwise wherever it is read from a file, since both sides are one run's bytes; what a load rebuilds (the SCF's D) at the step's own bar; one downstream product at its own bar, which shows every reader is satisfied (none for a step nothing reads, `gradient` and `hessian`); a missing file and a wrong shape each a config error at setup |
| A leak case | `steps/tests/leak_device.rs`: one chain, water in STO-3G fitted over STO-3G, run four times in one process, each pass a whole run made and torn down, and what the process holds read after the first complete pass, which pays for the context, the libraries' code and any static cache, and after the last. The budget's live bytes are `fb_core_gpu::budget::live_bytes`, on the host and per device, counted as each buffer is made and dropped, in a test build alone (`fb-core-gpu`'s `test-support` feature). Every test build's process is held to the device counts as it exits: the first device buffer counted registers a check with `atexit`, and a device still holding budget bytes then prints `leak: device <d> holds <n> budget bytes at exit` and the process leaves with status 101, whatever its cases did. The host count is not read there, a process's statics and its main thread holding host bytes at exit; a device buffer a static or a cache keeps fails it, with no allow-list. A case whose subject is a leak declares its bytes, `fb_core_gpu::budget::planted(device, bytes)`, which only test code calls. A case that holds the card (`fb_core_gpu::device::hold_the_card`) is held to the same device counts, less the planted bytes, as its hold drops, which names the case ("Running on a card: the process model"). Three more chains go past the energy over the same molecule and sets, one a method family, for what the libraries keep for a call pattern the energy's chain never makes (the solvers of the CASSCF and of CCSD, the derivatives' contractions): the SCF with `[gradient]` and `[hessian]`; `[casscf]` at four electrons in four orbitals, then `[nevpt2]` with `[gradient]`; and `[ccsd]` with `[gradient]`, their tables at their defaults. They are slow cases, the nightly's | Tier 4. That a run torn down gives back every byte its budget allocated, exactly, on the host and every device; that this process's VRAM (amdgpu's fdinfo on an AMD card; on an NVIDIA one NVML's figure for this process, `nvidia-smi`'s compute processes, which sees what cuBLAS, cuSOLVER, NCCL and wwr allocate behind the budget) grows at most the driver's 2 MiB allocation granularity, and its resident set at most glibc's 64 MiB retained-arena bound; and that a planted leak, a test-only step forgetting a buffer of each kind, fails the same check. A cache that keeps a run's memory, #1248's, fails it. A leak case is an ordinary assertion, not a trip case, and the energy's chain stays under the gates' 1.5 s. The card's free memory is never judged, since every tenant of the card moves it; where nothing lists this process's device memory (no `nvidia-smi`, or a container whose process ids the driver does not show), the case prints that reading as unjudged, and the live bytes and the resident set hold the check. Each chain past the energy holds the same bars on the same readings |
| Loaded upstream | `steps/tests/data/runs/<case>/`: one run directory per reference case, written by the tree's own binary from `<case>.toml` beside it at the tight convergence the references take (1e-12 Eh, a commutator of 1e-10; a CCSD's update at 1e-10; a CASSCF's ‖g‖ at 1e-10), its card and revision in `provenance.json`; the SCF's files in each, and in a fixture whose config spells a downstream step's table past the SCF's (`[ccsd]`, `[casscf]`) that step's too. `steps/tests/common/mod.rs::loaded(case, tables)` builds the config of the run `tables` request over a case from it, `input` the directory and `load = true` on every step upstream of the one tested whose files it holds: the SCF always, the CCSD where `tables` plan a step that reads it (`[gradient]` or `[eom]` beside `[ccsd]`) at the fixture's `frozen_core`, which `tables` spell, and a reader asked at another frozen count is refused; the CASSCF where `tables` plan a step that reads it (`[gradient]`, `[hessian]` or `[nac]` beside `[casscf]`, or `[nevpt2]`) at the fixture's `ncas`, `nelecas`, `active`, roots, weights and β, which `tables` spell, a reader at another refused | A downstream step's numbers without its upstream's card time: the gradient's, the Hessian's, the localization's, the MP2's and the CCSD's cases load the SCF, and EOM-CCSD's and the CCSD gradient's chain's (`ccsd_lambda`, `ccsd_density`, `ccsd_response`, the gradient) the CCSD too, and the CASSCF gradient's and coupling's the CASSCF, and so do the NEVPT2 energy's, gradient's, coupling's, eigenvector response's and QD Hessian's cases over those fixtures. `steps/tests/device/runs_device.rs` guards each directory against the tree: an SCF seeded from its `orbitals.npy` holds its first build's residual under `SEEDED_RESIDUAL_FACTOR` tolerances, energy at 1e-9 Eh; where it holds the CCSD's amplitudes, the CCSD iterated afresh from its loaded SCF ends within 1e-9 Eh of `ccsd.json`'s energy and 1e-8 of each amplitude (the CCSD takes no seed); where it holds the CASSCF's, the CASSCF restarted from its orbitals and CI (`[casscf] start = "input"`) in the seeded SCF's run takes at most 2 macro iterations, ends within 1e-9 Eh of `casscf.json`'s energy and writes CI vectors within 1e-9 of its file's, each root up to its sign; and a planted copy of each kind, one coefficient, one amplitude or one CI coefficient moved, is found stale, an ordinary assertion |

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

`devtools/step_tests.py` measures the rule above, its docstring the
terms, and `doc_check/tests/step_tests.rs` checks it; its 2026-12-11
measurement and outcomes are [a record](measured/testing.md), "The move
list".

## What runs when

| Run | Tiers | Runs |
|---|---|---|
| **PR** (CI's `lint` and `link-free`; `test.py push`) | 1, 2, 3 in full (CI); 4 for the affected crates (push) | CI: `cargo test` of every link-free crate in debug, so every contract is on, and `cargo clippy --all-targets -D warnings`, `cargo check --lib --bins` and `cargo doc` with `RUSTDOCFLAGS=-D warnings` over every member, the ones that link included. The push gate: every test of the affected crates that link a library, on the pusher's card ("Selecting GPU tiers in cargo", below). |
| **Nightly** | 4 in full; performance | Every GPU case. A release build, so the timings it records are real ("Performance", below). |
| **Weekly** | sanitizers, coverage, fuzz, mutants, 5 | compute-sanitizer `memcheck` over tier 4, doc-tests included ("Sanitizers", below). Line coverage merged over tiers 1 to 4 ("Coverage", below). Miri over tier 3, the crates that fit its budget ("Sanitizers", below). ASan and LSan over tier 4 on the pinned nightly toolchain ("Sanitizers", below). The fuzzers and property tests with their large case counts. `cargo-mutants` over tier 3. Tier 5 on a multi-GPU VM. |

The PR row is what the gates run today. The nightly runs the PR row with
every crate's tier 4 and the slow cases ("Slow cases", below), in debug on
the nightly's card (#1459; "The nightly", below); its release
build and timings are the finished shape. Of the weekly row,
`devtools/test.py weekly` (#2291) runs the heavy cases ("Heavy cases",
below) and the memcheck, ASan (#2296) and Miri
legs today ("Sanitizers", below), the coverage leg ("Coverage", below) and the mutant round over tier 3 (#2298; "The mutant round",
below); and it reruns every reference generator ("The generator reruns",
below). The rest of the row is the finished shape. Rules that go with the
table:

- **The push gate keeps the C++ rule: five minutes, 300 s, of tier 4's
  test run on an idle card.** The budget is the device run's alone: the test
  binaries are built and the host run made before the card is taken
  ("Running on a card: the process model"), and the build's seconds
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
  leg today, passes no `--release`. The step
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
  check, every CUDA night ("The nightly", below), and the HIP leg's
  nights when that card is up. Production numbers come from the
  CUDA run, since a bare HIP run has no stall watchdog.
- **Format and lint are CI's `lint` job's, as for the kernel sources and
  Python.** `devtools/test.py cargo-lint` (`cargo +<pin> fmt --check` on
  the pinned nightly toolchain, `clippy` with warnings denied, and `cargo
  check` of the libraries and binaries) runs there beside clang-format,
  cmake-lint and ruff, and the commit hook mirrors the seconds-long ones
  (the format check among them, not the other two; "Gates", below). It
  builds no native library, and needs none: both run over every member
  under `FB_RUST_DOC_ONLY=1`, under which no build script links
  (`capi_dir.rs`), and a check build never links ("Gates", below).
  `rustfmt.toml` states the format, and `docs/style.md`'s Rust half the
  rules rustfmt does not hold.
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

**A mirror reads tracked files alone and never emits.** The kernel units
FelizJueves writes need not be tracked, so the four checks over the kernel
sources (clang-format, int-types, shared-mem, ceil-div) take `--emitted
DIR`, the entry `devtools/emit-kernels.py` prints, and read the units under
it beside the files they are handed. CI's `lint` passes each the entry it
has just verified against the manifest; the commit hook passes none, an emit
being minutes. A `DIR` that is no directory is exit 2.

| Check | commit hook | push gate (`test.py push`) | CI (`ci.yml`) |
| --- | --- | --- | --- |
| ruff check, shellcheck, the format check (ruff format, clang-format), cmake-lint, int-types, shared-mem, ceil-div | mirror | | ✓ `lint` |
| `cargo +<pin> fmt --check`, on the pinned nightly toolchain | mirror (`cargo-lint --fmt-only`) | | ✓ `lint` (`cargo-lint`) |
| clippy over every member, the crates that link included (`FB_RUST_DOC_ONLY=1`) | | | ✓ `lint` (`cargo-lint`) |
| `cargo check --lib --bins` over every member, the same way: no library or binary needs a `test-support` feature | | | ✓ `lint` (`cargo-lint`) |
| whitespace, end of file, YAML, TOML, merge markers, large files (pre-commit's own hooks) | mirror | | ✓ `lint` (each hook over every tracked file) |
| the emitted kernels are the committed manifest's (`devtools/emit-kernels.py --verify`) | | | ✓ `lint` |
| tiers 1 to 3 (`cargo test` over the link-free crates), and `cargo doc -D warnings` over every member (`FB_RUST_DOC_ONLY=1`) | | | ✓ `link-free` |
| tier 4 (every test of the affected crates that link, on a card) | | ✓ | |
| fast pytest, the `numeric` group (numpy) synced, so its cases run | | | ✓ `test` |
| the pytest cases that need the `tools` group (PySCF) | | | the nightly (`test.py nightly`, whose virtualenv carries the group), a generator rerun from its store of passes where one answers ("The generator reruns"), and every generator again in the weekly; CI skips them |
| slow pytest, the slow cargo cases | | | the nightly (`test.py nightly` on this box); `ci.yml`'s `slow` runs the slow pytest tier by hand alone (`workflow_dispatch`), the fallback for a night the box is down |
| coverage and its floors | | | the weekly (`test.py weekly` on this box) |
| the kernel libraries compile for the other backend (`devtools/cross-backend-check.sh`) | | | the nightly (`test.py nightly` on this box) |

| Gate | When | Runs | Budget |
| --- | --- | --- | --- |
| `push` | `git push`, by pre-commit's pre-push stage | tier 4 of the affected crates (their tests on the card) when the push touches a workspace path; nothing otherwise | 300 s of test run on an idle card, the build timed apart, for a single crate's selection; past it, a warning. A push that changes `core/gpu/` is exempt (below). A gate-set case the push adds, past twice its bar, fails it ("Slow cases") |
| CI | every PR and every push to main (`ci.yml`) | `lint` (with `cargo-lint`), `link-free` (tiers 1 to 3) and `test` (the fast pytest set, once, on one Python), each a required check | a hosted runner's minutes |
| `nightly` | a timer on this box | everything, unskipped: the whole pytest suite, and the cargo half, tiers 1 to 3 and every crate's tier 4, with its slow cases (#1459); then the other backend's compile (`cross-backend-check.sh`) | none; it has the night |

**The push gate's 300 s covers a single crate's selection** (#2830): the
crates one changed crate selects, itself and its reverse dependents that
link, on both cards. The slowest such selection sets the bar, `fb-mcscf`
with `fb-mrpt` and `fb-steps` today, since both depend on `fb-mcscf` and
every `fb-mcscf` push selects them (#4103; [a record](measured/testing.md),
"The push selections after fb-mrpt"), and a selection past it is cut by
moving cases behind `fast_tests` ("Slow cases"), never by loosening a
bar. **A push that changes `core/gpu/` is exempt**: `fb-core-gpu`
is a dependency of every crate that links, so its push re-tests all of
them ([a record](measured/testing.md), "A core push"). Those pushes are rare and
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
nightly, which runs it on every CUDA night ("The nightly"); run it by hand too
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
select its own binding crate and that crate's dependents, `docs/` and `clippy.toml` none,
`tests/data/` the crates that read it and `Cargo.lock` those a moved package reaches ("Selection"), and any other
workspace file outside every crate selects them all, `data/` and the
workspace `Cargo.toml` (its `[workspace.lints]`) among them; `pr --all`
does too. Their clippy and rustdoc are CI's (`cargo-lint` and `link-free`,
above and below), so tier 4 is their tests alone. First the test
binaries, `cargo test --no-run` with the run's own flags, before the
card: it prints `tier 4 build: ok (Ns)`, or `tier 4 build: FAILED` with
the compiler's tail, and a failure runs no test. Then two runs over the
same crates. A device case is
declared on the case, `#[ignore = "tier 4: needs a GPU"]`, so the host
run, a plain `cargo test` with no card held, lists it as ignored with that
reason and prints `tier 4 host run, no card held: ok`. The host run hides
every card (`NO_CARD` in `devtools/testpy/tier4.py`), so a case that is not
ignored and asks for a device fails the gate. The gate then takes
the card, asks wwr
(`wwr_get_device_count`, in a child, under the lock) whether it sees a
device, and only if it does makes the device run, `--ignored` on one test
thread, naming each `host-only` binary it ran no case of; a case that needs a
second device, `#[ignore = "tier 5: needs two GPUs"]` on a `tier5_` function,
runs only if it sees two, and with one is skipped by that name
(`--skip tier5_`) and listed by a second, build-free `--list` call. After the
counts it prints one list, `tier 4 skipped N case(s) (<why>)`, every case
that did not run with its binary and reason, or `tier 4 skipped: none`. No
device visible is a skip, exit 0; a failing case of either run fails the
gate. A pass
ends `tier 4: ok (Ns run, Ms build)`, the device run's seconds the budget's
("What runs when"); with the slow cases skipped (every gate and `pr`, not
the nightly), a run past `TIER4_BUDGET`, 300 s, adds `WARNING tier 4: the
test run took Ns, past the push gate's 300 s budget` and the five slowest
test binaries by libtest's `finished in`, and still passes; the push
gate's slow-case check, after it, is "Slow cases"'s. Where cargo
or cmake is absent, tier 4 is skipped whole with a line saying so. With
`FB_RUST_DOC_ONLY=1` set, under which nothing links, it refuses, exit 2,
before it builds anything: the push gate, `pr` and the nightly never run
under CI's check-only switch, and a test binary built under it fails at
the link, unable to find `-lwwr_capi_runtime_api`, since no build script
names the directory that holds it.
"Selecting GPU tiers in cargo", below, has the rule.

**The range rule.** The push gate selects over the pushed head's commits
not on `origin/main`: the files of `origin/main...PRE_COMMIT_TO_REF`,
`origin/main` fetched first. That is neither the tree nor the range
pre-commit hands it (`PRE_COMMIT_FROM_REF...PRE_COMMIT_TO_REF`), which for
a rebase's force-push runs from the old head's base and so holds every
commit of `main` the branch was rebased over. Whether tier 4 fires and
which crates it selects both read this one range, and the gate prints it:
`push: range origin/main...<sha>: the pushed head's commits not on
origin/main`.

A rebase's force-push still tests the rebased combination, because the
branch's own crates and their reverse dependents, built on the new `main`,
are every crate whose inputs differ from `main`'s:

- `main` changed a crate one of the branch's depends on: the branch's
  crate is selected, and builds and runs against it.
- `main` changed a crate that depends on one of the branch's: it is a
  reverse dependent, and selected.
- `main` changed a crate outside the closure of the branch's crates in
  both directions: no file of the branch is among its inputs (the store's
  key, below, lists them), so it is what the push that merged it tested.
- `main` changed a workspace file in no crate (`Cargo.lock`, the CMake
  project, `data/`), or moved a submodule: the branch's crates build
  against it, and every other crate is as `main` has it. The branch
  changing such a file selects every crate.

The graph and the path rules are read from the checkout, the rebased
tree, so an edge `main` added is in them. What the rule gives up is the
rerun of `main`'s own crates on every rebase: a pair of merges that broke
`main` between them, neither rebased on the other, is found by the
nightly or by the next push that selects those crates, not by the next
unrelated force-push.

Every push of a branch selects all of its commits not on `main`, so a
second push selects the first one's crates again and the `tier4` status on
a head speaks for the whole branch; the store, below, answers for the
crates whose inputs did not move. A head stacked on another unmerged
branch selects that branch's commits too. When `origin/main...` the head
cannot be read (no such ref, a shallow clone, a branch that shares no
commit with `main`, as `badges`), the gate selects over the pushed range,
two dots where it has no merge base, and prints `push: cannot read
origin/main...<sha>: range <range>, the pushed range`; when git can read
neither, it tests in full.

**The push gate skips a crate whose inputs already passed on this box**
(#3615). Each selected crate has a key: a hash over every tracked file
whose change would select it by the rules above (its own directory's,
those of every crate it depends on through any edge, the kernel sources of
the libraries they link, and every workspace path in no crate:
the workspace `Cargo.toml`, `.cargo/`,
`data/`, the CMake project; `examples/` only for
`fb-steps`, `tests/data/` for the crates that read it, `docs/` and `clippy.toml` for none that links), read as git object ids from the
pushed commit's tree (`git ls-tree`, no file read but `Cargo.lock`, of which a crate's key holds the entries of its own tree), each submodule's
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

CI's `lint` job runs `devtools/test.py cargo-lint`: `cargo +<pin> fmt
--all --check`, `<pin>` being `docker/Dockerfile.base`'s `RUST_NIGHTLY`,
whose `rustfmt` the job installs (`rustfmt.toml`'s import options are
unstable, so the stable `cargo fmt` is no gate),
`cargo clippy --workspace --all-targets -D warnings` and `cargo check
--workspace --lib --bins` over every member under
`FB_RUST_DOC_ONLY=1`, the crates that link included: a check build
never links, and under the switch no build script needs the CMake build,
so the hosted runner, with no CUDA toolkit, no ROCm and no
`build-<backend>`, lints the whole workspace. It is the one gate of the
workspace lints (`undocumented_unsafe_blocks`, `missing_panics_doc`,
`missing_docs`, `clippy.toml`'s `disallowed_methods`, …) on every member.
The check is of the build that ships: `--all-targets` turns on the
dev-dependencies' `test-support` features, so clippy passes a library's call
of an item only a test build has (`Ledger::lease`), and the check refuses it.
At commit, a change to the
workspace runs its mirror, `cargo-lint --fmt-only`, the format check
alone; the other two build, which is minutes, so they have no mirror. `Cargo.lock`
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

- **`push` dispatches on the diff.** It reads the pushed head's commits
  not on `origin/main`, `origin/main...PRE_COMMIT_TO_REF` ("Gates", the
  range rule; by hand, `origin/main...HEAD` and, when the tree is dirty, its staged, unstaged and
  untracked non-ignored files, with a line saying so (#1502); a submodule is
  its own path, never the files in it), and runs tier 4 when a workspace
  path changed and nothing otherwise. The hook in `.pre-commit-config.yaml`
  is `always_run` with no `files:` filter, so the dispatch is written down
  once, in `test.py`. A push of a whole history carries no range, only
  its local ref, and changes every file of that ref's tree, which `push`
  lists: a branch of the tree's runs tier 4, the nightly's one-file
  `badges` branch ("Coverage") nothing, and a ref it cannot read runs
  tier 4. So does a push with no range git can read under the hook
  (neither `origin/main...` the head nor the pushed range, as in a
  shallow clone with no `origin/main`), with a line saying so. By hand, a range it cannot read (no `origin/main`)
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
- Cargo: a test binary can fail with every case passed. A test build
  that exits holding budget bytes on a device leaves with status 101
  ("The steps' tests", the leak case's row), and tier 4 prints each such
  line after the failed cases, with its binary
  (`leak <binary>: device <d> holds <n> budget bytes at exit`). The bytes
  are the process's, not a case's: run the binary's cases one at a time
  to find which kept them.
- Python: always pass `-rs`. Without it the suite looks identical on a GPU box
  and a laptop. CI's `test` job and the nightly pass it.
- A gate's log can be followed while the gate runs (`tail -f`): each
  cargo run's output is written there as it comes, so the last case
  named is the one running. The log ends with the gate's result line,
  `test.py <gate> PASS` or `FAIL`; a log without it is an unfinished
  run, or one killed, and proves nothing about the cases after its last.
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
not by climbing with `../`. A gate waits, saying so, while
another run holds the card, then while the card's VRAM is at or above
`GPU_FOREIGN_VRAM_PCT`, which is memory held by something that takes no lock.
Compute load never makes it wait. The two cards never block each other.

**The runs waiting for a card take it in the order they asked.** Each takes
a ticket under `<GPU_LOCK_DIR>/<backend>.queue/` and tries for the card only
with no live ticket before its own; the lock files are still what excludes,
so a run with no ticket (FelizJueves', or a tree whose `lib.sh` has none) is
kept off a held card and is only not ordered. A ticket is a file its owner
holds locked, so a waiter that dies is skipped. The waiting line says how
many runs are ahead and the card's reading, and prints again every
`GPU_WAIT_REPORT_SECONDS` (60), so a stall shows in the log. A run by hand
under the lock (`with_gpu_card cuda cargo test ...`) is built first, with
`--no-run`, as the gates build theirs: a compile under the lock is card time
every queued run waits out.

**`GPU_FOREIGN_VRAM_PCT` (20) is for a job that takes no lock**, another
user's or a binary run by hand: a device allocation that fails aborts, so a
run waits for that memory instead of starting beside it. It is a share of
the card, so on a large-memory card the reading with no process on it can
sit at or above it. That does not stall the box: when, for one whole
`GPU_WAIT_REPORT_SECONDS`, the reading moved by at most a point and compute
utilization stayed under `GPU_IDLE_UTIL_PCT` (5), the card is idle, the
reading is its own, and the run takes the card, saying so. On such a card set
`GPU_FOREIGN_VRAM_PCT` in the environment above the idle reading (30 where
it reads 20) and no run pays that interval.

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
holds it, 0 ahead in the queue, VRAM 31% (<GPU_LOCK_DIR>,
/tmp/fj-gpu-cuda.0.lock)`), with no change on FJ's
side. Set `GPU_LOCK_PATH` in the environment and one value reaches both. Like
FJ's, it is only as shared as `/tmp`, which a container does not share with
the host. The gates also run with no core files (`RLIMIT_CORE` 0), so a case
that aborts on purpose leaves no `core` in its crate's directory.

## The nightly

**Today (#985):** `devtools/test.py nightly`, run on this box by a systemd user
timer, `devtools/systemd/free-breakfast-nightly@.timer`. The weekly,
`devtools/test.py weekly`, is built the same way, its checkout, card lock,
issue and timer the nightly's pattern ("Sanitizers", below).

**The two cards take alternate nights (#4105)**, in two legs. The **CUDA
leg**, the steps below, is the whole night on the 3080 (`--preset default`),
on Monday, Wednesday, Friday and Sunday. The **HIP leg** ("The HIP leg",
below) is tier 4 of every crate, unskipped, on the gfx1200 (`--preset hip`),
from a timer of its own, on Tuesday, Thursday and Saturday: the push gate's
budget is met by moving cases off it to the nightly, and without this leg a
case moved off would never run on HIP again. The week is split by weekday
because a calendar timer has no "every other day"; Sunday is the CUDA leg's
so that the weekly's Sunday morning follows a CUDA night ("The weekly
run"). A change on main waits at most two nights for the CUDA leg, and
three for the HIP leg over the weekend.

1. **Check out `origin/main` clean** in `NIGHTLY_WORKTREE`
   (`devtools/config.sh`, under the primary checkout), after a
   `git fetch origin`. It is a detached worktree, made on the first night. Each
   later night resets it: tracked changes and untracked files go, in the
   submodules too, and ignored files stay, so the build directories are still
   warm. It never runs in the primary checkout, which may be mid-edit.
   `--rev` tests another commit.
2. **Run that checkout's own `test.py`**, so what runs is the code under test,
   not whatever the primary checkout has. Everything below is that run.
3. **Run the whole pytest suite**, `slow` included, with no
   `FREE_BREAKFAST_FAST_TESTS`, beside the cargo half ("Beside the cargo
   half", below). Its PySCF generator reruns take turns,
   each bounded and timed, and one whose inputs already passed is answered
   from a store ("The generator reruns", below). A hung case
   fails the night by name, never eats it (#3900):
   - **Each case has a timeout of its own**, `pyproject.toml`'s `timeout`,
     pytest-timeout's: 1,200 s, about twice the slowest case that is no
     generator rerun ([a record](measured/testing.md), "The nightly's
     timeouts"). A case past it fails as any case does, in the JUnit report
     and the record, and is named on the summary line (`pytest-timeout=`)
     and in the issue.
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
4. **Run the cargo half** (#1459), `link-free`'s tiers 1 to 3 and then `pr
   --all`'s tier 4, but with no `FREE_BREAKFAST_FAST_TESTS`, so the slow
   cases run ("Slow cases", below): tiers 1 to 3, then every crate's tier 4
   (its tests on the night's preset's card, under its lock; a held card is
   waited for, never shared). Each `cargo test` runs `--no-fail-fast`: a
   failing binary leaves every later binary and every later crate run, so
   one failure hides no other case (#4317; [a record](measured/testing.md),
   "The nightly's timeouts"). Its counts, per test binary, per crate (tier
   4's, a crate with no binary started named `NOT RUN`) and in total, go to
   the log beside a `slow cases run` line for each `cargo test`; its totals
   and the count of tier-4 cases that did not run go onto the summary line,
   those cases each named with its reason above it; and every case
   either `cargo test` reported goes into the record (see "Metrics"), timed,
   with the run's peak RSS and each card's peak memory. Its failure fails
   the night. **Each test binary has a deadline**, two hours, about five
   times the slowest binary of a finished night
   ([a record](measured/testing.md), "The nightly's timeouts"), kept by
   `devtools/case_runner.py`, which runs each (#3900): libtest prints a
   case's line when it ends, so a hung binary says nothing. Past it the
   binary's process group is killed and the runner names each case still
   running (with one test thread, the case whose line has no outcome yet;
   with more, every case the binary lists that did not end), each as a
   libtest failure, so a `fail` case of the record, and named on the summary
   line (`cargo-unfinished=<binary>::<case>`) and in the issue.
   **A binary near its deadline is a warning** (#7384), before a later
   night kills it: one that ended in time but past its leg's share of the
   deadline (`NEAR_DEADLINE`, which `devtools/test.py` hands the runner as
   `FB_CASE_RUNNER_SHARE`; unset, as in a run by hand, no warning) is
   named by the runner with its package, its seconds and their percentage
   of the deadline, printed by the night as `nightly:   warning: …` and
   named on the summary line. It fails nothing and opens no issue. The
   CUDA leg's share is 0.35: the heavy cubic cases take up to 2.72 times
   their 3080 time on the gfx1200 (PR #6932), so a binary under the share
   there is under 0.95 of the deadline on the HIP leg, the rest night-to-night
   spread. The HIP leg's is 0.75, the card's own margin: the smallest
   headroom a binary was split to is 1.3 times (the same PR).
5. **Compile the other backend**, `devtools/cross-backend-check.sh` with
   `CROSS_CHECK_BACKEND` the backend the night's card is not (HIP on the
   CUDA night), after pytest and beside the cargo half as it is, whatever
   that half's result: the kernel libraries
   through the other front end, the hole no single-backend run sees
   ("Gates"). Its verdict is a `cross-backend=` field of the summary line
   and a case of the record, `devtools/cross-backend-check.sh::HIP`, with
   status `pass`, `fail` or `skip`. A failure fails the night, its tail in
   the log; exit 2, the check could not run (no toolchain and no image),
   is a skip, printed with the script's reason, never a pass. On the CUDA
   night `devtools/kernel-tidy.sh` then reads the HIP tree that compile
   leaves: clang-tidy's naming check over the hand-written kernel sources
   ([`style.md`](style.md), "Naming"), its verdict the `kernel-tidy=`
   field. A finding fails the night; exit 2, and a tree that did not
   compile, is a skip with its reason.
6. **Record the run** (see "Metrics"), pass or fail, and print the
   record's peaks and the slow-case check's lists ("Slow cases") to the
   log. A case or a binary on them fails the night, the record written
   first.
7. **File the night's issue** ("Failures open an issue" below): a failure
   opens or comments on it, a pass closes it.

**The night runs no coverage.** The coverage run is a second build and a
second whole tier 4, instrumented and with every slow case, hours a night
has not got; it is a leg of the weekly ("The weekly run"), its one
recorded home, and the night's summary line says `coverage=weekly`.

It logs to `<primary>/.slow-tier-reports/nightly-<stamp>-<rev>-default.log`,
with pytest's report, and the logs of the legs run beside the cargo half
while they run, in `<log>.results/`, and appends
`test.py nightly PASS  rev=…  preset=default  mode=nightly  stamp=…  cargo=P/F/I  cargo-skipped=N  cross-backend=HIP:pass  kernel-tidy=pass  coverage=weekly  metrics=…`
to `summary.log`, with `issue=…` after it when the night filed one.
A night still running, or killed partway, has its log, with each case
that ran, and no line on `summary.log` ("Reading a gate's run"); what
reads a finished night reads that line.
`coverage=weekly` is every whole CUDA night's: the number is the weekly's
("Coverage"). `cargo=`
is the cargo half's passed, failed and ignored over both its `cargo test`
runs (libtest counts a slow case as passed either way; the `slow cases run`
lines say it ran). `cargo-skipped=` is how many tier-4 cases did not run,
which is 0 unless wwr saw no device; the `cargo tier 4 skipped:` lines
printed just above the summary name each. `cross-backend=` is the other
backend's compile, `pass`, `FAIL` or `skip` (its reason on the
`cross-backend … SKIPPED` line of the log), and `kernel-tidy=` the naming
check's, the same three. `mode=nightly` names the log
(`nightly_stale.py` rebuilds its path from it). `pytest-timeout=` and
`pytest-unfinished=`, after `stamp=`, name the pytest cases that timed
out and those in flight when the phase ended (step 3), and
`cargo-unfinished=`, after `cargo-skipped=`, the cargo cases still
running when their binary met its deadline (step 4), and
`cargo-near-deadline=<package>:<binary>:<seconds>`, after it, the
binaries that ended past their leg's share of it; each is left out
when there are none. The exit status is the first failing phase's. `devtools/test.py nightly --dry-run` prints the phases and
what each runs, and fetches and runs nothing. A `--rev` run's summary line
carries `ref=REF`, so it is never mistaken for the timer's night.

### Beside the cargo half

Steps 3 to 5 start together (#7653): the cargo half in the night's own
thread, and beside it, in one thread of their own, pytest and then the
cross-backend compile, which need no card. Run in turn, the card idled
for the whole pytest phase.

- **The card is the cargo half's.** Its tier 4 takes the card's lock
  as ever; neither leg beside it takes one, since no pytest case and
  no compile runs anything on a card.
- **Cores apart.** The cores the night may use are cut in two by whole
  physical cores (`split_cores`), no core with a thread on each side:
  the first half, the larger of an odd count, is the cargo half's, the
  rest the legs' beside it. Each side's thread is pinned
  (`sched_setaffinity`, as `taskset` does), and every process it
  starts with it, so tier 4's case times stay those of a run with its
  cores to itself, which the slow-case check and the timing page read.
  A thread that cannot be pinned says so in the log and runs on.
- **The job counts are split, not doubled.** Each side's are held to
  its cores: the cargo half's `-j` and the cross-backend compile's are
  the night's (`BUILD_JOBS`, or `--jobs`) or their side's core count,
  whichever is smaller, and pytest's workers are `JOBS` or half its
  side's cores, the other half left to the one generator rerun whose
  pools run beside the workers ("The generator reruns"); a rerun keeps
  its eight threads a pool, the count its file was written at. The
  split's line in the log names each side's cores and counts.
- **A log each.** The cargo half writes the night's log as it comes.
  Each leg beside it writes one of its own, `<log>.results/pytest.log`
  and `<log>.results/cross-backend.log`, since two writers' lines would
  interleave and each leg's report is read back from its own; both are
  appended whole to the night's log, each under a line naming it, once
  the legs are over. Until then a night still running, or killed
  partway, has its pytest cases in `pytest.log`.
- **The results are the night's as before**: each leg's fields on the
  summary line in the night's order, its cases in the record, its
  failure the night's, and the exit status the first failing phase's
  in that order, whichever ended first. A failed or killed pytest
  phase leaves the cargo half whole, and a failed cargo half the legs
  beside it.
- **One side alone is not split.** The HIP leg, and a reduced run
  that selects phases of one side only, pin nothing and keep their job
  counts.

### A reduced run

`devtools/test.py nightly --only PHASE[,PHASE…]` runs some of the night's
phases and nothing else, by hand: `--only timing` refreshes the
README's timing badge without the
hours of the rest. The phases are `pytest` (step 3), `cargo` (step 4),
`cross-backend` (step 5) and `timing` (the timing
page, "Metrics"), run as the night runs them (`pytest` and
`cross-backend` beside `cargo`, the rest in its order) whatever order
they are named in; the HIP leg takes `cargo` alone, and any other phase on it is refused,
exit 2. An unknown phase is argparse's error, exit 2, and so is
`coverage`, which is no phase of the night: the error names the weekly.

- **The outer half is the night's.** Steps 1 and 2 run as ever: the fetch,
  `origin/main` (or `--rev`) checked out clean in `NIGHTLY_WORKTREE`, and
  that checkout's own `test.py` run with `--only` passed on, so what a
  badge shows is `origin/main`'s. A checkout whose `test.py` predates
  `--only` refuses it, exit 2. Each phase takes the card's lock as the
  night's does.
- **A selected phase is the night's phase**, unchanged: `timing` renders
  the page from this host's records already on `metrics`, since a reduced
  run adds none, and publishes it as the night's last step does.
- **It is no night.** Step 6 (the `nightly` record, and so the slow-case
  check, which reads it) and step 7 (the issue) are a whole night's alone,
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
`devtools/systemd/free-breakfast-nightly-hip@.timer` at 02:30 local time on
the nights the CUDA leg does not run, on a box with a HIP card. It is the
CUDA leg's steps 1, 2, 4, 6 and 7, with step 4's tier 4 alone:

- **Its own checkout**, `NIGHTLY_WORKTREE` with `-hip` after it, made and
  reset as step 1's: a leg run by hand, or one past its night, may overlap
  the other, and one must never reset the other's tree mid-run.
- **Tier 4 of every crate**, unskipped (no `FREE_BREAKFAST_FAST_TESTS`),
  under the HIP card's lock, each test binary under `devtools/case_runner.py`
  with its deadline, its warning at the HIP share of it (step 4) and
  `--report-time` case times, `--no-fail-fast`, its
  counts per crate and the cases that did not run printed as the CUDA leg's.
  It skips no case.
- **Not run on it:** pytest, tiers 1 to 3, the cross-backend compile (the
  CUDA leg's step 5 compiles HIP) and the timing page. None needs
  the HIP card, and each has its one home on the CUDA leg.
- **Its log** is `nightly-<stamp>-<rev>-hip.log`, and its summary line the
  CUDA leg's with `preset=hip`, less the fields of what it does not run
  (`pytest…=`, `cross-backend=`, `coverage=`). Its record is a `nightly`
  record with `preset` `hip` and `backend` `hip`; the slow-case check runs
  over it, since the push gate's budget holds on both cards.
- **A failed HIP leg files** as a failed CUDA night does ("Failures open an
  issue"), under its own title, `Nightly fails on origin/main on the HIP
  card`, so a HIP pass never closes the CUDA leg's issue, nor the other way
  round.
- `test.py nightly --preset hip --dry-run` prints its plan.

### The generator reruns

A PySCF reference's test reruns its generator and holds the fresh file to
the committed one (the casscf, NEVPT2, RASSCF and dipole references under
`mcscf/gpu/tests/data/` and `mrpt/gpu/tests/data/`). Their home is the nightly: the PySCF cases' home
is the box's virtualenv ("Gates"), and each costs seconds to minutes alone.
They stop the night only when they run unbounded, which is what held the
nights (#3900; [a record](measured/testing.md), "The generator reruns"): a
generator's small matrices with every core's BLAS and OpenMP threads,
several of them at once under pytest's eight workers.

So each runs through `tests/pytest/rerun.py`, and none is left to a hand
check:

- **One at a time.** The reruns of a pytest run take turns on a lock in
  the temporary directory, whatever the worker count.
- **Eight threads a pool**, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and
  `MKL_NUM_THREADS` alike: the generators' own (each module docstring's
  command), at which the committed files were written, and the count the
  timeouts below are set at. A rerun at another count agrees to threaded
  rounding only, which each test's bar covers by its analysis, not by the
  count: `test_casscf_hessian_reference.py`'s arrays are each held at 1e-8
  of its root's Hessian's largest, its difference `relaxed_fd` through the
  Hessian, the bar its comment derives, met at one, four and eight (#3907).
  A generator carries up to three OpenBLAS copies (numpy's, scipy's and
  PySCF's), each its own pool, so a rerun keeps up to about fifteen cores
  busy ([a record](measured/testing.md), "The generator reruns").
- **A timeout of its own**, about three times the longer of its times
  ([a record](measured/testing.md), "The generator reruns"); past it the
  child is killed and the case fails, naming the command. The wait for the
  lock is not counted, nor in the case's own timeout (step 3, above): the
  runner stops that clock while it waits, and once it has the lock gives it
  at least the child's timeout and two minutes, so the child's is the one
  that fires.
- **The wait is recorded apart from the work.** Eight workers' reruns
  queue on the one lock, so a case's seconds with its wait in them count
  the turns ahead of it again, and the cases sum to several times the
  phase's wall time. The runner times each rerun's wait and its child
  apart; `tests/pytest/conftest.py` takes its hook, which puts a case's
  wait on its report as the `rerun_wait` property. The record's case has
  it as `wait`, and its `seconds` are the rest ("Metrics"); the case's
  finished line in the log says `waited <seconds>s` after its seconds.
  A reader of `seconds` reads the work.
- **One thread a pool in the workers.** Every pytest process runs with
  each of the runner's pools at one, however it is launched (CI's job,
  the nightly, a by-hand `-n 8`, no xdist): `pyproject.toml`'s addopts
  loads `devtools/pytest_plugins/worker_pools.py`, which sets them
  before any conftest or test module imports numpy or PySCF, and xdist's
  workers inherit them (#3916). A rerun's child sets its own eight. A
  plugin beside the one config, not a conftest under `tests/pytest/`,
  which stays config-free. A case that runs PySCF in its worker rather
  than in a rerun, as `test_rasci_reference.py`'s FCI cases do,
  otherwise takes every core a pool,
  and beside a rerun the two oversubscribe each other (#3910, #3916;
  [a record](measured/testing.md), "The generator reruns"). The workers
  are the suite's parallelism: eight at one core and the one rerun's
  fifteen fit the box.

**A rerun with nothing changed is answered from a store of passes.** A
generator is deterministic to its test's bar and no Rust or device code
feeds it, so a night after a night that changed nothing it reads would
prove nothing new. Where the run names a store (`FB_RERUN_STORE`,
`fb-rerun-passes/` in the common git directory, beside the push gate's), a
case's first rerun asks it (`tests/pytest/rerun_store.py`), and an answered
case passes there, no child run, before it waits for the lock.

- **The key is what the case read, recorded and never listed by hand.** The
  child and each Python process it starts, forked or spawned, report every
  file they open and directory they list
  (`tests/pytest/rerun_trace/sitecustomize.py`, Python's audit events): the
  generator, the modules it imports, its inputs, and a file it looked for
  and did without. The pytest process reports what the test module opened,
  the committed files. To these go the test module and the test files it
  imports, the runner, the store and `uv.lock`. Each is held by its git
  blob id. What is no file is held by value: the command, the thread
  count, the Python version, the machine, the installed distributions'
  versions, the variables a numeric library reads, and PySCF's
  configuration files. A module that would newly shadow an import, which
  no read shows, is the weekly's to find.
- **Only a whole pass is stored**, once the case's teardown has passed: a
  failure, a skip or a timeout stores nothing. Neither does a pass with an
  input that is not known: a child that left no trace, one that started a
  program that is no Python, or a file changed while the case ran. An
  entry is one file a case, renamed into place, and one that cannot be
  read answers nothing.
- **A pass answers for seven days**, from its own run: an answer does not
  renew it.
- **The weekly reruns every generator** (`FB_RERUN_ALL`, its generator leg,
  "The weekly run"), whatever the store holds, and stores the passes the
  next nights are answered from. A week that does not run leaves the
  entries to expire, and the night after reruns them.
- **The line says which.** The case's finished line has `[answered from the
  store: passed at <commit>]`, or `[ran: <why>]`, the first part of the key
  that differed, with `not stored: <why>` where its pass could not be; the
  night's log counts the two. An answered case of the record has
  `answered`, the pass's commit ("Metrics"), and its `seconds` are no time
  of a generator.
- **The two timers' runs alone have a store.** CI skips these cases, and a
  run by hand sets no `FB_RERUN_STORE`, so it runs each generator.

Each rerun's timeout, set from its times ([a record](measured/testing.md),
"The generator reruns"), a timeout under a minute a minute:

| Test module | Generator (its part) | Timeout |
|---|---|---|
| `test_dw_casscf_derivative_reference.py` | `dw_casscf_derivative_reference.py` | 2,700 |
| `test_dw_casscf_hessian_reference.py` | `dw_casscf_hessian_reference.py` | 1,800 |
| `test_casscf_dipole_derivative_reference.py` | `casscf_dipole_derivative_reference.py`, three cases | 1,500 |
| `test_casscf_cubic_reference.py` | `casscf_cubic_prototype.py` | 1,800 |
| `test_casscf_hessian_reference.py` | `casscf_stretched_reference.py`, `--part hessian --part directional` | 750 |
| `test_casscf_gradient_reference.py` | `casscf_gradient_reference.py`, then `casscf_stretched_reference.py --part gradient` | 480 |
| `test_casscf_nac_reference.py` | `casscf_nac_reference.py` | 400 |
| `test_nevpt2_gradient_reference.py` | `nevpt2_gradient_reference.py`, the frozen core | 420 |
| `test_rasscf_reference.py` | `rasscf_reference.py --check-guard` | 1,050 |
| `test_dw_rasscf_reference.py` | `dw_rasscf_reference.py --check-guard` | 1,200 |
| `test_nevpt2_reference.py`, two cases | `nevpt2_reference.py --only`, one case each | 60 each |
| `test_qd_nevpt2_reference.py`, two cases | `qd_nevpt2_reference.py --only`, one case each | 60 each |
| `test_qd_nevpt2_uniform_reference.py` | `qd_nevpt2_uniform_reference.py --only`, one case | 120 |
| `test_casscf_dipole_relaxed_reference.py` | `casscf_dipole_derivative_reference.py --relaxed` | 60 |
| `test_sa_terms_one_root_reference.py` | `casscf_hessian_prototype.py --z-terms` | 60 |

All but the five NEVPT2 and
QD-NEVPT2 cases are `slow`, and all need the `tools` group, so CI skips
every one.

`tests/pytest/test_rerun.py` holds the runner to this, and fails a PySCF
test module that starts a process of its own;
`tests/pytest/test_rerun_store.py` holds the store, over a planted
checkout. A generator regenerates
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
than its leg's hours, or is a FAIL, and says
"no nightly has run here" when there is none but the timer is installed. A
leg's hours are its timer's largest gap between nights and half a day: the
CUDA leg's `NIGHTLY_STALE_HOURS` (60, `devtools/config.sh`, over Friday to
Sunday's 48), the HIP leg's `HIP_HOURS` (84, `devtools/nightly_stale.py`,
over Saturday to Tuesday's 72), so one missed night warns by the next
working day and an off night never does. Lines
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
  see one phase work, or refresh the timing badge, run a reduced run inside the
  combined devcontainer instead, `devtools/test.py nightly --only
  timing` ("A reduced run"): no record, no issue, and the timer's
  next night is still the one the staleness check reads.
- **It fires at 02:30** local time (`OnCalendar`) on Monday, Wednesday,
  Friday and Sunday, the HIP leg at 02:30 on Tuesday, Thursday and Saturday.
  A night missed while the box was off is not caught up at boot
  (`Persistent=false`).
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
weekly's coverage table goes beside them, in `coverage/YYYY-MM.jsonl`, and
its kill matrices in `mutants/YYYY-MM.jsonl`, each its own schema
("Coverage" and "The mutant round", under "Redundancy").

- **The worktree** is `METRICS_WORKTREE` in `devtools/config.sh`, under
  the primary checkout, so every worktree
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
  same board would share it, hence `METRICS_HOST`; set it on a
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
  on the held card is the tests' and the display's. One reading more
  goes to the log as tier 4's tests take the card, a line a card with
  its used and free memory, so a plan refused for memory there
  ([memory.md](memory.md), "Finish") is beside what another tenant held.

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

A record, schema version 5 (#7651; schema 4, #3721, has no case's
`wait`, a rerun's wait in its case's `seconds`; schema 3, #3611, has no
`tier4.cached`, and a push the store answered whole left no record; schema
2, #2293, has no `tier4`, a `null` `build` and no `push` kind; schema 1
also has no `peak_rss` or `peak_device` and no cargo case's time):

| Field | Meaning |
| --- | --- |
| `schema` | `5` |
| `kind` | `nightly` or `push`. The series also holds the C++ tree's `weekly` (its clean-build night) and `manual` (`test.py pr --record`) records |
| `started`, `finished` | UTC, ISO 8601 |
| `host` | the machine (`METRICS_HOST`, else its board from DMI); comparisons only ever use one host's records |
| `commit` | the full SHA that was tested; a push's, the pushed range's head |
| `backend`, `preset` | as the gate printed them |
| `gpu` | `name`, `driver` (version), `vram_mib`; `null` where the vendor tool cannot say |
| `toolchain` | `clang`, `cmake`, and `nvcc` or `hipcc`: versions, the compilers' read from `build-<backend>`'s own configure |
| `build` | tier 4's build: `mode` (`clean` when cargo reported no unit fresh, else `incremental`; a push's is incremental, and so is the nightly's, whose checkout keeps its build directories warm), `wrapper` (the `RUSTC_WRAPPER` the crates compiled through, `sccache`, or `null` for none: a cached compile's seconds are not an uncached one's), `cmake_seconds` (the CMake project's build), `cargo_seconds` (`cargo test --no-run`), `compiled` and `fresh` (packages, from cargo's compiler-artifact messages), `crates` (each compiled crate's seconds, the sum of its units' durations in `--timings`' report; `{}` when nothing compiled, `null` when the report could not be read); `null` where tier 4 did not build. Schema 2's is `null`; the C++ tree's records carried its build here: `mode`, `launcher`, `jobs`, `seconds`, and a clean build's per-file `files` |
| `tier4` | tier 4's test run: `crates` (the crates it ran), `path` (the first path that selected them, as the gate's line names it; `null` for every crate's, the nightly's), `seconds` (the device run's, under the card lock, the budget's clock), `binaries` (each test binary that printed libtest's result line: `binary` as `cases` names it, `package`, a doc-test's its crate, `cases` it ran, passed or failed, and `seconds`, libtest's `finished in`), `skipped` (every case that did not run, `<binary>: <case> -- <reason>` as the gate printed it), `cached` (each crate the push gate's store answered instead of a run, "Gates": `crate`, and the `commit`, `date`, `passed` and `ignored` of the stored pass; empty when the store answered none, and always the nightly's); `null` where tier 4's tests did not run and the store answered no crate |
| `cases` | per test case (a push record's is empty): `name` (the pytest node id, or for a cargo case its binary's package and source and the libtest path, `fb-core-arena tests/plan.rs::case`), `binary` (`pytest`, or `cargo <package> <source>`, a doc-test's `cargo <crate> doc-tests`, or the nightly's other-backend compile's `devtools/cross-backend-check.sh`, named `devtools/cross-backend-check.sh::<backend>`), `status` (`pass`, `fail`, `skip`; a cargo case reported ignored is `skip`), `seconds` (a cargo case's is libtest's `--report-time`, its wall time in its binary: a device case's on one thread, a host case's beside its neighbours on libtest's threads, unless its binary was re-timed on one ("Slow cases"); `null` for a doc-test and a skipped case, which libtest does not time; a pytest case's is its own, less `wait`), `wait` (on a pytest case that ran a generator rerun alone: the seconds its reruns queued for their lock, "The generator reruns"), `answered` (on a pytest case the store of reruns' passes answered alone: the commit of the pass; its `seconds` time no generator). From pytest's JUnit XML and the nightly's cargo tests (libtest's output, each binary's package from the compiler-artifact messages of `--message-format=json-render-diagnostics`). The C++ tree's records also carry its gtest cases, with their `slow` |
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

- **A crate's device cases are one test binary's, run with one test
  thread.** The
  cases run serially, in one process, on one card that the run holds whole.
  The card is held for them alone: a case that is not ignored needs no
  device ("Selecting GPU tiers in cargo"), so the gates run those first,
  the host run, on libtest's threads with no card held, then the device
  run, `--ignored`, under the lock. A binary with no device case, a
  crate's `tests/host/` among them, so never holds the card, and no list
  says which: the case's own `#[ignore]` does. The counts, the skip list,
  the store's pass and the `tier4` status are the two runs' together, a
  case counted once, and a failure in either fails the gate.
  That is the C++ gates' model since PR #499: one gtest process per GPU
  binary, because a process per case paid the device's context init on every
  case, and that was most of the batch's wall clock. So a by-hand run
  passes `--test-threads=1` as the gates do; without it a binary's cases
  share the card. A case that reads this process's device memory twice and
  takes nothing else of its process to have allocated in between does not
  rest on the flag: its binary's device cases each hold
  `steps/tests/common/mod.rs::hold_the_card`, one at a time, so it passes on
  libtest's parallel threads too (#1988, #2341). The hold's guard is
  that case's leak check as well: it reads each device's budget bytes,
  less those declared planted, when taken and when dropped, and a drop
  that finds another count panics with `leak: device <d> holds <n> budget
  bytes more than the case holding the card found` (or `fewer`), so
  libtest names the case; dropped on a panicking thread it says nothing.
  A case binds it first, so it drops after the case's run is torn down.
  The count is exact where one case runs at a time, which the one test
  thread gives every binary; on parallel threads a device case that
  does not take the hold moves a holder's count. No case reads the card's
  free memory twice: every tenant of the card moves it, a desktop
  session or a host process among them, and neither a lock of the
  process nor the gates' whole-card lock (`with_gpu_card`), which is
  across the gates' processes alone, keeps those off. The leak case
  (`steps/tests/leak_device.rs`) reads this process's own on either
  card, on CUDA NVML's figure for this process: 0 bytes from the clean
  chain's first pass to its last and 12 MiB with the planted 4 MiB a
  pass, beside another tenant of the card ([a
  record](measured/testing.md), "The leak case's own device memory").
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
  static caches would OOM beside another's (#1248), a share of a
  crate's slow cases that would pass a binary's nightly deadline ("The
  nightly", step 4) beside the rest on the slower card (#6827), and a
  sanitizer's planted self-check, built only under its feature. A child
  re-run passes its case's whole path.
  `doc_check/tests/test_binaries.rs` lists each held crate's binaries and
  why each is apart, so a new top-level file under its `tests/` fails; `fb-steps`, `fb-mcscf`, `fb-mrpt`, `fb-integrals`,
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
  device. Only then does it run them, `--ignored`. Either way it prints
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
edge, read from `cargo metadata`, in debug, the device cases on one test thread. The
hand-written path rules of "Selection" below are in `devtools/test.py`:
a module's `kernels/` affect the crate beside them that links them
(`<module>/sys/`, or `<module>/gpu/` for `fb-recipes`, `fb-mp2`, `fb-cc`,
`fb-ci` and `fb-core-gpu`, which have no `-sys` crate) and so that crate's reverse dependents, `docs/` and
`README.md` only `fb-doc-check`, `examples/` only `fb-steps`
(whose tests run them through the binary), `clippy.toml` only `fb-doc-check`, `tests/data/` and `Cargo.lock` the crates "Selection" reads from the tree, and any other file outside
every crate the whole workspace (`data/` and `Cargo.toml` among
them). `pr --all`
runs every crate's tier 4.

Tier 4 runs no clippy and no rustdoc: CI's `cargo-lint` and `link-free`
lint and document every member, the crates that link included, under
`FB_RUST_DOC_ONLY=1`, which needs no card and no library ("Gates",
above).

**Tier 5 needs a second device, and extends the same rule.** Its case
says `#[ignore = "tier 5: needs two GPUs"]` on a function named
`tier5_...`, and `fb-doc-check` holds the pair both ways. The probe's count
decides it: with two devices or more, the device run runs it beside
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
("What runs when") and `test.py coverage` ("Coverage"; the weekly's leg, or by hand), each of which
clears it and says so on a `slow cases run` line. It is the C++ rule's case, past about 1.5 s
outside its family's representative, and it carries the reason in the
case. A case reads the switch through a function named `fast_tests`, and
the list below names every case that calls it and nothing else, one line
a file, its families' representatives after `representatives`, which
`fb-doc-check`'s `doc_lists.rs` holds both ways; what a case does is its
doc comment's:

- `cc/gpu/tests/hessian_xi_device.rs`: `xi_is_omegas_central_difference_and_the_harness_tangent`; representatives `xi_is_omegas_central_difference_in_its_integrals`.
- `ci/gpu/tests/rdm3_device.rs`: `trans_rdm3_matches_every_pair_of_the_qd_goldens`, `trans_rdm3_f3_matches_every_pair_of_the_qd_goldens`; representatives `trans_rdm3_over_open_shells_matches_the_host_oracles`, `trans_rdm3_f3_at_bra_equal_ket_is_rdm3s`.
- `ci/gpu/tests/rdm_device.rs`: `the_full_layout_over_three_chunks_matches_the_host_oracle`, `the_symmetric_layout_at_cas_10_10_matches_the_host_oracle`, `the_transition_rdms_over_five_pairs_of_chunks_match_the_host_oracles`, `the_symmetric_transition_rdms_at_cas_10_10_match_the_host_oracles`, `the_restricted_space_of_10_orbitals_matches_the_host_oracles`; representatives `the_full_layout_matches_the_host_oracle`, `the_symmetric_layout_matches_the_host_oracle`, `the_transition_rdms_match_the_host_oracles`, `the_symmetric_transition_rdms_match_the_host_oracles`, `the_restricted_space_matches_the_host_oracles`.
- `ci/gpu/tests/sigma_device.rs`: `the_full_layout_over_two_chunks_matches_the_host_oracles`, `a_singlets_sigma_over_three_chunks_is_the_symmetric_layouts`; representatives `the_full_layout_matches_the_host_oracles`, `a_singlets_sigma_over_its_pivots_is_the_symmetric_layouts`.
- `ci/gpu/tests/strings.rs`: `a_spaces_blocks_at_six_orbitals_are_the_determinants_meeting_both_limits`; representatives `a_spaces_blocks_are_the_determinants_meeting_both_limits`.
- `core/gpu/src/device/fault/tests.rs`: `a_failed_allocation_aborts_naming_wwr_malloc`; representatives `a_failed_copy_is_the_callers_result_naming_the_call_and_the_code`.
- `core/gpu/src/device/gpu_tests.rs`: `a_gemm_past_two_to_the_21_columns_is_the_hosts`; representatives `a_one_tile_product_over_a_long_inner_dimension_is_the_gemms`.
- `core/gpu/src/flow/tests.rs`: `two_steps_on_one_gpu_lock_never_run_at_once_and_without_the_semaphores_they_do`; representatives `the_execute_records_each_acquisition_and_no_take_is_contended`.
- `integrals/gpu/src/conventional/build_tests.rs`: `the_fp32_copies_are_the_casts_and_their_products_are_within_the_bound`, `with_no_key_the_resident_rows_are_every_row_the_remainder_holds`, `the_screened_slabs_are_within_the_reported_bound_of_the_unscreened`; representatives `the_fp32_early_iterations_give_the_fp64_energies`, `water_g_and_x_are_pyscfs_on_one_gpu_and_two_streamed_and_resident`, `the_default_threshold_drops_tasks_within_the_reported_bound`.
- `integrals/gpu/src/conventional/files_tests.rs`: `a_loaded_manager_gives_the_writers_j_and_k`; representatives `the_conventional_slabs_round_trip`.
- `integrals/gpu/src/conventional/screen_tests.rs`: `the_default_threshold_drops_tasks_within_the_reported_bound_in_cc_pvdz`; representatives `the_default_threshold_drops_tasks_within_the_reported_bound`.
- `integrals/gpu/tests/device/cubic_explicit_device.rs`: `zinc_hydrides_cubic_matches_the_difference_of_the_explicit_pass`; representatives `waters_cubic_matches_the_difference_of_the_explicit_pass`.
- `integrals/gpu/tests/device/cubic_first_order_device.rs`: `water_in_cc_pvdz_first_order_slices_match_the_hessians_difference_at_any_run_width`, `zinc_hydride_first_order_slices_match_the_hessians_difference_at_any_run_width`; representatives `water_first_order_slices_match_the_hessians_difference_at_any_run_width`.
- `integrals/gpu/tests/device/cubic_jk_derivative_device.rs`: `first_order_derivative_jk_matches_the_gradient_its_symmetry_and_itself_in_blocks_in_cc_pvdz`; representatives `first_order_derivative_jk_matches_the_gradient_its_symmetry_and_itself_in_blocks`.
- `integrals/gpu/tests/device/df_gradient_device.rs`: `pass_two_over_a_store_of_every_orbital_is_the_sum_of_its_pieces`, `pass_two_over_several_densities_is_each_density_alone`; representatives `the_pass_matches_the_energys_difference_on_a_skew_water`, `the_shared_pass_on_water_is_each_adjoints_own`.
- `integrals/gpu/tests/device/df_hessian_device.rs`: `narrowest_and_split_passes_agree_with_the_widest_fused_one`, `two_gpus_of_one_card_give_one_gpus_hessian`, `one_occupied_column_a_batch_matches_one_walk`, `a_store_and_its_partner_one_column_a_batch_and_on_two_gpus_is_the_plain_run`, `gpus_of_one_card_give_one_gpus_explicit_and_cross_terms`, `localized_cross_terms_hold_to_the_canonical_ones`; representatives `the_pass_matches_the_gradients_difference_on_a_skew_water`, `explicit_terms_match_pyscf_on_a_skew_water_and_formaldehyde`, `a_store_and_its_partner_of_every_orbital_match_pyscf`, `the_held_u_matches_it_formed_every_walk`.
- `integrals/gpu/tests/device/gradient_device.rs`: `zinc_hydride_in_cc_pvtz_matches_pyscf`; representatives `water_in_cc_pvdz_matches_pyscf`.
- `integrals/gpu/tests/device/jk_derivative_device.rs`: `two_gpus_of_one_card_give_one_gpus_derivative_jk_at_every_other_placement`; representatives `two_gpus_of_one_card_give_one_gpus_derivative_jk`.
- `integrals/gpu/tests/device/rhf_cubic_fit_device.rs`: `the_waters_fit_part_is_the_hessians_difference_along_one_coordinate`; representatives `the_skew_water_matches_the_hessians_difference`.
- `integrals/gpu/tests/device/three_center_cubic.rs`: `matches_the_difference_of_the_hessian_at_f_and_l_6`, `matches_the_difference_of_the_hessian_at_g_and_l_8`; representatives `matches_the_difference_of_the_hessian_is_symmetric_and_sums_to_zero`.
- `integrals/gpu/tests/device/three_center_derivative.rs`: `assembled_blocks_match_the_contracted_gradient_at_g_and_l_8`, `assembled_blocks_match_the_contracted_gradient_in_cc_pvtz`; representatives `assembled_blocks_match_the_contracted_gradient_in_cc_pvdz`.
- `integrals/gpu/tests/device/three_center_gradient.rs`: `matches_the_difference_and_sums_to_zero_at_g_and_l_8`; representatives `matches_the_difference_and_sums_to_zero_in_cc_pvdz`.
- `integrals/gpu/tests/device/three_center_hessian.rs`: `matches_the_difference_of_the_gradient_and_sums_to_zero_at_g_and_l_8`; representatives `matches_the_difference_of_the_gradient_and_sums_to_zero_in_cc_pvdz`.
- `integrals/gpu/tests/device/three_center_run_device.rs`: `the_shared_pass_at_g_and_l_8_is_each_adjoints_own`, `the_shared_pass_on_decapentaene_is_each_adjoints_own`; representatives `the_shared_pass_on_water_is_each_adjoints_own`.
- `integrals/host/tests/host/df_metric_cubic.rs`: `the_metric_cubic_is_the_hessians_central_difference`; representatives `the_metric_cubic_is_symmetric_and_translationally_invariant`.
- `integrals/host/tests/host/hessian_store.rs`: `the_waters_blocks_are_the_derivative_matrices_central_difference`, `the_waters_run_at_a_time_is_the_whole_stores_contraction`, `the_waters_gathered_first_derivatives_are_the_matrices_built_directly`, `the_first_derivatives_in_cc_pvtz_contract_to_the_gradients_contracted_forms`, `the_map_moves_a_contracted_first_derivative_by_at_most_its_dropped_bound`; representatives `the_blocks_are_the_derivative_matrices_central_difference`, `a_run_at_a_time_is_the_whole_stores_contraction`, `the_gathered_first_derivatives_are_the_matrices_built_directly`, `the_first_derivatives_contract_to_the_gradients_contracted_forms`, `the_map_moves_a_gathered_first_derivative_by_at_most_its_dropped_bound`.
- `integrals/host/tests/host/one_electron_cubic.rs`: `the_kinetic_cubic_is_the_hessians_central_difference`, `the_attraction_cubic_is_the_hessians_central_difference`; representatives `the_overlap_cubic_is_the_hessians_central_difference`.
- `integrals/host/tests/host/one_electron_derivative.rs`: `the_kinetic_derivative_contracted_is_its_gradient`, `the_potential_derivative_contracted_is_its_gradient`; representatives `the_overlap_derivative_contracted_is_its_gradient`.
- `integrals/host/tests/host/one_electron_hessian.rs`: `the_potential_hessian_is_the_gradients_central_difference_in_cc_pvtz`; representatives `the_potential_hessian_is_the_gradients_central_difference`.
- `integrals/host/tests/host/r_moment.rs`: `znh2_in_cc_pvtz_through_g_matches_pyscf`; representatives `co_in_cc_pvtz_matches_pyscf`.
- `integrals/host/tests/host/r_moment_hessian.rs`: `co_is_the_difference_symmetric_and_moves_the_origin_back`; representatives `water_is_the_difference_symmetric_and_moves_the_origin_back`.
- `integrals/sys/tests/device/conventional.rs`: `the_passes_build_g_of_water_in_cc_pvqz_in_the_g_shells_rows`; representatives `the_passes_build_x_and_g_of_hydrogen_fluoride_in_one_batch_and_several`.
- `mcscf/gpu/tests/device/adjoint_xy_device.rs`: `the_skeleton_is_the_second_difference_of_its_functional`; representatives `at_the_casscf_adjoint_the_skeleton_is_e_xy_less_its_curvature`.
- `mcscf/gpu/tests/device/adjoint_xyz_device.rs`: `the_third_derivative_is_the_third_difference_of_its_functional`; representatives `at_the_casscf_adjoint_the_skeleton_is_e_xy_less_its_curvature`.
- `mrpt/gpu/tests/device/caspt2_adjoint_device.rs`: `at_canonical_frames_every_xdw_and_rms_is_the_multistate_energy`; representatives `at_canonical_frames_lih_xdw_and_rms_are_the_multistate_energies`.
- `mrpt/gpu/tests/device/caspt2_average_adjoint_device.rs`: `each_bar_and_phi_are_the_derivative_unshifted`, `each_bar_and_phi_are_the_derivative_over_three_roots`, `each_bar_and_phi_are_the_derivative_frozen`, `each_xdw_bar_and_phi_are_the_derivative`, `each_xdw_bar_and_phi_are_the_derivative_frozen`, `each_rms_bar_and_phi_are_the_derivative`, `each_rms_bar_and_phi_are_the_derivative_frozen`; representatives `the_bars_and_phi_are_the_derivative_over_three_roots`, `the_bars_and_phi_are_the_derivative_frozen`, `xdws_bars_and_phis_are_the_derivative`, `rms_bars_and_phis_are_the_derivative`.
- `mrpt/gpu/tests/device/caspt2_classes_device.rs`: `t_is_the_projection_onto_the_kept_range`; representatives `t_is_the_projection_onto_the_kept_range_at_two_cases`.
- `mrpt/gpu/tests/device/caspt2_coupling_device.rs`: `the_ground_states_numerators_pass_the_gate_and_are_the_differences`, `the_thin_pairs_numerator_passes_the_gate_and_is_the_difference`; representatives `a_doublets_numerator_passes_the_gate_and_is_symmetric`.
- `mrpt/gpu/tests/device/caspt2_heff_device.rs`: `water_heff_matches_the_oracle`, `heff_is_invariant_to_a_rotation_of_the_roots`; representatives `lih_heff_matches_the_oracle`.
- `mrpt/gpu/tests/device/caspt2_hexs_device.rs`: `the_core_excited_rows_match_openmolcas`, `hexs_averaged_roots_totals_match_the_goldens`, `ammonias_hexs_xms_matches_the_goldens`; representatives `keeping_adds_the_struck_functions_own_energy`, `hexs_state_totals_match_the_goldens`, `hexs_xms_matches_the_goldens`.
- `mrpt/gpu/tests/device/caspt2_multistate_device.rs`: `water_every_form_matches_the_goldens`; representatives `lih_every_form_matches_the_goldens`.
- `mrpt/gpu/tests/device/caspt2_nac_fold_device.rs`: `every_pairs_fold_is_the_sum_and_antisymmetric`, `a_fold_at_unequal_weights_is_the_sum_and_antisymmetric`; representatives `a_doublets_fold_is_the_sum_antisymmetric_and_taken_at_close_roots`.
- `mrpt/gpu/tests/device/caspt2_nac_rotation_device.rs`: `every_pairs_rotation_is_the_difference_of_u`, `a_rotation_at_unequal_weights_passes_the_gate_and_is_antisymmetric`; representatives `a_doublets_rotation_passes_the_gate_and_is_antisymmetric`.
- `mrpt/gpu/tests/device/caspt2_outside_device.rs`: `water_matches_openmolcas`, `n2_matches_openmolcas`, `nh2_doublet_matches_openmolcas`, `ethylene_multistate_matches_openmolcas`, `ras_ipea_matches_openmolcas`; representatives `state_specific_totals_match_the_goldens`, `open_shell_totals_match_the_goldens`, `lih_every_form_matches_the_goldens`.
- `mrpt/gpu/tests/device/caspt2_ras_device.rs`: `ras_every_form_matches_the_goldens`, `ras_coupled_totals_match_the_goldens`, `ras_state_totals_match_the_goldens`, `ras_couplings_match_the_goldens`; representatives `ras_xms_matches_the_goldens`, `one_ras_cases_state_totals_match_the_goldens`.
- `mrpt/gpu/tests/device/caspt2_root_lagrangian_device.rs`: `the_other_roots_of_equal_weights_pass_the_gate_and_give_their_gradients`, `root_1_of_unequal_and_dynamic_weights_passes_the_gate_and_is_stationary`, `root_2_of_unequal_and_dynamic_weights_passes_the_gate_and_is_stationary`; representatives `a_root_of_equal_weights_passes_the_gate_and_gives_its_gradient`, `a_root_of_dynamic_weights_passes_the_gate_and_is_stationary`.
- `mrpt/gpu/tests/device/caspt2_solve_device.rs`: `coupled_totals_match_the_oracle`; representatives `zeroed_couplings_are_the_uncoupled_sum`.
- `mrpt/gpu/tests/device/caspt2_xdw_device.rs`: `water_xdw50_matches_the_oracle`, `water_xdw5_matches_the_oracle`, `water_rms_matches_the_oracle`, `water_xdw_at_zeta_zero_is_xms`, `frozen_water_xdw_at_zeta_zero_is_xms`, `lih_xdw5_matches_the_oracle`, `lih_rms_matches_the_oracle`; representatives `lih_xdw50_matches_the_oracle`, `lih_xdw_at_zeta_zero_is_xms`.
- `mrpt/gpu/tests/device/caspt2_xdw_lagrangian_device.rs`: `every_xdw_and_rms_state_of_equal_weights_gives_its_gradient`, `states_0_and_2_of_unequal_weights_pass_xdws_and_rmss_gate`; representatives `a_doublets_xdw_state_and_coupling_pass_the_gate`, `caspt2_xdw_lagrangian_stationarity_device::xdws_and_rmss_lagrangians_of_unequal_weights_are_stationary`.
- `mrpt/gpu/tests/device/caspt2_xdw_lagrangian_dynamic_device.rs`: `every_xdw_and_rms_state_of_dynamic_weights_is_stationary`; representatives `an_xdw_state_of_dynamic_weights_is_stationary`.
- `mrpt/gpu/tests/device/caspt2_xdw_lagrangian_stationarity_device.rs`: `xdws_and_rmss_lagrangians_of_equal_weights_are_stationary`; representatives `xdws_and_rmss_lagrangians_of_unequal_weights_are_stationary`.
- `mrpt/gpu/tests/device/caspt2_xms_lagrangian_device.rs`: `every_state_of_equal_weights_passes_the_gate_and_gives_its_gradient`, `states_0_and_2_of_unequal_weights_pass_the_gate_and_give_their_gradients`, `the_thin_state_of_unequal_weights_passes_the_gate_and_gives_its_gradient`; representatives `a_doublets_state_and_coupling_pass_the_gate_and_are_linear_in_w`.
- `mrpt/gpu/tests/device/caspt2_xms_lagrangian_dynamic_device.rs`: `the_other_state_and_the_coupling_of_dynamic_weights_are_stationary`; representatives `a_state_of_dynamic_weights_is_stationary`.
- `mrpt/gpu/tests/device/caspt2_xms_lagrangian_h2co_stationarity_device.rs`: `every_state_and_coupling_of_equal_weights_is_stationary`, `states_0_and_2_and_their_coupling_of_unequal_weights_are_stationary`, `the_thin_state_of_unequal_weights_is_stationary`; representatives `caspt2_xms_lagrangian_stationarity_device::a_doublets_state_is_stationary`.
- `mrpt/gpu/tests/device/caspt2_xms_lagrangian_stationarity_device.rs`: `the_other_doublets_and_their_coupling_are_stationary`; representatives `a_doublets_state_is_stationary`.
- `mcscf/gpu/tests/device/casscf_dw_hessian_device.rs`: `skew_formaldehyde_at_beta_3_each_roots_gradient_through_z_and_lambda`, `skew_formaldehyde_at_beta_10_each_roots_gradient_through_z_and_lambda`; representatives `stretched_water_dynamic_weights_correction`.
- `mcscf/gpu/tests/device/casscf_dw_qd_nevpt2_device.rs`: `skew_formaldehyde_sa3_at_beta_3_each_roots_derivative_is_the_energies_difference`; representatives `stretched_water_dynamic_weights_correction`.
- `mrpt/gpu/tests/device/casscf_hessian_roots_device.rs`: `every_state_averages_root_matches_the_fixture`, `every_equal_pairs_root_matches_the_fixture`, `the_body_in_runs_of_one_atom_is_one_run_of_every_atom`, `every_partly_equal_averages_total_matches_the_fixture`, `the_body_at_rho_is_the_roots_exy_and_affine_in_rho`, `the_e_rho_share_is_the_roots_response_at_one_hot_and_linear_in_rho`, `the_body_takes_zetas_shares_and_nothing_else_sees_zeta`; representatives `a_state_averages_root_matches_the_fixture`, `an_equal_pairs_root_matches_the_fixture`, `the_cp_columns_alone_are_the_responses_columns`.
- `mcscf/gpu/tests/device/coupled_device.rs`: `decapentaenes_coupled_solve_is_the_block_solves`; representatives `skew_waters_coupled_solve_is_the_block_solves`.
- `mcscf/gpu/tests/device/cubic_densities_second_device.rs`: `the_second_order_parts_are_the_paths_st_coefficients`; representatives `the_explicit_pass_is_the_paths_derivative`.
- `mcscf/gpu/tests/device/cubic_explicit_rotated_device.rs`: `the_rotated_pass_and_fit_are_the_derivative_along_the_generator`; representatives `the_rotated_share_completes_the_harness_relaxed_skeleton`.
- `mcscf/gpu/tests/device/cubic_exyz_device.rs`: `the_connection_terms_are_the_harness_arrays`; representatives `the_connection_terms_are_the_harness_arrays_at_unequal_weights`.
- `mcscf/gpu/tests/device/cubic_exyz_rotated_device.rs`: `the_rotated_pieces_are_the_difference_of_the_build`; representatives `the_connection_terms_are_the_harness_arrays_at_unequal_weights`.
- `mcscf/gpu/tests/device/cubic_response_device.rs`: `the_block_b_and_zx_match_the_harness_at_equal_weights`, `b_and_zx_match_the_harness_at_unequal_weights`; representatives `the_dynamic_cubics_pieces_match_the_harness_at_beta_10`.
- `mcscf/gpu/tests/device/cubic_response_dynamic_device.rs`: `without_the_corrections_b_is_the_fixed_weights`, `the_dynamic_cubics_pieces_match_the_harness_at_beta_3`; representatives `the_dynamic_cubics_pieces_match_the_harness_at_beta_10`.
- `mcscf/gpu/tests/device/cubic_rotation_device.rs`: `the_second_order_term_is_the_harnesss_elim_second`; representatives `the_block_and_diagonal_sums_are_the_harnesss`.
- `mcscf/gpu/tests/device/derivative_device.rs`: `the_derivatives_are_the_fixtures`; representatives `a_state_averages_root_matches_the_fixture`.
- `mcscf/gpu/tests/device/df_cubic_device.rs`: `the_groups_and_the_cubic_are_the_harness`; representatives `the_k3_group_is_the_harness_e3`.
- `mcscf/gpu/tests/device/df_cubic_dynamic_device.rs`: `the_total_matches_the_harness_at_beta_10`, `the_total_matches_the_harness_at_beta_3`; representatives `the_dynamic_cubics_pieces_match_the_harness_at_beta_10`.
- `mcscf/gpu/tests/device/df_cubic_k10_sa_device.rs`: `the_average_roots_k1_and_k0_are_the_harness_e1_and_e0`, `one_root_at_weight_one_is_the_state_specific_k1_and_k0`; representatives `the_k1_and_k0_groups_are_the_harness_e1_and_e0`.
- `mcscf/gpu/tests/device/df_cubic_k2_device.rs`: `k2_is_the_harness_e2_at_any_run_width`; representatives `k2_first_order_values_are_the_harness_g_xy_a`.
- `mcscf/gpu/tests/device/df_cubic_k2_sa_device.rs`: `k2_at_one_root_is_the_state_specific`; representatives `k2_first_order_values_are_the_harness_g_xy_a`.
- `mcscf/gpu/tests/device/df_cubic_k2_z_device.rs`: `k2_at_a_nonzero_z_is_the_harness_e2_over_two_atoms`, `k2_at_a_nonzero_z_is_the_harness_e2`, `k2_at_a_nonzero_z_is_the_harness_e2_at_oxygens_z`; representatives `k2_first_order_values_are_the_harness_g_xy_a`, `the_z_terms_at_one_root_but_a_xy_zeta_are_the_harness_arrays`.
- `mcscf/gpu/tests/device/df_cubic_k3_sa_harness_device.rs`: `k3_averaged_and_its_pieces_are_the_harness_at_the_state_average`, `k3_averaged_and_its_pieces_are_the_harness_at_an_equal_pair`, `k3_averaged_and_its_pieces_are_the_harness_at_an_equal_block`; representatives `k3_at_one_root_is_the_state_specific`.
- `mrpt/gpu/tests/device/df_cubic_k3_zeta_device.rs`: `k3_at_the_relaxed_density_holds_zeta_at_the_equal_qd_point`; representatives `k3_at_one_root_is_the_state_specific`.
- `mcscf/gpu/tests/device/df_cubic_mixture_device.rs`: `e_rho_matches_the_harness_at_beta_10`, `e_rho_matches_the_harness_at_beta_3_at_one_coordinate`; representatives `k2_first_order_values_are_the_harness_g_xy_a`, `k3_at_one_root_is_the_state_specific`.
- `mcscf/gpu/tests/device/df_cubic_response_sa_device.rs`: `one_root_at_weight_one_is_the_state_specific_response`, `the_average_roots_groups_are_the_harness_e2_e1_and_e0`, `an_equal_weight_blocks_groups_are_the_harness_with_eq_elim`; representatives `k2_first_order_values_are_the_harness_g_xy_a`.
- `mcscf/gpu/tests/device/df_cubic_z_terms_device.rs`: `the_z_terms_at_one_root_are_the_harness_arrays`, `the_z_terms_at_two_roots_are_the_harness_arrays`; representatives `the_z_terms_at_one_root_but_a_xy_zeta_are_the_harness_arrays`.
- `mrpt/gpu/tests/device/df_hessian_body_rerun_device.rs`: `a_body_run_again_over_one_carve_is_its_first_run`; representatives `the_cp_columns_alone_are_the_responses_columns`.
- `mcscf/gpu/tests/device/dw_solve_device.rs`: `h2co_dynamic_weights_reach_the_reference`; representatives `an_open_shell_triplet_under_dynamic_weights_reaches_the_reference`.
- `mcscf/gpu/tests/device/dw_solve_ras_device.rs`: `the_ammonia_average_at_beta_3_reaches_the_reference`; representatives `the_ammonia_two_root_average_holds_its_minimum`.
- `mcscf/gpu/tests/device/exy_device.rs`: `the_connection_terms_are_the_fixtures`; representatives `a_state_averages_root_matches_the_fixture`.
- `mcscf/gpu/tests/device/gradient_adjoints_device.rs`: `sa3_water_seven_adjoints_past_a_launch_match_their_own_passes`; representatives `sa3_water_three_adjoints_in_one_pass_match_their_own_passes`.
- `mcscf/gpu/tests/device/hessian_block_pass_timing_device.rs`: `a_two_column_block_pass_against_one_column_with_b_mostly_streamed`; representatives `the_block_and_the_coupled_product_are_the_relaxed_hessians`.
- `mcscf/gpu/tests/device/hessian_explicit_device.rs`: `the_explicit_pieces_are_the_fixtures`; representatives `a_state_averages_root_matches_the_fixture`.
- `mcscf/gpu/tests/device/lagrangian_device.rs`: `stretched_water_roots_and_mixes_match_the_fixture`; representatives `formaldehyde_sa2_roots_match_pyscfs_sacasscf`.
- `mcscf/gpu/tests/device/nac_device.rs`: `formaldehyde_sa2_coupling_densities_match_pyscf`, `skew_formaldehyde_upper_pair_matches_pyscfs`, `unequal_weights_match_the_overlap_difference`, `skew_formaldehyde_sa3_combination_is_the_pairs_couplings`, `skew_formaldehyde_sa3_coupling_densities_match_pyscf`, `formaldehyde_sa2_combination_rhs_is_its_tangent`, `formaldehyde_sa2_combination_is_the_pairs_couplings`; representatives `skew_formaldehyde_coupling_matches_pyscfs_and_is_antisymmetric`, `h8_ring_sc_folded_coupling_is_the_pieces_total`.
- `mrpt/gpu/tests/device/nevpt2_b_pieces_device.rs`: `the_streamed_adjoints_over_bs_pieces_are_the_host_routes_bit_for_bit`; representatives `the_streamed_adjoint_onto_lambda_by_rows_is_the_all_host_ones_at_four_splits`.
- `mrpt/gpu/tests/device/nevpt2_builders_streamed_device.rs`: `builders_by_core_rows_are_the_resident_builders`; representatives `the_streamed_bars_are_the_whole_lambda_in_one_slot_and_in_runs_frozen_1`.
- `mrpt/gpu/tests/device/nevpt2_coupling_device.rs`: `h6_coupling_is_the_brute_force_sc_and_pc`, `weighted_skew_formaldehyde_coupling_is_the_differences_sc_and_pc`, `the_options_total_is_the_tables_over_the_pieces`, `dynamically_weighted_pairs_at_beta_10_are_the_differences`, `at_beta_to_zero_every_piece_is_the_fixed_weight_couplings`, `doublet_sa3_pairs_are_the_differences_and_antisymmetric`, `h8_ring_sc_pieces_false_is_the_pieces_total`, `dynamically_weighted_pairs_at_beta_3_are_the_differences`, `doublet_sa3_pairs_are_the_differences_and_antisymmetric_pc`; representatives `h8_ring_pc_coupling_is_the_brute_force_and_the_differences`, `qd_nevpt2_dw_nac_example`.
- `mrpt/gpu/tests/device/nevpt2_cubic_b_device.rs`: `the_gradient_is_the_difference_and_zero_at_the_point`; representatives `the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_b_shares_device.rs`: `the_parts_sum_to_the_gradient_and_hold_the_guard`; representatives `the_shares_sum_to_b_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_doublet_b_device.rs`: `the_doublets_gradient_is_the_difference_and_zero_at_the_point`; representatives `the_doublets_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_doublet_b_shares_device.rs`: `the_doublets_parts_sum_to_the_gradient_and_hold_the_guard`; representatives `the_doublets_shares_sum_to_b_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_doublet_multiplier_device.rs`: `the_doublets_terms_hold_their_guard`; representatives `the_doublets_committed_terms_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_doublet_point_device.rs`: `the_doublets_point_is_a_stationary_minimum_and_its_tangents_are_the_difference`; representatives `the_doublets_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_doublet_responses_device.rs`: `the_doublets_operator_is_the_hessian_and_the_solve_holds`; representatives `the_doublets_committed_responses_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_doublet_skeleton_device.rs`: `the_doublets_functionals_at_the_point_hold_the_guard`; representatives `the_doublets_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_doublet_straight_device.rs`: `the_doublets_straight_thirds_are_the_difference_of_the_hessian_product`; representatives `the_doublets_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_doublet_third_device.rs`: `the_doublets_terms_at_the_points_hold_the_guard`; representatives `the_doublets_committed_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_doublet_total_device.rs`: `the_doublets_totals_guard_holds`; representatives `the_doublets_committed_totals_meet_the_reference_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_doublet_zc_device.rs`: `the_doublets_closed_form_at_the_point_is_the_lagrangians`; representatives `the_doublets_committed_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_dynamic_response_device.rs`: `the_dynamic_qd_responses_and_mu_are_the_harnesss_sc`; representatives `the_committed_qd_dynamic_responses_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_frame_multipliers_device.rs`: `over_a_state_average_the_frame_is_the_difference_of_e_sa`; representatives `at_one_root_the_ci_rows_are_the_excitation`.
- `mrpt/gpu/tests/device/nevpt2_cubic_multiplier_device.rs`: `the_terms_hold_their_guard`; representatives `the_committed_terms_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_multiplier_f_device.rs`: `the_f_share_is_the_hessians_phi_parts_sc_and_pc`; representatives `the_committed_terms_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_multiplier_gcas_device.rs`: `the_g_cas_share_is_the_hessians_z_terms_plus_the_koo_product_sc_and_pc`; representatives `the_committed_terms_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_n_share_device.rs`: `n_share_is_the_harnesss_b_n_sc_and_pc`; representatives `n_share_packs_the_products_rows`.
- `mrpt/gpu/tests/device/nevpt2_cubic_point_device.rs`: `the_point_is_stationary_and_its_tangents_are_the_difference`; representatives `the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_product_terms_device.rs`: `pc_product_terms_are_the_straight_thirds`, `sc_product_terms_are_the_straight_thirds`, `pc_product_terms_over_two_lines_are_the_straight_thirds`, `pc_product_terms_along_one_line_are_the_straight_third`; representatives `the_ci_lines_second_tangent_matches_the_differences`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_coupling_share_device.rs`: `a_couplings_share_is_the_polarization_of_its_states_mixtures`; representatives `the_cp_columns_alone_are_the_responses_columns`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_b_shares_device.rs`: `the_qd_doublet_shares_are_their_terms_differences_and_hold_the_guard`; representatives `the_qd_doublet_shares_sum_to_b_and_the_guard_fails_on_a_changed_input`, `the_qd_doublet_b_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_couplings_device.rs`: `the_qd_doublet_couplings_are_the_numerators`; representatives `the_qd_doublet_couplings_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_multiplier_device.rs`: `the_qd_doublet_terms_hold_their_guard`; representatives `the_committed_qd_doublet_terms_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_point_device.rs`: `the_qd_doublet_point_is_a_stationary_minimum_and_its_tangents_are_the_difference`; representatives `the_qd_doublet_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_responses_device.rs`: `the_qd_doublet_operator_is_the_hessian_and_the_solve_holds`; representatives `the_committed_qd_doublet_responses_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_skeleton_device.rs`: `the_qd_doublet_functionals_at_the_point_hold_the_guard`; representatives `the_qd_doublet_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_straight_device.rs`: `qd_doublet_straight_thirds_are_the_difference_of_the_raw_hessian`; representatives `the_qd_doublet_straight_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_third_device.rs`: `the_qd_doublet_terms_at_the_point_hold_the_guard`; representatives `the_qd_doublet_third_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_total_device.rs`: `the_qd_doublet_total_guard_holds`; representatives `the_committed_qd_doublet_total_meets_the_reference_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_doublet_zc_device.rs`: `the_qd_doublet_closed_form_at_the_point_is_the_lagrangians`; representatives `the_qd_doublet_committed_ladder_holds_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_b_shares_device.rs`: `the_qd_dynamic_shares_are_their_terms_differences_and_hold_the_guard`; representatives `the_qd_dynamic_shares_sum_to_b_and_the_guard_fails_on_a_changed_input`, `the_qd_dynamic_b_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_casscf_device.rs`: `the_qd_casscf_side_is_the_whole_paths_at_dynamic_weights_sc`; representatives `the_qd_dynamic_third_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_couplings_device.rs`: `the_qd_dynamic_couplings_are_the_numerators`; representatives `the_qd_dynamic_couplings_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_multiplier_device.rs`: `the_qd_dynamic_terms_hold_their_guard`; representatives `the_committed_qd_dynamic_terms_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_point_device.rs`: `the_qd_dynamic_point_is_stationary_and_its_tangents_are_the_difference`; representatives `the_qd_dynamic_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_responses_device.rs`: `the_qd_dynamic_operator_is_the_hessian_and_the_solve_holds`; representatives `the_committed_qd_dynamic_responses_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_scalars_device.rs`: `the_qd_dynamic_scalars_hold_their_guard`; representatives `the_qd_dynamic_scalars_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_skeleton_device.rs`: `the_qd_dynamic_functionals_at_the_point_hold_the_guard`; representatives `the_qd_dynamic_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_straight_device.rs`: `qd_dynamic_straight_thirds_are_the_difference_of_the_raw_hessian`; representatives `the_qd_dynamic_straight_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_third_device.rs`: `the_qd_dynamic_terms_at_the_point_hold_the_guard`; representatives `the_qd_dynamic_third_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_total_device.rs`: `the_qd_dynamic_total_guard_holds`; representatives `the_committed_qd_dynamic_total_meets_the_reference_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_zc_device.rs`: `the_qd_dynamic_closed_form_at_the_point_is_the_lagrangians`; representatives `the_qd_dynamic_committed_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_b_shares_device.rs`: `the_qd_equal_shares_are_their_terms_differences_and_hold_the_guard`; representatives `the_qd_equal_shares_sum_to_b_and_the_guard_fails_on_a_changed_input`, `the_qd_equal_b_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_couplings_device.rs`: `the_qd_equal_couplings_are_the_numerators`; representatives `the_qd_equal_couplings_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_multiplier_device.rs`: `the_qd_equal_terms_hold_their_guard`; representatives `the_committed_qd_equal_terms_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_point_device.rs`: `the_qd_equal_point_is_stationary_and_its_tangents_are_the_difference`; representatives `the_qd_equal_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_responses_device.rs`: `the_qd_equal_operator_is_the_hessian_and_the_solve_holds`; representatives `the_committed_qd_equal_responses_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_share_device.rs`: `the_equal_points_share_is_symmetric_the_roots_response_at_one_hot_and_moves`, `the_mixtures_theta_rows_are_the_shares_difference_along_v`; representatives `the_cp_columns_alone_are_the_responses_columns`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_skeleton_device.rs`: `the_qd_equal_functionals_at_the_point_hold_the_guard`; representatives `the_qd_equal_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_straight_device.rs`: `qd_equal_straight_thirds_are_the_difference_of_the_raw_hessian`; representatives `the_qd_equal_straight_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_third_device.rs`: `the_qd_equal_terms_at_the_point_hold_the_guard`; representatives `the_qd_equal_third_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_total_device.rs`: `the_qd_equal_total_guard_holds`; representatives `the_committed_qd_equal_total_meets_the_reference_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_equal_zc_device.rs`: `the_qd_equal_closed_form_at_the_point_is_the_lagrangians`; representatives `the_qd_equal_committed_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_n_share_device.rs`: `qd_n_share_is_the_harnesss_n_part_sc_and_pc`, `qd_rho_share_is_the_harnesss_rho_part_sc_and_pc`; representatives `qd_n_share_packs_the_products_rows`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_pairs_share_device.rs`: `qd_pairs_share_is_the_harnesss_pairs_part_sc_and_pc`; representatives `qd_pairs_share_is_linear_in_p`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_dynamic_driver_device.rs`: `the_dynamic_qd_response_meets_the_committed_responses_and_the_energies_sc`; representatives `the_committed_qd_dynamic_responses_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_response_device.rs`: `the_qd_response_meets_the_committed_responses_and_the_energies_at_equal_weights_pc`; representatives `the_committed_qd_equal_responses_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_solve_device.rs`: `the_qd_solve_at_unequal_weights_is_the_harnesss_sc_and_pc`, `the_qd_solve_at_equal_weights_is_the_harnesss_with_zeta_sc_and_pc`; representatives `the_committed_qd_unequal_responses_hold_and_the_guard_fails_on_a_changed_input`, `the_committed_qd_equal_responses_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_source_device.rs`: `qd_source_is_qd_unequal_b_sc_and_pc`, `qd_source_is_qd_equal_b_sc_and_pc`; representatives `the_qd_unequal_shares_sum_to_b_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_b_shares_device.rs`: `the_qd_unequal_shares_are_their_terms_differences_and_hold_the_guard`; representatives `the_qd_unequal_shares_sum_to_b_and_the_guard_fails_on_a_changed_input`, `the_qd_unequal_b_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_couplings_device.rs`: `the_qd_unequal_couplings_are_the_numerators`; representatives `the_qd_unequal_couplings_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_lx_device.rs`: `the_qd_lagrangian_gradient_is_the_difference_term_by_term`; representatives `the_qd_unequal_lx_guard_fails_on_a_changed_term`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_multiplier_device.rs`: `the_qd_unequal_terms_hold_their_guard`; representatives `the_committed_qd_unequal_terms_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_point_device.rs`: `the_qd_unequal_point_is_stationary_and_its_tangents_are_the_difference`; representatives `the_qd_unequal_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_responses_device.rs`: `the_qd_unequal_operator_is_the_hessian_and_the_solve_holds`; representatives `the_committed_qd_unequal_responses_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_skeleton_device.rs`: `the_qd_unequal_functionals_at_the_point_hold_the_guard`; representatives `the_qd_unequal_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_straight_device.rs`: `qd_unequal_straight_thirds_are_the_difference_of_the_raw_hessian`; representatives `the_qd_unequal_straight_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_third_device.rs`: `the_qd_unequal_terms_at_the_point_hold_the_guard`; representatives `the_qd_unequal_third_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_total_device.rs`: `the_qd_unequal_total_guard_holds`; representatives `the_committed_qd_unequal_total_meets_the_reference_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_unequal_zc_device.rs`: `the_qd_unequal_closed_form_at_the_point_is_the_lagrangians`; representatives `the_qd_unequal_committed_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_weight_rows_device.rs`: `the_weights_rows_are_the_harnesss_and_the_solve_holds_over_them_sc`; representatives `the_qd_dynamic_shares_sum_to_b_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_qd_z_share_device.rs`: `qd_z_share_is_the_harnesss_z_part_sc_and_pc`; representatives `the_qd_unequal_shares_sum_to_b_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_responses_device.rs`: `the_operator_is_the_hessian_and_the_solve_holds`; representatives `the_committed_responses_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_skeleton_device.rs`: `the_functionals_at_the_point_hold_the_guard`; representatives `the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_skeleton_second_device.rs`: `k2_over_every_coordinate_is_the_single_builds_and_the_rotations_difference`; representatives `k2_over_two_coordinates_is_the_single_builds_and_the_rotations_difference`.
- `mrpt/gpu/tests/device/nevpt2_cubic_solve_device.rs`: `the_solve_is_the_harnesss_dense_solve_sc_and_pc`; representatives `the_committed_responses_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_source_device.rs`: `source_is_the_harnesss_b_sc_and_pc`; representatives `n_share_packs_the_products_rows`.
- `mrpt/gpu/tests/device/nevpt2_cubic_straight_device.rs`: `straight_thirds_are_the_difference_of_the_hessian_product`; representatives `the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_third_device.rs`: `the_terms_at_the_points_hold_the_guard`; representatives `the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_third_nr_device.rs`: `the_nr_terms_at_the_points_hold_the_guard`; representatives `the_nr_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_third_nr_own_device.rs`: `the_own_terms_at_the_points_hold_the_guard`; representatives `the_own_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_total_device.rs`: `the_totals_guard_holds`; representatives `the_committed_totals_meet_the_reference_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_z_share_device.rs`: `z_share_is_the_harnesss_b_z_sc_and_pc`; representatives `the_shares_sum_to_b_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/device/nevpt2_cubic_zc_device.rs`: `the_closed_form_at_the_point_is_the_lagrangians`; representatives `the_committed_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/device/nevpt2_cubic_zc_response_device.rs`: `zc_response_is_the_harnesss_zcx_sc_and_pc`; representatives `a_planted_degenerate_pair_is_refused_under_each_contraction`.
- `mrpt/gpu/tests/device/nevpt2_gradient_device.rs`: `formaldehyde_s_casscf_reaches_its_committed_point`, `water_sc_and_pc_gradients_are_the_richardson_values`, `water_sc_and_pc_gradients_with_a_frozen_core_are_the_richardson_values`; representatives `formaldehyde_sc_and_pc_gradients_are_the_richardson_values`.
- `mrpt/gpu/tests/device/nevpt2_hessian_degenerate_batch_device.rs`: `a_qd_states_four_pairs_in_one_batch_or_four_are_the_terms_pair_by_pair`, `four_pairs_in_one_batch_or_four_are_the_terms_pair_by_pair`; representatives `two_pairs_in_one_batch_are_the_terms_pair_by_pair`.
- `mrpt/gpu/tests/device/nevpt2_hessian_product_device.rs`: `the_product_on_the_sphere_is_the_rayleigh_functionals_hessian`, `the_adjoints_tangent_is_the_difference_of_the_adjoint`; representatives `the_assembly_is_symmetric_and_its_rotation_terms_are_the_hosts`.
- `mrpt/gpu/tests/device/nevpt2_lambda_host_device.rs`: `lambda_on_the_host_by_row_runs_is_lambda_whole_on_gpu0`; representatives `every_walk_onto_the_block_bars_by_rows_is_onto_the_whole_lambda`.
- `mrpt/gpu/tests/device/nevpt2_line_step_device.rs`: `each_sc_class_products_are_the_same_at_half_the_step`, `each_pc_class_products_are_the_same_at_half_the_step`, `the_pair_walks_products_are_the_same_at_a_shorter_step`; representatives `the_sc_hessian_of_skew_h4_over_a_turned_span_matches_the_reference`, `the_pc_hessian_of_skew_h4_over_a_span_matches_the_reference`.
- `mrpt/gpu/tests/device/nevpt2_nac_antisymmetry_device.rs`: `sa3_water_s_coupling_pieces_are_antisymmetric_through_the_pass_sc_and_pc`; representatives `h8_ring_pc_coupling_is_the_brute_force_and_the_differences`.
- `mrpt/gpu/tests/device/nevpt2_nac_device.rs`: `sa3_water_s_d_cas_and_d_pt2_solve_under_the_root_gaps_tolerance_sc_and_pc`, `sa3_water_s_d_cas_and_d_pt2_solve_under_the_root_gaps_tolerance_pc`; representatives `h8_ring_pc_coupling_is_the_brute_force_and_the_differences`.
- `mrpt/gpu/tests/device/nevpt2_pc_adjoint_device.rs`: `each_class_in_batches_of_three_is_itself_whole`, `the_fixed_walk_at_its_own_multipliers_is_the_reverse`; representatives `the_whole_calls_bars_match_the_difference_of_the_energy`.
- `mrpt/gpu/tests/device/nevpt2_pc_couplings_hvp_device.rs`: `a_kets_product_with_its_bra_matches_the_difference_of_its_bars`; representatives `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `mrpt/gpu/tests/device/nevpt2_pc_couplings_second_device.rs`: `a_kets_second_tangent_with_its_bras_matches_the_difference_of_its_first`; representatives `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `mrpt/gpu/tests/device/nevpt2_pc_device.rs`: `eight_classes_are_block2s_whole_and_in_batches_of_three`; representatives `pc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies`.
- `mrpt/gpu/tests/device/nevpt2_pc_hessian_product_chunks_device.rs`: `every_chunk_reads_one_store`, `every_qd_chunk_reads_one_store`; representatives `the_whole_walk_is_symmetric`, `along_w_alone_the_qd_product_is_the_difference`.
- `mrpt/gpu/tests/device/nevpt2_pc_hessian_product_device.rs`: `pcs_product_is_the_difference_of_its_adjoint_and_symmetric`; representatives `the_whole_walk_is_symmetric`.
- `mrpt/gpu/tests/device/nevpt2_pc_hvp_device.rs`: `each_classs_product_matches_the_difference_of_its_bars`, `each_classs_product_is_symmetric`; representatives `the_sc_hessian_of_skew_h4_over_a_turned_span_matches_the_reference`.
- `mrpt/gpu/tests/device/nevpt2_pc_hvp_walk_device.rs`: `the_kept_spans_rotation_matches_the_difference_at_a_raised_floor`, `sir_sr_and_si_match_the_difference_of_their_bars`, `the_whole_walks_curvature_matches_the_second_difference`; representatives `the_whole_walk_is_symmetric`.
- `mrpt/gpu/tests/device/nevpt2_pc_qd_degenerate_weight_slot_device.rs`: `the_degenerate_pairs_weight_slot_is_the_products_other_way_round`; representatives `along_w_alone_the_qd_product_is_the_difference`.
- `mrpt/gpu/tests/device/nevpt2_pc_qd_hvp_device.rs`: `the_product_is_linear_in_w`, `the_products_match_the_difference_of_the_bars_and_are_symmetric`, `at_one_root_and_unit_weight_it_is_the_class_product`; representatives `at_root_0_and_unit_weight_it_is_the_class_product`.
- `mrpt/gpu/tests/device/nevpt2_pc_qd_lift_device.rs`: `a_thin_kept_ket_is_refused_naming_its_state`; representatives `a_block_is_refused_exactly_when_both_directions_pass`.
- `mrpt/gpu/tests/device/nevpt2_pc_qd_product_symmetry_device.rs`: `the_qd_pc_product_is_symmetric_at_unequal_weights_and_a_thin_kept`; representatives `along_w_alone_the_qd_product_is_the_difference`.
- `mrpt/gpu/tests/device/nevpt2_pc_qd_second_device.rs`: `the_pc_pair_walks_second_tangent_matches_the_difference_of_its_first`; representatives `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `mrpt/gpu/tests/device/nevpt2_pc_second_device.rs`: `each_classs_second_tangent_matches_the_differences`; representatives `the_sc_hessian_of_skew_h4_over_a_turned_span_matches_the_reference`.
- `mrpt/gpu/tests/device/nevpt2_pc_second_span_device.rs`: `the_kept_spans_rotation_at_second_order_matches_the_difference`; representatives `the_whole_walk_is_symmetric`.
- `mrpt/gpu/tests/device/nevpt2_pc_uniform_lift_device.rs`: `the_null_block_rises_as_half_t_squared_l`; representatives `at_one_root_it_is_class_lift`, `the_doublets_spin_null_modes_do_not_lift`.
- `mrpt/gpu/tests/device/nevpt2_qd_adjoint_device.rs`: `pc_couplings_bars_match_the_difference_along_the_shared_fields_and_each_root`, `at_two_seeds_it_is_two_one_seed_calls`, `pc_at_two_seeds_it_is_two_one_seed_calls`; representatives `pc_at_one_root_and_unit_weight_it_is_class_energies_adjoint`, `at_one_root_and_unit_weight_it_is_class_energies_adjoint`.
- `mrpt/gpu/tests/device/nevpt2_qd_adjoint_tangent_device.rs`: `the_qd_adjoint_tangent_is_linear_in_w_and_one_root_is_the_single_states`; representatives `along_w_alone_the_qd_product_is_the_difference`.
- `mrpt/gpu/tests/device/nevpt2_qd_coupling_device.rs`: `h_pq_s_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_sc_and_pc`, `h_pq_s_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_pc`; representatives `the_qd_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_pc`, `h8_ring_pc_coupling_is_the_brute_force_and_the_differences`.
- `mrpt/gpu/tests/device/nevpt2_qd_coupling_hessian_product_fd_device.rs`: `at_a_couplings_w_the_qd_product_is_the_difference_of_the_adjoint`, `at_a_couplings_w_the_qd_pc_product_is_the_difference_of_the_adjoint`; representatives `along_w_alone_the_qd_product_is_the_difference`.
- `mrpt/gpu/tests/device/nevpt2_qd_device.rs`: `dynamically_weighted_states_at_beta_10_are_the_differences_and_the_control_misses`, `skew_formaldehyde_sa3_states_are_the_richardson_values`, `doublet_sa3_states_are_the_differences`, `frozen_core_states_are_the_differences`, `dynamically_weighted_states_at_beta_3_are_the_differences`, `weighted_formaldehyde_sa2_states_are_the_richardson_values`, `the_diagonal_then_each_pair_is_the_whole_call`, `h6_sa2_states_are_the_richardson_values`, `the_uniform_solves_block_restriction_is_pc_effective_hamiltonian`, `every_sc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies`, `every_pc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies`; representatives `qd_nevpt2_dw_nac_example`, `h8_ring_sa3_states_are_the_richardson_values`, `doublet_sa3_states_are_the_differences_pc`, `frozen_core_states_are_the_differences_pc`, `the_uniform_heff_is_the_generators`, `sc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies`, `pc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies`.
- `mrpt/gpu/tests/device/nevpt2_qd_functional_device.rs`: `pc_bars_match_the_difference_of_e_w_along_the_integrals_and_each_root`, `sc_bars_match_the_difference_of_e_w_with_and_without_a_frozen_core`, `each_weight_bar_is_the_difference_of_e_w_in_that_weight`, `at_two_seeds_it_is_two_one_seed_calls`; representatives `at_one_root_of_weight_one_it_is_sc_adjoint_over_either_walk`, `at_one_root_and_unit_weight_it_is_class_energies_adjoint`.
- `mrpt/gpu/tests/device/nevpt2_qd_hessian_product_device.rs`: `the_qd_pc_product_is_symmetric_follows_the_root_signs_and_one_root_is_pcs`, `the_qd_product_is_symmetric_and_its_weight_slot_the_difference`; representatives `along_w_alone_the_qd_product_is_the_difference`.
- `mrpt/gpu/tests/device/nevpt2_qd_hessian_product_fd_device.rs`: `the_qd_product_is_the_difference_of_the_adjoint`; representatives `along_w_alone_the_qd_product_is_the_difference`.
- `mrpt/gpu/tests/device/nevpt2_qd_hessian_tangents_device.rs`: `defining_conditions_at_unequal_weights`, `kappa_oo_takes_the_weight_slot`, `refusals`; representatives `defining_conditions_at_equal_weights`.
- `mrpt/gpu/tests/device/nevpt2_qd_hvp_device.rs`: `the_product_is_linear_in_w`, `the_products_match_the_difference_of_the_bars_and_are_symmetric`, `with_no_empty_tuple_the_partnered_call_is_the_call`; representatives `at_one_root_and_unit_weight_it_is_class_energies_hvp`.
- `mrpt/gpu/tests/device/nevpt2_qd_hvp_empty_device.rs`: `the_product_is_linear_in_w`, `the_pooled_product_is_the_vec_products_to_the_bit`; representatives `at_one_root_and_unit_weight_it_is_class_energies_hvp`, `the_rays_limit_through_the_couplings_matches_the_second_difference`.
- `mrpt/gpu/tests/device/nevpt2_qd_lagrangian_device.rs`: `the_qd_zvectors_residual_is_under_the_tolerance_sc_and_pc`, `the_outputs_are_linear_in_w_sc_and_pc`, `at_one_root_it_is_the_single_state_lagrangian_sc_and_pc`, `the_gate_holds_at_every_qd_state_sc_and_pc`, `the_folded_solve_is_the_sum_of_its_two_sc_and_pc`, `a_start_takes_no_product_from_its_own_lambda_and_fewer_moved_sc_and_pc`, `the_coupled_solve_is_the_block_solves_sc_and_pc`, `the_qd_zvectors_residual_is_under_the_tolerance_pc`, `the_outputs_are_linear_in_w_pc`, `at_one_root_it_is_the_single_state_lagrangian_pc`, `the_gate_holds_at_every_qd_state_pc`, `the_folded_solve_is_the_sum_of_its_two_pc`, `a_zero_extra_is_no_extra_but_the_gate_pc`, `a_start_takes_no_product_from_its_own_lambda_and_fewer_moved_pc`, `the_coupled_solve_is_the_block_solves_pc`, `the_coupled_solve_refuses_a_start_dynamic_weights_and_rotations_pc`, `at_one_root_the_gate_is_the_single_states`; representatives `at_sa2_and_one_root_the_qd_lagrangian_is_solved_linear_and_the_single_states_pc`.
- `mrpt/gpu/tests/device/nevpt2_qd_lagrangian_dynamic_device.rs`: `q_and_u_each_sum_to_zero_at_beta_3_sc_and_pc`, `at_beta_to_zero_it_is_the_fixed_weight_lagrangian_sc_and_pc`, `the_folded_solve_is_the_sum_of_its_two_at_beta_3_sc_and_pc`, `from_its_own_lambda_the_dynamic_call_takes_no_product_sc_and_pc`, `q_and_u_each_sum_to_zero_at_beta_3_pc`, `at_beta_to_zero_it_is_the_fixed_weight_lagrangian_pc`, `the_folded_solve_is_the_sum_of_its_two_at_beta_3_pc`, `from_its_own_lambda_the_dynamic_call_takes_no_product_pc`, `the_transposed_solves_u_is_the_casscf_gradients`; representatives `qd_nevpt2_dw_nac_example`.
- `mrpt/gpu/tests/device/nevpt2_qd_lagrangian_dynamic_stationarity_device.rs`: `the_dynamic_qd_lagrangian_is_stationary_with_the_weights_moving_sc_and_pc`; representatives `the_qd_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_pc`.
- `mrpt/gpu/tests/device/nevpt2_qd_lagrangian_stationarity_device.rs`: `the_qd_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_sc_and_pc`; representatives `the_qd_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_pc`.
- `mrpt/gpu/tests/device/nevpt2_qd_partner_weight_device.rs`: `at_the_symmetric_point_the_weight_slot_is_the_difference_with_partners_in_play`; representatives `along_w_alone_the_qd_product_is_the_difference`.
- `mrpt/gpu/tests/device/nevpt2_qd_pc_hessian_product_fd_device.rs`: `the_qd_pc_product_is_the_difference_of_the_adjoint`; representatives `along_w_alone_the_qd_product_is_the_difference`.
- `mrpt/gpu/tests/device/nevpt2_qd_pc_uniform_hessian_product_device.rs`: `the_uniform_qd_product_is_symmetric_and_the_difference_of_its_gradient`; representatives `along_w_alone_the_qd_product_is_the_difference`.
- `mrpt/gpu/tests/device/nevpt2_qd_second_device.rs`: `the_second_tangent_matches_the_differences`; representatives `at_one_root_and_unit_weight_it_is_class_energies_hvp`.
- `mrpt/gpu/tests/device/nevpt2_qd_uniform_adjoint_device.rs`: `uniform_e_w_bars_are_the_five_point_difference_and_its_eigenvalues_turn_with_the_roots`; representatives `at_h8_uniform_e_w_bars_are_the_five_point_difference_and_its_eigenvalues_turn_with_the_roots`.
- `mrpt/gpu/tests/device/nevpt2_qd_uniform_gradient_device.rs`: `psb3_at_its_intersection_is_the_reference`, `h2co_at_beta_3_is_the_reference`, `h2co_with_a_frozen_core_is_the_reference`, `the_water_cation_is_the_reference`, `h2co_at_beta_3_couples_as_the_reference`, `h2co_at_equal_weights_couples_as_the_reference`, `h2co_with_a_frozen_core_couples_as_the_reference`, `h2co_at_equal_weights_has_the_references_gradient`; representatives `the_water_cation_couples_as_the_reference`, `the_uniform_states_gradients_are_the_references_and_load_back`.
- `mrpt/gpu/tests/device/nevpt2_qd_uniform_hvp_device.rs`: `the_uniform_product_moving_the_rdms_is_symmetric_and_the_second_difference`, `at_the_cation_the_uniform_product_is_symmetric_and_the_second_difference`, `the_uniform_product_is_symmetric_and_the_second_difference`; representatives `along_one_direction_the_uniform_product_is_the_second_difference`.
- `mrpt/gpu/tests/device/nevpt2_qd_uniform_lifts_device.rs`: `the_null_block_rises_as_half_t_squared_l`; representatives `the_cations_quintet_modes_do_not_lift_along_its_spin`.
- `mrpt/gpu/tests/device/nevpt2_qd_uniform_point_device.rs`: `psb3_at_its_intersection_is_the_reference`; representatives `h2co_at_equal_weights_is_the_reference`.
- `mrpt/gpu/tests/device/nevpt2_qd_uniform_tangent_device.rs`: `the_uniform_qd_body_is_the_difference_of_the_uniform_adjoint`; representatives `along_w_alone_the_qd_product_is_the_difference`.
- `mrpt/gpu/tests/device/nevpt2_reference_point_device.rs`: `the_reference_points_tangents_hold`; representatives `hcn_sto3gs_point_is_canonical_and_takes_its_tangents`.
- `mrpt/gpu/tests/device/nevpt2_sc_adjoint_device.rs`: `each_class_in_batches_of_three_is_itself_whole`, `each_classs_bars_match_the_difference_of_its_energy`; representatives `the_whole_calls_bars_match_the_difference_of_the_energy`.
- `mrpt/gpu/tests/device/nevpt2_pc_cubic_product_device.rs`: `the_whole_lines_second_tangent_matches_the_differences`; representatives `the_ci_lines_second_tangent_matches_the_differences`.
- `mrpt/gpu/tests/device/nevpt2_qd_pc_cubic_product_device.rs`: `the_qd_pc_whole_lines_second_tangent_matches_the_differences`; representatives `the_qd_pc_ci_lines_second_tangent_matches_the_differences`.
- `mrpt/gpu/tests/device/nevpt2_qd_pc_cubic_weight_device.rs`: `the_qd_pc_whole_lines_weight_slot_matches_the_differences`, `the_qd_pc_ci_lines_weight_slot_matches_the_differences`; representatives `the_qd_pc_ci_lines_second_tangent_matches_the_differences`.
- `mrpt/gpu/tests/device/nevpt2_qd_sc_cubic_product_device.rs`: `the_qd_whole_lines_second_tangent_matches_the_differences`, `the_qd_ci_lines_second_tangent_matches_the_differences`; representatives `the_qd_ci_lines_weight_slot_matches_the_differences`.
- `mrpt/gpu/tests/device/nevpt2_qd_sc_cubic_weight_device.rs`: `the_qd_whole_lines_weight_slot_matches_the_differences`; representatives `the_qd_ci_lines_weight_slot_matches_the_differences`.
- `mrpt/gpu/tests/device/nevpt2_sc_cubic_product_device.rs`: `the_whole_lines_second_tangent_matches_the_differences`; representatives `the_ci_lines_second_tangent_matches_the_differences`.
- `mrpt/gpu/tests/device/nevpt2_sc_device.rs`: `eight_classes_are_pyscfs_whole_and_in_batches_of_three`, `the_footprint_bounds_the_peak_and_the_budget_gives_the_whole_runs_energies`; representatives `sc_qd_couplings_are_the_goldens_and_the_diagonal_is_class_energies`.
- `mrpt/gpu/tests/device/nevpt2_sc_empty_nh3_device.rs`: `the_a2_coordinates_populate_the_goldens_empty_perturbers`; representatives `the_rays_limit_matches_the_second_difference`.
- `mrpt/gpu/tests/device/nevpt2_sc_hvp_device.rs`: `each_classs_product_matches_the_difference_of_its_bars`, `each_classs_product_is_symmetric`, `the_whole_walk_is_symmetric_and_matches_the_second_difference`; representatives `the_sc_hessian_of_skew_h4_over_a_turned_span_matches_the_reference`.
- `mrpt/gpu/tests/device/nevpt2_sc_hvp_empty_device.rs`: `the_qd_walk_at_one_root_scores_its_partners_as_the_one_state_walk`, `a_proportional_partner_is_accepted_and_a_generic_one_scored`, `with_no_empty_perturber_a_partner_changes_nothing`, `the_qd_walk_at_one_root_takes_the_rays_limit_as_the_one_state_walk`; representatives `the_rays_limit_matches_the_second_difference`.
- `mrpt/gpu/tests/device/nevpt2_sc_nh3_rows_device.rs`: `nh3_sc_hessians_a1_rows_match_the_golden_and_its_a1_a2_block_is_zero`; representatives `the_sc_hessian_of_skew_h4_over_a_turned_span_matches_the_reference`.
- `mrpt/gpu/tests/device/nevpt2_sc_second_device.rs`: `each_classs_second_tangent_matches_the_differences`; representatives `the_sc_hessian_of_skew_h4_over_a_turned_span_matches_the_reference`.
- `mrpt/gpu/tests/device/nevpt2_streamed_bars_device.rs`: `the_streamed_bars_are_the_whole_lambda_in_one_slot_and_in_runs`; representatives `the_streamed_bars_are_the_whole_lambda_in_one_slot_and_in_runs_frozen_1`.
- `mrpt/gpu/tests/device/nevpt2_streamed_device.rs`: `every_walk_over_streamed_cv_and_vc_is_the_resident_walk`; representatives `the_streamed_bars_are_the_whole_lambda_in_one_slot_and_in_runs_frozen_1`.
- `mrpt/gpu/tests/device/nevpt2_uniform_hvp_device.rs`: `at_floor_0_the_kept_spans_rotation_is_the_product_without_it`, `the_kept_spans_rotation_is_symmetric_and_the_second_difference_at_a_raised_floor`, `every_classs_uniform_product_is_symmetric_and_the_second_difference`, `at_the_cation_every_classs_uniform_product_is_symmetric_and_the_second_difference`, `at_floor_0_the_kept_spans_rotation_is_the_product_without_it_at_three_classes`, `at_one_root_the_uniform_walk_is_the_class_energy`; representatives `along_one_direction_the_uniform_product_is_the_second_difference`.
- `mrpt/gpu/tests/device/nevpt2_uniform_hvp_frame_device.rs`: `at_a_turning_frame_every_classs_uniform_product_is_symmetric_and_the_second_difference`; representatives `along_one_direction_the_uniform_product_is_the_second_difference`.
- `mcscf/gpu/tests/device/root_i_dynamic_device.rs`: `root_is_term_matches_the_harness_at_beta_10`, `root_is_term_matches_the_harness_at_beta_3`; representatives `the_dynamic_cubics_pieces_match_the_harness_at_beta_10`, `k2_first_order_values_are_the_harness_g_xy_a`.
- `mcscf/gpu/tests/device/root_path_dynamic_device.rs`: `the_roots_paths_match_the_harness_at_beta_10`, `the_roots_paths_match_the_harness_at_beta_3`, `the_roots_paths_match_the_harness_in_the_shared_plan`; representatives `the_dynamic_cubics_pieces_match_the_harness_at_beta_10`, `a_state_averages_root_matches_the_fixture`.
- `mrpt/gpu/tests/device/root_path_three_roots_device.rs`: `each_of_three_roots_path_hessian_is_the_scalars_second_difference`; representatives `the_dynamic_cubics_pieces_match_the_harness_at_beta_10`.
- `mcscf/gpu/tests/device/root_rotation_device.rs`: `the_eliminated_pairs_term_is_the_fixtures`; representatives `an_equal_pairs_root_matches_the_fixture`.
- `mcscf/gpu/tests/device/root_third_dynamic_device.rs`: `the_roots_thirds_match_the_harness_at_beta_10`, `the_roots_thirds_match_the_harness_at_beta_3`; representatives `k2_first_order_values_are_the_harness_g_xy_a`, `k3_at_one_root_is_the_state_specific`.
- `mcscf/gpu/tests/device/rotation_device.rs`: `the_rotations_are_their_central_differences`; representatives `lxl_and_lxf_are_the_fixtures_and_linear_at_unequal_weights`.
- `mcscf/gpu/tests/device/sa_points_device.rs`: `the_equal_weight_sa3_reaches_its_committed_point`; representatives `the_qd_lagrangian_is_stationary_along_the_orbitals_the_ci_and_the_root_pairs_pc`.
- `mcscf/gpu/tests/device/sa_terms_device.rs`: `lxl_and_lxf_are_the_fixtures_and_linear_in_the_weights`; representatives `lxl_and_lxf_are_the_fixtures_and_linear_at_unequal_weights`.
- `mcscf/gpu/tests/device/sa_terms_transition_device.rs`: `transition_moves_with_its_orbitals_as_fock_rotated_and_is_z_c_at_the_point`; representatives `lxl_at_every_pairs_rotation_is_the_fixtures`.
- `mcscf/gpu/tests/device/sa_terms_z_c_every_device.rs`: `z_c_at_every_pair_agrees_with_the_rotating_pairs_layout`; representatives `lxl_at_every_pairs_rotation_is_the_fixtures`.
- `mcscf/gpu/tests/device/solve_device.rs`: `the_cc_pvdz_cases_reach_pyscfs_df_casscf`, `the_nh2_doublet_average_reaches_pyscfs_df_casscf`, `the_nh2_doublet_average_at_unequal_weights_reaches_pyscfs_df_casscf`; representatives `h2o_631g_reaches_pyscfs_df_casscf`, `the_ch2_triplet_average_reaches_pyscfs_df_casscf`.
- `mcscf/gpu/tests/device/solve_hexs_device.rs`: `ammonias_core_hole_reaches_its_minimum`; representatives `waters_core_hole_reaches_its_minimum`.
- `mcscf/gpu/tests/device/solve_ras_device.rs`: `the_ammonia_cation_doublet_reaches_its_minimum`, `the_ammonia_two_root_average_reaches_its_minimum`; representatives `the_ammonia_singlet_reaches_its_minimum`, `the_ammonia_two_root_average_holds_its_minimum`.
- `mcscf/gpu/tests/device/state_overlap_device.rs`: `formaldehyde_sa2_coupling_is_the_overlaps_difference`, `unequal_formaldehyde_sa2_coupling_is_the_overlaps_difference`, `unequal_skew_formaldehyde_sa3_couplings_are_the_overlaps_difference`; representatives `the_overlaps_difference_is_pyscfs_coupling_along_three_coordinates`, `two_geometries_overlaps_are_transposes_and_the_identity_at_one`.
- `mcscf/gpu/tests/device/zeta_terms_device.rs`: `zeta_lxy_on_sa3_is_ts_mixed_difference_and_holds_its_four_lines`; representatives `zeta_lxy_on_sa2_is_ts_mixed_difference`.
- `mcscf/gpu/tests/device/zeta_terms_k0_device.rs`: `lll_is_the_third_difference_of_t_along_its_lines`; representatives `zeta_xx_blocks_on_sa2_are_ts_mixed_differences`.
- `mcscf/gpu/tests/device/zeta_terms_third_device.rs`: `the_third_share_is_its_groups_sum_and_the_covector_pairs_as_xx`; representatives `zeta_lxy_on_sa2_is_ts_mixed_difference`, `zeta_xx_blocks_on_sa2_are_ts_mixed_differences`.
- `mcscf/gpu/tests/device/zeta_terms_xx_r_device.rs`: `the_blocks_at_the_derivative_integrals_are_the_five_point_difference_of_xx`; representatives `k1_products_are_the_harness_a_z_b_a`, `zeta_xx_blocks_on_sa2_are_ts_mixed_differences`.
- `mcscf/gpu/tests/device/zeta_terms_xxl_device.rs`: `lxxl_is_the_symmetrized_five_point_difference_of_lxl_on_the_lowdin_path`; representatives `zeta_lxy_on_sa2_is_ts_mixed_difference`.
- `mcscf/gpu/tests/device/zeta_terms_xyz_device.rs`: `lxyz_is_the_five_point_difference_of_lxy_on_the_lowdin_path`; representatives `zeta_lxy_on_sa2_is_ts_mixed_difference`.
- `mrpt/gpu/tests/device/zvector_woodbury_device.rs`: `reaches_the_gap_scaled_bar_past_the_roots_z_vectors`; representatives `the_cp_orientation_reaches_its_bar_past_the_roots_z_vectors`.
- `mcscf/gpu/tests/device/zvectors_device.rs`: `stretched_water_lambda_matches_the_fixture`, `a_second_solve_on_one_h_reuses_the_probe`, `a_tolerance_past_the_ceiling_solves_under_it_and_the_refusals_stand`; representatives `a_state_averages_root_matches_the_fixture`, `a_step_on_the_carried_rho_and_lambda_runs_no_probe_and_fewer_products`, `the_cp_orientation_reaches_its_bar_past_the_roots_z_vectors`, `hf_continuous_family_is_refused_as_singular`.
- `mrpt/gpu/tests/host/nevpt2_cubic_koo.rs`: `the_rows_close_the_third_difference_of_the_invariant_model`; representatives `the_rows_close_the_third_difference_at_one_seed`.
- `mrpt/gpu/tests/nevpt2_cubic_assembly/nevpt2_cubic_assembly_device.rs`: `the_assembled_parts_are_the_directional_reference_sc_and_pc`; representatives `the_committed_totals_meet_the_reference_and_the_guard_fails_on_a_changed_input`, `the_committed_parts_hold_and_the_guard_fails_on_a_changed_part`.
- `mrpt/gpu/tests/nevpt2_cubic_assembly/nevpt2_cubic_one_root_functional_device.rs`: `the_functional_side_is_the_assemblys_parts_sc_and_pc`; representatives `the_ci_lines_second_tangent_matches_the_differences`, `the_committed_parts_hold_and_the_guard_fails_on_a_changed_part`.
- `mrpt/gpu/tests/nevpt2_cubic_one_root/nevpt2_cubic_one_root_device.rs`: `the_one_root_bodys_total_is_the_assemblys_sc_and_pc`; representatives `the_committed_totals_meet_the_reference_and_the_guard_fails_on_a_changed_input`, `the_committed_parts_hold_and_the_guard_fails_on_a_changed_part`.
- `mrpt/gpu/tests/nevpt2_cubic_one_root_casscf/nevpt2_cubic_one_root_casscf_device.rs`: `the_one_plans_casscf_parts_are_the_assemblys_sc_and_pc`; representatives `the_committed_totals_meet_the_reference_and_the_guard_fails_on_a_changed_input`, `the_committed_parts_hold_and_the_guard_fails_on_a_changed_part`.
- `mrpt/gpu/tests/nevpt2_cubic_parts/nevpt2_cubic_cas_parts_device.rs`: `cas_parts_are_the_nr_paths_third_the_frame_and_the_whole_paths_sc_and_pc`; representatives `the_nr_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/nevpt2_cubic_parts/nevpt2_cubic_multiplier_z_device.rs`: `the_multiplier_z_terms_are_the_fixtures_share_and_the_hessians_z_terms_sc_and_pc`; representatives `the_committed_terms_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/nevpt2_cubic_parts/nevpt2_cubic_multiplier_zc_device.rs`: `the_phi_parts_are_the_fixtures_f_share_and_the_hessians_phi_parts_sc_and_pc`; representatives `the_committed_terms_hold_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/nevpt2_cubic_parts/nevpt2_cubic_n_parts_device.rs`: `pc_n_parts_are_the_thirds_e_corr_and_phi_less_k3`, `sc_n_parts_are_the_thirds_e_corr_and_phi_less_k3`; representatives `the_ci_lines_second_tangent_matches_the_differences`.
- `mrpt/gpu/tests/nevpt2_cubic_qd_body/nevpt2_cubic_qd_body_device.rs`: `the_librarys_k3_at_ns_adjoint_is_the_committed_rows_at_both_qd_points`, `the_dynamic_body_is_the_energies_term_i_and_at_zero_rates_the_fixed_body_sc`; representatives `the_committed_qd_dynamic_total_meets_the_reference_and_the_guard_fails_on_a_changed_input`, `the_qd_unequal_ladders_hold_and_the_guard_fails_on_a_changed_point`, `the_qd_equal_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/nevpt2_cubic_qd_body_casscf/nevpt2_cubic_qd_body_casscf_device.rs`: `the_qd_casscf_side_is_the_whole_paths_at_equal_weights_sc_and_pc`; representatives `the_committed_qd_equal_terms_hold_and_the_guard_fails_on_a_changed_input`, `the_committed_second_is_the_points_and_its_guard_fails_on_a_changed_share`.
- `mrpt/gpu/tests/nevpt2_cubic_qd_body_casscf_parts/nevpt2_cubic_qd_body_casscf_parts_device.rs`: `each_group_of_the_casscf_side_closes_at_unequal_weights_sc_and_pc`; representatives `the_qd_unequal_third_ladders_hold_and_the_guard_fails_on_a_changed_point`, `the_committed_qd_unequal_total_meets_the_reference_and_the_guard_fails_on_a_changed_input`.
- `mrpt/gpu/tests/nevpt2_cubic_qd_body_equal_pc/nevpt2_cubic_qd_body_equal_pc_device.rs`: `the_qd_body_is_the_energies_term_i_and_its_sides_sum_at_equal_weights_pc`; representatives `the_committed_qd_equal_total_meets_the_reference_and_the_guard_fails_on_a_changed_input`, `the_qd_equal_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/nevpt2_cubic_qd_body_equal_sc/nevpt2_cubic_qd_body_equal_sc_device.rs`: `the_qd_body_is_the_energies_term_i_and_its_sides_sum_at_equal_weights_sc`; representatives `the_committed_qd_equal_total_meets_the_reference_and_the_guard_fails_on_a_changed_input`, `the_qd_equal_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/nevpt2_cubic_qd_body_functional/nevpt2_cubic_qd_body_functional_device.rs`: `the_qd_hessian_products_raw_y_is_the_adjoints_difference_sc_and_pc`, `the_qd_functional_side_at_equal_weights_is_the_harnesss_sc`, `the_qd_functional_side_at_equal_weights_is_the_harnesss_pc`, `the_qd_functional_side_at_unequal_weights_is_the_harnesss_sc`, `the_qd_functional_side_at_unequal_weights_is_the_harnesss_pc`, `the_qd_functional_side_at_dynamic_weights_is_the_harnesss_sc`; representatives `the_qd_unequal_third_ladders_hold_and_the_guard_fails_on_a_changed_point`, `the_committed_n_adjoint_holds_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/nevpt2_cubic_qd_body_unequal_pc/nevpt2_cubic_qd_body_unequal_pc_device.rs`: `the_qd_body_is_the_energies_term_i_and_its_sides_sum_at_unequal_weights_pc`; representatives `the_committed_qd_unequal_total_meets_the_reference_and_the_guard_fails_on_a_changed_input`, `the_qd_unequal_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mrpt/gpu/tests/nevpt2_cubic_qd_body_unequal_sc/nevpt2_cubic_qd_body_unequal_sc_device.rs`: `the_qd_body_is_the_energies_term_i_and_its_sides_sum_at_unequal_weights_sc`; representatives `the_committed_qd_unequal_total_meets_the_reference_and_the_guard_fails_on_a_changed_input`, `the_qd_unequal_ladders_hold_and_the_guard_fails_on_a_changed_point`.
- `mp2/gpu/tests/density_phase.rs`: `gamma_and_the_densities_match_the_hosts_resident_streamed_and_ragged`; representatives `two_gpus_shares_give_the_one_gpu_runs_gamma_and_densities`.
- `mp2/gpu/tests/response_phase.rs`: `two_gpus_shares_give_the_one_gpu_runs_first_order_densities`; representatives `the_first_order_densities_match_the_hosts_resident_streamed_and_ragged`.
- `recipes/gpu/tests/device/hessenberg_qr.rs`: `hessenberg_qr_solves_a_real_spectrum_at_its_largest_order`; representatives `hessenberg_qr_solves_a_real_spectrum`.
- `recipes/gpu/tests/device/launch.rs`: `trsm_matches_a_host_solve`; representatives `cholesky_matches_a_host_factor`.
- `scf/gpu/tests/cphf_device.rs`: `gly5s_kept_exchange_is_the_stores_product_within_its_screening`; representatives `waters_inner_outer_solve_is_the_store_solves`.
- `stamps/src/accd/tests.rs`: `every_committed_set_is_the_generator_at_its_thresholds`; representatives `contraction_matches_the_scaled_reference`.
- `stamps/tests/baked_stamps.rs`: `baked_matches_computed_through_argon`; representatives `baked_matches_computed_for_hco`.
- `steps/src/steps/nevpt2/hessian/kept_tests.rs`: `the_kept_stacks_through_the_product_give_the_hvp_part_sc_and_pc`, `without_the_request_nothing_is_kept`, `the_pc_products_parts_are_one_at_every_batch_width`, `the_sc_products_parts_are_one_at_every_batch_width`, `the_degenerate_pairs_part_is_one_at_every_batch_width`; representatives `the_sc_hessian_of_skew_h4_over_a_turned_span_matches_the_reference`, `the_pc_hessian_of_skew_h4_over_a_span_matches_the_reference`.
- `steps/tests/cubic_directional/casscf_dw_cubic_directional_device.rs`: `the_skew_formaldehydes_dynamically_weighted_cubic_is_the_directional_difference`; representatives `at_dynamic_weights_alone_cubic_reads_each_roots_third`.
- `steps/tests/cubic_directional/casscf_sa_cubic_directional_device.rs`: `the_skew_formaldehydes_averaged_cubic_is_the_directional_difference`; representatives `the_planned_cubic_is_the_harnesss_and_round_trips`.
- `steps/tests/cubic_directional/nevpt2_cubic_response_device.rs`: `the_responses_and_the_parts_at_the_harness_point_are_its_arrays_sc_and_pc`, `sc_refuses_the_ammonias_a2_coordinate_and_names_it_alone`, `b_the_responses_and_the_parts_round_trip_through_their_files`; representatives `every_coordinate_that_populates_an_empty_perturber_is_named`, `a_cartesian_record_is_each_coordinate_that_takes_it`, `k2_over_two_coordinates_is_the_single_builds_and_the_rotations_difference`.
- `steps/tests/device/caspt2_gradient_device.rs`: `the_response_and_the_gradient_round_trip_through_their_files`, `caspt2_gradient_example`; representatives `waters_gradient_is_the_reference_and_its_energy_is_caspt2s`.
- `steps/tests/device/caspt2_doublet_gradient_device.rs`: `caspt2_doublet_gradient_example`; representatives `each_of_three_doublets_xms_states_is_the_reference_and_its_energy_caspt2s`.
- `steps/tests/device/caspt2_nac_device.rs`: `the_third_states_pieces_are_the_differences`, `the_folds_are_the_pieces_sum_and_the_cas_piece_the_casscfs`, `beside_the_gradients_the_coupling_is_its_own_runs`, `a_coupling_round_trips_through_its_files`, `xms_caspt2_nac_example`, `two_doublets_coupling_is_the_differences_and_antisymmetric`; representatives `the_ground_pairs_pieces_are_the_differences`.
- `steps/tests/device/caspt2_xdw_gradient_device.rs`: `every_xdw_and_rms_state_is_the_reference_and_its_energy_caspt2s`, `every_xdw_and_rms_state_at_dynamic_weights_is_the_reference_and_its_energy_caspt2s`, `two_xdw_states_round_trip_through_their_files`, `xdw_caspt2_gradient_example`; representatives `an_xdw_state_is_the_reference_and_its_energy_caspt2s`.
- `steps/tests/device/caspt2_xdw_nac_device.rs`: `each_xdw_pair_is_the_differences_and_its_fold_the_sum`, `each_rms_pair_is_the_differences_and_its_fold_the_sum`, `each_xdw_pair_at_dynamic_weights_is_the_differences_and_its_fold_the_sum`, `beside_an_xdw_gradient_the_coupling_is_its_own_runs`, `an_xdw_coupling_round_trips_through_its_files`; representatives `the_ground_pairs_pieces_are_the_differences`.
- `steps/tests/device/caspt2_nac_dynamic_device.rs`: `each_pair_at_dynamic_weights_is_the_differences_and_its_fold_the_sum`, `a_swapped_pair_at_dynamic_weights_is_minus_it`, `beside_a_gradient_at_dynamic_weights_the_coupling_is_its_own_runs`, `a_coupling_at_dynamic_weights_round_trips_through_its_files`, `xms_caspt2_dw_nac_example`; representatives `the_ground_pairs_pieces_are_the_differences`.
- `steps/tests/device/caspt2_xms_gradient_device.rs`: `a_state_of_several_is_its_own_run`, `the_thin_state_at_fixed_weights_is_the_reference_and_its_energy_caspt2s`, `two_states_round_trip_through_their_files`, `xms_caspt2_gradient_example`, `each_state_at_dynamic_weights_is_the_reference_and_its_energy_caspt2s`, `at_a_zero_jacobian_a_state_is_the_equal_averages`, `a_state_at_dynamic_weights_round_trips_through_its_files`, `xms_caspt2_dw_gradient_example`; representatives `two_states_at_fixed_weights_are_the_reference_and_their_energies_caspt2s`, `two_states_of_an_equal_average_are_the_reference_and_their_energies_caspt2s`.
- `steps/tests/device/caspt2_root_gradient_device.rs`: `a_root_at_dynamic_weights_is_the_reference_and_its_energy_is_caspt2s`, `a_root_of_an_average_round_trips_through_its_files`, `caspt2_sa_gradient_example`; representatives `each_root_of_an_equal_average_is_the_reference_and_its_energy_is_caspt2s`, `a_root_at_fixed_weights_is_the_reference_and_its_energy_is_caspt2s`.
- `steps/tests/device/caspt2_outside_ras_device.rs`: `the_ras_rows_match_openmolcas`; representatives `the_raspt2_example_is_the_goldens`.
- `steps/tests/device/caspt2_ras_xms_device.rs`: `the_xms_raspt2_example_is_the_goldens`; representatives `the_xms_raspt2_example_from_the_references_minimum_is_the_goldens`.
- `steps/tests/device/casscf_cubic_converged_point_device.rs`: `the_cubic_moves_within_its_estimate_between_two_converged_points`; representatives `the_planned_cubic_is_the_harnesss_and_round_trips`.
- `steps/tests/device/casscf_cubic_directional_device.rs`: `the_skew_formaldehydes_cubic_is_the_directional_difference`; representatives `the_planned_cubic_is_the_harnesss_and_round_trips`.
- `steps/tests/device/casscf_cubic_response_device.rs`: `the_groups_match_the_harness_and_round_trip`; representatives `the_planned_cubic_is_the_harnesss_and_round_trips`.
- `steps/tests/device/casscf_cubic_roots_qd_dynamic_device.rs`: `each_roots_scalars_at_the_lagrangians_z_are_the_harnesss`; representatives `at_dynamic_weights_alone_cubic_reads_each_roots_third`.
- `steps/tests/device/casscf_df_cubic_device.rs`: `the_k3_group_round_trips_through_its_file`; representatives `the_stretched_waters_k3_matches_the_harness`.
- `steps/tests/device/casscf_dw_cubic_term_device.rs`: `root_is_term_through_the_chain_matches_the_harness_at_beta_10`; representatives `at_dynamic_weights_the_two_part_steps_budget_root_is_term`, `at_dynamic_weights_alone_cubic_reads_each_roots_third`.
- `steps/tests/device/casscf_dw_gradient_device.rs`: `skew_formaldehyde_at_beta_3_matches_the_difference`, `skew_formaldehyde_at_beta_10_matches_the_difference_and_u_matters`, `skew_formaldehyde_coupling_at_beta_3_matches_the_difference`, `skew_formaldehyde_coupling_at_beta_10_matches_the_difference_and_u_matters`; representatives `stretched_water_dynamic_weights_correction`.
- `steps/tests/device/casscf_dw_hessian_device.rs`: `skew_formaldehyde_at_beta_3_has_each_roots_dynamic_gradient`, `skew_formaldehyde_at_beta_10_has_each_roots_dynamic_gradient`, `beside_a_qd_nevpt2_at_beta_3_each_roots_derivative_is_the_energies_difference`, `skew_formaldehyde_at_beta_10_walks_a_root_at_a_time_under_the_cap`; representatives `a_state_averages_root_matches_the_fixture`, `the_stacks_walk_a_root_at_a_time_past_the_cap`.
- `steps/tests/device/casscf_gradient_device.rs`: `the_triplet_from_the_rohf_matches_pyscfs_df_casscf`, `the_stretched_water_root_matches_the_fixture`; representatives `h2o_gradient_matches_pyscfs_df_casscf`, `formaldehyde_sa2_roots_match_pyscfs_sacasscf`.
- `steps/tests/device/casscf_gradient_files_device.rs`: `waters_casscf_gradient_round_trips_through_its_files`, `waters_casscf_nac_round_trips_through_its_files`, `waters_casscf_df_gradient_round_trips_through_its_files`; representatives `waters_casscf_response_round_trips_through_its_files`.
- `steps/tests/device/casscf_hessian_device.rs`: `formaldehyde_hessian_along_the_direction_matches_pyscfs_difference`, `formaldehyde_sa2_hessian_along_the_direction_matches_pyscfs_difference`, `the_stretched_waters_exy_matches_the_fixture_in_runs_of_any_width`, `a_partly_equal_averages_total_matches_the_fixture`; representatives `the_stretched_waters_hessian_matches_the_fixture`, `an_equal_pairs_root_matches_the_fixture`.
- `steps/tests/device/casscf_sa_cubic_device.rs`: `the_averaged_cubic_is_the_harnesss`, `the_averaged_cubic_records_its_residuals_against_a_set_tolerance_and_round_trips`; representatives `the_planned_cubic_is_the_harnesss_and_round_trips`.
- `steps/tests/device/casscf_sa_equal_cubic_device.rs`: `the_equal_weight_blocks_cubic_records_its_phi_and_products`; representatives `the_planned_cubic_is_the_harnesss_and_round_trips`.
- `steps/tests/device/casscf_start_device.rs`: `decapentaenes_extrapolated_start_converges_in_three`; representatives `waters_extrapolated_start_starts_closer`.
- `steps/tests/device/ccsd_density_device.rs`: `two_logical_gpus_give_the_plain_runs_densities`; representatives `the_densities_round_trip_through_their_files`.
- `steps/tests/device/ccsd_device.rs`: `two_logical_gpus_give_one_gpus_energy`, `the_least_grant_gives_the_widest_runs_energy`, `carbon_monoxide_with_its_cores_frozen_matches_pyscf`; representatives `water_with_all_electrons_matches_pyscf`.
- `steps/tests/device/ccsd_df_hessian_device.rs`: `the_scf_densities_give_the_scfs_explicit_terms`, `the_narrowest_batch_gives_the_plain_explicit_part`; representatives `waters_ccsd_explicit_part_matches_the_dense_script`.
- `steps/tests/device/ccsd_gradient_device.rs`: `the_narrowest_batches_and_two_gpus_give_the_plain_gradient`, `carbon_monoxides_gradient_matches_the_reference`, `the_scf_densities_give_the_scfs_gradient`, `the_two_electron_terms_round_trip_through_their_files`; representatives `waters_gradient_with_its_core_frozen_matches_the_reference`, `waters_gradient_matches_the_reference`, `the_gradient_round_trips_through_its_files`.
- `steps/tests/device/ccsd_hessian_amplitudes_device.rs`: `ccsd_hessian_amplitudes_one_atom_a_batch_and_a_load_match_one_batch`, `ccsd_hessian_amplitudes_t_x_and_part_match_the_dense_script`; representatives `ccsd_hessian_matches_the_richardson_references`.
- `steps/tests/device/ccsd_hessian_device.rs`: `ccsd_hessian_in_cc_pvdz_matches_the_richardson_references`, `ccsd_hessian_with_its_core_frozen_and_on_two_gpus_matches_the_references`, `ccsd_hessian_of_the_ammonium_matches_the_richardson_reference`; representatives `ccsd_hessian_matches_the_richardson_references`.
- `steps/tests/device/ccsd_hessian_response_device.rs`: `ccsd_hessian_response_part_matches_the_dense_script_and_is_symmetric`; representatives `ccsd_hessian_matches_the_richardson_references`.
- `steps/tests/device/ccsd_lambda_device.rs`: `two_logical_gpus_and_the_narrowest_blocks_give_the_plain_runs_lambda`; representatives `water_with_all_electrons_matches_pyscfs_lambda`.
- `steps/tests/device/ccsd_response_device.rs`: `the_relaxation_round_trips_through_its_files`, `the_scf_densities_give_no_relaxation_and_the_scfs_w`; representatives `water_with_all_electrons_matches_the_dense_relaxation`.
- `steps/tests/device/chain_device.rs`: `znh2s_g_orbital_energy_matches_pyscf`, `several_gpus_give_benzenes_energy_on_one`, `a_bar_under_the_floor_switches_at_the_cap`, `ediis_converges_to_the_default_loops_energy`, `gdm_converges_to_the_default_loops_energy`, `trah_converges_to_the_default_loops_energy`, `sync_stages_times_the_loop_by_stage`, `benzenes_and_ethylenes_energies_match_the_recorded_ones`; representatives `the_water_dications_energy_matches_pyscfs`, `the_water_cation_on_two_gpus_and_replayed_holds_its_energy`, `the_mixed_loop_gives_the_fp64_loops_energy`, `ediis_finds_stretched_f2s_lower_solution`, `diis_then_gdm_converges_at_meci_ethylene_and_stretched_f2`, `trah_reaches_a_minimum_at_meci_ethylene_and_stretched_f2`, `waters_energy_matches_the_recorded_one`.
- `steps/tests/device/cubic_device.rs`: `the_skew_formaldehyde_in_cc_pvtz_matches_the_hessians_difference`, `the_default_screen_keeps_the_cubic`; representatives `the_skew_water_matches_the_hessians_difference`.
- `steps/tests/device/cubic_files_device.rs`: `waters_cubic_writes_its_groups_apart`, `waters_loaded_one_electron_cubic_gives_the_same_cubic`, `waters_loaded_cubic_response_gives_the_same_cubic`, `waters_loaded_df_cubic_gives_the_same_cubic`, `waters_cubic_round_trips_through_its_files`; representatives `carbon_monoxides_cubic_round_trips_through_its_files`.
- `steps/tests/device/cubic_response_device.rs`: `the_skew_waters_response_groups_match_the_reference_and_their_widths`; representatives `the_skew_water_matches_the_hessians_difference`.
- `steps/tests/device/df_cubic_device.rs`: `the_waters_e1_fit_terms_match_the_reference`; representatives `the_skew_water_matches_the_hessians_difference`.
- `steps/tests/device/eom_device.rs`: `the_roots_round_trip_with_no_iteration`; representatives `water_with_all_electrons_matches_pyscf`.
- `steps/tests/device/eom_left_device.rs`: `water_left_vectors_pair_with_the_right_ones`; representatives `water_strengths_match_the_dense_hbar`.
- `steps/tests/device/eri_device.rs`: `with_part_of_b_resident_the_heap_holds_the_rest_and_the_dry_budget_says_so`; representatives `with_rows_streamed_the_host_copy_stays_and_the_dry_budget_says_so`.
- `steps/tests/device/examples.rs`: `overlap_example`, `guess_example`, `mixed_example`, `resources_example`, `rohf_example`, `conventional_rhf_example`, `conventional_rohf_example`, `localization_example`, `stability_example`, `population_example`, `multipoles_example`, `gradient_example`, `mp2_example`, `ccsd_example`, `eom_ccsd_example`, `eom_ccsd_properties_example`, `ccsd_gradient_example`, `casci_example`, `rasci_example`, `rasscf_examples`, `hexs_examples`, `casscf_examples`, `nevpt2_example`, `nevpt2_open_shell_example`, `nevpt2_casci_example`, `caspt2_example`, `caspt2_casci_example`, `xms_caspt2_example`, `xdw_caspt2_dw_example`, `caspt2_doublet_example`, `raspt2_example`, `xms_raspt2_example`, `qd_nevpt2_examples`, `qd_nevpt2_uniform_example`, `qd_nevpt2_uniform_gradient_example`, `qd_nevpt2_uniform_nac_example`, `nevpt2_gradient_example`, `qd_nevpt2_gradient_example`, `qd_nevpt2_nac_example`, `qd_nevpt2_gradient_nac_example`, `qd_nevpt2_roots_nac_example`, `qd_nevpt2_dw_gradient_example`, `casscf_gradient_example`, `casscf_sa_gradient_example`, `casscf_hessian_example`, `casscf_dw_hessian_example`, `casscf_dw_gradient_example`, `casscf_dw_nac_example`, `casscf_nac_example`, `mp2_gradient_example`, `cubic_example`, `casscf_cubic_example`, `casscf_sa_cubic_example`, `casscf_sa_equal_cubic_example`, `casscf_dw_cubic_example`, `nevpt2_cubic_example`, `nevpt2_pc_cubic_example`, `mp2_hessian_example`, `ccsd_hessian_example`, `hessian_example`, `qd_nevpt2_hessian_example`, `nevpt2_hessian_example`, `qd_nevpt2_dw_hessian_example`, `qd_nevpt2_uniform_hessian_example`, `casscf_sa_hessian_example`, `the_command_line_is_the_config_and_budget_only`; representatives `waters_s_h_and_metric_match_the_old_paths`, `waters_loaded_guess_gives_the_same_energy`, `the_mixed_loop_gives_the_fp64_loops_energy`, `the_worker_count_does_not_move_waters_energy`, `the_water_cations_doublet_matches_pyscfs`, `water_rhf_is_pyscfs_exact_rhf`, `the_water_cations_rohf_is_pyscfs_exact_rohf`, `waters_localized_orbitals_are_written_in_fock_order`, `waters_lowest_eigenvalues_match_pyscf`, `the_population_files_round_trip`, `waters_moments_match_pyscfs_df_rhf`, `water_in_cc_pvdz_matches_pyscf`, `the_steps_round_trip_through_their_files`, `water_with_all_electrons_matches_pyscf`, `water_strengths_match_the_dense_hbar`, `waters_gradient_matches_the_reference`, `a_start_from_a_casscf_runs_orbitals_gives_its_roots`, `the_rasci_gives_the_references_roots_and_its_files_round_trip`, `the_rasscf_from_the_references_minimum_holds_its_roots_and_restarts_from_its_files`, `ammonias_core_excited_states_follow_its_ground_state`, `a_start_from_its_own_files_reaches_its_energy`, `over_the_casci_sc_is_pyscfs_and_pc_block2s`, `the_doublets_sc_and_pc_are_pyscfs_and_block2s`, `state_specific_totals_match_the_goldens`, `over_the_casci_the_chain_is_the_oracles`, `xms_over_the_casscf_is_the_oracles`, `xdw_over_the_dynamic_casscf_is_the_oracles`, `the_doublet_example_is_the_oracles`, `the_raspt2_example_is_the_goldens`, `the_xms_raspt2_example_from_the_references_minimum_is_the_goldens`, `the_skew_formaldehydes_qd_energies_and_states_are_the_goldens`, `the_uniform_heff_is_the_generators`, `the_uniform_states_gradients_are_the_references_and_load_back`, `the_water_cation_couples_as_the_reference`, `the_lagrangian_solves_passes_its_gate_and_its_energy_is_nevpt2s`, `h8_ring_pc_coupling_is_the_brute_force_and_the_differences`, `qd_nevpt2_dw_nac_example`, `a_roots_plans_gradient_json_loads_back_byte_for_byte`, `h2o_gradient_matches_pyscfs_df_casscf`, `formaldehyde_sa2_roots_match_pyscfs_sacasscf`, `the_stretched_waters_hessian_matches_the_fixture`, `a_state_averages_root_matches_the_fixture`, `stretched_water_dynamic_weights_correction`, `skew_formaldehyde_coupling_matches_pyscfs_and_is_antisymmetric`, `the_skew_water_matches_the_hessians_difference`, `waters_hessian_matches_the_reference`, `ccsd_hessian_matches_the_richardson_references`, `the_skew_water_in_cc_pvdz_matches_pyscf`, `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`, `the_sc_hessian_of_skew_h4_over_a_turned_span_matches_the_reference`, `budget_only_with_a_card_visible_reads_it`.
- `steps/tests/device/explicit_orbital_hessian_device.rs`: `the_key_gives_the_fitted_passes_hessian_on_one_and_two_gpus_and_forced`, `waters_loaded_mo_store_gives_the_same_hessian`, `the_cphf_block_past_a_one_atom_batch_gives_the_same_hessian_in_fewer_triangle_passes`; representatives `waters_hessian_matches_the_reference`, `waters_hessian_round_trips_through_its_files`.
- `steps/tests/device/gradient_device.rs`: `the_default_scf_tolerances_keep_the_gradient`, `the_default_screen_keeps_the_gradient`; representatives `water_in_cc_pvdz_matches_pyscf`.
- `steps/tests/device/guess_orbitals_device.rs`: `the_water_cation_carried_from_a_nearby_geometry_reaches_its_energy`; representatives `water_carried_from_a_nearby_geometry_reaches_its_energy`.
- `steps/tests/device/hessian_device.rs`: `the_skew_formaldehyde_in_cc_pvdz_matches_pyscf`, `the_default_cphf_tolerance_keeps_a_tight_solves_quadrupole_and_octupole_derivatives`, `the_skew_water_in_cc_pvtz_matches_pyscf`, `the_skew_zinc_hydride_in_cc_pvtz_matches_pyscf`, `two_gpus_of_one_card_and_forced_batches_give_one_gpus_hessian`, `the_default_screen_keeps_the_hessian_and_u_sums_to_zero_over_the_atoms`; representatives `the_skew_water_in_cc_pvdz_matches_pyscf`, `the_default_cphf_tolerance_keeps_a_tight_solves_hessian_and_dipole_derivative`.
- `steps/tests/device/hessian_files_device.rs`: `waters_loaded_one_electron_hessian_gives_the_same_hessian`, `waters_loaded_df_hessian_gives_the_same_hessian`; representatives `waters_hessian_round_trips_through_its_files`.
- `steps/tests/device/hessian_response_files_device.rs`: `waters_loaded_hessian_response_gives_the_same_hessian`; representatives `waters_hessian_round_trips_through_its_files`.
- `steps/tests/device/hessian_shell_device.rs`: `waters_loaded_store_gives_the_same_hessian`; representatives `waters_hessian_round_trips_through_its_files`.
- `steps/tests/device/mp2_df_hessian_device.rs`: `the_narrowest_batches_and_two_gpus_give_the_plain_explicit_part`, `waters_explicit_part_matches_the_dense_script`; representatives `waters_hessian_matches_the_reference`.
- `steps/tests/device/mp2_gradient_device.rs`: `the_narrowest_batches_and_two_gpus_give_the_plain_gradient`; representatives `waters_gradient_with_its_core_frozen_matches_the_reference`.
- `steps/tests/device/mp2_hessian_amplitudes_device.rs`: `one_atom_a_batch_and_two_gpus_give_the_plain_amplitudes_part`, `waters_first_order_density_and_amplitudes_part_match_the_references`; representatives `waters_hessian_matches_the_reference`.
- `steps/tests/device/mp2_hessian_device.rs`: `waters_hessian_with_its_core_frozen_matches_the_reference`, `ammoniums_hessian_matches_the_reference`, `carbon_monoxides_hessian_matches_the_reference`, `the_narrowest_batches_and_two_gpus_give_the_plain_hessian`, `a_loaded_hessian_response_gives_the_same_hessian`, `the_default_triangle_gives_the_mo_store_s_hessian`, `waters_loaded_df_hessian_gives_the_same_hessian`, `waters_loaded_mp2_hessian_response_gives_the_same_hessian`, `waters_loaded_mp2_hessian_amplitudes_gives_the_same_hessian`, `the_three_parts_sum_to_the_total`; representatives `waters_hessian_matches_the_reference`, `waters_mp2_hessian_round_trips_through_its_files`.
- `steps/tests/device/mp2_hessian_response_device.rs`: `one_atom_a_batch_and_two_gpus_give_the_plain_response_part`, `waters_response_part_matches_the_dense_script_and_sums_symmetric`; representatives `waters_hessian_matches_the_reference`.
- `steps/tests/device/mp2_hessian_scopes_device.rs`: `the_hessian_steps_report_their_phases`; representatives `waters_hessian_matches_the_reference`.
- `steps/tests/device/nevpt2_cubic_converged_point_device.rs`: `the_dynamic_cubic_moves_within_its_estimate_between_two_converged_points`; representatives `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `steps/tests/device/nevpt2_cubic_skeleton_device.rs`: `the_skeleton_and_k3_round_trip_through_their_files`, `the_skeleton_and_k3_at_the_harness_point_are_its_arrays`; representatives `k2_over_two_coordinates_is_the_single_builds_and_the_rotations_difference`, `the_stretched_waters_k3_matches_the_harness`.
- `steps/tests/device/nevpt2_device.rs`: `an_open_shells_pc_over_the_casscf_is_block2s`; representatives `the_doublets_sc_and_pc_are_pyscfs_and_block2s`.
- `steps/tests/device/nevpt2_dw_hessian_device.rs`: `the_dw_sc_qd_hessian_matches_the_differences_at_state_zero`, `the_dw_sc_qd_hessian_matches_the_differences_at_state_one`, `the_dw_sc_qd_hessian_matches_the_differences_at_state_two`, `without_the_corrections_it_is_the_fixed_weight_hessian`, `without_the_weight_slot_it_misses`, `the_dw_pc_qd_hessian_matches_the_differences_at_state_zero`, `the_dw_pc_qd_hessian_matches_the_differences_at_state_one`, `the_dw_pc_qd_hessian_matches_the_differences_at_state_two`; representatives `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `steps/tests/device/nevpt2_gradient_device.rs`: `nevpt2_response_files_round_trip`; representatives `the_lagrangian_solves_passes_its_gate_and_its_energy_is_nevpt2s`.
- `steps/tests/device/nevpt2_hessian_device.rs`: `the_sc_hessian_of_skew_formaldehyde_in_turned_coordinates_matches_the_reference`, `the_qd_hessian_of_h4_matches_the_reference_at_state_zero`, `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_zero`, `the_pc_hessian_of_cs_ammonia_matches_the_reference`, `the_nevpt2_hessians_steps_round_trip_through_their_files`, `the_sc_hessian_of_skew_formaldehyde_matches_the_reference`, `the_first_qd_states_hessian_of_skew_formaldehyde_matches_the_reference`, `the_second_qd_states_hessian_of_skew_formaldehyde_matches_the_reference`, `the_third_qd_states_hessian_of_skew_formaldehyde_matches_the_reference`, `every_qd_states_hessian_of_skew_formaldehyde_at_unequal_weights_matches_the_reference`, `the_qd_hessian_of_h4_matches_the_reference_at_state_one`, `the_coupled_qd_state_zero_of_h2nb_matches_its_ladder`, `sc_qd_refuses_a_degenerate_inactive_pair_naming_it`, `the_pc_qd_hessian_of_h4_matches_the_reference_at_state_one`, `the_pc_qd_hessians_of_skew_formaldehyde_match_the_reference`, `the_pc_qd_hessian_of_skew_formaldehyde_at_unequal_weights_matches_the_reference`, `the_pc_qd_hessian_of_c3v_ammonia_takes_its_degenerate_pairs`, `the_pc_qd_hessian_of_near_c3v_ammonia_takes_its_near_degenerate_pairs`, `the_pc_qd_hessian_takes_a_degenerate_cluster_whole`, `a_pc_qd_ket_kept_under_1e_10_is_refused`, `the_coupled_qd_state_one_of_h2nb_is_refused_on_root_ones_si`, `the_coupled_pc_qd_states_of_h2nb_refuse_the_expected_blocks`, `the_coupled_pc_qd_states_of_h2nb_match_off_the_refused_coordinates`, `a_schur_lift_within_a_millibohr_is_refused_naming_each_coordinate`, `the_sc_hessian_of_hcn_in_its_coordinates_matches_the_reference`, `the_pc_hessian_of_skew_formaldehyde_matches_the_reference`, `the_pc_hessian_of_hcn_in_its_coordinates_matches_the_reference`, `the_pc_hessian_of_c3v_ammonia_takes_its_degenerate_pairs`, `the_pc_hessian_of_td_methane_takes_its_degenerate_clusters`, `the_pc_hessian_of_near_c3v_ammonia_takes_its_near_degenerate_pairs`, `the_pc_hessian_of_split_ammonia_takes_its_pairs_past_the_floor`, `the_pc_hessian_of_split_methane_takes_its_near_degenerate_cluster`, `the_pc_hessian_of_hexatriene_takes_its_distant_equivalent_atoms_pairs`, `the_pc_hessian_is_continuous_across_the_reach`, `the_pc_hessian_of_near_degenerate_formaldehyde_divides_its_pair`, `the_qd_divisions_are_refused_before_the_lagrangian_and_any_cp_solve`, `the_sc_hessian_of_skew_h4_in_turned_coordinates_matches_the_reference`, `the_pc_hessian_of_skew_h4_matches_the_reference`, `the_qd_hessian_of_skew_h3_plus_matches_the_reference_at_state_zero`, `the_pc_qd_hessian_of_skew_h3_plus_matches_the_reference_at_state_zero`; representatives `the_sc_hessian_of_skew_h4_over_a_turned_span_matches_the_reference`, `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`, `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`, `the_pc_hessian_of_skew_h4_over_a_span_matches_the_reference`, `h2co_skew_ccpvdz_sa3`, `hcn_sto3g`.
- `steps/tests/device/nevpt2_open_shell_hessian_device.rs`: `the_doublets_sc_hessian_matches_the_differences`, `the_doublets_pc_hessian_matches_the_differences`, `the_doublets_sc_qd_states_match_the_differences`, `the_doublets_pc_qd_states_match_the_differences`; representatives `the_sc_hessian_of_skew_h4_over_a_turned_span_matches_the_reference`, `the_pc_hessian_of_skew_h4_over_a_span_matches_the_reference`, `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`, `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `steps/tests/device/nevpt2_pc_qd_floor_device.rs`: `a_pc_qd_hessian_at_the_default_floor_is_floor_zeros_where_nothing_is_dropped`; representatives `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `steps/tests/device/nevpt2_sc_nh3_refusal_device.rs`: `the_sc_hessian_of_cs_ammonia_refuses_its_a2_block`; representatives `the_sc_hessian_of_skew_h4_over_a_turned_span_matches_the_reference`.
- `steps/tests/device/nevpt2_uniform_device.rs`: `the_uniform_record_round_trips_and_the_other_space_refuses_it`; representatives `the_uniform_space_holds_at_dynamic_weights_and_under_a_frozen_core`.
- `steps/tests/device/open_localization_device.rs`: `water_cation_ibo_p2_localizes_like_pyscf`, `water_cation_ibo_p4_localizes_like_pyscf`, `ch2_triplet_ibo_p4_localizes_like_pyscf`, `water_cation_p2_localizes_like_pyscf`, `water_cation_p4_localizes_like_pyscf`; representatives `ch2_triplet_ibo_p2_localizes_like_pyscf`, `ch2_triplet_p2_localizes_like_pyscf`.
- `steps/tests/device/orthogonalizer_metric_files_device.rs`: `waters_loaded_orthogonalizer_gives_the_same_energy`, `waters_loaded_metric_gives_the_same_energy`; representatives `waters_loads_without_a_write_read_into_the_staging`.
- `steps/tests/device/population_device.rs`: `the_populations_match_pyscf`, `the_iron_d_block_population_files_round_trip`; representatives `the_population_files_round_trip`.
- `steps/tests/device/qd_nevpt2_b_mo_resident_device.rs`: `b_mo_resident_gives_the_host_steps_water`, `b_mo_resident_gives_the_host_steps_decapentaene`; representatives `b_mo_resident_gives_the_host_steps_shared_water`.
- `steps/tests/device/qd_nevpt2_carried_start_device.rs`: `a_carried_start_is_the_cold_steps_in_fewer_products_water`, `a_carried_start_is_the_cold_steps_in_fewer_products_decapentaene`, `a_carried_start_is_the_cold_steps_in_fewer_products_decapentaene_pc`; representatives `a_carried_start_is_the_cold_steps_in_fewer_products_shared_water`.
- `steps/tests/device/qd_nevpt2_coupling_hessian_device.rs`: `term_i_and_each_couplings_h_ab_pq_are_the_harness_second_differences_sc_and_pc`, `each_pairs_passes_are_finite_and_its_own_and_absent_without_the_request`; representatives `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `steps/tests/device/qd_nevpt2_coupling_pairs_device.rs`: `h2co_skew_weighted_keeps_each_pairs_multipliers_and_densities`; representatives `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `steps/tests/device/qd_nevpt2_cubic_divisions_device.rs`: `each_division_past_the_cubics_bound_is_refused_and_no_later_step_runs`, `an_accepted_cubics_gaps_are_the_hessians`; representatives `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `steps/tests/device/qd_nevpt2_dw_coupling_hessian_device.rs`: `each_pairs_passes_at_dynamic_weights_are_the_states_own_through_the_pairs_path`, `each_pairs_d_a_and_corrections_at_dynamic_weights_are_the_states_through_the_pairs_path`; representatives `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `steps/tests/device/qd_nevpt2_dw_term_p_device.rs`: `dynamic_term_p_is_the_second_difference_of_the_eigenvalue_less_e_at_fixed_w`; representatives `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `steps/tests/device/qd_nevpt2_eigenvector_device.rs`: `h2co_skew_sa3_couplings_are_the_differences_and_the_files_round_trip`, `h2co_skew_sa3_every_pair_and_each_states_gradient_are_the_differences`; representatives `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `steps/tests/device/qd_nevpt2_extrapolated_start_device.rs`: `an_extrapolated_start_is_the_carried_steps_in_no_more_products_water`, `a_four_point_start_is_the_two_point_steps_in_no_more_products_water`, `an_extrapolated_start_is_the_carried_steps_in_no_more_products_decapentaene`; representatives `a_carried_start_is_the_cold_steps_in_fewer_products_shared_water`.
- `steps/tests/device/qd_nevpt2_gamma_stores_resident_device.rs`: `gamma_stores_resident_give_the_host_steps_water`, `gamma_stores_resident_give_the_host_steps_carried_water`, `gamma_stores_resident_give_the_host_steps_decapentaene`; representatives `gamma_stores_resident_give_the_host_steps_shared_water`.
- `steps/tests/device/qd_nevpt2_gradient_and_nac_device.rs`: `the_gradient_and_the_coupling_in_one_run_are_each_alone`; representatives `qd_nevpt2_dw_nac_example`, `a_roots_plans_gradient_json_loads_back_byte_for_byte`.
- `steps/tests/device/qd_nevpt2_gradient_device.rs`: `dynamic_weights_keep_each_roots_solve_and_the_weight_terms`, `h8_ring_sa3_runs_are_the_richardson_values`; representatives `qd_nevpt2_dw_nac_example`, `the_uniform_states_gradients_are_the_references_and_load_back`.
- `steps/tests/device/qd_nevpt2_lambda_resident_device.rs`: `lambda_resident_gives_the_host_steps_water`, `lambda_resident_gives_the_host_steps_carried_water`, `lambda_resident_gives_the_host_steps_decapentaene`; representatives `lambda_resident_gives_the_host_steps_shared_water`.
- `steps/tests/device/qd_nevpt2_nac_device.rs`: `h8_ring_sc_coupling_is_the_brute_force_and_the_differences`, `dw_water_pc_folded_coupling_is_the_pieces_total`; representatives `h8_ring_pc_coupling_is_the_brute_force_and_the_differences`, `h8_ring_sc_folded_coupling_is_the_pieces_total`.
- `steps/tests/device/qd_nevpt2_roots_gradient_device.rs`: `each_states_pass_and_terms_are_its_plans`; representatives `h8_rings_shared_pass_is_a_pass_an_adjoint`, `a_roots_plans_gradient_json_loads_back_byte_for_byte`.
- `steps/tests/device/qd_nevpt2_roots_response_device.rs`: `two_states_and_the_coupling_are_each_one_states`; representatives `a_roots_plans_gradient_json_loads_back_byte_for_byte`.
- `steps/tests/device/qd_nevpt2_roots_sum_device.rs`: `waters_two_states_and_coupling_are_the_joint_runs`, `decapentaenes_two_states_and_coupling_are_the_joint_runs`; representatives `a_roots_plans_gradient_json_loads_back_byte_for_byte`.
- `steps/tests/device/qd_nevpt2_shared_pass_device.rs`: `skew_waters_shared_pass_is_a_pass_an_adjoint`; representatives `h8_rings_shared_pass_is_a_pass_an_adjoint`.
- `steps/tests/device/qd_nevpt2_term_p_device.rs`: `term_p_is_the_second_difference_of_the_eigenvalue_less_e_at_fixed_w`; representatives `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `steps/tests/device/qd_nevpt2_uniform_hessian_device.rs`: `the_uniform_states_hessians_match_the_differences_at_equal_weights`, `the_uniform_states_hessians_match_the_differences_at_dynamic_weights`, `the_uniform_doublets_hessians_match_the_differences`; representatives `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `steps/tests/device/qd_nevpt2_uniform_nac_device.rs`: `the_uniform_coupling_is_the_differences_and_folds_to_its_pieces`; representatives `the_water_cation_couples_as_the_reference`, `h8_ring_sc_folded_coupling_is_the_pieces_total`.
- `steps/tests/device/qd_nevpt2_write_lambda_device.rs`: `a_step_without_lambda_carries_as_a_full_write_water`, `a_step_without_lambda_carries_as_a_full_write_skew_water`; representatives `a_step_without_lambda_carries_as_a_full_write_shared_water`.
- `steps/tests/device/rasscf_device.rs`: `the_rasscf_reaches_the_references_roots_and_restarts_from_its_files`; representatives `the_rasscf_from_the_references_minimum_holds_its_roots_and_restarts_from_its_files`.
- `steps/tests/device/recorded_device.rs`: `benzenes_and_ethylenes_energies_match_the_old_paths`; representatives `waters_energy_matches_the_old_paths`.
- `steps/tests/device/rohf_device.rs`: `fecl6_rohf_matches_pyscf`; representatives `the_water_cations_doublet_matches_pyscfs`.
- `steps/tests/device/rohf_unwritten_device.rs`: `the_water_cation_writing_nothing_matches_pyscfs`; representatives `the_water_cations_doublet_matches_pyscfs`.
- `steps/tests/device/runs_device.rs`: `the_skew_zinc_hydride_in_cc_pvtz_holds`, `a_planted_stale_fixture_is_found`, `a_planted_stale_ccsd_is_found`, `a_planted_stale_casscf_is_found`, `h2nb_with_its_sa2_casscf_holds`, `the_weighted_skew_formaldehyde_holds`, `the_iron_chloride_trianion_holds`; representatives `the_skew_water_in_cc_pvdz_holds`, `water_in_cc_pvdz_holds`, `formaldehyde_with_its_sa2_casscf_holds`, `the_h8_ring_with_its_sa3_casscf_holds`.
- `steps/tests/device/scf_files_device.rs`: `the_water_cations_loaded_scf_holds_its_fock_matrix`; representatives `waters_loaded_scf_gives_the_same_gradient`.
- `steps/tests/device/schwarz_device.rs`: `the_default_threshold_keeps_benzenes_energy`; representatives `the_screen_zeroes_only_columns_under_the_threshold_on_benzene`.
- `steps/tests/host/steps_host.rs`: `gly10s_host_steps_pass_the_allocation_record`; representatives `benzenes_host_steps_pass_the_allocation_record`.
- `steps/tests/leak_device.rs`: `a_repeated_gradient_and_hessian_leak_nothing`, `a_repeated_casscf_and_nevpt2_gradient_leak_nothing`, `a_repeated_ccsd_gradient_leaks_nothing`; representatives `a_repeated_chain_gives_back_its_budget_and_holds_its_memory_flat`.
- `steps/tests/nevpt2_dw_cubic/nevpt2_cubic_device.rs`: `the_sc_cubic_at_the_harness_point_is_its_directional_total`, `a_class_kept_under_1e_10_is_refused_in_a_cubics_run`, `a_schur_lift_within_a_millibohr_is_refused_in_a_cubics_run`; representatives `one_roots_sc_and_pc_cubics_plan_their_steps_after_the_hessians`, `every_coordinate_that_populates_an_empty_perturber_is_named`, `a_class_kept_under_1e_10_is_refused_before_the_lagrangian`.
- `steps/tests/nevpt2_dw_cubic/nevpt2_dw_cubic_device.rs`: `the_dynamic_qd_cubic_example_is_its_directional_total`, `at_dynamic_weights_a_pc_qd_ket_kept_under_1e_10_is_refused_in_a_cubics_run`, `at_dynamic_weights_the_lifted_pc_qd_blocks_are_refused_in_a_cubics_run`; representatives `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`, `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `steps/tests/nevpt2_dw_cubic_control/nevpt2_dw_cubic_control_device.rs`: `without_the_corrections_the_dynamic_cubic_is_the_fixed_weight_one`, `the_identity_holds_between_points_converged_decades_apart`; representatives `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`, `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `steps/tests/nevpt2_dw_cubic_pc/nevpt2_dw_cubic_pc_device.rs`: `the_dynamic_pc_qd_cubic_example_is_its_directional_total`; representatives `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`, `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `steps/tests/nevpt2_dw_cubic/nevpt2_pc_cubic_device.rs`: `the_pc_cubic_at_the_harness_point_is_its_directional_total`; representatives `one_roots_sc_and_pc_cubics_plan_their_steps_after_the_hessians`.
- `steps/tests/nevpt2_open_shell_cubic/nevpt2_open_shell_cubic_device.rs`: `the_doublets_sc_cubic_is_its_directional_total`, `the_doublets_pc_cubic_is_its_directional_total`, `the_doublets_sc_qd_states_cubic_is_its_directional_total`; representatives `one_roots_sc_and_pc_cubics_plan_their_steps_after_the_hessians`.
- `steps/tests/qd_nevpt2_cubic/qd_nevpt2_cubic_device.rs`: `the_qd_cubic_example_is_its_directional_total`, `the_equal_weight_qd_cubic_example_is_its_directional_total`, `a_pc_qd_ket_kept_under_1e_10_is_refused_in_a_cubics_run`, `the_lifted_pc_qd_blocks_of_h2nb_are_refused_in_a_cubics_run`; representatives `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`, `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `steps/tests/qd_nevpt2_cubic_pc/qd_nevpt2_cubic_pc_device.rs`: `the_pc_qd_cubic_example_is_its_directional_total`; representatives `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`, `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `steps/tests/qd_nevpt2_cubic_pc_equal/qd_nevpt2_cubic_pc_equal_device.rs`: `the_equal_weight_pc_qd_cubic_example_is_its_directional_total`; representatives `the_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`, `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`.
- `steps/tests/stability/stability_device.rs`: `gly10s_check_converges_at_the_defaults`, `the_stability_files_round_trip`; representatives `waters_lowest_eigenvalues_match_pyscf`.

libtest has no skipped state, so a returned case counts as passed; the
gate's line, not the count, is what says it did not run.

**The bar is read from the record** (#2293). A case's family's
representative is marked by this list, nowhere else: a name after a
line's `representatives`. Every other cargo case the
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
not used for this: tier 4's device run is `--ignored`, so it would run
every slow case beside the device ones.

**A test binary has a budget too: 150 s of its gate-set cases** (#3897;
`BINARY_BUDGET` in `devtools/metrics.py`), half the push gate's 300 s
("Gates"), so a crate cannot grow past the gate one case under the bar
at a time. A binary's share is the sum of the seconds the same record
gives its gate-set cases, its families' representatives among them
(the gates run them) and the cases this checkout no longer defines
not.

**The budget is of one-thread seconds.** The host run times a case
beside its neighbours, on libtest's threads, where the same work reads
several times as long, so its sum clears a binary and never condemns
one: when a tier 4 binary's gate-set cases sum over the budget, its host
cases run once more on one thread, the slow ones returning at once, with
no card held (`retime_host` in `devtools/testpy/slow_cases.py`), said on
a `tier 4 re-time` line, and the push's warning and the night's record
take those seconds in place of the host run's. A case the re-time gives
no time keeps the host run's. The host run's wall time is not the measure: it
falls with the cores of the machine, and a binary could grow many times
over before it reached the budget.

**A method crate's test binary has 200 s** (#3911;
`METHOD_BINARY_BUDGET`, by package name: `fb-scf`, `fb-mp2`, `fb-cc`,
`fb-mcscf`, `fb-mrpt` and `fb-ci`, the crates a step's test may not call, the
integrals they wrap aside, `METHOD_CRATES` in `doc_check/tests/step_tests.rs`).
Numerics against a reference live in the crate that computes them
([`step.md`](step.md), "What the steps crate tests"), so its
device binary carries the method's checks. 200 s is two-thirds of the
push gate's 300 s, leaving 100 s for the share of `fb-steps` a
method-crate push runs beside it once #3898 cuts that share to the files
that drive the crate's steps ([a record](measured/testing.md), "The method
binaries' budget"). Every other binary keeps 150 s.

`devtools/test.py slow-cases` names each binary over its budget
with its sum, its budget and its five slowest gate-set cases, greatest sum first,
and exits 1 when there is one; the night prints the same after the
cases over the bar, and **a binary over its budget fails the night**.
It is cut by moving cases behind `fast_tests`, as above, or by making
them faster; the times are the nightly's, so its debug build is what
the budget measures, not the push gate's clock. The night's line for a
case over the bar names the two nightly commits it came between, `came
in <before>..<first>`, from the first record of its host and leg that
has it.

**The push gate fails a new case past twice its bar.** Its run is timed
case by case (`case_runner.py`), and a gate-set case over `PUSH_FACTOR`
(2) times its bar, 3 s, or 10 s for a family's representative (twice
`REPRESENTATIVE_CAP`, 5 s), is new when the host's newest nightly
record, of the push's leg or the CUDA leg's, does not time it or timed
it under the bar. The same factor holds on both cards, the gfx1200's
slower clock inside it. Only a case the push adds can fail it:
its function's name is on an added line of the diff of the push's
commits not on origin/main (`origin/main...` the pushed head, fetched
first, the range tier 4 is selected over: "Gates"), or its
module's file is an added one. Each such
case runs once more alone, still under the card's lock, and fails the
push, `slow case FAILED`, only if it is over again; one under on its
re-time is named and passes. A new case the range does not add (merged
since the night) is a `WARNING slow case not this push's` line, never
a failure, and with no range readable none is the push's. A
failed push stores no pass, and its `tier4` status says `N new slow
case(s)`. An old case over the bar is the nightly's, as is a case of a
binary that record did not run; with no record readable, a line says
that no case is judged new. A binary over its budget in the push's own
times, its host cases re-timed, is a `WARNING` line and `N binary(ies)
over budget` on the status, never a failure, like the 300 s. The nightly
keeps the strict bar, so a case between the bar and twice it is still its
catch.

## Heavy cases

**A heavy case runs in the weekly, not every night.** It is a slow case
that reads a second switch, `FREE_BREAKFAST_HEAVY_TESTS`, through
`fb_core::testing::heavy_tests()` (on when set, non-empty and not starting
with `0`, as `fast_tests()` reads its own), and begins
`if fast_tests() || !heavy_tests() { return; }`. So it returns at once
under every gate, as a slow case does, and in any `cargo test` that does
not set the switch: the nightly's cargo half clears it, whatever the
caller's shell exported, and says `heavy cases skipped` on its `slow cases
run` line. What runs it is the weekly's heavy leg ("The weekly run"),
`test.py coverage` ("Coverage"; the weekly's coverage leg, or by hand), each of which sets the switch and says
`heavy cases run`, and `FREE_BREAKFAST_HEAVY_TESTS=1 cargo test` by hand:
no night runs a heavy case, and a week runs each twice, timed in the
heavy leg and instrumented in the coverage leg.

**The bar is 300 s**, the push gate's whole budget ("Gates"): a device
case that a nightly record times over it on the 3080, outside its
family's nightly representative, is heavy, and carries the reason in its
doc comment. A case is made smaller first; the list holds what stays over
the bar.

A heavy case calls `fast_tests()`, so it stays on "Slow cases"' list, and
the slow-case check and the binary budget leave it out of the gate set in
whatever record they read. The weekly's heavy leg runs the cases this
list names and no other, by name, and fails on a listed case that no
test binary ran. To make a case heavy, write the guard above as its first
statement and add its name to its file's line below. The list names every
case that calls `heavy_tests()` and nothing else, one line a file, which
`fb-doc-check`'s `doc_lists.rs` holds both ways; it ends the section:

- `mrpt/gpu/tests/device/nevpt2_cubic_qd_response_device.rs`: `the_qd_response_meets_the_committed_responses_and_the_energies_at_equal_weights_pc`.
- `steps/tests/device/examples.rs`: `casscf_dw_cubic_example`, `nevpt2_cubic_example`.
- `steps/tests/device/qd_nevpt2_carried_start_device.rs`: `a_carried_start_is_the_cold_steps_in_fewer_products_decapentaene`, `a_carried_start_is_the_cold_steps_in_fewer_products_decapentaene_pc`.
- `steps/tests/device/qd_nevpt2_extrapolated_start_device.rs`: `an_extrapolated_start_is_the_carried_steps_in_no_more_products_decapentaene`.
- `steps/tests/device/qd_nevpt2_gamma_stores_resident_device.rs`: `gamma_stores_resident_give_the_host_steps_decapentaene`.
- `steps/tests/device/qd_nevpt2_lambda_resident_device.rs`: `lambda_resident_gives_the_host_steps_decapentaene`.
- `steps/tests/device/qd_nevpt2_roots_sum_device.rs`: `decapentaenes_two_states_and_coupling_are_the_joint_runs`.
- `steps/tests/nevpt2_dw_cubic/nevpt2_pc_cubic_device.rs`: `the_pc_cubic_at_the_harness_point_is_its_directional_total`.
- `steps/tests/nevpt2_dw_cubic_control/nevpt2_dw_cubic_control_device.rs`: `without_the_corrections_the_dynamic_cubic_is_the_fixed_weight_one`.
- `steps/tests/nevpt2_open_shell_cubic/nevpt2_open_shell_cubic_device.rs`: `the_doublets_pc_cubic_is_its_directional_total`.
- `steps/tests/stability/stability_device.rs`: `gly10s_check_converges_at_the_defaults`.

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
  Adding a dependency touches one `Cargo.toml`, and moves in `Cargo.lock`
  the packages the rule below reads. The tree is that workspace, its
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
- **A file outside every crate that only some crates read is given to
  them from the tree, never by a list.** Three such files select less than
  every crate (`devtools/testpy/selection.py`):
  - `tests/data/` selects the members whose sources reach it: a `.rs` or
    `.toml` under the member that spells a path which resolves, through
    `..` from the member's directory, the file's or the member's own
    `tests/data/`, to the workspace root or into its `tests/data/`, or
    that names a `tests/data` path the member holds no file of. A member
    is selected alone where every such spelling is test-only (under its
    `tests/`, `benches/` or `examples/`, a doc example, a `#[cfg(test)]`
    module); one in its library selects its reverse dependents too, which
    read the data through it. The whole directory selects alike, since a
    test builds a file's name as often as it spells it. A second reading
    of the tree, by file name, fails a member that names a shared file it
    is not selected by (`tests/pytest/test_push_selection.py`).
  - `Cargo.lock` selects the members whose resolved tree, `cargo tree -e
    normal,dev,build`'s as `cargo metadata` gives it, holds a package the
    change moved: an entry of the new lock the old one does not hold as it
    is, the old one read at the range's base. A package of every member's
    tree still selects every member, and so does a change that cannot be
    told package by package: the lock's own `version`, a lock with no base
    to compare, a package the checkout's graph does not hold. The store's
    key holds, per crate, the entries of its tree in place of the file.
  - `clippy.toml` changes no test binary, so it selects no crate that
    links: its gate is CI's `cargo-lint`, and `fb-doc-check`, whose tests
    read its lists, is the one member it selects.

  The workspace `Cargo.toml`, `.cargo/`, the CMake project, the shared
  build scripts and `device_headers/`, `data/` and `vendor/contracts/`
  select every crate.
- **Representatives are the fallback, not the gate.** Where selection cannot
  place a change (a tool, a shared fixture, the kernel libraries' CMake
  project), the run is every crate's representatives, as today. Selection runs more, never
  fewer, than its diff can have broken. The diff the push gate selects
  over is the pushed head's commits not on `origin/main` ("Gates", the
  range rule): a rebase's force-push selects the branch's own crates and
  their reverse dependents, not the crates `main` changed meanwhile.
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
  week ("Coverage", below), and held to 95 % at least, with a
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

A whole round is some three hours and twenty minutes of eight threads, so it
fits the weekly beside memcheck ([a record](measured/testing.md), "The
mutant rounds"). The round's per-crate wall time is on the weekly's log.



### Coverage

**Today (#2295):** `devtools/test.py coverage`, which the weekly runs as
its coverage leg ("The weekly run") and no night does (#7674): the run is
a second build and a second whole tier 4, instrumented, more hours than a
night has beside its own tier 4.

- **The number** is line coverage from `cargo-llvm-cov`, merged over tiers 1
  to 3 and tier 4 on CUDA, over every workspace member's `src/`, overall and
  per crate. It runs on the stable toolchain the gates build with (the
  image's `RUST_VERSION`, which carries `cargo-llvm-cov`), never the pinned
  nightly, so it describes the compiler that builds the release.
- **How it runs:** the gates' two test commands, instrumented: `cargo test
  --locked --no-fail-fast`, under `cargo llvm-cov show-env`'s environment in
  continuous mode (below), over the link-free crates, then over every crate
  that links on the card, under its lock, with one test thread and the
  device cases included (`--include-ignored`, one run). In debug, with
  `FREE_BREAKFAST_FAST_TESTS` cleared whatever the caller's shell exported,
  so the slow cases run as the nightly's cargo half runs them, and
  `FREE_BREAKFAST_HEAVY_TESTS` set, so the heavy ones ("Heavy cases") run as
  the weekly's heavy leg runs them; a `slow cases run, heavy cases run`
  line says so (#4451). The number is what the tree's tests
  reach, the gate's and the night's together, not what one PR's gate runs:
  the push gate's budget ("Slow cases") puts a case past about 1.5 s behind
  `fast_tests()`, and the trims that held it there moved some 110 device
  cases to the nightly, whose lines a fast-only run counted as missed (94.8
  % over every crate, [a record](measured/testing.md), "Coverage"). A line a
  slow case alone reaches is tested every CUDA night, so it counts; adding
  fast cases to the push gate to reach it would spend the budget the trims
  bought back. Both build in
  `target/coverage-<backend>`, the instrumented builds' own, so neither
  gate's cache is touched. `--no-fail-fast` runs every binary to its end, so
  a failing case still leaves every crate measured; it fails the run. One
  `cargo llvm-cov report` then merges the two runs' profiles into one LCOV
  report, `<log>.coverage/llvm-cov.lcov`, beside the run's log
  (`coverage-<stamp>-<rev>-<preset>.log` under `SLOW_TIER_REPORTS`, or the
  week's), and the run rewrites it, with the lines below left out, as
  `<log>.coverage/coverage.lcov`, which the table is read from.
- **The README's badge** is the last week's total, and links to the
  week's report on the Pages site, at
  `https://whatdiraciscooking.github.io/FreeBreakfast/coverage/`. Once its
  record is written, the weekly's leg renders the report from `coverage.lcov`
  (`metrics.py`'s `coverage_pages`, into `<log>.coverage/html/`): an
  index per crate, lowest first (a bar against the crate's floor, red
  when short of it, covered over lines, the percentage and the floor)
  under the run's commit and date and the total as a ring, a page per
  crate listing its files the same way, and a page per file with each
  counted line marked hit or missed and its count. Every page is dark by
  default, with a toggle to light that the browser remembers. It is read from the same report as the table, so its
  numbers are the record's, and a crate whose files sum to anything else
  is refused. The leg then force-pushes `publish_badge`: one
  parentless commit holding `coverage.json`, a shields.io endpoint badge
  (the percentage, coloured green from 95%, yellow from 80%, else red),
  and the report under `coverage/`, to the orphan branch `badges` on
  `origin`, which shields.io reads through raw.githubusercontent.com. Each
  week's replaces the last, so the branch stays one commit. Last, it
  dispatches `.github/workflows/docs.yml` (`gh workflow run`), which
  copies the branch's `coverage/` into the site's `/coverage/` and links
  it from the API index; the runner builds nothing of it. All of it is
  cosmetic: a page that cannot be rendered (the badge goes without it), a
  push or a dispatch that fails is a log line, and the week goes on. A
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
  and LLVM's runtime writes a profile only at a clean exit, so the lines the
  child reached (each `check_or_abort` branch) counted as missed. The run
  reads `cargo llvm-cov show-env`'s environment and sets LLVM's continuous
  mode in it: `%c` in `LLVM_PROFILE_FILE`, which has every process map its
  counters onto its profile as it runs, and
  `-Cllvm-args=-runtime-counter-relocation`, which Linux needs for it,
  appended to the flags cargo-llvm-cov's wrapper gives the workspace's
  crates alone, so the dependencies' builds are left as they were.
  cargo-llvm-cov 0.9.2 has no flag for either, so the run drives `cargo
  test` itself under that environment, and a `show-env` it cannot set them
  on is a run that could not run (exit 2). The line is counted, not left
  out: an exclusion is for a line no test can reach. Measured:
  [a record](measured/testing.md), "Coverage".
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
- **The record:** the week's table is one JSON line on the `metrics`
  branch, in `coverage/YYYY-MM.jsonl`, through the same worktree and lock
  as the runs' ("Metrics", below), written whenever the run left a
  report, a failing case or a number under 95 % in it or not. The week's
  summary line carries `coverage=NN.N%`, `coverage-floor=` and the
  record's `coverage-metrics=` commit: `coverage=none` is a leg whose run
  wrote no report (one that could not run, or that its deadline cut),
  which records and publishes nothing; `coverage-floor=FAIL(N)` is N
  numbers under 95 % (or with no floor), and ` warn(M)` after `pass` or
  `FAIL(N)` is M numbers 0.1 % or more under their floors; a week with
  warnings alone passes and files nothing.
- **The floor (#2301):** `devtools/coverage_floor.toml` holds each
  crate's line-coverage floor and the total's, a percentage with one
  decimal: its high-water mark. The run's table is held to it (#4147): a
  crate or the total under 95 % (`LEAST_FLOOR`, below), a measured crate
  with no floor, or a floor with no crate fails the run (the weekly's
  leg, so the week, and its issue lists each, as `UNDER` lines of the
  log); a crate or the total 0.1 % or more under its floor and not under
  95 % is a warning, a `WARNING` line of the log and the ` warn(N)` of
  the summary line's `coverage-floor=`, which fails nothing and files
  nothing; and every floor the run is 0.1 % or more above is printed as
  a `raise` line, failing nothing. A run that fails only on its
  floors stays red until a PR raises the tests or lowers the floors, so
  its red carries no signal; a warning keeps a fall visible without
  it. The mark is the committed floor, never the run before: a
  run-to-run comparison misses a slow drift and fires on a run a
  few cases skipped. The comparisons are exact: under 95 % is covered ×
  1000 under 950 × lines, and under the mark is covered × 1000 at or
  under (the floor's tenths − 1) × lines. A by-hand `--crate` run is held to none. The push gate does not run
  it: an instrumented tier 4 does not fit its five minutes.
  - **Set from a run, rounded down:** a floor is a run's number rounded
    down to 0.1 % (`covered * 1000 // lines / 10`), so the run it was read
    from, and an unchanged tree's rerun, cannot fail it. The runs
    the floors were set from: [a record](measured/testing.md), "Coverage".
  - **Only up:** a PR that raises a crate's number raises its floor in the
    same PR, to the number its `test.py coverage` run prints (the review
    holds that; the weekly's `raise` lines say what a floor can rise to).
    A floor lowered needs a `reason` on its entry, new with that change:
    `tests/pytest/test_coverage_floor.py` compares the file with its last
    version (the branch's base on `origin/main`, or on main the version
    before the last commit that changed it) and fails a lowering without
    one, in CI's `test` job, whose checkout carries the history
    (`fetch-depth: 0`) for it, and in the nightly's. A checkout that holds
    no last version (a shallow clone) skips it, saying so.
  - **Every member, nothing else:** the same test fails a workspace
    member with no entry, or an entry no member has, at the PR; the
    weekly fails them too. A new crate's PR adds its floor, from its
    own `test.py coverage` run.
  - **95 % at least (#2308):** no floor, a crate's or the total's, may be
    under 95.0 (`devtools/test.py`'s `LEAST_FLOOR`). Reading the file
    refuses one under it, so CI's `test` job
    (`tests/pytest/test_coverage_floor.py`) fails it at the PR and the
    weekly's floor check fails the week; a new crate's entry is born
    at 95 or more. It is also the only number a week fails under: a
    crate or the total measured under 95.0 fails the week whatever its
    floor. A crate with no line to count (`fb-device-check`,
    whose library target is empty: its checks are its tests) is held to
    no number, so its entry is `exempt`, a non-empty reason and nothing
    else, in place of a floor below the least; the total cannot be. The
    weekly fails an exempt crate the moment it has a line, naming it,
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
   no gate takes a difference. It runs under `cargo test --profile fd`,
   the workspace's `fd` profile, release's code with `debug-assertions`
   on, so a case that breaks a callee's `#[debug_requires]` panics before
   its reference is written (#5864); its harness's `fd::writing` refuses
   the variable in a build without them, `--release` among them.
   It costs little: on a GH200, each generator timed alone under the
   card lock against the same harness built `--release`, `hessian_device`
   took 0.40 s against 0.43 s and `nevpt2_cubic_qd_unequal_couplings_device`
   106 s against 92 s, so the NEVPT2 cubic sets below, about 4198 s in
   release, take about 4800 s under it (× 1.15).
2. **A committed reference** it writes beside the crate that reads it,
   `tests/data/<test>_fd.json`, with its provenance: the command that
   wrote it, the card and the revision, and what it was taken at (the
   step, the seeds of the data and of the directions). The card is GPU 0
   as the runtime names it (`fb_core_gpu::device::name`), the card the
   run used whatever vendor tools the host has, and `host` for a host
   crate's; no source names it by a vendor's tool (#3982). A Python
   generator that runs the `fbf` binary (`*/tests/data/*.py`,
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
   Where the point is so ill-conditioned that another card's rounding of
   the inputs moves the value past the bar of its own arithmetic, the bar
   adds that move's bound, from the value's derivative computed at the
   point (`fd::conditioned`, #7189), never from a move observed, and a
   control in the case holds that a changed input is still caught.

A second analytic path that is run only as a reference, the same terms
summed in other plans, is committed the same way: its generator writes it
under `FB_WRITE_FD_REFERENCES=1`, the cases that compared with it read
it, and one case computes it afresh and holds it to the committed copy at
the bar of its arithmetic, which is its guard. Where two solves of its
point differ by more than the cases' bars, the solved point is committed
beside it and both sides take that one, so no bar has to hold a solver's
tolerance. The NEVPT2 cubic's one-root assembly is one
(`mrpt/gpu/tests/common/nevpt2_cubic/assembly/stored.rs`), guarded by
`nevpt2_cubic_assembly_device.rs`.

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
`fbf` binary, as `tools/emit/rhf_cubic_reference.py` differences
the DF-RHF Hessian for the cubic (#2796): its references sit in the reading
crate's `tests/data/` with their provenance and a bound in their json, the
test that reads them compares against them as point 3 says, and a guard
test hashes the script's inputs against the reference's
(`steps/tests/host/cubic_reference_guard.rs`), and as
`tools/emit/dw_qd_nevpt2_derivative_reference.py` differences the
QD-NEVPT2 energy for `fb-mcscf`'s gradient tests, the frozen-core case's
by `--case frozen_core` (#3794), the test's guard each state's energy at
R0 against the reference's; the CASSCF cubic's by
`tools/emit/casscf_cubic_reference.py`, 54 s (#4729); the NEVPT2
cubic's one-root SC and PC, a QD state's at equal, unequal and dynamic
weights, and a doublet's by `tools/emit/nevpt2_cubic_reference.py`,
1511 s (#5202, #5209, #5224). Where
it is of a function, a
manager call or a step a test runs in-process, the generator is the Rust
case above.
The NEVPT2 cubic harness's sets (`mrpt/gpu/tests/common/nevpt2_cubic/`)
are such cases, each generator's time on a GH200: `point` 4.3 s, `zc`
25 s, `b` 27 s, `straight` 5.0 s, `responses` under 6 s, `b_shares` 27 s,
`multiplier` 25 s, `skeleton` 1003 s, `third` 33 s, `third_nr` 35 s, `third_nr_own` 33 s and `total` 53 s,
at the doublet `doublet_point` 3.1 s, `doublet_zc` 23 s, `doublet_b`
27 s, `doublet_straight` 4.2 s, `doublet_b_shares` 27 s,
`doublet_responses` 4.5 s, `doublet_skeleton` 83 s, `doublet_third` 31 s, `doublet_multiplier` 22 s and `doublet_total` 48 s, and at the QD point `qd_unequal_point` 5.5 s, `qd_unequal_lx` 5.6 s, `qd_unequal_b` 195 s, `qd_unequal_zc` 126 s, `qd_unequal_skeleton` 81 s, `qd_unequal_straight` 42 s, `qd_unequal_b_shares` 164 s, `qd_unequal_responses` 6.6 s, `qd_unequal_third` 153 s, `qd_unequal_multiplier` 28 s, `qd_unequal_couplings` 102 s, `qd_unequal_invariant_n` 24 s and `qd_unequal_total` 214 s, and at equal weights `qd_equal_point` 5.0 s, `qd_equal_zc` 128 s, `qd_equal_b` 202 s, `qd_equal_straight` 29 s, `qd_equal_couplings` 78 s, `qd_equal_b_shares` 169 s, `qd_equal_responses` 16 s, `qd_equal_skeleton` 80 s, `qd_equal_third` 196 s on an RTX 3080, `qd_equal_multiplier` 28 s, `qd_equal_multiplier_term` 44 s and `qd_equal_total` 221 s, and at dynamic weights `qd_dynamic_point` 5.1 s, `qd_dynamic_zc` 129 s, `qd_dynamic_b` 198 s, `qd_dynamic_scalars` 79 s, `qd_dynamic_couplings` 120 s, `qd_dynamic_skeleton` 83 s, `qd_dynamic_straight` 43 s, `qd_dynamic_b_shares` 173 s, `qd_dynamic_responses` 11 s, `qd_dynamic_third` 161 s, `qd_dynamic_multiplier` 28 s and `qd_dynamic_total` 223 s, their row (e, e, v) (`appends_the_row`) 88 s of the couplings' and 64 s of the total's more on an RTX 3080, and at the SA-3 of doublets `qd_doublet_point` 3.0 s, `qd_doublet_zc` 18 s, `qd_doublet_b` 37 s, `qd_doublet_skeleton` 40 s, `qd_doublet_straight` 16 s, `qd_doublet_b_shares` 33 s, `qd_doublet_responses` 4.9 s, `qd_doublet_couplings` 13 s, `qd_doublet_third` 35 s, `qd_doublet_multiplier` 17 s and `qd_doublet_total` 84 s, about 5601 s in all. Five differences are still taken each run, by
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
sees it, and a landed row that quotes them, such as `docs/measured/gradient.md`'s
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
| `core/gpu/tests/budget_properties.rs::a_plan_keeps_its_counters_and_its_caps` | a dry ledger over one to three gpus and their caps, each of up to eight steps making up to six `mem_budget` calls of every kind, then finish over a random DAG | each charge's and finish's postconditions (every counter its rows' sum and what the node added, an accepted plan within every cap), the remainder claim's invariant, the packer's postconditions |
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
checkout is `WEEKLY_WORKTREE` (`devtools/config.sh`), not the
nightly's, so a week that overlaps a night never resets the tree under it;
the card lock is the gates', so the two runs take the card in turn.

1. **The heavy leg**, the card taken first. The cases "Heavy cases" lists
   and no other, selected by name (libtest filters) over the test binaries
   of every tier-4 crate, built before the card is taken as the memcheck
   leg builds them, with `FREE_BREAKFAST_HEAVY_TESTS=1` and
   `FREE_BREAKFAST_FAST_TESTS` cleared, one test thread, `--no-fail-fast`,
   each binary under `devtools/case_runner.py`, which times its cases. Each
   listed case is a `heavy <seconds>s <binary>: <case>` line on the log. A
   listed case that failed, or that no test binary ran, is named and fails
   the leg, and so does a card with no device: a case that did not run is
   never a pass. A name is a filter, so a case whose path holds a listed
   name runs beside it and is counted.
2. **Build** the CMake project (`build-cuda`) and the test binaries,
   before the card is taken.
3. **The self-check, under the card lock.** `fb-recipes`'
   `tests/planted_oob.rs` casts 64 floats into an allocation one double
   short. Only its `planted-oob` feature builds it, and no gate passes
   that feature, so no gate selects it. It runs under the same runner as
   the leg, and the leg is refused unless memcheck counts errors, the case
   itself passes, and the run exits non-zero: the proof that the runner
   wraps the binary and that `--error-exitcode=1` is not ignored.
4. **The memcheck leg**: the test binaries (libraries', binaries' and
   `tests/` targets') of every tier-4 crate, `fb-steps` included, under
   `CARGO_TARGET_<triple>_RUNNER` set to `compute-sanitizer --tool memcheck
   --error-exitcode=1 --require-cuda-init=no --print-limit 100
   --force-synchronization-limit 1024`, device cases included, one test
   thread, `--no-fail-fast`, with `FREE_BREAKFAST_FAST_TESTS` set so the
   slow cases return at once. `--require-cuda-init=no` because a binary that
   never calls the runtime (one that reads cargo's graph) is otherwise an
   error. `--force-synchronization-limit 1024` because memcheck holds each
   launch's record, in host and device memory, until its stream
   synchronizes, and a step queues its whole pipeline on its stream:
   unbounded, one `fb-mcscf` case took the card past 9 GiB and memcheck
   tracked none of the binary's launches from then on (#3943;
   [a record](measured/testing.md), "The weekly's legs"). It is a bound, not
   a tuning: a sync costs a queued pipeline its overlap with the host, never
   a result. Then the same crates' doc-tests, under the same runner (cargo
   hands rustdoc its runner, and rustdoc runs the merged doc-test binary
   under it), with `RUSTDOC_DOCTEST_BIN_PATH` set to `/proc/self/exe`:
   rustdoc sets that variable only for a merged binary it runs itself, and
   without it the binary runs every doc-test in one process, where a panic
   in one takes the rest (the nightly's `devtools/case_runner.py` sets it
   for the same reason); with it the binary runs each doc-test as a child of
   its own, which memcheck follows. A binary whose `ERROR SUMMARY` counts
   any error is named. The summary counts the sanitizer's own failures with
   the memory errors: an `Internal Sanitizer Error` is a launch it did not
   track (#3943: out of its own memory, it tracked none of a binary's
   launches past one case), so the cases after it ran unchecked. The leg
   counts them apart, per binary, from the memory errors (the summary's
   count less the internal ones, each of which is printed whatever
   `--print-limit` says), and fails on any with a `memcheck FAILED: lost
   coverage: <binary>: N launch(es) memcheck did not track` line: lost
   coverage is no pass, and no error in the tree's code either.
5. **Every tier-4 case it did not wrap is listed**, with why: the
   `tier5_` cases (one card), and each case of a crate in
   `MEMCHECK_LEFT_OUT` or filtered by `MEMCHECK_SKIPS`, both empty
   today.
6. **The ASan leg**, the card taken again in turn. The CMake project is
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
7. **The coverage leg**, the card's last turn: `test.py coverage`'s run
   over every crate ("Coverage", under "Redundancy"), every case
   unskipped and the heavy ones with them, its tier 4 under the card's
   lock, its table held to the committed floors
   (`devtools/coverage_floor.toml`) and appended to `metrics` as a
   `coverage` record, its report and badge pushed. Its failure, a number
   under 95 %, or a record not written, fails the week, and each number
   under 95 % is a case of the week's issue; a number under its floor, the
   crate's high-water mark, is a warning in the log and on the summary
   line, and fails nothing. It is the last of the card's legs and before
   the four that need none, so the card is free for the gates once it
   ends.
8. **The property leg**, with no card: each property test file
   (`PROPERTY_TESTS`, every file on the runner, "Fuzzing" above) by
   `cargo test --no-fail-fast` in a debug build, so the contracts that are
   their oracle are on, at `PROPTEST_CASES=100000` from the runner's
   fixed seed, so a failure's printed command reproduces it. `fb-core-gpu`
   links, so its file runs against the memcheck leg's `build-cuda` and
   `target/cuda`, though its properties need no device. Each failing
   property is named and fails the leg.
9. **The Miri leg**, with the card free again: `cargo +$FB_RUST_NIGHTLY miri
   test` (the toolchain the image names, else `docker/Dockerfile.base`'s
   `ARG RUST_NIGHTLY`) over the libraries', binaries' and `tests/` targets'
   test binaries of every link-free crate with a root that does not forbid
   `unsafe_code` ("Sanitizers", above; `fb-core` today), in `target/miri`,
   with `MIRIFLAGS=-Zmiri-disable-isolation -Zmiri-deterministic-floats`
   (the cases write files and read the clock and the environment; Miri's
   default noise on transcendental functions fails a case that pins a result
   exactly, which is no undefined behaviour), `PROPTEST_CASES=16` and
   `FREE_BREAKFAST_FAST_TESTS`. First its self-check: `fb-core`'s
   `tests/planted_ub.rs` reads a byte of a vector's capacity that was never
   written, built only by the `planted-ub` feature, which no gate passes;
   the leg is refused unless Miri reports it as undefined behaviour and the
   run exits non-zero. Then the host-only cases of the crates that link
   which `MIRI_LINKED` names, where they are: `fb-core-gpu`'s `budget::`
   unit cases and its `tests/budget_properties.rs`, on the plain heap or
   dry, built with `FB_RUST_DOC_ONLY=1`, which links nothing, since Miri
   never links and stops only at a foreign call (#2448). The budget's one
   call Miri cannot make, `madvise` in `release_pages`, is a write of the
   zeros it leaves under `cfg(miri)`, and its huge-page advice is none
   there. The budget's cases ignored under Miri
   ([a record](measured/testing.md), "The weekly's legs") are those over 60 s
   interpreted and one that forgets a tenant on purpose, a leak Miri
   reports at exit; a 64 KiB slab's case reaches `release_pages`'s arm in
   their stead. Miri stops a test binary at its first finding (undefined
   behaviour, an operation it cannot do, a leak at exit), so each finding
   names its binary and fails the leg; the cases after it in that binary do
   not run. Every case the leg did not run is listed with its reason: a case
   Miri cannot run carries `#[cfg_attr(miri, ignore = "miri: …")]` with why
   (a case that re-runs its own binary as a child, which Miri cannot spawn,
   or one that reaches wwr), the doc-tests, each case of a crate left out,
   and each case of a crate that links that its selections do not reach.
10. **The generator leg**, with no card: pytest over every test module that
   reruns a PySCF generator, none answered from the store ("The generator
   reruns", above), as the nightly runs them, each pass stored. It is the
   one run that reruns every generator whatever is stored. A case that
   failed, or was skipped (a virtualenv without the `tools` group), and a
   module none of whose cases ran its generator, is named and fails the
   leg: a generator that did not run is never a pass.
11. **The mutant round**, with the card free again: `cargo mutants` over
   every link-free crate, each crate's kill matrix a `metrics` record
   ("The mutant round", under "Redundancy" below). A surviving mutant is
   measured, not failed; the leg fails when a crate's unmutated tree
   fails or a matrix cannot be recorded. A crate `cargo mutants` finds no
   mutant in (it lists none, tests nothing and writes no outcomes) is a
   `no mutants` line and no record, never a failure to record. Past the
   leg's deadline the crate under way is recorded as far as it got
   (`partial`), and the crates after it are named as not run, none started.
12. **The week's issue**, as the nightly's ("Failures open an issue",
   above), labelled `nightly` and titled `Weekly fails on origin/main`: a
   failure opens or comments on it, the next green week closes it. Each
   heavy case that failed or did not run, each
   binary with memcheck errors or lost coverage, each ASan or LSan report, each
   coverage number under 95 %, each failing
   property, each Miri finding, each generator that failed or did not run, and what each leg past its deadline was
   still running, is a failing case in its body.

**Each leg has a deadline** (#3912), `WEEKLY_DEADLINES`: the heavy leg 2 h,
memcheck 1 h, ASan 30 min, coverage 7 h, the properties 30 min, Miri 30 min, the generators 1 h 30 and the mutant round 6 h, 1.8
times each leg's measured time or more ([a record](measured/testing.md), "The
weekly's legs") with room for a cold build, memcheck's binaries the heavy leg's already (the heavy leg's is a bound on its list, which
grows only inside it), 19 h together, so a hung leg is
named. The coverage leg's 7 h is the most the week has for it, 1.26 times
the 20,000 s its run is reckoned at from the nightly's case times
([a record](measured/testing.md), "The weekly's legs"): four of its hours
are the week's own deadline raised from 15 h, and three came off the
memcheck leg, the ASan leg, the property leg and the mutant round. A deadline is the leg's commands' own
seconds, its builds, self-checks, runs and listings summed; a wait on the
card lock is no command and is not counted, so a week that waits out the
night's run is not charged for it. Each command runs in a process group of
its own, its output to the log as it comes; past the deadline the group is
killed, and the leg's line names what was still running: the test binary and
the case whose `test <name> ... ` line has no outcome yet (memcheck's and
ASan's runs take one test thread, and Miri reports one CPU, so libtest names
a case before it runs it), else the binary alone (the properties' threads),
else, in a build, between binaries or in the mutant round, the command and
its last line: `weekly: miri: past its deadline of 1800 s, killed; still
running <binary>: <case>`. No later command of the leg starts, the leg fails
with status 124 whatever it made of the kill, the summary line carries
`deadline=<leg>,…`, and the issue names what was running. The next leg runs
as usual. The checkout's git calls (the fetch, the checkout, the submodules'
update), shared with the nightly, are each held to 30 min (`GIT_DEADLINE`),
past which the run fails at its checkout and files its issue. The nightly's
#3900 protections, the generator reruns' turns and timeouts, pytest-timeout,
the pytest phase's deadline and `devtools/case_runner.py`, are its inner
half's ("The nightly", above): the weekly shares the outer half,
`test.py nightly`'s fetch and checkout, and its generator leg pytest's
turns and timeouts; for the rest its legs' deadlines are the counterpart.

**The week has a deadline of its own**, `WEEK_DEADLINE`, 19 h of wall time
from the inner half's start, a wait on the card counted. The legs'
deadlines do not bound the week: the wait is in none of them, and Sunday's
CUDA night holds the card when the week starts. The week's does, an hour
inside the service's 20-hour `TimeoutStartSec`, which is the room the
checkout before it and the summary line, the record and the issue after it
take; the backstop itself would stop the unit with nothing written, and
from the timer's Sunday 06:00 it ends at 02:00 on Monday, before that
morning's 02:30 CUDA night starts. Each
leg is held to the nearer of its own deadline and the week's. Past the
week's, a command is killed and named as at a leg's (`past the week's
deadline of 68400 s`), a leg waiting for the card is cut in its wait, the
only wait with an end, and each leg after it is not started; every such leg
fails with status 124, is on the summary line's `deadline=` and in the
issue with what it was doing, and the summary line, the coverage and mutant records
already written and the issue are the week's as of any other.

**A week that has not run is caught** (#3912: the timer was never
installed after #2291, and for ten days nothing said so). The staleness
check, `devtools/nightly_stale.py --gate weekly`, reads the newest timer
`test.py weekly` line of the primary checkout's `summary.log` as the
nightly's ("How to tell it ran", above): a FAIL, or a PASS older than
eight days (`WEEKLY_HOURS`, a week and a day's slack), is a warning, and
so is none at all on a box that runs the nightly, its timer installed or
a nightly line on record (which the container reads too), the weekly's
timer installed or not. A box that runs neither is a note, and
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
appends `test.py weekly PASS  rev=…  preset=default  mode=weekly  stamp=…  heavy=P/F/I  heavy-failed=N
memcheck=P/F/I  memcheck-errors=N  memcheck-lost=N  unwrapped=N  asan=P/F/I  asan-findings=N
asan-unrun=N  coverage=NN.N%  coverage-floor=pass  coverage-metrics=…  props=P/F/I  miri=P/F/I  miri-findings=N
miri-unrun=N  generators=P/F  generators-ran=N  mutants=C/M/T/U  metrics=…`
to `summary.log`, the `coverage…=` fields the coverage leg's ("Coverage"), `generators=` its cases passed and its failures, `generators-ran=` the cases that ran a generator, `mutants=` the round's caught, missed, timed-out and
unviable mutants over every crate and `metrics=` its last record's commit;
`deadline=<leg>,…`, before `metrics=`, names each leg its deadline or the
week's cut or kept from starting, and is left out when there is none.
Memcheck and ASan write no `metrics` record: a time under either is no timing.
Nor does the heavy leg: its cases' times are its log's. `--dry-run` prints
the plan. Installing the timer is the nightly's recipe ("Installing the
timer (host only)", above) with `weekly` for `nightly`; the service file
has the commands.

**Memcheck takes all of tier 4.** Memcheck instruments each kernel at its
first launch in a process, and every test binary is a process, so a binary
pays for every kernel family it touches. Timed
([a record](measured/testing.md), "The weekly's legs"), none of `fb-steps`'
binaries is near its cap or has a memcheck error, so the crate is wrapped
whole, and `MEMCHECK_LEFT_OUT` and `MEMCHECK_SKIPS` are empty; the whole leg
takes some 29 minutes on the card. The doc-tests cost seconds: they touch no
device ([`documentation.md`](documentation.md), "Code: rustdoc"), so
memcheck sees no CUDA call in them, and the run is the proof that a doc-test
which ever does is wrapped. The week is then about four hours and the
coverage leg's run: inside the
service's 20-hour `TimeoutStartSec` and done before Monday's 02:30 CUDA
night.

**ASan takes all of tier 4.** ASan instruments the host code at compile time
and costs about twice a plain run; it does not instrument kernels, so it
pays nothing per kernel family as memcheck does. The leg runs every tier-4
crate, `fb-steps` included, in some five minutes
([a record](measured/testing.md), "The weekly's legs"). So `ASAN_LEFT_OUT`
and `ASAN_SKIPS` are empty, and the leg leaves out only the doc-tests and
the `tier5_` cases.

**What Miri reaches.** The leg runs `fb-core`, the one link-free crate with
a root that does not forbid `unsafe_code` ("Sanitizers", above), and
`fb-core-gpu`'s budget's host-only cases (the leg before #3922:
[a record](measured/testing.md), "The weekly's legs"). The other link-free
crates forbid `unsafe_code` at every root, so their cases hold none of the
tree's `unsafe`: `fb-basis`, `fb-device-check`, `fb-doc-check`,
`fb-integrals-host` (and with it the Tree Borrows run that rayon's
crossbeam-epoch needed, #2471), `fb-io`, `fb-kernel-abi`, `fb-stamps` and
`fb-tools-stamps` are left out whole, every case of them listed. Its
deadline, 30 minutes, is about four times the leg's time (the same record).
Within the leg, the cases that re-run their own binary are ignored under
Miri. Of the tree's own `unsafe`, the leg reaches `fb_core::log`'s `gettid`,
through the cases that install the logger (#2447), and not the rest:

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
