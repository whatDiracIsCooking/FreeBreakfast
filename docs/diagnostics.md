# Rust rebuild: diagnostics

Diagnostics is everything a run says about itself besides its results: how
long each part took, what it logged, how it failed, and what the process did
when a bug surfaced. Three of the four are ports. The C++ `core` has `log`,
`error_handling` and the `diagnostics.h` macros over them; the Rust core
carries the first two (`fb-core`'s `log` and `error_handling`), each with
its C++-to-Rust table in its doc comment. The
fourth, timing, is new: the C++ tree has no timing infrastructure beyond two
files that pair `steady_clock` reads by hand.

The unit is a *step*, and the one function around its body, `compute`
or `load`, and its `write` is the *wrapper* ([`step.tmp.md`](step.tmp.md),
"The wrapper and the locks"). "What a step says", next, is the layer's
timing, memory, logging and failure; the sections after it are the rules under them.

## What a step says

A step says nothing about itself by default: the wrapper and the plan do
it.

**Time.** `Plan::execute` returns one `StepTime` per step: the time inside
its body, the time inside its `write`, the time inside the wrapper's sync
and release, when the node
began and ended from the execute's start, the locks the wrapper took in
the order it took them, and when it held them all and when it began to
release them. A step's task holds its locks' semaphores before its body
begins ([`step.tmp.md`](step.tmp.md), "The wrapper and the locks"), so a
step waits for a lock before it begins: two holders of one lock show disjoint spans from `began` to `ended`, and a wait, or an
overlap, is read off two steps' `began`, `held`, `released` and `ended`.
`fb_steps::Run` keeps them beside the wall time of setup, of
budget mode and of execute mode. These are host times: a step's body
enqueues, so its body's time is its enqueueing and whatever host waits it
makes, and the device's share shows in the wrapper's sync. A step whose
loop decides on the host times it as any step times anything, by scopes
("Scopes", below): the SCF's loop is its `loop` scope, whose row has its
host waits, and its turn's stages are the loop's children, which under
the run's `sync_stages` are the device's time; the binary prints the
loop's line and, with the switch, each stage's mean from those rows.
`Run::write` puts them on disk
after the run as `timing.json`, beside the steps' files, which each step
wrote at its end: the profile that
built the binary, setup's, budget mode's and execute mode's times, and
each step's `StepTime` with its scopes ("Scopes", below), every time
integer nanoseconds and each lock by its rank's name; its rustdoc is the
schema. A step's `run` (`StepTime::run`) is the time inside its body,
`compute` or `load`, and its `write` the time inside its write, apart from the body's and
zero for a step that does not write ([`step.tmp.md`](step.tmp.md),
"compute, load and write"); the binary's line of each step's times
shows both, and `devtools/timing.py` times a step as `run` + `write` +
`sync`. A step says where its body's time went with `scope!`, which needs
no hook of its own, and there is no other timing mechanism inside a step:
no fixed struct of a step's stages, no second clock.

**Ran or loaded.** A step that loads its files from a previous run
skips its work, so the record says which it did
([`step_files.md`](step_files.md), "What is written"): the binary's line
of each step's times says `ran` or `loaded`, and `timing.json` marks each
step `loaded` or not, both from `Run::loaded`; a loaded step's own timing
meter is zero, since it measures this execution. The run's record:
`budget.txt` is written when budget mode ends, so a killed run has it,
`timing.json` at the run's end, and `--budget-only` writes nothing,
printing the table to stdout.

**Memory.** The budget table is the memory diagnostic
([`memory.md`](memory.md), "The final node"): logged at `info` on every
accepted plan, and the whole of a refusal's message. After an execute it
carries the plain heap's peak growth as its unbudgeted row. `fb_steps::run`
writes the table as budget mode left it, before any execute, as
`budget.txt`: the text `--budget-only` prints.

**Logging.** A step's line names the step (`step 'eri': ...`,
`scf: ...`), by hand. The wrapper sets a step context on the thread
around its body and its `write`, and a fan-out carries it, but for timing
alone ("Scopes", below): the host integrals' pool runs on threads the wrapper does not
own, so a log line cannot rely on it, and names its step itself. A
scope's lines, which the collector writes, name the step from it. The levels
are the table's below: a result and each SCF iteration at `info`, a batch
width of one at `warn`, a skipped step at `debug`.

**Failure.**

- **A plan over budget is a refusal, not a panic.** The final node
  returns an `Allocation` error whose message is the table, and nothing
  more is allocated ("Allocation is a planning-time error", below). Bytes
  the budget accepted and the machine refused abort at the failing call,
  as every create does.
- **A config whose steps do not close is refused when the DAG is built**,
  naming the step and the one it reads, before anything is budgeted.
- **A step's failure is a `Result`**, with `step '<name>'` pushed on its
  context (`step '<name>', mem_budget` in budget mode). The wrapper keeps
  a failed flag per node: a step that reads a failed one is skipped and
  flagged in turn, and nothing else is. The plan returns the first failure
  in its topological order, any other on that error's context, so the
  report is the same at every executor width ("One worker fails", below).
- **A step that failed is still synced.** The wrapper synchronizes every
  stream the step has and each held GPU's stream whether its body or its
  `write` returned an error or not, then releases the locks, so a failed
  step leaves no device work behind its guard.
- **A panic inside a step is the run's error** where the build unwinds:
  rustflow reports it from the wait, and the plan returns it as an error
  naming the panic's message. A release build aborts at the panic
  ("Panics and profiles", below).
- **Determinism.** Results are those of the edges. Accept or refuse, the
  scratch offsets and the table are the same every run; the order the
  steps were budgeted in is not.

## Timing and profiling

### Scopes

Timing inside a step uses RAII guards. A guard starts its clock when it is
created and records when it drops, so an early return or a `?` still
closes the scope. One macro, `fb_core_gpu::scope!`, opens one:

```rust
let _scope = scope!("cphf");              // default level: debug
let _scope = scope!(trace, "jk batch");   // inner loop
let _scope = scope!(info, "response");    // a phase the user should see
```

**A host scope.** It times the wall time between creation and drop, two
`Instant` reads, at stage granularity, and the host waits over its life,
the difference of `sync_meter`'s count and blocked time, which are the
process's, so a concurrent step's waits count too. No scope ends in a sync
by default: a step's body has no internal host sync, a sync per scope
would time a slower run than the one users get, and a sync's failure
cannot be returned from a drop. A scope around GPU work therefore reads
as its enqueueing plus the host waits the step makes; the device's share
is the wrapper's sync ("What a step says", above), and the device view is
the profiler ranges below.

**A stage: the synced mode.** A scope closed by `Scope::end(streams)`
rather than by its drop is a stage, and the run's `sync_stages`, a
top-level config key off by default (`Bus::sync_stages`, which the step
wrapper hands to the step's context), makes that end sync each of the
streams it is given first, so the stage's time is the device's, not its
enqueueing's; `end` returns the sync's failure. Only a stage syncs, never
a scope that drops: a `trace` scope in an inner loop synced would measure
a different program. Without the switch `end` is a drop and a run takes no
sync a stage would (`steps/tests/device/host_waits_device.rs` pins the SCF's
count). The stages are consecutive scopes under one parent, so they sum
to its time less the host code between them, the bar
`steps/tests/device/chain_device.rs::sync_stages_times_the_loop_by_stage`
states: the J/K pass's `broadcast`, `contract` and `reduce` (every GPU's
stream, so each runs to the slowest GPU's end), and the SCF turn's
`fock`, `diis`, `eigensolve` and `density` (gpu0's), with its `read` and
`publish`, plain scopes, between them under the `loop`. The syncs end the
overlap a run otherwise has, so a measured run is slower than an
unmeasured one; a stream scope, an event pair resolved at a later sync,
is deferred until a case shows the switch and the ranges are not
enough.

**The collector.** A scope's drop records into its step's scope tree, not
into a log line. The step wrapper sets a thread-local step context around
its body and its `write`, and `fb_core_gpu::flow::fan_out` carries it across: each of its
threads gets the caller's context with the scope open at the call as its
parent, tagged with the GPU's index, on one GPU as on several. The same
name under the same parent is one row, a count, a total and its host waits, so a scope in
a loop is one row. A scope on a thread with no step context (the host
integrals' pool, a test calling a manager directly) records nothing; its
range still pushes. The tree reaches the step's `StepTime` as its `scopes`,
and so `timing.json` with no hook written per step.

**Timing is always on.** No feature, config key or log level turns the
recording off, so `timing.json` is the same at every verbosity. A scope's
level, an optional first argument, `debug` when left out, decides only what
is written ("Levels", below): when the step ends, the wrapper prints its
tree once, a line per row at the row's level with its count and total, and
a line per drop is written at `trace`.

**Profiler ranges are a compile-time option.** fb-core-gpu's `tx` feature
forwards to `wwr-sys/tx` (NVTX under CUDA, rocTX under HIP), and the
CMake project builds `wwr.capi.tx` for it. With it on, every scope, at any
level, pushes a range for its life, so a profiler capture does not depend
on the verbosity; the kernels a scope enqueues show under its range on the
GPU rows, which makes the ranges the device view. With it off,
`fb_core_gpu::device::Range` is zero-sized and its calls compile away.
Ranges are push/pop only (`wwr_tx_range_push`, `wwr_tx_range_pop`), never
the id form, since the guard never leaves its thread.

The macro exists for two reasons:

- **The binding pitfall.** `let _ = scope!(…)` drops the guard at once and
  times nothing. The guard is `#[must_use]`, which catches a bare
  `scope!(…);`, and `fb-doc-check` fails the wildcard binding. Only the
  macro opens a scope or a range: `Scope::new` and `Range::push` are public
  so that it can reach them, and they are named nowhere but
  `core/gpu/src/flow/scope.rs` and `core/gpu/src/device/range.rs`, the
  macro's body included, so a direct `let _ = Scope::new(…)` cannot get
  past the wildcard check.
- **Thread safety.** NVTX and rocTX ranges are per-thread, so the range
  guard and the scope that holds it are `!Send`. A range opened on one
  thread then cannot be popped on another, and that rule is enforced at
  compile time.

### The timing record

The numbers go to one place: `timing.json`, which `Run::write` puts beside
the steps' files after the run, every time integer nanoseconds ("What a step
says", above). It says which profile built the binary, because a debug
build's timings are not comparable with a release build's, and it is a
file of its own rather than a section of a larger report, so a nightly
diff of the times is not a diff of the config too.

The record has three readers, each written down elsewhere:

- **The nightly**, which is to write the step times to the metrics
  branch, keyed by host, card, step and molecule, and flag a step that
  drifts over its rolling median ([`testing.md`](testing.md),
  "Performance").
- **The documentation site**, which is to show a step timeline drawn from
  a run's record ([`documentation.md`](documentation.md), "Diagrams and
  animations").
- **Someone reading a slow run**, who wants the step, not the kernel, that
  took the time, and whether it was the step's enqueueing or the wrapper's
  sync that waited.

## Logging

### Levels

`fb_core::log` already provides the levels. A call site logs through `log`'s
macros and `fb_core::critical!`, imported from those two crates, and no
other crate re-exports them: a crate that only logs then depends on the
logging crates alone, not on whatever crate would re-export them
([`testing.md`](testing.md), "Selection: the workspace graph is the
selection graph").

The rule for each level:

| Level | For | Examples |
|---|---|---|
| `trace` | Inner-loop detail, off by default | Per batch, per kernel launch |
| `debug` | The plan's workings, for whoever is debugging the run | A step skipped |
| `info` | What someone running a calculation wants to see | A step starts, SCF iterations and energies, final results |
| `warn` | A result is produced, but someone should look at it | Near-linear dependence, slow convergence, a batch width of one |
| `error` | An error that reached the place that handles it | Logged once, there |
| `critical` | The process is about to abort | `check_or_abort`, a broken contract in release, a panic in release |

A scope ("Scopes", above) takes one of three of these levels, by the same
table:

| Level | Scope | Example |
|---|---|---|
| `info` | A phase of a step someone running a calculation wants | The Hessian's response solve, the cross terms |
| `debug` | A step's workings; the default | A J/K pass, a metric derivative |
| `trace` | Inner-loop detail | One batch, one CPHF iteration's pass |

A scope's level decides what is written and never what is recorded: the
step-end line of each row is at its level, a line per drop at `trace`, and
`timing.json` holds every row at every level.

**The run's level is a key of its config.** `log_level`, at the top of the
config beside `input` and `output`, takes the table's six levels or `"off"`, and
is `"info"` when absent; any other value is refused as the config is read,
naming the key, the file and the line (`InvalidConfig`). The binary sets
it as the config is read, before setup and before any step, so a trace
run is `log_level = "trace"` and nothing else: no flag and no environment
variable sets it, since the config is the full record of a run
([`programming_model.md`](programming_model.md), "The MainBus and its
steps"). A line written before the config is read, its own refusal
included, is at `info`.

The rules that go with the table:

- **Log an error once, where it is handled, not at every layer it passes
  through.** Propagation is silent, and the error carries its origin with it.
  Where it is handled is named below ("The one boundary").
- **A step's line names the step**, by hand ("What a step says", above),
  so interleaved lines from concurrent steps can be pulled apart.
- **Formatting a message costs nothing when its level is off.** `log`'s macros
  check the level before they format.
- **A warning counts when it is written.** The counter is bumped in the
  backend, so a warning filtered out by the level does not count, as the C++
  `FBF_LOG_WARN` behaves. The count is printed at the boundary, so a run that
  completed with warnings says so on its last line.

## Errors

### Values, never panics

**Expected failures are values.** Every fallible path returns `Result<T>`, and
`?` propagates it. A panic means a bug: a broken contract or an `unreachable!`.
Panics are never caught for control flow.

### GPU codes

**GPU errors bubble up.** Every wwr call's status goes through
`fb_core_gpu::device`'s statuses into an `Error`, its message the call's
name and the status's (`wwr_memcpy_async: WWR_STATUS_INVALID_VALUE`,
`gemm: WWR_BLAS_STATUS_EXECUTION_FAILED`). No healthy card fails those
calls, so a test reaches the failure arms, a kernel launch's and a
collective's among them, through the fault seam
([`gpu_layer.md`](gpu_layer.md), "The runtime"), which makes a named call
return a chosen status in a test build and exists in no other. The design
keeps the backend's code itself too, not just its text:

- **The code's name is the vendor's own** (`cudaErrorMemoryAllocation`,
  `hipErrorOutOfMemory`), so a message can be searched for in the vendor docs.
- **The numeric code and the backend are kept**, so a caller can branch on them.
- **Codes are mapped to `ErrorKind`.** A runtime code that fails becomes
  `GpuRuntime`, out-of-memory from either vendor included, in
  fb_core_gpu::device's statuses. Memory is counted in budget mode, and the
  final node's refusal is the one `Allocation` value ("Allocation is a
  planning-time error", below); a create that fails aborts, and an
  out-of-memory code met after the final node is a runtime fault like any
  other. At a kernel launch its message also names the kernel stack, which
  the budget does not count, and what to lower
  ([`gpu_layer.md`](gpu_layer.md), "Statuses").
  An unsupported configuration the backend refuses is to become
  `Unsupported`; no wrapper maps one yet. The kinds are what the exit code and
  the boundary's message are read from, so a reader learns what went wrong
  without the vendor's table.
- **Exit codes are the C++ ones**, which `ErrorKind::exit_code` already pins.

### Allocation is a planning-time error

A run allocates nothing: a step's `mem_budget` allocates through a
`Budget`, and `compute`, `load` and `write` are handed none ([`memory.md`](memory.md), "The
budget"). So no `Allocation` error is met while a plan executes, and there
is no retry to attempt there; the C++ tree's rule that a failed create or
allocation aborts (`CreatePolicy`) carries over unchanged, and the
allocations the final node makes are under it: a card another process has
emptied below the accepted budget aborts there. An `Allocation` error is a
value in one place only: the final node refusing a plan over a cap, before
anything is launched. It keeps the kind, and exit code 2, because it is the
same failure reported earlier. Admission reads it in one place,
`fb_steps::run`. Given the host cap's refusal of a plan with the MO store
for `[scf.response] mo_store_product`, it returns the refusal with the key,
the store's bytes and the cap on its context, and that the key off takes
the fitted passes ([`hessian.md`](hessian.md), "The CPHF's product
from the MO store"). Given a device cap's refusal under `[mp2]` with `[hessian]` with `[mp2] mem_per_gpu` unset, it returns the refusal
with the key and the most to set it to on its context
([`mp2_hessian.md`](mp2_hessian.md), "Config"). It plans nothing again
for either ([`step.tmp.md`](step.tmp.md), "Planning is one pass").

### Sticky faults

The vendors distinguish two kinds of runtime error, and the design does too:

- **A sticky fault** (an illegal address, a misaligned access, a trap, a
  launch that timed out) poisons the device context. Every later call on that
  device returns the same code until the process exits.
- **Everything else** (an invalid value, an unsupported configuration, an
  out-of-memory) reports once and the context stays usable.

Only the first error after a sticky fault means anything. The plan is
therefore to stop launching on a poisoned device as soon as it sees one,
and to report the fault rather than the echoes that follow it, the `Error`
recording that the fault was sticky, so the boundary can say the device
was lost rather than listing the same code once per step.

### Asynchronous errors surface at sync points

A fault in a kernel is reported at the next sync on its stream, not at the
launch that caused it. Its origin is therefore the sync point. The wrapper
syncs every stream a step has after its body and its `write`, so a fault names the step
that enqueued it, unless the step itself synced first (a loop deciding on
the host), where it names the step and that sync.

For debugging, a switch that syncs after every launch would make a fault
name exactly one kernel, at the price of the overlap inside a step. It is
this tree's `CUDA_LAUNCH_BLOCKING`, and the compute-sanitizer runs would
turn it on, since a sanitizer report is only as good as the launch it
points at.

### Context accrues at step boundaries

`Error::origin` stays the detection site. When an error leaves a step, the
wrapper pushes `step '<name>'` (`step '<name>', mem_budget` in budget mode)
onto the error's *context*: one list the error carries beside its kind,
message and origin. `Display` prints the message and then the context,
innermost first. The reader then gets the line where it happened and the
step that was running, in one log line.

### One worker fails

A failed step fails its successors and nothing else
([`programming_model.md`](programming_model.md), "Steps on rustflow").
Concretely:

- **Nothing new is launched** downstream of the failure: a step that reads
  a failed one is skipped and flagged in turn.
- **Siblings already launched run to their sync.** Enqueued device work cannot
  be recalled, and a sibling's result may still be worth having.
- **The run returns one error: the first in topological order.** Topological,
  not first in time, so the same failure reports the same way at every
  executor width. A genuinely distinct sibling failure is pushed onto that error's context, so the boundary still logs
  once and loses nothing.

### `Drop` cannot fail

A failed destroy or free is logged at `error` and counted: the logger's
error counter, bumped in the backend as the warning counter is, counts
every error line written, and the boundary prints it. This is the one
place an error does not bubble, the same as the C++ `DestroyPolicy`: a destroy
often runs during teardown after an earlier failure, where aborting would bury
the root cause under the knock-on one.

### The one boundary

The place an error is handled is the binary's `main`, as in C++: it logs the
error once, at the error's origin and with its context, prints
`completed: N errors, N warnings` with the error and warning counters, so
a run whose teardown failed a free does not report 0 errors, and returns
`ErrorKind::exit_code`. Nothing between the detection site and `main` logs the
error. The test harness is the other boundary of the same shape: a test that
expects a failure asserts on the `Error` value it got, and a test that did not
expect one fails with the error's `Display`, which is the same line `main`
would have written.

## Panics and profiles

**Release aborts; test unwinds.** The release profile sets `panic = "abort"`,
and the dev and test profiles keep the default unwinding. The two halves have
one reason each:

- **Release aborts** because a panic is a bug, and the C++ `critical` fails the
  process at once for the same reason. Unwinding would run every `Drop` on the
  way out, which during a GPU fault is exactly the knock-on failure the
  log-on-destroy rule exists to keep out of the way of the root cause; a
  panic cannot cross the C ABI into a launch wrapper in any case; and in a
  multi-worker
  run an unwind takes down one worker's thread and leaves the others running
  against a process that is half dead. An abort loses no backtrace: the panic
  hook prints it before the process ends.
- **Test unwinds** because the contract-tripping tests
  ([`testing.md`](testing.md), "Contracts are part of the spec") are
  `#[should_panic]`, and that attribute needs the panic to be caught.

**The panic hook logs at `critical`.** It routes the panic's message and
location through `critical!`, so they reach the file sink and are flushed
before the abort, which runs no exit handlers. A panic in a test binary goes
through the same hook, so a tripped contract reads the same in a log as in the
test's output.

**A tripped contract's line carries its values.** When the contract's
condition was written with `fb_core`'s value checks (`le!`, `lt!`, `eq!`,
`fits_i32!`), the check that failed stored each operand's source text and
`Debug` value on its thread, and the hook takes them, clearing the slot, and
ends its line, critical or stderr, with ` [text = value, ...]`:

```text
Pre-condition of inverse_sqrt violated: count is within data: le! (count, data.len()) [count = 5, data.len() = 4]
```

A panic with no failed check behind it ends at its message. The slot is
cleared each time, so a panic carries only its own values, and a check is
written only as a whole `&&` term of a contract's condition so that no false
check is left for a later panic (`doc_check/tests/contracts.rs`).

**A panic's message is never lost.** `set_level(Off)` silences `critical`, as
in the C++ tree, and that would leave an aborting release build printing a
bare backtrace with nothing saying what panicked. So when the logger would
drop the hook's line (the level is off, or the panicking thread holds the
sinks, which it cannot lock again), the hook writes it to stderr instead, as
one line, `thread '<name>' panicked at <file>:<line>:<col>: <message>`, with
the failed check's ` [text = value, ...]` after it when there is one, before
the backtrace. At every level where the critical line is written there is no
stderr copy of it; the only other copy is std's own hook, which follows ours
in an unwinding build.

The hook is `fb_core::log`'s, installed with the logger: by `init`, which each
binary's `main` calls first, and by every other function of the module, so a
test binary has it from its first call into the logger. Under abort it always
prints the backtrace, which is the last chance to; under unwinding, where the
panic may be caught, std's hook follows it, so a test harness still shows a
failing test's panic in its report and prints the backtrace when
`RUST_BACKTRACE` asks. Cargo builds test targets unwinding even under `--release`, so `cargo
test --release` keeps `#[should_panic]`. `doc_check/tests/panic_profile.rs`
checks the profile line and `core/host/tests/panic_hook.rs` the hook, at
level off as at info.

**A `debug_*` contract is debug-only**, as the crate already has them, so a
release build pays nothing for a check and a debug build fails loudly on
one. A check soundness rests on is always on, a `#[requires]` or a body
`assert!` ([`testing.md`](testing.md), "Contracts are part of the spec"),
and under abort its panic ends a release run through the hook like any
other.

## Open questions

- **Compiling `trace` out.** `log` has `release_max_level_*` features that
  remove a level's call sites from a release build entirely, which is cheaper
  than checking the level in a hot loop. Whether the trace lines in inner loops
  are worth that, or whether the level check is already free enough, is a
  measurement.
- **How the sync-every-launch switch is set.** An environment variable (as
  `CUDA_LAUNCH_BLOCKING` is), a config key, or a debug-build default.
