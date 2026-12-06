# subflow — `fan_out` on rustflow tasks, executor width, and inner graphs

The probe the step refactor runs before its milestone: can `fan_out`'s
scoped std threads (`core/gpu/src/flow/fan_out.rs`) become tasks on the
step DAG's executor, how wide must that executor be when its workers block
on a device sync, and may a step hold an inner graph (a subflow).

A host-only model on the workspace's rustflow pin, with no GPU, no CMake and no
free-breakfast code. It keeps what decides the three questions:

- **A GPU lock** is a blocking `std::sync::Mutex`, held for the whole step body,
  as the wrapper's `take` does (`core/gpu/src/flow/wrapper.rs`). An all-GPU
  step takes every GPU's lock in rank order, and a gpu0 step takes gpu0's.
- **A device sync** blocks the calling thread for a fixed time. `--sync sleep`
  models a blocking sync and `--sync spin` the driver's spin-wait.
- **A step** is a runtime task (`emplace_runtime`), so its fan-out can reach
  `Runtime::scope`.

| Fan-out | What it is |
|---|---|
| `threads` | Today's `fan_out`: one scoped std thread per GPU, joined |
| `corun` | One `Scope::spawn` per GPU under `Runtime::scope`, the direct port. The parent waits by corun, so it runs any ready job meanwhile, on its own stack |
| `latch` | The same spawns, but the parent blocks on a latch before the scope's join. It never runs another job while it holds its locks |

One GPU runs inline in all three, as `fan_out` does today.

## Plans

| Plan | Steps |
|---|---|
| `run` | Shaped like a DF-RHF gradient run. Three host integrals beside one another (40, 60 and 80 ms). The orthogonalizer on gpu0 (20 ms). The ERI on every GPU (100 ms). A guess (30 ms). The SCF on every GPU (10 turns of 30 ms, a host read after each). A gpu0 step beside it (3 × 40 ms). A gradient on every GPU (2 × 50 ms). A host write (50 ms). GPU `g`'s sync is `1 + 0.2 g` times the base, so the GPUs finish unevenly |
| `deadlock` | An all-GPU step whose gpu1 takes 100 ms against gpu0's 10 ms, beside three 5 ms gpu0 steps that are ready from the start |
| `inversion` | An all-GPU step (10 and 50 ms) beside a 15 ms host step with two 400 ms successors, which become ready while it waits |

`subflow-probe sweep` runs every configuration in a child process with a
watchdog. A trial past `--hang-ms` (default 5 s) prints `hung_at_trial` and
exits, because a hung executor cannot be dropped. Every lock records its
holder, so a step about to block on a lock its own thread already holds
prints `relock` first.

## Results

24-core host, rustflow `f184bca`, release build. Each cell is the median
makespan of 5 trials, in ms. `HUNG` is a real hang, rechecked with a 30 s
watchdog where the run is slow. Two cells first read `HUNG` at 5 s but
were slow runs: `corun` at 8 GPUs and width 1 (7,220 ms), and `latch` at
8 GPUs and width 2 (7,055 ms).

**The `run` plan, `--sync sleep`:**

| GPUs | Fan-out | W=1 | 2 | 3 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|---|---|---|---|
| 1 | any | 905 | 686 | 686 | 687 | 687 | 687 | 687 |
| 2 | threads | 1006 | **786** | 787 | 787 | 787 | 787 | 787 |
| 2 | corun | 1511 | 886 | **787** | 788 | 788 | 787 | 788 |
| 2 | latch | HUNG | 1401 | 939 | **788** | 788 | 788 | 788 |
| 4 | threads | 1207 | **987** | 987 | 987 | 987 | 988 | 988 |
| 4 | corun | 3019 | 1711 | 1446 | 1027 | **988** | 987 | 987 |
| 4 | latch | HUNG | 2910 | 1883 | 1491 | **989** | 989 | 989 |
| 8 | threads | 1608 | **1389** | 1388 | 1388 | 1388 | 1388 | 1388 |
| 8 | corun | 7220 | 3746 | 2862 | 2492 | 1886 | 1427 | **1387** |
| 8 | latch | HUNG | 7055 | 4491 | 2897 | 2093 | 1892 | **1389** |

Bold marks the first width that reaches the floor. `--sync spin` gives the same
table to within 1%. With 24 cores and at most about 20 busy threads, no case
was oversubscribed. A spinning waiter still costs a whole core, and that is
not measured here.

**The `deadlock` plan** (2 GPUs):

| Fan-out | W=2 | 3 | 4 | 6 |
|---|---|---|---|---|
| threads | 300/300 clean, 116 ms | 300/300, 116 | 300/300, 116 | — |
| corun | 300/300, 127 | 300/300, 127 | 300/300, 117 | **deadlocked** at trial 275, 431; 1000/1000 clean twice |
| latch | **hung** at trial 0 | **hung** at trial 1 | **hung** at trial 15 | — |

**The `inversion` plan** (2 GPUs, 20 trials), median duration of the all-GPU step:

| Fan-out | W=2 | 3 | 4 | 6 |
|---|---|---|---|---|
| threads | 50 ms | 50 | 50 | 50 |
| corun | 60 (its GPUs serialized) | 50 | 50 | 50 |
| latch | **875** (its children wait for both 400 ms steps) | 60 | 50 | 50 |

**A subflow's cost** (`subflow-probe overhead`), µs per run of the whole flow:

| Width | Parts × part | Inline | `Runtime::scope` | Emplaced subflow |
|---|---|---|---|---|
| 1 | 1024 × 0 | 9.5 | 190 | 114 |
| 4 | 64 × 0 | 6.6 | 51 | 27 |
| 4 | 1024 × 0 | 7.1 | 971 | 441 |
| 2 | 8 × 5 ms | 40,026 | 20,055 | 20,028 |
| 4 | 8 × 5 ms | 40,023 | 10,032 | 10,030 |
| 8 | 32 × 1 ms | 32,025 | 4,031 | 4,040 |

## What it says

1. **The direct port deadlocks.** `corun` moves the fan-out onto
   `Runtime::scope`. That is a real deadlock, not just a slowdown: it hung
   twice, at trials 275 and 431, at width 6. The `relock` line names the
   cause. A worker waiting for its children may pick up a ready step and
   run it on its own stack, below which it holds that step's GPU lock. A
   `std::sync::Mutex` locked twice by one thread never returns. The trigger
   is rare, about one wait in a thousand, so a test suite would pass it.
   rustflow's `Subflow::join` waits in the same corun loop, and its
   `TaskGroup::corun` does too. Any inner graph joined while a lock is held
   carries the same hazard.
2. **A wait that runs nothing starves instead.** `latch` avoids the re-lock,
   but it hangs whenever the blocked parents and lock waiters fill the
   executor. That happened at width 1 always, and at widths 2 to 4 in the
   `deadlock` plan. Where it does finish, it is the slowest at every width.
3. **Even without deadlocks, executor tasks need width to match threads.**
   Scoped threads reach the floor at width 2 whatever the GPU count, because
   the fan-out brings its own threads. On the executor, the fan-out's
   children compete with the steps for workers, so the width must cover
   every GPU's blocked child as well as the steps beside it: G + 1 at 2 GPUs, G + 2 at 4, G + 4 at 8.
   That is width 6 at 4 GPUs and 12 at 8. At today's default
   `host_task_threads = 4`, a 4-GPU run is 4% slower with `corun` and 51%
   with `latch`. An 8-GPU run is 1.8× slower with `corun` and 2.1× with
   `latch`.
4. **A subflow costs about 0.4 µs a part as an emplaced subflow, and about
   1 µs under `Runtime::scope`.** Parts of a millisecond or more scale with
   the width. Overhead is not what limits an inner graph. What limits it is
   points 1 to 3: its parts take executor workers that blocked steps also
   need, and a join that coruns while a lock is held can deadlock.

So the refactor keeps `fan_out` on scoped threads. The "an inner graph" row
exists only in this narrow form: **a step may build a subflow from host-only
parts, and only while it holds no lock**. In practice that means a host step,
or a phase of a step with its guards dropped. The parts may take no lock and
must not block on a device. Their width comes out of `host_task_threads`, so
either the width grows to cover them, or the host work belongs on the rayon
pool, which is the home `docs/programming_model.md` ("CPU workers") already
gives it.

## Not measured

- **A real device.** The box has one RTX 3080, so the GPU count is
  modelled. The model shows any sync that blocks its thread; a real card
  would add the driver's own threads and launch latency.
- **The CPU a spinning waiter burns.**
- **A thread spawn's cost per fan-out.** Today's `fan_out` spawns G threads
  per call. The SCF calls it once a turn, against a turn of tens of
  milliseconds.

## Build and run

Pure Rust, cargo by hand. `Cargo.lock` is tracked, since it pins rustflow to
the workspace's rev.

```bash
cd experimental/subflow
cargo build --release
target/release/subflow-probe sweep            # every plan, ~15 min
target/release/subflow-probe overhead         # the subflow table
target/release/subflow-probe run --plan deadlock --fan corun --gpus 2 --width 6 --trials 1000
```
