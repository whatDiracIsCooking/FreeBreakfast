# subflow — `fan_out` on rustflow tasks, executor width, and inner graphs

The probe the step refactor runs before its milestone: can `fan_out`'s
scoped std threads (`core/gpu/src/flow/fan_out.rs`) become tasks on the
step DAG's executor, how wide must that executor be when its workers block
on a device sync, and may a step hold an inner graph (a subflow), so that
a whole run is one graph to dump and profile.

A host-only model on the workspace's rustflow pin, with no GPU, no CMake and no
free-breakfast code. It keeps what decides those questions:

- **A GPU lock** is a blocking `std::sync::Mutex`, held for the whole step body,
  as the wrapper's `take` does (`core/gpu/src/flow/wrapper.rs`). An all-GPU
  step takes every GPU's lock in rank order, and a gpu0 step takes gpu0's.
  The `semaphore` and `subflow` arms make it a `rustflow::Semaphore` of one
  instead (below).
- **A device sync** blocks the calling thread for a fixed time. `--sync sleep`
  models a blocking sync and `--sync spin` the driver's spin-wait.
- **A step** is a runtime task (`emplace_runtime`), so its fan-out can reach
  `Runtime::scope`; under `subflow`, a subflow task (`emplace_subflow`).

| Fan-out | What it is |
|---|---|
| `threads` | Today's `fan_out`: one scoped std thread per GPU, joined |
| `corun` | One `Scope::spawn` per GPU under `Runtime::scope`, the direct port. The parent waits by corun, so it runs any ready job meanwhile, on its own stack |
| `latch` | The same spawns, but the parent blocks on a latch before the scope's join. It never runs another job while it holds its locks |
| `semaphore` | `corun`, but each GPU lock is also a semaphore of one that the step's *task* acquires before its body and releases after, in rank order. A step whose GPU is taken is parked by the executor and rescheduled by the release; it never occupies a worker. The mutex is still taken in the body, by `try_lock`, and a contended take prints `contended` |
| `subflow` | Every step is a subflow holding the same semaphores, with no mutex. An all-GPU step's turns are child tasks, one per GPU and a host read after each turn, under the implicit join, which preempts the parent rather than blocking a worker; the semaphores are released when the last child has run. A host or gpu0 step runs in the body |

One GPU runs inline in the first four, as `fan_out` does today. Every
modelled device sync checks that no other step is on its GPU at the same
time and prints `gpu_overlap` if one is. `--drop-sems` is the planted case
for both checks: the two semaphore arms attach no semaphores, and then
`subflow` prints `gpu_overlap` and `semaphore` prints `contended` within
five trials of the `deadlock` plan.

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
watchdog where the run is slow. Some cells first read `HUNG` at 5 s but
were slow runs: 8 GPUs at width 1 under `corun`, `semaphore` and
`subflow` (7,226–7,229 ms each), and `latch` at 8 GPUs and width 2
(7,055 ms). Width 10 at 8 GPUs and width 5 at 4 were run by hand, outside
the sweep.

**The `run` plan, `--sync sleep`:**

| GPUs | Fan-out | W=1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | any | 905 | 686 | 686 | 687 | | 687 | 687 | | 687 |
| 2 | threads | 1006 | **786** | 787 | 787 | | 787 | 787 | | 787 |
| 2 | corun | 1511 | 886 | **787** | 788 | | 788 | 787 | | 788 |
| 2 | latch | HUNG | 1401 | 939 | **788** | | 788 | 788 | | 788 |
| 2 | semaphore | 1511 | 826 | **787** | 787 | | 786 | 788 | | 787 |
| 2 | subflow | 1511 | 826 | **787** | 787 | | 787 | 787 | | 787 |
| 4 | threads | 1207 | **987** | 987 | 987 | | 987 | 988 | | 988 |
| 4 | corun | 3019 | 1711 | 1446 | 1027 | | **988** | 987 | | 987 |
| 4 | latch | HUNG | 2910 | 1883 | 1491 | | **989** | 989 | | 989 |
| 4 | semaphore | 3020 | 1701 | 1386 | 1027 | **986** | 987 | 988 | | 987 |
| 4 | subflow | 3019 | 1702 | 1391 | 1027 | **986** | 987 | 987 | | 987 |
| 8 | threads | 1608 | **1389** | 1388 | 1388 | | 1388 | 1388 | 1388 | 1388 |
| 8 | corun | 7220 | 3746 | 2862 | 2492 | | 1886 | 1427 | | **1387** |
| 8 | latch | HUNG | 7055 | 4491 | 2897 | | 2093 | 1892 | | **1389** |
| 8 | semaphore | 7229 | 3747 | 2642 | 2492 | | 1886 | 1428 | **1387** | 1388 |
| 8 | subflow | 7226 | 3753 | 2646 | 2491 | | 1892 | 1428 | **1387** | 1388 |

Bold marks the first width measured that reaches the floor (`corun` and
`latch` were not run at 5 or 10). `--sync spin` gives the same table to
within 1%. With 24 cores and at most about 20 busy threads, no case was
oversubscribed. A spinning waiter still costs a whole core, and that is
not measured here.

**The `deadlock` plan** (2 GPUs):

| Fan-out | W=1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|
| threads | — | 300/300 clean, 116 ms | 300/300, 116 | 300/300, 116 | — |
| corun | — | 300/300, 127 | 300/300, 127 | 300/300, 117 | **deadlocked** at trial 275, 431; 1000/1000 clean twice |
| latch | — | **hung** at trial 0 | **hung** at trial 1 | **hung** at trial 15 | — |
| semaphore | 1000/1000, 127 | 300/300, 116 | 300/300, 116 | 300/300, 116 | 1000/1000, 116 |
| subflow | 1000/1000, 127 | 300/300, 116 | 300/300, 116 | 300/300, 116 | 1000/1000, 116 |

No `relock`, `contended` or `gpu_overlap` line was printed anywhere in the
sweep.

**The `inversion` plan** (2 GPUs), median duration of the all-GPU step:

| Fan-out | W=2 | 3 | 4 | 6 |
|---|---|---|---|---|
| threads | 50 ms | 50 | 50 | 50 |
| corun | 60 (its GPUs serialized) | 50 | 50 | 50 |
| latch | **875** (its children wait for both 400 ms steps) | 60 | 50 | 50 |
| semaphore | 60 | 50 | 50 | — |
| subflow | 60 | 50 | 50 | — |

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
   `TaskGroup::corun` does too.
2. **A wait that runs nothing starves instead.** `latch` avoids the re-lock,
   but it hangs whenever the blocked parents and lock waiters fill the
   executor. That happened at width 1 always, and at widths 2 to 4 in the
   `deadlock` plan. Where it does finish, it is the slowest at every width.
3. **Both hazards are the blocking mutex, not the executor.** With the GPU
   lock as a semaphore on the step's task, a step whose GPU is taken is
   parked instead of run, so a corunning worker can never pick it up below
   its own lock, and a lock waiter holds no worker. `semaphore` and
   `subflow` ran 2,900 `deadlock` trials each with no hang, `relock`,
   `contended` or `gpu_overlap`, including width 1, where `latch` always
   hangs, and width 6, where `corun` deadlocked. rustflow's `acquire_all`
   takes a task's semaphores in order and gives back the ones it took if
   one refuses, so an all-GPU step never holds half its GPUs while parked.
4. **Executor tasks need about G more workers than steps; the semaphore
   does not change that.** A device sync still blocks the worker it runs
   on, so the width must cover every GPU's blocked child as well as the
   steps beside it. The two semaphore arms reach the floor at width G + 1
   on 2 and 4 GPUs and G + 2 on 8 (3, 5 and 10), against `corun`'s
   G + 1 to G + 4 on the widths the sweep ran. Scoped threads reach it at width 2 whatever the GPU
   count, because the fan-out brings G threads of its own: 2 + G threads in
   all, the same count. At today's default `host_task_threads = 4`, an
   8-GPU run is 1.8× slower on any executor arm; at `4 + G` it is at the
   floor.
5. **A subflow costs about 0.4 µs a part as an emplaced subflow, and about
   1 µs under `Runtime::scope`.** Parts of a millisecond or more scale with
   the width. Overhead is not what limits an inner graph.
6. **Every step a subflow gives one graph.** `--dot` writes the run as one
   Graphviz document, each all-GPU step a nested `Subflow: <step>` cluster
   of `t<turn>.gpu<g>` and `read<turn>` tasks (the subflow must be retained
   to be dumped, which `--dot` sets). `--trace` writes rustflow's Chrome
   trace, one named segment per step and per GPU turn on the worker that
   ran it: 52 events for the 2-GPU `run` plan. Today's scoped threads are
   invisible to both.

So the hazards the first round found are the GPU lock's, and the refactor
can have every step a subflow if two things change with it:

- **The GPU lock becomes a semaphore** on the step's task, declared from
  the ledger's `locks_of(step)` in rank order, so the executor parks a step
  whose GPU is taken. The `Mutex<GpuResources>` can stay for its `&mut`
  access; it is then never contended, which a `try_lock` can check.
- **The executor gets G more workers**, `host_task_threads + G`, the
  threads `fan_out` spawns today, so a blocked sync never takes a step's
  worker.

What is still not allowed is a step that takes a GPU's mutex in its body
without the semaphore and then waits by corun.

## The real-tree spike

Draft PR 2786 (head `b8c55be8`, never to be merged) built the first
condition into the workspace, along with `fan_out` on the executor.

- **Locks:** `Plan::execute` makes each step a runtime task that acquires
  a semaphore per lock of `locks_of(step)`, in rank order.
- **The mutex:** `take` counts any contended take.
- **`fan_out`:** its >1-GPU body runs under `Runtime::scope`, with the
  signature unchanged.
- **Width:** the binary's executor is `host_task_threads + G` wide.

It ran on the RTX 3080 with logical GPUs sharing the card.

- **Correctness:** tier 4 passed, 752 cases with 16 tier-5 skips that need
  two physical GPUs. The 9 slow logical-GPU cases that fast mode skips
  passed too.
- **Contended takes:** 0 in every run.
- **Wall and CPU time.** The run was a gly5 DF-RHF gradient (cc-pVDZ /
  cc-pVDZ-JKFIT), three runs each. CPU time came from `getrusage`. All
  energies and gradients agree with main's 1-GPU run within 1.4e-12, under
  the tree's 1e-11 bar.

  | GPUs | main wall s | spike wall s | main user+sys s | spike user+sys s | width |
  |---|---|---|---|---|---|
  | 1 | 9.9–10.0 | 9.8–9.9 | 13.5–13.8 | 13.6–13.7 | 5 |
  | 2 logical | 8.4–8.5 | 8.4 | 13.4–13.7 | 14.1–14.3 | 6 |
  | 4 logical | 8.2–8.5 | 8.3–8.5 | 23.0–23.6 | 24.3–25.0 | 8 |

  User time is equal. System time grows by about 0.4 s a run at 2 GPUs and
  0.7 s at 4. That is probably the wider executor's idle workers parking
  and waking; it was not profiled. Logical GPUs time-slice one card, so
  wall time is a sanity check, not scaling.
- **The trace is useful.** It has every step as a named segment, and one
  segment per GPU per fan-out: the ERI's halves, about 24 fan-outs over
  the SCF, the gradient's. The per-GPU children carry rustflow's automatic
  names (`<worker>_<seq>`), because `Scope::spawn` takes no name.

Where it fought:

- **Reaching the runtime.** `fan_out` has no way to get the current
  `Runtime` without `unsafe`. `Runtime::scope` needs `&mut Runtime`, and
  no other rustflow call spawns children that borrow. The spike keeps a
  lifetime-erased pointer in a thread-local slot set around the step body.
  A rustflow accessor for the worker's current runtime, or a changed
  `fan_out` signature (42 call sites), would remove it.
- **Fallback.** Off the executor (budget mode, a test's own thread, a
  fan-out inside a fan-out's child) it falls back to scoped threads.
- **Panics.** The first panic in time is resumed, not the first in GPU
  order.
- **`waited` goes dead.** `StepTime::waited` can no longer be true: the
  executor parks a waiter before the wrapper sees it.
- **Not built:** the inner graph as `'static` subflow children, and a
  stress test of the `deadlock` plan against the real wrapper.

## Not measured

- **A real device.** The box has one RTX 3080, so the GPU count is
  modelled. The model shows any sync that blocks its thread; a real card
  would add the driver's own threads and launch latency.
- **The CPU a spinning waiter burns.**
- **A thread spawn's cost per fan-out.** Today's `fan_out` spawns G threads
  per call. The SCF calls it once a turn, against a turn of tens of
  milliseconds.
- **The manager locks** (`LockId::Manager`), which the model leaves out.
  They are taken in rank order with the GPU locks and would be semaphores
  the same way.

## Build and run

Pure Rust, cargo by hand. `Cargo.lock` is tracked, since it pins rustflow to
the workspace's rev.

```bash
cd experimental/subflow
cargo build --release
target/release/subflow-probe sweep            # every plan, ~30 min
target/release/subflow-probe overhead         # the subflow table
target/release/subflow-probe run --plan deadlock --fan corun --gpus 2 --width 6 --trials 1000
target/release/subflow-probe run --plan deadlock --fan subflow --gpus 2 --width 4 --trials 5 --drop-sems
target/release/subflow-probe run --plan run --fan subflow --gpus 2 --width 3 --trials 1 \
    --dot run.dot --trace run.json            # dot -Tsvg run.dot; run.json in Perfetto
```
