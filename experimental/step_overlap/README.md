# `step_overlap`: the class walks' bus beside their kernels

On the RTX 3080 the class walks backwards of the carried L-RSB step stop for
every fetch of B's rows and every drain of a bar.
[`../step_efficiency/`](../step_efficiency/README.md#fetches-and-drains-beside-the-kernels)
bounds what that costs at 64 s, 8.7 % of the step, and leaves one question:
what the third slot costs, since it takes room from the other two. This page
answers it (#7162, milestone 146) with a driver of the two loops at the
step's own tiles. It changes no workspace crate.

## The verdict

**Port. The net saving is 52 to 55 s of the 734 s step on the 3080, 7.1 to
7.5 %, and the third slot costs nothing that was measured.**

| Row | Saving on the 3080, L-RSB CAS(10,10) | Verdict |
|---|---:|---|
| The fetch, the next run up beside this tile's product | 22.9 s, 3.1 % (computed) | **Port** |
| The drain, the bar down and added beside the next products | 32.9 s, 4.5 % (computed) | **Port** |
| Both in one walk | 55.8 s by the rule, 52 to 55 s at the driver's measured share of it | **Port both** |
| The third slot, out of the same bytes | 0 s: no byte more over the bus | Cut the tile in three, not two |
| `E[W]`'s walk forward, the same fetch | 4.1 s more, 0.6 % (computed; no loop of its own was run) | Comes with the fetch |

"Computed" is the step's logged copies under the rule in
["The step's saving"](#the-steps-saving). The driver measures the rule at
0.94 to 1.01 of its prediction where both run. Nothing here is a run of a
changed step.

## Why the slot is free

The fear was that smaller slots fetch more often. They do, but not more
bytes. A batch keeps X's few rows in one slot (2 of B_cv's in Sijrs) or on the
card (B_va in Srsi) and sweeps the whole of Y's block once, so a
smaller run cuts the same sweep in more pieces:

| | One seed: halves → thirds | Two seeds: halves → thirds |
|---|---|---|
| Source slots | 2 × 128 → 3 × 85.3 MiB | 2 × 128 → 3 × 85.3 MiB |
| Bar slots, B_cv's and B_vc's a seed, then one spare for all | 2 × 128 → 3 × 85.3 MiB | 4 × 64 → 5 × 51.2 MiB |
| Rows a run: B_cv, B_vc | 15, 73 → 10, 49 | 7, 36 → 6, 29 |
| Runs a sweep: B_cv's 88 rows, B_vc's 432 | 6, 6 → 9, 9 | 13, 12 → 15, 15 |
| Bytes a sweep | the same | the same |

- **The drained bytes stay too**: a run that moves the slot drains the rows
  it held, and those shrink with the slot. In the driver they go from 4.49
  to 4.40 GB at one seed's Sijrs, and stay within 0.2 % elsewhere.
- **The products do not slow down.** The serial loop at thirds takes what it
  takes at halves, to 0.5 % in each of the four `both` rows below.
- **A smaller run hides more.** A sweep's first run is waited for either way,
  and at thirds it is shorter.
- **Srsi needs no third source slot at all.** One of its operands is resident,
  so today's second slot is idle. At two seeds a source run is capped at a
  bar slot, 64 MiB, so three such runs already fit in today's 256 MiB.
- **Taking the slots from Λ's rows on the card is worse.** Today's slots plus
  one more of each is up to 256 MiB, 9 of the 12 core rows the plan keeps
  there. The `extra` columns below show it buys nothing over thirds.

## The loops

`src/main.rs` runs `build` and `reverse` of `fb_mcscf::nevpt2::integrals`
gemm for gemm, over seeded blocks at the step's frame (2578 aux, 88 core, 10
active, 432 virtual), three batches a loop, in one process:

- **Sijrs**: X and Y both B_cv, a batch of 2 rows, both bars drained.
- **Srsi**: its transposed half, B_va resident, a batch of 18 rows; B_vc is
  swept forward and B_cv backwards, and only B_cv's bar drains.
- **fetch** is `build`, **drain** is `reverse` with its operands on the card,
  and **both** is `reverse` as the walk runs it. "Seeds" sets the slots' cut;
  each row is one seed's loop.

**Serial** is the tree's: `upload_2d` and a wait; `download`, a wait and the
host's add. **Beside** is the prototype's, in this order:

1. *Fetch ahead.* At tile t the kernels' stream waits for the copy of run t.
   The side stream then waits for the kernels' stream as it stands, which
   holds the products of tile t − 1, the last to read the free slot. The host
   waits for the copy of run t alone, takes B's host end back, and sends run
   t + 1 up into the free slot. Then tile t's products are enqueued.
2. *Drain beside.* When a run leaves the slot, the host waits for the last
   drain's copy and adds it onto Λ. That frees the pinned end. The kernels'
   stream waits for the side stream, which frees the spare slot. The side
   stream waits for the products that filled the full slot and brings it down.
   The walk zeroes the spare slot and goes on in it.
3. The last drain is landed and added before the loop returns.

So a slot is reused only after the kernels that read it and the copy that
used it, and Λ gets the same adds in the same order. One pinned end each way
is enough, as today. No thread is added: the host's add runs on the thread
that enqueues, while products it has already queued run.

## Measured

One RTX 3080, CUDA, each run under the card's lock. Seconds are from the run
with no profiler, the bus and overlap columns from a second run under `nsys`.
The host is a Ryzen 5900X beside other sessions' builds: load average 1.8 at
the start and 1.5 at the end. The add is one thread's, as in the step.

**The serial loops run at the step's rates**, so the comparison stands:

| | The step's log | The driver, serial |
|---|---:|---:|
| Fetch, GB/s on the bus | 13.4 | 13.4 |
| Drain, GB/s on the bus | 13.2 | 13.2 |
| The host's add, GB/s of drained rows | 14.2 | 14.2 |

The step's host figure is the gap from a drain's copy to the next kernel. The
driver's is the add's own clock.

| Class | Seeds | Loop | Halves, serial, s | Extra slot, beside | Thirds, serial | Thirds, beside | Fetches | Drains | A kernel runs, serial → beside, s | A copy runs, s | of it beside a kernel, s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Sijrs | 1 | fetch | 1.36 | 1.23 | 1.37 | 1.21 | 21 → 30 |  | 1.17 → 1.18 | 0.179 | 0.155 |
| Sijrs | 1 | drain | 3.37 | 2.44 | 3.36 | 2.45 |  | 34 → 50 | 2.70 → 2.43 | 0.334 | 0.322 |
| Sijrs | 1 | both | 3.55 | 2.52 | 3.53 | 2.48 | 21 → 30 | 34 → 50 | 2.71 → 2.42 | 0.418 | 0.369 |
| Sijrs | 2 | fetch | 1.41 | 1.24 | 1.38 | 1.23 | 42 → 48 |  | 1.20 → 1.21 | 0.179 | 0.163 |
| Sijrs | 2 | drain | 3.38 | 2.46 | 3.37 | 2.46 |  | 74 → 86 | 2.72 → 2.42 | 0.344 | 0.335 |
| Sijrs | 2 | both | 3.57 | 2.49 | 3.56 | 2.46 | 42 → 48 | 74 → 86 | 2.72 → 2.43 | 0.408 | 0.375 |
| Srsi | 1 | fetch | 0.47 | 0.32 | 0.46 | 0.31 | 18 → 27 |  | 0.29 → 0.28 | 0.175 | 0.155 |
| Srsi | 1 | drain | 1.53 | 1.12 | 1.53 | 1.12 |  | 18 → 27 | 1.18 → 1.10 | 0.178 | 0.170 |
| Srsi | 1 | both | 1.70 | 1.16 | 1.71 | 1.14 | 18 → 27 | 18 → 27 | 1.18 → 1.08 | 0.353 | 0.324 |
| Srsi | 2 | fetch | 0.49 | 0.34 | 0.49 | 0.34 | 36 → 45 |  | 0.32 → 0.33 | 0.175 | 0.163 |
| Srsi | 2 | drain | 1.54 | 1.10 | 1.53 | 1.11 |  | 39 → 45 | 1.18 → 1.09 | 0.178 | 0.172 |
| Srsi | 2 | both | 1.71 | 1.13 | 1.70 | 1.11 | 39 → 45 | 39 → 45 | 1.18 → 1.08 | 0.353 | 0.335 |

The last three columns are halves serial against thirds beside. **In every
serial loop no copy overlaps a kernel. Beside, 87 to 97 % of the copies'
time does.** What is left is each batch's first fetches and the last drain.

**Part of the wall is the clock, and is not counted.** The beside loops save
more than the bus and the add they hide, because their kernels run faster:
one seed's Sijrs product takes 76.8 ms throughout the serial loop, and beside
it falls to 66.4 ms within a second. The card's clock says why. It stays at
1710 MHz through the serial loops, and climbs from 1710 to 1980 MHz once the
card no longer stops at each drain. The step's own walks log 1710 to 1935 MHz,
so how much of this a port would see is not known. Every saving on this page
leaves it out: it counts only seconds in which no kernel ran.

## The step's saving

`overlap.py step` reads `step_efficiency`'s traced L-RSB step and applies one
rule to each logged copy:

- A fetch that continues a sweep is hidden, up to the time kernels ran since
  the fetch before it. A sweep's first run, and X's own, are not hidden.
- A drain, its copy and the host's add, is hidden up to the time kernels run
  before the next drain.
- At thirds a sweep's first run is waited for in proportion to its rows.

| Walk | Seeds | s | Fetches | GB up | Bus, s | GB/s | Drains | GB down | Bus, s | Host, s | Host, GB/s | Hidden: fetch, s | Hidden: drain, s | Hidden with thirds: fetch, s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Srsi | 1 | 55.4 | 624 | 76.8 | 5.71 | 13.4 | 299 | 33.8 | 2.57 | 2.36 | 14.3 | 4.65 | 4.91 | 4.96 |
| Srsi | 2 | 100.6 | 1872 | 114.5 | 8.52 | 13.4 | 1198 | 68.0 | 5.16 | 4.74 | 14.3 | 7.72 | 9.89 | 7.82 |
| Sijrs | 1 | 71.8 | 554 | 68.3 | 5.08 | 13.4 | 484 | 55.2 | 4.20 | 3.81 | 14.5 | 4.15 | 8.00 | 4.44 |
| Sijrs | 2 | 73.8 | 1182 | 69.6 | 5.18 | 13.4 | 1021 | 58.2 | 4.42 | 4.28 | 13.6 | 4.71 | 8.70 | 4.77 |
| Sijr | 1 | 7.0 | 32 | 3.1 | 0.23 | 13.4 | 15 | 2.0 | 0.15 | 0.12 | 15.9 | 0.08 | 0.24 | 0.13 |
| Sijr | 2 | 11.0 | 90 | 4.7 | 0.35 | 13.4 | 58 | 3.8 | 0.29 | 0.24 | 15.9 | 0.23 | 0.51 | 0.25 |
| Sir | 1 | 2.4 | 24 | 3.1 | 0.23 | 13.4 | 12 | 1.6 | 0.12 | 0.10 | 15.7 | 0.19 | 0.22 | 0.21 |
| Sir | 2 | 4.0 | 72 | 4.7 | 0.35 | 13.4 | 48 | 3.1 | 0.24 | 0.19 | 16.1 | 0.32 | 0.43 | 0.32 |
| E[W]'s walk forward | 1 | 55.3 | 544 | 65.8 | 4.89 | 13.4 | 0 | 0.0 | 0.00 | 0.00 | 0.0 | 3.86 | 0.00 | 4.13 |
| **The walks backwards** |  | 325.9 | 4450 | 344.9 | 25.65 | 13.4 | 3135 | 225.7 | 17.14 | 15.85 | 14.2 | 22.06 | 32.91 | 22.91 |

At thirds that is 22.9 + 32.9 = 55.8 s. The walks' ceiling was 64 s; the rest
is first runs, X's rows and copies of other arrays.

**The rule against the driver**, over seconds with no kernel running, so with
the clock left out:

| Class | Seeds | Loop | No kernel, serial, s | Rule: hidden | Measured: extra slot | Rule: hidden, thirds | Measured: thirds |
|---|---|---|---:|---:|---:|---:|---:|
| Sijrs | 1 | fetch | 0.181 | 0.145 | 0.146 | 0.155 | 0.156 |
| Sijrs | 1 | drain | 0.664 | 0.646 | 0.640 | 0.646 | 0.632 |
| Sijrs | 1 | both | 0.867 | 0.815 | 0.786 | 0.825 | 0.773 |
| Sijrs | 2 | fetch | 0.181 | 0.161 | 0.162 | 0.163 | 0.164 |
| Sijrs | 2 | drain | 0.658 | 0.652 | 0.646 | 0.652 | 0.650 |
| Sijrs | 2 | both | 0.841 | 0.816 | 0.800 | 0.818 | 0.818 |
| Srsi | 1 | fetch | 0.176 | 0.145 | 0.146 | 0.155 | 0.156 |
| Srsi | 1 | drain | 0.353 | 0.330 | 0.326 | 0.330 | 0.333 |
| Srsi | 1 | both | 0.522 | 0.469 | 0.465 | 0.479 | 0.484 |
| Srsi | 2 | fetch | 0.176 | 0.160 | 0.161 | 0.163 | 0.164 |
| Srsi | 2 | drain | 0.348 | 0.337 | 0.333 | 0.337 | 0.344 |
| Srsi | 2 | both | 0.534 | 0.508 | 0.505 | 0.510 | 0.513 |

In the `both` rows at thirds the driver gets 0.94, 1.00, 1.01 and 1.01 of the
rule, 0.98 over the four together. That is the 52 to 55 s of the verdict.

**Beside the other lever.** #7161 calls the walks' batched products as one
gemm, which shortens the kernels a copy can hide behind. One seed's Srsi tile
would go from about 60 ms of products backwards to about 28 (computed at
425 GFLOP/s), still over its 19 ms of drain and 10 ms of fetch. The two
savings mostly add.

## The checks

- **Bitwise.** Every beside loop's output (Λ's core rows and B_va's bar, or
  the three slabs) equals the serial loop's at the same runs, 0 elements
  different, in all 24 comparisons.
- **Thirds against halves** sums an element in another grouping. The bound is
  `2 γ_n Σ|a||b|`, with every factor under ½: 3.7e-10 for a slab's 2578 terms
  and 8.2e-8 for a bar's 38,544. The largest differences are 8.4e-14 and
  3.2e-13.
- **A missing wait can pass by luck**, so a checking pass fills every slot,
  and the pinned end, with NaN before its reuse. It takes two passes. One
  NaN fill lands at once and catches a slot refilled before its reader is
  done. 400 fills hold the next copy back 80 ms or more and catch a kernel
  that did not wait for it. Both give the serial loop's bits in all 48 cases.
- **Four planted faults**, each wait left out in turn, are each caught:

  | Wait left out | Fills | Elements that differ |
  |---|---:|---:|
  | Fetch: the refill, for the slot's last reader | 1 | 2,878,080 |
  | Fetch: the product, for its operand's copy | 400 | 3,183,840 |
  | Drain: the copy down, for the products that fill the slot | 1 | 98,005,248 |
  | Drain: the spare slot's reuse, for its copy down | 400 | 98,005,248 |

  A first version made only the late pass, and it missed the first fault: the
  fills held back the very refill that should have collided.

## What a port touches

All in `fb-mcscf`, `nevpt2`:

- **`integrals.rs`, `Streamed`**: a third slot and a side `ForkStream`.
  `BlockSource::operands` learns the next run, which `tiles` has. The pinned
  B stays with the copy in flight from one call to the next.
- **`integrals.rs`, `StreamedBars`**: one spare slot for every seed and both
  blocks, a side `ForkStream`, and the drain in flight with the seed and rows
  it is owed to. `flush` lands it. The seeds share the pinned end, so one
  drain is in flight among them.
- **Not modelled here**: a drain also adds onto Λ's rows on the card (12 of
  88), and B_vc's drains go through a swap (`add_swapped`, about 4 % of
  Srsi's). Both read the slot on the kernels' stream, so the spare must wait
  for them too.
- **`streamed_scratch` and `runs_within`**: the tile in thirds, and in 2k + 1
  bar slots at k seeds. `lagrangian.rs`'s stage keeps its `4 · slot` doubles.
- **Where B and Λ are on the card**, as on the gfx1200, nothing changes: there
  is no fetch and no drain to hide.

## Running it

From the repository root, after the CMake build (`cmake --preset cuda &&
cmake --build --preset cuda`):

```bash
(cd experimental/step_overlap && cargo build --locked --release)
bash -c '. devtools/lib.sh && with_gpu_card cuda \
    experimental/step_overlap/target/release/fb-step-overlap time'
```

`time` takes about two minutes and 3 GB of the card, and `check` is the NaN pass.
It exits 1 when a beside loop is not bitwise the serial one, a thirds loop is
past the bound, or a planted fault goes unseen. B is 5.8 GB of pinned host
memory. For the overlap columns, run `time` under `nsys profile --trace=cuda`,
export to sqlite, and give its output and the export to `overlap.py profile`.
`overlap.py step RUN` takes `step_efficiency`'s `cuda-trace-a` run directory.
