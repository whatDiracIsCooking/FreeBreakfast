# B's MO rows resident on gpu0: the walks' fetches and z^c's gathers (#6013)

Written from one run of `src/bin/fetch.rs` (`README.md`, "Running the
fetch prototype"), on one H100 PCIe (x86), CUDA, under the card's lock, on
a quiet box (`quiet-run.sh`, load average 2.98 1.59 1.38 at the start
and 1.99 1.52 1.36 at the end), the release binary. The fetches and gathers are regenerated at seeded B of L-RSB's shapes,
not captured (`src/bin/fetch.rs`'s header says how). Seconds are summed
over a class's calls, by the host's clock.

## The verdict

**B's MO rows resident on gpu0 take the walks' fetches from 1.887 s to
0.175 s and z^c's gathers from 4.801 s to 0.029 s of host-blocked time at
L-RSB's shapes on this card, 6.688 s to 0.204 s together**, every block
bitwise the host path's:

| L-RSB, x86 H100 PCIe | `walks.md` / `rhs.md` x86 rows | Before (this run) | After: device copy from the resident B | Saved |
|---|---|---|---|---|
| Sijr's fetches | 0.355 (p) | 0.080 | 0.007 | 0.073 |
| Srsi's fetches | 3.674 (p) | 1.162 | 0.109 | 1.054 |
| Sir's fetches | 0.115 (p) | 0.077 | 0.007 | 0.070 |
| Sijrs' fetches | 4.759 (p) | 0.568 | 0.052 | 0.516 |
| **the walks' fetches** | **8.903** (p) | **1.887** | **0.175** | **1.711** |
| **z^c's gathers and ups** | 5.366 (`rhs.md`'s x86 `step`: 3.361 + 1.669 gathered, 0.224 + 0.112 up) | **4.801** | **0.029** | **4.772** |
| **both** | | **6.688** | **0.204** | **6.484** |

"After" syncs after each copy to time it; a stream-ordered walk waits on
none, so its host cost is the enqueue alone (0.033 s the walks', 0.005 s
z^c's).

- **The walks' fetch rows are mostly not the bus.** The same 2358 fetches,
  at the most rows a bar slot lets a run hold, take 1.887 s of upload and
  wait here at about 54 GB/s, against `walks.md`'s 8.903 s (p). The other
  7.0 s of those rows is the wait on GPU work queued on the stream ahead of
  the copy, as #4457's PR 5007 found on the 3080. Neither a resident B nor
  an overlap removes that work; it only moves where the host waits for it.
  So what the fetches can give the step is about 1.7 s, not 8.9.
- **z^c's is a host loop, and most of it goes without the card.** 4.48 s of
  its 4.80 s is the gather. One `Stream::upload_2d` from the pinned end at
  leading dimension `n_aux`, B left on the host, delivers the same batches
  in 1.059 s; B resident takes the last 1.03 s.
- **What to port, and the room it takes.** B_cv and B_vc alone (1.44 GiB,
  `sizing.md`) hold every row the walks fetch, so they buy the walks'
  1.711 s; z^c's 2D upload buys 3.742 s with no device memory; B whole
  (5.40 GiB) adds z^c's last 1.03 s. `sizing.md` puts every resident claim
  at once at 53.33 GiB, 22.31 GiB under the 80 GB card's cap.

**The verdict on #4661: close it.** Its drain half (P1) went to #5980. Its
fetch half (P2), an overlap on a side stream, was bounded at 8.903 s (p);
the bus time it could hide is 1.887 s, and B's corners resident take 1.711
s of that with no second stream. That is about 1 % of the 216.3 s step, under
the owner's 5 % rule (#4661's 2026-12-22 decision).

Acceptance:

- every block delivered bitwise equal to the host path's: 0 of 17 009 857
  974 elements differ, the walks' 2358 blocks and z^c's 132 batches each
  way: pass
- seconds per class and for z^c, before and after, in one process: the
  table above, from one run
- the sizing table with its margin in GiB, and a verdict on #4661:
  `sizing.md`'s "Every resident claim at once" (22.31 GiB at 80 GB; Λ
  whole gives way first, to its corners, and B last), and the verdict
  above

## The run

Card: H100 PCIe (x86). One run.

Frame 2578 aux, 87 core, 12 active, 431 virtual; B in the MO basis 724160200 doubles (5.40 GiB), in a pinned host end and resident on gpu0. A seed's bar slot 5591682 doubles (2169 columns), so a fetch is a run of 24 rows of B_vc or 5 of B_cv; z^c's batch 59 aux rows (126.4 MiB), 44 a pass.

| Class | Fetches | GiB fetched | `walks.md` x86 step (p) | Before: upload and wait | After: enqueue | After: sync (the copy's device time) | After: sum | Saved |
|---|---|---|---|---|---|---|---|---|
| Sijr (B_vc) | 100 | 4.00 | 0.355 | 0.080 | 0.001 | 0.006 | 0.007 | 0.073 |
| Srsi (B_vc) | 1454 | 58.18 | 3.674 | 1.162 | 0.018 | 0.091 | 0.109 | 1.054 |
| Sir (B_vc) | 96 | 3.84 | 0.115 | 0.077 | 0.001 | 0.006 | 0.007 | 0.070 |
| Sijrs (B_cv) | 708 | 28.34 | 4.759 | 0.568 | 0.008 | 0.044 | 0.052 | 0.516 |
| **the walks** | 2358 | 94.36 | 8.903 | **1.887** | | | **0.175** | **1.711** |

| z^c | Batches | GiB gathered | Before: host gather | Before: up and wait | Before: sum | After: enqueue | After: sync (the copy's device time) | After: sum | Saved | B on the host, one 2D copy up and its wait |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 passes | 132 | 16.19 | 4.481 | 0.320 | 4.801 | 0.005 | 0.024 | 0.029 | 4.772 | 1.059 |

The check: 0 of 17 009 857 974 elements delivered differ bitwise between the two paths: pass.

## What is timed

- **The walks' fetch, before**: `Stage::fetch`'s route for B's pinned
  owner, `Stream::upload_2d` of the run's rows (`n_y n_aux` doubles each,
  at B's row pitch `n_mo n_aux`) into a device slot, then its wait.
- **The walks' fetch, after**: `Stream::copy_2d` of the same rows from B
  resident on gpu0 into the other slot, the enqueue and a stream sync
  timed apart. No view is timed: a run of B_cv's or B_vc's rows is
  contiguous in B only when it is one row (B's pitch is `n_mo n_aux`, a
  row `n_y n_aux`), and every run here is 24 or 5. A view of the rest
  would be the walks' gemms reading B at its own leading dimension, a
  port's choice (`build`'s and `reverse`'s operands), not a copy.
- **z^c's gathers, before**: `zc.rs`'s loop, each batch's `nb` doubles of
  every one of B's `n_mo²` aux columns into the pinned end, then its
  upload and wait.
- **z^c, after**: `Stream::copy_2d` of the same `nb × n_mo²` block at
  leading dimension `n_aux` from the resident B.
- **z^c, B left on the host**: one `Stream::upload_2d` of the same block
  from the pinned end, no gather and no device B (the route #4457 gave
  the walks' fetch).

Every block is downloaded after each path's copy, untimed, and held to the
host path's bitwise.

## How the shapes are made

- **The frame and the counts** are `walks.md`'s L-RSB step: 2578 aux, 87
  core, 12 active, 431 virtual; each class's fetches, the slab's and the
  reverse's together (Sijr 100, Srsi 1454, Sir 96, Sijrs 708: 2358, the
  step's).
- **A fetch's rows** are a run of what a seed's bar slot holds
  (`Streamed::runs_within`, which `qd_adjoint` caps the source at, a
  third of `streamed_scratch`'s doubles at the 256 MiB tile, 2169
  columns): 24 rows of B_vc or 5 of B_cv, the block swept from row 0 and
  round again, as `scatter.rs` sweeps its drains. The walks' batches can
  cut a run shorter, never longer, so the bytes here are the step's at
  most.
- **Which block**: a class's streamed operand, its X in `ExtBlock::pair`
  (Sijr's `[Vc, Ca]`, Srsi's `[Vc, Va]`, Sir1's `[Vc, Aa]`) or Sijrs'
  `[Cv, Cv]`. SrsiT's reverse takes B_vc as B_cv (`reverse`'s swap); a run
  of 5 B_cv rows is 2155 columns against 24 B_vc rows' 2088, 3 % apart, so
  Srsi's are all taken as B_vc.
- **z^c's batches** are its own: `adjoint::rows` at the 256 MiB tile over
  `2 n_mo²`, 59 aux rows, 44 batches a pass (`rhs.md`'s 88 and 44 calls),
  three passes: the two states' and h_PQ's.
