# `lambda_slab`: Λ's slab staged on the device, against a blocked and threaded host copy

Milestone 118, #6011. `EriManager::lambda` (`integrals/gpu/src/df_eri/lambda.rs`,
`gpu_lambda`) copies each aux batch's rows of the call's slab from
`(Q, r, l)` to `(r, Q, l)` in a single-threaded host loop, then uploads
them. #5878's scopes (`../step_redundancy/rhs.md`, L-RSB's step) put that
loop at 15.704 s of the state's orbital sources and 5.675 s of h_PQ's,
21.379 s together, at 1.48 and 2.04 GB/s against 9.25 GB/s for one
thread's contiguous copy. #5979 is the port that replaces the loop for Λ's
columns on gpu0, and its saving was unmeasured. This prototype stages and
uploads every batch of one step's calls five ways in one process
(`src/bin/slab.rs`). It changes no workspace crate.

## Running it

After the CMake build (`cmake --preset cuda && cmake --build --preset cuda`,
or a warm `build-cuda/`), CUDA:

```sh
cd experimental/lambda_slab
FB_RUST_BUILD_DIR=$PWD/../../build-cuda cargo build --release --locked
cd ../..
bash -c '. devtools/lib.sh && with_gpu_card cuda \
    experimental/lambda_slab/target/release/slab'
```

`--sources N` walks N sources (default 6, the step's) and `--block RxQ`
sets the blocked loop's tile (default 128x8). No input files. It holds
6.1 GB of device memory, 5.8 GB of heap and 36 MB pinned.

## What is staged

The shapes are L-RSB's (cc-pVDZ / cc-pVDZ-JKFIT: 2578 aux, 530 AOs and
orbitals), and the walk is `orbital_source`'s over a host Λ
(`mcscf/gpu/src/nevpt2/adjoint.rs`):

- **The calls.** Each call takes `adjoint::rows(tile, n_aux n_mo, n_mo)`
  columns of Λ at the 256 MiB tile cap: 24 columns, so 22 calls of 24 and
  one of 2, every orbital back-transformed (`n_r = 530`). A 24-column
  slab is 250.2 MiB (0.262 GB).
- **The batches.** The call's aux width is `jk_width`, which
  `PASS_STAGING_BYTES` (128 MiB) caps at 119 rows of 140 715 packed pairs
  (every pair of 530 AOs) before the 80 GB card's ERI buffer does: 22
  batches a call, 21 of 119 rows and one of 79. #5878's run took 2024
  batches over 92 calls, 22 a call, and the issue's "about 117".
- **The sources.** The step's six orbital sources on a host Λ (the
  state's four and h_PQ's two, `rhs.md`'s 92 and 46 calls) each walk one
  seeded Λ, a heap buffer as a step's `Output` holds one (huge pages asked
  for, every page touched): 138 calls, 3036 batches, 34.76 GB staged a
  way. One Λ stands for each, so the six walks read the same 5.8 GB, which
  no cache on this box holds.

## The five ways

Each leaves a batch's rows in the same device buffer, `gpu_lambda`'s `g`:

1. **Today**: `gpu_lambda`'s loop, as it is, into a pinned staging of
   the call's batch, then `Stream::upload`.
2. **Blocked**: the same copy in `(r, Q)` tiles of 128 × 8, one thread,
   then the upload.
3. **Threaded**: the blocked loop, the batch's free orbitals dealt in
   contiguous runs to 2, 4 or 8 `std::thread::scope` threads spawned a
   batch, then the upload.
4. **Slab up**: the call's slab, one contiguous run of the heap Λ, up
   once (`Stream::upload_2d`, one column of `n_aux n_r` rows a free
   orbital, from pageable memory), then each batch's rows by a device
   permute: one `GpuResources::geam` a free orbital (`OP_T`, alpha 1,
   beta 0), the batch's `rows × n_r` block at the slab's leading dimension
   `n_aux` transposed into its `n_r × rows` run. It needs the call's slab
   on the card beside the ERI buffer's batch: 262.3 MB (250.2 MiB).
5. **Resident**: Λ already on gpu0 (uploaded before the timing), the
   batch's rows by the same permute, no upload.

The host copy, the upload and the permute are timed apart by the host's
clock, each upload and each batch's permutes behind a stream sync, so
the upload and permute columns are their device time. Production's
upload is one sync per batch too (the ring's wait before the next
batch's staging, behind the gemms), so its row in `rhs.md` is the
enqueue, and the copy's own time lands in the waits.

## The check

Before the timing, and as every path's warm-up: one source's walk, every
call and every batch, each way's device slab downloaded and held to way
1's, bit for bit. A copy and `geam`'s `1·x + 0` are exact.

## The run

One H100 PCIe 80 GB behind an x86 host (Xeon Platinum 8480+, 26 cores),
CUDA, the release binary at this branch, through the milestone's
`quiet-run.sh` (no build or other job on the box, the card's lock held),
one run: the load average 1.14 at its start and 2.98 at its end (its own
8 threads at the end). One thread's contiguous copy of a source's call
slabs, heap to heap, ran at 8.89 GB/s (0.652 s for 5.79 GB), against
`rhs.md`'s 9.25.

The check: over one source's walk, 724 160 200 doubles a way, every call
and batch, 0 elements of ways 2 to 5 differ from way 1's device slab,
bit for bit.

Seconds over the step's six sources: 138 calls, 3036 batches, 34.76 GB
staged a way.

| Way | Host copy s | Upload s | Device permute s | Sum s | Host copy GB/s |
|---|---|---|---|---|---|
| 1. today's loop, one thread, and upload | 15.873 | 0.719 | — | 16.591 | 2.19 |
| 2. blocked loop, one thread, and upload | 10.123 | 0.695 | — | 10.818 | 3.43 |
| 3. blocked loop, 2 scoped threads, and upload | 14.638 | 1.063 | — | 15.701 | 2.37 |
| 3. blocked loop, 4 scoped threads, and upload | 8.665 | 1.385 | — | 10.050 | 4.01 |
| 3. blocked loop, 8 scoped threads, and upload | 5.464 | 2.000 | — | 7.463 | 6.36 |
| 4. the call's slab up whole, a device permute | — | 4.273 | 0.348 | 4.621 | — |
| 5. Λ on gpu0, a device permute | — | — | 0.336 | 0.336 | — |

Beside #5878's bounds (`rhs.md`, the same step's 34.76 GB): its loop
took 21.379 s (15.704 + 5.675) at 1.63 GB/s overall, and the floors it
names are 3.758 s for one thread's contiguous copy at 9.25 GB/s and
0.543 s for the link at 64 GB/s. Way 1 here is 15.873 s, 2.19 GB/s, in
the 10 to 25 s swing #5412 saw. Way 5's permute, 0.336 s, is under the
link's floor: it never crosses the link.

The tile was picked by an unquoted run at one source beside other jobs,
over 64 × 32, 16 × 16, 8 × 128 and 128 × 8: 128 × 8 was the fastest at
one thread and on threads (1.89 s against 1.92 to 2.78 at one thread).
Two observations the run does not explain: 2 threads are slower than one
(14.6 s against 10.1 s, at every tile in the sizing run but 128 × 8, where
they tied), and the upload after a threaded copy grows with the threads
(0.70 s at one, 2.00 s at eight) for the same bytes, as if the copy
engine's reads of lines still dirty in other cores' caches cost it.

## The verdict

- **#5979's projected saving: 21.1 s of this step** on this card: the
  loop's 21.379 s in `rhs.md` (and its 0.089 s of upload enqueues) go,
  and the permute's 0.336 s comes in. Measured in one process here, way
  1 against way 5 saves 16.26 s; #5878's run is the production row, so
  the 21.1 s is the projection, within the milestone's 21 to 36 s bound.
  The device part's batches need no host staging and no upload, as
  #5979's design says.
- **The host path is worth changing for the rows left there**, by way 4
  first: the call's slab up whole from the heap Λ and the batch's rows
  permuted on the card take 4.621 s against today's 16.591 s (3.6×), on
  one thread, no rule touched, at the cost of the call's 262.3 MB
  (250.2 MiB) slab beside the ERI buffer's batch. Where that slab does
  not fit, the blocked loop on one thread takes 10.818 s (1.53×), again
  with no rule touched.
- **Threads do not pay for the rule they would break.** Eight threads
  take the host copy to 5.464 s but the upload to 2.000 s, 7.463 s in
  all, still over way 4's 4.621 s, and two are slower than one.
  `docs/programming_model.md` ("CPU workers") says no step opens a pool
  or a thread of its own and allows rayon in `fb-integrals-host` alone;
  way 3's scoped threads would be a new spawn inside `EriManager::lambda`.
  Not proposed.

## The call at L-RSB's dimensions (#5979)

`src/bin/call.rs` times `EriManager::lambda` itself once #5979 has given
it a two-part slab. B is built over L-RSB's molecule (`lrsb_md.xyz`,
cc-pVDZ / cc-pVDZ-JKFIT: 530 AOs, 2578 aux) with the key unset, so every
row is resident, as in the carried step. One seeded Λ is walked as
`orbital_source` walks it, six sources of 23 calls: 138 calls of 24
columns, aux batches of 118 rows. The ways:

- the host part by the blocked host loop (the test-support cap
  `EriManager::cap_lambda_slab(Some(0))`);
- the host part up whole and permuted on the card;
- the device part, Λ on gpu0, permuted on the card.

Each call is timed whole: it returns with its Λ home, and its gathers
and gemms are the same calls in every way. Every call's Λ is held to the
blocked loop's, bit for bit.

```sh
cd experimental/lambda_slab
FB_RUST_BUILD_DIR=$PWD/../../build-cuda cargo build --release --locked --bin call
cd ../..
bash -c '. devtools/lib.sh && with_gpu_card cuda \
    experimental/lambda_slab/target/release/call .temp/nevpt2/rsb/sim/md_step/lrsb_md.xyz'
```

The run was on the same card, through `quiet-run.sh`, one run, at
#5979's branch. The load average was 1.06 at its start, and the run was
followed by `../step_redundancy/rhs.md`'s step under the same lock, 1.11
at the end. In every way, 0 elements were off the blocked loop's bits.

| Way | Calls | Call s | Staging s, over the device part's | The prototype's way, s |
|---|---|---|---|---|
| the host part, the blocked host loop | 138 | 11.571 | 8.804 | 2. blocked loop: 10.818 |
| the host part, up whole and permuted on the card | 138 | 7.831 | 5.064 | 4. slab up and permute: 4.621 |
| the device part, Λ on gpu0, permuted on the card | 138 | 2.767 | — | 5. permute alone: 0.336 |

Today's loop, way 1 above, took 16.591 s of staging. The device part's
calls, 2.767 s, are the gathers, gemms and permutes alone, so staging
over them is the host part's cost.

- **The host part up whole costs 5.06 s against the prototype's 4.62 s.**
  `Stream::upload` takes its host end by value, so the call cannot hand
  the borrowed heap Λ to one pageable copy as way 4 did. It copies each
  column's run of the share's rows into the two pinned host ends by
  turns, each going up behind the copy into the other, at 6.9 GB/s. The
  remaining 0.4 s would need either an upload from a borrowed slice that
  waits before it returns, or a Λ that is pinned.
- **The blocked fallback costs 8.80 s against way 2's 10.82 s:** the same
  loop, 8 aux rows a pass down every `r`.
- **The device part saves the slab's staging whole** (#5980's port): 5.06 s
  on this walk against the host part up whole, 8.80 s against the fallback.
