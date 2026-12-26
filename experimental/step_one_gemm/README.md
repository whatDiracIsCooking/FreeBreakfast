# `step_one_gemm`: the walks backwards' shared-factor batches as one gemm

The class walks backwards add C̄ times a block of B onto a bar as batches of
gemms that share B. [`../step_efficiency/`](../step_efficiency/README.md)
computed that calling each batch as the one gemm it is would take 69 s off the
L-RSB CAS(10,10) step on the RTX 3080 (#7114). This page runs the changed step
(#7161, milestone 146). The change is a patch; no crate on main is touched.

**The answer: port it.** On the RTX 3080, one run each:

| | Walks backwards, old | New | Saved | Computed | Of the step |
|---|---:|---:|---:|---:|---:|
| The L-RSB geometry, CAS(10,10) | 340.1 s | 279.0 s | **61.1 s** | 69.1 s | 8.3 % of 735.7 s |
| Decapentaene, CAS(10,10) | 7.08 s | 5.69 s | **1.39 s** | 1.54 s | 5.0 % of 27.8 s |

- **Every batch qualified**, 5384 of 5384 and 224 of 224, so none of the
  step's walks needs the scratch the whole Λ would.
- **The answers do not move:** gradients within 7.6e-13 hartree/bohr and the
  coupling within 1.5e-11 relative, against 1e-8.
- **Memory, launches and syncs do not either:** the plan's peak is the same,
  and so are the walks' calls and the L-RSB step's 118,367 syncs.
- **The gfx1200 step was not run:** the card was lost during the session.

## When a batch is one gemm

`fb_mcscf::nevpt2::integrals`' `reverse` makes two strided-batched gemms a
call, for a slab `C = X_b Yᵀ` and its bar C̄, `[n_x][n_y][n_z][n_w]`:

| | Product | Shared, stride 0 | Batch over | Columns a member |
|---|---|---|---|---:|
| X̄ | `X̄ += C̄ Y` | Y, `n_aux × n_z n_w` | x | n_y |
| Ȳ | `Ȳ += C̄ᵀ X_b` | X_b, `n_aux × n_x n_y` | z | n_w |

Each member adds onto its own columns of the target, so nothing is summed over
the batch. With `n` the columns a member, the batch is one gemm of `n · batch`
columns exactly when all three hold:

1. The shared factor's stride is 0. Here it always is.
2. The varying operand runs on. X̄ reads C̄'s columns, so its stride must be
   `ldc · n`. Ȳ reads C̄ transposed, so the next member's rows must follow the
   last's: a stride of `n`. Both hold for every call but the swapped one below,
   a tile of Y's rows included, because the leading dimension stays C̄'s own.
3. The target runs on: its stride is `n_aux · n`.

**In practice the third decides.** It holds for a block's bar and for a streamed
slot, whose rows are `[x][y][Q]` with nothing between them. It fails in two
places, which the patch leaves on the batch:

- **The whole Λ**, whose rows are `n_mo · n_aux` apart. One gemm would need a
  scratch of `n_aux · n · batch` doubles and an add.
- **B_vc's bar at B_cv's corner of the whole Λ**, where the pair lies swapped.
  There C̄'s columns do not run on either, so it would also need a permute.

The carried step never takes the whole Λ: it keeps Λ by its rows
(`LambdaAt::Rows`), so its walks add onto block bars or streamed slots.

## The seeded check

`seeded.rs` walks each slab and `h2e` backwards onto the block bars in both
forms, in one process, on seeded blocks at the step's counts, batch widths and
streamed tiles. Each element of the five bars is held to twice the rounding
bound of its sum, `2 γ_K Σ|C̄||B|`, where K is the products summed into it and
the sum comes from the same walk over absolute values. RTX 3080, one run; the
seconds are one warm walk's, uploads included.

| | Decapentaene: batch | Batched, ms | One gemm, ms | Largest Δ / largest | Δ / bound | L-RSB CAS(10,10): batch | Batched, ms | One gemm, ms | Largest Δ / largest | Δ / bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Srsi | 79 | 89.4 | 42.6 | 3.2e-15 | 6.6e-4 | 18 | 348.4 | 165.4 | 0 | 0 |
| SrsiT | 79 | 91.1 | 53.1 | 1.1e-15 | 4.8e-4 | 18 | 412.1 | 243.0 | 0 | 0 |
| Srs | 159 | 85.0 | 26.9 | 2.8e-15 | 4.9e-4 | 213 | 684.7 | 214.8 | 0 | 0 |
| Sijr | 79 | 20.4 | 11.5 | 4.0e-16 | 6.9e-4 | 36 | 169.0 | 87.8 | 4.5e-15 | 6.2e-4 |
| Sijrs | 15 | 129.6 | 125.1 | 3.1e-15 | 3.1e-4 | 2 | 862.2 | 838.5 | 2.0e-15 | 8.4e-6 |
| Sir1 | 159 | 17.4 | 10.4 | 0 | 0 | 432 | 290.8 | 186.9 | 0 | 0 |
| Sir2 | 159 | 17.5 | 6.1 | 0 | 0 | 432 | 297.1 | 90.3 | 6.1e-15 | 5.6e-4 |
| Sr | 159 | 4.1 | 2.1 | 2.3e-16 | 1.4e-3 | 432 | 26.9 | 15.9 | 1.7e-16 | 7.4e-4 |
| Si | 31 | 0.8 | 0.5 | 6.0e-16 | 6.6e-3 | 88 | 5.4 | 3.2 | 2.9e-16 | 2.4e-3 |
| Sij | 31 | 3.6 | 1.4 | 0 | 0 | 88 | 66.5 | 21.2 | 2.0e-15 | 8.6e-4 |
| h2e | 10 | 0.3 | 0.2 | 5.6e-16 | 5.4e-3 | 10 | 0.7 | 0.5 | 5.1e-16 | 5.2e-3 |

Every element is inside its bound, the worst at 0.7 % of it. On the same card
the crate's eight device tests of these adjoints pass with the switch on. They
hold the block bars and the streamed bars, now one gemm, to the whole Λ, still
batched.

**On the gfx1200** an earlier build of the same check passed on decapentaene's
shapes, every element equal, Srsi 82.8 ms to 40.9 and Srs 82.6 to 26.2. It then
stopped after L-RSB's first walk on its own ledger's cap, since fixed, and the
card was lost before a rerun.

## The step

One binary, `FB_ONE_GEMM` its switch, so old and new are one commit
(cd2e8ff2e) and one build. A row is everything inside the class's scope. A
scope can close with kernels still queued, whose seconds then fall in the
next one, so the rows trade a few tenths of a second and the total is the
number to read. "Batches" are the calls `n_aux` rows high, and "Computed" is
#7114's method on the old run's calls: their flops over the two rates it timed
at the nearest shape.

<!-- ledger.py: decapentaene cuda -->

### Decapentaene SA2-CAS(10,10), RTX 3080

| Walk backwards | Batches, old | left, new | Calls, old | new | Old, s | New, s | Saved, s | Computed, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sr backwards | 12 | 0 | 1192 | 1192 | 1.04 | 1.05 | -0.01 | 0.02 |
| si backwards | 12 | 0 | 1824 | 1824 | 1.06 | 1.06 | -0.01 | 0.00 |
| sij backwards | 12 | 0 | 1560 | 1560 | 0.43 | 0.22 | 0.21 | 0.01 |
| sir backwards | 40 | 0 | 2080 | 2080 | 0.43 | 0.33 | 0.10 | 0.09 |
| srs backwards | 12 | 0 | 648 | 648 | 0.39 | 0.29 | 0.10 | 0.31 |
| srsi backwards | 88 | 0 | 772 | 772 | 2.61 | 1.61 | 1.01 | 0.99 |
| sijr backwards | 28 | 0 | 514 | 514 | 0.35 | 0.32 | 0.03 | 0.10 |
| sijrs backwards | 20 | 0 | 72 | 72 | 0.78 | 0.82 | -0.04 | 0.01 |
| **all eight** | 224 | 0 | 8662 | 8662 | 7.08 | 5.69 | 1.39 | 1.54 |
| **the step** | | | 68478 | 68495 | 27.84 | 26.52 | 1.32 | |

- The plan's peak: 4.90 GiB old, 4.90 GiB new. The card's sampled peak: 6424 and 6424 MiB.
- Syncs: 9483 and 9485.
- Load average, start and end: 4.1, 3.5 old; 4.1, 3.8 new.
- The gradients' largest difference 6.1e-13 hartree/bohr, the coupling's 3.6e-12 of its largest component, each against 1e-08: pass
- Old. Counts: 3 CASSCF macro iterations, 9 orbital Hessian products, 150 J/K passes, 544 sigmas in the CASSCF's CI-response solves and 1498 in the Z-vectors', 6, 7, 7 Z-vector products (state 0, state 1, h_PQ), 68478 calls, 9483 syncs. Load average at the start 4.1.
- New. Counts: 3 CASSCF macro iterations, 9 orbital Hessian products, 150 J/K passes, 544 sigmas in the CASSCF's CI-response solves and 1499 in the Z-vectors', 6, 7, 7 Z-vector products (state 0, state 1, h_PQ), 68495 calls, 9485 syncs. Load average at the start 4.1.

<!-- end: decapentaene cuda -->

Under `nsys`, one run each, the walks' kernels take 7.00 s old and 5.44 s new:
**1.56 s less, where the calls' flops predict 1.54**. The walks launch 20,497
kernels and 20,511. So the wall saving, a tenth under the prediction, is
kernel time the host was not waiting for.

<!-- ledger.py: lrsb-cas10 cuda -->

### The L-RSB geometry at SA2-CAS(10,10), RTX 3080

| Walk backwards | Batches, old | left, new | Calls, old | new | Old, s | New, s | Saved, s | Computed, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sr backwards | 12 | 0 | 1192 | 1192 | 1.31 | 1.29 | 0.02 | 0.13 |
| si backwards | 12 | 0 | 1824 | 1824 | 1.12 | 1.12 | -0.01 | 0.03 |
| sij backwards | 12 | 0 | 1560 | 1560 | 1.85 | 0.78 | 1.07 | 0.24 |
| sir backwards | 132 | 0 | 2248 | 2248 | 6.44 | 4.28 | 2.17 | 1.80 |
| srs backwards | 32 | 0 | 894 | 894 | 9.68 | 4.90 | 4.78 | 5.78 |
| srsi backwards | 3360 | 0 | 9248 | 9248 | 157.41 | 110.04 | 47.36 | 51.33 |
| sijr backwards | 152 | 0 | 1177 | 1177 | 17.89 | 12.50 | 5.39 | 5.43 |
| sijrs backwards | 1672 | 0 | 4061 | 4061 | 144.38 | 144.11 | 0.27 | 4.32 |
| **all eight** | 5384 | 0 | 22204 | 22204 | 340.07 | 279.02 | 61.06 | 69.05 |
| **the step** | | | 311224 | 311224 | 735.75 | 669.79 | 65.97 | |

- The plan's peak: 7.81 GiB old, 7.81 GiB new. The card's sampled peak: 9427 and 9428 MiB.
- Syncs: 118367 and 118367.
- Load average, start and end: 2.2, 1.8 old; 4.2, 2.1 new.
- The gradients' largest difference 7.6e-13 hartree/bohr, the coupling's 1.5e-11 of its largest component, each against 1e-08: pass
- Old. Counts: 4 CASSCF macro iterations, 20 orbital Hessian products, 295 J/K passes, 1186 sigmas in the CASSCF's CI-response solves and 2192 in the Z-vectors', 10, 10, 13 Z-vector products (state 0, state 1, h_PQ), 311224 calls, 118367 syncs. Load average at the start 2.2.
- New. Counts: 4 CASSCF macro iterations, 20 orbital Hessian products, 295 J/K passes, 1186 sigmas in the CASSCF's CI-response solves and 2192 in the Z-vectors', 10, 10, 13 Z-vector products (state 0, state 1, h_PQ), 311224 calls, 118367 syncs. Load average at the start 4.2.

<!-- end: lrsb-cas10 cuda -->

**The saving is 12 % under the computed one**, inside the issue's quarter. Half
of the 8.0 s gap is Sijrs, whose batches are 432 columns wide already: #7114's
rates give it 4.3 s and the step 0.3. The seeded walk agrees that little is
there, 862 ms to 838 at Sijrs's shapes. The other half is Srsi, 47.4 s of 51.3.
Its saving shows up in the waits that enclose the kernels: 26.9 s in its
`block fetch` and 21.1 s in its `bars drain`.

The step as a whole fell by 66.0 s, 4.9 s more than its walks. No product
outside them changed. 3.4 s of it is in the builders backwards: without their
RDM adjoints they took 4.8 s in #7114's run, 8.3 in the old run here and 4.9 in
the new one. So the old run was slow there. The cause was not looked for, and
none of it is counted.

**The gfx1200 column: not run, card lost.** The card wedged at 09:27 UTC on
2026-12-26 (`runtime_status` `error`, every HIP call finding no device) and
needs a reboot of the host. Its computed saving stays #7114's 71 s of 850 s.

## The other batches with a zero stride

- **The walk forward has none.** `build` already forms each slab with one gemm.
- **The half-transforms and back-transforms** (`(530, n, 530, batch)`) share
  their right factor. As one gemm their output comes out transposed, so every
  reader would change. By #7114's rates and the L-RSB step's logged calls that
  would save at most 8.2 s of 729 s on the 3080, 1.1 %, and 4.8 s of 850 s on
  the gfx1200, before any transpose is paid for. Not tried.
- **The whole Λ** stays on the batch, and that leaves 0 s of this step, which
  never takes it. A caller that holds Λ whole on gpu0 (a gradient alone, at a
  small enough molecule) keeps today's rates.

## Verdict

| Row | RTX 3080 | gfx1200 | Verdict |
|---|---:|---:|---|
| Walks backwards onto block bars and streamed slots, a shared-factor batch as one gemm | 61.1 s, 8.3 % of the L-RSB step; 1.39 s, 5.0 % of decapentaene's | not run, card lost (71 s computed, #7114) | **Port** |
| The same onto the whole Λ | 0 s of this step | 0 s of this step | **No port:** the step never takes it, and it would cost a scratch and an add |
| The walk forward | already one gemm | the same | **No port** |
| The half- and back-transforms' batches | at most 8.2 s, 1.1 %, computed | at most 4.8 s, 0.6 %, computed | **Not settled here.** Their readers would have to take a transposed output; timing one J/K pass that way would settle it |

**What the port has to cover:** `reverse` alone, both of its products, by the
patch's `shared` without its switch. The whole Λ and its swapped B_vc bar stay
on the batch, by the test on the target's stride. `slab_adjoint` and
`h2e_adjoint` keep their signatures and scratch, so no budget changes. The
crate's device tests of these adjoints already compare the two forms, since
one side is the whole Λ. The module's "The adjoints" says "one strided-batched
gemm" and needs the condition above. The port should be run on the gfx1200,
which this page could not.

## Running it

```bash
git apply experimental/step_one_gemm/one_gemm.patch \
  experimental/step_efficiency/meter.patch \
  experimental/step_redundancy/scopes_5410.patch   # at cd2e8ff2e
# build the CMake project and the binary as step_redundancy/README.md says, and
FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --release --locked \
  --target-dir target/cuda -p fb-mcscf --example one_gemm
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  target/cuda/release/examples/one_gemm lrsb'     # and decapentaene
cd experimental/step_one_gemm
python3 one_gemm.py run --system lrsb-cas10 --binary <it> --form old  # and new
python3 one_gemm.py table --system lrsb-cas10     # exits 1 past a bar
```

`run` takes the card's lock itself and starts from `step_redundancy`'s
`previous` and `earlier` in its `runs/`. `--mode trace` runs it under `nsys`.

| File | What |
|---|---|
| `one_gemm.patch` | `reverse`'s two batches through one function, `shared`, that calls them as one gemm where they are one, and its switch |
| `seeded.rs` | The seeded check, `fb-mcscf`'s example `one_gemm` under the patch |
| `one_gemm.py` | The step's runs and tables, over `../step_efficiency/efficiency.py` |
| `one_gemm.json` | The rows the tables are written from |
