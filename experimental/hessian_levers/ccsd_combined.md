# `ccsd_combined`: DF-CCSD's first-order solves under three levers at once

Issue #7912. `ccsd_hessian_amplitudes` solves A t^x = −ξ^x with one fp64
right sigma a turn, a column at a time. Three pages each tried one lever:
fewer sigmas ([`ccsd_solves.md`](ccsd_solves.md)), several columns a sigma
([`ccsd_columns.md`](ccsd_columns.md)) and fp32 sigmas
([`ccsd_fp32.md`](ccsd_fp32.md)). This prototype (`src/bin/ccsd_combined/`)
runs them together.

**Benzene's 39 columns take 14.5 s on the RTX 3080, against 537 s today
(derived), with every column under 1e-9 in its true fp64 residual.** The best
lever alone took 45 s. The combination is four columns a sigma, fp32 sigmas
with one fp64 sigma a column, the last atom's columns by translation, the
DIIS repair, and a history of 8. It takes 2089 MiB.

**The same combination suits a card with fp64 at 1/2, in another order.**
There almost all of the gain is the fp64 sigma over several columns. fp32
then adds an *estimated* 1.3 times on benzene and 1.6 at decapentaene's size.

**The longer DIIS history is left out.** Beside fp32 sigmas its 16 pairs saved
7 % of benzene's sigmas and no time, for 951 MiB.

"Today" is `amplitudes::solve` with the sigma's slabs held, 0.76 s a sigma.
The step itself gives its sigma less memory and takes 797.8 s
([`baseline.md`](baseline.md)).

## What is combined, and how the levers meet

| Lever | From | Here |
|---|---|---|
| What t alone gives, formed once; m columns a sigma | #7910 | Kept, at both precisions |
| fp32 sigmas of t − t_ref, one fp64 residual a column (`carry`) | #7911 | Kept |
| The last atom's three columns from the others' sum | #7859 | Kept, where all columns are solved |
| The DIIS Gram over the last update's squared norm (`gram`) | #7859 | Kept: no restart in any run here |
| A DIIS history of 16 | #7859 | Left out of the choice, measured below |
| Preconditioners | #7859 | Left out: no gain on benzene there |

- **One sigma at both precisions, #7910's.** Both pages wrote a sigma that
  holds what t gives. #7910's has the column axis and is the one a port writes
  first, so fp32 is the same code at another type. It is also faster in fp32:
  13.0 ms at m = 1 and 7.3 a column at m = 4, against 14.8 for #7911's, which
  cuts the ladder in 93 narrow tiles.
- **fp32 permutes by casts.** `fb_recipes::permute` takes f64 alone, so an
  fp32 one is a cast up, the permute and a cast down, in two arrays the fp64
  sigma lends. That was less code than a kernel. The passes that are not gemms
  then take 2.5 ms a column at m = 4, against 1.0 in the fp64 sigma: a third of
  the fp32 sigma.
- **The places share their fp64 sigma.** The bar where `carry` moves t_ref is
  not delicate, so a place under 1e-4 waits until no other is still above it,
  or until one is under 1e-6. Benzene's 39 fp64 sigma-columns came in 10
  sigmas, and the waiting cost no turn: the eight columns take 139, as `gram` alone
  does in `ccsd_solves.md`.
- **A column started by translation** has no zero start to difference from, so
  its first sigma is its fp64 one. Benzene's three took 1, 2 and 1 sigmas.

## One sigma

CUDA, the RTX 3080 (fp64 at 1/64 of fp32), cc-pVDZ / cc-pVDZ-JKFIT, the
frozen core on, ξ^x and the amplitudes from #7859's files. Seeded random R.
Error is the largest difference from `Sigma::apply` over its largest element,
the worst column; the bars are 1e-12 and, in fp32, 1e-5. Seconds are the mean
of three sigmas after an untimed one. No sigma here waits on the host; today's
waits five times.

**Benzene** (q 558, o 15, v 93); today 2.94e11 flops and 0.746 s:

| m | Precision | Device, MiB (at t + a turn) | Flops a column | Gemms, permutes, casts a sigma | Seconds a column | Of it without gemms | Error, σ2 / σ1 |
|---|---|---|---|---|---|---|---|
| 1 | fp64 | 160.5 + 85.2 | 1.01e11 | 98, 77, 0 | 0.2588 | 0.0019 | 4.3e-15 / 5.6e-15 |
| 1 | fp32 | 80.2 + 42.6 | 1.01e11 | 98, 77, 110 | 0.0130 | 0.0047 | 1.6e-7 / 1.9e-7 |
| 2 | fp64 | 160.5 + 170.5 | 7.65e10 | 102, 77, 0 | 0.1936 | 0.0013 | 4.3e-15 / 5.9e-15 |
| 2 | fp32 | 80.2 + 85.2 | 7.65e10 | 102, 77, 110 | 0.0100 | 0.0032 | 1.7e-7 / 1.6e-7 |
| 4 | fp64 | 160.5 + 340.9 | 6.44e10 | 110, 77, 0 | 0.1608 | 0.0010 | 4.3e-15 / 5.9e-15 |
| 4 | fp32 | 80.2 + 170.5 | 6.44e10 | 110, 77, 110 | 0.0073 | 0.0025 | 1.8e-7 / 2.2e-7 |
| 8 | fp64 | 160.5 + 681.8 | 5.84e10 | 126, 77, 0 | 0.1512 | 0.0009 | 4.3e-15 / 6.5e-15 |
| 8 | fp32 | 80.2 + 340.9 | 5.84e10 | 126, 77, 110 | 0.0062 | 0.0021 | 1.9e-7 / 2.2e-7 |

**Formaldehyde** (q 186, o 6, v 30); today 9.38e8 flops and 0.0104 s:

| m | Precision | Device, MiB (at t + a turn) | Flops a column | Gemms, permutes, casts a sigma | Seconds a column | Of it without gemms | Error, σ2 / σ1 |
|---|---|---|---|---|---|---|---|
| 1 | fp64 | 4.2 + 2.1 | 3.24e8 | 72, 51, 0 | 0.0038 | 0.0002 | 1.3e-15 / 2.0e-15 |
| 1 | fp32 | 2.1 + 1.1 | 3.24e8 | 72, 51, 84 | 0.0016 | 0.0003 | 1.6e-7 / 1.3e-7 |
| 4 | fp64 | 4.2 + 8.6 | 1.88e8 | 84, 51, 0 | 0.0015 | 0.0001 | 1.6e-15 / 2.0e-15 |
| 4 | fp32 | 2.1 + 4.3 | 1.88e8 | 84, 51, 84 | 0.0005 | 0.0001 | 1.6e-7 / 1.8e-7 |

## The solve

A variant is its precision, m and the DIIS history. "Sigmas a column" counts
sigma-columns; "sigmas" are the launches they came in. |r/D| and |r| are the
largest elements of A t^x + ξ^x formed afresh by the crate's fp64
`Sigma::apply` at the returned t^x. Δt is the largest element of t^x's
difference from today's in the same process; its bar is 1e-8. Device bytes
are the solve's own. One run a table, under the card's lock.

**Benzene**, eight columns (0, 1, 2, 18, 19, 20, 36, 38; none of them the last
atom's):

| Variant | Device, MiB | Sigmas a column, fp32 + fp64 | Sigmas | Flops, fp32 | Flops, fp64 | Waits | Seconds | Largest \|r/D\| | Largest \|r\| | Under 1e-9 | Largest \|Δt\| |
|---|---|---|---|---|---|---|---|---|---|---|---|
| today | 667.1 | 0 + 17.75 | 0 + 142 | 0 | 4.17e13 | 884 | 107.487 | 6.0e-10 | 2.8e-10 | 8 of 8 | — |
| `fp64:4:16` | 2670.6 | 0 + 16.25 | 0 + 33 | 0 | 8.40e12 | 52 | 22.259 | 2.7e-10 | 1.7e-10 | 8 of 8 | 1.6e-9 |
| **`fp32:4:8`** | 2089.2 | 16.38 + 1.00 | 35 + 2 | 8.55e12 | 5.2e11 | 58 | 3.127 | 2.7e-10 | 1.3e-10 | 8 of 8 | 1.2e-9 |
| `fp32:4:16` | 3040.1 | 15.25 + 1.00 | 31 + 2 | 7.89e12 | 5.2e11 | 52 | 3.236 | 2.7e-10 | 1.7e-10 | 8 of 8 | 1.6e-9 |
| `fp32:2:16` | 1655.3 | 15.25 + 1.00 | 61 + 4 | 9.33e12 | 6.1e11 | 86 | 4.006 | 2.7e-10 | 1.7e-10 | 8 of 8 | 1.6e-9 |

Today's flops are 142 times #7910's count of a sigma, and its waits are
#7910's. The sigmas' flops leave out the DIIS Gram's ("The history", below).

**Formaldehyde**, all 15 columns, the last atom's by translation:

| Variant | Device, MiB | Sigmas a column, fp32 + fp64 | Sigmas | Flops, fp32 | Flops, fp64 | Waits | Seconds | Largest \|r/D\| | Largest \|r\| | Under 1e-9 | Largest \|Δt\| |
|---|---|---|---|---|---|---|---|---|---|---|---|
| today | 17.0 | 0 + 21.33 | 0 + 320 | 0 | 3.0e11 | 1980 | 3.079 | 4.9e-10 | 2.8e-10 | 15 of 15 | — |
| `fp64:4:16` | 49.1 | 0 + 15.20 | 0 + 59 | 0 | 4.3e10 | 98 | 0.422 | 2.7e-10 | 2.4e-10 | 15 of 15 | 2.4e-9 |
| **`fp32:4:8`** | 41.6 | 16.20 + 1.00 | 62 + 4 | 4.6e10 | 2.9e9 | 105 | 0.260 | 5.7e-10 | 3.3e-10 | 15 of 15 | 1.3e-9 |
| `fp32:4:16` | 57.5 | 14.20 + 1.00 | 55 + 4 | 4.0e10 | 2.9e9 | 98 | 0.219 | 2.7e-10 | 2.4e-10 | 15 of 15 | 2.4e-9 |
| `fp32:2:16` | 32.2 | 14.20 + 1.00 | 108 + 8 | 5.0e10 | 3.6e9 | 159 | 0.261 | 2.7e-10 | 2.4e-10 | 15 of 15 | 2.4e-9 |

**Benzene, all 39 columns**, each lever alone beside the combination (the
alone rows are their pages'):

| Run | Device, MiB | Sigma-columns, fp32 + fp64 | Seconds | Against today | Largest \|r/D\| | Under 1e-9 |
|---|---|---|---|---|---|---|
| today, inside the step | — | 0 + 706 | 797.8 | — | — | — |
| today with the slabs held, *derived* | 667.1 | 0 + 706 | 537 | 1 | — | — |
| #7859 alone, `gram+start+space16` | 904.8 | 0 + 587 | 457.0 | 1.2 | 8.8e-10 | 39 of 39 |
| #7910 alone, m = 4 | 1719.7 | 0 + 706 | 119.7 | 4.5 | 6.0e-10 | 39 of 39 |
| #7911 alone, `carry1e-5` over today's fp64 sigma | 927.5 | 667 + 39 | 45.0 | 12 | 6.0e-10 | 39 of 39 |
| **`fp32:4:8`** | 2089.2 | 602 + 39 | 14.507 | 37 | 3.6e-10 | 39 of 39 |

- The three factors multiply to 63, and the combination reaches 37: the turn
  beside the sigma takes the same time under every lever.
- Its sigmas are 153 in fp32 and 10 in fp64, 3.89e13 and 2.5e12 flops. Its
  largest |r| is 1.7e-10, its waits 270, and 11.8 GB move.
- Forming what t gives is 0.15 s more, once, and its cast 0.5 ms. Neither is
  in the seconds above.
- Today's t^x was compared on the eight columns only. All 39 are held by
  their residuals.

Of the 14.5 s, the 39 fp64 sigma-columns are about 6.3, the 602 fp32 ones
4.4, and the turns' rest 3.8 (derived from "One sigma").

**In the Hessian.** With 14.5 s in place of the step's 797.8, benzene's
1208.7 s would be about 425, *derived*. The step itself was not rerun. The
496 s in the issue is an A100's, where nothing was run.

## What the combination settles

**The history: 8.** A ring of 16 takes another 238 MiB a column.

- With fp32 sigmas on benzene it gave 3.24 s against 3.13. It saves 9 of 139
  sigma-columns there, and its Gram costs twice as much fp64 work.
- The ring forms the whole Gram each turn, 2 k² (o²v² + ov) flops at k pairs,
  and not the new row alone as `ccsd_solves.md` says. That is 1.0e9 flops at
  16: 2.3 ms on this card, and nothing at fp64 = 1/2.
- At 2 GiB it costs m = 2 in place of 4, and that is slower: 4.01 s.
- On formaldehyde it does pay, 0.219 s against 0.260, where bytes are free.
  `[ccsd] diis_space` already sets it, so a port has no choice to build in.

**The width: 4, or 2 where memory is short.** `fp32:2:8` would take 1180 MiB
and about 17 s for the 39 columns, both *derived*.

**The bytes of both precisions**, benzene at `fp32:4:8`, MiB:

| | Once | At m = 4 |
|---|---|---|
| fp64 sigma: blocks at t, a turn | 160.5 | 340.9 |
| fp32 sigma: blocks at t, a turn | 80.2 | 170.5 |
| The places: t, ξ, R, σ and the ring; r and the DIIS result | 29.7 | 1188.5 |
| What fp32 adds to the places: t_ref, and R and σ in fp32 | | 119 |
| **In all** | **270** | **1819** |

That is 41 MiB past the step's default 2 GiB. The two turns never run
together, so a port can lay the fp32 one over the fp64 one: 1919 MiB,
*derived*. It then needs an fp32 `permute`, since the casts work in that space.

## Which conclusion holds where

Estimates, not measurements, for 5 TF/s of dgemm (`ccsd_columns.md`'s
assumption) and 10 of sgemm. Beside the flops they charge this card's 5.7 ms a
turn and the sigma's seconds without gemms, which a faster card would lower.
Benzene's 39 columns:

| Steps taken | Flops' seconds | The rest | In all | Device, MiB |
|---|---|---|---|---|
| today, slabs held | 42 | up to 59 | up to 101 | 667 |
| The sigma at m = 1 | 14.2 | 5.6 | 20 | 573 |
| m = 4 | 9.2 | 5.0 | 14 | 1720 |
| and translation, `gram` | 8.4 | 4.5 | 13 | 1720 |
| and fp32 (`fp32:4:8`) | 4.4 | 5.4 | 10 | 2089 |
| or a history of 16 in place of fp32 | 7.8 | 4.2 | 12 | 2671 |

- **On the RTX 3080** fp32 is the largest lever, and comes straight after the
  sigma at m = 1.
- **At fp64 = 1/2** the sigma at t and the column axis are most of the gain.
  fp32 is worth about 3 s on benzene, for 370 MiB. A history of 16 is worth
  about 1 s, for 951.
- **fp32's worth there grows with the molecule.** At decapentaene's size
  (q 976, o 26, v 164) a column of a sigma at m = 4 is about 1.5e12 flops and
  the turn's rest about 50 ms. A turn would go from about 0.37 to 0.23 s, 1.6
  times, and its 69 columns save two to three minutes.
- **An 80 GB card** holds m = 4 at that size: each column takes about 3.4 GiB
  in fp64 (`ccsd_columns.md`) and 4.1 with fp32. A history of 16 would add
  2.2 a column. So the bytes should buy width and fp32 before history.
- **The turn's rest comes next on every card.** On benzene it is 3.8 of 14.5 s
  here and about half of the estimate there. Each turn sends a 15.6 MB update
  down to take two norms: 0.9 s of host time and most of the 11.8 GB.

## What a port should do, in order

Gains are for benzene's 39 columns, one step on top of the last. "3080" is
measured unless marked; "1/2" is the estimate above.

| | Step | Gain, 3080 | Gain, fp64 at 1/2 | Device bytes, benzene |
|---|---|---|---|---|
| 1 | The fp64 sigma with what t gives held, at m = 1, and the step's `sizing` changed to grant it | 798 → about 190 s, *derived* | up to 101 → 20 s | 573 MiB, 125 more than the step's solve has now |
| 2 | The column axis, m from the grant, 2 to 4 | → 119.7 s | → 14 s | +382 a column |
| 3 | The last atom's columns from three running sums; the DIIS pivot test made relative, in `fb-recipes` | 9 % of the sigma-columns | → 13 s | none; 47 MiB of host |
| 4 | The update's norms on the card | up to about 2 s, *derived* | the same | none |
| 5 | The sigma generic in its precision, with an fp32 `permute`, and `carry` with the shared fp64 sigma | → 14.5 s without step 4 | → 10 s; 1.6 times at decapentaene's size | +370, or +199 with the turns overlaid |

- Steps 1 and 2 are the whole case for the target cards on a molecule of
  benzene's size. Step 5 waits for molecules whose turn is mostly flops. On a
  card like the RTX 3080 it goes straight after step 1.
- Step 3's two parts do not depend on the others.
- Step 5 forms no fp64 residual at its last t. A port that wants that check in
  the loop pays a second fp64 sigma a column: 6.3 s here, 0.5 s at 1/2.
- Nothing here covers several GPUs, or blocks that do not fit on the card.

## What is copied, and what is not covered

- `sigma.rs` is `ccsd_columns/sigma.rs` at eb65dbc70, made generic in its
  precision. A `#[path]` cannot do that: that file is f64 throughout.
- `solver.rs` is `ccsd_columns/solver.rs` there, with `ccsd_fp32/solver.rs`'
  `Carry` and `ccsd_solves/solver.rs`' scaled Gram. What those copied from the
  crates is named in them.
- `Input` is `ccsd_solves/levers.rs` by `#[path]`.

Runs at 84ca8a60d, which the rebase made 1844a4c69 with no change to these
sources, on the RTX 3080, 2027-01-02. The 39 columns ran at that
commit, the other tables on the same sources before it; benzene's sigma table
ran before the lent arrays grew to q o v, which changes nothing on benzene.
HIP was not run, nor any card with fp64 at 1/2.

```bash
export FB_RUST_BUILD_DIR=$PWD/build-cuda
(cd experimental/hessian_levers && cargo build --locked --release --bin ccsd_combined)
X=experimental/hessian_levers/target/release/ccsd_combined
bash -c '. devtools/lib.sh && with_gpu_card cuda '"$X"' sigma <dir> 1,2,4,8'
bash -c '. devtools/lib.sh && with_gpu_card cuda '"$X"' solve <dir> today,fp64:4:16,fp32:4:8,fp32:4:16,fp32:2:16 0,1,2,18,19,20,36,38'
bash -c '. devtools/lib.sh && with_gpu_card cuda '"$X"' solve <dir> fp32:4:8 all'
```

`<dir>` is what `ccsd_solves xi` writes.
