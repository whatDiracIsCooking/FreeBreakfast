# `ccsd_columns`: DF-CCSD's right sigma over several columns at once

Issue #7910. `ccsd_hessian_amplitudes` solves A t^x = −ξ^x one column at a
time, one right sigma a turn: 706 sigmas and 798 s of benzene's 1209 s
([`baseline.md`](baseline.md)). This prototype (`src/bin/ccsd_columns/`)
writes the sigma over m columns at once and solves m columns over it, each
with its own DIIS ring and its own stop.

**All 39 of benzene's columns take 120 s at m = 4, against 537 s today
(derived from eight columns), with the same 706 sigmas and every column
under 1e-9.** On eight columns in one process it is 108 s to 24 s. Two things make it,
and the larger is not the grouping:

- **2.8 times** from forming once what the amplitudes alone give. It holds
  at m = 1, in 95 MiB less than today.
- **1.6 times** more from four columns a sigma, for 1.1 GiB. Eight columns
  add 6 % over four and take another 1.5 GiB.

The DIIS rings bound m before the sigma does: 238 of each column's 382 MiB.

"Today" on this page is `amplitudes::solve` with the sigma's two slabs held,
0.76 s a sigma. The step itself gives its sigma less memory and takes 1.12 s
([`ccsd_solves.md`](ccsd_solves.md), "The sigma's own memory"). That
difference is not this lever's.

## The sigma

`src/bin/ccsd_columns/sigma.rs`, from `docs/eom_ccsd.md`, "The right sigma":
one GPU, every block resident. Two changes, kept apart in every table:

**What t alone gives is formed once** (the row m = 1 against today).

- Z, W, X, Y and F′ are formed at the start and held. Today's right phase
  forms the first four again in every sigma.
- `B̃ˣ_ac = −Σ_l R_l^a B_lc`, so each doubles term through it is R1 times a
  tensor of t alone. Those terms go into one o³ v array at the start:

  ```text
  H_lijb = Σ_kc [(ki|lc)~ t_kj^cb + (kj|lc)~ t_ki^bc] − Σ_cd t_ij^cd (lc|bd)~
  Ŝ_ij^ab += Σ_l R_l^a H_lijb
  ```

  Its last term is the whole mixed ladder, two of today's three tile gemms.
  So `B̃ˣ_vv` is never formed or held.
- σ2 is `Ŝ + P Ŝ`, so two terms that are each other's transpose under P are
  one term, doubled: the quadratic parts of X and Y, and the two halves of
  `(ai|bj)ˣ`. With u(R) formed whole, o³ v³ gemms go from 15 to 4.
- F̃ˣ and the first-order blocks are formed on the card. Today they go
  through the host: 5 waits a sigma today, none here.

**The columns are an axis of the gemms** (m against m = 1). One ladder tile
serves all m columns. The other gemms do the same flops a column in m times
fewer launches, except four a column where x would lie between the gemm's
axes (W's and F′_oo's R2 terms, F′ˣ_vv's t2 term, Φᴿ_vv).

It is fp64 only. `gemm` is generic over `T: Blas`, but `fb_recipes`'
`permute`, which a sigma calls 77 times on benzene, takes f64 alone. #7912
would need an fp32 permute, or a cast on each side of this one.

## Measured: one sigma

CUDA, the RTX 3080 (fp64 at 1/64 of fp32), cc-pVDZ / cc-pVDZ-JKFIT, frozen
core on, the crates at e33a4f5ff, ξ^x and the amplitudes from #7859's files.
R is seeded and random, R2 with the pair symmetry. Error is the largest
difference from `Sigma::apply` over its largest element, the worst of the m
columns; the bar is 1e-12. Seconds are the mean of three sigmas after an
untimed one. The flops are the gemms': today's are derived from its
contractions and leave out its first-order dress, the others are counted.

**Benzene** (q 558, o 15, v 93), ladder blocks of 15 in both:

| m | Device, MiB (held at t + a turn) | Flops a column | Gemms, permutes a sigma | Waits | Seconds a column | Of it at the dgemm rate | Error |
|---|---|---|---|---|---|---|---|
| today | 370.0 | 2.94e11 | not counted | 5 | 0.759 | 0.676 | — |
| 1 | 160.5 + 85.2 | 1.01e11 | 98, 77 | 0 | 0.263 | 0.232 | 3.5e-15 |
| 2 | 160.5 + 170.5 | 7.65e10 | 102, 77 | 0 | 0.195 | 0.176 | 4.2e-15 |
| 4 | 160.5 + 340.9 | 6.44e10 | 110, 77 | 0 | 0.163 | 0.148 | 4.6e-15 |
| 8 | 160.5 + 681.8 | 5.84e10 | 126, 77 | 0 | 0.154 | 0.134 | 4.6e-15 |

**Formaldehyde** (q 186, o 6, v 30), ladder blocks of 6 in both:

| m | Device, MiB (held at t + a turn) | Flops a column | Gemms, permutes a sigma | Waits | Seconds a column | Of it at the dgemm rate | Error |
|---|---|---|---|---|---|---|---|
| today | 12.1 | 9.38e8 | not counted | 5 | 0.0104 | 0.0026 | — |
| 1 | 4.2 + 2.1 | 3.24e8 | 72, 51 | 0 | 0.0038 | 0.0009 | 1.1e-15 |
| 2 | 4.2 + 4.3 | 2.33e8 | 76, 51 | 0 | 0.0022 | 0.0006 | 2.1e-15 |
| 4 | 4.2 + 8.5 | 1.88e8 | 84, 51 | 0 | 0.0015 | 0.0005 | 2.1e-15 |
| 8 | 4.2 + 17.1 | 1.65e8 | 100, 51 | 0 | 0.0013 | 0.0005 | 2.1e-15 |

The dgemm rate is a large square gemm's in the same process: 434 GF/s on
benzene, 365 on formaldehyde. With every gemm skipped, benzene's sigma takes
1.9 ms a column at m = 1 and 1.0 at m = 4. The start is 0.146 s and 4.2e10
flops on benzene, against 0.061 s today, once for all columns.

**Where benzene's flops go**, a column:

| Part | Today | m = 1 | m = 4 | m = 8 | m → ∞ |
|---|---|---|---|---|---|
| Ladder tiles | 1.45e11 | 4.8e10 | 1.2e10 | 6.0e9 | 0 |
| Ladder contractions | 3.9e10 | 2.0e10 | 2.0e10 | 2.0e10 | 2.0e10 |
| The rest | 1.10e11 | 3.3e10 | 3.3e10 | 3.3e10 | 3.3e10 |

`ccsd_solves.md` puts today's ladder at 1.2e11 flops. It is 1.84e11: three
tile gemms and two contractions a block pair (`LadderPhase::slice`), not two
and one.

## Measured: the solve

Each place is today's loop: Jacobi from zero, a DIIS history of 8, the stop
at 1e-9 in the update. A place whose column has converged takes the next
one, whose first step needs no sigma. When no column is left the sigma
narrows. Device bytes are the sigma's and the places'. |r/D| and |r| are of
A t^x + ξ^x formed afresh by `Sigma::apply` at the returned t^x. Error is
t^x's against the first row's.

**Formaldehyde**, all 15 columns:

| m | Device, MiB | Sigmas a column | Sigmas (columns in each, mean) | Waits | Seconds a sigma-column | Seconds | Largest \|r/D\| | Largest \|r\| | Under 1e-9 | Error |
|---|---|---|---|---|---|---|---|---|---|---|
| today | 17.0 | 21.33 | 320 (1) | 1980 | 0.0096 | 3.066 | 4.9e-10 | 2.8e-10 | 15 of 15 | — |
| 1 | 11.8 | 21.33 | 320 (1) | 365 | 0.0036 | 1.141 | 4.9e-10 | 2.8e-10 | 15 of 15 | 6.8e-15 |
| 2 | 18.9 | 21.33 | 171 (1.87) | 214 | 0.0022 | 0.718 | 4.9e-10 | 2.8e-10 | 15 of 15 | 7.8e-15 |
| 4 | 33.1 | 21.33 | 86 (3.72) | 125 | 0.0015 | 0.491 | 4.9e-10 | 2.8e-10 | 15 of 15 | 8.4e-15 |
| 8 | 61.5 | 21.33 | 45 (7.11) | 79 | 0.0015 | 0.467 | 4.9e-10 | 2.8e-10 | 15 of 15 | 6.5e-15 |

**Benzene**, eight columns (0, 1, 2, 18, 19, 20, 36, 38, as
`ccsd_solves.md`), all in one process:

| m | Device, MiB | Sigmas a column | Sigmas (columns in each, mean) | Waits | Seconds a sigma-column | Seconds | Largest \|r/D\| | Largest \|r\| | Under 1e-9 | Error |
|---|---|---|---|---|---|---|---|---|---|---|
| today | 667.1 | 17.75 | 142 (1) | 884 | 0.761 | 108.0 | 6.0e-10 | 2.8e-10 | 8 of 8 | — |
| 1 | 572.5 | 17.75 | 142 (1) | 166 | 0.269 | 38.2 | 6.0e-10 | 2.8e-10 | 8 of 8 | 2.0e-14 |
| 2 | 954.9 | 17.75 | 72 (1.97) | 95 | 0.202 | 28.6 | 6.0e-10 | 2.8e-10 | 8 of 8 | 1.9e-14 |
| 4 | 1719.7 | 17.75 | 38 (3.74) | 58 | 0.171 | 24.3 | 6.0e-10 | 2.8e-10 | 8 of 8 | 1.9e-14 |
| 8 | 3249.2 | 17.75 | 20 (7.10) | 37 | 0.161 | 22.8 | 6.0e-10 | 2.8e-10 | 8 of 8 | 1.9e-14 |

**Benzene, all 39 columns**, m = 4, the widest here within the step's
default 2 GiB:

| Run | Device, MiB | Sigmas a column | Sigmas (columns in each, mean) | Waits | Seconds a sigma-column | Seconds | Largest \|r/D\| | Largest \|r\| | Under 1e-9 |
|---|---|---|---|---|---|---|---|---|---|
| today, inside the step ([`baseline.md`](baseline.md)) | — | 18.10 | 706 (1) | — | 1.130 | 797.8 | — | — | — |
| today with the slabs held, *derived*: 706 × 0.761 s | 667.1 | 18.10 | 706 (1) | — | 0.761 | 537 | — | — | — |
| m = 4 | 1719.7 | 18.10 | 182 (3.88) | 292 | 0.169 | 119.7 | 6.0e-10 | 2.8e-10 | 39 of 39 |

- Each column takes the same turns at every m and as today, so grouping
  costs no sigma. Each also restarts its DIIS once, for the reason
  `ccsd_solves.md` gives.
- The sigmas are not always full: a batch's columns end at different turns
  (18 to 21), and the last ones leave places empty.
- Beside its sigma a column's turn takes 6 to 8 ms: the Jacobi step, the
  DIIS, the update down (15.6 MB) and its norm. Host seconds outside waits
  and launches are 1.1 of the 39 columns' 120. They move 12.8 GB, 18 MB a
  sigma-column.

## Device bytes against m

Benzene, MiB. A column is 14.9:

| | Once | A column of m |
|---|---|---|
| The sigma's blocks at t: B̃, its transposes, Z, and six o² v² | 160.5 | |
| The sigma's turn: four o² v², and 26 of B̃ˣ and Zᴿ | | 85.2 |
| The solve's r and DIIS result | 29.7 | |
| A place's t and ξ, its R and σ | | 59.5 |
| Its DIIS ring, 8 pairs | | 237.9 |
| **In all** | **190** | **382** |

- So 2 GiB holds m = 4 and a 10 GiB card at most 26. A history of 16 pairs (`gram+space16` of
  `ccsd_solves.md`) adds another 238 a column, and 2 GiB then holds m = 2. #7912 has to choose between the longer history, worth about 8 % of
  the sigmas, and the wider sigma.
- At m = 1 the solve needs 125 MiB more than the 447.6 the step runs
  today's at. A port has to change the step's `sizing` too, as item 1 of
  `ccsd_solves.md` does.

## What holds on which card

Seconds at the dgemm rate are the flops' part. What is left is launches,
waits, transfers, and the gemms' shortfall from a large square one's rate,
so it is an upper bound on the first three. Benzene, a column of a sigma:

| | Flops | Their seconds on the 3080 | The rest, seconds |
|---|---|---|---|
| today | 2.94e11 | 0.676 | 0.083 |
| m = 1 | 1.01e11 | 0.232 | 0.031 |
| m = 4 | 6.44e10 | 0.148 | 0.015 |
| m = 8 | 5.84e10 | 0.134 | 0.019 |

- **On the RTX 3080** benzene is bound by flops, and the whole gain is
  fewer flops: 2.9 times fewer at m = 1, 1.56 more at m = 4. Grouping gains
  here because the tile is shared, not because launches are.
- **On a card with fp64 at 1/2** the flop counts are the same and the
  rest falls by about as much (2.7 times at m = 1, 5.5 at m = 4), so the
  gain should hold whichever part dominates. At an assumed 5 TF/s of dgemm a
  column would be at most 0.14 s today, 0.051 at m = 1 and 0.028 at m = 4,
  *derived*, not measured. The turn's 6 to 8 ms beside the sigma then
  matters. The update's trip to the host is part of it, and only its norms
  need that trip.
- **Formaldehyde** is bound by launches and waits even here: flops are a
  quarter of today's sigma. Its gain, 3.1 s to 0.49, is mostly those.
- **Larger molecules gain less from grouping.** Only the tile is shared, and
  its share falls as q / o². At decapentaene's size (q 976, o 26, v 164) four
  columns would save 1.4 times the flops and any number at most 1.6, against
  1.56 and 1.9 on benzene, *derived*. Each column of m would take about
  3.4 GiB. Forming the blocks at t once keeps its gain, at
  least 2.7 times the flops there, *derived*.

## What a port should take

1. **The sigma at m = 1**: the blocks at t held, H, and the doubled terms.
   It is 2.8 times faster in less memory than today's held sigma, and a
   solve of one column keeps the loop as it is. EOM's Davidson uses the same
   sigma and should gain as much a product; that was not run.
2. **Then the column axis**, with m from what the grant leaves, 2 to 4. Past
   4 the bytes buy 6 %.

Not covered: several GPUs, and B̃_vv or the o² v² blocks not resident, which
is where a molecule larger than these goes. Today's sigma streams B̃_vv. H
and the doubled terms do not rest on residence, but X and Y held are two
more o² v². HIP was not run.

## What is copied

At e33a4f5ff: `Solver::update` of `cc/gpu/src/ccsd/hessian/amplitudes.rs`
and `DiisRing::extrapolate` with `Diis`' cursor of
`recipes/gpu/src/diis/ring.rs` (`solver.rs`); `fb_core::testing`'s splitmix64
stream (`main.rs`). The sigma is new code; the dressing at t is the crate's
`DressPhase`. `Input` is `ccsd_solves`' `levers.rs` by `#[path]`.

```bash
export FB_RUST_BUILD_DIR=$PWD/build-cuda
(cd experimental/hessian_levers && cargo build --locked --release --bin ccsd_columns)
X=experimental/hessian_levers/target/release/ccsd_columns
bash -c '. devtools/lib.sh && with_gpu_card cuda '"$X"' sigma <dir> 1,2,4,8'
bash -c '. devtools/lib.sh && with_gpu_card cuda '"$X"' solve <dir> today,1,2,4,8 0,1,2,18,19,20,36,38'
bash -c '. devtools/lib.sh && with_gpu_card cuda '"$X"' solve <dir> 4 all'
```

`<dir>` is what `ccsd_solves xi` writes.
