# `ccsd_fp32`: DF-CCSD's first-order solves with fp32 sigmas

Issue #7911. `ccsd_hessian_amplitudes` solves A t^x = −ξ^x with one fp64
right sigma a turn. This prototype (`src/bin/ccsd_fp32/`) writes that sigma
at either precision and solves with fp32 sigmas and as few fp64 ones as it
can.

**One fp64 sigma a column is enough.** Benzene's 39 columns take 17.10 fp32
sigmas and 1.00 fp64 one each, against today's 18.10 fp64. The turns are
today's, and every column is under 1e-9 in its true fp64 residual.

**For the target cards: not worth porting yet.** The fp64 sigma with what t
alone gives held ([`ccsd_columns.md`](ccsd_columns.md)) comes first. Over it,
at fp64 = ½ fp32, this lever is worth at most 1.9 times, and an *estimated*
1.6 on benzene, about 6 s of a whole Hessian. It is a later step, for
molecules whose sigma is all flops.

**On the RTX 3080 the answer is the opposite**, since its fp64 runs at 1/64:
the 39 columns take 45 s against 538 (derived), and most of the 45 is the
39 fp64 sigmas.

"Today" is `amplitudes::solve` with the sigma's slabs held, 0.76 s a sigma.
At the step's own cut a sigma is about 50 % slower, for a reason that is not
this lever's ([`ccsd_solves.md`](ccsd_solves.md), "The sigma's own memory").

## The schemes

A is linear, so the residual at t is

```text
r(t) = r(t_ref) + A (t − t_ref),     r(0) = ξ
```

and an fp32 sigma of the difference is wrong by fp32's rounding of the
difference, not of t. t, ξ, the residual, the Jacobi step and DIIS are fp64
in every scheme.

| Name | What |
|---|---|
| `today` | `amplitudes::solve` itself |
| `copy` | The copied loop, every sigma today's |
| `switch<bar>` | fp32 from t_ref = 0 until the update is under the bar or stops falling, then fp64 |
| `refine<bar>` | Iterative refinement: once the update is under the bar, t_ref ← t and its residual by one fp64 sigma, then fp32 again, DIIS begun afresh |
| `carry<bar>` | `refine` with the DIIS history kept |
| `own-…` | The fp64 sigmas by this binary's sigma in place of today's |

**`carry1e-5` is the one to keep.** `refine` needs as few fp64 sigmas but
0.6 to 0.7 more fp32 ones a column, for the lost history. `switch` needs 5.75
fp64 ones on benzene: it must finish from fp32's floor in fp64.

The bar is not delicate. Once t_ref has moved, a sigma's error is about 2e-7
of the difference, so a bar of 1e-4 leaves some 1e-11 and any bar above
fp32's floor does. On formaldehyde 1e-4, 1e-5 and 1e-6 take the same sigmas.

The scheme forms no fp64 residual at its last t. The true residuals below
were formed outside the solve, and all pass. A port that wants the check in
the loop pays a second fp64 sigma a column.

**fp32 does not make the DIIS restart worse.** Each column restarts once, as
today. On formaldehyde's 15 columns and benzene's eight, `carry1e-5` takes
each column's own turns, restarts at the same one, and every turn's update is
within 7 % of the all-fp64 loop's.

## The sigma

`src/bin/ccsd_fp32/sigma.rs`, from `docs/eom_ccsd.md`, "The right sigma",
over the guard's `gemm`, generic in the precision: one GPU, every block
resident. What t alone gives is formed once in fp64 and cast. That is the
same idea as `ccsd_columns.md`'s sigma, found separately, and its gain
is not this lever's: `own-copy` shows it apart.

`fb_recipes`' `permute` takes f64 alone. So R is permuted into its five
layouts in fp64 and cast down, every gemm reads its operands as they lie,
and the results are cast up and permuted in fp64. These are passes over
o² v² elements, with no fp64 arithmetic that matters even at 1/64.

Seeded random R, R2 with the pair symmetry. Error is the largest difference
from `Sigma::apply` over its largest element, doubles / singles. Seconds are
the third of three calls:

| Molecule | Sigma | Flops | Held at t + a turn, MiB | Seconds | Error | Bar |
|---|---|---|---|---|---|---|
| formaldehyde | today | 9.38e8 (`ccsd_columns.md`) | — | 0.0104 | — | |
| | own, fp64 | 2.95e8 | 6.1 + 3.8 | 0.0056 | 6.0e-15 / 7.2e-15 | 1e-12 |
| | own, fp32 | 2.95e8 | 3.0 + 1.9 | 0.0016 | 1.4e-7 / 1.6e-7 | 1e-5 |
| benzene | today | 2.94e11 (`ccsd_columns.md`) | — | 0.7588 | — | |
| | own, fp64 | 9.22e10 | 242.0 + 189.7 | 0.2823 | 8.4e-15 / 8.7e-15 | 1e-12 |
| | own, fp32 | 9.22e10 | 121.0 + 94.8 | 0.0155 | 2.0e-7 / 1.3e-7 | 1e-5 |

The start is 0.20 s on benzene and its cast 1 ms, once for all columns. It
needs the fp64 set's 242 MiB while it runs.

## Measured: the solve

CUDA, the RTX 3080, cc-pVDZ / cc-pVDZ-JKFIT, the frozen core on, the crates
at 8c63b18e9, ξ^x and the amplitudes from #7859's files. One run a row, under
the card's lock, each table in one process. |r/D| and |r| are the largest
elements of A t^x + ξ^x formed afresh by `Sigma::apply` in fp64 at the
returned t^x. Error is t^x's against today's, over its largest element.

Device bytes are the solve's own. An fp32 row counts today's solve, the fp32
sigma and three columns. An `own` row still counts today's sigma, which the
process holds for the checks. Without it, *derived*, `own-copy` is 744 MiB on
benzene and `own-carry1e-5` 989.

**Formaldehyde**, all 15 columns:

| Variant | fp32 sigmas a column | fp64 | Device, MiB | Seconds a sigma, fp32 / fp64 | Seconds | Largest \|r/D\| | Largest \|r\| | Under 1e-9 | Error |
|---|---|---|---|---|---|---|---|---|---|
| `today` | 0 | 21.33 | 17.0 | — | 3.057 | 4.9e-10 | 2.8e-10 | 15 of 15 | — |
| `copy` | 0 | 21.33 | 17.0 | — / 0.0092 | 2.995 | 4.9e-10 | 2.8e-10 | 15 of 15 | 0 |
| `switch1e-6` | 12.20 | 9.13 | 22.7 | 0.0018 / 0.0096 | 1.694 | 4.9e-10 | 2.8e-10 | 15 of 15 | 2.4e-10 |
| `switch1e-7` | 14.27 | 7.27 | 22.7 | 0.0014 / 0.0092 | 1.368 | 5.1e-10 | 2.9e-10 | 15 of 15 | 8.1e-9 |
| `refine1e-5` | 21.07 | 1.00 | 22.7 | 0.0015 / 0.0095 | 0.658 | 4.6e-10 | 2.9e-10 | 15 of 15 | 2.5e-9 |
| `carry1e-4` | 20.33 | 1.00 | 22.7 | 0.0015 / 0.0101 | 0.670 | 5.2e-10 | 2.9e-10 | 15 of 15 | 2.4e-10 |
| `carry1e-5` | 20.33 | 1.00 | 22.7 | 0.0015 / 0.0103 | 0.682 | 4.9e-10 | 2.8e-10 | 15 of 15 | 9.3e-11 |
| `carry1e-6` | 20.33 | 1.00 | 22.7 | 0.0015 / 0.0104 | 0.683 | 4.9e-10 | 2.8e-10 | 15 of 15 | 2.4e-10 |
| `own-copy` | 0 | 21.33 | 26.9 | — / 0.0051 | 1.680 | 4.9e-10 | 2.8e-10 | 15 of 15 | 5.5e-14 |
| `own-carry1e-5` | 20.33 | 1.00 | 32.6 | 0.0015 / 0.0050 | 0.578 | 4.9e-10 | 2.8e-10 | 15 of 15 | 9.9e-11 |

**Benzene**, the eight columns of `ccsd_solves.md` (0, 1, 2, 18, 19, 20, 36,
38):

| Variant | fp32 sigmas a column | fp64 | Device, MiB | Seconds a sigma, fp32 / fp64 | Seconds | Largest \|r/D\| | Largest \|r\| | Under 1e-9 | Error |
|---|---|---|---|---|---|---|---|---|---|
| `today` | 0 | 17.75 | 667.1 | — | 108.551 | 6.0e-10 | 2.8e-10 | 8 of 8 | — |
| `switch1e-7` | 12.25 | 5.75 | 927.5 | 0.0153 / 0.765 | 37.492 | 6.0e-10 | 2.8e-10 | 8 of 8 | 1.4e-9 |
| `refine1e-5` | 17.38 | 1.00 | 927.5 | 0.0148 / 0.785 | 9.084 | 4.6e-10 | 2.2e-10 | 8 of 8 | 3.6e-9 |
| `carry1e-5` | 16.75 | 1.00 | 927.5 | 0.0148 / 0.793 | 9.115 | 6.0e-10 | 2.8e-10 | 8 of 8 | 2.4e-10 |
| `own-copy` | 0 | 17.75 | 1098.8 | — / 0.285 | 41.220 | 6.0e-10 | 2.8e-10 | 8 of 8 | 3.1e-14 |
| `own-carry1e-5` | 16.75 | 1.00 | 1359.2 | 0.0148 / 0.300 | 5.164 | 6.0e-10 | 2.8e-10 | 8 of 8 | 2.4e-10 |

**Benzene, all 39 columns:**

| Run | fp32 sigmas | fp64 sigmas | Device, MiB | Seconds | Largest \|r/D\| | Largest \|r\| | Under 1e-9 |
|---|---|---|---|---|---|---|---|
| today, inside the step ([`baseline.md`](baseline.md)) | 0 | 706 | — | 797.8 | — | — | — |
| today with the slabs held, *derived*: 706 × 0.762 s | 0 | 706 | 667.1 | 538 | — | — | — |
| `carry1e-5` | 667 | 39 | 927.5 | 44.965 | 6.0e-10 | 2.8e-10 | 39 of 39 |

Of the 45 s, 31 are the 39 fp64 sigmas and 10 the 667 fp32 ones. The same
with `own`'s fp64 sigma would be about 26 s, *derived*.

**This card's gain splits in two.** From `today` to `own-copy` is 2.6 times,
fewer flops, and holds on any card. From `own-copy` to `own-carry1e-5` is 8
times, the precision, and is this card's: its fp32 sigma is 18 times faster
than its fp64 one.

## A card with fp64 at 1/2

**Break-even.** With ρ the fp64 sigma's seconds over the fp32 one's, `carry`
wins where ρ > n₃₂ / (n − n₆₄), n today's sigmas. Here that is 667 / (706 −
39) = **1.00**, since it adds no turn: any card whose fp32 is faster gains
something. With a second fp64 sigma a column as the check it is 1.06.

**The bound at ρ = 2**, in fp64 sigmas a column over the 39 columns:

| | fp64 sigmas' worth a column | Gain over the same sigma at fp64 |
|---|---|---|
| all fp64 | 18.10 | 1 |
| `carry` | 17.10 / 2 + 1 = 9.55 | 1.90 |
| `carry` with the check | 10.55 | 1.72 |

**An estimate for benzene, not a measurement.** Beside its sigma a turn takes
5.3 ms here (the Jacobi step, DIIS, the update down and its norm), and no
precision changes that. At `ccsd_columns.md`'s assumed 5 TF/s of dgemm and
twice that in fp32, over the same sigma's 9.22e10 flops:

| | Sigmas, a column | The turns' rest | A column | 39 columns |
|---|---|---|---|---|
| `own`, all fp64 | 334 ms | 101 ms | 0.43 s | 17 s |
| `own-carry1e-5` | 176 ms | 101 ms | 0.28 s | 11 s |

That is 1.6 times and 6 s. A faster card shrinks the sigmas alone, so the
gain falls. Launches, casts and fp64 permutes are left out, and they lower
it further. Columns sharing a sigma (`ccsd_columns.md`) have fewer flops each,
so they leave less to gain too, and they compete for the same bytes.

**What it costs there.** Benzene takes 260 MiB more: the fp32 sigma's
216, which is some twenty o² v² and two n_aux v² in fp32 and one v³, and
three fp64 columns. No host bytes and no transfer: this sigma has no host
wait. A port also needs the sigma generic in its precision, and an fp32
`permute` or the casts used here.

**So, for #7863:**

1. Port the fp64 sigma with what t alone gives held. That is the gain that
   carries.
2. Then take the update's norms on the card, since the turn's rest comes next.
3. Only then `carry`, and only for a molecule whose turn is mostly sigma
   flops. On a card like the RTX 3080 it goes straight after item 1.

## What is copied, and what is not covered

At 38adbe8d9, as `ccsd_solves` has them: `Solver::column`, `update` and
`device_spans` of `cc/gpu/src/ccsd/hessian/amplitudes.rs`, and
`DiisRing::extrapolate` with `Diis`' cursor of `recipes/gpu/src/diis/ring.rs`
(`solver.rs`). `Input` is `ccsd_solves`' `levers.rs` by `#[path]`. The sigma
and the dressing on the host (`dressed.rs`) are new code.

Not covered: several GPUs, blocks that are not resident, HIP, and a card with
fp64 at 1/2, where nothing was run. Several columns a sigma and a longer DIIS
history beside this are #7912's.

```bash
export FB_RUST_BUILD_DIR=$PWD/build-cuda
(cd experimental/hessian_levers && cargo build --locked --release --bin ccsd_fp32)
X=experimental/hessian_levers/target/release/ccsd_fp32
bash -c '. devtools/lib.sh && with_gpu_card cuda '"$X"' sigma <dir>'
bash -c '. devtools/lib.sh && with_gpu_card cuda '"$X"' solve <dir> today,carry1e-5,own-copy 0,1,2,18,19,20,36,38'
bash -c '. devtools/lib.sh && with_gpu_card cuda '"$X"' solve <dir> carry1e-5 all'
```

`<dir>` is what `ccsd_solves xi` writes.
