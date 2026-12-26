# `step_short_card`: the carried step on a card too small for its claims

**A card short of memory gets the right answer, and only pays in time.** The
carried step (two QD states' PC-QD-NEVPT2 gradients and their coupling) ran
with the device cap lowered until each ranked claim in turn was the first one
cut, down to the smallest cap the plan accepts (#7120). No run panicked, and
every one agrees with its reference about as closely as a repeat of the
reference does.

| Question | Answer | Verdict |
|---|---|---|
| Are the gradients and the coupling right on a partial grant? | Yes, at all 24 runs below their reference's cap: at most 1.2e-12 hartree/bohr and 3.3e-11 relative, against bars of 1e-8 | No port: nothing to fix |
| Is `EriRows` rightly the last claim given up? | Yes: it saves 38 s a GiB on decapentaene and 63 on the L-RSB geometry, the most of any rank on both | No port: keep it first |
| Is `LambdaCore` rightly next? | It saves 1.65 s a GiB on decapentaene, and 22 for the first 12 of its 88 rows on the L-RSB geometry | No port: keep it second |
| Is `LambdaRest` rightly the first given up? | Not on decapentaene: it saves 1.77 s a GiB and `GammaStores`, which outranks it, 0.50 | Not settled here: see "The shed order" |
| Where do `BMoCorners` and `BMoWhole` belong? | Each saves under 0.1 s on decapentaene, less than two runs of one cap differ by | Not settled here: the same runs settle it |

Every table is in [`grants.md`](grants.md).

## What ran

- **The systems:** decapentaene SA2-CAS(10,10) and the L-RSB geometry at
  SA2-CAS(10,10), the `step` of [`../step_redundancy/`](../step_redundancy/workstation.md),
  from that harness's own `previous` and `earlier` runs.
- **The box:** one RTX 3080 (10 GB, CUDA) under the card's lock, the release
  binary at d302cb6d7. The gfx1200 was not run.
- **The caps** come from plans alone (`--budget-only`, no card visible). For
  each rank there is a cap that ends partway through it and one that gives it
  nothing, every lower rank whole. `BMoWhole` is a single unit, so it has only
  the second. Decapentaene has four more, one a single row short of a whole
  rank or inside B_cv. Each run's own budget report gives the grants shown.
- **On decapentaene every rank is the first one cut**, from 5763 MiB, where
  every claim is whole, to 3155 MiB, the smallest accepted.
- **On the L-RSB geometry the whole grant does not fit this card:** it needs a
  cap of 53319 MiB. Its reference is the largest grant the 3080 runs, at
  8000 MiB: B's AO rows whole and 12 of Λ's 88 core rows. So its runs cut
  `LambdaCore` and `EriRows` alone, down to 4847 MiB, the smallest accepted,
  where no claim gets a unit. They say nothing about the four higher ranks
  at that size.

## The answers

| System | Against | Runs below its cap | Largest \|Δg\|, hartree/bohr | Largest coupling difference, relative | The reference run again: \|Δg\|, coupling |
|---|---|---:|---:|---:|---|
| Decapentaene | the whole grant | 21 | 6.4e-13 | 1.4e-11 | 6.2e-13, 1.3e-11 |
| L-RSB geometry | the 8000 MiB grant | 3 | 1.2e-12 | 3.3e-11 | 1.1e-12, 2.1e-11 |

The L-RSB geometry's repeat is the harness's own `step` at 8000 MiB, from
another build. The work is the same at every cap: macro iterations, Hessian
products, Z-vector products and J/K passes are equal, and sigmas differ by at
most two, as they do between two whole grants.

## The shed order

Seconds saved a GiB, each rank whole against given nothing, on decapentaene
(two or three runs a cap):

| Rank, last given up first | GiB | Saved, s | s a GiB |
|---|---:|---:|---:|
| `EriRows` | 0.147 | 5.66 | 38.49 |
| `LambdaCore` | 0.135 | 0.22 | 1.65 |
| `BMoCorners` | 0.072 | 0.05 | 0.65 |
| `BMoWhole` | 0.291 | -0.02 | -0.05 |
| `GammaStores` | 1.163 | 0.59 | 0.50 |
| `LambdaRest` | 0.737 | 1.30 | 1.77 |

- **The order does not hold in ratio here.** By seconds a GiB, `LambdaRest`
  would be kept before `GammaStores`. The two stay apart even at the extremes
  of their runs: 1.2 to 2.3 against 0.1 to 0.9.
- **[`sizing.md`](../device_lambda/sizing.md) counted less for Λ.** Its 0.56 s
  a GiB for Λ whole is the walks' drains alone, which write the core rows.
  Here the other rows save 0.52 s in the orbital sources, z^c and Φ.
- **Part of `LambdaRest`'s saving has no cause found.** 0.19 s of it is in the
  builders backwards and 0.14 s in the class walks. On the orbital sources'
  0.52 s alone it saves 0.71 s a GiB, close to `GammaStores`' 0.62 on the
  derivative pass alone.
- **What would settle it:** the L-RSB geometry on an 80 GB card at the caps
  `ladder` gives for `whole`, `LambdaRest-0`, `GammaStores-0`, `BMoWhole-0`
  and `BMoCorners-0` (53319, 39497, 17397, 11872 and 10377 MiB), two runs
  each.

## What a short card costs

- **The smallest cap takes 29 % longer on decapentaene** (34.6 s against
  26.8) **and 25 % on the L-RSB geometry** (909 s against 729). `EriRows` is
  5.7 of the 7.8 s and 172 of the 180 s: without it every J/K pass streams
  B's rows.
- **The card's peak is past the cap by 0.9 to 1.0 GiB at every run**, less what
  was in use before it. That is what the budget leaves out, the context and
  the kernels' stack among it (`docs/memory.md`, "Caps and margins"), so an
  explicit cap here must leave it.

## Running it

After the CMake build and a release `free-breakfast` in `target/cuda`, with
the harness's runs in `../step_redundancy/runs/<system>/`:

```bash
python3 short_card.py ladder --system decapentaene   # the caps, no card
python3 short_card.py run --system decapentaene --rungs whole,LambdaRest-0
python3 short_card.py read --system decapentaene     # into short_card.json
python3 short_card.py page                           # grants.md
```

The L-RSB geometry takes `--reference 8000` on `run` and `read`. `run` takes
the card's lock itself, one hold a call, so never wrap it; an L-RSB run is 12
to 16 minutes.
