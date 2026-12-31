# `step_modes`: the carried step by what a dynamics mode asks of it

**A spawning run needs less than the ledger's step.** That step is two QD
gradients and their coupling. A trajectory basis function (TBF) needs one
gradient: with the coupling in modes `Crude` and `Vector`, without it in mode
`Overlap`. On the RTX 3080 one gradient and the coupling take 28 to 30 %
off the step on the two CAS(10,10) systems, and one gradient alone takes 51
to 52 % off (#7698).

| What is asked | Who asks it | Verdict |
|---|---|---|
| (i) Two gradients and the coupling | The ledger's step | The reference |
| (ii) Two gradients | A spawn's direction along ∇ΔE | Port to the caller: 1 of 3 Z-vector columns and 15 to 17 % of the J/K passes less, 21 to 28 % of the step |
| (iii) One gradient and the coupling | `Crude` and `Vector`, at every TBF | Port to the caller: 1 of 3 columns, 1 of 2 backward walks and 13 to 17 % of the J/K passes less, 28 to 30 % of the step |
| (iv) One gradient | `Overlap`, at every TBF | Port to the caller: 2 of 3 columns, 1 of 2 backward walks and 31 % of the J/K passes less, 51 to 52 % of the step |
| (ii) and (iv) with a frozen core | `Overlap` alone, its directions not along the coupling | Port to the caller where that mode is run: a further 17 to 19 % of the variant's own step on the L-RSB geometry, 7 to 8 % on decapentaene, at equal counts. It is another potential surface |
| (i) and (iii) with a frozen core | `Crude` and `Vector` would | Not settled here: setup refuses the plan. A frozen-core coupling would have to be written first |

The percentages are the CAS(10,10) systems'; PSB3's are smaller (below).
**"Port to the caller" needs no crate change:** the binary takes every
accepted variant today, by `[gradient] root` or `roots`, `[nac]` and
`[nevpt2] frozen_core`. What is left is that a dynamics backend asks for no
more than its mode needs.

Every number is one card's, an RTX 3080 (10 GB, CUDA), under its lock, one
run each of the release binary at e30e0c360. HIP was not run. Every table is
in [`tables.md`](tables.md).

## What each mode asks for

By [`../aims/README.md`](../aims/README.md), "What a backend must provide",
and `couplings` in `../aims/src/run.rs`, for two states:

| Mode | At a TBF | At a spawn's direction | Frozen core |
|---|---|---|---|
| `Vector` | (iii) | the coupling | refused |
| `Crude` | (iii) | the coupling | refused |
| `Overlap` | (iv) | the coupling alone, or (ii) along ∇ΔE | accepted, if no direction is along the coupling |

- **`Crude` does ask for the coupling,** once a TBF: its elements are built
  from each TBF's linear expansion of its state, which holds the vector. #7698
  counted it with `Overlap`, as a mode with no coupling. What `Crude` saves over
  `Vector` is couplings at pairs, and it is the mode that directory
  recommends. So the step to optimise for spawning is (iii), and the frozen
  core is out of its reach.
- **The coupling alone was not measured.** `Overlap`'s direction along the
  coupling asks for no gradient. It is priced below as (iii), which does more.
- **At three states** a TBF in `Vector` or `Crude` asks for two couplings,
  which one plan does not give. Not measured.

## What ran

- **Six variants** of [`../step_redundancy/`](../step_redundancy/workstation.md)'s
  path. (i) is that harness's, not a key changed. A single gradient is QD
  state 1's, the upper one.
- **PSB3 SA3-CAS(6,6) and decapentaene SA2-CAS(10,10):** each variant's own
  `earlier`, `previous`, `step` and `cold`, from one `converged` CASSCF.
- **The L-RSB geometry at SA2-CAS(10,10):** one `cold` run a variant. `cold`
  solves to 1e-10 with the symmetry gate on, where a carried step solves to
  1e-6 with it off, so its Z-vectors and its gate weigh more than in a step.

## The cost

Decapentaene's `step`:

| | (i) | (ii) | (iii) | (iv) | (ii), frozen | (iv), frozen |
|---|---:|---:|---:|---:|---:|---:|
| The steps' runs, s | 28.18 | 20.39 | 20.24 | 13.43 | 18.83 | 12.54 |
| Z-vector columns, products of each | 6, 7, 7 | 6, 7 | 7, 7 | 7 | 6, 7 | 7 |
| The Z-vectors, s | 4.13 | 2.50 | 2.83 | 1.34 | 2.51 | 1.34 |
| Walks backwards | 2 | 2 | 1 | 1 | 2 | 1 |
| Their time, s | 7.18 | 5.83 | 4.28 | 2.96 | 4.49 | 2.27 |
| The derivative pass, s | 3.50 | 2.17 | 2.35 | 1.21 | 2.17 | 1.21 |
| The right-hand sides, s | 2.64 | 1.28 | 1.55 | 0.65 | 1.29 | 0.65 |
| The CASSCF, s | 2.46 | 2.46 | 2.47 | 2.46 | 2.46 | 2.46 |
| J/K passes, the whole run | 150 | 124 | 130 | 104 | 124 | 104 |
| The plan's peak, GiB | 4.81 | 4.81 | 4.87 | 4.23 | 4.50 | 3.92 |

The L-RSB geometry's `cold`:

| | (i) | (ii) | (iii) | (iv) | (ii), frozen | (iv), frozen |
|---|---:|---:|---:|---:|---:|---:|
| The steps' runs, s | 892.6 | 707.1 | 621.8 | 438.0 | 573.6 | 364.6 |
| Z-vector columns, products of each | 31, 31, 34 | 31, 31 | 31, 34 | 31 | 31, 31 | 31 |
| The Z-vectors, s | 167.1 | 115.2 | 119.5 | 67.4 | 114.3 | 67.7 |
| Walks backwards | 2 | 2 | 1 | 1 | 2 | 1 |
| Their time, s | 340.6 | 268.8 | 194.0 | 126.0 | 161.2 | 76.5 |
| The derivative pass, s | 93.8 | 68.3 | 68.2 | 40.7 | 68.0 | 40.6 |
| The right-hand sides, s | 85.6 | 54.4 | 57.7 | 26.7 | 54.3 | 26.7 |
| The CASSCF, s | 63.2 | 63.0 | 63.1 | 62.7 | 62.8 | 62.9 |
| J/K passes, the whole run | 522 | 444 | 436 | 358 | 444 | 358 |
| The plan's peak, GiB, of a cap of 7.81 | 7.79 | 7.81 | 7.80 | 7.81 | 7.81 | 7.81 |
| Λ's core rows held on the card, of 88 | 11 | 35 | 17 | 70 | 35 | 70 |

PSB3's `step` is 6.10, 5.04, 4.75, 3.55, 4.88 and 3.66 s in the same order:
17, 22 and 42 % off for (ii), (iii) and (iv). Its all-electron runs started
under a load average of 6 to 15 and its frozen-core ones under 2, so its
frozen-core seconds are not comparable with the others.

- **The coupling is not free beside a gradient.** It has its own Z-vector
  column and right-hand side, and its adjoint in the derivative pass. Its
  seed shares the last state's walk, which is why (iii) has one walk
  backwards and (ii) two.
- **On decapentaene (ii) and (iii) cost the same** within 1 %. On the L-RSB
  geometry (iii) is 12 % cheaper, 75 of the 85 s of it in the walks, which
  are 38 % of (i)'s run.
- **What no variant changes** is the CASSCF, the SCF and B's build, and the
  forward walk: 4.5 s of decapentaene's step and 137 s of the L-RSB run.
  Only a frozen core shortens the forward walk, by 45 % on the L-RSB geometry.
- **The plan's peak falls only where it is under the cap.** On the L-RSB
  geometry every variant fills the cap and holds more of Λ instead, so part
  of its saving is this card's: fewer rows streamed.

### On the target card, computed

The GH200's 51.0 s step of full L-RSB, with each of its measured stages (walks
20.0 %, Z-vectors 16.6 %, derivative pass 9.4 %, right-hand sides 8.3 %) scaled
by the ratio measured here, and every other stage held:

| Computed, not run | (ii) | (iii) | (iv) | (ii), frozen | (iv), frozen |
|---|---:|---:|---:|---:|---:|
| By the L-RSB geometry's `cold` | 15.0 % | 18.6 % | 33.5 % | 21.4 % | 36.4 % |
| By decapentaene's `step` | 18.1 % | 19.8 % | 35.4 % | 21.9 % | 37.3 % |

This leaves out what the forward walk and the RDM adjoints save. It may still
be too high: a GH200 measured (ii) at 9.6 % under (i) on the L-RSB geometry's
`step` ([`../step_frozen_core/`](../step_frozen_core/README.md): 33.9 s
against 37.5), where a card that streams nothing has shorter walks.

## A spawning sample's cost, computed

The evaluations a sample of
[`../aims/measurements.md`](../aims/measurements.md) made, times a step: "The
modes at the TBFs' own centres, and the cap" (pyrazine's model, 120 fs, at
most 20 TBFs) and "Elements from the TBFs' own centres" (the cone, offset 0).
Every row's elements are at the TBFs' own centres. L-RSB's column is the
GH200's 51.0 s less the share above by the L-RSB geometry. Hours of one card:

| Sample | Evaluations | Its step | Decapentaene, the 3080, h | Against (i), h | L-RSB, a GH200, h | Against (i), h |
|---|---:|---|---:|---:|---:|---:|
| Pyrazine, `Crude` | 16644 | (iii) | 94 | 130 | 192 | 236 |
| Pyrazine, `Vector` | 16896 | (iii) | 95 | 132 | 195 | 239 |
| Pyrazine, `Overlap` | 16755 | (iv) | 63 | 131 | 158 | 237 |
| | | (iv), frozen | 58 | 131 | 151 | 237 |
| The cone, `Vector` | 7518 | (iii) | 42 | 59 | 87 | 106 |
| The cone, `Overlap` | 7496 | (iv), 1321 of them (iii) | 30 | 59 | 73 | 106 |
| | | (iv), frozen, 1321 of them (ii), frozen | 28 | 59 | 70 | 106 |

- **The modes make the same number of evaluations** within 2 %, so their
  cost differs by the step alone: `Overlap` is a third cheaper than `Crude` on
  decapentaene and a sixth on L-RSB. On pyrazine its populations are about
  four times further from the grid's
  (that page), so the price does not make the case for it.
- **A sample is days either way.** The step's mode takes a fifth to a half
  off; the 16,000 evaluations are what makes it dear.
- **Directions:** 1321 of the cone's evaluations in `Overlap` ask for one, a
  count that page gives. For pyrazine it gives none, and that row prices every
  evaluation as (iv). By the children made and refused in its centroid row they
  are at most 2 % of the evaluations.
- **Two models' counts, not a molecule's:** neither count is decapentaene's
  or L-RSB's. Mode `Crude` was not in the cone's table. `Crude`'s overlaps of
  states, 136,116 a sample, are not priced.

## Acceptance

All-electron variants against (i)'s same run, for the same state:

| | Largest \|Δg\|, hartree/bohr, bar 1e-6 | The coupling, relative, bar 1e-6 | |
|---|---:|---:|---|
| PSB3, `cold` | 5.7e-12 | 2.0e-10 | pass |
| PSB3, `step` | 9.7e-9 | 1.1e-9 | pass |
| Decapentaene, `cold` | 5.0e-12 | 5.7e-12 | pass |
| Decapentaene, `step` | 5.3e-8 | 2.8e-8 | pass |
| The L-RSB geometry, `cold` | 1.5e-12 | 3.9e-11 | pass |

A `step` differs more because each variant carries its own start, and the
solves stop at 1e-6.

Frozen-core variants, `step` against their own `cold`: 7.0e-8 (ii) and
5.0e-8 (iv) hartree/bohr on PSB3, 1.5e-7 and 4.6e-8 on decapentaene: pass.
**On the L-RSB geometry this check does not exist:** its one run is the
`cold` itself. There (iv)'s gradient is (ii)'s for the same state within
2.0e-12 hartree/bohr, which shows only that the two frozen plans agree.

How far a frozen core moves the gradients is
[`../step_frozen_core/`](../step_frozen_core/README.md)'s: up to 7.1e-4
hartree/bohr.

## The refusal

`[nevpt2] frozen_core = true` beside `[nac]`, (i) and (iii), on PSB3,
`--budget-only`:

```
[nac] beside [nevpt2] frozen_core, which freezes 6 orbitals: the QD-NEVPT2 coupling is all-electron; set [nevpt2] frozen_core = false
```

## Running it

After the build of [`../step_redundancy/README.md`](../step_redundancy/README.md),
"On the workstation", with `L` the L-RSB inputs' directory
(`.temp/nevpt2/rsb/sim`), from the repository's root:

```bash
M="uv run --group numeric python experimental/step_modes/modes.py"
$M run --system psb3                      # 2 min of runs, 25 of them
$M run --system decapentaene              # 10 min, 25 runs
$M run --system lrsb-cas10 --lrsb $L --only converged,cold   # 63 min, 7 runs
$M refused --system psb3
$M read --system psb3                     # each system, into modes.json
$M page                                   # tables.md
```

`run` and `refused` take the card's lock themselves, one hold a run, so never
wrap them.
