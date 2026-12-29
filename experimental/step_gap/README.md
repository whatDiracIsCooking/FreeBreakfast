# `step_gap`: the carried step towards the intersection

**The carried step holds all the way into a CASSCF intersection in the uniform
perturber space, and goes wrong there in the state-specific one.** Below a
CASSCF gap of about 7e-5 hartree a state-specific run can report success with
a gradient off by more than 1e-6 hartree/bohr (#7167). The carried start is
not the cause: a cold one is off as far. All of that is PSB3. The L-RSB
geometry's line stops at a gap of 1.7e-2 hartree, far above that, and there
both spaces pass every bar.

| Question | Answer | Verdict |
|---|---|---|
| Does either perturber space fail first? | The state-specific one. PSB3's gradients miss 1e-6 from a gap of 6.2e-5 hartree down, by up to 3.2e-4, and its runs are refused from about 4e-6 down. The uniform space is within 1.4e-7 at every gap, to 2.4e-7. At the L-RSB geometry's gaps, 3.5e-2 and 1.7e-2, neither fails: 5.1e-8 at most | Not settled here: a tolerance that follows the gap, a warning or a refusal is #7167's choice |
| How do the counts grow with 1/gap? | About as its logarithm. A from-zero coupling column takes 1 to 5 products more each time the gap halves, a state's 0 to 4. The CASSCF's counts do not grow for an MD-sized move. The L-RSB geometry's one halving adds 6 to 10 | No port: nothing to fix |
| Where does the carried Z-vector start stop paying? | In the state-specific space, below about 1e-4 hartree: it saves 11 to 20 % of the products from 1e-3 up on the way in, and 2 % at 1.6e-5. In the uniform space, nowhere: 11 to 17 % at every gap. At the L-RSB geometry's two gaps it saves 24 to 28 % in both spaces | No port: it never costs more than a zero start |
| Is the start extrapolated over two points better than the last point's alone? | For the CASSCF after an MD-sized move, yes: 5 macro iterations and about 103 J/K calls against 6 and 129. For the Z-vectors hardly: 0 to 7 products of 50 to 105. At the L-RSB geometry it is: 4 macro iterations and 150 to 164 J/K calls against 5 to 6 and 223 to 246, and 40 to 50 % of a zero start's products saved against 24 to 28 % | No port: it is today's step |

Every table is in [`tables.md`](tables.md).

## What ran

- **PSB3 SA3-CAS(6,6)**, QD states 0 and 1, on the straight line from
  `close0.xyz` to `close5.xyz` of
  [`psb3_meci/geoms/`](../invariant_nevpt2/systems/psb3_meci/README.md). The
  line starts at the QD-NEVPT2 intersection and ends at the CASSCF one, so the
  CASSCF gap closes from 6.0e-2 hartree while the QD gap opens from 8.6e-6 to
  4.9e-2.
- **Two walks in each space.** `halving` is 19 points, each at half the CASSCF
  gap of the last, down to 2.4e-7 hartree, so its moves shrink with the gap.
  `fixed` enters each of 11 points by one MD-sized move, its fastest atom
  0.0263 Å, as dynamics would. Two of the 11 step across the intersection.
- **Four runs a point.** `step` is the carried step, extrapolated over the two
  points before it. `carried` starts from the last point alone. `fresh` is
  `carried` with zero-started Z-vectors. `cold` starts from the line's first
  CASSCF, its Z-vectors from zero and to 1e-10 where `step`'s go to 1e-6.
- **PSB3's card:** one gfx1200 (RX 9060 XT, 16 GB, HIP), under its lock, one
  run each, the release binary at 0f2ac348d. A PSB3 `step` takes about 9 s in
  the state-specific space and 11 to 14 in the uniform one. The central
  difference below is the RTX 3080's, and its tables hold nothing else.
- **The L-RSB geometry's card:** one GH200 480GB (97.9 GiB, CUDA, aarch64;
  `nvidia-smi` reports 97871 MiB), under its lock, one run a hold. Its binary
  is a rebuild, of main at e1659c50f, since the build at 0f2ac348d was lost.
  Every state its runs start from was made on that card.
- **The rebuild was checked on one finished PSB3 point,** the state-specific
  fixed walk's at 1.0e-3 hartree, lead-ins included. Its six runs give the
  gfx1200's macro iterations, J/K calls and products of every state's and
  coupling's column. A probe column is one product shorter in two of them (14
  against 15, 17 against 18), and `fresh`'s CASSCF takes 2140 sigmas against
  2142. The energies agree to 1.6e-11 hartree, the
  gradients to 8.7e-9, and the coupling to 3.1e-7 relative (`fresh`'s to
  1.5e-6). [`tables.md`](tables.md) has the rows.

**How states are matched.** Each run's QD states are matched to `cold`'s, and
to the last point's, by the overlap of their reference parts. A coupling is
compared after its sign is aligned, since the sign is the run's own choice.
Every match against `cold` was in order. On the two moves across the
intersection the CASSCF roots swap places (overlap 0.99 with the other one),
the QD states do not, and every error is under its bar.

**The coupling's bar** is `1e-6 · max(1, G₀ / G)`, relative to `cold`'s largest
component: G is the CASSCF gap at the point and G₀ the one at the line's
start, 6.03e-2 hartree for PSB3.

## The state-specific gradient near the intersection

`step` against `cold` after one MD-sized move, hartree/bohr, over 1e-6 in bold:

| CASSCF gap, hartree | State-specific | Uniform | Roots' turn, each space |
|---:|---:|---:|---:|
| 2.5e-4 | 4.3e-8 | 6.5e-8 | 2.5e-7, 2.5e-7 |
| 6.2e-5 | **1.1e-6** | 6.7e-8 | 1.0e-6, 1.1e-6 |
| 1.6e-5 | **1.9e-5** | 6.8e-8 | 4.3e-6, 4.2e-6 |
| 3.9e-6 | **3.2e-4** | 6.8e-8 | 1.7e-5, 1.7e-5 |
| 9.8e-7 | refused | 6.8e-8 | 6.8e-5 (uniform) |

- **The main cause is the CASSCF's tolerance.** At `conv_tol_grad = 1e-7` two
  runs that both converge leave the two roots turned against each other by up
  to about 7e-11 / G, G in hartree, below 1e-4. The state-specific gradient
  then moves by about 7e-5 times that turn over G. Together that is up to
  5e-15 / G², which passes 1e-6 at G = 7e-5.
- **The uniform space tests that.** Its QD states do not change when equally
  weighted roots turn, so it was predicted to pass before it ran. It passes,
  with the same turns.
- **Neither start is at fault.** At `conv_tol_grad = 1e-9`, which tightens the
  CI too, `step` and `cold` agree to 5.9e-8, 1.1e-7 and 6.2e-7 at gaps of
  3.1e-5, 1.6e-5 and 7.8e-6. The loose runs, `step`, `carried` and `cold`
  alike, are 1.0e-6 to 1.8e-5 off the tight one.
- **The rule it implies here:** holding 1e-6 needs `conv_tol_grad` at or below
  about 20 G². It is a fit to one molecule, not a bound for others.
- **The refusal is no guard.** The Z-vector refuses where its residual does
  not reach 1e-6, from a gap of about 4e-6 down. At 3.9e-6 one `cold` was
  refused, and another at almost the same geometry was not.
- **Unexplained:** these pairs differ by more than their turn accounts for.

  | CASSCF gap | Pair | Turn | Expected from it | Seen |
  |---:|---|---:|---:|---:|
  | 3.1e-5 | `carried`, `cold` | 3.9e-8 | 9e-8 | 9.6e-7 |
  | 1.6e-5 | `carried`, `cold` | 2.7e-8 | 1e-7 | 2.5e-6 |
  | 7.8e-6 | `carried`, tight `cold` | 4.6e-8 | 4e-7 | 5.2e-6 |
  | 7.8e-6 | `step`, `carried` | 3.8e-7 | 3e-6 | 7.3e-6 |
  | 7.8e-6 | `step`, tight `cold` | 3.4e-7 | 3e-6 | 1.2e-5 |

### The energy's central difference

**It does not confirm the state-specific gradient, and it does confirm the
uniform one.** One geometry, the 1.6e-5 hartree point, one direction and state
1, at `conv_tol_grad = 1e-9`. This set is the RTX 3080's alone, from its own
first CASSCF, by a CUDA build at 0f2ac348d. Slopes in hartree/bohr:

| Step, bohr | State-specific | Less its analytic, +0.038735 | Uniform | Less its analytic, +0.023693 |
|---:|---:|---:|---:|---:|
| 4e-5 | -0.064515 | -1.0e-1 | | |
| 2e-5 | -0.023154 | -6.2e-2 | | |
| 1e-5 | +0.032793 | -5.9e-3 | +0.023693 | +5.9e-7 |
| 5e-6 | +0.038659 | -7.6e-5 | +0.023693 | +4.7e-7 |
| 2.5e-6 | +0.035884 | -2.9e-3 | | |

- **State-specific, the slope comes near the analytic one and does not settle
  on it:** 0.2 % off at 5e-6 and 7 % off at 2.5e-6. That supports its sign and
  size, and says nothing at the 1e-6 this page's bar is set at. The misses do
  not grow as 1/h either, so they give no one jump.
- **Its energy is not smooth at this scale.** Between neighbouring points from
  -5e-6 to +5e-6 bohr the slope reads +0.0008, +0.0082, +0.0636 and +0.0821.
  An error of 1.4e-8 hartree in one energy would make the whole miss at
  2.5e-6. The dropped modes do not explain it: their counts are the same at
  the last four of those five points.
- **It is no noise of a card's:** the gfx1200's energies at 0, ±2e-5 and ±4e-5
  are the same to 3e-12 hartree.
- **The uniform energies** at the same geometries, with the same CASSCF gaps,
  are smooth, and the same method there resolves the slope to 6e-7.

## The coupling

- **State-specific, it grows about as 1/G below 1.2e-4 hartree,** to 24 bohr⁻¹ at
  7.8e-6, though the QD gap is wide open there. Uniform, it levels off at
  0.39.
- **One point misses its bar,** at a gap of 5.0e-4 in the state-specific
  space: 2.3e-4 for `step` and 1.3e-4 for `carried` and `fresh`, against
  1.2e-4. The coupling is small there, 0.035 bohr⁻¹ against 0.22 and 0.41 at
  the points either side, and the absolute error, 7.8e-6 bohr⁻¹, is not.
- **In the uniform space it is within 6e-7 of `cold`** at every point of both
  walks.
- **At the QD intersection itself,** a QD gap of 8.6e-6 hartree and a coupling
  of 2.5e3 bohr⁻¹, the state-specific `step` is within 4.1e-8 of `cold`. That
  is the line's first point, where the CASSCF gap is wide and nothing is
  carried yet.

## The counts against the gap

Each Z-vector column's products on the halving walk, fitted as
a + b log₂(1/G) below 3e-4 hartree. b is what each halving of the gap adds:

| Run | Coupling, state-specific | State 0 | Coupling, uniform | State 0 |
|---|---:|---:|---:|---:|
| `cold`, to 1e-10 | +5.3 | +3.7 | +2.7 | +0.9 |
| `fresh`, to 1e-6 | +3.3 | +0.8 | +0.6 | 0.0 |
| `step`, to 1e-6, its move halving too | +2.7 | +1.2 | -1.3 | -1.1 |

- **The fits are rough.** Each misses some point by 0 to 3 products, and the
  uniform `fresh` coupling by 5: it stays at 31 down to 9.8e-7 hartree and
  rises only at the last two points.
- **Why the state-specific carried start stops paying.** Below about 1e-4,
  `carried`'s first residual for state 0 and the coupling doubles each time
  the gap halves, though the move halves too. The uniform one's falls with the
  move, to 1e-4 to 3e-4 at a gap of 3.9e-6, and then rises to about 3e-3 at
  the last point.
- **The products saved against `fresh`** after an MD-sized move, the probe
  column left out:

  | CASSCF gap, hartree | 3.1e-2 | 1.6e-2 | 4.0e-3 | 1.0e-3 | 2.5e-4 | 6.2e-5 | 1.6e-5 | 3.9e-6 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | State-specific | 20 % | 11 % | 14 % | 11 % | 5 % | 3 % | 2 % | 2 % |
  | Uniform | 17 % | 11 % | 16 % | 16 % | 15 % | 15 % | 15 % | 15 % |

  The two moves across the intersection save 6 and 8 % state-specific, 15 and
  14 % uniform. Carrying ρ also spares the probe column, 14 to 20 products, at every gap in
  both spaces.
- **When the move shrinks with the gap,** the uniform space's saving grows, to
  78 % at 2.4e-7. The state-specific one's is 9 to 21 % from 8e-3 down.

## The L-RSB geometry

**Both spaces pass at both gaps, as predicted before any row:** the smallest
gap is 200 times the 7e-5 hartree at which PSB3's state-specific gradient
goes wrong. SA2-CAS(10,10) on the line from `LRSB_S1_trans.xyz` to
`LRSB_CI.xyz` (`.temp/nevpt2/rsb/xyz/`), one MD-sized move into each point,
every row on the GH200 480GB, 97.9 GiB, CUDA. `step` against `cold`:

| CASSCF gap, hartree | State-specific: gradient | coupling | Uniform: gradient | coupling | Coupling's bar |
|---:|---:|---:|---:|---:|---:|
| 3.5e-2 | 3.8e-8 | 4.9e-8 | 4.2e-8 | 5.3e-8 | 2.0e-6 |
| 1.7e-2 | 5.1e-8 | 6.7e-8 | 3.7e-8 | 4.0e-8 | 4.1e-6 |

`carried` and `fresh` are within 5.7e-8 and 6.9e-8 of `cold` too. The counts,
the Z-vectors' as state 0's, state 1's and the coupling's products:

| CASSCF gap | Run | Macro iterations | J/K calls | Z-vectors, state-specific | Uniform |
|---:|---|---:|---:|---:|---:|
| 3.5e-2 | `step` | 4 | 150 | 12, 14, 20 | 12, 14, 20 |
| | `carried` | 6 | 246 | 20, 20, 26 | 20, 20, 26 |
| | `fresh` | 6 | 246 | 29, 29, 34 + 21 | 29, 29, 34 + 21 |
| | `cold` | 6 | 260 | 47, 46, 51 + 21 | 47, 46, 51 + 21 |
| 1.7e-2 | `step` | 4 | 164 | 19, 18, 33 | 16, 19, 28 |
| | `carried` | 5 | 223 | 26, 27, 35 | 25, 27, 35 |
| | `fresh` | 5 | 223 | 35, 37, 44 + 28 | 35, 37, 44 + 28 |
| | `cold` | 7 | 329 | 59, 60, 66 + 27 | 59, 60, 66 + 27 |

- **The extrapolated start pays here, more than on PSB3.** It saves 96 and 59
  of the CASSCF's J/K calls against the last point's start, and 50 % of the
  Z-vectors' products against a zero start at 3.5e-2, where the last point's
  start saves 28 %. At 1.7e-2 it saves 40 % state-specific and 46 % uniform,
  against 24 and 25 %.
- **One halving of the gap costs a zero start 6 to 10 products a column**
  (`fresh`), `cold` 12 to 15. Two points are no fit, and the second is also
  the XMCQDPT2 intersection, so the rise is not the gap's alone.
- **The spaces part only at the smaller gap,** and only for the carried
  starts: the coupling's first residual is 8e-1 state-specific and 3e-3
  uniform there, as PSB3's part below 1e-4.
- **The line does not reach a CASSCF intersection.** The gap falls from 6.9e-2
  hartree to 1.7e-2 at `LRSB_CI.xyz` and is smallest, about 1.4e-2, just past
  it. So this is one halving, not a ladder, and it says nothing about L-RSB
  below 1e-4. The walk into the line's start, 6.9e-2, was not run.
- **Seconds, for the record of this card only:** a state-specific run takes 39
  to 62 s and a uniform one 169 to 191, `step` 17 to 21 s under its `cold` in both.
  Both plans are accepted at the card's default cap, 52.1 and 52.0 GiB of
  89.1.
- **The gfx1200's one L-RSB run,** the first lead-in towards 1.7e-2, took
  1095 s. The GH200's run of the same point has its counts but for 3393
  sigmas against 3396 and a probe column of 28 against 26, its QD energies
  to 9.5e-12 hartree and its gradients to 2.7e-8.

## Running it

After the CMake build with preset `hip` and a release `free-breakfast` in
`target/hip`:

```bash
python3 gap.py scan --system psb3 --at 1 0.8 0.6     # the CASSCF gap along the line
python3 gap.py run --system psb3 --space uniform --walk halving
python3 gap.py run --system psb3 --space ss --walk fixed
python3 gap.py run --system psb3 --space ss --walk halving \
    --only step_tight cold_tight --at-points 11 12 13
python3 gap.py fd --card cuda                        # the central difference
python3 gap.py read && python3 gap.py page           # gap.json, tables.md
```

`points.json` holds each walk's points. The L-RSB geometry takes
`--lrsb <.temp/nevpt2/rsb>`. `--card cuda` on `run` and `read` is another
card's set, from `target/cuda` into `runs/<system>/cuda/`: each walk's first
CASSCF is converged there again from the stored scan's, and `read --card
cuda` leaves the first card's rows as they are. The L-RSB rows are

```bash
STEP_GAP_HOLD_S=0 python3 gap.py run --system lrsb --lrsb <dir> --card cuda \
    --space ss --walk fixed                          # and --space uniform
python3 gap.py read --card cuda && python3 gap.py page
```

with `STEP_GAP_HOLD_S=0` for one run a hold on a shared card. `scan`, `plan`,
`run` and `fd` take the card's lock themselves, several short runs a hold
without it, so never wrap them. A run past its timeout, or one that finds no
card, stops the call.
