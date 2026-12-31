# The NEVPT2 correction every k steps

[`README.md`](README.md)'s trajectory with multiple time-stepping (#7704):
the SA-CASSCF force every step, and the correction, the QD-NEVPT2 force less
the SA-CASSCF one, every k-th step as an impulse k times as large (r-RESPA).
Decapentaene SA2-CAS(10,10), the upper state, 0.5 fs, from #7119's seeded
velocities. PSB3 gives single points towards an intersection. Every number is
the RTX 3080's (CUDA). It changes no workspace crate.

## Verdict

**It works on decapentaene, at k = 2 and 3, for one state's dynamics far from
an intersection.** An SA-CASSCF gradient step costs a third of a NEVPT2 step,
so the saving is well short of k times.

| Row | Verdict |
|---|---|
| k = 2 | **Port, as an option, for one state above the gap below.** The energy swings as Verlet's does (74 µhartree rms against 78 at the same points), with no drift that 40 steps resolve. A step's mean falls from 31.8 to 26.0 s, 18 % |
| k = 3 | The same option's upper end. The swing is 1.35 times Verlet's (113 against 84), for 33 % less time |
| k = 4 | **No port.** It saves 2 points more than k = 3, and swings 2.5 times as far as Verlet (203 against 81) |
| **The gap above which it is offered** | **0.076 hartree (2.1 eV)**, both the QD-NEVPT2 and the SA-CASSCF gap: the smallest these trajectories met. Nothing here tests a trajectory below it |
| L-RSB | **Not settled here.** The L-RSB geometry's SA-CASSCF gaps in [`../step_gap/`](../step_gap/README.md) are 3.5e-2 and 1.7e-2 hartree, under that line. The correction along five or more carried steps of the L-RSB geometry at CAS(10,10), then a k = 2 trajectory, would settle it |
| Surface hopping | **No port.** The two methods' crossings lie apart, so near either one the inner force can be another state's ([below](#near-an-intersection)). It also needs both states' forces and the coupling |

A port has two conditions. The inner force must be that of the root the QD
state is made of, checked every outer step. And the start's active orbitals
must be turned to the last step's (#7427), or the two chains of starts feed
back on each other ([below](#the-turn-of-the-active-orbitals)).

## The single steps

Medians and ranges over the k = 1 trajectory's 43 points, in hartree/bohr.
Those points are #7119's: its 41 are within 3e-9 bohr and 3e-8 hartree/bohr
of these.

| Gradient | Norm | Change in a step | Change per bohr moved |
|---|---:|---:|---:|
| QD-NEVPT2 | 0.24 (0.11 to 0.34) | 4.0e-2 (1.6e-2 to 6.3e-2) | 0.37 (0.13 to 0.73) |
| SA-CASSCF | 0.27 (0.12 to 0.37) | 4.3e-2 (1.7e-2 to 6.9e-2) | 0.39 (0.14 to 0.84) |
| The correction | 0.041 (0.034 to 0.054) | 3.4e-3 (1.3e-3 to 9.0e-3) | 0.033 (0.013 to 0.11) |

**The correction is a sixth of the force, and changes 12 times less in a
step.** But it is not slow: it moves with the same vibrations. The frequency,
in 1/cm, under which each share of a gradient's power lies:

| Gradient | 90 % | 99 % | 99.9 % |
|---|---:|---:|---:|
| QD-NEVPT2 | 2600 | 3900 | 4900 |
| SA-CASSCF | 2625 | 3900 | 4850 |
| The correction | 2775 | 4075 | 7450 |

- 21 fs resolve about 1600 1/cm, and the window smears upwards by about that,
  so these are high rather than low.
- **The correction's tail is the electrons', not a vibration's.** Its second
  difference doubles, from about 1e-3 to 2.4e-3 hartree/bohr, for three or
  four steps around steps 14, 24 and 28, beside the SA-CASSCF gap's minima of
  0.082 and 0.076 hartree (steps 15 and 24). The upper state's mix with the lower root
  turns there, up to 1.1 %.

**What k that allows.** The outer step must sample the correction's fastest
part twice a period: 7450 1/cm is 4.5 fs, so at most 2.2 fs, k = 4. The
impulse's resonance with the fastest vibration comes at half its period,
about 4.3 fs at 3900 1/cm, k = 8. The accuracy bites first. From the k = 1
points alone, the second-order swing each k would give (the formula below):

| k | Outer step, fs | Swing of E, µhartree rms | Its range | The correction's part |
|---:|---:|---:|---:|---:|
| 1 | 0.5 | 79 | 261 | 16 |
| 2 | 1.0 | 73 | 254 | 63 |
| 3 | 1.5 | 117 | 414 | 142 |
| 4 | 2.0 | 216 | 888 | 253 |
| 5 | 2.5 | 353 | 1518 | 396 |
| 6 | 3.0 | 525 | 2293 | 570 |

So k = 4 was run, and no more. The trajectories gave 82, 74, 113 and 203: a
k can be chosen from single steps.

## What is conserved

At k > 1 the energy held is not Verlet's. The integrator is a kick of
kΔt/2 by the correction, k Verlet steps of Δt under the SA-CASSCF force, and
the kick again. With g_f the SA-CASSCF gradient, g_s the correction and V_f″,
V_s″ their derivatives, it conserves to fourth order

E + Δt² (v·V_f″v / 12 − g_f·M⁻¹g_f / 24)
+ (kΔt)² ((v·V_s″v − g_s·M⁻¹g_f) / 12 − g_s·M⁻¹g_s / 24).

- **At k = 1 it is Verlet's**, term by term, so one number is compared at
  every k. `mts.py model` checks it on two coupled anharmonic particles:
  halving the step divides the energy's swing by about 4 and this one's by
  13 to 16, at k = 1 to 4.
- **E is the QD-NEVPT2 energy plus the kinetic**, known only at outer steps.
  Each k is compared with k = 1 at the same steps.
- **V″v is a central difference** along the path: over Δt for g_f, over kΔt
  for g_s. At k > 1 that is coarse where the correction turns in three steps.
  "Fine" below takes both derivatives from the k = 1 path at the same step
  instead. The paths are at most 5.6e-3 bohr apart. What is left there is the
  integrator's fourth order, and the paths' difference.

## The trajectories

40 steps, 42 at k = 1 and 3. Energies in µhartree, in brackets k = 1's at the
same steps. Slopes are in hartree a 0.5 fs step.

| k | NEVPT2 steps | SA-CASSCF gradient steps | rms of E | Largest \|E − E(0)\| | Shadow: slope | rms about it | Largest from its first | Fine: rms, largest | Largest move from k = 1's, bohr |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 43 | 0 | 82 | 253 | 1.7e-9 | 0.60 | **1.60** | 0.60, 1.60 | – |
| 2 | 21 | 41 | 74 (78) | 227 (234) | −9e-10 | 3.2 (0.61) | 9.7 (1.7) | 1.3, 3.9 | 1.1e-3 |
| 3 | 15 | 43 | 113 (84) | 307 (253) | −5.5e-8 | 17 (0.60) | 40 (1.9) | 6.5, 19 | 2.9e-3 |
| 4 | 11 | 41 | 203 (81) | 533 (226) | −1.1e-6 | 49 (0.70) | 111 (2.1) | 23, 57 | 5.6e-3 |

- **k = 1 passes:** 1.60 µhartree from its first value, against 2.
- **No drift is resolved at any k.** A slope's standard error, the residues
  taken as independent, is 7e-8, 4e-7 and 1.6e-6 at k = 2, 3 and 4. So 20 fs
  bound the drift at k = 4 two hundred times worse than at k = 1.
- **The shadow energy's scatter grows as about k⁴**, the next order's.
- 20 fs is too short to show a resonance or a slow heating.

## The gradients

Each kind of step against its `cold` run at the same geometry, which starts
from the converged run with a zero Z-vector at the default tolerance, the
largest component, in hartree/bohr. The bar is 1e-6. The NEVPT2 rows hold both
states.

| k | Step | QD-NEVPT2 | SA-CASSCF |
|---:|---:|---:|---:|
| 1 | 2 | 1.3e-7 | 4.3e-8 |
| 1 | 21 | 3.8e-8 | 6.0e-8 |
| 1 | 40 | 5.6e-8 | 5.2e-8 |
| 2 | 20 | 4.5e-8 | 6.5e-8 |
| 2 | 21 | – | 6.0e-8 |
| 2 | 40 | 8.5e-8 | 5.2e-8 |
| 3 | 21 | 3.8e-8 | 6.0e-8 |
| 3 | 22 | – | 5.1e-8 |
| 3 | 39 | 7.7e-8 | 4.9e-8 |
| 4 | 20 | 8.0e-8 | 6.5e-8 |
| 4 | 21 | – | 5.7e-8 |
| 4 | 39 | – | 6.8e-8 |
| 4 | 40 | 5.2e-8 | 5.2e-8 |

All pass. At k = 1 the SA-CASSCF gradients are the single steps'.

## The cost

Means over the steps with two outer steps behind them. "Outer" is the
SA-CASSCF gradient at a NEVPT2 step's geometry, started from its orbitals;
"inner" is one between. A NEVPT2 step's products are its three columns', an
SA-CASSCF gradient's its one column's.

| k | Step | Macro iterations | CASSCF J/K passes | All J/K passes | Products | CASSCF sigmas | Steps' runs, s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | NEVPT2 | 4.2 | 83 | 216 | 34.4 | 1115 | 31.8 |
| 2 | NEVPT2 | 5.0 | 100 | 244 | 39.9 | 1297 | 33.5 |
| | SA-CASSCF, outer | 2.0 | 27 | 122 | 14.9 | 318 | 7.8 |
| | SA-CASSCF, inner | 4.3 | 87 | 181 | 14.9 | 1181 | 10.8 |
| | **a step's mean** | 5.7 | 107 | 273 | 34.9 | 1398 | **26.0** |
| 3 | NEVPT2 | 5.1 | 104 | 255 | 43.3 | 1387 | 34.1 |
| | SA-CASSCF, outer | 2.0 | 27 | 121 | 15.0 | 310 | 7.7 |
| | SA-CASSCF, inner | 4.6 | 94 | 190 | 15.4 | 1284 | 11.2 |
| | **a step's mean** | 5.4 | 106 | 252 | 29.7 | 1422 | **21.4** |
| 4 | NEVPT2 | 5.3 | 112 | 268 | 45.6 | 1555 | 34.9 |
| | SA-CASSCF, outer | 2.0 | 27 | 122 | 15.0 | 306 | 7.8 |
| | SA-CASSCF, inner | 4.8 | 104 | 215 | 19.3 | 1704 | 13.3 |
| | **a step's mean** | 5.4 | 113 | 259 | 29.6 | 1743 | **20.7** |

- **The J/K passes and the products hardly fall, and rise at k = 2.** What is
  saved is what only NEVPT2 has: the class walks, the RDM adjoints and the
  right-hand sides.
- **The NEVPT2 step itself gets dearer**, by 5 to 11 products and 17 to 29
  CASSCF J/K passes, since its starts are extrapolated over kΔt.
- **An inner step** at k = 2 is 4.2 s of CASSCF, 4.7 s of Z-vector, 0.8 s of
  derivative pass and 1.0 s of set-up. Its Z-vector starts from zero, after a
  probe column of about 15 more products that the table leaves out: the
  program carries no start for it. Carrying one is not measured here.
- **In one run** the outer step would not converge its CASSCF twice. It would
  add 5.6 s to the NEVPT2 step instead of 7.8: 25.0, 20.7 and 20.1 s a step
  at k = 2, 3 and 4, 22, 35 and 37 % less than k = 1 (computed).
- **On L-RSB's GH200 step** (computed, not run): its stage shares
  (`../step_redundancy/README.md`, "The measured state") times the ratios here
  make an inner step 33 % of a NEVPT2 step and the outer addition 13 %. That
  is 27 % less a step at k = 2 and 40 % at k = 3, at unchanged counts, and
  only above the gap.

## The turn of the active orbitals

At k = 4 the inner Z-vectors take 14 to 18 products up to step 32, then 19,
26 and 32, and 23, 37 and 43 after the next outer step. The molecule is not
the cause: k = 2 and 3 take 14 to 18 at the same steps.

**The two chains of starts feed back.** The NEVPT2 steps extrapolate over
kΔt, the SA-CASSCF steps over Δt, and each outer step hands the first chain's
orbitals to the second. An active-active turn between them costs no energy,
so nothing damps it, and the inner extrapolation multiplies it. From one
SA-CASSCF gradient step to the next the active orbitals turn by, in radians:

| k | Step 9 | Step 21 | Step 33 | Step 39 |
|---:|---:|---:|---:|---:|
| 2 | 1.1e-4 | 2.8e-4 | 4.1e-4 | 4.3e-4 |
| 3 | 1.9e-4 | 3.8e-3 | 6.3e-2 | 0.25 |
| 4 | 4.7e-4 | 1.1e-2 | 0.29 | 0.61 |

It roughly doubles every outer step at k = 3 and 4, and grows slowly at
k = 2. The gradients do not feel it (steps 39 and 40 above), but the
Z-vector's preconditioner does, so a longer trajectory would get dearer.
Turning each start's active block to the last step's, #7427's port, should
remove it. That was not run here.

## Near an intersection

PSB3 SA3-CAS(6,6), the QD states 0 and 1: 12 equal moves of 0.047 bohr on the
line from `close0.xyz` to `close5.xyz`
([`../invariant_nevpt2/systems/psb3_meci/`](../invariant_nevpt2/systems/psb3_meci/README.md)).
It starts at the QD-NEVPT2 intersection and stops one move short of the
SA-CASSCF one. The correction is taken from the upper root and from the root
the upper QD state is made of. Changes are in hartree/bohr a bohr moved.

| Point | QD gap | SA-CASSCF gap | The QD state's root (weight) | Whole | Correction, upper root | Its change | Correction, own root | Its change | The whole's change |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0000 | 0.0603 | 0 (0.876) | 0.099 | 0.131 | – | 0.063 | – | – |
| 1 | 0.0045 | 0.0541 | 0 (1.000) | 0.056 | 0.135 | 0.703 | 0.048 | 0.715 | 1.351 |
| 2 | 0.0088 | 0.0480 | 0 (1.000) | 0.049 | 0.132 | 0.117 | 0.049 | 0.041 | 0.933 |
| 3 | 0.0132 | 0.0420 | 0 (1.000) | 0.070 | 0.128 | 0.128 | 0.049 | 0.040 | 0.958 |
| 4 | 0.0174 | 0.0361 | 0 (1.000) | 0.104 | 0.124 | 0.141 | 0.049 | 0.039 | 0.992 |
| 5 | 0.0216 | 0.0304 | 0 (1.000) | 0.145 | 0.119 | 0.154 | 0.049 | 0.041 | 1.038 |
| 6 | 0.0257 | 0.0249 | 0 (1.000) | 0.188 | 0.114 | 0.168 | 0.049 | 0.052 | 1.096 |
| 7 | 0.0298 | 0.0196 | 0 (1.000) | 0.236 | 0.109 | 0.183 | 0.048 | 0.078 | 1.168 |
| 8 | 0.0337 | 0.0147 | 0 (1.000) | 0.288 | 0.104 | 0.198 | 0.046 | 0.120 | 1.258 |
| 9 | 0.0376 | 0.0102 | 0 (1.000) | 0.344 | 0.098 | 0.212 | 0.044 | 0.175 | 1.363 |
| 10 | 0.0414 | 0.0062 | 0 (1.000) | 0.405 | 0.093 | 0.227 | 0.042 | 0.232 | 1.482 |
| 11 | 0.0452 | 0.0028 | 0 (0.999) | 0.471 | 0.089 | 0.246 | 0.043 | 0.277 | 1.605 |

- **The two crossings lie 0.56 bohr apart.** Between them the upper QD state
  is the *lower* SA-CASSCF root. An inner force chosen by the state's index is
  another state's, and its "correction" is up to 2.7 times the true one.
- **At the QD crossing** the correction jumps, by 0.7 hartree/bohr a bohr, as
  the QD state changes root.
- **Towards the SA-CASSCF crossing** its own root's correction stays as smooth
  as decapentaene's (0.04) down to an SA-CASSCF gap of about 0.03 hartree.
  Then it stiffens, sevenfold by 0.003. That is one molecule's single points
  on one line, so the verdict's gap is not lowered to it.
- **So this page says nothing for dynamics near an intersection**, of either
  method.

## Not run

- **A trajectory below a gap of 0.076 hartree**, and any on PSB3 or L-RSB.
- **Both states' forces and the coupling** at the inner steps.
- **k > 4**, by the single steps, and more than 42 steps at any k.
- **HIP.**

## Running it

```bash
R=../step_redundancy/runs   # ledger.py run --system <name> --only converged
python3 mts.py path --converged $R/psb3/converged
python3 mts.py run --k 1 --steps 42
python3 mts.py split --steps 42     # the SA-CASSCF gradients at k = 1's points
python3 mts.py run --k 2            # and 3 with --steps 42, and 4
python3 mts.py cold --k 1 --at 2 21 40   # 2: 20 21 40; 3: 21 22 39; 4: 20 21 39 40
python3 mts.py single               # then table, turns and model
```

- **The card's lock** is taken for segments of 8 minutes (`--segment`), with a
  pause between, so never wrap these in `with_gpu_card`. `run` resumes at the
  first missing step.
- **The binary** is the release build at e30e0c360. `table` exits 1 when a
  `cold` row or k = 1's shadow energy misses its bar. `turns` needs numpy.
- **The runs:** 316, 5547 s of the card, one each. The states are in `.temp/m153/runs/7704/` on
  this box, gitignored.
