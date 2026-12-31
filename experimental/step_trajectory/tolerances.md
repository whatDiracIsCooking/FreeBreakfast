# The energy drift against the solver tolerances

[`README.md`](README.md)'s trajectory, run again from the same start at other
solver tolerances (#7123): decapentaene SA2-CAS(10,10), 40 steps of 0.5 fs on
the upper QD state, RTX 3080. It changes no workspace crate.

## Verdict

**The solvers' tolerances cause no drift that 40 steps can show.** Three
trajectories lose the same energy to within 5e-10 hartree a step, and what
they share, 5e-9, is below what 40 steps resolve.

| Row | Verdict |
|---|---|
| `response_tolerance` 1e-6, today's | **Keep.** It is the loosest tried that holds the 1e-6 hartree/bohr bar on the gradient. Its drift is 1e-8's, for 34.5 products a step against 52.9 |
| `response_tolerance` 1e-5 | **No port: it misses the 1e-6 bars**, 1.50e-6 hartree/bohr on a gradient and 1.36e-6 of the coupling on a single carried step, for 14 products against 20 (GH200, [below](#the-response-tolerance)) |
| `response_tolerance` 1e-4 | No port: not run on a step, and computed to miss the bar by more |
| `conv_tol` 1e-9, from 1e-10 | **Port, a config line.** It saves the fifth macro iteration at 8 of 39 steps, about 26 J/K passes each, and does not move the gradient's error. `conv_tol_grad` still bounds that error |
| `conv_tol` 1e-7 with `conv_tol_grad` 1e-5 | No drift either, for 17 % fewer CASSCF J/K passes. **Not settled for another molecule**: its margin was measured on this one. One L-RSB step against its `cold` run would settle it |
| `conv_tol_grad` 1e-5 or 1e-7 alone | No port: it changes no macro iteration, only 2 to 8 J/K passes a step |

**The loosest pair within twice the tightest's drift** is `response_tolerance`
1e-6 and `conv_tol_grad` 1e-5. All the drifts here are under the noise, so the
criterion does not discriminate, and the verdict rests on the gradient's error
([below](#the-bound)).

## The drift

"Shadow" is the energy Verlet conserves, as in `README.md`. All drifts are
least-squares slopes in hartree a step; in brackets, the slopes of the first
and second half. The tightest trajectory is `response_tolerance` 1e-8.

| Trajectory | Steps | Raw drift | Shadow drift | rms about it |
|---|---:|---:|---:|---:|
| `response_tolerance` 1e-8, the floor | 40 | 2.36e-7 | 5.30e-9 (−1.1e-8, 6.1e-8) | 6.0e-7 |
| 1e-6, today's (#7119's own run) | 40 | 2.36e-7 | 5.44e-9 (−1.1e-8, 6.2e-8) | 6.0e-7 |
| 1e-6, `conv_tol` 1e-7, `conv_tol_grad` 1e-5 | 40 | 2.36e-7 | 5.38e-9 (−1.1e-8, 6.2e-8) | 6.0e-7 |
| 1e-5 | 0 | – | – | refused by this binary at step 0: residual 3.9e-6 |
| 1e-4 | 0 | – | – | refused by this binary at step 0: residual 4.4e-5 |

**The noise floor of one slope is several 1e-8.** The 0.6 µhartree residue
gives a standard error of 8.6e-9 if its points were independent. They are not:
the two halves differ by 7e-8. So no single drift above is resolved.

**The difference of two trajectories is resolved 100 times better.** They
share the integrator's residue, and it cancels. Each less the tightest, in
hartree:

| Trajectory | Slope | rms | Largest | At step 39 | Largest move apart, bohr |
|---|---:|---:|---:|---:|---:|
| Today's | 1.4e-10 (−1.3e-10, 3.4e-10) | 3.6e-9 | 9.9e-9 | 5.9e-9 | 2.2e-7 |
| `conv_tol` 1e-7, `conv_tol_grad` 1e-5 | 0.8e-10 (−3.7e-12, 4.3e-10) | 1.0e-8 | 4.2e-8 | 1.8e-9 | 4.5e-7 |

- **The solvers' part of the drift is under about 5e-10 hartree a step.** That
  is what these 20 fs bound. A longer run is not measured.
- **The 4.2e-8 is not drift.** It is step 5's energy, whose CASSCF stopped at
  ‖g‖ = 8.8e-6. A state's energy is first order in ‖g‖. The next step is back.
- **The angular momentum does feel the response tolerance:** it ends at 1.3e-6
  atomic units at 1e-8 and 1.0e-4 at 1e-6, from zero. A gradient's net torque
  is up to 5.7e-9 and 6.0e-7 hartree. Both are small.

## What a step costs

Steps 2 to 40, the carried ones. The counts are the evidence. The seconds are
one run each, on different loads.

| Trajectory | Macro iterations | CASSCF J/K passes | All J/K passes | Products | Sigmas: CASSCF, Z | A step: products, J/K, s |
|---|---:|---:|---:|---:|---:|---:|
| 1e-8 | 164 | 3233 | 9865 | 2063 | 43666, 175426 | 52.9, 253, 35.1 |
| Today's | 164 | 3233 | 8433 | 1347 | 43667, 100061 | 34.5, 216, 31.9 |
| `conv_tol` 1e-7, `conv_tol_grad` 1e-5 | 150 | 2693 | 7893 | 1347 | 31488, 100049 | 34.5, 202, 30.8 |

The looser CASSCF takes 4 macro iterations where today's takes 5 (steps 15 to
22), and 3 where it takes 4 (steps 5, 9 to 12 and 26). It has no effect on the
Z-vectors' products.

## Which test ends the CASSCF

From the logs of today's trajectory, all 41 steps:

- **At steps 15 to 22, `conv_tol` alone asks for the last macro iteration.**
  ‖g‖ is already 5.5e-8 to 1.9e-7, under 1e-6, but |ΔE| is 1.2e-10 to 6.3e-10.
- **At the other 33 steps both tests ask for it.** One iteration before the
  end ‖g‖ is 1.2e-6 to 2.9e-5 and |ΔE| 6.6e-9 to 2.2e-7. So a looser
  `conv_tol_grad` alone cannot save an iteration.
- `conv_tol_grad` is not quite inert. It also floors the accuracy of each
  orbital step near the end, so a looser one takes fewer Hessian products and
  ends at a larger ‖g‖.

Two steps run again from today's stored states show it. The error is the upper
state's gradient against `cold`, as a norm in hartree/bohr:

| Step | `conv_tol`, `conv_tol_grad` | Macro | CASSCF J/K passes | ‖g‖ at the end | Error |
|---:|---|---:|---:|---:|---:|
| 21 | 1e-10, 1e-6, today's | 5 | 109 | 5.2e-9 | 9.2e-8 |
| 21 | 1e-9, 1e-6 | 4 | 83 | 9.3e-8 | 9.2e-8 |
| 21 | 1e-10, 1e-5 | 5 | 101 | 7.6e-8 | 9.1e-8 |
| 21 | 1e-10, 1e-7 | 5 | 111 | 3.6e-9 | 9.1e-8 |
| 21 | 1e-7, 1e-5 | 4 | 77 | 8.7e-7 | 1.0e-7 |
| 40 | 1e-10, 1e-6, today's | 4 | 75 | 9.7e-8 | 9.6e-8 |
| 40 | 1e-9, 1e-6 | 4 | 75 | 9.7e-8 | 9.6e-8 |
| 40 | 1e-10, 1e-5 | 4 | 71 | 8.4e-7 | 9.9e-8 |
| 40 | 1e-10, 1e-7 | 4 | 79 | 1.5e-8 | 9.6e-8 |
| 40 | 1e-7, 1e-5 | 4 | 71 | 8.4e-7 | 9.9e-8 |

**`conv_tol` 1e-9 matters more with a better start.** In all four of
[`predictors.md`](predictors.md)'s four-point steps the last iteration also
runs for `conv_tol` alone, at |ΔE| of 1.1e-10 to 5.9e-10. There it would save
an iteration, 1.1 to 1.3 s, at each of them. That is read from their logs, not
run.

## The response tolerance

**The ceiling follows the key.** A Z-vector's unreduced residual is refused
above 1e-6, or, at a `response_tolerance` past 1e-6, above the key + 1e-6
once the refinements are spent (`unreduced_ceiling`,
`mcscf/gpu/src/zvector/block/solve.rs`; `docs/casscf_hessian.md`, "The bound
on the response tolerance"). The binary of the trajectories here, #7119's,
holds a fixed ceiling of 1e-6 and so refuses 1e-5 and 1e-4: at 1e-5 from a
fresh start (step 0, residual 3.9e-6) and from a carried one (today's step
21, 4.7e-6), with a message that names a saddle or a singular H̃.

**1e-5 misses the bars.** `../step_redundancy/`'s carried `step` on
decapentaene, not this trajectory's, its symmetry gate off, against its
`cold` (1e-10), on a GH200 480GB, one run each, at b39f63ad4 (0dae2f130's
change). The 1e-6 column is that step on an RTX 3080
(`../step_redundancy/workstation.md`) against its own `cold`; the two `cold`
runs agree to 3.8e-12 in the gradients and 2.1e-11 relative in the coupling.

| | Bar | 1e-5, GH200 | 1e-6, RTX 3080 |
|---|---|---:|---:|
| Gradient, state 0, largest error, hartree/bohr | 1e-6 | **1.50e-6** | 1.46e-7 |
| Gradient, state 1, the upper, largest error | 1e-6 | 2.43e-7 | 3.69e-8 |
| Coupling, largest error over its largest element | 1e-6 | **1.36e-6** | 8.21e-8 |
| Products: state 0, state 1, coupling | | 4, 5, 5 | 6, 7, 7 |

- **No solve is refused.** The three end at unreduced residuals of 5.74e-6,
  4.53e-6 and 8.53e-7, each under its solve's tolerance (the coupling's is
  the key times its gap, 1.65e-6).
- **The saving is 6 products of 20**, about 1 s at 0.17 s each (computed, at
  the RTX 3080's rate).
- **The error is about ten times 1e-6's.** A proportion from 1e-8 and 1e-6
  puts the upper state's largest component near 5e-7 at 1e-5. This step's
  upper state is under that; its lower state is three times past it, over
  the bar.
- **1e-4 is not run on a step.** The same proportion puts it near 5e-6, past
  the bar.

## The bound

A gradient error δg changes the total energy by δg · Δx a step, at most
‖δg‖ ‖Δx‖. Here ‖Δx‖ is 0.08 to 0.144 bohr. The errors are the upper state's
against `cold` at the same geometry:

| Trajectory | Step | Largest component | ‖δg‖ | δg · Δx, hartree | At most |
|---|---:|---:|---:|---:|---:|
| 1e-8 | 21 | 3.7e-10 | 9.5e-10 | −4.6e-12 | 9.8e-11 |
| 1e-8 | 40 | 1.5e-9 | 2.7e-9 | 4.7e-11 | 4.0e-10 |
| Today's | 2 | 4.5e-8 | 9.0e-8 | −3.6e-10 | 7.9e-9 |
| Today's | 21 | 3.8e-8 | 9.2e-8 | −1.7e-9 | 9.4e-9 |
| Today's | 40 | 5.0e-8 | 9.6e-8 | −1.5e-10 | 1.4e-8 |
| `conv_tol` 1e-7, `conv_tol_grad` 1e-5 | 2 | 4.3e-8 | 9.1e-8 | −3.2e-10 | 8.0e-9 |
| The same, ‖g‖ 4.5e-6 | 10 | 6.9e-8 | 1.5e-7 | −9.9e-10 | 1.6e-8 |
| The same | 21 | 3.7e-8 | 1.0e-7 | −2.0e-9 | 1.0e-8 |
| The same | 40 | 5.0e-8 | 9.9e-8 | −2.6e-10 | 1.4e-8 |

- **Today's error does not grow along the trajectory**, though every step
  starts from the last two steps' unconverged Z-vectors.
- **If every step's error pointed along the motion**, today's would drift by at
  most 1.4e-8 hartree a step. The measured difference is 100 times less.
- **The response tolerance sets the error**, not the CASSCF. ‖g‖ adds to it
  only at the steps that stop near 5e-6 (step 10). Both states' gradients and
  the coupling hold there too: 6.9e-8 hartree/bohr and 5.1e-7 relative.
- **What carries over to another molecule** is τ ‖bˣ‖ / μ_min
  (`../step_tolerances/tolerances.md`): at 1e-6, 5.2e-6 hartree/bohr here and
  6.2e-6 on L-RSB, where the measured errors were 3.5e-8 and 2.1e-8. That page
  has no L-RSB row at `conv_tol_grad` 1e-5, hence that verdict.

## Not run

- **Whole trajectories at `response_tolerance` 1e-5 and 1e-4:** a single step
  at 1e-5 misses the bars, so none is owed; 1e-4 is not run on a step.
- **Whole trajectories at `conv_tol_grad` 1e-5 and 1e-7 alone:** the logs and
  the two steps above show no macro iteration changes. The card time went to
  the pair with `conv_tol`, which is looser than either.
- **A whole trajectory at `conv_tol` 1e-9:** its saving is counted at step 21
  and read from the logs at the other seven steps. Its tolerances lie between
  two trajectories that were run.
- **HIP:** the gfx1200 is down.

## Running it

```bash
R=<this checkout's step_trajectory>/states   # holds base, README.md's run
python3 trajectory.py run --name rt1e-8 --response-tolerance 1e-8 --prune
python3 trajectory.py run --name loose --conv-tol 1e-7 --conv-tol-grad 1e-5 --prune
python3 trajectory.py cold --name loose --at 2 10 21 40   # and rt1e-8 at 21 40
python3 trajectory.py again --name ct1e-9 --of $R/base --at 21 40 --conv-tol 1e-9
python3 trajectory.py compare --runs $R/rt1e-8 $R/base $R/loose
```

- **The binary** is #7119's, at f1f255547. That run recorded no checksum, so
  its step 21 was run again: the counts are the same and the gradient agrees
  within 3.4e-13 hartree/bohr.
- **The runs:** 100, one each, 3495 s of the card, one hold of its lock a run,
  the box's load 1 to 13. Three of them are the refusals.
- **The outputs** are in `.temp/m146/trajectory/tolerances/` on this box,
  gitignored, 169 MiB. The looser trajectory is `ct1e-7-ctg1e-5` there.
