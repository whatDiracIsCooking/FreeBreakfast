# The carried CASSCF stopped early

What a gradient loses when the carried step's CASSCF is cut off before it
converges (#7708). The response gradient assumes a stationary reference, and an
extended-Lagrangian scheme would not give it one. Single steps, no trajectory.
Every number is from the gfx1200 (HIP), one run each; CUDA was not run.

## Verdict

**A trajectory with an unconverged CASSCF is not worth running.** Stopping one
macro iteration early holds 1e-6 hartree/bohr at all eight points, but looser
tolerances already stop there. Stopping two early misses the bar at six of
the eight.

| Row | Verdict |
|---|---|
| Stop 3, one iteration early | **Nothing new to port.** Its error is at most 1.5e-7 hartree/bohr, but [`tolerances.md`](tolerances.md)'s looser pair ends every step at the same iteration |
| Stop 2, two early | **No port.** Up to 2.1e-6 on decapentaene and 4.0e-5 on PSB3. It holds at two decapentaene points alone (6.1e-7 and 3.9e-7) |
| Stop 1, the start itself with its CI solved | **No port.** 3.1e-6 to 6.7e-6 on decapentaene, 5.6e-4 to 6.5e-4 on PSB3 |
| A trajectory at a stop | **No.** No stop holds the bar and saves an iteration that the tolerances do not |
| `conv_tol` 1e-7 with `conv_tol_grad` 1e-5 | **Still not settled for another molecule.** On PSB3 its gradients hold, at 1.5e-7, but its coupling is off by up to 7.2e-6 of its largest component. One L-RSB step against its `cold` run would settle it |

## The error against the stop

The largest component of either state's gradient error, in hartree/bohr,
against the converged row of the same start. Stop k counts as the program does:
it has taken k − 1 orbital steps. Every converged row takes 4.

| System | Point | Stop 1 | Stop 2 | Stop 3 | The looser pair |
|---|---:|---:|---:|---:|---:|
| Decapentaene | 21 | 6.7e-6 | 2.1e-6 | 2.6e-9 | 4.8e-9 |
| | 22 | 5.3e-6 | 1.5e-6 | 8.2e-10 | 9.6e-9 |
| | 23 | 3.1e-6 | **6.1e-7** | 1.1e-9 | 5.0e-9 |
| | 24 | 3.7e-6 | **3.9e-7** | 7.7e-10 | 1.2e-8 |
| PSB3 | 4 | 5.6e-4 | 2.6e-5 | 1.3e-7 | 1.3e-7 |
| | 5 | 6.4e-4 | 2.0e-5 | 1.5e-7 | 1.5e-7 |
| | 6 | 6.5e-4 | 2.8e-5 | 5.5e-8 | 5.5e-8 |
| | 7 | 5.9e-4 | 4.0e-5 | 1.4e-7 | 1.4e-7 |

- **The error follows the orbital gradient left, not its square.** Over ‖g‖ it
  is 0.004 to 0.04 on decapentaene and 0.02 to 0.24 on PSB3, so each
  iteration is worth what it takes off ‖g‖.
- **The Z-vectors do not pay for it.** The products are the converged row's
  within one, except at PSB3's point 7, where a stop takes 1 to 4 more of 73.
- **The coupling loses more.** At stop 3 it is off by at most 8.2e-9 of its
  largest component on decapentaene, and by 7.3e-7 to 7.2e-6 on PSB3.
- **The converged row's own error** is 3.7e-8 to 9.1e-8 hartree/bohr, against
  the same step at `response_tolerance` 1e-8 (`tight` below). Stop 3 is under
  that on decapentaene.
- **What the tolerances already save.** `conv_tol` 1e-9 would end all four
  decapentaene steps at stop 3, read from the converged logs: |ΔE| is 2.1e-10
  to 5.9e-10 there and ‖g‖ under 1e-6. It would save nothing on PSB3, whose ‖g‖
  is still over its `conv_tol_grad`, 1e-7. The looser pair was run, and ends at
  stop 3 on both.

## What a stop saves

| Stop | J/K passes saved: decapentaene, PSB3 | Of the CASSCF's seconds, decapentaene | Of a GH200's L-RSB step, computed |
|---:|---:|---:|---:|
| 3 | 26, 29 to 37 | 28 to 30 % | about 5 % |
| 2 | 57 to 59, 51 to 61 | 67 to 69 % | about 11 % |
| 1 | 77 to 79, 69 to 77 | 87 to 88 % | about 15 % |

A converged decapentaene step makes 204 to 211 passes, a PSB3 one 257 to 295.
The CASSCF is 13 % of the decapentaene step and 11 % of the PSB3 one here. The last
column is decapentaene's share of the CASSCF times that card's 17.0 %
([`../step_redundancy/README.md`](../step_redundancy/README.md)), and assumes
L-RSB's iterations cost in the same proportions. No layer of the program
counts launches.

## The first-order estimate

An orbital gradient g moves the orbitals by H̃⁻¹g, so to first order the
nuclear gradient is off by about ‖g‖ ‖bˣ‖ / μ_min, the form
[`../step_tolerances/tolerances.md`](../step_tolerances/tolerances.md) uses
for a Z-vector's residual. It is a scale, not a proven bound: bˣ stands in for
the derivative of the whole Lagrangian.

- **‖bˣ‖** is 1.128 for decapentaene and 1.322 for PSB3: the orbital
  gradient's forward difference at 0.01 bohr, at each system's last point,
  the largest over 12 coordinates (the four atoms with stop 1's largest errors).
- **μ_min** is the ρ the runs carry, 0.2244 and 0.1102. Each was probed at the
  start of its trajectory, decapentaene's on the RTX 3080.

**It is 50 to 1200 times too large**, so it cannot choose a stop. It would
refuse stop 3 at every PSB3 point and at decapentaene's point 21, where the
measured errors pass.

## What ran

- **The start** is [`predictors.md`](predictors.md)'s four-point one, built on
  the host by `predictors.py`. The points it starts from are converged. A
  scheme that carried its stops forward would start from worse ones.
- **Decapentaene:** points 21 to 24 of [`README.md`](README.md)'s trajectory.
  The starts use its stored states 17 to 23, made on the RTX 3080, and were not
  remade: they are guesses, and each row compared here was made on this card.
- **PSB3:** four points on the ledger's line from close0 to close1, a quarter
  of it apart, 0.058 bohr for the atom that moves most. Point 7 is close1. The
  ledger's own step there is 0.23 bohr, too long to extrapolate. The states
  before each point were made on this card.
- **The stop** is `FB_CASSCF_CAP` (`early.patch`), since no key does it:
  `max_cycle` is an error when it is reached, and a looser `conv_tol_grad`
  also loosens the steps before it. The CI is solved to its usual floor at
  the stop's orbitals, so only the orbitals are left unconverged. The gradient
  then runs with no refusal. Under the switch the closing log line and
  `casscf.json` still read as a converged run's; a warning in the log says it
  was stopped.
- **`predictors.patch` no longer applies** to e30e0c360. It is not needed: it
  only scores starts, and a whole step reads its start from files.
- **The binaries:** e30e0c360, with and without `early.patch`. 90 runs, 1650 s
  of the card, the box's load 2 to 6.

**The checks.** With the cap out of reach, the patched binary's gradients are
the unpatched one's at all eight points within 1.9e-11 hartree/bohr, and the
ledger's own `step` within 5.2e-12, against 1e-8.

## Every run

`loose` is `conv_tol` 1e-7 with `conv_tol_grad` 1e-5, and `tight` is
`response_tolerance` 1e-8. The errors are against `converged`: hartree/bohr for
the states, relative for the coupling, hartree for the QD energies. "Saved" is
in J/K passes of the whole step.

Decapentaene:

|b^x| 1.128 (08y, the largest of 12)
| Point | Row | \|g\| | Macro | J/K: CASSCF, step | Saved | Products | Sigmas: CASSCF, Z | State 0 | State 1 | Coupling | Energies | Estimate | Measured over it | CASSCF, s | Runs, s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | converged | 1.7e-08 | 4 | 81, 211 | 0 | 9, 10, 13 | 1173, 2445 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | – | – | 5.5 | 41.9 |
| 21 | stop1 | 7.7e-04 | 1 | 4, 132 | 79 | 9, 10, 12 | 0, 2364 | 4.2e-06 | 6.7e-06 | 3.0e-05 | 1.1e-06 | 3.9e-03 | 1.7e-03 | 0.7 | 37.1 |
| 21 | stop2 | 5.5e-05 | 2 | 24, 154 | 57 | 9, 10, 13 | 171, 2441 | 1.2e-06 | 2.1e-06 | 1.2e-05 | 3.1e-07 | 2.8e-04 | 7.7e-03 | 1.8 | 38.7 |
| 21 | stop3 | 2.9e-07 | 3 | 55, 185 | 26 | 9, 10, 13 | 783, 2445 | 2.0e-09 | 2.6e-09 | 8.2e-09 | 4.9e-10 | 1.5e-06 | 1.7e-03 | 3.9 | 40.3 |
| 21 | loose | 4.9e-07 | 3 | 53, 183 | 28 | 9, 10, 13 | 710, 2446 | 4.0e-09 | 4.8e-09 | 1.8e-08 | 2.6e-09 | – | – | 3.7 | 40.2 |
| 21 | tight | 1.7e-08 | 4 | 81, 255 | -44 | 17, 17, 20 | 1173, 4728 | 3.6e-08 | 6.2e-08 | 4.9e-08 | 1.7e-13 | – | – | 5.5 | 46.4 |
| 22 | converged | 6.4e-09 | 4 | 83, 210 | 0 | 9, 10, 12 | 1253, 2369 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | – | – | 5.7 | 42.0 |
| 22 | stop1 | 7.5e-04 | 1 | 4, 131 | 79 | 9, 10, 12 | 0, 2361 | 3.1e-06 | 5.3e-06 | 2.6e-05 | 4.8e-08 | 3.8e-03 | 1.4e-03 | 0.7 | 37.3 |
| 22 | stop2 | 4.8e-05 | 2 | 24, 151 | 59 | 9, 10, 12 | 171, 2371 | 8.2e-07 | 1.5e-06 | 8.7e-06 | 2.8e-07 | 2.4e-04 | 6.1e-03 | 1.8 | 38.1 |
| 22 | stop3 | 1.0e-07 | 3 | 57, 184 | 26 | 9, 10, 12 | 861, 2369 | 8.1e-10 | 8.2e-10 | 3.1e-09 | 2.3e-10 | 5.1e-07 | 1.6e-03 | 4.1 | 40.3 |
| 22 | loose | 8.9e-07 | 3 | 51, 178 | 32 | 9, 10, 12 | 639, 2369 | 6.8e-09 | 9.6e-09 | 7.0e-08 | 2.7e-09 | – | – | 3.6 | 39.8 |
| 22 | tight | 6.4e-09 | 4 | 83, 254 | -44 | 16, 17, 20 | 1253, 4640 | 5.6e-08 | 4.7e-08 | 4.7e-08 | 1.7e-13 | – | – | 5.6 | 46.3 |
| 23 | converged | 8.4e-09 | 4 | 81, 207 | 0 | 9, 9, 12 | 1190, 2298 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | – | – | 5.4 | 41.6 |
| 23 | stop1 | 7.5e-04 | 1 | 4, 130 | 77 | 9, 9, 12 | 0, 2280 | 2.6e-06 | 3.1e-06 | 1.8e-05 | 1.7e-06 | 3.7e-03 | 8.3e-04 | 0.7 | 36.9 |
| 23 | stop2 | 4.1e-05 | 2 | 24, 150 | 57 | 9, 9, 12 | 169, 2300 | 3.6e-07 | 6.1e-07 | 4.0e-06 | 2.3e-07 | 2.1e-04 | 2.9e-03 | 1.8 | 37.8 |
| 23 | stop3 | 1.5e-07 | 3 | 55, 181 | 26 | 9, 9, 12 | 797, 2298 | 9.4e-10 | 1.1e-09 | 4.6e-09 | 3.0e-10 | 7.6e-07 | 1.5e-03 | 3.9 | 40.0 |
| 23 | loose | 6.1e-07 | 3 | 51, 177 | 30 | 9, 9, 12 | 645, 2299 | 3.9e-09 | 5.0e-09 | 4.1e-08 | 1.7e-09 | – | – | 3.5 | 39.6 |
| 23 | tight | 8.4e-09 | 4 | 81, 249 | -42 | 16, 16, 19 | 1190, 4488 | 9.1e-08 | 2.6e-08 | 3.9e-08 | 1.7e-13 | – | – | 5.4 | 45.9 |
| 24 | converged | 5.4e-09 | 4 | 81, 204 | 0 | 9, 9, 11 | 1175, 2212 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | – | – | 5.4 | 41.3 |
| 24 | stop1 | 7.4e-04 | 1 | 4, 127 | 77 | 9, 9, 11 | 0, 2236 | 3.7e-06 | 3.2e-06 | 1.4e-05 | 3.4e-06 | 3.7e-03 | 1.0e-03 | 0.7 | 36.7 |
| 24 | stop2 | 3.8e-05 | 2 | 24, 147 | 57 | 9, 9, 11 | 168, 2208 | 3.2e-07 | 3.9e-07 | 2.8e-06 | 2.0e-07 | 1.9e-04 | 2.1e-03 | 1.7 | 37.6 |
| 24 | stop3 | 9.6e-08 | 3 | 55, 178 | 26 | 9, 9, 11 | 780, 2212 | 7.3e-10 | 7.7e-10 | 3.3e-09 | 2.7e-10 | 4.8e-07 | 1.6e-03 | 3.8 | 39.7 |
| 24 | loose | 8.6e-07 | 3 | 49, 172 | 32 | 9, 9, 11 | 560, 2212 | 1.1e-08 | 1.2e-08 | 6.1e-08 | 1.1e-09 | – | – | 3.3 | 39.2 |
| 24 | tight | 5.4e-09 | 4 | 81, 248 | -44 | 16, 16, 19 | 1175, 4370 | 8.7e-08 | 3.3e-08 | 8.1e-08 | 3.4e-13 | – | – | 5.4 | 45.6 |

PSB3:

|b^x| 1.322 (05x, the largest of 12)
| Point | Row | \|g\| | Macro | J/K: CASSCF, step | Saved | Products | Sigmas: CASSCF, Z | State 0 | State 1 | Coupling | Energies | Estimate | Measured over it | CASSCF, s | Runs, s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | converged | 5.9e-09 | 4 | 73, 257 | 0 | 19, 19, 23 | 1135, 3628 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | – | – | 0.9 | 8.4 |
| 4 | stop1 | 2.5e-03 | 1 | 4, 188 | 69 | 19, 19, 23 | 0, 3627 | 5.6e-04 | 2.7e-04 | 1.2e-02 | 1.3e-04 | 3.0e-02 | 1.9e-02 | 0.2 | 7.7 |
| 4 | stop2 | 1.9e-04 | 2 | 22, 206 | 51 | 19, 19, 23 | 207, 3626 | 2.6e-05 | 7.9e-06 | 5.9e-04 | 1.8e-05 | 2.3e-03 | 1.2e-02 | 0.4 | 7.8 |
| 4 | stop3 | 2.1e-06 | 3 | 44, 228 | 29 | 19, 19, 23 | 542, 3627 | 1.3e-07 | 5.3e-08 | 7.3e-07 | 7.7e-09 | 2.6e-05 | 5.0e-03 | 0.6 | 8.1 |
| 4 | loose | 2.1e-06 | 3 | 44, 228 | 29 | 19, 19, 23 | 542, 3627 | 1.3e-07 | 5.3e-08 | 7.3e-07 | 7.7e-09 | – | – | 0.6 | 8.1 |
| 4 | tight | 5.9e-09 | 4 | 73, 285 | -28 | 24, 24, 27 | 1135, 5101 | 4.0e-08 | 5.2e-08 | 2.1e-08 | 8.2e-13 | – | – | 0.9 | 8.7 |
| 5 | converged | 1.0e-08 | 4 | 75, 258 | 0 | 19, 19, 23 | 1188, 3602 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | – | – | 1.0 | 8.4 |
| 5 | stop1 | 2.9e-03 | 1 | 4, 187 | 71 | 19, 19, 23 | 0, 3604 | 6.4e-04 | 2.6e-04 | 5.3e-03 | 9.2e-05 | 3.5e-02 | 1.8e-02 | 0.2 | 7.5 |
| 5 | stop2 | 1.5e-04 | 2 | 22, 205 | 53 | 19, 19, 23 | 207, 3605 | 2.0e-05 | 5.1e-06 | 1.7e-04 | 1.0e-05 | 1.8e-03 | 1.1e-02 | 0.4 | 7.8 |
| 5 | stop3 | 2.3e-06 | 3 | 46, 229 | 29 | 19, 19, 23 | 603, 3602 | 1.5e-07 | 8.9e-08 | 1.3e-06 | 7.2e-08 | 2.7e-05 | 5.4e-03 | 0.6 | 8.0 |
| 5 | loose | 2.3e-06 | 3 | 46, 229 | 29 | 19, 19, 23 | 603, 3602 | 1.5e-07 | 8.9e-08 | 1.3e-06 | 7.2e-08 | – | – | 0.6 | 8.0 |
| 5 | tight | 1.0e-08 | 4 | 75, 290 | -32 | 25, 24, 28 | 1188, 5221 | 3.7e-08 | 3.2e-08 | 5.2e-08 | 4.5e-13 | – | – | 0.9 | 8.7 |
| 6 | converged | 8.9e-09 | 4 | 79, 279 | 0 | 21, 21, 28 | 1306, 4128 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | – | – | 1.0 | 8.6 |
| 6 | stop1 | 2.7e-03 | 1 | 4, 204 | 75 | 21, 21, 28 | 0, 4131 | 6.5e-04 | 2.5e-04 | 1.8e-03 | 7.5e-05 | 3.3e-02 | 2.0e-02 | 0.2 | 7.8 |
| 6 | stop2 | 2.1e-04 | 2 | 24, 224 | 55 | 21, 21, 28 | 268, 4128 | 2.8e-05 | 2.5e-05 | 2.8e-04 | 1.2e-05 | 2.5e-03 | 1.1e-02 | 0.4 | 8.1 |
| 6 | stop3 | 1.7e-06 | 3 | 50, 250 | 29 | 21, 21, 28 | 724, 4128 | 5.5e-08 | 5.4e-08 | 1.1e-06 | 1.5e-08 | 2.0e-05 | 2.7e-03 | 0.7 | 8.3 |
| 6 | loose | 1.7e-06 | 3 | 50, 250 | 29 | 21, 21, 28 | 724, 4128 | 5.5e-08 | 5.4e-08 | 1.1e-06 | 1.5e-08 | – | – | 0.7 | 8.3 |
| 6 | tight | 8.9e-09 | 4 | 79, 317 | -38 | 28, 28, 33 | 1306, 5983 | 3.8e-08 | 3.6e-08 | 2.8e-08 | 5.4e-13 | – | – | 1.0 | 9.0 |
| 7 | converged | 6.0e-09 | 4 | 89, 295 | 0 | 22, 20, 31 | 1627, 4259 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 | – | – | 1.1 | 8.7 |
| 7 | stop1 | 4.4e-03 | 1 | 4, 218 | 77 | 22, 22, 33 | 0, 4437 | 3.0e-04 | 5.9e-04 | 3.7e-03 | 1.1e-04 | 5.3e-02 | 1.1e-02 | 0.2 | 8.0 |
| 7 | stop2 | 4.3e-04 | 2 | 24, 234 | 61 | 22, 22, 31 | 273, 4360 | 3.8e-05 | 4.0e-05 | 4.2e-04 | 1.7e-05 | 5.1e-03 | 7.7e-03 | 0.4 | 8.1 |
| 7 | stop3 | 8.6e-06 | 3 | 50, 258 | 37 | 22, 21, 31 | 732, 4308 | 1.1e-07 | 1.4e-07 | 7.2e-06 | 1.5e-07 | 1.0e-04 | 1.3e-03 | 0.7 | 8.4 |
| 7 | loose | 8.6e-06 | 3 | 50, 258 | 37 | 22, 21, 31 | 732, 4308 | 1.1e-07 | 1.4e-07 | 7.2e-06 | 1.5e-07 | – | – | 0.7 | 8.4 |
| 7 | tight | 6.0e-09 | 4 | 89, 347 | -52 | 30, 30, 39 | 1627, 6537 | 5.9e-08 | 2.9e-08 | 5.5e-08 | 1.7e-12 | – | – | 1.1 | 9.4 |

## Running it

```bash
git apply experimental/step_trajectory/early.patch   # at e30e0c360
# build as step_redundancy/README.md says, keep that binary, then git apply -R
cd experimental/step_trajectory
A="--base <#7119's states> --ledger <the ledger's hip runs> \
   --converged <PSB3's converged run> --binary <patched> --unpatched <not>"
python3 early.py chain $A
python3 early.py run $A
python3 early.py bx $A
python3 early.py table $A     # exits 1 when a check fails
```

Each run takes the card's lock itself. The outputs are in
`.temp/m153/runs/7708/` on this box, gitignored.
