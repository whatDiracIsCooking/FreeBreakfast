# `step_trajectory`: carried steps along a real trajectory

The carried step's starts were measured over three points at constant
velocity (`../step_redundancy/`). `trajectory.py` runs them along a
velocity-Verlet trajectory instead (#7119). It changes no workspace crate.

- **The system:** decapentaene SA2-CAS(10,10), cc-pVDZ / cc-pVDZ-JKFIT, on
  its upper QD state.
- **The start:** `../step_redundancy/moved.xyz`, one carbon displaced by 0.02
  bohr, with seeded 300 K velocities (seed 7119). The total and angular
  momentum are taken out and the kinetic energy is set to (3N − 6) kT / 2,
  0.0285 hartree. From rest the first steps would barely move, and the starts
  would look better than they are.
- **A step:** 0.5 fs. Each is `../step_redundancy/step.toml`, the ledger's
  carried step: the orbitals and the Z-vectors are extrapolated over the last
  two steps, and the CI is the last step's. Step 0 starts from the ledger's
  converged run and step 1 has one step behind it, so **step 2 is the first
  carried one**.
- **The runs:** 40 steps on the RTX 3080 (CUDA), one run each, one hold of the
  card's lock a run, the release binary at f1f255547, `sync_stages = true`.
  The 41 points took 1369 s of the card. No HIP run was made.

## What it says

- **The counts drift with the molecule. They do not settle.** From step 2 the
  Z-vectors take 9 to 13, 9 to 14 and 9 to 15 products, rising to steps 17 to
  22 and falling again. No step runs away, and none needs a restart.
- **The CASSCF jumps by one macro iteration.** It takes 4, but 5 at steps 15 to
  22, and the J/K passes go from 79 to 107 with it. The jump costs about 1.3 s
  of a 34 s step.
- **The ledger's step is easier than a real one.** It moves one atom. Here
  every atom moves, up to 0.060 bohr a step:

| | The ledger's `step` | Steps 2 to 40 |
|---|---:|---:|
| CASSCF gradient norm at the start | 5.6e-4 | 6.1e-3 to 1.3e-2 |
| First Z-vector residuals | 1.5e-4 to 5.3e-4 | 2.0e-3 to 6.2e-3 |
| Macro iterations | 3 | 4 or 5 |
| CASSCF J/K passes | 49 | 73 to 109 |
| Products: state 0, state 1, h_PQ | 6, 7, 7 | 9–13, 9–14, 9–15 |
| Steps' runs, s | 27.2 | 30.0 to 34.6 |

- **The seconds that grow are the solvers'.** The CASSCF and the two
  Z-vector rows are 23 % of the ledger's step and 36 % of step 21. The class
  walks, 7.0 to 7.2 s, and the derivative pass, 3.3 to 3.4 s, do not move.
  82 to 84 % of a step is blocked in a sync.
- **The carried start still pays.** At step 21, among the hardest, `cold` takes
  33, 34 and 36 products and a 14-product probe against 13, 13 and 15, and
  52 s against 34 s.

## The gradients hold

Each carried step against a `cold` run at the same geometry, both states'
gradients, the bar 1e-6 hartree/bohr (#4969). The coupling is relative to its
largest component, sign aligned. ΔE, in hartree, is not gated.

| Step | Max \|Δg\| | Coupling | Max \|ΔE\| | |
|---:|---:|---:|---:|---|
| 2 | 1.3e-07 | 1.2e-07 | 2.4e-10 | pass |
| 21 | 3.8e-08 | 3.6e-08 | 1.0e-10 | pass |
| 40 | 5.1e-08 | 5.8e-08 | 2.6e-10 | pass |

## The energy

- **The forces are the energy's.** At step 0, along the sum of the unit
  gradient and the unit velocity, g·s is 0.2302662604 and the Richardson
  central difference of the energy (h = 0.01 and 0.02 bohr) 0.2302662436:
  1.7e-8 apart, against 1e-6 (`check`).
- **The total energy swings, it does not drift.** Its least-squares slope is
  2.4e-7 hartree a step, 5.4e-6 of the mean kinetic energy (0.0436 hartree),
  but the swing about it is 77 µhartree rms, and the energy goes as far as 243
  from its start, so 40 steps cannot resolve that slope.
- **The swing is Verlet's own.** The integrator conserves a shadow energy,
  E + Δt² (v·V″v / 12 − g·M⁻¹g / 24), to Δt⁴. Computed from the stored
  gradients, it stays within 1.6 µhartree over steps 1 to 39, 150 times
  tighter. Its slope is 5.4e-9 hartree a step, 1.2e-7 of the mean kinetic
  energy, below its own 0.6 µhartree rms. **So no drift from the solvers'
  tolerances shows in 20 fs.**
- **The momenta:** the total momentum ends at 2.0e-9 and the angular at
  1.0e-4 atomic units, from zero. A carried gradient leaves a net torque of up
  to 6.0e-7 hartree, where the three `cold` ones leave under 1e-9, at
  their tighter response tolerance.

[`tolerances.md`](tolerances.md) compares other tolerances' shadow energies
with this trajectory's. The raw energy's swing would hide a solver's drift.

## Verdict

| Row | Verdict |
|---|---|
| The extrapolated starts along a trajectory | nothing to port: they hold for 40 steps, at 9 to 15 products against `cold`'s 23 to 36 |
| Today's tolerances | keep `response_tolerance`: its drift is 1e-8's, and 1e-5 misses the gradient's and the coupling's 1e-6 bars. Set `conv_tol` to 1e-9: it saves a macro iteration where the gradient is already converged ([`tolerances.md`](tolerances.md), #7123) |
| A higher-order start | port four points: 7 to 10 of a step's 31 to 41 Z-vector products fewer ([`predictors.md`](predictors.md), #7124) |
| Multiple time-stepping | an option at k = 2 or 3, for one state above a gap of 0.076 hartree: 18 and 33 % less time a step, the energy's swing Verlet's and 1.35 times it. Not settled for L-RSB, whose gaps are smaller ([`mts.md`](mts.md), #7704) |
| A CASSCF stopped before it converges | no port: one macro iteration early holds the gradient, but looser tolerances already stop there, and two early does not hold ([`early.md`](early.md), #7708) |
| Counts from the ledger's step | low for a real step: a decapentaene lever counted on `../step_redundancy/`'s step should be read against this table |

## The states

On this box in `.temp/m146/trajectory/base/` (gitignored, 431 MiB in all, 10.5
MiB a step), for #7123 and #7124:

| Path | What |
|---|---|
| `trajectory.json` | The settings `run` refuses to resume without |
| `step_<n>.xyz`, `.toml`, `.log`, `.meta.json` | A step's geometry (Å), config, debug log, and card and load |
| `step_<n>.state.json` | `x` and `v` (bohr, atomic units), the QD energies, potential, kinetic and total energy |
| `step_<n>/casscf_orbitals.npy`, `casscf_ci.npy` | The orbitals, AO × MO, and the CI, determinants × roots |
| `step_<n>/nevpt2_z_orbital.npy`, `nevpt2_z_ci.npy` | The two states' Z-vector columns |
| `step_<n>/nevpt2_hpq_z_orbital.npy`, `nevpt2_hpq_z_ci.npy` | h_PQ's Z-vector |
| `step_<n>/gradient.npy`, `nac.npy` | Both states' gradients, 2 × 22 × 3, and the coupling, 22 × 3 |
| `cold_<n>/`, `check_{m,p}{1,2}/` | The `cold` runs and the finite difference's four energies |

The binary's `nevpt2_response.json` in a step's directory names the columns'
states and holds ρ. A first residual is in the log alone, to four digits, so
it cannot check a recomputed one to 1e-8 relative, as #7124 asks.

## Running it

```bash
cd experimental/step_redundancy
python3 ledger.py run --system decapentaene --only converged
cd ../step_trajectory
python3 trajectory.py run --steps 0   # then check, run, cold, table
```

Each run takes the card's lock itself and pauses after it, so never wrap this
in `with_gpu_card`. `run` resumes at the first missing step.
`--response-tolerance`, `--conv-tol-grad`, `--conv-tol`, `--dt`, `--kelvin`, `--seed` and
`--steps` change the trajectory, under another `--name`. `--states` is where
the states go, `states/` here by default. `table` exits 1 when a `cold` row
fails. `compare` reads several trajectories against the tightest, `again` runs
single steps of one at other tolerances, and `run --prune` keeps a step's
arrays only while a next step starts from them
([`tolerances.md`](tolerances.md)).

## Every step

‖g‖ is the CASSCF's orbital gradient norm at its start. The products and first
residuals are state 0's, state 1's and h_PQ's; step 0 has no carried column.

| Step | E − E(0), µhartree | T, mhartree | \|g\| at the start | Macro | J/K passes | Sigmas: CASSCF, Z | Products | First residuals | Steps' runs, s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.00 | 28.50 | 2.1e-02 | 4 | 71 | 770, 3088 | 11, 11, 11 | – | 32.2 |
| 1 | 2.65 | 28.09 | 4.7e-02 | 5 | 97 | 1140, 2436 | 11, 11, 12 | 6.7e-03, 8.7e-03, 6.2e-03 | 32.0 |
| 2 | 4.35 | 29.05 | 1.0e-02 | 4 | 73 | 844, 2055 | 9, 10, 9 | 2.6e-03, 2.9e-03, 2.3e-03 | 30.0 |
| 3 | 2.01 | 31.42 | 1.1e-02 | 4 | 73 | 856, 2067 | 9, 9, 10 | 2.6e-03, 3.0e-03, 2.4e-03 | 30.2 |
| 4 | -8.52 | 35.14 | 1.1e-02 | 4 | 73 | 867, 2102 | 9, 9, 10 | 2.8e-03, 3.2e-03, 2.6e-03 | 30.3 |
| 5 | -30.93 | 40.06 | 1.1e-02 | 4 | 75 | 946, 2197 | 9, 10, 10 | 2.9e-03, 3.3e-03, 2.8e-03 | 30.6 |
| 6 | -66.34 | 45.79 | 1.1e-02 | 4 | 75 | 981, 2535 | 10, 11, 11 | 3.1e-03, 3.3e-03, 3.0e-03 | 31.2 |
| 7 | -111.83 | 51.80 | 1.1e-02 | 4 | 75 | 938, 2412 | 10, 11, 11 | 3.2e-03, 3.3e-03, 3.4e-03 | 31.0 |
| 8 | -160.64 | 57.37 | 9.8e-03 | 4 | 75 | 921, 2444 | 11, 11, 11 | 3.4e-03, 3.3e-03, 4.3e-03 | 31.1 |
| 9 | -204.16 | 61.75 | 8.4e-03 | 4 | 77 | 993, 2478 | 11, 11, 12 | 3.6e-03, 3.4e-03, 5.2e-03 | 31.3 |
| 10 | -233.89 | 64.28 | 7.0e-03 | 4 | 77 | 991, 2486 | 11, 11, 12 | 3.7e-03, 3.4e-03, 5.9e-03 | 31.3 |
| 11 | -242.62 | 64.53 | 6.1e-03 | 4 | 77 | 1003, 2565 | 11, 11, 13 | 3.7e-03, 3.4e-03, 6.2e-03 | 31.5 |
| 12 | -225.51 | 62.39 | 6.1e-03 | 4 | 77 | 999, 2577 | 11, 11, 13 | 3.7e-03, 3.4e-03, 6.0e-03 | 31.9 |
| 13 | -182.59 | 58.18 | 7.3e-03 | 4 | 79 | 1077, 2653 | 11, 11, 14 | 3.7e-03, 3.2e-03, 5.6e-03 | 32.9 |
| 14 | -121.64 | 52.59 | 9.0e-03 | 4 | 79 | 1095, 2737 | 12, 11, 14 | 3.6e-03, 3.1e-03, 5.2e-03 | 32.6 |
| 15 | -57.87 | 46.59 | 1.1e-02 | 5 | 107 | 1556, 2840 | 12, 12, 15 | 3.8e-03, 3.3e-03, 5.1e-03 | 33.9 |
| 16 | -7.96 | 41.15 | 1.2e-02 | 5 | 109 | 1625, 2833 | 12, 12, 15 | 4.1e-03, 3.7e-03, 5.0e-03 | 34.0 |
| 17 | 17.63 | 37.05 | 1.3e-02 | 5 | 107 | 1563, 2985 | 13, 13, 15 | 4.4e-03, 4.2e-03, 5.0e-03 | 34.6 |
| 18 | 18.01 | 34.69 | 1.3e-02 | 5 | 107 | 1577, 3005 | 13, 13, 15 | 4.6e-03, 4.6e-03, 5.0e-03 | 34.1 |
| 19 | -0.70 | 34.08 | 1.3e-02 | 5 | 107 | 1561, 3067 | 13, 14, 15 | 4.8e-03, 4.9e-03, 4.9e-03 | 34.3 |
| 20 | -30.30 | 34.94 | 1.2e-02 | 5 | 107 | 1569, 3079 | 13, 14, 15 | 4.9e-03, 5.0e-03, 4.9e-03 | 34.2 |
| 21 | -63.72 | 36.80 | 1.1e-02 | 5 | 109 | 1663, 3025 | 13, 13, 15 | 4.9e-03, 4.9e-03, 4.8e-03 | 34.3 |
| 22 | -95.76 | 39.14 | 1.1e-02 | 5 | 109 | 1649, 3011 | 13, 13, 15 | 4.8e-03, 4.7e-03, 4.7e-03 | 34.5 |
| 23 | -122.54 | 41.47 | 1.0e-02 | 4 | 83 | 1256, 3008 | 12, 13, 15 | 4.6e-03, 4.3e-03, 4.5e-03 | 33.0 |
| 24 | -141.17 | 43.35 | 9.9e-03 | 4 | 81 | 1182, 2878 | 12, 12, 14 | 4.1e-03, 3.9e-03, 4.3e-03 | 32.2 |
| 25 | -149.97 | 44.49 | 9.9e-03 | 4 | 79 | 1089, 2878 | 12, 12, 14 | 3.6e-03, 3.3e-03, 4.0e-03 | 32.1 |
| 26 | -149.02 | 44.76 | 9.9e-03 | 4 | 79 | 1096, 2723 | 11, 11, 14 | 3.1e-03, 2.8e-03, 3.7e-03 | 31.8 |
| 27 | -139.99 | 44.15 | 9.9e-03 | 4 | 79 | 1088, 2606 | 11, 11, 13 | 2.9e-03, 2.6e-03, 3.9e-03 | 31.8 |
| 28 | -125.09 | 42.77 | 9.8e-03 | 4 | 79 | 1089, 2504 | 11, 11, 12 | 3.0e-03, 2.7e-03, 4.2e-03 | 31.5 |
| 29 | -106.13 | 40.85 | 9.6e-03 | 4 | 77 | 1014, 2444 | 10, 11, 12 | 3.1e-03, 2.8e-03, 4.6e-03 | 31.0 |
| 30 | -84.33 | 38.64 | 9.5e-03 | 4 | 77 | 1014, 2419 | 10, 11, 12 | 3.3e-03, 2.9e-03, 4.6e-03 | 31.2 |
| 31 | -60.58 | 36.50 | 9.5e-03 | 4 | 75 | 939, 2423 | 10, 11, 12 | 3.4e-03, 3.1e-03, 4.1e-03 | 31.0 |
| 32 | -35.68 | 34.80 | 9.8e-03 | 4 | 75 | 943, 2368 | 10, 10, 12 | 3.4e-03, 3.2e-03, 3.5e-03 | 31.0 |
| 33 | -11.15 | 33.92 | 1.0e-02 | 4 | 75 | 953, 2348 | 10, 10, 11 | 3.4e-03, 3.3e-03, 2.9e-03 | 30.5 |
| 34 | 9.49 | 34.27 | 1.1e-02 | 4 | 75 | 961, 2336 | 10, 10, 11 | 3.4e-03, 3.4e-03, 2.4e-03 | 30.6 |
| 35 | 20.12 | 36.16 | 1.2e-02 | 4 | 75 | 948, 2347 | 10, 10, 11 | 3.4e-03, 3.4e-03, 2.2e-03 | 30.9 |
| 36 | 13.87 | 39.74 | 1.3e-02 | 4 | 75 | 954, 2318 | 10, 10, 11 | 3.3e-03, 3.4e-03, 2.1e-03 | 30.8 |
| 37 | -13.17 | 44.91 | 1.3e-02 | 4 | 75 | 944, 2311 | 10, 10, 11 | 3.2e-03, 3.3e-03, 2.1e-03 | 30.8 |
| 38 | -59.15 | 51.22 | 1.3e-02 | 4 | 75 | 948, 2313 | 10, 10, 11 | 3.1e-03, 3.1e-03, 2.0e-03 | 30.8 |
| 39 | -116.68 | 57.95 | 1.3e-02 | 4 | 77 | 1028, 2326 | 10, 10, 11 | 3.0e-03, 2.9e-03, 2.0e-03 | 31.0 |
| 40 | -175.29 | 64.21 | 1.2e-02 | 4 | 75 | 947, 2358 | 10, 10, 11 | 2.8e-03, 2.8e-03, 2.1e-03 | 31.1 |
