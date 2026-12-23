# The coupled PCG from a carried (x, δ) (#5415)

`src/coupled_carried.rs` and the `coupled_carried` binary. The points are
those of #4853 (`path.md`): x_k = x₀ + k (x₁ − x₀), k = 0, 1, 2, each a converged
SA-CASSCF carried from k − 1's. At each point the binary solves two
physical columns: root 1's g_1 with no CI rows, and the coupling's
g^(01). They are solved at the carried step's `response_tolerance` 1e-6
(#4969). The coupling's tolerance is `nac::tolerance(1e-6, E_1 − E_0)`.
Everything runs in one process on one H̃ a point, in this order:

- **carried** (k ≥ 1): `BlockTenants::solve` from λ₀ = transport(λ_{k−1}),
  where λ_{k−1} is this row's own λ at point k − 1. H̃ is handed point
  k − 1's ρ (`RelaxedHessian::probed`), so no probe runs. This is the
  carried step's solve (#4966). At k = 0 the same call runs from zero
  with its probe ("block, cold"), and that seeds the row.
- **coupled, cold**: `coupled::solve` (#4799) from zero, one column a
  call.
- **coupled_carried** (k ≥ 1): λ₀ = transport(λ_{k−1}), where λ_{k−1}
  is this row's own λ (at k = 0, the cold coupled λ). One
  `apply_coupled` gives r₀ = b + A λ₀, whose CI rows are projected off
  every root. Then `coupled::solve` solves `A Δ = −r₀` from zero to the
  column's own absolute stop, and λ = λ₀ + Δ. That is a PCG from λ₀,
  whose first residual is r₀. ρ is handed over as the carried row's is.
  The coupled solve reads no ρ, so no probe runs.
- **reference**: `BlockTenants::solve` from zero at the harness's 1e-10
  (the coupling's at `nac::tolerance(1e-10, gap)`), with H̃'s response at
  `response_tolerance_for` that tolerance. It runs last, so nothing it
  harvests serves the 1e-6 rows.

The 1e-6 rows run with H̃'s response at `response_tolerance_for` the
tighter 1e-6 column. The CI response's deflation is harvested by the first
product on H̃, which is the carried row's, as in the step. **Products are
of two kinds.** The block solve's are products of H̃: a J/K pass and an
inner CI solve each, the probe's among them. The coupled PCG's are
products of the coupled operator: a J/K pass and two sigmas a root, with
r₀'s among them. Seconds, J/K passes and sigmas compare across the two
kinds.

**The bars** (the issue's Acceptance). Each row's unreduced residual, from
the harness's `unreduced` on its own column, is at or under the column's
tolerance (the solver's bar). Each row's λ is within 2 t / ρ of the
reference λ, where t is the 1e-6 column's tolerance and ρ the probe's
(`carried.md`'s bar). Every reference residual is at or under its 1e-10
tolerance. Decapentaene is gated, and L-RSB's lines are printed, not
gated, as in every harness binary. The harness has no derivative pass, so
the gradients-and-coupling bar is carried through λ. The rows share
b^x, and Δg = Δλᵀ ∂_x R, so the error scales with ‖λ − λ_ref‖ against
the carried row's. That row is the setting #4969 accepted.

## The run

One process on one NVIDIA H100 PCIe 80 GB (x86, driver 580.196.11,
preset `cuda`, the release binary). The card's lock was held for the whole
process (`with_gpu_card cuda`). When the lock was taken, the card had no
compute process and 0 MiB used. Wall time was 386.9 s. HIP was not run,
and no tier-4 gate covers `experimental/`. The command, from the
repository root:

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/zvector_solves/target/release/coupled_carried \
  --lrsb <md_step> --scratch <dir>'
```

`<md_step>` is a directory beside a `261213` link to the converged run.
It holds a link to `lrsb_md.xyz` and a copy of `lrsb_carried.toml` whose
`input` line names this machine's path. The copy is needed because the
original's line names the workstation's.

All 76 `acceptance:` lines are `ok`. Decapentaene's 38 gated lines have a
worst residual of 0.978 of the tolerance and a worst ‖λ − λ_ref‖ of 0.371
of 2 t / ρ. L-RSB's 38 have 0.995 and 0.223. Every reference residual is
under its 1e-10 tolerance.

## The L-RSB step, both columns (H100 PCIe (x86))

| Point | Solve | Products | J/K passes | Sigmas | Seconds | Against carried |
|---|---|---|---|---|---|---|
| k = 1 | carried (block) | 43 of H̃ | 94 | 3431 | 19.88 | |
| k = 1 | coupled, cold | 82 coupled | 164 | 328 | 21.35 | +1.47 s |
| k = 1 | coupled_carried | 66 coupled | 132 | 264 | 17.45 | −2.43 s (−12 %) |
| k = 2 | carried (block) | 42 of H̃ | 92 | 3386 | 18.81 | |
| k = 2 | coupled, cold | 82 coupled | 164 | 328 | 20.05 | +1.24 s |
| k = 2 | coupled_carried | 67 coupled | 134 | 268 | 17.04 | −1.77 s (−9 %) |

Decapentaene's sums (H100 PCIe (x86)): at k = 1, 0.99 s for carried, 1.30 s
for coupled cold and 0.97 s for coupled_carried. At k = 2 they are 0.77 s,
0.91 s and 0.69 s, from 17, 65 and 49 products.

## The verdict

- **The carried start takes the coupled PCG 18 to 25 % fewer products.**
  On L-RSB it falls from 82 to 66 and 67 coupled products. That is 37 → 29
  on g_1 and 45 → 37 and 38 on the coupling, where r₀ leaves 5.5e-2 and
  6.0e-2 of ‖b‖. On decapentaene it falls from 65 and 66 to 49 and 51.
  That is about 1.3 decades of a solve, at about 6 products a decade a
  column.
- **Against the block solve's carried start it is a small win.** On L-RSB
  coupled_carried is 1.8 and 2.4 s faster over the two columns (9 to
  12 %), about 1 s a column. It makes about 40 more J/K passes but 13 times
  fewer sigmas, and the block solve's inner CI solves are what cost it.
  On decapentaene the two are within 0.1 s. Cold, the coupled PCG loses
  to the carried block solve by 1.2 to 1.5 s, which is #4986's finding.
  The start is what makes it a lever.
- **Its λ is further from the reference.** ‖λ − λ_ref‖ is 0.85 to 1.6
  times the carried row's on L-RSB, and 2.9 to 3.6 times on decapentaene.
  Both are within 2 t / ρ. The coupled PCG stops on its own true residual
  at t times min(1, min_r 2 w_r), and its residuals sit nearer the bar
  (0.75 to 0.99 of t against the block solve's 0.51 to 0.64). #4969
  measured the carried setting's errors at 3.45e-8 Eh/bohr (gradient)
  and 5.53e-8 (the coupling, relative) on decapentaene. At 3.6 times they
  are about 1.3e-7 and 2.0e-7 (p), still five times under 1e-6. The port
  measures the step's own.
- **Does the carried step's config change? Yes, once the refusal is
  lifted.** `[casscf] response_solve = "coupled"` with `start = "input"`
  would save about 1 s a Z-vector on L-RSB, about 3 s (p) over the step's
  three Z-vectors on this card. The port lifts the step's refusal and runs
  the coupled solve from the transported (x, δ) with ρ carried. It checks
  the step's gradients and coupling against the cold 1e-10 step within
  1e-6, and then switches the carried step's config. Until then the config
  stays as it is: the block solve, carried, at 1e-6.

## decapentaene SA(2)-CAS(10,10)

### k = 0

CASSCF 6 macro iterations, |g| 5.5e-8, 2.7 s; 6829 pairs, 63504 determinants a root; H̃'s build 16 J/K passes, 0.07 s; ρ 2.2522e-1 (the cold block solve's probe)

| Column | Solve | ‖r₀‖ / ‖b‖ | Products | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_ref‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | block, cold | 1 | 21 | 11 | 1527 | 44 | 2109 | 1.01 | 0.433 | 0.0534 |
| g_1, no CI rows | coupled, cold | 1 | 26 | 0 | 104 | 52 | 287 | 0.46 | 0.788 | 0.1807 |
| g_1, no CI rows | reference (block, 1e-10, cold) | 1 | 17 | 0 | 1249 | 36 | 1709 | 0.79 | 0.133 of 1.00e-10 | |
| coupling g^(01) | block, cold | 1 | 11 | 0 | 786 | 24 | 1093 | 0.53 | 0.330 | 0.0366 |
| coupling g^(01) | coupled, cold | 1 | 30 | 0 | 120 | 60 | 331 | 0.56 | 0.691 | 0.1624 |
| coupling g^(01) | reference (block, 1e-10, cold) | 1 | 18 | 0 | 1287 | 38 | 1766 | 0.82 | 0.162 of 1.69e-11 | |

| Solve (both columns) | Products | J/K passes | Sigmas | Seconds |
|---|---|---|---|---|
| block, cold | 32 | 68 | 2313 | 1.53 |
| coupled, cold | 56 | 112 | 224 | 1.02 |

### k = 1

CASSCF 4 macro iterations, |g| 4.9e-8, 1.6 s; 6829 pairs, 63504 determinants a root; H̃'s build 16 J/K passes, 0.07 s; ρ 2.2522e-1 (handed over)

| Column | Solve | ‖r₀‖ / ‖b‖ | Products | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_ref‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | carried | 2.592e-2 | 8 | 0 | 646 | 20 | 916 | 0.48 | 0.558 | 0.1051 |
| g_1, no CI rows | coupled, cold | 1 | 31 | 0 | 124 | 62 | 342 | 0.62 | 0.700 | 0.1944 |
| g_1, no CI rows | coupled_carried | 2.592e-2 | 23 | 0 | 92 | 46 | 257 | 0.49 | 0.826 | 0.3016 |
| g_1, no CI rows | reference (block, 1e-10, cold) | 1 | 17 | 0 | 1252 | 36 | 1693 | 0.65 | 0.397 of 1.00e-10 | |
| coupling g^(01) | carried | 2.672e-2 | 9 | 0 | 688 | 22 | 965 | 0.51 | 0.482 | 0.0659 |
| coupling g^(01) | coupled, cold | 1 | 35 | 0 | 140 | 70 | 386 | 0.68 | 0.631 | 0.1439 |
| coupling g^(01) | coupled_carried | 2.672e-2 | 28 | 0 | 112 | 56 | 312 | 0.48 | 0.682 | 0.1928 |
| coupling g^(01) | reference (block, 1e-10, cold) | 1 | 18 | 0 | 1295 | 38 | 1754 | 0.68 | 0.392 of 1.70e-11 | |

| Solve (both columns) | Products | J/K passes | Sigmas | Seconds |
|---|---|---|---|---|
| carried | 17 | 42 | 1334 | 0.99 |
| coupled, cold | 66 | 132 | 264 | 1.30 |
| coupled_carried | 51 | 102 | 204 | 0.97 |

### k = 2

CASSCF 5 macro iterations, |g| 4.0e-9, 1.9 s; 6829 pairs, 63504 determinants a root; H̃'s build 16 J/K passes, 0.06 s; ρ 2.2522e-1 (handed over)

| Column | Solve | ‖r₀‖ / ‖b‖ | Products | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_ref‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | carried | 2.496e-2 | 8 | 0 | 642 | 20 | 910 | 0.38 | 0.515 | 0.1017 |
| g_1, no CI rows | coupled, cold | 1 | 31 | 0 | 124 | 62 | 342 | 0.43 | 0.734 | 0.1904 |
| g_1, no CI rows | coupled_carried | 2.496e-2 | 22 | 0 | 88 | 44 | 246 | 0.32 | 0.954 | 0.3709 |
| g_1, no CI rows | reference (block, 1e-10, cold) | 1 | 18 | 0 | 1304 | 38 | 1764 | 0.73 | 0.141 of 1.00e-10 | |
| coupling g^(01) | carried | 2.557e-2 | 9 | 0 | 688 | 22 | 961 | 0.39 | 0.563 | 0.0907 |
| coupling g^(01) | coupled, cold | 1 | 34 | 0 | 136 | 68 | 375 | 0.48 | 0.979 | 0.2197 |
| coupling g^(01) | coupled_carried | 2.557e-2 | 27 | 0 | 108 | 54 | 301 | 0.37 | 0.953 | 0.2776 |
| coupling g^(01) | reference (block, 1e-10, cold) | 1 | 19 | 0 | 1351 | 40 | 1833 | 0.78 | 0.136 of 1.71e-11 | |

| Solve (both columns) | Products | J/K passes | Sigmas | Seconds |
|---|---|---|---|---|
| carried | 17 | 42 | 1330 | 0.77 |
| coupled, cold | 65 | 130 | 260 | 0.91 |
| coupled_carried | 49 | 98 | 196 | 0.69 |

## L-RSB SA(2)-CAS(12,12), one MD step

### k = 0

CASSCF 2 macro iterations, |g| 6.6e-9, 10.0 s; 43713 pairs, 853776 determinants a root; H̃'s build 34 J/K passes, 1.75 s; ρ 1.9039e-1 (the cold block solve's probe)

| Column | Solve | ‖r₀‖ / ‖b‖ | Products | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_ref‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | block, cold | 1 | 44 | 20 | 3304 | 90 | 4100 | 18.94 | 0.476 | 0.1714 |
| g_1, no CI rows | coupled, cold | 1 | 37 | 0 | 148 | 74 | 408 | 9.00 | 0.695 | 0.1614 |
| g_1, no CI rows | reference (block, 1e-10, cold) | 1 | 42 | 0 | 3127 | 86 | 3876 | 17.43 | 0.358 of 1.00e-10 | |
| coupling g^(01) | block, cold | 1 | 33 | 0 | 2403 | 68 | 2985 | 13.48 | 0.309 | 0.0751 |
| coupling g^(01) | coupled, cold | 1 | 44 | 0 | 176 | 88 | 485 | 10.91 | 0.995 | 0.2233 |
| coupling g^(01) | reference (block, 1e-10, cold) | 1 | 48 | 0 | 3478 | 98 | 4314 | 20.15 | 0.561 of 6.42e-12 | |

| Solve (both columns) | Products | J/K passes | Sigmas | Seconds |
|---|---|---|---|---|
| block, cold | 77 | 158 | 5707 | 32.42 |
| coupled, cold | 81 | 162 | 324 | 19.91 |

### k = 1

CASSCF 5 macro iterations, |g| 1.9e-8, 27.3 s; 43713 pairs, 853776 determinants a root; H̃'s build 34 J/K passes, 1.76 s; ρ 1.9039e-1 (handed over)

| Column | Solve | ‖r₀‖ / ‖b‖ | Products | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_ref‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | carried | 5.505e-2 | 18 | 0 | 1483 | 40 | 1857 | 8.70 | 0.570 | 0.1295 |
| g_1, no CI rows | coupled, cold | 1 | 37 | 0 | 148 | 74 | 408 | 9.56 | 0.760 | 0.1777 |
| g_1, no CI rows | coupled_carried | 5.505e-2 | 29 | 0 | 116 | 58 | 323 | 7.84 | 0.749 | 0.1741 |
| g_1, no CI rows | reference (block, 1e-10, cold) | 1 | 42 | 0 | 3133 | 86 | 3864 | 17.57 | 0.364 of 1.00e-10 | |
| coupling g^(01) | carried | 5.970e-2 | 25 | 0 | 1948 | 54 | 2429 | 11.18 | 0.507 | 0.1259 |
| coupling g^(01) | coupled, cold | 1 | 45 | 0 | 180 | 90 | 496 | 11.79 | 0.715 | 0.1531 |
| coupling g^(01) | coupled_carried | 5.970e-2 | 37 | 0 | 148 | 74 | 411 | 9.61 | 0.974 | 0.2037 |
| coupling g^(01) | reference (block, 1e-10, cold) | 1 | 48 | 0 | 3504 | 98 | 4328 | 19.73 | 0.530 of 6.47e-12 | |

| Solve (both columns) | Products | J/K passes | Sigmas | Seconds |
|---|---|---|---|---|
| carried | 43 | 94 | 3431 | 19.88 |
| coupled, cold | 82 | 164 | 328 | 21.35 |
| coupled_carried | 66 | 132 | 264 | 17.45 |

### k = 2

CASSCF 5 macro iterations, |g| 1.9e-8, 25.2 s; 43713 pairs, 853776 determinants a root; H̃'s build 34 J/K passes, 1.75 s; ρ 1.9039e-1 (handed over)

| Column | Solve | ‖r₀‖ / ‖b‖ | Products | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_ref‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | carried | 5.521e-2 | 18 | 0 | 1491 | 40 | 1861 | 8.26 | 0.576 | 0.1334 |
| g_1, no CI rows | coupled, cold | 1 | 37 | 0 | 148 | 74 | 408 | 9.08 | 0.823 | 0.1965 |
| g_1, no CI rows | coupled_carried | 5.521e-2 | 29 | 0 | 116 | 58 | 323 | 7.30 | 0.803 | 0.1834 |
| g_1, no CI rows | reference (block, 1e-10, cold) | 1 | 42 | 0 | 3155 | 86 | 3874 | 17.41 | 0.372 of 1.00e-10 | |
| coupling g^(01) | carried | 5.991e-2 | 24 | 0 | 1895 | 52 | 2348 | 10.55 | 0.640 | 0.1803 |
| coupling g^(01) | coupled, cold | 1 | 45 | 0 | 180 | 90 | 496 | 10.97 | 0.778 | 0.1642 |
| coupling g^(01) | coupled_carried | 5.991e-2 | 38 | 0 | 152 | 76 | 422 | 9.74 | 0.795 | 0.1535 |
| coupling g^(01) | reference (block, 1e-10, cold) | 1 | 48 | 0 | 3523 | 98 | 4336 | 19.70 | 0.498 of 6.51e-12 | |

| Solve (both columns) | Products | J/K passes | Sigmas | Seconds |
|---|---|---|---|---|
| carried | 42 | 92 | 3386 | 18.81 |
| coupled, cold | 82 | 164 | 328 | 20.05 |
| coupled_carried | 67 | 134 | 268 | 17.04 |


## The acceptance lines

```text
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / g_1, no CI rows / reference: unreduced residual 1.335e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / g_1, no CI rows / block, cold: unreduced residual 4.332e-7 <= tolerance 1.000e-6: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / g_1, no CI rows / block, cold: ‖λ − λ_ref‖ 4.744e-7 <= 2 t / ρ 8.880e-6 (ρ 2.2522e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / g_1, no CI rows / coupled, cold: unreduced residual 7.878e-7 <= tolerance 1.000e-6: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / g_1, no CI rows / coupled, cold: ‖λ − λ_ref‖ 1.604e-6 <= 2 t / ρ 8.880e-6 (ρ 2.2522e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / coupling g^(01) / reference: unreduced residual 2.731e-12 <= tolerance 1.688e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / coupling g^(01) / block, cold: unreduced residual 5.569e-8 <= tolerance 1.688e-7: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / coupling g^(01) / block, cold: ‖λ − λ_ref‖ 5.491e-8 <= 2 t / ρ 1.499e-6 (ρ 2.2522e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / coupling g^(01) / coupled, cold: unreduced residual 1.167e-7 <= tolerance 1.688e-7: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / coupling g^(01) / coupled, cold: ‖λ − λ_ref‖ 2.435e-7 <= 2 t / ρ 1.499e-6 (ρ 2.2522e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / g_1, no CI rows / reference: unreduced residual 3.974e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / g_1, no CI rows / carried: unreduced residual 5.578e-7 <= tolerance 1.000e-6: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / g_1, no CI rows / carried: ‖λ − λ_ref‖ 9.335e-7 <= 2 t / ρ 8.880e-6 (ρ 2.2522e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / g_1, no CI rows / coupled, cold: unreduced residual 6.997e-7 <= tolerance 1.000e-6: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / g_1, no CI rows / coupled, cold: ‖λ − λ_ref‖ 1.726e-6 <= 2 t / ρ 8.880e-6 (ρ 2.2522e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / g_1, no CI rows / coupled_carried: unreduced residual 8.265e-7 <= tolerance 1.000e-6: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / g_1, no CI rows / coupled_carried: ‖λ − λ_ref‖ 2.679e-6 <= 2 t / ρ 8.880e-6 (ρ 2.2522e-1); carried's 9.335e-7, ratio 2.870: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / coupling g^(01) / reference: unreduced residual 6.661e-12 <= tolerance 1.698e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / coupling g^(01) / carried: unreduced residual 8.184e-8 <= tolerance 1.698e-7: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / coupling g^(01) / carried: ‖λ − λ_ref‖ 9.941e-8 <= 2 t / ρ 1.507e-6 (ρ 2.2522e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / coupling g^(01) / coupled, cold: unreduced residual 1.071e-7 <= tolerance 1.698e-7: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / coupling g^(01) / coupled, cold: ‖λ − λ_ref‖ 2.169e-7 <= 2 t / ρ 1.507e-6 (ρ 2.2522e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / coupling g^(01) / coupled_carried: unreduced residual 1.158e-7 <= tolerance 1.698e-7: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / coupling g^(01) / coupled_carried: ‖λ − λ_ref‖ 2.906e-7 <= 2 t / ρ 1.507e-6 (ρ 2.2522e-1); carried's 9.941e-8, ratio 2.923: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / g_1, no CI rows / reference: unreduced residual 1.413e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / g_1, no CI rows / carried: unreduced residual 5.147e-7 <= tolerance 1.000e-6: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / g_1, no CI rows / carried: ‖λ − λ_ref‖ 9.027e-7 <= 2 t / ρ 8.880e-6 (ρ 2.2522e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / g_1, no CI rows / coupled, cold: unreduced residual 7.340e-7 <= tolerance 1.000e-6: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / g_1, no CI rows / coupled, cold: ‖λ − λ_ref‖ 1.691e-6 <= 2 t / ρ 8.880e-6 (ρ 2.2522e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / g_1, no CI rows / coupled_carried: unreduced residual 9.539e-7 <= tolerance 1.000e-6: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / g_1, no CI rows / coupled_carried: ‖λ − λ_ref‖ 3.294e-6 <= 2 t / ρ 8.880e-6 (ρ 2.2522e-1); carried's 9.027e-7, ratio 3.649: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / coupling g^(01) / reference: unreduced residual 2.325e-12 <= tolerance 1.707e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / coupling g^(01) / carried: unreduced residual 9.606e-8 <= tolerance 1.707e-7: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / coupling g^(01) / carried: ‖λ − λ_ref‖ 1.375e-7 <= 2 t / ρ 1.516e-6 (ρ 2.2522e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / coupling g^(01) / coupled, cold: unreduced residual 1.670e-7 <= tolerance 1.707e-7: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / coupling g^(01) / coupled, cold: ‖λ − λ_ref‖ 3.330e-7 <= 2 t / ρ 1.516e-6 (ρ 2.2522e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / coupling g^(01) / coupled_carried: unreduced residual 1.626e-7 <= tolerance 1.707e-7: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / coupling g^(01) / coupled_carried: ‖λ − λ_ref‖ 4.208e-7 <= 2 t / ρ 1.516e-6 (ρ 2.2522e-1); carried's 1.375e-7, ratio 3.061: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / g_1, no CI rows / reference: unreduced residual 3.579e-11 <= tolerance 1.000e-10: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / g_1, no CI rows / block, cold: unreduced residual 4.760e-7 <= tolerance 1.000e-6: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / g_1, no CI rows / block, cold: ‖λ − λ_ref‖ 1.800e-6 <= 2 t / ρ 1.050e-5 (ρ 1.9039e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / g_1, no CI rows / coupled, cold: unreduced residual 6.951e-7 <= tolerance 1.000e-6: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / g_1, no CI rows / coupled, cold: ‖λ − λ_ref‖ 1.695e-6 <= 2 t / ρ 1.050e-5 (ρ 1.9039e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / coupling g^(01) / reference: unreduced residual 3.602e-12 <= tolerance 6.421e-12: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / coupling g^(01) / block, cold: unreduced residual 1.982e-8 <= tolerance 6.421e-8: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / coupling g^(01) / block, cold: ‖λ − λ_ref‖ 5.064e-8 <= 2 t / ρ 6.745e-7 (ρ 1.9039e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / coupling g^(01) / coupled, cold: unreduced residual 6.387e-8 <= tolerance 6.421e-8: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / coupling g^(01) / coupled, cold: ‖λ − λ_ref‖ 1.506e-7 <= 2 t / ρ 6.745e-7 (ρ 1.9039e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / g_1, no CI rows / reference: unreduced residual 3.641e-11 <= tolerance 1.000e-10: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / g_1, no CI rows / carried: unreduced residual 5.703e-7 <= tolerance 1.000e-6: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / g_1, no CI rows / carried: ‖λ − λ_ref‖ 1.361e-6 <= 2 t / ρ 1.050e-5 (ρ 1.9039e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / g_1, no CI rows / coupled, cold: unreduced residual 7.603e-7 <= tolerance 1.000e-6: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / g_1, no CI rows / coupled, cold: ‖λ − λ_ref‖ 1.867e-6 <= 2 t / ρ 1.050e-5 (ρ 1.9039e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / g_1, no CI rows / coupled_carried: unreduced residual 7.485e-7 <= tolerance 1.000e-6: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / g_1, no CI rows / coupled_carried: ‖λ − λ_ref‖ 1.829e-6 <= 2 t / ρ 1.050e-5 (ρ 1.9039e-1); carried's 1.361e-6, ratio 1.344: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / coupling g^(01) / reference: unreduced residual 3.427e-12 <= tolerance 6.467e-12: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / coupling g^(01) / carried: unreduced residual 3.282e-8 <= tolerance 6.467e-8: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / coupling g^(01) / carried: ‖λ − λ_ref‖ 8.556e-8 <= 2 t / ρ 6.793e-7 (ρ 1.9039e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / coupling g^(01) / coupled, cold: unreduced residual 4.624e-8 <= tolerance 6.467e-8: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / coupling g^(01) / coupled, cold: ‖λ − λ_ref‖ 1.040e-7 <= 2 t / ρ 6.793e-7 (ρ 1.9039e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / coupling g^(01) / coupled_carried: unreduced residual 6.298e-8 <= tolerance 6.467e-8: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / coupling g^(01) / coupled_carried: ‖λ − λ_ref‖ 1.384e-7 <= 2 t / ρ 6.793e-7 (ρ 1.9039e-1); carried's 8.556e-8, ratio 1.618: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / g_1, no CI rows / reference: unreduced residual 3.721e-11 <= tolerance 1.000e-10: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / g_1, no CI rows / carried: unreduced residual 5.761e-7 <= tolerance 1.000e-6: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / g_1, no CI rows / carried: ‖λ − λ_ref‖ 1.402e-6 <= 2 t / ρ 1.050e-5 (ρ 1.9039e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / g_1, no CI rows / coupled, cold: unreduced residual 8.234e-7 <= tolerance 1.000e-6: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / g_1, no CI rows / coupled, cold: ‖λ − λ_ref‖ 2.064e-6 <= 2 t / ρ 1.050e-5 (ρ 1.9039e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / g_1, no CI rows / coupled_carried: unreduced residual 8.032e-7 <= tolerance 1.000e-6: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / g_1, no CI rows / coupled_carried: ‖λ − λ_ref‖ 1.927e-6 <= 2 t / ρ 1.050e-5 (ρ 1.9039e-1); carried's 1.402e-6, ratio 1.375: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / coupling g^(01) / reference: unreduced residual 3.242e-12 <= tolerance 6.511e-12: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / coupling g^(01) / carried: unreduced residual 4.169e-8 <= tolerance 6.511e-8: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / coupling g^(01) / carried: ‖λ − λ_ref‖ 1.233e-7 <= 2 t / ρ 6.840e-7 (ρ 1.9039e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / coupling g^(01) / coupled, cold: unreduced residual 5.065e-8 <= tolerance 6.511e-8: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / coupling g^(01) / coupled, cold: ‖λ − λ_ref‖ 1.123e-7 <= 2 t / ρ 6.840e-7 (ρ 1.9039e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / coupling g^(01) / coupled_carried: unreduced residual 5.179e-8 <= tolerance 6.511e-8: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / coupling g^(01) / coupled_carried: ‖λ − λ_ref‖ 1.050e-7 <= 2 t / ρ 6.840e-7 (ρ 1.9039e-1); carried's 1.233e-7, ratio 0.851: ok (not gated)
```
