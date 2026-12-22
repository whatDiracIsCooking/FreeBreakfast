# One probe a point, the three Z-vectors after it (#4798)

Two solves of each point's three columns (`README.md`, "The harness") in
one process, on the same H̃. The first is the baseline: today's
`BlockTenants::solve`, one call a column, each call taking its own probe.
The second is `shared_probe`: the probe column once, then the three
columns, each solved by the block solve's steps 3 to 5 at k = 1 and
rebuilt from the public pieces (`README.md`, "One probe a point").

One process ran on one NVIDIA H100 80GB (CUDA, preset `cuda`). It held
the card's lock for the whole run (`with_gpu_card cuda`), and each CASSCF
was converged with `sync_stages = true`. HIP was not run, and no tier-4
gate covers `experimental/`. L-RSB was not run. The command:

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/zvector_solves/target/release/shared_probe --scratch <dir>'
```

The columns are `baseline.md`'s:

- **Products of H̃**: a baseline row counts the column's own products
  plus its probe's. A shared-probe row counts only its own, because the
  probe has a row of its own, taken once.
- **Sweeps, Sigmas**: the CI response's sweeps, and the solves' H₀
  sigmas plus H′'s.
- **J/K passes, Host waits, Seconds**: over the call.
- **Last column**: the harness's unreduced residual (`unreduced`, one
  `apply_coupled` at λ) against the column's tolerance. A shared-probe
  row adds ‖λ − λ_baseline‖ / ‖λ_baseline‖ over λ_o and λ_c.

Every product here runs at H̃'s fixed response tolerance, 1e-10. The
public API cannot relax products. The baseline's products do relax, so
its sweeps a product are fewer (see "What it shows").
### skew water SA(3)-CAS(4,4)

131 pairs, 36 determinants a root; CASSCF 8 macro iterations, |g| 8.4e-10, 0.5 s; H̃'s build 7 J/K passes, 0.01 s

| Column, solve | Products of H̃ (probe's) | Sweeps | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance; ‖λ − λ_baseline‖ / ‖λ_baseline‖ |
|---|---|---|---|---|---|---|---|
| probe, once (shared) | 8 | 84 | 274 | 16 | 275 | 0.03 | ρ 6.834e-2 |
| g_1 + random CI rows, baseline | 25 | 283 | 941 | 52 | 918 | 0.09 | 3.09e-11 / 1.00e-10 (probe 8 products) |
| g_1 + random CI rows, shared probe | 17 | 227 | 733 | 36 | 697 | 0.07 | 3.50e-11 / 1.00e-10; 8.95e-12 |
| coupling g^(01), baseline | 20 | 203 | 680 | 42 | 682 | 0.07 | 8.13e-12 / 2.63e-11 (probe 8 products) |
| coupling g^(01), shared probe | 12 | 142 | 464 | 26 | 454 | 0.05 | 9.63e-12 / 2.63e-11; 3.38e-11 |
| random, both kinds, baseline | 25 | 278 | 918 | 52 | 905 | 0.09 | 4.90e-11 / 1.00e-10 (probe 8 products) |
| random, both kinds, shared probe | 17 | 229 | 733 | 36 | 701 | 0.07 | 4.97e-11 / 1.00e-10; 1.88e-12 |
| **all, baseline** | 70 | 764 | 2539 | 146 | 2505 | 0.25 | |
| **all, shared probe** | 54 | 682 | 2204 | 114 | 2127 | 0.21 | |

The probe's products: 8, 8, 8 a call in the baseline (24 in all), 8 once here.

### decapentaene SA(2)-CAS(10,10)

6829 pairs, 63504 determinants a root; CASSCF 6 macro iterations, |g| 5.5e-8, 1.5 s; H̃'s build 16 J/K passes, 0.05 s

| Column, solve | Products of H̃ (probe's) | Sweeps | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance; ‖λ − λ_baseline‖ / ‖λ_baseline‖ |
|---|---|---|---|---|---|---|---|
| probe, once (shared) | 11 | 447 | 780 | 22 | 1062 | 0.35 | ρ 2.089e-1 |
| g_1 + random CI rows, baseline | 28 | 1203 | 2110 | 58 | 2867 | 0.94 | 4.36e-11 / 1.00e-10 (probe 11 products) |
| g_1 + random CI rows, shared probe | 17 | 897 | 1564 | 36 | 2073 | 0.66 | 4.36e-11 / 1.00e-10; 3.42e-12 |
| coupling g^(01), baseline | 29 | 1169 | 2049 | 60 | 2791 | 0.93 | 2.73e-12 / 1.69e-11 (probe 11 products) |
| coupling g^(01), shared probe | 18 | 889 | 1554 | 38 | 2064 | 0.67 | 2.75e-12 / 1.69e-11; 6.69e-12 |
| random, both kinds, baseline | 35 | 1481 | 2584 | 72 | 3513 | 1.17 | 4.15e-11 / 1.00e-10 (probe 11 products) |
| random, both kinds, shared probe | 24 | 1252 | 2180 | 50 | 2888 | 0.92 | 4.15e-11 / 1.00e-10; 1.25e-12 |
| **all, baseline** | 92 | 3853 | 6743 | 190 | 9171 | 3.04 | |
| **all, shared probe** | 70 | 3485 | 6078 | 146 | 8087 | 2.60 | |

The probe's products: 11, 11, 11 a call in the baseline (33 in all), 11 once here.

## Acceptance

One run. Each column's unreduced residual is at or under its tolerance,
the solver tolerance #4797's harness uses:

```text
acceptance: skew water SA(3)-CAS(4,4) / g_1 + random CI rows: shared probe's unreduced residual 3.498e-11 <= tolerance 1.000e-10: ok
acceptance: skew water SA(3)-CAS(4,4) / coupling g^(01): shared probe's unreduced residual 9.627e-12 <= tolerance 2.633e-11: ok
acceptance: skew water SA(3)-CAS(4,4) / random, both kinds: shared probe's unreduced residual 4.967e-11 <= tolerance 1.000e-10: ok
acceptance: skew water SA(3)-CAS(4,4): the probe's products once a point: 8 (the baseline's 24 over three calls)
acceptance: decapentaene SA(2)-CAS(10,10) / g_1 + random CI rows: shared probe's unreduced residual 4.360e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / coupling g^(01): shared probe's unreduced residual 2.752e-12 <= tolerance 1.688e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / random, both kinds: shared probe's unreduced residual 4.154e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10): the probe's products once a point: 11 (the baseline's 33 over three calls)
```

## What it shows

- **The probe is taken once a point.** That removes two of its three
  calls: 16 of 70 products on skew water and 22 of 92 on decapentaene.
  In J/K passes it removes 32 of 146 and 44 of 190. Each column's own
  products are the same in both solves (water 17, 12 and 17;
  decapentaene 17, 18 and 24). So the saving is exactly the probe's
  repeats, and nothing in a column's solve leaned on its own probe's
  harvest: the columns ran on the deflation vectors the one probe
  harvested.
- **λ agrees with the baseline's** to between 1.3e-12 and 3.4e-11
  relative. The residuals are between 1e-12 and 5e-11, and H̃ is
  conditioned near 1/ρ (ρ 6.8e-2 and 0.21), so this is what it implies.
- **Sweeps.** A shared-probe column takes more CI sweeps than the same
  column's share of the baseline call: on water 227 against 283 − 84 =
  199, and on decapentaene 897 against 1203 − 447 = 756. Its products
  run at the fixed 1e-10, while the baseline's relax as their directions
  shrink. Even so, the shared solve's total is lower (682 against 764
  sweeps, 3485 against 3853), because the probes it drops cost more than
  the relaxation saves. A production version would keep the relaxation
  and save both.
- Seconds: 0.25 s to 0.21 s on water, 3.04 s to 2.60 s on decapentaene.
