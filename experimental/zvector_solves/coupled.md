# The coupled orbital–CI PCG (#4799)

One column's multipliers by **one `fb_recipes::pcg` over the unreduced
system** in (x, δ_1 … δ_R). Its product is `RelaxedHessian::apply_coupled`:
a product of H (its J/K passes) and two sigmas a root, with no inner CI
solve. It runs beside the baseline, `BlockTenants::solve`, which runs the
PCG on H̃ with a CI solve inside every product. Both run in one plan over
one H̃ build, a point at a time, in one process on one NVIDIA H100 80GB
(CUDA, preset `cuda`), the card's lock held for the whole run
(`with_gpu_card cuda`), each CASSCF converged with `sync_stages = true`.
HIP was not run. The command:

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/zvector_solves/target/release/coupled \
  --lrsb /home/ubuntu/fb/main/.temp/nevpt2/rsb/sim/md_step --scratch <dir>'
```

## The solve (`src/coupled.rs`)

- **The rows** are the energy's: the orbital rows as they are, and root r's
  CI rows at `2 w_r`. The operator is then symmetric, and a column's b
  goes in as the harness holds it. Every δ_r is projected off every root
  before and after each product, by two gemms against C. The PCG then
  runs on the roots' complement under the projected preconditioner
  `P M P`. The recurrence's `r` stays in the complement. The part of
  `M r` along the roots rides along in x and is projected off at the end.
- **The preconditioner** is block diagonal. Over the pairs it is
  `1 / diag(H)`, the production solve's (a pair under 1e-8 left
  unscaled). Over root r's CI rows it is
  `1 / (2 w_r max(|diag(H₀) − E_r|, 1e-3))`, the response's own, with
  diag(H₀) from `Sigma::diagonal`.
- **No rotation rows.** Every point here has equal weights. The solve
  refuses weights with a rotating pair.
- **The stop** is the PCG's true residual (its closing product) in the
  energy's rows. It must be at or under the column's tolerance times
  `min(1, min_r 2 w_r)`, so that the unreduced residual is at or under the
  tolerance in the solve's coordinates, whose CI rows are the energy's over
  `2 w_r`. That is 2/3 of the tolerance on skew water (three roots) and
  all of it on two roots. There is no inner tolerance, because the product
  solves nothing.
- **The probe** is the baseline's (`zvector::Tenants::probe`), taken once
  a point before the coupled solves. Its cost is its own row, and it is
  counted once in the coupled total. The baseline pays it on every call.
- **The solve is a function over a block of columns** (`coupled::solve`,
  at most `BLOCK` = 1 here). Its operator gathers and scatters any number
  of active columns, ready for #4801.
- **The counts.** Iterations are the PCG's sweeps. Products are the
  columns of the coupled operator applied, the closing one's among them.
  Sigmas are two a root a product, by `apply_coupled`'s structure (it
  counts none of its own). J/K passes, host waits and seconds are measured
  as the baseline's are.

## Results

For the baseline, Iterations is the column's own products of H̃
(`Lambda::products`). Its Products count adds the probe's on that call.
Each "Unreduced residual" is the harness's (`unreduced`): one
`apply_coupled` at λ, in the solve's coordinates.

### skew water SA(3)-CAS(4,4)

131 pairs, 36 determinants a root, 3 roots; CASSCF 8 macro iterations, |g| 8.4e-10, 0.5 s; H̃'s build 7 J/K passes, 0.01 s

| Column | Solve | Iterations | Products | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual (orbital, CI) | Tolerance |
|---|---|---|---|---|---|---|---|---|---|
| g_1 + random CI rows | baseline | 17 | 26 (9 probe's) | 977 | 54 | 953 | 0.09 | 1.96e-11 (1.74e-11, 9.14e-12) | 1.00e-10 |
| | coupled | 25 | 26 | 156 | 52 | 235 | 0.02 | 6.10e-11 (5.33e-11, 2.97e-11) | 1.00e-10 (stop 6.67e-11) |
| coupling g^(01) | baseline | 12 | 21 (9 probe's) | 716 | 44 | 717 | 0.07 | 7.91e-12 (7.89e-12, 5.38e-13) | 2.63e-11 |
| | coupled | 19 | 20 | 120 | 40 | 180 | 0.02 | 1.64e-11 (1.45e-11, 7.52e-12) | 2.63e-11 (stop 1.76e-11) |
| random, both kinds | baseline | 17 | 26 (9 probe's) | 961 | 54 | 944 | 0.09 | 1.53e-11 (1.45e-11, 4.95e-12) | 1.00e-10 |
| | coupled | 25 | 26 | 156 | 52 | 235 | 0.02 | 6.56e-11 (5.71e-11, 3.23e-11) | 1.00e-10 (stop 6.67e-11) |
| the probe, once | coupled | | 9 | 314 | 18 | 310 | 0.03 | ρ 5.874e-2 | |
| **all three** | baseline | 46 | 73 | 2654 | 152 | 2614 | 0.26 | | |
| **all three** | coupled, the probe's once | 69 | 81 | 746 | 162 | 960 | 0.09 | | |

### decapentaene SA(2)-CAS(10,10)

6829 pairs, 63504 determinants a root, 2 roots; CASSCF 6 macro iterations, |g| 5.5e-8, 1.5 s; H̃'s build 16 J/K passes, 0.05 s

| Column | Solve | Iterations | Products | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual (orbital, CI) | Tolerance |
|---|---|---|---|---|---|---|---|---|---|
| g_1 + random CI rows | baseline | 17 | 28 (11 probe's) | 2134 | 58 | 2907 | 0.93 | 4.65e-11 (1.73e-11, 4.32e-11) | 1.00e-10 |
| | coupled | 55 | 56 | 224 | 112 | 617 | 0.63 | 8.13e-11 (2.40e-11, 7.77e-11) | 1.00e-10 (stop 1.00e-10) |
| coupling g^(01) | baseline | 18 | 29 (11 probe's) | 2079 | 60 | 2845 | 0.92 | 2.73e-12 (2.72e-12, 1.88e-13) | 1.69e-11 |
| | coupled | 50 | 51 | 204 | 102 | 561 | 0.56 | 1.29e-11 (6.72e-12, 1.10e-11) | 1.69e-11 (stop 1.69e-11) |
| random, both kinds | baseline | 24 | 35 (11 probe's) | 2620 | 72 | 3573 | 1.15 | 5.84e-11 (4.28e-11, 3.98e-11) | 1.00e-10 |
| | coupled | 55 | 56 | 224 | 112 | 617 | 0.63 | 6.73e-11 (3.31e-11, 5.86e-11) | 1.00e-10 (stop 1.00e-10) |
| the probe, once | coupled | | 11 | 790 | 22 | 1082 | 0.35 | ρ 2.310e-1 | |
| **all three** | baseline | 59 | 92 | 6833 | 190 | 9325 | 3.01 | | |
| **all three** | coupled, the probe's once | 160 | 174 | 1442 | 348 | 2877 | 2.17 | | |

### L-RSB SA(2)-CAS(12,12), one MD step

43713 pairs, 853776 determinants a root, 2 roots; CASSCF 5 macro iterations, |g| 2.0e-8, 20.2 s; H̃'s build 34 J/K passes, 1.32 s

| Column | Solve | Iterations | Products | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual (orbital, CI) | Tolerance |
|---|---|---|---|---|---|---|---|---|---|
| g_1 + random CI rows | baseline | 42 | 62 (20 probe's) | 4644 | 126 | 5748 | 22.16 | 5.12e-11 (3.70e-11, 3.53e-11) | 1.00e-10 |
| | coupled | 57 | 58 | 232 | 116 | 639 | 13.54 | 9.47e-11 (4.82e-11, 8.15e-11) | 1.00e-10 (stop 1.00e-10) |
| coupling g^(01) | baseline | 48 | 68 (20 probe's) | 4918 | 138 | 6096 | 23.80 | 3.41e-12 (2.93e-12, 1.75e-12) | 6.47e-12 |
| | coupled | 65 | 66 | 264 | 132 | 726 | 15.32 | 4.32e-12 (2.96e-12, 3.15e-12) | 6.47e-12 (stop 6.47e-12) |
| random, both kinds | baseline | 41 | 61 (20 probe's) | 4531 | 124 | 5613 | 21.60 | 6.31e-11 (4.63e-11, 4.28e-11) | 1.00e-10 |
| | coupled | 56 | 57 | 228 | 114 | 628 | 13.38 | 7.04e-11 (4.81e-11, 5.14e-11) | 1.00e-10 (stop 1.00e-10) |
| the probe, once | coupled | | 20 | 1450 | 40 | 1799 | 6.87 | ρ 1.930e-1 | |
| **all three** | baseline | 131 | 191 | 14093 | 388 | 17457 | 67.56 | | |
| **all three** | coupled, the probe's once | 178 | 201 | 2174 | 402 | 3792 | 49.11 | | |

λ, coupled against the baseline's (‖Δλ‖ / ‖λ‖ over both parts, in the solve's
coordinates). Neither λ is exact, and each is within its own residual:

| Point | g_1 + random CI rows | coupling g^(01) | random, both kinds |
|---|---|---|---|
| skew water SA(3)-CAS(4,4) | 3.008e-11 | 3.512e-11 | 3.722e-11 |
| decapentaene SA(2)-CAS(10,10) | 1.447e-9 | 3.599e-10 | 1.124e-9 |
| L-RSB SA(2)-CAS(12,12), one MD step | 1.145e-9 | 1.161e-11 | 1.196e-9 |

The coupled PCG's Ritz values of M A at the low end (`fb_recipes::pcg`'s debug
line, column 0 of each solve: the smallest five, the largest, κ):

| Point | Column | Sweeps | Smallest five | Largest | Ratio |
|---|---|---|---|---|---|
| skew water SA(3)-CAS(4,4) | g_1 + random CI rows | 25 | 2.1268e-1, 4.7750e-1, 5.2183e-1, 6.4490e-1, 6.9423e-1 | 1.4584e1 | 6.857e1 |
| skew water SA(3)-CAS(4,4) | coupling g^(01) | 19 | 4.7750e-1, 6.4464e-1, 6.7305e-1, 7.2507e-1, 7.8025e-1 | 1.4584e1 | 3.054e1 |
| skew water SA(3)-CAS(4,4) | random, both kinds | 25 | 2.1268e-1, 4.7750e-1, 5.2182e-1, 6.4599e-1, 6.7694e-1 | 1.4584e1 | 6.857e1 |
| decapentaene SA(2)-CAS(10,10) | g_1 + random CI rows | 55 | 5.5369e-2, 9.8981e-2, 1.1031e-1, 1.2289e-1, 1.5491e-1 | 3.6762e0 | 6.639e1 |
| decapentaene SA(2)-CAS(10,10) | coupling g^(01) | 50 | 9.8979e-2, 1.0950e-1, 1.2284e-1, 1.7087e-1, 2.0157e-1 | 3.6762e0 | 3.714e1 |
| decapentaene SA(2)-CAS(10,10) | random, both kinds | 55 | 5.5369e-2, 9.9163e-2, 1.1026e-1, 1.2307e-1, 1.5931e-1 | 3.6762e0 | 6.639e1 |
| L-RSB SA(2)-CAS(12,12), one MD step | g_1 + random CI rows | 57 | 3.6115e-2, 8.0133e-2, 1.0048e-1, 1.1469e-1, 1.2162e-1 | 2.5607e0 | 7.090e1 |
| L-RSB SA(2)-CAS(12,12), one MD step | coupling g^(01) | 65 | 3.6115e-2, 8.0133e-2, 1.0048e-1, 1.1553e-1, 1.2112e-1 | 2.5607e0 | 7.090e1 |
| L-RSB SA(2)-CAS(12,12), one MD step | random, both kinds | 56 | 3.6115e-2, 8.0135e-2, 1.0079e-1, 1.1674e-1, 1.2690e-1 | 2.5607e0 | 7.090e1 |

## Acceptance

One run. Every column's unreduced residual from one `apply_coupled` at the
coupled λ is at or under its tolerance on all three points (the
`acceptance:` lines below, copied from the run). The bar is the solver's
own true residual, the column's tolerance, with no inner tolerance beside
it (`docs/testing.md`, "Acceptance criteria"). The points are the
harness's converged ones.

```text
acceptance: skew water SA(3)-CAS(4,4) / g_1 + random CI rows: coupled unreduced residual 6.102e-11 <= tolerance 1.000e-10: ok
acceptance: skew water SA(3)-CAS(4,4) / coupling g^(01): coupled unreduced residual 1.637e-11 <= tolerance 2.633e-11: ok
acceptance: skew water SA(3)-CAS(4,4) / random, both kinds: coupled unreduced residual 6.562e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / g_1 + random CI rows: coupled unreduced residual 8.134e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / coupling g^(01): coupled unreduced residual 1.290e-11 <= tolerance 1.688e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / random, both kinds: coupled unreduced residual 6.734e-11 <= tolerance 1.000e-10: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / g_1 + random CI rows: coupled unreduced residual 9.465e-11 <= tolerance 1.000e-10: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / coupling g^(01): coupled unreduced residual 4.321e-12 <= tolerance 6.467e-12: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / random, both kinds: coupled unreduced residual 7.038e-11 <= tolerance 1.000e-10: ok
```

## What it shows

- **Products: about the same on skew water and L-RSB, and nearly twice as
  many on decapentaene.** The coupled PCG takes more sweeps a column than
  the PCG on H̃ (55 against 17 to 24 on decapentaene, 56 to 65 against 41
  to 48 on L-RSB), because the CI rows' spectrum now sits inside its
  Krylov space. The smallest Ritz value of the coupled `M A` is 0.21 on
  water, 0.055 on decapentaene and 0.036 on L-RSB, under a largest of
  about 2.6 to 15 (κ 31 to 71). Taking the probe once instead of three
  times wins back most of that on L-RSB (201 against 191 products), and
  far too little on decapentaene (174 against 92).
- **CI sigmas fall 3.6× to 6.5×, and host waits 2.7× to 4.6×.** No product
  solves anything, so each is one H product and 2R sigmas. The baseline's
  products each take an inner solve of about 11 (water) to 40
  (decapentaene, L-RSB) sweeps.
- **J/K passes follow the products** (two a product): 402 against 388 on
  L-RSB, and 348 against 190 on decapentaene.
- **Seconds: faster at every point** on this card (0.09 against 0.26 s,
  2.17 against 3.01 s, and 49.1 against 67.6 s on L-RSB). The products'
  J/K passes are what is left of the time: on L-RSB a coupled product
  costs about 0.23 s, against 0.36 s for a product of H̃.
