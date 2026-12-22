# The coupled PCG at k columns (#4801)

#4799's coupled orbital–CI PCG over (x, δ) takes a point's **three columns
in one call**. Each iteration is one `RelaxedHessian::apply_coupled` at k,
the columns still above their stops gathered side by side
(`fb_recipes::pcg::Solver::solve_grouped`). Each column keeps its own
recurrence and its own stop, and a converged column leaves the products.
No Krylov space is shared, and nothing is deflated. In one plan a point,
after the baseline's three `BlockTenants::solve` calls and the probe taken
once, it runs #4799's three single-column calls and then the one call of
three, over one H̃ build. All of it ran in one process on one NVIDIA H100
80GB (CUDA, preset `cuda`), the card's lock held for the whole run
(`with_gpu_card cuda`), each CASSCF converged with `sync_stages = true`.
HIP was not run. The command, from the repository root:

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/zvector_solves/target/release/coupled_batched --scratch <dir>'
```

## The solve (`src/coupled.rs`)

- **`BLOCK` = 3.** The tenants (−b, x, x_o, x_c, y_o, y_c, the overlaps,
  the PCG's and the CI response's) are laid out for three columns.
  `coupled::run` still calls one column at a time, and `run_blocks(point,
  blocks)` runs one pass over the three columns for each block size.
  The binary passes `[1, 3]`.
- **A stop a column.** `fb_recipes::pcg` stops every column at one
  tolerance. Column j's stop is its tolerance times `min(1, min_r 2 w_r)`,
  #4799's rule: 1e-10 for the two gradient-like columns and
  `nac::tolerance(1e-10, E_1 − E_0)` for the coupling's. So column j's −b
  goes in scaled by `stop_min / stop_j`. The system is linear and the
  PCG starts from zero, so that column's iterates are its own, scaled.
  Its λ and its true residual are scaled back after the solve. At k = 1
  the scale is 1, and the `coupled` binary's output is unchanged. The
  Ritz lines' `|r|` is the scaled column's.
- **The counts.** Iterations are the PCG's sweeps. A column's products
  are the columns of the coupled operator it was applied to, its closing
  product's among them (from the operator's `active` list). Sigmas are two
  a root a product. J/K passes, host waits and seconds are the call's.

## Results

### skew water SA(3)-CAS(4,4)

131 pairs, 36 determinants a root, 3 roots; CASSCF 8 macro iterations, |g| 8.4e-10, 0.5 s; H̃'s build 7 J/K passes, 0.01 s

| Column | Solve | Products | Sigmas | Unreduced residual (orbital, CI) | PCG's true residual | Tolerance (stop) |
|---|---|---|---|---|---|---|
| g_1 + random CI rows | one column | 26 | 156 | 5.07e-11 (4.56e-11, 2.22e-11) | 4.80e-11 | 1.00e-10 (6.67e-11) |
| | k = 3 | 26 | 156 | 5.07e-11 (4.56e-11, 2.22e-11) | 4.80e-11 | 1.00e-10 (6.67e-11) |
| coupling g^(01) | one column | 21 | 126 | 7.72e-12 (6.73e-12, 3.78e-12) | 7.19e-12 | 2.63e-11 (1.76e-11) |
| | k = 3 | 21 | 126 | 7.72e-12 (6.73e-12, 3.78e-12) | 7.19e-12 | 2.63e-11 (1.76e-11) |
| random, both kinds | one column | 26 | 156 | 5.41e-11 (4.41e-11, 3.14e-11) | 4.88e-11 | 1.00e-10 (6.67e-11) |
| | k = 3 | 26 | 156 | 5.41e-11 (4.41e-11, 3.14e-11) | 4.88e-11 | 1.00e-10 (6.67e-11) |

A column's products are the columns of the coupled operator it was applied to, the closing product's among them; its sigmas are two a root a product.

| Solve | Iterations | Products | Sigmas | J/K passes | Host waits | Seconds | Products a sweep |
|---|---|---|---|---|---|---|---|
| the probe, once | | 9 | 311 | 18 | 308 | 0.03 | |
| baseline, three calls | 46 | 73 | 2645 | 152 | 2604 | 0.27 |  |
| coupled, three calls of one column | 70 | 82 | 749 | 164 | 967 | 0.09 | 1.00 |
| coupled, one call of three | 25 | 82 | 749 | 164 | 730 | 0.08 | 2.81 |

The coupled rows count the probe once. Iterations are the PCG's sweeps (the baseline's: its columns' products of H̃); products a sweep are the coupled products over the sweeps and each call's closing product.

### decapentaene SA(2)-CAS(10,10)

6829 pairs, 63504 determinants a root, 2 roots; CASSCF 6 macro iterations, |g| 5.5e-8, 1.6 s; H̃'s build 16 J/K passes, 0.05 s

| Column | Solve | Products | Sigmas | Unreduced residual (orbital, CI) | PCG's true residual | Tolerance (stop) |
|---|---|---|---|---|---|---|
| g_1 + random CI rows | one column | 56 | 224 | 8.13e-11 (2.40e-11, 7.77e-11) | 8.13e-11 | 1.00e-10 (1.00e-10) |
| | k = 3 | 56 | 224 | 8.13e-11 (2.40e-11, 7.77e-11) | 8.13e-11 | 1.00e-10 (1.00e-10) |
| coupling g^(01) | one column | 51 | 204 | 1.29e-11 (6.72e-12, 1.10e-11) | 1.29e-11 | 1.69e-11 (1.69e-11) |
| | k = 3 | 51 | 204 | 1.29e-11 (6.72e-12, 1.10e-11) | 1.29e-11 | 1.69e-11 (1.69e-11) |
| random, both kinds | one column | 56 | 224 | 6.18e-11 (3.10e-11, 5.34e-11) | 6.18e-11 | 1.00e-10 (1.00e-10) |
| | k = 3 | 56 | 224 | 6.18e-11 (3.10e-11, 5.34e-11) | 6.18e-11 | 1.00e-10 (1.00e-10) |

A column's products are the columns of the coupled operator it was applied to, the closing product's among them; its sigmas are two a root a product.

| Solve | Iterations | Products | Sigmas | J/K passes | Host waits | Seconds | Products a sweep |
|---|---|---|---|---|---|---|---|
| the probe, once | | 11 | 795 | 22 | 1080 | 0.36 | |
| baseline, three calls | 59 | 92 | 6880 | 190 | 9361 | 3.09 |  |
| coupled, three calls of one column | 160 | 174 | 1447 | 348 | 2875 | 2.20 | 1.00 |
| coupled, one call of three | 55 | 174 | 1447 | 348 | 2338 | 2.25 | 2.91 |

The coupled rows count the probe once. Iterations are the PCG's sweeps (the baseline's: its columns' products of H̃); products a sweep are the coupled products over the sweeps and each call's closing product.

λ of the k = 3 call, ‖Δλ‖ / ‖λ‖ over both parts in the solve's
coordinates:

| Point | Column | Against the one-column call | Against the baseline |
|---|---|---|---|
| skew water SA(3)-CAS(4,4) | g_1 + random CI rows | 2.002e-13 | 2.539e-11 |
| skew water SA(3)-CAS(4,4) | coupling g^(01) | 8.569e-15 | 2.147e-11 |
| skew water SA(3)-CAS(4,4) | random, both kinds | 3.212e-13 | 3.213e-11 |
| decapentaene SA(2)-CAS(10,10) | g_1 + random CI rows | 2.214e-14 | 1.217e-9 |
| decapentaene SA(2)-CAS(10,10) | coupling g^(01) | 0.000e0 | 3.597e-10 |
| decapentaene SA(2)-CAS(10,10) | random, both kinds | 1.877e-13 | 9.927e-10 |

## Acceptance

One run. Every column's unreduced residual from one `apply_coupled` at the
k = 3 call's λ is at or under that column's own tolerance, on both points
(the `acceptance:` lines below, copied from the run). The bar is the
solver's tolerance (`docs/testing.md`, "Acceptance criteria"). The points
are the harness's converged ones.

```text
acceptance: skew water SA(3)-CAS(4,4) / g_1 + random CI rows: k = 3 unreduced residual 5.074e-11 <= tolerance 1.000e-10: ok
acceptance: skew water SA(3)-CAS(4,4) / coupling g^(01): k = 3 unreduced residual 7.721e-12 <= tolerance 2.633e-11: ok
acceptance: skew water SA(3)-CAS(4,4) / random, both kinds: k = 3 unreduced residual 5.411e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / g_1 + random CI rows: k = 3 unreduced residual 8.134e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / coupling g^(01): k = 3 unreduced residual 1.290e-11 <= tolerance 1.688e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / random, both kinds: k = 3 unreduced residual 6.179e-11 <= tolerance 1.000e-10: ok
```

## What it shows

- **The block changes no column's arithmetic.** Every column takes the
  same products in the call of three as in its own call. Its λ agrees to
  3.3e-13 or better, and its unreduced residual to the digits printed. The
  columns stop at their own sweeps (water: 25, 20 and 25; decapentaene:
  55, 50 and 55), and the coupling's column leaves the products five
  sweeps early.
- **It cuts sweeps 2.8× to 2.9×, and host waits by a fifth to a
  quarter.** The call
  of three takes 25 sweeps on water (against 70 in three calls) and 55 on
  decapentaene (against 160), at 2.8 and 2.9 products a sweep. Host waits
  fall from 967 to 730 on water and from 2875 to 2338 on decapentaene,
  because each sweep's two scalar reads are shared by its columns.
- **Products, sigmas and J/K passes are unchanged** (82, 749 and 164 on
  water; 174, 1447 and 348 on decapentaene). `apply_coupled` at k runs
  two J/K passes a column, the same as k calls at one column, so the
  block saves no J/K pass. The J/K passes are most of a coupled product's
  time, so seconds do not move: 0.09 → 0.08 s on water, and 2.20 →
  2.25 s on decapentaene.
- So, on these points, the block alone is worth its waits and nothing
  more. The saving it could carry is in the product: a J/K pass over k
  densities at once instead of k passes.
