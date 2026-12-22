# λ carried from the last point, and its ρ with no probe (#4858)

`src/carried.rs` and the `carried` binary (the README's "λ and ρ carried
from the last point"). The points are #4853's (`path.md`): x_k = x₀ +
k (x₁ − x₀), k = 0, 1, 2, each a converged SA-CASSCF carried from
k − 1's. At each point, for its two physical columns (root 1's g_1 with
no CI rows, and the coupling's g^(01) at `nac::tolerance`), in one
process on one H̃:

- **cold**: today's baseline, `BlockTenants::solve` from zero. Each call
  opens with its own probe column.
- **carried λ** (k ≥ 1): λ₀ = transport(λ_{k−1}), with point k − 1's
  cold λ. One `apply_coupled` gives r₀ = b + A λ₀. The baseline then
  solves the correction's column r₀ at the column's own absolute
  tolerance, and λ = λ₀ + δ. Its products include r₀'s.
- **carried λ, second order** (k = 2): λ₀ = 2 T(λ₁) − T(T(λ₀)).
- **carried ρ** (k ≥ 1): #4798's reassembled solve (`shared_probe`) with
  point k − 1's probe ρ handed over and no probe column. It runs alone,
  and as **carried ρ and λ** on the carried λ's correction.
- **probe, once (shared)**: this point's probe column. It runs after the
  cold and carried-λ solves, because `shared_probe::probe` is what
  uploads the reassembled solve's preconditioner. Its ρ is the one
  handed to k + 1. In a carried step it would not run. Its costs are
  never in a carried-ρ row.

The CI response's deflation is harvested by the first product on H̃,
the cold solve's, so no row here harvests. Every final λ is checked by
the harness's `unreduced` (one `apply_coupled` at λ) on the physical
column, not on the correction's.

**The bars** (the issue's Acceptance). Each variant's unreduced residual
is at or under the column's tolerance, the solve's own bar. Each
variant's λ is within 2 t / ρ of the cold λ, where t is the tolerance and
ρ is the cold solve's probe ρ, its conditioning estimate: two solves
whose residuals are each under t differ by at most 2 t / λ_min. Skew
water and decapentaene are gated. L-RSB's rows are measured, not gated.

**The continuation is a straight line**, so the second-order row is kind
to extrapolation: its ‖r₀‖ / ‖b‖ is 14 to 40 times smaller than the
first-order row's. A real MD step curves, so the verdict weighs the
first-order row.

## The run

One process on one NVIDIA H100 80GB HBM3 (driver 580.196.11, preset
`cuda`). The card's lock was held for the whole process
(`with_gpu_card cuda`). When the lock was taken the card had no compute
process and 0 MiB used. Wall time was 8 min 24 s. HIP was not run, and no
tier-4 gate covers `experimental/`. The command, from the repository
root:

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/zvector_solves/target/release/carried \
  --lrsb .temp/nevpt2/rsb/sim/md_step --scratch <dir>'
```

All 102 `acceptance:` lines were ok. The 68 gated lines (water,
decapentaene) had a worst residual of 0.630 of the tolerance and a worst
‖λ − λ_cold‖ of 0.124 of 2 t / ρ. L-RSB's 34 lines had 0.652 and 0.191.

"Products of H̃" includes the probe column's (the "Probe's" column).
The last column is ‖λ − λ_cold‖ over 2 t / ρ. In the run's own output,
the shared probe's row printed each product twice (`probe` sets both
counts). The binary was fixed after the run, so this file's probe rows
are halved: 7, 8 and 9 on water, 11 on decapentaene, and 20 on L-RSB.

## The L-RSB step (k = 2, both columns)

| Variant | Products of H̃ | J/K passes | Sigmas | Seconds | Against cold |
|---|---|---|---|---|---|
| cold | 130 | 264 | 9512 | 45.0 | |
| carried λ | 120 | 244 | 8969 | 42.2 | −10 products, −2.8 s (−6 %) |
| carried λ, second order | 109 | 222 | 8275 | 38.7 | −21 products, −6.3 s (−14 %) |
| carried ρ | 91 | 188 | 8129 | 34.2 | −39 products, −10.8 s (−24 %) |
| carried ρ and λ | 80 | 164 | 7174 | 30.1 | −50 products, −14.9 s (−33 %) |

## The verdict

- **Carried ρ: the lever.** The cold solve probes once a call, which is
  20 products of 62 to 68 on L-RSB. Handing over the last point's ρ drops
  them. ρ moves 1 to 3 % a point on L-RSB and decapentaene (27 % on
  water's k = 0 → 1). ρ only serves the singularity guard (at or under
  1e-8 of max diag(H)), so that drift costs nothing. On L-RSB the two
  columns fall 130 → 91 products, 45.0 → 34.2 s. #4798's one probe a
  point gets most of this already, at 7.1 s a probe. Carrying ρ removes
  that last probe too.
- **Carried λ, first order: small.** It leaves ‖r₀‖ / ‖b‖ at 5.5e-2 to
  6.0e-2 on L-RSB, 2.5e-2 to 2.7e-2 on decapentaene and 1.3e-2 to 2.9e-2
  on water: about 1.2 to 1.9 decades of a solve to an absolute 1e-10.
  On L-RSB the solve's own products fall by 6 a column, about
  5 products a decade. With r₀'s product counted, that is 5 products a
  column (−8 %), 1.4 s. On top of the carried ρ it
  gives 91 → 80 products, 34.2 → 30.1 s.
- **Second order (straight line only):** ‖r₀‖ / ‖b‖ is 2.8e-3 to 3.4e-3
  on L-RSB and it saves 10 to 11 products a column. Along a real
  trajectory it is bounded by the curvature, so it is not counted.
- **Not reached here:** the baseline's relaxed products (`relax` is
  crate-private) on the carried-ρ rows, and a start handed to
  `BlockTenants::solve` itself. The carried-ρ rows run #4798's solve at a
  fixed 1e-10 response tolerance, whose column products match the cold
  call's minus its probe (17 against 28 − 11 on decapentaene, 42 against
  62 − 20 on L-RSB).

## skew water SA(3)-CAS(4,4)

### k = 0

CASSCF 8 macro iterations, |g| 8.4e-10, 0.6 s; 131 pairs, 36 determinants a root; H̃'s build 7 J/K passes, 0.01 s

| Column | Variant | ‖r₀‖ / ‖b‖ | Products of H̃ | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | cold | 1 | 23 | 7 | 791 | 48 | 780 | 0.08 | 0.138 | |
| coupling g^(01) | cold | 1 | 19 | 7 | 632 | 40 | 643 | 0.06 | 0.304 | |
| (both) | probe, once (shared) | | 7 | 7 | 245 | 14 | 246 | 0.02 | ρ_k 7.5544e-2 |

### k = 1

CASSCF 4 macro iterations, |g| 5.1e-10, 0.1 s; 131 pairs, 36 determinants a root; H̃'s build 7 J/K passes, 0.00 s

| Column | Variant | ‖r₀‖ / ‖b‖ | Products of H̃ | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | cold | 1 | 25 | 8 | 907 | 52 | 878 | 0.09 | 0.086 | |
| g_1, no CI rows | carried λ | 1.281e-2 | 23 | 8 | 838 | 48 | 827 | 0.08 | 0.192 | 0.011 |
| g_1, no CI rows | carried ρ | 1 | 17 | 0 | 696 | 36 | 661 | 0.07 | 0.101 | 0.001 |
| g_1, no CI rows | carried ρ and λ | 1.281e-2 | 15 | 0 | 613 | 32 | 593 | 0.06 | 0.192 | 0.011 |
| coupling g^(01) | cold | 1 | 25 | 8 | 875 | 52 | 867 | 0.08 | 0.108 | |
| coupling g^(01) | carried λ | 2.855e-2 | 24 | 8 | 854 | 50 | 850 | 0.08 | 0.408 | 0.011 |
| coupling g^(01) | carried ρ | 1 | 17 | 0 | 700 | 36 | 669 | 0.07 | 0.160 | 0.012 |
| coupling g^(01) | carried ρ and λ | 2.855e-2 | 16 | 0 | 642 | 34 | 622 | 0.06 | 0.408 | 0.011 |
| (both) | probe, once (shared) | | 8 | 8 | 280 | 16 | 275 | 0.03 | ρ_k 5.9500e-2; ρ_(k−1) handed over 7.5544e-2, ρ_(k−1) / ρ_k 1.2696 |

### k = 2

CASSCF 4 macro iterations, |g| 4.1e-9, 0.1 s; 131 pairs, 36 determinants a root; H̃'s build 7 J/K passes, 0.00 s

| Column | Variant | ‖r₀‖ / ‖b‖ | Products of H̃ | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | cold | 1 | 26 | 9 | 944 | 54 | 919 | 0.09 | 0.106 | |
| g_1, no CI rows | carried λ | 1.285e-2 | 24 | 9 | 870 | 50 | 860 | 0.08 | 0.263 | 0.010 |
| g_1, no CI rows | carried λ, second order | 7.472e-4 | 22 | 9 | 799 | 46 | 792 | 0.08 | 0.234 | 0.009 |
| g_1, no CI rows | carried ρ | 1 | 17 | 0 | 698 | 36 | 661 | 0.07 | 0.120 | 0.001 |
| g_1, no CI rows | carried ρ and λ | 1.285e-2 | 15 | 0 | 612 | 32 | 591 | 0.06 | 0.263 | 0.010 |
| coupling g^(01) | cold | 1 | 26 | 9 | 915 | 54 | 904 | 0.09 | 0.128 | |
| coupling g^(01) | carried λ | 2.856e-2 | 25 | 9 | 902 | 52 | 897 | 0.09 | 0.406 | 0.011 |
| coupling g^(01) | carried λ, second order | 7.092e-4 | 23 | 9 | 826 | 48 | 821 | 0.08 | 0.394 | 0.011 |
| coupling g^(01) | carried ρ | 1 | 17 | 0 | 704 | 36 | 675 | 0.07 | 0.133 | 0.001 |
| coupling g^(01) | carried ρ and λ | 2.856e-2 | 16 | 0 | 655 | 34 | 634 | 0.06 | 0.406 | 0.011 |
| (both) | probe, once (shared) | | 9 | 9 | 315 | 18 | 310 | 0.03 | ρ_k 6.3447e-2; ρ_(k−1) handed over 5.9500e-2, ρ_(k−1) / ρ_k 0.9378 |

## decapentaene SA(2)-CAS(10,10)

### k = 0

CASSCF 6 macro iterations, |g| 5.5e-8, 1.5 s; 6829 pairs, 63504 determinants a root; H̃'s build 16 J/K passes, 0.05 s

| Column | Variant | ‖r₀‖ / ‖b‖ | Products of H̃ | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | cold | 1 | 28 | 11 | 2038 | 58 | 2789 | 0.93 | 0.133 | |
| coupling g^(01) | cold | 1 | 29 | 11 | 2071 | 60 | 2831 | 0.97 | 0.162 | |
| (both) | probe, once (shared) | | 11 | 11 | 782 | 22 | 1074 | 0.36 | ρ_k 2.2012e-1 |

### k = 1

CASSCF 4 macro iterations, |g| 4.9e-8, 1.1 s; 6829 pairs, 63504 determinants a root; H̃'s build 16 J/K passes, 0.05 s

| Column | Variant | ‖r₀‖ / ‖b‖ | Products of H̃ | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | cold | 1 | 28 | 11 | 2051 | 58 | 2779 | 0.97 | 0.397 | |
| g_1, no CI rows | carried λ | 2.592e-2 | 27 | 11 | 1978 | 56 | 2687 | 0.88 | 0.442 | 0.089 |
| g_1, no CI rows | carried ρ | 1 | 17 | 0 | 1489 | 36 | 1971 | 0.63 | 0.397 | 0.000 |
| g_1, no CI rows | carried ρ and λ | 2.592e-2 | 16 | 0 | 1366 | 34 | 1828 | 0.59 | 0.442 | 0.089 |
| coupling g^(01) | cold | 1 | 29 | 11 | 2076 | 60 | 2817 | 0.93 | 0.392 | |
| coupling g^(01) | carried λ | 2.672e-2 | 28 | 11 | 2042 | 58 | 2772 | 0.91 | 0.492 | 0.124 |
| coupling g^(01) | carried ρ | 1 | 18 | 0 | 1567 | 38 | 2080 | 0.67 | 0.393 | 0.005 |
| coupling g^(01) | carried ρ and λ | 2.672e-2 | 17 | 0 | 1461 | 36 | 1947 | 0.83 | 0.492 | 0.124 |
| (both) | probe, once (shared) | | 11 | 11 | 779 | 22 | 1054 | 0.35 | ρ_k 2.2524e-1; ρ_(k−1) handed over 2.2012e-1, ρ_(k−1) / ρ_k 0.9772 |

### k = 2

CASSCF 5 macro iterations, |g| 4.0e-9, 1.3 s; 6829 pairs, 63504 determinants a root; H̃'s build 16 J/K passes, 0.05 s

| Column | Variant | ‖r₀‖ / ‖b‖ | Products of H̃ | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | cold | 1 | 29 | 11 | 2145 | 60 | 2930 | 1.28 | 0.141 | |
| g_1, no CI rows | carried λ | 2.496e-2 | 27 | 11 | 2019 | 56 | 2757 | 1.21 | 0.420 | 0.077 |
| g_1, no CI rows | carried λ, second order | 1.757e-3 | 25 | 11 | 1891 | 52 | 2577 | 1.25 | 0.585 | 0.084 |
| g_1, no CI rows | carried ρ | 1 | 18 | 0 | 1593 | 38 | 2124 | 0.86 | 0.141 | 0.001 |
| g_1, no CI rows | carried ρ and λ | 2.496e-2 | 16 | 0 | 1384 | 34 | 1866 | 0.72 | 0.420 | 0.077 |
| coupling g^(01) | cold | 1 | 30 | 11 | 2171 | 62 | 2966 | 1.50 | 0.136 | |
| coupling g^(01) | carried λ | 2.557e-2 | 28 | 11 | 2082 | 58 | 2844 | 1.24 | 0.508 | 0.084 |
| coupling g^(01) | carried λ, second order | 1.591e-3 | 26 | 11 | 1950 | 54 | 2664 | 1.18 | 0.630 | 0.111 |
| coupling g^(01) | carried ρ | 1 | 19 | 0 | 1677 | 40 | 2235 | 0.91 | 0.139 | 0.004 |
| coupling g^(01) | carried ρ and λ | 2.557e-2 | 17 | 0 | 1478 | 36 | 1985 | 0.67 | 0.508 | 0.084 |
| (both) | probe, once (shared) | | 11 | 11 | 793 | 22 | 1082 | 0.46 | ρ_k 2.2058e-1; ρ_(k−1) handed over 2.2524e-1, ρ_(k−1) / ρ_k 1.0212 |

## L-RSB SA(2)-CAS(12,12), one MD step

### k = 0

CASSCF 2 macro iterations, |g| 6.6e-9, 6.8 s; 43713 pairs, 853776 determinants a root; H̃'s build 34 J/K passes, 1.27 s

| Column | Variant | ‖r₀‖ / ‖b‖ | Products of H̃ | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | cold | 1 | 62 | 20 | 4607 | 126 | 5710 | 21.70 | 0.358 | |
| coupling g^(01) | cold | 1 | 68 | 20 | 4937 | 138 | 6120 | 24.07 | 0.555 | |
| (both) | probe, once (shared) | | 20 | 20 | 1464 | 40 | 1813 | 7.04 | ρ_k 1.9044e-1 |

### k = 1

CASSCF 5 macro iterations, |g| 1.9e-8, 20.2 s; 43713 pairs, 853776 determinants a root; H̃'s build 34 J/K passes, 1.27 s

| Column | Variant | ‖r₀‖ / ‖b‖ | Products of H̃ | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | cold | 1 | 62 | 20 | 4566 | 126 | 5660 | 21.62 | 0.364 | |
| g_1, no CI rows | carried λ | 5.505e-2 | 57 | 20 | 4281 | 116 | 5297 | 20.22 | 0.558 | 0.156 |
| g_1, no CI rows | carried ρ | 1 | 42 | 0 | 3781 | 86 | 4576 | 16.09 | 0.364 | 0.001 |
| g_1, no CI rows | carried ρ and λ | 5.505e-2 | 37 | 0 | 3303 | 76 | 4021 | 13.95 | 0.558 | 0.156 |
| coupling g^(01) | cold | 1 | 68 | 20 | 4918 | 138 | 6096 | 23.59 | 0.528 | |
| coupling g^(01) | carried λ | 5.970e-2 | 63 | 20 | 4649 | 128 | 5765 | 22.19 | 0.589 | 0.166 |
| coupling g^(01) | carried ρ | 1 | 49 | 0 | 4339 | 102 | 5275 | 18.38 | 0.614 | 0.051 |
| coupling g^(01) | carried ρ and λ | 5.970e-2 | 43 | 0 | 3860 | 88 | 4681 | 16.15 | 0.588 | 0.166 |
| (both) | probe, once (shared) | | 20 | 20 | 1450 | 40 | 1799 | 7.02 | ρ_k 1.9298e-1; ρ_(k−1) handed over 1.9044e-1, ρ_(k−1) / ρ_k 0.9868 |

### k = 2

CASSCF 5 macro iterations, |g| 1.8e-8, 20.1 s; 43713 pairs, 853776 determinants a root; H̃'s build 34 J/K passes, 1.28 s

| Column | Variant | ‖r₀‖ / ‖b‖ | Products of H̃ | Probe's | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_cold‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | cold | 1 | 62 | 20 | 4585 | 126 | 5682 | 21.55 | 0.372 | |
| g_1, no CI rows | carried λ | 5.521e-2 | 57 | 20 | 4306 | 116 | 5341 | 20.13 | 0.537 | 0.138 |
| g_1, no CI rows | carried λ, second order | 3.365e-3 | 51 | 20 | 3913 | 104 | 4833 | 18.02 | 0.565 | 0.191 |
| g_1, no CI rows | carried ρ | 1 | 42 | 0 | 3793 | 86 | 4594 | 15.82 | 0.373 | 0.002 |
| g_1, no CI rows | carried ρ and λ | 5.521e-2 | 37 | 0 | 3307 | 76 | 4023 | 13.92 | 0.537 | 0.138 |
| coupling g^(01) | cold | 1 | 68 | 20 | 4927 | 138 | 6112 | 23.45 | 0.525 | |
| coupling g^(01) | carried λ | 5.991e-2 | 63 | 20 | 4663 | 128 | 5787 | 22.04 | 0.572 | 0.158 |
| coupling g^(01) | carried λ, second order | 2.763e-3 | 58 | 20 | 4362 | 118 | 5408 | 20.68 | 0.652 | 0.166 |
| coupling g^(01) | carried ρ | 1 | 49 | 0 | 4336 | 102 | 5271 | 18.35 | 0.624 | 0.045 |
| coupling g^(01) | carried ρ and λ | 5.991e-2 | 43 | 0 | 3867 | 88 | 4697 | 16.17 | 0.572 | 0.158 |
| (both) | probe, once (shared) | | 20 | 20 | 1459 | 40 | 1811 | 7.08 | ρ_k 1.8796e-1; ρ_(k−1) handed over 1.9298e-1, ρ_(k−1) / ρ_k 1.0267 |
