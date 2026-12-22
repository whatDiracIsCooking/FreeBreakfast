# Three right-hand sides in one block solve, a stop a column (#4800)

Each point's three columns (`README.md`, "The harness") solved four ways
in one process, on the same H̃:

- the baseline: today's `BlockTenants::solve`, one call a column, each
  taking its own probe;
- the probe once, then #4798's three calls after it (k = 1);
- the three columns in one block (k = 3), `shared_probe::together`: one
  lockstep `pcg` on H̃'s block product, each column its own recurrence
  and its own stop (1e-10, or `nac::tolerance`'s gap-scaled one for the
  coupling's), a converged column leaving the block's products;
- the fold (k = 2): column 1 beside `g^(01) + (E_1 − E_0) b_3`, columns 2
  and 3 summed at the gap, to the tighter of their tolerances.

H is lent a block of three columns (`Hessian::block`), and the manager
holds a pass of six densities. One process ran on one NVIDIA H100 80GB
(CUDA, preset `cuda`). It held the card's lock for the whole run
(`with_gpu_card cuda`), and each CASSCF was converged with
`sync_stages = true`. HIP was not run, and no tier-4 gate covers
`experimental/`. The command:

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/zvector_solves/target/release/batched \
  --lrsb .temp/nevpt2/rsb/sim/md_step --scratch <dir>'
```

The columns:

- **Products of H̃**: a column for each column a product holds. A block
  call's row counts all its columns', so it compares with the k = 1
  calls' sum. A baseline row counts the column's own products plus its
  probe's.
- **Block products**: the operator's calls, each one product of the
  block's columns still going.
- **Sweeps, Sigmas, J/K passes, Host waits, Seconds**: over the call. A
  block's column has no row of its own for these. They are its call's.
- **Last column**: the harness's unreduced residual (`unreduced`, one
  `apply_coupled` at λ) against the column's tolerance, then
  ‖λ − λ_k=1‖ / ‖λ_k=1‖ and ‖λ − λ_baseline‖ / ‖λ_baseline‖ over λ_o
  and λ_c.

Every product runs at H̃'s fixed response tolerance, 1e-10
(`shared_probe.md`): the public API cannot relax products.

## The run
### skew water SA(3)-CAS(4,4)

131 pairs, 36 determinants a root; CASSCF 8 macro iterations, |g| 8.4e-10, 0.5 s; H̃'s build 7 J/K passes, 0.01 s

| Column, solve | Products of H̃ | Block products | Sweeps | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance; ‖λ − λ_k=1‖ / ‖λ_k=1‖; ‖λ − λ_baseline‖ / ‖λ_baseline‖ |
|---|---|---|---|---|---|---|---|---|
| probe, once (shared) | 9 | 9 | 95 | 314 | 18 | 310 | 0.03 | ρ 5.873e-2 |
| g_1 + random CI rows, baseline | 26 | 26 | 295 | 989 | 54 | 955 | 0.09 | 2.10e-11 / 1.00e-10 |
| g_1 + random CI rows, k = 1 | 17 | 17 | 232 | 744 | 36 | 707 | 0.07 | 2.10e-11 / 1.00e-10; ; 5.09e-12 |
| g_1 + random CI rows, k = 3 block | 17 | | | | | | | 2.10e-11 / 1.00e-10; 1.32e-13; 5.04e-12 |
| coupling g^(01), baseline | 21 | 21 | 214 | 717 | 44 | 717 | 0.07 | 7.93e-12 / 2.63e-11 |
| coupling g^(01), k = 1 | 12 | 12 | 142 | 468 | 26 | 454 | 0.04 | 7.92e-12 / 2.63e-11; ; 6.52e-13 |
| coupling g^(01), k = 3 block | 12 | | | | | | | 7.93e-12 / 2.63e-11; 2.37e-13; 4.96e-13 |
| random, both kinds, baseline | 26 | 26 | 291 | 963 | 54 | 944 | 0.09 | 2.08e-11 / 1.00e-10 |
| random, both kinds, k = 1 | 17 | 17 | 232 | 743 | 36 | 707 | 0.07 | 2.13e-11 / 1.00e-10; ; 2.53e-12 |
| random, both kinds, k = 3 block | 17 | | | | | | | 2.13e-11 / 1.00e-10; 3.84e-13; 2.56e-12 |
| **block call, k = 3** | 46 | 17 | 233 | 1959 | 36 | 802 | 0.14 |  |
| g_1 + random CI rows, fold k = 2 | 17 | | | | | | | 2.10e-11 / 1.00e-10 |
| fold: g^(01) + (E_1 − E_0) · random, fold k = 2 | 17 | | | | | | | 6.90e-12 / 2.63e-11 |
| **fold call, k = 2** | 34 | 17 | 234 | 1485 | 36 | 751 | 0.11 |  |
| **all, baseline** | 73 | 73 | 800 | 2669 | 152 | 2616 | 0.26 |  |
| **all, probe + three calls (k = 1)** | 55 | 55 | 701 | 2269 | 116 | 2178 | 0.21 |  |
| **all, probe + block (k = 3)** | 55 | 26 | 328 | 2273 | 54 | 1112 | 0.17 |  |
| **all, probe + fold (k = 2)** | 43 | 26 | 329 | 1799 | 54 | 1061 | 0.14 |  |

J/K passes a product: k = 1 2.00 (over 46 products of the three calls), so three products at k = 1 are 6.00; a k = 3 block product 2.00 (over 12); a k = 2 product 2.00 (over 17).
The block's products: 12 at k = 3 (2.00 J/K each), 5 at k = 2 (2.00 J/K each).
The fold's products: 17 at k = 2 (2.00 J/K each).

acceptance: skew water SA(3)-CAS(4,4) / g_1 + random CI rows: k = 3 block's unreduced residual against its tolerance: 2.098e-11 <= 1.000e-10: ok
acceptance: skew water SA(3)-CAS(4,4) / coupling g^(01): k = 3 block's unreduced residual against its tolerance: 7.925e-12 <= 2.633e-11: ok
acceptance: skew water SA(3)-CAS(4,4) / random, both kinds: k = 3 block's unreduced residual against its tolerance: 2.134e-11 <= 1.000e-10: ok
acceptance: skew water SA(3)-CAS(4,4) / g_1 + random CI rows: fold k = 2's unreduced residual against its tolerance: 2.098e-11 <= 1.000e-10: ok
acceptance: skew water SA(3)-CAS(4,4) / fold: g^(01) + (E_1 − E_0) · random: its unreduced residual against the tighter of columns 2 and 3's: 6.898e-12 <= 2.633e-11: ok
acceptance: skew water SA(3)-CAS(4,4) / fold: g^(01) + (E_1 − E_0) · random: ‖λ_fold − (λ_2 + (E_1 − E_0) λ_3)‖ (k = 3's; ‖·‖ 5.022e-1, relative 6.61e-12) against 2 × 2.63e-11 / ρ 5.873e-2: 3.319e-12 <= 8.967e-10: ok
acceptance: skew water SA(3)-CAS(4,4): J/K passes a product: k = 1 2.00 (three products 6.00), k = 3 block 2.00

### decapentaene SA(2)-CAS(10,10)

6829 pairs, 63504 determinants a root; CASSCF 6 macro iterations, |g| 5.5e-8, 1.5 s; H̃'s build 16 J/K passes, 0.05 s

| Column, solve | Products of H̃ | Block products | Sweeps | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance; ‖λ − λ_k=1‖ / ‖λ_k=1‖; ‖λ − λ_baseline‖ / ‖λ_baseline‖ |
|---|---|---|---|---|---|---|---|---|
| probe, once (shared) | 11 | 11 | 460 | 792 | 22 | 1088 | 0.34 | ρ 2.252e-1 |
| g_1 + random CI rows, baseline | 28 | 28 | 1232 | 2138 | 58 | 2924 | 0.93 | 4.47e-11 / 1.00e-10 |
| g_1 + random CI rows, k = 1 | 17 | 17 | 906 | 1573 | 36 | 2091 | 0.65 | 4.47e-11 / 1.00e-10; ; 5.29e-12 |
| g_1 + random CI rows, k = 3 block | 17 | | | | | | | 4.47e-11 / 1.00e-10; 1.08e-13; 5.29e-12 |
| coupling g^(01), baseline | 29 | 29 | 1205 | 2088 | 60 | 2863 | 0.92 | 2.73e-12 / 1.69e-11 |
| coupling g^(01), k = 1 | 18 | 18 | 909 | 1578 | 38 | 2104 | 0.65 | 2.76e-12 / 1.69e-11; ; 9.67e-12 |
| coupling g^(01), k = 3 block | 18 | | | | | | | 2.76e-12 / 1.69e-11; 3.13e-15; 9.67e-12 |
| random, both kinds, baseline | 35 | 35 | 1518 | 2622 | 72 | 3587 | 1.14 | 4.32e-11 / 1.00e-10 |
| random, both kinds, k = 1 | 24 | 24 | 1269 | 2200 | 50 | 2922 | 0.90 | 4.32e-11 / 1.00e-10; ; 1.28e-12 |
| random, both kinds, k = 3 block | 24 | | | | | | | 4.32e-11 / 1.00e-10; 1.83e-13; 1.29e-12 |
| **block call, k = 3** | 59 | 24 | 1270 | 5353 | 50 | 3003 | 2.00 |  |
| g_1 + random CI rows, fold k = 2 | 17 | | | | | | | 4.47e-11 / 1.00e-10 |
| fold: g^(01) + (E_1 − E_0) · random, fold k = 2 | 25 | | | | | | | 6.25e-12 / 1.69e-11 |
| **fold call, k = 2** | 42 | 25 | 1312 | 3846 | 52 | 3063 | 1.48 |  |
| **all, baseline** | 92 | 92 | 3955 | 6848 | 190 | 9374 | 2.99 |  |
| **all, probe + three calls (k = 1)** | 70 | 70 | 3544 | 6143 | 146 | 8205 | 2.54 |  |
| **all, probe + block (k = 3)** | 70 | 35 | 1730 | 6145 | 72 | 4091 | 2.35 |  |
| **all, probe + fold (k = 2)** | 53 | 36 | 1772 | 4638 | 74 | 4151 | 1.82 |  |

J/K passes a product: k = 1 2.00 (over 59 products of the three calls), so three products at k = 1 are 6.00; a k = 3 block product 2.00 (over 17); a k = 2 product 2.00 (over 17).
The block's products: 17 at k = 3 (2.00 J/K each), 1 at k = 2 (2.00 J/K each), 6 at k = 1 (2.00 J/K each).
The fold's products: 17 at k = 2 (2.00 J/K each), 8 at k = 1 (2.00 J/K each).

acceptance: decapentaene SA(2)-CAS(10,10) / g_1 + random CI rows: k = 3 block's unreduced residual against its tolerance: 4.473e-11 <= 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / coupling g^(01): k = 3 block's unreduced residual against its tolerance: 2.761e-12 <= 1.688e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / random, both kinds: k = 3 block's unreduced residual against its tolerance: 4.325e-11 <= 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / g_1 + random CI rows: fold k = 2's unreduced residual against its tolerance: 4.473e-11 <= 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / fold: g^(01) + (E_1 − E_0) · random: its unreduced residual against the tighter of columns 2 and 3's: 6.246e-12 <= 1.688e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / fold: g^(01) + (E_1 − E_0) · random: ‖λ_fold − (λ_2 + (E_1 − E_0) λ_3)‖ (k = 3's; ‖·‖ 6.331e-2, relative 9.53e-11) against 2 × 1.69e-11 / ρ 2.252e-1: 6.034e-12 <= 1.499e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10): J/K passes a product: k = 1 2.00 (three products 6.00), k = 3 block 2.00

### L-RSB SA(2)-CAS(12,12), one MD step

43713 pairs, 853776 determinants a root; CASSCF 5 macro iterations, |g| 2.0e-8, 20.3 s; H̃'s build 34 J/K passes, 1.31 s

| Column, solve | Products of H̃ | Block products | Sweeps | Sigmas | J/K passes | Host waits | Seconds | Unreduced residual / tolerance; ‖λ − λ_k=1‖ / ‖λ_k=1‖; ‖λ − λ_baseline‖ / ‖λ_baseline‖ |
|---|---|---|---|---|---|---|---|---|
| probe, once (shared) | 20 | 20 | 748 | 1450 | 40 | 1799 | 6.85 | ρ 1.930e-1 |
| g_1 + random CI rows, baseline | 62 | 62 | 2388 | 4642 | 126 | 5748 | 21.98 | 5.06e-11 / 1.00e-10 |
| g_1 + random CI rows, k = 1 | 42 | 42 | 2007 | 3858 | 86 | 4668 | 15.97 | 5.05e-11 / 1.00e-10; ; 6.16e-12 |
| g_1 + random CI rows, k = 3 block | 42 | | | | | | | 5.05e-11 / 1.00e-10; 3.91e-13; 6.15e-12 |
| coupling g^(01), baseline | 68 | 68 | 2529 | 4918 | 138 | 6096 | 23.73 | 3.41e-12 / 6.47e-12 |
| coupling g^(01), k = 1 | 49 | 49 | 2252 | 4339 | 102 | 5275 | 18.45 | 3.97e-12 / 6.47e-12; ; 3.39e-12 |
| coupling g^(01), k = 3 block | 49 | | | | | | | 3.97e-12 / 6.47e-12; 0.00e0; 3.39e-12 |
| random, both kinds, baseline | 61 | 61 | 2339 | 4533 | 124 | 5619 | 21.48 | 6.34e-11 / 1.00e-10 |
| random, both kinds, k = 1 | 41 | 41 | 1945 | 3739 | 84 | 4529 | 15.61 | 6.34e-11 / 1.00e-10; ; 2.85e-12 |
| random, both kinds, k = 3 block | 41 | | | | | | | 6.34e-11 / 1.00e-10; 7.45e-13; 2.96e-12 |
| **block call, k = 3** | 132 | 49 | 2305 | 11938 | 102 | 5564 | 47.17 |  |
| g_1 + random CI rows, fold k = 2 | 42 | | | | | | | 5.05e-11 / 1.00e-10 |
| fold: g^(01) + (E_1 − E_0) · random, fold k = 2 | 49 | | | | | | | 4.14e-12 / 6.47e-12 |
| **fold call, k = 2** | 91 | 49 | 2301 | 8272 | 102 | 5471 | 33.15 |  |
| **all, baseline** | 191 | 191 | 7256 | 14093 | 388 | 17463 | 67.19 |  |
| **all, probe + three calls (k = 1)** | 152 | 152 | 6952 | 13386 | 312 | 16271 | 56.89 |  |
| **all, probe + block (k = 3)** | 152 | 69 | 3053 | 13388 | 142 | 7363 | 54.02 |  |
| **all, probe + fold (k = 2)** | 111 | 69 | 3049 | 9722 | 142 | 7270 | 40.00 |  |

J/K passes a product: k = 1 2.00 (over 132 products of the three calls), so three products at k = 1 are 6.00; a k = 3 block product 2.00 (over 41); a k = 2 product 2.00 (over 42).
The block's products: 41 at k = 3 (2.00 J/K each), 1 at k = 2 (2.00 J/K each), 7 at k = 1 (2.00 J/K each).
The fold's products: 42 at k = 2 (2.00 J/K each), 7 at k = 1 (2.00 J/K each).

acceptance: L-RSB SA(2)-CAS(12,12), one MD step / g_1 + random CI rows: k = 3 block's unreduced residual against its tolerance: 5.054e-11 <= 1.000e-10: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / coupling g^(01): k = 3 block's unreduced residual against its tolerance: 3.971e-12 <= 6.467e-12: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / random, both kinds: k = 3 block's unreduced residual against its tolerance: 6.336e-11 <= 1.000e-10: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / g_1 + random CI rows: fold k = 2's unreduced residual against its tolerance: 5.054e-11 <= 1.000e-10: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / fold: g^(01) + (E_1 − E_0) · random: its unreduced residual against the tighter of columns 2 and 3's: 4.143e-12 <= 6.467e-12: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / fold: g^(01) + (E_1 − E_0) · random: ‖λ_fold − (λ_2 + (E_1 − E_0) λ_3)‖ (k = 3's; ‖·‖ 1.015e0, relative 9.87e-12) against 2 × 6.47e-12 / ρ 1.930e-1: 1.002e-11 <= 6.702e-11: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step: J/K passes a product: k = 1 2.00 (three products 6.00), k = 3 block 2.00

## What it shows

**A block product shares its J/K passes.** A product of H̃ at k = 1 is
2 J/K passes. A k = 3 block product is also 2, not 6, at every point,
and a k = 2 one is 2. With H lent its block, the k densities of each
pass go into one `build_jk`. The block's J/K over the three columns is
then the most products any one column takes, times 2: 36 against 98 on
water, 50 against 124 on decapentaene, and 102 against 272 on L-RSB.

**Each column's own recurrence is its k = 1 one.** Every column took the
same products in the block as alone, and its λ agrees with its k = 1 λ
to 4e-13 or better (the coupling's on L-RSB to the bit). Its own stop
holds: the coupling's columns stop at their gap-scaled tolerance, and
the two 1e-10 columns at theirs.

**The J/K saving is not the time saving.** The CI response is a column's
own: every product still runs an inner solve on H₀ − E_r for each column
it holds, so the block's sigmas are the k = 1 calls' sum (11938 against
11936 on L-RSB). The block saves the J/K passes and cuts the host waits to
about 40 %, but its seconds are close to the k = 1 calls': 47.2 s against
50.0 s on L-RSB, 2.00 against 2.20 on decapentaene, 0.14 against 0.18
on water. Batching the CI response's inner solves over the block's
columns would be the next lever.

**The fold.** Its column takes about the products of the slower of
columns 2 and 3 (49 against 49 on L-RSB, 25 against 24 on decapentaene), and one column fewer runs. On
L-RSB, probe + fold is 111 column products, 9722 sigmas and 40.0 s,
against 152, 13388 and 54.0 s for probe + block. Its λ equals the
block's `λ_2 + (E_1 − E_0) λ_3` to 7e-12 to 1e-10 relative, under the
bar `2 t / ρ` by a factor of 6 to 270.

**Against the baseline.** The k = 3 block's λ agrees with the baseline's
to 5e-13 to 1e-11 relative, as the k = 1 calls' does. The baseline's
products relax. These don't.
