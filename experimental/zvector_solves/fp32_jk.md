# fp32 J/K in the coupled Z-vector's early sweeps (#6024)

`src/fp32_jk.rs` and the `fp32_jk` binary. The points, columns and
tolerances are `coupled_carried.md`'s: x_k = x₀ + k (x₁ − x₀), k = 0, 1,
2, root 1's g_1 with no CI rows and the coupling's g^(01), at the carried
step's `response_tolerance` 1e-6 (the coupling's at
`nac::tolerance(1e-6, E_1 − E_0)`). Everything runs in one process, on
one H̃ a point, over a manager with `[eri] fp32_copy`.

## The fp32 product

No crate lets a caller reach `EriManager::build_jk`'s fp32 pass inside
the coupled product. `RelaxedHessian::apply_coupled` takes its orbital
rows from `Hessian::apply`, whose two J/K passes are asked in fp64, and
`Hessian` has no other entry. So the product of an fp32 sweep is put
together here from public pieces. It is linear in (x_o, x_c):

- `apply_coupled` at x_o = 0 gives `H_oc x_c` and `(H₀ − E_r) x_c`. It
  makes no J/K call, since a block whose x_o is zero takes none.
- `H x_o` comes from a copy of `fb_mcscf::hessian`'s product
  (`Point::before`, `core_passes`, `Point::after`). It reads the same Fock
  matrices and RDMs, with `Cᵀ h C` and `H_act` built as `Hessian::new`
  builds them. Its two J/K passes are asked in fp32.
- `H′(x_o) c_r` comes from a copy of `relaxed_hessian`'s step 1
  (`Integrals::derivative`) and its sigma, over a third `Sigma` in the
  response's (symmetric) layout.

Every other term is fp64, the sigmas among them, so this is the issue's
variant 1: fp32 J/K, fp64 sigmas. The solve is `fb_recipes::pcg`'s
`Solver::solve` with `fp32` set. It asks fp32 products while
`‖r‖ > max(ρ ‖b‖, tolerance)`, ρ = 1e-7, then restarts once in fp64
from the true residual, and every later product is `apply_coupled`'s own.

**The port check.** At every point the copy runs once in fp64 and once
in fp32 J/K on a seeded x, against `apply_coupled` on the same x, CI rows
off the roots. The bar is 1e-12 of ‖y‖: the copy makes the crate's gemms
and J/K calls in the same order, and only adds `H_oc x_c`, `H x_o` and
`H′ c` apart.

**The rows.** At k = 0: the block solve cold (its probe sets ρ), then the
coupled PCG cold in fp64 and in fp32 J/K. At k ≥ 1: `coupled_carried`
(fp64) and the same solve in fp32 J/K, both from
λ₀ = transport(λ_{k−1}) of the fp64 row, each with its own fp64 r₀
product. Then the reference: the block solve from zero at 1e-10. The
block solve's carried rows are not rerun (`coupled_carried.md` has them).

**The bars** are `coupled_carried.md`'s. Each row's unreduced residual,
from the harness's `unreduced` (an fp64 `apply_coupled`), is at or under
the column's tolerance. Each row's λ is within 2 t / ρ of the reference
λ. Every reference residual is at or under its 1e-10 tolerance.
Decapentaene is gated, and L-RSB's lines are printed, not gated.

## The run

One process on one NVIDIA H100 PCIe 80 GB (x86, driver 580.196.11,
preset `cuda`, the release binary), through the milestone's quiet-run
wrapper: no build or other job ran beside it, and the card's lock
(`with_gpu_card cuda`) was held for the whole process, the card at 0 %
VRAM when it was taken. The loadavg was 1.19 at the start and 1.00 at
the end, and the wall time was 363 s. HIP was not run, and no tier-4 gate
covers `experimental/`. From the repository root:

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/zvector_solves/target/release/fp32_jk \
  --lrsb <md_step> --scratch <absolute dir>'
```

`<md_step>` is `coupled_carried.md`'s: a directory beside a `261213`
link to the converged run, holding a link to `lrsb_md.xyz` and a copy of
`lrsb_carried.toml` whose `input` line names this machine's path.

All 74 `acceptance:` lines are `ok`. Decapentaene's 37 gated lines have a
worst residual of 0.954 of the tolerance and a worst ‖λ − λ_ref‖ of 0.389
of 2 t / ρ. L-RSB's 37 have 0.995 and 0.332. Every reference residual is
under its 1e-10 tolerance (at most 0.570 of it). The port check is
3.3e-17 to 7.1e-17 of ‖y‖ in fp64 at every point, and 1.2e-7 to 1.5e-7
with fp32 J/K. An earlier quiet run of the same rows, before the product
timings were added, gave the same coupled counts, and its fp32 rows were
1.2 to 2.7 s slower than its fp64 ones.

## The L-RSB step, both columns (H100 PCIe (x86))

| Point | Solve | Products (fp32) | J/K passes (fp32) | Sigmas | Seconds | Against fp64 |
|---|---|---|---|---|---|---|
| k = 0 | coupled, cold | 81 (0) | 162 (0) | 324 | 19.59 | |
| k = 0 | coupled, cold, fp32 J/K | 87 (79) | 174 (158) | 348 | 21.82 | +2.23 s |
| k = 1 | coupled_carried | 66 (0) | 132 (0) | 264 | 16.24 | |
| k = 1 | coupled_carried, fp32 J/K | 69 (62) | 138 (124) | 276 | 17.73 | +1.49 s |
| k = 2 | coupled_carried | 67 (0) | 134 (0) | 268 | 16.37 | |
| k = 2 | coupled_carried, fp32 J/K | 70 (63) | 140 (126) | 280 | 18.88 | +2.51 s |

One product at the port check's x, L-RSB, a mean of 5 calls: 233 to 255 ms
for `apply_coupled`; 39 ms for `H x_o` with fp32 J/K against 54 ms with
fp64 J/K.

**B's fp32 copy on gpu0** is every one of B's 2578 rows, resident, ×
141223 columns × 4 bytes: 1,456,291,576 bytes (1.356 GiB) on L-RSB, and
79,235,584 bytes (0.074 GiB) on decapentaene.

## The verdict: no port

- **fp32 stops helping only near the bar.** On g_1 the fp32 phase runs
  to the column's own tolerance (1.1e-4 to 1.2e-4 of ‖b‖ from the carried
  start), and the restart's true residual is the recurrence's to three
  digits. On the coupling, whose tolerance is 16 times tighter, it ends
  at 2.3e-6 to 2.8e-6 of ‖b‖ with a true residual of 3.4e-6 to 3.8e-6:
  fp32 J/K's drift, a few 1e-7 of the product, shows there, and one or
  two fp64 sweeps finish it. The solve takes 3 products more over the
  two columns (the restart, and a sweep after it), 69 and 70 against 66
  and 67.
- **An fp32 J/K pass saves little of a product.** It takes `H x_o` from
  54 to 39 ms, 15 ms of a 233 to 255 ms coupled product. `H x_o`, its
  two J/K passes and its gemms, is under a quarter of the product, and
  fp32 J/K takes 28 % off it, not a half. The rest is the CI side (the sigmas, H′'s host map, the
  RDMs of H_oc x_c), which stays fp64.
- **The measured rows are slower**, by 1.5 to 2.5 s over the two columns.
  The prototype's fp32 product is a composite (an `apply_coupled` at
  x_o = 0, then H and H′ apart), whose own overhead (extra reads of x_o
  and a separate H′ sigma) costs more than the 15 ms it saves.
- **A port could not do better than about 0.2 s (p) a Z-vector pair.**
  In the crate, `Hessian::apply` taking its fp32 flag would save the
  15 ms on each of 62 to 63 fp32 products, about 0.9 s, and lose the 3
  extra fp64 products, about 0.7 s. That is under 1 % of the carried
  step, against the issue's 7 s bound, so the port is not filed.
- **The fp32 sigma does not earn its kernels.** At CAS(12,12)'s shapes
  (427350 rows of the symmetric layout, 78 pairs, chunks of 107546
  rows, 84 links a row) one fp64 sigma is 1.543 ms here. Its gemm loop
  is 0.574 ms in fp64 and 0.440 ms in fp32, a third of the sigma. The
  gathers, by difference 0.969 ms, move 1.42e9 bytes in fp64 and 1.29e9
  in fp32 (0.904): σ's gather reads G one scattered element a link,
  which costs a 32-byte sector in either precision. The bound is
  1.316 ms an fp32 sigma, 85 % of the fp64 one, 0.23 ms saved a sigma.
  That is 0.06 s over a coupled solve's 268 sigmas and 0.8 s over the
  block solve's 3386, before the kernels' own cost, so `fb-ci` does not
  get an fp32 sigma.

## The tables

### decapentaene SA(2)-CAS(10,10)

#### k = 0

CASSCF 6 macro iterations, |g| 5.5e-8, 2.6 s; 6829 pairs, 63504 determinants a root; H̃'s build 16 J/K passes, 0.09 s; ρ 2.3645e-1 (the cold block solve's probe)

B's fp32 copy on gpu0: 976 of 976 rows resident × 20296 columns × 4 bytes = 79235584 bytes (0.074 GiB)

One product at the port check's x, a mean of 5: apply_coupled 10.1 ms; the fp32 J/K product 11.1 ms; its H x_o alone 2.6 ms with fp64 J/K, 1.7 ms with fp32 J/K.

| Column | Solve | ‖r₀‖ / ‖b‖ | Products | fp32 products | Sigmas | J/K passes | fp32 J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_ref‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | block, cold | 1 | 20 | 0 | 1457 | 42 | 0 | 2011 | 0.69 | 0.433 | 0.0561 |
| g_1, no CI rows | coupled, cold | 1 | 26 | 0 | 104 | 52 | 0 | 287 | 0.28 | 0.788 | 0.1897 |
| g_1, no CI rows | coupled, cold, fp32 J/K | 1 | 28 | 26 | 112 | 56 | 52 | 282 | 0.33 | 0.662 | 0.1562 |
| g_1, no CI rows | reference (block, 1e-10, cold) | 1 | 17 | 0 | 1247 | 36 | 0 | 1703 | 0.59 | 0.133 of 1.00e-10 | |
| coupling g^(01) | block, cold | 1 | 11 | 0 | 782 | 24 | 0 | 1087 | 0.38 | 0.330 | 0.0385 |
| coupling g^(01) | coupled, cold | 1 | 30 | 0 | 120 | 60 | 0 | 331 | 0.30 | 0.691 | 0.1705 |
| coupling g^(01) | coupled, cold, fp32 J/K | 1 | 32 | 29 | 128 | 64 | 58 | 323 | 0.36 | 0.613 | 0.1854 |
| coupling g^(01) | reference (block, 1e-10, cold) | 1 | 18 | 0 | 1292 | 38 | 0 | 1768 | 0.65 | 0.162 of 1.69e-11 | |

Where the fp32 phase ended (`fb_recipes::pcg`'s line):

- g_1, no CI rows / coupled, cold, fp32 J/K: fp32 products end after 26 sweeps at the largest |r| / |b| 6.017e-6 against 1.0e-7; fp64 from a restart at x, its true |r| / |b| 6.456e-6
- coupling g^(01) / coupled, cold, fp32 J/K: fp32 products end after 29 sweeps at the largest |r| / |b| 1.650e-6 against 1.0e-7; fp64 from a restart at x, its true |r| / |b| 2.832e-6

| Solve (both columns) | Products | fp32 products | J/K passes | fp32 J/K passes | Sigmas | Seconds |
|---|---|---|---|---|---|---|
| block, cold | 31 | 0 | 66 | 0 | 2239 | 1.07 |
| coupled, cold | 56 | 0 | 112 | 0 | 224 | 0.58 |
| coupled, cold, fp32 J/K | 60 | 55 | 120 | 110 | 240 | 0.68 |

The sigma's fp32 bound: 31878 rows, 55 pairs, chunks of 31878 rows, 60 links a row. One fp64 sigma 0.087 ms; its gemm loop (D zeroed, then the gemm) 0.029 ms in fp64, 0.019 ms in fp32; the gathers by difference 0.058 ms. The gathers' bytes 7.574e7 in fp64, 6.847e7 in fp32 (ratio 0.904). Bound: an fp32 sigma at least 0.072 ms, 82 % of the fp64 one.

#### k = 1

CASSCF 4 macro iterations, |g| 4.9e-8, 1.6 s; 6829 pairs, 63504 determinants a root; H̃'s build 16 J/K passes, 0.11 s; ρ 2.3645e-1 (handed over)

B's fp32 copy on gpu0: 976 of 976 rows resident × 20296 columns × 4 bytes = 79235584 bytes (0.074 GiB)

One product at the port check's x, a mean of 5: apply_coupled 10.2 ms; the fp32 J/K product 15.3 ms; its H x_o alone 2.6 ms with fp64 J/K, 1.8 ms with fp32 J/K.

| Column | Solve | ‖r₀‖ / ‖b‖ | Products | fp32 products | Sigmas | J/K passes | fp32 J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_ref‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | coupled_carried | 2.592e-2 | 23 | 0 | 92 | 46 | 0 | 257 | 0.27 | 0.826 | 0.3167 |
| g_1, no CI rows | coupled_carried, fp32 J/K | 2.592e-2 | 24 | 21 | 96 | 48 | 42 | 246 | 0.32 | 0.805 | 0.3204 |
| g_1, no CI rows | reference (block, 1e-10, cold) | 1 | 17 | 0 | 1259 | 36 | 0 | 1713 | 0.61 | 0.397 of 1.00e-10 | |
| coupling g^(01) | coupled_carried | 2.672e-2 | 28 | 0 | 112 | 56 | 0 | 312 | 0.31 | 0.682 | 0.2024 |
| coupling g^(01) | coupled_carried, fp32 J/K | 2.672e-2 | 29 | 26 | 116 | 58 | 52 | 296 | 0.35 | 0.803 | 0.2374 |
| coupling g^(01) | reference (block, 1e-10, cold) | 1 | 18 | 0 | 1279 | 38 | 0 | 1728 | 0.65 | 0.392 of 1.70e-11 | |

Where the fp32 phase ended (`fb_recipes::pcg`'s line):

- g_1, no CI rows / coupled_carried, fp32 J/K: fp32 products end after 21 sweeps at the largest |r| / |b| 3.030e-4 against 1.0e-7; fp64 from a restart at x, its true |r| / |b| 3.031e-4
- coupling g^(01) / coupled_carried, fp32 J/K: fp32 products end after 26 sweeps at the largest |r| / |b| 5.837e-5 against 1.0e-7; fp64 from a restart at x, its true |r| / |b| 5.836e-5

| Solve (both columns) | Products | fp32 products | J/K passes | fp32 J/K passes | Sigmas | Seconds |
|---|---|---|---|---|---|---|
| coupled_carried | 51 | 0 | 102 | 0 | 204 | 0.58 |
| coupled_carried, fp32 J/K | 53 | 47 | 106 | 94 | 212 | 0.67 |

#### k = 2

CASSCF 5 macro iterations, |g| 4.0e-9, 1.8 s; 6829 pairs, 63504 determinants a root; H̃'s build 16 J/K passes, 0.11 s; ρ 2.3645e-1 (handed over)

B's fp32 copy on gpu0: 976 of 976 rows resident × 20296 columns × 4 bytes = 79235584 bytes (0.074 GiB)

One product at the port check's x, a mean of 5: apply_coupled 14.9 ms; the fp32 J/K product 16.4 ms; its H x_o alone 2.6 ms with fp64 J/K, 1.8 ms with fp32 J/K.

| Column | Solve | ‖r₀‖ / ‖b‖ | Products | fp32 products | Sigmas | J/K passes | fp32 J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_ref‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | coupled_carried | 2.496e-2 | 22 | 0 | 88 | 44 | 0 | 246 | 0.33 | 0.954 | 0.3894 |
| g_1, no CI rows | coupled_carried, fp32 J/K | 2.496e-2 | 23 | 20 | 92 | 46 | 40 | 236 | 0.38 | 0.954 | 0.3895 |
| g_1, no CI rows | reference (block, 1e-10, cold) | 1 | 18 | 0 | 1318 | 38 | 0 | 1792 | 0.76 | 0.141 of 1.00e-10 | |
| coupling g^(01) | coupled_carried | 2.557e-2 | 27 | 0 | 108 | 54 | 0 | 301 | 0.44 | 0.953 | 0.2914 |
| coupling g^(01) | coupled_carried, fp32 J/K | 2.557e-2 | 29 | 26 | 116 | 58 | 52 | 296 | 0.51 | 0.703 | 0.2238 |
| coupling g^(01) | reference (block, 1e-10, cold) | 1 | 19 | 0 | 1340 | 40 | 0 | 1815 | 0.78 | 0.136 of 1.71e-11 | |

Where the fp32 phase ended (`fb_recipes::pcg`'s line):

- g_1, no CI rows / coupled_carried, fp32 J/K: fp32 products end after 20 sweeps at the largest |r| / |b| 3.729e-4 against 1.0e-7; fp64 from a restart at x, its true |r| / |b| 3.729e-4
- coupling g^(01) / coupled_carried, fp32 J/K: fp32 products end after 26 sweeps at the largest |r| / |b| 5.349e-5 against 1.0e-7; fp64 from a restart at x, its true |r| / |b| 5.352e-5

| Solve (both columns) | Products | fp32 products | J/K passes | fp32 J/K passes | Sigmas | Seconds |
|---|---|---|---|---|---|---|
| coupled_carried | 49 | 0 | 98 | 0 | 196 | 0.77 |
| coupled_carried, fp32 J/K | 52 | 46 | 104 | 92 | 208 | 0.89 |

### L-RSB SA(2)-CAS(12,12), one MD step

#### k = 0

CASSCF 2 macro iterations, |g| 6.6e-9, 7.8 s; 43713 pairs, 853776 determinants a root; H̃'s build 34 J/K passes, 2.10 s; ρ 1.9038e-1 (the cold block solve's probe)

B's fp32 copy on gpu0: 2578 of 2578 rows resident × 141223 columns × 4 bytes = 1456291576 bytes (1.356 GiB)

One product at the port check's x, a mean of 5: apply_coupled 233.2 ms; the fp32 J/K product 261.0 ms; its H x_o alone 54.0 ms with fp64 J/K, 39.1 ms with fp32 J/K.

| Column | Solve | ‖r₀‖ / ‖b‖ | Products | fp32 products | Sigmas | J/K passes | fp32 J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_ref‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | block, cold | 1 | 44 | 0 | 3312 | 90 | 0 | 4112 | 17.53 | 0.476 | 0.1714 |
| g_1, no CI rows | coupled, cold | 1 | 37 | 0 | 148 | 74 | 0 | 408 | 8.94 | 0.695 | 0.1613 |
| g_1, no CI rows | coupled, cold, fp32 J/K | 1 | 39 | 36 | 156 | 78 | 72 | 465 | 9.80 | 0.459 | 0.1387 |
| g_1, no CI rows | reference (block, 1e-10, cold) | 1 | 42 | 0 | 3128 | 86 | 0 | 3878 | 16.95 | 0.358 of 1.00e-10 | |
| coupling g^(01) | block, cold | 1 | 33 | 0 | 2410 | 68 | 0 | 2999 | 13.04 | 0.309 | 0.0751 |
| coupling g^(01) | coupled, cold | 1 | 44 | 0 | 176 | 88 | 0 | 485 | 10.64 | 0.995 | 0.2232 |
| coupling g^(01) | coupled, cold, fp32 J/K | 1 | 48 | 43 | 192 | 96 | 86 | 571 | 12.02 | 0.914 | 0.3320 |
| coupling g^(01) | reference (block, 1e-10, cold) | 1 | 48 | 0 | 3486 | 98 | 0 | 4328 | 19.58 | 0.570 of 6.42e-12 | |

Where the fp32 phase ended (`fb_recipes::pcg`'s line):

- g_1, no CI rows / coupled, cold, fp32 J/K: fp32 products end after 36 sweeps at the largest |r| / |b| 5.821e-6 against 1.0e-7; fp64 from a restart at x, its true |r| / |b| 1.064e-5
- coupling g^(01) / coupled, cold, fp32 J/K: fp32 products end after 43 sweeps at the largest |r| / |b| 1.664e-7 against 1.0e-7; fp64 from a restart at x, its true |r| / |b| 8.935e-6

| Solve (both columns) | Products | fp32 products | J/K passes | fp32 J/K passes | Sigmas | Seconds |
|---|---|---|---|---|---|---|
| block, cold | 77 | 0 | 158 | 0 | 5722 | 30.57 |
| coupled, cold | 81 | 0 | 162 | 0 | 324 | 19.59 |
| coupled, cold, fp32 J/K | 87 | 79 | 174 | 158 | 348 | 21.82 |

The sigma's fp32 bound: 427350 rows, 78 pairs, chunks of 107546 rows, 84 links a row. One fp64 sigma 1.543 ms; its gemm loop (D zeroed, then the gemm) 0.574 ms in fp64, 0.440 ms in fp32; the gathers by difference 0.969 ms. The gathers' bytes 1.422e9 in fp64, 1.285e9 in fp32 (ratio 0.904). Bound: an fp32 sigma at least 1.316 ms, 85 % of the fp64 one.

#### k = 1

CASSCF 5 macro iterations, |g| 2.0e-8, 25.0 s; 43713 pairs, 853776 determinants a root; H̃'s build 34 J/K passes, 2.13 s; ρ 1.9038e-1 (handed over)

B's fp32 copy on gpu0: 2578 of 2578 rows resident × 141223 columns × 4 bytes = 1456291576 bytes (1.356 GiB)

One product at the port check's x, a mean of 5: apply_coupled 249.3 ms; the fp32 J/K product 248.3 ms; its H x_o alone 54.0 ms with fp64 J/K, 39.0 ms with fp32 J/K.

| Column | Solve | ‖r₀‖ / ‖b‖ | Products | fp32 products | Sigmas | J/K passes | fp32 J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_ref‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | coupled_carried | 5.505e-2 | 29 | 0 | 116 | 58 | 0 | 323 | 6.96 | 0.749 | 0.1741 |
| g_1, no CI rows | coupled_carried, fp32 J/K | 5.505e-2 | 30 | 27 | 120 | 60 | 54 | 360 | 7.72 | 0.749 | 0.1741 |
| g_1, no CI rows | reference (block, 1e-10, cold) | 1 | 42 | 0 | 3135 | 86 | 0 | 3871 | 16.61 | 0.364 of 1.00e-10 | |
| coupling g^(01) | coupled_carried | 5.970e-2 | 37 | 0 | 148 | 74 | 0 | 411 | 9.28 | 0.974 | 0.2037 |
| coupling g^(01) | coupled_carried, fp32 J/K | 5.970e-2 | 39 | 35 | 156 | 78 | 70 | 467 | 10.01 | 0.516 | 0.1729 |
| coupling g^(01) | reference (block, 1e-10, cold) | 1 | 48 | 0 | 3470 | 98 | 0 | 4286 | 19.12 | 0.524 of 6.47e-12 | |

Where the fp32 phase ended (`fb_recipes::pcg`'s line):

- g_1, no CI rows / coupled_carried, fp32 J/K: fp32 products end after 27 sweeps at the largest |r| / |b| 1.129e-4 against 1.0e-7; fp64 from a restart at x, its true |r| / |b| 1.130e-4
- coupling g^(01) / coupled_carried, fp32 J/K: fp32 products end after 35 sweeps at the largest |r| / |b| 2.752e-6 against 1.0e-7; fp64 from a restart at x, its true |r| / |b| 3.846e-6

| Solve (both columns) | Products | fp32 products | J/K passes | fp32 J/K passes | Sigmas | Seconds |
|---|---|---|---|---|---|---|
| coupled_carried | 66 | 0 | 132 | 0 | 264 | 16.24 |
| coupled_carried, fp32 J/K | 69 | 62 | 138 | 124 | 276 | 17.73 |

#### k = 2

CASSCF 5 macro iterations, |g| 1.8e-8, 25.5 s; 43713 pairs, 853776 determinants a root; H̃'s build 34 J/K passes, 2.11 s; ρ 1.9038e-1 (handed over)

B's fp32 copy on gpu0: 2578 of 2578 rows resident × 141223 columns × 4 bytes = 1456291576 bytes (1.356 GiB)

One product at the port check's x, a mean of 5: apply_coupled 254.7 ms; the fp32 J/K product 266.6 ms; its H x_o alone 53.9 ms with fp64 J/K, 39.2 ms with fp32 J/K.

| Column | Solve | ‖r₀‖ / ‖b‖ | Products | fp32 products | Sigmas | J/K passes | fp32 J/K passes | Host waits | Seconds | Unreduced residual / tolerance | ‖λ − λ_ref‖ / (2 t / ρ) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| g_1, no CI rows | coupled_carried | 5.521e-2 | 29 | 0 | 116 | 58 | 0 | 323 | 7.21 | 0.803 | 0.1834 |
| g_1, no CI rows | coupled_carried, fp32 J/K | 5.521e-2 | 30 | 27 | 120 | 60 | 54 | 360 | 7.46 | 0.804 | 0.1834 |
| g_1, no CI rows | reference (block, 1e-10, cold) | 1 | 42 | 0 | 3140 | 86 | 0 | 3877 | 16.84 | 0.372 of 1.00e-10 | |
| coupling g^(01) | coupled_carried | 5.991e-2 | 38 | 0 | 152 | 76 | 0 | 422 | 9.15 | 0.795 | 0.1535 |
| coupling g^(01) | coupled_carried, fp32 J/K | 5.991e-2 | 40 | 36 | 160 | 80 | 72 | 479 | 11.43 | 0.427 | 0.1355 |
| coupling g^(01) | reference (block, 1e-10, cold) | 1 | 48 | 0 | 3477 | 98 | 0 | 4302 | 19.30 | 0.503 of 6.51e-12 | |

Where the fp32 phase ended (`fb_recipes::pcg`'s line):

- g_1, no CI rows / coupled_carried, fp32 J/K: fp32 products end after 27 sweeps at the largest |r| / |b| 1.198e-4 against 1.0e-7; fp64 from a restart at x, its true |r| / |b| 1.199e-4
- coupling g^(01) / coupled_carried, fp32 J/K: fp32 products end after 36 sweeps at the largest |r| / |b| 2.258e-6 against 1.0e-7; fp64 from a restart at x, its true |r| / |b| 3.444e-6

| Solve (both columns) | Products | fp32 products | J/K passes | fp32 J/K passes | Sigmas | Seconds |
|---|---|---|---|---|---|---|
| coupled_carried | 67 | 0 | 134 | 0 | 268 | 16.37 |
| coupled_carried, fp32 J/K | 70 | 63 | 140 | 126 | 280 | 18.88 |

## The acceptance lines

```text
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / the fp32 product's copy in fp64 against apply_coupled: ‖Δ‖ / ‖y‖ 3.222e-17 <= 1e-12 (fp32 J/K: 1.221e-7): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / g_1, no CI rows / reference: unreduced residual 1.335e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / g_1, no CI rows / block, cold: unreduced residual 4.332e-7 <= tolerance 1.000e-6: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / g_1, no CI rows / block, cold: ‖λ − λ_ref‖ 4.744e-7 <= 2 t / ρ 8.459e-6 (ρ 2.3645e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / g_1, no CI rows / coupled, cold: unreduced residual 7.878e-7 <= tolerance 1.000e-6: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / g_1, no CI rows / coupled, cold: ‖λ − λ_ref‖ 1.604e-6 <= 2 t / ρ 8.459e-6 (ρ 2.3645e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / g_1, no CI rows / coupled, cold, fp32 J/K: unreduced residual 6.619e-7 <= tolerance 1.000e-6: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / g_1, no CI rows / coupled, cold, fp32 J/K: ‖λ − λ_ref‖ 1.321e-6 <= 2 t / ρ 8.459e-6 (ρ 2.3645e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / coupling g^(01) / reference: unreduced residual 2.730e-12 <= tolerance 1.688e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / coupling g^(01) / block, cold: unreduced residual 5.569e-8 <= tolerance 1.688e-7: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / coupling g^(01) / block, cold: ‖λ − λ_ref‖ 5.491e-8 <= 2 t / ρ 1.428e-6 (ρ 2.3645e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / coupling g^(01) / coupled, cold: unreduced residual 1.167e-7 <= tolerance 1.688e-7: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / coupling g^(01) / coupled, cold: ‖λ − λ_ref‖ 2.435e-7 <= 2 t / ρ 1.428e-6 (ρ 2.3645e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / coupling g^(01) / coupled, cold, fp32 J/K: unreduced residual 1.035e-7 <= tolerance 1.688e-7: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / coupling g^(01) / coupled, cold, fp32 J/K: ‖λ − λ_ref‖ 2.647e-7 <= 2 t / ρ 1.428e-6 (ρ 2.3645e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / the fp32 product's copy in fp64 against apply_coupled: ‖Δ‖ / ‖y‖ 3.355e-17 <= 1e-12 (fp32 J/K: 1.493e-7): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / g_1, no CI rows / reference: unreduced residual 3.975e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / g_1, no CI rows / coupled_carried: unreduced residual 8.265e-7 <= tolerance 1.000e-6: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / g_1, no CI rows / coupled_carried: ‖λ − λ_ref‖ 2.679e-6 <= 2 t / ρ 8.459e-6 (ρ 2.3645e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / g_1, no CI rows / coupled_carried, fp32 J/K: unreduced residual 8.054e-7 <= tolerance 1.000e-6: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / g_1, no CI rows / coupled_carried, fp32 J/K: ‖λ − λ_ref‖ 2.710e-6 <= 2 t / ρ 8.459e-6 (ρ 2.3645e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / coupling g^(01) / reference: unreduced residual 6.663e-12 <= tolerance 1.698e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / coupling g^(01) / coupled_carried: unreduced residual 1.158e-7 <= tolerance 1.698e-7: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / coupling g^(01) / coupled_carried: ‖λ − λ_ref‖ 2.906e-7 <= 2 t / ρ 1.436e-6 (ρ 2.3645e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / coupling g^(01) / coupled_carried, fp32 J/K: unreduced residual 1.363e-7 <= tolerance 1.698e-7: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / coupling g^(01) / coupled_carried, fp32 J/K: ‖λ − λ_ref‖ 3.409e-7 <= 2 t / ρ 1.436e-6 (ρ 2.3645e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / the fp32 product's copy in fp64 against apply_coupled: ‖Δ‖ / ‖y‖ 3.309e-17 <= 1e-12 (fp32 J/K: 1.468e-7): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / g_1, no CI rows / reference: unreduced residual 1.411e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / g_1, no CI rows / coupled_carried: unreduced residual 9.539e-7 <= tolerance 1.000e-6: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / g_1, no CI rows / coupled_carried: ‖λ − λ_ref‖ 3.294e-6 <= 2 t / ρ 8.459e-6 (ρ 2.3645e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / g_1, no CI rows / coupled_carried, fp32 J/K: unreduced residual 9.536e-7 <= tolerance 1.000e-6: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / g_1, no CI rows / coupled_carried, fp32 J/K: ‖λ − λ_ref‖ 3.294e-6 <= 2 t / ρ 8.459e-6 (ρ 2.3645e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / coupling g^(01) / reference: unreduced residual 2.322e-12 <= tolerance 1.707e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / coupling g^(01) / coupled_carried: unreduced residual 1.626e-7 <= tolerance 1.707e-7: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / coupling g^(01) / coupled_carried: ‖λ − λ_ref‖ 4.208e-7 <= 2 t / ρ 1.444e-6 (ρ 2.3645e-1): ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / coupling g^(01) / coupled_carried, fp32 J/K: unreduced residual 1.200e-7 <= tolerance 1.707e-7: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / coupling g^(01) / coupled_carried, fp32 J/K: ‖λ − λ_ref‖ 3.230e-7 <= 2 t / ρ 1.444e-6 (ρ 2.3645e-1): ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / the fp32 product's copy in fp64 against apply_coupled: ‖Δ‖ / ‖y‖ 5.878e-17 <= 1e-12 (fp32 J/K: 1.842e-7): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / g_1, no CI rows / reference: unreduced residual 3.579e-11 <= tolerance 1.000e-10: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / g_1, no CI rows / block, cold: unreduced residual 4.760e-7 <= tolerance 1.000e-6: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / g_1, no CI rows / block, cold: ‖λ − λ_ref‖ 1.800e-6 <= 2 t / ρ 1.051e-5 (ρ 1.9038e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / g_1, no CI rows / coupled, cold: unreduced residual 6.951e-7 <= tolerance 1.000e-6: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / g_1, no CI rows / coupled, cold: ‖λ − λ_ref‖ 1.695e-6 <= 2 t / ρ 1.051e-5 (ρ 1.9038e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / g_1, no CI rows / coupled, cold, fp32 J/K: unreduced residual 4.595e-7 <= tolerance 1.000e-6: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / g_1, no CI rows / coupled, cold, fp32 J/K: ‖λ − λ_ref‖ 1.457e-6 <= 2 t / ρ 1.051e-5 (ρ 1.9038e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / coupling g^(01) / reference: unreduced residual 3.660e-12 <= tolerance 6.421e-12: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / coupling g^(01) / block, cold: unreduced residual 1.982e-8 <= tolerance 6.421e-8: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / coupling g^(01) / block, cold: ‖λ − λ_ref‖ 5.064e-8 <= 2 t / ρ 6.746e-7 (ρ 1.9038e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / coupling g^(01) / coupled, cold: unreduced residual 6.387e-8 <= tolerance 6.421e-8: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / coupling g^(01) / coupled, cold: ‖λ − λ_ref‖ 1.506e-7 <= 2 t / ρ 6.746e-7 (ρ 1.9038e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / coupling g^(01) / coupled, cold, fp32 J/K: unreduced residual 5.866e-8 <= tolerance 6.421e-8: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 0 / coupling g^(01) / coupled, cold, fp32 J/K: ‖λ − λ_ref‖ 2.239e-7 <= 2 t / ρ 6.746e-7 (ρ 1.9038e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / the fp32 product's copy in fp64 against apply_coupled: ‖Δ‖ / ‖y‖ 5.824e-17 <= 1e-12 (fp32 J/K: 2.060e-7): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / g_1, no CI rows / reference: unreduced residual 3.642e-11 <= tolerance 1.000e-10: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / g_1, no CI rows / coupled_carried: unreduced residual 7.485e-7 <= tolerance 1.000e-6: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / g_1, no CI rows / coupled_carried: ‖λ − λ_ref‖ 1.829e-6 <= 2 t / ρ 1.051e-5 (ρ 1.9038e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / g_1, no CI rows / coupled_carried, fp32 J/K: unreduced residual 7.490e-7 <= tolerance 1.000e-6: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / g_1, no CI rows / coupled_carried, fp32 J/K: ‖λ − λ_ref‖ 1.829e-6 <= 2 t / ρ 1.051e-5 (ρ 1.9038e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / coupling g^(01) / reference: unreduced residual 3.390e-12 <= tolerance 6.467e-12: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / coupling g^(01) / coupled_carried: unreduced residual 6.298e-8 <= tolerance 6.467e-8: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / coupling g^(01) / coupled_carried: ‖λ − λ_ref‖ 1.384e-7 <= 2 t / ρ 6.794e-7 (ρ 1.9038e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / coupling g^(01) / coupled_carried, fp32 J/K: unreduced residual 3.338e-8 <= tolerance 6.467e-8: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 1 / coupling g^(01) / coupled_carried, fp32 J/K: ‖λ − λ_ref‖ 1.175e-7 <= 2 t / ρ 6.794e-7 (ρ 1.9038e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / the fp32 product's copy in fp64 against apply_coupled: ‖Δ‖ / ‖y‖ 1.747e-16 <= 1e-12 (fp32 J/K: 2.018e-7): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / g_1, no CI rows / reference: unreduced residual 3.721e-11 <= tolerance 1.000e-10: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / g_1, no CI rows / coupled_carried: unreduced residual 8.032e-7 <= tolerance 1.000e-6: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / g_1, no CI rows / coupled_carried: ‖λ − λ_ref‖ 1.927e-6 <= 2 t / ρ 1.051e-5 (ρ 1.9038e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / g_1, no CI rows / coupled_carried, fp32 J/K: unreduced residual 8.038e-7 <= tolerance 1.000e-6: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / g_1, no CI rows / coupled_carried, fp32 J/K: ‖λ − λ_ref‖ 1.927e-6 <= 2 t / ρ 1.051e-5 (ρ 1.9038e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / coupling g^(01) / reference: unreduced residual 3.277e-12 <= tolerance 6.511e-12: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / coupling g^(01) / coupled_carried: unreduced residual 5.179e-8 <= tolerance 6.511e-8: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / coupling g^(01) / coupled_carried: ‖λ − λ_ref‖ 1.050e-7 <= 2 t / ρ 6.840e-7 (ρ 1.9038e-1): ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / coupling g^(01) / coupled_carried, fp32 J/K: unreduced residual 2.783e-8 <= tolerance 6.511e-8: ok (not gated)
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / k = 2 / coupling g^(01) / coupled_carried, fp32 J/K: ‖λ − λ_ref‖ 9.266e-8 <= 2 t / ρ 6.840e-7 (ρ 1.9038e-1): ok (not gated)
```
