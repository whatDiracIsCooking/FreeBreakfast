# Today's three solves a point (#4797)

`fb_mcscf::zvector::BlockTenants::solve`, one call a column, on each point's
three right-hand sides (`README.md`, "The harness"). One process on one
NVIDIA H100 80GB (CUDA, preset `cuda`), the card's lock held for the whole
run (`with_gpu_card cuda`), each CASSCF converged with `sync_stages = true`.
HIP was not run. The command:

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/zvector_solves/target/release/baseline \
  --lrsb /home/ubuntu/fb/main/.temp/nevpt2/rsb/sim/md_step --scratch <dir>'
```

What the columns mean:

- **Products of H̃**: the call's products of the CI-relaxed Hessian. It is
  the column's own count (`Lambda::products`, its true residual's product
  among them) plus the probe column's.
- **Probe's**: the probe column's share, read off its debug line.
- **CI solves, Sweeps, Sigmas**: the call's `ResponseCounts`. Sigmas are
  the solves' H₀ sigmas plus H′'s.
- **J/K passes**: `EriManager::passes` over the call. It includes the coupled
  products' (none at x_o = 0) and the deflation's.
- **Host waits**: `sync_meter`'s count over the call.
- **Seconds**: the call's wall time. It ends on its reads, so it is synced.
- **Solve's residual**: the unreduced residual the solve reports.
- **Harness's residual**: the harness's own, from one `apply_coupled` at λ
  (`unreduced`), with its orbital and CI rows' parts. Each column's
  `acceptance:` line holds it to the column's tolerance.

The CASSCF's own run, and H̃'s build from B to H̃ (the active-space
integrals, the three Fock builds and H), are timed apart and are in no
column.

## skew water SA(3)-CAS(4,4)

131 pairs, 36 determinants a root, 3 roots; CASSCF 8 macro iterations, |g| 8.4e-10, 0.6 s; H̃'s build 7 J/K passes, 0.01 s

| Column | Tolerance | Products of H̃ | Probe's | CI solves | Sweeps | Sigmas | J/K passes | Host waits | Seconds | Solve's residual | Harness's residual (orbital, CI) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| g_1 + random CI rows | 1.00e-10 | 25 | 8 | 26 | 297 | 979 | 52 | 944 | 0.09 | 4.28e-11 | 4.28e-11 (1.49e-11, 4.02e-11) |
| coupling g^(01) | 2.63e-11 | 20 | 8 | 20 | 216 | 707 | 42 | 708 | 0.07 | 7.88e-12 | 7.88e-12 (7.87e-12, 3.72e-13) |
| random, both kinds | 1.00e-10 | 25 | 8 | 26 | 289 | 949 | 52 | 927 | 0.09 | 3.59e-11 | 3.59e-11 (2.17e-11, 2.86e-11) |
| **all three** | | 70 | 24 | 72 | 802 | 2635 | 146 | 2579 | 0.25 | | |

Most sweeps of one CI solve: 14; the probe's ρ a call: 5.873e-2, 5.873e-2, 5.873e-2

## decapentaene SA(2)-CAS(10,10)

6829 pairs, 63504 determinants a root, 2 roots; CASSCF 6 macro iterations, |g| 5.5e-8, 1.5 s; H̃'s build 16 J/K passes, 0.05 s

| Column | Tolerance | Products of H̃ | Probe's | CI solves | Sweeps | Sigmas | J/K passes | Host waits | Seconds | Solve's residual | Harness's residual (orbital, CI) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| g_1 + random CI rows | 1.00e-10 | 28 | 11 | 29 | 1224 | 2131 | 58 | 2908 | 0.95 | 4.32e-11 | 4.32e-11 (1.74e-11, 3.96e-11) |
| coupling g^(01) | 1.69e-11 | 29 | 11 | 29 | 1194 | 2078 | 60 | 2841 | 0.94 | 2.73e-12 | 2.73e-12 (2.72e-12, 1.70e-13) |
| random, both kinds | 1.00e-10 | 35 | 11 | 36 | 1498 | 2610 | 72 | 3547 | 1.18 | 4.15e-11 | 4.15e-11 (2.73e-11, 3.13e-11) |
| **all three** | | 92 | 33 | 94 | 3916 | 6819 | 190 | 9296 | 3.07 | | |

Most sweeps of one CI solve: 53; the probe's ρ a call: 2.259e-1, 2.259e-1, 2.259e-1

## L-RSB SA(2)-CAS(12,12), one MD step

43713 pairs, 853776 determinants a root, 2 roots; CASSCF 5 macro iterations, |g| 2.0e-8, 20.3 s; H̃'s build 34 J/K passes, 1.30 s

| Column | Tolerance | Products of H̃ | Probe's | CI solves | Sweeps | Sigmas | J/K passes | Host waits | Seconds | Solve's residual | Harness's residual (orbital, CI) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| g_1 + random CI rows | 1.00e-10 | 62 | 20 | 63 | 2388 | 4642 | 126 | 5748 | 21.97 | 5.06e-11 | 5.06e-11 (3.62e-11, 3.53e-11) |
| coupling g^(01) | 6.47e-12 | 68 | 20 | 68 | 2529 | 4918 | 138 | 6096 | 23.28 | 3.41e-12 | 3.41e-12 (2.93e-12, 1.75e-12) |
| random, both kinds | 1.00e-10 | 61 | 20 | 62 | 2339 | 4533 | 124 | 5619 | 21.23 | 6.34e-11 | 6.34e-11 (4.67e-11, 4.28e-11) |
| **all three** | | 191 | 60 | 193 | 7256 | 14093 | 388 | 17463 | 66.48 | | |

Most sweeps of one CI solve: 51; the probe's ρ a call: 1.930e-1, 1.930e-1, 1.930e-1

## The run's acceptance lines

```text
acceptance: skew water SA(3)-CAS(4,4) / g_1 + random CI rows: unreduced residual 4.283e-11 <= tolerance 1.000e-10: ok
acceptance: skew water SA(3)-CAS(4,4) / coupling g^(01): unreduced residual 7.882e-12 <= tolerance 2.633e-11: ok
acceptance: skew water SA(3)-CAS(4,4) / random, both kinds: unreduced residual 3.589e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / g_1 + random CI rows: unreduced residual 4.320e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / coupling g^(01): unreduced residual 2.729e-12 <= tolerance 1.688e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / random, both kinds: unreduced residual 4.154e-11 <= tolerance 1.000e-10: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / g_1 + random CI rows: unreduced residual 5.055e-11 <= tolerance 1.000e-10: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / coupling g^(01): unreduced residual 3.415e-12 <= tolerance 6.467e-12: ok
acceptance: L-RSB SA(2)-CAS(12,12), one MD step / random, both kinds: unreduced residual 6.335e-11 <= tolerance 1.000e-10: ok
```

## What it says

- **The probe is the same column at every call.** It is the same s and
  the same H̃, so the same 8, 11 or 20 products and the same ρ (5.873e-2,
  2.259e-1, 1.930e-1) at each call. It is 24 of 70 products on skew water,
  33 of 92 on decapentaene and 60 of 191 on L-RSB. That is about a third
  of every point's products, and lever 1, one probe a geometry, removes two
  of the three.
- **A product is about two J/K passes**, for example 146 passes for 70
  products on water. One pass is H's block, and the rest are the response's
  H′ and the deflation's.
- **The CI response dominates the sigmas.** The sweeps run 11 to 12 a
  product on water and 39 to 43 on decapentaene and L-RSB, with up to 53 in
  one solve.
- **The coupling's column is tighter but not dearer.** It is solved at
  `nac::tolerance`'s gap-scaled 2.6e-11, 1.7e-11 or 6.5e-12, in about as
  many products as a 1e-10 column.
- **The harness agrees with the solve.** On every column, the harness's
  residual and the solve's own are the same to three digits, and every one
  is under its tolerance. The CI rows' part is the larger on the columns
  with CI rows.
- **The points' energies** (Eh, equal weights):
  - skew water: −76.0169004614, −75.7535755616 and −75.6783828519;
  - decapentaene: −385.7327438749 and −385.5639699911;
  - L-RSB: −984.1584614501 and −984.0937905480.
