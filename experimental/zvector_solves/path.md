# Points along a step, and λ's transport between them (#4853)

`src/path.rs` and the `path` binary (the README's "Points along a step").
For a converged point's geometry x₀ and its moved one x₁, the points are
x_k = x₀ + k (x₁ − x₀) at k = 0, 1, 2. This continuation at constant
velocity stands in for three consecutive MD steps, since only one real
step of L-RSB exists. Each point's SA-CASSCF is converged through
`fb_steps::run`, and k ≥ 1 is carried from k − 1's orbitals and CI
(`[casscf] start = "input"`). At each point the two physical columns are
solved by the baseline (`BlockTenants::solve`, one call a column). They
are root 1's g_1 with no CI rows, and the coupling's g^(01) at
`nac::tolerance`. Each is checked by the harness's `unreduced`.

**The transport.** `transport(λ, k → k+1)` takes the orbital rows
through the MO overlap U = C_kᵀ S_{k+1} C_{k+1}, as κ' = Uᵀ κ U at the
non-redundant pairs. Root r's CI rows take the sign s_r of
c_r^kᵀ c_r^{k+1} and are then projected off every root at k + 1. The
coupling's column is bilinear in roots 0 and 1, so it also takes
s_0 s_1. The transport is by the MO overlap, not by an AO density,
because the Z-vector's rows are pair rotations in the point's own MO
frame.

**Root signs are not fixed from run to run.** A CASSCF root's overall
sign is not pinned from point to point, or even between two runs of the
same chain. In this run root 0 flipped from k = 1 to k = 2 on all three
systems. In an earlier run of the same binary, decapentaene's root 1
flipped from k = 0 to k = 1. Without the s_0 s_1 factor, the coupling's
carried λ is then −λ, and its distance from the solved λ is 1.98 to 2.00
instead of about 3e-2. That earlier run predates the factor. Its numbers
are not in this file.

## The run

One process on one NVIDIA H100 80GB HBM3 (driver 580.196.11, CUDA 13.0,
preset `cuda`), with the card's lock held for the whole process
(`with_gpu_card cuda`; the card showed VRAM 0 % when the lock was
taken). Each CASSCF was converged with `sync_stages = true`. HIP was not
run, and no tier-4 gate covers `experimental/`. The command, from the
repository root (3 min 52 s wall):

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/zvector_solves/target/release/path \
  --lrsb .temp/nevpt2/rsb/sim/md_step --scratch <dir>'
```

The water x₁ is `examples/water_cs.xyz` with its first hydrogen moved
+0.02 bohr along x. The decapentaene x₁ is
`experimental/step_redundancy/moved.xyz`. L-RSB's x₀ is
`261213/02_energy/out/LRSB_S1_trans.xyz`, the converged run's geometry,
and its x₁ is `md_step/lrsb_md.xyz`. L-RSB's k = 0 also starts from that
run. "Products of H̃" includes the probe column's. In the transport table,
the second ratio is what a carried start leaves to solve. The third is
the same ratio with λ_k taken over untransported, for comparison.
### skew water SA(3)-CAS(4,4)

#### k = 0

CASSCF 8 macro iterations, |g| 8.4e-10, 0.5 s; E [-76.0169004613656, -75.75357556159481, -75.67838285188026]; 131 pairs, 36 determinants a root; H̃'s build 7 J/K passes, 0.01 s

| Column | Tolerance | Products of H̃ | Probe's | Sigmas | J/K passes | Seconds | Harness's residual |
|---|---|---|---|---|---|---|---|
| g_1, no CI rows | 1.00e-10 | 25 | 9 | 861 | 52 | 0.11 | 1.38e-11 |
| coupling g^(01) | 2.63e-11 | 21 | 9 | 716 | 44 | 0.09 | 7.91e-12 |

#### k = 1

CASSCF 4 macro iterations, |g| 5.1e-10, 0.1 s; E [-76.01689922765644, -75.75358319213709, -75.67839538062175]; 131 pairs, 36 determinants a root; H̃'s build 7 J/K passes, 0.00 s

| Column | Tolerance | Products of H̃ | Probe's | Sigmas | J/K passes | Seconds | Harness's residual |
|---|---|---|---|---|---|---|---|
| g_1, no CI rows | 1.00e-10 | 24 | 7 | 870 | 50 | 0.10 | 8.53e-12 |
| coupling g^(01) | 2.63e-11 | 24 | 7 | 837 | 50 | 0.08 | 2.76e-12 |

#### k = 2

CASSCF 4 macro iterations, |g| 4.1e-9, 0.1 s; E [-76.01689548433836, -75.75360605774824, -75.67843291603725]; 131 pairs, 36 determinants a root; H̃'s build 7 J/K passes, 0.00 s

| Column | Tolerance | Products of H̃ | Probe's | Sigmas | J/K passes | Seconds | Harness's residual |
|---|---|---|---|---|---|---|---|
| g_1, no CI rows | 1.00e-10 | 25 | 8 | 906 | 52 | 0.09 | 1.06e-11 |
| coupling g^(01) | 2.63e-11 | 25 | 8 | 877 | 52 | 0.09 | 3.35e-12 |

| From k | Column | ‖T(λ, k → k) − λ‖ / ‖λ‖ | ‖λ_{k+1} − T(λ_k)‖ / ‖λ_{k+1}‖ | ‖λ_{k+1} − λ_k‖ / ‖λ_{k+1}‖ | Roots' overlaps k, k + 1 |
|---|---|---|---|---|---|
| 0 | g_1, no CI rows | 1.58e-14 | 2.778e-3 | 1.767e0 | 0.999982, 0.999985, 0.999972 |
| 0 | coupling g^(01) | 1.09e-14 | 7.279e-3 | 1.387e0 | 0.999982, 0.999985, 0.999972 |
| 1 | g_1, no CI rows | 3.89e-15 | 3.278e-3 | 1.970e0 | -0.999982, 0.999984, 0.999972 |
| 1 | coupling g^(01) | 3.85e-15 | 7.323e-3 | 7.573e-1 | -0.999982, 0.999984, 0.999972 |
| 2 | g_1, no CI rows | 4.63e-15 |  |  |  |
| 2 | coupling g^(01) | 5.43e-15 |  |  |  |

### decapentaene SA(2)-CAS(10,10)

#### k = 0

CASSCF 6 macro iterations, |g| 5.5e-8, 1.6 s; E [-385.7327438748593, -385.56396999108637]; 6829 pairs, 63504 determinants a root; H̃'s build 16 J/K passes, 0.05 s

| Column | Tolerance | Products of H̃ | Probe's | Sigmas | J/K passes | Seconds | Harness's residual |
|---|---|---|---|---|---|---|---|
| g_1, no CI rows | 1.00e-10 | 27 | 10 | 1991 | 56 | 0.88 | 1.33e-11 |
| coupling g^(01) | 1.69e-11 | 28 | 10 | 2020 | 58 | 0.93 | 2.73e-12 |

#### k = 1

CASSCF 4 macro iterations, |g| 4.9e-8, 1.1 s; E [-385.7323868256732, -385.56263044473485]; 6829 pairs, 63504 determinants a root; H̃'s build 16 J/K passes, 0.05 s

| Column | Tolerance | Products of H̃ | Probe's | Sigmas | J/K passes | Seconds | Harness's residual |
|---|---|---|---|---|---|---|---|
| g_1, no CI rows | 1.00e-10 | 28 | 11 | 2076 | 58 | 0.92 | 3.97e-11 |
| coupling g^(01) | 1.70e-11 | 29 | 11 | 2105 | 60 | 0.93 | 6.66e-12 |

#### k = 2

CASSCF 5 macro iterations, |g| 4.0e-9, 1.3 s; E [-385.73169082384334, -385.5610097750482]; 6829 pairs, 63504 determinants a root; H̃'s build 16 J/K passes, 0.05 s

| Column | Tolerance | Products of H̃ | Probe's | Sigmas | J/K passes | Seconds | Harness's residual |
|---|---|---|---|---|---|---|---|
| g_1, no CI rows | 1.00e-10 | 29 | 11 | 2157 | 60 | 0.95 | 1.41e-11 |
| coupling g^(01) | 1.71e-11 | 30 | 11 | 2178 | 62 | 0.96 | 2.32e-12 |

| From k | Column | ‖T(λ, k → k) − λ‖ / ‖λ‖ | ‖λ_{k+1} − T(λ_k)‖ / ‖λ_{k+1}‖ | ‖λ_{k+1} − λ_k‖ / ‖λ_{k+1}‖ | Roots' overlaps k, k + 1 |
|---|---|---|---|---|---|
| 0 | g_1, no CI rows | 1.87e-14 | 2.151e-2 | 1.169e0 | 0.999988, 0.999537 |
| 0 | coupling g^(01) | 1.70e-14 | 2.976e-2 | 1.122e0 | 0.999988, 0.999537 |
| 1 | g_1, no CI rows | 1.03e-14 | 2.063e-2 | 1.345e0 | -0.999988, 0.999562 |
| 1 | coupling g^(01) | 1.14e-14 | 2.815e-2 | 1.386e0 | -0.999988, 0.999562 |
| 2 | g_1, no CI rows | 1.06e-14 |  |  |  |
| 2 | coupling g^(01) | 1.05e-14 |  |  |  |

### L-RSB SA(2)-CAS(12,12), one MD step

#### k = 0

CASSCF 2 macro iterations, |g| 6.6e-9, 6.7 s; E [-984.1609566697545, -984.0967453715454]; 43713 pairs, 853776 determinants a root; H̃'s build 34 J/K passes, 1.27 s

| Column | Tolerance | Products of H̃ | Probe's | Sigmas | J/K passes | Seconds | Harness's residual |
|---|---|---|---|---|---|---|---|
| g_1, no CI rows | 1.00e-10 | 62 | 20 | 4617 | 126 | 21.51 | 3.58e-11 |
| coupling g^(01) | 6.42e-12 | 68 | 20 | 4954 | 138 | 23.39 | 3.65e-12 |

#### k = 1

CASSCF 5 macro iterations, |g| 1.9e-8, 20.3 s; E [-984.15846145017, -984.0937905478722]; 43713 pairs, 853776 determinants a root; H̃'s build 34 J/K passes, 1.27 s

| Column | Tolerance | Products of H̃ | Probe's | Sigmas | J/K passes | Seconds | Harness's residual |
|---|---|---|---|---|---|---|---|
| g_1, no CI rows | 1.00e-10 | 62 | 20 | 4566 | 126 | 21.57 | 3.64e-11 |
| coupling g^(01) | 6.47e-12 | 68 | 20 | 4918 | 138 | 23.47 | 3.41e-12 |

#### k = 2

CASSCF 5 macro iterations, |g| 1.9e-8, 20.3 s; E [-984.15262336567, -984.0875099386989]; 43713 pairs, 853776 determinants a root; H̃'s build 34 J/K passes, 1.28 s

| Column | Tolerance | Products of H̃ | Probe's | Sigmas | J/K passes | Seconds | Harness's residual |
|---|---|---|---|---|---|---|---|
| g_1, no CI rows | 1.00e-10 | 62 | 20 | 4585 | 126 | 21.92 | 3.72e-11 |
| coupling g^(01) | 6.51e-12 | 68 | 20 | 4927 | 138 | 23.86 | 3.42e-12 |

| From k | Column | ‖T(λ, k → k) − λ‖ / ‖λ‖ | ‖λ_{k+1} − T(λ_k)‖ / ‖λ_{k+1}‖ | ‖λ_{k+1} − λ_k‖ / ‖λ_{k+1}‖ | Roots' overlaps k, k + 1 |
|---|---|---|---|---|---|
| 0 | g_1, no CI rows | 2.16e-14 | 3.781e-2 | 1.029e0 | 0.999963, 0.999932 |
| 0 | coupling g^(01) | 1.51e-14 | 2.923e-2 | 7.348e-1 | 0.999963, 0.999932 |
| 1 | g_1, no CI rows | 2.33e-14 | 3.773e-2 | 1.138e0 | -0.999963, 0.999929 |
| 1 | coupling g^(01) | 2.37e-14 | 2.908e-2 | 1.792e0 | -0.999963, 0.999929 |
| 2 | g_1, no CI rows | 2.40e-14 |  |  |  |
| 2 | coupling g^(01) | 1.95e-14 |  |  |  |


## Acceptance

All 36 `acceptance:` lines are `ok`. The 24 for water and decapentaene are gated. The 12 for L-RSB are printed but not gated. These are the gated ones:

```text
acceptance: skew water SA(3)-CAS(4,4) / k = 0 / g_1, no CI rows: unreduced residual 1.384e-11 <= tolerance 1.000e-10: ok
acceptance: skew water SA(3)-CAS(4,4) / k = 0 / coupling g^(01): unreduced residual 7.906e-12 <= tolerance 2.633e-11: ok
acceptance: skew water SA(3)-CAS(4,4) / k = 1 / g_1, no CI rows: unreduced residual 8.533e-12 <= tolerance 1.000e-10: ok
acceptance: skew water SA(3)-CAS(4,4) / k = 1 / coupling g^(01): unreduced residual 2.765e-12 <= tolerance 2.633e-11: ok
acceptance: skew water SA(3)-CAS(4,4) / k = 2 / g_1, no CI rows: unreduced residual 1.057e-11 <= tolerance 1.000e-10: ok
acceptance: skew water SA(3)-CAS(4,4) / k = 2 / coupling g^(01): unreduced residual 3.352e-12 <= tolerance 2.633e-11: ok
acceptance: skew water SA(3)-CAS(4,4) / k = 0 / g_1, no CI rows: ‖transport(λ, k → k) − λ‖ / ‖λ‖ 1.584e-14 <= 1e-12: ok
acceptance: skew water SA(3)-CAS(4,4) / k = 0 / coupling g^(01): ‖transport(λ, k → k) − λ‖ / ‖λ‖ 1.092e-14 <= 1e-12: ok
acceptance: skew water SA(3)-CAS(4,4) / k = 1 / g_1, no CI rows: ‖transport(λ, k → k) − λ‖ / ‖λ‖ 3.892e-15 <= 1e-12: ok
acceptance: skew water SA(3)-CAS(4,4) / k = 1 / coupling g^(01): ‖transport(λ, k → k) − λ‖ / ‖λ‖ 3.846e-15 <= 1e-12: ok
acceptance: skew water SA(3)-CAS(4,4) / k = 2 / g_1, no CI rows: ‖transport(λ, k → k) − λ‖ / ‖λ‖ 4.628e-15 <= 1e-12: ok
acceptance: skew water SA(3)-CAS(4,4) / k = 2 / coupling g^(01): ‖transport(λ, k → k) − λ‖ / ‖λ‖ 5.427e-15 <= 1e-12: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / g_1, no CI rows: unreduced residual 1.335e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / coupling g^(01): unreduced residual 2.732e-12 <= tolerance 1.688e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / g_1, no CI rows: unreduced residual 3.975e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / coupling g^(01): unreduced residual 6.658e-12 <= tolerance 1.698e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / g_1, no CI rows: unreduced residual 1.413e-11 <= tolerance 1.000e-10: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / coupling g^(01): unreduced residual 2.325e-12 <= tolerance 1.707e-11: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / g_1, no CI rows: ‖transport(λ, k → k) − λ‖ / ‖λ‖ 1.874e-14 <= 1e-12: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 0 / coupling g^(01): ‖transport(λ, k → k) − λ‖ / ‖λ‖ 1.702e-14 <= 1e-12: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / g_1, no CI rows: ‖transport(λ, k → k) − λ‖ / ‖λ‖ 1.029e-14 <= 1e-12: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 1 / coupling g^(01): ‖transport(λ, k → k) − λ‖ / ‖λ‖ 1.139e-14 <= 1e-12: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / g_1, no CI rows: ‖transport(λ, k → k) − λ‖ / ‖λ‖ 1.059e-14 <= 1e-12: ok
acceptance: decapentaene SA(2)-CAS(10,10) / k = 2 / coupling g^(01): ‖transport(λ, k → k) − λ‖ / ‖λ‖ 1.052e-14 <= 1e-12: ok
```

## What it says

- **A carried start leaves a few percent to solve.** The distance
  ‖λ_{k+1} − T(λ_k)‖ / ‖λ_{k+1}‖ is 2.8e-3 to 7.3e-3 on water, 2.1e-2 to
  3.0e-2 on decapentaene, and 2.9e-2 to 3.8e-2 on L-RSB. Each is about
  the same for both steps of a chain. Untransported, λ_k is 0.7 to 2.0
  away: the canonical orbitals' frame moves between points, mostly by
  sign and by rotations among near-degenerate orbitals. The transport is
  what makes a carried λ usable. A PCG started from T(λ_k) at relative
  error ε saves about log(ε) / log(tolerance) of its iterations, by the
  convergence rate alone, before the probe and the CI response are
  counted. That makes about 15 to 20 % at ε ≈ 3e-2 and a 1e-10
  tolerance. #4858 and #4859 measure it.
- **The baseline's counts are steady along the step.** On L-RSB, 62 and
  68 products of H̃, 126 and 138 J/K passes, and 21.5 to 23.9 s a column
  at every k. The carried CASSCF takes 5 macro iterations (20.3 s) at
  k = 1 and at k = 2. At k = 0, started from the converged run at its
  own geometry, it takes 2 (6.7 s).
- **The identity.** ‖T(λ, k → k) − λ‖ / ‖λ‖ is at most 2.4e-14 at every
  point, against the 1e-12 bar.
