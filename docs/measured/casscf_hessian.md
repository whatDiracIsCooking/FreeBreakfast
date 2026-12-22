# The CASSCF Hessian: what was measured

The measurements of the CASSCF Hessian, append-only and not spec
([`documentation.md`](../documentation.md), "What a comment and a page
hold"). Each entry is as [`casscf_hessian.md`](../casscf_hessian.md) carried it on
2026-12-22 at daffb47fd, its card, commit and its run's date named in
it where the page named them.

## What a run measured

All-trans decapentaene, C₁₀H₁₂ (22 atoms, the idealized planar geometry
of [`casscf_gradient.md`](casscf_gradient.md), "What a run measured"), in
cc-pVDZ / cc-pVDZ-JKFIT (200 AOs, 976 aux functions), CAS(6,6) over
canonical orbitals 33–37 and 42, `conv_tol_grad` 1e-8. The cases are one
root, and root 1 of two roots at equal weights, at (0.7, 0.3) and at
`dynamic_weights_beta` 3 (converged weights 0.587, 0.413). Each column is
one run of the release binary on the RTX 3080 (sm_86, 10 GB, CUDA, driver
580.126.20), at commit a630bc54, on 2026-12-10, with the card's lock held
for the set and no other process on the card before or after each run.
`[resources]` and `[eri]` are the defaults (`devices = [0]`, `mem_per_gpu`
unset) and `sync_stages = true`. The times are not held to a bar.

Times are each step's `run` from `timing.json`, out of execute mode.
Counts are the steps' own lines and the scopes' counts: a J/K pass is a
`contract` scope, and a walk is `derivative`'s `walk` scope. The host's
load average was 70 to 81 through the set, from other work on the box,
so host-side times are inflated; the passes on the card are not.

| | One root | Two roots, equal, root 1 | (0.7, 0.3), root 1 | β = 3, root 1 |
|---|---|---|---|---|
| Execute mode; its gradient's; the ratio | 313.5 s; 8.73 s; 36× | 658.3 s; 28.44 s; 23× | 668.4 s; 28.27 s; 24× | 673.9 s; 33.13 s; 20× |
| `casscf`; `casscf_response` | 7.6 s; — | 23.3 s; 3.3 s | 24.1 s; 3.3 s | 26.5 s; 5.8 s |
| `casscf_df_hessian` | 28.3 s, 9 % | 191.4 s, 29 % | 193.8 s, 29 % | 189.7 s, 28 % |
| its derivative: runs of atoms; walks, J/K passes; time | 1 of 22; 4, 66; 18.7 s | 22 of 1; 176, 132; 58.0 s | 22 of 1; 176, 132; 59.8 s | 22 of 1; 176, 132; 60.7 s |
| its explicit pass, passes; cross terms | 2.3 s, 1; 3.9 s | 4.5 s, 2; 10.9 s | 4.5 s, 2; 10.0 s | 4.5 s, 2; 9.0 s |
| its `explicit` scope whole, the rotation's walks and J/K passes in it at a state average | 7.4 s | 133.2 s: 440, 134 | 133.8 s: 440, 134 | 128.7 s: 440, 134 |
| `casscf_hessian_response` | 276.2 s, 88 % | 439.0 s, 67 % | 446.0 s, 67 % | 450.6 s, 67 % |
| its CP columns, products, J/K passes; the solve | 69, 1729, 3059; 276.0 s | 66, 1815, 4110; 373.5 s | 66, 1738, 4098; 379.7 s | 66, 1765, 4106; 378.3 s |
| With H̃'s products a J/K pass a block and H's diagonal a pass a run of core orbitals (#3134; commit 2476d97a against it, the same day on the same card, load under 8): execute mode; the solve's J/K passes; `casscf_hessian_response` | 248.2 s → 199.1 s; 3060 → 102; 222.0 s → 172.9 s | not rerun | not rerun | not rerun |
| With each of H̃'s densities at its own rank, D₃ against C_core and D₄ against C_act in two passes (#3594; commit ff505884 against it, the same day on the same card): execute mode; the solve's J/K passes; their half-transforms, K; `casscf_hessian_response` | 198.5 s → 145.1 s; 102 → 192; 90.5 s → 68.7 s, 67.4 s → 34.8 s; 172.6 s → 119.2 s | not rerun | not rerun | not rerun |
| its largest unreduced residual; the probe's ρ | 2.4e-10; 0.215 | 6.1e-11; 0.155 | 6.3e-11; 0.234 | 7.4e-11; 0.224 |
| root I's parameter Hessian, its J/K passes; T(·, ·, z); L_xλ | —; —; — | 5.9 s, 100; 19.3 s; 40.1 s | 6.3 s, 100; 20.4 s; 39.4 s | 12.2 s, 202; 19.6 s; 40.3 s |
| `casscf_hessian` | 0.22 s | 0.16 s | 0.19 s | 0.13 s |
| Step scratch on gpu0, device: `casscf_df_hessian`, packed | 2.81 GiB | 3.41 GiB | 3.41 GiB | 3.41 GiB |
| The budget's device charge, `total`; the process's peak | 4.08 GiB; 5664 MiB | 4.69 GiB; 6286 MiB | 4.69 GiB; 6286 MiB | 4.69 GiB; 6286 MiB |

The gradients' runs are the same configs with `[gradient]` in place of
`[hessian]`. Their `casscf` is the same loop. Their `casscf_response`
took 3.1, 2.8 and 6.3 s and their `casscf_df_gradient` 0.45, 0.91,
1.10 and 1.16 s. Device bytes are the process's `used_memory` from
`nvidia-smi`, sampled every 100 ms. As in the gradient, what the peak
holds past the charge (1.6 GiB) is the context, the handles and the
derivative kernels' stack, which [`memory.md`](../memory.md), "Caps and
margins", leaves to the device margin.

Where the time goes:

- **The CP solve.** It is the Hessian, 88 % of one root's and two thirds
  of a state average's. It makes one J/K pass a column a product, at
  84 ms each: 3059 to 4110 passes for 1729 to 1815 products, the block
  product of `fb_mcscf::hessian::Hessian::block` (#3096) uncalled. With
  it (#3134) one root's 69 columns take one pass a block product, 102
  passes in all, but a pass of 138 densities costs 1.6 s: each column's
  own half-transform and exchange contraction stay, and only C_occ's
  half-transform is shared, so the response falls by a fifth, not by the
  passes' thirtyfold. With each density at its own rank (#3594, "Steps")
  the passes' flops halve; K's time halves with them, but the
  half-transforms fall by a quarter, the D₄ pass's six-column gemms
  running well under the card's rate, so the response falls by 31 %.
  One root's 69 columns are the 66 coordinates and the field's three
  (#3442). Its largest unreduced residual, 2.4e-10, is past the
  response tolerance's 1e-10 (#3511).
- **The derivative walk.** At a state average it takes runs of one atom,
  where one root takes all 22 in one. That is the width whose scratch
  fits `[eri] mem_per_gpu` (#3452). Since #3478 `sa_terms`' `3 s n_aux
  n_mo²` is held in `casscf_hessian_response` alone, which cut the plan's
  device total from 5.04e9 to 4.10e9 bytes. Since #3595 the connection
  holds R and R′ a chunk of the aux functions at a time, not every
  coordinate's (1.57e9 bytes of them), so `casscf_df_hessian`'s scratch
  at a run of one atom is 1.20e9 bytes, under `[eri] mem_per_gpu`, and
  L_xλ takes a run of its own, so B^x (`3 own n_aux n_mo²`, 974 MB an
  atom) no longer sets the derivative's. The run is two atoms, the plan's
  total 3.52e9: `casscf_hessian_response` at one CP column is 2.09e9
  bytes at a run of one and 2.16e9 at three, past the limit.
- **The `explicit` scope** of a state average's root (z_c's walks, the
  rotated pass and the connection) was 129 to 134 s, 60 s of it in
  scopes. Since #3510 every piece of a derivative run, of the rotated
  F^\[x\] and of the rotated explicit pass is a scope of its own, and
  the step's scopes hold all but 5.7 s of its 125.3 s (95 %; 4.4 s of
  the rest is the explicit pass's `launches`, whose only child is the
  host's `cells`). One run of (0.7, 0.3), root 1, at runs of two atoms,
  on the same card at commit 06282517 with this change, `sync_stages`:
  `derivative` 36.6 s and `explicit` 88.6 s, the latter z_c 36.5 s
  (the derivative run's pieces again, at the two signs), the
  connection 2.5 s and z_o 49.6 s (the rotated F^\[x\] 26.5 s, the
  rotated connection 5.0 s, the rotated explicit pass 18.2 s, of it the
  r-gauge walk 5.8 s). What was unscoped is, largest first: the
  fitted derivative transform, `b derivative`, 12.0 s in each of
  `derivative` and z_c and 10.6 s in the rotated F^\[x\] (34.7 s, 28 %
  of the step), whose walk has no scope of its own in the manager; the
  host's assembly a coordinate, 5.4 s in each run's set (10.8 s,
  9 %); and the r-gauge walk, 5.8 s. Neither the stacked
  `jk_derivative` (#3376) nor the wider run (#3478) touches the first
  two: the transform is per coordinate, and the assembly is host loops
  a coordinate. The transform over (C, C_act) a run also repeats at
  every run of the same point, 63 ms each, about 4 s in all.
- **The third derivative.** T(·, ·, z) is 20 s and L_xλ 40 s at every
  state average. Dynamic weights cost a second one-hot parameter Hessian
  (12 s against 6 s) and nothing else past the fixed weights' run.
- **The ratio to the gradient** is 36 at one root and 20 to 24 at a state
  average, whose gradient carries its CASSCF's 28 to 31 macro iterations.

## The fitted derivative transform, split by its stages

2026-12-22, one RTX A6000 (sm_86, 48 GB, CUDA, driver 580.196.11) under
its lock, the release binary at e8722f7d5 and at e8722f7d5 with the
stages and the narrower block first (#4507), one run each. All-trans
decapentaene (`tests/data/decapentaene.xyz`) in cc-pVDZ / cc-pVDZ-JKFIT,
CAS(6,6) over `active = [33, 34, 35, 36, 37, 42]`, two roots at
(0.7, 0.3), root 1's Hessian, `conv_tol_grad` 1e-8, `[resources]` and
`[eri]` the defaults; the derivative in runs of two of the 22 atoms.

`EriManager::transform_derivative`'s stages under `sync_stages`, summed
over its 55 calls in `df_hessian` (`derivative`, z_c and the rotated
F^\[x\]); the left block is C (200 orbitals), the right C_act (6):

| Stage | C_act second | C_act first |
|---|---|---|
| `X`: the cells' launches, 1452 | 19.61 s | 19.41 s |
| `W`: their gemms | 8.38 s | 4.27 s |
| `fit`: C_leftᵀ B_Q C_right, once a call | 3.43 s | 0.82 s |
| `solve`, `metric`, `carry` | 1.54 s | 1.54 s |
| `b derivative` whole | 34.31 s | 27.36 s |
| `df_hessian` | 129.04 s | 122.00 s |

The stages' own syncs cost about 6 s of `df_hessian` under
`sync_stages`. Without it, the case before and after:

| | e8722f7d5 | with the change |
|---|---|---|
| Execute mode | 265.67 s | 257.85 s |
| `df_hessian` | 118.84 s | 112.57 s |
| its `derivative`; z_c; z_o | 35.71 s; 35.58 s; 45.19 s | 33.48 s; 33.48 s; 43.23 s |

`X`, 57 % of the transform before and 71 % after, is the same
`(∇m n|P)` walk the run's derivative J/K makes over the same aux blocks
and rows (`jk derivative`'s `walk`, 7.0 s a set of 22 runs), built a
second time.

## The fitted derivative transform on the derivative J/K's walk

2026-12-22, one RTX A6000 (sm_86, 48 GB, CUDA, driver 580.196.11) under
its lock, the release binary at e5e7e6e09 and at e5e7e6e09 with
`EriManager::jk_derivative_and_transform` in `derivative::Tenants::run`,
one run each, `sync_stages` on. The case is the last entry's:
decapentaene CAS(6,6), two roots at (0.7, 0.3), root 1's Hessian,
cc-pVDZ / cc-pVDZ-JKFIT, runs of two of the 22 atoms. Each run of the
derivative and of z_c now builds each aux block's X once, for the
active density's derivative J/K and the fitted derivative over
(C, C_act) together; the rotated F^\[x\] of z_o still calls the two
apart.

| | before | after |
|---|---|---|
| `b derivative`'s `X`, the transform's own walk | 19.32 s (1452 closings, 55 calls) | 6.42 s (484, the rotated F^\[x\]'s 11 calls) |
| `X` of the shared walk, in `jk derivative`'s `walk` | — | 15.40 s (778) |
| `jk derivative` | 22.74 s | 26.79 s (the transform's `W`, fit, metric, solve and carry in it) |
| `b derivative` | 27.23 s | 9.07 s |
| `derivative`; z_c; z_o | 35.14 s; 35.31 s; 47.72 s | 28.53 s; 28.70 s; 47.73 s |
| `df_hessian` | 120.54 s | 107.30 s (−11 %) |
| Execute mode | 269.21 s | 255.08 s |

Each of the two sets of runs saves about 6.6 s. The ERI buffer's least
is unchanged: the transform's fit takes the run's regions past the
derivative J/K's D, d and c before its own tenants are carved there,
and W reads X where it lies, so the shared call's least is the
derivative J/K's at two factors, 176 991 744 bytes here, the larger of
the two calls' apart (the transform's alone is 112 042 104); holding
every aux block's X for a second reader would be 937 MB a run. The
Hessian is the same: 60 frequencies, −269.89 to 3620.07 cm⁻¹,
asymmetry 2.17e-11 before and 2.10e-11 after.

## The derivative's assembly on the device

2026-12-22, one RTX A6000 (sm_86, 48 GB, CUDA, driver 580.196.11) under
its lock, card 0 of the box, the release binary at 078b93b6a and at
078b93b6a with the assembly's τ terms on gpu0, one run each. The case
is the entry above's: all-trans decapentaene
(`tests/data/decapentaene.xyz`) in cc-pVDZ / cc-pVDZ-JKFIT, CAS(6,6) over
`active = [33, 34, 35, 36, 37, 42]`, two roots at (0.7, 0.3), root 1's
Hessian, `conv_tol_grad` 1e-8, `sync_stages`, `[resources]` and `[eri]`
the defaults; the derivative in runs of two of the 22 atoms.

`Tenants::run`'s `assembly`, 154 closings in each of `derivative` and
z_c (22 a run, 132 a coordinate). Before, it was host loops a
coordinate: the one-index transforms of F^I, F^A and h, Ã's
`Σ (pa|vw) R1 + 2 Σ (pu|aw) R2` over ppaa and papa, and (tu|vw)~'s τ
terms. After, those are gemms and strided-batched gemms on gpu0, and
the host sums the read stacks and symmetrizes (tu|vw)~:

| | host loops | on gpu0 |
|---|---|---|
| `assembly` in `derivative` | 9.655 s | 0.219 s |
| `assembly` in z_c | 9.906 s | 0.219 s |
| `reads` in each | 0.046 s | 0.015 s |
| `derivative`; z_c | 28.11 s; 28.49 s | 18.61 s; 18.63 s |
| `df_hessian` | 108.08 s | 88.25 s (−18 %) |
| Execute mode | 255.21 s | 235.75 s |

The reads no longer bring ppaa and papa (`n_mo² n_act²` each) to the
host a run. The Hessians of the two runs agree to 9.8e-10 in an element
(the largest 1.65), the frequencies the same 60, −269.89 to
3620.07 cm⁻¹. The rotated F^\[x\]'s own `assembly` in z_o, whose
`F^[x] Kᵀ` is still a host loop, took 0.51 s over 11 closings.

The same case on the RTX 3080 (sm_86, 10 GB, CUDA, driver 580.126.20)
under its lock, no other process on the card, the release binary at
3e12950c7 and at 3e12950c7 with this change, one run each, the
derivative again in runs of two atoms:

| | host loops | on gpu0 |
|---|---|---|
| `assembly` in `derivative` | 5.012 s | 0.260 s |
| `assembly` in z_c | 5.398 s | 0.260 s |
| `reads` in each | 0.062 s | 0.018 s |
| `derivative`; z_c | 25.42 s; 26.59 s | 20.03 s; 20.02 s |
| `df_hessian` | 102.77 s | 91.05 s (−11 %) |
| Execute mode | 268.60 s | 255.98 s |

The Hessians agree to 5.3e-10 in an element (the largest 1.65), the
frequencies the same 60, −269.89 to 3620.07 cm⁻¹. The 3080's host loops
took about half the A6000 box's, so the change saves less here.

## The state average's derivative in wider runs

2026-12-22, the RTX 3080 (sm_86, 10 GB, CUDA), the release binary before
and after #4484 (PR #4763), one run each. The case is decapentaene
CAS(6,6), two roots at (0.7, 0.3), root 1's Hessian, cc-pVDZ /
cc-pVDZ-JKFIT. The state average's derivative run, two of the 22 atoms
in "The derivative walk" above, is nine after it.

| | before | after |
|---|---|---|
| Derivative run | 2 of 22 atoms | 9 of 22 atoms |
| `df_hessian` | 104.5 s | 81.7 s |
| `casscf_hessian_response` | 148.5 s | 142.8 s |
| Execute mode | 272.3 s | 243.9 s |

## The caller's B in the shared walk, and z_o's on it

2026-12-22, the RTX 3080 (sm_86, 10 GB, CUDA, driver 580.126.20) under
its lock, no other process on the card, the release binary at b5c4f3d60
and at b5c4f3d60 with this change, one run each, `sync_stages` on. The
case is the last entry's, in runs of nine atoms. After the change,
`EriManager::jk_derivative_and_transform` takes the caller's B over
(C, C_act), so its `b fit` is a copy and one trsm on gpu0, not a pass
over B's rows on every GPU. The rotated F^\[x\] of z_o takes its walk
over (C, C_act) onto the active density's derivative J/K, so only its
walk over (C, C̃_act) is a transform of its own.

| | before | after |
|---|---|---|
| `b fit` in `derivative`; in z_c (6 closings each) | 0.084 s; 0.083 s | 0.023 s; 0.023 s |
| `b` in `derivative`; z_c; z_o's rotated F^\[x\] | 0.360 s; 0.361 s; 0.363 s | 0.369 s; 0.368 s; 0.398 s |
| z_o's `b derivative`'s `X` | 2.447 s (132 closings) | 1.184 s (66) |
| z_o's `b derivative`; its `jk derivative` | 4.775 s; 3.409 s | 2.301 s; 4.358 s (the transform's `X`, 0.835 s, and `W` in it) |
| z_o's rotated F^\[x\] | 15.52 s | 14.14 s |
| `df_hessian` | 70.73 s | 70.08 s |
| Execute mode | 232.24 s | 232.70 s |

The Hessians agree to 1.7e-9 in an element (the largest 1.65), the
frequencies the same 60, −269.89 to 3620.07 cm⁻¹. At runs of nine atoms
the shared walk's fit was already 6 closings a set of runs, so dropping
it saves 0.12 s. The larger repeat left is
`EriManager::transform_derivative`'s own `fit` over (C, C) in
`casscf_hessian_response`'s `lxl`, 4.26 s over 22 closings.
