# DF-RHF cubic force constants: what was measured

The measurements of [`cubic.md`](../cubic.md)'s kernels and steps,
append-only and not spec ([`documentation.md`](../documentation.md),
"What a comment and a page hold"). Each entry is as the page carried it
on 2026-12-22 at 45ead1b38, its card and its run's date named in it.

## The kernels

Read off the built
`libfb_integrals_kernels.so` (`cuobjdump --dump-resource-usage`, sm_86),
the compile times the watchdog's, each class alone and cold under nvcc
(#2803, `devtools/kernel-compile-watchdog.sh`). gfx1200's scratch is each
kernel's `.private_segment_fixed_size` in the code objects of the HIP
library built at FelizJueves e30e921 from these sources (#2808,
`llvm-readelf --notes` over its `.hip_fatbin`'s gfx1200 bundles), its
static shared memory the same as sm_86's at every class:

| Class | Form | sm_86 stack | × 104,448 | gfx1200 scratch | Static shared | Compile CUDA |
|---|---|---|---|---|---|---|
| `⟨0,0,0⟩` | per-item | 3,360 B | 0.35 GB | 1,584 B | 0 | 1.5 s |
| `⟨2,2,4⟩` | per-item | 16,336 B | 1.71 GB | 13,248 B | 0 | 2.4 s |
| `⟨3,3,4⟩` | per-item | 27,376 B | 2.86 GB | 20,672 B | 0 | 2.9 s |
| `⟨3,3,6⟩` | per-item | 31,488 B | 3.29 GB | 23,424 B | 0 | 3.4 s |
| `⟨3,3,8⟩` | per-item | 34,848 B | 3.64 GB | 27,456 B | 0 | 4.4 s |
| `⟨3,4,7⟩` | per-item | 39,008 B | 4.07 GB | 30,624 B | 0 | 5.1 s |
| `⟨3,4,8⟩` | spanning | 15,824 B | 1.65 GB | 10,208 B | 41,440 B | 9.2 s |
| `⟨4,4,7⟩` | spanning | 16,432 B | 1.72 GB | 10,736 B | 45,856 B | 9.2 s |
| `⟨4,4,8⟩` | spanning | 18,560 B | 1.94 GB | 11,856 B | 36,928 B | 11.7 s |

gfx1200's largest is `⟨3,4,7⟩`'s 30,624 B too, of the 135 classes.

The probe (#2795) measured the 165-component form at the pin a753615:
each class compiled alone, cold, the stack read off the device-linked
object (calibrated on `ssd2eri3⟨3,3,6⟩`'s 5,104 B), gfx1200's scratch off
the code object, and two launches timed on the RTX 3080 against
`ssd2eri3` over the same cells.

| Class | sm_86 stack | × 104,448 | sm_86 spills (st / ld) | gfx1200 scratch | Compile CUDA / HIP |
|---|---|---|---|---|---|
| `⟨0,0,0⟩` | 4,240 B | 0.44 GB | 40 / 40 B | 2,464 B | 1.1 / 2.4 s |
| `⟨1,1,2⟩` | 9,376 B | 0.98 GB | 1,668 / 1,720 B | 7,520 B | 1.5 / 3.7 s |
| `⟨2,2,4⟩` | 17,200 B | 1.80 GB | 3,932 / 4,548 B | 14,128 B | 2.0 / 3.8 s |
| `⟨2,3,6⟩` | 26,080 B | 2.72 GB | 9,976 / 12,464 B | 20,320 B | 2.7 / 5.4 s |
| `⟨3,3,4⟩` | 28,240 B | 2.95 GB | 10,488 / 12,856 B | 21,552 B | 2.5 / 5.1 s |
| `⟨3,3,6⟩` | 30,880 B | 3.23 GB | 11,820 / 14,388 B | 24,304 B | 3.1 / 6.9 s |

| Class | Cells | `ssd2eri3` | `ssd3eri3` | d3 / d2 |
|---|---|---|---|---|
| `⟨3,3,4⟩`, 29 waters, cc-pVTZ / cc-pVTZ-acCD-6-6 | 100,920 | 79.2 s | 309.3 s | 3.90× |
| `⟨2,2,4⟩`, 12 waters | 112,896 | 30.9 s | 130.7 s | 4.23× |

## What a run measured

`[scf]` with `[cubic]` in cc-pVDZ / cc-pVDZ-JKFIT, the CUDA release
binary at ecf76b39 (#2840) with #2854's log lines, one run a molecule on
2026-12-07 under the card's lock, with `[eri]`, `[scf]` and `[hessian]` at
their defaults (so the CPHF at 1e-10 and `[eri] mem_per_gpu` unset,
2 GiB), `[cubic] terms = true`, the run's `sync_stages` on, and
`[resources]` at `host_task_threads = 4` and `host_compute_threads = 4`.
The card is one RTX 3080 (sm_86, 10 GB), `devices = [0]`. Water is
`examples/water.xyz` and benzene is `tests/data/benzene.xyz`. Benzene's
Hessian was timed alone at 70c465b1, `[scf]` with `[hessian]` at the
same keys: 4.6 s.

Times are each step's `run` from `timing.json`, and the groups are the
steps' top-level scopes, each closed by a sync of the stage's streams.
The Hessian's steps are the same run's, and the last column is the run's
setup, budget mode and execute mode:

| Molecule | nao / naux / nocc | SCF | `hessian_response` | `df_hessian` | `one_electron_cubic` | `df_cubic` | `cubic_response` | `cubic` | Setup, budget, execute |
|---|---|---|---|---|---|---|---|---|---|
| water (3 atoms) | 24 / 116 / 5 | 0.029 s | 0.17 s | 0.055 s | 0.010 s | 0.63 s | 0.15 s | 0.001 s | 2.1 s |
| benzene (12 atoms) | 114 / 558 / 21 | 0.16 s | 2.56 s | 0.77 s | 0.31 s | 15.6 s | 5.07 s | 0.010 s | 25.6 s |
| gly5 (38 atoms), `[eri] mem_per_gpu = 4 GiB`, RTX A6000 | 379 / 1861 / 80 | 2 iterations, seeded | 308 s | not reached | 13.2 s | over 1,640 s, stopped; alone at 40 GiB, about 4,980 s, E1's fit terms about 4,070 s of it, one walk timed and the other its double (#3041) | 1,639 s | not reached | stopped at 3,600 s |

Benzene's `df_cubic` and `cubic_response` by group:

| Group | Scope | Time | What it ran |
|---|---|---|---|
| E3's fit part | `df_cubic`, "E3's fit part" | 3.15 s | `EriManager::cubic` at `ssd3eri3` at the gradient's Γ, Coulomb's and exchange's apart, against the Hessian's explicit pass's 0.46 s |
| E2 | `df_cubic`, "E2 and E1's fit terms" | 11.1 s | six `ssd2eri3` explicit passes of six coordinates' Γ each, 10.4 s (#2840), and the 36 coordinates' first-order stores, 0.24 s |
| E1's fit terms | `df_cubic`, "E1's fit terms" | 1.32 s | two `EriManager::three_center_walk` calls, Coulomb's stores and exchange's, each one walk of the twelve aux atoms' `ssxeri3` blocks with every c against every y |
| E1's derivative J/K | `cubic_response`, "E1's derivative J/K" | 4.18 s | `EriManager::jk_derivative_first_order` |
| E0's fit terms | `cubic_response`, "E0's fit terms" | 0.87 s | the run's `(L_x\|B\|C)` transforms |
| E0's MO products, the f contraction | `cubic_response`, "E0's MO products" | 0.004 s | BLAS on gpu0 |
| E3's and E2's one-electron parts | `one_electron_cubic` | 0.26 s and 0.05 s | the host, on rayon |

Water's `df_cubic` splits the same way, 0.31 s, 0.27 s and 0.05 s.

The J/K passes, the widths and the bytes; the widths are the steps' own
log lines:

| | water | benzene |
|---|---|---|
| SCF J/K passes | 11 | 11 |
| CPHF sweeps; the J/K passes `hessian_response` reports | 13; 1 | 18; 1 |
| `hessian_response`'s atom batch | 3 atoms | 12 atoms |
| `cubic_response`'s run, block of left factors, slab of `B^[z]` | 3 atoms, 4, 3 atoms | 12 atoms, 5, 12 atoms |
| `df_cubic`'s run | 9 coordinates, every one | 36 coordinates, every one |
| Planned: device, pinned, heap | 137 MiB, 6.39 MiB, 1.06 MiB | 942 MiB, 561 MiB, 73.5 MiB |
| Device memory above the idle card, its peak | 1.82 GiB | 2.62 GiB |
| Host resident set, its peak | 1.33 GiB | 1.97 GiB |

The device peak is `nvidia-smi`'s reading every 0.2 s, less the card's
518 MiB before the runs, so it holds the CUDA context and libraries beside
the plan. The host peak is the process's `VmHWM`, read every 0.2 s. Every
width is the widest, every atom or coordinate, within the unset key's
2 GiB. `df_hessian` holds the manager's lock after `df_cubic` in this
order, so benzene's Hessian is finished only at 25.0 s of the execute,
though its own run takes 0.77 s. The sum is clean: benzene's asymmetry is
2.7e-14 and its sum rule 5.5e-10, against a largest element of 1.35.
Benzene's cubic's execute takes about 5.4 times its Hessian's 4.6 s.

At 70c465b1 the same run took `df_cubic` 134.2 s and the execute about
144 s. #2826 dropped E2's cross terms, 25.5 s, by no longer asking
`EriManager::cubic_first_order` for them; #2839 took E1's fit terms from
68.7 s to 1.32 s, 72 `EriManager::three_center` calls of 36 stores each
before; #2840 took E2's explicit passes from 33.4 s to 10.5 s. Each moved
`cubic.npy` by at most 4.1e-11 of its largest element, the order of the
kernels' adds.

2840 timed benzene again, the same keys and card, the release binary at
4542650b plus its change, against the same tree with one coordinate a
launch (its slots cut to one, so each coordinate's explicit pass ran alone
as before), one run each under the card's lock: E2's explicit passes
33.37 s ×36 → **10.46 s ×6**, their launches 33.27 s → 10.36 s, the "E2
and E1's fit terms" scope 34.06 s → 11.12 s, `df_cubic` 38.5 s → 15.6 s
and the process's execute 48.0 s → 25.1 s. The 36 coordinates take six
launch groups of six densities; `cubic.npy` moved by 4.1e-11 of its
largest element, 1.35, the order of the kernels' adds.

gly5 (`tests/data/gly5.xyz`) was timed on one RTX A6000 (sm_86, 48 GB),
`devices = [0]`, the release binary at 0f9a67d8, on 2026-12-08 under the
card's lock, at the keys above but `[eri] mem_per_gpu = 4 GiB`, its SCF
seeded from a converged run's orbitals ([`testing.md`](../testing.md),
"Timing a step at molecule scale"), and stopped at a 60-minute cap. Its
times are the steps' scope lines, which a stopped run prints where
`timing.json` is never written. Its Hessian alone, `[scf]` with
`[hessian]` at the CPHF's 1e-10 and the key unset, ran 329 s of
execute: the CPHF 269 s in 25 sweeps, `df_hessian` 36.3 s.

| gly5 | `[eri] mem_per_gpu` unset | 4 GiB |
|---|---|---|
| `hessian_response`: the CPHF, 25 sweeps; the derivative J/K | 294 s; 14.2 s | 294 s; 14.3 s |
| `cubic_response`'s run, block of left factors, slab of `B^[z]` | 1 atom, 1, 1 atom | 6 atoms, 1, 1 atom |
| E0's fit terms, and the time blocked in their syncs | **1,832 s**, 1,468 s | 687 s, 551 s |
| E1's derivative J/K | 993 s | **946 s** |
| E0's MO products; E1's one-electron terms | 5.5 s; 0.93 s | 5.4 s; 0.89 s |
| `cubic_response` | 2,832 s | 1,639 s |
| `df_cubic`'s run | 2 of 114 coordinates | 7 of 114 coordinates |
| `df_cubic` when stopped | over 1,315 s | over 1,640 s |
| Device memory above the idle card, its peak | 6.9 GiB | 9.5 GiB |

The unset run was stopped at a 75-minute cap. Neither run finished
`df_cubic`; the step outlasted all of `cubic_response` at 4 GiB. 4 GiB's
host resident set peaked at 8.2 GiB.

`df_cubic` was then timed alone (#3032), the release binary at 50651b2a
plus its progress lines, on the same card under its lock, its closure
alone (`[df_cubic]` with `[eri]` and `[guess]`, the SCF seeded) at
`[eri] mem_per_gpu = 40 GiB`, the least key that holds a run of every
one of the 114 coordinates (a wider key plans the same 36.4 GiB of
device and 31.0 GiB pinned), and stopped at a 45-minute cap. At one run
no first-order fit is formed again. The groups are read off the step's
lines, each logged and flushed as its group ends:

| gly5, `df_cubic` alone, one run of 114 coordinates | Time |
|---|---|
| E3's fit part | 66.2 s |
| E2: one `EriManager::cubic_first_order` call with its explicit pass over the 114 coordinates, X and the metric's second derivatives | 852.3 s |
| E1's fit terms: one pair of runs, the run with itself | **over 1,437 s**, stopped |
| `df_cubic` when stopped | over 2,355 s |

E1's fit terms lead: the one pair's two `three_center_walk` calls, every
c against every y of the 114, with the row-dots and the host's Coulomb
metric parts, outlast E2's explicit pass by more than 1.7×, where at
benzene they were the smallest group, 1.32 s against E2's 11.1 s.

3041 timed E1's fit terms by part, the release binary at 909e4d93 plus its
`debug` lines (`log_level = "debug"`), on the same card under its lock,
at the same keys with `[hessian_shell]` and `[metric]` loaded, stopped at
a 60-minute cap in the exchange walk. Each part is the gap between two of
the step's lines, each logged and flushed as its part ends; a walk's line
follows its download, so it holds the device's time:

| gly5, `df_cubic` alone, one run of 114 coordinates | Time |
|---|---|
| E3's fit part | 65.5 s |
| E2 | 850.0 s |
| E1: the exchange metric's row-dots on gpu0 | 30.9 s |
| E1: Coulomb's stores `d^y ⊗ δ_ij` filled and uploaded | 1.3 s |
| E1: Coulomb's `three_center_walk` | **2,017.6 s** |
| E1: Coulomb's host metric parts | 0.17 s |
| E1: exchange's `three_center_walk` | stopped at the cap; the same shape, so about 2,018 s |
| E1's fit terms | about 4,070 s |
| `df_cubic` | about 4,980 s |

The walks are all of E1. A walk takes its widest block of stores at one
left factor, then the widest block of left factors beside it, within the
ERI buffer, about 1.59 GB here: the plan's 2.51 GiB `eri` row less B's
resident rows and L. At gly5 (k = n_occ = 80, a largest aux atom of 70
functions) a store's spans are about 20.8 MB and a left factor's 17.2 MB,
so a block is 63 stores at one left factor, and a walk 114 × 2 = 228
blocks, where benzene's is one. Each block forms X (`ssxeri3`, every aux
atom) and `X_k R` again, and each left factor's block the store side
(`Y = S Rᵀ`, `Z = S U`) again, so the walk's count, `2 k n_ao n_aux
(3 n_ao (n_c + 1) + 3 n_c n_s + 4 k n_s)`, about 2.3e13 flops at one
block, is about `2 k n_ao n_aux (3 n_ao (n_c + 228) + 3 n_c n_s + 114 ·
4 k n_s)`, 5.2e14, beside 228 `ssxeri3` sweeps: 2,017.6 s is about
260 GF/s of it, near half the card's fp64 peak, where the one-block count
would be 12 GF/s. From benzene's walk the one-block count grows 446×, the
blocked one 9,900×; the time grew about 3,060×, benzene's small gemms
running further from the card's peak.

3045 put the aux atom outermost: each atom's X is formed once a walk,
and inside it the walk takes the widest square block of left factors and
stores the buffer holds at one aux function a chunk, then the widest
chunk of the atom's aux functions beside it, h summed over the chunks.
A chunk costs no flop, every gemm being linear in the aux functions, so
at gly5's buffer every c and every y are one block at chunks of 19 of
the largest atom's 70 functions, and the walk is the one-block count,
2.3e13, and one `ssxeri3` sweep. It was timed by a harness that builds B
at gly5 and calls the old walk and the new one on the same seeded
factors (k = 80) and 114 seeded stores in one process, the ERI buffer at
1.59 GB, on the same card under its lock, the release build at 2e354a5a
plus the change: the old walk took 2 left factors and 62 stores a block
there, 114 blocks (the harness's buffer holds a little more than the
step's, which held one left factor), and **1,278.8 s**; the new one
**125.0 s**, about 190 GF/s, and the two agree to 4.4e-15 of the largest
element. Against the step's 228-block walk, 2,017.6 s, that is 16×. With
the rest of #3041's times, `df_cubic` alone is projected at:

| gly5, `df_cubic` alone, one run of 114 coordinates, projected since #3045 | Time |
|---|---|
| E3's fit part | 65.5 s |
| E2 | 850.0 s |
| E1: the two `three_center_walk` calls | about 250 s |
| E1: the row-dots, the Coulomb stores and the host metric parts | 32.4 s |
| E1's fit terms | about 282 s |
| `df_cubic` | about 1,200 s |

E2's explicit pass leads it again.

3025 timed `cubic_response` again with the key unset, on the same card
and keys, its Hessian chain loaded from a seeded run's files: E0's fit
terms, one pass over B a run of one atom, **654 s** (639.8 s blocked in
30,261 syncs), from 1,832 s; E1's derivative J/K 999 s; the step 1,659 s
("Open", on `cubic_response`'s run).

3044 split E1's derivative J/K, the release binary at aa646967 plus its
`debug` line, flushed as the call carries each run's block of left
factors, on one RTX A6000 under its lock on 2026-12-09, at the keys of
3025 with the key unset, the Hessian's chain loaded from #3025's seeded
files, the run under `nsys` (CUDA and cuBLAS traced) and stopped once
`cubic_response` ended. Its groups were #3025's again: E0's fit terms
653.2 s, E1's derivative J/K **996.6 s** (2,488 syncs, 171.7 s blocked).
Every run of one atom carries all 114 left factors in one block, so the
walk forms X once a run, 38 walks in all. The kernels in E1's window:

| gly5, E1's derivative J/K, `[eri] mem_per_gpu` unset | Kernel time | Launches |
|---|---|---|
| The walk: `ssxeri3` | 3.95 s | 2,344 |
| The sums: the gemms over 2 ms, the run atom's own aux block's K terms (`Xᵀ Zb`, `E Zv`, `n_ao × n_ao` over `n_blk n_ao`) and the largest `[l on A]` | 739.1 s | 53,453 |
| The sums: the gemms of 0.2 to 2 ms, the `[m on A]` and `[l on A]` terms of the blocks outside the run, Zb and Zv | 192.1 s | 678,865 |
| The sums: the smaller gemms, `V_y`'s among them | 9.3 s | 77,700 |
| The transposes into E, the scalings and split-K's reductions | 11.8 s | 575,004 |
| Every kernel, of the window's 996.6 s | 956.2 s | 1,387,366 |

A heavy atom's run takes 35 to 42 s and a hydrogen's 11.2 to 11.6 s:
the run atom's own aux block, 70 functions against 23, leads. So the
walk is 0.4% of it and the sums all of it: about 2.2e12 flops a left
factor over the molecule, `12 n_ao³ n_aux` of them the own block's K,
`6 n_ao³ n_aux` the `[l on A]` term and `12 n_ao² n_occ n_aux` the
`[m on A]`'s, 2.5e14 over the 114, at 270 GF/s of gemm time, about 45%
of the card's fp64 rate as #3025 counts it. Neither wider runs nor the
walk's block shape moves that: a run's K terms are each left factor's
own at any width (below, 4 GiB, runs of 3 atoms: 949.8 s). The call forms each
coordinate's whole `n_ao × n_ao` K and reads only `K_y R`, `n_ao ×
n_occ`; R folded into the right factors first (`Zb R = C (c_P R)`, `Zv
R`, `Za R` and c's packed rows times R) takes the leading terms to
`n_ao² n_occ`, about 6e11 flops a left factor, 3.5× fewer, which is
3068.

At `[eri] mem_per_gpu = 4 GiB`, the same binary, card and chain, without
`nsys`, one run: the step's run 7 atoms at blocks of 57 left factors, 46
passes over B, and the derivative J/K's own run 3 atoms at a block of
every left factor. E0's fit terms **425.7 s** (326.7 s blocked in 47,676
syncs), from #2853's 687 s at the same key and 653.2 s unset; E1's
derivative J/K 949.8 s (1,706 syncs, 92.3 s blocked), 13 runs of 34 to
108 s; E0's MO products 5.1 s and E1's one-electron terms 0.90 s;
`cubic_response` about 1,382 s, against about 1,656 s unset in the run above.

3068 folded R into the first-order K's right factors before the sums:
`EriManager::jk_derivative_first_order` forms each left factor's
`K_y C_o`, `n_ao × n_occ` a coordinate, against `c C_o` in place of c,
where it formed `K_y` whole, `n_ao²`, and read only `K_y C_o`. Its K terms
go from about `18 n_ao³ n_aux + 18 n_ao² k n_aux` a left factor over the
molecule, 2.2e12 at gly5, to `24 n_ao² k n_aux + 12 n_ao k² n_aux`, 5.7e11:
3.8× fewer, 6.5e13 over the 114. Timed once on the same card under its
lock, the release binary at e9d8754f plus the change, #3044's keys (the
key unset, the Hessian's chain loaded from #3025's seeded run's files,
`log_level = "debug"`): E1's derivative J/K **230.7 s**, from 996.6 s, a
run of one atom at a block of every left factor as before; E0's fit
terms 652.4 s; `cubic_response` about 890 s, from about 1,656 s. At 4 GiB it is
unmeasured since. E0's fit
terms now lead the step.
