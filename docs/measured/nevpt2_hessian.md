# The NEVPT2 Hessian: what was measured

The measurements of [`nevpt2_hessian.md`](../nevpt2_hessian.md),
append-only and not spec ([`documentation.md`](../documentation.md),
"What a comment and a page hold"). Each entry is as the page carried it
on 2026-12-22 at 05405577c, its card, commit and its run's date named in
it where the page named them.

## What a run measured

Skew H₂CO (C₁, the geometry of `steps/tests/data/nevpt2_gradient/h2co_skew_ccpvdz_sa3.xyz`),
CAS(4,3), at two sizes: **S1** cc-pVDZ / cc-pVDZ-JKFIT (38 AOs, 186 aux
functions) and **S2** cc-pVTZ / cc-pVTZ-JKFIT (88 AOs, 218 aux
functions). Every row shares `[eri] schwarz_threshold = 0.0`, `[scf]
energy_tolerance = 1e-12` and `commutator_tolerance = 1e-10`, `[casscf]
conv_tol_grad = 1e-10` at the default `response_tolerance`, and
`[hessian] terms = true` in Cartesians (12 coordinates) at the default
`pc_floor`; `[resources]` and `[eri] mem_per_gpu` are the defaults and
`sync_stages` is off, so a scope's time is the host's view of it: work it
queued and did not wait on can land in a later scope's. The rows are SC and PC at one root, and one QD state
(`[hessian] root = 1` of `nroots = 3`) under SC and PC, at equal weights
and at `dynamic_weights_beta = 3.0` (converged weights 0.489, 0.406, 0.106
at S1 and 0.484, 0.403, 0.112 at S2). Each column is one run of one
release binary, built at commit 8ba4c8f8, on the RTX 3080 (sm_86, 10 GB,
CUDA, driver 580.126.20) on 2026-12-16, with the card's lock held for each
run. The host's load average was about 2. The configs are outside the
tree, one per column, named by the column. The times are not held to a
bar.

Times are seconds: each step's `run`, and its scopes' `total`, from
`timing.json`. The steps run one at a time, so the step times add up to
execute mode's time, to 0.02 s.

**S1**, cc-pVDZ:

| | SC | PC | QD-SC, equal | QD-SC, β = 3 | QD-PC, equal | QD-PC, β = 3 |
|---|---|---|---|---|---|---|
| Execute mode | 7.48 | 12.89 | 18.93 | 19.26 | 39.00 | 39.75 |
| `scf`; `casscf`; `casscf_response` | 0.06; 0.17; — | 0.06; 0.17; — | 0.06; 0.17; 0.08 | 0.06; 0.11; 0.13 | 0.06; 0.17; 0.08 | 0.06; 0.11; 0.13 |
| `nevpt2_response`: `point`; `lagrangian` | 0.00; 0.10 | 0.00; 0.10 | 0.00; 0.28 | 0.00; 0.38 | 0.00; 0.23 | 0.00; 0.33 |
| `nevpt2_eigenvector_response`: `h_PQ` (×3); the roots' Z-vectors; the step | — | — | 0.98; —; 0.99 | 0.96; 0.10; 1.07 | 0.83; —; 0.84 | 0.82; 0.10; 0.93 |
| `nevpt2_hessian_skeleton`'s `skeleton` | 0.38 | 0.38 | 0.32 | 0.32 | 0.32 | 0.32 |
| The CASSCF Hessian: `casscf_df_hessian`; `casscf_hessian_response` | 0.42; 0.30 | 0.42; 0.30 | 2.41; 0.39 | 2.62; 0.40 | 2.40; 0.39 | 2.62; 0.41 |
| `nevpt2_hessian_response`: `tangents` | 0.25 | 0.25 | 0.28 | 0.28 | 0.28 | 0.29 |
| its `product`; per direction | 2.87; 0.24 | 8.22; 0.69 | 13.48; 1.12 | 13.40; 1.12 | 33.76; 2.81 | 34.06; 2.84 |
| its `z terms` (QD: `e_rho`, `zeta xx` in them); `rotation terms` | 2.84; 0.01 | 2.89; 0.01 | 0.37 (0.01, 0.03); 0.01 | 0.39 (0.04, 0.03); 0.01 | 0.37 (0.01, 0.03); 0.01 | 0.39 (0.04, 0.03); 0.01 |
| `nevpt2_hessian` (one-electron terms, sum, harmonic analysis) | 0.003 | 0.003 | 0.004 | 0.004 | 0.004 | 0.004 |
| Device: the budget's charge, `total`; the peak less the context | 268; 1526 MiB | 262; 1520 MiB | 270; 1530 MiB | 270; 1530 MiB | 276; 1538 MiB | 276; 1538 MiB |
| Host: the charge, pinned + heap; the peak resident set | 19; 530 MiB | 19; 532 MiB | 19; 540 MiB | 20; 541 MiB | 19; 540 MiB | 20; 539 MiB |

**S2**, cc-pVTZ:

| | SC | PC | QD-SC, equal | QD-SC, β = 3 | QD-PC, equal | QD-PC, β = 3 |
|---|---|---|---|---|---|---|
| Execute mode | 42.21 | 72.40 | 53.86 | refused | 185.01 | 187.58 |
| `scf`; `casscf`; `casscf_response` | 0.13; 0.29; — | 0.13; 0.29; — | 0.13; 0.29; 0.09 | | 0.13; 0.29; 0.08 | 0.13; 0.21; 0.15 |
| `nevpt2_response`: `point`; `lagrangian` | 0.01; 0.17 | 0.01; 0.18 | 0.01; 0.44 | | 0.01; 0.34 | 0.01; 0.49 |
| `nevpt2_eigenvector_response`: `h_PQ` (×3); the roots' Z-vectors; the step | — | — | 2.51; —; 2.53 | | 2.21; —; 2.23 | 2.20; 0.16; 2.38 |
| `nevpt2_hessian_skeleton`'s `skeleton` | 2.49 | 2.49 | 2.48 | | 2.49 | 2.48 |
| The CASSCF Hessian: `casscf_df_hessian`; `casscf_hessian_response` | 3.33; 0.62 | 3.31; 0.61 | 22.09; 0.71 | | 22.11; 0.71 | 23.92; 0.75 |
| `nevpt2_hessian_response`: `tangents` | 1.98 | 1.97 | 2.03 | | 2.03 | 2.04 |
| its `product`; per direction | 4.20; 0.35 | 34.44; 2.87 | 20.81; 1.73 | | 152.33; 12.69 | 152.74; 12.73 |
| its `z terms` (QD: `e_rho`, `zeta xx` in them); `rotation terms` | 28.80; 0.04 | 28.79; 0.05 | 2.06 (0.02, 0.05); 0.05 | | 2.07 (0.02, 0.05); 0.05 | 2.11 (0.07, 0.05); 0.05 |
| `nevpt2_hessian` | 0.006 | 0.006 | 0.006 | | 0.006 | 0.006 |
| Device: the budget's charge, `total`; the peak less the context | 907; 2572 MiB | 868; 2532 MiB | 911; 2582 MiB | 911; 2582 MiB | 950; 2620 MiB | 950; 2620 MiB |
| Host: the charge, pinned + heap; the peak resident set | 87; 619 MiB | 87; 630 MiB | 90; 664 MiB | 93; 665 MiB | 90; 692 MiB | 93; 696 MiB |

S2's QD-SC state at β = 3 is refused by SC's conditioning rule ("SC"):
there, the reference root 0's Si perturber keeps N = 5.95e-10, and its
ρ_t = 1.86e-7 is past 1e-7. The refusal comes in `nevpt2_hessian_response`
after its product, 54 s into the run, and names PC. At equal weights,
the largest ρ_t is 1.8e-8, root 1's Si.

Memory is in MiB. The device peak is the process's `used_memory` from
`nvidia-smi`, sampled every 100 ms, less 220 MiB, the peak of an empty
run (H₂ in STO-3G, RHF). The host peak is the child's `ru_maxrss` from
`getrusage`. This host has no `/usr/bin/time`, which reads the same
field. The idle run's peak was 374 MiB, most of it the CUDA libraries.
`budget.txt`'s "heap, unbudgeted" row reads "not measured" in these
runs: the binary at 8ba4c8f8c installed no allocation record. Since
#4290 it installs one, report-only ([`memory.md`](../memory.md), "The
budget"). Every measured peak is above its charge, and #4290 measured
what each excess is, rerunning S1's SC, S2's SC and S2's QD-PC at fixed
weights:

- **Device: the kernel stack.** The peak less the context is 1258 MiB
  past the charge at S1 and 1665 to 1670 MiB past it at S2. The
  context's stack limit (`cuCtxGetLimit`, polled every 50 ms) rises from
  1024 B to 13,280 B at S1 and 17,152 B at S2 as the derivative kernels
  first run, and setting those limits in a fresh context takes 1222 and
  1606 MiB, the rise times 104,448 resident lanes (68 SMs × 1536). That
  is 97 % of the excess at S1 and 96 % at S2. The 36 to 64 MiB left is
  under the 560 MiB the kernel libraries' modules take loaded eagerly, so
  it is the modules the run loads lazily. Both are outside the budget by
  decision (#1854), and the device margin covers them
  ([`memory.md`](../memory.md), "Caps and margins").
- **Host: the driver's.** The resident set's anonymous part (`RssAnon`,
  sampled every 100 ms) rises 140 MiB above the empty run's at S1's SC
  (charge 19 MiB), 205 MiB at S2's SC (87) and 269 MiB at S2's QD-PC
  (90). Of the 121, 117 and 179 MiB past the charge, the unbudgeted heap
  row is 2.6, 10.8 and 52.3 MiB. The process's whole Rust heap, its heap
  slabs included, never passes 9.4, 38.4 and 79.7 MiB, so at least 106
  to 126 MiB a run is no Rust allocation: it is the driver's and the
  CUDA libraries' own, which an eager module load raises to 1.9 GiB on
  the empty run.

Where the time goes:

- **The product.** At one root it is 38 % of SC's run at S1 and 10 % at
  S2. For PC it is 64 % and 48 %. For a QD state it is 71 % (SC) and 87 %
  (PC) of the run at S1, and 39 % (SC) and 82 % (PC) at S2. PC's product
  costs 2.9 times SC's at S1 and 8.2 times at S2 at one root, and 2.5 and
  7.3 times at a QD state. The ratio grows with the basis, at a fixed
  active space, so it is the walks over the virtuals and not the kept
  span. At a QD state, `ket product` is 150.5 of PC's 152.3 s at S2.
  Dynamic weights cost the product nothing.
- **#4040's kept span.** This is PC's O(d³) host concern. Its `d × d`
  products have been device gemms since #4187. The host keeps only Θ's
  and Ψ's divisions by the gaps, which are O(nd · m), and their round
  trips. No scope separates them inside `product`. At CAS(4,3) Sr's d is
  n³ = 27 at both sizes, since the basis does not change it, so these
  runs cannot show it. The PC–SC difference above is bounded by walks
  that grow with the basis. A larger active space is where to read it,
  and nothing here says it matters.
- **The z terms at one root** are 29 s of S2's 42 s for SC. The
  CASSCF-side walks in them (80 walks, 11.1 s) are scoped, as are the
  explicit pass and the cross terms (2.7 s). About 14 s of the 28.8 s is
  unscoped. At a QD state the CASSCF Hessian's work is in
  `casscf_df_hessian` instead, at 22 to 24 s at S2. Of that, its
  `explicit` scope is 11.5 s and `zeta` is 7.0 s.
- **Term (ii)'s couplings** take 2.2 to 2.5 s at S2, three `h_PQ` at
  0.7 to 0.8 s each. With dynamic weights, the roots' Z-vectors add
  0.1 to 0.2 s.
- **The reference** (SCF, CASSCF and its response) is at most 3 % of
  a run (S1's SC) and about 1 % at S2.

## The einsum's lowering cache (#4975)

Each case's config, run through the gate-profile (debug) `fbf`
binary on the RTX 3080 at a71be31c2, once with
`fb_mrpt::intermediates`' lowering cache and once with it removed.
The table gives `nevpt2_hessian_response`'s `product` scope:

| Case | Kept | Lowered at each call |
|---|---|---|
| SC skew H₂CO, turned coordinates | 1.90 s | 3.50 s |
| PC Cs NH₃ | 1.81 s | 3.05 s |
| SC-QD h4, state 0 | 4.19 s | 8.54 s |
| PC-QD h4, state 0 | 4.32 s | 7.12 s |

At S2 (skew H₂CO cc-pVTZ, CAS(4,3), SC-QD root 1 of 3, release), the
cache is the whole of the step's heap rise past small scratch. With it,
the rise is 0.97 MiB, 0.32 MiB of it from the `mem_budget` scratch
queries and the rest from the product's walks. With its insert skipped it
is 0.03 MiB, and `nevpt2_response`'s falls from 1.39 to 0.03 MiB.

## The PC walks' host end and the multipliers' tiles (#7936)

S2's PC-QD state (skew H₂CO cc-pVTZ, CAS(4,3), root 1 of 3, equal
weights) on the RTX 3080, release, 2027-01-02. One process ran the
product twice in one plan, on one B, over the same two directions: first
at the sizes before #7936 (a host end of 37,446 doubles, a batch of one
row's, and tiles of d²), then at those since (1,273,167 doubles, 9.71
MiB, which hold every class whole, and tiles in the walks' scratch).
`ket product` is the second-order walk of the ket, a direction:

| | Before | Since |
|---|---|---|
| `ket product`, a direction | 12.84, 12.89 s | 0.81, 0.81 s |
| Its syncs, a direction | 633,873 | 1,992 |
| The product, two directions | 26.26 s | 1.86 s |

The two products differ by 1.12e-11, 2.9e-12 of the largest element
(3.816). The difference is in the CI part, whose own largest in that
direction is 2.8e-2, so that part is off by 4.0e-10 of itself.

The step's whole `product` scope over S2's 12 directions, one run each,
is 2.92 s at one root and 12.76 s for the PC-QD state.

The device plan does not move. The host end from the scratch queries
alone, at one direction, in MiB:

| | One root | PC-QD | Uniform |
|---|---|---|---|
| H₂CO cc-pVTZ, before; since | 0.29; 4.57 | 0.29; 9.71 | 0.68; 42.38 |
| CAS(10,10), 34 core, 190 virtuals | 15.34; 62.84 | 15.34; 60.18 | 68.66; 68.66 |
| L-RSB, CAS(12,12), 87 core, 431 virtuals, 2578 aux | 123.30; 123.30 | 123.30; 123.30 | 123.30; 123.30 |

At L-RSB a batch of one row's end is past the 64 MiB cap and holds 4
virtuals of Srsi, so only the tile moves there.
