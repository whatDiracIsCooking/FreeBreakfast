# The CASSCF cubic: what was measured

The measurements of [`casscf_cubic.md`](../casscf_cubic.md)'s steps,
append-only and not spec ([`documentation.md`](../documentation.md),
"What a comment and a page hold").

## What a run measured

2026-12-23, one run a case of the CUDA release `fbf` binary
built at 5097e8f39, under the card's lock with no other process on the
card. The examples ran as committed, in a copy of `examples/`; the
decapentaene configs are below. `[resources]` and `[eri]` are the
defaults (`devices = [0]`, `mem_per_gpu` unset), `sync_stages` off. The
times are each step's `run` from `timing.json`. z^x and the groups
k = 2, 1 and 0 are one step, `casscf_cubic_response`, which has no scope
a group, so they are timed together; its scopes are a kind of pass each. The device charge is
`budget.txt`'s `total`; the peak is the process's `used_memory` from
`nvidia-smi`, sampled every 100 ms. The times are not held to a bar.

The decapentaene case is the CASSCF Hessian's
([`casscf_hessian.md`](casscf_hessian.md), "What a run measured"):
`tests/data/decapentaene.xyz`, C₁₀H₁₂, 22 atoms, in cc-pVDZ /
cc-pVDZ-JKFIT (200 AOs, 976 aux functions), CAS(6,6) over
`active = [33, 34, 35, 36, 37, 42]`, one root, `conv_tol_grad = 1e-9`,
`response_tolerance = 1e-10`, with `[cubic] terms = true`, and beside it
the same config with `[hessian] terms = true` in its place.

Each row's card is the NVIDIA GH200 480GB (H100-class, sm_90, 96 GiB,
CUDA, driver 580.126.20, aarch64 Grace host); its commit 5097e8f39; its
command the one named.

| Case; commit, card, command | Execute | `casscf`; `casscf_response` | `df_hessian`; `casscf_hessian_response` | `df_cubic`, k = 3 | `casscf_cubic_response`: z^x and k = 2, 1, 0 | `casscf_cubic_roots` | `cubic` |
|---|---|---|---|---|---|---|---|
| Water, one root; 5097e8f39, GH200 480GB, `fbf examples/casscf_cubic.toml` | 3.6 s | 0.08 s; — | 1.11 s; 0.18 s | 0.92 s | 1.22 s | — | 4 ms |
| Skew water, (0.7, 0.3), root 1; 5097e8f39, GH200 480GB, `fbf examples/casscf_sa_cubic.toml` | 17.0 s | 0.57 s; 0.14 s | 1.20 s; 0.76 s | 1.13 s | 13.10 s | — | 4 ms |
| Skew water, (0.4, 0.4, 0.2), root 0; 5097e8f39, GH200 480GB, `fbf examples/casscf_sa_equal_cubic.toml` | 17.1 s | 0.11 s; 0.07 s | 1.20 s; 0.56 s | 1.12 s | 13.96 s | — | 4 ms |
| Skew water, β = 3, root 0; 5097e8f39, GH200 480GB, `fbf examples/casscf_dw_cubic.toml` | 28.9 s | 0.80 s; 0.25 s | 1.20 s; 0.83 s | 1.13 s | 12.88 s | 11.73 s | 4 ms |
| Decapentaene, one root, the cubic; 5097e8f39, GH200 480GB, `fbf decapentaene_cubic.toml` | 2392.6 s | 0.53 s; — | 4.95 s; 5.93 s | 26.33 s | 2354.46 s | — | 4 ms |
| Decapentaene, one root, the Hessian; 5097e8f39, GH200 480GB, `fbf decapentaene_hessian.toml` | 11.6 s | 0.53 s; — | 4.88 s; 5.89 s | — | — | — | — |

| Case; commit, card, command | Device charge | Step scratch on gpu0, device: `df_cubic`; `casscf_cubic_response`; `casscf_cubic_roots`; packed | Process peak |
|---|---|---|---|
| Water, one root; 5097e8f39, GH200 480GB, `fbf examples/casscf_cubic.toml` | 137.35 MiB | 7.22 MiB; 7.94 MiB; —; 7.94 MiB | 3558 MiB |
| Skew water, (0.7, 0.3), root 1; 5097e8f39, GH200 480GB, `fbf examples/casscf_sa_cubic.toml` | 142.13 MiB | 11.94 MiB; 12.71 MiB; —; 12.71 MiB | 3564 MiB |
| Skew water, (0.4, 0.4, 0.2), root 0; 5097e8f39, GH200 480GB, `fbf examples/casscf_sa_equal_cubic.toml` | 148.89 MiB | 11.94 MiB; 19.47 MiB; —; 19.47 MiB | 3570 MiB |
| Skew water, β = 3, root 0; 5097e8f39, GH200 480GB, `fbf examples/casscf_dw_cubic.toml` | 183.42 MiB | 11.94 MiB; 12.71 MiB; 54.00 MiB; 54.00 MiB | 3606 MiB |
| Decapentaene, one root, the cubic; 5097e8f39, GH200 480GB, `fbf decapentaene_cubic.toml` | 27.55 GiB | 26.27 GiB; 3.92 GiB; —; 26.27 GiB | 32750 MiB |
| Decapentaene, one root, the Hessian; 5097e8f39, GH200 480GB, `fbf decapentaene_hessian.toml` | 4.13 GiB | —; —; —; 2.85 GiB (`df_hessian`) | 8064 MiB |

What the peak holds past the charge, 3.4 GiB on water, is the context,
the handles and the derivative and cubic kernels' stack, which
[`memory.md`](../memory.md), "Caps and margins", leaves to the device
margin.

Where the time goes:

- **Decapentaene's cubic is 206 times its Hessian**, and 98 % of it is
  `casscf_cubic_response`, which solves no z^x at one root. Its scopes: the `r gauge`
  641.3 s (132 calls; 621.0 s of it in 127,776 `X` scopes), `jk
  derivative` 379.8 s (4,356 calls, 17,424 walks), `rotated jk
  derivative` 247.6 s (1,452), `cross terms` 237.6 s (330), `b
  derivative` 175.7 s (1,452), `explicit pass` 173.4 s (330), and
  `X` directly under the step 158.1 s (32,428), `transform` 45.7 s,
  `sides` 39.1 s, `store` 35.3 s and `assembly` 32.8 s; 161 s is in no
  scope.
  The step makes 330 explicit passes and 4,356 derivative J/K calls
  where the Hessian's `df_hessian` makes one of each: k = 2 is the
  Hessian's E_xy at each of the 66 first-order densities.
- **k = 3**, `df_cubic`, is 26.3 s, 17.9 s of it the 12 explicit passes;
  its scratch, 26.27 GiB, is the packed peak of the run, past a 10 GB or
  a 24 GB card's.
- **On water** the state average's `casscf_cubic_response` is 13 to 14 s
  against one root's 1.2 s, which solves no z^x: 324 to 342 derivative
  J/K calls against one root's 27. Dynamic weights add `casscf_cubic_roots`, 11.7 s, each
  root's response at its one-hot weights.
- **The decapentaene run's numbers**: the CP columns' largest unreduced
  residual 8.9e-11, `residual_estimate` 1.3e-8, asymmetry 1.2e-10, sum
  rule 2.2e-9, max |E| 1.48 hartree/bohr³; the groups' norms k = 3 to 0
  6290, 7195, 1287 and 134.

## The LiH gate cases, where a small chain's time goes

2026-12-24, the NVIDIA GH200 480GB, CUDA, at 8b39bfe0d and with the
rotated densities' two-factor walk beside it (#5943): the push gate's
`casscf_sa_cubic_device` case, LiH at 3.2 bohr, STO-3G /
def2-universal-JKFIT (6 AOs), SA-2 CAS(2,2) at (0.7, 0.3), root 1, run
once by the debug `fbf` binary at `log_level = "debug"`,
under the card's lock, and once under `nsys profile -t cuda`.

| | 8b39bfe0d | two-factor walk |
|---|---|---|
| `casscf_cubic_response` | 4.54 s | 4.21 s |
| its `rotated jk derivative`, 72 calls | 0.59 s, 288 walks | 144 walks |
| `casscf_cubic_device`'s gate case, in the test process after none | 4.65 s | 4.58 s |
| `casscf_sa_cubic_device`'s, after it | 5.68 s | 5.28 s |
| `casscf_sa_equal_cubic_device`'s, after both | 6.11 s | 5.61 s |

- **A chain's first launches are about 1.9 s of it.** The first launch
  of each derivative kernel a class takes 30 to 230 ms in
  `cudaLaunchKernel`: `ssxeri3`'s five classes 0.22 s, `ssd2eri3`'s
  seven 0.85 s and `ssd2eri3_d6`'s four 0.86 s, all of `df_hessian`'s
  and `df_cubic`'s explicit passes (0.86 s and 0.90 s at 2 and 5 calls,
  against 1.9 ms a call in the response). `CUDA_MODULE_LOADING=EAGER`
  moved none of it. A case timed alone in its own process pays it
  whole.
- **The response is launch-bound**: 477k kernel launches in the run, 2.25 s of
  kernel time in all. Its scopes, per call each a 6-AO matrix's work:
  `jk derivative` 1.08 s over 216 calls (864 walks), `cross terms` 0.30
  s, `explicit pass` 0.29 s (156), `r gauge` 0.18 s, `g of tau` 0.14 s,
  `b derivative` 0.13 s; of 24 `run`s and 12 `fock_rotated`s a
  coordinate, ten of the latter are k = 2's second-order stencil, each
  point its own orbitals, so no two share a walk's densities.

## The converged point's share

Skew H₃⁺ (`nevpt2_hessian_light/h3p_skew_631g_sa2.toml`: 6-31G /
cc-pVDZ-JKFIT, CAS(2,2)), the debug `fbf` on a GH200, 2026-12-31 (#7753),
one run each from the SCF, 1 s a state-specific chain, 8 s a fixed
average's and 16 s a dynamic one's. Each total against the same point's
at `conv_tol_grad` 1e-11 and τ under 2e-14, whose ‖g‖ is 2e-13 to 7e-12.
"Solves" is the solves' share alone at ‖A⁻¹‖ = 20, 3 (τ + ‖g‖) · 20 ·
(2 + ‖z‖) max|H|, and "whole" the estimate of
[`casscf_cubic.md`](../casscf_cubic.md), "The residuals", both from the
looser run's own numbers; bold, a difference past the solves' share.

| Average; root | 1/ρ | ‖g‖ | τ | Largest difference, of | Solves | Whole |
|---|---:|---:|---:|---:|---:|---:|
| One root | 237 | 1.6e-9 | 1.6e-15 | 4.9e-9, 0.74 | 3.5e-8 | 9.6e-7 |
| | | 3.2e-8 | 2.0e-15 | 1.1e-7 | 7.2e-7 | 2.0e-5 |
| | | 4.2e-6 | 1.5e-15 | **1.2e-4** | 9.4e-5 | 2.6e-3 |
| (0.7, 0.3); 0 | 20.9 | 6.6e-13 | 3.9e-9 | 4.1e-9, 0.61 | 9.6e-8 | 1.7e-7 |
| | | 3.2e-10 | 1.3e-15 | 7.8e-9 | 7.8e-9 | 1.7e-8 |
| | | 3.2e-8 | 9.7e-16 | 7.2e-8 | 7.8e-7 | 1.7e-6 |
| (0.7, 0.3); 1 | 20.9 | 6.5e-13 | 4.6e-9 | 9.7e-9, 1.9 | 1.6e-7 | 7.2e-7 |
| | | 3.2e-10 | 1.3e-15 | **1.8e-8** | 1.1e-8 | 3.9e-8 |
| | | 3.2e-8 | 9.7e-16 | 1.7e-7 | 1.1e-6 | 3.9e-6 |
| | | 8.3e-5 | 1.3e-15 | **3.2e-3** | 2.8e-3 | 1.0e-2 |
| (0.5, 0.3, 0.2); 2 | 40.4 | 9.8e-13 | 4.6e-9 | 5.9e-7, 267 | 6.2e-6 | 2.3e-4 |
| | | 1.1e-9 | 6.5e-15 | 1.4e-6 | 1.5e-6 | 3.4e-5 |
| | | 5.7e-8 | 7.3e-15 | **8.6e-4** | 7.6e-5 | 1.8e-3 |
| | | 7.3e-6 | 1.0e-14 | **1.0e-2** | 9.8e-3 | 0.22 |
| β = 3; 1 | 40.1 | 7.1e-12 | 3.9e-9 | 2.2e-8, 10 | 4.2e-6 | 1.3e-5 |
| | | 2.5e-10 | 8.2e-15 | **7.4e-6** | 2.7e-7 | 1.7e-5 |

- The solves' share is short at every point but (0.7, 0.3)'s root 0, by up to 11
  times at fixed weights and 27 at dynamic ones; the whole estimate holds
  every row, at the tightest by 2.0 times.
- At (0.5, 0.3, 0.2) and ‖g‖ 5.7e-8 the point's share at ‖A⁻¹‖ = 20 is
  8.6e-4, the difference itself: 1/ρ is what covers it.
- At β = 3 ‖g‖ is not what the difference follows: the held weights are
  5.4e-9 off the energies' own, a gradient of 2.7e-9 at the roots' g_r,
  ten times ‖g‖. Without it the whole estimate is 1.4e-6, five times
  short. `conv_tol_grad` 1e-6 and 1e-8 stopped at the same iteration.
- At one root 1/ρ, 237, makes the whole estimate 20 to 200 times the
  difference.
