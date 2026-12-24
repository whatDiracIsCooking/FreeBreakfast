# The CASSCF cubic: what was measured

The measurements of [`casscf_cubic.md`](../casscf_cubic.md)'s steps,
append-only and not spec ([`documentation.md`](../documentation.md),
"What a comment and a page hold").

## What a run measured

2026-12-23, one run a case of the CUDA release `free-breakfast` binary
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
| Water, one root; 5097e8f39, GH200 480GB, `free-breakfast examples/casscf_cubic.toml` | 3.6 s | 0.08 s; — | 1.11 s; 0.18 s | 0.92 s | 1.22 s | — | 4 ms |
| Skew water, (0.7, 0.3), root 1; 5097e8f39, GH200 480GB, `free-breakfast examples/casscf_sa_cubic.toml` | 17.0 s | 0.57 s; 0.14 s | 1.20 s; 0.76 s | 1.13 s | 13.10 s | — | 4 ms |
| Skew water, (0.4, 0.4, 0.2), root 0; 5097e8f39, GH200 480GB, `free-breakfast examples/casscf_sa_equal_cubic.toml` | 17.1 s | 0.11 s; 0.07 s | 1.20 s; 0.56 s | 1.12 s | 13.96 s | — | 4 ms |
| Skew water, β = 3, root 0; 5097e8f39, GH200 480GB, `free-breakfast examples/casscf_dw_cubic.toml` | 28.9 s | 0.80 s; 0.25 s | 1.20 s; 0.83 s | 1.13 s | 12.88 s | 11.73 s | 4 ms |
| Decapentaene, one root, the cubic; 5097e8f39, GH200 480GB, `free-breakfast decapentaene_cubic.toml` | 2392.6 s | 0.53 s; — | 4.95 s; 5.93 s | 26.33 s | 2354.46 s | — | 4 ms |
| Decapentaene, one root, the Hessian; 5097e8f39, GH200 480GB, `free-breakfast decapentaene_hessian.toml` | 11.6 s | 0.53 s; — | 4.88 s; 5.89 s | — | — | — | — |

| Case; commit, card, command | Device charge | Step scratch on gpu0, device: `df_cubic`; `casscf_cubic_response`; `casscf_cubic_roots`; packed | Process peak |
|---|---|---|---|
| Water, one root; 5097e8f39, GH200 480GB, `free-breakfast examples/casscf_cubic.toml` | 137.35 MiB | 7.22 MiB; 7.94 MiB; —; 7.94 MiB | 3558 MiB |
| Skew water, (0.7, 0.3), root 1; 5097e8f39, GH200 480GB, `free-breakfast examples/casscf_sa_cubic.toml` | 142.13 MiB | 11.94 MiB; 12.71 MiB; —; 12.71 MiB | 3564 MiB |
| Skew water, (0.4, 0.4, 0.2), root 0; 5097e8f39, GH200 480GB, `free-breakfast examples/casscf_sa_equal_cubic.toml` | 148.89 MiB | 11.94 MiB; 19.47 MiB; —; 19.47 MiB | 3570 MiB |
| Skew water, β = 3, root 0; 5097e8f39, GH200 480GB, `free-breakfast examples/casscf_dw_cubic.toml` | 183.42 MiB | 11.94 MiB; 12.71 MiB; 54.00 MiB; 54.00 MiB | 3606 MiB |
| Decapentaene, one root, the cubic; 5097e8f39, GH200 480GB, `free-breakfast decapentaene_cubic.toml` | 27.55 GiB | 26.27 GiB; 3.92 GiB; —; 26.27 GiB | 32750 MiB |
| Decapentaene, one root, the Hessian; 5097e8f39, GH200 480GB, `free-breakfast decapentaene_hessian.toml` | 4.13 GiB | —; —; —; 2.85 GiB (`df_hessian`) | 8064 MiB |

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
once by the debug `free-breakfast` binary at `log_level = "debug"`,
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
