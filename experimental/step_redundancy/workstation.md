# The carried step on the workstation

One carried step (both QD states' PC-QD-NEVPT2 gradients and their coupling,
`README.md`, "The path") on each of milestone 146's stand-ins, and full
L-RSB's plan on both of this box's cards (#7110). The blocks between the
`ledger.py` comments are written by `ledger.py table --system <s>` and
`ledger.py plans`; the text around them is by hand.

- **The box:** a Ryzen 5900X (24 threads, 6 of them a run's,
  `host_compute_threads = 6`) shared with other builds, one RTX 3080 (10 GB,
  CUDA) and one gfx1200 (16 GB, HIP). Every run is one run, the release
  binary, under the card's lock, `sync_stages = true`. Seconds beside
  siblings' builds are noisy on the host side; the counts are the evidence.
- **Not comparable** with `redundancy.md`'s seconds: these cards do not stand
  in for an H100's.

## The systems

| `--system` | Reference | x₀ | x₁ | Cap |
|---|---|---|---|---|
| `decapentaene` | SA2-CAS(10,10), `converged.toml` | `tests/data/decapentaene.xyz` | `moved.xyz`, one atom moved 0.02 bohr | default |
| `lrsb-cas10` | SA2-CAS(10,10) from the CAS(12,12) run's natural orbitals | `261213/LRSB_S1_trans.xyz` | `md_step/lrsb_md.xyz`, one 0.5 fs step, the largest atomic move 0.026 Å | 8000 MiB |
| `lrsb-cas8` | SA2-CAS(8,8), the same way | the same | the same | 8000 MiB |
| `psb3` | SA3-CAS(6,6), `psb3_converged.toml` | `close0.xyz`, CASSCF gap 6.0e-2 hartree | `close1.xyz`, gap 1.3e-2 hartree, the largest atomic move 0.12 Å | default |

- The cap is the 3080's. The gfx1200's runs all take its default, 11.65 GiB.
- Every basis is cc-pVDZ with cc-pVDZ-JKFIT. The L-RSB geometry has 530 AOs
  and 2578 aux functions at every active space.
- **`lrsb-cas10` ran on the 3080 alone** (#7131), at f1f255547 with
  `scopes_5410.patch`, which only adds trace scopes.
- **PSB3's step is a long one:** its largest atomic move is 4.7 times
  L-RSB's MD step's, so its iteration counts are not an MD step's. The two
  points are the pair of `psb3_meci/geoms/` farthest from the intersection.
- **The L-RSB start.** `261213/probe/`'s configs name no start,
  and their CAS(12,12) run needed a π start of its own
  (`261213/build_start.py`). `workstation.py` turns
  `261213/02_energy/out`'s active orbitals to their state-averaged natural
  orbitals and takes the middle 10 or 8.

## One step a system

`cold`'s counts are in `workstation.json`. A launch is not counted: no layer
of the binary counts one. "Blocked" is the host's time in a sync. The sampled
peak is the whole card's, every 0.1 s, so it holds the desktop's memory and
the process's context, modules and kernel stacks, which no plan counts.

<!-- ledger.py: summary -->

| `step` | Decapentaene SA2-CAS(10,10), RTX 3080 | Decapentaene SA2-CAS(10,10), gfx1200 | The L-RSB geometry at SA2-CAS(10,10), RTX 3080 | The L-RSB geometry at SA2-CAS(8,8), RTX 3080 | The L-RSB geometry at SA2-CAS(8,8), gfx1200 | PSB3 SA3-CAS(6,6), QD states 0 and 1, RTX 3080 | PSB3 SA3-CAS(6,6), QD states 0 and 1, gfx1200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| The steps' runs, s | 27.23 | 37.74 | 733.95 | 692.44 | 827.58 | 6.06 | 9.55 |
| `execute`, s | 27.21 | 37.69 | 733.76 | 692.27 | 827.37 | 6.70 | 9.52 |
| Blocked in a sync, s | 22.27 | 35.01 | 672.32 | 646.75 | 666.02 | 4.38 | 7.76 |
| Device peak, planned (the plan's total) of the cap | 4.76 GiB of 4.77 GiB | 5.63 GiB of 11.65 GiB | 7.81 GiB of 7.81 GiB | 7.79 GiB of 7.81 GiB | 10.74 GiB of 11.65 GiB | 1.30 GiB of 4.76 GiB | 1.30 GiB of 11.65 GiB |
| Device peak, sampled, MiB (in use before the run) | 6415 (630) | 6630 (57) | 9442 (480) | 9452 (524) | 12302 (57) | 2883 (635) | 2146 (57) |
| CASSCF macro iterations | 3 | 3 | 4 | 4 | 4 | 6 | 6 |
| CASSCF orbital Hessian products | 9 | 9 | 20 | 23 | 23 | 48 | 48 |
| CASSCF J/K calls | 49 | 49 | 142 | 127 | 127 | 149 | 149 |
| CASSCF sigmas in its CI-response solves | 544 | 544 | 1186 | 1244 | 1244 | 2809 | 2809 |
| Z-vector products, state 0, state 1, h_PQ (probe) | 6, 7, 7 (0) | 6, 7, 7 (0) | 10, 10, 13 (0) | 13, 13, 16 (0) | 13, 13, 16 (0) | 25, 25, 31 (0) | 25, 25, 31 (0) |
| Z-vector sigmas in its CI-response solves | 1499 | 1500 | 2192 | 2485 | 2486 | 4625 | 4625 |
| J/K passes, the whole run | 150 | 150 | 295 | 291 | 291 | 371 | 371 |
| Syncs, the whole run | 9494 | 9421 | 118367 | 98697 | 91987 | 13187 | 13185 |
| Load average at the start | 7.4 | 2.4 | 2.8 | 2.6 | 6.3 | 7.1 | 4.0 |
| Claims granted, of the units asked | `EriRows` 976 of 976, 151.13 MiB<br>`LambdaCore` 31 of 31, 138.50 MiB<br>`BMoCorners` 190 of 190, 73.41 MiB<br>`BMoWhole` 1 of 1, 297.85 MiB<br>`GammaStores` 178 of 200, 1.04 GiB<br>`LambdaRest` 0 of 169, 0 B | `EriRows` 976 of 976, 151.13 MiB<br>`LambdaCore` 31 of 31, 138.50 MiB<br>`BMoCorners` 190 of 190, 73.41 MiB<br>`BMoWhole` 1 of 1, 297.85 MiB<br>`GammaStores` 200 of 200, 1.16 GiB<br>`LambdaRest` 169 of 169, 755.05 MiB | `EriRows` 2578 of 2578, 2.71 GiB<br>`LambdaCore` 12 of 88, 375.28 MiB<br>`BMoCorners` 0 of 520, 0 B<br>`BMoWhole` 0 of 1, 0 B<br>`GammaStores` 0 of 530, 0 B<br>`LambdaRest` 0 of 442, 0 B | `EriRows` 2578 of 2578, 2.71 GiB<br>`LambdaCore` 41 of 89, 1.25 GiB<br>`BMoCorners` 0 of 522, 0 B<br>`BMoWhole` 0 of 1, 0 B<br>`GammaStores` 0 of 530, 0 B<br>`LambdaRest` 0 of 441, 0 B | `EriRows` 2578 of 2578, 2.71 GiB<br>`LambdaCore` 89 of 89, 2.72 GiB<br>`BMoCorners` 522 of 522, 1.48 GiB<br>`BMoWhole` 0 of 1, 0 B<br>`GammaStores` 0 of 530, 0 B<br>`LambdaRest` 0 of 441, 0 B | `EriRows` 604 of 604, 36.27 MiB<br>`LambdaCore` 19 of 19, 32.57 MiB<br>`BMoCorners` 118 of 118, 17.34 MiB<br>`BMoWhole` 1 of 1, 70.85 MiB<br>`GammaStores` 124 of 124, 283.42 MiB<br>`LambdaRest` 105 of 105, 179.99 MiB | `EriRows` 604 of 604, 36.27 MiB<br>`LambdaCore` 19 of 19, 32.57 MiB<br>`BMoCorners` 118 of 118, 17.34 MiB<br>`BMoWhole` 1 of 1, 70.85 MiB<br>`GammaStores` 124 of 124, 283.42 MiB<br>`LambdaRest` 105 of 105, 179.99 MiB |
| Commit | `f1f255547` | `f1f255547` | `f1f255547 + scopes_5410.patch` | `f1f255547` | `f1f255547 + scopes_5410.patch` | `f1f255547` | `f1f255547` |

<!-- end: summary -->

**Reading it, on the 3080:**

- **Size a run from its geometry, not its active space.** The L-RSB geometry
  at CAS(8,8) is 25 times decapentaene's CAS(10,10): 692 s against 27 s. Its
  `earlier`, `previous`, `step` and `cold` held the card for 796, 730, 701 and
  852 s, so a four-run path is about 51 minutes of the card. At CAS(10,10) the
  step is 734 s, 1.06 times as long, and the four runs held the card for
  1059, 879, 748 and 898 s, 60 minutes.
- **The step is card-bound on every stand-in on the 3080:** 93 % of the CAS(8,8)
  L-RSB run's seconds, 92 % of the CAS(10,10) one's are blocked in a
  sync, 82 % of decapentaene's and 72 % of PSB3's.
- **At L-RSB's size the class walks backwards lead:** 306 s, 44 % of the
  step at CAS(8,8). Of it 217 s is waits inside 4090 fetches of B's rows and 70 s is the
  drains of Λ's, since this card's plan keeps no row of B in the MO basis
  (`BMoCorners` 0 units) and 41 of Λ's 89 core rows. A wait holds the kernels
  queued before the copy too, so these seconds do not say how much is the
  bus. The gfx1200 holds those rows, waits in no fetch, and still takes
  354 s over the same walks ([`hip.md`](hip.md)). #7114's utilisation
  samples can split it. At CAS(10,10) the walks are 340 s, 46 %: 208 s in
  4450 fetches and 107 s in Λ's drains, with 12 of its 88 core rows held.
  Decapentaene's walks are 26 % and PSB3's 25 %, most of them the
  classes' own reverse.
- **The carried start holds.** The Z-vectors take 13, 13 and 16 products
  against `cold`'s 33, 33 and 35 and a 16-product probe at the L-RSB
  geometry's CAS(8,8), and 10, 10 and 13 against 31, 31 and 34 and a
  14-product probe at its CAS(10,10).
- **The rest row is close to its bar at the L-RSB geometry's CAS(8,8):** 0.98 s of the
  1 s. It is 0.57 s of host work before E[W] backwards' walk, in `cold` too,
  which `scopes_5410.patch` names, and 0.41 s in the Lagrangian before its
  first scope, in `step` alone. The gfx1200's `step` ran with that patch: it
  is the zero of the outputs, 0.50 s. So did the CAS(10,10) runs, where that
  row is 0.59 s and the rest 0.39 s: without the patch they would sum to
  0.99 s, under the bar too.

## Full L-RSB's plan

`--budget-only` of `../step_tolerances/carried_step.toml` on each card, at its
default cap (the free memory less 4 GiB) and at `device_cap_mib = 8000`,
nothing run. The path's two earlier points are zero-filled stand-ins at the
shapes setup names (`../device_lambda/sizing.py`'s), which no byte of a plan
reads.

- **The step's least is 7.46 GiB:** the outputs, the packed scratch
  (`nevpt2_response`'s 6.14 GiB) and the BLAS workspace. The 3080's default
  cap is 4.87 GiB, so its plan is refused. The claims take none of that
  7.46 GiB.
- **At 8000 MiB both cards accept the same plan**, with 364 MiB left for the
  claims: 13 % of B's AO rows, and no row of Λ, B in the MO basis or the Γ
  stores.
- **The gfx1200 at its default cap** holds B's AO rows whole and 48 of Λ's 87
  core rows. Even there, every claim after `LambdaCore` is given nothing.

<!-- ledger.py: plans -->

| Device 0 | RTX 3080, default | RTX 3080, 8000 | gfx1200, default | gfx1200, 8000 |
|---|---:|---:|---:|---:|
| **The plan** | **REFUSED** | **accepted** | **accepted** | **accepted** |
| outputs (sum) | 1.19 GiB | 1.19 GiB | 1.19 GiB | 1.19 GiB |
| scratch (packed) | 6.14 GiB | 6.14 GiB | 6.14 GiB | 6.14 GiB |
| blas workspace | 128.00 MiB | 128.00 MiB | 128.00 MiB | 128.00 MiB |
| remainder | 0 B | 364.18 MiB | 4.18 GiB | 364.18 MiB |
| total | 7.46 GiB | 7.81 GiB | 11.63 GiB | 7.81 GiB |
| cap used | 4.87 GiB | 7.81 GiB | 11.65 GiB | 7.81 GiB |

| Claim, in rank order | Step | RTX 3080, default | RTX 3080, 8000 | gfx1200, default | gfx1200, 8000 |
|---|---|---:|---:|---:|---:|
| `EriRows` | eri | 0 of 2578, 0 B | 338 of 2578, 364.18 MiB | 2578 of 2578, 2.71 GiB | 338 of 2578, 364.18 MiB |
| `LambdaCore` | nevpt2_response | 0 of 87, 0 B | 0 of 87, 0 B | 48 of 87, 1.47 GiB | 0 of 87, 0 B |
| `BMoCorners` | nevpt2_response | 0 of 518, 0 B | 0 of 518, 0 B | 0 of 518, 0 B | 0 of 518, 0 B |
| `BMoWhole` | nevpt2_response | 0 of 1, 0 B | 0 of 1, 0 B | 0 of 1, 0 B | 0 of 1, 0 B |
| `GammaStores` | df_gradient | 0 of 530, 0 B | 0 of 530, 0 B | 0 of 530, 0 B | 0 of 530, 0 B |
| `LambdaRest` | nevpt2_response | 0 of 443, 0 B | 0 of 443, 0 B | 0 of 443, 0 B | 0 of 443, 0 B |

<!-- end: plans -->

## The stages

<!-- ledger.py: decapentaene -->

### Decapentaene SA2-CAS(10,10)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s | share | gfx1200 `cold` calls | s | blocked s | gfx1200 `step` calls | s | blocked s | share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 1 | 0.984 | 0.550 | 1 | 0.844 | 0.555 | 3.1 % | 1 | 1.365 | 0.769 | 1 | 1.327 | 0.742 | 3.5 % |
| The CASSCF | 1 | 3.382 | 3.138 | 1 | 2.461 | 2.252 | 9.0 % | 1 | 4.791 | 4.559 | 1 | 3.487 | 3.292 | 9.2 % |
| H̃'s point: h, B over every pair, F, the Hessian | 1 | 0.409 | 0.366 | 1 | 0.396 | 0.355 | 1.5 % | 1 | 0.771 | 0.725 | 1 | 0.773 | 0.727 | 2.0 % |
| rest: QD forward, H_eff | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| The forward builders: the shared arrays, the rest | 1 | 0.069 | 0.034 | 1 | 0.069 | 0.034 | 0.3 % | 1 | 0.148 | 0.108 | 1 | 0.146 | 0.108 | 0.4 % |
| Each root's `rdm3` | 1 | 0.557 | 0.279 | 1 | 0.547 | 0.277 | 2.0 % | 1 | 0.636 | 0.629 | 1 | 0.636 | 0.629 | 1.7 % |
| The pair's `trans_rdm3` | 1 | 0.128 | 0.125 | 1 | 0.122 | 0.119 | 0.4 % | 1 | 0.167 | 0.165 | 1 | 0.167 | 0.165 | 0.4 % |
| E[W]'s walk forward | 1 | 1.175 | 0.594 | 1 | 1.143 | 0.578 | 4.2 % | 1 | 1.604 | 1.333 | 1 | 1.600 | 1.337 | 4.2 % |
| The class walks backwards | 2 | 7.125 | 5.009 | 2 | 6.950 | 4.881 | 25.5 % | 2 | 12.206 | 11.528 | 2 | 12.206 | 11.527 | 32.3 % |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 2 | 0.572 | 0.571 | 2 | 0.566 | 0.565 | 2.1 % | 2 | 0.620 | 0.619 | 2 | 0.620 | 0.619 | 1.6 % |
| The builders backwards | 3 | 0.232 | 0.120 | 3 | 0.232 | 0.119 | 0.9 % | 3 | 0.143 | 0.127 | 3 | 0.143 | 0.127 | 0.4 % |
| The RDM adjoints: `rdm3_adjoint` | 3 | 3.213 | 3.211 | 3 | 3.159 | 3.157 | 11.6 % | 3 | 3.743 | 3.741 | 3 | 3.746 | 3.744 | 9.9 % |
| E[W] backwards' zero of its outputs: h̄, ȳ, the bars and Λ's host rows | | | | | | | 0.0 % | | | | | | | 0.0 % |
| E[W] backwards' held forward arrays | | | | | | | 0.0 % | | | | | | | 0.0 % |
| E[W] backwards' walk targets | | | | | | | 0.0 % | | | | | | | 0.0 % |
| rest: E[W] backwards | 2 | 0.029 | 0.000 | 2 | 0.028 | 0.000 | 0.1 % | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 0.0 % |
| The state's orbital source, z^c and Φ, right-hand side | 10 | 1.526 | 1.373 | 10 | 1.500 | 1.346 | 5.5 % | 10 | 1.627 | 1.602 | 10 | 1.713 | 1.688 | 4.5 % |
| The Lagrangian's Z-vector | 2 | 7.889 | 7.046 | 2 | 2.505 | 2.350 | 9.2 % | 2 | 8.322 | 7.825 | 2 | 2.820 | 2.664 | 7.5 % |
| The Lagrangian's symmetry gate | 2 | 2.186 | 2.082 | 2 | 0.000 | 0.000 | 0.0 % | 2 | 3.366 | 3.259 | 2 | 0.000 | 0.000 | 0.0 % |
| h_PQ's orbital source, z^c and Φ, right-hand side | 5 | 0.895 | 0.814 | 5 | 0.889 | 0.807 | 3.3 % | 5 | 1.044 | 1.027 | 5 | 1.089 | 1.071 | 2.9 % |
| h_PQ's Z-vector | 1 | 2.876 | 2.689 | 1 | 1.344 | 1.260 | 4.9 % | 1 | 3.203 | 3.015 | 1 | 1.504 | 1.424 | 4.0 % |
| h_PQ's symmetry gate | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| rest: h_PQ lagrangian | 1 | 0.164 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| D^PT2's second forward walk of the diagonal pairs' kets | 1 | 0.503 | 0.159 | 1 | 0.501 | 0.158 | 1.8 % | 1 | 0.938 | 0.800 | 1 | 0.932 | 0.801 | 2.5 % |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 2 | 0.155 | 0.155 | 2 | 0.156 | 0.155 | 0.6 % | 2 | 0.099 | 0.098 | 2 | 0.099 | 0.098 | 0.3 % |
| rest: lagrangian | 1 | 0.001 | 0.001 | 1 | 0.025 | 0.001 | 0.1 % | 1 | 0.001 | 0.001 | 1 | 0.026 | 0.001 | 0.1 % |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1 | 0.033 | 0.000 | 1 | 0.033 | 0.000 | 0.1 % | 1 | 0.029 | 0.000 | 1 | 0.031 | 0.000 | 0.1 % |
| The derivative passes' prelude: J/K at the point | 1 | 0.163 | 0.157 | 1 | 0.167 | 0.161 | 0.6 % | 1 | 0.257 | 0.250 | 1 | 0.263 | 0.256 | 0.7 % |
| The derivative pass, an adjoint each | 1 | 3.339 | 3.090 | 1 | 3.388 | 3.136 | 12.4 % | 1 | 4.162 | 3.966 | 1 | 4.189 | 3.990 | 11.1 % |
| rest: df_gradient | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| densities | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| The one-electron gradient, host | 1 | 0.153 | 0.000 | 1 | 0.156 | 0.000 | 0.6 % | 1 | 0.167 | 0.000 | 1 | 0.168 | 0.000 | 0.4 % |
| The host sum: `gradient`'s metric terms | 2 | 0.017 | 0.000 | 2 | 0.015 | 0.000 | 0.1 % | 2 | 0.020 | 0.000 | 2 | 0.018 | 0.000 | 0.0 % |
| rest: gradient | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| The host sum: `nac`'s one-electron terms | 1 | 0.028 | 0.000 | 1 | 0.029 | 0.000 | 0.1 % | 1 | 0.033 | 0.000 | 1 | 0.033 | 0.000 | 0.1 % |
| rest: nac | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| **Sum** | | **37.804** | **31.561** | | **27.227** | **22.265** | | | **49.463** | **46.147** | | **37.736** | **35.011** | |

Acceptance, RTX 3080:

- `cold`: the named rows sum to the steps' runs within 0.226 s (the rest rows), against 1.0 s: pass
- `step`: the named rows sum to the steps' runs within 0.086 s (the rest rows), against 1.0 s: pass
- `cold`: the derivative pass's three rows sum to its 3.339 s within 0.017 s (its rest row), against 1.0 s: pass
- `step`: the derivative pass's three rows sum to its 3.388 s within 0.017 s (its rest row), against 1.0 s: pass
- `step`'s QD energies [-386.96211255253604, -386.796776359213] against `cold`'s [-386.96211255278894, -386.7967763592588]: max |ΔE| 2.53e-10 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- `step`'s gradients, both states, against `cold`'s: max |Δg| 1.46e-07 hartree/bohr against 1e-06: pass
- `step`'s coupling against `cold`'s, its sign aligned (same): largest |Δ| 8.21e-08 of `cold`'s largest component, 3.2777e-01, against 1e-06: pass

Acceptance, gfx1200:

- `cold`: the named rows sum to the steps' runs within 0.031 s (the rest rows), against 1.0 s: pass
- `step`: the named rows sum to the steps' runs within 0.058 s (the rest rows), against 1.0 s: pass
- `cold`: the derivative pass's three rows sum to its 4.162 s within 0.018 s (its rest row), against 1.0 s: pass
- `step`: the derivative pass's three rows sum to its 4.188 s within 0.018 s (its rest row), against 1.0 s: pass
- `step`'s QD energies [-386.9621125525375, -386.7967763591932] against `cold`'s [-386.96211255278376, -386.79677635926316]: max |ΔE| 2.46e-10 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- `step`'s gradients, both states, against `cold`'s: max |Δg| 1.47e-07 hartree/bohr against 1e-06: pass
- `step`'s coupling against `cold`'s, its sign aligned (same): largest |Δ| 8.23e-08 of `cold`'s largest component, 3.2777e-01, against 1e-06: pass
- `cold`, gfx1200 against RTX 3080: max |Δg| 4.31e-10 hartree/bohr against 1e-06, the coupling's largest |Δ| 2.79e-09 of its largest component against 1e-06; max |ΔE| 5.17e-12 hartree, not gated: pass
- `step`, gfx1200 against RTX 3080: max |Δg| 1.08e-09 hartree/bohr against 1e-06, the coupling's largest |Δ| 3.22e-10 of its largest component against 1e-06; max |ΔE| 1.98e-11 hartree, not gated: pass

<!-- end: decapentaene -->

<!-- ledger.py: psb3 -->

### PSB3 SA3-CAS(6,6), QD states 0 and 1

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s | share | gfx1200 `cold` calls | s | blocked s | gfx1200 `step` calls | s | blocked s | share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 1 | 0.533 | 0.231 | 1 | 0.367 | 0.204 | 6.1 % | 1 | 0.854 | 0.338 | 1 | 0.869 | 0.343 | 9.1 % |
| The CASSCF | 1 | 2.241 | 1.080 | 1 | 1.499 | 1.066 | 24.7 % | 1 | 1.753 | 1.478 | 1 | 1.782 | 1.495 | 18.7 % |
| H̃'s point: h, B over every pair, F, the Hessian | 1 | 0.061 | 0.050 | 1 | 0.062 | 0.050 | 1.0 % | 1 | 0.114 | 0.101 | 1 | 0.113 | 0.101 | 1.2 % |
| rest: QD forward, H_eff | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| The forward builders: the shared arrays, the rest | 1 | 0.018 | 0.008 | 1 | 0.017 | 0.008 | 0.3 % | 1 | 0.041 | 0.030 | 1 | 0.042 | 0.030 | 0.4 % |
| Each root's `rdm3` | 1 | 0.002 | 0.001 | 1 | 0.002 | 0.001 | 0.0 % | 1 | 0.002 | 0.001 | 1 | 0.002 | 0.001 | 0.0 % |
| The pair's `trans_rdm3` | 1 | 0.002 | 0.001 | 1 | 0.002 | 0.001 | 0.0 % | 1 | 0.001 | 0.001 | 1 | 0.001 | 0.001 | 0.0 % |
| E[W]'s walk forward | 1 | 0.322 | 0.210 | 1 | 0.321 | 0.212 | 5.3 % | 1 | 0.343 | 0.229 | 1 | 0.343 | 0.231 | 3.6 % |
| The class walks backwards | 2 | 1.511 | 1.133 | 2 | 1.511 | 1.141 | 24.9 % | 2 | 2.745 | 2.501 | 2 | 2.761 | 2.529 | 28.9 % |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 2 | 0.004 | 0.002 | 2 | 0.004 | 0.002 | 0.1 % | 2 | 0.003 | 0.002 | 2 | 0.003 | 0.002 | 0.0 % |
| The builders backwards | 3 | 0.016 | 0.010 | 3 | 0.015 | 0.011 | 0.2 % | 3 | 0.041 | 0.037 | 3 | 0.042 | 0.037 | 0.4 % |
| The RDM adjoints: `rdm3_adjoint` | 3 | 0.006 | 0.005 | 3 | 0.006 | 0.005 | 0.1 % | 3 | 0.005 | 0.004 | 3 | 0.005 | 0.004 | 0.1 % |
| E[W] backwards' zero of its outputs: h̄, ȳ, the bars and Λ's host rows | | | | | | | 0.0 % | | | | | | | 0.0 % |
| E[W] backwards' held forward arrays | | | | | | | 0.0 % | | | | | | | 0.0 % |
| E[W] backwards' walk targets | | | | | | | 0.0 % | | | | | | | 0.0 % |
| rest: E[W] backwards | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 0.0 % | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 0.0 % |
| The state's orbital source, z^c and Φ, right-hand side | 10 | 0.166 | 0.157 | 10 | 0.165 | 0.157 | 2.7 % | 10 | 0.232 | 0.223 | 10 | 0.235 | 0.225 | 2.5 % |
| The Lagrangian's Z-vector | 2 | 2.010 | 1.036 | 2 | 0.796 | 0.558 | 13.1 % | 2 | 1.931 | 1.467 | 2 | 1.001 | 0.781 | 10.5 % |
| The Lagrangian's symmetry gate | 2 | 0.297 | 0.258 | 2 | 0.000 | 0.000 | 0.0 % | 2 | 0.430 | 0.399 | 2 | 0.000 | 0.000 | 0.0 % |
| h_PQ's orbital source, z^c and Φ, right-hand side | 5 | 0.105 | 0.099 | 5 | 0.106 | 0.100 | 1.8 % | 5 | 0.146 | 0.140 | 5 | 0.148 | 0.142 | 1.5 % |
| h_PQ's Z-vector | 1 | 0.688 | 0.474 | 1 | 0.473 | 0.340 | 7.8 % | 1 | 0.875 | 0.674 | 1 | 0.602 | 0.473 | 6.3 % |
| h_PQ's symmetry gate | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| rest: h_PQ lagrangian | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| D^PT2's second forward walk of the diagonal pairs' kets | 1 | 0.112 | 0.094 | 1 | 0.112 | 0.094 | 1.8 % | 1 | 0.114 | 0.084 | 1 | 0.114 | 0.084 | 1.2 % |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 2 | 0.009 | 0.008 | 2 | 0.009 | 0.008 | 0.1 % | 2 | 0.009 | 0.009 | 2 | 0.010 | 0.009 | 0.1 % |
| rest: lagrangian | 1 | 0.000 | 0.000 | 1 | 0.005 | 0.000 | 0.1 % | 1 | 0.001 | 0.001 | 1 | 0.006 | 0.001 | 0.1 % |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1 | 0.010 | 0.000 | 1 | 0.010 | 0.000 | 0.2 % | 1 | 0.009 | 0.000 | 1 | 0.009 | 0.000 | 0.1 % |
| The derivative passes' prelude: J/K at the point | 1 | 0.025 | 0.022 | 1 | 0.023 | 0.021 | 0.4 % | 1 | 0.035 | 0.033 | 1 | 0.035 | 0.033 | 0.4 % |
| The derivative pass, an adjoint each | 1 | 0.464 | 0.394 | 1 | 0.467 | 0.398 | 7.7 % | 1 | 1.338 | 1.238 | 1 | 1.345 | 1.242 | 14.1 % |
| rest: df_gradient | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| densities | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| The one-electron gradient, host | 1 | 0.058 | 0.000 | 1 | 0.060 | 0.000 | 1.0 % | 1 | 0.058 | 0.000 | 1 | 0.062 | 0.000 | 0.7 % |
| The host sum: `gradient`'s metric terms | 2 | 0.008 | 0.000 | 2 | 0.012 | 0.000 | 0.2 % | 2 | 0.009 | 0.000 | 2 | 0.008 | 0.000 | 0.1 % |
| rest: gradient | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| The host sum: `nac`'s one-electron terms | 1 | 0.013 | 0.000 | 1 | 0.013 | 0.000 | 0.2 % | 1 | 0.014 | 0.000 | 1 | 0.014 | 0.000 | 0.1 % |
| rest: nac | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| **Sum** | | **8.683** | **5.273** | | **6.057** | **4.379** | | | **11.105** | **8.988** | | **9.553** | **7.763** | |

Acceptance, RTX 3080:

- `cold`: the named rows sum to the steps' runs within 0.011 s (the rest rows), against 1.0 s: pass
- `step`: the named rows sum to the steps' runs within 0.016 s (the rest rows), against 1.0 s: pass
- `cold`: the derivative pass's three rows sum to its 0.464 s within 0.007 s (its rest row), against 1.0 s: pass
- `step`: the derivative pass's three rows sum to its 0.467 s within 0.007 s (its rest row), against 1.0 s: pass
- `step`'s QD energies [-248.9504460491589, -248.9108214458905, -248.78184204694162] against `cold`'s [-248.9504460491267, -248.91082144591692, -248.78184204696984]: max |ΔE| 3.22e-11 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- `step`'s gradients, both states, against `cold`'s: max |Δg| 5.37e-08 hartree/bohr against 1e-06: pass
- `step`'s coupling against `cold`'s, its sign aligned (same): largest |Δ| 5.70e-08 of `cold`'s largest component, 4.1549e-01, against 1e-06: pass

Acceptance, gfx1200:

- `cold`: the named rows sum to the steps' runs within 0.011 s (the rest rows), against 1.0 s: pass
- `step`: the named rows sum to the steps' runs within 0.015 s (the rest rows), against 1.0 s: pass
- `cold`: the derivative pass's three rows sum to its 1.338 s within 0.008 s (its rest row), against 1.0 s: pass
- `step`: the derivative pass's three rows sum to its 1.345 s within 0.009 s (its rest row), against 1.0 s: pass
- `step`'s QD energies [-248.95044604916055, -248.9108214458911, -248.78184204694202] against `cold`'s [-248.9504460491281, -248.91082144591783, -248.7818420469708]: max |ΔE| 3.25e-11 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- `step`'s gradients, both states, against `cold`'s: max |Δg| 5.37e-08 hartree/bohr against 1e-06: pass
- `step`'s coupling against `cold`'s, its sign aligned (same): largest |Δ| 5.73e-08 of `cold`'s largest component, 4.1549e-01, against 1e-06: pass
- `cold`, gfx1200 against RTX 3080: max |Δg| 4.92e-12 hartree/bohr against 1e-06, the coupling's largest |Δ| 3.78e-10 of its largest component against 1e-06; max |ΔE| 1.39e-12 hartree, not gated: pass
- `step`, gfx1200 against RTX 3080: max |Δg| 4.68e-11 hartree/bohr against 1e-06, the coupling's largest |Δ| 8.14e-10 of its largest component against 1e-06; max |ΔE| 1.65e-12 hartree, not gated: pass

<!-- end: psb3 -->

<!-- ledger.py: lrsb-cas10 -->

### The L-RSB geometry at SA2-CAS(10,10)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s | share |
|---|---:|---:|---:|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 1 | 19.971 | 16.089 | 1 | 19.843 | 15.988 | 2.7 % |
| The CASSCF | 1 | 62.999 | 61.726 | 1 | 49.945 | 48.756 | 6.8 % |
| H̃'s point: h, B over every pair, F, the Hessian | 1 | 12.373 | 11.547 | 1 | 12.327 | 11.515 | 1.7 % |
| rest: QD forward, H_eff | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| The forward builders: the shared arrays, the rest | 1 | 1.322 | 0.592 | 1 | 1.242 | 0.612 | 0.2 % |
| Each root's `rdm3` | 1 | 0.574 | 0.279 | 1 | 0.577 | 0.281 | 0.1 % |
| The pair's `trans_rdm3` | 1 | 0.123 | 0.121 | 1 | 0.122 | 0.120 | 0.0 % |
| E[W]'s walk forward | 1 | 54.005 | 50.732 | 1 | 53.984 | 50.586 | 7.4 % |
| The class walks backwards | 2 | 339.207 | 314.716 | 2 | 340.112 | 314.260 | 46.3 % |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 2 | 0.596 | 0.594 | 2 | 0.600 | 0.598 | 0.1 % |
| The builders backwards | 3 | 4.781 | 2.413 | 3 | 6.590 | 2.413 | 0.9 % |
| The RDM adjoints: `rdm3_adjoint` | 3 | 3.289 | 3.287 | 3 | 3.286 | 3.283 | 0.4 % |
| E[W] backwards' zero of its outputs: h̄, ȳ, the bars and Λ's host rows | 2 | 0.594 | 0.000 | 2 | 0.592 | 0.000 | 0.1 % |
| E[W] backwards' held forward arrays | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 0.0 % |
| E[W] backwards' walk targets | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 0.0 % |
| rest: E[W] backwards | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 0.0 % |
| The state's orbital source, z^c and Φ, right-hand side | 10 | 54.862 | 51.392 | 10 | 56.283 | 51.298 | 7.7 % |
| The Lagrangian's Z-vector | 2 | 114.620 | 112.842 | 2 | 34.989 | 34.408 | 4.8 % |
| The Lagrangian's symmetry gate | 2 | 37.421 | 36.083 | 2 | 0.000 | 0.000 | 0.0 % |
| h_PQ's orbital source, z^c and Φ, right-hand side | 5 | 30.316 | 28.510 | 5 | 30.299 | 28.502 | 4.1 % |
| h_PQ's Z-vector | 1 | 51.326 | 50.529 | 1 | 21.820 | 21.482 | 3.0 % |
| h_PQ's symmetry gate | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| rest: h_PQ lagrangian | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| D^PT2's second forward walk of the diagonal pairs' kets | 1 | 1.073 | 0.563 | 1 | 1.038 | 0.547 | 0.1 % |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 2 | 0.848 | 0.845 | 2 | 0.852 | 0.849 | 0.1 % |
| rest: lagrangian | 1 | 0.004 | 0.002 | 1 | 0.390 | 0.002 | 0.1 % |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1 | 0.003 | 0.000 | 1 | 0.004 | 0.000 | 0.0 % |
| The derivative passes' prelude: J/K at the point | 1 | 3.006 | 2.959 | 1 | 3.048 | 2.998 | 0.4 % |
| The derivative pass, an adjoint each | 1 | 93.495 | 83.877 | 1 | 93.700 | 83.820 | 12.8 % |
| rest: df_gradient | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| densities | 1 | 0.001 | 0.000 | 1 | 0.001 | 0.000 | 0.0 % |
| The one-electron gradient, host | 1 | 2.076 | 0.000 | 1 | 1.956 | 0.000 | 0.3 % |
| The host sum: `gradient`'s metric terms | 2 | 0.141 | 0.000 | 2 | 0.134 | 0.000 | 0.0 % |
| rest: gradient | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| The host sum: `nac`'s one-electron terms | 1 | 0.229 | 0.000 | 1 | 0.221 | 0.000 | 0.0 % |
| rest: nac | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| **Sum** | | **889.256** | **829.698** | | **733.952** | **672.320** | |

Acceptance, RTX 3080:

- `cold`: the named rows sum to the steps' runs within 0.008 s (the rest rows), against 1.0 s: pass
- `step`: the named rows sum to the steps' runs within 0.394 s (the rest rows), against 1.0 s: pass
- `cold`: the derivative pass's three rows sum to its 93.495 s within 0.149 s (its rest row), against 1.0 s: pass
- `step`: the derivative pass's three rows sum to its 93.700 s within 0.155 s (its rest row), against 1.0 s: pass
- `step`'s QD energies [-987.5962795411783, -987.5259108959273] against `cold`'s [-987.5962795410038, -987.5259108957304]: max |ΔE| 1.97e-10 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- `step`'s gradients, both states, against `cold`'s: max |Δg| 1.25e-07 hartree/bohr against 1e-06: pass
- `step`'s coupling against `cold`'s, its sign aligned (flipped): largest |Δ| 4.81e-08 of `cold`'s largest component, 3.9340e-01, against 1e-06: pass

<!-- end: lrsb-cas10 -->

<!-- ledger.py: lrsb-cas8 -->

### The L-RSB geometry at SA2-CAS(8,8)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s | share | gfx1200 `cold` calls | s | blocked s | gfx1200 `step` calls | s | blocked s | share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 1 | 19.958 | 16.111 | 1 | 19.708 | 15.904 | 2.8 % | 1 | 20.123 | 16.018 | 1 | 20.153 | 15.987 | 2.4 % |
| The CASSCF | 1 | 64.220 | 63.116 | 1 | 49.096 | 48.181 | 7.1 % | 1 | 113.137 | 111.889 | 1 | 86.329 | 85.276 | 10.4 % |
| H̃'s point: h, B over every pair, F, the Hessian | 1 | 11.657 | 10.870 | 1 | 11.615 | 10.844 | 1.7 % | 1 | 22.524 | 21.670 | 1 | 22.485 | 21.645 | 2.7 % |
| rest: QD forward, H_eff | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| The forward builders: the shared arrays, the rest | 1 | 1.281 | 0.598 | 1 | 1.288 | 0.598 | 0.2 % | 1 | 2.386 | 1.752 | 1 | 2.372 | 1.750 | 0.3 % |
| Each root's `rdm3` | 1 | 0.019 | 0.017 | 1 | 0.019 | 0.017 | 0.0 % | 1 | 0.017 | 0.015 | 1 | 0.017 | 0.015 | 0.0 % |
| The pair's `trans_rdm3` | 1 | 0.006 | 0.005 | 1 | 0.006 | 0.005 | 0.0 % | 1 | 0.005 | 0.004 | 1 | 0.005 | 0.004 | 0.0 % |
| E[W]'s walk forward | 1 | 51.943 | 49.366 | 1 | 51.540 | 49.111 | 7.4 % | 1 | 49.096 | 46.830 | 1 | 49.002 | 46.743 | 5.9 % |
| The class walks backwards | 2 | 307.197 | 291.825 | 2 | 306.019 | 290.832 | 44.2 % | 2 | 354.260 | 222.155 | 2 | 353.810 | 222.025 | 42.8 % |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 2 | 0.011 | 0.010 | 2 | 0.011 | 0.010 | 0.0 % | 2 | 0.013 | 0.013 | 2 | 0.013 | 0.013 | 0.0 % |
| The builders backwards | 3 | 4.704 | 2.325 | 3 | 4.649 | 2.313 | 0.7 % | 3 | 5.144 | 3.061 | 3 | 5.136 | 3.066 | 0.6 % |
| The RDM adjoints: `rdm3_adjoint` | 3 | 0.083 | 0.082 | 3 | 0.083 | 0.082 | 0.0 % | 3 | 0.097 | 0.096 | 3 | 0.097 | 0.096 | 0.0 % |
| E[W] backwards' zero of its outputs: h̄, ȳ, the bars and Λ's host rows | | | | | | | 0.0 % | | | | 2 | 0.504 | 0.000 | 0.1 % |
| E[W] backwards' held forward arrays | | | | | | | 0.0 % | | | | 2 | 0.000 | 0.000 | 0.0 % |
| E[W] backwards' walk targets | | | | | | | 0.0 % | | | | 2 | 0.000 | 0.000 | 0.0 % |
| rest: E[W] backwards | 2 | 0.564 | 0.000 | 2 | 0.569 | 0.000 | 0.1 % | 2 | 0.504 | 0.000 | 2 | 0.000 | 0.000 | 0.0 % |
| The state's orbital source, z^c and Φ, right-hand side | 10 | 53.338 | 49.992 | 10 | 53.573 | 50.135 | 7.7 % | 10 | 67.916 | 64.888 | 10 | 67.930 | 64.931 | 8.2 % |
| The Lagrangian's Z-vector | 2 | 114.883 | 113.257 | 2 | 40.845 | 40.303 | 5.9 % | 2 | 119.667 | 118.232 | 2 | 42.611 | 42.127 | 5.1 % |
| The Lagrangian's symmetry gate | 2 | 30.970 | 30.032 | 2 | 0.000 | 0.000 | 0.0 % | 2 | 40.067 | 39.190 | 2 | 0.000 | 0.000 | 0.0 % |
| h_PQ's orbital source, z^c and Φ, right-hand side | 5 | 29.507 | 27.445 | 5 | 29.154 | 27.456 | 4.2 % | 5 | 37.160 | 35.619 | 5 | 37.187 | 35.659 | 4.5 % |
| h_PQ's Z-vector | 1 | 51.405 | 50.228 | 1 | 24.474 | 24.174 | 3.5 % | 1 | 51.331 | 50.725 | 1 | 25.580 | 25.292 | 3.1 % |
| h_PQ's symmetry gate | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| rest: h_PQ lagrangian | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| D^PT2's second forward walk of the diagonal pairs' kets | 1 | 0.560 | 0.439 | 1 | 0.529 | 0.410 | 0.1 % | 1 | 0.510 | 0.372 | 1 | 0.503 | 0.363 | 0.1 % |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 2 | 0.723 | 0.721 | 2 | 0.725 | 0.723 | 0.1 % | 2 | 0.666 | 0.663 | 2 | 0.659 | 0.656 | 0.1 % |
| rest: lagrangian | 1 | 0.004 | 0.002 | 1 | 0.411 | 0.002 | 0.1 % | 1 | 0.003 | 0.002 | 1 | 0.393 | 0.002 | 0.0 % |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1 | 0.003 | 0.000 | 1 | 0.003 | 0.000 | 0.0 % | 1 | 0.113 | 0.000 | 1 | 0.113 | 0.000 | 0.0 % |
| The derivative passes' prelude: J/K at the point | 1 | 2.570 | 2.516 | 1 | 2.563 | 2.531 | 0.4 % | 1 | 3.294 | 3.264 | 1 | 3.301 | 3.272 | 0.4 % |
| The derivative pass, an adjoint each | 1 | 95.572 | 84.981 | 1 | 93.024 | 83.120 | 13.4 % | 1 | 107.064 | 97.129 | 1 | 106.973 | 97.100 | 12.9 % |
| rest: df_gradient | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| densities | 1 | 0.002 | 0.000 | 1 | 0.001 | 0.000 | 0.0 % | 1 | 0.001 | 0.000 | 1 | 0.001 | 0.000 | 0.0 % |
| The one-electron gradient, host | 1 | 2.024 | 0.000 | 1 | 2.160 | 0.000 | 0.3 % | 1 | 2.001 | 0.000 | 1 | 2.035 | 0.000 | 0.2 % |
| The host sum: `gradient`'s metric terms | 2 | 0.137 | 0.000 | 2 | 0.144 | 0.000 | 0.0 % | 2 | 0.143 | 0.000 | 2 | 0.143 | 0.000 | 0.0 % |
| rest: gradient | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| The host sum: `nac`'s one-electron terms | 1 | 0.221 | 0.000 | 1 | 0.233 | 0.000 | 0.0 % | 1 | 0.230 | 0.000 | 1 | 0.230 | 0.000 | 0.0 % |
| rest: nac | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| **Sum** | | **843.561** | **793.938** | | **692.445** | **646.751** | | | **997.475** | **833.590** | | **827.583** | **666.025** | |

Acceptance, RTX 3080:

- `cold`: the named rows sum to the steps' runs within 0.570 s (the rest rows), against 1.0 s: pass
- `step`: the named rows sum to the steps' runs within 0.983 s (the rest rows), against 1.0 s: pass
- `cold`: the derivative pass's three rows sum to its 95.572 s within 0.155 s (its rest row), against 1.0 s: pass
- `step`: the derivative pass's three rows sum to its 93.024 s within 0.156 s (its rest row), against 1.0 s: pass
- `step`'s QD energies [-987.595412968773, -987.5276220295107] against `cold`'s [-987.5954129680769, -987.5276220290534]: max |ΔE| 6.96e-10 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- `step`'s gradients, both states, against `cold`'s: max |Δg| 6.13e-08 hartree/bohr against 1e-06: pass
- `step`'s coupling against `cold`'s, its sign aligned (flipped): largest |Δ| 9.41e-08 of `cold`'s largest component, 4.0500e-01, against 1e-06: pass

Acceptance, gfx1200:

- `cold`: the named rows sum to the steps' runs within 0.621 s (the rest rows), against 1.0 s: pass
- `step`: the named rows sum to the steps' runs within 0.507 s (the rest rows), against 1.0 s: pass
- `cold`: the derivative pass's three rows sum to its 107.064 s within 0.156 s (its rest row), against 1.0 s: pass
- `step`: the derivative pass's three rows sum to its 106.973 s within 0.154 s (its rest row), against 1.0 s: pass
- `step`'s QD energies [-987.5954129687743, -987.5276220295101] against `cold`'s [-987.5954129680671, -987.527622029055]: max |ΔE| 7.07e-10 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- `step`'s gradients, both states, against `cold`'s: max |Δg| 6.13e-08 hartree/bohr against 1e-06: pass
- `step`'s coupling against `cold`'s, its sign aligned (same): largest |Δ| 9.48e-08 of `cold`'s largest component, 4.0500e-01, against 1e-06: pass
- `cold`, gfx1200 against RTX 3080: max |Δg| 1.57e-10 hartree/bohr against 1e-06, the coupling's largest |Δ| 7.09e-10 of its largest component against 1e-06; max |ΔE| 9.78e-12 hartree, not gated: pass
- `step`, gfx1200 against RTX 3080: max |Δg| 8.49e-11 hartree/bohr against 1e-06, the coupling's largest |Δ| 1.19e-09 of its largest component against 1e-06; max |ΔE| 1.36e-12 hartree, not gated: pass

<!-- end: lrsb-cas8 -->

## Verdict

This page measures the base and tries no lever, so no row is ported.

| Row | Verdict |
|---|---|
| Decapentaene, PSB3 and the L-RSB geometry at CAS(8,8) on the 3080 | usable: every acceptance line passes, at 29, 7 and 701 s of the card a step |
| The L-RSB geometry at CAS(10,10) on the 3080 | usable: every acceptance line passes, at 748 s of the card a step |
| Full L-RSB on the 3080 | plans only with a written cap: 7.46 GiB is its least, over the default cap's 4.87 GiB |
| Full L-RSB on the gfx1200 | plans at the default cap |

The gfx1200's columns are read in [`hip.md`](hip.md).

## Milestone 154's ports, in whole steps

**The ports take 2.8 % off decapentaene's carried step and 3.7 % off PSB3's:
24.11 → 23.44 s and 5.98 → 5.76 s (#7761). On the L-RSB geometry they take at
most 1.3 s of 659, 0.2 %; that step falls to 585 s, 11.2 %, by #7425, which is
not theirs (#7762, [below](#the-l-rsb-geometry)).** The sigma they make cheaper was
8.2 % and 4.3 % of a step, so a faster product alone could save no more than
that; fewer CI iterations save the solver's own time too. Every bar holds: `step` against `cold`, and `cold` after against
`cold` before. The macro iterations, J/K passes and Z-vector products did not
move.

```bash
python3 experimental/step_redundancy/ports.py run --system psb3 --before FBF
python3 experimental/step_redundancy/ports.py trace --system psb3 --before FBF
uv run --group tools python experimental/step_redundancy/ports.py table
```

`lrsb-cas10` and `plans` take `--lrsb`, as `ledger.py`'s do.

**What ran.** `FBF` is the release binary of 281f7f22d, where the milestone was
made; "after" is `main` at 0164d200c with the ports in. One RTX 3080, CUDA, one
run each, under the card's lock, 2027-01-01. HIP was not run. Both sides are
carried from one CASSCF at x₀, the "before" binary's. PSB3's runs were in one
window with the builds on the box held back, and so were decapentaene's.

- **No build is known to have run beside a quoted second.** Decapentaene's
  window, the traces and the overlap's were watched every second, and nothing
  built in them. PSB3's was checked at its end alone. One `cargo doc` is known
  to have run in it, for about 7 s during `previous` over cc-pVDZ-no-H-p,
  00:35:11 to 00:35:16 UTC. None of that run's seconds are quoted, so it was
  not repeated.
- **The noise.** The stages that no change touches differ by at most 0.010 s
  between PSB3's two `step` runs and by at most 0.025 s between decapentaene's.
- **The sigma's seconds are its kernels' own,** from a second run of each `step`
  under `nsys`, since the binary has no scope on it. Its share is over the
  untraced run's seconds.

**Reading it:**

- **Decapentaene's 0.67 s** is 0.42 off the CASSCF, 0.32 of it in the CI
  solves, and 0.29 off the three Z-vectors. A sigma's kernels take 1.23× less,
  and the response's CG takes 9 % fewer sweeps.
- **PSB3's 0.22 s is all in the CI solves,** which fall by 0.27 s. Its orbital
  steps and Z-vectors gain nothing: 0.04 s slower together.
- **At CAS(6,6) the sigma over the pivots is the slower one,** a miss:
  0.032 → 0.042 ms a product. Its gemm is too small to matter there, and σ from
  G, which reads the other determinants through the interpolation, takes twice
  as long. The 8 % fewer products do not pay for it: 0.255 → 0.307 s, and
  0.037 s of put-backs besides.
- **The CI solves' saving is not the ports' alone.** The logged CI iterations
  fall from 126 to 51 and from 142 to 66. #7754 keeps the solve in the
  singlets, and #7775, outside the milestone, takes the spin penalty out of its
  diagonal. On a GH200 a warm decapentaene solve went 78 → 47 by the first and 47 → 35 by the
  second ([`casscf.md`](../../docs/measured/casscf.md), "The CI kept in the
  singlets"). These runs do not separate them.
- **The opt-in ports save more than the sigma's,** each on its own against the
  "after" step or energy, and none was run with another:
  - *No p on hydrogen* (#7731): 21.9 % off decapentaene's step and 13.3 % off
    PSB3's. It is another model chemistry
    ([`../step_basis/`](../step_basis/README.md)).
  - *No coupling, and one QD overlap in its place* (#7728, #7760): 25.8 % and
    20.2 %. The overlap is 0.129 and 0.011 s on the host, by
    [`../step_state_overlap/`](../step_state_overlap/README.md)'s functions
    over the eigenvectors `nevpt2_response.json` now carries. No step calls
    `qd::state_overlaps`; on this card it takes 0.009 s on decapentaene, and
    0.016 s for the two points' orbitals
    ([`nevpt2_gradient.md`](../../docs/measured/nevpt2_gradient.md)). It was
    not timed on PSB3.
  - *`naf_threshold = 1e-3`* (#7733): 6.6 % and 4.8 % off the NEVPT2 energy
    step, the projection counted. It saves nothing of a carried step, which
    refuses it.
- **"Before" is blank** where 281f7f22d has no such switch or set.

**What else is in "after".** 281f7f22d..0164d200c is 111 commits. The
milestone's are #7429, #7431, #7728, #7731, #7733, #7754 to #7760, #7787, #6760
and #6761. The others that touch code this step runs:

| Issue | Commits | What it can move here |
|---|---|---|
| #7775, no spin penalty in the singlets' diagonal | effd9644c, 8cd89490c | The CI iterations, above |
| #7750, every CI solve's cap is 3500 iterations | 0f30cee28 | Nothing: no solve here reached the old cap |
| #7425, the streamed walks' copies beside the gemms | 96ac3c253, f0ff8f000 | The class walks, which did not move: 5.669 → 5.694 s and 1.188 → 1.199 s. Their fetches and drains take under 1 ms on these two |
| #7427, the carried start over up to four points | ec3e426ad, faaec1738, 35e3fb83b | Nothing: the path carries two points, whose start is unchanged |
| #7250, #7271, the Lagrangian's pieces callable from CASPT2 | 8e415e485, 932955aa3 | No stage of the Lagrangian but the Z-vectors moved |
| #7790 to #7793, checks on leases, tenants and devices | 6d9c9b0b6, 12d0e1d5f, cb8af54d6, 327ef62d0 | Host checks, not seen |
| #7736, #7778, #7779, the run's record and refusals at setup | e6afdebf8, 3d063c0ed, 46ba4c5a5, 11efed633 | Nothing |

The rest is CASPT2's gradient (#7234 to #7273), the CASSCF and NEVPT2 cubics
(#7716, #7747, #7749, #7753, #7772, #7773, #7780, #7781) and the records of
#7659 and #7746, which this step does not run, and c6675c6c4, a test's counts.

### The L-RSB geometry

SA2-CAS(10,10), the same two binaries, `device_cap_mib = 8000`, one run each
(#7762). Each run had a quiet window of its own, a before and its after in
adjacent ones, and was watched every second: nothing built in any. The eight
runs of the two paths held the card for 93 minutes.

- **Every bar holds:** `step` against `cold` within 1.3e-7 hartree/bohr and
  4.8e-8 relative after, 1.3e-7 and 4.7e-8 before; `cold` after against `cold`
  before within 7.0e-10 and 1.6e-8. Macro iterations, products and J/K passes
  are equal.
- **The step falls by 73.9 s, and 72.5 of them are the class walks:**
  backwards 272.2 → 203.7 s, forward 53.6 → 49.6 s. That is #7425, which copies
  a streamed block beside the gemms. The plan grants both `step`s the same rows,
  12 of Λ's 88 core rows and none of B's in the MO basis, and where nothing is
  streamed, on the two small systems, the walks did not move. `cold` falls by
  the same 67.8 and 3.5 s. The `[nevpt2]` step's walks, which are not
  these, stayed at 64.9 and 64.7 s.
- **The ports' share is at most 1.3 s:** 0.9 off the CASSCF, 0.27 of it in the
  CI solves, and 0.4 off the Z-vectors. Stages no change touches differ by up to
  0.08 s, so the CI solves' 0.41 → 0.14 s is seen, with #7775's part in it, and
  the rest is a trend at most. The CG's sweeps and sigmas are within 0.5 %.
- **The sigma is about 0.5 % of this step,** computed, not traced: about 3600
  products at decapentaene's 0.84 ms, the same active space. CAS(12,12), where
  a product costs 20 times more, was not run.
- **`naf_threshold = 1e-3`** takes the energy step from 69.4 to 45.4 s,
  34.6 %, and the walks with the projection to 63 %. The gap moves by 0.011 meV
  (bar 1) and a state by 0.065 mhartree (bar 0.1).

**Full L-RSB, SA2-CAS(12,12), is planned and not run.** The ports take 0.12 GiB
off the packed scratch, the sigma's at the pivots, and the plan gives it to B's
AO rows: 445 of 2578 against 338. The step's least is now 7.34 GiB.

<!-- ledger.py: ports -->

### PSB3 SA3-CAS(6,6), QD states 0 and 1: before `281f7f22d`, after `0164d200c`, RTX 3080

| s | `step` before | `step` after | `cold` before | `cold` after |
|---|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 0.405 | 0.408 | 0.404 | 0.410 |
| The CASSCF | 1.491 | 1.234 | 1.494 | 1.159 |
| of it the CI solves | 0.412 | 0.143 | 0.493 | 0.148 |
| of it the orbital steps, the CI response in them | 0.863 | 0.877 | 0.800 | 0.810 |
| H̃'s point: h, B over every pair, F, the Hessian | 0.067 | 0.066 | 0.066 | 0.066 |
| E[W]'s walk forward | 0.344 | 0.344 | 0.344 | 0.344 |
| The class walks backwards | 1.188 | 1.199 | 1.189 | 1.198 |
| The state's orbital source, z^c and Φ, right-hand side | 0.184 | 0.183 | 0.183 | 0.181 |
| The Lagrangian's Z-vector | 0.858 | 0.875 | 1.680 | 1.694 |
| The Lagrangian's symmetry gate | 0.000 | 0.000 | 0.324 | 0.324 |
| h_PQ's orbital source, z^c and Φ, right-hand side | 0.115 | 0.115 | 0.115 | 0.115 |
| h_PQ's Z-vector | 0.521 | 0.530 | 0.767 | 0.767 |
| D^PT2's second forward walk of the diagonal pairs' kets | 0.125 | 0.125 | 0.125 | 0.125 |
| The derivative pass, an adjoint each | 0.494 | 0.495 | 0.498 | 0.494 |
| The one-electron gradient, host | 0.065 | 0.063 | 0.054 | 0.066 |
| Every row under 0.05 s | 0.119 | 0.120 | 0.108 | 0.111 |
| **The steps' runs** | **5.98** | **5.76** | **7.35** | **7.06** |

| Count | `step` before | `step` after | `cold` before | `cold` after |
|---|---:|---:|---:|---:|
| CASSCF macro iterations | 6 | 6 | 6 | 6 |
| CASSCF orbital Hessian products | 48 | 48 | 44 | 44 |
| J/K passes: the CASSCF, the whole run | 149, 371 | 149, 371 | 141, 505 | 141, 505 |
| Z-vector products, state 0, state 1, h_PQ (probe) | 25, 25, 31 (0) | 25, 25, 31 (0) | 38, 38, 43 (18) | 38, 38, 43 (18) |
| CI iterations, the last macro iteration's not logged | 142 | 66 | 168 | 68 |
| Sweeps of the CI response's CG | 2369 | 2242 | 3681 | 3483 |
| Sigmas in the CI response: the CASSCF, the Z-vectors | 2809, 4625 | 2603, 4305 | 2564, 8854 | 2372, 8160 |
| Syncs | 13187 | 12907 | 18777 | 18356 |
| Device peak, planned | 1.30 GiB | 1.30 GiB | 1.30 GiB | 1.30 GiB |
| Load average at the start | 1.7 | 0.9 | 1.4 | 0.7 |

| The sigma in `step`, traced | before | after |
|---|---:|---:|
| Sigma products, each block of one counted | 7895 | 7268 |
| Their gathers of D, s | 0.078 | 0.071 |
| Their gemms, s | 0.109 | 0.101 |
| σ from G, s | 0.067 | 0.136 |
| **All three, s** | 0.255 | 0.307 |
| The mean of them, ms | 0.032 | 0.042 |
| **The sigma's share of the step's runs** | **4.3 %** | **5.3 %** |
| The put-back into the singlets, s | 0.000 | 0.037 |
| Every kernel, s | 5.079 | 4.874 |

| s | before | after | after on before |
|---|---:|---:|---:|
| `step` | 5.98 | 5.76 | -3.7 % |
| `step` without its coupling | 4.83 | 4.59 | -4.9 % |
| the same against `step` | -19.2 % | -20.2 % |  |
| one QD overlap, host |  | 0.011 |  |
| `step` over cc-pVDZ-no-H-p |  | 4.99 |  |
| the same against `step` |  | -13.3 % |  |
| `cold` over cc-pVDZ-no-H-p |  | 6.22 |  |
| `[nevpt2]` alone, its run | 0.438 | 0.434 | -0.8 % |
| with `naf_threshold = 0.001` |  | 0.413 |  |
| the walks forward | 0.386 | 0.382 |  |
| with the threshold, and its projection |  | 0.328 + 0.033 |  |

- `step` after against `cold` after: max |Δg| 4.83e-08 hartree/bohr against 1e-06, the coupling's largest |Δ| 6.81e-08 relative against 1e-06: pass
- `cold` after against `cold` before: max |Δg| 2.08e-10 hartree/bohr against 1e-06, the coupling's largest |Δ| 3.80e-08 relative against 1e-06: pass
- `step` before against `cold` before: max |Δg| 5.37e-08 hartree/bohr against 1e-06, the coupling's largest |Δ| 5.68e-08 relative against 1e-06: pass
- Over cc-pVDZ-no-H-p, `step` against `cold`: max |Δg| 6.65e-08 hartree/bohr against 1e-06, the coupling's largest |Δ| 6.01e-08 relative against 1e-06: pass
- The step without its coupling, after, against `cold` after: max |Δg| 4.83e-08 hartree/bohr against 1e-06: pass
- `naf_threshold = 0.001` keeps 316 of 604 functions and moves each state by at most 0.0064 mhartree, the gap of states 0 and 1 by +0.040 meV

### Decapentaene SA2-CAS(10,10): before `281f7f22d`, after `0164d200c`, RTX 3080

| s | `step` before | `step` after | `cold` before | `cold` after |
|---|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 0.890 | 0.881 | 0.871 | 0.867 |
| The CASSCF | 2.185 | 1.767 | 2.876 | 2.410 |
| of it the CI solves | 0.508 | 0.184 | 0.591 | 0.229 |
| of it the orbital steps, the CI response in them | 1.156 | 1.063 | 1.629 | 1.522 |
| H̃'s point: h, B over every pair, F, the Hessian | 0.377 | 0.379 | 0.380 | 0.382 |
| The forward builders: the shared arrays, the rest | 0.068 | 0.068 | 0.068 | 0.068 |
| Each root's `rdm3` | 0.589 | 0.587 | 0.587 | 0.592 |
| The pair's `trans_rdm3` | 0.126 | 0.125 | 0.125 | 0.126 |
| E[W]'s walk forward | 1.172 | 1.176 | 1.179 | 1.175 |
| The class walks backwards | 5.669 | 5.694 | 5.755 | 5.755 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 0.559 | 0.563 | 0.558 | 0.562 |
| The builders backwards | 0.228 | 0.227 | 0.228 | 0.228 |
| The RDM adjoints: `rdm3_adjoint` | 3.115 | 3.127 | 3.130 | 3.141 |
| The state's orbital source, z^c and Φ, right-hand side | 1.531 | 1.527 | 1.530 | 1.534 |
| The Lagrangian's Z-vector | 2.093 | 1.909 | 6.170 | 5.543 |
| The Lagrangian's symmetry gate | 0.000 | 0.000 | 1.891 | 1.898 |
| h_PQ's orbital source, z^c and Φ, right-hand side | 0.922 | 0.920 | 0.927 | 0.933 |
| h_PQ's Z-vector | 1.086 | 0.985 | 2.338 | 2.127 |
| D^PT2's second forward walk of the diagonal pairs' kets | 0.513 | 0.508 | 0.540 | 0.533 |
| The derivative passes' prelude: J/K at the point | 0.151 | 0.150 | 0.147 | 0.147 |
| The derivative pass, an adjoint each | 2.507 | 2.506 | 2.516 | 2.486 |
| The one-electron gradient, host | 0.157 | 0.167 | 0.160 | 0.170 |
| Every row under 0.05 s | 0.176 | 0.174 | 0.145 | 0.150 |
| **The steps' runs** | **24.11** | **23.44** | **32.12** | **30.83** |

| Count | `step` before | `step` after | `cold` before | `cold` after |
|---|---:|---:|---:|---:|
| CASSCF macro iterations | 3 | 3 | 4 | 4 |
| CASSCF orbital Hessian products | 9 | 9 | 13 | 13 |
| J/K passes: the CASSCF, the whole run | 49, 150 | 49, 150 | 71, 286 | 71, 286 |
| Z-vector products, state 0, state 1, h_PQ (probe) | 6, 7, 7 (0) | 6, 7, 7 (0) | 17, 17, 17 (11) | 17, 17, 17 (11) |
| CI iterations, the last macro iteration's not logged | 126 | 51 | 167 | 70 |
| Sweeps of the CI response's CG | 1165 | 1064 | 3189 | 2877 |
| Sigmas in the CI response: the CASSCF, the Z-vectors | 544, 1498 | 518, 1419 | 769, 4805 | 737, 4498 |
| Syncs | 9480 | 9081 | 19336 | 18525 |
| Device peak, planned | 4.93 GiB | 4.92 GiB | 4.93 GiB | 4.92 GiB |
| Load average at the start | 1.8 | 1.1 | 1.3 | 0.9 |

| The sigma in `step`, traced | before | after |
|---|---:|---:|
| Sigma products, each block of one counted | 2348 | 2165 |
| Their gathers of D, s | 0.240 | 0.157 |
| Their gemms, s | 1.627 | 1.124 |
| σ from G, s | 0.107 | 0.197 |
| **All three, s** | 1.974 | 1.478 |
| The mean of them, ms | 0.841 | 0.683 |
| **The sigma's share of the step's runs** | **8.2 %** | **6.3 %** |
| The put-back into the singlets, s | 0.000 | 0.050 |
| Every kernel, s | 21.963 | 21.370 |

| s | before | after | after on before |
|---|---:|---:|---:|
| `step` | 24.11 | 23.44 | -2.8 % |
| `step` without its coupling | 17.87 | 17.38 | -2.7 % |
| the same against `step` | -25.9 % | -25.8 % |  |
| one QD overlap, host |  | 0.129 |  |
| `step` over cc-pVDZ-no-H-p |  | 18.31 |  |
| the same against `step` |  | -21.9 % |  |
| `cold` over cc-pVDZ-no-H-p |  | 24.41 |  |
| `[nevpt2]` alone, its run | 2.595 | 2.571 | -0.9 % |
| with `naf_threshold = 0.001` |  | 2.401 |  |
| the walks forward | 1.664 | 1.652 |  |
| with the threshold, and its projection |  | 1.384 + 0.088 |  |

- `step` after against `cold` after: max |Δg| 1.51e-07 hartree/bohr against 1e-06, the coupling's largest |Δ| 6.15e-08 relative against 1e-06: pass
- `cold` after against `cold` before: max |Δg| 2.33e-10 hartree/bohr against 1e-06, the coupling's largest |Δ| 9.95e-09 relative against 1e-06: pass
- `step` before against `cold` before: max |Δg| 1.47e-07 hartree/bohr against 1e-06, the coupling's largest |Δ| 8.19e-08 relative against 1e-06: pass
- Over cc-pVDZ-no-H-p, `step` against `cold`: max |Δg| 1.06e-07 hartree/bohr against 1e-06, the coupling's largest |Δ| 5.67e-08 relative against 1e-06: pass
- The step without its coupling, after, against `cold` after: max |Δg| 1.52e-07 hartree/bohr against 1e-06: pass
- `naf_threshold = 0.001` keeps 519 of 976 functions and moves each state by at most 0.0036 mhartree, the gap of states 0 and 1 by -0.062 meV

### The L-RSB geometry at SA2-CAS(10,10): before `281f7f22d`, after `0164d200c`, RTX 3080

| s | `step` before | `step` after | `cold` before | `cold` after |
|---|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 19.685 | 19.683 | 19.860 | 19.732 |
| The CASSCF | 49.132 | 48.234 | 61.803 | 61.269 |
| of it the CI solves | 0.408 | 0.139 | 0.466 | 0.169 |
| of it the orbital steps, the CI response in them | 36.480 | 36.048 | 46.277 | 46.061 |
| H̃'s point: h, B over every pair, F, the Hessian | 12.261 | 12.185 | 12.309 | 12.290 |
| The forward builders: the shared arrays, the rest | 1.206 | 1.207 | 1.226 | 1.215 |
| Each root's `rdm3` | 0.563 | 0.566 | 0.562 | 0.559 |
| The pair's `trans_rdm3` | 0.122 | 0.121 | 0.122 | 0.122 |
| E[W]'s walk forward | 53.553 | 49.612 | 53.540 | 49.994 |
| The class walks backwards | 272.211 | 203.677 | 272.921 | 205.149 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 0.588 | 0.563 | 0.581 | 0.566 |
| The builders backwards | 4.783 | 4.771 | 4.791 | 4.776 |
| The RDM adjoints: `rdm3_adjoint` | 3.276 | 3.276 | 3.293 | 3.298 |
| rest: E[W] backwards | 0.593 | 0.592 | 0.595 | 0.593 |
| The state's orbital source, z^c and Φ, right-hand side | 54.566 | 54.574 | 54.690 | 54.657 |
| The Lagrangian's Z-vector | 34.419 | 34.131 | 112.476 | 112.293 |
| The Lagrangian's symmetry gate | 0.000 | 0.000 | 37.975 | 38.072 |
| h_PQ's orbital source, z^c and Φ, right-hand side | 30.165 | 30.214 | 30.226 | 30.181 |
| h_PQ's Z-vector | 21.515 | 21.392 | 50.567 | 50.225 |
| D^PT2's second forward walk of the diagonal pairs' kets | 1.033 | 0.900 | 1.039 | 0.933 |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 0.725 | 0.723 | 0.725 | 0.728 |
| rest: lagrangian | 0.415 | 0.398 | 0.003 | 0.003 |
| The derivative passes' prelude: J/K at the point | 3.041 | 3.031 | 2.996 | 2.996 |
| The derivative pass, an adjoint each | 92.579 | 92.616 | 92.576 | 92.573 |
| The one-electron gradient, host | 1.856 | 1.891 | 1.842 | 2.026 |
| The host sum: `gradient`'s metric terms | 0.144 | 0.138 | 0.136 | 0.144 |
| The host sum: `nac`'s one-electron terms | 0.233 | 0.220 | 0.224 | 0.232 |
| Every row under 0.05 s | 0.005 | 0.007 | 0.005 | 0.007 |
| **The steps' runs** | **658.67** | **584.72** | **817.08** | **744.63** |

| Count | `step` before | `step` after | `cold` before | `cold` after |
|---|---:|---:|---:|---:|
| CASSCF macro iterations | 4 | 4 | 5 | 5 |
| CASSCF orbital Hessian products | 20 | 20 | 25 | 25 |
| J/K passes: the CASSCF, the whole run | 142, 295 | 142, 295 | 185, 522 | 185, 522 |
| Z-vector products, state 0, state 1, h_PQ (probe) | 10, 10, 13 (0) | 10, 10, 13 (0) | 31, 31, 34 (14) | 31, 31, 34 (14) |
| CI iterations, the last macro iteration's not logged | 119 | 46 | 126 | 55 |
| Sweeps of the CI response's CG | 1712 | 1705 | 4567 | 4508 |
| Sigmas in the CI response: the CASSCF, the Z-vectors | 1185, 2192 | 1182, 2194 | 1461, 7567 | 1465, 7510 |
| Syncs | 118369 | 120066 | 214906 | 216564 |
| Device peak, planned | 7.81 GiB | 7.80 GiB | 7.79 GiB | 7.81 GiB |
| Load average at the start | 4.2 | 2.2 | 4.9 | 4.2 |

| s | before | after | after on before |
|---|---:|---:|---:|
| `step` | 658.67 | 584.72 | -11.2 % |
| `[nevpt2]` alone, its run | 69.640 | 69.444 | -0.3 % |
| with `naf_threshold = 0.001` |  | 45.400 |  |
| the walks forward | 64.864 | 64.688 |  |
| with the threshold, and its projection |  | 38.636 + 2.041 |  |

- `step` after against `cold` after: max |Δg| 1.28e-07 hartree/bohr against 1e-06, the coupling's largest |Δ| 4.78e-08 relative against 1e-06: pass
- `cold` after against `cold` before: max |Δg| 6.94e-10 hartree/bohr against 1e-06, the coupling's largest |Δ| 1.60e-08 relative against 1e-06: pass
- `step` before against `cold` before: max |Δg| 1.25e-07 hartree/bohr against 1e-06, the coupling's largest |Δ| 4.73e-08 relative against 1e-06: pass
- `naf_threshold = 0.001` keeps 1336 of 2578 functions and moves each state by at most 0.0650 mhartree, the gap of states 0 and 1 by +0.011 meV

<!-- end: ports -->

<!-- ledger.py: ports plans -->

### Full L-RSB, SA2-CAS(12,12): planned at 8000 MiB, not run

| Device 0 | RTX 3080, before `281f7f22d` | RTX 3080, after `0164d200c` |
|---|---:|---:|
| **The plan** | **accepted** | **accepted** |
| outputs (sum) | 1.19 GiB | 1.19 GiB |
| scratch (packed) | 6.14 GiB | 6.02 GiB |
| blas workspace | 128.00 MiB | 128.00 MiB |
| remainder | 364.18 MiB | 479.46 MiB |
| total | 7.81 GiB | 7.81 GiB |
| cap used | 7.81 GiB | 7.81 GiB |

| Claim, in rank order | Step | RTX 3080, before `281f7f22d` | RTX 3080, after `0164d200c` |
|---|---|---:|---:|
| `EriRows` | eri | 338 of 2578, 364.18 MiB | 445 of 2578, 479.46 MiB |
| `LambdaCore` | nevpt2_response | 0 of 87, 0 B | 0 of 87, 0 B |
| `BMoCorners` | nevpt2_response | 0 of 518, 0 B | 0 of 518, 0 B |
| `BMoWhole` | nevpt2_response | 0 of 1, 0 B | 0 of 1, 0 B |
| `GammaStores` | df_gradient | 0 of 530, 0 B | 0 of 530, 0 B |
| `LambdaRest` | nevpt2_response | 0 of 443, 0 B | 0 of 443, 0 B |

<!-- end: ports plans -->
