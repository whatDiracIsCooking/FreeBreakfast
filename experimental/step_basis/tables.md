# The tables

Written by `basis.py page` from `basis.json`;
[`README.md`](README.md) reads them. Seconds are the gfx1200's.

## PSB3 SA3-CAS(6,6), QD states 0 and 1

`step`, against cc-pVDZ:

| Set | Δgap, meV | ΔE, states 0, 1, hartree | max \|Δg\|, states 0, 1, hartree/bohr | rms Δg, states 0, 1 | max \|Δ(g₁ - g₀)\| | Mean Δg along X-H, states 0, 1 | X-H stretches' part of \|Δg\|², states 0, 1 | Coupling, largest \|Δ\| | Its norm | Its cosine | Coupling × gap, largest \|Δ\| | Active orbitals, least overlap | State overlaps, 0 and 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cc-pVDZ, no p on H | -5.1 | 8.1e-02, 8.1e-02 | 4.4e-03, 4.4e-03 | 1.8e-03, 1.8e-03 | 7.4e-04 | -3.4e-03, -3.4e-03 | 91 %, 88 % | 1.96 % | +1.61 % | 0.99993 | 1.50 % | 0.9996 | 0.99999, 1.00000 |
| 6-31G* (5D) | +5.6 | 6.7e-02, 6.7e-02 | 1.1e-02, 8.3e-03 | 3.1e-03, 2.7e-03 | 2.4e-03 | 4.3e-03, 4.3e-03 | 18 %, 20 % | 1.44 % | -0.94 % | 0.99993 | 1.20 % | 0.9992 | 0.99997, 0.99998 |

| `step` | cc-pVDZ | cc-pVDZ, no p on H | 6-31G* (5D) |
|---|---:|---:|---:|
| AOs | 124 | 100 | 100 |
| Virtual orbitals | 99 | 75 | 75 |
| Active, by SCF index | frontier | frontier | frontier |
| Aux functions | 604 | 604 | 604 |
| QD gap, eV | 1.07824 | 1.07310 | 1.08380 |
| Largest gradient component, states 0, 1 | 2.2e-01, 2.7e-01 | 2.2e-01, 2.7e-01 | 2.1e-01, 2.6e-01 |
| Largest coupling component, 1/bohr | 0.4155 | 0.4225 | 0.4101 |
| CASSCF orbital gradient, `converged` and this run, each against its bar | 3.8e-09, 4.4e-09 (1e-07) | 3.2e-09, 7.7e-09 (1e-07) | 7.9e-09, 9.7e-09 (1e-07) |
| CASSCF macros, `converged` | 7 | 7 | 7 |
| CASSCF macros | 6 | 6 | 6 |
| Its Hessian products | 48 | 44 | 41 |
| Its J/K calls | 149 | 141 | 135 |
| Its sigmas | 2809 | 2533 | 2381 |
| Z-vector products (probe) | 25, 25, 31 (0) | 24, 25, 31 (0) | 23, 24, 29 (0) |
| Z-vector sigmas | 4625 | 4628 | 4410 |
| Z-vector residuals, states 0, 1 and h_PQ, each over its tolerance | 0.39, 0.44, 0.51 | 0.37, 0.49, 0.59 | 0.58, 0.62, 0.61 |
| J/K passes, the whole run | 371 | 361 | 346 |
| Syncs, the whole run | 13185 | 12852 | 12377 |
| Device peak, planned | 1.30 GiB | 915.39 MiB | 915.39 MiB |
| Claims granted | `EriRows` 604 of 604, 36.27 MiB<br>`LambdaCore` 19 of 19, 32.57 MiB<br>`BMoCorners` 118 of 118, 17.34 MiB<br>`BMoWhole` 1 of 1, 70.85 MiB<br>`GammaStores` 124 of 124, 283.42 MiB<br>`LambdaRest` 105 of 105, 179.99 MiB | `EriRows` 604 of 604, 23.71 MiB<br>`LambdaCore` 19 of 19, 26.27 MiB<br>`BMoCorners` 94 of 94, 13.13 MiB<br>`BMoWhole` 1 of 1, 46.08 MiB<br>`GammaStores` 100 of 100, 184.33 MiB<br>`LambdaRest` 81 of 81, 111.98 MiB | `EriRows` 604 of 604, 23.71 MiB<br>`LambdaCore` 19 of 19, 26.27 MiB<br>`BMoCorners` 94 of 94, 13.13 MiB<br>`BMoWhole` 1 of 1, 46.08 MiB<br>`GammaStores` 100 of 100, 184.33 MiB<br>`LambdaRest` 81 of 81, 111.98 MiB |
| The steps' runs, s | 9.5 | 7.8 | 7.3 |
| Blocked in a sync, s | 7.8 | 6.2 | 5.7 |
| `guess`, the SAD in it, ms | 0.1 | 1.8 | 0.1 |
| Load average at the start | 1.7 | 2.1 | 2.0 |

| Stage, s | Share, cc-pVDZ | cc-pVDZ | cc-pVDZ, no p on H | 6-31G* (5D) |
|---|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 8.0 % | 0.77 | 0.71 | 0.86 |
| The CASSCF | 18.7 % | 1.78 | 1.54 | 1.45 |
| E[W]'s walk forward | 3.5 % | 0.33 | 0.25 | 0.25 |
| The class walks backwards | 28.7 % | 2.73 | 1.85 | 1.85 |
| The state's orbital source, z^c and Φ, right-hand side | 2.8 % | 0.27 | 0.20 | 0.17 |
| The Lagrangian's Z-vector | 10.7 % | 1.02 | 0.91 | 0.86 |
| h_PQ's Z-vector | 6.5 % | 0.61 | 0.56 | 0.52 |
| The derivative pass, an adjoint each | 14.3 % | 1.36 | 1.25 | 0.87 |
| **Sum** |  | **9.52** | **7.82** | **7.31** |

## Decapentaene SA2-CAS(10,10)

`step`, against cc-pVDZ:

| Set | Δgap, meV | ΔE, states 0, 1, hartree | max \|Δg\|, states 0, 1, hartree/bohr | rms Δg, states 0, 1 | max \|Δ(g₁ - g₀)\| | Mean Δg along X-H, states 0, 1 | X-H stretches' part of \|Δg\|², states 0, 1 | Coupling, largest \|Δ\| | Its norm | Its cosine | Coupling × gap, largest \|Δ\| | Active orbitals, least overlap | State overlaps, 0 and 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cc-pVDZ, no p on H | +8.9 | 1.2e-01, 1.2e-01 | 3.1e-03, 3.2e-03 | 1.4e-03, 1.4e-03 | 4.9e-04 | -2.7e-03, -2.7e-03 | 97 %, 95 % | 0.35 % | +0.33 % | 1.00000 | 0.55 % | 0.9997 | 1.00000, 1.00000 |
| 6-31G* (5D) | -5.9 | 1.1e-01, 1.1e-01 | 6.1e-03, 6.0e-03 | 3.0e-03, 2.7e-03 | 3.0e-03 | 5.4e-03, 5.4e-03 | 11 %, 16 % | 2.32 % | +2.06 % | 0.99999 | 2.19 % | 0.9994 | 0.99996, 0.99994 |

| `step` | cc-pVDZ | cc-pVDZ, no p on H | 6-31G* (5D) |
|---|---:|---:|---:|
| AOs | 200 | 164 | 164 |
| Virtual orbitals | 159 | 123 | 123 |
| Active, by SCF index | 31, 32, 33, 34, 35, 36, 37, 42, 46, 47 | 31, 32, 33, 34, 35, 36, 37, 42, 46, 47 | 31, 32, 33, 34, 35, 36, 37, 38, 41, 43 |
| Aux functions | 976 | 976 | 976 |
| QD gap, eV | 4.49903 | 4.50793 | 4.49316 |
| Largest gradient component, states 0, 1 | 2.6e-02, 1.2e-01 | 2.4e-02, 1.2e-01 | 2.2e-02, 1.2e-01 |
| Largest coupling component, 1/bohr | 0.3278 | 0.3289 | 0.3354 |
| CASSCF orbital gradient, `converged` and this run, each against its bar | 5.5e-08, 8.4e-08 (1e-06) | 5.4e-08, 8.8e-08 (1e-06) | 8.6e-08, 6.4e-08 (1e-06) |
| CASSCF macros, `converged` | 6 | 6 | 6 |
| CASSCF macros | 3 | 3 | 3 |
| Its Hessian products | 9 | 9 | 9 |
| Its J/K calls | 49 | 49 | 49 |
| Its sigmas | 544 | 543 | 548 |
| Z-vector products (probe) | 6, 7, 7 (0) | 6, 7, 7 (0) | 6, 6, 7 (0) |
| Z-vector sigmas | 1499 | 1501 | 1452 |
| Z-vector residuals, states 0, 1 and h_PQ, each over its tolerance | 0.44, 0.46, 0.43 | 0.44, 0.46, 0.43 | 0.40, 0.60, 0.41 |
| J/K passes, the whole run | 150 | 150 | 148 |
| Syncs, the whole run | 9419 | 8177 | 8103 |
| Device peak, planned | 5.63 GiB | 4.19 GiB | 4.19 GiB |
| Claims granted | `EriRows` 976 of 976, 151.13 MiB<br>`LambdaCore` 31 of 31, 138.50 MiB<br>`BMoCorners` 190 of 190, 73.41 MiB<br>`BMoWhole` 1 of 1, 297.85 MiB<br>`GammaStores` 200 of 200, 1.16 GiB<br>`LambdaRest` 169 of 169, 755.05 MiB | `EriRows` 976 of 976, 101.94 MiB<br>`LambdaCore` 31 of 31, 113.57 MiB<br>`BMoCorners` 154 of 154, 56.79 MiB<br>`BMoWhole` 1 of 1, 200.28 MiB<br>`GammaStores` 164 of 164, 801.10 MiB<br>`LambdaRest` 133 of 133, 487.26 MiB | `EriRows` 976 of 976, 101.94 MiB<br>`LambdaCore` 31 of 31, 113.57 MiB<br>`BMoCorners` 154 of 154, 56.79 MiB<br>`BMoWhole` 1 of 1, 200.28 MiB<br>`GammaStores` 164 of 164, 801.10 MiB<br>`LambdaRest` 133 of 133, 487.26 MiB |
| The steps' runs, s | 37.7 | 31.5 | 30.9 |
| Blocked in a sync, s | 34.9 | 29.0 | 28.8 |
| `guess`, the SAD in it, ms | 0.1 | 1.0 | 0.1 |
| Load average at the start | 1.9 | 2.0 | 3.4 |

| Stage, s | Share, cc-pVDZ | cc-pVDZ | cc-pVDZ, no p on H | 6-31G* (5D) |
|---|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 3.7 % | 1.39 | 1.22 | 1.19 |
| The CASSCF | 9.4 % | 3.52 | 3.06 | 3.06 |
| H̃'s point: h, B over every pair, F, the Hessian | 2.1 % | 0.78 | 0.57 | 0.56 |
| E[W]'s walk forward | 4.2 % | 1.59 | 1.34 | 1.33 |
| The class walks backwards | 32.4 % | 12.21 | 9.17 | 9.16 |
| The RDM adjoints: `rdm3_adjoint` | 9.9 % | 3.74 | 3.74 | 3.74 |
| The state's orbital source, z^c and Φ, right-hand side | 4.3 % | 1.63 | 1.16 | 1.16 |
| The Lagrangian's Z-vector | 7.5 % | 2.81 | 2.57 | 2.42 |
| h_PQ's orbital source, z^c and Φ, right-hand side | 2.8 % | 1.05 | 0.75 | 0.75 |
| h_PQ's Z-vector | 4.0 % | 1.50 | 1.38 | 1.38 |
| D^PT2's second forward walk of the diagonal pairs' kets | 2.5 % | 0.93 | 0.92 | 0.91 |
| The derivative pass, an adjoint each | 11.1 % | 4.18 | 3.35 | 3.20 |
| **Sum** |  | **37.67** | **31.46** | **30.93** |

## The L-RSB geometry at SA2-CAS(10,10)

`cold`, against cc-pVDZ:

| Set | Δgap, meV | ΔE, states 0, 1, hartree | max \|Δg\|, states 0, 1, hartree/bohr | rms Δg, states 0, 1 | max \|Δ(g₁ - g₀)\| | Mean Δg along X-H, states 0, 1 | X-H stretches' part of \|Δg\|², states 0, 1 | Coupling, largest \|Δ\| | Its norm | Its cosine | Coupling × gap, largest \|Δ\| | Active orbitals, least overlap | State overlaps, 0 and 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cc-pVDZ, no p on H | +2.6 | 3.5e-01, 3.5e-01 | 3.2e-03, 3.2e-03 | 1.5e-03, 1.5e-03 | 6.1e-04 | -2.9e-03, -2.9e-03 | 94 %, 94 % | 0.56 % | -0.13 % | 0.99996 | 0.50 % | 0.9999 | 0.99999, 0.99999 |
| 6-31G* (5D) | -29.7 | 3.1e-01, 3.1e-01 | 6.0e-03, 5.4e-03 | 2.5e-03, 2.5e-03 | 1.2e-03 | 4.9e-03, 4.9e-03 | 69 %, 70 % | 9.96 % | +4.49 % | 0.99873 | 8.75 % | 0.9992 | 0.99991, 0.99991 |

| `cold` | cc-pVDZ | cc-pVDZ, no p on H | 6-31G* (5D) |
|---|---:|---:|---:|
| AOs | 530 | 422 | 422 |
| Virtual orbitals | 432 | 324 | 324 |
| Active, by SCF index | frontier | frontier | frontier |
| Aux functions | 2578 | 2578 | 2578 |
| QD gap, eV | 1.91483 | 1.91747 | 1.88517 |
| Largest gradient component, states 0, 1 | 3.9e-02, 1.7e-02 | 3.9e-02, 2.0e-02 | 3.9e-02, 1.8e-02 |
| Largest coupling component, 1/bohr | 0.3934 | 0.3938 | 0.4019 |
| CASSCF orbital gradient, `converged` and this run, each against its bar | 8.2e-09, 1.4e-08 (1e-07) | 9.2e-09, 2.1e-08 (1e-07) | 8.4e-09, 1.9e-08 (1e-07) |
| CASSCF macros, `converged` | 8 | 8 | 8 |
| CASSCF macros | 5 | 5 | 5 |
| Its Hessian products | 25 | 25 | 24 |
| Its J/K calls | 185 | 185 | 183 |
| Its sigmas | 1461 | 1464 | 1411 |
| Z-vector products (probe) | 31, 31, 34 (14) | 31, 31, 33 (14) | 30, 30, 33 (13) |
| Z-vector sigmas | 7583 | 7592 | 7358 |
| Z-vector residuals, states 0, 1 and h_PQ, each over its tolerance | 0.42, 0.60, 0.44 | 0.41, 0.51, 0.63 | 0.61, 0.51, 0.49 |
| J/K passes, the whole run | 522 | 520 | 512 |
| Syncs, the whole run | 206664 | 122028 | 121141 |
| Device peak, planned | 11.60 GiB | 9.26 GiB | 9.26 GiB |
| Claims granted | `EriRows` 2578 of 2578, 2.71 GiB<br>`LambdaCore` 88 of 88, 2.69 GiB<br>`BMoCorners` 520 of 520, 1.46 GiB<br>`BMoWhole` 0 of 1, 0 B<br>`GammaStores` 0 of 530, 0 B<br>`LambdaRest` 0 of 442, 0 B | `EriRows` 2578 of 2578, 1.72 GiB<br>`LambdaCore` 88 of 88, 2.14 GiB<br>`BMoCorners` 412 of 412, 1.10 GiB<br>`BMoWhole` 0 of 1, 0 B<br>`GammaStores` 0 of 422, 0 B<br>`LambdaRest` 0 of 334, 0 B | `EriRows` 2578 of 2578, 1.72 GiB<br>`LambdaCore` 88 of 88, 2.14 GiB<br>`BMoCorners` 412 of 412, 1.10 GiB<br>`BMoWhole` 0 of 1, 0 B<br>`GammaStores` 0 of 422, 0 B<br>`LambdaRest` 0 of 334, 0 B |
| The steps' runs, s | 1040.3 | 642.2 | 637.7 |
| Blocked in a sync, s | 897.8 | 574.7 | 572.9 |
| `guess`, the SAD in it, ms | 5.9 | 5.6 | 5.2 |
| Load average at the start | 2.3 | 2.1 | 2.1 |

| Stage, s | Share, cc-pVDZ | cc-pVDZ | cc-pVDZ, no p on H | 6-31G* (5D) |
|---|---:|---:|---:|---:|
| The CASSCF | 11.1 % | 115.29 | 76.49 | 75.63 |
| H̃'s point: h, B over every pair, F, the Hessian | 2.3 % | 23.82 | 15.00 | 15.05 |
| E[W]'s walk forward | 4.9 % | 51.46 | 29.52 | 29.56 |
| The class walks backwards | 35.1 % | 364.87 | 214.65 | 214.78 |
| The state's orbital source, z^c and Φ, right-hand side | 6.5 % | 68.10 | 31.41 | 31.42 |
| The Lagrangian's Z-vector | 11.6 % | 120.76 | 82.33 | 79.19 |
| The Lagrangian's symmetry gate | 5.2 % | 53.61 | 36.81 | 36.83 |
| h_PQ's orbital source, z^c and Φ, right-hand side | 3.7 % | 38.40 | 18.69 | 18.70 |
| h_PQ's Z-vector | 5.2 % | 54.22 | 35.84 | 35.89 |
| The derivative pass, an adjoint each | 10.3 % | 107.49 | 68.30 | 69.71 |
| **Sum** |  | **1040.32** | **642.21** | **637.71** |

Computed, not measured: these stages' ratios on
the shares of full L-RSB's step on a GH200:

| Stage | Share of the GH200's step | cc-pVDZ, no p on H | 6-31G* (5D) |
|---|---:|---:|---:|
| The class walks backwards | 20.0 % | × 0.59, 8.2 % | × 0.59, 8.2 % |
| The CASSCF | 17.0 % | × 0.66, 5.7 % | × 0.66, 5.8 % |
| The Z-vectors | 16.6 % | × 0.68, 5.4 % | × 0.66, 5.7 % |
| The derivative pass | 9.4 % | × 0.64, 3.4 % | × 0.65, 3.3 % |
| The right-hand sides (orbital sources, z^c and Φ) | 8.3 % | × 0.47, 4.4 % | × 0.47, 4.4 % |
| **The five stages** | **71.3 %** | **27.2 %** | **27.4 %** |

## Full L-RSB's plans

A claim no set's plan grants at that cap is left out.

| Full L-RSB's carried step | cc-pVDZ | cc-pVDZ, no p on H | 6-31G* (5D) |
|---|---:|---:|---:|
| AOs | 530 | 422 | 422 |
| Virtual orbitals | 431 | 323 | 323 |
| Aux functions | 2578 | 2578 | 2578 |
| Smallest accepted device cap, MiB | 7636 | 7029 | 7029 |
| Device outputs | 1.19 GiB | 1.19 GiB | 1.19 GiB |
| Device scratch, packed | 6.14 GiB | 5.55 GiB | 5.55 GiB |
| Host heap and pinned | 48.44 GiB | 30.69 GiB | 30.69 GiB |
| RTX 3080, default cap (4.87 GiB) | **refused** | **refused** | **refused** |
| its total | 7.46 GiB | 6.86 GiB | 6.86 GiB |
| RTX 3080, 8000 MiB (7.81 GiB) | accepted | accepted | accepted |
| its total | 7.81 GiB | 7.81 GiB | 7.81 GiB |
| its `EriRows` | 338 of 2578, 364.18 MiB | 1419 of 2578, 970.59 MiB | 1419 of 2578, 970.59 MiB |
| gfx1200, default cap (11.65 GiB) | accepted | accepted | accepted |
| its total | 11.63 GiB | 11.65 GiB | 11.65 GiB |
| its `EriRows` | 2578 of 2578, 2.71 GiB | 2578 of 2578, 1.72 GiB | 2578 of 2578, 1.72 GiB |
| its `LambdaCore` | 48 of 87, 1.47 GiB | 87 of 87, 2.12 GiB | 87 of 87, 2.12 GiB |
| its `BMoCorners` | 0 of 518, 0 B | 331 of 410, 970.23 MiB | 331 of 410, 970.23 MiB |
| gfx1200, 8000 MiB (7.81 GiB) | accepted | accepted | accepted |
| its total | 7.81 GiB | 7.81 GiB | 7.81 GiB |
| its `EriRows` | 338 of 2578, 364.18 MiB | 1419 of 2578, 970.59 MiB | 1419 of 2578, 970.59 MiB |
