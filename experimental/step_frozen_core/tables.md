# The tables

Written by `frozen.py page` from `frozen.json`;
[`README.md`](README.md) reads them. Every run and every plan is
one card's: GH200 480GB, 97.9 GiB, CUDA.

## The error: frozen core less all-electron

Between the two `cold` runs:

| System | Frozen, of the core | Gap, hartree | Δgap, hartree | Δgap, relative | ΔE, states 0, 1, hartree | ‖g‖, states 0, 1 | max \|Δg\|, states 0, 1, hartree/bohr | ‖Δg‖, states 0, 1 | ‖Δg‖ / ‖g‖ | ‖g₁ − g₀‖ | max \|Δ(g₁ − g₀)\| | ‖Δ(g₁ − g₀)‖ | ‖Δ(g₁ − g₀)‖ / ‖g₁ − g₀‖ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PSB3 SA3-CAS(6,6), QD states 0 and 1 | 6 of 19 | 0.039625 | +1.38e-05 (+0.37 meV) | +0.035 % | 1.51e-02, 1.51e-02 | 3.23e-01, 4.00e-01 | 6.36e-04, 6.83e-04 | 2.27e-03, 2.30e-03 | 0.70 %, 0.58 % | 0.0916 | 4.67e-05 | 8.93e-05 | 0.10 % |
| Decapentaene SA2-CAS(10,10) | 10 of 31 | 0.165336 | +3.14e-05 (+0.85 meV) | +0.019 % | 2.57e-02, 2.57e-02 | 7.05e-02, 3.20e-01 | 7.06e-04, 7.06e-04 | 2.85e-03, 2.86e-03 | 4.05 %, 0.90 % | 0.3015 | 1.70e-05 | 4.01e-05 | 0.01 % |
| The L-RSB geometry at SA2-CAS(10,10) | 25 of 88 | 0.070369 | +2.65e-05 (+0.72 meV) | +0.038 % | 6.56e-02, 6.56e-02 | 1.10e-01, 5.32e-02 | 6.89e-04, 6.89e-04 | 4.38e-03, 4.38e-03 | 3.97 %, 8.23 % | 0.0961 | 3.18e-05 | 8.40e-05 | 0.09 % |

Between the two `step` runs:

| System | Frozen, of the core | Gap, hartree | Δgap, hartree | Δgap, relative | ΔE, states 0, 1, hartree | ‖g‖, states 0, 1 | max \|Δg\|, states 0, 1, hartree/bohr | ‖Δg‖, states 0, 1 | ‖Δg‖ / ‖g‖ | ‖g₁ − g₀‖ | max \|Δ(g₁ − g₀)\| | ‖Δ(g₁ − g₀)‖ | ‖Δ(g₁ − g₀)‖ / ‖g₁ − g₀‖ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PSB3 SA3-CAS(6,6), QD states 0 and 1 | 6 of 19 | 0.039625 | +1.38e-05 (+0.37 meV) | +0.035 % | 1.51e-02, 1.51e-02 | 3.23e-01, 4.00e-01 | 6.36e-04, 6.83e-04 | 2.27e-03, 2.30e-03 | 0.70 %, 0.58 % | 0.0916 | 4.66e-05 | 8.92e-05 | 0.10 % |
| Decapentaene SA2-CAS(10,10) | 10 of 31 | 0.165336 | +3.14e-05 (+0.85 meV) | +0.019 % | 2.57e-02, 2.57e-02 | 7.05e-02, 3.20e-01 | 7.06e-04, 7.06e-04 | 2.85e-03, 2.86e-03 | 4.05 %, 0.90 % | 0.3015 | 1.70e-05 | 4.01e-05 | 0.01 % |
| The L-RSB geometry at SA2-CAS(10,10) | 25 of 88 | 0.070369 | +2.65e-05 (+0.72 meV) | +0.038 % | 6.56e-02, 6.56e-02 | 1.10e-01, 5.32e-02 | 6.89e-04, 6.89e-04 | 4.38e-03, 4.38e-03 | 3.97 %, 8.23 % | 0.0961 | 3.18e-05 | 8.40e-05 | 0.09 % |

## Acceptance

- PSB3 SA3-CAS(6,6), QD states 0 and 1, all-electron: `step` against its `cold`, max \|Δg\| 5.37e-08 hartree/bohr against 1e-06, 2.00e-07 of the largest component; ΔE 3.3e-11 hartree: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, frozen core: `step` against its `cold`, max \|Δg\| 6.99e-08 hartree/bohr against 1e-06, 2.60e-07 of the largest component; ΔE 3.2e-11 hartree: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, all-electron, with `[nac]`: `step` against its `cold`, max \|Δg\| 5.37e-08 hartree/bohr against 1e-06, 2.00e-07 of the largest component; ΔE 3.1e-11 hartree: not gated
- Decapentaene SA2-CAS(10,10), all-electron: `step` against its `cold`, max \|Δg\| 1.48e-07 hartree/bohr against 1e-06, 1.24e-06 of the largest component; ΔE 2.5e-10 hartree: pass
- Decapentaene SA2-CAS(10,10), frozen core: `step` against its `cold`, max \|Δg\| 1.51e-07 hartree/bohr against 1e-06, 1.27e-06 of the largest component; ΔE 2.6e-10 hartree: pass
- Decapentaene SA2-CAS(10,10), all-electron, with `[nac]`: `step` against its `cold`, max \|Δg\| 1.47e-07 hartree/bohr against 1e-06, 1.23e-06 of the largest component; ΔE 2.5e-10 hartree: not gated
- The L-RSB geometry at SA2-CAS(10,10), all-electron: `step` against its `cold`, max \|Δg\| 1.25e-07 hartree/bohr against 1e-06, 3.25e-06 of the largest component; ΔE 2.0e-10 hartree: pass
- The L-RSB geometry at SA2-CAS(10,10), frozen core: `step` against its `cold`, max \|Δg\| 1.24e-07 hartree/bohr against 1e-06, 3.22e-06 of the largest component; ΔE 1.9e-10 hartree: pass
- The L-RSB geometry at SA2-CAS(10,10), all-electron, with `[nac]`: `step` against its `cold`, max \|Δg\| 1.25e-07 hartree/bohr against 1e-06, 3.25e-06 of the largest component; ΔE 2.0e-10 hartree: not gated

## PSB3 SA3-CAS(6,6), QD states 0 and 1

| Count | All-electron, `step` | Frozen core, `step` | All-electron, with `[nac]`, `step` | All-electron, `cold` | Frozen core, `cold` |
|---|---:|---:|---:|---:|---:|
| Wall time, the run, s | 2.3 | 2.3 | 4.5 | 2.8 | 2.7 |
| The steps' runs, s | 1.8 | 1.8 | 2.3 | 2.2 | 2.2 |
| Blocked in a sync, s | 0.6 | 0.6 | 0.6 | 0.7 | 0.7 |
| Frozen orbitals, of the core | 0 of 19 | 6 of 19 | 0 of 19 | 0 of 19 | 6 of 19 |
| CASSCF macro iterations | 6 | 6 | 6 | 6 | 6 |
| CASSCF orbital Hessian products | 48 | 48 | 48 | 44 | 44 |
| CASSCF J/K calls | 149 | 149 | 149 | 141 | 141 |
| CASSCF sigmas | 2809 | 2809 | 2809 | 2564 | 2564 |
| Z-vector products, a call each (probe) | 25, 25 (0) | 24, 25 (0) | 25, 25, 31 (0) | 38, 38 (18) | 38, 38 (18) |
| Z-vector sigmas | 2893 | 2878 | 4625 | 6118 | 6120 |
| J/K passes, the whole run | 297 | 295 | 371 | 409 | 409 |
| Syncs, the whole run | 10527 | 10485 | 13187 | 15101 | 15101 |
| Device peak, planned, of the cap | 1.15 GiB of 89.07 GiB | 1.08 GiB of 89.07 GiB | 1.30 GiB of 89.06 GiB | 1.15 GiB of 89.06 GiB | 1.08 GiB of 89.07 GiB |
| Device peak, sampled, less what was in use, MiB | 3581 | 3502 | 3733 | 3579 | 3503 |
| Claims granted, of the units asked | `EriRows` 604 of 604, 36.27 MiB<br>`LambdaCore` 19 of 19, 21.71 MiB<br>`BMoCorners` 118 of 118, 17.34 MiB<br>`BMoWhole` 1 of 1, 70.85 MiB<br>`GammaStores` 124 of 124, 212.56 MiB<br>`LambdaRest` 105 of 105, 120.00 MiB | `EriRows` 604 of 604, 36.27 MiB<br>`LambdaCore` 19 of 19, 21.71 MiB<br>`BMoCorners` 112 of 112, 11.86 MiB<br>`BMoWhole` 1 of 1, 70.85 MiB<br>`GammaStores` 124 of 124, 212.56 MiB<br>`LambdaRest` 105 of 105, 120.00 MiB | `EriRows` 604 of 604, 36.27 MiB<br>`LambdaCore` 19 of 19, 32.57 MiB<br>`BMoCorners` 118 of 118, 17.34 MiB<br>`BMoWhole` 1 of 1, 70.85 MiB<br>`GammaStores` 124 of 124, 283.42 MiB<br>`LambdaRest` 105 of 105, 179.99 MiB | `EriRows` 604 of 604, 36.27 MiB<br>`LambdaCore` 19 of 19, 21.71 MiB<br>`BMoCorners` 118 of 118, 17.34 MiB<br>`BMoWhole` 1 of 1, 70.85 MiB<br>`GammaStores` 124 of 124, 212.56 MiB<br>`LambdaRest` 105 of 105, 120.00 MiB | `EriRows` 604 of 604, 36.27 MiB<br>`LambdaCore` 19 of 19, 21.71 MiB<br>`BMoCorners` 112 of 112, 11.86 MiB<br>`BMoWhole` 1 of 1, 70.85 MiB<br>`GammaStores` 124 of 124, 212.56 MiB<br>`LambdaRest` 105 of 105, 120.00 MiB |
| Load average at the start | 3.9 | 6.2 | 26.7 | 14.7 | 3.6 |
| Commit | `e1659c50f` | `e1659c50f` | `e1659c50f` | `e1659c50f` | `e1659c50f` |

| Row (stages) | All-electron, `step`: calls, s | Frozen core, `step`: calls, s | All-electron, with `[nac]`, `step`: calls, s |
|---|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 1, 0.19 | 1, 0.19 | 1, 0.20 |
| The CASSCF | 1, 0.58 | 1, 0.59 | 1, 0.62 |
| H̃'s point: h, B over every pair, F, the Hessian | 1, 0.02 | 1, 0.02 | 1, 0.02 |
| rest: QD forward, H_eff | 1, 0.00 | 1, 0.00 | 1, 0.00 |
| The forward builders: the shared arrays, the rest | 1, 0.01 | 1, 0.01 | 1, 0.01 |
| Each root's `rdm3` | 1, 0.00 | 1, 0.00 | 1, 0.00 |
| The pair's `trans_rdm3` | 1, 0.00 | 1, 0.00 | 1, 0.00 |
| E[W]'s walk forward | 1, 0.11 | 1, 0.10 | 1, 0.12 |
| The class walks backwards | 2, 0.23 | 2, 0.21 | 2, 0.28 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 2, 0.00 | 2, 0.00 | 2, 0.00 |
| The builders backwards | 2, 0.00 | 2, 0.00 | 3, 0.01 |
| The RDM adjoints: `rdm3_adjoint` | 2, 0.00 | 2, 0.00 | 3, 0.00 |
| rest: E[W] backwards | 2, 0.00 | 2, 0.00 | 2, 0.00 |
| The state's orbital source, z^c and Φ, right-hand side | 10, 0.02 | 10, 0.02 | 10, 0.02 |
| The Lagrangian's Z-vector | 2, 0.31 | 2, 0.30 | 2, 0.33 |
| The Lagrangian's symmetry gate | 2, 0.00 | 2, 0.00 | 2, 0.00 |
| h_PQ's orbital source, z^c and Φ, right-hand side |  |  | 5, 0.01 |
| h_PQ's Z-vector |  |  | 1, 0.20 |
| h_PQ's symmetry gate |  |  | 1, 0.00 |
| rest: h_PQ lagrangian |  |  | 1, 0.00 |
| D^PT2's second forward walk of the diagonal pairs' kets |  |  | 1, 0.04 |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) |  |  | 2, 0.00 |
| rest: lagrangian | 1, 0.01 | 1, 0.01 | 1, 0.01 |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1, 0.00 | 1, 0.00 | 1, 0.00 |
| The derivative passes' prelude: J/K at the point | 1, 0.00 | 1, 0.00 | 1, 0.00 |
| The derivative pass, an adjoint each | 1, 0.26 | 1, 0.26 | 1, 0.32 |
| rest: df_gradient | 1, 0.00 | 1, 0.00 | 1, 0.00 |
| densities | 1, 0.00 | 1, 0.00 | 1, 0.00 |
| The one-electron gradient, host | 1, 0.05 | 1, 0.04 | 1, 0.04 |
| The host sum: `gradient`'s metric terms | 2, 0.00 | 2, 0.00 | 2, 0.01 |
| rest: gradient | 1, 0.00 | 1, 0.00 | 1, 0.00 |
| The host sum: `nac`'s one-electron terms |  |  | 1, 0.02 |
| rest: nac |  |  | 1, 0.00 |
| **Sum** | **1.79** | **1.76** | **2.28** |

| Row (walks) | All-electron, `step`: calls, s | Frozen core, `step`: calls, s | All-electron, with `[nac]`, `step`: calls, s |
|---|---:|---:|---:|
| ket backwards › sr backwards' own: its reverse | 6, 0.04 | 6, 0.04 | 6, 0.05 |
| ket backwards › si backwards' own: its reverse | 6, 0.05 | 6, 0.05 | 6, 0.05 |
| ket backwards › sijr backwards' own: its reverse | 6, 0.02 | 6, 0.01 | 6, 0.03 |
| ket backwards › srsi backwards' own: its reverse | 6, 0.01 | 6, 0.01 | 6, 0.02 |
| ket backwards › srs backwards' own: its reverse | 6, 0.03 | 6, 0.03 | 6, 0.04 |
| ket backwards › sij backwards' own: its reverse | 6, 0.02 | 6, 0.02 | 6, 0.02 |
| ket backwards › sir backwards' own: its reverse | 6, 0.04 | 6, 0.04 | 6, 0.05 |
| sijrs backwards' own: Sijrs' reverse | 2, 0.01 | 2, 0.00 | 2, 0.01 |
| every row under 1 % | 0.00 | 0.00 | 0.00 |
| **Sum** | **0.23** | **0.21** | **0.28** |

| Row (rhs) | All-electron, `step`: calls, s | Frozen core, `step`: calls, s | All-electron, with `[nac]`, `step`: calls, s |
|---|---:|---:|---:|
| the state's orbital source › D, Λ's device rows back-transformed against B | 8, 0.00 | 8, 0.00 | 8, 0.00 |
| the state's orbital source › D, Λ's device rows back-transformed against B › waits | 28, 0.00 | 28, 0.00 | 28, 0.00 |
| the state's orbital source › D up, X and A | 4, 0.00 | 4, 0.00 | 4, 0.00 |
| the state's z^c adjoint › γ and D | 2, 0.00 | 2, 0.00 | 2, 0.00 |
| the state's z^c adjoint › the batch's contractions | 2, 0.00 | 2, 0.00 | 2, 0.00 |
| the state's z^c adjoint › 𝒲 and Φ down, the sigma's operator | 2, 0.00 | 2, 0.00 | 2, 0.00 |
| the state's z^c adjoint › y^c | 2, 0.00 | 2, 0.00 | 2, 0.00 |
| the state's right-hand side › broadcast | 6, 0.00 | 6, 0.00 | 6, 0.00 |
| the state's right-hand side › contract | 6, 0.00 | 6, 0.00 | 6, 0.00 |
| the state's right-hand side › contract › rows of B | 8, 0.00 | 8, 0.00 | 8, 0.00 |
| the state's right-hand side › contract › half-transform | 4, 0.00 | 4, 0.00 | 4, 0.00 |
| the state's right-hand side › contract › J | 176, 0.00 | 176, 0.00 | 176, 0.00 |
| the state's right-hand side › contract › K | 4, 0.00 | 4, 0.00 | 4, 0.00 |
| the state's right-hand side › transform | 2, 0.00 | 2, 0.00 | 2, 0.00 |
| rest: no scope | 1, 0.00 | 1, 0.00 | 1, 0.01 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B |  |  | 4, 0.00 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B › waits |  |  | 14, 0.00 |
| h_PQ's z^c adjoint › 𝒲 and Φ down, the sigma's operator |  |  | 1, 0.00 |
| h_PQ's right-hand side › contract › rows of B |  |  | 8, 0.00 |
| h_PQ's right-hand side › contract › J |  |  | 176, 0.00 |
| h_PQ's right-hand side › contract › K |  |  | 4, 0.00 |
| h_PQ's right-hand side › transform |  |  | 2, 0.00 |
| every row under 1 % | 0.00 | 0.00 | 0.00 |
| **Sum** | **0.02** | **0.02** | **0.03** |

| Row (solves) | All-electron, `step`: calls, s | Frozen core, `step`: calls, s | All-electron, with `[nac]`, `step`: calls, s |
|---|---:|---:|---:|
| The Lagrangian's Z-vector › the J/K pass | 108, 0.04 | 106, 0.04 | 108, 0.04 |
| The Lagrangian's Z-vector › no scope | 1, 0.27 | 1, 0.27 | 1, 0.29 |
| The CASSCF's `step` › the J/K pass | 131, 0.05 | 131, 0.05 | 131, 0.05 |
| The CASSCF's `step` › no scope | 1, 0.27 | 1, 0.27 | 1, 0.29 |
| h_PQ's Z-vector › the J/K pass |  |  | 66, 0.03 |
| h_PQ's Z-vector › no scope |  |  | 1, 0.18 |
| every row under 1 % | 0.00 | 0.00 | 0.00 |
| **Sum** | **0.63** | **0.63** | **0.89** |

## Decapentaene SA2-CAS(10,10)

| Count | All-electron, `step` | Frozen core, `step` | All-electron, with `[nac]`, `step` | All-electron, `cold` | Frozen core, `cold` |
|---|---:|---:|---:|---:|---:|
| Wall time, the run, s | 3.9 | 3.7 | 4.6 | 6.9 | 4.9 |
| The steps' runs, s | 2.9 | 2.8 | 3.6 | 4.8 | 4.1 |
| Blocked in a sync, s | 1.0 | 1.0 | 1.3 | 1.8 | 1.8 |
| Frozen orbitals, of the core | 0 of 31 | 10 of 31 | 0 of 31 | 0 of 31 | 10 of 31 |
| CASSCF macro iterations | 3 | 3 | 3 | 4 | 4 |
| CASSCF orbital Hessian products | 9 | 9 | 9 | 13 | 13 |
| CASSCF J/K calls | 49 | 49 | 49 | 71 | 71 |
| CASSCF sigmas | 544 | 544 | 544 | 770 | 769 |
| Z-vector products, a call each (probe) | 6, 7 (0) | 6, 7 (0) | 6, 7, 7 (0) | 17, 17 (11) | 17, 17 (11) |
| Z-vector sigmas | 979 | 978 | 1498 | 3424 | 3436 |
| J/K passes, the whole run | 124 | 124 | 150 | 242 | 242 |
| Syncs, the whole run | 7514 | 7504 | 9417 | 15930 | 15946 |
| Device peak, planned, of the cap | 4.81 GiB of 89.07 GiB | 4.50 GiB of 89.05 GiB | 5.63 GiB of 89.07 GiB | 4.81 GiB of 89.07 GiB | 4.50 GiB of 89.06 GiB |
| Device peak, sampled, less what was in use, MiB | 7325 | 7010 | 8160 | 7327 | 7013 |
| Claims granted, of the units asked | `EriRows` 976 of 976, 151.13 MiB<br>`LambdaCore` 31 of 31, 92.33 MiB<br>`BMoCorners` 190 of 190, 73.41 MiB<br>`BMoWhole` 1 of 1, 297.85 MiB<br>`GammaStores` 200 of 200, 893.55 MiB<br>`LambdaRest` 169 of 169, 503.37 MiB | `EriRows` 976 of 976, 151.13 MiB<br>`LambdaCore` 31 of 31, 92.33 MiB<br>`BMoCorners` 180 of 180, 49.73 MiB<br>`BMoWhole` 1 of 1, 297.85 MiB<br>`GammaStores` 200 of 200, 893.55 MiB<br>`LambdaRest` 169 of 169, 503.37 MiB | `EriRows` 976 of 976, 151.13 MiB<br>`LambdaCore` 31 of 31, 138.50 MiB<br>`BMoCorners` 190 of 190, 73.41 MiB<br>`BMoWhole` 1 of 1, 297.85 MiB<br>`GammaStores` 200 of 200, 1.16 GiB<br>`LambdaRest` 169 of 169, 755.05 MiB | `EriRows` 976 of 976, 151.13 MiB<br>`LambdaCore` 31 of 31, 92.33 MiB<br>`BMoCorners` 190 of 190, 73.41 MiB<br>`BMoWhole` 1 of 1, 297.85 MiB<br>`GammaStores` 200 of 200, 893.55 MiB<br>`LambdaRest` 169 of 169, 503.37 MiB | `EriRows` 976 of 976, 151.13 MiB<br>`LambdaCore` 31 of 31, 92.33 MiB<br>`BMoCorners` 180 of 180, 49.73 MiB<br>`BMoWhole` 1 of 1, 297.85 MiB<br>`GammaStores` 200 of 200, 893.55 MiB<br>`LambdaRest` 169 of 169, 503.37 MiB |
| Load average at the start | 2.2 | 6.7 | 5.6 | 4.9 | 1.9 |
| Commit | `e1659c50f` | `e1659c50f` | `e1659c50f` | `e1659c50f` | `e1659c50f` |

| Row (stages) | All-electron, `step`: calls, s | Frozen core, `step`: calls, s | All-electron, with `[nac]`, `step`: calls, s |
|---|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 1, 0.25 | 1, 0.25 | 1, 0.25 |
| The CASSCF | 1, 0.53 | 1, 0.54 | 1, 0.53 |
| H̃'s point: h, B over every pair, F, the Hessian | 1, 0.07 | 1, 0.07 | 1, 0.07 |
| rest: QD forward, H_eff | 1, 0.00 | 1, 0.00 | 1, 0.00 |
| The forward builders: the shared arrays, the rest | 1, 0.04 | 1, 0.03 | 1, 0.04 |
| Each root's `rdm3` | 1, 0.02 | 1, 0.02 | 1, 0.02 |
| The pair's `trans_rdm3` | 1, 0.01 | 1, 0.01 | 1, 0.01 |
| E[W]'s walk forward | 1, 0.25 | 1, 0.21 | 1, 0.26 |
| The class walks backwards | 2, 0.64 | 2, 0.54 | 2, 0.68 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 2, 0.01 | 2, 0.01 | 2, 0.02 |
| The builders backwards | 2, 0.01 | 2, 0.01 | 3, 0.02 |
| The RDM adjoints: `rdm3_adjoint` | 2, 0.04 | 2, 0.04 | 3, 0.06 |
| rest: E[W] backwards | 2, 0.00 | 2, 0.00 | 2, 0.00 |
| The state's orbital source, z^c and Φ, right-hand side | 10, 0.07 | 10, 0.07 | 10, 0.07 |
| The Lagrangian's Z-vector | 2, 0.39 | 2, 0.39 | 2, 0.39 |
| The Lagrangian's symmetry gate | 2, 0.00 | 2, 0.00 | 2, 0.00 |
| h_PQ's orbital source, z^c and Φ, right-hand side |  |  | 5, 0.05 |
| h_PQ's Z-vector |  |  | 1, 0.21 |
| h_PQ's symmetry gate |  |  | 1, 0.00 |
| rest: h_PQ lagrangian |  |  | 1, 0.00 |
| D^PT2's second forward walk of the diagonal pairs' kets |  |  | 1, 0.15 |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) |  |  | 2, 0.00 |
| rest: lagrangian | 1, 0.03 | 1, 0.03 | 1, 0.03 |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1, 0.00 | 1, 0.01 | 1, 0.01 |
| The derivative passes' prelude: J/K at the point | 1, 0.02 | 1, 0.02 | 1, 0.02 |
| The derivative pass, an adjoint each | 1, 0.38 | 1, 0.38 | 1, 0.48 |
| rest: df_gradient | 1, 0.00 | 1, 0.00 | 1, 0.00 |
| densities | 1, 0.00 | 1, 0.00 | 1, 0.00 |
| The one-electron gradient, host | 1, 0.13 | 1, 0.13 | 1, 0.16 |
| The host sum: `gradient`'s metric terms | 2, 0.01 | 2, 0.01 | 2, 0.03 |
| rest: gradient | 1, 0.00 | 1, 0.00 | 1, 0.00 |
| The host sum: `nac`'s one-electron terms |  |  | 1, 0.05 |
| rest: nac |  |  | 1, 0.00 |
| **Sum** | **2.91** | **2.76** | **3.60** |

| Row (walks) | All-electron, `step`: calls, s | Frozen core, `step`: calls, s | All-electron, with `[nac]`, `step`: calls, s |
|---|---:|---:|---:|
| ket backwards › sr backwards' own: its reverse | 4, 0.14 | 4, 0.14 | 4, 0.14 |
| ket backwards › si backwards' own: its reverse | 4, 0.14 | 4, 0.14 | 4, 0.14 |
| ket backwards › sijr backwards' own: its reverse | 4, 0.07 | 4, 0.04 | 4, 0.08 |
| ket backwards › srsi backwards' own: its reverse | 4, 0.04 | 4, 0.03 | 4, 0.05 |
| ket backwards › srs backwards' own: its reverse | 4, 0.10 | 4, 0.10 | 4, 0.11 |
| ket backwards › sij backwards' own: its reverse | 4, 0.03 | 4, 0.02 | 4, 0.03 |
| ket backwards › sir backwards' own: its reverse | 4, 0.07 | 4, 0.05 | 4, 0.07 |
| sijrs backwards' own: Sijrs' reverse | 2, 0.06 | 2, 0.03 | 2, 0.06 |
| every row under 1 % | 0.00 | 0.00 | 0.00 |
| **Sum** | **0.64** | **0.54** | **0.68** |

| Row (rhs) | All-electron, `step`: calls, s | Frozen core, `step`: calls, s | All-electron, with `[nac]`, `step`: calls, s |
|---|---:|---:|---:|
| the state's orbital source › D, Λ's device rows back-transformed against B | 8, 0.00 | 8, 0.00 | 8, 0.00 |
| the state's orbital source › D, Λ's device rows back-transformed against B › waits | 32, 0.01 | 32, 0.01 | 32, 0.01 |
| the state's z^c adjoint › the batch's contractions | 6, 0.00 | 6, 0.00 | 6, 0.00 |
| the state's z^c adjoint › 𝒲 and Φ down, the sigma's operator | 2, 0.01 | 2, 0.01 | 2, 0.01 |
| the state's right-hand side › broadcast | 6, 0.00 | 6, 0.00 | 6, 0.00 |
| the state's right-hand side › contract › rows of B | 12, 0.00 | 12, 0.00 | 12, 0.00 |
| the state's right-hand side › contract › J | 456, 0.02 | 456, 0.02 | 456, 0.02 |
| the state's right-hand side › contract › K | 8, 0.00 | 8, 0.00 | 8, 0.00 |
| the state's right-hand side › transform | 2, 0.00 | 2, 0.00 | 2, 0.00 |
| rest: no scope | 1, 0.01 | 1, 0.01 | 1, 0.01 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B |  |  | 4, 0.00 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B › waits |  |  | 16, 0.01 |
| h_PQ's z^c adjoint › 𝒲 and Φ down, the sigma's operator |  |  | 1, 0.00 |
| h_PQ's right-hand side › broadcast |  |  | 6, 0.00 |
| h_PQ's right-hand side › contract › rows of B |  |  | 12, 0.00 |
| h_PQ's right-hand side › contract › J |  |  | 456, 0.02 |
| h_PQ's right-hand side › transform |  |  | 2, 0.00 |
| every row under 1 % | 0.00 | 0.00 | 0.01 |
| **Sum** | **0.07** | **0.07** | **0.13** |

| Row (solves) | All-electron, `step`: calls, s | Frozen core, `step`: calls, s | All-electron, with `[nac]`, `step`: calls, s |
|---|---:|---:|---:|
| The Lagrangian's Z-vector › the J/K pass | 34, 0.04 | 34, 0.04 | 34, 0.04 |
| The Lagrangian's Z-vector › no scope | 1, 0.35 | 1, 0.35 | 1, 0.35 |
| The CASSCF's `step` › the J/K pass | 40, 0.05 | 40, 0.05 | 40, 0.05 |
| The CASSCF's `step` › no scope | 1, 0.18 | 1, 0.19 | 1, 0.18 |
| h_PQ's Z-vector › the J/K pass |  |  | 18, 0.02 |
| h_PQ's Z-vector › no scope |  |  | 1, 0.19 |
| every row under 1 % | 0.00 | 0.00 | 0.00 |
| **Sum** | **0.63** | **0.63** | **0.84** |

## The L-RSB geometry at SA2-CAS(10,10)

| Count | All-electron, `step` | Frozen core, `step` | All-electron, with `[nac]`, `step` | All-electron, `cold` | Frozen core, `cold` |
|---|---:|---:|---:|---:|---:|
| Wall time, the run, s | 38.8 | 33.6 | 43.4 | 49.7 | 43.5 |
| The steps' runs, s | 33.9 | 27.4 | 37.5 | 44.4 | 38.5 |
| Blocked in a sync, s | 13.6 | 12.3 | 16.6 | 20.2 | 19.7 |
| Frozen orbitals, of the core | 0 of 88 | 25 of 88 | 0 of 88 | 0 of 88 | 25 of 88 |
| CASSCF macro iterations | 4 | 4 | 4 | 5 | 5 |
| CASSCF orbital Hessian products | 20 | 20 | 20 | 25 | 25 |
| CASSCF J/K calls | 142 | 142 | 142 | 185 | 185 |
| CASSCF sigmas | 1186 | 1186 | 1186 | 1461 | 1461 |
| Z-vector products, a call each (probe) | 10, 10 (0) | 10, 10 (0) | 10, 10, 13 (0) | 31, 31 (14) | 31, 31 (14) |
| Z-vector sigmas | 1348 | 1348 | 2192 | 5269 | 5270 |
| J/K passes, the whole run | 257 | 257 | 295 | 444 | 444 |
| Syncs, the whole run | 92856 | 92750 | 108433 | 182230 | 182124 |
| Device peak, planned, of the cap | 40.92 GiB of 89.07 GiB | 40.51 GiB of 87.03 GiB | 52.07 GiB of 87.04 GiB | 40.93 GiB of 88.56 GiB | 40.51 GiB of 87.06 GiB |
| Device peak, sampled, less what was in use, MiB | 44960 | 51032 | 55711 | 48462 | 44955 |
| Claims granted, of the units asked | `EriRows` 2578 of 2578, 2.71 GiB<br>`LambdaCore` 88 of 88, 1.79 GiB<br>`BMoCorners` 520 of 520, 1.46 GiB<br>`BMoWhole` 1 of 1, 5.40 GiB<br>`GammaStores` 530 of 530, 16.19 GiB<br>`LambdaRest` 442 of 442, 9.00 GiB | `EriRows` 2578 of 2578, 2.71 GiB<br>`LambdaCore` 88 of 88, 1.79 GiB<br>`BMoCorners` 495 of 495, 1.05 GiB<br>`BMoWhole` 1 of 1, 5.40 GiB<br>`GammaStores` 530 of 530, 16.19 GiB<br>`LambdaRest` 442 of 442, 9.00 GiB | `EriRows` 2578 of 2578, 2.71 GiB<br>`LambdaCore` 88 of 88, 2.69 GiB<br>`BMoCorners` 520 of 520, 1.46 GiB<br>`BMoWhole` 1 of 1, 5.40 GiB<br>`GammaStores` 530 of 530, 21.58 GiB<br>`LambdaRest` 442 of 442, 13.50 GiB | `EriRows` 2578 of 2578, 2.71 GiB<br>`LambdaCore` 88 of 88, 1.79 GiB<br>`BMoCorners` 520 of 520, 1.46 GiB<br>`BMoWhole` 1 of 1, 5.40 GiB<br>`GammaStores` 530 of 530, 16.19 GiB<br>`LambdaRest` 442 of 442, 9.00 GiB | `EriRows` 2578 of 2578, 2.71 GiB<br>`LambdaCore` 88 of 88, 1.79 GiB<br>`BMoCorners` 495 of 495, 1.05 GiB<br>`BMoWhole` 1 of 1, 5.40 GiB<br>`GammaStores` 530 of 530, 16.19 GiB<br>`LambdaRest` 442 of 442, 9.00 GiB |
| Load average at the start | 17.4 | 4.1 | 2.5 | 24.0 | 1.8 |
| Commit | `e1659c50f` | `e1659c50f` | `e1659c50f` | `e1659c50f` | `e1659c50f` |

| Row (stages) | All-electron, `step`: calls, s | Frozen core, `step`: calls, s | All-electron, with `[nac]`, `step`: calls, s |
|---|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 1, 1.79 | 1, 1.75 | 1, 1.76 |
| The CASSCF | 1, 5.38 | 1, 5.27 | 1, 5.25 |
| H̃'s point: h, B over every pair, F, the Hessian | 1, 2.52 | 1, 2.44 | 1, 2.62 |
| rest: QD forward, H_eff | 1, 0.00 | 1, 0.00 | 1, 0.00 |
| The forward builders: the shared arrays, the rest | 1, 0.63 | 1, 0.59 | 1, 0.59 |
| Each root's `rdm3` | 1, 0.02 | 1, 0.02 | 1, 0.02 |
| The pair's `trans_rdm3` | 1, 0.01 | 1, 0.01 | 1, 0.01 |
| E[W]'s walk forward | 1, 3.08 | 1, 2.05 | 1, 3.04 |
| The class walks backwards | 2, 8.67 | 2, 5.16 | 2, 9.28 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 2, 0.01 | 2, 0.01 | 2, 0.02 |
| The builders backwards | 2, 0.18 | 2, 0.16 | 3, 0.26 |
| The RDM adjoints: `rdm3_adjoint` | 2, 0.04 | 2, 0.04 | 3, 0.06 |
| rest: E[W] backwards | 2, 0.00 | 2, 0.00 | 2, 0.00 |
| The state's orbital source, z^c and Φ, right-hand side | 10, 2.45 | 10, 2.22 | 10, 2.27 |
| The Lagrangian's Z-vector | 2, 2.66 | 2, 1.80 | 2, 1.83 |
| The Lagrangian's symmetry gate | 2, 0.00 | 2, 0.00 | 2, 0.00 |
| h_PQ's orbital source, z^c and Φ, right-hand side |  |  | 5, 1.46 |
| h_PQ's Z-vector |  |  | 1, 1.14 |
| h_PQ's symmetry gate |  |  | 1, 0.00 |
| rest: h_PQ lagrangian |  |  | 1, 0.00 |
| D^PT2's second forward walk of the diagonal pairs' kets |  |  | 1, 0.26 |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) |  |  | 2, 0.02 |
| rest: lagrangian | 1, 0.39 | 1, 0.39 | 1, 0.48 |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1, 0.03 | 1, 0.02 | 1, 0.03 |
| The derivative passes' prelude: J/K at the point | 1, 0.35 | 1, 0.34 | 1, 0.34 |
| The derivative pass, an adjoint each | 1, 4.25 | 1, 3.64 | 1, 4.77 |
| rest: df_gradient | 1, 0.00 | 1, 0.00 | 1, 0.00 |
| densities | 1, 0.00 | 1, 0.00 | 1, 0.00 |
| The one-electron gradient, host | 1, 1.42 | 1, 1.40 | 1, 1.59 |
| The host sum: `gradient`'s metric terms | 2, 0.03 | 2, 0.04 | 2, 0.05 |
| rest: gradient | 1, 0.00 | 1, 0.00 | 1, 0.00 |
| The host sum: `nac`'s one-electron terms |  |  | 1, 0.35 |
| rest: nac |  |  | 1, 0.00 |
| **Sum** | **33.91** | **27.37** | **37.50** |

| Row (walks) | All-electron, `step`: calls, s | Frozen core, `step`: calls, s | All-electron, with `[nac]`, `step`: calls, s |
|---|---:|---:|---:|
| ket backwards › sr backwards' own: its reverse | 4, 0.15 | 4, 0.15 | 4, 0.16 |
| ket backwards › si backwards' own: its reverse | 4, 0.14 | 4, 0.14 | 4, 0.14 |
| ket backwards › sijr backwards' own: its reverse | 4, 1.68 | 4, 0.81 | 4, 1.63 |
| ket backwards › srsi backwards' own: its reverse | 4, 1.52 | 4, 1.05 | 4, 2.07 |
| ket backwards › srs backwards' own: its reverse | 4, 0.76 | 4, 0.71 | 4, 0.77 |
| ket backwards › sij backwards' own: its reverse | 4, 0.08 | 4, 0.07 | 4, 0.07 |
| ket backwards › sir backwards' own: its reverse | 4, 0.36 | 4, 0.25 | 4, 0.36 |
| sijrs backwards' own: Sijrs' reverse | 2, 3.75 | 2, 1.89 | 2, 3.73 |
| sijrs backwards › slab › block fetch › block copy on gpu0 | 592, 0.06 | 248, 0.03 | 908, 0.10 |
| every row under 1 % | 0.16 | 0.06 | 0.26 |
| **Sum** | **8.67** | **5.16** | **9.28** |

| Row (rhs) | All-electron, `step`: calls, s | Frozen core, `step`: calls, s | All-electron, with `[nac]`, `step`: calls, s |
|---|---:|---:|---:|
| the state's orbital source › D, Λ's device rows back-transformed against B | 92, 0.20 | 92, 0.18 | 92, 0.19 |
| the state's orbital source › D, Λ's device rows back-transformed against B › waits | 2208, 1.04 | 2208, 1.09 | 2208, 1.13 |
| the state's z^c adjoint › the batch's contractions | 88, 0.06 | 88, 0.06 | 88, 0.06 |
| the state's z^c adjoint › 𝒲 and Φ down, the sigma's operator | 2, 0.15 | 2, 0.15 | 2, 0.15 |
| the state's right-hand side › contract › rows of B | 166, 0.06 | 166, 0.05 | 166, 0.05 |
| the state's right-hand side › contract › J | 8756, 0.66 | 8756, 0.50 | 8756, 0.50 |
| the state's right-hand side › transform | 2, 0.14 | 2, 0.07 | 2, 0.07 |
| rest: no scope | 1, 0.06 | 1, 0.04 | 1, 0.07 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B |  |  | 46, 0.09 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B › waits |  |  | 1104, 0.55 |
| h_PQ's z^c adjoint › 𝒲 and Φ down, the sigma's operator |  |  | 1, 0.08 |
| h_PQ's right-hand side › contract › rows of B |  |  | 166, 0.05 |
| h_PQ's right-hand side › contract › J |  |  | 8756, 0.50 |
| h_PQ's right-hand side › transform |  |  | 2, 0.07 |
| every row under 1 % | 0.09 | 0.08 | 0.17 |
| **Sum** | **2.45** | **2.22** | **3.73** |

| Row (solves) | All-electron, `step`: calls, s | Frozen core, `step`: calls, s | All-electron, with `[nac]`, `step`: calls, s |
|---|---:|---:|---:|
| The Lagrangian's Z-vector › the J/K pass | 48, 1.41 | 48, 1.03 | 48, 1.04 |
| The Lagrangian's Z-vector › no scope | 1, 1.25 | 1, 0.77 | 1, 0.79 |
| The CASSCF's `step` › the J/K pass | 130, 3.03 | 130, 3.06 | 130, 3.05 |
| The CASSCF's `step` › no scope | 1, 0.74 | 1, 0.63 | 1, 0.62 |
| h_PQ's Z-vector › the J/K pass |  |  | 30, 0.65 |
| h_PQ's Z-vector › no scope |  |  | 1, 0.49 |
| every row under 1 % | 0.00 | 0.00 | 0.00 |
| **Sum** | **6.43** | **5.49** | **6.64** |

## Full L-RSB's plans

| Device 0 | All-electron, default | Frozen core, default | All-electron, with `[nac]`, default |
|---|---:|---:|---:|
| **The plan** | **accepted** | **accepted** | **accepted** |
| outputs (sum) | 1.16 GiB | 1.16 GiB | 1.19 GiB |
| scratch (packed) | 5.58 GiB | 5.58 GiB | 6.14 GiB |
| blas workspace | 128.00 MiB | 128.00 MiB | 128.00 MiB |
| remainder | 36.53 GiB | 36.11 GiB | 47.32 GiB |
| total | 43.39 GiB | 42.98 GiB | 54.77 GiB |
| cap used | 89.06 GiB | 88.47 GiB | 88.24 GiB |

| Claim, in rank order | Step | All-electron, default | Frozen core, default | All-electron, with `[nac]`, default |
|---|---|---:|---:|---:|
| `EriRows` | eri | 2578 of 2578, 2.71 GiB | 2578 of 2578, 2.71 GiB | 2578 of 2578, 2.71 GiB |
| `LambdaCore` | nevpt2_response | 87 of 87, 1.77 GiB | 87 of 87, 1.77 GiB | 87 of 87, 2.66 GiB |
| `BMoCorners` | nevpt2_response | 518 of 518, 1.44 GiB | 493 of 493, 1.03 GiB | 518 of 518, 1.44 GiB |
| `BMoWhole` | nevpt2_response | 1 of 1, 5.40 GiB | 1 of 1, 5.40 GiB | 1 of 1, 5.40 GiB |
| `GammaStores` | df_gradient | 530 of 530, 16.19 GiB | 530 of 530, 16.19 GiB | 530 of 530, 21.58 GiB |
| `LambdaRest` | nevpt2_response | 443 of 443, 9.02 GiB | 443 of 443, 9.02 GiB | 443 of 443, 13.53 GiB |
