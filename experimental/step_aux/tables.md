# The tables

Written by `aux.py page` from `aux.json`;
[`README.md`](README.md) reads them.

## The sets

| Set | on H | on C | on N | Full L-RSB |
|---|---:|---:|---:|---:|
| cc-pVDZ-JKFIT | 23 | 70 | 70 | 2578 |
| cc-pVDZ-acCD-6-6 | 15 | 79 | 79 | 2515 |
| acCD, 1e-5 | 15 | 70 | 70 | 2290 |
| cc-pVDZ-acCD-4-4 | 14 | 64 | 69 | 2109 |
| acCD, 1e-8 | 15 | 86 | 86 | 2690 |

## PSB3 SA3-CAS(6,6), QD states 0 and 1

Against cc-pVDZ-JKFIT:

| Set | Δgap, meV | ΔE, states 0, 1, hartree | max \|Δg\|, states 0, 1, hartree/bohr | rms Δg, states 0, 1 | Coupling, largest \|Δ\| | Its norm | Coupling × gap, largest \|Δ\| | State overlaps, 0 and 1 | Coupling's sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cc-pVDZ-acCD-6-6 | +0.34 | -5.6e-04, -5.4e-04 | 5.5e-05, 6.8e-05 | 2.7e-05, 2.5e-05 | 0.03 % | -0.01 % | 0.04 % | 1.000000, 1.000000 | flipped |
| acCD, 1e-5 | +0.34 | -5.4e-04, -5.2e-04 | 5.6e-05, 6.4e-05 | 2.7e-05, 2.5e-05 | 0.03 % | -0.01 % | 0.04 % | 1.000000, 1.000000 | flipped |
| cc-pVDZ-acCD-4-4 | +0.28 | -4.7e-04, -4.6e-04 | 5.6e-05, 6.9e-05 | 2.6e-05, 2.5e-05 | 0.04 % | -0.01 % | 0.04 % | 1.000000, 1.000000 | flipped |
| acCD, 1e-8 | +0.33 | -5.6e-04, -5.5e-04 | 5.5e-05, 6.8e-05 | 2.7e-05, 2.5e-05 | 0.02 % | -0.01 % | 0.04 % | 1.000000, 1.000000 | flipped |

Against acCD, 1e-8:

| Set | Δgap, meV | ΔE, states 0, 1, hartree | max \|Δg\|, states 0, 1, hartree/bohr | rms Δg, states 0, 1 | Coupling, largest \|Δ\| | Its norm | Coupling × gap, largest \|Δ\| | State overlaps, 0 and 1 | Coupling's sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cc-pVDZ-JKFIT | -0.33 | 5.6e-04, 5.5e-04 | 5.5e-05, 6.8e-05 | 2.7e-05, 2.5e-05 | 0.02 % | +0.01 % | 0.04 % | 1.000000, 1.000000 | flipped |
| cc-pVDZ-acCD-6-6 | +0.01 | 4.7e-06, 5.2e-06 | 1.3e-06, 1.4e-06 | 4.6e-07, 4.4e-07 | 0.00 % | -0.00 % | 0.00 % | 1.000000, 1.000000 | same |
| acCD, 1e-5 | +0.01 | 2.5e-05, 2.5e-05 | 3.4e-06, 3.9e-06 | 1.2e-06, 1.1e-06 | 0.00 % | -0.00 % | 0.00 % | 1.000000, 1.000000 | same |
| cc-pVDZ-acCD-4-4 | -0.05 | 9.4e-05, 9.2e-05 | 6.6e-06, 6.0e-06 | 2.2e-06, 2.1e-06 | 0.03 % | +0.00 % | 0.03 % | 1.000000, 1.000000 | same |

| `cold` | cc-pVDZ-JKFIT | cc-pVDZ-acCD-6-6 | acCD, 1e-5 | cc-pVDZ-acCD-4-4 | acCD, 1e-8 |
|---|---:|---:|---:|---:|---:|
| Aux functions | 604 | 594 | 540 | 501 | 636 |
| Aux shells | 216 | 194 | 176 | 157 | 212 |
| Their primitives | 216 | 2410 | 1946 | 1494 | 3432 |
| QD gap, eV | 1.07824 | 1.07858 | 1.07858 | 1.07852 | 1.07857 |
| Largest gradient component, states 0, 1 | 2.2e-01, 2.7e-01 | 2.2e-01, 2.7e-01 | 2.2e-01, 2.7e-01 | 2.2e-01, 2.7e-01 | 2.2e-01, 2.7e-01 |
| Largest coupling component, 1/bohr | 0.4155 | 0.4154 | 0.4154 | 0.4155 | 0.4154 |
| CASSCF macros, `converged` | 7 | 7 | 7 | 7 | 7 |
| CASSCF macros, this run | 6 | 6 | 6 | 6 | 6 |
| Its orbital gradient at the end | 7.5e-09 | 7.5e-09 | 7.5e-09 | 7.5e-09 | 7.5e-09 |
| Its Hessian products | 44 | 44 | 44 | 44 | 44 |
| Its J/K calls | 141 | 141 | 141 | 141 | 141 |
| Its sigmas | 2564 | 2565 | 2565 | 2565 | 2565 |
| Z-vector products (probe) | 38, 38, 43 (17) | 38, 38, 43 (18) | 38, 38, 43 (18) | 38, 38, 43 (18) | 38, 38, 43 (18) |
| Z-vector sigmas | 8955 | 9011 | 9011 | 9011 | 9011 |
| Z-vector residuals, states 0, 1 and h_PQ, each over its tolerance | 0.46, 0.45, 0.49 | 0.45, 0.44, 0.48 | 0.45, 0.45, 0.49 | 0.45, 0.45, 0.48 | 0.45, 0.44, 0.49 |
| J/K passes, the whole run | 503 | 505 | 505 | 505 | 505 |
| Syncs, the whole run | 18943 | 19267 | 19362 | 19446 | 19262 |
| Device peak, planned | 1.30 GiB | 1.29 GiB | 1.20 GiB | 1.14 GiB | 1.35 GiB |
| Device peak, sampled, less what was in use, MiB | 2089 | 2128 | 1902 | 1840 | 2172 |
| Claims granted | `EriRows` 604 of 604, 36.27 MiB<br>`LambdaCore` 19 of 19, 32.57 MiB<br>`BMoCorners` 118 of 118, 17.34 MiB<br>`BMoWhole` 1 of 1, 70.85 MiB<br>`GammaStores` 124 of 124, 283.42 MiB<br>`LambdaRest` 105 of 105, 179.99 MiB | `EriRows` 594 of 594, 35.67 MiB<br>`LambdaCore` 19 of 19, 32.03 MiB<br>`BMoCorners` 118 of 118, 17.05 MiB<br>`BMoWhole` 1 of 1, 69.68 MiB<br>`GammaStores` 124 of 124, 278.73 MiB<br>`LambdaRest` 105 of 105, 177.01 MiB | `EriRows` 540 of 540, 32.42 MiB<br>`LambdaCore` 19 of 19, 29.12 MiB<br>`BMoCorners` 118 of 118, 15.50 MiB<br>`BMoWhole` 1 of 1, 63.35 MiB<br>`GammaStores` 124 of 124, 253.39 MiB<br>`LambdaRest` 105 of 105, 160.92 MiB | `EriRows` 501 of 501, 30.08 MiB<br>`LambdaCore` 19 of 19, 27.02 MiB<br>`BMoCorners` 118 of 118, 14.38 MiB<br>`BMoWhole` 1 of 1, 58.77 MiB<br>`GammaStores` 124 of 124, 235.09 MiB<br>`LambdaRest` 105 of 105, 149.30 MiB | `EriRows` 636 of 636, 38.19 MiB<br>`LambdaCore` 19 of 19, 34.30 MiB<br>`BMoCorners` 118 of 118, 18.25 MiB<br>`BMoWhole` 1 of 1, 74.61 MiB<br>`GammaStores` 124 of 124, 298.44 MiB<br>`LambdaRest` 105 of 105, 189.53 MiB |
| The steps' runs, s | 11.1 | 14.4 | 13.9 | 12.9 | 15.1 |
| Blocked in a sync, s | 9.0 | 11.5 | 11.3 | 10.5 | 11.7 |
| Load average at the start | 2.1 | 2.5 | 2.2 | 2.1 | 1.9 |

| Stage, s | cc-pVDZ-JKFIT | cc-pVDZ-acCD-6-6 | acCD, 1e-5 | cc-pVDZ-acCD-4-4 | acCD, 1e-8 |
|---|---:|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 0.76 | 0.95 | 0.89 | 0.86 | 1.11 |
| The CASSCF | 1.73 | 1.73 | 1.64 | 1.64 | 1.76 |
| E[W]'s walk forward | 0.34 | 0.34 | 0.33 | 0.33 | 0.35 |
| The class walks backwards | 2.74 | 2.75 | 2.66 | 2.62 | 2.78 |
| The state's orbital source, z^c and Φ, right-hand side | 0.26 | 0.26 | 0.24 | 0.22 | 0.27 |
| The Lagrangian's Z-vector | 1.96 | 1.97 | 1.89 | 1.84 | 2.03 |
| The Lagrangian's symmetry gate | 0.46 | 0.45 | 0.42 | 0.39 | 0.48 |
| h_PQ's Z-vector | 0.90 | 0.89 | 0.85 | 0.83 | 0.91 |
| The derivative pass, an adjoint each | 1.35 | 3.95 | 4.05 | 3.45 | 3.86 |
| **Sum** | **11.12** | **14.40** | **13.87** | **12.93** | **15.13** |

## Decapentaene SA2-CAS(10,10)

Against cc-pVDZ-JKFIT:

| Set | Δgap, meV | ΔE, states 0, 1, hartree | max \|Δg\|, states 0, 1, hartree/bohr | rms Δg, states 0, 1 | Coupling, largest \|Δ\| | Its norm | Coupling × gap, largest \|Δ\| | State overlaps, 0 and 1 | Coupling's sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cc-pVDZ-acCD-6-6 | +1.46 | -8.8e-04, -8.3e-04 | 5.4e-05, 5.4e-05 | 2.7e-05, 2.2e-05 | 0.02 % | +0.02 % | 0.05 % | 1.000000, 1.000000 | flipped |
| acCD, 1e-5 | +1.44 | -8.5e-04, -8.0e-04 | 5.4e-05, 5.5e-05 | 2.6e-05, 2.2e-05 | 0.02 % | +0.02 % | 0.05 % | 1.000000, 1.000000 | flipped |
| cc-pVDZ-acCD-4-4 | +1.47 | -7.3e-04, -6.8e-04 | 5.0e-05, 5.1e-05 | 2.6e-05, 2.1e-05 | 0.02 % | +0.02 % | 0.05 % | 1.000000, 1.000000 | same |
| acCD, 1e-8 | +1.46 | -8.9e-04, -8.4e-04 | 5.4e-05, 5.5e-05 | 2.7e-05, 2.2e-05 | 0.02 % | +0.02 % | 0.05 % | 1.000000, 1.000000 | flipped |

Against acCD, 1e-8:

| Set | Δgap, meV | ΔE, states 0, 1, hartree | max \|Δg\|, states 0, 1, hartree/bohr | rms Δg, states 0, 1 | Coupling, largest \|Δ\| | Its norm | Coupling × gap, largest \|Δ\| | State overlaps, 0 and 1 | Coupling's sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cc-pVDZ-JKFIT | -1.46 | 8.9e-04, 8.4e-04 | 5.4e-05, 5.5e-05 | 2.7e-05, 2.2e-05 | 0.02 % | -0.02 % | 0.05 % | 1.000000, 1.000000 | flipped |
| cc-pVDZ-acCD-6-6 | +0.00 | 1.0e-05, 1.0e-05 | 1.2e-06, 8.5e-07 | 5.2e-07, 4.5e-07 | 0.00 % | -0.00 % | 0.00 % | 1.000000, 1.000000 | same |
| acCD, 1e-5 | -0.01 | 4.5e-05, 4.4e-05 | 3.5e-06, 2.2e-06 | 1.3e-06, 8.9e-07 | 0.00 % | -0.00 % | 0.00 % | 1.000000, 1.000000 | same |
| cc-pVDZ-acCD-4-4 | +0.01 | 1.6e-04, 1.6e-04 | 4.3e-06, 4.2e-06 | 1.8e-06, 1.8e-06 | 0.00 % | -0.00 % | 0.00 % | 1.000000, 1.000000 | flipped |

| `cold` | cc-pVDZ-JKFIT | cc-pVDZ-acCD-6-6 | acCD, 1e-5 | cc-pVDZ-acCD-4-4 | acCD, 1e-8 |
|---|---:|---:|---:|---:|---:|
| Aux functions | 976 | 970 | 880 | 808 | 1040 |
| Aux shells | 348 | 314 | 284 | 252 | 344 |
| Their primitives | 348 | 3962 | 3194 | 2430 | 5660 |
| QD gap, eV | 4.49903 | 4.50048 | 4.50047 | 4.50050 | 4.50048 |
| Largest gradient component, states 0, 1 | 2.6e-02, 1.2e-01 | 2.6e-02, 1.2e-01 | 2.6e-02, 1.2e-01 | 2.6e-02, 1.2e-01 | 2.6e-02, 1.2e-01 |
| Largest coupling component, 1/bohr | 0.3278 | 0.3278 | 0.3278 | 0.3278 | 0.3278 |
| CASSCF macros, `converged` | 6 | 6 | 6 | 6 | 6 |
| CASSCF macros, this run | 4 | 4 | 4 | 4 | 4 |
| Its orbital gradient at the end | 4.9e-08 | 5.0e-08 | 4.9e-08 | 4.9e-08 | 4.9e-08 |
| Its Hessian products | 13 | 13 | 13 | 13 | 13 |
| Its J/K calls | 71 | 71 | 71 | 71 | 71 |
| Its sigmas | 770 | 769 | 770 | 770 | 770 |
| Z-vector products (probe) | 17, 17, 17 (11) | 17, 17, 17 (11) | 17, 17, 17 (11) | 17, 17, 17 (11) | 17, 17, 17 (11) |
| Z-vector sigmas | 4817 | 4776 | 4784 | 4814 | 4783 |
| Z-vector residuals, states 0, 1 and h_PQ, each over its tolerance | 0.52, 0.49, 0.53 | 0.51, 0.48, 0.54 | 0.55, 0.46, 0.56 | 0.51, 0.57, 0.57 | 0.52, 0.51, 0.52 |
| J/K passes, the whole run | 286 | 286 | 286 | 286 | 286 |
| Syncs, the whole run | 19305 | 19296 | 19256 | 17267 | 19425 |
| Device peak, planned | 5.63 GiB | 5.61 GiB | 5.35 GiB | 5.13 GiB | 5.81 GiB |
| Device peak, sampled, less what was in use, MiB | 6519 | 6985 | 6444 | 6209 | 6961 |
| Claims granted | `EriRows` 976 of 976, 151.13 MiB<br>`LambdaCore` 31 of 31, 138.50 MiB<br>`BMoCorners` 190 of 190, 73.41 MiB<br>`BMoWhole` 1 of 1, 297.85 MiB<br>`GammaStores` 200 of 200, 1.16 GiB<br>`LambdaRest` 169 of 169, 755.05 MiB | `EriRows` 970 of 970, 150.20 MiB<br>`LambdaCore` 31 of 31, 137.65 MiB<br>`BMoCorners` 190 of 190, 72.95 MiB<br>`BMoWhole` 1 of 1, 296.02 MiB<br>`GammaStores` 200 of 200, 1.16 GiB<br>`LambdaRest` 169 of 169, 750.41 MiB | `EriRows` 880 of 880, 136.26 MiB<br>`LambdaCore` 31 of 31, 124.88 MiB<br>`BMoCorners` 190 of 190, 66.19 MiB<br>`BMoWhole` 1 of 1, 268.55 MiB<br>`GammaStores` 200 of 200, 1.05 GiB<br>`LambdaRest` 169 of 169, 680.79 MiB | `EriRows` 808 of 808, 125.12 MiB<br>`LambdaCore` 31 of 31, 114.66 MiB<br>`BMoCorners` 190 of 190, 60.77 MiB<br>`BMoWhole` 1 of 1, 246.58 MiB<br>`GammaStores` 200 of 200, 986.33 MiB<br>`LambdaRest` 169 of 169, 625.09 MiB | `EriRows` 1040 of 1040, 161.04 MiB<br>`LambdaCore` 31 of 31, 147.58 MiB<br>`BMoCorners` 190 of 190, 78.22 MiB<br>`BMoWhole` 1 of 1, 317.38 MiB<br>`GammaStores` 200 of 200, 1.24 GiB<br>`LambdaRest` 169 of 169, 804.57 MiB |
| The steps' runs, s | 49.8 | 54.3 | 51.0 | 49.0 | 59.0 |
| Blocked in a sync, s | 46.4 | 49.1 | 46.4 | 44.9 | 51.8 |
| Load average at the start | 2.3 | 2.2 | 2.1 | 2.0 | 1.9 |

| Stage, s | cc-pVDZ-JKFIT | cc-pVDZ-acCD-6-6 | acCD, 1e-5 | cc-pVDZ-acCD-4-4 | acCD, 1e-8 |
|---|---:|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 1.36 | 2.00 | 1.89 | 1.61 | 2.74 |
| The CASSCF | 4.80 | 4.77 | 4.55 | 4.38 | 4.92 |
| E[W]'s walk forward | 1.60 | 1.60 | 1.55 | 1.52 | 1.62 |
| The class walks backwards | 12.23 | 12.21 | 11.83 | 11.54 | 12.41 |
| The RDM adjoints: `rdm3_adjoint` | 3.75 | 3.75 | 3.75 | 3.75 | 3.74 |
| The state's orbital source, z^c and Φ, right-hand side | 1.71 | 1.70 | 1.57 | 1.47 | 1.91 |
| The Lagrangian's Z-vector | 8.36 | 8.32 | 8.12 | 7.95 | 8.46 |
| The Lagrangian's symmetry gate | 3.46 | 3.46 | 3.15 | 3.03 | 3.65 |
| h_PQ's orbital source, z^c and Φ, right-hand side | 1.09 | 1.08 | 0.99 | 0.93 | 1.19 |
| h_PQ's Z-vector | 3.22 | 3.21 | 3.12 | 3.06 | 3.25 |
| The derivative pass, an adjoint each | 4.19 | 7.09 | 5.87 | 5.48 | 8.70 |
| **Sum** | **49.79** | **54.29** | **50.99** | **49.01** | **58.99** |

## The L-RSB geometry at SA2-CAS(10,10)

Against cc-pVDZ-JKFIT:

| Set | Δgap, meV | ΔE, states 0, 1, hartree | max \|Δg\|, states 0, 1, hartree/bohr | rms Δg, states 0, 1 | Coupling, largest \|Δ\| | Its norm | Coupling × gap, largest \|Δ\| | State overlaps, 0 and 1 | Coupling's sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cc-pVDZ-acCD-6-6 | +0.39 | -2.1e-03, -2.1e-03 | 5.0e-05, 4.9e-05 | 1.7e-05, 1.7e-05 | 0.05 % | +0.05 % | 0.07 % | 1.000000, 1.000000 | flipped |
| acCD, 1e-5 | +0.39 | -2.0e-03, -2.0e-03 | 5.0e-05, 4.8e-05 | 1.7e-05, 1.7e-05 | 0.05 % | +0.05 % | 0.07 % | 1.000000, 1.000000 | same |
| cc-pVDZ-acCD-4-4 | +0.41 | -1.7e-03, -1.6e-03 | 4.5e-05, 4.3e-05 | 1.5e-05, 1.6e-05 | 0.06 % | +0.04 % | 0.08 % | 1.000000, 1.000000 | flipped |

Against cc-pVDZ-acCD-6-6:

| Set | Δgap, meV | ΔE, states 0, 1, hartree | max \|Δg\|, states 0, 1, hartree/bohr | rms Δg, states 0, 1 | Coupling, largest \|Δ\| | Its norm | Coupling × gap, largest \|Δ\| | State overlaps, 0 and 1 | Coupling's sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cc-pVDZ-JKFIT | -0.39 | 2.1e-03, 2.1e-03 | 5.0e-05, 4.9e-05 | 1.7e-05, 1.7e-05 | 0.05 % | -0.05 % | 0.07 % | 1.000000, 1.000000 | flipped |
| acCD, 1e-5 | -0.00 | 9.6e-05, 9.6e-05 | 3.2e-06, 3.2e-06 | 6.5e-07, 6.8e-07 | 0.00 % | +0.00 % | 0.00 % | 1.000000, 1.000000 | flipped |
| cc-pVDZ-acCD-4-4 | +0.02 | 4.5e-04, 4.5e-04 | 1.4e-05, 1.4e-05 | 4.0e-06, 4.0e-06 | 0.01 % | -0.00 % | 0.01 % | 1.000000, 1.000000 | same |

| `cold` | cc-pVDZ-JKFIT | cc-pVDZ-acCD-6-6 | acCD, 1e-5 | cc-pVDZ-acCD-4-4 |
|---|---:|---:|---:|---:|
| Aux functions | 2578 | 2515 | 2290 | 2109 |
| Aux shells | 924 | 827 | 752 | 667 |
| Their primitives | 924 | 10151 | 8207 | 6267 |
| QD gap, eV | 1.91483 | 1.91522 | 1.91522 | 1.91524 |
| Largest gradient component, states 0, 1 | 3.9e-02, 1.7e-02 | 3.9e-02, 1.7e-02 | 3.9e-02, 1.7e-02 | 3.9e-02, 1.7e-02 |
| Largest coupling component, 1/bohr | 0.3934 | 0.3936 | 0.3936 | 0.3936 |
| CASSCF macros, `converged` | 8 | 8 | 8 | 8 |
| CASSCF macros, this run | 5 | 5 | 5 | 5 |
| Its orbital gradient at the end | 1.4e-08 | 1.4e-08 | 1.4e-08 | 1.4e-08 |
| Its Hessian products | 25 | 25 | 25 | 25 |
| Its J/K calls | 185 | 185 | 185 | 185 |
| Its sigmas | 1461 | 1460 | 1460 | 1460 |
| Z-vector products (probe) | 31, 31, 34 (14) | 31, 31, 34 (14) | 31, 31, 34 (14) | 31, 31, 34 (14) |
| Z-vector sigmas | 7583 | 7627 | 7628 | 7503 |
| Z-vector residuals, states 0, 1 and h_PQ, each over its tolerance | 0.42, 0.60, 0.44 | 0.44, 0.53, 0.49 | 0.44, 0.53, 0.49 | 0.45, 0.54, 0.47 |
| J/K passes, the whole run | 522 | 522 | 522 | 522 |
| Syncs, the whole run | 206664 | 206842 | 188187 | 172196 |
| Device peak, planned | 11.60 GiB | 11.42 GiB | 10.76 GiB | 10.24 GiB |
| Device peak, sampled, less what was in use, MiB | 13126 | 13480 | 12773 | 11905 |
| Claims granted | `EriRows` 2578 of 2578, 2.71 GiB<br>`LambdaCore` 88 of 88, 2.69 GiB<br>`BMoCorners` 520 of 520, 1.46 GiB<br>`BMoWhole` 0 of 1, 0 B<br>`GammaStores` 0 of 530, 0 B<br>`LambdaRest` 0 of 442, 0 B | `EriRows` 2515 of 2515, 2.65 GiB<br>`LambdaCore` 88 of 88, 2.62 GiB<br>`BMoCorners` 520 of 520, 1.42 GiB<br>`BMoWhole` 0 of 1, 0 B<br>`GammaStores` 0 of 530, 0 B<br>`LambdaRest` 0 of 442, 0 B | `EriRows` 2290 of 2290, 2.41 GiB<br>`LambdaCore` 88 of 88, 2.39 GiB<br>`BMoCorners` 520 of 520, 1.30 GiB<br>`BMoWhole` 0 of 1, 0 B<br>`GammaStores` 0 of 530, 0 B<br>`LambdaRest` 0 of 442, 0 B | `EriRows` 2109 of 2109, 2.22 GiB<br>`LambdaCore` 88 of 88, 2.20 GiB<br>`BMoCorners` 520 of 520, 1.19 GiB<br>`BMoWhole` 0 of 1, 0 B<br>`GammaStores` 0 of 530, 0 B<br>`LambdaRest` 0 of 442, 0 B |
| The steps' runs, s | 1047.4 | 1076.3 | 983.9 | 900.0 |
| Blocked in a sync, s | 901.9 | 919.7 | 838.3 | 770.1 |
| Load average at the start | 4.1 | 11.5 | 2.2 | 4.9 |

| Stage, s | cc-pVDZ-JKFIT | cc-pVDZ-acCD-6-6 | acCD, 1e-5 | cc-pVDZ-acCD-4-4 |
|---|---:|---:|---:|---:|
| The CASSCF | 115.20 | 112.59 | 103.14 | 95.44 |
| H̃'s point: h, B over every pair, F, the Hessian | 23.84 | 23.28 | 21.23 | 19.56 |
| E[W]'s walk forward | 51.73 | 50.56 | 46.61 | 43.35 |
| The class walks backwards | 365.24 | 359.05 | 337.04 | 318.69 |
| The state's orbital source, z^c and Φ, right-hand side | 70.38 | 67.48 | 60.65 | 52.92 |
| The Lagrangian's Z-vector | 121.23 | 118.21 | 108.77 | 100.93 |
| The Lagrangian's symmetry gate | 53.81 | 52.46 | 48.15 | 44.53 |
| h_PQ's orbital source, z^c and Φ, right-hand side | 39.54 | 37.93 | 36.43 | 30.08 |
| h_PQ's Z-vector | 54.24 | 53.01 | 48.98 | 45.27 |
| The derivative pass, an adjoint each | 109.42 | 144.60 | 123.14 | 105.40 |
| **Sum** | **1047.41** | **1076.29** | **983.94** | **899.97** |

## The L-RSB geometry at SA2-CAS(10,10), NVIDIA GH200 480GB: `cold`

At commit `4c1d858ba`, against cc-pVDZ-JKFIT:

| Set | Δgap, meV | ΔE, states 0, 1, hartree | max \|Δg\|, states 0, 1, hartree/bohr | rms Δg, states 0, 1 | Coupling, largest \|Δ\| | Its norm | Coupling × gap, largest \|Δ\| | State overlaps, 0 and 1 | Coupling's sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cc-pVDZ-acCD-4-4 | +0.41 | -1.7e-03, -1.6e-03 | 4.5e-05, 4.3e-05 | 1.5e-05, 1.6e-05 | 0.06 % | +0.04 % | 0.08 % | 1.000000, 1.000000 | flipped |

Acceptance (#7746):

- CASSCF macro iterations: 5 and 5: pass
- Hessian products: 25 and 25: pass
- Z-vector products: [31, 31, 34] and [31, 31, 34]: pass
- the gap: +0.408 meV against 1.5: pass
- max |Δg|: 4.47e-05 hartree/bohr against 7e-05: pass
- the coupling: 0.063 % against 0.1 %: pass
- the smaller state overlap: 0.99999965 against 0.999999: pass

| `cold` | cc-pVDZ-JKFIT | cc-pVDZ-acCD-4-4 |
|---|---:|---:|
| Aux functions | 2578 | 2109 |
| Aux shells | 924 | 667 |
| Their primitives | 924 | 6267 |
| QD gap, eV | 1.91483 | 1.91524 |
| Largest gradient component, states 0, 1 | 3.9e-02, 1.7e-02 | 3.9e-02, 1.7e-02 |
| Largest coupling component, 1/bohr | 0.3934 | 0.3936 |
| CASSCF macros, `converged` | 8 | 8 |
| CASSCF macros, this run | 5 | 5 |
| Its orbital gradient at the end | 1.4e-08 | 1.4e-08 |
| Its Hessian products | 25 | 25 |
| Its J/K calls | 185 | 185 |
| Its sigmas | 1461 | 1460 |
| Z-vector products (probe) | 31, 31, 34 (14) | 31, 31, 34 (14) |
| Z-vector sigmas | 7567 | 7521 |
| Z-vector residuals, states 0, 1 and h_PQ, each over its tolerance | 0.50, 0.56, 0.52 | 0.53, 0.55, 0.52 |
| J/K passes, the whole run | 522 | 522 |
| Syncs, the whole run | 204970 | 171118 |
| Device peak, planned | 52.07 GiB | 43.35 GiB |
| Device peak, sampled, less what was in use, MiB | 65791 | 52970 |
| Claims granted | `EriRows` 2578 of 2578, 2.71 GiB<br>`LambdaCore` 88 of 88, 2.69 GiB<br>`BMoCorners` 520 of 520, 1.46 GiB<br>`BMoWhole` 1 of 1, 5.40 GiB<br>`GammaStores` 530 of 530, 21.58 GiB<br>`LambdaRest` 442 of 442, 13.50 GiB | `EriRows` 2109 of 2109, 2.22 GiB<br>`LambdaCore` 88 of 88, 2.20 GiB<br>`BMoCorners` 520 of 520, 1.19 GiB<br>`BMoWhole` 1 of 1, 4.41 GiB<br>`GammaStores` 530 of 530, 17.66 GiB<br>`LambdaRest` 442 of 442, 11.04 GiB |
| The steps' runs, s | 49.6 | 50.6 |
| Blocked in a sync, s | 24.2 | 23.7 |
| Load average at the start | 12.6 | 6.9 |

| Stage, s | cc-pVDZ-JKFIT | cc-pVDZ-acCD-4-4 |
|---|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 1.81 | 2.09 |
| The CASSCF | 6.79 | 5.82 |
| H̃'s point: h, B over every pair, F, the Hessian | 2.44 | 1.96 |
| The forward builders: the shared arrays, the rest | 0.58 | 0.48 |
| E[W]'s walk forward | 3.09 | 2.99 |
| The class walks backwards | 9.06 | 8.25 |
| The builders backwards | 0.26 | 0.22 |
| The RDM adjoints: `rdm3_adjoint` | 0.06 | 0.06 |
| The state's orbital source, z^c and Φ, right-hand side | 2.24 | 1.69 |
| The Lagrangian's Z-vector | 5.97 | 5.61 |
| The Lagrangian's symmetry gate | 5.47 | 4.59 |
| h_PQ's orbital source, z^c and Φ, right-hand side | 1.44 | 1.10 |
| h_PQ's Z-vector | 2.73 | 2.47 |
| D^PT2's second forward walk of the diagonal pairs' kets | 0.26 | 0.25 |
| The derivative passes' prelude: J/K at the point | 0.35 | 0.27 |
| The derivative pass, an adjoint each | 4.77 | 7.94 |
| The one-electron gradient, host | 1.69 | 1.68 |
| The host sum: `gradient`'s metric terms | 0.19 | 1.42 |
| The host sum: `nac`'s one-electron terms | 0.34 | 1.57 |
| **Sum** | **49.63** | **50.57** |

| Of the same seconds | cc-pVDZ-JKFIT | cc-pVDZ-acCD-4-4 |
|---|---:|---:|
| J/K passes in `scf` | 0.49 | 0.41 |
| J/K passes in `casscf` | 5.58 | 4.65 |
| J/K passes in `nevpt2_response` | 10.81 | 8.75 |
| J/K passes in `df_gradient` | 0.42 | 0.33 |
| The derivative pass: its kernels | 2.24 | 5.94 |
| The derivative pass: the fit | 1.27 | 0.97 |
| The derivative pass: Γ and the rest | 1.26 | 1.03 |
| **J/K passes, all** | 17.30 | 14.14 |
| `execute` | 49.36 | 48.81 |
| The steps' writes, in `execute` | 0.00 | 0.00 |
| The plan and its allocations, before `execute` | 9.04 | 5.26 |
| The process, wall | 58.89 | 54.53 |

## The L-RSB geometry at SA2-CAS(10,10), NVIDIA GH200 480GB: the carried start, `step`

At commit `4c1d858ba`, against cc-pVDZ-JKFIT:

| Set | Δgap, meV | ΔE, states 0, 1, hartree | max \|Δg\|, states 0, 1, hartree/bohr | rms Δg, states 0, 1 | Coupling, largest \|Δ\| | Its norm | Coupling × gap, largest \|Δ\| | State overlaps, 0 and 1 | Coupling's sign |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cc-pVDZ-acCD-4-4 | +0.41 | -1.7e-03, -1.6e-03 | 4.5e-05, 4.3e-05 | 1.5e-05, 1.6e-05 | 0.06 % | +0.04 % | 0.08 % | 1.000000, 1.000000 | same |

| the carried start, `step` | cc-pVDZ-JKFIT | cc-pVDZ-acCD-4-4 |
|---|---:|---:|
| Aux functions | 2578 | 2109 |
| Aux shells | 924 | 667 |
| Their primitives | 924 | 6267 |
| QD gap, eV | 1.91483 | 1.91524 |
| Largest gradient component, states 0, 1 | 3.9e-02, 1.7e-02 | 3.9e-02, 1.7e-02 |
| Largest coupling component, 1/bohr | 0.3934 | 0.3936 |
| CASSCF macros, `converged` | 8 | 8 |
| CASSCF macros, this run | 4 | 4 |
| Its orbital gradient at the end | 4.2e-09 | 4.2e-09 |
| Its Hessian products | 20 | 20 |
| Its J/K calls | 142 | 142 |
| Its sigmas | 1185 | 1185 |
| Z-vector products (probe) | 10, 10, 13 (0) | 10, 10, 13 (0) |
| Z-vector sigmas | 2192 | 2191 |
| Z-vector residuals, states 0, 1 and h_PQ, each over its tolerance | 0.53, 0.46, 0.56 | 0.53, 0.46, 0.56 |
| J/K passes, the whole run | 295 | 295 |
| Syncs, the whole run | 108433 | 90567 |
| Device peak, planned | 52.07 GiB | 43.34 GiB |
| Device peak, sampled, less what was in use, MiB | 56188 | 46799 |
| Claims granted | `EriRows` 2578 of 2578, 2.71 GiB<br>`LambdaCore` 88 of 88, 2.69 GiB<br>`BMoCorners` 520 of 520, 1.46 GiB<br>`BMoWhole` 1 of 1, 5.40 GiB<br>`GammaStores` 530 of 530, 21.58 GiB<br>`LambdaRest` 442 of 442, 13.50 GiB | `EriRows` 2109 of 2109, 2.22 GiB<br>`LambdaCore` 88 of 88, 2.20 GiB<br>`BMoCorners` 520 of 520, 1.19 GiB<br>`BMoWhole` 1 of 1, 4.41 GiB<br>`GammaStores` 530 of 530, 17.66 GiB<br>`LambdaRest` 442 of 442, 11.04 GiB |
| The steps' runs, s | 36.9 | 39.9 |
| Blocked in a sync, s | 16.0 | 16.5 |
| Load average at the start | 13.3 | 9.9 |

| Stage, s | cc-pVDZ-JKFIT | cc-pVDZ-acCD-4-4 |
|---|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 1.76 | 2.11 |
| The CASSCF | 5.32 | 4.53 |
| H̃'s point: h, B over every pair, F, the Hessian | 2.44 | 1.97 |
| The forward builders: the shared arrays, the rest | 0.57 | 0.49 |
| Each root's `rdm3` | 0.02 | 0.02 |
| E[W]'s walk forward | 3.09 | 3.02 |
| The class walks backwards | 8.60 | 8.27 |
| The builders backwards | 0.26 | 0.22 |
| The RDM adjoints: `rdm3_adjoint` | 0.06 | 0.06 |
| The state's orbital source, z^c and Φ, right-hand side | 2.30 | 1.65 |
| The Lagrangian's Z-vector | 1.82 | 1.68 |
| h_PQ's orbital source, z^c and Φ, right-hand side | 1.47 | 1.09 |
| h_PQ's Z-vector | 1.14 | 1.06 |
| D^PT2's second forward walk of the diagonal pairs' kets | 0.25 | 0.26 |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 0.02 | 0.02 |
| rest: lagrangian | 0.47 | 0.48 |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 0.03 | 0.02 |
| The derivative passes' prelude: J/K at the point | 0.34 | 0.27 |
| The derivative pass, an adjoint each | 4.71 | 7.84 |
| The one-electron gradient, host | 1.65 | 1.74 |
| The host sum: `gradient`'s metric terms | 0.20 | 1.45 |
| The host sum: `nac`'s one-electron terms | 0.34 | 1.59 |
| **Sum** | **36.91** | **39.87** |

| Of the same seconds | cc-pVDZ-JKFIT | cc-pVDZ-acCD-4-4 |
|---|---:|---:|
| J/K passes in `scf` | 0.49 | 0.41 |
| J/K passes in `casscf` | 4.30 | 3.53 |
| J/K passes in `nevpt2_response` | 3.98 | 3.25 |
| J/K passes in `df_gradient` | 0.42 | 0.34 |
| The derivative pass: its kernels | 2.21 | 5.95 |
| The derivative pass: the fit | 1.27 | 0.83 |
| The derivative pass: Γ and the rest | 1.24 | 1.06 |
| **J/K passes, all** | 9.18 | 7.53 |
| `execute` | 36.69 | 38.09 |
| The steps' writes, in `execute` | 0.02 | 0.02 |
| The plan and its allocations, before `execute` | 6.03 | 4.46 |
| The process, wall | 43.24 | 43.05 |

## Full L-RSB's plans

| Full L-RSB's carried step | cc-pVDZ-JKFIT | cc-pVDZ-acCD-6-6 | acCD, 1e-5 | cc-pVDZ-acCD-4-4 |
|---|---:|---:|---:|---:|
| Aux functions | 2578 | 2515 | 2290 | 2109 |
| Smallest accepted device cap, MiB | 7636 | 7618 | 7555 | 7505 |
| Device outputs | 1.19 GiB | 1.19 GiB | 1.17 GiB | 1.16 GiB |
| Device scratch, packed | 6.14 GiB | 6.12 GiB | 6.08 GiB | 6.04 GiB |
| Host heap and pinned, 11930 MiB cap | 44.62 GiB | 43.47 GiB | 39.36 GiB | 36.04 GiB |
| RTX 3080, default (4987 MiB): accepted | **refused** | **refused** | **refused** | **refused** |
| RTX 3080, default (4987 MiB): total | 7.46 GiB | 7.44 GiB | 7.38 GiB | 7.33 GiB |
| RTX 3080, default (4987 MiB): remainder | 0 B | 0 B | 0 B | 0 B |
| RTX 3080, default: `EriRows` | 0 of 2578, 0 B | 0 of 2515, 0 B | 0 of 2290, 0 B | 0 of 2109, 0 B |
| RTX 3080, default: `LambdaCore` | 0 of 87, 0 B | 0 of 87, 0 B | 0 of 87, 0 B | 0 of 87, 0 B |
| either, 8000 (8000 MiB): accepted | accepted | accepted | accepted | accepted |
| either, 8000 (8000 MiB): total | 7.81 GiB | 7.81 GiB | 7.81 GiB | 7.81 GiB |
| either, 8000 (8000 MiB): remainder | 364.18 MiB | 382.49 MiB | 444.99 MiB | 494.55 MiB |
| either, 8000: `EriRows` | 338 of 2578, 364.18 MiB | 355 of 2515, 382.49 MiB | 413 of 2290, 444.99 MiB | 459 of 2109, 494.55 MiB |
| either, 8000: `LambdaCore` | 0 of 87, 0 B | 0 of 87, 0 B | 0 of 87, 0 B | 0 of 87, 0 B |
| gfx1200, default (11930 MiB): accepted | accepted | accepted | accepted | accepted |
| gfx1200, default (11930 MiB): total | 11.63 GiB | 11.63 GiB | 11.63 GiB | 11.65 GiB |
| gfx1200, default (11930 MiB): remainder | 4.18 GiB | 4.20 GiB | 4.25 GiB | 4.32 GiB |
| gfx1200, default: `EriRows` | 2578 of 2578, 2.71 GiB | 2515 of 2515, 2.65 GiB | 2290 of 2290, 2.41 GiB | 2109 of 2109, 2.22 GiB |
| gfx1200, default: `LambdaCore` | 48 of 87, 1.47 GiB | 52 of 87, 1.55 GiB | 68 of 87, 1.84 GiB | 84 of 87, 2.10 GiB |
