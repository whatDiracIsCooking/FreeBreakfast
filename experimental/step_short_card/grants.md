# The runs: grants, answers, counts, seconds

Written by `short_card.py page` from `short_card.json`.

## Decapentaene SA2-CAS(10,10)

The answers are against `whole`'s. The harness's own `step`, from another build at the same inputs, is within 5.5e-13 hartree/bohr and 7.6e-13 of it.

### The grants and the answers

| Run | Cap, MiB | First cut | `EriRows` | `LambdaCore` | `BMoCorners` | `BMoWhole` | `GammaStores` | `LambdaRest` | max \|Δg\|, hartree/bohr | coupling, relative | max \|ΔE\|, hartree |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `whole` | 5763 | none | 976 of 976 | 31 of 31 | 190 of 190 | 1 of 1 | 200 of 200 | 169 of 169 | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| `whole-2` | 5763 | none | 976 of 976 | 31 of 31 | 190 of 190 | 1 of 1 | 200 of 200 | 169 of 169 | 6.2e-13 | 1.3e-11 | 1.4e-12 |
| `whole-3` | 5763 | none | 976 of 976 | 31 of 31 | 190 of 190 | 1 of 1 | 200 of 200 | 169 of 169 | 3.9e-13 | 1.6e-12 | 8.0e-13 |
| `5760` | 5760 | LambdaRest | 976 of 976 | 31 of 31 | 190 of 190 | 1 of 1 | 200 of 200 | 168 of 169 | 2.7e-13 | 2.8e-12 | 5.7e-13 |
| `LambdaRest` | 5385 | LambdaRest | 976 of 976 | 31 of 31 | 190 of 190 | 1 of 1 | 200 of 200 | 84 of 169 | 4.8e-13 | 2.7e-12 | 8.5e-13 |
| `LambdaRest-0` | 5008 | LambdaRest | 976 of 976 | 31 of 31 | 190 of 190 | 1 of 1 | 200 of 200 | 0 of 169 | 5.2e-13 | 2.1e-12 | 1.1e-12 |
| `LambdaRest-0-2` | 5008 | LambdaRest | 976 of 976 | 31 of 31 | 190 of 190 | 1 of 1 | 200 of 200 | 0 of 169 | 4.2e-13 | 9.1e-13 | 2.3e-13 |
| `5005` | 5005 | GammaStores | 976 of 976 | 31 of 31 | 190 of 190 | 1 of 1 | 199 of 200 | 0 of 169 | 4.6e-13 | 2.7e-12 | 2.8e-13 |
| `GammaStores` | 4412 | GammaStores | 976 of 976 | 31 of 31 | 190 of 190 | 1 of 1 | 100 of 200 | 0 of 169 | 5.1e-13 | 3.6e-12 | 4.5e-13 |
| `GammaStores-0` | 3816 | GammaStores | 976 of 976 | 31 of 31 | 190 of 190 | 1 of 1 | 0 of 200 | 0 of 169 | 4.6e-13 | 5.2e-12 | 3.4e-13 |
| `GammaStores-0-2` | 3816 | GammaStores | 976 of 976 | 31 of 31 | 190 of 190 | 1 of 1 | 0 of 200 | 0 of 169 | 5.6e-13 | 4.5e-12 | 9.7e-13 |
| `BMoWhole-0` | 3519 | BMoWhole | 976 of 976 | 31 of 31 | 190 of 190 | 0 of 1 | 0 of 200 | 0 of 169 | 4.6e-13 | 1.2e-12 | 1.1e-13 |
| `BMoWhole-0-2` | 3519 | BMoWhole | 976 of 976 | 31 of 31 | 190 of 190 | 0 of 1 | 0 of 200 | 0 of 169 | 3.8e-13 | 4.1e-12 | 5.1e-13 |
| `BMoCorners` | 3481 | BMoCorners | 976 of 976 | 31 of 31 | 32 of 190 | 0 of 1 | 0 of 200 | 0 of 169 | 3.6e-13 | 2.3e-12 | 4.5e-13 |
| `3463` | 3463 | BMoCorners | 976 of 976 | 31 of 31 | 16 of 190 | 0 of 1 | 0 of 200 | 0 of 169 | 4.8e-13 | 3.2e-12 | 5.1e-13 |
| `BMoCorners-0` | 3445 | BMoCorners | 976 of 976 | 31 of 31 | 0 of 190 | 0 of 1 | 0 of 200 | 0 of 169 | 2.5e-13 | 3.9e-12 | 8.5e-13 |
| `BMoCorners-0-2` | 3445 | BMoCorners | 976 of 976 | 31 of 31 | 0 of 190 | 0 of 1 | 0 of 200 | 0 of 169 | 3.3e-13 | 1.3e-12 | 8.0e-13 |
| `3441` | 3441 | LambdaCore | 976 of 976 | 30 of 31 | 0 of 190 | 0 of 1 | 0 of 200 | 0 of 169 | 5.6e-13 | 5.4e-12 | 8.5e-13 |
| `LambdaCore` | 3375 | LambdaCore | 976 of 976 | 15 of 31 | 0 of 190 | 0 of 1 | 0 of 200 | 0 of 169 | 6.4e-13 | 1.0e-11 | 2.8e-13 |
| `LambdaCore-0` | 3307 | LambdaCore | 976 of 976 | 0 of 31 | 0 of 190 | 0 of 1 | 0 of 200 | 0 of 169 | 2.9e-13 | 5.2e-12 | 5.7e-13 |
| `LambdaCore-0-2` | 3307 | LambdaCore | 976 of 976 | 0 of 31 | 0 of 190 | 0 of 1 | 0 of 200 | 0 of 169 | 4.8e-13 | 1.4e-11 | 1.3e-12 |
| `EriRows` | 3231 | EriRows | 495 of 976 | 0 of 31 | 0 of 190 | 0 of 1 | 0 of 200 | 0 of 169 | 6.3e-13 | 3.8e-12 | 5.7e-13 |
| `EriRows-0` | 3155 | EriRows | 4 of 976 | 0 of 31 | 0 of 190 | 0 of 1 | 0 of 200 | 0 of 169 | 4.9e-13 | 9.4e-13 | 1.7e-13 |
| `EriRows-0-2` | 3155 | EriRows | 4 of 976 | 0 of 31 | 0 of 190 | 0 of 1 | 0 of 200 | 0 of 169 | 4.9e-13 | 1.1e-11 | 6.3e-13 |

### The counts

| Run | CASSCF macros | Its Hessian products | Its sigmas | Z-vector products | Z-vector sigmas | J/K passes | Syncs | The steps' runs, s | Blocked in a sync, s | Device peak less what was in use before, MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `whole` | 3 | 9 | 544 | 6, 7, 7 | 1498 | 150 | 9417 | 26.77 | 22.11 | 6684 |
| `whole-2` | 3 | 9 | 544 | 6, 7, 7 | 1500 | 150 | 9421 | 26.64 | 22.01 | 6675 |
| `whole-3` | 3 | 9 | 544 | 6, 7, 7 | 1499 | 150 | 9419 | 27.00 | 22.24 | 6675 |
| `5760` | 3 | 9 | 544 | 6, 7, 7 | 1499 | 150 | 9470 | 27.06 | 22.28 | 6672 |
| `LambdaRest` | 3 | 9 | 544 | 6, 7, 7 | 1498 | 150 | 9477 | 27.29 | 22.46 | 6295 |
| `LambdaRest-0` | 3 | 9 | 544 | 6, 7, 7 | 1498 | 150 | 9465 | 27.86 | 22.83 | 5923 |
| `LambdaRest-0-2` | 3 | 9 | 544 | 6, 7, 7 | 1500 | 150 | 9469 | 28.36 | 23.00 | 5913 |
| `5005` | 3 | 9 | 544 | 6, 7, 7 | 1499 | 150 | 9497 | 28.08 | 22.93 | 5914 |
| `GammaStores` | 3 | 9 | 544 | 6, 7, 7 | 1500 | 150 | 9510 | 28.21 | 23.00 | 5324 |
| `GammaStores-0` | 3 | 9 | 544 | 6, 7, 7 | 1500 | 150 | 9264 | 28.48 | 23.11 | 4728 |
| `GammaStores-0-2` | 3 | 9 | 544 | 6, 7, 7 | 1499 | 150 | 9262 | 28.91 | 23.19 | 4734 |
| `BMoWhole-0` | 3 | 9 | 544 | 6, 7, 7 | 1499 | 150 | 9271 | 28.56 | 23.22 | 4430 |
| `BMoWhole-0-2` | 3 | 9 | 544 | 6, 7, 7 | 1500 | 150 | 9273 | 28.79 | 23.28 | 4433 |
| `BMoCorners` | 3 | 9 | 544 | 6, 7, 7 | 1499 | 150 | 9276 | 28.66 | 23.27 | 4394 |
| `3463` | 3 | 9 | 544 | 6, 7, 7 | 1500 | 150 | 9282 | 28.70 | 23.26 | 4381 |
| `BMoCorners-0` | 3 | 9 | 544 | 6, 7, 7 | 1500 | 150 | 9282 | 28.64 | 23.27 | 4356 |
| `BMoCorners-0-2` | 3 | 9 | 544 | 6, 7, 7 | 1500 | 150 | 9282 | 28.81 | 23.30 | 4356 |
| `3441` | 3 | 9 | 543 | 6, 7, 7 | 1500 | 150 | 9339 | 28.76 | 23.40 | 4352 |
| `LambdaCore` | 3 | 9 | 544 | 6, 7, 7 | 1499 | 150 | 9375 | 28.86 | 23.54 | 4290 |
| `LambdaCore-0` | 3 | 9 | 544 | 6, 7, 7 | 1499 | 150 | 9366 | 28.87 | 23.50 | 4214 |
| `LambdaCore-0-2` | 3 | 9 | 544 | 6, 7, 7 | 1499 | 150 | 9366 | 29.03 | 23.52 | 4206 |
| `EriRows` | 3 | 9 | 544 | 6, 7, 7 | 1500 | 150 | 9416 | 31.29 | 25.13 | 4142 |
| `EriRows-0` | 3 | 9 | 544 | 6, 7, 7 | 1500 | 150 | 11595 | 34.63 | 26.40 | 4064 |
| `EriRows-0-2` | 3 | 9 | 544 | 6, 7, 7 | 1498 | 150 | 11591 | 34.58 | 26.38 | 4091 |

### The seconds a rank

| Rank | Units | GiB | s without them | s with them | saved, s | s a GiB | The rows that moved, s |
|---|---:|---:|---:|---:|---:|---:|---|
| `EriRows` | 4 to 976 of 976 | 0.147 | 34.61 (34.58 to 34.63) | 28.95 (28.87 to 29.03) | 5.66 | 38.49 | The CASSCF +1.46; The Lagrangian's Z-vector +1.10; The derivative pass, an adjoint each +0.68; h_PQ's Z-vector +0.60; The state's orbital source, z^c and Φ, right-hand side +0.51 |
| `LambdaCore` | 0 to 31 of 31 | 0.135 | 28.95 (28.87 to 29.03) | 28.73 (28.64 to 28.81) | 0.22 | 1.65 | The class walks backwards +0.17 |
| `BMoCorners` | 0 to 190 of 190 | 0.072 | 28.73 (28.64 to 28.81) | 28.68 (28.56 to 28.79) | 0.05 | 0.65 |  |
| `BMoWhole` | 0 to 1 of 1 | 0.291 | 28.68 (28.56 to 28.79) | 28.69 (28.48 to 28.91) | -0.02 | -0.05 | The state's orbital source, z^c and Φ, right-hand side +0.05 |
| `GammaStores` | 0 to 200 of 200 | 1.163 | 28.69 (28.48 to 28.91) | 28.11 (27.86 to 28.36) | 0.59 | 0.50 | The derivative pass, an adjoint each +0.72; The class walks backwards -0.07 |
| `LambdaRest` | 0 to 169 of 169 | 0.737 | 28.11 (27.86 to 28.36) | 26.80 (26.64 to 27.00) | 1.30 | 1.77 | The state's orbital source, z^c and Φ, right-hand side +0.35; The derivative pass, an adjoint each +0.20; The builders backwards +0.19; h_PQ's orbital source, z^c and Φ, right-hand side +0.17; The class walks backwards +0.14 |

## The L-RSB geometry at SA2-CAS(10,10)

The answers are against `8000`'s. The harness's own `step`, from another build at the same inputs, is within 1.1e-12 hartree/bohr and 2.1e-11 of it.

### The grants and the answers

| Run | Cap, MiB | First cut | `EriRows` | `LambdaCore` | `BMoCorners` | `BMoWhole` | `GammaStores` | `LambdaRest` | max \|Δg\|, hartree/bohr | coupling, relative | max \|ΔE\|, hartree |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `8000` | 8000 | LambdaCore | 2578 of 2578 | 12 of 88 | 0 of 520 | 0 of 1 | 0 of 530 | 0 of 442 | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| `LambdaCore-0` | 7625 | LambdaCore | 2578 of 2578 | 0 of 88 | 0 of 520 | 0 of 1 | 0 of 530 | 0 of 442 | 8.0e-13 | 3.3e-11 | 1.5e-12 |
| `EriRows` | 6236 | EriRows | 1289 of 2578 | 0 of 88 | 0 of 520 | 0 of 1 | 0 of 530 | 0 of 442 | 1.2e-12 | 1.4e-11 | 5.7e-13 |
| `EriRows-0` | 4847 | EriRows | 0 of 2578 | 0 of 88 | 0 of 520 | 0 of 1 | 0 of 530 | 0 of 442 | 6.3e-13 | 8.5e-12 | 1.4e-12 |

### The counts

| Run | CASSCF macros | Its Hessian products | Its sigmas | Z-vector products | Z-vector sigmas | J/K passes | Syncs | The steps' runs, s | Blocked in a sync, s | Device peak less what was in use before, MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `8000` | 4 | 20 | 1186 | 10, 10, 13 | 2192 | 295 | 118367 | 729.39 | 672.80 | 8940 |
| `LambdaCore-0` | 4 | 20 | 1186 | 10, 10, 13 | 2192 | 295 | 118548 | 737.29 | 679.36 | 8568 |
| `EriRows` | 4 | 20 | 1186 | 10, 10, 13 | 2192 | 295 | 124793 | 840.73 | 728.35 | 7202 |
| `EriRows-0` | 4 | 20 | 1186 | 10, 10, 13 | 2192 | 295 | 127918 | 908.97 | 774.66 | 5774 |

### The seconds a rank

| Rank | Units | GiB | s without them | s with them | saved, s | s a GiB | The rows that moved, s |
|---|---:|---:|---:|---:|---:|---:|---|
| `EriRows` | 0 to 2578 of 2578 | 2.713 | 908.97 | 737.29 | 171.69 | 63.29 | The CASSCF +56.82; The state's orbital source, z^c and Φ, right-hand side +29.16; The Lagrangian's Z-vector +21.59; h_PQ's orbital source, z^c and Φ, right-hand side +16.55; h_PQ's Z-vector +13.28 |
| `LambdaCore` | 0 to 12 of 88 | 0.366 | 737.29 | 729.39 | 7.89 | 21.53 | The class walks backwards +8.77; The derivative pass, an adjoint each -0.57; The Lagrangian's Z-vector -0.32; The CASSCF +0.20; E[W]'s walk forward +0.18 |
