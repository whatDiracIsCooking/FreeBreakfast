# The tables

Written by `modes.py page` from `modes.json`;
[`README.md`](README.md) reads them. Every run is one card's: the
RTX 3080 (10 GB, CUDA).

## Acceptance

- PSB3 SA3-CAS(6,6), QD states 0 and 1, `joint`, `step` against its own `cold`: max \|Δg\| 5.37e-08 hartree/bohr, 2.41e-07 of its largest component; the coupling 5.73e-08 relative: not gated
- PSB3 SA3-CAS(6,6), QD states 0 and 1, `two`, `cold` against `joint`'s `cold`: max \|Δg\| 5.69e-12 hartree/bohr, 2.12e-11 of its largest component: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, `two`, `step` against `joint`'s `step`: max \|Δg\| 9.81e-12 hartree/bohr, 3.66e-11 of its largest component: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, `two`, `step` against its own `cold`: max \|Δg\| 5.37e-08 hartree/bohr, 2.41e-07 of its largest component: not gated
- PSB3 SA3-CAS(6,6), QD states 0 and 1, `one-nac`, `cold` against `joint`'s `cold`: max \|Δg\| 3.30e-12 hartree/bohr, 1.23e-11 of its largest component; the coupling 2.04e-10 relative: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, `one-nac`, `step` against `joint`'s `step`: max \|Δg\| 9.68e-09 hartree/bohr, 3.61e-08 of its largest component; the coupling 1.06e-09 relative: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, `one-nac`, `step` against its own `cold`: max \|Δg\| 2.94e-08 hartree/bohr, 1.10e-07 of its largest component; the coupling 5.69e-08 relative: not gated
- PSB3 SA3-CAS(6,6), QD states 0 and 1, `one`, `cold` against `joint`'s `cold`: max \|Δg\| 4.37e-12 hartree/bohr, 1.63e-11 of its largest component: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, `one`, `step` against `joint`'s `step`: max \|Δg\| 9.68e-09 hartree/bohr, 3.60e-08 of its largest component: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, `one`, `step` against its own `cold`: max \|Δg\| 2.94e-08 hartree/bohr, 1.10e-07 of its largest component: not gated
- PSB3 SA3-CAS(6,6), QD states 0 and 1, `two-frozen`, `step` against its own `cold`: max \|Δg\| 6.99e-08 hartree/bohr, 3.13e-07 of its largest component: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, `one-frozen`, `cold` against `two-frozen`'s `cold`: max \|Δg\| 8.43e-12 hartree/bohr, 3.13e-11 of its largest component: not gated
- PSB3 SA3-CAS(6,6), QD states 0 and 1, `one-frozen`, `step` against `two-frozen`'s `step`: max \|Δg\| 1.44e-08 hartree/bohr, 5.36e-08 of its largest component: not gated
- PSB3 SA3-CAS(6,6), QD states 0 and 1, `one-frozen`, `step` against its own `cold`: max \|Δg\| 4.95e-08 hartree/bohr, 1.84e-07 of its largest component: pass
- Decapentaene SA2-CAS(10,10), `joint`, `step` against its own `cold`: max \|Δg\| 1.48e-07 hartree/bohr, 5.60e-06 of its largest component; the coupling 8.20e-08 relative: not gated
- Decapentaene SA2-CAS(10,10), `two`, `cold` against `joint`'s `cold`: max \|Δg\| 4.06e-12 hartree/bohr, 1.18e-10 of its largest component: pass
- Decapentaene SA2-CAS(10,10), `two`, `step` against `joint`'s `step`: max \|Δg\| 1.08e-09 hartree/bohr, 4.10e-08 of its largest component: pass
- Decapentaene SA2-CAS(10,10), `two`, `step` against its own `cold`: max \|Δg\| 1.47e-07 hartree/bohr, 5.56e-06 of its largest component: not gated
- Decapentaene SA2-CAS(10,10), `one-nac`, `cold` against `joint`'s `cold`: max \|Δg\| 4.15e-12 hartree/bohr, 3.49e-11 of its largest component; the coupling 5.74e-12 relative: pass
- Decapentaene SA2-CAS(10,10), `one-nac`, `step` against `joint`'s `step`: max \|Δg\| 5.33e-08 hartree/bohr, 4.48e-07 of its largest component; the coupling 2.81e-08 relative: pass
- Decapentaene SA2-CAS(10,10), `one-nac`, `step` against its own `cold`: max \|Δg\| 4.68e-08 hartree/bohr, 3.93e-07 of its largest component; the coupling 1.10e-07 relative: not gated
- Decapentaene SA2-CAS(10,10), `one`, `cold` against `joint`'s `cold`: max \|Δg\| 5.02e-12 hartree/bohr, 4.22e-11 of its largest component: pass
- Decapentaene SA2-CAS(10,10), `one`, `step` against `joint`'s `step`: max \|Δg\| 5.22e-08 hartree/bohr, 4.39e-07 of its largest component: pass
- Decapentaene SA2-CAS(10,10), `one`, `step` against its own `cold`: max \|Δg\| 4.57e-08 hartree/bohr, 3.84e-07 of its largest component: not gated
- Decapentaene SA2-CAS(10,10), `two-frozen`, `step` against its own `cold`: max \|Δg\| 1.50e-07 hartree/bohr, 5.58e-06 of its largest component: pass
- Decapentaene SA2-CAS(10,10), `one-frozen`, `cold` against `two-frozen`'s `cold`: max \|Δg\| 1.27e-12 hartree/bohr, 1.06e-11 of its largest component: not gated
- Decapentaene SA2-CAS(10,10), `one-frozen`, `step` against `two-frozen`'s `step`: max \|Δg\| 5.15e-08 hartree/bohr, 4.32e-07 of its largest component: not gated
- Decapentaene SA2-CAS(10,10), `one-frozen`, `step` against its own `cold`: max \|Δg\| 4.58e-08 hartree/bohr, 3.84e-07 of its largest component: pass
- The L-RSB geometry at SA2-CAS(10,10), `two`, `cold` against `joint`'s `cold`: max \|Δg\| 1.54e-12 hartree/bohr, 8.83e-11 of its largest component: pass
- The L-RSB geometry at SA2-CAS(10,10), `one-nac`, `cold` against `joint`'s `cold`: max \|Δg\| 1.33e-12 hartree/bohr, 7.65e-11 of its largest component; the coupling 3.88e-11 relative: pass
- The L-RSB geometry at SA2-CAS(10,10), `one`, `cold` against `joint`'s `cold`: max \|Δg\| 1.47e-12 hartree/bohr, 8.44e-11 of its largest component: pass
- The L-RSB geometry at SA2-CAS(10,10), `one-frozen`, `cold` against `two-frozen`'s `cold`: max \|Δg\| 1.99e-12 hartree/bohr, 1.17e-10 of its largest component: not gated

## PSB3 SA3-CAS(6,6), QD states 0 and 1, `step`

| Count | (i) two gradients, the coupling | (ii) two gradients | (iii) one gradient, the coupling | (iv) one gradient | (ii), frozen core | (iv), frozen core |
|---|---:|---:|---:|---:|---:|---:|
| The steps' runs, s | 6.10 | 5.04 | 4.75 | 3.55 | 4.88 | 3.66 |
| Wall time, s | 6.9 | 5.8 | 5.4 | 4.1 | 5.4 | 4.3 |
| Z-vector columns: products of each (the probe's) | 3: 25, 25, 31 (0) | 2: 25, 25 (0) | 2: 25, 31 (0) | 1: 25 (0) | 2: 24, 25 (0) | 1: 25 (0) |
| Z-vector sigmas | 4625 | 2893 | 3171 | 1443 | 2878 | 1486 |
| The Z-vectors, s | 1.31 | 0.83 | 0.88 | 0.40 | 0.85 | 0.43 |
| The walks backwards, s | 1.52 | 1.23 | 0.92 | 0.60 | 1.08 | 0.54 |
| Their count | 2 | 2 | 1 | 1 | 2 | 1 |
| The derivative pass, s | 0.47 | 0.35 | 0.35 | 0.21 | 0.38 | 0.23 |
| The right-hand sides, s | 0.27 | 0.17 | 0.19 | 0.08 | 0.18 | 0.09 |
| The CASSCF, s | 1.40 | 1.43 | 1.38 | 1.37 | 1.50 | 1.50 |
| CASSCF macro iterations | 6 | 6 | 6 | 6 | 6 | 6 |
| J/K passes, the whole run | 371 | 297 | 313 | 239 | 295 | 239 |
| Syncs, the whole run | 13187 | 10527 | 10898 | 8209 | 10485 | 8239 |
| The plan's peak, of the cap | 1.30 GiB of 4.76 GiB | 1.15 GiB of 4.76 GiB | 1.16 GiB of 4.76 GiB | 1.01 GiB of 4.77 GiB | 1.08 GiB of 4.84 GiB | 961.80 MiB of 4.81 GiB |
| Λ's core rows granted, of those asked | 19 of 19, 32.57 MiB | 19 of 19, 21.71 MiB | 19 of 19, 21.71 MiB | 19 of 19, 10.86 MiB | 19 of 19, 21.71 MiB | 19 of 19, 10.86 MiB |
| Device peak, sampled, less what was in use, MiB | 2248 | 2092 | 2106 | 1916 | 2018 | 1840 |
| Load average at the start | 14.8 | 11.6 | 10.3 | 5.7 | 1.8 | 1.9 |

| Row: calls, s | (i) two gradients, the coupling | (ii) two gradients | (iii) one gradient, the coupling | (iv) one gradient | (ii), frozen core | (iv), frozen core |
|---|---:|---:|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 1, 0.413 | 1, 0.420 | 1, 0.396 | 1, 0.408 | 1, 0.407 | 1, 0.404 |
| The CASSCF | 1, 1.398 | 1, 1.428 | 1, 1.384 | 1, 1.371 | 1, 1.503 | 1, 1.498 |
| H̃'s point: h, B over every pair, F, the Hessian | 1, 0.062 | 1, 0.068 | 1, 0.064 | 1, 0.063 | 1, 0.066 | 1, 0.066 |
| rest: QD forward, H_eff | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| The forward builders: the shared arrays, the rest | 1, 0.018 | 1, 0.021 | 1, 0.019 | 1, 0.019 | 1, 0.017 | 1, 0.017 |
| Each root's `rdm3` | 1, 0.002 | 1, 0.002 | 1, 0.002 | 1, 0.002 | 1, 0.002 | 1, 0.002 |
| The pair's `trans_rdm3` | 1, 0.002 | 1, 0.002 | 1, 0.002 | 1, 0.002 | 1, 0.002 | 1, 0.002 |
| E[W]'s walk forward | 1, 0.320 | 1, 0.381 | 1, 0.320 | 1, 0.318 | 1, 0.283 | 1, 0.282 |
| The class walks backwards | 2, 1.524 | 2, 1.226 | 1, 0.920 | 1, 0.598 | 2, 1.078 | 1, 0.538 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 2, 0.004 | 2, 0.003 | 1, 0.003 | 1, 0.001 | 2, 0.003 | 1, 0.002 |
| The builders backwards | 3, 0.017 | 2, 0.010 | 2, 0.011 | 1, 0.005 | 2, 0.010 | 1, 0.005 |
| The RDM adjoints: `rdm3_adjoint` | 3, 0.006 | 2, 0.004 | 2, 0.004 | 1, 0.002 | 2, 0.004 | 1, 0.002 |
| rest: E[W] backwards | 2, 0.000 | 2, 0.001 | 1, 0.000 | 1, 0.000 | 2, 0.000 | 1, 0.000 |
| The state's orbital source, z^c and Φ, right-hand side | 10, 0.167 | 10, 0.167 | 5, 0.083 | 5, 0.083 | 10, 0.182 | 5, 0.091 |
| The Lagrangian's Z-vector | 2, 0.806 | 2, 0.828 | 1, 0.392 | 1, 0.397 | 2, 0.848 | 1, 0.429 |
| The Lagrangian's symmetry gate | 2, 0.000 | 2, 0.000 | 1, 0.000 | 1, 0.000 | 2, 0.000 | 1, 0.000 |
| h_PQ's orbital source, z^c and Φ, right-hand side | 5, 0.105 |  | 5, 0.107 |  |  |  |
| h_PQ's Z-vector | 1, 0.493 |  | 1, 0.476 |  |  |  |
| h_PQ's symmetry gate | 1, 0.000 |  | 1, 0.000 |  |  |  |
| rest: h_PQ lagrangian | 1, 0.000 |  | 1, 0.000 |  |  |  |
| D^PT2's second forward walk of the diagonal pairs' kets | 1, 0.115 |  | 1, 0.113 |  |  |  |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 2, 0.009 |  | 2, 0.009 |  |  |  |
| rest: lagrangian | 1, 0.007 | 1, 0.009 | 1, 0.005 | 1, 0.004 | 1, 0.005 | 1, 0.004 |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1, 0.010 | 1, 0.010 | 1, 0.010 | 1, 0.010 | 1, 0.009 | 1, 0.010 |
| The derivative passes' prelude: J/K at the point | 1, 0.024 | 1, 0.024 | 1, 0.023 | 1, 0.023 | 1, 0.025 | 1, 0.025 |
| The derivative pass, an adjoint each | 1, 0.470 | 1, 0.354 | 1, 0.346 | 1, 0.207 | 1, 0.381 | 1, 0.228 |
| rest: df_gradient | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| densities | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| The one-electron gradient, host | 1, 0.098 | 1, 0.073 | 1, 0.050 | 1, 0.038 | 1, 0.049 | 1, 0.049 |
| The host sum: `gradient`'s metric terms | 2, 0.012 | 2, 0.004 | 1, 0.003 | 1, 0.002 | 2, 0.003 | 1, 0.002 |
| rest: gradient | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| The host sum: `nac`'s one-electron terms | 1, 0.020 |  | 1, 0.011 |  |  |  |
| rest: nac | 1, 0.000 |  | 1, 0.000 |  |  |  |

## PSB3 SA3-CAS(6,6), QD states 0 and 1, `cold`

| Count | (i) two gradients, the coupling | (ii) two gradients | (iii) one gradient, the coupling | (iv) one gradient | (ii), frozen core | (iv), frozen core |
|---|---:|---:|---:|---:|---:|---:|
| The steps' runs, s | 7.34 | 6.06 | 5.62 | 4.15 | 6.03 | 4.37 |
| Wall time, s | 8.1 | 6.8 | 6.3 | 4.7 | 6.6 | 5.0 |
| Z-vector columns: products of each (the probe's) | 3: 38, 38, 43 (18) | 2: 38, 38 (18) | 2: 38, 43 (18) | 1: 38 (18) | 2: 38, 38 (18) | 1: 38 (18) |
| Z-vector sigmas | 8854 | 6118 | 6350 | 3614 | 6120 | 3617 |
| The Z-vectors, s | 2.27 | 1.63 | 1.62 | 0.90 | 1.69 | 0.99 |
| The walks backwards, s | 1.52 | 1.21 | 0.92 | 0.59 | 1.08 | 0.54 |
| Their count | 2 | 2 | 1 | 1 | 2 | 1 |
| The derivative pass, s | 0.47 | 0.35 | 0.35 | 0.21 | 0.38 | 0.23 |
| The right-hand sides, s | 0.28 | 0.17 | 0.19 | 0.08 | 0.18 | 0.09 |
| The CASSCF, s | 1.38 | 1.41 | 1.36 | 1.36 | 1.50 | 1.49 |
| CASSCF macro iterations | 6 | 6 | 6 | 6 | 6 | 6 |
| J/K passes, the whole run | 505 | 409 | 405 | 309 | 409 | 309 |
| Syncs, the whole run | 18777 | 15101 | 14715 | 11014 | 15101 | 11014 |
| The plan's peak, of the cap | 1.30 GiB of 4.76 GiB | 1.15 GiB of 4.76 GiB | 1.16 GiB of 4.76 GiB | 1.01 GiB of 4.84 GiB | 1.08 GiB of 4.82 GiB | 962.08 MiB of 4.81 GiB |
| Λ's core rows granted, of those asked | 19 of 19, 32.57 MiB | 19 of 19, 21.71 MiB | 19 of 19, 21.71 MiB | 19 of 19, 10.86 MiB | 19 of 19, 21.71 MiB | 19 of 19, 10.86 MiB |
| Device peak, sampled, less what was in use, MiB | 2248 | 2098 | 2106 | 1914 | 2018 | 1841 |
| Load average at the start | 14.3 | 11.0 | 8.8 | 3.6 | 1.9 | 1.7 |

| Row: calls, s | (i) two gradients, the coupling | (ii) two gradients | (iii) one gradient, the coupling | (iv) one gradient | (ii), frozen core | (iv), frozen core |
|---|---:|---:|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 1, 0.428 | 1, 0.437 | 1, 0.406 | 1, 0.368 | 1, 0.409 | 1, 0.405 |
| The CASSCF | 1, 1.375 | 1, 1.405 | 1, 1.359 | 1, 1.363 | 1, 1.496 | 1, 1.488 |
| H̃'s point: h, B over every pair, F, the Hessian | 1, 0.063 | 1, 0.068 | 1, 0.062 | 1, 0.062 | 1, 0.067 | 1, 0.066 |
| rest: QD forward, H_eff | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| The forward builders: the shared arrays, the rest | 1, 0.021 | 1, 0.023 | 1, 0.017 | 1, 0.017 | 1, 0.017 | 1, 0.017 |
| Each root's `rdm3` | 1, 0.002 | 1, 0.002 | 1, 0.002 | 1, 0.002 | 1, 0.002 | 1, 0.002 |
| The pair's `trans_rdm3` | 1, 0.002 | 1, 0.002 | 1, 0.002 | 1, 0.002 | 1, 0.002 | 1, 0.002 |
| E[W]'s walk forward | 1, 0.325 | 1, 0.327 | 1, 0.319 | 1, 0.318 | 1, 0.284 | 1, 0.285 |
| The class walks backwards | 2, 1.523 | 2, 1.213 | 1, 0.918 | 1, 0.593 | 2, 1.075 | 1, 0.539 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 2, 0.004 | 2, 0.003 | 1, 0.003 | 1, 0.001 | 2, 0.003 | 1, 0.002 |
| The builders backwards | 3, 0.017 | 2, 0.011 | 2, 0.011 | 1, 0.005 | 2, 0.010 | 1, 0.005 |
| The RDM adjoints: `rdm3_adjoint` | 3, 0.006 | 2, 0.004 | 2, 0.004 | 1, 0.002 | 2, 0.004 | 1, 0.002 |
| rest: E[W] backwards | 2, 0.000 | 2, 0.000 | 1, 0.000 | 1, 0.000 | 2, 0.000 | 1, 0.000 |
| The state's orbital source, z^c and Φ, right-hand side | 10, 0.169 | 10, 0.168 | 5, 0.083 | 5, 0.083 | 10, 0.182 | 5, 0.090 |
| The Lagrangian's Z-vector | 2, 1.553 | 2, 1.625 | 1, 0.914 | 1, 0.904 | 2, 1.687 | 1, 0.992 |
| The Lagrangian's symmetry gate | 2, 0.311 | 2, 0.315 | 1, 0.150 | 1, 0.150 | 2, 0.330 | 1, 0.164 |
| h_PQ's orbital source, z^c and Φ, right-hand side | 5, 0.107 |  | 5, 0.104 |  |  |  |
| h_PQ's Z-vector | 1, 0.705 |  | 1, 0.694 |  |  |  |
| h_PQ's symmetry gate | 1, 0.000 |  | 1, 0.000 |  |  |  |
| rest: h_PQ lagrangian | 1, 0.000 |  | 1, 0.000 |  |  |  |
| D^PT2's second forward walk of the diagonal pairs' kets | 1, 0.111 |  | 1, 0.111 |  |  |  |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 2, 0.009 |  | 2, 0.009 |  |  |  |
| rest: lagrangian | 1, 0.001 | 1, 0.001 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1, 0.010 | 1, 0.010 | 1, 0.010 | 1, 0.010 | 1, 0.010 | 1, 0.009 |
| The derivative passes' prelude: J/K at the point | 1, 0.023 | 1, 0.025 | 1, 0.023 | 1, 0.023 | 1, 0.025 | 1, 0.025 |
| The derivative pass, an adjoint each | 1, 0.470 | 1, 0.353 | 1, 0.348 | 1, 0.207 | 1, 0.381 | 1, 0.227 |
| rest: df_gradient | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| densities | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| The one-electron gradient, host | 1, 0.072 | 1, 0.066 | 1, 0.052 | 1, 0.039 | 1, 0.043 | 1, 0.044 |
| The host sum: `gradient`'s metric terms | 2, 0.014 | 2, 0.004 | 1, 0.003 | 1, 0.002 | 2, 0.002 | 1, 0.002 |
| rest: gradient | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| The host sum: `nac`'s one-electron terms | 1, 0.014 |  | 1, 0.013 |  |  |  |
| rest: nac | 1, 0.000 |  | 1, 0.000 |  |  |  |

## Decapentaene SA2-CAS(10,10), `step`

| Count | (i) two gradients, the coupling | (ii) two gradients | (iii) one gradient, the coupling | (iv) one gradient | (ii), frozen core | (iv), frozen core |
|---|---:|---:|---:|---:|---:|---:|
| The steps' runs, s | 28.18 | 20.39 | 20.24 | 13.43 | 18.83 | 12.54 |
| Wall time, s | 29.7 | 21.8 | 21.5 | 14.7 | 20.1 | 13.6 |
| Z-vector columns: products of each (the probe's) | 3: 6, 7, 7 (0) | 2: 6, 7 (0) | 2: 7, 7 (0) | 1: 7 (0) | 2: 6, 7 (0) | 1: 7 (0) |
| Z-vector sigmas | 1500 | 979 | 1045 | 532 | 979 | 533 |
| The Z-vectors, s | 4.13 | 2.50 | 2.83 | 1.34 | 2.51 | 1.34 |
| The walks backwards, s | 7.18 | 5.83 | 4.28 | 2.96 | 4.49 | 2.27 |
| Their count | 2 | 2 | 1 | 1 | 2 | 1 |
| The derivative pass, s | 3.50 | 2.17 | 2.35 | 1.21 | 2.17 | 1.21 |
| The right-hand sides, s | 2.64 | 1.28 | 1.55 | 0.65 | 1.29 | 0.65 |
| The CASSCF, s | 2.46 | 2.46 | 2.47 | 2.46 | 2.46 | 2.46 |
| CASSCF macro iterations | 3 | 3 | 3 | 3 | 3 | 3 |
| J/K passes, the whole run | 150 | 124 | 130 | 104 | 124 | 104 |
| Syncs, the whole run | 9494 | 7514 | 7857 | 5958 | 7506 | 5956 |
| The plan's peak, of the cap | 4.81 GiB of 4.81 GiB | 4.81 GiB of 4.82 GiB | 4.87 GiB of 4.87 GiB | 4.23 GiB of 4.87 GiB | 4.50 GiB of 4.89 GiB | 3.92 GiB of 4.86 GiB |
| Λ's core rows granted, of those asked | 31 of 31, 138.50 MiB | 31 of 31, 92.33 MiB | 31 of 31, 92.33 MiB | 31 of 31, 46.17 MiB | 31 of 31, 92.33 MiB | 31 of 31, 46.17 MiB |
| Device peak, sampled, less what was in use, MiB | 5842 | 5838 | 5897 | 5210 | 5525 | 4895 |
| Load average at the start | 4.2 | 2.3 | 2.1 | 3.0 | 1.6 | 4.7 |

| Row: calls, s | (i) two gradients, the coupling | (ii) two gradients | (iii) one gradient, the coupling | (iv) one gradient | (ii), frozen core | (iv), frozen core |
|---|---:|---:|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 1, 0.881 | 1, 0.885 | 1, 0.883 | 1, 0.876 | 1, 0.892 | 1, 0.880 |
| The CASSCF | 1, 2.462 | 1, 2.459 | 1, 2.470 | 1, 2.459 | 1, 2.457 | 1, 2.463 |
| H̃'s point: h, B over every pair, F, the Hessian | 1, 0.408 | 1, 0.410 | 1, 0.406 | 1, 0.411 | 1, 0.410 | 1, 0.417 |
| rest: QD forward, H_eff | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| The forward builders: the shared arrays, the rest | 1, 0.069 | 1, 0.077 | 1, 0.069 | 1, 0.068 | 1, 0.069 | 1, 0.070 |
| Each root's `rdm3` | 1, 0.581 | 1, 0.585 | 1, 0.582 | 1, 0.586 | 1, 0.590 | 1, 0.591 |
| The pair's `trans_rdm3` | 1, 0.123 | 1, 0.124 | 1, 0.124 | 1, 0.124 | 1, 0.125 | 1, 0.125 |
| E[W]'s walk forward | 1, 1.194 | 1, 1.196 | 1, 1.197 | 1, 1.186 | 1, 0.948 | 1, 0.944 |
| The class walks backwards | 2, 7.178 | 2, 5.826 | 1, 4.282 | 1, 2.958 | 2, 4.485 | 1, 2.271 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 2, 0.561 | 2, 0.374 | 1, 0.378 | 1, 0.188 | 2, 0.379 | 1, 0.190 |
| The builders backwards | 3, 0.245 | 2, 0.036 | 2, 0.102 | 1, 0.018 | 2, 0.035 | 1, 0.018 |
| The RDM adjoints: `rdm3_adjoint` | 3, 3.175 | 2, 2.090 | 2, 2.113 | 1, 1.053 | 2, 2.103 | 1, 1.053 |
| rest: E[W] backwards | 2, 0.028 | 2, 0.000 | 1, 0.007 | 1, 0.000 | 2, 0.000 | 1, 0.000 |
| The state's orbital source, z^c and Φ, right-hand side | 10, 1.657 | 10, 1.284 | 5, 0.689 | 5, 0.645 | 10, 1.288 | 5, 0.645 |
| The Lagrangian's Z-vector | 2, 2.608 | 2, 2.502 | 1, 1.338 | 1, 1.337 | 2, 2.510 | 1, 1.338 |
| The Lagrangian's symmetry gate | 2, 0.000 | 2, 0.000 | 1, 0.000 | 1, 0.000 | 2, 0.000 | 1, 0.000 |
| h_PQ's orbital source, z^c and Φ, right-hand side | 5, 0.984 |  | 5, 0.863 |  |  |  |
| h_PQ's Z-vector | 1, 1.354 |  | 1, 1.319 |  |  |  |
| h_PQ's symmetry gate | 1, 0.000 |  | 1, 0.000 |  |  |  |
| rest: h_PQ lagrangian | 1, 0.000 |  | 1, 0.000 |  |  |  |
| D^PT2's second forward walk of the diagonal pairs' kets | 1, 0.504 |  | 1, 0.507 |  |  |  |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 2, 0.170 |  | 2, 0.170 |  |  |  |
| rest: lagrangian | 1, 0.028 | 1, 0.023 | 1, 0.022 | 1, 0.017 | 1, 0.023 | 1, 0.017 |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1, 0.033 | 1, 0.033 | 1, 0.033 | 1, 0.033 | 1, 0.031 | 1, 0.031 |
| The derivative passes' prelude: J/K at the point | 1, 0.162 | 1, 0.163 | 1, 0.163 | 1, 0.163 | 1, 0.163 | 1, 0.163 |
| The derivative pass, an adjoint each | 1, 3.500 | 1, 2.174 | 1, 2.354 | 1, 1.206 | 1, 2.167 | 1, 1.206 |
| rest: df_gradient | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| densities | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| The one-electron gradient, host | 1, 0.219 | 1, 0.147 | 1, 0.129 | 1, 0.101 | 1, 0.146 | 1, 0.111 |
| The host sum: `gradient`'s metric terms | 2, 0.021 | 2, 0.006 | 1, 0.005 | 1, 0.003 | 2, 0.006 | 1, 0.003 |
| rest: gradient | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| The host sum: `nac`'s one-electron terms | 1, 0.032 |  | 1, 0.033 |  |  |  |
| rest: nac | 1, 0.000 |  | 1, 0.000 |  |  |  |

## Decapentaene SA2-CAS(10,10), `cold`

| Count | (i) two gradients, the coupling | (ii) two gradients | (iii) one gradient, the coupling | (iv) one gradient | (ii), frozen core | (iv), frozen core |
|---|---:|---:|---:|---:|---:|---:|
| The steps' runs, s | 37.72 | 28.43 | 27.00 | 18.75 | 26.90 | 17.76 |
| Wall time, s | 39.2 | 29.8 | 28.4 | 20.0 | 28.0 | 18.9 |
| Z-vector columns: products of each (the probe's) | 3: 17, 17, 17 (11) | 2: 17, 17 (11) | 2: 17, 17 (11) | 1: 17 (11) | 2: 17, 17 (11) | 1: 17 (11) |
| Z-vector sigmas | 4894 | 3455 | 3481 | 2135 | 3489 | 2139 |
| The Z-vectors, s | 10.68 | 7.43 | 7.66 | 4.62 | 7.48 | 4.60 |
| The walks backwards, s | 7.25 | 5.87 | 4.26 | 2.94 | 4.53 | 2.27 |
| Their count | 2 | 2 | 1 | 1 | 2 | 1 |
| The derivative pass, s | 3.44 | 2.21 | 2.34 | 1.24 | 2.20 | 1.24 |
| The right-hand sides, s | 2.60 | 1.29 | 1.55 | 0.65 | 1.29 | 0.64 |
| The CASSCF, s | 3.30 | 3.32 | 3.34 | 3.34 | 3.32 | 3.32 |
| CASSCF macro iterations | 4 | 4 | 4 | 4 | 4 | 4 |
| J/K passes, the whole run | 286 | 242 | 228 | 184 | 242 | 184 |
| Syncs, the whole run | 19407 | 15988 | 14673 | 11405 | 16057 | 11401 |
| The plan's peak, of the cap | 4.81 GiB of 4.81 GiB | 4.81 GiB of 4.82 GiB | 4.87 GiB of 4.87 GiB | 4.23 GiB of 4.89 GiB | 4.50 GiB of 4.90 GiB | 3.92 GiB of 4.88 GiB |
| Λ's core rows granted, of those asked | 31 of 31, 138.50 MiB | 31 of 31, 92.33 MiB | 31 of 31, 92.33 MiB | 31 of 31, 46.17 MiB | 31 of 31, 92.33 MiB | 31 of 31, 46.17 MiB |
| Device peak, sampled, less what was in use, MiB | 5839 | 5794 | 5905 | 5211 | 5527 | 4900 |
| Load average at the start | 4.9 | 2.0 | 2.1 | 2.1 | 1.2 | 2.7 |

| Row: calls, s | (i) two gradients, the coupling | (ii) two gradients | (iii) one gradient, the coupling | (iv) one gradient | (ii), frozen core | (iv), frozen core |
|---|---:|---:|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 1, 0.873 | 1, 0.874 | 1, 0.881 | 1, 0.883 | 1, 0.879 | 1, 0.870 |
| The CASSCF | 1, 3.299 | 1, 3.322 | 1, 3.336 | 1, 3.338 | 1, 3.317 | 1, 3.323 |
| H̃'s point: h, B over every pair, F, the Hessian | 1, 0.414 | 1, 0.414 | 1, 0.407 | 1, 0.416 | 1, 0.411 | 1, 0.413 |
| rest: QD forward, H_eff | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| The forward builders: the shared arrays, the rest | 1, 0.083 | 1, 0.069 | 1, 0.068 | 1, 0.069 | 1, 0.070 | 1, 0.069 |
| Each root's `rdm3` | 1, 0.580 | 1, 0.586 | 1, 0.593 | 1, 0.586 | 1, 0.589 | 1, 0.583 |
| The pair's `trans_rdm3` | 1, 0.123 | 1, 0.124 | 1, 0.124 | 1, 0.124 | 1, 0.124 | 1, 0.124 |
| E[W]'s walk forward | 1, 1.195 | 1, 1.185 | 1, 1.179 | 1, 1.186 | 1, 0.931 | 1, 0.926 |
| The class walks backwards | 2, 7.249 | 2, 5.874 | 1, 4.263 | 1, 2.941 | 2, 4.531 | 1, 2.275 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 2, 0.565 | 2, 0.376 | 1, 0.377 | 1, 0.191 | 2, 0.380 | 1, 0.191 |
| The builders backwards | 3, 0.234 | 2, 0.035 | 2, 0.100 | 1, 0.018 | 2, 0.035 | 1, 0.018 |
| The RDM adjoints: `rdm3_adjoint` | 3, 3.186 | 2, 2.098 | 2, 2.111 | 1, 1.060 | 2, 2.104 | 1, 1.055 |
| rest: E[W] backwards | 2, 0.028 | 2, 0.000 | 1, 0.007 | 1, 0.000 | 2, 0.000 | 1, 0.000 |
| The state's orbital source, z^c and Φ, right-hand side | 10, 1.627 | 10, 1.286 | 5, 0.681 | 5, 0.648 | 10, 1.289 | 5, 0.645 |
| The Lagrangian's Z-vector | 2, 7.597 | 2, 7.431 | 1, 4.607 | 1, 4.624 | 2, 7.476 | 1, 4.603 |
| The Lagrangian's symmetry gate | 2, 2.203 | 2, 2.204 | 1, 1.096 | 1, 1.104 | 2, 2.206 | 1, 1.103 |
| h_PQ's orbital source, z^c and Φ, right-hand side | 5, 0.971 |  | 5, 0.868 |  |  |  |
| h_PQ's Z-vector | 1, 2.908 |  | 1, 2.874 |  |  |  |
| h_PQ's symmetry gate | 1, 0.000 |  | 1, 0.000 |  |  |  |
| rest: h_PQ lagrangian | 1, 0.000 |  | 1, 0.000 |  |  |  |
| D^PT2's second forward walk of the diagonal pairs' kets | 1, 0.551 |  | 1, 0.550 |  |  |  |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 2, 0.176 |  | 2, 0.176 |  |  |  |
| rest: lagrangian | 1, 0.001 | 1, 0.001 | 1, 0.001 | 1, 0.000 | 1, 0.001 | 1, 0.000 |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1, 0.032 | 1, 0.032 | 1, 0.032 | 1, 0.032 | 1, 0.030 | 1, 0.030 |
| The derivative passes' prelude: J/K at the point | 1, 0.163 | 1, 0.173 | 1, 0.162 | 1, 0.175 | 1, 0.174 | 1, 0.166 |
| The derivative pass, an adjoint each | 1, 3.444 | 1, 2.206 | 1, 2.340 | 1, 1.238 | 1, 2.198 | 1, 1.243 |
| rest: df_gradient | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| densities | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| The one-electron gradient, host | 1, 0.166 | 1, 0.130 | 1, 0.135 | 1, 0.114 | 1, 0.143 | 1, 0.116 |
| The host sum: `gradient`'s metric terms | 2, 0.021 | 2, 0.006 | 1, 0.005 | 1, 0.003 | 2, 0.006 | 1, 0.003 |
| rest: gradient | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| The host sum: `nac`'s one-electron terms | 1, 0.035 |  | 1, 0.030 |  |  |  |
| rest: nac | 1, 0.000 |  | 1, 0.000 |  |  |  |

## The L-RSB geometry at SA2-CAS(10,10), `cold`

| Count | (i) two gradients, the coupling | (ii) two gradients | (iii) one gradient, the coupling | (iv) one gradient | (ii), frozen core | (iv), frozen core |
|---|---:|---:|---:|---:|---:|---:|
| The steps' runs, s | 892.59 | 707.05 | 621.79 | 437.99 | 573.56 | 364.62 |
| Wall time, s | 900.8 | 714.7 | 629.4 | 444.7 | 581.1 | 371.4 |
| Z-vector columns: products of each (the probe's) | 3: 31, 31, 34 (14) | 2: 31, 31 (14) | 2: 31, 34 (14) | 1: 31 (14) | 2: 31, 31 (14) | 1: 31 (14) |
| Z-vector sigmas | 7567 | 5269 | 5409 | 3111 | 5270 | 3111 |
| The Z-vectors, s | 167.07 | 115.19 | 119.48 | 67.39 | 114.29 | 67.66 |
| The walks backwards, s | 340.64 | 268.76 | 194.03 | 125.97 | 161.25 | 76.46 |
| Their count | 2 | 2 | 1 | 1 | 2 | 1 |
| The derivative pass, s | 93.80 | 68.28 | 68.19 | 40.65 | 67.97 | 40.63 |
| The right-hand sides, s | 85.62 | 54.37 | 57.70 | 26.66 | 54.31 | 26.66 |
| The CASSCF, s | 63.16 | 63.04 | 63.10 | 62.74 | 62.84 | 62.89 |
| CASSCF macro iterations | 5 | 5 | 5 | 5 | 5 | 5 |
| J/K passes, the whole run | 522 | 444 | 436 | 358 | 444 | 358 |
| Syncs, the whole run | 214906 | 187334 | 167103 | 139786 | 185452 | 138753 |
| The plan's peak, of the cap | 7.79 GiB of 7.81 GiB | 7.81 GiB of 7.81 GiB | 7.80 GiB of 7.81 GiB | 7.81 GiB of 7.81 GiB | 7.81 GiB of 7.81 GiB | 7.81 GiB of 7.81 GiB |
| Λ's core rows granted, of those asked | 11 of 88, 344.00 MiB | 35 of 88, 729.70 MiB | 17 of 88, 354.43 MiB | 70 of 88, 729.70 MiB | 35 of 88, 729.70 MiB | 70 of 88, 729.70 MiB |
| Device peak, sampled, less what was in use, MiB | 8933 | 8939 | 8942 | 8873 | 8944 | 8872 |
| Load average at the start | 2.2 | 3.8 | 1.8 | 1.0 | 1.1 | 1.0 |

| Row: calls, s | (i) two gradients, the coupling | (ii) two gradients | (iii) one gradient, the coupling | (iv) one gradient | (ii), frozen core | (iv), frozen core |
|---|---:|---:|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 1, 19.987 | 1, 20.049 | 1, 19.968 | 1, 19.872 | 1, 19.931 | 1, 19.880 |
| The CASSCF | 1, 63.159 | 1, 63.042 | 1, 63.099 | 1, 62.744 | 1, 62.843 | 1, 62.894 |
| H̃'s point: h, B over every pair, F, the Hessian | 1, 12.355 | 1, 12.329 | 1, 12.361 | 1, 12.907 | 1, 12.338 | 1, 12.352 |
| rest: QD forward, H_eff | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| The forward builders: the shared arrays, the rest | 1, 1.223 | 1, 1.220 | 1, 1.223 | 1, 1.219 | 1, 1.221 | 1, 1.220 |
| Each root's `rdm3` | 1, 0.571 | 1, 0.571 | 1, 0.567 | 1, 0.562 | 1, 0.571 | 1, 0.577 |
| The pair's `trans_rdm3` | 1, 0.123 | 1, 0.123 | 1, 0.123 | 1, 0.122 | 1, 0.123 | 1, 0.123 |
| E[W]'s walk forward | 1, 53.863 | 1, 53.957 | 1, 53.818 | 1, 53.571 | 1, 29.733 | 1, 29.761 |
| The class walks backwards | 2, 340.635 | 2, 268.757 | 1, 194.029 | 1, 125.966 | 2, 161.246 | 1, 76.459 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 2, 0.607 | 2, 0.386 | 1, 0.388 | 1, 0.187 | 2, 0.374 | 1, 0.188 |
| The builders backwards | 3, 4.933 | 2, 3.122 | 2, 3.188 | 1, 1.432 | 2, 3.047 | 1, 1.433 |
| The RDM adjoints: `rdm3_adjoint` | 3, 3.291 | 2, 2.196 | 2, 2.192 | 1, 1.050 | 2, 2.205 | 1, 1.062 |
| rest: E[W] backwards | 2, 0.598 | 2, 0.381 | 1, 0.391 | 1, 0.175 | 2, 0.377 | 1, 0.175 |
| The state's orbital source, z^c and Φ, right-hand side | 10, 55.200 | 10, 54.373 | 5, 27.430 | 5, 26.660 | 10, 54.309 | 5, 26.661 |
| The Lagrangian's Z-vector | 2, 114.518 | 2, 115.190 | 1, 67.432 | 1, 67.394 | 2, 114.286 | 1, 67.658 |
| The Lagrangian's symmetry gate | 2, 38.444 | 2, 38.473 | 1, 19.124 | 1, 19.178 | 2, 38.298 | 1, 19.181 |
| h_PQ's orbital source, z^c and Φ, right-hand side | 5, 30.419 |  | 5, 30.267 |  |  |  |
| h_PQ's Z-vector | 1, 51.698 |  | 1, 51.198 |  |  |  |
| h_PQ's symmetry gate | 1, 0.000 |  | 1, 0.000 |  |  |  |
| rest: h_PQ lagrangian | 1, 0.000 |  | 1, 0.000 |  |  |  |
| D^PT2's second forward walk of the diagonal pairs' kets | 1, 1.046 |  | 1, 1.039 |  |  |  |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 2, 0.855 |  | 2, 0.853 |  |  |  |
| rest: lagrangian | 1, 0.003 | 1, 0.002 | 1, 0.003 | 1, 0.001 | 1, 0.002 | 1, 0.001 |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1, 0.003 | 1, 0.003 | 1, 0.003 | 1, 0.003 | 1, 0.003 | 1, 0.003 |
| The derivative passes' prelude: J/K at the point | 1, 3.022 | 1, 3.063 | 1, 3.016 | 1, 3.068 | 1, 3.065 | 1, 3.069 |
| The derivative pass, an adjoint each | 1, 93.803 | 1, 68.276 | 1, 68.189 | 1, 40.652 | 1, 67.975 | 1, 40.633 |
| rest: df_gradient | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| densities | 1, 0.001 | 1, 0.001 | 1, 0.001 | 1, 0.001 | 1, 0.001 | 1, 0.001 |
| The one-electron gradient, host | 1, 1.859 | 1, 1.498 | 1, 1.634 | 1, 1.208 | 1, 1.575 | 1, 1.274 |
| The host sum: `gradient`'s metric terms | 2, 0.144 | 2, 0.038 | 1, 0.037 | 1, 0.020 | 2, 0.039 | 1, 0.020 |
| rest: gradient | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 | 1, 0.000 |
| The host sum: `nac`'s one-electron terms | 1, 0.233 |  | 1, 0.216 |  |  |  |
| rest: nac | 1, 0.000 |  | 1, 0.000 |  |  |  |

## The saving of the GH200's step, computed

| Variant | psb3 `step`, measured | the GH200's, computed | psb3 `cold`, measured | the GH200's, computed | decapentaene `step`, measured | the GH200's, computed | decapentaene `cold`, measured | the GH200's, computed | lrsb-cas10 `cold`, measured | the GH200's, computed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (i) two gradients, the coupling | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % |
| (ii) two gradients | 17.5 % | 15.5 % | 17.4 % | 14.4 % | 27.6 % | 18.1 % | 24.6 % | 16.4 % | 20.8 % | 15.0 % |
| (iii) one gradient, the coupling | 22.1 % | 18.4 % | 23.4 % | 17.8 % | 28.2 % | 19.8 % | 28.4 % | 19.3 % | 30.3 % | 18.6 % |
| (iv) one gradient | 41.8 % | 34.8 % | 43.4 % | 33.3 % | 52.3 % | 35.4 % | 50.3 % | 33.5 % | 50.9 % | 33.5 % |
| (ii), frozen core | 20.1 % | 16.2 % | 17.8 % | 14.7 % | 33.2 % | 21.9 % | 28.7 % | 20.1 % | 35.7 % | 21.4 % |
| (iv), frozen core | 40.1 % | 34.4 % | 40.5 % | 32.7 % | 55.5 % | 37.3 % | 52.9 % | 35.4 % | 59.2 % | 36.4 % |

## A spawning sample's cost, computed

| Run | Evaluations | Each a step of | Decapentaene, the 3080, h | L-RSB, a GH200, h |
|---|---:|---:|---:|---:|
| Pyrazine, `Crude`, span | 16644 | (i) two gradients, the coupling | 130 | 236 |
| Pyrazine, `Crude`, span | 16644 | (iii) one gradient, the coupling | 94 | 192 |
| Pyrazine, `Vector` | 16896 | (i) two gradients, the coupling | 132 | 239 |
| Pyrazine, `Vector` | 16896 | (iii) one gradient, the coupling | 95 | 195 |
| Pyrazine, `Overlap` | 16755 | (i) two gradients, the coupling | 131 | 237 |
| Pyrazine, `Overlap` | 16755 | (iv) one gradient | 63 | 158 |
| Pyrazine, `Overlap` | 16755 | (iv), frozen core | 58 | 151 |
| The cone, `Vector` | 7518 | (i) two gradients, the coupling | 59 | 106 |
| The cone, `Vector` | 7518 | (iii) one gradient, the coupling | 42 | 87 |
| The cone, `Overlap` | 7496 | (i) two gradients, the coupling | 59 | 106 |
| The cone, `Overlap` | 7496 | (iv) one gradient; 1321 of (iii) one gradient, the coupling | 30 | 73 |
| The cone, `Overlap` | 7496 | (iv), frozen core; 1321 of (ii), frozen core | 28 | 70 |

## The two refused plans

(i), frozen core:

```
[nac] beside [nevpt2] frozen_core, which freezes 6 orbitals: the QD-NEVPT2 coupling is all-electron; set [nevpt2] frozen_core = false
```

(iii), frozen core:

```
[nac] beside [nevpt2] frozen_core, which freezes 6 orbitals: the QD-NEVPT2 coupling is all-electron; set [nevpt2] frozen_core = false
```
