# The redundancy ledger of one carried step

Written by `ledger.py table` from `runs/`'s two runs of the step (`README.md`
says how they were run). One row a stage, its calls (a scope's count; a
Z-vector's columns of H̃) and seconds a run (`timing.json`, the stage's own
time, its nested rows taken out), and the seconds that repeat an identical
input within the step, numbered by what would remove them (the groups under
each table). A "rest:" row is time inside a scope that no scope of its own
covers. Under `sync_stages = true` the RDM rows (`rdm3`, `trans_rdm3` and
their adjoints) sync at their ends, as do the shared builders and the class
walks backwards before them, so their seconds are the device's. A probe
column has no scope: its seconds are its call's, at its share of the call's
columns of H̃.

### Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT

| Stage | Run 0 calls | Run 0 s | Run 1 calls | Run 1 s | Repeat s | Removed by |
|---|---|---|---|---|---|---|
| The SCF and B's build (overlap to scf, seven steps) | 1 | 0.303 | 1 | 0.298 | 0.298 | 1 |
| The CASSCF | 1 | 0.807 | 1 | 0.807 | 0.807 | 1 |
| H̃'s point: h, B over every pair, F, the Hessian | 1 | 0.109 | 1 | 0.109 | 0.109 | 1 |
| rest: QD forward, H_eff | 1 | 0.000 | 1 | 0.000 | 0.000 | 1 |
| The forward builders: the shared arrays, the rest | 1 | 0.067 | 1 | 0.066 | 0.066 | 1 |
| Each root's `rdm3` | 1 | 0.024 | 1 | 0.025 | 0.025 | 1 |
| The pair's `trans_rdm3` | 1 | 0.014 | 1 | 0.014 | 0.014 | 1 |
| E[W]'s walk forward | 1 | 0.401 | 1 | 0.393 | 0.393 | 1 |
| The class walks backwards | 1 | 1.538 | 1 | 0.947 |  |  |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 1 | 0.012 | 1 | 0.006 |  |  |
| The builders backwards | 2 | 0.145 | 1 | 0.070 |  |  |
| The RDM adjoints: `rdm3_adjoint` | 2 | 0.040 | 1 | 0.020 |  |  |
| rest: E[W] backwards | 1 | 0.046 | 1 | 0.022 |  |  |
| The state's orbital source, z^c and Φ, right-hand side | 5 | 0.417 | 5 | 0.396 |  |  |
| The Lagrangian's Z-vector | 1 | 0.997 | 1 | 0.994 |  |  |
|   of it, the probe column (columns' share, no scope) | 11 | 0.392 | 11 | 0.391 | 0.391 | 2 |
| The Lagrangian's symmetry gate | 1 | 0.170 | 1 | 0.170 |  |  |
| h_PQ's orbital source, z^c and Φ, right-hand side | 5 | 0.435 |  |  |  |  |
| h_PQ's Z-vector | 1 | 1.022 |  |  |  |  |
|   of it, the probe column (columns' share, no scope) | 11 | 0.388 |  |  | 0.388 | 2 |
| h_PQ's symmetry gate | 1 | 0.194 |  |  |  |  |
| rest: h_PQ lagrangian | 1 | 0.000 |  |  |  |  |
| D^PT2's second forward walk of the diagonal pairs' kets | 1 | 0.171 |  |  | 0.171 | 4 |
| The d^CAS + d^PT2 combination's Z-vector | 1 | 1.051 |  |  | 0.610 | 3 |
|   of it, the probe column (columns' share, no scope) | 11 | 0.373 |  |  | 0.373 | 2 |
| rest: lagrangian | 1 | 0.001 | 1 | 0.000 |  |  |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1 | 0.005 | 1 | 0.005 |  |  |
| The derivative passes' prelude: J/K at the point | 1 | 0.025 | 1 | 0.026 | 0.026 | 1 |
| The derivative pass, an adjoint each | 1 | 1.194 | 1 | 0.596 | 1.193 | 5 |
| rest: df_gradient | 1 | 0.000 | 1 | 0.000 |  |  |
| densities | 1 | 0.000 | 1 | 0.000 |  |  |
| The one-electron gradient, host | 1 | 0.199 | 1 | 0.184 | 0.184 | 5 |
| The host sum: `gradient`'s metric terms | 1 | 0.006 | 1 | 0.003 |  |  |
| rest: gradient | 1 | 0.000 | 1 | 0.000 |  |  |
| The host sum: `nac`'s one-electron terms | 1 | 0.080 |  |  |  |  |
| rest: nac | 1 | 0.000 |  |  |  |  |
| **The steps' runs, summed** | | **9.475** | | **5.152** | **5.048** | |

The step: 14.627 s of the steps' runs over its two runs (9.462 s and 5.147 s of wall time, `execute`, the host steps running beside the device's). Its repeats, by what would remove them:

| | What would remove them | Repeat s | Share of the step |
|---|---|---|---|
| (1) | every state and coupling from one run | 1.737 | 11.9 % |
| (2) | one probe and one block of right-hand sides (#4798, #4800) | 1.151 | 7.9 % |
| (3) | the coupling's two solves as one, their right-hand sides summed | 0.610 | 4.2 % |
| (4) | the kets' walk kept for D^PT2 | 0.171 | 1.2 % |
| (5) | one derivative pass for several adjoints | 1.378 | 9.4 % |
| | **All five** | **5.048** | **34.5 %** |

Group (5) opened (rewritten by #5025, its Fock on gpu0): one derivative pass, `df_gradient › pass`, an adjoint a sub-pass (run 0 two, run 1 one), split into its Γ build, its fit and its three-centre derivative kernels (pass two's `launches`). Each row is its scopes' totals. The fit holds the `transform` that makes its partner T^w = Cᵀ B C, which only the fit reads. The "rest" row is the pass's time no scope covers: κ and the densities' gemms.

| Row | Run 0 calls | Run 0 s | Run 1 calls | Run 1 s | After the step's first sub-pass s |
|---|---|---|---|---|---|
| The Γ build |  | 0.303 |  | 0.150 | 0.302 |
|   of it, the adjoint's RDMs | 2 | 0.014 | 1 | 0.006 | 0.014 |
|   of it, its J/K: broadcast | 2 | 0.000 | 1 | 0.000 | 0.000 |
|   of it, its J/K: contract | 2 | 0.004 | 1 | 0.002 | 0.004 |
|   of it, its J/K: reduce | 2 | 0.000 | 1 | 0.000 | 0.000 |
|   of it, the Fock, F + F_L | 2 | 0.001 | 1 | 0.000 | 0.001 |
|   of it, the store's assembly | 2 | 0.172 | 1 | 0.086 | 0.172 |
|   of it, the Coulomb vectors | 2 | 0.010 | 1 | 0.005 | 0.011 |
|   of it, pass two's rows of the store up | 4 | 0.096 | 2 | 0.048 | 0.096 |
|   of it, pass two's Γ gemms | 4 | 0.005 | 2 | 0.002 | 0.005 |
| The fit |  | 0.321 |  | 0.160 | 0.321 |
|   of it, the partner T^w = Cᵀ B C's transform | 2 | 0.127 | 1 | 0.063 | 0.126 |
|   of it, the fit's own scope (`upload`, `trsm`, `product`, `download`) | 2 | 0.194 | 1 | 0.098 | 0.195 |
|   of the fit's own, the partner's half of its upload and trsm |  | 0.066 |  | 0.033 | 0.066 |
| The three-centre derivative kernels | 4 | 0.198 | 2 | 0.105 | 0.204 |
| rest: pass, no scope (κ, the densities' gemms) | 1 | 0.018 | 1 | 0.009 | 0.018 |
| **The pass** | 1 | **0.840** | 1 | **0.424** | **0.844** |

A shared pass could at most keep 0.396 s of the step: the kernels' generation after the step's first sub-pass, 0.204 s (their contraction with each further Γ counted as free), and the pieces whose input is the same for every adjoint: the partner's transform, 0.126 s, and the partner's half of the fit's upload and trsm, 0.066 s. Of the Γ build, the Fock's F̄^A and F̄ (γ̄ and Γ̄'s, `fock › average fock`) share their input too: 0.000 s after the first sub-pass, which would raise the bound to 0.396 s. The RDMs past γ̄ and Γ̄, the J/K, the store, the Coulomb vectors, Γ's gemms and the fit's product and download are each adjoint's own.

Acceptance (`ledger.py table`'s check):

- run 0: the named rows sum to the steps' runs within 0.052 s (the rest rows), against 1.0 s: pass
- run 1: the named rows sum to the steps' runs within 0.028 s (the rest rows), against 1.0 s: pass
- run 0: the derivative pass's three rows sum to its 1.194 s within 0.021 s (its rest row), against 1.0 s: pass
- run 1: the derivative pass's three rows sum to its 0.596 s within 0.011 s (its rest row), against 1.0 s: pass
- the two runs' QD energies [-386.9621125527896, -386.79677635925907] and [-386.9621125527899, -386.79677635925884]: max |ΔE| 2.84e-13 hartree against 1e-10: pass

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT (not gated)

| Stage | Run 0 calls | Run 0 s | Run 1 calls | Run 1 s | Repeat s | Removed by |
|---|---|---|---|---|---|---|
| The SCF and B's build (overlap to scf, seven steps) | 1 | 2.428 | 1 | 2.413 | 2.413 | 1 |
| The CASSCF | 1 | 17.502 | 1 | 17.518 | 17.518 | 1 |
| H̃'s point: h, B over every pair, F, the Hessian | 1 | 3.241 | 1 | 3.257 | 3.257 | 1 |
| rest: QD forward, H_eff | 1 | 0.000 | 1 | 0.000 | 0.000 | 1 |
| The forward builders: the shared arrays, the rest | 1 | 1.139 | 1 | 1.147 | 1.147 | 1 |
| Each root's `rdm3` | 1 | 0.338 | 1 | 0.339 | 0.339 | 1 |
| The pair's `trans_rdm3` | 1 | 0.112 | 1 | 0.112 | 0.112 | 1 |
| E[W]'s walk forward | 1 | 8.322 | 1 | 8.326 | 8.326 | 1 |
| The class walks backwards | 1 | 50.122 | 1 | 32.141 |  |  |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 1 | 0.365 | 1 | 0.183 |  |  |
| The builders backwards | 2 | 2.638 | 1 | 1.305 |  |  |
| The RDM adjoints: `rdm3_adjoint` | 2 | 1.181 | 1 | 0.591 |  |  |
| rest: E[W] backwards | 1 | 0.843 | 1 | 0.423 |  |  |
| The state's orbital source, z^c and Φ, right-hand side | 5 | 9.006 | 5 | 8.799 |  |  |
| The Lagrangian's Z-vector | 1 | 25.208 | 1 | 23.055 |  |  |
|   of it, the probe column (columns' share, no scope) | 20 | 8.003 | 20 | 7.319 | 7.319 | 2 |
| The Lagrangian's symmetry gate | 1 | 3.493 | 1 | 3.416 |  |  |
| h_PQ's orbital source, z^c and Φ, right-hand side | 5 | 9.557 |  |  |  |  |
| h_PQ's Z-vector | 1 | 25.091 |  |  |  |  |
|   of it, the probe column (columns' share, no scope) | 20 | 7.273 |  |  | 7.273 | 2 |
| h_PQ's symmetry gate | 1 | 3.908 |  |  |  |  |
| rest: h_PQ lagrangian | 1 | 0.000 |  |  |  |  |
| D^PT2's second forward walk of the diagonal pairs' kets | 1 | 0.803 |  |  | 0.803 | 4 |
| The d^CAS + d^PT2 combination's Z-vector | 1 | 26.214 |  |  | 17.596 | 3 |
|   of it, the probe column (columns' share, no scope) | 20 | 7.182 |  |  | 7.182 | 2 |
| rest: lagrangian | 1 | 0.006 | 1 | 0.001 |  |  |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1 | 0.007 | 1 | 0.007 |  |  |
| The derivative passes' prelude: J/K at the point | 1 | 0.508 | 1 | 0.509 | 0.509 | 1 |
| The derivative pass, an adjoint each | 1 | 24.765 | 1 | 12.458 | 24.841 | 5 |
| rest: df_gradient | 1 | 0.002 | 1 | 0.002 |  |  |
| densities | 1 | 0.001 | 1 | 0.001 |  |  |
| The one-electron gradient, host | 1 | 2.334 | 1 | 1.806 | 1.806 | 5 |
| The host sum: `gradient`'s metric terms | 1 | 0.047 | 1 | 0.025 |  |  |
| rest: gradient | 1 | 0.000 | 1 | 0.000 |  |  |
| The host sum: `nac`'s one-electron terms | 1 | 0.583 |  |  |  |  |
| rest: nac | 1 | 0.000 |  |  |  |  |
| **The steps' runs, summed** | | **219.763** | | **117.835** | **100.441** | |

The step: 337.598 s of the steps' runs over its two runs (219.675 s and 117.801 s of wall time, `execute`, the host steps running beside the device's). Its repeats, by what would remove them:

| | What would remove them | Repeat s | Share of the step |
|---|---|---|---|
| (1) | every state and coupling from one run | 33.622 | 10.0 % |
| (2) | one probe and one block of right-hand sides (#4798, #4800) | 21.774 | 6.4 % |
| (3) | the coupling's two solves as one, their right-hand sides summed | 17.596 | 5.2 % |
| (4) | the kets' walk kept for D^PT2 | 0.803 | 0.2 % |
| (5) | one derivative pass for several adjoints | 26.647 | 7.9 % |
| | **All five** | **100.441** | **29.8 %** |

Group (5) opened (rewritten by #5025, its Fock on gpu0): one derivative pass, `df_gradient › pass`, an adjoint a sub-pass (run 0 two, run 1 one), split into its Γ build, its fit and its three-centre derivative kernels (pass two's `launches`). Each row is its scopes' totals. The fit holds the `transform` that makes its partner T^w = Cᵀ B C, which only the fit reads. The "rest" row is the pass's time no scope covers: κ and the densities' gemms.

| Row | Run 0 calls | Run 0 s | Run 1 calls | Run 1 s | After the step's first sub-pass s |
|---|---|---|---|---|---|
| The Γ build |  | 6.192 |  | 3.212 | 6.308 |
|   of it, the adjoint's RDMs | 2 | 0.235 | 1 | 0.104 | 0.221 |
|   of it, its J/K: broadcast | 2 | 0.000 | 1 | 0.000 | 0.000 |
|   of it, its J/K: contract | 2 | 0.089 | 1 | 0.045 | 0.089 |
|   of it, its J/K: reduce | 2 | 0.000 | 1 | 0.000 | 0.000 |
|   of it, the Fock, F + F_L | 2 | 0.003 | 1 | 0.002 | 0.003 |
|   of it, the store's assembly | 2 | 2.974 | 1 | 1.564 | 3.051 |
|   of it, the Coulomb vectors | 2 | 0.106 | 1 | 0.053 | 0.106 |
|   of it, pass two's rows of the store up | 52 | 2.653 | 26 | 1.377 | 2.704 |
|   of it, pass two's Γ gemms | 52 | 0.132 | 26 | 0.067 | 0.133 |
| The fit |  | 8.087 |  | 4.117 | 8.161 |
|   of it, the partner T^w = Cᵀ B C's transform | 2 | 3.806 | 1 | 1.922 | 3.825 |
|   of it, the fit's own scope (`upload`, `trsm`, `product`, `download`) | 2 | 4.282 | 1 | 2.195 | 4.336 |
|   of the fit's own, the partner's half of its upload and trsm |  | 1.504 |  | 0.765 | 1.517 |
| The three-centre derivative kernels | 52 | 2.571 | 26 | 1.342 | 2.627 |
| rest: pass, no scope (κ, the densities' gemms) | 1 | 0.153 | 1 | 0.078 | 0.155 |
| **The pass** | 1 | **17.004** | 1 | **8.749** | **17.251** |

A shared pass could at most keep 7.969 s of the step: the kernels' generation after the step's first sub-pass, 2.627 s (their contraction with each further Γ counted as free), and the pieces whose input is the same for every adjoint: the partner's transform, 3.825 s, and the partner's half of the fit's upload and trsm, 1.517 s. Of the Γ build, the Fock's F̄^A and F̄ (γ̄ and Γ̄'s, `fock › average fock`) share their input too: 0.001 s after the first sub-pass, which would raise the bound to 7.970 s. The RDMs past γ̄ and Γ̄, the J/K, the store, the Coulomb vectors, Γ's gemms and the fit's product and download are each adjoint's own.

L-RSB's same checks, not gated:

- run 0: the named rows sum to the steps' runs within 0.858 s (the rest rows), against 1.0 s: pass
- run 1: the named rows sum to the steps' runs within 0.433 s (the rest rows), against 1.0 s: pass
- run 0: the derivative pass's three rows sum to its 24.765 s within 0.182 s (its rest row), against 1.0 s: pass
- run 1: the derivative pass's three rows sum to its 12.458 s within 0.092 s (its rest row), against 1.0 s: pass
- the two runs' QD energies [-987.606314794317, -987.53433262018] and [-987.6063147943132, -987.534332620176]: max |ΔE| 3.98e-12 hartree against 1e-10: pass
