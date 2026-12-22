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
| The SCF and B's build (overlap to scf, seven steps) | 1 | 0.303 | 1 | 0.301 | 0.301 | 1 |
| The CASSCF | 1 | 0.814 | 1 | 0.807 | 0.807 | 1 |
| H̃'s point: h, B over every pair, F, the Hessian | 1 | 0.108 | 1 | 0.110 | 0.110 | 1 |
| rest: QD forward, H_eff | 1 | 0.000 | 1 | 0.000 | 0.000 | 1 |
| The forward builders: the shared arrays, the rest | 1 | 0.066 | 1 | 0.065 | 0.065 | 1 |
| Each root's `rdm3` | 1 | 0.025 | 1 | 0.025 | 0.025 | 1 |
| The pair's `trans_rdm3` | 1 | 0.014 | 1 | 0.014 | 0.014 | 1 |
| E[W]'s walk forward | 1 | 0.388 | 1 | 0.385 | 0.385 | 1 |
| The class walks backwards | 1 | 1.518 | 1 | 0.933 |  |  |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 1 | 0.012 | 1 | 0.006 |  |  |
| The builders backwards | 2 | 0.142 | 1 | 0.068 |  |  |
| The RDM adjoints: `rdm3_adjoint` | 2 | 0.040 | 1 | 0.020 |  |  |
| rest: E[W] backwards | 1 | 0.044 | 1 | 0.022 |  |  |
| The state's orbital source, z^c and Φ, right-hand side | 5 | 0.391 | 5 | 0.390 |  |  |
| The Lagrangian's Z-vector | 1 | 0.983 | 1 | 1.001 |  |  |
|   of it, the probe column (columns' share, no scope) | 11 | 0.386 | 11 | 0.393 | 0.393 | 2 |
| The Lagrangian's symmetry gate | 1 | 0.168 | 1 | 0.169 |  |  |
| h_PQ's orbital source, z^c and Φ, right-hand side | 5 | 0.411 |  |  |  |  |
| h_PQ's Z-vector | 1 | 1.009 |  |  |  |  |
|   of it, the probe column (columns' share, no scope) | 11 | 0.383 |  |  | 0.383 | 2 |
| h_PQ's symmetry gate | 1 | 0.192 |  |  |  |  |
| rest: h_PQ lagrangian | 1 | 0.000 |  |  |  |  |
| D^PT2's second forward walk of the diagonal pairs' kets | 1 | 0.169 |  |  | 0.169 | 4 |
| The d^CAS + d^PT2 combination's Z-vector | 1 | 1.035 |  |  | 0.601 | 3 |
|   of it, the probe column (columns' share, no scope) | 11 | 0.367 |  |  | 0.367 | 2 |
| rest: lagrangian | 1 | 0.001 | 1 | 0.000 |  |  |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1 | 0.005 | 1 | 0.005 |  |  |
| The derivative passes' prelude: J/K at the point | 1 | 0.025 | 1 | 0.025 | 0.025 | 1 |
| The derivative pass, an adjoint each | 1 | 1.165 | 1 | 0.589 | 1.171 | 5 |
| rest: df_gradient | 1 | 0.000 | 1 | 0.000 |  |  |
| densities | 1 | 0.000 | 1 | 0.000 |  |  |
| The one-electron gradient, host | 1 | 0.232 | 1 | 0.197 | 0.197 | 5 |
| The host sum: `gradient`'s metric terms | 1 | 0.021 | 1 | 0.004 |  |  |
| rest: gradient | 1 | 0.000 | 1 | 0.000 |  |  |
| The host sum: `nac`'s one-electron terms | 1 | 0.481 |  |  |  |  |
| rest: nac | 1 | 0.000 |  |  |  |  |
| **The steps' runs, summed** | | **9.763** | | **5.138** | **5.012** | |

The step: 14.901 s of the steps' runs over its two runs (9.501 s and 5.131 s of wall time, `execute`, the host steps running beside the device's). Its repeats, by what would remove them:

| | What would remove them | Repeat s | Share of the step |
|---|---|---|---|
| (1) | every state and coupling from one run | 1.732 | 11.6 % |
| (2) | one probe and one block of right-hand sides (#4798, #4800) | 1.143 | 7.7 % |
| (3) | the coupling's two solves as one, their right-hand sides summed | 0.601 | 4.0 % |
| (4) | the kets' walk kept for D^PT2 | 0.169 | 1.1 % |
| (5) | one derivative pass for several adjoints | 1.368 | 9.2 % |
| | **All five** | **5.012** | **33.6 %** |

Acceptance (`ledger.py table`'s check):

- run 0: the named rows sum to the steps' runs within 0.051 s (the rest rows), against 1.0 s: pass
- run 1: the named rows sum to the steps' runs within 0.028 s (the rest rows), against 1.0 s: pass
- the two runs' QD energies [-386.96211255278905, -386.79677635925833] and [-386.96211255279, -386.79677635925856]: max |ΔE| 9.66e-13 hartree against 1e-10: pass

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT (not gated)

| Stage | Run 0 calls | Run 0 s | Run 1 calls | Run 1 s | Repeat s | Removed by |
|---|---|---|---|---|---|---|
| The SCF and B's build (overlap to scf, seven steps) | 1 | 2.410 | 1 | 2.423 | 2.423 | 1 |
| The CASSCF | 1 | 17.572 | 1 | 17.480 | 17.480 | 1 |
| H̃'s point: h, B over every pair, F, the Hessian | 1 | 3.387 | 1 | 3.234 | 3.234 | 1 |
| rest: QD forward, H_eff | 1 | 0.000 | 1 | 0.000 | 0.000 | 1 |
| The forward builders: the shared arrays, the rest | 1 | 1.198 | 1 | 1.132 | 1.132 | 1 |
| Each root's `rdm3` | 1 | 0.340 | 1 | 0.338 | 0.338 | 1 |
| The pair's `trans_rdm3` | 1 | 0.113 | 1 | 0.112 | 0.112 | 1 |
| E[W]'s walk forward | 1 | 8.432 | 1 | 8.226 | 8.226 | 1 |
| The class walks backwards | 1 | 48.354 | 1 | 29.197 |  |  |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 1 | 0.366 | 1 | 0.182 |  |  |
| The builders backwards | 2 | 2.607 | 1 | 1.291 |  |  |
| The RDM adjoints: `rdm3_adjoint` | 2 | 1.178 | 1 | 0.588 |  |  |
| rest: E[W] backwards | 1 | 0.905 | 1 | 0.420 |  |  |
| The state's orbital source, z^c and Φ, right-hand side | 5 | 9.018 | 5 | 8.651 |  |  |
| The Lagrangian's Z-vector | 1 | 23.428 | 1 | 23.007 |  |  |
|   of it, the probe column (columns' share, no scope) | 20 | 7.437 | 20 | 7.304 | 7.304 | 2 |
| The Lagrangian's symmetry gate | 1 | 3.423 | 1 | 3.409 |  |  |
| h_PQ's orbital source, z^c and Φ, right-hand side | 5 | 9.696 |  |  |  |  |
| h_PQ's Z-vector | 1 | 25.901 |  |  |  |  |
|   of it, the probe column (columns' share, no scope) | 20 | 7.508 |  |  | 7.508 | 2 |
| h_PQ's symmetry gate | 1 | 3.918 |  |  |  |  |
| rest: h_PQ lagrangian | 1 | 0.000 |  |  |  |  |
| D^PT2's second forward walk of the diagonal pairs' kets | 1 | 0.785 |  |  | 0.785 | 4 |
| The d^CAS + d^PT2 combination's Z-vector | 1 | 26.768 |  |  | 17.967 | 3 |
|   of it, the probe column (columns' share, no scope) | 20 | 7.334 |  |  | 7.334 | 2 |
| rest: lagrangian | 1 | 0.006 | 1 | 0.001 |  |  |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1 | 0.007 | 1 | 0.007 |  |  |
| The derivative passes' prelude: J/K at the point | 1 | 0.509 | 1 | 0.507 | 0.507 | 1 |
| The derivative pass, an adjoint each | 1 | 25.790 | 1 | 12.455 | 25.350 | 5 |
| rest: df_gradient | 1 | 0.002 | 1 | 0.002 |  |  |
| densities | 1 | 0.002 | 1 | 0.001 |  |  |
| The one-electron gradient, host | 1 | 3.352 | 1 | 1.908 | 1.908 | 5 |
| The host sum: `gradient`'s metric terms | 1 | 0.045 | 1 | 0.025 |  |  |
| rest: gradient | 1 | 0.000 | 1 | 0.000 |  |  |
| The host sum: `nac`'s one-electron terms | 1 | 3.873 |  |  |  |  |
| rest: nac | 1 | 0.000 |  |  |  |  |
| **The steps' runs, summed** | | **223.383** | | **114.599** | **101.609** | |

The step: 337.982 s of the steps' runs over its two runs (219.950 s and 114.556 s of wall time, `execute`, the host steps running beside the device's). Its repeats, by what would remove them:

| | What would remove them | Repeat s | Share of the step |
|---|---|---|---|
| (1) | every state and coupling from one run | 33.453 | 9.9 % |
| (2) | one probe and one block of right-hand sides (#4798, #4800) | 22.145 | 6.6 % |
| (3) | the coupling's two solves as one, their right-hand sides summed | 17.967 | 5.3 % |
| (4) | the kets' walk kept for D^PT2 | 0.785 | 0.2 % |
| (5) | one derivative pass for several adjoints | 27.259 | 8.1 % |
| | **All five** | **101.609** | **30.1 %** |

L-RSB's same checks, not gated:

- run 0: the named rows sum to the steps' runs within 0.920 s (the rest rows), against 1.0 s: pass
- run 1: the named rows sum to the steps' runs within 0.430 s (the rest rows), against 1.0 s: pass
- the two runs' QD energies [-987.6063147943192, -987.5343326201813] and [-987.6063147943107, -987.534332620173]: max |ΔE| 8.53e-12 hartree against 1e-10: pass
