# The redundancy ledger of one carried step

Written by `ledger.py table` from `runs/`'s two runs of the step (`README.md`
says how they were run). One row a stage, its calls (a scope's count; a
Z-vector's columns of H̃) and seconds a run (`timing.json`, the stage's own
time, its nested rows taken out), and the seconds that repeat an identical
input within the step, numbered by what would remove them (the groups under
each table). A "rest:" row is time inside a scope that no scope of its own
covers. A row marked "(enqueue)" has no sync of its own: its device time
lands in the next row that syncs, under `sync_stages = true` the stage's
end. A probe column has no scope: its seconds are its call's, at its share
of the call's columns of H̃.

### Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT

| Stage | Run 0 calls | Run 0 s | Run 1 calls | Run 1 s | Repeat s | Removed by |
|---|---|---|---|---|---|---|
| The SCF and B's build (overlap to scf, seven steps) | 1 | 0.297 | 1 | 0.301 | 0.301 | 1 |
| The CASSCF | 1 | 0.801 | 1 | 0.811 | 0.811 | 1 |
| H̃'s point: h, B over every pair, F, the Hessian | 1 | 0.109 | 1 | 0.109 | 0.109 | 1 |
| rest: QD forward, H_eff | 1 | 0.000 | 1 | 0.000 | 0.000 | 1 |
| The forward builders: the shared arrays, the rest | 1 | 0.081 | 1 | 0.081 | 0.081 | 1 |
| Each root's `rdm3` (enqueue) | 1 | 0.008 | 1 | 0.008 | 0.008 | 1 |
| The pair's `trans_rdm3` (enqueue) | 1 | 0.010 | 1 | 0.011 | 0.011 | 1 |
| E[W]'s walk forward | 1 | 0.385 | 1 | 0.386 | 0.386 | 1 |
| The class walks backwards | 1 | 1.511 | 1 | 0.939 |  |  |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off (enqueue) | 1 | 0.001 | 1 | 0.001 |  |  |
| The builders backwards | 2 | 0.188 | 1 | 0.093 |  |  |
| The RDM adjoints: `rdm3_adjoint` (enqueue) | 2 | 0.002 | 1 | 0.001 |  |  |
| rest: E[W] backwards | 1 | 0.045 | 1 | 0.023 |  |  |
| The state's orbital source, z^c and Φ, right-hand side | 5 | 0.394 | 5 | 0.394 |  |  |
| The Lagrangian's Z-vector | 1 | 0.994 | 1 | 1.007 |  |  |
|   of it, the probe column (columns' share, no scope) | 11 | 0.391 | 11 | 0.396 | 0.396 | 2 |
| The Lagrangian's symmetry gate | 1 | 0.168 | 1 | 0.170 |  |  |
| h_PQ's orbital source, z^c and Φ, right-hand side | 5 | 0.414 |  |  |  |  |
| h_PQ's Z-vector | 1 | 1.023 |  |  |  |  |
|   of it, the probe column (columns' share, no scope) | 11 | 0.388 |  |  | 0.388 | 2 |
| h_PQ's symmetry gate | 1 | 0.192 |  |  |  |  |
| rest: h_PQ lagrangian | 1 | 0.000 |  |  |  |  |
| D^PT2's second forward walk of the diagonal pairs' kets | 1 | 0.168 |  |  | 0.168 | 4 |
| The d^CAS + d^PT2 combination's Z-vector | 1 | 1.050 |  |  | 0.610 | 3 |
|   of it, the probe column (columns' share, no scope) | 11 | 0.373 |  |  | 0.373 | 2 |
| rest: lagrangian | 1 | 0.001 | 1 | 0.000 |  |  |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1 | 0.005 | 1 | 0.005 |  |  |
| The derivative passes' prelude: J/K at the point | 1 | 0.025 | 1 | 0.026 | 0.026 | 1 |
| The derivative pass, an adjoint each | 1 | 1.179 | 1 | 0.591 | 1.181 | 5 |
| rest: df_gradient | 1 | 0.000 | 1 | 0.000 |  |  |
| densities | 1 | 0.000 | 1 | 0.000 |  |  |
| The one-electron gradient, host | 1 | 0.241 | 1 | 0.205 | 0.205 | 5 |
| The host sum: `gradient`'s metric terms | 1 | 0.061 | 1 | 0.003 |  |  |
| rest: gradient | 1 | 0.000 | 1 | 0.000 |  |  |
| The host sum: `nac`'s one-electron terms | 1 | 0.459 |  |  |  |  |
| rest: nac | 1 | 0.000 |  |  |  |  |
| **The steps' runs, summed** | | **9.813** | | **5.166** | **5.053** | |

The step: 14.979 s of the steps' runs over its two runs (9.506 s and 5.160 s of wall time, `execute`, the host steps running beside the device's). Its repeats, by what would remove them:

| | What would remove them | Repeat s | Share of the step |
|---|---|---|---|
| (1) | every state and coupling from one run | 1.733 | 11.6 % |
| (2) | one probe and one block of right-hand sides (#4798, #4800) | 1.156 | 7.7 % |
| (3) | the coupling's two solves as one, their right-hand sides summed | 0.610 | 4.1 % |
| (4) | the kets' walk kept for D^PT2 | 0.168 | 1.1 % |
| (5) | one derivative pass for several adjoints | 1.386 | 9.3 % |
| | **All five** | **5.053** | **33.7 %** |

Acceptance (`ledger.py table`'s check):

- run 0: the named rows sum to the steps' runs within 0.051 s (the rest rows), against 1.0 s: pass
- run 1: the named rows sum to the steps' runs within 0.028 s (the rest rows), against 1.0 s: pass
- the two runs' QD energies [-386.9621125527886, -386.79677635925805] and [-386.9621125527886, -386.79677635925725]: max |ΔE| 7.96e-13 hartree against 1e-10: pass

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT (not gated)

| Stage | Run 0 calls | Run 0 s | Run 1 calls | Run 1 s | Repeat s | Removed by |
|---|---|---|---|---|---|---|
| The SCF and B's build (overlap to scf, seven steps) | 1 | 2.416 | 1 | 2.559 | 2.559 | 1 |
| The CASSCF | 1 | 17.408 | 1 | 17.910 | 17.910 | 1 |
| H̃'s point: h, B over every pair, F, the Hessian | 1 | 3.257 | 1 | 3.266 | 3.266 | 1 |
| rest: QD forward, H_eff | 1 | 0.000 | 1 | 0.000 | 0.000 | 1 |
| The forward builders: the shared arrays, the rest | 1 | 1.174 | 1 | 1.170 | 1.170 | 1 |
| Each root's `rdm3` (enqueue) | 1 | 0.332 | 1 | 0.336 | 0.336 | 1 |
| The pair's `trans_rdm3` (enqueue) | 1 | 0.112 | 1 | 0.115 | 0.115 | 1 |
| E[W]'s walk forward | 1 | 8.216 | 1 | 8.641 | 8.641 | 1 |
| The class walks backwards | 1 | 48.980 | 1 | 32.267 |  |  |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off (enqueue) | 1 | 0.289 | 1 | 0.107 |  |  |
| The builders backwards | 2 | 3.033 | 1 | 1.536 |  |  |
| The RDM adjoints: `rdm3_adjoint` (enqueue) | 2 | 0.875 | 1 | 0.441 |  |  |
| rest: E[W] backwards | 1 | 0.837 | 1 | 0.421 |  |  |
| The state's orbital source, z^c and Φ, right-hand side | 5 | 9.649 | 5 | 8.788 |  |  |
| The Lagrangian's Z-vector | 1 | 23.136 | 1 | 23.354 |  |  |
|   of it, the probe column (columns' share, no scope) | 20 | 7.345 | 20 | 7.414 | 7.414 | 2 |
| The Lagrangian's symmetry gate | 1 | 3.409 | 1 | 3.413 |  |  |
| h_PQ's orbital source, z^c and Φ, right-hand side | 5 | 9.184 |  |  |  |  |
| h_PQ's Z-vector | 1 | 25.165 |  |  |  |  |
|   of it, the probe column (columns' share, no scope) | 20 | 7.294 |  |  | 7.294 | 2 |
| h_PQ's symmetry gate | 1 | 3.906 |  |  |  |  |
| rest: h_PQ lagrangian | 1 | 0.000 |  |  |  |  |
| D^PT2's second forward walk of the diagonal pairs' kets | 1 | 0.781 |  |  | 0.781 | 4 |
| The d^CAS + d^PT2 combination's Z-vector | 1 | 26.346 |  |  | 17.684 | 3 |
|   of it, the probe column (columns' share, no scope) | 20 | 7.218 |  |  | 7.218 | 2 |
| rest: lagrangian | 1 | 0.006 | 1 | 0.001 |  |  |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1 | 0.007 | 1 | 0.007 |  |  |
| The derivative passes' prelude: J/K at the point | 1 | 0.509 | 1 | 0.509 | 0.509 | 1 |
| The derivative pass, an adjoint each | 1 | 26.841 | 1 | 12.426 | 25.847 | 5 |
| rest: df_gradient | 1 | 0.002 | 1 | 0.002 |  |  |
| densities | 1 | 0.001 | 1 | 0.001 |  |  |
| The one-electron gradient, host | 1 | 3.851 | 1 | 1.837 | 1.837 | 5 |
| The host sum: `gradient`'s metric terms | 1 | 0.499 | 1 | 0.027 |  |  |
| rest: gradient | 1 | 0.000 | 1 | 0.000 |  |  |
| The host sum: `nac`'s one-electron terms | 1 | 6.225 |  |  |  |  |
| rest: nac | 1 | 0.000 |  |  |  |  |
| **The steps' runs, summed** | | **226.447** | | **119.133** | **102.582** | |

The step: 345.580 s of the steps' runs over its two runs (222.056 s and 119.026 s of wall time, `execute`, the host steps running beside the device's). Its repeats, by what would remove them:

| | What would remove them | Repeat s | Share of the step |
|---|---|---|---|
| (1) | every state and coupling from one run | 34.506 | 10.0 % |
| (2) | one probe and one block of right-hand sides (#4798, #4800) | 21.926 | 6.3 % |
| (3) | the coupling's two solves as one, their right-hand sides summed | 17.684 | 5.1 % |
| (4) | the kets' walk kept for D^PT2 | 0.781 | 0.2 % |
| (5) | one derivative pass for several adjoints | 27.684 | 8.0 % |
| | **All five** | **102.582** | **29.7 %** |

L-RSB's same checks, not gated:

- run 0: the named rows sum to the steps' runs within 0.852 s (the rest rows), against 1.0 s: pass
- run 1: the named rows sum to the steps' runs within 0.431 s (the rest rows), against 1.0 s: pass
- the two runs' QD energies [-987.6063147943167, -987.534332620179] and [-987.6063147943169, -987.5343326201805]: max |ΔE| 1.48e-12 hartree against 1e-10: pass
