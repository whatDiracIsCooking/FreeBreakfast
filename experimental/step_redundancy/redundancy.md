# The ledger of one carried step, every port on

Written by `ledger.py table` from `runs/` (`README.md` says how they were
run): for each system, the carried step (`step`) and the two runs it is read
against, `cold` (#4981's settings in one run) and `coupled` (the step with
the coupled solve, cold). One row a stage, its calls (a scope's count) and
seconds a run (`timing.json`, the stage's own time, its nested rows taken
out), beside #4981's two-run step (`baseline_4981.json`, run 0 and run 1
summed, on another card: one H100 80GB HBM3 at 54bc92f43). A "rest:" row
is time inside a scope that no scope of its own covers. Under `sync_stages
= true` the RDM rows and the class walks backwards sync at their ends, so
their seconds are the device's. A probe column has no scope: its seconds
are its call's, at its share of the call's products, and a run whose ρ is
carried or probed already runs none.

#4986's runs: one GH200 480GB (an H100 96GB HBM3 behind a Grace CPU), the
card's lock held, the release binary at 5097e8f39. #4981's and #4860's
numbers are one H100 80GB HBM3 behind an x86 host, so a saving against
them holds the card's change with the ports'; `cold` is this card's
like-for-like reference. Each system closes on #5410's x86 column: `cold`
again at 5097e8f39 on one H100 PCIe 80GB behind an x86 host
(`baseline_5410.json`), a mark a row, and the step projected onto that
host row by row (p). With no runs in `runs/`, `table` keeps a system's
section as the page holds it and writes the x86 column beside it.

### Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT

| Stage | #4981 s (run 0 + run 1) | `cold` calls | `cold` s | `step` calls | `step` s | `coupled` calls | `coupled` s |
|---|---|---|---|---|---|---|---|
| The SCF and B's build (overlap to scf, seven steps) | 0.601 | 1 | 0.252 | 1 | 0.248 | 1 | 0.247 |
| The CASSCF | 1.614 | 1 | 0.722 | 1 | 0.563 | 1 | 0.562 |
| H̃'s point: h, B over every pair, F, the Hessian | 0.218 | 1 | 0.070 | 1 | 0.068 | 1 | 0.068 |
| rest: QD forward, H_eff | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| The forward builders: the shared arrays, the rest | 0.133 | 1 | 0.035 | 1 | 0.036 | 1 | 0.035 |
| Each root's `rdm3` | 0.049 | 1 | 0.024 | 1 | 0.023 | 1 | 0.023 |
| The pair's `trans_rdm3` | 0.028 | 1 | 0.014 | 1 | 0.014 | 1 | 0.014 |
| E[W]'s walk forward | 0.794 | 1 | 0.252 | 1 | 0.251 | 1 | 0.254 |
| The class walks backwards | 2.485 | 2 | 1.070 | 2 | 1.052 | 2 | 1.056 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 0.018 | 2 | 0.017 | 2 | 0.017 | 2 | 0.017 |
| The builders backwards | 0.215 | 3 | 0.185 | 3 | 0.178 | 3 | 0.167 |
| The RDM adjoints: `rdm3_adjoint` | 0.060 | 3 | 0.060 | 3 | 0.059 | 3 | 0.059 |
| rest: E[W] backwards | 0.068 | 2 | 0.017 | 2 | 0.016 | 2 | 0.016 |
| The state's orbital source, z^c and Φ, right-hand side | 0.813 | 10 | 0.489 | 10 | 0.473 | 10 | 0.469 |
| The Lagrangian's Z-vector | 1.991 | 2 | 1.438 | 2 | 0.565 | 2 | 0.958 |
|   of it, the probe column (columns' share, no scope) | 0.783 | 11 | 0.352 | | | 11 | 0.140 |
| The Lagrangian's symmetry gate | 0.340 | 2 | 0.267 | 2 | 0.000 | 2 | 0.000 |
| h_PQ's orbital source, z^c and Φ, right-hand side | 0.435 | 5 | 0.266 | 5 | 0.256 | 5 | 0.262 |
| h_PQ's Z-vector | 1.022 | 1 | 0.557 | 1 | 0.303 | 1 | 0.361 |
|   of it, the probe column (columns' share, no scope) | 0.388 | | | | | | |
| h_PQ's symmetry gate | 0.194 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| rest: h_PQ lagrangian | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| D^PT2's second forward walk of the diagonal pairs' kets | 0.171 | 1 | 0.143 | 1 | 0.145 | 1 | 0.146 |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 1.051 | 2 | 0.003 | 2 | 0.003 | 2 | 0.003 |
| rest: lagrangian | 0.001 | 1 | 0.001 | 1 | 0.015 | 1 | 0.001 |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 0.010 | 1 | 0.003 | 1 | 0.004 | 1 | 0.003 |
| The derivative passes' prelude: J/K at the point | 0.051 | 1 | 0.021 | 1 | 0.021 | 1 | 0.020 |
| The derivative pass, an adjoint each | 1.790 | 1 | 1.766 | 1 | 1.764 | 1 | 1.745 |
| rest: df_gradient | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| densities | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| The one-electron gradient, host | 0.383 | 1 | 0.127 | 1 | 0.140 | 1 | 0.116 |
| The host sum: `gradient`'s metric terms | 0.009 | 2 | 0.027 | 2 | 0.026 | 2 | 0.017 |
| rest: gradient | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| The host sum: `nac`'s one-electron terms | 0.080 | 1 | 0.048 | 1 | 0.047 | 1 | 0.047 |
| rest: nac | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| **The steps' runs, summed** | **14.624** | | **7.873** | | **6.288** | | **6.670** |
| The steps' writes (`write`, outside their runs) | | | 0.002 | | 0.512 | | 0.002 |
| **`execute`, the run's wall time** | | | **7.842** | | **6.770** | | **6.649** |

What each port took off, stage by stage: #4981's two runs against the step. No projection was made for decapentaene.

| Stage | #4981 s | The step s | Saving s | Ports |
|---|---|---|---|---|
| The SCF and B's build | 0.601 | 0.248 | +0.353 | #4845, one run |
| The CASSCF | 1.614 | 0.563 | +1.051 | #4845; #4967's extrapolated start |
| H̃'s point | 0.218 | 0.068 | +0.150 | #4845 |
| The forward builders and the RDMs | 0.210 | 0.072 | +0.138 | #4845 |
| E[W]'s walk forward | 0.794 | 0.251 | +0.543 | #4845 |
| The class walks backwards | 2.485 | 1.052 | +1.433 | #4845's one run, three seeds in two walks; #5068 |
| The builders and RDM adjoints backwards, the rest of E[W] backwards | 0.361 | 0.271 | +0.090 |  |
| The right-hand sides (orbital sources, z^c and Φ) | 1.248 | 0.729 | +0.519 |  |
| The Z-vectors | 4.064 | 0.872 | +3.192 | #4842 one probe, #4843 the fold, #4969's 1e-6, #4966 and #4983's carried ρ and λ |
| The symmetry gates | 0.534 | 0.000 | +0.534 | #4855's `symmetry_gate = false` with #4969's 1e-6 |
| D^PT2's second walk of the diagonal kets | 0.171 | 0.145 | +0.026 |  |
| The derivative passes' prelude | 0.051 | 0.021 | +0.030 | #4845 |
| The derivative pass | 1.790 | 1.764 | +0.026 | #4846 and #4984, one k-adjoint pass |
| The one-electron gradient, host | 0.383 | 0.140 | +0.243 | #4845's one sweep |
| The host sums | 0.089 | 0.073 | +0.016 | #4892 |
| The rest rows | 0.011 | 0.019 | -0.008 |  |
| **The step** | **14.624** | **6.288** | **+8.336** | |

The step: 6.288 s of its steps' runs, 6.770 s of wall time (`execute`, which holds its writes, 0.512 s), against the target's 120 s: -113.230 s.

What is left, by stage, largest first (the step's seconds), and the open issue, if any, that touches each:

| Stage | The step s | Share of its runs | Open issue |
|---|---|---|---|
| The derivative pass | 1.764 | 28.1 % | #4663 (`transform_derivative` over the caller's B, its own fit dropped) reaches the fit's rows |
| The class walks backwards | 1.052 | 16.7 % | #4661 (its fetches and drains on a side stream, at most walks.md's bound); the seven classes' own reverse, the rest, no open issue |
| The Z-vectors | 0.872 | 13.9 % | #4878 (milestone 92's uniform QD Lagrangian at equal weights, no ζ) reshapes the QD solves; no issue times them |
| The right-hand sides (orbital sources, z^c and Φ) | 0.729 | 11.6 % | none |
| The CASSCF | 0.563 | 8.9 % | none |
| The builders and RDM adjoints backwards, the rest of E[W] backwards | 0.271 | 4.3 % | none |
| E[W]'s walk forward | 0.251 | 4.0 % | none |
| The SCF and B's build | 0.248 | 3.9 % | none |
| D^PT2's second walk of the diagonal kets | 0.145 | 2.3 % | none |
| The one-electron gradient, host | 0.140 | 2.2 % | none |
| The host sums | 0.073 | 1.2 % | none |
| The forward builders and the RDMs | 0.072 | 1.2 % | none |
| H̃'s point | 0.068 | 1.1 % | none |
| The derivative passes' prelude | 0.021 | 0.3 % | none |
| The rest rows | 0.019 | 0.3 % | none |
| The symmetry gates | 0.000 | 0.0 % | none |
| The step's writes (`[nevpt2_response] write = true`, the next step's start; outside the runs, inside `execute`) | 0.512 | | none |

The step's runs are 6.288 s against `cold`'s 7.873 s and `coupled`'s 6.670 s (`execute` 6.770, 7.842 and 6.649 s, the step's holding its writes): the block solve with the carried start is the faster, so it is the carried step's config.

The derivative pass, `df_gradient › pass`, one pass over every adjoint since #4984 (each state's and h_PQ's), split into its Γ build, its fit and its three-centre derivative kernels (pass two's `launches`). Each row is its scopes' totals. The fit holds the `transform` that makes its partner T^w = Cᵀ B C. The "rest" row is the pass's time no scope covers: κ and the densities' gemms.

| Row | `cold` calls | `cold` s | `step` calls | `step` s | `coupled` calls | `coupled` s |
|---|---|---|---|---|---|---|
| The Γ build |  | 0.371 |  | 0.370 |  | 0.364 |
|   of it, the adjoint's RDMs | 3 | 0.020 | 3 | 0.020 | 3 | 0.020 |
|   of it, its J/K: broadcast | 3 | 0.000 | 3 | 0.000 | 3 | 0.000 |
|   of it, its J/K: contract | 3 | 0.005 | 3 | 0.005 | 3 | 0.005 |
|   of it, its J/K: reduce | 3 | 0.000 | 3 | 0.000 | 3 | 0.000 |
|   of it, the Fock, F + F_L | 3 | 0.001 | 3 | 0.001 | 3 | 0.001 |
|   of it, the store's assembly | 3 | 0.188 | 3 | 0.189 | 3 | 0.183 |
|   of it, the Coulomb vectors | 3 | 0.014 | 3 | 0.014 | 3 | 0.014 |
|   of it, pass two's rows of the store up | 5 | 0.135 | 5 | 0.134 | 5 | 0.134 |
|   of it, pass two's Γ gemms | 5 | 0.007 | 5 | 0.007 | 5 | 0.007 |
| The fit |  | 0.232 |  | 0.229 |  | 0.227 |
|   of it, the partner T^w = Cᵀ B C's transform | 1 | 0.038 | 1 | 0.037 | 1 | 0.037 |
|   of it, the fit's own scope (`upload`, `trsm`, `product`, `download`) | 1 | 0.194 | 1 | 0.192 | 1 | 0.190 |
| The three-centre derivative kernels | 5 | 1.143 | 5 | 1.146 | 5 | 1.136 |
| rest: pass, no scope (κ, the densities' gemms) | 1 | 0.019 | 1 | 0.019 | 1 | 0.019 |
| **The pass** | 1 | **1.766** | 1 | **1.764** | 1 | **1.745** |

Acceptance (`ledger.py table`'s check):

- `cold`: the named rows sum to the steps' runs within 0.021 s (the rest rows), against 1.0 s: pass
- `step`: the named rows sum to the steps' runs within 0.035 s (the rest rows), against 1.0 s: pass
- `coupled`: the named rows sum to the steps' runs within 0.020 s (the rest rows), against 1.0 s: pass
- `cold`: the derivative pass's three rows sum to its 1.766 s within 0.019 s (its rest row), against 1.0 s: pass
- `step`: the derivative pass's three rows sum to its 1.764 s within 0.019 s (its rest row), against 1.0 s: pass
- `coupled`: the derivative pass's three rows sum to its 1.745 s within 0.019 s (its rest row), against 1.0 s: pass
- `step`'s QD energies [-386.9621125525372, -386.7967763591976] against `cold`'s [-386.9621125527893, -386.7967763592577]: max |ΔE| 2.52e-10 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- `step`'s gradients, both states, against `cold`'s: max |Δg| 1.66e-07 hartree/bohr against 1e-06: pass
- `step`'s coupling against `cold`'s, its sign aligned (flipped): largest |Δ| 7.53e-08 of `cold`'s largest component, 3.2777e-01, against 1e-06: pass
- `coupled`'s QD energies [-386.9621125525385, -386.7967763591979] against `cold`'s [-386.9621125527893, -386.7967763592577]: max |ΔE| 2.51e-10 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- `coupled`'s gradients, both states, against `cold`'s: max |Δg| 2.86e-07 hartree/bohr against 1e-06: pass
- `coupled`'s coupling against `cold`'s, its sign aligned (flipped): largest |Δ| 4.42e-07 of `cold`'s largest component, 3.2777e-01, against 1e-06: pass

#### The x86 host's `cold` (#5410)

`cold` again on one NVIDIA H100 PCIe (x86), the release binary at 5097e8f39 (#4986's commit), one run under the card's lock (`baseline_5410.json`), beside the GH200's `cold` above. A row's mark says what its seconds are: device (synced under `sync_stages`), pinned copy (a wait on a host-device copy), host loop, or mixed (opened below, or in walks.md). The x86 step is the GH200's step row scaled by that row's `cold` ratio (rows under 0.05 s in the GH200's `cold` by the runs' ratio, 1.398), so it is projected, **(p)**.

| Stage | Mark | `cold` GH200 s | `cold` x86 s | x86 / GH200 | `step` GH200 s | `step` x86 s (p) |
|---|---|---|---|---|---|---|
| The SCF and B's build (overlap to scf, seven steps) | device | 0.252 | 0.523 | 2.08 | 0.248 | 0.515 |
| The CASSCF | device | 0.722 | 1.083 | 1.50 | 0.563 | 0.844 |
| H̃'s point: h, B over every pair, F, the Hessian | device | 0.070 | 0.144 | 2.05 | 0.068 | 0.139 |
| rest: QD forward, H_eff | host loop | 0.000 | 0.000 | 1.40 | 0.000 | 0.000 |
| The forward builders: the shared arrays, the rest | device | 0.035 | 0.100 | 1.40 | 0.036 | 0.050 |
| Each root's `rdm3` | device | 0.024 | 0.018 | 1.40 | 0.023 | 0.032 |
| The pair's `trans_rdm3` | device | 0.014 | 0.009 | 1.40 | 0.014 | 0.020 |
| E[W]'s walk forward | device | 0.252 | 0.558 | 2.21 | 0.251 | 0.556 |
| The class walks backwards | mixed | 1.070 | 1.877 | 1.75 | 1.052 | 1.845 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | device | 0.017 | 0.022 | 1.40 | 0.017 | 0.024 |
| The builders backwards | device | 0.185 | 0.276 | 1.49 | 0.178 | 0.265 |
| The RDM adjoints: `rdm3_adjoint` | device | 0.060 | 0.085 | 1.42 | 0.059 | 0.084 |
| E[W] backwards' zero of its outputs: h̄, ȳ, the bars and Λ's host rows | host loop | 0.000 | 0.000 | 1.40 | 0.000 | 0.000 |
| E[W] backwards' held forward arrays | host loop | 0.000 | 0.000 | 1.40 | 0.000 | 0.000 |
| E[W] backwards' walk targets | host loop | 0.000 | 0.000 | 1.40 | 0.000 | 0.000 |
| rest: E[W] backwards | host loop | 0.017 | 0.084 | 1.40 | 0.016 | 0.022 |
| The state's orbital source, z^c and Φ, right-hand side | device | 0.489 | 0.938 | 1.92 | 0.473 | 0.908 |
| The Lagrangian's Z-vector | device | 1.438 | 1.742 | 1.21 | 0.565 | 0.685 |
|   of it, the probe column (columns' share, no scope) | device | 0.352 | 0.426 | 1.21 | 0.000 | 0.000 |
| The Lagrangian's symmetry gate | device | 0.267 | 0.433 | 1.62 | 0.000 | 0.000 |
| h_PQ's orbital source, z^c and Φ, right-hand side | device | 0.266 | 0.503 | 1.89 | 0.256 | 0.484 |
| h_PQ's Z-vector | device | 0.557 | 0.659 | 1.18 | 0.303 | 0.359 |
|   of it, the probe column (columns' share, no scope) | device | 0.000 | 0.000 | 1.40 | 0.000 | 0.000 |
| h_PQ's symmetry gate | device | 0.000 | 0.000 | 1.40 | 0.000 | 0.000 |
| rest: h_PQ lagrangian | host loop | 0.000 | 0.000 | 1.40 | 0.000 | 0.000 |
| D^PT2's second forward walk of the diagonal pairs' kets | device | 0.143 | 0.167 | 1.17 | 0.145 | 0.169 |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | device | 0.003 | 0.004 | 1.40 | 0.003 | 0.004 |
| rest: lagrangian | host loop | 0.001 | 0.001 | 1.40 | 0.015 | 0.021 |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | host loop | 0.003 | 0.007 | 1.40 | 0.004 | 0.006 |
| The derivative passes' prelude: J/K at the point | device | 0.021 | 0.034 | 1.40 | 0.021 | 0.029 |
| The derivative pass, an adjoint each | mixed | 1.766 | 1.228 | 0.70 | 1.764 | 1.226 |
|   of it, the adjoint's RDMs | device | 0.020 | 0.023 | 1.40 | 0.020 | 0.028 |
|   of it, its J/K: broadcast | device | 0.000 | 0.000 | 1.40 | 0.000 | 0.000 |
|   of it, its J/K: contract | device | 0.005 | 0.007 | 1.40 | 0.005 | 0.007 |
|   of it, its J/K: reduce | device | 0.000 | 0.000 | 1.40 | 0.000 | 0.000 |
|   of it, the Fock, F + F_L | host loop | 0.001 | 0.001 | 1.40 | 0.001 | 0.001 |
|   of it, the store's assembly | host loop | 0.188 | 0.315 | 1.68 | 0.189 | 0.317 |
|   of it, the Coulomb vectors | device | 0.014 | 0.018 | 1.40 | 0.014 | 0.020 |
|   of it, pass two's rows of the store up | pinned copy | 0.135 | 0.233 | 1.73 | 0.134 | 0.231 |
|   of it, pass two's Γ gemms | device | 0.007 | 0.011 | 1.40 | 0.007 | 0.010 |
|   of it, the partner T^w = Cᵀ B C's transform | device | 0.038 | 0.073 | 1.40 | 0.037 | 0.052 |
|   of it, the fit's own scope (`upload`, `trsm`, `product`, `download`) | pinned copy | 0.194 | 0.287 | 1.48 | 0.192 | 0.284 |
|   The three-centre derivative kernels | device | 1.143 | 0.234 | 0.20 | 1.146 | 0.235 |
|   rest: pass, no scope (κ, the densities' gemms) | device | 0.019 | 0.025 | 1.40 | 0.019 | 0.027 |
| rest: df_gradient | host loop | 0.000 | 0.000 | 1.40 | 0.000 | 0.000 |
| densities | device | 0.000 | 0.000 | 1.40 | 0.000 | 0.000 |
| The one-electron gradient, host | host loop | 0.127 | 0.354 | 2.78 | 0.140 | 0.390 |
| The host sum: `gradient`'s metric terms | host loop | 0.027 | 0.059 | 1.40 | 0.026 | 0.036 |
| rest: gradient | host loop | 0.000 | 0.000 | 1.40 | 0.000 | 0.000 |
| The host sum: `nac`'s one-electron terms | host loop | 0.048 | 0.101 | 1.40 | 0.047 | 0.066 |
| rest: nac | host loop | 0.000 | 0.000 | 1.40 | 0.000 | 0.000 |
| **The steps' runs, summed** | | **7.873** | **11.010** | 1.40 | **6.288** | **8.779** |
| **`execute`, the run's wall time** | | **7.842** | **10.921** | 1.39 | **6.770** | **9.261** |

The host side of `cold`, the rows marked host loop or pinned copy (the stage rows, the pass's rows above and walks.md's rows inside the class walks backwards): host loops 0.510 s on the GH200 and 1.033 s on x86, pinned copies 0.364 s and 0.586 s, together 0.874 s and 1.619 s.

The step on x86 (p): 8.779 s of runs, and 9.261 s of wall time with its writes (the GH200's 0.512 s) and the GH200's -0.030 s of `execute` outside its runs and writes, against the target's 120 s: -110.739 s (p).

Acceptance (the x86 column's check):

- x86 `cold`: the named rows sum to the steps' runs within 0.092 s (the rest rows), against 1.0 s: pass
- x86 `cold`'s QD energies [-386.9621125527886, -386.7967763592568] against the GH200's [-386.9621125527893, -386.7967763592577]: max |ΔE| 9.09e-13 hartree against 1e-09: pass
- x86 `cold`'s QD energies against #5936's GH200 `cold`'s [-386.9621125527892, -386.79677635925884]: max |ΔE| 2.05e-12 hartree against 1e-09: pass
- x86 `cold`'s gradients, both states, against #5936's GH200 `cold`'s (`baseline_5936.json`): max |Δg| 3.29e-12 hartree/bohr against 1e-08: pass
- x86 `cold`'s coupling against #5936's GH200 `cold`'s, its sign aligned (same): largest |Δ| 3.34e-11 of the GH200's largest component, 3.2777e-01, against 1e-08: pass

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT

| Stage | #4981 s (run 0 + run 1) | `cold` calls | `cold` s | `step` calls | `step` s | `coupled` calls | `coupled` s |
|---|---|---|---|---|---|---|---|
| The SCF and B's build (overlap to scf, seven steps) | 4.841 | 1 | 1.735 | 1 | 1.741 | 1 | 1.741 |
| The CASSCF | 35.020 | 1 | 12.662 | 1 | 9.705 | 1 | 9.784 |
| H̃'s point: h, B over every pair, F, the Hessian | 6.498 | 1 | 2.270 | 1 | 2.253 | 1 | 2.252 |
| rest: QD forward, H_eff | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| The forward builders: the shared arrays, the rest | 2.286 | 1 | 0.583 | 1 | 0.573 | 1 | 0.574 |
| Each root's `rdm3` | 0.677 | 1 | 0.321 | 1 | 0.322 | 1 | 0.322 |
| The pair's `trans_rdm3` | 0.224 | 1 | 0.109 | 1 | 0.109 | 1 | 0.109 |
| E[W]'s walk forward | 16.648 | 1 | 3.680 | 1 | 3.678 | 1 | 3.669 |
| The class walks backwards | 82.263 | 2 | 29.721 | 2 | 29.310 | 2 | 29.373 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 0.548 | 2 | 0.525 | 2 | 0.525 | 2 | 0.524 |
| The builders backwards | 3.943 | 3 | 3.102 | 3 | 3.025 | 3 | 3.049 |
| The RDM adjoints: `rdm3_adjoint` | 1.772 | 3 | 1.809 | 3 | 1.812 | 3 | 1.810 |
| rest: E[W] backwards | 1.266 | 2 | 0.301 | 2 | 0.286 | 2 | 0.286 |
| The state's orbital source, z^c and Φ, right-hand side | 17.805 | 10 | 8.275 | 10 | 8.190 | 10 | 8.184 |
| The Lagrangian's Z-vector | 48.263 | 2 | 24.151 | 2 | 9.577 | 2 | 15.386 |
|   of it, the probe column (columns' share, no scope) | 15.322 | 20 | 4.557 | | | 20 | 3.108 |
| The Lagrangian's symmetry gate | 6.909 | 2 | 5.685 | 2 | 0.000 | 2 | 0.000 |
| h_PQ's orbital source, z^c and Φ, right-hand side | 9.557 | 5 | 4.551 | 5 | 4.504 | 5 | 4.527 |
| h_PQ's Z-vector | 25.091 | 1 | 10.547 | 1 | 5.334 | 1 | 6.374 |
|   of it, the probe column (columns' share, no scope) | 7.273 | | | | | | |
| h_PQ's symmetry gate | 3.908 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| rest: h_PQ lagrangian | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| D^PT2's second forward walk of the diagonal pairs' kets | 0.803 | 1 | 0.506 | 1 | 0.507 | 1 | 0.499 |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 26.214 | 2 | 0.048 | 2 | 0.048 | 2 | 0.048 |
| rest: lagrangian | 0.007 | 1 | 0.002 | 1 | 0.264 | 1 | 0.002 |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 0.014 | 1 | 0.005 | 1 | 0.006 | 1 | 0.005 |
| The derivative passes' prelude: J/K at the point | 1.017 | 1 | 0.439 | 1 | 0.444 | 1 | 0.444 |
| The derivative pass, an adjoint each | 37.223 | 1 | 14.436 | 1 | 14.427 | 1 | 14.466 |
| rest: df_gradient | 0.004 | 1 | 0.001 | 1 | 0.001 | 1 | 0.001 |
| densities | 0.002 | 1 | 0.001 | 1 | 0.001 | 1 | 0.001 |
| The one-electron gradient, host | 4.140 | 1 | 1.378 | 1 | 1.322 | 1 | 1.475 |
| The host sum: `gradient`'s metric terms | 0.072 | 2 | 0.163 | 2 | 0.168 | 2 | 0.180 |
| rest: gradient | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| The host sum: `nac`'s one-electron terms | 0.583 | 1 | 0.300 | 1 | 0.303 | 1 | 0.322 |
| rest: nac | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| **The steps' runs, summed** | **337.598** | | **127.307** | | **98.435** | | **105.406** |
| The steps' writes (`write`, outside their runs) | | | 0.012 | | 9.405 | | 0.012 |
| **`execute`, the run's wall time** | | | **127.122** | | **107.634** | | **105.201** |

What each port took off, stage by stage: #4981's two runs against the step, and beside them #4860's projection (`experimental/zvector_solves/README.md`, "The projected step"): its saving from milestone 90's ledger (#4809's run, 345.58 s) to the step after milestone 91's levers. **(p)** is projected.

| Stage | #4981 s | The step s | Saving s | #4809 s | Projected s (p) | Projected saving s (p) | The step against the projection s | Ports |
|---|---|---|---|---|---|---|---|---|
| The SCF and B's build | 4.841 | 1.741 | +3.100 | 4.98 | 2.42 | +2.56 | -0.679 | #4845, one run |
| The CASSCF | 35.020 | 9.705 | +25.315 | 35.32 | 13.12 | +22.20 | -3.415 | #4845; #4967's extrapolated start |
| H̃'s point | 6.498 | 2.253 | +4.245 | 6.52 | 3.26 | +3.26 | -1.007 | #4845 |
| The forward builders and the RDMs | 3.187 | 1.004 | +2.183 | 3.24 | 1.62 | +1.62 | -0.616 | #4845 |
| E[W]'s walk forward | 16.648 | 3.678 | +12.970 | 16.86 | 8.22 | +8.64 | -4.542 | #4845 |
| The class walks backwards | 82.263 | 29.310 | +52.953 | 81.25 | 71.87 | +9.38 | -42.560 | #4845's one run, three seeds in two walks; #5068 |
| The builders and RDM adjoints backwards, the rest of E[W] backwards | 7.529 | 5.647 | +1.882 | 7.54 | 7.54 | +0.00 | -1.893 |  |
| The right-hand sides (orbital sources, z^c and Φ) | 27.362 | 12.694 | +14.668 | 27.62 | 27.62 | +0.00 | -14.926 |  |
| The Z-vectors | 99.568 | 14.960 | +84.608 | 98.00 | 34.76 | +63.24 | -19.800 | #4842 one probe, #4843 the fold, #4969's 1e-6, #4966 and #4983's carried ρ and λ |
| The symmetry gates | 10.817 | 0.000 | +10.817 | 10.73 | 0.00 | +10.73 | +0.000 | #4855's `symmetry_gate = false` with #4969's 1e-6 |
| D^PT2's second walk of the diagonal kets | 0.803 | 0.507 | +0.296 | 0.78 | 0.78 | +0.00 | -0.273 |  |
| The derivative passes' prelude | 1.017 | 0.444 | +0.573 | 1.02 | 0.51 | +0.51 | -0.066 | #4845 |
| The derivative pass | 37.223 | 14.427 | +22.796 | 39.27 | 13.42 | +25.85 | +1.007 | #4846 and #4984, one k-adjoint pass |
| The one-electron gradient, host | 4.140 | 1.322 | +2.818 | 5.69 | 3.85 | +1.84 | -2.528 | #4845's one sweep |
| The host sums | 0.655 | 0.471 | +0.184 | 6.75 | 5.55 | +1.20 | -5.079 | #4892 |
| The rest rows | 0.027 | 0.272 | -0.245 | 0.03 | 0.03 | +0.00 | +0.242 |  |
| **The step** | **337.598** | **98.435** | **+239.163** | **345.60** | **194.57** | **+151.03** | **-96.135** | |

The step: 98.435 s of its steps' runs, 107.634 s of wall time (`execute`, which holds its writes, 9.405 s), against the target's 120 s: -12.366 s.

What is left, by stage, largest first (the step's seconds), and the open issue, if any, that touches each:

| Stage | The step s | Share of its runs | Open issue |
|---|---|---|---|
| The class walks backwards | 29.310 | 29.8 % | #4661 (its fetches and drains on a side stream, at most walks.md's bound); the seven classes' own reverse, the rest, no open issue |
| The Z-vectors | 14.960 | 15.2 % | #4878 (milestone 92's uniform QD Lagrangian at equal weights, no ζ) reshapes the QD solves; no issue times them |
| The derivative pass | 14.427 | 14.7 % | #4663 (`transform_derivative` over the caller's B, its own fit dropped) reaches the fit's rows |
| The right-hand sides (orbital sources, z^c and Φ) | 12.694 | 12.9 % | none |
| The CASSCF | 9.705 | 9.9 % | none |
| The builders and RDM adjoints backwards, the rest of E[W] backwards | 5.647 | 5.7 % | none |
| E[W]'s walk forward | 3.678 | 3.7 % | none |
| H̃'s point | 2.253 | 2.3 % | none |
| The SCF and B's build | 1.741 | 1.8 % | none |
| The one-electron gradient, host | 1.322 | 1.3 % | none |
| The forward builders and the RDMs | 1.004 | 1.0 % | none |
| D^PT2's second walk of the diagonal kets | 0.507 | 0.5 % | none |
| The host sums | 0.471 | 0.5 % | none |
| The derivative passes' prelude | 0.444 | 0.5 % | none |
| The rest rows | 0.272 | 0.3 % | none |
| The symmetry gates | 0.000 | 0.0 % | none |
| The step's writes (`[nevpt2_response] write = true`, the next step's start; outside the runs, inside `execute`) | 9.405 | | none |

The step's runs are 98.435 s against `cold`'s 127.307 s and `coupled`'s 105.406 s (`execute` 107.634, 127.122 and 105.201 s, the step's holding its writes): the block solve with the carried start is the faster, so it is the carried step's config.

The derivative pass, `df_gradient › pass`, one pass over every adjoint since #4984 (each state's and h_PQ's), split into its Γ build, its fit and its three-centre derivative kernels (pass two's `launches`). Each row is its scopes' totals. The fit holds the `transform` that makes its partner T^w = Cᵀ B C. The "rest" row is the pass's time no scope covers: κ and the densities' gemms.

| Row | `cold` calls | `cold` s | `step` calls | `step` s | `coupled` calls | `coupled` s |
|---|---|---|---|---|---|---|
| The Γ build |  | 6.326 |  | 6.317 |  | 6.341 |
|   of it, the adjoint's RDMs | 3 | 0.329 | 3 | 0.329 | 3 | 0.329 |
|   of it, its J/K: broadcast | 3 | 0.000 | 3 | 0.000 | 3 | 0.000 |
|   of it, its J/K: contract | 3 | 0.117 | 3 | 0.117 | 3 | 0.116 |
|   of it, its J/K: reduce | 3 | 0.000 | 3 | 0.000 | 3 | 0.000 |
|   of it, the Fock, F + F_L | 3 | 0.004 | 3 | 0.004 | 3 | 0.004 |
|   of it, the store's assembly | 3 | 2.854 | 3 | 2.833 | 3 | 2.848 |
|   of it, the Coulomb vectors | 3 | 0.127 | 3 | 0.126 | 3 | 0.125 |
|   of it, pass two's rows of the store up | 61 | 2.694 | 61 | 2.706 | 61 | 2.718 |
|   of it, pass two's Γ gemms | 61 | 0.202 | 61 | 0.202 | 61 | 0.202 |
| The fit |  | 5.159 |  | 5.154 |  | 5.154 |
|   of it, the partner T^w = Cᵀ B C's transform | 1 | 1.101 | 1 | 1.107 | 1 | 1.096 |
|   of it, the fit's own scope (`upload`, `trsm`, `product`, `download`) | 1 | 4.058 | 1 | 4.048 | 1 | 4.058 |
| The three-centre derivative kernels | 61 | 2.807 | 61 | 2.812 | 61 | 2.829 |
| rest: pass, no scope (κ, the densities' gemms) | 1 | 0.143 | 1 | 0.143 | 1 | 0.142 |
| **The pass** | 1 | **14.436** | 1 | **14.427** | 1 | **14.466** |

Acceptance (`ledger.py table`'s check):

- `cold`: the named rows sum to the steps' runs within 0.309 s (the rest rows), against 1.0 s: pass
- `step`: the named rows sum to the steps' runs within 0.556 s (the rest rows), against 1.0 s: pass
- `coupled`: the named rows sum to the steps' runs within 0.294 s (the rest rows), against 1.0 s: pass
- `cold`: the derivative pass's three rows sum to its 14.436 s within 0.143 s (its rest row), against 1.0 s: pass
- `step`: the derivative pass's three rows sum to its 14.427 s within 0.143 s (its rest row), against 1.0 s: pass
- `coupled`: the derivative pass's three rows sum to its 14.466 s within 0.142 s (its rest row), against 1.0 s: pass
- `step`'s QD energies [-987.6063147944519, -987.53433261982] against `cold`'s [-987.6063147943172, -987.5343326201798]: max |ΔE| 3.60e-10 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- `step`'s gradients, both states, against `cold`'s: max |Δg| 2.67e-08 hartree/bohr against 1e-06: pass
- `step`'s coupling against `cold`'s, its sign aligned (same): largest |Δ| 7.55e-08 of `cold`'s largest component, 3.8371e-01, against 1e-06: pass
- `coupled`'s QD energies [-987.6063147944536, -987.5343326198232] against `cold`'s [-987.6063147943172, -987.5343326201798]: max |ΔE| 3.57e-10 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- `coupled`'s gradients, both states, against `cold`'s: max |Δg| 8.63e-08 hartree/bohr against 1e-06: pass
- `coupled`'s coupling against `cold`'s, its sign aligned (flipped): largest |Δ| 7.93e-08 of `cold`'s largest component, 3.8371e-01, against 1e-06: pass

#### The x86 host's `cold` (#5410)

`cold` again on one NVIDIA H100 PCIe (x86), the release binary at 5097e8f39 + scopes_5410.patch (#4986's commit), one run under the card's lock (`baseline_5410.json`), beside the GH200's `cold` above. scopes_5410.patch adds trace scopes alone (no arithmetic) over E[W] backwards' host work before its walk: its rows (`E[W] backwards' …`) are 0 in the GH200's column, whose rest row holds their time, so each of them and the rest row is projected from the GH200's rest row at its share of the x86's. A row's mark says what its seconds are: device (synced under `sync_stages`), pinned copy (a wait on a host-device copy), host loop, or mixed (opened below, or in walks.md). The x86 step is the GH200's step row scaled by that row's `cold` ratio (rows under 0.05 s in the GH200's `cold` by the runs' ratio, 2.032), so it is projected, **(p)**.

| Stage | Mark | `cold` GH200 s | `cold` x86 s | x86 / GH200 | `step` GH200 s | `step` x86 s (p) |
|---|---|---|---|---|---|---|
| The SCF and B's build (overlap to scf, seven steps) | device | 1.735 | 2.766 | 1.59 | 1.741 | 2.775 |
| The CASSCF | device | 12.662 | 22.325 | 1.76 | 9.705 | 17.112 |
| H̃'s point: h, B over every pair, F, the Hessian | device | 2.270 | 4.104 | 1.81 | 2.253 | 4.074 |
| rest: QD forward, H_eff | host loop | 0.000 | 0.000 | 2.03 | 0.000 | 0.000 |
| The forward builders: the shared arrays, the rest | device | 0.583 | 1.597 | 2.74 | 0.573 | 1.570 |
| Each root's `rdm3` | device | 0.321 | 0.504 | 1.57 | 0.322 | 0.505 |
| The pair's `trans_rdm3` | device | 0.109 | 0.149 | 1.37 | 0.109 | 0.149 |
| E[W]'s walk forward | device | 3.680 | 7.631 | 2.07 | 3.678 | 7.627 |
| The class walks backwards | mixed | 29.721 | 59.064 | 1.99 | 29.310 | 58.247 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | device | 0.525 | 0.691 | 1.32 | 0.525 | 0.691 |
| The builders backwards | device | 3.102 | 5.574 | 1.80 | 3.025 | 5.435 |
| The RDM adjoints: `rdm3_adjoint` | device | 1.809 | 2.644 | 1.46 | 1.812 | 2.649 |
| E[W] backwards' zero of its outputs: h̄, ȳ, the bars and Λ's host rows | host loop | 0.000 | 1.473 | 4.89 | 0.000 | 1.399 |
| E[W] backwards' held forward arrays | host loop | 0.000 | 0.000 | 0.00 | 0.000 | 0.000 |
| E[W] backwards' walk targets | host loop | 0.000 | 0.000 | 0.00 | 0.000 | 0.000 |
| rest: E[W] backwards | host loop | 0.301 | 0.001 | 0.00 | 0.286 | 0.001 |
| The state's orbital source, z^c and Φ, right-hand side | device | 8.275 | 31.204 | 3.77 | 8.190 | 30.884 |
| The Lagrangian's Z-vector | device | 24.151 | 47.166 | 1.95 | 9.577 | 18.703 |
|   of it, the probe column (columns' share, no scope) | device | 4.557 | 8.899 | 1.95 | 0.000 | 0.000 |
| The Lagrangian's symmetry gate | device | 5.685 | 9.982 | 1.76 | 0.000 | 0.000 |
| h_PQ's orbital source, z^c and Φ, right-hand side | device | 4.551 | 10.866 | 2.39 | 4.504 | 10.754 |
| h_PQ's Z-vector | device | 10.547 | 20.136 | 1.91 | 5.334 | 10.183 |
|   of it, the probe column (columns' share, no scope) | device | 0.000 | 0.000 | 2.03 | 0.000 | 0.000 |
| h_PQ's symmetry gate | device | 0.000 | 0.000 | 2.03 | 0.000 | 0.000 |
| rest: h_PQ lagrangian | host loop | 0.000 | 0.000 | 2.03 | 0.000 | 0.000 |
| D^PT2's second forward walk of the diagonal pairs' kets | device | 0.506 | 0.692 | 1.37 | 0.507 | 0.693 |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | device | 0.048 | 0.062 | 2.03 | 0.048 | 0.098 |
| rest: lagrangian | host loop | 0.002 | 0.003 | 2.03 | 0.264 | 0.536 |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | host loop | 0.005 | 0.009 | 2.03 | 0.006 | 0.012 |
| The derivative passes' prelude: J/K at the point | device | 0.439 | 0.745 | 1.70 | 0.444 | 0.753 |
| The derivative pass, an adjoint each | mixed | 14.436 | 23.490 | 1.63 | 14.427 | 23.476 |
|   of it, the adjoint's RDMs | device | 0.329 | 0.386 | 1.17 | 0.329 | 0.386 |
|   of it, its J/K: broadcast | device | 0.000 | 0.000 | 2.03 | 0.000 | 0.000 |
|   of it, its J/K: contract | device | 0.117 | 0.153 | 1.31 | 0.117 | 0.153 |
|   of it, its J/K: reduce | device | 0.000 | 0.000 | 2.03 | 0.000 | 0.000 |
|   of it, the Fock, F + F_L | host loop | 0.004 | 0.006 | 2.03 | 0.004 | 0.008 |
|   of it, the store's assembly | host loop | 2.854 | 5.622 | 1.97 | 2.833 | 5.581 |
|   of it, the Coulomb vectors | device | 0.127 | 0.199 | 1.57 | 0.126 | 0.197 |
|   of it, pass two's rows of the store up | pinned copy | 2.694 | 5.632 | 2.09 | 2.706 | 5.657 |
|   of it, pass two's Γ gemms | device | 0.202 | 0.297 | 1.47 | 0.202 | 0.297 |
|   of it, the partner T^w = Cᵀ B C's transform | device | 1.101 | 2.171 | 1.97 | 1.107 | 2.183 |
|   of it, the fit's own scope (`upload`, `trsm`, `product`, `download`) | pinned copy | 4.058 | 6.142 | 1.51 | 4.048 | 6.127 |
|   The three-centre derivative kernels | device | 2.807 | 2.632 | 0.94 | 2.812 | 2.637 |
|   rest: pass, no scope (κ, the densities' gemms) | device | 0.143 | 0.248 | 1.73 | 0.143 | 0.248 |
| rest: df_gradient | host loop | 0.001 | 0.002 | 2.03 | 0.001 | 0.002 |
| densities | device | 0.001 | 0.002 | 2.03 | 0.001 | 0.002 |
| The one-electron gradient, host | host loop | 1.378 | 4.658 | 3.38 | 1.322 | 4.469 |
| The host sum: `gradient`'s metric terms | host loop | 0.163 | 0.392 | 2.40 | 0.168 | 0.404 |
| rest: gradient | host loop | 0.000 | 0.000 | 2.03 | 0.000 | 0.000 |
| The host sum: `nac`'s one-electron terms | host loop | 0.300 | 0.702 | 2.34 | 0.303 | 0.709 |
| rest: nac | host loop | 0.000 | 0.000 | 2.03 | 0.000 | 0.000 |
| **The steps' runs, summed** | | **127.307** | **258.636** | 2.03 | **98.435** | **203.914** |
| **`execute`, the run's wall time** | | **127.122** | **258.198** | 2.03 | **107.634** | **216.349** |

The host side of `cold`, the rows marked host loop or pinned copy (the stage rows, the pass's rows above and walks.md's rows inside the class walks backwards): host loops 16.838 s on the GH200 and 32.714 s on x86, pinned copies 12.812 s and 24.526 s, together 29.650 s and 57.240 s.

The step on x86 (p): 203.914 s of runs, and 216.349 s of wall time with its writes (12.641 s, #5411's on this card at 391cff945, for the GH200's 9.405 s) and the GH200's -0.206 s of `execute` outside its runs and writes, against the target's 120 s: +96.349 s (p).

Acceptance (the x86 column's check):

- x86 `cold`: the named rows sum to the steps' runs within 0.015 s (the rest rows), against 1.0 s: pass
- x86 `cold`'s QD energies [-987.6063147943211, -987.5343326201819] against the GH200's [-987.6063147943172, -987.5343326201798]: max |ΔE| 3.87e-12 hartree against 1e-09: pass
- x86 `cold`'s QD energies against #5936's GH200 `cold`'s [-987.6063147943127, -987.5343326201763]: max |ΔE| 8.41e-12 hartree against 1e-09: pass
- x86 `cold`'s gradients, both states, against #5936's GH200 `cold`'s (`baseline_5936.json`): max |Δg| 3.55e-12 hartree/bohr against 1e-08: pass
- x86 `cold`'s coupling against #5936's GH200 `cold`'s, its sign aligned (same): largest |Δ| 7.11e-11 of the GH200's largest component, 3.8371e-01, against 1e-08: pass
