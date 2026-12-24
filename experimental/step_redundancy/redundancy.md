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
like-for-like reference. Each system closes on #6010's x86 column: the
path again at one commit on one H100 PCIe 80GB behind an x86 host
(`baseline_6010.json`), its `cold` and `step` a mark a row, each row's
seconds and its seconds blocked in a sync. With no runs in `runs/`,
`table` keeps a system's section as the page holds it and writes the x86
column beside it.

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

#### The x86 host's step, measured (#6010)

The path again on one NVIDIA H100 PCIe (x86), the release binary at 5f4ac8b14 + scopes_5410.patch (trace scopes alone, no arithmetic, over E[W] backwards' host work before its walk, whose rows the GH200's run holds in its rest row: 0 in its columns), one run each of `earlier`, `previous`, `step` and `cold` under the card's lock with no build or other job on the box (`baseline_6010.json`), beside the GH200's `cold` and `step` above (#4986, at 5097e8f39). The host: Intel(R) Xeon(R) Platinum 8480+, 26 cores, 221 GiB, 1 NUMA node; the card on PCIe Gen5 x16, 32.0 GT/s a lane (its max; sysfs read 32.0 GT/s PCIe x16 when the baseline was written). A row's mark says what its seconds are: device (synced under `sync_stages`), pinned copy (a wait on a host-device copy), host loop, or mixed (opened below, or in walks.md). Waits are the row's own seconds blocked in a sync (`blocked` in `timing.json`); a step with no scope (the SCF's, `densities`, the one-electron gradient) records none. The ratio is printed for rows the GH200's step spends 0.05 s or more on. Neither #5977 (`[nevpt2_response] write_lambda`: the step still writes Λ's two files, in its writes row) nor #6009 (the CI response's two host maps in memory order, inside the Z-vector rows) had merged at this commit.

| Stage | Mark | `cold` GH200 s | `cold` x86 s | `cold` x86 waits s | `step` GH200 s | `step` x86 s | `step` x86 waits s | `step` x86 / GH200 |
|---|---|---|---|---|---|---|---|---|
| The SCF and B's build (overlap to scf, seven steps) | device | 0.252 | 0.371 | 0.046 | 0.248 | 0.454 | 0.045 | 1.83 |
| The CASSCF | device | 0.722 | 0.914 | 0.563 | 0.563 | 0.819 | 0.374 | 1.45 |
| H̃'s point: h, B over every pair, F, the Hessian | device | 0.070 | 0.131 | 0.054 | 0.068 | 0.160 | 0.053 | 2.35 |
| rest: QD forward, H_eff | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| The forward builders: the shared arrays, the rest | device | 0.035 | 0.093 | 0.010 | 0.036 | 0.104 | 0.009 |  |
| Each root's `rdm3` | device | 0.024 | 0.018 | 0.010 | 0.023 | 0.018 | 0.003 |  |
| The pair's `trans_rdm3` | device | 0.014 | 0.007 | 0.002 | 0.014 | 0.007 | 0.001 |  |
| E[W]'s walk forward | device | 0.252 | 0.381 | 0.037 | 0.251 | 0.548 | 0.033 | 2.18 |
| The class walks backwards | mixed | 1.070 | 1.864 | 0.244 | 1.052 | 2.001 | 0.240 | 1.90 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | device | 0.017 | 0.023 | 0.019 | 0.017 | 0.023 | 0.020 |  |
| The builders backwards | device | 0.185 | 0.298 | 0.027 | 0.178 | 0.306 | 0.027 | 1.72 |
| The RDM adjoints: `rdm3_adjoint` | device | 0.060 | 0.085 | 0.081 | 0.059 | 0.086 | 0.082 | 1.46 |
| E[W] backwards' zero of its outputs: h̄, ȳ, the bars and Λ's host rows | host loop | 0.000 | 0.075 | 0.000 | 0.000 | 0.079 | 0.000 |  |
| E[W] backwards' held forward arrays | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| E[W] backwards' walk targets | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| rest: E[W] backwards | host loop | 0.017 | 0.000 | 0.000 | 0.016 | 0.000 | 0.000 |  |
| The state's orbital source, z^c and Φ, right-hand side | device | 0.489 | 0.923 | 0.109 | 0.473 | 0.963 | 0.110 | 2.04 |
| The Lagrangian's Z-vector | device | 1.438 | 1.791 | 0.854 | 0.565 | 0.708 | 0.320 | 1.25 |
|   of it, the probe column (columns' share, no scope) | device | 0.352 | 0.438 | 0.209 | 0.000 | 0.000 | 0.000 |  |
| The Lagrangian's symmetry gate | device | 0.267 | 0.460 | 0.303 | 0.000 | 0.000 | 0.000 |  |
| h_PQ's orbital source, z^c and Φ, right-hand side | device | 0.266 | 0.478 | 0.080 | 0.256 | 0.505 | 0.080 | 1.97 |
| h_PQ's Z-vector | device | 0.557 | 0.675 | 0.336 | 0.303 | 0.384 | 0.159 | 1.27 |
|   of it, the probe column (columns' share, no scope) | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| h_PQ's symmetry gate | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| rest: h_PQ lagrangian | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| D^PT2's second forward walk of the diagonal pairs' kets | device | 0.143 | 0.179 | 0.010 | 0.145 | 0.198 | 0.008 | 1.37 |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | device | 0.003 | 0.004 | 0.003 | 0.003 | 0.005 | 0.003 |  |
| rest: lagrangian | host loop | 0.001 | 0.001 | 0.000 | 0.015 | 0.023 | 0.000 |  |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | host loop | 0.003 | 0.004 | 0.000 | 0.004 | 0.013 | 0.000 |  |
| The derivative passes' prelude: J/K at the point | device | 0.021 | 0.033 | 0.025 | 0.021 | 0.034 | 0.025 |  |
| The derivative pass, an adjoint each | mixed | 1.766 | 1.231 | 0.218 | 1.764 | 1.275 | 0.217 | 0.72 |
|   of it, the adjoint's RDMs | device | 0.020 | 0.023 | 0.022 | 0.020 | 0.024 | 0.021 |  |
|   of it, its J/K: broadcast | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
|   of it, its J/K: contract | device | 0.005 | 0.007 | 0.006 | 0.005 | 0.008 | 0.006 |  |
|   of it, its J/K: reduce | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
|   of it, the Fock, F + F_L | host loop | 0.001 | 0.001 | 0.000 | 0.001 | 0.001 | 0.000 |  |
|   of it, the store's assembly | host loop | 0.188 | 0.320 | 0.009 | 0.189 | 0.334 | 0.009 | 1.77 |
|   of it, the Coulomb vectors | device | 0.014 | 0.018 | 0.014 | 0.014 | 0.019 | 0.014 |  |
|   of it, pass two's rows of the store up | pinned copy | 0.135 | 0.229 | 0.017 | 0.134 | 0.230 | 0.017 | 1.72 |
|   of it, pass two's Γ gemms | device | 0.007 | 0.011 | 0.009 | 0.007 | 0.011 | 0.009 |  |
|   of it, the partner T^w = Cᵀ B C's transform | device | 0.038 | 0.073 | 0.008 | 0.037 | 0.076 | 0.008 |  |
|   of it, the fit's own scope (`upload`, `trsm`, `product`, `download`) | pinned copy | 0.194 | 0.271 | 0.065 | 0.192 | 0.282 | 0.065 | 1.47 |
|   The three-centre derivative kernels | device | 1.143 | 0.250 | 0.068 | 1.146 | 0.256 | 0.069 | 0.22 |
|   rest: pass, no scope (κ, the densities' gemms) | device | 0.019 | 0.028 | 0.000 | 0.019 | 0.035 | 0.000 |  |
| rest: df_gradient | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| densities | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| The one-electron gradient, host | host loop | 0.127 | 0.392 | 0.000 | 0.140 | 0.396 | 0.000 | 2.83 |
| The host sum: `gradient`'s metric terms | host loop | 0.027 | 0.058 | 0.000 | 0.026 | 0.066 | 0.000 |  |
| rest: gradient | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| The host sum: `nac`'s one-electron terms | host loop | 0.048 | 0.106 | 0.000 | 0.047 | 0.116 | 0.000 |  |
| rest: nac | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| **The steps' runs, summed** | | **7.873** | **10.597** | 3.032 | **6.288** | **9.292** | 1.808 | 1.48 |
| The steps' writes (`write`, outside their runs) | | 0.002 | 0.003 | | 0.512 | 0.634 | | 1.24 |
| **`execute`, the run's wall time** | | **7.842** | **10.513** | | **6.770** | **9.837** | | 1.45 |

The host side of the step, the rows marked host loop or pinned copy (the stage rows, the pass's rows above, walks.md's rows inside the class walks backwards and, on x86 alone, rhs.md's inside the right-hand sides, whose stage rows are marked device): host loops 0.529 s on the GH200 and 2.377 s on x86, pinned copies 0.362 s and 0.631 s, together 0.891 s and 3.008 s, 1.286 s of it rhs.md's. Its largest rows on x86:

- the state's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop (host loop): 0.602 s
- The one-electron gradient, host (host loop): 0.396 s
- the pass › of it, the store's assembly (host loop): 0.334 s
- h_PQ's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop (host loop): 0.293 s
- the pass › of it, the fit's own scope (`upload`, `trsm`, `product`, `download`) (pinned copy): 0.282 s

**The step on x86, measured: 9.292 s of runs and 9.837 s of wall time** (`execute`, its writes 0.634 s), against #5410's projection, 8.779 s and 9.261 s (p): +0.576 s, and against the target's 120 s: -110.163 s.

Acceptance (the x86 column's check):

- x86 `cold`: the named rows sum to the steps' runs within 0.006 s (the rest rows), against 1.0 s: pass
- x86 `step`: the named rows sum to the steps' runs within 0.036 s (the rest rows), against 1.0 s: pass
- x86 `step`'s QD energies [-386.9621125525372, -386.79677635919717] against x86 `cold`'s [-386.9621125527882, -386.7967763592589]: max |ΔE| 2.51e-10 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- x86 `step`'s gradients, both states, against x86 `cold`'s: max |Δg| 1.66e-07 hartree/bohr against 1e-06: pass
- x86 `step`'s coupling against x86 `cold`'s, its sign aligned (flipped): largest |Δ| 7.53e-08 of x86 `cold`'s largest component, 3.2777e-01, against 1e-06: pass
- x86 `cold` against #5936's GH200 `cold` (`baseline_5936.json`, 5097e8f39 + scopes_5410.patch), not gated, another commit: max |ΔE| 1.02e-12 hartree, max |Δg| 2.95e-12 hartree/bohr
- x86 `cold`'s coupling against the GH200's, its sign aligned (same): largest |Δ| 1.62e-11 of the GH200's largest component, 3.2777e-01, not gated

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

#### The x86 host's step, measured (#6010)

The path again on one NVIDIA H100 PCIe (x86), the release binary at 5f4ac8b14 + scopes_5410.patch (trace scopes alone, no arithmetic, over E[W] backwards' host work before its walk, whose rows the GH200's run holds in its rest row: 0 in its columns), one run each of `earlier`, `previous`, `step` and `cold` under the card's lock with no build or other job on the box (`baseline_6010.json`), beside the GH200's `cold` and `step` above (#4986, at 5097e8f39). The host: Intel(R) Xeon(R) Platinum 8480+, 26 cores, 221 GiB, 1 NUMA node; the card on PCIe Gen5 x16, 32.0 GT/s a lane (its max; sysfs read 32.0 GT/s PCIe x16 when the baseline was written). A row's mark says what its seconds are: device (synced under `sync_stages`), pinned copy (a wait on a host-device copy), host loop, or mixed (opened below, or in walks.md). Waits are the row's own seconds blocked in a sync (`blocked` in `timing.json`); a step with no scope (the SCF's, `densities`, the one-electron gradient) records none. The ratio is printed for rows the GH200's step spends 0.05 s or more on. Neither #5977 (`[nevpt2_response] write_lambda`: the step still writes Λ's two files, in its writes row) nor #6009 (the CI response's two host maps in memory order, inside the Z-vector rows) had merged at this commit.

| Stage | Mark | `cold` GH200 s | `cold` x86 s | `cold` x86 waits s | `step` GH200 s | `step` x86 s | `step` x86 waits s | `step` x86 / GH200 |
|---|---|---|---|---|---|---|---|---|
| The SCF and B's build (overlap to scf, seven steps) | device | 1.735 | 3.748 | 0.624 | 1.741 | 3.827 | 0.625 | 2.20 |
| The CASSCF | device | 12.662 | 21.273 | 14.141 | 9.705 | 16.963 | 10.761 | 1.75 |
| H̃'s point: h, B over every pair, F, the Hessian | device | 2.270 | 3.816 | 1.789 | 2.253 | 4.010 | 1.780 | 1.78 |
| rest: QD forward, H_eff | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| The forward builders: the shared arrays, the rest | device | 0.583 | 1.513 | 0.141 | 0.573 | 1.581 | 0.141 | 2.76 |
| Each root's `rdm3` | device | 0.321 | 0.504 | 0.007 | 0.322 | 0.505 | 0.006 | 1.57 |
| The pair's `trans_rdm3` | device | 0.109 | 0.148 | 0.004 | 0.109 | 0.147 | 0.002 | 1.35 |
| E[W]'s walk forward | device | 3.680 | 6.619 | 1.623 | 3.678 | 7.192 | 1.619 | 1.96 |
| The class walks backwards | mixed | 29.721 | 52.196 | 14.460 | 29.310 | 54.644 | 14.440 | 1.86 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | device | 0.525 | 0.692 | 0.192 | 0.525 | 0.693 | 0.193 | 1.32 |
| The builders backwards | device | 3.102 | 5.127 | 0.514 | 3.025 | 5.345 | 0.514 | 1.77 |
| The RDM adjoints: `rdm3_adjoint` | device | 1.809 | 2.644 | 0.691 | 1.812 | 2.644 | 0.692 | 1.46 |
| E[W] backwards' zero of its outputs: h̄, ȳ, the bars and Λ's host rows | host loop | 0.000 | 1.410 | 0.000 | 0.000 | 1.452 | 0.000 |  |
| E[W] backwards' held forward arrays | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| E[W] backwards' walk targets | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| rest: E[W] backwards | host loop | 0.301 | 0.001 | 0.000 | 0.286 | 0.001 | 0.000 | 0.00 |
| The state's orbital source, z^c and Φ, right-hand side | device | 8.275 | 18.698 | 2.457 | 8.190 | 19.550 | 2.443 | 2.39 |
| The Lagrangian's Z-vector | device | 24.151 | 45.048 | 21.662 | 9.577 | 18.341 | 8.153 | 1.92 |
|   of it, the probe column (columns' share, no scope) | device | 4.557 | 8.500 | 4.087 | 0.000 | 0.000 | 0.000 |  |
| The Lagrangian's symmetry gate | device | 5.685 | 9.674 | 7.852 | 0.000 | 0.000 | 0.000 |  |
| h_PQ's orbital source, z^c and Φ, right-hand side | device | 4.551 | 9.902 | 1.863 | 4.504 | 10.676 | 1.861 | 2.37 |
| h_PQ's Z-vector | device | 10.547 | 20.003 | 9.486 | 5.334 | 10.122 | 4.529 | 1.90 |
|   of it, the probe column (columns' share, no scope) | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| h_PQ's symmetry gate | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| rest: h_PQ lagrangian | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| D^PT2's second forward walk of the diagonal pairs' kets | device | 0.506 | 0.713 | 0.057 | 0.507 | 0.691 | 0.058 | 1.36 |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | device | 0.048 | 0.063 | 0.058 | 0.048 | 0.062 | 0.058 |  |
| rest: lagrangian | host loop | 0.002 | 0.004 | 0.001 | 0.264 | 0.326 | 0.002 | 1.24 |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | host loop | 0.005 | 0.006 | 0.000 | 0.006 | 0.009 | 0.000 |  |
| The derivative passes' prelude: J/K at the point | device | 0.439 | 0.745 | 0.646 | 0.444 | 0.754 | 0.646 | 1.70 |
| The derivative pass, an adjoint each | mixed | 14.436 | 23.114 | 4.487 | 14.427 | 23.376 | 4.503 | 1.62 |
|   of it, the adjoint's RDMs | device | 0.329 | 0.387 | 0.368 | 0.329 | 0.387 | 0.372 | 1.18 |
|   of it, its J/K: broadcast | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
|   of it, its J/K: contract | device | 0.117 | 0.154 | 0.140 | 0.117 | 0.154 | 0.140 | 1.32 |
|   of it, its J/K: reduce | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
|   of it, the Fock, F + F_L | host loop | 0.004 | 0.006 | 0.004 | 0.004 | 0.006 | 0.004 |  |
|   of it, the store's assembly | host loop | 2.854 | 5.652 | 0.150 | 2.833 | 5.605 | 0.151 | 1.98 |
|   of it, the Coulomb vectors | device | 0.127 | 0.201 | 0.177 | 0.126 | 0.197 | 0.179 | 1.56 |
|   of it, pass two's rows of the store up | pinned copy | 2.694 | 5.392 | 0.314 | 2.706 | 5.496 | 0.314 | 2.03 |
|   of it, pass two's Γ gemms | device | 0.202 | 0.297 | 0.280 | 0.202 | 0.297 | 0.280 | 1.47 |
|   of it, the partner T^w = Cᵀ B C's transform | device | 1.101 | 2.169 | 0.171 | 1.107 | 2.202 | 0.170 | 1.99 |
|   of it, the fit's own scope (`upload`, `trsm`, `product`, `download`) | pinned copy | 4.058 | 6.110 | 2.068 | 4.048 | 6.193 | 2.079 | 1.53 |
|   The three-centre derivative kernels | device | 2.807 | 2.545 | 0.813 | 2.812 | 2.617 | 0.813 | 0.93 |
|   rest: pass, no scope (κ, the densities' gemms) | device | 0.143 | 0.200 | 0.001 | 0.143 | 0.221 | 0.001 | 1.55 |
| rest: df_gradient | host loop | 0.001 | 0.003 | 0.000 | 0.001 | 0.002 | 0.000 |  |
| densities | device | 0.001 | 0.002 | 0.000 | 0.001 | 0.002 | 0.000 |  |
| The one-electron gradient, host | host loop | 1.378 | 3.260 | 0.000 | 1.322 | 3.942 | 0.000 | 2.98 |
| The host sum: `gradient`'s metric terms | host loop | 0.163 | 0.249 | 0.000 | 0.168 | 0.316 | 0.000 | 1.88 |
| rest: gradient | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| The host sum: `nac`'s one-electron terms | host loop | 0.300 | 0.532 | 0.000 | 0.303 | 0.536 | 0.000 | 1.77 |
| rest: nac | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| **The steps' runs, summed** | | **127.307** | **231.708** | 82.755 | **98.435** | **187.711** | 53.024 | 1.91 |
| The steps' writes (`write`, outside their runs) | | 0.012 | 0.015 | | 9.405 | 12.001 | | 1.28 |
| **`execute`, the run's wall time** | | **127.122** | **231.341** | | **107.634** | **199.169** | | 1.85 |

The host side of the step, the rows marked host loop or pinned copy (the stage rows, the pass's rows above, walks.md's rows inside the class walks backwards and, on x86 alone, rhs.md's inside the right-hand sides, whose stage rows are marked device): host loops 16.670 s on the GH200 and 55.966 s on x86, pinned copies 12.810 s and 25.526 s, together 29.480 s and 81.492 s, 26.471 s of it rhs.md's. Its largest rows on x86:

- the state's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop (host loop): 10.897 s
- the class walks › ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop (host loop): 9.805 s
- the class walks › sijrs backwards › bars drain › the scatter onto Λ's host rows, a host loop (host loop): 7.164 s
- the pass › of it, the fit's own scope (`upload`, `trsm`, `product`, `download`) (pinned copy): 6.193 s
- h_PQ's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop (host loop): 5.645 s

**The step on x86, measured: 187.711 s of runs and 199.169 s of wall time** (`execute`, its writes 12.001 s), against #5410's projection, 203.914 s and 216.349 s (p): -17.180 s, and against the target's 120 s: +79.169 s.

Acceptance (the x86 column's check):

- x86 `cold`: the named rows sum to the steps' runs within 0.013 s (the rest rows), against 1.0 s: pass
- x86 `step`: the named rows sum to the steps' runs within 0.338 s (the rest rows), against 1.0 s: pass
- x86 `step`'s QD energies [-987.6063147944689, -987.5343326198004] against x86 `cold`'s [-987.6063147943127, -987.5343326201735]: max |ΔE| 3.73e-10 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- x86 `step`'s gradients, both states, against x86 `cold`'s: max |Δg| 2.67e-08 hartree/bohr against 1e-06: pass
- x86 `step`'s coupling against x86 `cold`'s, its sign aligned (same): largest |Δ| 7.57e-08 of x86 `cold`'s largest component, 3.8371e-01, against 1e-06: pass
- x86 `cold` against #5936's GH200 `cold` (`baseline_5936.json`, 5097e8f39 + scopes_5410.patch), not gated, another commit: max |ΔE| 2.84e-12 hartree, max |Δg| 1.20e-12 hartree/bohr
- x86 `cold`'s coupling against the GH200's, its sign aligned (flipped): largest |Δ| 3.81e-11 of the GH200's largest component, 3.8371e-01, not gated
