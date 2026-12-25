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

#7006's runs: one GH200 480GB (an H100 96GB HBM3 behind a Grace CPU), the
card's lock held, the release binary at 53394ceed + `scopes_5410.patch`,
every config at `[resources] device_cap_mib = 77466` (the 80 GB card's
cap, so `finish` grants what it would on the x86 H100 PCIe). #4981's and #4860's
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
| The SCF and B's build (overlap to scf, seven steps) | 0.601 | 1 | 0.254 | 1 | 0.251 | 1 | 0.251 |
| The CASSCF | 1.614 | 1 | 0.695 | 1 | 0.538 | 1 | 0.531 |
| H̃'s point: h, B over every pair, F, the Hessian | 0.218 | 1 | 0.071 | 1 | 0.069 | 1 | 0.070 |
| rest: QD forward, H_eff | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| The forward builders: the shared arrays, the rest | 0.133 | 1 | 0.035 | 1 | 0.035 | 1 | 0.035 |
| Each root's `rdm3` | 0.049 | 1 | 0.023 | 1 | 0.023 | 1 | 0.023 |
| The pair's `trans_rdm3` | 0.028 | 1 | 0.013 | 1 | 0.013 | 1 | 0.013 |
| E[W]'s walk forward | 0.794 | 1 | 0.256 | 1 | 0.256 | 1 | 0.254 |
| The class walks backwards | 2.485 | 2 | 0.674 | 2 | 0.674 | 2 | 0.670 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 0.018 | 2 | 0.017 | 2 | 0.017 | 2 | 0.017 |
| The builders backwards | 0.215 | 3 | 0.020 | 3 | 0.018 | 3 | 0.018 |
| The RDM adjoints: `rdm3_adjoint` | 0.060 | 3 | 0.059 | 3 | 0.059 | 3 | 0.059 |
| E[W] backwards' zero of its outputs: h̄, ȳ, the bars and Λ's host rows |  | 2 | 0.000 | 2 | 0.000 | 2 | 0.000 |
| E[W] backwards' held forward arrays |  | 2 | 0.000 | 2 | 0.000 | 2 | 0.000 |
| E[W] backwards' walk targets |  | 2 | 0.000 | 2 | 0.000 | 2 | 0.000 |
| rest: E[W] backwards | 0.068 | 2 | 0.000 | 2 | 0.000 | 2 | 0.000 |
| The state's orbital source, z^c and Φ, right-hand side | 0.813 | 10 | 0.074 | 10 | 0.074 | 10 | 0.073 |
| The Lagrangian's Z-vector | 1.991 | 2 | 1.246 | 2 | 0.367 | 2 | 0.705 |
|   of it, the probe column (columns' share, no scope) | 0.783 | 11 | 0.305 | | | 11 | 0.103 |
| The Lagrangian's symmetry gate | 0.340 | 2 | 0.276 | 2 | 0.000 | 2 | 0.000 |
| h_PQ's orbital source, z^c and Φ, right-hand side | 0.435 | 5 | 0.056 | 5 | 0.056 | 5 | 0.055 |
| h_PQ's Z-vector | 1.022 | 1 | 0.478 | 1 | 0.192 | 1 | 0.244 |
|   of it, the probe column (columns' share, no scope) | 0.388 | | | | | | |
| h_PQ's symmetry gate | 0.194 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| rest: h_PQ lagrangian | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| D^PT2's second forward walk of the diagonal pairs' kets | 0.171 | 1 | 0.147 | 1 | 0.147 | 1 | 0.149 |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 1.051 | 2 | 0.003 | 2 | 0.003 | 2 | 0.003 |
| rest: lagrangian | 0.001 | 1 | 0.000 | 1 | 0.030 | 1 | 0.000 |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 0.010 | 1 | 0.005 | 1 | 0.005 | 1 | 0.005 |
| The derivative passes' prelude: J/K at the point | 0.051 | 1 | 0.021 | 1 | 0.021 | 1 | 0.021 |
| The derivative pass, an adjoint each | 1.790 | 1 | 0.481 | 1 | 0.478 | 1 | 0.475 |
| rest: df_gradient | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| densities | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| The one-electron gradient, host | 0.383 | 1 | 0.139 | 1 | 0.138 | 1 | 0.134 |
| The host sum: `gradient`'s metric terms | 0.009 | 2 | 0.026 | 2 | 0.025 | 2 | 0.006 |
| rest: gradient | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| The host sum: `nac`'s one-electron terms | 0.080 | 1 | 0.048 | 1 | 0.049 | 1 | 0.051 |
| rest: nac | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| **The steps' runs, summed** | **14.624** | | **5.121** | | **3.541** | | **3.862** |
| The steps' writes (`write`, outside their runs) | | | 0.002 | | 0.634 | | 0.002 |
| **`execute`, the run's wall time** | | | **5.091** | | **4.144** | | **3.854** |

What each port took off, stage by stage: #4981's two runs against the step. No projection was made for decapentaene.

| Stage | #4981 s | The step s | Saving s | Ports |
|---|---|---|---|---|
| The SCF and B's build | 0.601 | 0.251 | +0.350 | #4845, one run |
| The CASSCF | 1.614 | 0.538 | +1.076 | #4845; #4967's extrapolated start |
| H̃'s point | 0.218 | 0.069 | +0.149 | #4845 |
| The forward builders and the RDMs | 0.210 | 0.071 | +0.139 | #4845 |
| E[W]'s walk forward | 0.794 | 0.256 | +0.538 | #4845 |
| The class walks backwards | 2.485 | 0.674 | +1.811 | #4845's one run, three seeds in two walks; #5068 |
| The builders and RDM adjoints backwards, the rest of E[W] backwards | 0.361 | 0.094 | +0.267 |  |
| The right-hand sides (orbital sources, z^c and Φ) | 1.248 | 0.130 | +1.118 |  |
| The Z-vectors | 4.064 | 0.563 | +3.501 | #4842 one probe, #4843 the fold, #4969's 1e-6, #4966 and #4983's carried ρ and λ |
| The symmetry gates | 0.534 | 0.000 | +0.534 | #4855's `symmetry_gate = false` with #4969's 1e-6 |
| D^PT2's second walk of the diagonal kets | 0.171 | 0.147 | +0.024 |  |
| The derivative passes' prelude | 0.051 | 0.021 | +0.030 | #4845 |
| The derivative pass | 1.790 | 0.478 | +1.312 | #4846 and #4984, one k-adjoint pass |
| The one-electron gradient, host | 0.383 | 0.138 | +0.245 | #4845's one sweep |
| The host sums | 0.089 | 0.074 | +0.015 | #4892 |
| The rest rows | 0.011 | 0.035 | -0.024 |  |
| **The step** | **14.624** | **3.541** | **+11.083** | |

The step: 3.541 s of its steps' runs, 4.144 s of wall time (`execute`, which holds its writes, 0.634 s), against the target's 120 s: -115.856 s.

What is left, by stage, largest first (the step's seconds), and the open issue, if any, that touches each:

| Stage | The step s | Share of its runs | Open issue |
|---|---|---|---|
| The class walks backwards | 0.674 | 19.0 % | #4661 (its fetches and drains on a side stream, at most walks.md's bound); the seven classes' own reverse, the rest, no open issue |
| The Z-vectors | 0.563 | 15.9 % | #4878 (milestone 92's uniform QD Lagrangian at equal weights, no ζ) reshapes the QD solves; no issue times them |
| The CASSCF | 0.538 | 15.2 % | none |
| The derivative pass | 0.478 | 13.5 % | #4663 (`transform_derivative` over the caller's B, its own fit dropped) reaches the fit's rows |
| E[W]'s walk forward | 0.256 | 7.2 % | none |
| The SCF and B's build | 0.251 | 7.1 % | none |
| D^PT2's second walk of the diagonal kets | 0.147 | 4.2 % | none |
| The one-electron gradient, host | 0.138 | 3.9 % | none |
| The right-hand sides (orbital sources, z^c and Φ) | 0.130 | 3.7 % | none |
| The builders and RDM adjoints backwards, the rest of E[W] backwards | 0.094 | 2.6 % | none |
| The host sums | 0.074 | 2.1 % | none |
| The forward builders and the RDMs | 0.071 | 2.0 % | none |
| H̃'s point | 0.069 | 2.0 % | none |
| The rest rows | 0.035 | 1.0 % | none |
| The derivative passes' prelude | 0.021 | 0.6 % | none |
| The symmetry gates | 0.000 | 0.0 % | none |
| The step's writes (`[nevpt2_response] write = true`, the next step's start; outside the runs, inside `execute`) | 0.634 | | none |

The step's runs are 3.541 s against `cold`'s 5.121 s and `coupled`'s 3.862 s (`execute` 4.144, 5.091 and 3.854 s, the step's holding its writes): the block solve with the carried start is the faster, so it is the carried step's config.

The derivative pass, `df_gradient › pass`, one pass over every adjoint since #4984 (each state's and h_PQ's), split into its Γ build, its fit and its three-centre derivative kernels (pass two's `launches`). Each row is its scopes' totals. The fit holds the `transform` that makes its partner T^w = Cᵀ B C. The "rest" row is the pass's time no scope covers: κ and the densities' gemms.

| Row | `cold` calls | `cold` s | `step` calls | `step` s | `coupled` calls | `coupled` s |
|---|---|---|---|---|---|---|
| The Γ build |  | 0.100 |  | 0.100 |  | 0.098 |
|   of it, the adjoint's RDMs | 3 | 0.020 | 3 | 0.020 | 3 | 0.020 |
|   of it, its J/K: broadcast | 3 | 0.000 | 3 | 0.000 | 3 | 0.000 |
|   of it, its J/K: contract | 3 | 0.005 | 3 | 0.005 | 3 | 0.005 |
|   of it, its J/K: reduce | 3 | 0.000 | 3 | 0.000 | 3 | 0.000 |
|   of it, the Fock, F + F_L | 3 | 0.001 | 3 | 0.001 | 3 | 0.001 |
|   of it, the store's assembly | 3 | 0.049 | 3 | 0.048 | 3 | 0.047 |
|   of it, the Coulomb vectors | 3 | 0.014 | 3 | 0.014 | 3 | 0.014 |
|   of it, pass two's rows of the store up | 5 | 0.004 | 5 | 0.004 | 5 | 0.004 |
|   of it, pass two's Γ gemms | 5 | 0.007 | 5 | 0.007 | 5 | 0.007 |
| The fit |  | 0.026 |  | 0.025 |  | 0.025 |
|   of it, the partner T^w = Cᵀ B C's transform | 1 | 0.002 | 1 | 0.002 | 1 | 0.002 |
|   of it, the fit's own scope (`upload`, `trsm`, `product`, `download`) | 1 | 0.024 | 1 | 0.024 | 1 | 0.023 |
| The three-centre derivative kernels | 5 | 0.336 | 5 | 0.334 | 5 | 0.332 |
| rest: pass, no scope (κ, the densities' gemms) | 1 | 0.019 | 1 | 0.019 | 1 | 0.019 |
| **The pass** | 1 | **0.481** | 1 | **0.478** | 1 | **0.475** |

Acceptance (`ledger.py table`'s check):

- `cold`: the named rows sum to the steps' runs within 0.006 s (the rest rows), against 1.0 s: pass
- `step`: the named rows sum to the steps' runs within 0.036 s (the rest rows), against 1.0 s: pass
- `coupled`: the named rows sum to the steps' runs within 0.006 s (the rest rows), against 1.0 s: pass
- `cold`: the derivative pass's three rows sum to its 0.481 s within 0.019 s (its rest row), against 1.0 s: pass
- `step`: the derivative pass's three rows sum to its 0.478 s within 0.019 s (its rest row), against 1.0 s: pass
- `coupled`: the derivative pass's three rows sum to its 0.475 s within 0.019 s (its rest row), against 1.0 s: pass
- `step`'s QD energies [-386.9621125525368, -386.7967763592067] against `cold`'s [-386.9621125527888, -386.7967763592571]: max |ΔE| 2.52e-10 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- `step`'s gradients, both states, against `cold`'s: max |Δg| 1.47e-07 hartree/bohr against 1e-06: pass
- `step`'s coupling against `cold`'s, its sign aligned (flipped): largest |Δ| 8.18e-08 of `cold`'s largest component, 3.2777e-01, against 1e-06: pass
- `coupled`'s QD energies [-386.96211255253627, -386.7967763592051] against `cold`'s [-386.9621125527888, -386.7967763592571]: max |ΔE| 2.53e-10 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- `coupled`'s gradients, both states, against `cold`'s: max |Δg| 2.86e-07 hartree/bohr against 1e-06: pass
- `coupled`'s coupling against `cold`'s, its sign aligned (flipped): largest |Δ| 4.29e-07 of `cold`'s largest component, 3.2777e-01, against 1e-06: pass

#### The x86 host's step, measured (#6010)

The path again on one NVIDIA H100 PCIe (x86), the release binary at 5f4ac8b14 + scopes_5410.patch (trace scopes alone, no arithmetic, over E[W] backwards' host work before its walk, whose rows the GH200's run holds in its rest row: 0 in its columns), one run each of `earlier`, `previous`, `step` and `cold` under the card's lock with no build or other job on the box (`baseline_6010.json`), beside the GH200's `cold` and `step` above (#7006, at 53394ceed + scopes_5410.patch, `device_cap_mib = 77466`). The host: Intel(R) Xeon(R) Platinum 8480+, 26 cores, 221 GiB, 1 NUMA node; the card on PCIe Gen5 x16, 32.0 GT/s a lane (its max; sysfs read 32.0 GT/s PCIe x16 when the baseline was written). A row's mark says what its seconds are: device (synced under `sync_stages`), pinned copy (a wait on a host-device copy), host loop, or mixed (opened below, or in walks.md). Waits are the row's own seconds blocked in a sync (`blocked` in `timing.json`); a step with no scope (the SCF's, `densities`, the one-electron gradient) records none. The ratio is printed for rows the GH200's step spends 0.05 s or more on. Neither #5977 (`[nevpt2_response] write_lambda`: the step still writes Λ's two files, in its writes row) nor #6009 (the CI response's two host maps in memory order, inside the Z-vector rows) had merged at this commit.

| Stage | Mark | `cold` GH200 s | `cold` x86 s | `cold` x86 waits s | `step` GH200 s | `step` x86 s | `step` x86 waits s | `step` x86 / GH200 |
|---|---|---|---|---|---|---|---|---|
| The SCF and B's build (overlap to scf, seven steps) | device | 0.254 | 0.371 | 0.046 | 0.251 | 0.454 | 0.045 | 1.81 |
| The CASSCF | device | 0.695 | 0.914 | 0.563 | 0.538 | 0.819 | 0.374 | 1.52 |
| H̃'s point: h, B over every pair, F, the Hessian | device | 0.071 | 0.131 | 0.054 | 0.069 | 0.160 | 0.053 | 2.32 |
| rest: QD forward, H_eff | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| The forward builders: the shared arrays, the rest | device | 0.035 | 0.093 | 0.010 | 0.035 | 0.104 | 0.009 |  |
| Each root's `rdm3` | device | 0.023 | 0.018 | 0.010 | 0.023 | 0.018 | 0.003 |  |
| The pair's `trans_rdm3` | device | 0.013 | 0.007 | 0.002 | 0.013 | 0.007 | 0.001 |  |
| E[W]'s walk forward | device | 0.256 | 0.381 | 0.037 | 0.256 | 0.548 | 0.033 | 2.14 |
| The class walks backwards | mixed | 0.674 | 1.864 | 0.244 | 0.674 | 2.001 | 0.240 | 2.97 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | device | 0.017 | 0.023 | 0.019 | 0.017 | 0.023 | 0.020 |  |
| The builders backwards | device | 0.020 | 0.298 | 0.027 | 0.018 | 0.306 | 0.027 |  |
| The RDM adjoints: `rdm3_adjoint` | device | 0.059 | 0.085 | 0.081 | 0.059 | 0.086 | 0.082 | 1.46 |
| E[W] backwards' zero of its outputs: h̄, ȳ, the bars and Λ's host rows | host loop | 0.000 | 0.075 | 0.000 | 0.000 | 0.079 | 0.000 |  |
| E[W] backwards' held forward arrays | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| E[W] backwards' walk targets | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| rest: E[W] backwards | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| The state's orbital source, z^c and Φ, right-hand side | device | 0.074 | 0.923 | 0.109 | 0.074 | 0.963 | 0.110 | 13.02 |
| The Lagrangian's Z-vector | device | 1.246 | 1.791 | 0.854 | 0.367 | 0.708 | 0.320 | 1.93 |
|   of it, the probe column (columns' share, no scope) | device | 0.305 | 0.438 | 0.209 | 0.000 | 0.000 | 0.000 |  |
| The Lagrangian's symmetry gate | device | 0.276 | 0.460 | 0.303 | 0.000 | 0.000 | 0.000 |  |
| h_PQ's orbital source, z^c and Φ, right-hand side | device | 0.056 | 0.478 | 0.080 | 0.056 | 0.505 | 0.080 | 9.02 |
| h_PQ's Z-vector | device | 0.478 | 0.675 | 0.336 | 0.192 | 0.384 | 0.159 | 2.00 |
|   of it, the probe column (columns' share, no scope) | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| h_PQ's symmetry gate | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| rest: h_PQ lagrangian | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| D^PT2's second forward walk of the diagonal pairs' kets | device | 0.147 | 0.179 | 0.010 | 0.147 | 0.198 | 0.008 | 1.35 |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | device | 0.003 | 0.004 | 0.003 | 0.003 | 0.005 | 0.003 |  |
| rest: lagrangian | host loop | 0.000 | 0.001 | 0.000 | 0.030 | 0.023 | 0.000 |  |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | host loop | 0.005 | 0.004 | 0.000 | 0.005 | 0.013 | 0.000 |  |
| The derivative passes' prelude: J/K at the point | device | 0.021 | 0.033 | 0.025 | 0.021 | 0.034 | 0.025 |  |
| The derivative pass, an adjoint each | mixed | 0.481 | 1.231 | 0.218 | 0.478 | 1.275 | 0.217 | 2.67 |
|   of it, the adjoint's RDMs | device | 0.020 | 0.023 | 0.022 | 0.020 | 0.024 | 0.021 |  |
|   of it, its J/K: broadcast | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
|   of it, its J/K: contract | device | 0.005 | 0.007 | 0.006 | 0.005 | 0.008 | 0.006 |  |
|   of it, its J/K: reduce | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
|   of it, the Fock, F + F_L | host loop | 0.001 | 0.001 | 0.000 | 0.001 | 0.001 | 0.000 |  |
|   of it, the store's assembly | host loop | 0.049 | 0.320 | 0.009 | 0.048 | 0.334 | 0.009 |  |
|   of it, the Coulomb vectors | device | 0.014 | 0.018 | 0.014 | 0.014 | 0.019 | 0.014 |  |
|   of it, pass two's rows of the store up | pinned copy | 0.004 | 0.229 | 0.017 | 0.004 | 0.230 | 0.017 |  |
|   of it, pass two's Γ gemms | device | 0.007 | 0.011 | 0.009 | 0.007 | 0.011 | 0.009 |  |
|   of it, the partner T^w = Cᵀ B C's transform | device | 0.002 | 0.073 | 0.008 | 0.002 | 0.076 | 0.008 |  |
|   of it, the fit's own scope (`upload`, `trsm`, `product`, `download`) | pinned copy | 0.024 | 0.271 | 0.065 | 0.024 | 0.282 | 0.065 |  |
|   The three-centre derivative kernels | device | 0.336 | 0.250 | 0.068 | 0.334 | 0.256 | 0.069 | 0.77 |
|   rest: pass, no scope (κ, the densities' gemms) | device | 0.019 | 0.028 | 0.000 | 0.019 | 0.035 | 0.000 |  |
| rest: df_gradient | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| densities | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| The one-electron gradient, host | host loop | 0.139 | 0.392 | 0.000 | 0.138 | 0.396 | 0.000 | 2.87 |
| The host sum: `gradient`'s metric terms | host loop | 0.026 | 0.058 | 0.000 | 0.025 | 0.066 | 0.000 |  |
| rest: gradient | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| The host sum: `nac`'s one-electron terms | host loop | 0.048 | 0.106 | 0.000 | 0.049 | 0.116 | 0.000 |  |
| rest: nac | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| **The steps' runs, summed** | | **5.121** | **10.597** | 3.032 | **3.541** | **9.292** | 1.808 | 2.62 |
| The steps' writes (`write`, outside their runs) | | 0.002 | 0.003 | | 0.634 | 0.634 | | 1.00 |
| **`execute`, the run's wall time** | | **5.091** | **10.513** | | **4.144** | **9.837** | | 2.37 |

The host side of the step, the rows marked host loop or pinned copy (the stage rows, the pass's rows above, walks.md's rows inside the class walks backwards and, on x86 alone, rhs.md's inside the right-hand sides, whose stage rows are marked device): host loops 0.296 s on the GH200 and 2.377 s on x86, pinned copies 0.028 s and 0.631 s, together 0.324 s and 3.008 s, 1.286 s of it rhs.md's. Its largest rows on x86:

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
| The SCF and B's build (overlap to scf, seven steps) | 4.841 | 1 | 1.748 | 1 | 1.751 | 1 | 1.752 |
| The CASSCF | 35.020 | 1 | 11.328 | 1 | 8.669 | 1 | 8.642 |
| H̃'s point: h, B over every pair, F, the Hessian | 6.498 | 1 | 2.313 | 1 | 2.315 | 1 | 2.311 |
| rest: QD forward, H_eff | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| The forward builders: the shared arrays, the rest | 2.286 | 1 | 0.577 | 1 | 0.580 | 1 | 0.581 |
| Each root's `rdm3` | 0.677 | 1 | 0.317 | 1 | 0.316 | 1 | 0.316 |
| The pair's `trans_rdm3` | 0.224 | 1 | 0.106 | 1 | 0.106 | 1 | 0.106 |
| E[W]'s walk forward | 16.648 | 1 | 3.613 | 1 | 3.610 | 1 | 3.611 |
| The class walks backwards | 82.263 | 2 | 10.207 | 2 | 10.208 | 2 | 10.191 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 0.548 | 2 | 0.526 | 2 | 0.526 | 2 | 0.528 |
| The builders backwards | 3.943 | 3 | 0.261 | 3 | 0.260 | 3 | 0.261 |
| The RDM adjoints: `rdm3_adjoint` | 1.772 | 3 | 1.820 | 3 | 1.816 | 3 | 1.803 |
| E[W] backwards' zero of its outputs: h̄, ȳ, the bars and Λ's host rows |  | 2 | 0.000 | 2 | 0.000 | 2 | 0.000 |
| E[W] backwards' held forward arrays |  | 2 | 0.000 | 2 | 0.000 | 2 | 0.000 |
| E[W] backwards' walk targets |  | 2 | 0.000 | 2 | 0.000 | 2 | 0.000 |
| rest: E[W] backwards | 1.266 | 2 | 0.000 | 2 | 0.000 | 2 | 0.000 |
| The state's orbital source, z^c and Φ, right-hand side | 17.805 | 10 | 2.561 | 10 | 2.536 | 10 | 2.491 |
| The Lagrangian's Z-vector | 48.263 | 2 | 18.343 | 2 | 5.269 | 2 | 10.047 |
|   of it, the probe column (columns' share, no scope) | 15.322 | 20 | 3.461 | | | 20 | 2.030 |
| The Lagrangian's symmetry gate | 6.909 | 2 | 5.888 | 2 | 0.000 | 2 | 0.000 |
| h_PQ's orbital source, z^c and Φ, right-hand side | 9.557 | 5 | 1.702 | 5 | 1.688 | 5 | 1.665 |
| h_PQ's Z-vector | 25.091 | 1 | 8.067 | 1 | 3.153 | 1 | 3.853 |
|   of it, the probe column (columns' share, no scope) | 7.273 | | | | | | |
| h_PQ's symmetry gate | 3.908 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| rest: h_PQ lagrangian | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| D^PT2's second forward walk of the diagonal pairs' kets | 0.803 | 1 | 0.523 | 1 | 0.543 | 1 | 0.504 |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 26.214 | 2 | 0.049 | 2 | 0.049 | 2 | 0.049 |
| rest: lagrangian | 0.007 | 1 | 0.002 | 1 | 0.517 | 1 | 0.002 |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 0.014 | 1 | 0.025 | 1 | 0.027 | 1 | 0.026 |
| The derivative passes' prelude: J/K at the point | 1.017 | 1 | 0.450 | 1 | 0.450 | 1 | 0.448 |
| The derivative pass, an adjoint each | 37.223 | 1 | 4.830 | 1 | 4.820 | 1 | 4.824 |
| rest: df_gradient | 0.004 | 1 | 0.001 | 1 | 0.001 | 1 | 0.001 |
| densities | 0.002 | 1 | 0.001 | 1 | 0.001 | 1 | 0.001 |
| The one-electron gradient, host | 4.140 | 1 | 1.479 | 1 | 1.284 | 1 | 1.456 |
| The host sum: `gradient`'s metric terms | 0.072 | 2 | 0.182 | 2 | 0.185 | 2 | 0.191 |
| rest: gradient | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| The host sum: `nac`'s one-electron terms | 0.583 | 1 | 0.323 | 1 | 0.331 | 1 | 0.342 |
| rest: nac | 0.000 | 1 | 0.000 | 1 | 0.000 | 1 | 0.000 |
| **The steps' runs, summed** | **337.598** | | **77.241** | | **51.009** | | **56.000** |
| The steps' writes (`write`, outside their runs) | | | 0.011 | | 0.060 | | 0.011 |
| **`execute`, the run's wall time** | | | **77.037** | | **50.846** | | **55.784** |

What each port took off, stage by stage: #4981's two runs against the step, and beside them #4860's projection (`experimental/zvector_solves/README.md`, "The projected step"): its saving from milestone 90's ledger (#4809's run, 345.58 s) to the step after milestone 91's levers. **(p)** is projected.

| Stage | #4981 s | The step s | Saving s | #4809 s | Projected s (p) | Projected saving s (p) | The step against the projection s | Ports |
|---|---|---|---|---|---|---|---|---|
| The SCF and B's build | 4.841 | 1.751 | +3.090 | 4.98 | 2.42 | +2.56 | -0.669 | #4845, one run |
| The CASSCF | 35.020 | 8.669 | +26.351 | 35.32 | 13.12 | +22.20 | -4.451 | #4845; #4967's extrapolated start |
| H̃'s point | 6.498 | 2.315 | +4.183 | 6.52 | 3.26 | +3.26 | -0.945 | #4845 |
| The forward builders and the RDMs | 3.187 | 1.002 | +2.185 | 3.24 | 1.62 | +1.62 | -0.618 | #4845 |
| E[W]'s walk forward | 16.648 | 3.610 | +13.038 | 16.86 | 8.22 | +8.64 | -4.610 | #4845 |
| The class walks backwards | 82.263 | 10.208 | +72.055 | 81.25 | 71.87 | +9.38 | -61.662 | #4845's one run, three seeds in two walks; #5068 |
| The builders and RDM adjoints backwards, the rest of E[W] backwards | 7.529 | 2.603 | +4.926 | 7.54 | 7.54 | +0.00 | -4.937 |  |
| The right-hand sides (orbital sources, z^c and Φ) | 27.362 | 4.224 | +23.138 | 27.62 | 27.62 | +0.00 | -23.396 |  |
| The Z-vectors | 99.568 | 8.470 | +91.098 | 98.00 | 34.76 | +63.24 | -26.290 | #4842 one probe, #4843 the fold, #4969's 1e-6, #4966 and #4983's carried ρ and λ |
| The symmetry gates | 10.817 | 0.000 | +10.817 | 10.73 | 0.00 | +10.73 | +0.000 | #4855's `symmetry_gate = false` with #4969's 1e-6 |
| D^PT2's second walk of the diagonal kets | 0.803 | 0.543 | +0.260 | 0.78 | 0.78 | +0.00 | -0.237 |  |
| The derivative passes' prelude | 1.017 | 0.450 | +0.567 | 1.02 | 0.51 | +0.51 | -0.060 | #4845 |
| The derivative pass | 37.223 | 4.820 | +32.403 | 39.27 | 13.42 | +25.85 | -8.600 | #4846 and #4984, one k-adjoint pass |
| The one-electron gradient, host | 4.140 | 1.284 | +2.856 | 5.69 | 3.85 | +1.84 | -2.566 | #4845's one sweep |
| The host sums | 0.655 | 0.516 | +0.139 | 6.75 | 5.55 | +1.20 | -5.034 | #4892 |
| The rest rows | 0.027 | 0.545 | -0.518 | 0.03 | 0.03 | +0.00 | +0.515 |  |
| **The step** | **337.598** | **51.009** | **+286.589** | **345.60** | **194.57** | **+151.03** | **-143.561** | |

The step: 51.009 s of its steps' runs, 50.846 s of wall time (`execute`, which holds its writes, 0.060 s), against the target's 120 s: -69.154 s.

What is left, by stage, largest first (the step's seconds), and the open issue, if any, that touches each:

| Stage | The step s | Share of its runs | Open issue |
|---|---|---|---|
| The class walks backwards | 10.208 | 20.0 % | #4661 (its fetches and drains on a side stream, at most walks.md's bound); the seven classes' own reverse, the rest, no open issue |
| The CASSCF | 8.669 | 17.0 % | none |
| The Z-vectors | 8.470 | 16.6 % | #4878 (milestone 92's uniform QD Lagrangian at equal weights, no ζ) reshapes the QD solves; no issue times them |
| The derivative pass | 4.820 | 9.4 % | #4663 (`transform_derivative` over the caller's B, its own fit dropped) reaches the fit's rows |
| The right-hand sides (orbital sources, z^c and Φ) | 4.224 | 8.3 % | none |
| E[W]'s walk forward | 3.610 | 7.1 % | none |
| The builders and RDM adjoints backwards, the rest of E[W] backwards | 2.603 | 5.1 % | none |
| H̃'s point | 2.315 | 4.5 % | none |
| The SCF and B's build | 1.751 | 3.4 % | none |
| The one-electron gradient, host | 1.284 | 2.5 % | none |
| The forward builders and the RDMs | 1.002 | 2.0 % | none |
| The rest rows | 0.545 | 1.1 % | none |
| D^PT2's second walk of the diagonal kets | 0.543 | 1.1 % | none |
| The host sums | 0.516 | 1.0 % | none |
| The derivative passes' prelude | 0.450 | 0.9 % | none |
| The symmetry gates | 0.000 | 0.0 % | none |
| The step's writes (`[nevpt2_response] write = true`, the next step's start; outside the runs, inside `execute`) | 0.060 | | none |

The step's runs are 51.009 s against `cold`'s 77.241 s and `coupled`'s 56.000 s (`execute` 50.846, 77.037 and 55.784 s, the step's holding its writes): the block solve with the carried start is the faster, so it is the carried step's config.

The derivative pass, `df_gradient › pass`, one pass over every adjoint since #4984 (each state's and h_PQ's), split into its Γ build, its fit and its three-centre derivative kernels (pass two's `launches`). Each row is its scopes' totals. The fit holds the `transform` that makes its partner T^w = Cᵀ B C. The "rest" row is the pass's time no scope covers: κ and the densities' gemms.

| Row | `cold` calls | `cold` s | `step` calls | `step` s | `coupled` calls | `coupled` s |
|---|---|---|---|---|---|---|
| The Γ build |  | 1.473 |  | 1.471 |  | 1.475 |
|   of it, the adjoint's RDMs | 3 | 0.330 | 3 | 0.331 | 3 | 0.330 |
|   of it, its J/K: broadcast | 3 | 0.000 | 3 | 0.000 | 3 | 0.000 |
|   of it, its J/K: contract | 3 | 0.119 | 3 | 0.119 | 3 | 0.118 |
|   of it, its J/K: reduce | 3 | 0.000 | 3 | 0.000 | 3 | 0.000 |
|   of it, the Fock, F + F_L | 3 | 0.004 | 3 | 0.004 | 3 | 0.004 |
|   of it, the store's assembly | 3 | 0.615 | 3 | 0.612 | 3 | 0.620 |
|   of it, the Coulomb vectors | 3 | 0.139 | 3 | 0.136 | 3 | 0.136 |
|   of it, pass two's rows of the store up | 61 | 0.063 | 61 | 0.066 | 61 | 0.063 |
|   of it, pass two's Γ gemms | 61 | 0.203 | 61 | 0.204 | 61 | 0.203 |
| The fit |  | 1.114 |  | 1.115 |  | 1.113 |
|   of it, the partner T^w = Cᵀ B C's transform | 1 | 0.050 | 1 | 0.050 | 1 | 0.049 |
|   of it, the fit's own scope (`upload`, `trsm`, `product`, `download`) | 1 | 1.064 | 1 | 1.065 | 1 | 1.063 |
| The three-centre derivative kernels | 61 | 2.104 | 61 | 2.096 | 61 | 2.096 |
| rest: pass, no scope (κ, the densities' gemms) | 1 | 0.140 | 1 | 0.139 | 1 | 0.140 |
| **The pass** | 1 | **4.830** | 1 | **4.820** | 1 | **4.824** |

Acceptance (`ledger.py table`'s check):

- `cold`: the named rows sum to the steps' runs within 0.029 s (the rest rows), against 1.0 s: pass
- `step`: the named rows sum to the steps' runs within 0.545 s (the rest rows), against 1.0 s: pass
- `coupled`: the named rows sum to the steps' runs within 0.029 s (the rest rows), against 1.0 s: pass
- `cold`: the derivative pass's three rows sum to its 4.830 s within 0.140 s (its rest row), against 1.0 s: pass
- `step`: the derivative pass's three rows sum to its 4.820 s within 0.139 s (its rest row), against 1.0 s: pass
- `coupled`: the derivative pass's three rows sum to its 4.824 s within 0.140 s (its rest row), against 1.0 s: pass
- `step`'s QD energies [-987.6063147944222, -987.5343326198766] against `cold`'s [-987.6063147943127, -987.5343326201777]: max |ΔE| 3.01e-10 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- `step`'s gradients, both states, against `cold`'s: max |Δg| 4.56e-08 hartree/bohr against 1e-06: pass
- `step`'s coupling against `cold`'s, its sign aligned (flipped): largest |Δ| 8.36e-08 of `cold`'s largest component, 3.8371e-01, against 1e-06: pass
- `coupled`'s QD energies [-987.6063147944212, -987.5343326198788] against `cold`'s [-987.6063147943127, -987.5343326201777]: max |ΔE| 2.99e-10 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- `coupled`'s gradients, both states, against `cold`'s: max |Δg| 8.63e-08 hartree/bohr against 1e-06: pass
- `coupled`'s coupling against `cold`'s, its sign aligned (flipped): largest |Δ| 7.82e-08 of `cold`'s largest component, 3.8371e-01, against 1e-06: pass

#### The x86 host's step, measured (#6010)

The path again on one NVIDIA H100 PCIe (x86), the release binary at 5f4ac8b14 + scopes_5410.patch (trace scopes alone, no arithmetic, over E[W] backwards' host work before its walk, whose rows the GH200's run holds in its rest row: 0 in its columns), one run each of `earlier`, `previous`, `step` and `cold` under the card's lock with no build or other job on the box (`baseline_6010.json`), beside the GH200's `cold` and `step` above (#7006, at 53394ceed + scopes_5410.patch, `device_cap_mib = 77466`). The host: Intel(R) Xeon(R) Platinum 8480+, 26 cores, 221 GiB, 1 NUMA node; the card on PCIe Gen5 x16, 32.0 GT/s a lane (its max; sysfs read 32.0 GT/s PCIe x16 when the baseline was written). A row's mark says what its seconds are: device (synced under `sync_stages`), pinned copy (a wait on a host-device copy), host loop, or mixed (opened below, or in walks.md). Waits are the row's own seconds blocked in a sync (`blocked` in `timing.json`); a step with no scope (the SCF's, `densities`, the one-electron gradient) records none. The ratio is printed for rows the GH200's step spends 0.05 s or more on. Neither #5977 (`[nevpt2_response] write_lambda`: the step still writes Λ's two files, in its writes row) nor #6009 (the CI response's two host maps in memory order, inside the Z-vector rows) had merged at this commit.

| Stage | Mark | `cold` GH200 s | `cold` x86 s | `cold` x86 waits s | `step` GH200 s | `step` x86 s | `step` x86 waits s | `step` x86 / GH200 |
|---|---|---|---|---|---|---|---|---|
| The SCF and B's build (overlap to scf, seven steps) | device | 1.748 | 3.748 | 0.624 | 1.751 | 3.827 | 0.625 | 2.19 |
| The CASSCF | device | 11.328 | 21.273 | 14.141 | 8.669 | 16.963 | 10.761 | 1.96 |
| H̃'s point: h, B over every pair, F, the Hessian | device | 2.313 | 3.816 | 1.789 | 2.315 | 4.010 | 1.780 | 1.73 |
| rest: QD forward, H_eff | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| The forward builders: the shared arrays, the rest | device | 0.577 | 1.513 | 0.141 | 0.580 | 1.581 | 0.141 | 2.73 |
| Each root's `rdm3` | device | 0.317 | 0.504 | 0.007 | 0.316 | 0.505 | 0.006 | 1.60 |
| The pair's `trans_rdm3` | device | 0.106 | 0.148 | 0.004 | 0.106 | 0.147 | 0.002 | 1.39 |
| E[W]'s walk forward | device | 3.613 | 6.619 | 1.623 | 3.610 | 7.192 | 1.619 | 1.99 |
| The class walks backwards | mixed | 10.207 | 52.196 | 14.460 | 10.208 | 54.644 | 14.440 | 5.35 |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | device | 0.526 | 0.692 | 0.192 | 0.526 | 0.693 | 0.193 | 1.32 |
| The builders backwards | device | 0.261 | 5.127 | 0.514 | 0.260 | 5.345 | 0.514 | 20.56 |
| The RDM adjoints: `rdm3_adjoint` | device | 1.820 | 2.644 | 0.691 | 1.816 | 2.644 | 0.692 | 1.46 |
| E[W] backwards' zero of its outputs: h̄, ȳ, the bars and Λ's host rows | host loop | 0.000 | 1.410 | 0.000 | 0.000 | 1.452 | 0.000 |  |
| E[W] backwards' held forward arrays | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| E[W] backwards' walk targets | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| rest: E[W] backwards | host loop | 0.000 | 0.001 | 0.000 | 0.000 | 0.001 | 0.000 |  |
| The state's orbital source, z^c and Φ, right-hand side | device | 2.561 | 18.698 | 2.457 | 2.536 | 19.550 | 2.443 | 7.71 |
| The Lagrangian's Z-vector | device | 18.343 | 45.048 | 21.662 | 5.269 | 18.341 | 8.153 | 3.48 |
|   of it, the probe column (columns' share, no scope) | device | 3.461 | 8.500 | 4.087 | 0.000 | 0.000 | 0.000 |  |
| The Lagrangian's symmetry gate | device | 5.888 | 9.674 | 7.852 | 0.000 | 0.000 | 0.000 |  |
| h_PQ's orbital source, z^c and Φ, right-hand side | device | 1.702 | 9.902 | 1.863 | 1.688 | 10.676 | 1.861 | 6.32 |
| h_PQ's Z-vector | device | 8.067 | 20.003 | 9.486 | 3.153 | 10.122 | 4.529 | 3.21 |
|   of it, the probe column (columns' share, no scope) | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| h_PQ's symmetry gate | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| rest: h_PQ lagrangian | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| D^PT2's second forward walk of the diagonal pairs' kets | device | 0.523 | 0.713 | 0.057 | 0.543 | 0.691 | 0.058 | 1.27 |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | device | 0.049 | 0.063 | 0.058 | 0.049 | 0.062 | 0.058 |  |
| rest: lagrangian | host loop | 0.002 | 0.004 | 0.001 | 0.517 | 0.326 | 0.002 | 0.63 |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | host loop | 0.025 | 0.006 | 0.000 | 0.027 | 0.009 | 0.000 |  |
| The derivative passes' prelude: J/K at the point | device | 0.450 | 0.745 | 0.646 | 0.450 | 0.754 | 0.646 | 1.68 |
| The derivative pass, an adjoint each | mixed | 4.830 | 23.114 | 4.487 | 4.820 | 23.376 | 4.503 | 4.85 |
|   of it, the adjoint's RDMs | device | 0.330 | 0.387 | 0.368 | 0.331 | 0.387 | 0.372 | 1.17 |
|   of it, its J/K: broadcast | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
|   of it, its J/K: contract | device | 0.119 | 0.154 | 0.140 | 0.119 | 0.154 | 0.140 | 1.29 |
|   of it, its J/K: reduce | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
|   of it, the Fock, F + F_L | host loop | 0.004 | 0.006 | 0.004 | 0.004 | 0.006 | 0.004 |  |
|   of it, the store's assembly | host loop | 0.615 | 5.652 | 0.150 | 0.612 | 5.605 | 0.151 | 9.16 |
|   of it, the Coulomb vectors | device | 0.139 | 0.201 | 0.177 | 0.136 | 0.197 | 0.179 | 1.45 |
|   of it, pass two's rows of the store up | pinned copy | 0.063 | 5.392 | 0.314 | 0.066 | 5.496 | 0.314 | 83.27 |
|   of it, pass two's Γ gemms | device | 0.203 | 0.297 | 0.280 | 0.204 | 0.297 | 0.280 | 1.46 |
|   of it, the partner T^w = Cᵀ B C's transform | device | 0.050 | 2.169 | 0.171 | 0.050 | 2.202 | 0.170 | 44.04 |
|   of it, the fit's own scope (`upload`, `trsm`, `product`, `download`) | pinned copy | 1.064 | 6.110 | 2.068 | 1.065 | 6.193 | 2.079 | 5.82 |
|   The three-centre derivative kernels | device | 2.104 | 2.545 | 0.813 | 2.096 | 2.617 | 0.813 | 1.25 |
|   rest: pass, no scope (κ, the densities' gemms) | device | 0.140 | 0.200 | 0.001 | 0.139 | 0.221 | 0.001 | 1.59 |
| rest: df_gradient | host loop | 0.001 | 0.003 | 0.000 | 0.001 | 0.002 | 0.000 |  |
| densities | device | 0.001 | 0.002 | 0.000 | 0.001 | 0.002 | 0.000 |  |
| The one-electron gradient, host | host loop | 1.479 | 3.260 | 0.000 | 1.284 | 3.942 | 0.000 | 3.07 |
| The host sum: `gradient`'s metric terms | host loop | 0.182 | 0.249 | 0.000 | 0.185 | 0.316 | 0.000 | 1.71 |
| rest: gradient | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| The host sum: `nac`'s one-electron terms | host loop | 0.323 | 0.532 | 0.000 | 0.331 | 0.536 | 0.000 | 1.62 |
| rest: nac | host loop | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| **The steps' runs, summed** | | **77.241** | **231.708** | 82.755 | **51.009** | **187.711** | 53.024 | 3.68 |
| The steps' writes (`write`, outside their runs) | | 0.011 | 0.015 | | 0.060 | 12.001 | | 200.01 |
| **`execute`, the run's wall time** | | **77.037** | **231.341** | | **50.846** | **199.169** | | 3.92 |

The host side of the step, the rows marked host loop or pinned copy (the stage rows, the pass's rows above, walks.md's rows inside the class walks backwards and, on x86 alone, rhs.md's inside the right-hand sides, whose stage rows are marked device): host loops 3.047 s on the GH200 and 55.966 s on x86, pinned copies 1.171 s and 25.526 s, together 4.218 s and 81.492 s, 26.471 s of it rhs.md's. Its largest rows on x86:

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
