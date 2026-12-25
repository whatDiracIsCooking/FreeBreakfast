# The carried step on the workstation

One carried step (both QD states' PC-QD-NEVPT2 gradients and their coupling,
`README.md`, "The path") on each of milestone 146's stand-ins, and full
L-RSB's plan on both of this box's cards (#7110). The blocks between the
`ledger.py` comments are written by `ledger.py table --system <s>` and
`ledger.py plans`; the text around them is by hand.

- **The box:** a Ryzen 5900X (24 threads, 6 of them a run's,
  `host_compute_threads = 6`) shared with other builds, one RTX 3080 (10 GB,
  CUDA) and one gfx1200 (16 GB, HIP). Every run is one run, the release
  binary, under the card's lock, `sync_stages = true`. Seconds beside
  siblings' builds are noisy on the host side; the counts are the evidence.
- **Not comparable** with `redundancy.md`'s seconds: these cards do not stand
  in for an H100's.

## The systems

| `--system` | Reference | x₀ | x₁ | Cap |
|---|---|---|---|---|
| `decapentaene` | SA2-CAS(10,10), `converged.toml` | `tests/data/decapentaene.xyz` | `moved.xyz`, one atom moved 0.02 bohr | default |
| `lrsb-cas10` | SA2-CAS(10,10) from the CAS(12,12) run's natural orbitals | `261213/LRSB_S1_trans.xyz` | `md_step/lrsb_md.xyz`, one 0.5 fs step, the largest atomic move 0.026 Å | 8000 MiB |
| `lrsb-cas8` | SA2-CAS(8,8), the same way | the same | the same | 8000 MiB |
| `psb3` | SA3-CAS(6,6), `psb3_converged.toml` | `close0.xyz`, CASSCF gap 6.0e-2 hartree | `close1.xyz`, gap 1.3e-2 hartree, the largest atomic move 0.12 Å | default |

- Every basis is cc-pVDZ with cc-pVDZ-JKFIT. The L-RSB geometry has 530 AOs
  and 2578 aux functions at every active space.
- **`lrsb-cas10` has not run yet:** the harness takes it, and its runs and
  its rows here are #7131's.
- **PSB3's step is a long one:** its largest atomic move is 4.7 times
  L-RSB's MD step's, so its iteration counts are not an MD step's. The two
  points are the pair of `psb3_meci/geoms/` farthest from the intersection.
- **The L-RSB start.** `261213/probe/`'s configs name no start,
  and their CAS(12,12) run needed a π start of its own
  (`261213/build_start.py`). `workstation.py` turns
  `261213/02_energy/out`'s active orbitals to their state-averaged natural
  orbitals and takes the middle 10 or 8.

## One step a system

`cold`'s counts are in `workstation.json`. A launch is not counted: no layer
of the binary counts one. "Blocked" is the host's time in a sync. The sampled
peak is the whole card's, every 0.1 s, so it holds the desktop's memory and
the process's context, modules and kernel stacks, which no plan counts.

<!-- ledger.py: summary -->

| `step` | Decapentaene SA2-CAS(10,10), RTX 3080 | The L-RSB geometry at SA2-CAS(8,8), RTX 3080 | PSB3 SA3-CAS(6,6), QD states 0 and 1, RTX 3080 |
|---|---:|---:|---:|
| The steps' runs, s | 27.23 | 692.44 | 6.06 |
| `execute`, s | 27.21 | 692.27 | 6.70 |
| Blocked in a sync, s | 22.27 | 646.75 | 4.38 |
| Device peak, planned (the plan's total) of the cap | 4.76 GiB of 4.77 GiB | 7.79 GiB of 7.81 GiB | 1.30 GiB of 4.76 GiB |
| Device peak, sampled, MiB (in use before the run) | 6415 (630) | 9452 (524) | 2883 (635) |
| CASSCF macro iterations | 3 | 4 | 6 |
| CASSCF orbital Hessian products | 9 | 23 | 48 |
| CASSCF J/K calls | 49 | 127 | 149 |
| CASSCF sigmas in its CI-response solves | 544 | 1244 | 2809 |
| Z-vector products, state 0, state 1, h_PQ (probe) | 6, 7, 7 (0) | 13, 13, 16 (0) | 25, 25, 31 (0) |
| Z-vector sigmas in its CI-response solves | 1499 | 2485 | 4625 |
| J/K passes, the whole run | 150 | 291 | 371 |
| Syncs, the whole run | 9494 | 98697 | 13187 |
| Load average at the start | 7.4 | 2.6 | 7.1 |
| Commit | `f1f255547` | `f1f255547` | `f1f255547` |

<!-- end: summary -->

**Reading it:**

- **Size a run from its geometry, not its active space.** The L-RSB geometry
  at CAS(8,8) is 25 times decapentaene's CAS(10,10): 692 s against 27 s. Its
  `earlier`, `previous`, `step` and `cold` held the card for 796, 730, 701 and
  852 s, so a four-run path is about 51 minutes of the card.
- **The step is card-bound on every stand-in:** 93 % of the L-RSB runs'
  seconds are blocked in a sync, 82 % of decapentaene's and 72 % of PSB3's.
- **At L-RSB's size the class walks backwards lead:** 306 s, 44 % of the
  step. Of it 217 s is waits inside 4090 fetches of B's rows and 70 s is the
  drains of Λ's, since this card's plan keeps no row of B in the MO basis
  (`BMoCorners` 0 units) and 41 of Λ's 89 core rows. A wait holds the kernels
  queued before the copy too, so these seconds do not say how much is the
  bus. #7114's utilisation samples can. Decapentaene's walks are 26 % and PSB3's 25 %, most of them the
  classes' own reverse.
- **The carried start holds.** The Z-vectors take 13, 13 and 16 products
  against `cold`'s 33, 33 and 35 and a 16-product probe at the L-RSB
  geometry.
- **The rest row is close to its bar at the L-RSB geometry:** 0.98 s of the
  1 s. It is 0.57 s of host work before E[W] backwards' walk, in `cold` too,
  which `scopes_5410.patch` names (it still applies), and 0.41 s in the
  Lagrangian before its first scope, in `step` alone.

## Full L-RSB's plan

`--budget-only` of `../step_tolerances/carried_step.toml` on each card, at its
default cap (the free memory less 4 GiB) and at `device_cap_mib = 8000`,
nothing run. The path's two earlier points are zero-filled stand-ins at the
shapes setup names (`../device_lambda/sizing.py`'s), which no byte of a plan
reads.

- **The step's least is 7.46 GiB:** the outputs, the packed scratch
  (`nevpt2_response`'s 6.14 GiB) and the BLAS workspace. The 3080's default
  cap is 4.87 GiB, so its plan is refused. The claims take none of that
  7.46 GiB.
- **At 8000 MiB both cards accept the same plan**, with 364 MiB left for the
  claims: 13 % of B's AO rows, and no row of Λ, B in the MO basis or the Γ
  stores.
- **The gfx1200 at its default cap** holds B's AO rows whole and 48 of Λ's 87
  core rows. Even there, every claim after `LambdaCore` is given nothing.

<!-- ledger.py: plans -->

| Device 0 | RTX 3080, default | RTX 3080, 8000 | gfx1200, default | gfx1200, 8000 |
|---|---:|---:|---:|---:|
| **The plan** | **REFUSED** | **accepted** | **accepted** | **accepted** |
| outputs (sum) | 1.19 GiB | 1.19 GiB | 1.19 GiB | 1.19 GiB |
| scratch (packed) | 6.14 GiB | 6.14 GiB | 6.14 GiB | 6.14 GiB |
| blas workspace | 128.00 MiB | 128.00 MiB | 128.00 MiB | 128.00 MiB |
| remainder | 0 B | 364.18 MiB | 4.18 GiB | 364.18 MiB |
| total | 7.46 GiB | 7.81 GiB | 11.63 GiB | 7.81 GiB |
| cap used | 4.87 GiB | 7.81 GiB | 11.65 GiB | 7.81 GiB |

| Claim, in rank order | Step | RTX 3080, default | RTX 3080, 8000 | gfx1200, default | gfx1200, 8000 |
|---|---|---:|---:|---:|---:|
| `EriRows` | eri | 0 of 2578, 0 B | 338 of 2578, 364.18 MiB | 2578 of 2578, 2.71 GiB | 338 of 2578, 364.18 MiB |
| `LambdaCore` | nevpt2_response | 0 of 87, 0 B | 0 of 87, 0 B | 48 of 87, 1.47 GiB | 0 of 87, 0 B |
| `BMoCorners` | nevpt2_response | 0 of 518, 0 B | 0 of 518, 0 B | 0 of 518, 0 B | 0 of 518, 0 B |
| `BMoWhole` | nevpt2_response | 0 of 1, 0 B | 0 of 1, 0 B | 0 of 1, 0 B | 0 of 1, 0 B |
| `GammaStores` | df_gradient | 0 of 530, 0 B | 0 of 530, 0 B | 0 of 530, 0 B | 0 of 530, 0 B |
| `LambdaRest` | nevpt2_response | 0 of 443, 0 B | 0 of 443, 0 B | 0 of 443, 0 B | 0 of 443, 0 B |

<!-- end: plans -->

## The stages

<!-- ledger.py: decapentaene -->

### Decapentaene SA2-CAS(10,10)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s | share |
|---|---:|---:|---:|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 1 | 0.984 | 0.550 | 1 | 0.844 | 0.555 | 3.1 % |
| The CASSCF | 1 | 3.382 | 3.138 | 1 | 2.461 | 2.252 | 9.0 % |
| H̃'s point: h, B over every pair, F, the Hessian | 1 | 0.409 | 0.366 | 1 | 0.396 | 0.355 | 1.5 % |
| rest: QD forward, H_eff | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| The forward builders: the shared arrays, the rest | 1 | 0.069 | 0.034 | 1 | 0.069 | 0.034 | 0.3 % |
| Each root's `rdm3` | 1 | 0.557 | 0.279 | 1 | 0.547 | 0.277 | 2.0 % |
| The pair's `trans_rdm3` | 1 | 0.128 | 0.125 | 1 | 0.122 | 0.119 | 0.4 % |
| E[W]'s walk forward | 1 | 1.175 | 0.594 | 1 | 1.143 | 0.578 | 4.2 % |
| The class walks backwards | 2 | 7.125 | 5.009 | 2 | 6.950 | 4.881 | 25.5 % |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 2 | 0.572 | 0.571 | 2 | 0.566 | 0.565 | 2.1 % |
| The builders backwards | 3 | 0.232 | 0.120 | 3 | 0.232 | 0.119 | 0.9 % |
| The RDM adjoints: `rdm3_adjoint` | 3 | 3.213 | 3.211 | 3 | 3.159 | 3.157 | 11.6 % |
| E[W] backwards' zero of its outputs: h̄, ȳ, the bars and Λ's host rows | | | | | | | 0.0 % |
| E[W] backwards' held forward arrays | | | | | | | 0.0 % |
| E[W] backwards' walk targets | | | | | | | 0.0 % |
| rest: E[W] backwards | 2 | 0.029 | 0.000 | 2 | 0.028 | 0.000 | 0.1 % |
| The state's orbital source, z^c and Φ, right-hand side | 10 | 1.526 | 1.373 | 10 | 1.500 | 1.346 | 5.5 % |
| The Lagrangian's Z-vector | 2 | 7.889 | 7.046 | 2 | 2.505 | 2.350 | 9.2 % |
| The Lagrangian's symmetry gate | 2 | 2.186 | 2.082 | 2 | 0.000 | 0.000 | 0.0 % |
| h_PQ's orbital source, z^c and Φ, right-hand side | 5 | 0.895 | 0.814 | 5 | 0.889 | 0.807 | 3.3 % |
| h_PQ's Z-vector | 1 | 2.876 | 2.689 | 1 | 1.344 | 1.260 | 4.9 % |
| h_PQ's symmetry gate | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| rest: h_PQ lagrangian | 1 | 0.164 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| D^PT2's second forward walk of the diagonal pairs' kets | 1 | 0.503 | 0.159 | 1 | 0.501 | 0.158 | 1.8 % |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 2 | 0.155 | 0.155 | 2 | 0.156 | 0.155 | 0.6 % |
| rest: lagrangian | 1 | 0.001 | 0.001 | 1 | 0.025 | 0.001 | 0.1 % |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1 | 0.033 | 0.000 | 1 | 0.033 | 0.000 | 0.1 % |
| The derivative passes' prelude: J/K at the point | 1 | 0.163 | 0.157 | 1 | 0.167 | 0.161 | 0.6 % |
| The derivative pass, an adjoint each | 1 | 3.339 | 3.090 | 1 | 3.388 | 3.136 | 12.4 % |
| rest: df_gradient | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| densities | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| The one-electron gradient, host | 1 | 0.153 | 0.000 | 1 | 0.156 | 0.000 | 0.6 % |
| The host sum: `gradient`'s metric terms | 2 | 0.017 | 0.000 | 2 | 0.015 | 0.000 | 0.1 % |
| rest: gradient | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| The host sum: `nac`'s one-electron terms | 1 | 0.028 | 0.000 | 1 | 0.029 | 0.000 | 0.1 % |
| rest: nac | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| **Sum** | | **37.804** | **31.561** | | **27.227** | **22.265** | |

Acceptance, RTX 3080:

- `cold`: the named rows sum to the steps' runs within 0.226 s (the rest rows), against 1.0 s: pass
- `step`: the named rows sum to the steps' runs within 0.086 s (the rest rows), against 1.0 s: pass
- `cold`: the derivative pass's three rows sum to its 3.339 s within 0.017 s (its rest row), against 1.0 s: pass
- `step`: the derivative pass's three rows sum to its 3.388 s within 0.017 s (its rest row), against 1.0 s: pass
- `step`'s QD energies [-386.96211255253604, -386.796776359213] against `cold`'s [-386.96211255278894, -386.7967763592588]: max |ΔE| 2.53e-10 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- `step`'s gradients, both states, against `cold`'s: max |Δg| 1.46e-07 hartree/bohr against 1e-06: pass
- `step`'s coupling against `cold`'s, its sign aligned (same): largest |Δ| 8.21e-08 of `cold`'s largest component, 3.2777e-01, against 1e-06: pass

<!-- end: decapentaene -->

<!-- ledger.py: psb3 -->

### PSB3 SA3-CAS(6,6), QD states 0 and 1

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s | share |
|---|---:|---:|---:|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 1 | 0.533 | 0.231 | 1 | 0.367 | 0.204 | 6.1 % |
| The CASSCF | 1 | 2.241 | 1.080 | 1 | 1.499 | 1.066 | 24.7 % |
| H̃'s point: h, B over every pair, F, the Hessian | 1 | 0.061 | 0.050 | 1 | 0.062 | 0.050 | 1.0 % |
| rest: QD forward, H_eff | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| The forward builders: the shared arrays, the rest | 1 | 0.018 | 0.008 | 1 | 0.017 | 0.008 | 0.3 % |
| Each root's `rdm3` | 1 | 0.002 | 0.001 | 1 | 0.002 | 0.001 | 0.0 % |
| The pair's `trans_rdm3` | 1 | 0.002 | 0.001 | 1 | 0.002 | 0.001 | 0.0 % |
| E[W]'s walk forward | 1 | 0.322 | 0.210 | 1 | 0.321 | 0.212 | 5.3 % |
| The class walks backwards | 2 | 1.511 | 1.133 | 2 | 1.511 | 1.141 | 24.9 % |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 2 | 0.004 | 0.002 | 2 | 0.004 | 0.002 | 0.1 % |
| The builders backwards | 3 | 0.016 | 0.010 | 3 | 0.015 | 0.011 | 0.2 % |
| The RDM adjoints: `rdm3_adjoint` | 3 | 0.006 | 0.005 | 3 | 0.006 | 0.005 | 0.1 % |
| E[W] backwards' zero of its outputs: h̄, ȳ, the bars and Λ's host rows | | | | | | | 0.0 % |
| E[W] backwards' held forward arrays | | | | | | | 0.0 % |
| E[W] backwards' walk targets | | | | | | | 0.0 % |
| rest: E[W] backwards | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 0.0 % |
| The state's orbital source, z^c and Φ, right-hand side | 10 | 0.166 | 0.157 | 10 | 0.165 | 0.157 | 2.7 % |
| The Lagrangian's Z-vector | 2 | 2.010 | 1.036 | 2 | 0.796 | 0.558 | 13.1 % |
| The Lagrangian's symmetry gate | 2 | 0.297 | 0.258 | 2 | 0.000 | 0.000 | 0.0 % |
| h_PQ's orbital source, z^c and Φ, right-hand side | 5 | 0.105 | 0.099 | 5 | 0.106 | 0.100 | 1.8 % |
| h_PQ's Z-vector | 1 | 0.688 | 0.474 | 1 | 0.473 | 0.340 | 7.8 % |
| h_PQ's symmetry gate | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| rest: h_PQ lagrangian | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| D^PT2's second forward walk of the diagonal pairs' kets | 1 | 0.112 | 0.094 | 1 | 0.112 | 0.094 | 1.8 % |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 2 | 0.009 | 0.008 | 2 | 0.009 | 0.008 | 0.1 % |
| rest: lagrangian | 1 | 0.000 | 0.000 | 1 | 0.005 | 0.000 | 0.1 % |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1 | 0.010 | 0.000 | 1 | 0.010 | 0.000 | 0.2 % |
| The derivative passes' prelude: J/K at the point | 1 | 0.025 | 0.022 | 1 | 0.023 | 0.021 | 0.4 % |
| The derivative pass, an adjoint each | 1 | 0.464 | 0.394 | 1 | 0.467 | 0.398 | 7.7 % |
| rest: df_gradient | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| densities | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| The one-electron gradient, host | 1 | 0.058 | 0.000 | 1 | 0.060 | 0.000 | 1.0 % |
| The host sum: `gradient`'s metric terms | 2 | 0.008 | 0.000 | 2 | 0.012 | 0.000 | 0.2 % |
| rest: gradient | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| The host sum: `nac`'s one-electron terms | 1 | 0.013 | 0.000 | 1 | 0.013 | 0.000 | 0.2 % |
| rest: nac | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| **Sum** | | **8.683** | **5.273** | | **6.057** | **4.379** | |

Acceptance, RTX 3080:

- `cold`: the named rows sum to the steps' runs within 0.011 s (the rest rows), against 1.0 s: pass
- `step`: the named rows sum to the steps' runs within 0.016 s (the rest rows), against 1.0 s: pass
- `cold`: the derivative pass's three rows sum to its 0.464 s within 0.007 s (its rest row), against 1.0 s: pass
- `step`: the derivative pass's three rows sum to its 0.467 s within 0.007 s (its rest row), against 1.0 s: pass
- `step`'s QD energies [-248.9504460491589, -248.9108214458905, -248.78184204694162] against `cold`'s [-248.9504460491267, -248.91082144591692, -248.78184204696984]: max |ΔE| 3.22e-11 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- `step`'s gradients, both states, against `cold`'s: max |Δg| 5.37e-08 hartree/bohr against 1e-06: pass
- `step`'s coupling against `cold`'s, its sign aligned (same): largest |Δ| 5.70e-08 of `cold`'s largest component, 4.1549e-01, against 1e-06: pass

<!-- end: psb3 -->

<!-- ledger.py: lrsb-cas8 -->

### The L-RSB geometry at SA2-CAS(8,8)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s | share |
|---|---:|---:|---:|---:|---:|---:|---:|
| The SCF and B's build (overlap to scf, seven steps) | 1 | 19.958 | 16.111 | 1 | 19.708 | 15.904 | 2.8 % |
| The CASSCF | 1 | 64.220 | 63.116 | 1 | 49.096 | 48.181 | 7.1 % |
| H̃'s point: h, B over every pair, F, the Hessian | 1 | 11.657 | 10.870 | 1 | 11.615 | 10.844 | 1.7 % |
| rest: QD forward, H_eff | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| The forward builders: the shared arrays, the rest | 1 | 1.281 | 0.598 | 1 | 1.288 | 0.598 | 0.2 % |
| Each root's `rdm3` | 1 | 0.019 | 0.017 | 1 | 0.019 | 0.017 | 0.0 % |
| The pair's `trans_rdm3` | 1 | 0.006 | 0.005 | 1 | 0.006 | 0.005 | 0.0 % |
| E[W]'s walk forward | 1 | 51.943 | 49.366 | 1 | 51.540 | 49.111 | 7.4 % |
| The class walks backwards | 2 | 307.197 | 291.825 | 2 | 306.019 | 290.832 | 44.2 % |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 2 | 0.011 | 0.010 | 2 | 0.011 | 0.010 | 0.0 % |
| The builders backwards | 3 | 4.704 | 2.325 | 3 | 4.649 | 2.313 | 0.7 % |
| The RDM adjoints: `rdm3_adjoint` | 3 | 0.083 | 0.082 | 3 | 0.083 | 0.082 | 0.0 % |
| E[W] backwards' zero of its outputs: h̄, ȳ, the bars and Λ's host rows | | | | | | | 0.0 % |
| E[W] backwards' held forward arrays | | | | | | | 0.0 % |
| E[W] backwards' walk targets | | | | | | | 0.0 % |
| rest: E[W] backwards | 2 | 0.564 | 0.000 | 2 | 0.569 | 0.000 | 0.1 % |
| The state's orbital source, z^c and Φ, right-hand side | 10 | 53.338 | 49.992 | 10 | 53.573 | 50.135 | 7.7 % |
| The Lagrangian's Z-vector | 2 | 114.883 | 113.257 | 2 | 40.845 | 40.303 | 5.9 % |
| The Lagrangian's symmetry gate | 2 | 30.970 | 30.032 | 2 | 0.000 | 0.000 | 0.0 % |
| h_PQ's orbital source, z^c and Φ, right-hand side | 5 | 29.507 | 27.445 | 5 | 29.154 | 27.456 | 4.2 % |
| h_PQ's Z-vector | 1 | 51.405 | 50.228 | 1 | 24.474 | 24.174 | 3.5 % |
| h_PQ's symmetry gate | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| rest: h_PQ lagrangian | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| D^PT2's second forward walk of the diagonal pairs' kets | 1 | 0.560 | 0.439 | 1 | 0.529 | 0.410 | 0.1 % |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 2 | 0.723 | 0.721 | 2 | 0.725 | 0.723 | 0.1 % |
| rest: lagrangian | 1 | 0.004 | 0.002 | 1 | 0.411 | 0.002 | 0.1 % |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 1 | 0.003 | 0.000 | 1 | 0.003 | 0.000 | 0.0 % |
| The derivative passes' prelude: J/K at the point | 1 | 2.570 | 2.516 | 1 | 2.563 | 2.531 | 0.4 % |
| The derivative pass, an adjoint each | 1 | 95.572 | 84.981 | 1 | 93.024 | 83.120 | 13.4 % |
| rest: df_gradient | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| densities | 1 | 0.002 | 0.000 | 1 | 0.001 | 0.000 | 0.0 % |
| The one-electron gradient, host | 1 | 2.024 | 0.000 | 1 | 2.160 | 0.000 | 0.3 % |
| The host sum: `gradient`'s metric terms | 2 | 0.137 | 0.000 | 2 | 0.144 | 0.000 | 0.0 % |
| rest: gradient | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| The host sum: `nac`'s one-electron terms | 1 | 0.221 | 0.000 | 1 | 0.233 | 0.000 | 0.0 % |
| rest: nac | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 0.0 % |
| **Sum** | | **843.561** | **793.938** | | **692.445** | **646.751** | |

Acceptance, RTX 3080:

- `cold`: the named rows sum to the steps' runs within 0.570 s (the rest rows), against 1.0 s: pass
- `step`: the named rows sum to the steps' runs within 0.983 s (the rest rows), against 1.0 s: pass
- `cold`: the derivative pass's three rows sum to its 95.572 s within 0.155 s (its rest row), against 1.0 s: pass
- `step`: the derivative pass's three rows sum to its 93.024 s within 0.156 s (its rest row), against 1.0 s: pass
- `step`'s QD energies [-987.595412968773, -987.5276220295107] against `cold`'s [-987.5954129680769, -987.5276220290534]: max |ΔE| 6.96e-10 hartree, not gated (the CASSCFs stop at two points within conv_tol_grad)
- `step`'s gradients, both states, against `cold`'s: max |Δg| 6.13e-08 hartree/bohr against 1e-06: pass
- `step`'s coupling against `cold`'s, its sign aligned (flipped): largest |Δ| 9.41e-08 of `cold`'s largest component, 4.0500e-01, against 1e-06: pass

<!-- end: lrsb-cas8 -->

## Verdict

This page measures the base and tries no lever, so no row is ported.

| Row | Verdict |
|---|---|
| Decapentaene, PSB3 and the L-RSB geometry at CAS(8,8) on the 3080 | usable: every acceptance line passes, at 29, 7 and 701 s of the card a step |
| The L-RSB geometry at CAS(10,10) | not settled here: #7131 runs it |
| Full L-RSB on the 3080 | plans only with a written cap: 7.46 GiB is its least, over the default cap's 4.87 GiB |
| Full L-RSB on the gfx1200 | plans at the default cap |

HIP ran nothing but the plans.
