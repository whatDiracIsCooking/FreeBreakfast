# The right-hand sides, inside

Written by `ledger.py rhs` from `runs/` (`README.md` says how they were
run): the inside of `redundancy.md`'s stage "The right-hand sides", each
state's and h_PQ's `orbital source`, `z^c`, `z^c adjoint` and `right-hand
side` under `nevpt2_response › lagrangian` (h_PQ's under `h_PQ
lagrangian`), for the carried step (`step`) and `cold`. One row a scope
under them, at its own time (its total less its children's), the scope's
path written down to it; a root with no scope under it (`z^c`) is a row
whole. "rest:" is the roots' own time, which no row covers. Waits are the
host's time blocked in a sync inside the row, its own. The scopes under
`orbital source` and `z^c adjoint` are `trace` scopes (#5412); the J/K
pass's under `right-hand side` are the J/K call's own. A trace scope times
the host, so a device contraction's row is its enqueue, and its device
time lands in the next copy's waits.

#5412's runs: one H100 PCIe 80GB behind an x86 host, the card's lock held,
the release binary at b9527b899 with #5412's scopes, one run each of
`step` and `cold`; `earlier` and `previous` are #5411's, at 391cff945.
redundancy.md's 12.7 s for L-RSB's step is #4986's GH200's, and the
acceptance applies its form, the rows summing to the total within the rest
row's 1 s, to this card's total.

The row that scales with `[nevpt2] tile_mib` is `orbital source › D, Λ
back-transformed against B`. On a host Λ, each `EriManager::lambda` call
takes `tile_mib` of Λ's columns (`adjoint::rows(tile_bytes, n_aux n_mo,
n_mo)`). The ERI buffer then holds fewer aux rows a batch beside the
wider slab, and the host's staging loop reads every column's run of those
rows, so a wider tile means more batches and shorter contiguous runs over
the same bytes. #4896 measured that row 2.2–2.6× slower at 512 MiB and up
than at 256.

### Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT

| Row (own time) | What it is | `cold` calls | `cold` s | `cold` waits s | `step` calls | `step` s | `step` waits s |
|---|---|---|---|---|---|---|---|
| the state's orbital source › D, Λ back-transformed against B | a host loop: `EriManager::lambda`, the J/K call's shape, whose host stages each aux batch's rows of Λ's slab, (Q, r, l) to (r, Q, l), and B's rows that are not resident, its gathers and two gemms enqueued behind them | 8 | 0.595 | 0.022 | 8 | 0.619 | 0.022 |
| the state's orbital source › D up, X and A | a copy, two gemms and a permute | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| the state's z^c |  | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › γ and D | the roots' γ, a copy down and up, D on the host | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › B's rows gathered, a host loop | a host loop | 6 | 0.122 | 0.000 | 6 | 0.125 | 0.000 |
| the state's z^c adjoint › B's rows up | a copy | 6 | 0.012 | 0.011 | 6 | 0.013 | 0.011 |
| the state's z^c adjoint › the batch's contractions | a device contraction, enqueued | 6 | 0.002 | 0.000 | 6 | 0.003 | 0.000 |
| the state's z^c adjoint › Λ^Φ down | a copy, the batch's contractions' device time in its waits | 6 | 0.022 | 0.022 | 6 | 0.021 | 0.021 |
| the state's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | a host loop | 6 | 0.107 | 0.000 | 6 | 0.109 | 0.000 |
| the state's z^c adjoint › 𝒲 and Φ down, the sigma's operator | a copy, the operator on the host | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › y^c | a sigma, a device contraction | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's right-hand side › broadcast | the J/K pass | 6 | 0.005 | 0.004 | 6 | 0.005 | 0.005 |
| the state's right-hand side › contract | the J/K pass | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 |
| the state's right-hand side › contract › rows of B | the J/K pass | 12 | 0.005 | 0.003 | 12 | 0.005 | 0.003 |
| the state's right-hand side › contract › half-transform | the J/K pass | 8 | 0.001 | 0.001 | 8 | 0.001 | 0.001 |
| the state's right-hand side › contract › J | the J/K pass | 456 | 0.044 | 0.040 | 456 | 0.045 | 0.040 |
| the state's right-hand side › contract › K | the J/K pass | 8 | 0.001 | 0.001 | 8 | 0.001 | 0.001 |
| the state's right-hand side › reduce | the J/K pass | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 |
| the state's right-hand side › transform | the J/K pass | 2 | 0.008 | 0.002 | 2 | 0.008 | 0.002 |
| h_PQ's orbital source › D, Λ back-transformed against B | a host loop: `EriManager::lambda`, the J/K call's shape, whose host stages each aux batch's rows of Λ's slab, (Q, r, l) to (r, Q, l), and B's rows that are not resident, its gathers and two gemms enqueued behind them | 4 | 0.319 | 0.011 | 4 | 0.289 | 0.011 |
| h_PQ's orbital source › D up, X and A | a copy, two gemms and a permute | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| h_PQ's z^c |  | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › γ and D | the roots' γ, a copy down and up, D on the host | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › B's rows gathered, a host loop | a host loop | 3 | 0.059 | 0.000 | 3 | 0.059 | 0.000 |
| h_PQ's z^c adjoint › B's rows up | a copy | 3 | 0.006 | 0.006 | 3 | 0.006 | 0.006 |
| h_PQ's z^c adjoint › the batch's contractions | a device contraction, enqueued | 3 | 0.001 | 0.000 | 3 | 0.001 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ down | a copy, the batch's contractions' device time in its waits | 3 | 0.011 | 0.011 | 3 | 0.011 | 0.011 |
| h_PQ's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | a host loop | 3 | 0.053 | 0.000 | 3 | 0.048 | 0.000 |
| h_PQ's z^c adjoint › 𝒲 and Φ down, the sigma's operator | a copy, the operator on the host | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › y^c | a sigma, a device contraction | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's right-hand side › broadcast | the J/K pass | 6 | 0.002 | 0.002 | 6 | 0.003 | 0.003 |
| h_PQ's right-hand side › contract | the J/K pass | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 |
| h_PQ's right-hand side › contract › rows of B | the J/K pass | 12 | 0.005 | 0.003 | 12 | 0.004 | 0.003 |
| h_PQ's right-hand side › contract › half-transform | the J/K pass | 8 | 0.001 | 0.001 | 8 | 0.001 | 0.001 |
| h_PQ's right-hand side › contract › J | the J/K pass | 456 | 0.044 | 0.040 | 456 | 0.043 | 0.041 |
| h_PQ's right-hand side › contract › K | the J/K pass | 8 | 0.001 | 0.001 | 8 | 0.001 | 0.001 |
| h_PQ's right-hand side › reduce | the J/K pass | 6 | 0.001 | 0.000 | 6 | 0.000 | 0.000 |
| h_PQ's right-hand side › transform | the J/K pass | 2 | 0.008 | 0.002 | 2 | 0.007 | 0.002 |
| rest: the roots' own, no scope under them | | | 0.021 | | | 0.020 | |
| **The right-hand sides** | | 15 | **1.463** | | 15 | **1.455** | |

The three rows that lead in the step, what each is:

- the state's orbital source › D, Λ back-transformed against B: 0.619 s, 0.022 s of it waits, over 8 calls. a host loop: `EriManager::lambda`, the J/K call's shape, whose host stages each aux batch's rows of Λ's slab, (Q, r, l) to (r, Q, l), and B's rows that are not resident, its gathers and two gemms enqueued behind them.
- h_PQ's orbital source › D, Λ back-transformed against B: 0.289 s, 0.011 s of it waits, over 4 calls. a host loop: `EriManager::lambda`, the J/K call's shape, whose host stages each aux batch's rows of Λ's slab, (Q, r, l) to (r, Q, l), and B's rows that are not resident, its gathers and two gemms enqueued behind them.
- the state's z^c adjoint › B's rows gathered, a host loop: 0.125 s, 0.000 s of it waits, over 6 calls. a host loop.

Acceptance (`ledger.py rhs`' check):

- `cold`: the named rows sum to the right-hand sides' 1.463 s within 0.021 s (the rest row), against 1.0 s: pass
- `step`: the named rows sum to the right-hand sides' 1.455 s within 0.020 s (the rest row), against 1.0 s: pass
- `cold`: QD energies [-386.96211255278865, -386.796776359259] against redundancy.md's [-386.9621125527893, -386.7967763592577]: max |ΔE| 1.31e-12 hartree against 1e-10: pass
- `step`: QD energies [-386.9621125525369, -386.79677635919865] against redundancy.md's [-386.9621125525372, -386.7967763591976]: max |ΔE| 1.02e-12 hartree against 1e-10: pass

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT

| Row (own time) | What it is | `cold` calls | `cold` s | `cold` waits s | `step` calls | `step` s | `step` waits s |
|---|---|---|---|---|---|---|---|
| the state's orbital source › D, Λ back-transformed against B | a host loop: `EriManager::lambda`, the J/K call's shape, whose host stages each aux batch's rows of Λ's slab, (Q, r, l) to (r, Q, l), and B's rows that are not resident, its gathers and two gemms enqueued behind them | 92 | 24.889 | 0.238 | 92 | 24.983 | 0.198 |
| the state's orbital source › D up, X and A | a copy, two gemms and a permute | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| the state's z^c |  | 2 | 0.002 | 0.000 | 2 | 0.002 | 0.000 |
| the state's z^c adjoint › γ and D | the roots' γ, a copy down and up, D on the host | 2 | 0.008 | 0.007 | 2 | 0.008 | 0.007 |
| the state's z^c adjoint › B's rows gathered, a host loop | a host loop | 88 | 3.449 | 0.000 | 88 | 3.476 | 0.000 |
| the state's z^c adjoint › B's rows up | a copy | 88 | 0.224 | 0.209 | 88 | 0.224 | 0.209 |
| the state's z^c adjoint › the batch's contractions | a device contraction, enqueued | 88 | 0.028 | 0.000 | 88 | 0.029 | 0.000 |
| the state's z^c adjoint › Λ^Φ down | a copy, the batch's contractions' device time in its waits | 88 | 0.499 | 0.497 | 88 | 0.498 | 0.496 |
| the state's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | a host loop | 88 | 2.626 | 0.000 | 88 | 2.681 | 0.000 |
| the state's z^c adjoint › 𝒲 and Φ down, the sigma's operator | a copy, the operator on the host | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › y^c | a sigma, a device contraction | 2 | 0.001 | 0.000 | 2 | 0.001 | 0.000 |
| the state's right-hand side › broadcast | the J/K pass | 6 | 0.086 | 0.086 | 6 | 0.085 | 0.085 |
| the state's right-hand side › contract | the J/K pass | 6 | 0.005 | 0.000 | 6 | 0.006 | 0.000 |
| the state's right-hand side › contract › rows of B | the J/K pass | 156 | 0.074 | 0.064 | 156 | 0.077 | 0.064 |
| the state's right-hand side › contract › half-transform | the J/K pass | 88 | 0.026 | 0.025 | 88 | 0.027 | 0.025 |
| the state's right-hand side › contract › J | the J/K pass | 10784 | 1.191 | 1.113 | 10784 | 1.199 | 1.105 |
| the state's right-hand side › contract › K | the J/K pass | 88 | 0.022 | 0.021 | 88 | 0.022 | 0.021 |
| the state's right-hand side › reduce | the J/K pass | 6 | 0.001 | 0.001 | 6 | 0.002 | 0.000 |
| the state's right-hand side › transform | the J/K pass | 2 | 0.099 | 0.036 | 2 | 0.105 | 0.034 |
| h_PQ's orbital source › D, Λ back-transformed against B | a host loop: `EriManager::lambda`, the J/K call's shape, whose host stages each aux batch's rows of Λ's slab, (Q, r, l) to (r, Q, l), and B's rows that are not resident, its gathers and two gemms enqueued behind them | 46 | 9.539 | 0.148 | 46 | 10.989 | 0.122 |
| h_PQ's orbital source › D up, X and A | a copy, two gemms and a permute | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| h_PQ's z^c |  | 1 | 0.001 | 0.000 | 1 | 0.001 | 0.000 |
| h_PQ's z^c adjoint › γ and D | the roots' γ, a copy down and up, D on the host | 1 | 0.004 | 0.004 | 1 | 0.004 | 0.004 |
| h_PQ's z^c adjoint › B's rows gathered, a host loop | a host loop | 44 | 1.565 | 0.000 | 44 | 1.714 | 0.000 |
| h_PQ's z^c adjoint › B's rows up | a copy | 44 | 0.111 | 0.105 | 44 | 0.112 | 0.105 |
| h_PQ's z^c adjoint › the batch's contractions | a device contraction, enqueued | 44 | 0.013 | 0.000 | 44 | 0.015 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ down | a copy, the batch's contractions' device time in its waits | 44 | 0.251 | 0.250 | 44 | 0.248 | 0.247 |
| h_PQ's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | a host loop | 44 | 1.248 | 0.000 | 44 | 1.368 | 0.000 |
| h_PQ's z^c adjoint › 𝒲 and Φ down, the sigma's operator | a copy, the operator on the host | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › y^c | a sigma, a device contraction | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's right-hand side › broadcast | the J/K pass | 6 | 0.042 | 0.042 | 6 | 0.042 | 0.042 |
| h_PQ's right-hand side › contract | the J/K pass | 6 | 0.006 | 0.000 | 6 | 0.006 | 0.000 |
| h_PQ's right-hand side › contract › rows of B | the J/K pass | 156 | 0.078 | 0.064 | 156 | 0.075 | 0.064 |
| h_PQ's right-hand side › contract › half-transform | the J/K pass | 88 | 0.027 | 0.025 | 88 | 0.026 | 0.025 |
| h_PQ's right-hand side › contract › J | the J/K pass | 10784 | 1.202 | 1.111 | 10784 | 1.198 | 1.104 |
| h_PQ's right-hand side › contract › K | the J/K pass | 88 | 0.022 | 0.021 | 88 | 0.023 | 0.021 |
| h_PQ's right-hand side › reduce | the J/K pass | 6 | 0.002 | 0.000 | 6 | 0.002 | 0.000 |
| h_PQ's right-hand side › transform | the J/K pass | 2 | 0.097 | 0.035 | 2 | 0.095 | 0.036 |
| rest: the roots' own, no scope under them | | | 0.126 | | | 0.128 | |
| **The right-hand sides** | | 15 | **47.566** | | 15 | **49.474** | |

The three rows that lead in the step, what each is:

- the state's orbital source › D, Λ back-transformed against B: 24.983 s, 0.198 s of it waits, over 92 calls. a host loop: `EriManager::lambda`, the J/K call's shape, whose host stages each aux batch's rows of Λ's slab, (Q, r, l) to (r, Q, l), and B's rows that are not resident, its gathers and two gemms enqueued behind them.
- h_PQ's orbital source › D, Λ back-transformed against B: 10.989 s, 0.122 s of it waits, over 46 calls. a host loop: `EriManager::lambda`, the J/K call's shape, whose host stages each aux batch's rows of Λ's slab, (Q, r, l) to (r, Q, l), and B's rows that are not resident, its gathers and two gemms enqueued behind them.
- the state's z^c adjoint › B's rows gathered, a host loop: 3.476 s, 0.000 s of it waits, over 88 calls. a host loop.

Acceptance (`ledger.py rhs`' check):

- `cold`: the named rows sum to the right-hand sides' 47.566 s within 0.126 s (the rest row), against 1.0 s: pass
- `step`: the named rows sum to the right-hand sides' 49.474 s within 0.128 s (the rest row), against 1.0 s: pass
- `cold`: QD energies [-987.6063147943139, -987.5343326201777] against redundancy.md's [-987.6063147943172, -987.5343326201798]: max |ΔE| 3.30e-12 hartree against 1e-10: pass
- `step`: QD energies [-987.6063147944437, -987.5343326198208] against redundancy.md's [-987.6063147944519, -987.53433261982]: max |ΔE| 8.19e-12 hartree against 1e-10: pass
