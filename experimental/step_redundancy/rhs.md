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
L-RSB's `step` is #5878's instead, at 9abaf68d4 with the four `trace`
scopes inside `gpu_lambda` (`integrals/gpu/src/df_eri/lambda.rs`), one
run, the load average 3.7 at its start and 2.2 at its end.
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

## The leading row, split (#5878)

Each system's last section splits `D, Λ back-transformed against B` into
its four scopes inside `gpu_lambda`, from the `step` run: the slab's
staging loop, B's packed rows' copy (none on a manager whose rows are all
resident), the uploads enqueued and the ring's waits; the rest is the
gathers and gemms enqueued and the call's own outside the GPU's pass.
The bytes are the staging loop's: every call stages its whole slab once
over its batches. The floors are the levers': the host's contiguous copy
is one thread's memcpy of a 256 MiB tile on this box, 9.25 GB/s
(median of seven, beside the run, the load average 1.6), and the link the
card's Gen5 x16 nominal 64 GB/s.

The two levers, bounded, not built:

- **The transpose on the device after a contiguous upload.** A call's slab
  is one contiguous run of Λ (`tile_mib` of its columns), so it goes up
  whole and each batch's (Q, r, l) to (r, Q, l) is a device permute,
  which at the card's bandwidth is hundredths of a second. On the host Λ
  the carried step has, the slab still crosses pageable memory into the
  pinned staging, so the row's floor is the contiguous copy's; on a
  pinned or device Λ (#5413) it is the link's. It needs the slab's
  `tile_mib` on the card beside the ERI buffer's batch.
- **A blocked transpose on the host.** The same loop in tiles of (r, Q),
  so the writes, now one a page at n_r's stride, stay in cache. It reads
  and writes the same bytes, so its floor is the contiguous copy's too,
  and its reads stay runs of a batch's rows at n_aux's stride: the floor
  is a bound it can only approach. It needs no device room.

The spread #5412 saw (that row 9.9 to 25.0 s over five runs) is the
staging loop's: in this run the loop is 96 % of the row and every other
piece together is under 0.7 s, so a swing of seconds can lie nowhere else.
What swings the loop (siblings' memory traffic, the pages Λ lies on) one
run does not say.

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

### Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT: the leading row, split

the state's: this run's binary has no #5878 scopes.

h_PQ's: this run's binary has no #5878 scopes.

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT

| Row (own time) | What it is | `cold` calls | `cold` s | `cold` waits s | `step` calls | `step` s | `step` waits s |
|---|---|---|---|---|---|---|---|
| the state's orbital source › D, Λ back-transformed against B | a host loop: `EriManager::lambda`, the J/K call's shape, whose host stages each aux batch's rows of Λ's slab, (Q, r, l) to (r, Q, l), and B's rows that are not resident, its gathers and two gemms enqueued behind them | 92 | 24.889 | 0.238 | 92 | 0.305 | 0.000 |
| the state's orbital source › D up, X and A | a copy, two gemms and a permute | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| the state's z^c |  | 2 | 0.002 | 0.000 | 2 | 0.002 | 0.000 |
| the state's z^c adjoint › γ and D | the roots' γ, a copy down and up, D on the host | 2 | 0.008 | 0.007 | 2 | 0.008 | 0.007 |
| the state's z^c adjoint › B's rows gathered, a host loop | a host loop | 88 | 3.449 | 0.000 | 88 | 3.361 | 0.000 |
| the state's z^c adjoint › B's rows up | a copy | 88 | 0.224 | 0.209 | 88 | 0.224 | 0.209 |
| the state's z^c adjoint › the batch's contractions | a device contraction, enqueued | 88 | 0.028 | 0.000 | 88 | 0.029 | 0.000 |
| the state's z^c adjoint › Λ^Φ down | a copy, the batch's contractions' device time in its waits | 88 | 0.499 | 0.497 | 88 | 0.498 | 0.496 |
| the state's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | a host loop | 88 | 2.626 | 0.000 | 88 | 2.682 | 0.000 |
| the state's z^c adjoint › 𝒲 and Φ down, the sigma's operator | a copy, the operator on the host | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › y^c | a sigma, a device contraction | 2 | 0.001 | 0.000 | 2 | 0.001 | 0.000 |
| the state's right-hand side › broadcast | the J/K pass | 6 | 0.086 | 0.086 | 6 | 0.085 | 0.085 |
| the state's right-hand side › contract | the J/K pass | 6 | 0.005 | 0.000 | 6 | 0.006 | 0.000 |
| the state's right-hand side › contract › rows of B | the J/K pass | 156 | 0.074 | 0.064 | 156 | 0.077 | 0.064 |
| the state's right-hand side › contract › half-transform | the J/K pass | 88 | 0.026 | 0.025 | 88 | 0.027 | 0.025 |
| the state's right-hand side › contract › J | the J/K pass | 10784 | 1.191 | 1.113 | 10784 | 1.205 | 1.108 |
| the state's right-hand side › contract › K | the J/K pass | 88 | 0.022 | 0.021 | 88 | 0.023 | 0.021 |
| the state's right-hand side › reduce | the J/K pass | 6 | 0.001 | 0.001 | 6 | 0.002 | 0.000 |
| the state's right-hand side › transform | the J/K pass | 2 | 0.099 | 0.036 | 2 | 0.095 | 0.036 |
| h_PQ's orbital source › D, Λ back-transformed against B | a host loop: `EriManager::lambda`, the J/K call's shape, whose host stages each aux batch's rows of Λ's slab, (Q, r, l) to (r, Q, l), and B's rows that are not resident, its gathers and two gemms enqueued behind them | 46 | 9.539 | 0.148 | 46 | 0.125 | 0.000 |
| h_PQ's orbital source › D up, X and A | a copy, two gemms and a permute | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| h_PQ's z^c |  | 1 | 0.001 | 0.000 | 1 | 0.001 | 0.000 |
| h_PQ's z^c adjoint › γ and D | the roots' γ, a copy down and up, D on the host | 1 | 0.004 | 0.004 | 1 | 0.004 | 0.004 |
| h_PQ's z^c adjoint › B's rows gathered, a host loop | a host loop | 44 | 1.565 | 0.000 | 44 | 1.669 | 0.000 |
| h_PQ's z^c adjoint › B's rows up | a copy | 44 | 0.111 | 0.105 | 44 | 0.112 | 0.105 |
| h_PQ's z^c adjoint › the batch's contractions | a device contraction, enqueued | 44 | 0.013 | 0.000 | 44 | 0.014 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ down | a copy, the batch's contractions' device time in its waits | 44 | 0.251 | 0.250 | 44 | 0.249 | 0.248 |
| h_PQ's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | a host loop | 44 | 1.248 | 0.000 | 44 | 1.326 | 0.000 |
| h_PQ's z^c adjoint › 𝒲 and Φ down, the sigma's operator | a copy, the operator on the host | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › y^c | a sigma, a device contraction | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's right-hand side › broadcast | the J/K pass | 6 | 0.042 | 0.042 | 6 | 0.043 | 0.042 |
| h_PQ's right-hand side › contract | the J/K pass | 6 | 0.006 | 0.000 | 6 | 0.006 | 0.000 |
| h_PQ's right-hand side › contract › rows of B | the J/K pass | 156 | 0.078 | 0.064 | 156 | 0.075 | 0.064 |
| h_PQ's right-hand side › contract › half-transform | the J/K pass | 88 | 0.027 | 0.025 | 88 | 0.026 | 0.025 |
| h_PQ's right-hand side › contract › J | the J/K pass | 10784 | 1.202 | 1.111 | 10784 | 1.196 | 1.110 |
| h_PQ's right-hand side › contract › K | the J/K pass | 88 | 0.022 | 0.021 | 88 | 0.022 | 0.021 |
| h_PQ's right-hand side › reduce | the J/K pass | 6 | 0.002 | 0.000 | 6 | 0.002 | 0.000 |
| h_PQ's right-hand side › transform | the J/K pass | 2 | 0.097 | 0.035 | 2 | 0.097 | 0.037 |
| the state's orbital source › D, Λ back-transformed against B › waits | the ring's syncs: the tables, each batch's uploads behind the batch before, and Λ down (#5878) | 0 | 0.000 | 0.000 | 2208 | 0.292 | 0.286 |
| the state's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop | a host loop: each aux batch's rows of every (r, l) column of the slab, (Q, r, l) to (r, Q, l) in the pinned staging (#5878) | 0 | 0.000 | 0.000 | 2024 | 15.704 | 0.000 |
| the state's orbital source › D, Λ back-transformed against B › uploads | copies enqueued: the slab's rows and B's (#5878) | 0 | 0.000 | 0.000 | 2024 | 0.066 | 0.000 |
| h_PQ's orbital source › D, Λ back-transformed against B › waits | the ring's syncs: the tables, each batch's uploads behind the batch before, and Λ down (#5878) | 0 | 0.000 | 0.000 | 1104 | 0.175 | 0.173 |
| h_PQ's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop | a host loop: each aux batch's rows of every (r, l) column of the slab, (Q, r, l) to (r, Q, l) in the pinned staging (#5878) | 0 | 0.000 | 0.000 | 1012 | 5.675 | 0.000 |
| h_PQ's orbital source › D, Λ back-transformed against B › uploads | copies enqueued: the slab's rows and B's (#5878) | 0 | 0.000 | 0.000 | 1012 | 0.023 | 0.000 |
| rest: the roots' own, no scope under them | | | 0.126 | | | 0.127 | |
| **The right-hand sides** | | 15 | **47.566** | | 15 | **35.659** | |

The three rows that lead in the step, what each is:

- the state's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop: 15.704 s, 0.000 s of it waits, over 2024 calls. a host loop: each aux batch's rows of every (r, l) column of the slab, (Q, r, l) to (r, Q, l) in the pinned staging (#5878).
- h_PQ's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop: 5.675 s, 0.000 s of it waits, over 1012 calls. a host loop: each aux batch's rows of every (r, l) column of the slab, (Q, r, l) to (r, Q, l) in the pinned staging (#5878).
- the state's z^c adjoint › B's rows gathered, a host loop: 3.361 s, 0.000 s of it waits, over 88 calls. a host loop.

Acceptance (`ledger.py rhs`' check):

- `cold`: the named rows sum to the right-hand sides' 47.566 s within 0.126 s (the rest row), against 1.0 s: pass
- `step`: the named rows sum to the right-hand sides' 35.659 s within 0.127 s (the rest row), against 1.0 s: pass
- `cold`: QD energies [-987.6063147943139, -987.5343326201777] against redundancy.md's [-987.6063147943172, -987.5343326201798]: max |ΔE| 3.30e-12 hartree against 1e-10: pass
- `step`: QD energies [-987.6063147944498, -987.5343326198183] against redundancy.md's [-987.6063147944519, -987.53433261982]: max |ΔE| 2.16e-12 hartree against 1e-10: pass

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT: the leading row, split

| the state's `D, Λ back-transformed against B` | calls | s | waits s |
|---|---|---|---|
| the row | 92 | **16.367** | 0.286 |
| › Λ's slab staged, a host loop | 2024 | 15.704 | 0.000 |
| › B's packed rows staged, a host copy | 0 | 0.000 | 0.000 |
| › uploads | 2024 | 0.066 | 0.000 |
| › waits | 2208 | 0.292 | 0.286 |
| › rest: the gathers and gemms enqueued, the forks and joins, Λ's sum into D | | 0.305 | 0.000 |

the state's loop moves 4 orbital sources × n_aux 2578 × n_mo² (530²) doubles, 23.17 GB, at 1.48 GB/s. Its floors: the host's contiguous copy at 9.25 GB/s, 2.505 s, and the link at 64 GB/s, 0.362 s. Of the loop's 15.704 s, the transpose on the device takes at most 13.199 s off on this host Λ and 15.342 s on a pinned or device Λ; the blocked transpose at most 13.199 s.

| h_PQ's `D, Λ back-transformed against B` | calls | s | waits s |
|---|---|---|---|
| the row | 46 | **5.997** | 0.173 |
| › Λ's slab staged, a host loop | 1012 | 5.675 | 0.000 |
| › B's packed rows staged, a host copy | 0 | 0.000 | 0.000 |
| › uploads | 1012 | 0.023 | 0.000 |
| › waits | 1104 | 0.175 | 0.173 |
| › rest: the gathers and gemms enqueued, the forks and joins, Λ's sum into D | | 0.125 | 0.000 |

h_PQ's loop moves 2 orbital sources × n_aux 2578 × n_mo² (530²) doubles, 11.59 GB, at 2.04 GB/s. Its floors: the host's contiguous copy at 9.25 GB/s, 1.253 s, and the link at 64 GB/s, 0.181 s. Of the loop's 5.675 s, the transpose on the device takes at most 4.422 s off on this host Λ and 5.494 s on a pinned or device Λ; the blocked transpose at most 4.422 s.
