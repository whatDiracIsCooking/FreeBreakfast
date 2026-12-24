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

#6010's runs: one H100 PCIe 80GB behind an x86 host, the card's lock held
and no build or other job on the box, the release binary at 5f4ac8b14 +
`scopes_5410.patch`, one run each of the path's `earlier`, `previous`,
`step` and `cold` (`baseline_6010.json`, redundancy.md's x86 column), the
load average 1.46 at its start and 1.02 at its end. That commit holds
#5412's scopes and #5878's four `trace` scopes inside `gpu_lambda`
(`integrals/gpu/src/df_eri/lambda.rs`).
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
staging loop's: in #6010's run the loop is 95 % of the row and every other
piece together is under 0.7 s, so a swing of seconds can lie nowhere else.
What swings the loop (siblings' memory traffic, the pages Λ lies on) one
run does not say.

### Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT

| Row (own time) | What it is | `cold` calls | `cold` s | `cold` waits s | `step` calls | `step` s | `step` waits s |
|---|---|---|---|---|---|---|---|
| the state's orbital source › D, Λ back-transformed against B | a host loop: `EriManager::lambda`, the J/K call's shape, whose host stages each aux batch's rows of Λ's slab, (Q, r, l) to (r, Q, l), and B's rows that are not resident, its gathers and two gemms enqueued behind them | 8 | 0.005 | 0.000 | 8 | 0.004 | 0.000 |
| the state's orbital source › D, Λ back-transformed against B › waits | the ring's syncs: the tables, each batch's uploads behind the batch before, and Λ down (#5878) | 32 | 0.022 | 0.022 | 32 | 0.023 | 0.023 |
| the state's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop | a host loop: each aux batch's rows of every (r, l) column of the slab, (Q, r, l) to (r, Q, l) in the pinned staging (#5878) | 16 | 0.561 | 0.000 | 16 | 0.602 | 0.000 |
| the state's orbital source › D, Λ back-transformed against B › uploads | copies enqueued: the slab's rows and B's (#5878) | 16 | 0.001 | 0.000 | 16 | 0.001 | 0.000 |
| the state's orbital source › D up, X and A | a copy, two gemms and a permute | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| the state's z^c |  | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › γ and D | the roots' γ, a copy down and up, D on the host | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › B's rows gathered, a host loop | a host loop | 6 | 0.120 | 0.000 | 6 | 0.121 | 0.000 |
| the state's z^c adjoint › B's rows up | a copy | 6 | 0.012 | 0.011 | 6 | 0.012 | 0.011 |
| the state's z^c adjoint › the batch's contractions | a device contraction, enqueued | 6 | 0.002 | 0.000 | 6 | 0.002 | 0.000 |
| the state's z^c adjoint › Λ^Φ down | a copy, the batch's contractions' device time in its waits | 6 | 0.022 | 0.022 | 6 | 0.022 | 0.022 |
| the state's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | a host loop | 6 | 0.105 | 0.000 | 6 | 0.101 | 0.000 |
| the state's z^c adjoint › 𝒲 and Φ down, the sigma's operator | a copy, the operator on the host | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › y^c | a sigma, a device contraction | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's right-hand side › broadcast | the J/K pass | 6 | 0.005 | 0.004 | 6 | 0.005 | 0.005 |
| the state's right-hand side › contract | the J/K pass | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 |
| the state's right-hand side › contract › rows of B | the J/K pass | 12 | 0.004 | 0.003 | 12 | 0.005 | 0.003 |
| the state's right-hand side › contract › half-transform | the J/K pass | 8 | 0.001 | 0.001 | 8 | 0.001 | 0.001 |
| the state's right-hand side › contract › J | the J/K pass | 456 | 0.043 | 0.041 | 456 | 0.043 | 0.040 |
| the state's right-hand side › contract › K | the J/K pass | 8 | 0.001 | 0.001 | 8 | 0.001 | 0.001 |
| the state's right-hand side › reduce | the J/K pass | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| the state's right-hand side › transform | the J/K pass | 2 | 0.007 | 0.002 | 2 | 0.007 | 0.002 |
| h_PQ's orbital source › D, Λ back-transformed against B | a host loop: `EriManager::lambda`, the J/K call's shape, whose host stages each aux batch's rows of Λ's slab, (Q, r, l) to (r, Q, l), and B's rows that are not resident, its gathers and two gemms enqueued behind them | 4 | 0.002 | 0.000 | 4 | 0.002 | 0.000 |
| h_PQ's orbital source › D, Λ back-transformed against B › waits | the ring's syncs: the tables, each batch's uploads behind the batch before, and Λ down (#5878) | 16 | 0.012 | 0.012 | 16 | 0.011 | 0.011 |
| h_PQ's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop | a host loop: each aux batch's rows of every (r, l) column of the slab, (Q, r, l) to (r, Q, l) in the pinned staging (#5878) | 8 | 0.273 | 0.000 | 8 | 0.293 | 0.000 |
| h_PQ's orbital source › D, Λ back-transformed against B › uploads | copies enqueued: the slab's rows and B's (#5878) | 8 | 0.000 | 0.000 | 8 | 0.000 | 0.000 |
| h_PQ's orbital source › D up, X and A | a copy, two gemms and a permute | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| h_PQ's z^c |  | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › γ and D | the roots' γ, a copy down and up, D on the host | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › B's rows gathered, a host loop | a host loop | 3 | 0.058 | 0.000 | 3 | 0.059 | 0.000 |
| h_PQ's z^c adjoint › B's rows up | a copy | 3 | 0.006 | 0.006 | 3 | 0.006 | 0.006 |
| h_PQ's z^c adjoint › the batch's contractions | a device contraction, enqueued | 3 | 0.001 | 0.000 | 3 | 0.001 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ down | a copy, the batch's contractions' device time in its waits | 3 | 0.011 | 0.011 | 3 | 0.011 | 0.011 |
| h_PQ's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | a host loop | 3 | 0.047 | 0.000 | 3 | 0.052 | 0.000 |
| h_PQ's z^c adjoint › 𝒲 and Φ down, the sigma's operator | a copy, the operator on the host | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › y^c | a sigma, a device contraction | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's right-hand side › broadcast | the J/K pass | 6 | 0.002 | 0.002 | 6 | 0.003 | 0.003 |
| h_PQ's right-hand side › contract | the J/K pass | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 |
| h_PQ's right-hand side › contract › rows of B | the J/K pass | 12 | 0.004 | 0.003 | 12 | 0.005 | 0.003 |
| h_PQ's right-hand side › contract › half-transform | the J/K pass | 8 | 0.001 | 0.001 | 8 | 0.001 | 0.001 |
| h_PQ's right-hand side › contract › J | the J/K pass | 456 | 0.043 | 0.041 | 456 | 0.043 | 0.040 |
| h_PQ's right-hand side › contract › K | the J/K pass | 8 | 0.001 | 0.001 | 8 | 0.001 | 0.001 |
| h_PQ's right-hand side › reduce | the J/K pass | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| h_PQ's right-hand side › transform | the J/K pass | 2 | 0.007 | 0.002 | 2 | 0.007 | 0.002 |
| rest: the roots' own, no scope under them | | | 0.018 | | | 0.018 | |
| **The right-hand sides** | | 15 | **1.401** | | 15 | **1.468** | |

The three rows that lead in the step, what each is:

- the state's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop: 0.602 s, 0.000 s of it waits, over 16 calls. a host loop: each aux batch's rows of every (r, l) column of the slab, (Q, r, l) to (r, Q, l) in the pinned staging (#5878).
- h_PQ's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop: 0.293 s, 0.000 s of it waits, over 8 calls. a host loop: each aux batch's rows of every (r, l) column of the slab, (Q, r, l) to (r, Q, l) in the pinned staging (#5878).
- the state's z^c adjoint › B's rows gathered, a host loop: 0.121 s, 0.000 s of it waits, over 6 calls. a host loop.

Acceptance (`ledger.py rhs`' check):

- `cold`: the named rows sum to the right-hand sides' 1.401 s within 0.018 s (the rest row), against 1.0 s: pass
- `step`: the named rows sum to the right-hand sides' 1.468 s within 0.018 s (the rest row), against 1.0 s: pass
- `cold`: QD energies [-386.9621125527882, -386.7967763592589] against redundancy.md's [-386.9621125527893, -386.7967763592577]: max |ΔE| 1.19e-12 hartree against 1e-10: pass
- `step`: QD energies [-386.9621125525372, -386.79677635919717] against redundancy.md's [-386.9621125525372, -386.7967763591976]: max |ΔE| 4.55e-13 hartree against 1e-10: pass

### Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT: the leading row, split

| the state's `D, Λ back-transformed against B` | calls | s | waits s |
|---|---|---|---|
| the row | 8 | **0.630** | 0.023 |
| › Λ's slab staged, a host loop | 16 | 0.602 | 0.000 |
| › B's packed rows staged, a host copy | 0 | 0.000 | 0.000 |
| › uploads | 16 | 0.001 | 0.000 |
| › waits | 32 | 0.023 | 0.023 |
| › rest: the gathers and gemms enqueued, the forks and joins, Λ's sum into D | | 0.004 | 0.000 |

the state's loop moves 4 orbital sources × n_aux 976 × n_mo² (200²) doubles, 1.25 GB, at 2.08 GB/s. Its floors: the host's contiguous copy at 9.25 GB/s, 0.135 s, and the link at 64 GB/s, 0.020 s. Of the loop's 0.602 s, the transpose on the device takes at most 0.467 s off on this host Λ and 0.583 s on a pinned or device Λ; the blocked transpose at most 0.467 s.

| h_PQ's `D, Λ back-transformed against B` | calls | s | waits s |
|---|---|---|---|
| the row | 4 | **0.306** | 0.011 |
| › Λ's slab staged, a host loop | 8 | 0.293 | 0.000 |
| › B's packed rows staged, a host copy | 0 | 0.000 | 0.000 |
| › uploads | 8 | 0.000 | 0.000 |
| › waits | 16 | 0.011 | 0.011 |
| › rest: the gathers and gemms enqueued, the forks and joins, Λ's sum into D | | 0.002 | 0.000 |

h_PQ's loop moves 2 orbital sources × n_aux 976 × n_mo² (200²) doubles, 0.62 GB, at 2.13 GB/s. Its floors: the host's contiguous copy at 9.25 GB/s, 0.068 s, and the link at 64 GB/s, 0.010 s. Of the loop's 0.293 s, the transpose on the device takes at most 0.225 s off on this host Λ and 0.283 s on a pinned or device Λ; the blocked transpose at most 0.225 s.

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT

| Row (own time) | What it is | `cold` calls | `cold` s | `cold` waits s | `step` calls | `step` s | `step` waits s |
|---|---|---|---|---|---|---|---|
| the state's orbital source › D, Λ back-transformed against B | a host loop: `EriManager::lambda`, the J/K call's shape, whose host stages each aux batch's rows of Λ's slab, (Q, r, l) to (r, Q, l), and B's rows that are not resident, its gathers and two gemms enqueued behind them | 92 | 0.208 | 0.000 | 92 | 0.219 | 0.000 |
| the state's orbital source › D, Λ back-transformed against B › waits | the ring's syncs: the tables, each batch's uploads behind the batch before, and Λ down (#5878) | 2208 | 0.382 | 0.378 | 2208 | 0.372 | 0.368 |
| the state's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop | a host loop: each aux batch's rows of every (r, l) column of the slab, (Q, r, l) to (r, Q, l) in the pinned staging (#5878) | 2024 | 10.208 | 0.000 | 2024 | 10.897 | 0.000 |
| the state's orbital source › D, Λ back-transformed against B › uploads | copies enqueued: the slab's rows and B's (#5878) | 2024 | 0.035 | 0.000 | 2024 | 0.040 | 0.000 |
| the state's orbital source › D up, X and A | a copy, two gemms and a permute | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| the state's z^c |  | 2 | 0.002 | 0.000 | 2 | 0.002 | 0.000 |
| the state's z^c adjoint › γ and D | the roots' γ, a copy down and up, D on the host | 2 | 0.008 | 0.007 | 2 | 0.008 | 0.007 |
| the state's z^c adjoint › B's rows gathered, a host loop | a host loop | 88 | 3.077 | 0.000 | 88 | 3.172 | 0.000 |
| the state's z^c adjoint › B's rows up | a copy | 88 | 0.222 | 0.210 | 88 | 0.223 | 0.210 |
| the state's z^c adjoint › the batch's contractions | a device contraction, enqueued | 88 | 0.026 | 0.000 | 88 | 0.027 | 0.000 |
| the state's z^c adjoint › Λ^Φ down | a copy, the batch's contractions' device time in its waits | 88 | 0.501 | 0.500 | 88 | 0.501 | 0.499 |
| the state's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | a host loop | 88 | 2.462 | 0.000 | 88 | 2.523 | 0.000 |
| the state's z^c adjoint › 𝒲 and Φ down, the sigma's operator | a copy, the operator on the host | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › y^c | a sigma, a device contraction | 2 | 0.001 | 0.000 | 2 | 0.001 | 0.000 |
| the state's right-hand side › broadcast | the J/K pass | 6 | 0.086 | 0.086 | 6 | 0.085 | 0.085 |
| the state's right-hand side › contract | the J/K pass | 6 | 0.005 | 0.000 | 6 | 0.005 | 0.000 |
| the state's right-hand side › contract › rows of B | the J/K pass | 156 | 0.074 | 0.064 | 156 | 0.076 | 0.064 |
| the state's right-hand side › contract › half-transform | the J/K pass | 88 | 0.026 | 0.025 | 88 | 0.026 | 0.025 |
| the state's right-hand side › contract › J | the J/K pass | 10784 | 1.195 | 1.108 | 10784 | 1.190 | 1.106 |
| the state's right-hand side › contract › K | the J/K pass | 88 | 0.023 | 0.021 | 88 | 0.022 | 0.021 |
| the state's right-hand side › reduce | the J/K pass | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 |
| the state's right-hand side › transform | the J/K pass | 2 | 0.091 | 0.037 | 2 | 0.092 | 0.037 |
| h_PQ's orbital source › D, Λ back-transformed against B | a host loop: `EriManager::lambda`, the J/K call's shape, whose host stages each aux batch's rows of Λ's slab, (Q, r, l) to (r, Q, l), and B's rows that are not resident, its gathers and two gemms enqueued behind them | 46 | 0.101 | 0.000 | 46 | 0.108 | 0.000 |
| h_PQ's orbital source › D, Λ back-transformed against B › waits | the ring's syncs: the tables, each batch's uploads behind the batch before, and Λ down (#5878) | 1104 | 0.193 | 0.191 | 1104 | 0.187 | 0.185 |
| h_PQ's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop | a host loop: each aux batch's rows of every (r, l) column of the slab, (Q, r, l) to (r, Q, l) in the pinned staging (#5878) | 1012 | 4.967 | 0.000 | 1012 | 5.645 | 0.000 |
| h_PQ's orbital source › D, Λ back-transformed against B › uploads | copies enqueued: the slab's rows and B's (#5878) | 1012 | 0.017 | 0.000 | 1012 | 0.020 | 0.000 |
| h_PQ's orbital source › D up, X and A | a copy, two gemms and a permute | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| h_PQ's z^c |  | 1 | 0.001 | 0.000 | 1 | 0.001 | 0.000 |
| h_PQ's z^c adjoint › γ and D | the roots' γ, a copy down and up, D on the host | 1 | 0.004 | 0.003 | 1 | 0.004 | 0.004 |
| h_PQ's z^c adjoint › B's rows gathered, a host loop | a host loop | 44 | 1.506 | 0.000 | 44 | 1.566 | 0.000 |
| h_PQ's z^c adjoint › B's rows up | a copy | 44 | 0.111 | 0.105 | 44 | 0.111 | 0.105 |
| h_PQ's z^c adjoint › the batch's contractions | a device contraction, enqueued | 44 | 0.013 | 0.000 | 44 | 0.013 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ down | a copy, the batch's contractions' device time in its waits | 44 | 0.251 | 0.250 | 44 | 0.251 | 0.250 |
| h_PQ's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | a host loop | 44 | 1.206 | 0.000 | 44 | 1.254 | 0.000 |
| h_PQ's z^c adjoint › 𝒲 and Φ down, the sigma's operator | a copy, the operator on the host | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › y^c | a sigma, a device contraction | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's right-hand side › broadcast | the J/K pass | 6 | 0.043 | 0.043 | 6 | 0.043 | 0.043 |
| h_PQ's right-hand side › contract | the J/K pass | 6 | 0.007 | 0.000 | 6 | 0.006 | 0.000 |
| h_PQ's right-hand side › contract › rows of B | the J/K pass | 156 | 0.077 | 0.064 | 156 | 0.074 | 0.064 |
| h_PQ's right-hand side › contract › half-transform | the J/K pass | 88 | 0.026 | 0.025 | 88 | 0.026 | 0.025 |
| h_PQ's right-hand side › contract › J | the J/K pass | 10784 | 1.205 | 1.103 | 10784 | 1.193 | 1.106 |
| h_PQ's right-hand side › contract › K | the J/K pass | 88 | 0.023 | 0.021 | 88 | 0.022 | 0.021 |
| h_PQ's right-hand side › reduce | the J/K pass | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 |
| h_PQ's right-hand side › transform | the J/K pass | 2 | 0.092 | 0.036 | 2 | 0.093 | 0.037 |
| rest: the roots' own, no scope under them | | | 0.121 | | | 0.123 | |
| **The right-hand sides** | | 15 | **28.600** | | 15 | **30.226** | |

The three rows that lead in the step, what each is:

- the state's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop: 10.897 s, 0.000 s of it waits, over 2024 calls. a host loop: each aux batch's rows of every (r, l) column of the slab, (Q, r, l) to (r, Q, l) in the pinned staging (#5878).
- h_PQ's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop: 5.645 s, 0.000 s of it waits, over 1012 calls. a host loop: each aux batch's rows of every (r, l) column of the slab, (Q, r, l) to (r, Q, l) in the pinned staging (#5878).
- the state's z^c adjoint › B's rows gathered, a host loop: 3.172 s, 0.000 s of it waits, over 88 calls. a host loop.

Acceptance (`ledger.py rhs`' check):

- `cold`: the named rows sum to the right-hand sides' 28.600 s within 0.121 s (the rest row), against 1.0 s: pass
- `step`: the named rows sum to the right-hand sides' 30.226 s within 0.123 s (the rest row), against 1.0 s: pass
- `cold`: QD energies [-987.6063147943127, -987.5343326201735] against redundancy.md's [-987.6063147943172, -987.5343326201798]: max |ΔE| 6.37e-12 hartree against 1e-10: pass
- `step`: QD energies [-987.6063147944689, -987.5343326198004] against redundancy.md's [-987.6063147944519, -987.53433261982]: max |ΔE| 1.97e-11 hartree against 1e-10: pass

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT: the leading row, split

| the state's `D, Λ back-transformed against B` | calls | s | waits s |
|---|---|---|---|
| the row | 92 | **11.528** | 0.368 |
| › Λ's slab staged, a host loop | 2024 | 10.897 | 0.000 |
| › B's packed rows staged, a host copy | 0 | 0.000 | 0.000 |
| › uploads | 2024 | 0.040 | 0.000 |
| › waits | 2208 | 0.372 | 0.368 |
| › rest: the gathers and gemms enqueued, the forks and joins, Λ's sum into D | | 0.219 | 0.000 |

the state's loop moves 4 orbital sources × n_aux 2578 × n_mo² (530²) doubles, 23.17 GB, at 2.13 GB/s. Its floors: the host's contiguous copy at 9.25 GB/s, 2.505 s, and the link at 64 GB/s, 0.362 s. Of the loop's 10.897 s, the transpose on the device takes at most 8.392 s off on this host Λ and 10.535 s on a pinned or device Λ; the blocked transpose at most 8.392 s.

| h_PQ's `D, Λ back-transformed against B` | calls | s | waits s |
|---|---|---|---|
| the row | 46 | **5.959** | 0.185 |
| › Λ's slab staged, a host loop | 1012 | 5.645 | 0.000 |
| › B's packed rows staged, a host copy | 0 | 0.000 | 0.000 |
| › uploads | 1012 | 0.020 | 0.000 |
| › waits | 1104 | 0.187 | 0.185 |
| › rest: the gathers and gemms enqueued, the forks and joins, Λ's sum into D | | 0.108 | 0.000 |

h_PQ's loop moves 2 orbital sources × n_aux 2578 × n_mo² (530²) doubles, 11.59 GB, at 2.05 GB/s. Its floors: the host's contiguous copy at 9.25 GB/s, 1.253 s, and the link at 64 GB/s, 0.181 s. Of the loop's 5.645 s, the transpose on the device takes at most 4.392 s off on this host Λ and 5.464 s on a pinned or device Λ; the blocked transpose at most 4.392 s.

## The staging rows after #5979

#5979 gives `EriManager::lambda` a slab in two parts, its leading free
orbitals on gpu0 and the rest on the host. On the host part, each GPU's
rows of its share go up whole into the ERI buffer before the batches,
copied a run of each column at a time into the two pinned host ends by
turns, each up behind the copy into the other. Each batch's rows are then
permuted on the card, one `geam` a free orbital. Where that slab does not
fit beside the batch, the host part falls back to a blocked host loop
(8 aux rows a pass). The carried step's Λ is a host Λ, so these rows are
the host part's.
The scope keeps its name, `Λ's slab staged, a host loop`, so this page's
tables still find it. On the host part it now holds the copies into the
pinned ends, their uploads and their waits.

The run: the same H100 PCIe 80GB, the release binary at #5979's branch,
through the milestone's `quiet-run.sh` (the card's lock held, no build or
other job on the box), one run each of L-RSB's `step` and `cold`. The path's
`earlier` and `previous` are #6010's: the call's result is the same bits,
so the points it hands on are too. The load average was 1.06 at its
start and 1.11 at its end. Its `rhs` acceptance lines all pass: the rows
sum within 0.119 s (`step`) and 0.114 s (`cold`), and the QD energies are
within 1.76e-11 hartree of redundancy.md's.

L-RSB's `step`, `orbital source › D, Λ back-transformed against B`:

| Row | #6010 calls | #6010 s | #6010 waits s | #5979 calls | #5979 s | #5979 waits s |
|---|---|---|---|---|---|---|
| the state's row | 92 | 11.528 | 0.368 | 92 | 5.323 | 1.772 |
| › Λ's slab staged | 2024 | **10.897** | 0.000 | 92 | **3.519** | 0.230 |
| › uploads | 2024 | 0.040 | 0.000 | 0 | 0.000 | 0.000 |
| › waits | 2208 | 0.372 | 0.368 | 2208 | 1.542 | 1.541 |
| h_PQ's row | 46 | 5.959 | 0.185 | 46 | 2.639 | 0.891 |
| › Λ's slab staged | 1012 | **5.645** | 0.000 | 46 | **1.738** | 0.116 |
| › uploads | 1012 | 0.020 | 0.000 | 0 | 0.000 | 0.000 |
| › waits | 1104 | 0.187 | 0.185 | 1104 | 0.775 | 0.775 |

- **The bar** (#5979's acceptance): on a host Λ, the two staging rows
  together under 6 s. They are 16.542 s before and **5.257 s** after: pass.
  The slab moves 34.76 GB at 6.61 GB/s, against one thread's contiguous
  copy at 9.25 GB/s (3.758 s).
- **The rows whole**: 17.487 s before and 7.962 s after, 9.53 s off the
  step. The right-hand sides take 30.226 s before and 19.997 s after
  (`step`). The waits grow by 1.76 s: the batches' gathers, permutes and
  gemms used to run on the device under the host loop, and the host now
  waits for them behind Λ's way down.
- **What the host part still pays.** `Stream::upload` takes its host end
  by value (`HostSlice`), so a borrowed heap Λ cannot go to the copy engine
  whole as `../lambda_slab/`'s way 4 did. It crosses through the pinned ends
  instead, at the host's copy rate. `../lambda_slab/README.md`, "The call
  at L-RSB's dimensions", times the call's three ways in one process.
