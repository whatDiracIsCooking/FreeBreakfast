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
| the state's orbital source › D, Λ's device rows back-transformed against B |  | 8 | 0.005 | 0.000 | 8 | 0.005 | 0.000 |
| the state's orbital source › D, Λ's device rows back-transformed against B › waits | the ring's syncs: the tables, each batch's uploads behind the batch before, and Λ down (#5878) | 32 | 0.012 | 0.012 | 32 | 0.012 | 0.012 |
| the state's orbital source › D up, X and A | a copy, two gemms and a permute | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| the state's z^c |  | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › γ and D | the roots' γ, a copy down and up, D on the host | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › B's rows copied on gpu0 |  | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| the state's z^c adjoint › the batch's contractions | a device contraction, enqueued | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 |
| the state's z^c adjoint › Λ^Φ onto Λ's device rows |  | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 |
| the state's z^c adjoint › 𝒲 and Φ down, the sigma's operator | a copy, the operator on the host | 2 | 0.009 | 0.009 | 2 | 0.009 | 0.009 |
| the state's z^c adjoint › y^c | a sigma, a device contraction | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's right-hand side › broadcast | the J/K pass | 6 | 0.004 | 0.004 | 6 | 0.004 | 0.004 |
| the state's right-hand side › contract | the J/K pass | 6 | 0.001 | 0.000 | 6 | 0.000 | 0.000 |
| the state's right-hand side › contract › rows of B | the J/K pass | 12 | 0.003 | 0.002 | 12 | 0.003 | 0.002 |
| the state's right-hand side › contract › half-transform | the J/K pass | 8 | 0.001 | 0.001 | 8 | 0.001 | 0.001 |
| the state's right-hand side › contract › J | the J/K pass | 456 | 0.025 | 0.023 | 456 | 0.025 | 0.023 |
| the state's right-hand side › contract › K | the J/K pass | 8 | 0.001 | 0.001 | 8 | 0.001 | 0.001 |
| the state's right-hand side › reduce | the J/K pass | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| the state's right-hand side › transform | the J/K pass | 2 | 0.004 | 0.001 | 2 | 0.004 | 0.001 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B |  | 4 | 0.002 | 0.000 | 4 | 0.002 | 0.000 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B › waits | the ring's syncs: the tables, each batch's uploads behind the batch before, and Λ down (#5878) | 16 | 0.005 | 0.005 | 16 | 0.005 | 0.005 |
| h_PQ's orbital source › D up, X and A | a copy, two gemms and a permute | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| h_PQ's z^c |  | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › γ and D | the roots' γ, a copy down and up, D on the host | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › B's rows copied on gpu0 |  | 3 | 0.000 | 0.000 | 3 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › the batch's contractions | a device contraction, enqueued | 3 | 0.000 | 0.000 | 3 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ onto Λ's device rows |  | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › 𝒲 and Φ down, the sigma's operator | a copy, the operator on the host | 1 | 0.005 | 0.005 | 1 | 0.005 | 0.005 |
| h_PQ's z^c adjoint › y^c | a sigma, a device contraction | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's right-hand side › broadcast | the J/K pass | 6 | 0.002 | 0.002 | 6 | 0.002 | 0.002 |
| h_PQ's right-hand side › contract | the J/K pass | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| h_PQ's right-hand side › contract › rows of B | the J/K pass | 12 | 0.003 | 0.002 | 12 | 0.003 | 0.002 |
| h_PQ's right-hand side › contract › half-transform | the J/K pass | 8 | 0.001 | 0.001 | 8 | 0.001 | 0.001 |
| h_PQ's right-hand side › contract › J | the J/K pass | 456 | 0.025 | 0.023 | 456 | 0.025 | 0.023 |
| h_PQ's right-hand side › contract › K | the J/K pass | 8 | 0.001 | 0.001 | 8 | 0.001 | 0.001 |
| h_PQ's right-hand side › reduce | the J/K pass | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| h_PQ's right-hand side › transform | the J/K pass | 2 | 0.004 | 0.001 | 2 | 0.004 | 0.001 |
| rest: the roots' own, no scope under them | | | 0.012 | | | 0.012 | |
| **The right-hand sides** | | 15 | **0.129** | | 15 | **0.130** | |

The three rows that lead in the step, what each is:

- h_PQ's right-hand side › contract › J: 0.025 s, 0.023 s of it waits, over 456 calls. the J/K pass.
- the state's right-hand side › contract › J: 0.025 s, 0.023 s of it waits, over 456 calls. the J/K pass.
- the state's orbital source › D, Λ's device rows back-transformed against B › waits: 0.012 s, 0.012 s of it waits, over 32 calls. the ring's syncs: the tables, each batch's uploads behind the batch before, and Λ down (#5878).

Acceptance (`ledger.py rhs`' check):

- `cold`: the named rows sum to the right-hand sides' 0.129 s within 0.012 s (the rest row), against 1.0 s: pass
- `step`: the named rows sum to the right-hand sides' 0.130 s within 0.012 s (the rest row), against 1.0 s: pass
- `cold`: QD energies [-386.9621125527886, -386.7967763592586] against redundancy.md's [-386.9621125527886, -386.7967763592586]: max |ΔE| 0.00e+00 hartree against 1e-10: pass
- `step`: QD energies [-386.9621125525353, -386.7967763591981] against redundancy.md's [-386.9621125525353, -386.7967763591981]: max |ΔE| 0.00e+00 hartree against 1e-10: pass

### Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT: the leading row, split

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT

| Row (own time) | What it is | `cold` calls | `cold` s | `cold` waits s | `step` calls | `step` s | `step` waits s |
|---|---|---|---|---|---|---|---|
| the state's orbital source › D, Λ's device rows back-transformed against B |  | 92 | 0.190 | 0.000 | 92 | 0.186 | 0.000 |
| the state's orbital source › D, Λ's device rows back-transformed against B › waits | the ring's syncs: the tables, each batch's uploads behind the batch before, and Λ down (#5878) | 2208 | 1.131 | 1.131 | 2208 | 1.129 | 1.129 |
| the state's orbital source › D up, X and A | a copy, two gemms and a permute | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| the state's z^c |  | 2 | 0.001 | 0.000 | 2 | 0.001 | 0.000 |
| the state's z^c adjoint › γ and D | the roots' γ, a copy down and up, D on the host | 2 | 0.005 | 0.004 | 2 | 0.005 | 0.004 |
| the state's z^c adjoint › B's rows copied on gpu0 |  | 88 | 0.000 | 0.000 | 88 | 0.000 | 0.000 |
| the state's z^c adjoint › the batch's contractions | a device contraction, enqueued | 88 | 0.117 | 0.000 | 88 | 0.117 | 0.000 |
| the state's z^c adjoint › Λ^Φ onto Λ's device rows |  | 176 | 0.000 | 0.000 | 176 | 0.000 | 0.000 |
| the state's z^c adjoint › 𝒲 and Φ down, the sigma's operator | a copy, the operator on the host | 2 | 0.138 | 0.138 | 2 | 0.138 | 0.138 |
| the state's z^c adjoint › y^c | a sigma, a device contraction | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's right-hand side › broadcast | the J/K pass | 6 | 0.071 | 0.071 | 6 | 0.072 | 0.072 |
| the state's right-hand side › contract | the J/K pass | 6 | 0.004 | 0.000 | 6 | 0.004 | 0.000 |
| the state's right-hand side › contract › rows of B | the J/K pass | 156 | 0.050 | 0.043 | 156 | 0.050 | 0.043 |
| the state's right-hand side › contract › half-transform | the J/K pass | 88 | 0.020 | 0.018 | 88 | 0.020 | 0.018 |
| the state's right-hand side › contract › J | the J/K pass | 10784 | 0.684 | 0.617 | 10784 | 0.679 | 0.617 |
| the state's right-hand side › contract › K | the J/K pass | 88 | 0.017 | 0.016 | 88 | 0.017 | 0.015 |
| the state's right-hand side › reduce | the J/K pass | 6 | 0.001 | 0.001 | 6 | 0.001 | 0.001 |
| the state's right-hand side › transform | the J/K pass | 2 | 0.081 | 0.023 | 2 | 0.081 | 0.023 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B |  | 46 | 0.096 | 0.000 | 46 | 0.094 | 0.000 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B › waits | the ring's syncs: the tables, each batch's uploads behind the batch before, and Λ down (#5878) | 1104 | 0.545 | 0.545 | 1104 | 0.543 | 0.542 |
| h_PQ's orbital source › D up, X and A | a copy, two gemms and a permute | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| h_PQ's z^c |  | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › γ and D | the roots' γ, a copy down and up, D on the host | 1 | 0.003 | 0.002 | 1 | 0.003 | 0.002 |
| h_PQ's z^c adjoint › B's rows copied on gpu0 |  | 44 | 0.000 | 0.000 | 44 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › the batch's contractions | a device contraction, enqueued | 44 | 0.058 | 0.000 | 44 | 0.058 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ onto Λ's device rows |  | 88 | 0.000 | 0.000 | 88 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › 𝒲 and Φ down, the sigma's operator | a copy, the operator on the host | 1 | 0.069 | 0.069 | 1 | 0.069 | 0.069 |
| h_PQ's z^c adjoint › y^c | a sigma, a device contraction | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's right-hand side › broadcast | the J/K pass | 6 | 0.036 | 0.036 | 6 | 0.036 | 0.036 |
| h_PQ's right-hand side › contract | the J/K pass | 6 | 0.004 | 0.000 | 6 | 0.004 | 0.000 |
| h_PQ's right-hand side › contract › rows of B | the J/K pass | 156 | 0.050 | 0.043 | 156 | 0.050 | 0.043 |
| h_PQ's right-hand side › contract › half-transform | the J/K pass | 88 | 0.020 | 0.018 | 88 | 0.020 | 0.018 |
| h_PQ's right-hand side › contract › J | the J/K pass | 10784 | 0.685 | 0.618 | 10784 | 0.679 | 0.617 |
| h_PQ's right-hand side › contract › K | the J/K pass | 88 | 0.017 | 0.015 | 88 | 0.017 | 0.016 |
| h_PQ's right-hand side › reduce | the J/K pass | 6 | 0.001 | 0.001 | 6 | 0.001 | 0.001 |
| h_PQ's right-hand side › transform | the J/K pass | 2 | 0.078 | 0.023 | 2 | 0.082 | 0.023 |
| rest: the roots' own, no scope under them | | | 0.080 | | | 0.077 | |
| **The right-hand sides** | | 15 | **4.254** | | 15 | **4.233** | |

The three rows that lead in the step, what each is:

- the state's orbital source › D, Λ's device rows back-transformed against B › waits: 1.129 s, 1.129 s of it waits, over 2208 calls. the ring's syncs: the tables, each batch's uploads behind the batch before, and Λ down (#5878).
- h_PQ's right-hand side › contract › J: 0.679 s, 0.617 s of it waits, over 10784 calls. the J/K pass.
- the state's right-hand side › contract › J: 0.679 s, 0.617 s of it waits, over 10784 calls. the J/K pass.

Acceptance (`ledger.py rhs`' check):

- `cold`: the named rows sum to the right-hand sides' 4.254 s within 0.080 s (the rest row), against 1.0 s: pass
- `step`: the named rows sum to the right-hand sides' 4.233 s within 0.077 s (the rest row), against 1.0 s: pass
- `cold`: QD energies [-987.6063147943197, -987.5343326201781] against redundancy.md's [-987.6063147943197, -987.5343326201781]: max |ΔE| 0.00e+00 hartree against 1e-10: pass
- `step`: QD energies [-987.6063147944293, -987.5343326198531] against redundancy.md's [-987.6063147944293, -987.5343326198531]: max |ΔE| 0.00e+00 hartree against 1e-10: pass

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT: the leading row, split
