# The solves' host time, named

Written by `ledger.py solves` from `runs/lrsb/` (#6014): the inside of
three totals of L-RSB's `cold` and carried `step`, the Lagrangian's
Z-vector (`nevpt2_response › lagrangian › Z-vector`, the two states'
calls), h_PQ's (`… › h_PQ lagrangian › Z-vector`) and the CASSCF's
Newton steps (`casscf › loop › step`). #5410's x86 `cold` left 41.9 s of
them outside the J/K pass and outside every sync with no scope over it.

`scopes_6014.patch` (sha256 `9ff2f3b05283…`) adds `trace` scopes alone over each piece of
H̃'s product (`RelaxedHessian::apply` and `apply_coupled_with`,
`mcscf/gpu/src/relaxed_hessian.rs`): H's own product, the columns' read,
the derivative map `Integrals::derivative` and its sigmas, the overlaps'
read, the CI response's solve (and the H₀ sigmas inside its `pcg`), δ's
assembly, the RDMs and their read, the adjoint map `Integrals::adjoint`
and the responses' upload; over the block solve's preconditioner, probe
column, w solve and columns' solve (`mcscf/gpu/src/zvector.rs`); and over
the CASSCF step's H subspaces, H̃'s setup and TRAH (`mcscf/gpu/src/solve.rs`).
It is applied on top of `scopes_5410.patch`, as #6010's binary was, and
neither is committed to a crate.

One run each of `cold` and `step` (`run --only cold,step --lrsb …`), at
91ae47a86 + both patches, on one H100 PCIe 80GB behind #6010's x86 host,
under the card's lock with no build or other job on the box (the box
lock's load average 1.42 at the start and 1.83 at the end), the path's
`earlier` and `previous` #6010's. Between 5f4ac8b14 (#6010's) and
91ae47a86 the crates changed only `df_cubic`, which the step does not
run. Each row is a scope's own time (its total less its children's),
summed over every place it opens, its waits the host's time blocked in a
sync inside it (`sync_meter`'s, `Stream::sync` and `Event::sync`). The
J/K pass is every `broadcast`, `contract` and `reduce` under the total,
whole.

## The not-waiting column, by cause

Each total's seconds outside the J/K pass and outside every sync, grouped by the cause each scope is given (`CAUSES` in `ledger.py`).

| Cause | The Lagrangian's Z-vector, `cold` | h_PQ's Z-vector, `cold` | The CASSCF's `step`, `cold` | The Lagrangian's Z-vector, `step` | h_PQ's Z-vector, `step` | The CASSCF's `step`, `step` |
|---|---|---|---|---|---|---|
| host maps | 21.80 | 9.69 | 5.21 | 8.82 | 4.92 | 3.87 |
| CI solves | 1.64 | 0.73 | 0.41 | 0.56 | 0.30 | 0.30 |
| RDMs and their read | 0.10 | 0.05 | 0.02 | 0.04 | 0.02 | 0.02 |
| H's own product | 0.04 | 0.02 | 0.04 | 0.02 | 0.01 | 0.03 |
| derivative sigmas | 0.04 | 0.02 | 0.01 | 0.02 | 0.01 | 0.01 |
| reads and uploads | 0.03 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |
| no scope | 0.02 | 0.01 | 0.00 | 0.04 | 0.02 | 0.00 |
| δ and the outer solves | 0.02 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |
| H̃'s setup | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.01 |
| Sum | 23.69 | 10.53 | 5.72 | 9.51 | 5.29 | 4.25 |

**The host maps are the column.** `Integrals::derivative` and
`Integrals::adjoint`, each once a nonzero column of every product of H̃,
on the step's one thread, are 36.7 s of `cold`'s 39.9 s and 17.6 s of
`step`'s 19.1 s. A call is 144 ms (`adjoint`) and 55 ms (`derivative`) on
this host, against #6009's 160 and 36–41 ms on a 2.1 GHz container: the
same loops, the adjoint's reads m and m² doubles apart over 324 MB
arrays. Their waits are 0: it is the host's own time.

Every cause over 1 s, with its lever:

- **The host maps** (`derivative`, `adjoint`): 36.70 s in `cold`, 17.61
  s in `step`. Lever: #6009, both maps in memory order, measured 200 → 39
  ms a product on another CPU. At this host's calls, about 27 s off
  `cold` and 13 s off `step` (p), at #6009's ratios per map.
- **The CI response's `pcg`** (its own work and its H₀ sigmas enqueued):
  2.78 s in `cold`, 1.16 s in `step`. Lever: none. It is 0.4 ms of host
  a call of its operator, over 7,178 calls in `cold`; the solve's 21.8 s
  of waits on its reads is the waiting column's, not this one.

Every other cause is under 0.3 s in each total: the RDMs' and the
columns' reads and the responses' upload, H's product outside its J/K
pass, the derivative sigmas' integrals' upload, δ's assembly and the
outer solves' own work. The time no scope covers is at most 0.04 s.

No new leader over 3 s: the leader is #6009's, which the issue named, so
no prototype issue is filed.

## After #6009: the host maps in memory order

#6009 reorders both maps' loops (`mcscf/gpu/src/relaxed_hessian.rs`):
each ppaa and papa column is read once, p innermost over contiguous
doubles. Both maps were timed before and after in one process at
L-RSB's shapes (530 orbitals, 87 core, 12 active, seeded random inputs,
one thread), the two functions copied verbatim from 170bf7e13 and from
the branch into a standalone crate built `--release` with
`-C target-feature=+fma`, 20 calls each after one warm call, medians:

| Map | Before ms | After ms |
|---|---|---|
| `derivative` | 51.2 | 22.2 |
| `adjoint` | 128.6 | 10.2 |
| Both, a product | 179.8 | 32.4 |

The outputs agree within 1.2e-14 relative. Then one L-RSB `cold`
(the `run --only cold` config, decapentaene's path left out), at
8b738f26c + `scopes_5410.patch` + `scopes_6014.patch`, rows by
`solves_table` over `cold` alone. The bench and the run were one job
under the box lock and the card's lock, no build or other job on the
box: load average 3.77 at the start (the last build's tail) and 1.62 at
the end. Before is #6014's `cold` above.

| `cold` | Before s | After s |
|---|---|---|
| The Lagrangian's Z-vector, total | 46.0 | 27.8 |
| h_PQ's Z-vector, total | 20.3 | 12.3 |
| The CASSCF's `step`, total | 16.1 | 11.9 |
| `derivative`, every call (108 + 48 + 28) | 10.08 | 3.82 |
| `adjoint`, every call (110 + 49 + 28) | 26.63 | 2.73 |
| The host maps | 36.70 | 6.55 |
| The steps' runs | 252.2 | 194.2 |

A call is now 21 ms (`derivative`) and 15 ms (`adjoint`) in the run,
against 55 and 144 ms: 30.2 s off `cold`'s host maps, the issue's
about 27 s. Every other scope of the three totals moved under 0.2 s.
The steps' runs also differ outside the solves (the CASSCF 21.3 → 17.0
s, the class walks backwards 52.2 → 49.3 s), which is run to run, not
this change.

## The CPU's side, by thread

`perf` cannot sample on this box: no `perf` binary is installed,
`kernel.perf_event_paranoid` is 4, and there is no root. In its place
`threads.py record` read each `free-breakfast` thread's
`/proc/<pid>/task/<tid>/stat` every 20 ms beside the same two runs: it
reads another process's files, so it interrupts nothing in the run. Its
windows are the debug log's: a Z-vector from its solve's first line to
its "the Z-vector: N products" line, a CASSCF macro step its line's own
`step <s> s` back from it.

The logging thread (the step's own) is on the CPU in every sample of
every window, and every other thread together is under 0.1 s. So the
syncs spin rather than sleep, and no worker thread is busy beside the
step: the host time is one thread's. Without stacks the sampler cannot
split that thread's spin from its compute; the scopes above do.

| Run | Windows | Wall s | Logging thread's CPU s | Its share running | Other threads' CPU s |
|---|---|---|---|---|---|
| `cold` | CASSCF step ×4 | 16.0 | 16.0 | 100% | 0.0 |
| `cold` | Z-vector ×3 | 65.5 | 65.5 | 100% | 0.1 |
| `step` | CASSCF step ×3 | 12.0 | 12.0 | 100% | 0.0 |
| `step` | Z-vector ×3 | 26.6 | 26.6 | 100% | 0.0 |

## Each total, inside

### `cold`

| | Total s | In the J/K pass s | Outside it, waiting s | Outside it, not waiting s | No scope s |
|---|---|---|---|---|---|
| The Lagrangian's Z-vector | 46.0 | 6.6 | 15.7 | 23.7 | 0.02 |
| h_PQ's Z-vector | 20.3 | 2.9 | 6.9 | 10.5 | 0.01 |
| The CASSCF's `step` | 16.1 | 6.0 | 4.4 | 5.7 | 0.00 |

#### The Lagrangian's Z-vector, `cold`

| Scope | Under | Calls | Own s | Waits s | Not waiting s | Cause |
|---|---|---|---|---|---|---|
| the J/K pass (broadcast, contract, reduce) | | | 6.58 | 5.86 | 0.71 | J/K |
| adjoint maps | H̃ product, H̃'s coupled product | 110 | 15.89 | 0.00 | 15.89 | host maps |
| CI solve | H̃ product | 106 | 13.57 | 12.73 | 0.84 | CI solves |
| derivative maps | H̃ product, H̃'s coupled product | 108 | 5.91 | 0.00 | 5.91 | host maps |
| RDMs | H̃ product, H̃'s coupled product | 110 | 2.49 | 2.39 | 0.10 | RDMs and their read |
| H₀ sigmas | CI solve, w, the CI rows' solve | 4212 | 0.77 | 0.00 | 0.77 | CI solves |
| overlaps read | H̃ product | 106 | 0.31 | 0.30 | 0.01 | reads and uploads |
| w, the CI rows' solve | the total | 2 | 0.30 | 0.28 | 0.02 | CI solves |
| H's product | H̃ product, H̃'s coupled product | 108 | 0.04 | 0.00 | 0.04 | H's own product |
| derivative sigmas | H̃ product, H̃'s coupled product | 108 | 0.04 | 0.00 | 0.04 | derivative sigmas |
| the columns' solve | the total | 2 | 0.02 | 0.01 | 0.01 | δ and the outer solves |
| responses up | H̃ product, H̃'s coupled product | 110 | 0.02 | 0.00 | 0.02 | reads and uploads |
| H̃'s coupled product | the total | 4 | 0.01 | 0.01 | 0.00 | δ and the outer solves |
| columns down | H̃ product | 106 | 0.01 | 0.00 | 0.00 | reads and uploads |
| δ assembled | H̃ product | 106 | 0.01 | 0.00 | 0.01 | δ and the outer solves |
| probe column | the total | 2 | 0.01 | 0.00 | 0.00 | δ and the outer solves |
| H̃ product | probe column, the columns' solve | 106 | 0.00 | 0.00 | 0.00 | δ and the outer solves |
| preconditioner | the total | 2 | 0.00 | 0.00 | 0.00 | δ and the outer solves |
| rest: The Lagrangian's Z-vector, no scope | | | 0.02 | 0.00 | 0.02 | no scope |

#### h_PQ's Z-vector, `cold`

| Scope | Under | Calls | Own s | Waits s | Not waiting s | Cause |
|---|---|---|---|---|---|---|
| the J/K pass (broadcast, contract, reduce) | | | 2.93 | 2.61 | 0.33 | J/K |
| adjoint maps | H̃'s coupled product, H̃ product | 49 | 6.92 | 0.00 | 6.92 | host maps |
| CI solve | H̃ product | 47 | 5.88 | 5.51 | 0.37 | CI solves |
| derivative maps | H̃'s coupled product, H̃ product | 48 | 2.78 | 0.00 | 2.78 | host maps |
| RDMs | H̃'s coupled product, H̃ product | 49 | 1.10 | 1.06 | 0.05 | RDMs and their read |
| H₀ sigmas | w, the CI rows' solve, CI solve | 1837 | 0.34 | 0.00 | 0.34 | CI solves |
| w, the CI rows' solve | the total | 1 | 0.17 | 0.15 | 0.01 | CI solves |
| overlaps read | H̃ product | 47 | 0.14 | 0.13 | 0.01 | reads and uploads |
| H's product | H̃'s coupled product, H̃ product | 48 | 0.02 | 0.00 | 0.02 | H's own product |
| derivative sigmas | H̃'s coupled product, H̃ product | 48 | 0.02 | 0.00 | 0.02 | derivative sigmas |
| the columns' solve | the total | 1 | 0.01 | 0.01 | 0.01 | δ and the outer solves |
| responses up | H̃'s coupled product, H̃ product | 49 | 0.01 | 0.00 | 0.01 | reads and uploads |
| H̃'s coupled product | the total | 2 | 0.01 | 0.01 | 0.00 | δ and the outer solves |
| columns down | H̃ product | 47 | 0.00 | 0.00 | 0.00 | reads and uploads |
| δ assembled | H̃ product | 47 | 0.00 | 0.00 | 0.00 | δ and the outer solves |
| H̃ product | the columns' solve | 47 | 0.00 | 0.00 | 0.00 | δ and the outer solves |
| preconditioner | the total | 1 | 0.00 | 0.00 | 0.00 | δ and the outer solves |
| probe column | the total | 1 | 0.00 | 0.00 | 0.00 | δ and the outer solves |
| rest: h_PQ's Z-vector, no scope | | | 0.01 | 0.00 | 0.01 | no scope |

#### The CASSCF's `step`, `cold`

| Scope | Under | Calls | Own s | Waits s | Not waiting s | Cause |
|---|---|---|---|---|---|---|
| the J/K pass (broadcast, contract, reduce) | | | 6.03 | 5.51 | 0.53 | J/K |
| adjoint maps | H̃ product | 28 | 3.82 | 0.00 | 3.82 | host maps |
| CI solve | H̃ product | 32 | 3.77 | 3.55 | 0.22 | CI solves |
| derivative maps | H̃ product | 28 | 1.39 | 0.00 | 1.39 | host maps |
| RDMs | H̃ product | 28 | 0.68 | 0.66 | 0.02 | RDMs and their read |
| H₀ sigmas | CI solve | 1129 | 0.19 | 0.00 | 0.19 | CI solves |
| overlaps read | H̃ product | 32 | 0.08 | 0.08 | 0.00 | reads and uploads |
| H̃'s setup | the total | 4 | 0.07 | 0.06 | 0.01 | H̃'s setup |
| H's subspaces | the total | 4 | 0.03 | 0.00 | 0.03 | H's own product |
| TRAH | the total | 4 | 0.02 | 0.01 | 0.01 | δ and the outer solves |
| H's product | H̃ product | 32 | 0.01 | 0.00 | 0.01 | H's own product |
| derivative sigmas | H̃ product | 28 | 0.01 | 0.00 | 0.01 | derivative sigmas |
| responses up | H̃ product | 32 | 0.00 | 0.00 | 0.00 | reads and uploads |
| columns down | H̃ product | 32 | 0.00 | 0.00 | 0.00 | reads and uploads |
| δ assembled | H̃ product | 32 | 0.00 | 0.00 | 0.00 | δ and the outer solves |
| H̃ product | TRAH | 32 | 0.00 | 0.00 | 0.00 | δ and the outer solves |
| rest: The CASSCF's `step`, no scope | | | 0.00 | 0.00 | 0.00 | no scope |

### `step`

| | Total s | In the J/K pass s | Outside it, waiting s | Outside it, not waiting s | No scope s |
|---|---|---|---|---|---|
| The Lagrangian's Z-vector | 18.0 | 2.7 | 5.8 | 9.5 | 0.04 |
| h_PQ's Z-vector | 10.0 | 1.5 | 3.2 | 5.3 | 0.02 |
| The CASSCF's `step` | 12.0 | 4.6 | 3.2 | 4.3 | 0.00 |

#### The Lagrangian's Z-vector, `step`

| Scope | Under | Calls | Own s | Waits s | Not waiting s | Cause |
|---|---|---|---|---|---|---|
| the J/K pass (broadcast, contract, reduce) | | | 2.68 | 2.39 | 0.29 | J/K |
| adjoint maps | H̃'s coupled product, H̃ product | 46 | 6.39 | 0.00 | 6.39 | host maps |
| CI solve | H̃ product | 40 | 4.79 | 4.51 | 0.28 | CI solves |
| derivative maps | H̃'s coupled product, H̃ product | 44 | 2.43 | 0.00 | 2.43 | host maps |
| RDMs | H̃'s coupled product, H̃ product | 46 | 1.05 | 1.00 | 0.04 | RDMs and their read |
| H₀ sigmas | w, the CI rows' solve, CI solve | 1509 | 0.27 | 0.00 | 0.27 | CI solves |
| w, the CI rows' solve | the total | 2 | 0.14 | 0.14 | 0.01 | CI solves |
| overlaps read | H̃ product | 40 | 0.12 | 0.11 | 0.00 | reads and uploads |
| H̃'s coupled product | the total | 6 | 0.02 | 0.02 | 0.00 | δ and the outer solves |
| H's product | H̃'s coupled product, H̃ product | 44 | 0.02 | 0.00 | 0.02 | H's own product |
| derivative sigmas | H̃'s coupled product, H̃ product | 44 | 0.02 | 0.00 | 0.02 | derivative sigmas |
| the columns' solve | the total | 2 | 0.01 | 0.01 | 0.00 | δ and the outer solves |
| responses up | H̃'s coupled product, H̃ product | 46 | 0.01 | 0.00 | 0.01 | reads and uploads |
| columns down | H̃ product | 40 | 0.00 | 0.00 | 0.00 | reads and uploads |
| δ assembled | H̃ product | 40 | 0.00 | 0.00 | 0.00 | δ and the outer solves |
| H̃ product | the columns' solve | 40 | 0.00 | 0.00 | 0.00 | δ and the outer solves |
| preconditioner | the total | 2 | 0.00 | 0.00 | 0.00 | δ and the outer solves |
| probe column | the total | 2 | 0.00 | 0.00 | 0.00 | δ and the outer solves |
| rest: The Lagrangian's Z-vector, no scope | | | 0.04 | 0.00 | 0.04 | no scope |

#### h_PQ's Z-vector, `step`

| Scope | Under | Calls | Own s | Waits s | Not waiting s | Cause |
|---|---|---|---|---|---|---|
| the J/K pass (broadcast, contract, reduce) | | | 1.51 | 1.36 | 0.15 | J/K |
| adjoint maps | H̃'s coupled product, H̃ product | 26 | 3.62 | 0.00 | 3.62 | host maps |
| CI solve | H̃ product | 23 | 2.61 | 2.45 | 0.15 | CI solves |
| derivative maps | H̃'s coupled product, H̃ product | 25 | 1.30 | 0.00 | 1.30 | host maps |
| RDMs | H̃'s coupled product, H̃ product | 26 | 0.59 | 0.56 | 0.02 | RDMs and their read |
| H₀ sigmas | w, the CI rows' solve, CI solve | 819 | 0.15 | 0.00 | 0.15 | CI solves |
| w, the CI rows' solve | the total | 1 | 0.08 | 0.08 | 0.00 | CI solves |
| overlaps read | H̃ product | 23 | 0.07 | 0.07 | 0.00 | reads and uploads |
| H̃'s coupled product | the total | 3 | 0.01 | 0.01 | 0.00 | δ and the outer solves |
| H's product | H̃'s coupled product, H̃ product | 25 | 0.01 | 0.00 | 0.01 | H's own product |
| derivative sigmas | H̃'s coupled product, H̃ product | 25 | 0.01 | 0.00 | 0.01 | derivative sigmas |
| the columns' solve | the total | 1 | 0.01 | 0.00 | 0.00 | δ and the outer solves |
| responses up | H̃'s coupled product, H̃ product | 26 | 0.00 | 0.00 | 0.00 | reads and uploads |
| columns down | H̃ product | 23 | 0.00 | 0.00 | 0.00 | reads and uploads |
| δ assembled | H̃ product | 23 | 0.00 | 0.00 | 0.00 | δ and the outer solves |
| H̃ product | the columns' solve | 23 | 0.00 | 0.00 | 0.00 | δ and the outer solves |
| preconditioner | the total | 1 | 0.00 | 0.00 | 0.00 | δ and the outer solves |
| probe column | the total | 1 | 0.00 | 0.00 | 0.00 | δ and the outer solves |
| rest: h_PQ's Z-vector, no scope | | | 0.02 | 0.00 | 0.02 | no scope |

#### The CASSCF's `step`, `step`

| Scope | Under | Calls | Own s | Waits s | Not waiting s | Cause |
|---|---|---|---|---|---|---|
| the J/K pass (broadcast, contract, reduce) | | | 4.57 | 4.12 | 0.45 | J/K |
| adjoint maps | H̃ product | 21 | 2.82 | 0.00 | 2.82 | host maps |
| CI solve | H̃ product | 24 | 2.78 | 2.62 | 0.16 | CI solves |
| derivative maps | H̃ product | 21 | 1.05 | 0.00 | 1.05 | host maps |
| RDMs | H̃ product | 21 | 0.51 | 0.49 | 0.02 | RDMs and their read |
| H₀ sigmas | CI solve | 843 | 0.14 | 0.00 | 0.14 | CI solves |
| overlaps read | H̃ product | 24 | 0.06 | 0.06 | 0.00 | reads and uploads |
| H̃'s setup | the total | 3 | 0.05 | 0.05 | 0.01 | H̃'s setup |
| H's subspaces | the total | 3 | 0.03 | 0.00 | 0.03 | H's own product |
| TRAH | the total | 3 | 0.01 | 0.00 | 0.01 | δ and the outer solves |
| H's product | H̃ product | 24 | 0.01 | 0.00 | 0.01 | H's own product |
| derivative sigmas | H̃ product | 21 | 0.01 | 0.00 | 0.01 | derivative sigmas |
| responses up | H̃ product | 24 | 0.00 | 0.00 | 0.00 | reads and uploads |
| columns down | H̃ product | 24 | 0.00 | 0.00 | 0.00 | reads and uploads |
| δ assembled | H̃ product | 24 | 0.00 | 0.00 | 0.00 | δ and the outer solves |
| H̃ product | TRAH | 24 | 0.00 | 0.00 | 0.00 | δ and the outer solves |
| rest: The CASSCF's `step`, no scope | | | 0.00 | 0.00 | 0.00 | no scope |

## Acceptance

`ledger.py solves`' check:

- `cold`, The Lagrangian's Z-vector: the named rows cover 45.97 of 45.99 s, no scope 0.02 s (0.0%) against 5%: PASS
- `cold`, h_PQ's Z-vector: the named rows cover 20.32 of 20.33 s, no scope 0.01 s (0.0%) against 5%: PASS
- `cold`, The CASSCF's `step`: the named rows cover 16.11 of 16.11 s, no scope 0.00 s (0.0%) against 5%: PASS
- `cold`: the scopes' cost n × t = 9254 × 340 ns = 3.15 ms, 0.0012% of the steps' runs 252.2 s, against 2%: PASS
- `cold`, not checked: the steps' runs 252.2 s against #6010's 231.7 s (+8.9%; `execute` 251.9 s against 231.3 s). The two-run form fails 2 %; the rows that moved over 0.4 s: The class walks backwards 52.20 → 56.12 s; The state's orbital source, z^c and Φ, right-hand side 10.83 → 23.56 s; The Lagrangian's Z-vector 45.05 → 45.99 s; h_PQ's orbital source, z^c and Φ, right-hand side 5.28 → 5.99 s.
- `step`, The Lagrangian's Z-vector: the named rows cover 17.94 of 17.98 s, no scope 0.04 s (0.2%) against 5%: PASS
- `step`, h_PQ's Z-vector: the named rows cover 9.96 of 9.98 s, no scope 0.02 s (0.2%) against 5%: PASS
- `step`, The CASSCF's `step`: the named rows cover 12.04 of 12.04 s, no scope 0.00 s (0.0%) against 5%: PASS
- `step`: the scopes' cost n × t = 4191 × 340 ns = 1.43 ms, 0.0008% of the steps' runs 180.5 s, against 2%: PASS
- `step`, not checked: the steps' runs 180.5 s against #6010's 187.7 s (-3.9%; `execute` 190.9 s against 199.2 s). The two-run form fails 2 %; the rows that moved over 0.4 s: The CASSCF 16.96 → 16.15 s; E[W]'s walk forward 7.19 → 6.71 s; The class walks backwards 54.64 → 52.03 s; The state's orbital source, z^c and Φ, right-hand side 11.53 → 10.34 s; h_PQ's orbital source, z^c and Φ, right-hand side 5.96 → 5.41 s; The derivative pass, an adjoint each 23.38 → 22.72 s.
