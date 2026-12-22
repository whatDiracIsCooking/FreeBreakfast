# The class walks backwards, fixed against a seed

Written by `ledger.py walks` from `runs/`'s two runs of the step (`README.md`
says how they were run): the inside of `redundancy.md`'s row "The class walks
backwards", `nevpt2_response › lagrangian › E[W] backwards › qd walk
backwards`. One row a scope under it, at its own time (its total less its
children's), the scope's path written down to it; "rest:" is the walks'
time no scope under it covers. Run 0 walks two seeds at once (the state's
and the coupling's, `qd_adjoint_seeds`), run 1 one, over the same two kets.
So one seed is run 1's seconds, the second seed's increment is run 0's less
run 1's, and the three-seed walk #4845's one run would make is projected at
that increment again: projected, not measured. Waits are the host's time
blocked in a sync inside the row, its own. The walks' fetch, slab and drain
scopes are `trace` scopes; a run records every level, so the runs'
`log_level = "debug"` keeps them.

Missing scopes, named and not added here: the seven classes' `reverse` calls
inside `ket backwards` have no scope each, so the classes other than Sijrs
are one row, and a ket's walk is not split by class. That row is `ket
backwards`' own time, every second inside it its fetch, slab, drain and
hand-off scopes do not cover: the classes' kernels and their host waits,
and the walk's framing beside them. It is a named row, as `redundancy.md`
names a step with no scopes by its run, so the walks' own "rest:" row is
only the time outside the two kets' walks, Sijrs' and the flush.

### Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT

| Row (own time) | Run 0 calls | Run 0 s | Run 0 waits s | Run 1 calls | Run 1 s | One seed s | Second seed s | Three seeds s (projected) |
|---|---|---|---|---|---|---|---|---|
| ket backwards' own: the seven classes' reverse | 2 | 1.402 | 0.078 | 2 | 0.893 | 0.893 | +0.510 | 1.912 |
| ket backwards › the slab's own | 18 | 0.001 | 0.000 | 18 | 0.000 | 0.000 | +0.000 | 0.001 |
| ket backwards › slab › the fetch less its gather: upload and waits | 1 | 0.001 | 0.001 | 1 | 0.001 | 0.001 | -0.000 | 0.001 |
| ket backwards › slab › block fetch › the gather, a host loop | 1 | 0.004 | 0.000 | 1 | 0.004 | 0.004 | +0.000 | 0.004 |
| ket backwards › the drain less its scatter: download and waits | 44 | 0.033 | 0.033 | 0 | 0.000 | 0.000 | +0.033 | 0.066 |
| ket backwards › bars drain › the scatter onto Λ's host rows, a host loop | 44 | 0.058 | 0.000 | 0 | 0.000 | 0.000 | +0.058 | 0.117 |
| ket backwards › the fetch less its gather: upload and waits | 1 | 0.001 | 0.001 | 1 | 0.001 | 0.001 | -0.000 | 0.001 |
| ket backwards › block fetch › the gather, a host loop | 1 | 0.004 | 0.000 | 1 | 0.004 | 0.004 | +0.000 | 0.004 |
| ket backwards › the pairs' bars copied aside | 4 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | +0.000 | 0.000 |
| sijrs backwards' own: Sijrs' reverse | 1 | 0.024 | 0.020 | 1 | 0.028 | 0.028 | -0.004 | 0.020 |
| sijrs backwards › the slab's own | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | +0.000 | 0.000 |
| sijrs backwards › the drain less its scatter: download and waits | 12 | 0.008 | 0.008 | 0 | 0.000 | 0.000 | +0.008 | 0.017 |
| sijrs backwards › bars drain › the scatter onto Λ's host rows, a host loop | 12 | 0.013 | 0.000 | 0 | 0.000 | 0.000 | +0.013 | 0.026 |
| the flush's own | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | -0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 4 | 0.000 | 0.000 | 2 | 0.001 | 0.001 | -0.001 | -0.001 |
| bars flush › bars drain › the scatter onto Λ's host rows, a host loop | 4 | 0.000 | 0.000 | 2 | 0.008 | 0.008 | -0.008 | -0.007 |
| rest: qd walk backwards, no scope | 1 | 0.000 | | 1 | 0.000 | 0.000 | -0.000 | 0.000 |
| **The class walks backwards** | 1 | **1.550** | | 1 | **0.940** | 0.940 | +0.610 | 2.160 |

Beside it in `E[W] backwards`, outside the walks' scope and its sum, #4851's synced RDM rows:

| Row | Run 0 calls | Run 0 s | Run 1 calls | Run 1 s | One seed s | Second seed s | Three seeds s (projected) |
|---|---|---|---|---|---|---|---|
| `trans_rdm3_adjoint`'s fold of the held pairs | 1 | 0.012 | 1 | 0.006 | 0.006 | +0.006 | 0.018 |
| `rdm3_adjoint` | 2 | 0.040 | 1 | 0.020 | 0.020 | +0.020 | 0.060 |

What each open lever can reach, read off the rows, an upper bound in seconds (the three overlap, so they do not add):

| Lever | What it can remove | Run 0 s | Run 1 s | One seed s | Second seed s | Three seeds s (projected) |
|---|---|---|---|---|---|---|
| #4457, the fetch gather-free (`upload_2d`) | every gather | 0.008 | 0.008 | 0.008 | +0.000 | 0.008 |
| #4661, fetch and drain on a side stream | every drain (its scatter and waits) and every fetch less its gather, at most the classes' own time it can hide behind | 0.115 | 0.011 | 0.011 | +0.104 | 0.219 |
| #4648, `tile_mib` 512 for 256 | every fetch and drain, at calls in proportion to 1 / columns a slot (1 − 1.00) | 0.000 | 0.000 | 0.000 | +0.000 | 0.000 |

#4648's counts: the frame is 976 aux, 31 core, 10 active and 159 virtual orbitals, so B_cv is 4929 columns of 976 aux. A slot holds 4929 columns at 256 MiB (B_cv whole), 4929 columns at 512 MiB (B_cv whole), and at k seeds the source's runs and each seed's bar slot are a k-th of that: run 0 (k = 2) 2464 columns a fetch at 256 MiB, run 1 (k = 1) 4929. The walks made 2 and 2 fetches and 60 and 2 drains. The bound counts a fetch's and a drain's whole time as per call; #4457's H100 measurement saw the counts fall 3.7× (5773 → 1573) from 256 to 512 MiB, more than the columns' 2×, so a cap's real saving can pass this row's.

The three rows that lead, at three seeds projected:

- ket backwards' own: the seven classes' reverse: 1.912 s. No open lever.
- ket backwards › bars drain › the scatter onto Λ's host rows, a host loop: 0.117 s. Lever: #4661 (the drain on a side stream) and #4648 (fewer drains).
- ket backwards › the drain less its scatter: download and waits: 0.066 s. Lever: #4661 and #4648.

Acceptance (`ledger.py walks`' check):

- run 0: the named rows sum to the walks' 1.550 s within 0.000 s (the rest row), against 1.0 s: pass
- run 1: the named rows sum to the walks' 0.940 s within 0.000 s (the rest row), against 1.0 s: pass
- run 0: QD energies [-386.9621125527887, -386.79677635925844] against redundancy.md's [-386.96211255278905, -386.79677635925833]: max |ΔE| 3.41e-13 hartree against 1e-10: pass
- run 1: QD energies [-386.96211255278894, -386.79677635925833] against redundancy.md's [-386.96211255279, -386.79677635925856]: max |ΔE| 1.08e-12 hartree against 1e-10: pass

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT (not gated)

| Row (own time) | Run 0 calls | Run 0 s | Run 0 waits s | Run 1 calls | Run 1 s | One seed s | Second seed s | Three seeds s (projected) |
|---|---|---|---|---|---|---|---|---|
| ket backwards' own: the seven classes' reverse | 2 | 25.643 | 1.240 | 2 | 15.311 | 15.311 | +10.332 | 35.974 |
| ket backwards › the slab's own | 76 | 0.016 | 0.000 | 76 | 0.014 | 0.014 | +0.002 | 0.018 |
| ket backwards › slab › the fetch less its gather: upload and waits | 414 | 0.493 | 0.485 | 222 | 0.491 | 0.491 | +0.002 | 0.495 |
| ket backwards › slab › block fetch › the gather, a host loop | 414 | 2.693 | 0.000 | 222 | 2.675 | 2.675 | +0.018 | 2.712 |
| ket backwards › the fetch less its gather: upload and waits | 824 | 1.101 | 1.084 | 192 | 0.455 | 0.455 | +0.646 | 1.747 |
| ket backwards › block fetch › the gather, a host loop | 824 | 4.535 | 0.000 | 192 | 2.233 | 2.233 | +2.303 | 6.838 |
| ket backwards › the drain less its scatter: download and waits | 872 | 1.362 | 1.354 | 204 | 0.656 | 0.656 | +0.706 | 2.068 |
| ket backwards › bars drain › the scatter onto Λ's host rows, a host loop | 872 | 5.354 | 0.000 | 204 | 2.710 | 2.710 | +2.644 | 7.998 |
| ket backwards › the pairs' bars copied aside | 4 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | +0.000 | 0.001 |
| sijrs backwards' own: Sijrs' reverse | 1 | 0.834 | 0.062 | 1 | 0.843 | 0.843 | -0.009 | 0.825 |
| sijrs backwards › the slab's own | 9 | 0.007 | 0.000 | 9 | 0.003 | 0.003 | +0.004 | 0.011 |
| sijrs backwards › slab › the fetch less its gather: upload and waits | 235 | 0.691 | 0.687 | 61 | 0.554 | 0.554 | +0.137 | 0.828 |
| sijrs backwards › slab › block fetch › the gather, a host loop | 235 | 1.240 | 0.000 | 61 | 0.668 | 0.668 | +0.573 | 1.813 |
| sijrs backwards › the fetch less its gather: upload and waits | 234 | 0.289 | 0.284 | 53 | 0.130 | 0.130 | +0.159 | 0.448 |
| sijrs backwards › block fetch › the gather, a host loop | 234 | 1.234 | 0.000 | 53 | 0.607 | 0.607 | +0.627 | 1.861 |
| sijrs backwards › the drain less its scatter: download and waits | 429 | 0.657 | 0.652 | 99 | 0.389 | 0.389 | +0.268 | 0.925 |
| sijrs backwards › bars drain › the scatter onto Λ's host rows, a host loop | 429 | 2.581 | 0.000 | 99 | 1.297 | 1.297 | +1.283 | 3.864 |
| the flush's own | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | +0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 4 | 0.003 | 0.003 | 2 | 0.004 | 0.004 | -0.001 | 0.003 |
| bars flush › bars drain › the scatter onto Λ's host rows, a host loop | 4 | 0.017 | 0.000 | 2 | 0.022 | 0.022 | -0.005 | 0.012 |
| rest: qd walk backwards, no scope | 1 | 0.000 | | 1 | 0.000 | 0.000 | -0.000 | 0.000 |
| **The class walks backwards** | 1 | **48.752** | | 1 | **29.063** | 29.063 | +19.689 | 68.440 |

Beside it in `E[W] backwards`, outside the walks' scope and its sum, #4851's synced RDM rows:

| Row | Run 0 calls | Run 0 s | Run 1 calls | Run 1 s | One seed s | Second seed s | Three seeds s (projected) |
|---|---|---|---|---|---|---|---|
| `trans_rdm3_adjoint`'s fold of the held pairs | 1 | 0.365 | 1 | 0.183 | 0.183 | +0.182 | 0.547 |
| `rdm3_adjoint` | 2 | 1.184 | 1 | 0.592 | 0.592 | +0.592 | 1.776 |

What each open lever can reach, read off the rows, an upper bound in seconds (the three overlap, so they do not add):

| Lever | What it can remove | Run 0 s | Run 1 s | One seed s | Second seed s | Three seeds s (projected) |
|---|---|---|---|---|---|---|
| #4457, the fetch gather-free (`upload_2d`) | every gather | 9.703 | 6.182 | 6.182 | +3.521 | 13.224 |
| #4661, fetch and drain on a side stream | every drain (its scatter and waits) and every fetch less its gather, at most the classes' own time it can hide behind | 12.548 | 6.709 | 6.709 | +5.839 | 18.387 |
| #4648, `tile_mib` 512 for 256 | every fetch and drain, at calls in proportion to 1 / columns a slot (1 − 0.50) | 11.126 | 6.446 | 6.446 | +4.680 | 15.807 |

#4648's counts: the frame is 2578 aux, 87 core, 12 active and 431 virtual orbitals, so B_cv is 37497 columns of 2578 aux. A slot holds 6507 columns at 256 MiB, 13015 columns at 512 MiB, and at k seeds the source's runs and each seed's bar slot are a k-th of that: run 0 (k = 2) 3253 columns a fetch at 256 MiB, run 1 (k = 1) 6507. The walks made 1707 and 528 fetches and 1305 and 305 drains. The bound counts a fetch's and a drain's whole time as per call; #4457's H100 measurement saw the counts fall 3.7× (5773 → 1573) from 256 to 512 MiB, more than the columns' 2×, so a cap's real saving can pass this row's.

The three rows that lead, at three seeds projected:

- ket backwards' own: the seven classes' reverse: 35.974 s. No open lever.
- ket backwards › bars drain › the scatter onto Λ's host rows, a host loop: 7.998 s. Lever: #4661 (the drain on a side stream) and #4648 (fewer drains).
- ket backwards › block fetch › the gather, a host loop: 6.838 s. Lever: #4457 (the gather) and #4648 (fewer fetches).

L-RSB's same sum, not gated:

- run 0: the named rows sum to the walks' 48.752 s within 0.000 s (the rest row), against 1.0 s: pass
- run 1: the named rows sum to the walks' 29.063 s within 0.000 s (the rest row), against 1.0 s: pass
