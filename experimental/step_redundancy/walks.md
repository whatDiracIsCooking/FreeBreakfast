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

Inside `ket backwards` each of the seven classes' `reverse` calls is a scope
of its own (#4951), `sr backwards` to `sir backwards`, so a ket's walk splits
by class. A class's own row is every second inside its scope its fetch,
slab and drain scopes do not cover: its kernels and their host waits.
`ket backwards`' own row is the walk's framing beside its classes, the pair
bars' zero and the bras' weights; the pairs' hand-off is a row of its own.

### Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT

| Row (own time) | Run 0 calls | Run 0 s | Run 0 waits s | Run 1 calls | Run 1 s | One seed s | Second seed s | Three seeds s (projected) |
|---|---|---|---|---|---|---|---|---|
| ket backwards' own: the framing beside its classes | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | +0.000 | 0.000 |
| ket backwards › sr backwards' own: its reverse | 2 | 0.083 | 0.004 | 2 | 0.075 | 0.075 | +0.008 | 0.091 |
| ket backwards › sr backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | -0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | 2 | 0.078 | 0.004 | 2 | 0.072 | 0.072 | +0.006 | 0.083 |
| ket backwards › si backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | +0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | 2 | 0.147 | 0.006 | 2 | 0.089 | 0.089 | +0.058 | 0.205 |
| ket backwards › sijr backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | +0.000 | 0.000 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | 1 | 0.001 | 0.001 | 1 | 0.001 | 0.001 | +0.000 | 0.001 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | 10 | 0.005 | 0.005 | 0 | 0.000 | 0.000 | +0.005 | 0.010 |
| ket backwards › sijr backwards › bars drain › the scatter onto Λ's host rows, a host loop | 10 | 0.015 | 0.000 | 0 | 0.000 | 0.000 | +0.015 | 0.030 |
| ket backwards › srsi backwards' own: its reverse | 2 | 0.807 | 0.037 | 2 | 0.483 | 0.483 | +0.324 | 1.132 |
| ket backwards › srsi backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | +0.000 | 0.000 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | 22 | 0.025 | 0.024 | 0 | 0.000 | 0.000 | +0.025 | 0.049 |
| ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop | 22 | 0.029 | 0.000 | 0 | 0.000 | 0.000 | +0.029 | 0.057 |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | 1 | 0.001 | 0.001 | 1 | 0.003 | 0.003 | -0.002 | -0.001 |
| ket backwards › srs backwards' own: its reverse | 2 | 0.161 | 0.012 | 2 | 0.106 | 0.106 | +0.055 | 0.215 |
| ket backwards › srs backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | -0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | 2 | 0.020 | 0.004 | 2 | 0.014 | 0.014 | +0.006 | 0.026 |
| ket backwards › sij backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | -0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | 2 | 0.077 | 0.012 | 2 | 0.052 | 0.052 | +0.025 | 0.102 |
| ket backwards › sir backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | +0.000 | 0.000 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | 12 | 0.004 | 0.004 | 0 | 0.000 | 0.000 | +0.004 | 0.008 |
| ket backwards › sir backwards › bars drain › the scatter onto Λ's host rows, a host loop | 12 | 0.015 | 0.000 | 0 | 0.000 | 0.000 | +0.015 | 0.030 |
| ket backwards › the pairs' bars copied aside | 4 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | +0.000 | 0.000 |
| sijrs backwards' own: Sijrs' reverse | 1 | 0.024 | 0.020 | 1 | 0.028 | 0.028 | -0.004 | 0.020 |
| sijrs backwards › the slab's own | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | +0.000 | 0.000 |
| sijrs backwards › the drain less its scatter: download and waits | 12 | 0.008 | 0.008 | 0 | 0.000 | 0.000 | +0.008 | 0.017 |
| sijrs backwards › bars drain › the scatter onto Λ's host rows, a host loop | 12 | 0.013 | 0.000 | 0 | 0.000 | 0.000 | +0.013 | 0.026 |
| the flush's own | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | -0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 4 | 0.000 | 0.000 | 2 | 0.001 | 0.001 | -0.001 | -0.001 |
| bars flush › bars drain › the scatter onto Λ's host rows, a host loop | 4 | 0.000 | 0.000 | 2 | 0.008 | 0.008 | -0.008 | -0.008 |
| rest: qd walk backwards, no scope | 1 | 0.000 | | 1 | 0.000 | 0.000 | +0.000 | 0.000 |
| **The class walks backwards** | 1 | **1.513** | | 1 | **0.933** | 0.933 | +0.581 | 2.094 |

Beside it in `E[W] backwards`, outside the walks' scope and its sum, #4851's synced RDM rows:

| Row | Run 0 calls | Run 0 s | Run 1 calls | Run 1 s | One seed s | Second seed s | Three seeds s (projected) |
|---|---|---|---|---|---|---|---|
| `trans_rdm3_adjoint`'s fold of the held pairs | 1 | 0.012 | 1 | 0.006 | 0.006 | +0.006 | 0.018 |
| `rdm3_adjoint` | 2 | 0.040 | 1 | 0.020 | 0.020 | +0.020 | 0.060 |

What each open lever can reach, read off the rows, an upper bound in seconds (the three overlap, so they do not add):

| Lever | What it can remove | Run 0 s | Run 1 s | One seed s | Second seed s | Three seeds s (projected) |
|---|---|---|---|---|---|---|
| #4457, the fetch gather-free (`upload_2d`) | every gather | 0.000 | 0.000 | 0.000 | +0.000 | 0.000 |
| #4661, fetch and drain on a side stream | every drain (its scatter and waits) and every fetch less its gather, at most the classes' own time it can hide behind | 0.116 | 0.014 | 0.014 | +0.102 | 0.218 |
| #4648, `tile_mib` 512 for 256 | every fetch and drain, at calls in proportion to 1 / columns a slot (1 − 1.00) | 0.000 | 0.000 | 0.000 | +0.000 | 0.000 |

#4648's counts: the frame is 976 aux, 31 core, 10 active and 159 virtual orbitals, so B_cv is 4929 columns of 976 aux. A slot holds 4929 columns at 256 MiB (B_cv whole), 4929 columns at 512 MiB (B_cv whole), and at k seeds the source's runs and each seed's bar slot are a k-th of that: run 0 (k = 2) 2464 columns a fetch at 256 MiB, run 1 (k = 1) 4929. The walks made 2 and 2 fetches and 60 and 2 drains. The bound counts a fetch's and a drain's whole time as per call; #4457's H100 measurement saw the counts fall 3.7× (5773 → 1573) from 256 to 512 MiB, more than the columns' 2×, so a cap's real saving can pass this row's.

The three rows that lead, at three seeds projected:

- ket backwards › srsi backwards' own: its reverse: 1.132 s. No open lever.
- ket backwards › srs backwards' own: its reverse: 0.215 s. No open lever.
- ket backwards › sijr backwards' own: its reverse: 0.205 s. No open lever.

Acceptance (`ledger.py walks`' check):

- run 0: the named rows sum to the walks' 1.513 s within 0.000 s (the rest row), against 1.0 s: pass
- run 1: the named rows sum to the walks' 0.933 s within 0.000 s (the rest row), against 1.0 s: pass
- run 0: `ket backwards`' 1.467 s is its seven classes' 1.467 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
- run 1: `ket backwards`' 0.895 s is its seven classes' 0.895 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
- run 0: QD energies [-386.9621125527891, -386.7967763592578] against redundancy.md's [-386.9621125527896, -386.79677635925907]: max |ΔE| 1.25e-12 hartree against 1e-10: pass
- run 1: QD energies [-386.96211255278934, -386.7967763592576] against redundancy.md's [-386.9621125527899, -386.79677635925884]: max |ΔE| 1.25e-12 hartree against 1e-10: pass

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT (not gated)

| Row (own time) | Run 0 calls | Run 0 s | Run 0 waits s | Run 1 calls | Run 1 s | One seed s | Second seed s | Three seeds s (projected) |
|---|---|---|---|---|---|---|---|---|
| ket backwards' own: the framing beside its classes | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | -0.000 | 0.000 |
| ket backwards › sr backwards' own: its reverse | 2 | 0.202 | 0.021 | 2 | 0.174 | 0.174 | +0.027 | 0.229 |
| ket backwards › sr backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | -0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | 2 | 0.172 | 0.020 | 2 | 0.155 | 0.155 | +0.017 | 0.188 |
| ket backwards › si backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | -0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | 2 | 3.638 | 0.142 | 2 | 2.177 | 2.177 | +1.460 | 5.098 |
| ket backwards › sijr backwards › the slab's own | 6 | 0.001 | 0.000 | 6 | 0.000 | 0.000 | +0.000 | 0.001 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | 26 | 0.043 | 0.042 | 14 | 0.048 | 0.048 | -0.005 | 0.037 |
| ket backwards › sijr backwards › the fetch less its gather: upload and waits | 48 | 0.146 | 0.146 | 12 | 0.068 | 0.068 | +0.078 | 0.224 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | 46 | 0.055 | 0.055 | 11 | 0.026 | 0.026 | +0.029 | 0.084 |
| ket backwards › sijr backwards › bars drain › the scatter onto Λ's host rows, a host loop | 46 | 0.308 | 0.000 | 11 | 0.153 | 0.153 | +0.155 | 0.464 |
| ket backwards › srsi backwards' own: its reverse | 2 | 18.828 | 0.860 | 2 | 11.320 | 11.320 | +7.508 | 26.336 |
| ket backwards › srsi backwards › the slab's own | 56 | 0.006 | 0.000 | 56 | 0.004 | 0.004 | +0.002 | 0.007 |
| ket backwards › srsi backwards › slab › the fetch less its gather: upload and waits | 364 | 0.535 | 0.533 | 196 | 0.531 | 0.531 | +0.004 | 0.540 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | 778 | 1.255 | 1.249 | 181 | 0.603 | 0.603 | +0.652 | 1.907 |
| ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop | 778 | 4.619 | 0.000 | 181 | 2.459 | 2.459 | +2.160 | 6.779 |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | 728 | 1.403 | 1.393 | 168 | 0.714 | 0.714 | +0.688 | 2.091 |
| ket backwards › srs backwards' own: its reverse | 2 | 1.740 | 0.138 | 2 | 1.078 | 1.078 | +0.662 | 2.402 |
| ket backwards › srs backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | +0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | 2 | 0.089 | 0.008 | 2 | 0.064 | 0.064 | +0.025 | 0.114 |
| ket backwards › sij backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | -0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | 2 | 0.727 | 0.054 | 2 | 0.454 | 0.454 | +0.273 | 1.000 |
| ket backwards › sir backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | +0.000 | 0.000 |
| ket backwards › sir backwards › slab › the fetch less its gather: upload and waits | 24 | 0.031 | 0.031 | 12 | 0.031 | 0.031 | +0.000 | 0.031 |
| ket backwards › sir backwards › the fetch less its gather: upload and waits | 48 | 0.078 | 0.077 | 12 | 0.038 | 0.038 | +0.040 | 0.117 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | 48 | 0.058 | 0.058 | 12 | 0.026 | 0.026 | +0.032 | 0.090 |
| ket backwards › sir backwards › bars drain › the scatter onto Λ's host rows, a host loop | 48 | 0.322 | 0.000 | 12 | 0.153 | 0.153 | +0.169 | 0.490 |
| ket backwards › the pairs' bars copied aside | 4 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | +0.000 | 0.000 |
| sijrs backwards' own: Sijrs' reverse | 1 | 0.301 | 0.029 | 1 | 0.315 | 0.315 | -0.014 | 0.288 |
| sijrs backwards › the slab's own | 18 | 0.003 | 0.000 | 18 | 0.002 | 0.002 | +0.001 | 0.005 |
| sijrs backwards › slab › the fetch less its gather: upload and waits | 250 | 1.454 | 1.452 | 120 | 1.411 | 1.411 | +0.043 | 1.497 |
| sijrs backwards › the fetch less its gather: upload and waits | 233 | 0.528 | 0.525 | 105 | 0.516 | 0.516 | +0.012 | 0.539 |
| sijrs backwards › the drain less its scatter: download and waits | 456 | 0.673 | 0.668 | 192 | 0.601 | 0.601 | +0.071 | 0.744 |
| sijrs backwards › bars drain › the scatter onto Λ's host rows, a host loop | 456 | 2.594 | 0.000 | 192 | 2.506 | 2.506 | +0.088 | 2.682 |
| the flush's own | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | +0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 4 | 0.003 | 0.003 | 2 | 0.004 | 0.004 | -0.001 | 0.001 |
| bars flush › bars drain › the scatter onto Λ's host rows, a host loop | 4 | 0.015 | 0.000 | 2 | 0.023 | 0.023 | -0.008 | 0.007 |
| rest: qd walk backwards, no scope | 1 | 0.000 | | 1 | 0.000 | 0.000 | +0.000 | 0.000 |
| **The class walks backwards** | 1 | **39.825** | | 1 | **25.656** | 25.656 | +14.169 | 53.994 |

Beside it in `E[W] backwards`, outside the walks' scope and its sum, #4851's synced RDM rows:

| Row | Run 0 calls | Run 0 s | Run 1 calls | Run 1 s | One seed s | Second seed s | Three seeds s (projected) |
|---|---|---|---|---|---|---|---|
| `trans_rdm3_adjoint`'s fold of the held pairs | 1 | 0.365 | 1 | 0.182 | 0.182 | +0.183 | 0.548 |
| `rdm3_adjoint` | 2 | 1.183 | 1 | 0.592 | 0.592 | +0.590 | 1.773 |

What each open lever can reach, read off the rows, an upper bound in seconds (the three overlap, so they do not add):

| Lever | What it can remove | Run 0 s | Run 1 s | One seed s | Second seed s | Three seeds s (projected) |
|---|---|---|---|---|---|---|
| #4457, the fetch gather-free (`upload_2d`) | every gather | 0.000 | 0.000 | 0.000 | +0.000 | 0.000 |
| #4661, fetch and drain on a side stream | every drain (its scatter and waits) and every fetch less its gather, at most the classes' own time it can hide behind | 14.118 | 9.911 | 9.911 | +4.207 | 18.325 |
| #4648, `tile_mib` 512 for 256 | every fetch and drain, at calls in proportion to 1 / columns a slot (1 − 0.50) | 7.060 | 4.956 | 4.956 | +2.104 | 9.163 |

#4648's counts: the frame is 2578 aux, 87 core, 12 active and 431 virtual orbitals, so B_cv is 37497 columns of 2578 aux. A slot holds 6507 columns at 256 MiB, 13015 columns at 512 MiB, and at k seeds the source's runs and each seed's bar slot are a k-th of that: run 0 (k = 2) 3253 columns a fetch at 256 MiB, run 1 (k = 1) 6507. The walks made 1721 and 639 fetches and 1332 and 398 drains. The bound counts a fetch's and a drain's whole time as per call; #4457's H100 measurement saw the counts fall 3.7× (5773 → 1573) from 256 to 512 MiB, more than the columns' 2×, so a cap's real saving can pass this row's.

The three rows that lead, at three seeds projected:

- ket backwards › srsi backwards' own: its reverse: 26.336 s. No open lever.
- ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop: 6.779 s. Lever: #4661 (the drain on a side stream) and #4648 (fewer drains).
- ket backwards › sijr backwards' own: its reverse: 5.098 s. No open lever.

L-RSB's same sum, not gated:

- run 0: the named rows sum to the walks' 39.825 s within 0.000 s (the rest row), against 1.0 s: pass
- run 1: the named rows sum to the walks' 25.656 s within 0.000 s (the rest row), against 1.0 s: pass
- run 0: `ket backwards`' 34.255 s is its seven classes' 34.255 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
- run 1: `ket backwards`' 20.279 s is its seven classes' 20.279 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
