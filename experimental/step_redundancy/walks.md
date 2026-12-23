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
| ket backwards' own: the framing beside its classes | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | -0.000 | 0.000 |
| ket backwards › sr backwards' own: its reverse | 2 | 0.079 | 0.003 | 2 | 0.073 | 0.073 | +0.006 | 0.084 |
| ket backwards › sr backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | +0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | 2 | 0.077 | 0.003 | 2 | 0.071 | 0.071 | +0.006 | 0.083 |
| ket backwards › si backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | -0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | 2 | 0.073 | 0.004 | 2 | 0.071 | 0.071 | +0.002 | 0.075 |
| ket backwards › sijr backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | +0.000 | 0.000 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | 1 | 0.001 | 0.001 | 1 | 0.001 | 0.001 | +0.000 | 0.001 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | 10 | 0.005 | 0.005 | 0 | 0.000 | 0.000 | +0.005 | 0.010 |
| ket backwards › sijr backwards › bars drain › the scatter onto Λ's host rows, a host loop | 10 | 0.015 | 0.000 | 0 | 0.000 | 0.000 | +0.015 | 0.029 |
| ket backwards › srsi backwards' own: its reverse | 2 | 0.341 | 0.021 | 2 | 0.341 | 0.341 | -0.000 | 0.340 |
| ket backwards › srsi backwards › the slab's own | 8 | 0.001 | 0.000 | 8 | 0.000 | 0.000 | +0.000 | 0.001 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | 34 | 0.029 | 0.029 | 0 | 0.000 | 0.000 | +0.029 | 0.059 |
| ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop | 34 | 0.043 | 0.000 | 0 | 0.000 | 0.000 | +0.043 | 0.085 |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | 1 | 0.002 | 0.002 | 1 | 0.004 | 0.004 | -0.002 | -0.000 |
| ket backwards › srs backwards' own: its reverse | 2 | 0.066 | 0.011 | 2 | 0.062 | 0.062 | +0.004 | 0.070 |
| ket backwards › srs backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | -0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | 2 | 0.016 | 0.003 | 2 | 0.013 | 0.013 | +0.002 | 0.018 |
| ket backwards › sij backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | +0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | 2 | 0.042 | 0.011 | 2 | 0.038 | 0.038 | +0.004 | 0.046 |
| ket backwards › sir backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | +0.000 | 0.000 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | 12 | 0.004 | 0.004 | 0 | 0.000 | 0.000 | +0.004 | 0.009 |
| ket backwards › sir backwards › bars drain › the scatter onto Λ's host rows, a host loop | 12 | 0.016 | 0.000 | 0 | 0.000 | 0.000 | +0.016 | 0.031 |
| ket backwards › the pairs' bars copied aside | 4 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | +0.000 | 0.000 |
| sijrs backwards' own: Sijrs' reverse | 1 | 0.024 | 0.020 | 1 | 0.028 | 0.028 | -0.004 | 0.020 |
| sijrs backwards › the slab's own | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | +0.000 | 0.000 |
| sijrs backwards › the drain less its scatter: download and waits | 12 | 0.008 | 0.008 | 0 | 0.000 | 0.000 | +0.008 | 0.017 |
| sijrs backwards › bars drain › the scatter onto Λ's host rows, a host loop | 12 | 0.012 | 0.000 | 0 | 0.000 | 0.000 | +0.012 | 0.024 |
| the flush's own | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | -0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 4 | 0.000 | 0.000 | 2 | 0.001 | 0.001 | -0.001 | -0.001 |
| bars flush › bars drain › the scatter onto Λ's host rows, a host loop | 4 | 0.000 | 0.000 | 2 | 0.008 | 0.008 | -0.007 | -0.007 |
| rest: qd walk backwards, no scope | 1 | 0.000 | | 1 | 0.000 | 0.000 | -0.000 | 0.000 |
| **The class walks backwards** | 1 | **0.853** | | 1 | **0.711** | 0.711 | +0.142 | 0.995 |

Beside it in `E[W] backwards`, outside the walks' scope and its sum, #4851's synced RDM rows:

| Row | Run 0 calls | Run 0 s | Run 1 calls | Run 1 s | One seed s | Second seed s | Three seeds s (projected) |
|---|---|---|---|---|---|---|---|
| `trans_rdm3_adjoint`'s fold of the held pairs | 1 | 0.012 | 1 | 0.006 | 0.006 | +0.006 | 0.018 |
| `rdm3_adjoint` | 2 | 0.040 | 1 | 0.020 | 0.020 | +0.020 | 0.060 |

What each open lever can reach, read off the rows, an upper bound in seconds (the three overlap, so they do not add):

| Lever | What it can remove | Run 0 s | Run 1 s | One seed s | Second seed s | Three seeds s (projected) |
|---|---|---|---|---|---|---|
| #4457, the fetch gather-free (`upload_2d`) | every gather | 0.000 | 0.000 | 0.000 | +0.000 | 0.000 |
| #4661, fetch and drain on a side stream | every drain (its scatter and waits) and every fetch less its gather, at most the classes' own time it can hide behind | 0.135 | 0.013 | 0.013 | +0.122 | 0.257 |
| #4648, `tile_mib` 512 for 256 | every fetch and drain, at calls in proportion to 1 / columns a slot (1 − 1.00) | 0.000 | 0.000 | 0.000 | +0.000 | 0.000 |

#4648's counts: the frame is 976 aux, 31 core, 10 active and 159 virtual orbitals, so B_cv is 4929 columns of 976 aux. A slot holds 4929 columns at 256 MiB (B_cv whole), 4929 columns at 512 MiB (B_cv whole), and at k seeds the source's runs and each seed's bar slot are a k-th of that: run 0 (k = 2) 2464 columns a fetch at 256 MiB, run 1 (k = 1) 4929. The walks made 2 and 2 fetches and 72 and 2 drains. The bound counts a fetch's and a drain's whole time as per call; #4457's H100 measurement saw the counts fall 3.7× (5773 → 1573) from 256 to 512 MiB, more than the columns' 2×, so a cap's real saving can pass this row's.

The three rows that lead, at three seeds projected:

- ket backwards › srsi backwards' own: its reverse: 0.340 s. No open lever.
- ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop: 0.085 s. Lever: #4661 (the drain on a side stream) and #4648 (fewer drains).
- ket backwards › sr backwards' own: its reverse: 0.084 s. No open lever.

Acceptance (`ledger.py walks`' check):

- run 0: the named rows sum to the walks' 0.853 s within 0.000 s (the rest row), against 1.0 s: pass
- run 1: the named rows sum to the walks' 0.711 s within 0.000 s (the rest row), against 1.0 s: pass
- run 0: `ket backwards`' 0.808 s is its seven classes' 0.808 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
- run 1: `ket backwards`' 0.674 s is its seven classes' 0.674 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
- run 0: QD energies [-386.96211255278945, -386.79677635925776] against redundancy.md's [-386.9621125527896, -386.79677635925907]: max |ΔE| 1.31e-12 hartree against 1e-10: pass
- run 1: QD energies [-386.962112552789, -386.7967763592583] against redundancy.md's [-386.9621125527899, -386.79677635925884]: max |ΔE| 9.09e-13 hartree against 1e-10: pass

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT (not gated)

| Row (own time) | Run 0 calls | Run 0 s | Run 0 waits s | Run 1 calls | Run 1 s | One seed s | Second seed s | Three seeds s (projected) |
|---|---|---|---|---|---|---|---|---|
| ket backwards' own: the framing beside its classes | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | -0.000 | 0.000 |
| ket backwards › sr backwards' own: its reverse | 2 | 0.177 | 0.021 | 2 | 0.163 | 0.163 | +0.014 | 0.190 |
| ket backwards › sr backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | +0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | 2 | 0.167 | 0.019 | 2 | 0.153 | 0.153 | +0.013 | 0.180 |
| ket backwards › si backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | +0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | 2 | 1.631 | 0.092 | 2 | 1.619 | 1.619 | +0.011 | 1.642 |
| ket backwards › sijr backwards › the slab's own | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | +0.000 | 0.001 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | 26 | 0.040 | 0.040 | 14 | 0.047 | 0.047 | -0.007 | 0.033 |
| ket backwards › sijr backwards › the fetch less its gather: upload and waits | 48 | 0.149 | 0.149 | 12 | 0.068 | 0.068 | +0.081 | 0.231 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | 50 | 0.062 | 0.062 | 13 | 0.032 | 0.032 | +0.030 | 0.092 |
| ket backwards › sijr backwards › bars drain › the scatter onto Λ's host rows, a host loop | 50 | 0.333 | 0.000 | 13 | 0.177 | 0.177 | +0.156 | 0.489 |
| ket backwards › srsi backwards' own: its reverse | 2 | 7.249 | 0.474 | 2 | 7.246 | 7.246 | +0.003 | 7.253 |
| ket backwards › srsi backwards › the slab's own | 56 | 0.006 | 0.000 | 56 | 0.003 | 0.003 | +0.002 | 0.008 |
| ket backwards › srsi backwards › slab › the fetch less its gather: upload and waits | 362 | 0.537 | 0.535 | 196 | 0.527 | 0.527 | +0.009 | 0.546 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | 782 | 1.280 | 1.274 | 181 | 0.601 | 0.601 | +0.679 | 1.958 |
| ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop | 782 | 4.622 | 0.000 | 181 | 2.378 | 2.378 | +2.244 | 6.865 |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | 728 | 1.397 | 1.387 | 168 | 0.758 | 0.758 | +0.639 | 2.036 |
| ket backwards › srs backwards' own: its reverse | 2 | 0.691 | 0.157 | 2 | 0.640 | 0.640 | +0.051 | 0.742 |
| ket backwards › srs backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | -0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | 2 | 0.052 | 0.008 | 2 | 0.046 | 0.046 | +0.006 | 0.058 |
| ket backwards › sij backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | -0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | 2 | 0.298 | 0.049 | 2 | 0.282 | 0.282 | +0.016 | 0.314 |
| ket backwards › sir backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | +0.000 | 0.001 |
| ket backwards › sir backwards › slab › the fetch less its gather: upload and waits | 24 | 0.031 | 0.031 | 12 | 0.031 | 0.031 | +0.000 | 0.031 |
| ket backwards › sir backwards › the fetch less its gather: upload and waits | 48 | 0.078 | 0.077 | 12 | 0.038 | 0.038 | +0.040 | 0.118 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | 48 | 0.057 | 0.057 | 12 | 0.027 | 0.027 | +0.030 | 0.087 |
| ket backwards › sir backwards › bars drain › the scatter onto Λ's host rows, a host loop | 48 | 0.315 | 0.000 | 12 | 0.155 | 0.155 | +0.159 | 0.474 |
| ket backwards › the pairs' bars copied aside | 4 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | +0.000 | 0.000 |
| sijrs backwards' own: Sijrs' reverse | 1 | 0.300 | 0.029 | 1 | 0.313 | 0.313 | -0.014 | 0.286 |
| sijrs backwards › the slab's own | 18 | 0.003 | 0.000 | 18 | 0.002 | 0.002 | +0.002 | 0.005 |
| sijrs backwards › slab › the fetch less its gather: upload and waits | 250 | 1.451 | 1.450 | 120 | 1.418 | 1.418 | +0.033 | 1.484 |
| sijrs backwards › the fetch less its gather: upload and waits | 233 | 0.528 | 0.525 | 105 | 0.517 | 0.517 | +0.011 | 0.538 |
| sijrs backwards › the drain less its scatter: download and waits | 456 | 0.673 | 0.668 | 192 | 0.605 | 0.605 | +0.068 | 0.740 |
| sijrs backwards › bars drain › the scatter onto Λ's host rows, a host loop | 456 | 2.613 | 0.000 | 192 | 2.444 | 2.444 | +0.169 | 2.782 |
| the flush's own | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | +0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 4 | 0.003 | 0.003 | 2 | 0.004 | 0.004 | -0.001 | 0.001 |
| bars flush › bars drain › the scatter onto Λ's host rows, a host loop | 4 | 0.013 | 0.000 | 2 | 0.022 | 0.022 | -0.008 | 0.005 |
| rest: qd walk backwards, no scope | 1 | 0.000 | | 1 | 0.000 | 0.000 | -0.000 | 0.000 |
| **The class walks backwards** | 1 | **24.756** | | 1 | **20.319** | 20.319 | +4.437 | 29.192 |

Beside it in `E[W] backwards`, outside the walks' scope and its sum, #4851's synced RDM rows:

| Row | Run 0 calls | Run 0 s | Run 1 calls | Run 1 s | One seed s | Second seed s | Three seeds s (projected) |
|---|---|---|---|---|---|---|---|
| `trans_rdm3_adjoint`'s fold of the held pairs | 1 | 0.365 | 1 | 0.183 | 0.183 | +0.182 | 0.546 |
| `rdm3_adjoint` | 2 | 1.177 | 1 | 0.589 | 0.589 | +0.588 | 1.765 |

What each open lever can reach, read off the rows, an upper bound in seconds (the three overlap, so they do not add):

| Lever | What it can remove | Run 0 s | Run 1 s | One seed s | Second seed s | Three seeds s (projected) |
|---|---|---|---|---|---|---|
| #4457, the fetch gather-free (`upload_2d`) | every gather | 0.000 | 0.000 | 0.000 | +0.000 | 0.000 |
| #4661, fetch and drain on a side stream | every drain (its scatter and waits) and every fetch less its gather, at most the classes' own time it can hide behind | 10.564 | 9.850 | 9.850 | +0.714 | 11.278 |
| #4648, `tile_mib` 512 for 256 | every fetch and drain, at calls in proportion to 1 / columns a slot (1 − 0.50) | 7.091 | 4.925 | 4.925 | +2.166 | 9.257 |

#4648's counts: the frame is 2578 aux, 87 core, 12 active and 431 virtual orbitals, so B_cv is 37497 columns of 2578 aux. A slot holds 6507 columns at 256 MiB, 13015 columns at 512 MiB, and at k seeds the source's runs and each seed's bar slot are a k-th of that: run 0 (k = 2) 3253 columns a fetch at 256 MiB, run 1 (k = 1) 6507. The walks made 1719 and 639 fetches and 1340 and 400 drains. The bound counts a fetch's and a drain's whole time as per call; #4457's H100 measurement saw the counts fall 3.7× (5773 → 1573) from 256 to 512 MiB, more than the columns' 2×, so a cap's real saving can pass this row's.

The three rows that lead, at three seeds projected:

- ket backwards › srsi backwards' own: its reverse: 7.253 s. No open lever.
- ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop: 6.865 s. Lever: #4661 (the drain on a side stream) and #4648 (fewer drains).
- sijrs backwards › bars drain › the scatter onto Λ's host rows, a host loop: 2.782 s. Lever: #4661 (the drain on a side stream) and #4648 (fewer drains).

L-RSB's same sum, not gated:

- run 0: the named rows sum to the walks' 24.756 s within 0.000 s (the rest row), against 1.0 s: pass
- run 1: the named rows sum to the walks' 20.319 s within 0.000 s (the rest row), against 1.0 s: pass
- run 0: `ket backwards`' 19.172 s is its seven classes' 19.172 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
- run 1: `ket backwards`' 14.994 s is its seven classes' 14.993 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
