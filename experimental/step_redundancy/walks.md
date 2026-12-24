# The class walks backwards, inside

Written by `ledger.py walks` from `runs/` (`README.md` says how they were
run): the inside of `redundancy.md`'s row "The class walks backwards",
`nevpt2_response › lagrangian › E[W] backwards › qd walk backwards`, for the
carried step (`step`) and `cold`, beside #4981's two runs (run 0 and run 1
summed, and #4981's projection of #4845's one run at three seeds). One row a
scope under it, at its own time (its total less its children's), the
scope's path written down to it; "rest:" is the walks' time no scope under
it covers. Since #4845 one run walks every seed: the first state's walk one
seed, the last state's beside the coupling's, two, so the walks' scope is
two calls and three seeds. Waits are the host's time blocked in a sync
inside the row, its own. The walks' fetch, slab and drain scopes are
`trace` scopes; a run records every level, so the runs' `log_level =
"debug"` keeps them.

Inside `ket backwards` each of the seven classes' `reverse` calls is a scope
of its own (#4951), `sr backwards` to `sir backwards`, so a ket's walk splits
by class. A class's own row is every second inside its scope its fetch,
slab and drain scopes do not cover: its kernels and their host waits.
`ket backwards`' own row is the walk's framing beside its classes, the pair
bars' zero and the bras' weights; the pairs' hand-off is a row of its own.

#4986's runs: one GH200 480GB, #4981's one H100 80GB HBM3 (`README.md`,
"The verdict"). Each system closes on #6010's x86 column, the path again
at one commit on one H100 PCIe 80GB behind an x86 host
(`baseline_6010.json`), its `cold` and `step` a mark a row.

### Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT

| Row (own time) | #4981 s (run 0 + run 1) | #4981 three seeds s (p) | `cold` calls | `cold` s | `cold` waits s | `step` calls | `step` s | `step` waits s |
|---|---|---|---|---|---|---|---|---|
| ket backwards' own: the framing beside its classes | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sr backwards' own: its reverse | | | 4 | 0.173 | 0.009 | 4 | 0.178 | 0.008 |
| ket backwards › sr backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | | | 4 | 0.168 | 0.008 | 4 | 0.173 | 0.008 |
| ket backwards › si backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | | | 4 | 0.179 | 0.008 | 4 | 0.197 | 0.008 |
| ket backwards › sijr backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | | | 2 | 0.001 | 0.001 | 2 | 0.001 | 0.001 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | | | 10 | 0.006 | 0.006 | 10 | 0.006 | 0.006 |
| ket backwards › sijr backwards › bars drain › the scatter onto Λ's host rows, a host loop | | | 10 | 0.018 | 0.000 | 10 | 0.018 | 0.000 |
| ket backwards › srsi backwards' own: its reverse | | | 4 | 0.814 | 0.052 | 4 | 0.895 | 0.052 |
| ket backwards › srsi backwards › the slab's own | | | 16 | 0.001 | 0.000 | 16 | 0.001 | 0.000 |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | | | 2 | 0.007 | 0.007 | 2 | 0.007 | 0.007 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | | | 34 | 0.035 | 0.034 | 34 | 0.035 | 0.035 |
| ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop | | | 34 | 0.051 | 0.000 | 34 | 0.050 | 0.000 |
| ket backwards › srs backwards' own: its reverse | | | 4 | 0.149 | 0.021 | 4 | 0.171 | 0.020 |
| ket backwards › srs backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | | | 4 | 0.035 | 0.006 | 4 | 0.035 | 0.005 |
| ket backwards › sij backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | | | 4 | 0.098 | 0.023 | 4 | 0.102 | 0.022 |
| ket backwards › sir backwards › the slab's own | | | 8 | 0.000 | 0.000 | 8 | 0.000 | 0.000 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | | | 12 | 0.005 | 0.005 | 12 | 0.005 | 0.005 |
| ket backwards › sir backwards › bars drain › the scatter onto Λ's host rows, a host loop | | | 12 | 0.019 | 0.000 | 12 | 0.020 | 0.000 |
| ket backwards › the pairs' bars copied aside | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| sijrs backwards' own: Sijrs' reverse | 0.052 | 0.020 | 2 | 0.066 | 0.052 | 2 | 0.067 | 0.052 |
| sijrs backwards › the slab's own | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| sijrs backwards › the drain less its scatter: download and waits | 0.008 | 0.017 | 12 | 0.010 | 0.010 | 12 | 0.010 | 0.010 |
| sijrs backwards › bars drain › the scatter onto Λ's host rows, a host loop | 0.013 | 0.026 | 12 | 0.014 | 0.000 | 12 | 0.015 | 0.000 |
| the flush's own | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 0.001 | -0.001 | 6 | 0.002 | 0.002 | 6 | 0.002 | 0.002 |
| bars flush › bars drain › the scatter onto Λ's host rows, a host loop | 0.008 | -0.007 | 6 | 0.012 | 0.000 | 6 | 0.012 | 0.000 |
| rest: qd walk backwards, no scope | 0.000 | -0.000 | 1 | 0.000 | | 1 | 0.000 | |
| **The class walks backwards** | 2.485 | 2.130 | 2 | **1.864** | | 2 | **2.001** | |

#4981's `ket backwards`' own row, which had no class scopes, is today's `ket backwards`' own row and its seven classes' own rows together: `cold` 1.615 s, `step` 1.751 s, against #4981's 2.289 s over its two runs (1.879 s projected at three seeds).

Beside it in `E[W] backwards`, outside the walks' scope and its sum, #4851's synced RDM rows:

| Row | `cold` calls | `cold` s | `step` calls | `step` s |
|---|---|---|---|---|
| `trans_rdm3_adjoint`'s fold of the held pairs | 2 | 0.023 | 2 | 0.023 |
| `rdm3_adjoint` | 3 | 0.085 | 3 | 0.086 |

What each lever left can reach, read off the rows, an upper bound in seconds (the two overlap, so they do not add). #4457's gather-free fetch landed (PR 5007): the walks hold no gather. The tile cap is a key (#4648, PR 4898) the step leaves at its default:

| Lever | What it can remove | `cold` s | `step` s |
|---|---|---|---|
| #4661, fetch and drain on a side stream | every drain (its scatter and waits) and every fetch less its gather, at most the classes' own time it can hide behind | 0.180 | 0.181 |
| `[nevpt2] tile_mib = 512` for its default 256 (#4648's key, PR 4898) | every fetch and drain, at calls in proportion to 1 / columns a slot (1 − 1.00) | 0.000 | 0.000 |

The tile cap's counts: the frame is 976 aux, 31 core, 10 active and 159 virtual orbitals, so B_cv is 4929 columns of 976 aux. A slot holds 4929 columns at 256 MiB (B_cv whole), 4929 columns at 512 MiB (B_cv whole), and at k seeds the source's runs and each seed's bar slot are a k-th of that. The step's walks made 4 fetches and 74 drains.

The three rows that lead in the step:

- ket backwards › srsi backwards' own: its reverse: 0.895 s. No open lever.
- ket backwards › sijr backwards' own: its reverse: 0.197 s. No open lever.
- ket backwards › sr backwards' own: its reverse: 0.178 s. No open lever.

Acceptance (`ledger.py walks`' check):

- `cold`: the named rows sum to the walks' 1.864 s within 0.000 s (the rest row), against 1.0 s: pass
- `step`: the named rows sum to the walks' 2.001 s within 0.000 s (the rest row), against 1.0 s: pass
- `cold`: `ket backwards`' 1.759 s is its seven classes' 1.759 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
- `step`: `ket backwards`' 1.895 s is its seven classes' 1.895 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
- `cold`: QD energies [-386.9621125527882, -386.7967763592589] against redundancy.md's [-386.9621125527893, -386.7967763592577]: max |ΔE| 1.19e-12 hartree against 1e-10: pass
- `step`: QD energies [-386.9621125525372, -386.79677635919717] against redundancy.md's [-386.9621125525372, -386.7967763591976]: max |ΔE| 4.55e-13 hartree against 1e-10: pass

#### The x86 host's step, measured (#6010)

The x86 path's `cold` and `step` walks (`baseline_6010.json` at 5f4ac8b14 + scopes_5410.patch, `redundancy.md`'s x86 column) beside the GH200's, a mark a row: device, pinned copy (the fetch's upload and the drain's download, and their waits) or host loop (the scatter onto Λ's host rows). Waits are the row's own seconds blocked in a sync. A row the GH200's section has not is blank there.

| Row (own time) | Mark | `cold` GH200 s | `cold` x86 s | `cold` x86 waits s | `step` GH200 s | `step` x86 s | `step` x86 waits s | `step` x86 / GH200 |
|---|---|---|---|---|---|---|---|---|
| ket backwards' own: the framing beside its classes | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sr backwards' own: its reverse | device | 0.173 | 0.173 | 0.009 | 0.178 | 0.178 | 0.008 | 1.00 |
| ket backwards › sr backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › si backwards' own: its reverse | device | 0.168 | 0.168 | 0.008 | 0.173 | 0.173 | 0.008 | 1.00 |
| ket backwards › si backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sijr backwards' own: its reverse | device | 0.179 | 0.179 | 0.008 | 0.197 | 0.197 | 0.008 | 1.00 |
| ket backwards › sijr backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | pinned copy | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |  |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | pinned copy | 0.006 | 0.006 | 0.006 | 0.006 | 0.006 | 0.006 |  |
| ket backwards › sijr backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop | 0.018 | 0.018 | 0.000 | 0.018 | 0.018 | 0.000 |  |
| ket backwards › srsi backwards' own: its reverse | device | 0.814 | 0.814 | 0.052 | 0.895 | 0.895 | 0.052 | 1.00 |
| ket backwards › srsi backwards › the slab's own | device | 0.001 | 0.001 | 0.000 | 0.001 | 0.001 | 0.000 |  |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | pinned copy | 0.007 | 0.007 | 0.007 | 0.007 | 0.007 | 0.007 |  |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | pinned copy | 0.035 | 0.035 | 0.034 | 0.035 | 0.035 | 0.035 |  |
| ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop | 0.051 | 0.051 | 0.000 | 0.050 | 0.050 | 0.000 | 1.00 |
| ket backwards › srs backwards' own: its reverse | device | 0.149 | 0.149 | 0.021 | 0.171 | 0.171 | 0.020 | 1.00 |
| ket backwards › srs backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sij backwards' own: its reverse | device | 0.035 | 0.035 | 0.006 | 0.035 | 0.035 | 0.005 |  |
| ket backwards › sij backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sir backwards' own: its reverse | device | 0.098 | 0.098 | 0.023 | 0.102 | 0.102 | 0.022 | 1.00 |
| ket backwards › sir backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sir backwards › the drain less its scatter: download and waits | pinned copy | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 |  |
| ket backwards › sir backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop | 0.019 | 0.019 | 0.000 | 0.020 | 0.020 | 0.000 |  |
| ket backwards › the pairs' bars copied aside | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| sijrs backwards' own: Sijrs' reverse | device | 0.066 | 0.066 | 0.052 | 0.067 | 0.067 | 0.052 | 1.00 |
| sijrs backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| sijrs backwards › the drain less its scatter: download and waits | pinned copy | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 |  |
| sijrs backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop | 0.014 | 0.014 | 0.000 | 0.015 | 0.015 | 0.000 |  |
| the flush's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| bars flush › the drain less its scatter: download and waits | pinned copy | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 |  |
| bars flush › bars drain › the scatter onto Λ's host rows, a host loop | host loop | 0.012 | 0.012 | 0.000 | 0.012 | 0.012 | 0.000 |  |
| rest: qd walk backwards, no scope | host loop | 0.000 | 0.000 | | 0.000 | 0.000 | | |
| **The class walks backwards** | | **1.864** | **1.864** | 0.244 | **2.001** | **2.001** | 0.240 | 1.00 |

By mark, the step on the GH200 and on x86: host loop 0.115 and 0.114 s; pinned copy 0.066 and 0.066 s; device 1.819 and 1.820 s.

Acceptance (the x86 column's check):

- x86 `cold`: the named rows sum to the walks' 1.864 s within 0.000 s (the rest row), against 1.0 s: pass
- x86 `step`: the named rows sum to the walks' 2.001 s within 0.000 s (the rest row), against 1.0 s: pass

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT

| Row (own time) | #4981 s (run 0 + run 1) | #4981 three seeds s (p) | `cold` calls | `cold` s | `cold` waits s | `step` calls | `step` s | `step` waits s |
|---|---|---|---|---|---|---|---|---|
| ket backwards' own: the framing beside its classes | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sr backwards' own: its reverse | | | 4 | 0.403 | 0.051 | 4 | 0.400 | 0.050 |
| ket backwards › sr backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | | | 4 | 0.377 | 0.046 | 4 | 0.375 | 0.046 |
| ket backwards › si backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | | | 4 | 3.587 | 0.189 | 4 | 3.069 | 0.189 |
| ket backwards › sijr backwards › the slab's own | | | 12 | 0.001 | 0.000 | 12 | 0.001 | 0.000 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | | | 40 | 0.100 | 0.100 | 40 | 0.100 | 0.100 |
| ket backwards › sijr backwards › the fetch less its gather: upload and waits | | | 60 | 0.285 | 0.284 | 60 | 0.285 | 0.285 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | | | 63 | 0.000 | 0.000 | 63 | 0.000 | 0.000 |
| ket backwards › srsi backwards' own: its reverse | | | 4 | 0.391 | 0.326 | 4 | 0.389 | 0.326 |
| ket backwards › srsi backwards › the slab's own | | | 112 | 0.008 | 0.000 | 112 | 0.007 | 0.000 |
| ket backwards › srsi backwards › slab › the fetch less its gather: upload and waits | | | 558 | 1.199 | 1.196 | 558 | 1.198 | 1.195 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | | | 963 | 0.004 | 0.000 | 963 | 0.003 | 0.000 |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | | | 896 | 3.514 | 3.510 | 896 | 3.510 | 3.506 |
| ket backwards › srs backwards' own: its reverse | | | 4 | 1.458 | 0.348 | 4 | 1.393 | 0.348 |
| ket backwards › srs backwards › the slab's own | | | 8 | 0.000 | 0.000 | 8 | 0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | | | 4 | 0.113 | 0.016 | 4 | 0.111 | 0.016 |
| ket backwards › sij backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | | | 4 | 0.613 | 0.102 | 4 | 0.597 | 0.102 |
| ket backwards › sir backwards › the slab's own | | | 8 | 0.001 | 0.000 | 8 | 0.001 | 0.000 |
| ket backwards › sir backwards › slab › the fetch less its gather: upload and waits | | | 36 | 0.063 | 0.063 | 36 | 0.064 | 0.063 |
| ket backwards › sir backwards › the fetch less its gather: upload and waits | | | 60 | 0.141 | 0.141 | 60 | 0.141 | 0.141 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | | | 60 | 0.000 | 0.000 | 60 | 0.000 | 0.000 |
| ket backwards › the pairs' bars copied aside | 0.000 | 0.000 | 6 | 0.002 | 0.002 | 6 | 0.002 | 0.002 |
| sijrs backwards' own: Sijrs' reverse | 0.632 | 0.315 | 2 | 0.819 | 0.082 | 2 | 0.821 | 0.081 |
| sijrs backwards › the slab's own | 0.017 | 0.018 | 36 | 0.004 | 0.000 | 36 | 0.004 | 0.000 |
| sijrs backwards › slab › the fetch less its gather: upload and waits | 2.409 | 1.252 | 370 | 3.561 | 3.559 | 370 | 3.552 | 3.550 |
| sijrs backwards › the fetch less its gather: upload and waits | 0.509 | 0.268 | 338 | 1.737 | 1.736 | 338 | 1.736 | 1.735 |
| sijrs backwards › the drain less its scatter: download and waits | 1.274 | 0.744 | 648 | 0.002 | 0.000 | 648 | 0.002 | 0.000 |
| the flush's own | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 0.007 | 0.001 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| rest: qd walk backwards, no scope | 0.000 | 0.000 | 1 | 0.001 | | 1 | 0.001 | |
| **The class walks backwards** | 82.263 | 68.104 | 2 | **18.385** | | 2 | **17.762** | |

#4981's `ket backwards`' own row, which had no class scopes, is today's `ket backwards`' own row and its seven classes' own rows together: `cold` 6.942 s, `step` 6.334 s, against #4981's 41.893 s over its two runs (37.409 s projected at three seeds).

Beside it in `E[W] backwards`, outside the walks' scope and its sum, #4851's synced RDM rows:

| Row | `cold` calls | `cold` s | `step` calls | `step` s |
|---|---|---|---|---|
| `trans_rdm3_adjoint`'s fold of the held pairs | 2 | 0.696 | 2 | 0.693 |
| `rdm3_adjoint` | 3 | 2.670 | 3 | 2.660 |

What each lever left can reach, read off the rows, an upper bound in seconds (the two overlap, so they do not add). #4457's gather-free fetch landed (PR 5007): the walks hold no gather. The tile cap is a key (#4648, PR 4898) the step leaves at its default:

| Lever | What it can remove | `cold` s | `step` s |
|---|---|---|---|
| #4661, fetch and drain on a side stream | every drain (its scatter and waits) and every fetch less its gather, at most the classes' own time it can hide behind | 7.761 | 7.156 |
| `[nevpt2] tile_mib = 512` for its default 256 (#4648's key, PR 4898) | every fetch and drain, at calls in proportion to 1 / columns a slot (1 − 0.50) | 5.304 | 5.296 |

The tile cap's counts: the frame is 2578 aux, 87 core, 12 active and 431 virtual orbitals, so B_cv is 37497 columns of 2578 aux. A slot holds 6507 columns at 256 MiB, 13015 columns at 512 MiB, and at k seeds the source's runs and each seed's bar slot are a k-th of that. The step's walks made 2358 fetches and 1740 drains.

The three rows that lead in the step:

- sijrs backwards › slab › the fetch less its gather: upload and waits: 3.552 s. Lever: #4661 (hidden on a side stream) and `tile_mib`.
- ket backwards › srsi backwards › the fetch less its gather: upload and waits: 3.510 s. Lever: #4661 (hidden on a side stream) and `tile_mib`.
- ket backwards › sijr backwards' own: its reverse: 3.069 s. No open lever.

Acceptance (`ledger.py walks`' check):

- `cold`: the named rows sum to the walks' 18.385 s within 0.001 s (the rest row), against 1.0 s: pass
- `step`: the named rows sum to the walks' 17.762 s within 0.001 s (the rest row), against 1.0 s: pass
- `cold`: `ket backwards`' 12.260 s is its seven classes' 12.258 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
- `step`: `ket backwards`' 11.646 s is its seven classes' 11.644 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
- `cold`: QD energies [-987.6063147943175, -987.5343326201797] against redundancy.md's [-987.6063147943172, -987.5343326201798]: max |ΔE| 3.41e-13 hartree against 1e-10: pass
- `step`: QD energies [-987.6063147944639, -987.5343326197949] against redundancy.md's [-987.6063147944519, -987.53433261982]: max |ΔE| 2.51e-11 hartree against 1e-10: pass

#### The x86 host's step, measured (#6010)

The x86 path's `cold` and `step` walks (`baseline_6010.json` at 5f4ac8b14 + scopes_5410.patch, `redundancy.md`'s x86 column) beside the GH200's, a mark a row: device, pinned copy (the fetch's upload and the drain's download, and their waits) or host loop (the scatter onto Λ's host rows). Waits are the row's own seconds blocked in a sync. A row the GH200's section has not is blank there.

| Row (own time) | Mark | `cold` GH200 s | `cold` x86 s | `cold` x86 waits s | `step` GH200 s | `step` x86 s | `step` x86 waits s | `step` x86 / GH200 |
|---|---|---|---|---|---|---|---|---|
| ket backwards' own: the framing beside its classes | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sr backwards' own: its reverse | device | 0.403 | 0.391 | 0.048 | 0.400 | 0.402 | 0.045 | 1.01 |
| ket backwards › sr backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › si backwards' own: its reverse | device | 0.377 | 0.377 | 0.043 | 0.375 | 0.377 | 0.042 | 1.01 |
| ket backwards › si backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sijr backwards' own: its reverse | device | 3.587 | 3.556 | 0.185 | 3.069 | 3.647 | 0.185 | 1.19 |
| ket backwards › sijr backwards › the slab's own | device | 0.001 | 0.001 | 0.000 | 0.001 | 0.002 | 0.000 |  |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | pinned copy | 0.100 | 0.098 | 0.098 | 0.100 | 0.098 | 0.097 | 0.98 |
| ket backwards › sijr backwards › the fetch less its gather: upload and waits | pinned copy | 0.285 | 0.277 | 0.276 | 0.285 | 0.277 | 0.275 | 0.97 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | pinned copy | 0.000 | 0.094 | 0.093 | 0.000 | 0.094 | 0.094 |  |
| ket backwards › sijr backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop |  | 0.680 | 0.000 |  | 0.715 | 0.000 |  |
| ket backwards › srsi backwards' own: its reverse | device | 0.391 | 14.516 | 0.952 | 0.389 | 15.890 | 0.952 | 40.85 |
| ket backwards › srsi backwards › the slab's own | device | 0.008 | 0.013 | 0.000 | 0.007 | 0.015 | 0.000 |  |
| ket backwards › srsi backwards › slab › the fetch less its gather: upload and waits | pinned copy | 1.199 | 1.146 | 1.141 | 1.198 | 1.146 | 1.140 | 0.96 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | pinned copy | 0.004 | 2.155 | 2.143 | 0.003 | 2.152 | 2.140 |  |
| ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop |  | 9.249 | 0.000 |  | 9.805 | 0.000 |  |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | pinned copy | 3.514 | 2.533 | 2.516 | 3.510 | 2.531 | 2.512 | 0.72 |
| ket backwards › srs backwards' own: its reverse | device | 1.458 | 1.520 | 0.345 | 1.393 | 1.545 | 0.345 | 1.11 |
| ket backwards › srs backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sij backwards' own: its reverse | device | 0.113 | 0.116 | 0.016 | 0.111 | 0.119 | 0.016 | 1.07 |
| ket backwards › sij backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sir backwards' own: its reverse | device | 0.613 | 0.633 | 0.100 | 0.597 | 0.696 | 0.098 | 1.17 |
| ket backwards › sir backwards › the slab's own | device | 0.001 | 0.001 | 0.000 | 0.001 | 0.001 | 0.000 |  |
| ket backwards › sir backwards › slab › the fetch less its gather: upload and waits | pinned copy | 0.063 | 0.063 | 0.063 | 0.064 | 0.063 | 0.063 | 0.99 |
| ket backwards › sir backwards › the fetch less its gather: upload and waits | pinned copy | 0.141 | 0.132 | 0.131 | 0.141 | 0.132 | 0.131 | 0.94 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | pinned copy | 0.000 | 0.085 | 0.084 | 0.000 | 0.085 | 0.084 |  |
| ket backwards › sir backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop |  | 0.632 | 0.000 |  | 0.653 | 0.000 |  |
| ket backwards › the pairs' bars copied aside | device | 0.002 | 0.001 | 0.001 | 0.002 | 0.001 | 0.001 |  |
| sijrs backwards' own: Sijrs' reverse | device | 0.819 | 0.791 | 0.075 | 0.821 | 0.797 | 0.074 | 0.97 |
| sijrs backwards › the slab's own | device | 0.004 | 0.011 | 0.000 | 0.004 | 0.012 | 0.000 |  |
| sijrs backwards › slab › the fetch less its gather: upload and waits | pinned copy | 3.561 | 3.527 | 3.522 | 3.552 | 3.527 | 3.522 | 0.99 |
| sijrs backwards › the fetch less its gather: upload and waits | pinned copy | 1.737 | 1.231 | 1.224 | 1.736 | 1.230 | 1.222 | 0.71 |
| sijrs backwards › the drain less its scatter: download and waits | pinned copy | 0.002 | 1.407 | 1.397 | 0.002 | 1.408 | 1.396 |  |
| sijrs backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop |  | 6.902 | 0.000 |  | 7.164 | 0.000 |  |
| the flush's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| bars flush › the drain less its scatter: download and waits | pinned copy | 0.000 | 0.007 | 0.006 | 0.000 | 0.007 | 0.006 |  |
| bars flush › bars drain › the scatter onto Λ's host rows, a host loop | host loop |  | 0.049 | 0.000 |  | 0.050 | 0.000 |  |
| rest: qd walk backwards, no scope | host loop | 0.001 | 0.000 | | 0.001 | 0.000 | | |
| **The class walks backwards** | | **18.385** | **52.196** | 14.460 | **17.762** | **54.644** | 14.440 | 3.08 |

By mark, the step on the GH200 and on x86: host loop 0.000 and 18.388 s; pinned copy 10.591 and 12.749 s; device 7.170 and 23.507 s.

Acceptance (the x86 column's check):

- x86 `cold`: the named rows sum to the walks' 52.196 s within 0.000 s (the rest row), against 1.0 s: pass
- x86 `step`: the named rows sum to the walks' 54.644 s within 0.000 s (the rest row), against 1.0 s: pass
