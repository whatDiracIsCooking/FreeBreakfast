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
"The verdict"). Each system closes on #5410's x86 column, `cold` again at
5097e8f39 on one H100 PCIe 80GB behind an x86 host (`baseline_5410.json`),
a mark a row.

### Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT

| Row (own time) | #4981 s (run 0 + run 1) | #4981 three seeds s (p) | `cold` calls | `cold` s | `cold` waits s | `step` calls | `step` s | `step` waits s |
|---|---|---|---|---|---|---|---|---|
| ket backwards' own: the framing beside its classes | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sr backwards' own: its reverse | | | 4 | 0.143 | 0.005 | 4 | 0.142 | 0.005 |
| ket backwards › sr backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | | | 4 | 0.142 | 0.005 | 4 | 0.141 | 0.005 |
| ket backwards › si backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | | | 4 | 0.076 | 0.003 | 4 | 0.074 | 0.003 |
| ket backwards › sijr backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | | | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | | | 10 | 0.003 | 0.002 | 10 | 0.003 | 0.003 |
| ket backwards › sijr backwards › bars drain › the scatter onto Λ's host rows, a host loop | | | 10 | 0.016 | 0.000 | 10 | 0.015 | 0.000 |
| ket backwards › srsi backwards' own: its reverse | | | 4 | 0.315 | 0.018 | 4 | 0.307 | 0.018 |
| ket backwards › srsi backwards › the slab's own | | | 16 | 0.001 | 0.000 | 16 | 0.001 | 0.000 |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | | | 2 | 0.004 | 0.004 | 2 | 0.004 | 0.004 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | | | 34 | 0.021 | 0.021 | 34 | 0.022 | 0.021 |
| ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop | | | 34 | 0.045 | 0.000 | 34 | 0.040 | 0.000 |
| ket backwards › srs backwards' own: its reverse | | | 4 | 0.108 | 0.013 | 4 | 0.107 | 0.013 |
| ket backwards › srs backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | | | 4 | 0.028 | 0.008 | 4 | 0.027 | 0.007 |
| ket backwards › sij backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | | | 4 | 0.072 | 0.018 | 4 | 0.073 | 0.018 |
| ket backwards › sir backwards › the slab's own | | | 8 | 0.000 | 0.000 | 8 | 0.000 | 0.000 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | | | 12 | 0.001 | 0.001 | 12 | 0.001 | 0.001 |
| ket backwards › sir backwards › bars drain › the scatter onto Λ's host rows, a host loop | | | 12 | 0.018 | 0.000 | 12 | 0.017 | 0.000 |
| ket backwards › the pairs' bars copied aside | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| sijrs backwards' own: Sijrs' reverse | 0.052 | 0.020 | 2 | 0.051 | 0.046 | 2 | 0.051 | 0.046 |
| sijrs backwards › the slab's own | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| sijrs backwards › the drain less its scatter: download and waits | 0.008 | 0.017 | 12 | 0.006 | 0.006 | 12 | 0.006 | 0.006 |
| sijrs backwards › bars drain › the scatter onto Λ's host rows, a host loop | 0.013 | 0.026 | 12 | 0.012 | 0.000 | 12 | 0.012 | 0.000 |
| the flush's own | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 0.001 | -0.001 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| bars flush › bars drain › the scatter onto Λ's host rows, a host loop | 0.008 | -0.007 | 6 | 0.007 | 0.000 | 6 | 0.007 | 0.000 |
| rest: qd walk backwards, no scope | 0.000 | -0.000 | 1 | 0.000 | | 1 | 0.000 | |
| **The class walks backwards** | 2.485 | 2.130 | 2 | **1.070** | | 2 | **1.052** | |

#4981's `ket backwards`' own row, which had no class scopes, is today's `ket backwards`' own row and its seven classes' own rows together: `cold` 0.884 s, `step` 0.871 s, against #4981's 2.289 s over its two runs (1.879 s projected at three seeds).

Beside it in `E[W] backwards`, outside the walks' scope and its sum, #4851's synced RDM rows:

| Row | `cold` calls | `cold` s | `step` calls | `step` s |
|---|---|---|---|---|
| `trans_rdm3_adjoint`'s fold of the held pairs | 2 | 0.017 | 2 | 0.017 |
| `rdm3_adjoint` | 3 | 0.060 | 3 | 0.059 |

What each lever left can reach, read off the rows, an upper bound in seconds (the two overlap, so they do not add). #4457's gather-free fetch landed (PR 5007): the walks hold no gather. The tile cap is a key (#4648, PR 4898) the step leaves at its default:

| Lever | What it can remove | `cold` s | `step` s |
|---|---|---|---|
| #4661, fetch and drain on a side stream | every drain (its scatter and waits) and every fetch less its gather, at most the classes' own time it can hide behind | 0.134 | 0.127 |
| `[nevpt2] tile_mib = 512` for its default 256 (#4648's key, PR 4898) | every fetch and drain, at calls in proportion to 1 / columns a slot (1 − 1.00) | 0.000 | 0.000 |

The tile cap's counts: the frame is 976 aux, 31 core, 10 active and 159 virtual orbitals, so B_cv is 4929 columns of 976 aux. A slot holds 4929 columns at 256 MiB (B_cv whole), 4929 columns at 512 MiB (B_cv whole), and at k seeds the source's runs and each seed's bar slot are a k-th of that. The step's walks made 4 fetches and 74 drains.

The three rows that lead in the step:

- ket backwards › srsi backwards' own: its reverse: 0.307 s. No open lever.
- ket backwards › sr backwards' own: its reverse: 0.142 s. No open lever.
- ket backwards › si backwards' own: its reverse: 0.141 s. No open lever.

Acceptance (`ledger.py walks`' check):

- `cold`: the named rows sum to the walks' 1.070 s within 0.000 s (the rest row), against 1.0 s: pass
- `step`: the named rows sum to the walks' 1.052 s within 0.000 s (the rest row), against 1.0 s: pass
- `cold`: `ket backwards`' 0.994 s is its seven classes' 0.994 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
- `step`: `ket backwards`' 0.976 s is its seven classes' 0.976 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
- `cold`: QD energies [-386.9621125527893, -386.7967763592577] against redundancy.md's [-386.9621125527893, -386.7967763592577]: max |ΔE| 0.00e+00 hartree against 1e-10: pass
- `step`: QD energies [-386.9621125525372, -386.7967763591976] against redundancy.md's [-386.9621125525372, -386.7967763591976]: max |ΔE| 0.00e+00 hartree against 1e-10: pass

#### The x86 host's `cold` (#5410)

The x86 `cold`'s walks (`baseline_5410.json`, `redundancy.md`'s x86 column) beside the GH200's, a mark a row: device, pinned copy (the fetch's upload and the drain's download, and their waits) or host loop (the scatter onto Λ's host rows). The x86 step is the GH200's step row scaled by the row's `cold` ratio (rows under 0.05 s by the walks' ratio, 1.754): **(p)**.

| Row (own time) | Mark | `cold` GH200 s | `cold` x86 s | `cold` x86 waits s | x86 / GH200 | `step` GH200 s | `step` x86 s (p) |
|---|---|---|---|---|---|---|---|
| ket backwards' own: the framing beside its classes | device | 0.000 | 0.000 | 0.000 | 1.75 | 0.000 | 0.000 |
| ket backwards › sr backwards' own: its reverse | device | 0.143 | 0.174 | 0.010 | 1.22 | 0.142 | 0.173 |
| ket backwards › sr backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 1.75 | 0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | device | 0.142 | 0.176 | 0.008 | 1.24 | 0.141 | 0.174 |
| ket backwards › si backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 1.75 | 0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | device | 0.076 | 0.194 | 0.007 | 2.56 | 0.074 | 0.189 |
| ket backwards › sijr backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 1.75 | 0.000 | 0.000 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | pinned copy | 0.000 | 0.001 | 0.001 | 1.75 | 0.000 | 0.000 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | pinned copy | 0.003 | 0.006 | 0.006 | 1.75 | 0.003 | 0.005 |
| ket backwards › sijr backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop | 0.016 | 0.017 | 0.000 | 1.75 | 0.015 | 0.026 |
| ket backwards › srsi backwards' own: its reverse | device | 0.315 | 0.816 | 0.052 | 2.59 | 0.307 | 0.795 |
| ket backwards › srsi backwards › the slab's own | device | 0.001 | 0.001 | 0.000 | 1.75 | 0.001 | 0.002 |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | pinned copy | 0.004 | 0.007 | 0.007 | 1.75 | 0.004 | 0.007 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | pinned copy | 0.021 | 0.035 | 0.034 | 1.75 | 0.022 | 0.039 |
| ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop | 0.045 | 0.050 | 0.000 | 1.75 | 0.040 | 0.070 |
| ket backwards › srs backwards' own: its reverse | device | 0.108 | 0.150 | 0.020 | 1.38 | 0.107 | 0.148 |
| ket backwards › srs backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 1.75 | 0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | device | 0.028 | 0.033 | 0.007 | 1.75 | 0.027 | 0.047 |
| ket backwards › sij backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 1.75 | 0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | device | 0.072 | 0.089 | 0.023 | 1.24 | 0.073 | 0.091 |
| ket backwards › sir backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 1.75 | 0.000 | 0.000 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | pinned copy | 0.001 | 0.005 | 0.005 | 1.75 | 0.001 | 0.002 |
| ket backwards › sir backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop | 0.018 | 0.018 | 0.000 | 1.75 | 0.017 | 0.030 |
| ket backwards › the pairs' bars copied aside | device | 0.000 | 0.000 | 0.000 | 1.75 | 0.000 | 0.000 |
| sijrs backwards' own: Sijrs' reverse | device | 0.051 | 0.065 | 0.051 | 1.28 | 0.051 | 0.065 |
| sijrs backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 1.75 | 0.000 | 0.000 |
| sijrs backwards › the drain less its scatter: download and waits | pinned copy | 0.006 | 0.010 | 0.010 | 1.75 | 0.006 | 0.011 |
| sijrs backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop | 0.012 | 0.016 | 0.000 | 1.75 | 0.012 | 0.021 |
| the flush's own | device | 0.000 | 0.000 | 0.000 | 1.75 | 0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | pinned copy | 0.000 | 0.002 | 0.001 | 1.75 | 0.000 | 0.000 |
| bars flush › bars drain › the scatter onto Λ's host rows, a host loop | host loop | 0.007 | 0.010 | 0.000 | 1.75 | 0.007 | 0.012 |
| rest: qd walk backwards, no scope | host loop | 0.000 | 0.000 | | | | |
| **The class walks backwards** | | **1.070** | **1.877** | | 1.75 | **1.052** | **1.908** |

By mark, `cold` on the GH200, on x86, and the x86 step (p): host loop 0.098, 0.111 and 0.160 s; pinned copy 0.035, 0.066 and 0.063 s; device 0.936, 1.700 and 1.685 s.

Acceptance (the x86 column's check):

- x86 `cold`: the named rows sum to the walks' 1.877 s within 0.000 s (the rest row), against 1.0 s: pass

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT

| Row (own time) | #4981 s (run 0 + run 1) | #4981 three seeds s (p) | `cold` calls | `cold` s | `cold` waits s | `step` calls | `step` s | `step` waits s |
|---|---|---|---|---|---|---|---|---|
| ket backwards' own: the framing beside its classes | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sr backwards' own: its reverse | | | 4 | 0.318 | 0.027 | 4 | 0.318 | 0.026 |
| ket backwards › sr backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | | | 4 | 0.304 | 0.026 | 4 | 0.305 | 0.026 |
| ket backwards › si backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | | | 4 | 1.682 | 0.047 | 4 | 1.674 | 0.046 |
| ket backwards › sijr backwards › the slab's own | | | 12 | 0.001 | 0.000 | 12 | 0.001 | 0.000 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | | | 40 | 0.040 | 0.039 | 40 | 0.040 | 0.039 |
| ket backwards › sijr backwards › the fetch less its gather: upload and waits | | | 60 | 0.148 | 0.147 | 60 | 0.148 | 0.147 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | | | 63 | 0.020 | 0.019 | 63 | 0.020 | 0.019 |
| ket backwards › sijr backwards › bars drain › the scatter onto Λ's host rows, a host loop | | | 63 | 0.467 | 0.000 | 63 | 0.456 | 0.000 |
| ket backwards › srsi backwards' own: its reverse | | | 4 | 7.284 | 0.193 | 4 | 7.256 | 0.192 |
| ket backwards › srsi backwards › the slab's own | | | 112 | 0.013 | 0.000 | 112 | 0.011 | 0.000 |
| ket backwards › srsi backwards › slab › the fetch less its gather: upload and waits | | | 558 | 0.352 | 0.347 | 558 | 0.353 | 0.348 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | | | 963 | 0.828 | 0.818 | 963 | 0.825 | 0.815 |
| ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop | | | 963 | 6.396 | 0.000 | 963 | 6.214 | 0.000 |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | | | 896 | 1.076 | 1.060 | 896 | 1.073 | 1.059 |
| ket backwards › srs backwards' own: its reverse | | | 4 | 1.072 | 0.159 | 4 | 1.053 | 0.160 |
| ket backwards › srs backwards › the slab's own | | | 8 | 0.000 | 0.000 | 8 | 0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | | | 4 | 0.089 | 0.011 | 4 | 0.088 | 0.011 |
| ket backwards › sij backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | | | 4 | 0.457 | 0.049 | 4 | 0.455 | 0.049 |
| ket backwards › sir backwards › the slab's own | | | 8 | 0.001 | 0.000 | 8 | 0.001 | 0.000 |
| ket backwards › sir backwards › slab › the fetch less its gather: upload and waits | | | 36 | 0.014 | 0.014 | 36 | 0.014 | 0.014 |
| ket backwards › sir backwards › the fetch less its gather: upload and waits | | | 60 | 0.043 | 0.042 | 60 | 0.044 | 0.043 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | | | 60 | 0.016 | 0.016 | 60 | 0.016 | 0.016 |
| ket backwards › sir backwards › bars drain › the scatter onto Λ's host rows, a host loop | | | 60 | 0.434 | 0.000 | 60 | 0.428 | 0.000 |
| ket backwards › the pairs' bars copied aside | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| sijrs backwards' own: Sijrs' reverse | 0.632 | 0.315 | 2 | 0.602 | 0.057 | 2 | 0.602 | 0.057 |
| sijrs backwards › the slab's own | 0.017 | 0.018 | 36 | 0.008 | 0.000 | 36 | 0.007 | 0.000 |
| sijrs backwards › slab › the fetch less its gather: upload and waits | 2.409 | 1.252 | 370 | 2.407 | 2.403 | 370 | 2.408 | 2.405 |
| sijrs backwards › the fetch less its gather: upload and waits | 0.509 | 0.268 | 338 | 0.599 | 0.593 | 338 | 0.598 | 0.592 |
| sijrs backwards › the drain less its scatter: download and waits | 1.274 | 0.744 | 648 | 0.516 | 0.508 | 648 | 0.516 | 0.509 |
| sijrs backwards › bars drain › the scatter onto Λ's host rows, a host loop | 5.272 | 3.127 | 648 | 4.501 | 0.000 | 648 | 4.354 | 0.000 |
| the flush's own | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 0.007 | 0.001 | 6 | 0.001 | 0.001 | 6 | 0.001 | 0.001 |
| bars flush › bars drain › the scatter onto Λ's host rows, a host loop | 0.035 | 0.005 | 6 | 0.032 | 0.000 | 6 | 0.031 | 0.000 |
| rest: qd walk backwards, no scope | 0.000 | 0.000 | 1 | 0.000 | | 1 | 0.000 | |
| **The class walks backwards** | 82.263 | 68.104 | 2 | **29.721** | | 2 | **29.310** | |

#4981's `ket backwards`' own row, which had no class scopes, is today's `ket backwards`' own row and its seven classes' own rows together: `cold` 11.206 s, `step` 11.148 s, against #4981's 41.893 s over its two runs (37.409 s projected at three seeds).

Beside it in `E[W] backwards`, outside the walks' scope and its sum, #4851's synced RDM rows:

| Row | `cold` calls | `cold` s | `step` calls | `step` s |
|---|---|---|---|---|
| `trans_rdm3_adjoint`'s fold of the held pairs | 2 | 0.525 | 2 | 0.525 |
| `rdm3_adjoint` | 3 | 1.809 | 3 | 1.812 |

What each lever left can reach, read off the rows, an upper bound in seconds (the two overlap, so they do not add). #4457's gather-free fetch landed (PR 5007): the walks hold no gather. The tile cap is a key (#4648, PR 4898) the step leaves at its default:

| Lever | What it can remove | `cold` s | `step` s |
|---|---|---|---|
| #4661, fetch and drain on a side stream | every drain (its scatter and waits) and every fetch less its gather, at most the classes' own time it can hide behind | 11.808 | 11.750 |
| `[nevpt2] tile_mib = 512` for its default 256 (#4648's key, PR 4898) | every fetch and drain, at calls in proportion to 1 / columns a slot (1 − 0.50) | 8.946 | 8.770 |

The tile cap's counts: the frame is 2578 aux, 87 core, 12 active and 431 virtual orbitals, so B_cv is 37497 columns of 2578 aux. A slot holds 6507 columns at 256 MiB, 13015 columns at 512 MiB, and at k seeds the source's runs and each seed's bar slot are a k-th of that. The step's walks made 2358 fetches and 1740 drains.

The three rows that lead in the step:

- ket backwards › srsi backwards' own: its reverse: 7.256 s. No open lever.
- ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop: 6.214 s. Lever: #4661 (the drain on a side stream) and `tile_mib` (fewer drains).
- sijrs backwards › bars drain › the scatter onto Λ's host rows, a host loop: 4.354 s. Lever: #4661 (the drain on a side stream) and `tile_mib` (fewer drains).

Acceptance (`ledger.py walks`' check):

- `cold`: the named rows sum to the walks' 29.721 s within 0.000 s (the rest row), against 1.0 s: pass
- `step`: the named rows sum to the walks' 29.310 s within 0.000 s (the rest row), against 1.0 s: pass
- `cold`: `ket backwards`' 21.056 s is its seven classes' 21.056 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
- `step`: `ket backwards`' 20.792 s is its seven classes' 20.792 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
- `cold`: QD energies [-987.6063147943172, -987.5343326201798] against redundancy.md's [-987.6063147943172, -987.5343326201798]: max |ΔE| 0.00e+00 hartree against 1e-10: pass
- `step`: QD energies [-987.6063147944519, -987.53433261982] against redundancy.md's [-987.6063147944519, -987.53433261982]: max |ΔE| 0.00e+00 hartree against 1e-10: pass

#### The x86 host's `cold` (#5410)

The x86 `cold`'s walks (`baseline_5410.json`, `redundancy.md`'s x86 column) beside the GH200's, a mark a row: device, pinned copy (the fetch's upload and the drain's download, and their waits) or host loop (the scatter onto Λ's host rows). The x86 step is the GH200's step row scaled by the row's `cold` ratio (rows under 0.05 s by the walks' ratio, 1.987): **(p)**.

| Row (own time) | Mark | `cold` GH200 s | `cold` x86 s | `cold` x86 waits s | x86 / GH200 | `step` GH200 s | `step` x86 s (p) |
|---|---|---|---|---|---|---|---|
| ket backwards' own: the framing beside its classes | device | 0.000 | 0.000 | 0.000 | 1.99 | 0.000 | 0.000 |
| ket backwards › sr backwards' own: its reverse | device | 0.318 | 0.406 | 0.043 | 1.28 | 0.318 | 0.406 |
| ket backwards › sr backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 1.99 | 0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | device | 0.304 | 0.379 | 0.039 | 1.25 | 0.305 | 0.380 |
| ket backwards › si backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 1.99 | 0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | device | 1.682 | 4.271 | 0.185 | 2.54 | 1.674 | 4.251 |
| ket backwards › sijr backwards › the slab's own | device | 0.001 | 0.002 | 0.000 | 1.99 | 0.001 | 0.002 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | pinned copy | 0.040 | 0.098 | 0.097 | 1.99 | 0.040 | 0.079 |
| ket backwards › sijr backwards › the fetch less its gather: upload and waits | pinned copy | 0.148 | 0.276 | 0.274 | 1.86 | 0.148 | 0.276 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | pinned copy | 0.020 | 0.095 | 0.093 | 1.99 | 0.020 | 0.040 |
| ket backwards › sijr backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop | 0.467 | 0.762 | 0.000 | 1.63 | 0.456 | 0.744 |
| ket backwards › srsi backwards' own: its reverse | device | 7.284 | 18.020 | 0.946 | 2.47 | 7.256 | 17.951 |
| ket backwards › srsi backwards › the slab's own | device | 0.013 | 0.028 | 0.000 | 1.99 | 0.011 | 0.022 |
| ket backwards › srsi backwards › slab › the fetch less its gather: upload and waits | pinned copy | 0.352 | 1.146 | 1.135 | 3.26 | 0.353 | 1.150 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | pinned copy | 0.828 | 2.150 | 2.127 | 2.60 | 0.825 | 2.143 |
| ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop | 6.396 | 10.591 | 0.000 | 1.66 | 6.214 | 10.289 |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | pinned copy | 1.076 | 2.531 | 2.497 | 2.35 | 1.073 | 2.524 |
| ket backwards › srs backwards' own: its reverse | device | 1.072 | 1.617 | 0.344 | 1.51 | 1.053 | 1.589 |
| ket backwards › srs backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 1.99 | 0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | device | 0.089 | 0.131 | 0.014 | 1.47 | 0.088 | 0.130 |
| ket backwards › sij backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 1.99 | 0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | device | 0.457 | 0.736 | 0.096 | 1.61 | 0.455 | 0.733 |
| ket backwards › sir backwards › the slab's own | device | 0.001 | 0.001 | 0.000 | 1.99 | 0.001 | 0.002 |
| ket backwards › sir backwards › slab › the fetch less its gather: upload and waits | pinned copy | 0.014 | 0.063 | 0.063 | 1.99 | 0.014 | 0.028 |
| ket backwards › sir backwards › the fetch less its gather: upload and waits | pinned copy | 0.043 | 0.131 | 0.129 | 1.99 | 0.044 | 0.087 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | pinned copy | 0.016 | 0.085 | 0.084 | 1.99 | 0.016 | 0.032 |
| ket backwards › sir backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop | 0.434 | 0.698 | 0.000 | 1.61 | 0.428 | 0.689 |
| ket backwards › the pairs' bars copied aside | device | 0.000 | 0.001 | 0.001 | 1.99 | 0.000 | 0.000 |
| sijrs backwards' own: Sijrs' reverse | device | 0.602 | 0.852 | 0.074 | 1.42 | 0.602 | 0.852 |
| sijrs backwards › the slab's own | device | 0.008 | 0.019 | 0.000 | 1.99 | 0.007 | 0.014 |
| sijrs backwards › slab › the fetch less its gather: upload and waits | pinned copy | 2.407 | 3.528 | 3.519 | 1.47 | 2.408 | 3.530 |
| sijrs backwards › the fetch less its gather: upload and waits | pinned copy | 0.599 | 1.231 | 1.216 | 2.05 | 0.598 | 1.229 |
| sijrs backwards › the drain less its scatter: download and waits | pinned copy | 0.516 | 1.410 | 1.388 | 2.73 | 0.516 | 1.410 |
| sijrs backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop | 4.501 | 7.742 | 0.000 | 1.72 | 4.354 | 7.489 |
| the flush's own | device | 0.000 | 0.000 | 0.000 | 1.99 | 0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | pinned copy | 0.001 | 0.007 | 0.006 | 1.99 | 0.001 | 0.002 |
| bars flush › bars drain › the scatter onto Λ's host rows, a host loop | host loop | 0.032 | 0.054 | 0.000 | 1.99 | 0.031 | 0.062 |
| rest: qd walk backwards, no scope | host loop | 0.000 | 0.000 | | | | |
| **The class walks backwards** | | **29.721** | **59.064** | | 1.99 | **29.310** | **58.133** |

By mark, `cold` on the GH200, on x86, and the x86 step (p): host loop 11.830, 19.847 and 19.273 s; pinned copy 6.060, 12.752 and 12.529 s; device 11.831, 26.465 and 26.331 s.

Acceptance (the x86 column's check):

- x86 `cold`: the named rows sum to the walks' 59.064 s within 0.000 s (the rest row), against 1.0 s: pass
