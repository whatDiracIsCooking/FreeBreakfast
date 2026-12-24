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
| ket backwards › sr backwards' own: its reverse | | | 4 | 0.143 | 0.006 | 4 | 0.142 | 0.006 |
| ket backwards › sr backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | | | 4 | 0.142 | 0.006 | 4 | 0.141 | 0.006 |
| ket backwards › si backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | | | 4 | 0.082 | 0.004 | 4 | 0.081 | 0.004 |
| ket backwards › sijr backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | | | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › sijr backwards › slab › block fetch › block copy on gpu0 | | | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | | | 10 | 0.000 | 0.000 | 10 | 0.000 | 0.000 |
| ket backwards › srsi backwards' own: its reverse | | | 4 | 0.052 | 0.041 | 4 | 0.052 | 0.042 |
| ket backwards › srsi backwards › the slab's own | | | 16 | 0.001 | 0.000 | 16 | 0.001 | 0.000 |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | | | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › srsi backwards › block fetch › block copy on gpu0 | | | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | | | 34 | 0.000 | 0.000 | 34 | 0.000 | 0.000 |
| ket backwards › srs backwards' own: its reverse | | | 4 | 0.111 | 0.013 | 4 | 0.111 | 0.013 |
| ket backwards › srs backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | | | 4 | 0.028 | 0.008 | 4 | 0.027 | 0.007 |
| ket backwards › sij backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | | | 4 | 0.071 | 0.019 | 4 | 0.071 | 0.019 |
| ket backwards › sir backwards › the slab's own | | | 8 | 0.000 | 0.000 | 8 | 0.000 | 0.000 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | | | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 |
| ket backwards › the pairs' bars copied aside | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| sijrs backwards' own: Sijrs' reverse | 0.052 | 0.020 | 2 | 0.055 | 0.051 | 2 | 0.056 | 0.052 |
| sijrs backwards › the slab's own | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| sijrs backwards › the drain less its scatter: download and waits | 0.008 | 0.017 | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 |
| the flush's own | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 0.001 | -0.001 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| rest: qd walk backwards, no scope | 0.000 | -0.000 | 1 | 0.000 | | 1 | 0.000 | |
| **The class walks backwards** | 2.485 | 2.130 | 2 | **0.686** | | 2 | **0.685** | |

#4981's `ket backwards`' own row, which had no class scopes, is today's `ket backwards`' own row and its seven classes' own rows together: `cold` 0.629 s, `step` 0.627 s, against #4981's 2.289 s over its two runs (1.879 s projected at three seeds).

Beside it in `E[W] backwards`, outside the walks' scope and its sum, #4851's synced RDM rows:

| Row | `cold` calls | `cold` s | `step` calls | `step` s |
|---|---|---|---|---|
| `trans_rdm3_adjoint`'s fold of the held pairs | 2 | 0.017 | 2 | 0.017 |
| `rdm3_adjoint` | 3 | 0.059 | 3 | 0.059 |

What each lever left can reach, read off the rows, an upper bound in seconds (the two overlap, so they do not add). #4457's gather-free fetch landed (PR 5007): the walks hold no gather. The tile cap is a key (#4648, PR 4898) the step leaves at its default:

| Lever | What it can remove | `cold` s | `step` s |
|---|---|---|---|
| #4661, fetch and drain on a side stream | every drain (its scatter and waits) and every fetch less its gather, at most the classes' own time it can hide behind | 0.000 | 0.000 |
| `[nevpt2] tile_mib = 512` for its default 256 (#4648's key, PR 4898) | every fetch and drain, at calls in proportion to 1 / columns a slot (1 − 1.00) | 0.000 | 0.000 |

The tile cap's counts: the frame is 976 aux, 31 core, 10 active and 159 virtual orbitals, so B_cv is 4929 columns of 976 aux. A slot holds 4929 columns at 256 MiB (B_cv whole), 4929 columns at 512 MiB (B_cv whole), and at k seeds the source's runs and each seed's bar slot are a k-th of that. The step's walks made 4 fetches and 74 drains.

The three rows that lead in the step:

- ket backwards › sr backwards' own: its reverse: 0.142 s. No open lever.
- ket backwards › si backwards' own: its reverse: 0.141 s. No open lever.
- ket backwards › srs backwards' own: its reverse: 0.111 s. No open lever.

Acceptance (`ledger.py walks`' check):

- `cold`: the named rows sum to the walks' 0.686 s within 0.000 s (the rest row), against 1.0 s: pass
- `step`: the named rows sum to the walks' 0.685 s within 0.000 s (the rest row), against 1.0 s: pass
- `cold`: `ket backwards`' 0.631 s is its seven classes' 0.630 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
- `step`: `ket backwards`' 0.629 s is its seven classes' 0.629 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
- `cold`: QD energies [-386.9621125527886, -386.7967763592586] against redundancy.md's [-386.9621125527886, -386.7967763592586]: max |ΔE| 0.00e+00 hartree against 1e-10: pass
- `step`: QD energies [-386.9621125525353, -386.7967763591981] against redundancy.md's [-386.9621125525353, -386.7967763591981]: max |ΔE| 0.00e+00 hartree against 1e-10: pass

#### The x86 host's step, measured (#6010)

The x86 path's `cold` and `step` walks (`baseline_6010.json` at 5f4ac8b14 + scopes_5410.patch, `redundancy.md`'s x86 column) beside the GH200's, a mark a row: device, pinned copy (the fetch's upload and the drain's download, and their waits) or host loop (the scatter onto Λ's host rows). Waits are the row's own seconds blocked in a sync. A row the GH200's section has not is blank there.

| Row (own time) | Mark | `cold` GH200 s | `cold` x86 s | `cold` x86 waits s | `step` GH200 s | `step` x86 s | `step` x86 waits s | `step` x86 / GH200 |
|---|---|---|---|---|---|---|---|---|
| ket backwards' own: the framing beside its classes | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sr backwards' own: its reverse | device | 0.143 | 0.173 | 0.009 | 0.142 | 0.178 | 0.008 | 1.25 |
| ket backwards › sr backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › si backwards' own: its reverse | device | 0.142 | 0.168 | 0.008 | 0.141 | 0.173 | 0.008 | 1.23 |
| ket backwards › si backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sijr backwards' own: its reverse | device | 0.082 | 0.179 | 0.008 | 0.081 | 0.197 | 0.008 | 2.43 |
| ket backwards › sijr backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | pinned copy | 0.000 | 0.001 | 0.001 | 0.000 | 0.001 | 0.001 |  |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | pinned copy | 0.000 | 0.006 | 0.006 | 0.000 | 0.006 | 0.006 |  |
| ket backwards › sijr backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop |  | 0.018 | 0.000 |  | 0.018 | 0.000 |  |
| ket backwards › srsi backwards' own: its reverse | device | 0.052 | 0.814 | 0.052 | 0.052 | 0.895 | 0.052 | 17.21 |
| ket backwards › srsi backwards › the slab's own | device | 0.001 | 0.001 | 0.000 | 0.001 | 0.001 | 0.000 |  |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | pinned copy | 0.000 | 0.007 | 0.007 | 0.000 | 0.007 | 0.007 |  |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | pinned copy | 0.000 | 0.035 | 0.034 | 0.000 | 0.035 | 0.035 |  |
| ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop |  | 0.051 | 0.000 |  | 0.050 | 0.000 |  |
| ket backwards › srs backwards' own: its reverse | device | 0.111 | 0.149 | 0.021 | 0.111 | 0.171 | 0.020 | 1.54 |
| ket backwards › srs backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sij backwards' own: its reverse | device | 0.028 | 0.035 | 0.006 | 0.027 | 0.035 | 0.005 |  |
| ket backwards › sij backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sir backwards' own: its reverse | device | 0.071 | 0.098 | 0.023 | 0.071 | 0.102 | 0.022 | 1.44 |
| ket backwards › sir backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sir backwards › the drain less its scatter: download and waits | pinned copy | 0.000 | 0.005 | 0.005 | 0.000 | 0.005 | 0.005 |  |
| ket backwards › sir backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop |  | 0.019 | 0.000 |  | 0.020 | 0.000 |  |
| ket backwards › the pairs' bars copied aside | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| sijrs backwards' own: Sijrs' reverse | device | 0.055 | 0.066 | 0.052 | 0.056 | 0.067 | 0.052 | 1.19 |
| sijrs backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| sijrs backwards › the drain less its scatter: download and waits | pinned copy | 0.000 | 0.010 | 0.010 | 0.000 | 0.010 | 0.010 |  |
| sijrs backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop |  | 0.014 | 0.000 |  | 0.015 | 0.000 |  |
| the flush's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| bars flush › the drain less its scatter: download and waits | pinned copy | 0.000 | 0.002 | 0.002 | 0.000 | 0.002 | 0.002 |  |
| bars flush › bars drain › the scatter onto Λ's host rows, a host loop | host loop |  | 0.012 | 0.000 |  | 0.012 | 0.000 |  |
| rest: qd walk backwards, no scope | host loop | 0.000 | 0.000 | | 0.000 | 0.000 | | |
| **The class walks backwards** | | **0.686** | **1.864** | 0.244 | **0.685** | **2.001** | 0.240 | 2.92 |

By mark, the step on the GH200 and on x86: host loop 0.000 and 0.114 s; pinned copy 0.000 and 0.066 s; device 0.682 and 1.820 s.

Acceptance (the x86 column's check):

- x86 `cold`: the named rows sum to the walks' 1.864 s within 0.000 s (the rest row), against 1.0 s: pass
- x86 `step`: the named rows sum to the walks' 2.001 s within 0.000 s (the rest row), against 1.0 s: pass

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT

| Row (own time) | #4981 s (run 0 + run 1) | #4981 three seeds s (p) | `cold` calls | `cold` s | `cold` waits s | `step` calls | `step` s | `step` waits s |
|---|---|---|---|---|---|---|---|---|
| ket backwards' own: the framing beside its classes | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sr backwards' own: its reverse | | | 4 | 0.322 | 0.029 | 4 | 0.321 | 0.031 |
| ket backwards › sr backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | | | 4 | 0.306 | 0.028 | 4 | 0.304 | 0.030 |
| ket backwards › si backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | | | 4 | 2.005 | 0.222 | 4 | 2.001 | 0.223 |
| ket backwards › sijr backwards › the slab's own | | | 12 | 0.001 | 0.000 | 12 | 0.001 | 0.000 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | | | 40 | 0.000 | 0.000 | 40 | 0.000 | 0.000 |
| ket backwards › sijr backwards › slab › block fetch › block copy on gpu0 | | | 40 | 0.000 | 0.000 | 40 | 0.000 | 0.000 |
| ket backwards › sijr backwards › the fetch less its gather: upload and waits | | | 60 | 0.000 | 0.000 | 60 | 0.000 | 0.000 |
| ket backwards › sijr backwards › block fetch › block copy on gpu0 | | | 60 | 0.000 | 0.000 | 60 | 0.000 | 0.000 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | | | 63 | 0.000 | 0.000 | 63 | 0.000 | 0.000 |
| ket backwards › srsi backwards' own: its reverse | | | 4 | 2.159 | 2.090 | 4 | 2.159 | 2.099 |
| ket backwards › srsi backwards › the slab's own | | | 112 | 0.006 | 0.000 | 112 | 0.005 | 0.000 |
| ket backwards › srsi backwards › slab › the fetch less its gather: upload and waits | | | 558 | 0.000 | 0.000 | 558 | 0.000 | 0.000 |
| ket backwards › srsi backwards › slab › block fetch › block copy on gpu0 | | | 558 | 0.002 | 0.000 | 558 | 0.002 | 0.000 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | | | 963 | 0.003 | 0.000 | 963 | 0.003 | 0.000 |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | | | 896 | 0.000 | 0.000 | 896 | 0.000 | 0.000 |
| ket backwards › srsi backwards › block fetch › block copy on gpu0 | | | 896 | 0.004 | 0.000 | 896 | 0.004 | 0.000 |
| ket backwards › srs backwards' own: its reverse | | | 4 | 1.102 | 0.164 | 4 | 1.097 | 0.163 |
| ket backwards › srs backwards › the slab's own | | | 8 | 0.000 | 0.000 | 8 | 0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | | | 4 | 0.089 | 0.011 | 4 | 0.088 | 0.011 |
| ket backwards › sij backwards › the slab's own | | | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | | | 4 | 0.504 | 0.068 | 4 | 0.506 | 0.068 |
| ket backwards › sir backwards › the slab's own | | | 8 | 0.001 | 0.000 | 8 | 0.000 | 0.000 |
| ket backwards › sir backwards › slab › the fetch less its gather: upload and waits | | | 36 | 0.000 | 0.000 | 36 | 0.000 | 0.000 |
| ket backwards › sir backwards › slab › block fetch › block copy on gpu0 | | | 36 | 0.000 | 0.000 | 36 | 0.000 | 0.000 |
| ket backwards › sir backwards › the fetch less its gather: upload and waits | | | 60 | 0.000 | 0.000 | 60 | 0.000 | 0.000 |
| ket backwards › sir backwards › block fetch › block copy on gpu0 | | | 60 | 0.000 | 0.000 | 60 | 0.000 | 0.000 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | | | 60 | 0.000 | 0.000 | 60 | 0.000 | 0.000 |
| ket backwards › the pairs' bars copied aside | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.001 | 0.001 |
| sijrs backwards' own: Sijrs' reverse | 0.632 | 0.315 | 2 | 3.748 | 0.142 | 2 | 3.741 | 0.141 |
| sijrs backwards › the slab's own | 0.017 | 0.018 | 36 | 0.022 | 0.000 | 36 | 0.022 | 0.000 |
| sijrs backwards › slab › the fetch less its gather: upload and waits | 2.409 | 1.252 | 370 | 0.000 | 0.000 | 370 | 0.000 | 0.000 |
| sijrs backwards › slab › block fetch › block copy on gpu0 | | | 370 | 0.042 | 0.000 | 370 | 0.041 | 0.000 |
| sijrs backwards › the fetch less its gather: upload and waits | 0.509 | 0.268 | 338 | 0.000 | 0.000 | 338 | 0.000 | 0.000 |
| sijrs backwards › block fetch › block copy on gpu0 | | | 338 | 0.038 | 0.000 | 338 | 0.038 | 0.000 |
| sijrs backwards › the drain less its scatter: download and waits | 1.274 | 0.744 | 648 | 0.037 | 0.000 | 648 | 0.037 | 0.000 |
| the flush's own | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 0.007 | 0.001 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| rest: qd walk backwards, no scope | 0.000 | 0.000 | 1 | 0.000 | | 1 | 0.000 | |
| **The class walks backwards** | 82.263 | 68.104 | 2 | **10.393** | | 2 | **10.373** | |

#4981's `ket backwards`' own row, which had no class scopes, is today's `ket backwards`' own row and its seven classes' own rows together: `cold` 6.487 s, `step` 6.477 s, against #4981's 41.893 s over its two runs (37.409 s projected at three seeds).

Beside it in `E[W] backwards`, outside the walks' scope and its sum, #4851's synced RDM rows:

| Row | `cold` calls | `cold` s | `step` calls | `step` s |
|---|---|---|---|---|
| `trans_rdm3_adjoint`'s fold of the held pairs | 2 | 0.527 | 2 | 0.526 |
| `rdm3_adjoint` | 3 | 1.816 | 3 | 1.807 |

What each lever left can reach, read off the rows, an upper bound in seconds (the two overlap, so they do not add). #4457's gather-free fetch landed (PR 5007): the walks hold no gather. The tile cap is a key (#4648, PR 4898) the step leaves at its default:

| Lever | What it can remove | `cold` s | `step` s |
|---|---|---|---|
| #4661, fetch and drain on a side stream | every drain (its scatter and waits) and every fetch less its gather, at most the classes' own time it can hide behind | 0.041 | 0.040 |
| `[nevpt2] tile_mib = 512` for its default 256 (#4648's key, PR 4898) | every fetch and drain, at calls in proportion to 1 / columns a slot (1 − 0.50) | 0.064 | 0.063 |

The tile cap's counts: the frame is 2578 aux, 87 core, 12 active and 431 virtual orbitals, so B_cv is 37497 columns of 2578 aux. A slot holds 6507 columns at 256 MiB, 13015 columns at 512 MiB, and at k seeds the source's runs and each seed's bar slot are a k-th of that. The step's walks made 2358 fetches and 1740 drains.

The three rows that lead in the step:

- sijrs backwards' own: Sijrs' reverse: 3.741 s. No open lever.
- ket backwards › srsi backwards' own: its reverse: 2.159 s. No open lever.
- ket backwards › sijr backwards' own: its reverse: 2.001 s. No open lever.

Acceptance (`ledger.py walks`' check):

- `cold`: the named rows sum to the walks' 10.393 s within 0.000 s (the rest row), against 1.0 s: pass
- `step`: the named rows sum to the walks' 10.373 s within 0.000 s (the rest row), against 1.0 s: pass
- `cold`: `ket backwards`' 6.507 s is its seven classes' 6.506 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
- `step`: `ket backwards`' 6.494 s is its seven classes' 6.493 s, its own 0.000 s and its hand-off's, within 0.000 s against 1.0 s: pass
- `cold`: QD energies [-987.6063147943197, -987.5343326201781] against redundancy.md's [-987.6063147943197, -987.5343326201781]: max |ΔE| 0.00e+00 hartree against 1e-10: pass
- `step`: QD energies [-987.6063147944293, -987.5343326198531] against redundancy.md's [-987.6063147944293, -987.5343326198531]: max |ΔE| 0.00e+00 hartree against 1e-10: pass

#### The x86 host's step, measured (#6010)

The x86 path's `cold` and `step` walks (`baseline_6010.json` at 5f4ac8b14 + scopes_5410.patch, `redundancy.md`'s x86 column) beside the GH200's, a mark a row: device, pinned copy (the fetch's upload and the drain's download, and their waits) or host loop (the scatter onto Λ's host rows). Waits are the row's own seconds blocked in a sync. A row the GH200's section has not is blank there.

| Row (own time) | Mark | `cold` GH200 s | `cold` x86 s | `cold` x86 waits s | `step` GH200 s | `step` x86 s | `step` x86 waits s | `step` x86 / GH200 |
|---|---|---|---|---|---|---|---|---|
| ket backwards' own: the framing beside its classes | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sr backwards' own: its reverse | device | 0.322 | 0.391 | 0.048 | 0.321 | 0.402 | 0.045 | 1.25 |
| ket backwards › sr backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › si backwards' own: its reverse | device | 0.306 | 0.377 | 0.043 | 0.304 | 0.377 | 0.042 | 1.24 |
| ket backwards › si backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sijr backwards' own: its reverse | device | 2.005 | 3.556 | 0.185 | 2.001 | 3.647 | 0.185 | 1.82 |
| ket backwards › sijr backwards › the slab's own | device | 0.001 | 0.001 | 0.000 | 0.001 | 0.002 | 0.000 |  |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | pinned copy | 0.000 | 0.098 | 0.098 | 0.000 | 0.098 | 0.097 |  |
| ket backwards › sijr backwards › the fetch less its gather: upload and waits | pinned copy | 0.000 | 0.277 | 0.276 | 0.000 | 0.277 | 0.275 |  |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | pinned copy | 0.000 | 0.094 | 0.093 | 0.000 | 0.094 | 0.094 |  |
| ket backwards › sijr backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop |  | 0.680 | 0.000 |  | 0.715 | 0.000 |  |
| ket backwards › srsi backwards' own: its reverse | device | 2.159 | 14.516 | 0.952 | 2.159 | 15.890 | 0.952 | 7.36 |
| ket backwards › srsi backwards › the slab's own | device | 0.006 | 0.013 | 0.000 | 0.005 | 0.015 | 0.000 |  |
| ket backwards › srsi backwards › slab › the fetch less its gather: upload and waits | pinned copy | 0.000 | 1.146 | 1.141 | 0.000 | 1.146 | 1.140 |  |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | pinned copy | 0.003 | 2.155 | 2.143 | 0.003 | 2.152 | 2.140 |  |
| ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop |  | 9.249 | 0.000 |  | 9.805 | 0.000 |  |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | pinned copy | 0.000 | 2.533 | 2.516 | 0.000 | 2.531 | 2.512 |  |
| ket backwards › srs backwards' own: its reverse | device | 1.102 | 1.520 | 0.345 | 1.097 | 1.545 | 0.345 | 1.41 |
| ket backwards › srs backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sij backwards' own: its reverse | device | 0.089 | 0.116 | 0.016 | 0.088 | 0.119 | 0.016 | 1.36 |
| ket backwards › sij backwards › the slab's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| ket backwards › sir backwards' own: its reverse | device | 0.504 | 0.633 | 0.100 | 0.506 | 0.696 | 0.098 | 1.38 |
| ket backwards › sir backwards › the slab's own | device | 0.001 | 0.001 | 0.000 | 0.000 | 0.001 | 0.000 |  |
| ket backwards › sir backwards › slab › the fetch less its gather: upload and waits | pinned copy | 0.000 | 0.063 | 0.063 | 0.000 | 0.063 | 0.063 |  |
| ket backwards › sir backwards › the fetch less its gather: upload and waits | pinned copy | 0.000 | 0.132 | 0.131 | 0.000 | 0.132 | 0.131 |  |
| ket backwards › sir backwards › the drain less its scatter: download and waits | pinned copy | 0.000 | 0.085 | 0.084 | 0.000 | 0.085 | 0.084 |  |
| ket backwards › sir backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop |  | 0.632 | 0.000 |  | 0.653 | 0.000 |  |
| ket backwards › the pairs' bars copied aside | device | 0.000 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |  |
| sijrs backwards' own: Sijrs' reverse | device | 3.748 | 0.791 | 0.075 | 3.741 | 0.797 | 0.074 | 0.21 |
| sijrs backwards › the slab's own | device | 0.022 | 0.011 | 0.000 | 0.022 | 0.012 | 0.000 |  |
| sijrs backwards › slab › the fetch less its gather: upload and waits | pinned copy | 0.000 | 3.527 | 3.522 | 0.000 | 3.527 | 3.522 |  |
| sijrs backwards › the fetch less its gather: upload and waits | pinned copy | 0.000 | 1.231 | 1.224 | 0.000 | 1.230 | 1.222 |  |
| sijrs backwards › the drain less its scatter: download and waits | pinned copy | 0.037 | 1.407 | 1.397 | 0.037 | 1.408 | 1.396 |  |
| sijrs backwards › bars drain › the scatter onto Λ's host rows, a host loop | host loop |  | 6.902 | 0.000 |  | 7.164 | 0.000 |  |
| the flush's own | device | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| bars flush › the drain less its scatter: download and waits | pinned copy | 0.000 | 0.007 | 0.006 | 0.000 | 0.007 | 0.006 |  |
| bars flush › bars drain › the scatter onto Λ's host rows, a host loop | host loop |  | 0.049 | 0.000 |  | 0.050 | 0.000 |  |
| rest: qd walk backwards, no scope | host loop | 0.000 | 0.000 | | 0.000 | 0.000 | | |
| **The class walks backwards** | | **10.393** | **52.196** | 14.460 | **10.373** | **54.644** | 14.440 | 5.27 |

By mark, the step on the GH200 and on x86: host loop 0.000 and 18.388 s; pinned copy 0.040 and 12.749 s; device 10.246 and 23.507 s.

Acceptance (the x86 column's check):

- x86 `cold`: the named rows sum to the walks' 52.196 s within 0.000 s (the rest row), against 1.0 s: pass
- x86 `step`: the named rows sum to the walks' 54.644 s within 0.000 s (the rest row), against 1.0 s: pass
