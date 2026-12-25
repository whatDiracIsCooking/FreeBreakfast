# The class walks backwards, inside, on the workstation

Written by `ledger.py walks --system <s>` from the runs of
[`workstation.md`](workstation.md), a section a system and a column a card.
`nevpt2_response › lagrangian › E[W] backwards › qd walk backwards` opened into its scopes, each at its own time (its total less its children's).
"Blocked" is the row's own time in a sync. `walks.md` is the same table for the
GH200 and the x86 H100.

<!-- ledger.py: psb3 -->

### PSB3 SA3-CAS(6,6), QD states 0 and 1

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|
| ket backwards' own: the framing beside its classes | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| ket backwards › sr backwards' own: its reverse | 6 | 0.164 | 0.138 | 6 | 0.164 | 0.139 |
| ket backwards › sr backwards › the slab's own | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | 6 | 0.175 | 0.133 | 6 | 0.177 | 0.135 |
| ket backwards › si backwards › the slab's own | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | 6 | 0.096 | 0.034 | 6 | 0.094 | 0.034 |
| ket backwards › sijr backwards › the slab's own | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › sijr backwards › slab › block fetch › block copy on gpu0 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | 16 | 0.000 | 0.000 | 16 | 0.000 | 0.000 |
| ket backwards › srsi backwards' own: its reverse | 6 | 0.586 | 0.535 | 6 | 0.585 | 0.535 |
| ket backwards › srsi backwards › the slab's own | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › srsi backwards › block fetch › block copy on gpu0 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | 34 | 0.000 | 0.000 | 34 | 0.000 | 0.000 |
| ket backwards › srs backwards' own: its reverse | 6 | 0.101 | 0.071 | 6 | 0.100 | 0.072 |
| ket backwards › srs backwards › the slab's own | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | 6 | 0.109 | 0.015 | 6 | 0.110 | 0.015 |
| ket backwards › sij backwards › the slab's own | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | 6 | 0.147 | 0.079 | 6 | 0.149 | 0.081 |
| ket backwards › sir backwards › the slab's own | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | 18 | 0.000 | 0.000 | 18 | 0.000 | 0.000 |
| ket backwards › the pairs' bars copied aside | 18 | 0.005 | 0.005 | 18 | 0.005 | 0.005 |
| sijrs backwards' own: Sijrs' reverse | 2 | 0.126 | 0.125 | 2 | 0.126 | 0.124 |
| sijrs backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| sijrs backwards › the drain less its scatter: download and waits | 24 | 0.000 | 0.000 | 24 | 0.000 | 0.000 |
| the flush's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| rest: no scope | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| **Sum** | | **1.511** | **1.133** | | **1.511** | **1.141** |

<!-- end: psb3 -->

<!-- ledger.py: decapentaene -->

### Decapentaene SA2-CAS(10,10)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|
| ket backwards' own: the framing beside its classes | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sr backwards' own: its reverse | 4 | 1.019 | 0.566 | 4 | 0.992 | 0.549 |
| ket backwards › sr backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | 4 | 1.062 | 0.546 | 4 | 1.039 | 0.536 |
| ket backwards › si backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | 4 | 0.359 | 0.139 | 4 | 0.348 | 0.134 |
| ket backwards › sijr backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › sijr backwards › slab › block fetch › block copy on gpu0 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | 10 | 0.000 | 0.000 | 10 | 0.000 | 0.000 |
| ket backwards › srsi backwards' own: its reverse | 4 | 2.610 | 2.379 | 4 | 2.540 | 2.313 |
| ket backwards › srsi backwards › the slab's own | 16 | 0.000 | 0.000 | 16 | 0.000 | 0.000 |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › srsi backwards › block fetch › block copy on gpu0 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | 34 | 0.000 | 0.000 | 34 | 0.000 | 0.000 |
| ket backwards › srs backwards' own: its reverse | 4 | 0.395 | 0.312 | 4 | 0.390 | 0.309 |
| ket backwards › srs backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | 4 | 0.430 | 0.044 | 4 | 0.420 | 0.043 |
| ket backwards › sij backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | 4 | 0.434 | 0.211 | 4 | 0.425 | 0.205 |
| ket backwards › sir backwards › the slab's own | 8 | 0.000 | 0.000 | 8 | 0.000 | 0.000 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 |
| ket backwards › the pairs' bars copied aside | 6 | 0.013 | 0.013 | 6 | 0.013 | 0.013 |
| sijrs backwards' own: Sijrs' reverse | 2 | 0.801 | 0.797 | 2 | 0.782 | 0.778 |
| sijrs backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| sijrs backwards › the drain less its scatter: download and waits | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 |
| the flush's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| rest: no scope | 1 | 0.001 | 0.000 | 1 | 0.000 | 0.000 |
| **Sum** | | **7.125** | **5.009** | | **6.950** | **4.881** |

<!-- end: decapentaene -->

<!-- ledger.py: lrsb-cas8 -->

### The L-RSB geometry at SA2-CAS(8,8)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|
| ket backwards' own: the framing beside its classes | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sr backwards' own: its reverse | 4 | 0.421 | 0.316 | 4 | 0.422 | 0.318 |
| ket backwards › sr backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | 4 | 0.330 | 0.271 | 4 | 0.329 | 0.271 |
| ket backwards › si backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | 4 | 4.059 | 1.931 | 4 | 3.722 | 1.925 |
| ket backwards › sijr backwards › the slab's own | 16 | 0.001 | 0.000 | 16 | 0.002 | 0.000 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | 40 | 3.440 | 3.440 | 40 | 3.444 | 3.443 |
| ket backwards › sijr backwards › the fetch less its gather: upload and waits | 60 | 8.069 | 8.069 | 60 | 8.032 | 8.031 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | 63 | 0.403 | 0.402 | 63 | 0.402 | 0.400 |
| ket backwards › sijr backwards › bars drain › the scatter onto Λ's host rows, a host loop | 63 | 0.192 | 0.000 | 63 | 0.210 | 0.000 |
| ket backwards › srsi backwards' own: its reverse | 4 | 1.811 | 1.464 | 4 | 1.817 | 1.468 |
| ket backwards › srsi backwards › the slab's own | 160 | 0.013 | 0.000 | 160 | 0.018 | 0.000 |
| ket backwards › srsi backwards › slab › the fetch less its gather: upload and waits | 838 | 19.387 | 19.380 | 838 | 19.398 | 19.389 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | 1371 | 35.177 | 31.514 | 1371 | 35.130 | 31.353 |
| ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop | 94 | 0.278 | 0.000 | 94 | 0.280 | 0.000 |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | 1280 | 81.052 | 81.037 | 1280 | 80.671 | 80.655 |
| ket backwards › srs backwards' own: its reverse | 4 | 7.356 | 6.983 | 4 | 7.335 | 6.958 |
| ket backwards › srs backwards › the slab's own | 8 | 0.000 | 0.000 | 8 | 0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | 4 | 1.155 | 0.147 | 4 | 1.147 | 0.146 |
| ket backwards › sij backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | 4 | 2.358 | 0.852 | 4 | 2.362 | 0.850 |
| ket backwards › sir backwards › the slab's own | 8 | 0.001 | 0.000 | 8 | 0.001 | 0.000 |
| ket backwards › sir backwards › slab › the fetch less its gather: upload and waits | 38 | 0.350 | 0.350 | 38 | 0.350 | 0.349 |
| ket backwards › sir backwards › the fetch less its gather: upload and waits | 64 | 1.425 | 1.424 | 64 | 1.420 | 1.420 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | 64 | 0.372 | 0.371 | 64 | 0.371 | 0.370 |
| ket backwards › sir backwards › bars drain › the scatter onto Λ's host rows, a host loop | 64 | 0.191 | 0.000 | 64 | 0.192 | 0.000 |
| ket backwards › the pairs' bars copied aside | 6 | 0.007 | 0.007 | 6 | 0.007 | 0.007 |
| sijrs backwards' own: Sijrs' reverse | 2 | 0.370 | 0.134 | 2 | 0.366 | 0.133 |
| sijrs backwards › the slab's own | 90 | 0.022 | 0.000 | 90 | 0.018 | 0.000 |
| sijrs backwards › slab › the fetch less its gather: upload and waits | 925 | 49.326 | 49.316 | 925 | 49.264 | 49.255 |
| sijrs backwards › the fetch less its gather: upload and waits | 845 | 54.994 | 54.983 | 845 | 54.784 | 54.775 |
| sijrs backwards › the drain less its scatter: download and waits | 1618 | 34.589 | 29.410 | 1618 | 34.478 | 29.291 |
| the flush's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 6 | 0.043 | 0.026 | 6 | 0.041 | 0.026 |
| bars flush › bars drain › the scatter onto Λ's host rows, a host loop | 3 | 0.006 | 0.000 | 3 | 0.006 | 0.000 |
| rest: no scope | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| **Sum** | | **307.198** | **291.825** | | **306.020** | **290.832** |

<!-- end: lrsb-cas8 -->
