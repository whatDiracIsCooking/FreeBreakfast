# The class walks backwards, inside, on the workstation

Written by `ledger.py walks --system <s>` from the runs of
[`workstation.md`](workstation.md), a section a system and a column a card.
`nevpt2_response › lagrangian › E[W] backwards › qd walk backwards` opened into its scopes, each at its own time (its total less its children's).
"Blocked" is the row's own time in a sync. `walks.md` is the same table for the
GH200 and the x86 H100.

<!-- ledger.py: psb3 -->

### PSB3 SA3-CAS(6,6), QD states 0 and 1

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s | gfx1200 `cold` calls | s | blocked s | gfx1200 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ket backwards' own: the framing beside its classes | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| ket backwards › sr backwards' own: its reverse | 6 | 0.164 | 0.138 | 6 | 0.164 | 0.139 | 6 | 0.186 | 0.143 | 6 | 0.187 | 0.149 |
| ket backwards › sr backwards › the slab's own | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | 6 | 0.175 | 0.133 | 6 | 0.177 | 0.135 | 6 | 0.206 | 0.156 | 6 | 0.206 | 0.163 |
| ket backwards › si backwards › the slab's own | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | 6 | 0.096 | 0.034 | 6 | 0.094 | 0.034 | 6 | 0.153 | 0.108 | 6 | 0.157 | 0.110 |
| ket backwards › sijr backwards › the slab's own | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › sijr backwards › slab › block fetch › block copy on gpu0 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | 16 | 0.000 | 0.000 | 16 | 0.000 | 0.000 | 16 | 0.000 | 0.000 | 16 | 0.000 | 0.000 |
| ket backwards › srsi backwards' own: its reverse | 6 | 0.586 | 0.535 | 6 | 0.585 | 0.535 | 6 | 1.639 | 1.609 | 6 | 1.648 | 1.619 |
| ket backwards › srsi backwards › the slab's own | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › srsi backwards › block fetch › block copy on gpu0 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | 34 | 0.000 | 0.000 | 34 | 0.000 | 0.000 | 34 | 0.000 | 0.000 | 34 | 0.000 | 0.000 |
| ket backwards › srs backwards' own: its reverse | 6 | 0.101 | 0.071 | 6 | 0.100 | 0.072 | 6 | 0.110 | 0.081 | 6 | 0.111 | 0.081 |
| ket backwards › srs backwards › the slab's own | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | 6 | 0.109 | 0.015 | 6 | 0.110 | 0.015 | 6 | 0.130 | 0.114 | 6 | 0.131 | 0.115 |
| ket backwards › sij backwards › the slab's own | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | 6 | 0.147 | 0.079 | 6 | 0.149 | 0.081 | 6 | 0.127 | 0.099 | 6 | 0.127 | 0.099 |
| ket backwards › sir backwards › the slab's own | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | 18 | 0.000 | 0.000 | 18 | 0.000 | 0.000 | 18 | 0.000 | 0.000 | 18 | 0.000 | 0.000 |
| ket backwards › the pairs' bars copied aside | 18 | 0.005 | 0.005 | 18 | 0.005 | 0.005 | 18 | 0.003 | 0.003 | 18 | 0.002 | 0.002 |
| sijrs backwards' own: Sijrs' reverse | 2 | 0.126 | 0.125 | 2 | 0.126 | 0.124 | 2 | 0.190 | 0.189 | 2 | 0.191 | 0.190 |
| sijrs backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| sijrs backwards › the drain less its scatter: download and waits | 24 | 0.000 | 0.000 | 24 | 0.000 | 0.000 | 24 | 0.000 | 0.000 | 24 | 0.000 | 0.000 |
| the flush's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| rest: no scope | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| **Sum** | | **1.511** | **1.133** | | **1.511** | **1.141** | | **2.745** | **2.501** | | **2.761** | **2.528** |

<!-- end: psb3 -->

<!-- ledger.py: decapentaene -->

### Decapentaene SA2-CAS(10,10)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s | gfx1200 `cold` calls | s | blocked s | gfx1200 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ket backwards' own: the framing beside its classes | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sr backwards' own: its reverse | 4 | 1.019 | 0.566 | 4 | 0.992 | 0.549 | 4 | 1.752 | 1.627 | 4 | 1.756 | 1.631 |
| ket backwards › sr backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | 4 | 1.062 | 0.546 | 4 | 1.039 | 0.536 | 4 | 1.946 | 1.823 | 4 | 1.945 | 1.824 |
| ket backwards › si backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | 4 | 0.359 | 0.139 | 4 | 0.348 | 0.134 | 4 | 0.638 | 0.513 | 4 | 0.636 | 0.512 |
| ket backwards › sijr backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › sijr backwards › slab › block fetch › block copy on gpu0 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | 10 | 0.000 | 0.000 | 10 | 0.000 | 0.000 | 10 | 0.000 | 0.000 | 10 | 0.000 | 0.000 |
| ket backwards › srsi backwards' own: its reverse | 4 | 2.610 | 2.379 | 4 | 2.540 | 2.313 | 4 | 5.276 | 5.127 | 4 | 5.274 | 5.123 |
| ket backwards › srsi backwards › the slab's own | 16 | 0.000 | 0.000 | 16 | 0.000 | 0.000 | 16 | 0.000 | 0.000 | 16 | 0.000 | 0.000 |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › srsi backwards › block fetch › block copy on gpu0 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | 34 | 0.000 | 0.000 | 34 | 0.000 | 0.000 | 34 | 0.000 | 0.000 | 34 | 0.000 | 0.000 |
| ket backwards › srs backwards' own: its reverse | 4 | 0.395 | 0.312 | 4 | 0.390 | 0.309 | 4 | 0.403 | 0.323 | 4 | 0.404 | 0.323 |
| ket backwards › srs backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | 4 | 0.430 | 0.044 | 4 | 0.420 | 0.043 | 4 | 0.449 | 0.436 | 4 | 0.448 | 0.434 |
| ket backwards › sij backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | 4 | 0.434 | 0.211 | 4 | 0.425 | 0.205 | 4 | 0.456 | 0.400 | 4 | 0.456 | 0.400 |
| ket backwards › sir backwards › the slab's own | 8 | 0.000 | 0.000 | 8 | 0.000 | 0.000 | 8 | 0.000 | 0.000 | 8 | 0.000 | 0.000 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 |
| ket backwards › the pairs' bars copied aside | 6 | 0.013 | 0.013 | 6 | 0.013 | 0.013 | 6 | 0.011 | 0.011 | 6 | 0.011 | 0.011 |
| sijrs backwards' own: Sijrs' reverse | 2 | 0.801 | 0.797 | 2 | 0.782 | 0.778 | 2 | 1.273 | 1.268 | 2 | 1.274 | 1.269 |
| sijrs backwards › the slab's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| sijrs backwards › the drain less its scatter: download and waits | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 |
| the flush's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| rest: no scope | 1 | 0.001 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.001 | 0.000 | 1 | 0.001 | 0.000 |
| **Sum** | | **7.125** | **5.009** | | **6.950** | **4.881** | | **12.205** | **11.527** | | **12.206** | **11.527** |

<!-- end: decapentaene -->

<!-- ledger.py: lrsb-cas10 -->

### The L-RSB geometry at SA2-CAS(10,10)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|
| ket backwards' own: the framing beside its classes | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sr backwards' own: its reverse | 4 | 1.309 | 0.695 | 4 | 1.303 | 0.691 |
| ket backwards › sr backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | 4 | 1.111 | 0.565 | 4 | 1.112 | 0.564 |
| ket backwards › si backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | 4 | 4.091 | 1.296 | 4 | 4.019 | 1.297 |
| ket backwards › sijr backwards › the slab's own | 16 | 0.001 | 0.000 | 16 | 0.001 | 0.000 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | 46 | 2.725 | 2.725 | 46 | 2.723 | 2.722 |
| ket backwards › sijr backwards › the fetch less its gather: upload and waits | 76 | 10.335 | 10.334 | 76 | 10.326 | 10.325 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | 73 | 0.441 | 0.440 | 73 | 0.443 | 0.441 |
| ket backwards › sijr backwards › bars drain › the scatter onto Λ's host rows, a host loop | 73 | 0.374 | 0.000 | 73 | 0.358 | 0.000 |
| ket backwards › srsi backwards' own: its reverse | 4 | 2.650 | 2.230 | 4 | 2.600 | 2.200 |
| ket backwards › srsi backwards › the slab's own | 192 | 0.014 | 0.000 | 192 | 0.012 | 0.000 |
| ket backwards › srsi backwards › slab › the fetch less its gather: upload and waits | 960 | 23.984 | 23.977 | 960 | 23.707 | 23.700 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | 1593 | 52.282 | 45.187 | 1593 | 51.530 | 44.724 |
| ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop | 60 | 0.286 | 0.000 | 60 | 0.278 | 0.000 |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | 1536 | 77.705 | 77.687 | 1536 | 76.933 | 76.919 |
| ket backwards › srs backwards' own: its reverse | 4 | 9.612 | 9.081 | 4 | 9.617 | 9.070 |
| ket backwards › srs backwards › the slab's own | 10 | 0.000 | 0.000 | 10 | 0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | 4 | 1.849 | 0.210 | 4 | 1.847 | 0.209 |
| ket backwards › sij backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | 4 | 3.224 | 1.234 | 4 | 3.226 | 1.231 |
| ket backwards › sir backwards › the slab's own | 8 | 0.000 | 0.000 | 8 | 0.001 | 0.000 |
| ket backwards › sir backwards › slab › the fetch less its gather: upload and waits | 36 | 0.436 | 0.436 | 36 | 0.435 | 0.435 |
| ket backwards › sir backwards › the fetch less its gather: upload and waits | 60 | 1.977 | 1.977 | 60 | 1.984 | 1.984 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | 60 | 0.361 | 0.360 | 60 | 0.362 | 0.361 |
| ket backwards › sir backwards › bars drain › the scatter onto Λ's host rows, a host loop | 60 | 0.298 | 0.000 | 60 | 0.303 | 0.000 |
| ket backwards › the pairs' bars copied aside | 6 | 0.014 | 0.014 | 6 | 0.014 | 0.014 |
| sijrs backwards' own: Sijrs' reverse | 2 | 0.437 | 0.233 | 2 | 0.506 | 0.230 |
| sijrs backwards › the slab's own | 88 | 0.010 | 0.000 | 88 | 0.026 | 0.000 |
| sijrs backwards › slab › the fetch less its gather: upload and waits | 908 | 47.568 | 47.562 | 908 | 47.730 | 47.718 |
| sijrs backwards › the fetch less its gather: upload and waits | 828 | 43.937 | 43.930 | 828 | 44.442 | 44.428 |
| sijrs backwards › the drain less its scatter: download and waits | 1582 | 52.113 | 44.510 | 1582 | 54.209 | 44.964 |
| the flush's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 6 | 0.046 | 0.033 | 6 | 0.047 | 0.034 |
| bars flush › bars drain › the scatter onto Λ's host rows, a host loop | 3 | 0.015 | 0.000 | 3 | 0.018 | 0.000 |
| rest: no scope | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| **Sum** | | **339.207** | **314.716** | | **340.112** | **314.260** |

<!-- end: lrsb-cas10 -->

<!-- ledger.py: lrsb-cas8 -->

### The L-RSB geometry at SA2-CAS(8,8)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s | gfx1200 `cold` calls | s | blocked s | gfx1200 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ket backwards' own: the framing beside its classes | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sr backwards' own: its reverse | 4 | 0.421 | 0.316 | 4 | 0.422 | 0.318 | 4 | 0.613 | 0.547 | 4 | 0.612 | 0.546 |
| ket backwards › sr backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › si backwards' own: its reverse | 4 | 0.330 | 0.271 | 4 | 0.329 | 0.271 | 4 | 0.529 | 0.465 | 4 | 0.531 | 0.468 |
| ket backwards › si backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sijr backwards' own: its reverse | 4 | 4.059 | 1.931 | 4 | 3.722 | 1.925 | 4 | 23.281 | 16.569 | 4 | 23.124 | 16.510 |
| ket backwards › sijr backwards › the slab's own | 16 | 0.001 | 0.000 | 16 | 0.002 | 0.000 | 16 | 0.000 | 0.000 | 16 | 0.000 | 0.000 |
| ket backwards › sijr backwards › slab › the fetch less its gather: upload and waits | 40 | 3.440 | 3.440 | 40 | 3.444 | 3.443 | 40 | 0.000 | 0.000 | 40 | 0.000 | 0.000 |
| ket backwards › sijr backwards › the fetch less its gather: upload and waits | 60 | 8.069 | 8.069 | 60 | 8.032 | 8.031 | 60 | 0.000 | 0.000 | 60 | 0.000 | 0.000 |
| ket backwards › sijr backwards › the drain less its scatter: download and waits | 63 | 0.403 | 0.402 | 63 | 0.402 | 0.400 | 63 | 0.000 | 0.000 | 63 | 0.000 | 0.000 |
| ket backwards › sijr backwards › bars drain › the scatter onto Λ's host rows, a host loop | 63 | 0.192 | 0.000 | 63 | 0.210 | 0.000 | | | | | | |
| ket backwards › srsi backwards' own: its reverse | 4 | 1.811 | 1.464 | 4 | 1.817 | 1.468 | 4 | 170.526 | 152.542 | 4 | 170.462 | 152.495 |
| ket backwards › srsi backwards › the slab's own | 160 | 0.013 | 0.000 | 160 | 0.018 | 0.000 | 160 | 0.005 | 0.000 | 160 | 0.005 | 0.000 |
| ket backwards › srsi backwards › slab › the fetch less its gather: upload and waits | 838 | 19.387 | 19.380 | 838 | 19.398 | 19.389 | 838 | 0.000 | 0.000 | 838 | 0.000 | 0.000 |
| ket backwards › srsi backwards › the drain less its scatter: download and waits | 1371 | 35.177 | 31.514 | 1371 | 35.130 | 31.353 | 1371 | 0.461 | 0.000 | 1371 | 0.460 | 0.000 |
| ket backwards › srsi backwards › bars drain › the scatter onto Λ's host rows, a host loop | 94 | 0.278 | 0.000 | 94 | 0.280 | 0.000 | | | | | | |
| ket backwards › srsi backwards › the fetch less its gather: upload and waits | 1280 | 81.052 | 81.037 | 1280 | 80.671 | 80.655 | 1280 | 0.000 | 0.000 | 1280 | 0.000 | 0.000 |
| ket backwards › srs backwards' own: its reverse | 4 | 7.356 | 6.983 | 4 | 7.335 | 6.958 | 4 | 7.925 | 7.556 | 4 | 7.911 | 7.548 |
| ket backwards › srs backwards › the slab's own | 8 | 0.000 | 0.000 | 8 | 0.000 | 0.000 | 8 | 0.000 | 0.000 | 8 | 0.000 | 0.000 |
| ket backwards › sij backwards' own: its reverse | 4 | 1.155 | 0.147 | 4 | 1.147 | 0.146 | 4 | 1.277 | 1.252 | 4 | 1.274 | 1.249 |
| ket backwards › sij backwards › the slab's own | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| ket backwards › sir backwards' own: its reverse | 4 | 2.358 | 0.852 | 4 | 2.362 | 0.850 | 4 | 3.649 | 3.492 | 4 | 3.645 | 3.490 |
| ket backwards › sir backwards › the slab's own | 8 | 0.001 | 0.000 | 8 | 0.001 | 0.000 | 8 | 0.000 | 0.000 | 8 | 0.000 | 0.000 |
| ket backwards › sir backwards › slab › the fetch less its gather: upload and waits | 38 | 0.350 | 0.350 | 38 | 0.350 | 0.349 | 38 | 0.000 | 0.000 | 38 | 0.000 | 0.000 |
| ket backwards › sir backwards › the fetch less its gather: upload and waits | 64 | 1.425 | 1.424 | 64 | 1.420 | 1.420 | 64 | 0.000 | 0.000 | 64 | 0.000 | 0.000 |
| ket backwards › sir backwards › the drain less its scatter: download and waits | 64 | 0.372 | 0.371 | 64 | 0.371 | 0.370 | 64 | 0.000 | 0.000 | 64 | 0.000 | 0.000 |
| ket backwards › sir backwards › bars drain › the scatter onto Λ's host rows, a host loop | 64 | 0.191 | 0.000 | 64 | 0.192 | 0.000 | | | | | | |
| ket backwards › the pairs' bars copied aside | 6 | 0.007 | 0.007 | 6 | 0.007 | 0.007 | 6 | 0.004 | 0.004 | 6 | 0.004 | 0.004 |
| sijrs backwards' own: Sijrs' reverse | 2 | 0.370 | 0.134 | 2 | 0.366 | 0.133 | 2 | 140.044 | 39.726 | 2 | 139.990 | 39.712 |
| sijrs backwards › the slab's own | 90 | 0.022 | 0.000 | 90 | 0.018 | 0.000 | 90 | 3.900 | 0.000 | 90 | 3.899 | 0.000 |
| sijrs backwards › slab › the fetch less its gather: upload and waits | 925 | 49.326 | 49.316 | 925 | 49.264 | 49.255 | 925 | 0.000 | 0.000 | 925 | 0.000 | 0.000 |
| sijrs backwards › the fetch less its gather: upload and waits | 845 | 54.994 | 54.983 | 845 | 54.784 | 54.775 | 845 | 0.000 | 0.000 | 845 | 0.000 | 0.000 |
| sijrs backwards › the drain less its scatter: download and waits | 1618 | 34.589 | 29.410 | 1618 | 34.478 | 29.291 | 1618 | 1.547 | 0.000 | 1618 | 1.548 | 0.000 |
| the flush's own | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| bars flush › the drain less its scatter: download and waits | 6 | 0.043 | 0.026 | 6 | 0.041 | 0.026 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| bars flush › bars drain › the scatter onto Λ's host rows, a host loop | 3 | 0.006 | 0.000 | 3 | 0.006 | 0.000 | | | | | | |
| rest: no scope | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.003 | 0.000 | 1 | 0.003 | 0.000 |
| ket backwards › sijr backwards › slab › block fetch › block copy on gpu0 | | | | | | | 40 | 0.012 | 0.000 | 40 | 0.012 | 0.000 |
| ket backwards › sijr backwards › block fetch › block copy on gpu0 | | | | | | | 60 | 0.012 | 0.000 | 60 | 0.012 | 0.000 |
| ket backwards › srsi backwards › slab › block fetch › block copy on gpu0 | | | | | | | 838 | 0.310 | 0.000 | 838 | 0.154 | 0.000 |
| ket backwards › srsi backwards › block fetch › block copy on gpu0 | | | | | | | 1280 | 0.155 | 0.000 | 1280 | 0.155 | 0.000 |
| ket backwards › sir backwards › slab › block fetch › block copy on gpu0 | | | | | | | 38 | 0.000 | 0.000 | 38 | 0.000 | 0.000 |
| ket backwards › sir backwards › block fetch › block copy on gpu0 | | | | | | | 64 | 0.000 | 0.000 | 64 | 0.000 | 0.000 |
| sijrs backwards › slab › block fetch › block copy on gpu0 | | | | | | | 925 | 0.002 | 0.000 | 925 | 0.002 | 0.000 |
| sijrs backwards › block fetch › block copy on gpu0 | | | | | | | 845 | 0.001 | 0.000 | 845 | 0.001 | 0.000 |
| **Sum** | | **307.198** | **291.825** | | **306.020** | **290.832** | | **354.259** | **222.152** | | **353.809** | **222.022** |

<!-- end: lrsb-cas8 -->
