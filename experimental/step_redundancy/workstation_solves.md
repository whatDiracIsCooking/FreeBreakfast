# The solves, inside, on the workstation

Written by `ledger.py solves --system <s>` from the runs of
[`workstation.md`](workstation.md), a section a system and a column a card.
The two Z-vector stages and the CASSCF's `step`: the J/K pass whole, and what no scope covers. `solves.md`'s finer rows need `scopes_6014.patch`, which no longer applies to main, so H̃'s other work is the "no scope" row here.
"Blocked" is the row's own time in a sync. `solves.md` is the same table for the
GH200 and the x86 H100.

<!-- ledger.py: psb3 -->

### PSB3 SA3-CAS(6,6), QD states 0 and 1

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s | gfx1200 `cold` calls | s | blocked s | gfx1200 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| The Lagrangian's Z-vector › the J/K pass | 192 | 0.577 | 0.554 | 108 | 0.324 | 0.313 | 190 | 0.928 | 0.900 | 108 | 0.528 | 0.512 |
| The Lagrangian's Z-vector › no scope | 1 | 1.433 | 0.481 | 1 | 0.472 | 0.245 | 1 | 1.002 | 0.567 | 1 | 0.473 | 0.269 |
| h_PQ's Z-vector › the J/K pass | 88 | 0.264 | 0.255 | 66 | 0.200 | 0.194 | 88 | 0.428 | 0.416 | 66 | 0.321 | 0.311 |
| h_PQ's Z-vector › no scope | 1 | 0.425 | 0.220 | 1 | 0.273 | 0.146 | 1 | 0.447 | 0.258 | 1 | 0.281 | 0.162 |
| The CASSCF's `step` › the J/K pass | 123 | 0.318 | 0.304 | 131 | 0.349 | 0.335 | 123 | 0.694 | 0.673 | 131 | 0.737 | 0.716 |
| The CASSCF's `step` › no scope | 1 | 0.925 | 0.209 | 1 | 0.438 | 0.229 | 1 | 0.440 | 0.249 | 1 | 0.481 | 0.281 |
| **Sum** | | **3.942** | **2.023** | | **2.056** | **1.462** | | **3.940** | **3.063** | | **2.821** | **2.252** |

<!-- end: psb3 -->

<!-- ledger.py: decapentaene -->

### Decapentaene SA2-CAS(10,10)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s | gfx1200 `cold` calls | s | blocked s | gfx1200 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| The Lagrangian's Z-vector › the J/K pass | 94 | 2.171 | 2.143 | 34 | 0.773 | 0.764 | 94 | 2.276 | 2.243 | 34 | 0.821 | 0.809 |
| The Lagrangian's Z-vector › no scope | 1 | 5.717 | 4.903 | 1 | 1.732 | 1.586 | 1 | 6.046 | 5.582 | 1 | 1.998 | 1.855 |
| h_PQ's Z-vector › the J/K pass | 36 | 0.825 | 0.815 | 18 | 0.411 | 0.406 | 36 | 0.873 | 0.861 | 18 | 0.436 | 0.430 |
| h_PQ's Z-vector › no scope | 1 | 2.051 | 1.874 | 1 | 0.933 | 0.854 | 1 | 2.329 | 2.155 | 1 | 1.068 | 0.994 |
| The CASSCF's `step` › the J/K pass | 59 | 0.780 | 0.761 | 40 | 0.525 | 0.512 | 59 | 1.569 | 1.544 | 40 | 1.051 | 1.033 |
| The CASSCF's `step` › no scope | 1 | 1.210 | 1.095 | 1 | 0.825 | 0.744 | 1 | 1.309 | 1.202 | 1 | 0.919 | 0.841 |
| **Sum** | | **12.754** | **11.591** | | **5.199** | **4.865** | | **14.403** | **13.587** | | **6.294** | **5.962** |

<!-- end: decapentaene -->

<!-- ledger.py: lrsb-cas10 -->

### The L-RSB geometry at SA2-CAS(10,10)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|
| The Lagrangian's Z-vector › the J/K pass | 156 | 105.368 | 105.068 | 48 | 32.313 | 32.206 |
| The Lagrangian's Z-vector › no scope | 1 | 9.252 | 7.774 | 1 | 2.675 | 2.202 |
| h_PQ's Z-vector › the J/K pass | 70 | 47.232 | 47.095 | 30 | 20.173 | 20.111 |
| h_PQ's Z-vector › no scope | 1 | 4.094 | 3.434 | 1 | 1.647 | 1.371 |
| The CASSCF's `step` › the J/K pass | 170 | 44.501 | 44.062 | 130 | 34.893 | 34.527 |
| The CASSCF's `step` › no scope | 1 | 2.705 | 2.270 | 1 | 2.183 | 1.819 |
| **Sum** | | **213.152** | **209.703** | | **93.884** | **92.236** |

<!-- end: lrsb-cas10 -->

<!-- ledger.py: lrsb-cas8 -->

### The L-RSB geometry at SA2-CAS(8,8)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s | gfx1200 `cold` calls | s | blocked s | gfx1200 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| The Lagrangian's Z-vector › the J/K pass | 168 | 112.836 | 112.429 | 60 | 40.163 | 40.027 | 168 | 117.750 | 117.345 | 60 | 41.978 | 41.838 |
| The Lagrangian's Z-vector › no scope | 1 | 2.047 | 0.828 | 1 | 0.682 | 0.276 | 1 | 1.917 | 0.887 | 1 | 0.633 | 0.289 |
| h_PQ's Z-vector › the J/K pass | 72 | 50.300 | 49.873 | 36 | 24.077 | 24.008 | 72 | 50.520 | 50.346 | 36 | 25.205 | 25.120 |
| h_PQ's Z-vector › no scope | 1 | 1.106 | 0.355 | 1 | 0.397 | 0.166 | 1 | 0.811 | 0.378 | 1 | 0.375 | 0.172 |
| The CASSCF's `step` › the J/K pass | 152 | 50.452 | 50.058 | 115 | 38.161 | 37.855 | 152 | 95.536 | 94.895 | 115 | 72.218 | 71.722 |
| The CASSCF's `step` › no scope | 1 | 0.751 | 0.368 | 1 | 0.568 | 0.281 | 1 | 0.732 | 0.397 | 1 | 0.560 | 0.305 |
| **Sum** | | **217.490** | **213.911** | | **104.048** | **102.612** | | **267.265** | **264.249** | | **140.968** | **139.447** |

<!-- end: lrsb-cas8 -->
