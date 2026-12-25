# The solves, inside, on the workstation

Written by `ledger.py solves --system <s>` from the runs of
[`workstation.md`](workstation.md), a section a system and a column a card.
The two Z-vector stages and the CASSCF's `step`: the J/K pass whole, and what no scope covers. `solves.md`'s finer rows need `scopes_6014.patch`, which no longer applies to main, so H̃'s other work is the "no scope" row here.
"Blocked" is the row's own time in a sync. `solves.md` is the same table for the
GH200 and the x86 H100.

<!-- ledger.py: psb3 -->

### PSB3 SA3-CAS(6,6), QD states 0 and 1

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|
| The Lagrangian's Z-vector › the J/K pass | 192 | 0.577 | 0.554 | 108 | 0.324 | 0.313 |
| The Lagrangian's Z-vector › no scope | 1 | 1.433 | 0.481 | 1 | 0.472 | 0.245 |
| h_PQ's Z-vector › the J/K pass | 88 | 0.264 | 0.255 | 66 | 0.200 | 0.194 |
| h_PQ's Z-vector › no scope | 1 | 0.425 | 0.220 | 1 | 0.273 | 0.146 |
| The CASSCF's `step` › the J/K pass | 123 | 0.318 | 0.304 | 131 | 0.349 | 0.335 |
| The CASSCF's `step` › no scope | 1 | 0.925 | 0.209 | 1 | 0.438 | 0.229 |
| **Sum** | | **3.942** | **2.023** | | **2.056** | **1.462** |

<!-- end: psb3 -->

<!-- ledger.py: decapentaene -->

### Decapentaene SA2-CAS(10,10)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|
| The Lagrangian's Z-vector › the J/K pass | 94 | 2.171 | 2.143 | 34 | 0.773 | 0.764 |
| The Lagrangian's Z-vector › no scope | 1 | 5.717 | 4.903 | 1 | 1.732 | 1.586 |
| h_PQ's Z-vector › the J/K pass | 36 | 0.825 | 0.815 | 18 | 0.411 | 0.406 |
| h_PQ's Z-vector › no scope | 1 | 2.051 | 1.874 | 1 | 0.933 | 0.854 |
| The CASSCF's `step` › the J/K pass | 59 | 0.780 | 0.761 | 40 | 0.525 | 0.512 |
| The CASSCF's `step` › no scope | 1 | 1.210 | 1.095 | 1 | 0.825 | 0.744 |
| **Sum** | | **12.754** | **11.591** | | **5.199** | **4.865** |

<!-- end: decapentaene -->

<!-- ledger.py: lrsb-cas8 -->

### The L-RSB geometry at SA2-CAS(8,8)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|
| The Lagrangian's Z-vector › the J/K pass | 168 | 112.836 | 112.429 | 60 | 40.163 | 40.027 |
| The Lagrangian's Z-vector › no scope | 1 | 2.047 | 0.828 | 1 | 0.682 | 0.276 |
| h_PQ's Z-vector › the J/K pass | 72 | 50.300 | 49.873 | 36 | 24.077 | 24.008 |
| h_PQ's Z-vector › no scope | 1 | 1.106 | 0.355 | 1 | 0.397 | 0.166 |
| The CASSCF's `step` › the J/K pass | 152 | 50.452 | 50.058 | 115 | 38.161 | 37.855 |
| The CASSCF's `step` › no scope | 1 | 0.751 | 0.368 | 1 | 0.568 | 0.281 |
| **Sum** | | **217.490** | **213.911** | | **104.048** | **102.612** |

<!-- end: lrsb-cas8 -->
