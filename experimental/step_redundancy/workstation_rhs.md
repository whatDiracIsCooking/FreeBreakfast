# The right-hand sides, inside, on the workstation

Written by `ledger.py rhs --system <s>` from the runs of
[`workstation.md`](workstation.md), a section a system and a column a card.
Each state's and h_PQ's `orbital source`, `z^c`, `z^c adjoint` and `right-hand side` opened into their scopes, each at its own time.
"Blocked" is the row's own time in a sync. `rhs.md` is the same table for the
GH200 and the x86 H100.

<!-- ledger.py: psb3 -->

### PSB3 SA3-CAS(6,6), QD states 0 and 1

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|
| the state's orbital source › D, Λ's device rows back-transformed against B | 8 | 0.003 | 0.000 | 8 | 0.003 | 0.000 |
| the state's orbital source › D, Λ's device rows back-transformed against B › waits | 28 | 0.061 | 0.061 | 28 | 0.061 | 0.060 |
| the state's orbital source › D up, X and A | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| the state's z^c | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › γ and D | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › B's rows copied on gpu0 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › the batch's contractions | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › Λ^Φ onto Λ's device rows | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| the state's z^c adjoint › 𝒲 and Φ down, the sigma's operator | 2 | 0.052 | 0.052 | 2 | 0.052 | 0.052 |
| the state's z^c adjoint › y^c | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's right-hand side › broadcast | 6 | 0.002 | 0.002 | 6 | 0.002 | 0.002 |
| the state's right-hand side › contract | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| the state's right-hand side › contract › rows of B | 8 | 0.001 | 0.001 | 8 | 0.002 | 0.001 |
| the state's right-hand side › contract › half-transform | 4 | 0.006 | 0.006 | 4 | 0.006 | 0.006 |
| the state's right-hand side › contract › J | 176 | 0.011 | 0.010 | 176 | 0.011 | 0.010 |
| the state's right-hand side › contract › K | 4 | 0.014 | 0.014 | 4 | 0.014 | 0.014 |
| the state's right-hand side › reduce | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| the state's right-hand side › transform | 2 | 0.006 | 0.005 | 2 | 0.006 | 0.005 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B | 4 | 0.001 | 0.000 | 4 | 0.001 | 0.000 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B › waits | 14 | 0.029 | 0.029 | 14 | 0.029 | 0.029 |
| h_PQ's orbital source › D up, X and A | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| h_PQ's z^c | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › γ and D | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › B's rows copied on gpu0 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › the batch's contractions | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ onto Λ's device rows | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › 𝒲 and Φ down, the sigma's operator | 1 | 0.026 | 0.026 | 1 | 0.026 | 0.026 |
| h_PQ's z^c adjoint › y^c | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's right-hand side › broadcast | 6 | 0.001 | 0.001 | 6 | 0.001 | 0.001 |
| h_PQ's right-hand side › contract | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| h_PQ's right-hand side › contract › rows of B | 8 | 0.001 | 0.001 | 8 | 0.001 | 0.001 |
| h_PQ's right-hand side › contract › half-transform | 4 | 0.006 | 0.006 | 4 | 0.006 | 0.006 |
| h_PQ's right-hand side › contract › J | 176 | 0.012 | 0.011 | 176 | 0.013 | 0.012 |
| h_PQ's right-hand side › contract › K | 4 | 0.014 | 0.014 | 4 | 0.014 | 0.014 |
| h_PQ's right-hand side › reduce | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| h_PQ's right-hand side › transform | 2 | 0.006 | 0.005 | 2 | 0.006 | 0.005 |
| rest: no scope | 1 | 0.016 | 0.000 | 1 | 0.016 | 0.000 |
| **Sum** | | **0.271** | **0.244** | | **0.271** | **0.245** |

<!-- end: psb3 -->

<!-- ledger.py: decapentaene -->

### Decapentaene SA2-CAS(10,10)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|
| the state's orbital source › D, Λ's device rows back-transformed against B | 4 | 0.001 | 0.000 | 4 | 0.001 | 0.000 |
| the state's orbital source › D, Λ's device rows back-transformed against B › waits | 16 | 0.065 | 0.065 | 16 | 0.064 | 0.064 |
| the state's orbital source › D, Λ back-transformed against B | 4 | 0.003 | 0.000 | 4 | 0.003 | 0.000 |
| the state's orbital source › D, Λ back-transformed against B › waits | 16 | 0.362 | 0.362 | 16 | 0.354 | 0.354 |
| the state's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop | 4 | 0.129 | 0.044 | 4 | 0.129 | 0.044 |
| the state's orbital source › D up, X and A | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| the state's z^c | 2 | 0.001 | 0.000 | 2 | 0.001 | 0.000 |
| the state's z^c adjoint › γ and D | 2 | 0.001 | 0.001 | 2 | 0.001 | 0.001 |
| the state's z^c adjoint › B's rows copied on gpu0 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| the state's z^c adjoint › the batch's contractions | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 |
| the state's z^c adjoint › Λ^Φ onto Λ's device rows | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| the state's z^c adjoint › Λ^Φ down | 6 | 0.452 | 0.452 | 6 | 0.444 | 0.444 |
| the state's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | 6 | 0.049 | 0.000 | 6 | 0.048 | 0.000 |
| the state's z^c adjoint › 𝒲 and Φ down, the sigma's operator | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › y^c | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's right-hand side › broadcast | 6 | 0.163 | 0.163 | 6 | 0.158 | 0.158 |
| the state's right-hand side › contract | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 |
| the state's right-hand side › contract › rows of B | 12 | 0.006 | 0.005 | 12 | 0.006 | 0.005 |
| the state's right-hand side › contract › half-transform | 8 | 0.031 | 0.031 | 8 | 0.031 | 0.031 |
| the state's right-hand side › contract › J | 456 | 0.107 | 0.105 | 456 | 0.107 | 0.105 |
| the state's right-hand side › contract › K | 8 | 0.038 | 0.038 | 8 | 0.037 | 0.037 |
| the state's right-hand side › reduce | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| the state's right-hand side › transform | 2 | 0.040 | 0.037 | 2 | 0.040 | 0.037 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B | 2 | 0.001 | 0.000 | 2 | 0.001 | 0.000 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B › waits | 8 | 0.032 | 0.032 | 8 | 0.033 | 0.033 |
| h_PQ's orbital source › D, Λ back-transformed against B | 2 | 0.002 | 0.000 | 2 | 0.002 | 0.000 |
| h_PQ's orbital source › D, Λ back-transformed against B › waits | 8 | 0.176 | 0.176 | 8 | 0.175 | 0.175 |
| h_PQ's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop | 2 | 0.064 | 0.022 | 2 | 0.064 | 0.022 |
| h_PQ's orbital source › D up, X and A | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| h_PQ's z^c | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › γ and D | 1 | 0.001 | 0.001 | 1 | 0.001 | 0.001 |
| h_PQ's z^c adjoint › B's rows copied on gpu0 | 3 | 0.000 | 0.000 | 3 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › the batch's contractions | 3 | 0.000 | 0.000 | 3 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ onto Λ's device rows | 3 | 0.000 | 0.000 | 3 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ down | 3 | 0.225 | 0.225 | 3 | 0.222 | 0.222 |
| h_PQ's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | 3 | 0.024 | 0.000 | 3 | 0.024 | 0.000 |
| h_PQ's z^c adjoint › 𝒲 and Φ down, the sigma's operator | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › y^c | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's right-hand side › broadcast | 6 | 0.080 | 0.080 | 6 | 0.079 | 0.079 |
| h_PQ's right-hand side › contract | 6 | 0.000 | 0.000 | 6 | 0.001 | 0.000 |
| h_PQ's right-hand side › contract › rows of B | 12 | 0.005 | 0.005 | 12 | 0.005 | 0.004 |
| h_PQ's right-hand side › contract › half-transform | 8 | 0.030 | 0.030 | 8 | 0.030 | 0.029 |
| h_PQ's right-hand side › contract › J | 456 | 0.105 | 0.102 | 456 | 0.105 | 0.103 |
| h_PQ's right-hand side › contract › K | 8 | 0.038 | 0.038 | 8 | 0.038 | 0.038 |
| h_PQ's right-hand side › reduce | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| h_PQ's right-hand side › transform | 2 | 0.040 | 0.037 | 2 | 0.040 | 0.037 |
| rest: no scope | 1 | 0.145 | 0.000 | 1 | 0.141 | 0.000 |
| **Sum** | | **2.421** | **2.053** | | **2.389** | **2.023** |

<!-- end: decapentaene -->

<!-- ledger.py: lrsb-cas8 -->

### The L-RSB geometry at SA2-CAS(8,8)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|
| the state's orbital source › D, Λ's device rows back-transformed against B | 8 | 0.015 | 0.000 | 8 | 0.015 | 0.000 |
| the state's orbital source › D, Λ's device rows back-transformed against B › waits | 192 | 2.013 | 2.013 | 192 | 2.017 | 2.017 |
| the state's orbital source › D, Λ back-transformed against B | 84 | 0.164 | 0.000 | 84 | 0.166 | 0.000 |
| the state's orbital source › D, Λ back-transformed against B › waits | 2016 | 22.294 | 22.293 | 2016 | 22.412 | 22.411 |
| the state's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop | 84 | 3.027 | 1.357 | 84 | 3.089 | 1.353 |
| the state's orbital source › D up, X and A | 4 | 0.001 | 0.001 | 4 | 0.001 | 0.001 |
| the state's z^c | 2 | 0.006 | 0.005 | 2 | 0.006 | 0.005 |
| the state's z^c adjoint › γ and D | 2 | 0.001 | 0.000 | 2 | 0.001 | 0.000 |
| the state's z^c adjoint › B's rows up | 88 | 1.042 | 1.040 | 88 | 1.042 | 1.040 |
| the state's z^c adjoint › the batch's contractions | 88 | 0.012 | 0.000 | 88 | 0.012 | 0.000 |
| the state's z^c adjoint › Λ^Φ onto Λ's device rows | 88 | 0.000 | 0.000 | 88 | 0.000 | 0.000 |
| the state's z^c adjoint › Λ^Φ down | 88 | 18.269 | 18.268 | 88 | 18.296 | 18.295 |
| the state's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | 88 | 1.407 | 0.000 | 88 | 1.428 | 0.000 |
| the state's z^c adjoint › 𝒲 and Φ down, the sigma's operator | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › y^c | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's right-hand side › broadcast | 6 | 0.014 | 0.014 | 6 | 0.014 | 0.014 |
| the state's right-hand side › contract | 6 | 0.002 | 0.000 | 6 | 0.002 | 0.000 |
| the state's right-hand side › contract › rows of B | 148 | 0.137 | 0.130 | 148 | 0.137 | 0.130 |
| the state's right-hand side › contract › half-transform | 88 | 1.391 | 1.391 | 88 | 1.391 | 1.390 |
| the state's right-hand side › contract › J | 4496 | 1.399 | 1.372 | 4496 | 1.399 | 1.371 |
| the state's right-hand side › contract › K | 88 | 1.141 | 1.140 | 88 | 1.140 | 1.139 |
| the state's right-hand side › reduce | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 |
| the state's right-hand side › transform | 2 | 0.504 | 0.485 | 2 | 0.504 | 0.485 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B | 4 | 0.009 | 0.000 | 4 | 0.007 | 0.000 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B › waits | 96 | 0.964 | 0.964 | 96 | 0.970 | 0.970 |
| h_PQ's orbital source › D, Λ back-transformed against B | 42 | 0.099 | 0.000 | 42 | 0.083 | 0.000 |
| h_PQ's orbital source › D, Λ back-transformed against B › waits | 1008 | 11.123 | 11.123 | 1008 | 11.174 | 11.174 |
| h_PQ's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop | 42 | 1.646 | 0.668 | 42 | 1.532 | 0.677 |
| h_PQ's orbital source › D up, X and A | 2 | 0.001 | 0.000 | 2 | 0.001 | 0.000 |
| h_PQ's z^c | 1 | 0.003 | 0.003 | 1 | 0.003 | 0.002 |
| h_PQ's z^c adjoint › γ and D | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › B's rows up | 44 | 0.525 | 0.523 | 44 | 0.520 | 0.519 |
| h_PQ's z^c adjoint › the batch's contractions | 44 | 0.006 | 0.000 | 44 | 0.006 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ onto Λ's device rows | 44 | 0.000 | 0.000 | 44 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ down | 44 | 9.117 | 9.116 | 44 | 9.131 | 9.130 |
| h_PQ's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | 44 | 0.823 | 0.000 | 44 | 0.677 | 0.000 |
| h_PQ's z^c adjoint › 𝒲 and Φ down, the sigma's operator | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › y^c | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's right-hand side › broadcast | 6 | 0.007 | 0.007 | 6 | 0.007 | 0.007 |
| h_PQ's right-hand side › contract | 6 | 0.005 | 0.000 | 6 | 0.002 | 0.000 |
| h_PQ's right-hand side › contract › rows of B | 148 | 0.139 | 0.130 | 148 | 0.137 | 0.130 |
| h_PQ's right-hand side › contract › half-transform | 88 | 1.404 | 1.400 | 88 | 1.379 | 1.378 |
| h_PQ's right-hand side › contract › J | 4496 | 1.427 | 1.373 | 4496 | 1.398 | 1.372 |
| h_PQ's right-hand side › contract › K | 88 | 1.151 | 1.148 | 88 | 1.133 | 1.132 |
| h_PQ's right-hand side › reduce | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 |
| h_PQ's right-hand side › transform | 2 | 0.536 | 0.491 | 2 | 0.502 | 0.484 |
| rest: no scope | 1 | 1.020 | 0.000 | 1 | 0.992 | 0.000 |
| **Sum** | | **82.844** | **76.455** | | **82.728** | **76.630** |

<!-- end: lrsb-cas8 -->
