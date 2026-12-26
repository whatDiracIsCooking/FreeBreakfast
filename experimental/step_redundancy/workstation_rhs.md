# The right-hand sides, inside, on the workstation

Written by `ledger.py rhs --system <s>` from the runs of
[`workstation.md`](workstation.md), a section a system and a column a card.
Each state's and h_PQ's `orbital source`, `z^c`, `z^c adjoint` and `right-hand side` opened into their scopes, each at its own time.
"Blocked" is the row's own time in a sync. `rhs.md` is the same table for the
GH200 and the x86 H100.

<!-- ledger.py: psb3 -->

### PSB3 SA3-CAS(6,6), QD states 0 and 1

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s | gfx1200 `cold` calls | s | blocked s | gfx1200 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| the state's orbital source › D, Λ's device rows back-transformed against B | 8 | 0.003 | 0.000 | 8 | 0.003 | 0.000 | 8 | 0.004 | 0.000 | 8 | 0.003 | 0.000 |
| the state's orbital source › D, Λ's device rows back-transformed against B › waits | 28 | 0.061 | 0.061 | 28 | 0.061 | 0.060 | 28 | 0.095 | 0.095 | 28 | 0.095 | 0.095 |
| the state's orbital source › D up, X and A | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| the state's z^c | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › γ and D | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › B's rows copied on gpu0 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › the batch's contractions | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › Λ^Φ onto Λ's device rows | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| the state's z^c adjoint › 𝒲 and Φ down, the sigma's operator | 2 | 0.052 | 0.052 | 2 | 0.052 | 0.052 | 2 | 0.060 | 0.060 | 2 | 0.060 | 0.060 |
| the state's z^c adjoint › y^c | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's right-hand side › broadcast | 6 | 0.002 | 0.002 | 6 | 0.002 | 0.002 | 6 | 0.003 | 0.003 | 6 | 0.004 | 0.004 |
| the state's right-hand side › contract | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.001 | 0.000 | 6 | 0.000 | 0.000 |
| the state's right-hand side › contract › rows of B | 8 | 0.001 | 0.001 | 8 | 0.002 | 0.001 | 8 | 0.003 | 0.002 | 8 | 0.003 | 0.002 |
| the state's right-hand side › contract › half-transform | 4 | 0.006 | 0.006 | 4 | 0.006 | 0.006 | 4 | 0.006 | 0.006 | 4 | 0.006 | 0.006 |
| the state's right-hand side › contract › J | 176 | 0.011 | 0.010 | 176 | 0.011 | 0.010 | 176 | 0.026 | 0.025 | 176 | 0.026 | 0.025 |
| the state's right-hand side › contract › K | 4 | 0.014 | 0.014 | 4 | 0.014 | 0.014 | 4 | 0.021 | 0.021 | 4 | 0.021 | 0.021 |
| the state's right-hand side › reduce | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| the state's right-hand side › transform | 2 | 0.006 | 0.005 | 2 | 0.006 | 0.005 | 2 | 0.007 | 0.006 | 2 | 0.007 | 0.006 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B | 4 | 0.001 | 0.000 | 4 | 0.001 | 0.000 | 4 | 0.002 | 0.000 | 4 | 0.002 | 0.000 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B › waits | 14 | 0.029 | 0.029 | 14 | 0.029 | 0.029 | 14 | 0.044 | 0.044 | 14 | 0.045 | 0.045 |
| h_PQ's orbital source › D up, X and A | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| h_PQ's z^c | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › γ and D | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › B's rows copied on gpu0 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › the batch's contractions | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ onto Λ's device rows | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › 𝒲 and Φ down, the sigma's operator | 1 | 0.026 | 0.026 | 1 | 0.026 | 0.026 | 1 | 0.030 | 0.029 | 1 | 0.030 | 0.030 |
| h_PQ's z^c adjoint › y^c | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's right-hand side › broadcast | 6 | 0.001 | 0.001 | 6 | 0.001 | 0.001 | 6 | 0.002 | 0.002 | 6 | 0.003 | 0.003 |
| h_PQ's right-hand side › contract | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| h_PQ's right-hand side › contract › rows of B | 8 | 0.001 | 0.001 | 8 | 0.001 | 0.001 | 8 | 0.003 | 0.002 | 8 | 0.003 | 0.002 |
| h_PQ's right-hand side › contract › half-transform | 4 | 0.006 | 0.006 | 4 | 0.006 | 0.006 | 4 | 0.006 | 0.006 | 4 | 0.006 | 0.006 |
| h_PQ's right-hand side › contract › J | 176 | 0.012 | 0.011 | 176 | 0.013 | 0.012 | 176 | 0.026 | 0.025 | 176 | 0.025 | 0.025 |
| h_PQ's right-hand side › contract › K | 4 | 0.014 | 0.014 | 4 | 0.014 | 0.014 | 4 | 0.020 | 0.020 | 4 | 0.020 | 0.020 |
| h_PQ's right-hand side › reduce | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| h_PQ's right-hand side › transform | 2 | 0.006 | 0.005 | 2 | 0.006 | 0.005 | 2 | 0.006 | 0.006 | 2 | 0.006 | 0.006 |
| rest: no scope | 1 | 0.016 | 0.000 | 1 | 0.016 | 0.000 | 1 | 0.015 | 0.000 | 1 | 0.015 | 0.000 |
| **Sum** | | **0.271** | **0.244** | | **0.271** | **0.245** | | **0.379** | **0.353** | | **0.382** | **0.357** |

<!-- end: psb3 -->

<!-- ledger.py: decapentaene -->

### Decapentaene SA2-CAS(10,10)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s | gfx1200 `cold` calls | s | blocked s | gfx1200 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| the state's orbital source › D, Λ's device rows back-transformed against B | 4 | 0.001 | 0.000 | 4 | 0.001 | 0.000 | 8 | 0.008 | 0.000 | 8 | 0.008 | 0.000 |
| the state's orbital source › D, Λ's device rows back-transformed against B › waits | 16 | 0.065 | 0.065 | 16 | 0.064 | 0.064 | 32 | 0.486 | 0.486 | 32 | 0.554 | 0.554 |
| the state's orbital source › D, Λ back-transformed against B | 4 | 0.003 | 0.000 | 4 | 0.003 | 0.000 | | | | | | |
| the state's orbital source › D, Λ back-transformed against B › waits | 16 | 0.362 | 0.362 | 16 | 0.354 | 0.354 | | | | | | |
| the state's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop | 4 | 0.129 | 0.044 | 4 | 0.129 | 0.044 | | | | | | |
| the state's orbital source › D up, X and A | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 | 4 | 0.000 | 0.000 |
| the state's z^c | 2 | 0.001 | 0.000 | 2 | 0.001 | 0.000 | 2 | 0.001 | 0.000 | 2 | 0.001 | 0.001 |
| the state's z^c adjoint › γ and D | 2 | 0.001 | 0.001 | 2 | 0.001 | 0.001 | 2 | 0.001 | 0.001 | 2 | 0.001 | 0.001 |
| the state's z^c adjoint › B's rows copied on gpu0 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| the state's z^c adjoint › the batch's contractions | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 |
| the state's z^c adjoint › Λ^Φ onto Λ's device rows | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 12 | 0.000 | 0.000 | 12 | 0.000 | 0.000 |
| the state's z^c adjoint › Λ^Φ down | 6 | 0.452 | 0.452 | 6 | 0.444 | 0.444 | | | | | | |
| the state's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | 6 | 0.049 | 0.000 | 6 | 0.048 | 0.000 | | | | | | |
| the state's z^c adjoint › 𝒲 and Φ down, the sigma's operator | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.429 | 0.429 | 2 | 0.430 | 0.430 |
| the state's z^c adjoint › y^c | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's right-hand side › broadcast | 6 | 0.163 | 0.163 | 6 | 0.158 | 0.158 | 6 | 0.253 | 0.253 | 6 | 0.263 | 0.263 |
| the state's right-hand side › contract | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 |
| the state's right-hand side › contract › rows of B | 12 | 0.006 | 0.005 | 12 | 0.006 | 0.005 | 12 | 0.011 | 0.009 | 12 | 0.011 | 0.009 |
| the state's right-hand side › contract › half-transform | 8 | 0.031 | 0.031 | 8 | 0.031 | 0.031 | 8 | 0.027 | 0.027 | 8 | 0.027 | 0.027 |
| the state's right-hand side › contract › J | 456 | 0.107 | 0.105 | 456 | 0.107 | 0.105 | 456 | 0.239 | 0.238 | 456 | 0.239 | 0.238 |
| the state's right-hand side › contract › K | 8 | 0.038 | 0.038 | 8 | 0.037 | 0.037 | 8 | 0.067 | 0.067 | 8 | 0.067 | 0.067 |
| the state's right-hand side › reduce | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.001 | 0.001 | 6 | 0.001 | 0.001 |
| the state's right-hand side › transform | 2 | 0.040 | 0.037 | 2 | 0.040 | 0.037 | 2 | 0.041 | 0.037 | 2 | 0.047 | 0.043 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B | 2 | 0.001 | 0.000 | 2 | 0.001 | 0.000 | 4 | 0.004 | 0.000 | 4 | 0.004 | 0.000 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B › waits | 8 | 0.032 | 0.032 | 8 | 0.033 | 0.033 | 16 | 0.240 | 0.240 | 16 | 0.272 | 0.272 |
| h_PQ's orbital source › D, Λ back-transformed against B | 2 | 0.002 | 0.000 | 2 | 0.002 | 0.000 | | | | | | |
| h_PQ's orbital source › D, Λ back-transformed against B › waits | 8 | 0.176 | 0.176 | 8 | 0.175 | 0.175 | | | | | | |
| h_PQ's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop | 2 | 0.064 | 0.022 | 2 | 0.064 | 0.022 | | | | | | |
| h_PQ's orbital source › D up, X and A | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| h_PQ's z^c | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › γ and D | 1 | 0.001 | 0.001 | 1 | 0.001 | 0.001 | 1 | 0.001 | 0.001 | 1 | 0.001 | 0.001 |
| h_PQ's z^c adjoint › B's rows copied on gpu0 | 3 | 0.000 | 0.000 | 3 | 0.000 | 0.000 | 3 | 0.000 | 0.000 | 3 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › the batch's contractions | 3 | 0.000 | 0.000 | 3 | 0.000 | 0.000 | 3 | 0.001 | 0.000 | 3 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ onto Λ's device rows | 3 | 0.000 | 0.000 | 3 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ down | 3 | 0.225 | 0.225 | 3 | 0.222 | 0.222 | | | | | | |
| h_PQ's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | 3 | 0.024 | 0.000 | 3 | 0.024 | 0.000 | | | | | | |
| h_PQ's z^c adjoint › 𝒲 and Φ down, the sigma's operator | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.222 | 0.222 | 1 | 0.222 | 0.222 |
| h_PQ's z^c adjoint › y^c | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's right-hand side › broadcast | 6 | 0.080 | 0.080 | 6 | 0.079 | 0.079 | 6 | 0.131 | 0.131 | 6 | 0.135 | 0.135 |
| h_PQ's right-hand side › contract | 6 | 0.000 | 0.000 | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 |
| h_PQ's right-hand side › contract › rows of B | 12 | 0.005 | 0.005 | 12 | 0.005 | 0.004 | 12 | 0.011 | 0.009 | 12 | 0.011 | 0.009 |
| h_PQ's right-hand side › contract › half-transform | 8 | 0.030 | 0.030 | 8 | 0.030 | 0.029 | 8 | 0.027 | 0.027 | 8 | 0.028 | 0.028 |
| h_PQ's right-hand side › contract › J | 456 | 0.105 | 0.102 | 456 | 0.105 | 0.103 | 456 | 0.239 | 0.238 | 456 | 0.239 | 0.238 |
| h_PQ's right-hand side › contract › K | 8 | 0.038 | 0.038 | 8 | 0.038 | 0.038 | 8 | 0.068 | 0.068 | 8 | 0.068 | 0.068 |
| h_PQ's right-hand side › reduce | 6 | 0.000 | 0.000 | 6 | 0.000 | 0.000 | 6 | 0.001 | 0.001 | 6 | 0.001 | 0.001 |
| h_PQ's right-hand side › transform | 2 | 0.040 | 0.037 | 2 | 0.040 | 0.037 | 2 | 0.041 | 0.037 | 2 | 0.047 | 0.044 |
| rest: no scope | 1 | 0.145 | 0.000 | 1 | 0.141 | 0.000 | 1 | 0.120 | 0.000 | 1 | 0.121 | 0.000 |
| **Sum** | | **2.421** | **2.053** | | **2.389** | **2.023** | | **2.672** | **2.524** | | **2.802** | **2.653** |

<!-- end: decapentaene -->

<!-- ledger.py: lrsb-cas10 -->

### The L-RSB geometry at SA2-CAS(10,10)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|
| the state's orbital source › D, Λ's device rows back-transformed against B | 4 | 0.005 | 0.000 | 4 | 0.007 | 0.000 |
| the state's orbital source › D, Λ's device rows back-transformed against B › waits | 96 | 0.827 | 0.827 | 96 | 0.859 | 0.859 |
| the state's orbital source › D, Λ back-transformed against B | 88 | 0.167 | 0.000 | 88 | 0.232 | 0.000 |
| the state's orbital source › D, Λ back-transformed against B › waits | 2112 | 23.646 | 23.646 | 2112 | 23.538 | 23.537 |
| the state's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop | 88 | 3.205 | 1.444 | 88 | 3.702 | 1.400 |
| the state's orbital source › D up, X and A | 4 | 0.001 | 0.001 | 4 | 0.001 | 0.001 |
| the state's z^c | 2 | 0.006 | 0.005 | 2 | 0.007 | 0.005 |
| the state's z^c adjoint › γ and D | 2 | 0.002 | 0.001 | 2 | 0.002 | 0.001 |
| the state's z^c adjoint › B's rows up | 88 | 1.038 | 1.037 | 88 | 1.062 | 1.059 |
| the state's z^c adjoint › the batch's contractions | 88 | 0.011 | 0.000 | 88 | 0.016 | 0.000 |
| the state's z^c adjoint › Λ^Φ onto Λ's device rows | 88 | 0.000 | 0.000 | 88 | 0.000 | 0.000 |
| the state's z^c adjoint › Λ^Φ down | 88 | 18.307 | 18.306 | 88 | 18.336 | 18.334 |
| the state's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | 88 | 1.386 | 0.000 | 88 | 2.270 | 0.000 |
| the state's z^c adjoint › 𝒲 and Φ down, the sigma's operator | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's z^c adjoint › y^c | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's right-hand side › broadcast | 6 | 0.172 | 0.172 | 6 | 0.170 | 0.170 |
| the state's right-hand side › contract | 6 | 0.003 | 0.000 | 6 | 0.003 | 0.000 |
| the state's right-hand side › contract › rows of B | 166 | 0.137 | 0.130 | 166 | 0.137 | 0.130 |
| the state's right-hand side › contract › half-transform | 88 | 1.394 | 1.393 | 88 | 1.387 | 1.387 |
| the state's right-hand side › contract › J | 8756 | 1.968 | 1.921 | 8756 | 1.969 | 1.920 |
| the state's right-hand side › contract › K | 88 | 1.130 | 1.130 | 88 | 1.124 | 1.123 |
| the state's right-hand side › reduce | 6 | 0.001 | 0.001 | 6 | 0.001 | 0.001 |
| the state's right-hand side › transform | 2 | 0.602 | 0.580 | 2 | 0.602 | 0.577 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B | 2 | 0.003 | 0.000 | 2 | 0.003 | 0.000 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B › waits | 48 | 0.391 | 0.391 | 48 | 0.407 | 0.407 |
| h_PQ's orbital source › D, Λ back-transformed against B | 44 | 0.084 | 0.000 | 44 | 0.084 | 0.000 |
| h_PQ's orbital source › D, Λ back-transformed against B › waits | 1056 | 11.699 | 11.699 | 1056 | 11.692 | 11.692 |
| h_PQ's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop | 44 | 1.602 | 0.722 | 44 | 1.583 | 0.719 |
| h_PQ's orbital source › D up, X and A | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| h_PQ's z^c | 1 | 0.003 | 0.002 | 1 | 0.003 | 0.003 |
| h_PQ's z^c adjoint › γ and D | 1 | 0.001 | 0.001 | 1 | 0.001 | 0.001 |
| h_PQ's z^c adjoint › B's rows up | 44 | 0.519 | 0.519 | 44 | 0.519 | 0.519 |
| h_PQ's z^c adjoint › the batch's contractions | 44 | 0.005 | 0.000 | 44 | 0.006 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ onto Λ's device rows | 44 | 0.000 | 0.000 | 44 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ down | 44 | 9.154 | 9.154 | 44 | 9.141 | 9.141 |
| h_PQ's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | 44 | 0.699 | 0.000 | 44 | 0.701 | 0.000 |
| h_PQ's z^c adjoint › 𝒲 and Φ down, the sigma's operator | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › y^c | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's right-hand side › broadcast | 6 | 0.087 | 0.087 | 6 | 0.086 | 0.086 |
| h_PQ's right-hand side › contract | 6 | 0.003 | 0.000 | 6 | 0.003 | 0.000 |
| h_PQ's right-hand side › contract › rows of B | 166 | 0.137 | 0.130 | 166 | 0.137 | 0.130 |
| h_PQ's right-hand side › contract › half-transform | 88 | 1.389 | 1.388 | 88 | 1.378 | 1.377 |
| h_PQ's right-hand side › contract › J | 8756 | 1.968 | 1.919 | 8756 | 1.968 | 1.919 |
| h_PQ's right-hand side › contract › K | 88 | 1.126 | 1.125 | 88 | 1.117 | 1.116 |
| h_PQ's right-hand side › reduce | 6 | 0.001 | 0.001 | 6 | 0.001 | 0.001 |
| h_PQ's right-hand side › transform | 2 | 0.601 | 0.579 | 2 | 0.604 | 0.581 |
| rest: no scope | 1 | 1.698 | 0.000 | 1 | 1.720 | 0.000 |
| **Sum** | | **85.178** | **78.310** | | **86.582** | **78.195** |

<!-- end: lrsb-cas10 -->

<!-- ledger.py: lrsb-cas8 -->

### The L-RSB geometry at SA2-CAS(8,8)

| Row | RTX 3080 `cold` calls | s | blocked s | RTX 3080 `step` calls | s | blocked s | gfx1200 `cold` calls | s | blocked s | gfx1200 `step` calls | s | blocked s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| the state's orbital source › D, Λ's device rows back-transformed against B | 8 | 0.015 | 0.000 | 8 | 0.015 | 0.000 | 16 | 0.050 | 0.000 | 16 | 0.050 | 0.000 |
| the state's orbital source › D, Λ's device rows back-transformed against B › waits | 192 | 2.013 | 2.013 | 192 | 2.017 | 2.017 | 384 | 6.367 | 6.367 | 384 | 6.387 | 6.387 |
| the state's orbital source › D, Λ back-transformed against B | 84 | 0.164 | 0.000 | 84 | 0.166 | 0.000 | 76 | 0.252 | 0.000 | 76 | 0.247 | 0.000 |
| the state's orbital source › D, Λ back-transformed against B › waits | 2016 | 22.294 | 22.293 | 2016 | 22.412 | 22.411 | 1824 | 30.492 | 30.491 | 1824 | 30.528 | 30.528 |
| the state's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop | 84 | 3.027 | 1.357 | 84 | 3.089 | 1.353 | 76 | 2.628 | 1.155 | 76 | 2.616 | 1.156 |
| the state's orbital source › D up, X and A | 4 | 0.001 | 0.001 | 4 | 0.001 | 0.001 | 4 | 0.001 | 0.001 | 4 | 0.001 | 0.001 |
| the state's z^c | 2 | 0.006 | 0.005 | 2 | 0.006 | 0.005 | 2 | 0.005 | 0.004 | 2 | 0.005 | 0.004 |
| the state's z^c adjoint › γ and D | 2 | 0.001 | 0.000 | 2 | 0.001 | 0.000 | 2 | 0.001 | 0.001 | 2 | 0.001 | 0.001 |
| the state's z^c adjoint › B's rows up | 88 | 1.042 | 1.040 | 88 | 1.042 | 1.040 | 88 | 0.928 | 0.927 | 88 | 0.929 | 0.927 |
| the state's z^c adjoint › the batch's contractions | 88 | 0.012 | 0.000 | 88 | 0.012 | 0.000 | 88 | 0.011 | 0.000 | 88 | 0.011 | 0.000 |
| the state's z^c adjoint › Λ^Φ onto Λ's device rows | 88 | 0.000 | 0.000 | 88 | 0.000 | 0.000 | 88 | 0.000 | 0.000 | 88 | 0.000 | 0.000 |
| the state's z^c adjoint › Λ^Φ down | 88 | 18.269 | 18.268 | 88 | 18.296 | 18.295 | 88 | 19.386 | 19.385 | 88 | 19.372 | 19.371 |
| the state's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | 88 | 1.407 | 0.000 | 88 | 1.428 | 0.000 | 88 | 1.175 | 0.000 | 88 | 1.165 | 0.000 |
| the state's z^c adjoint › 𝒲 and Φ down, the sigma's operator | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.001 | 0.000 | 2 | 0.001 | 0.000 |
| the state's z^c adjoint › y^c | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 | 2 | 0.000 | 0.000 |
| the state's right-hand side › broadcast | 6 | 0.014 | 0.014 | 6 | 0.014 | 0.014 | 6 | 0.012 | 0.012 | 6 | 0.013 | 0.013 |
| the state's right-hand side › contract | 6 | 0.002 | 0.000 | 6 | 0.002 | 0.000 | 6 | 0.004 | 0.000 | 6 | 0.003 | 0.000 |
| the state's right-hand side › contract › rows of B | 148 | 0.137 | 0.130 | 148 | 0.137 | 0.130 | 148 | 0.236 | 0.228 | 148 | 0.236 | 0.228 |
| the state's right-hand side › contract › half-transform | 88 | 1.391 | 1.391 | 88 | 1.391 | 1.390 | 88 | 1.383 | 1.382 | 88 | 1.380 | 1.379 |
| the state's right-hand side › contract › J | 4496 | 1.399 | 1.372 | 4496 | 1.399 | 1.371 | 4496 | 3.014 | 3.000 | 4496 | 3.015 | 3.001 |
| the state's right-hand side › contract › K | 88 | 1.141 | 1.140 | 88 | 1.140 | 1.139 | 88 | 0.944 | 0.940 | 88 | 0.943 | 0.940 |
| the state's right-hand side › reduce | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.001 | 6 | 0.001 | 0.001 |
| the state's right-hand side › transform | 2 | 0.504 | 0.485 | 2 | 0.504 | 0.485 | 2 | 0.523 | 0.504 | 2 | 0.523 | 0.504 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B | 4 | 0.009 | 0.000 | 4 | 0.007 | 0.000 | 8 | 0.025 | 0.000 | 8 | 0.025 | 0.000 |
| h_PQ's orbital source › D, Λ's device rows back-transformed against B › waits | 96 | 0.964 | 0.964 | 96 | 0.970 | 0.970 | 192 | 3.144 | 3.144 | 192 | 3.148 | 3.148 |
| h_PQ's orbital source › D, Λ back-transformed against B | 42 | 0.099 | 0.000 | 42 | 0.083 | 0.000 | 38 | 0.124 | 0.000 | 38 | 0.123 | 0.000 |
| h_PQ's orbital source › D, Λ back-transformed against B › waits | 1008 | 11.123 | 11.123 | 1008 | 11.174 | 11.174 | 912 | 15.203 | 15.203 | 912 | 15.238 | 15.238 |
| h_PQ's orbital source › D, Λ back-transformed against B › Λ's slab staged, a host loop | 42 | 1.646 | 0.668 | 42 | 1.532 | 0.677 | 38 | 1.314 | 0.578 | 38 | 1.308 | 0.578 |
| h_PQ's orbital source › D up, X and A | 2 | 0.001 | 0.000 | 2 | 0.001 | 0.000 | 2 | 0.001 | 0.000 | 2 | 0.001 | 0.000 |
| h_PQ's z^c | 1 | 0.003 | 0.003 | 1 | 0.003 | 0.002 | 1 | 0.003 | 0.002 | 1 | 0.003 | 0.002 |
| h_PQ's z^c adjoint › γ and D | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › B's rows up | 44 | 0.525 | 0.523 | 44 | 0.520 | 0.519 | 44 | 0.464 | 0.464 | 44 | 0.464 | 0.464 |
| h_PQ's z^c adjoint › the batch's contractions | 44 | 0.006 | 0.000 | 44 | 0.006 | 0.000 | 44 | 0.005 | 0.000 | 44 | 0.005 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ onto Λ's device rows | 44 | 0.000 | 0.000 | 44 | 0.000 | 0.000 | 44 | 0.000 | 0.000 | 44 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › Λ^Φ down | 44 | 9.117 | 9.116 | 44 | 9.131 | 9.130 | 44 | 9.690 | 9.690 | 44 | 9.691 | 9.690 |
| h_PQ's z^c adjoint › Λ^Φ scattered onto Λ's host rows, a host loop | 44 | 0.823 | 0.000 | 44 | 0.677 | 0.000 | 44 | 0.586 | 0.000 | 44 | 0.583 | 0.000 |
| h_PQ's z^c adjoint › 𝒲 and Φ down, the sigma's operator | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's z^c adjoint › y^c | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 | 1 | 0.000 | 0.000 |
| h_PQ's right-hand side › broadcast | 6 | 0.007 | 0.007 | 6 | 0.007 | 0.007 | 6 | 0.009 | 0.009 | 6 | 0.009 | 0.009 |
| h_PQ's right-hand side › contract | 6 | 0.005 | 0.000 | 6 | 0.002 | 0.000 | 6 | 0.004 | 0.000 | 6 | 0.004 | 0.000 |
| h_PQ's right-hand side › contract › rows of B | 148 | 0.139 | 0.130 | 148 | 0.137 | 0.130 | 148 | 0.236 | 0.228 | 148 | 0.236 | 0.228 |
| h_PQ's right-hand side › contract › half-transform | 88 | 1.404 | 1.400 | 88 | 1.379 | 1.378 | 88 | 1.374 | 1.373 | 88 | 1.373 | 1.372 |
| h_PQ's right-hand side › contract › J | 4496 | 1.427 | 1.373 | 4496 | 1.398 | 1.372 | 4496 | 3.013 | 2.999 | 4496 | 3.013 | 3.000 |
| h_PQ's right-hand side › contract › K | 88 | 1.151 | 1.148 | 88 | 1.133 | 1.132 | 88 | 0.937 | 0.934 | 88 | 0.938 | 0.935 |
| h_PQ's right-hand side › reduce | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.000 | 6 | 0.001 | 0.001 | 6 | 0.001 | 0.001 |
| h_PQ's right-hand side › transform | 2 | 0.536 | 0.491 | 2 | 0.502 | 0.484 | 2 | 0.524 | 0.504 | 2 | 0.523 | 0.504 |
| rest: no scope | 1 | 1.020 | 0.000 | 1 | 0.992 | 0.000 | 1 | 1.003 | 0.000 | 1 | 1.003 | 0.000 |
| **Sum** | | **82.844** | **76.455** | | **82.728** | **76.630** | | **105.076** | **99.529** | | **105.118** | **99.612** |

<!-- end: lrsb-cas8 -->
