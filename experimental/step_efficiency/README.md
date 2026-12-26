# `step_efficiency`: what the card does in each row of the step

[`../step_redundancy/`](../step_redundancy/README.md) says where the carried
step's seconds are. This page says what the card does in them (#7114,
milestone 146): whether a kernel runs, how many launches and syncs a row
makes, how fast its matrix products go against the card's own `Dgemm`, and
what it builds twice. It changes no workspace crate; the counters are a patch.

**The answer.** The step keeps both cards busy. Every ledger row over 5 % is
`saturated` by the issue's definitions, on both systems and both cards, so no
row qualifies for a prototype by the letter of the rule. That does not mean
the rows are fast. Inside the largest one, the class walks backwards (46 % of
the L-RSB step on the 3080), three things cost time that a kernel's presence
hides:

- **Products batched over narrow columns run at a third of `Dgemm`.** Each
  is one matrix product cut in pieces. Called whole, about 69 s of the L-RSB
  step's 729 s would go on the 3080 and 71 s of 850 s on the gfx1200.
- **On the 3080 no copy overlaps a kernel.** The walks hold the bus 44 s with
  no kernel running, and nothing runs for another 20 s, mostly the host
  adding drained rows. The gfx1200 holds those rows and has neither.
- **The walks backwards run twice** where one walk over three seeds would
  build each slab once: about 33 s on the 3080, 29 s on the gfx1200.

Every saving here is computed from counted flops, bytes and measured rates.
None is a run of a changed step, and they overlap, so they do not add. The
verdicts are [at the end](#verdicts).

## What is measured, and how

Two stand-ins, `../step_redundancy/workstation.md`'s `decapentaene` and
`lrsb-cas10`, on one RTX 3080 and one gfx1200. Every run is `step`, from
the harness's `previous` and `earlier`, at `b76b01451`. The gfx1200's
`lrsb-cas10` step starts from the 3080's two points (#7131), its own not
having been run.

| Column | What it is |
|---|---|
| s, Share | The ledger's row: each trace scope's own seconds, in the row of its deepest named scope, over `execute` |
| Gauge | The driver's utilisation, by a second process every 50 ms: `nvidia-smi`'s `utilization.gpu`, or amdgpu's `gpu_busy_percent`, the number `rocm-smi --showuse` prints (starting `rocm-smi` takes longer than a sample). Joined to the rows by timestamp |
| Kernels run | The share of the row's seconds with a kernel on the card, from a second run under `nsys` or `rocprofv3`. The seconds, calls and syncs stay the unprofiled run's |
| Calls | Calls into the device layer that launch: `meter.patch` counts them, BLAS, solver and kernel libraries alike. One call may launch several kernels |
| Kernels | Kernels the profiler saw |
| Syncs | The scopes' own count, which the tree logs already |
| Gflop | From the shapes of every gemm, gemv, symm, syrk and syr2k. **Not counted:** the integral kernels, the RDM gathers, the eigensolver, the triangular solves' own small blocks |
| GFLOP/s, of `Dgemm` | Gflop over the seconds a kernel runs, against the best `Dgemm` measured in the session, named above each table |
| Copied | Bytes up, down and across the card, by `meter.patch` |

**The classes are the issue's definitions.** `idle`: the card is used under
50 % of the row. `memory-bound`: it is used, at under 25 % of `Dgemm`.
`saturated`: the rest. Three limits on reading them:

- **"Saturated" is a low bar.** A row at 30 % of `Dgemm` passes it, and the
  largest lever below is inside rows that do.
- **"Memory-bound" means few counted flops**, not a measured memory limit. A
  row of integral kernels is in it by construction.
- **A scope's rate is not a row's.** Work is enqueued in one scope and may
  run while the host waits in the next, so `walk forward` and `block fetch`
  read as memory-bound while products enqueued before them run. The ledger's
  rows enclose both. Read a class off the first table of each pair; the
  second says where inside a row the host is.

**Where this departs from the issue.** Its classes are over the sampled
utilisation; here class and rate use the profile's share of seconds with a
kernel running, and the gauge stands beside it. The 3080's gauge changes
about once a second whatever the sampling rate, and it counts a copy as use:
over the L-RSB walks backwards it reads 95 % where a kernel runs for 81 %.
By the gauge every row over 5 % has the same class.

**What the instruments cost,** decapentaene on the 3080, `execute`:

| Run | s |
|---|---:|
| No patch, two runs | 27.71, 27.93 |
| `meter.patch` and the sampler, three runs | 27.91, 28.13, 28.03 |
| The same under `nsys`, box idle | 28.16 |
| The same under `nsys`, load average 18 | 33.15 |

So about 0.2 s, 0.7 %, inside the spread of two runs. The L-RSB step took
729.4 s metered and 733.9 s profiled on the 3080, against #7131's 733.8 s
with neither, at the same counts. On the gfx1200 `rocprofv3` cost it more:
873.3 s against 850.4 s.

**Two caveats on the gfx1200's numbers:**

- Decapentaene's `Dgemm` there was measured after its runs, not in their
  hold: the first measurement lacked `ROCBLAS_USE_HIPBLASLT=0`, which the tree
  sets for itself, so it timed other kernels than the step runs. It moved the
  best rate from 414 to 419 GFLOP/s and no class.
- One of four L-RSB runs spent 44.6 s in the CASSCF's K products, where the
  other three spent 8.5 s at the same 6688 calls. The table is a later run
  without it. The cause was not looked for.

## The rows

<!-- ledger.py: decapentaene cuda -->

### Decapentaene SA2-CAS(10,10), RTX 3080

`Dgemm`, GFLOP/s: NN 512 366, NN 1024 374, NN 2048 387, NN 4096 451, TN 512 419, TN 1024 429, TN 2048 445, TN 4096 452. Rows are held to 452. Copies, GB/s: device 686, up 13.5, down 13.2. The sampler read 20 times a second, and the gauge changed 0.8 times a second.

| Row | s | Share | Gauge | Kernels run | Calls | Kernels | Syncs | Gflop | GFLOP/s | of `Dgemm` | Copied, GB | Class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| The class walks backwards | 7.16 | 25.6 % | 95 % | 95 % | 8668 | 20503 | 366 | 1436 | 211 | 47 % | 2.2 | saturated |
| The derivative pass, an adjoint each | 3.43 | 12.2 % | 99 % | 90 % | 1677 | 1662 | 727 | 573 | 185 | 41 % | 3.9 | saturated |
| The RDM adjoints: `rdm3_adjoint` | 3.17 | 11.3 % | 100 % | 100 % | 534 | 570 | 3 | 1171 | 369 | 82 % | 0.0 | saturated |
| The Lagrangian's Z-vector | 2.57 | 9.2 % | 96 % | 94 % | 16934 | 23004 | 1925 | 390 | 161 | 36 % | 0.2 | saturated |
| The CASSCF | 2.54 | 9.1 % | 95 % | 93 % | 20198 | 29702 | 2909 | 368 | 157 | 35 % | 0.7 | saturated |
| The state's orbital source, z^c and Φ, right-hand side | 1.62 | 5.8 % | 97 % | 85 % | 2888 | 3222 | 586 | 312 | 227 | 50 % | 2.4 | saturated |
| h_PQ's Z-vector | 1.35 | 4.8 % | 98 % | 94 % | 9160 | 12434 | 1009 | 207 | 163 | 36 % | 0.1 |  |
| E[W]'s walk forward | 1.19 | 4.3 % | 69 % | 82 % | 1150 | 5334 | 104 | 228 | 232 | 51 % | 0.8 |  |
| h_PQ's orbital source, z^c and Φ, right-hand side | 0.97 | 3.5 % | 96 % | 86 % | 1942 | 2229 | 559 | 183 | 218 | 48 % | 1.2 |  |
| The SCF and B's build (overlap to scf, seven steps) | 0.89 | 3.2 % | 99 % | 83 % | 837 | 2002 | 321 | 92 | 125 | 28 % | 0.1 |  |
| Each root's `rdm3` | 0.59 | 2.1 % | 97 % | 100 % | 1070 | 1070 | 1 | 194 | 330 | 73 % | 0.0 |  |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 0.56 | 2.0 % | 97 % | 100 % | 180 | 306 | 2 | 193 | 345 | 76 % | 0.0 |  |
| D^PT2's second forward walk of the diagonal pairs' kets | 0.51 | 1.8 % | 100 % | 87 % | 610 | 2776 | 43 | 42 | 95 | 21 % | 0.2 |  |
| H̃'s point: h, B over every pair, F, the Hessian | 0.41 | 1.5 % | 95 % | 81 % | 1009 | 1133 | 603 | 68 | 203 | 45 % | 0.5 |  |
| The builders backwards | 0.24 | 0.8 % | 98 % | 14 % | 402 | 414 | 30 | 3 | 103 | 23 % | 1.2 |  |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 0.17 | 0.6 % | 99 % | 100 % | 48 | 60 | 17 | 5 | 30 | 7 % | 0.0 |  |
| The derivative passes' prelude: J/K at the point | 0.16 | 0.6 % | 99 % | 94 % | 502 | 623 | 264 | 28 | 182 | 40 % | 0.1 |  |
| The one-electron gradient, host | 0.15 | 0.5 % | 0 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 0.0 |  |
| The pair's `trans_rdm3` | 0.12 | 0.4 % | 97 % | 100 % | 534 | 534 | 1 | 32 | 259 | 57 % | 0.0 |  |
| The forward builders: the shared arrays, the rest | 0.07 | 0.2 % | 97 % | 9 % | 210 | 349 | 10 | 1 | 90 | 20 % | 0.4 |  |
| rest: lagrangian | 0.04 | 0.1 % | 100 % | 0 % | 0 | 0 | 17 | 0 | 0 | 0 % | 0.0 |  |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 0.03 | 0.1 % | 97 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 0.4 |  |
| The host sum: `nac`'s one-electron terms | 0.03 | 0.1 % | 0 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 0.0 |  |
| The host sum: `gradient`'s metric terms | 0.03 | 0.1 % | 0 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 0.0 |  |
| rest: E[W] backwards | 0.03 | 0.1 % | 92 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 0.0 |  |

The rows sum to 28.053 s of the steps' 28.053 s, `execute` 28.030 s; the rest rows, the ledger's line, are 0.099 s against 1.0 s: pass

Counts: 3 CASSCF macro iterations, 9 orbital Hessian products, 150 J/K passes, 544 sigmas in the CASSCF's CI-response solves and 1499 in the Z-vectors', 6, 7, 7 Z-vector products (state 0, state 1, h_PQ), 68553 calls, 9497 syncs. Load average at the start 3.9.

The scopes over 2 % of the step:

| Row | s | Share | Gauge | Kernels run | Calls | Kernels | Syncs | Gflop | GFLOP/s | of `Dgemm` | Copied, GB | Class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| nevpt2_response › builders backwards › own rdms backwards | 3.17 | 11.3 % | 100 % | 100 % | 534 | 570 | 3 | 1171 | 369 | 82 % | 0.0 | saturated |
| nevpt2_response › srsi backwards | 2.62 | 9.4 % | 95 % | 100 % | 696 | 990 | 48 | 377 | 144 | 32 % | 0.4 | saturated |
| nevpt2_response › Z-vector | 1.78 | 6.4 % | 96 % | 93 % | 16458 | 22460 | 1347 | 224 | 136 | 30 % | 0.2 | saturated |
| df › rdms | 1.09 | 3.9 % | 100 % | 100 % | 140 | 188 | 41 | 21 | 19 | 4 % | 0.0 | memory-bound |
| nevpt2_response › si backwards | 1.06 | 3.8 % | 93 % | 99 % | 1816 | 4766 | 58 | 216 | 205 | 45 % | 0.2 | saturated |
| nevpt2_response › sr backwards | 1.04 | 3.7 % | 93 % | 98 % | 1184 | 4140 | 58 | 227 | 221 | 49 % | 0.2 | saturated |
| nevpt2_response › h_PQ lagrangian › Z-vector | 0.93 | 3.3 % | 98 % | 93 % | 8908 | 12146 | 703 | 119 | 137 | 30 % | 0.1 | saturated |
| casscf › step | 0.85 | 3.0 % | 95 % | 90 % | 9263 | 12462 | 751 | 123 | 160 | 36 % | 0.3 | saturated |
| nevpt2_response › sijrs backwards | 0.80 | 2.9 % | 98 % | 100 % | 50 | 799 | 10 | 190 | 238 | 53 % | 0.0 | saturated |
| nevpt2_response › walk forward | 0.70 | 2.5 % | 65 % | 71 % | 940 | 976 | 34 | 19 | 38 | 8 % | 0.6 | memory-bound |
| nevpt2_response › builders forward › own rdms | 0.59 | 2.1 % | 97 % | 100 % | 1070 | 1070 | 1 | 194 | 330 | 73 % | 0.0 | saturated |
| nevpt2_response › hand-off | 0.57 | 2.0 % | 97 % | 100 % | 180 | 306 | 8 | 193 | 338 | 75 % | 0.0 | saturated |
| df › fit › product | 0.57 | 2.0 % | 98 % | 100 % | 12 | 12 | 6 | 229 | 403 | 89 % | 0.0 | saturated |

<!-- end: decapentaene cuda -->

<!-- ledger.py: decapentaene hip -->

### Decapentaene SA2-CAS(10,10), gfx1200

`Dgemm`, GFLOP/s: NN 512 213, NN 1024 236, NN 2048 316, NN 4096 400, TN 512 372, TN 1024 397, TN 2048 402, TN 4096 419. Rows are held to 419. Copies, GB/s: device 291, up 14.5, down 13.3. The sampler read 20 times a second, and the gauge changed 8.0 times a second.

| Row | s | Share | Gauge | Kernels run | Calls | Kernels | Syncs | Gflop | GFLOP/s | of `Dgemm` | Copied, GB | Class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| The class walks backwards | 12.08 | 32.2 % | 98 % | 89 % | 8668 | 227652 | 366 | 1436 | 133 | 32 % | 2.2 | saturated |
| The derivative pass, an adjoint each | 4.15 | 11.1 % | 96 % | 94 % | 1547 | 3156 | 682 | 573 | 147 | 35 % | 3.1 | saturated |
| The RDM adjoints: `rdm3_adjoint` | 3.72 | 9.9 % | 100 % | 100 % | 534 | 588 | 3 | 1171 | 315 | 75 % | 0.0 | saturated |
| The CASSCF | 3.56 | 9.5 % | 98 % | 89 % | 20198 | 37089 | 2909 | 368 | 117 | 28 % | 0.7 | saturated |
| The Lagrangian's Z-vector | 2.81 | 7.5 % | 98 % | 91 % | 16951 | 26874 | 1927 | 390 | 153 | 37 % | 0.2 | saturated |
| The state's orbital source, z^c and Φ, right-hand side | 1.70 | 4.5 % | 99 % | 96 % | 2894 | 4694 | 572 | 312 | 190 | 45 % | 0.8 |  |
| E[W]'s walk forward | 1.59 | 4.2 % | 88 % | 73 % | 1150 | 62148 | 104 | 228 | 197 | 47 % | 0.8 |  |
| h_PQ's Z-vector | 1.49 | 4.0 % | 97 % | 91 % | 9160 | 14468 | 1009 | 207 | 152 | 36 % | 0.1 |  |
| The SCF and B's build (overlap to scf, seven steps) | 1.37 | 3.6 % | 78 % | 56 % | 837 | 20833 | 321 | 92 | 121 | 29 % | 0.1 |  |
| h_PQ's orbital source, z^c and Φ, right-hand side | 1.08 | 2.9 % | 99 % | 95 % | 1945 | 3022 | 552 | 183 | 178 | 43 % | 0.5 |  |
| D^PT2's second forward walk of the diagonal pairs' kets | 0.92 | 2.5 % | 94 % | 71 % | 610 | 59669 | 43 | 42 | 64 | 15 % | 0.2 |  |
| H̃'s point: h, B over every pair, F, the Hessian | 0.77 | 2.1 % | 93 % | 87 % | 1009 | 1891 | 603 | 68 | 102 | 24 % | 0.5 |  |
| Each root's `rdm3` | 0.63 | 1.7 % | 100 % | 99 % | 1070 | 1076 | 1 | 194 | 309 | 74 % | 0.0 |  |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 0.61 | 1.6 % | 99 % | 100 % | 180 | 324 | 2 | 193 | 316 | 75 % | 0.0 |  |
| The derivative passes' prelude: J/K at the point | 0.26 | 0.7 % | 99 % | 93 % | 502 | 751 | 264 | 28 | 115 | 27 % | 0.1 |  |
| The one-electron gradient, host | 0.17 | 0.5 % | 17 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 0.0 |  |
| The pair's `trans_rdm3` | 0.17 | 0.4 % | 98 % | 99 % | 534 | 539 | 1 | 32 | 196 | 47 % | 0.0 |  |
| The forward builders: the shared arrays, the rest | 0.15 | 0.4 % | 100 % | 60 % | 210 | 377 | 10 | 1 | 6 | 2 % | 0.4 |  |
| The builders backwards | 0.14 | 0.4 % | 100 % | 81 % | 426 | 712 | 18 | 3 | 29 | 7 % | 0.1 |  |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 0.10 | 0.3 % | 100 % | 93 % | 48 | 157 | 17 | 5 | 56 | 13 % | 0.0 |  |
| The host sum: `nac`'s one-electron terms | 0.03 | 0.1 % | 4 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 0.0 |  |
| rest: lagrangian | 0.03 | 0.1 % | 100 % | 0 % | 0 | 1 | 17 | 0 | 0 | 0 % | 0.0 |  |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 0.03 | 0.1 % | 97 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 0.4 |  |
| The host sum: `gradient`'s metric terms | 0.02 | 0.1 % | 6 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 0.0 |  |

The rows sum to 37.600 s of the steps' 37.600 s, `execute` 37.550 s; the rest rows, the ledger's line, are 0.063 s against 1.0 s: pass

Counts: 3 CASSCF macro iterations, 9 orbital Hessian products, 150 J/K passes, 544 sigmas in the CASSCF's CI-response solves and 1500 in the Z-vectors', 6, 7, 7 Z-vector products (state 0, state 1, h_PQ), 68473 calls, 9421 syncs. Load average at the start 3.4.

The scopes over 2 % of the step:

| Row | s | Share | Gauge | Kernels run | Calls | Kernels | Syncs | Gflop | GFLOP/s | of `Dgemm` | Copied, GB | Class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| nevpt2_response › srsi backwards | 5.22 | 13.9 % | 99 % | 97 % | 696 | 35215 | 48 | 377 | 74 | 18 % | 0.4 | memory-bound |
| nevpt2_response › builders backwards › own rdms backwards | 3.72 | 9.9 % | 100 % | 100 % | 534 | 588 | 3 | 1171 | 315 | 75 % | 0.0 | saturated |
| nevpt2_response › Z-vector | 1.99 | 5.3 % | 97 % | 89 % | 16475 | 26147 | 1349 | 224 | 126 | 30 % | 0.2 | saturated |
| nevpt2_response › si backwards | 1.93 | 5.1 % | 96 % | 84 % | 1816 | 85289 | 58 | 216 | 134 | 32 % | 0.2 | saturated |
| nevpt2_response › sr backwards | 1.74 | 4.6 % | 100 % | 82 % | 1184 | 83816 | 58 | 227 | 160 | 38 % | 0.2 | saturated |
| nevpt2_response › sijrs backwards | 1.26 | 3.4 % | 100 % | 99 % | 50 | 1008 | 10 | 190 | 153 | 36 % | 0.0 | saturated |
| df › pass two › launches | 1.21 | 3.2 % | 93 % | 94 % | 273 | 34 | 180 | 0 | 0 | 0 % | 0.2 | memory-bound |
| nevpt2_response › h_PQ lagrangian › Z-vector | 1.06 | 2.8 % | 97 % | 89 % | 8908 | 14083 | 703 | 119 | 126 | 30 % | 0.1 | saturated |
| df › rdms | 1.03 | 2.8 % | 99 % | 99 % | 140 | 1723 | 41 | 21 | 20 | 5 % | 0.0 | memory-bound |
| casscf › step | 0.94 | 2.5 % | 98 % | 86 % | 9263 | 14222 | 751 | 123 | 151 | 36 % | 0.3 | saturated |
| nevpt2_response › walk forward › solve | 0.87 | 2.3 % | 98 % | 75 % | 172 | 61654 | 70 | 32 | 49 | 12 % | 0.1 | memory-bound |
| nevpt2_response › D^PT2 › walk forward › solve | 0.85 | 2.3 % | 94 % | 76 % | 98 | 59533 | 30 | 32 | 49 | 12 % | 0.1 | memory-bound |

<!-- end: decapentaene hip -->

<!-- ledger.py: lrsb-cas10 hip -->

### The L-RSB geometry at SA2-CAS(10,10), gfx1200

`Dgemm`, GFLOP/s: NN 512 215, NN 1024 237, NN 2048 318, NN 4096 401, TN 512 374, TN 1024 398, TN 2048 404, TN 4096 420. Rows are held to 420. Copies, GB/s: device 295, up 14.5, down 13.3. The sampler read 20 times a second, and the gauge changed 3.3 times a second.

| Row | s | Share | Gauge | Kernels run | Calls | Kernels | Syncs | Gflop | GFLOP/s | of `Dgemm` | Copied, GB | Class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| The class walks backwards | 364.97 | 42.9 % | 99 % | 97 % | 24852 | 1144618 | 722 | 77882 | 220 | 52 % | 367.3 | saturated |
| The derivative pass, an adjoint each | 110.27 | 13.0 % | 92 % | 86 % | 28961 | 29705 | 4301 | 26993 | 284 | 68 % | 77.6 | saturated |
| The CASSCF | 89.29 | 10.5 % | 99 % | 97 % | 77508 | 163088 | 51303 | 13021 | 151 | 36 % | 4.7 | saturated |
| The state's orbital source, z^c and Φ, right-hand side | 69.12 | 8.1 % | 96 % | 90 % | 64654 | 99488 | 9866 | 13812 | 221 | 53 % | 41.7 | saturated |
| E[W]'s walk forward | 51.51 | 6.1 % | 94 % | 92 % | 2164 | 63820 | 118 | 19029 | 400 | 95 % | 74.4 | saturated |
| h_PQ's orbital source, z^c and Φ, right-hand side | 39.05 | 4.6 % | 96 % | 90 % | 37192 | 57198 | 9526 | 7659 | 217 | 52 % | 21.3 |  |
| The Lagrangian's Z-vector | 36.95 | 4.3 % | 98 % | 97 % | 29016 | 42265 | 8246 | 10641 | 296 | 71 % | 0.5 |  |
| H̃'s point: h, B over every pair, F, the Hessian | 23.73 | 2.8 % | 97 % | 91 % | 13771 | 28462 | 13189 | 2647 | 122 | 29 % | 7.0 |  |
| h_PQ's Z-vector | 23.08 | 2.7 % | 99 % | 97 % | 18315 | 26652 | 5145 | 6650 | 296 | 71 % | 0.3 |  |
| The SCF and B's build (overlap to scf, seven steps) | 20.11 | 2.4 % | 98 % | 94 % | 7206 | 101050 | 2761 | 5806 | 308 | 73 % | 0.9 |  |
| The builders backwards | 5.20 | 0.6 % | 67 % | 31 % | 1797 | 16531 | 114 | 125 | 78 | 18 % | 22.2 |  |
| The derivative passes' prelude: J/K at the point | 4.30 | 0.5 % | 100 % | 95 % | 4869 | 7507 | 4591 | 753 | 184 | 44 % | 0.5 |  |
| The RDM adjoints: `rdm3_adjoint` | 3.79 | 0.4 % | 97 % | 100 % | 534 | 588 | 3 | 1171 | 309 | 74 % | 0.0 |  |
| The forward builders: the shared arrays, the rest | 2.35 | 0.3 % | 82 % | 52 % | 547 | 1074 | 51 | 21 | 17 | 4 % | 7.7 |  |
| The one-electron gradient, host | 1.92 | 0.2 % | 2 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 0.0 |  |
| D^PT2's second forward walk of the diagonal pairs' kets | 1.35 | 0.2 % | 86 % | 70 % | 620 | 59690 | 43 | 128 | 136 | 32 % | 1.8 |  |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 0.74 | 0.1 % | 100 % | 99 % | 148 | 378 | 117 | 196 | 269 | 64 % | 0.0 |  |
| Each root's `rdm3` | 0.63 | 0.1 % | 100 % | 99 % | 1070 | 1076 | 1 | 194 | 310 | 74 % | 0.0 |  |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 0.61 | 0.1 % | 98 % | 99 % | 180 | 324 | 2 | 193 | 317 | 76 % | 0.0 |  |
| E[W] backwards' zero of its outputs: h̄, ȳ, the bars and Λ's host rows | 0.52 | 0.1 % | 40 % | 2 % | 0 | 7 | 0 | 0 | 0 | 0 % | 0.0 |  |
| rest: lagrangian | 0.43 | 0.1 % | 4 % | 0 % | 0 | 4 | 17 | 0 | 0 | 0 % | 0.0 |  |
| The host sum: `nac`'s one-electron terms | 0.22 | 0.0 % | 22 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 0.0 |  |
| The pair's `trans_rdm3` | 0.17 | 0.0 % | 100 % | 99 % | 534 | 539 | 1 | 32 | 196 | 47 % | 0.0 |  |
| The host sum: `gradient`'s metric terms | 0.13 | 0.0 % | 14 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 0.0 |  |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 0.11 | 0.0 % | 57 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 1.6 |  |
| densities | 0.00 | 0.0 % | 2 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 0.0 |  |

The rows sum to 850.583 s of the steps' 850.583 s, `execute` 850.386 s; the rest rows, the ledger's line, are 0.542 s against 1.0 s: pass

Counts: 4 CASSCF macro iterations, 20 orbital Hessian products, 295 J/K passes, 1186 sigmas in the CASSCF's CI-response solves and 2192 in the Z-vectors', 10, 10, 13 Z-vector products (state 0, state 1, h_PQ), 313938 calls, 110117 syncs. Load average at the start 2.9.

The scopes over 2 % of the step:

| Row | s | Share | Gauge | Kernels run | Calls | Kernels | Syncs | Gflop | GFLOP/s | of `Dgemm` | Copied, GB | Class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| nevpt2_response › srsi backwards | 181.05 | 21.3 % | 100 % | 98 % | 7796 | 784461 | 268 | 20527 | 116 | 28 % | 7.9 | saturated |
| nevpt2_response › sijrs backwards | 138.05 | 16.2 % | 100 % | 100 % | 2992 | 53280 | 10 | 29835 | 217 | 52 % | 0.3 | saturated |
| nevpt2_response › walk forward | 50.61 | 6.0 % | 95 % | 93 % | 1440 | 2138 | 48 | 78 | 2 | 0 % | 10.1 | memory-bound |
| casscf › step › contract › half-transform | 38.80 | 4.6 % | 100 % | 99 % | 6688 | 6688 | 6688 | 3221 | 84 | 20 % | 0.0 | memory-bound |
| nevpt2_response › orbital source › D, Λ back-transformed against B › waits | 29.61 | 3.5 % | 96 % | 99 % | 0 | 65091 | 152 | 0 | 0 | 0 % | 0.0 | memory-bound |
| df › fit › product | 28.83 | 3.4 % | 91 % | 100 % | 204 | 204 | 204 | 11201 | 389 | 93 % | 0.0 | saturated |
| df › fit › trsm | 24.46 | 2.9 % | 98 % | 99 % | 22032 | 22032 | 204 | 7283 | 300 | 71 % | 0.0 | saturated |
| nevpt2_response › sijr backwards | 22.70 | 2.7 % | 88 % | 83 % | 1042 | 114591 | 132 | 2101 | 111 | 27 % | 7.6 | saturated |
| nevpt2_response › z^c adjoint › Λ^Φ down | 19.38 | 2.3 % | 94 % | 96 % | 0 | 3164 | 88 | 0 | 0 | 0 % | 9.7 | memory-bound |

<!-- end: lrsb-cas10 hip -->

<!-- ledger.py: lrsb-cas10 cuda -->

### The L-RSB geometry at SA2-CAS(10,10), RTX 3080

`Dgemm`, GFLOP/s: NN 512 368, NN 1024 375, NN 2048 388, NN 4096 450, TN 512 420, TN 1024 427, TN 2048 442, TN 4096 450. Rows are held to 450. Copies, GB/s: device 687, up 13.5, down 13.2. The sampler read 20 times a second, and the gauge changed 0.6 times a second.

| Row | s | Share | Gauge | Kernels run | Calls | Kernels | Syncs | Gflop | GFLOP/s | of `Dgemm` | Copied, GB | Class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| The class walks backwards | 336.95 | 46.2 % | 95 % | 81 % | 22207 | 80303 | 8311 | 77882 | 284 | 63 % | 593.2 | saturated |
| The derivative pass, an adjoint each | 94.17 | 12.9 % | 93 % | 85 % | 28961 | 28097 | 4262 | 26993 | 336 | 75 % | 75.1 | saturated |
| The state's orbital source, z^c and Φ, right-hand side | 54.72 | 7.5 % | 94 % | 88 % | 64654 | 70278 | 9922 | 13812 | 288 | 64 % | 46.6 | saturated |
| E[W]'s walk forward | 54.08 | 7.4 % | 95 % | 84 % | 2164 | 6572 | 650 | 19029 | 417 | 93 % | 74.4 | saturated |
| The CASSCF | 50.32 | 6.9 % | 98 % | 97 % | 77508 | 100516 | 51303 | 13021 | 267 | 59 % | 4.7 | saturated |
| The Lagrangian's Z-vector | 35.30 | 4.8 % | 96 % | 98 % | 29016 | 38430 | 8246 | 10641 | 307 | 68 % | 0.5 |  |
| h_PQ's orbital source, z^c and Φ, right-hand side | 30.37 | 4.2 % | 95 % | 88 % | 37192 | 42207 | 9554 | 7659 | 286 | 64 % | 23.8 |  |
| h_PQ's Z-vector | 22.07 | 3.0 % | 99 % | 98 % | 18315 | 24297 | 5145 | 6650 | 307 | 68 % | 0.3 |  |
| The SCF and B's build (overlap to scf, seven steps) | 19.98 | 2.7 % | 100 % | 98 % | 7206 | 7736 | 2761 | 5806 | 296 | 66 % | 0.9 |  |
| H̃'s point: h, B over every pair, F, the Hessian | 12.33 | 1.7 % | 92 % | 89 % | 13771 | 15968 | 13189 | 2647 | 241 | 54 % | 7.0 |  |
| The builders backwards | 4.76 | 0.7 % | 72 % | 14 % | 1728 | 1997 | 186 | 125 | 190 | 42 % | 23.1 |  |
| The RDM adjoints: `rdm3_adjoint` | 3.31 | 0.5 % | 77 % | 100 % | 534 | 364 | 3 | 1171 | 354 | 79 % | 0.0 |  |
| The derivative passes' prelude: J/K at the point | 3.07 | 0.4 % | 99 % | 97 % | 4869 | 7074 | 4591 | 753 | 252 | 56 % | 0.5 |  |
| The one-electron gradient, host | 2.24 | 0.3 % | 0 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 0.0 |  |
| The forward builders: the shared arrays, the rest | 1.25 | 0.2 % | 72 % | 11 % | 547 | 734 | 51 | 21 | 160 | 36 % | 7.7 |  |
| D^PT2's second forward walk of the diagonal pairs' kets | 1.03 | 0.1 % | 61 % | 69 % | 620 | 2790 | 55 | 128 | 179 | 40 % | 1.8 |  |
| The d^CAS + d^PT2 combination: its right-hand side, solved in h_PQ's Z-vector (#4843) | 0.86 | 0.1 % | 96 % | 100 % | 148 | 168 | 117 | 196 | 228 | 51 % | 0.0 |  |
| Each root's `rdm3` | 0.60 | 0.1 % | 100 % | 100 % | 1070 | 1079 | 1 | 194 | 327 | 73 % | 0.0 |  |
| E[W] backwards' zero of its outputs: h̄, ȳ, the bars and Λ's host rows | 0.59 | 0.1 % | 43 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 0.0 |  |
| The RDM adjoints: `trans_rdm3_adjoint`'s hand-off | 0.59 | 0.1 % | 86 % | 100 % | 180 | 164 | 2 | 193 | 328 | 73 % | 0.0 |  |
| rest: lagrangian | 0.42 | 0.1 % | 60 % | 0 % | 0 | 16 | 17 | 0 | 0 | 0 % | 0.0 |  |
| The host sum: `nac`'s one-electron terms | 0.23 | 0.0 % | 0 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 0.0 |  |
| The host sum: `gradient`'s metric terms | 0.13 | 0.0 % | 0 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 0.0 |  |
| The pair's `trans_rdm3` | 0.12 | 0.0 % | 100 % | 100 % | 534 | 536 | 1 | 32 | 263 | 58 % | 0.0 |  |
| rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ) | 0.00 | 0.0 % | 99 % | 5 % | 0 | 2 | 0 | 0 | 0 | 0 % | 0.0 |  |
| densities | 0.00 | 0.0 % | 0 % | 0 % | 0 | 0 | 0 | 0 | 0 | 0 % | 0.0 |  |

The rows sum to 729.498 s of the steps' 729.498 s, `execute` 729.351 s; the rest rows, the ledger's line, are 0.429 s against 1.0 s: pass

Counts: 4 CASSCF macro iterations, 20 orbital Hessian products, 295 J/K passes, 1186 sigmas in the CASSCF's CI-response solves and 2192 in the Z-vectors', 10, 10, 13 Z-vector products (state 0, state 1, h_PQ), 311224 calls, 118367 syncs. Load average at the start 1.0.

The scopes over 2 % of the step:

| Row | s | Share | Gauge | Kernels run | Calls | Kernels | Syncs | Gflop | GFLOP/s | of `Dgemm` | Copied, GB | Class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| nevpt2_response › srsi backwards › block fetch | 77.06 | 10.6 % | 95 % | 89 % | 0 | 1875 | 1536 | 0 | 0 | 0 % | 112.9 | memory-bound |
| nevpt2_response › sijrs backwards › bars drain | 51.74 | 7.1 % | 95 % | 69 % | 233 | 12834 | 1503 | 0 | 0 | 0 % | 113.3 | memory-bound |
| nevpt2_response › srsi backwards › bars drain | 51.48 | 7.1 % | 95 % | 72 % | 300 | 1437 | 1497 | 0 | 0 | 0 % | 101.7 | memory-bound |
| nevpt2_response › walk forward › slab › block fetch | 48.07 | 6.6 % | 97 % | 90 % | 0 | 1302 | 532 | 0 | 0 | 0 % | 64.2 | memory-bound |
| nevpt2_response › sijrs backwards › slab › block fetch | 47.54 | 6.5 % | 95 % | 89 % | 0 | 1628 | 908 | 0 | 0 | 0 % | 69.7 | memory-bound |
| nevpt2_response › sijrs backwards › block fetch | 43.85 | 6.0 % | 95 % | 87 % | 0 | 258 | 828 | 0 | 0 | 0 % | 68.2 | memory-bound |
| df › fit › product | 26.37 | 3.6 % | 95 % | 100 % | 204 | 0 | 204 | 11201 | 425 | 95 % | 0.0 | saturated |
| nevpt2_response › srsi backwards › slab › block fetch | 23.70 | 3.3 % | 96 % | 75 % | 0 | 1727 | 960 | 0 | 0 | 0 % | 78.4 | memory-bound |
| nevpt2_response › orbital source › D, Λ back-transformed against B › waits | 23.52 | 3.2 % | 95 % | 99 % | 0 | 161 | 176 | 0 | 0 | 0 % | 0.0 | memory-bound |
| df › fit › trsm | 20.09 | 2.8 % | 95 % | 100 % | 22032 | 20467 | 204 | 7283 | 363 | 81 % | 0.0 | saturated |
| nevpt2_response › z^c adjoint › Λ^Φ down | 18.30 | 2.5 % | 92 % | 95 % | 0 | 0 | 88 | 0 | 0 | 0 % | 11.3 | memory-bound |

<!-- end: lrsb-cas10 cuda -->

## Built more than once

Counted from the scopes and the shapes of the metered runs.

| Object | Builds a step | What the repeat costs |
|---|---|---|
| The classes' slabs | Three times: once forward, and once in each of the two walks backwards. `nevpt2_response` walks state K and h_PQ together (two seeds), then the other state alone | L-RSB: 22,936 Gflop over the two walks, so 11,468 Gflop for the second. At the forward walk's own rate, 27.5 s on the 3080 (3.8 %) and 28.7 s on the gfx1200 (3.4 %). Decapentaene: 129 Gflop, about 2 % |
| B's rows for those slabs, on the 3080 | Once a walk | 154 GB over the two walks, so 77 GB and 5.7 s of bus for the second |
| The slabs the diagonal pairs' kets need | Once more, in D^PT2's second forward walk | 84 Gflop on L-RSB; the whole row is 1.0 s (0.1 %) on the 3080. Decapentaene: 0.51 s (1.8 %) |
| Each root's dm3, the pair's transition dm3 | Once | Nothing |
| `rdm3_adjoint` | Three times, once a seed | Not a repeat: three different bars. Its product with the shared vectors is already 75 to 82 % of `Dgemm` on decapentaene |

The even split between the two walks is assumed: both loop over the same
slabs, and the counters do not separate them.

## The levers

### One product instead of a batch

`fb_mcscf::nevpt2::integrals`' `reverse` forms X̄ += C̄ Y and Ȳ += C̄ᵀ X as
strided-batched gemms that share one factor (its stride is 0). C̄ is
contiguous, and so are the target's rows in a block's bar or a streamed slot,
so the batch is one gemm of `n · batch` columns. Into the whole Λ, whose rows
lie apart, it would need a scratch and an add.

`shapes.py` times both forms in one process at the step's own shapes, the
outputs equal within 6e-15 of the largest element (the `syrk`'s below within
2e-14). GFLOP/s:

| m, n, k, batch | 3080, batched | one gemm | gfx1200, batched | one gemm |
|---|---:|---:|---:|---:|
| 2578, 10, 1584, 432 | 140 | 449 | 134 | 432 |
| 2578, 10, 3168, 88 | 135 | 436 | 131 | 418 |
| 976, 10, 2385, 140 | 130 | 422 | 126 | 404 |
| 976, 31, 1590, 79 | 396 | 419 | 402 | 419 |
| 2578, 88, 4320, 18 | 403 | 431 | 391 | 427 |
| 2578, 432, 864, 7 | 411 | 438 | 407 | 428 |

The loss is at n = 10, the active space's own width. The transposed form Ȳ
takes has the same rates. The step shows it too: the first shape's 144 calls
are 144 kernels in Srsi backwards of 266 ms each on both cards, 133 GFLOP/s,
38 s of either L-RSB step.

A CI RDM is a `syrk` (a transition one a `syr2k`) of a 100-wide array tens of
thousands of rows long, and both BLAS run that shape slowly: 32 GFLOP/s on
the 3080 and 20 on the gfx1200 for the `syrk`, 9 and 19 for the `syr2k`. A
whole gemm does twice the flops and still finishes 3.5 to 12 times sooner.
For decapentaene's `df › rdms` on the 3080 the table predicts 1.01 s and the
run has 1.09 s.

The tables below are the calls' flops over the two rates at the nearest
probed shape. Rows under 0.2 % are left out.

<!-- ledger.py: levers decapentaene cuda -->

#### Decapentaene SA2-CAS(10,10), RTX 3080

| Lever | Scope | Calls | Gflop | Now, s | As one gemm, s | Saved, s | of the step |
|---|---|---:|---:|---:|---:|---:|---:|
| a batch sharing its left factor as one gemm | **the step** | 239 | 684 | 3.15 | 1.62 | 1.54 | 5.5 % |
| a batch sharing its left factor as one gemm | nevpt2_response › srsi backwards | 88 | 367 | 1.86 | 0.87 | 0.99 | 3.5 % |
| a batch sharing its left factor as one gemm | nevpt2_response › srs backwards | 12 | 59 | 0.45 | 0.14 | 0.31 | 1.1 % |
| a batch sharing its left factor as one gemm | nevpt2_response › sijr backwards | 28 | 36 | 0.18 | 0.09 | 0.10 | 0.3 % |
| a batch sharing its left factor as one gemm | nevpt2_response › sir backwards | 40 | 23 | 0.15 | 0.05 | 0.09 | 0.3 % |
| the CI RDMs' syrk as a gemm | **the step** | 214 | 81 | 2.98 | 0.71 | 2.26 | 8.1 % |
| the CI RDMs' syrk as a gemm | df › rdms | 32 | 20 | 1.01 | 0.18 | 0.83 | 3.0 % |
| the CI RDMs' syrk as a gemm | nevpt2_response › Z-vector | 76 | 24 | 0.74 | 0.21 | 0.53 | 1.9 % |
| the CI RDMs' syrk as a gemm | nevpt2_response › h_PQ lagrangian › Z-vector | 40 | 13 | 0.39 | 0.11 | 0.28 | 1.0 % |
| the CI RDMs' syrk as a gemm | casscf › step | 28 | 9 | 0.27 | 0.08 | 0.19 | 0.7 % |
| the CI RDMs' syrk as a gemm | nevpt2_response › d^CAS and d^PT2 | 2 | 1 | 0.13 | 0.01 | 0.12 | 0.4 % |
| the CI RDMs' syrk as a gemm | nevpt2_response › right-hand side | 8 | 5 | 0.16 | 0.04 | 0.11 | 0.4 % |
| the CI RDMs' syrk as a gemm | casscf › fock | 6 | 4 | 0.12 | 0.03 | 0.08 | 0.3 % |
| the CI RDMs' syrk as a gemm | nevpt2_response › h_PQ lagrangian › right-hand side | 4 | 3 | 0.08 | 0.02 | 0.06 | 0.2 % |

<!-- end: levers decapentaene cuda -->

<!-- ledger.py: levers decapentaene hip -->

#### Decapentaene SA2-CAS(10,10), gfx1200

| Lever | Scope | Calls | Gflop | Now, s | As one gemm, s | Saved, s | of the step |
|---|---|---:|---:|---:|---:|---:|---:|
| a batch sharing its left factor as one gemm | **the step** | 233 | 684 | 3.24 | 1.66 | 1.58 | 4.2 % |
| a batch sharing its left factor as one gemm | nevpt2_response › srsi backwards | 88 | 367 | 1.91 | 0.90 | 1.02 | 2.7 % |
| a batch sharing its left factor as one gemm | nevpt2_response › srs backwards | 12 | 59 | 0.47 | 0.15 | 0.32 | 0.9 % |
| a batch sharing its left factor as one gemm | nevpt2_response › sijr backwards | 28 | 36 | 0.19 | 0.09 | 0.10 | 0.3 % |
| a batch sharing its left factor as one gemm | nevpt2_response › sir backwards | 40 | 23 | 0.15 | 0.06 | 0.10 | 0.3 % |
| the CI RDMs' syrk as a gemm | **the step** | 214 | 81 | 3.71 | 0.75 | 2.96 | 7.9 % |
| the CI RDMs' syrk as a gemm | df › rdms | 32 | 20 | 1.04 | 0.20 | 0.84 | 2.2 % |
| the CI RDMs' syrk as a gemm | nevpt2_response › Z-vector | 76 | 24 | 1.01 | 0.22 | 0.79 | 2.1 % |
| the CI RDMs' syrk as a gemm | nevpt2_response › h_PQ lagrangian › Z-vector | 40 | 13 | 0.53 | 0.12 | 0.42 | 1.1 % |
| the CI RDMs' syrk as a gemm | casscf › step | 28 | 9 | 0.37 | 0.08 | 0.29 | 0.8 % |
| the CI RDMs' syrk as a gemm | nevpt2_response › right-hand side | 8 | 5 | 0.26 | 0.05 | 0.21 | 0.6 % |
| the CI RDMs' syrk as a gemm | casscf › fock | 6 | 4 | 0.19 | 0.04 | 0.16 | 0.4 % |
| the CI RDMs' syrk as a gemm | nevpt2_response › h_PQ lagrangian › right-hand side | 4 | 3 | 0.13 | 0.02 | 0.10 | 0.3 % |

<!-- end: levers decapentaene hip -->

<!-- ledger.py: levers lrsb-cas10 hip -->

#### The L-RSB geometry at SA2-CAS(10,10), gfx1200

| Lever | Scope | Calls | Gflop | Now, s | As one gemm, s | Saved, s | of the step |
|---|---|---:|---:|---:|---:|---:|---:|
| a batch sharing its left factor as one gemm | **the step** | 5492 | 54061 | 198.68 | 127.38 | 71.30 | 8.4 % |
| a batch sharing its left factor as one gemm | nevpt2_response › srsi backwards | 3360 | 20322 | 101.97 | 48.31 | 53.66 | 6.3 % |
| a batch sharing its left factor as one gemm | nevpt2_response › srs backwards | 32 | 1155 | 8.72 | 2.74 | 5.98 | 0.7 % |
| a batch sharing its left factor as one gemm | nevpt2_response › sijr backwards | 152 | 2070 | 10.53 | 4.89 | 5.64 | 0.7 % |
| a batch sharing its left factor as one gemm | nevpt2_response › sijrs backwards | 1672 | 29806 | 73.48 | 69.77 | 3.71 | 0.4 % |
| a batch sharing its left factor as one gemm | nevpt2_response › sir backwards | 132 | 470 | 2.97 | 1.11 | 1.86 | 0.2 % |
| the CI RDMs' syrk as a gemm | **the step** | 333 | 117 | 5.22 | 1.08 | 4.14 | 0.5 % |

<!-- end: levers lrsb-cas10 hip -->

<!-- ledger.py: levers lrsb-cas10 cuda -->

#### The L-RSB geometry at SA2-CAS(10,10), RTX 3080

| Lever | Scope | Calls | Gflop | Now, s | As one gemm, s | Saved, s | of the step |
|---|---|---:|---:|---:|---:|---:|---:|
| a batch sharing its left factor as one gemm | **the step** | 5492 | 54061 | 194.36 | 125.28 | 69.08 | 9.5 % |
| a batch sharing its left factor as one gemm | nevpt2_response › srsi backwards | 3360 | 20322 | 99.75 | 48.42 | 51.33 | 7.0 % |
| a batch sharing its left factor as one gemm | nevpt2_response › srs backwards | 32 | 1155 | 8.43 | 2.65 | 5.78 | 0.8 % |
| a batch sharing its left factor as one gemm | nevpt2_response › sijr backwards | 152 | 2070 | 10.20 | 4.77 | 5.43 | 0.7 % |
| a batch sharing its left factor as one gemm | nevpt2_response › sijrs backwards | 1672 | 29806 | 72.14 | 67.82 | 4.32 | 0.6 % |
| a batch sharing its left factor as one gemm | nevpt2_response › sir backwards | 132 | 470 | 2.87 | 1.07 | 1.80 | 0.2 % |
| the CI RDMs' syrk as a gemm | **the step** | 333 | 117 | 4.07 | 1.03 | 3.04 | 0.4 % |

<!-- end: levers lrsb-cas10 cuda -->

### Fetches and drains beside the kernels

The 3080's plan holds none of B's rows in the MO basis and 12 of Λ's 88 core
rows, so the walks fetch and drain through two slots each. #7131's page asked
how much of those waits is the bus. From the L-RSB run's profile, seconds:

| Row | Whole | A kernel runs | A copy runs | Neither | Both |
|---|---:|---:|---:|---:|---:|
| The class walks backwards | 340.0 | 276.4 | 43.9 | 19.8 | 0.0 |
| of it, the four longest fetch scopes | 207.2 | 181.1 | 25.8 | 0.2 | 0.0 |
| of it, the drains of Srsi and Sijrs | 104.4 | 73.5 | 15.9 | 15.0 | 0.0 |
| E[W]'s walk forward | 55.1 | 46.4 | 5.6 | 3.1 | 0.0 |
| The whole step | 734.1 | 624.3 | 63.7 | 46.2 | 0.0 |

So most of a fetch's wait is the products queued before it. The bus itself is
44 s of the walks, and the drains add 15 s with neither, where the code has
the host adding the rows onto Λ. Overlapping both with kernels would take off
at most 64 s, 8.7 % of the step. The gfx1200 grants those rows, and its walks'
copies take 1.0 s.

### On the gfx1200 alone

- **The rank-1 half-transform.** 7744 calls of `gemm_batched` at (530, 1,
  530, 118 or 100) run at 12 GFLOP/s, 5.4 ms each, against 169 on the 3080.
  As one gemm they are no faster (13). A `gemv` bound by the card's 295 GB/s
  would take 0.9 ms: about 35 s of the 850 s step, 4.1 %. No `gemv` was timed.
- **A 10 × 10 product summed over 684,288 rows.** Srsi backwards sums M and
  M_Δ (`pc_adjoint.rs`, `gpu.gemm(OP_N, OP_T, mi, mi, ci, …)`) in 720 calls.
  rocBLAS cuts 432 of them into about 1,746 kernels each, 69 ms a call, 30 s
  in all, 3.5 %. The 3080 takes 4.2 ms a call, 3.0 s for all 720. Alone, the
  shape runs at 1.1 to 1.8 GFLOP/s on the gfx1200, where the same flops as a
  10 × 10 matrix times a 10 × 684,288 one run at 112.

### What is not a lever

- **Sync-free chains.** On the 3080 the CASSCF makes 51,303 of the L-RSB
  step's 118,367 syncs, and a kernel runs for 97 % of its seconds. The
  Z-vectors: 98 %. On decapentaene, whose launches are shorter, 93 and 94 %.
- **Two streams.** With a kernel running for 85 % of the 3080's L-RSB step,
  what a second stream could fill is the copies above.
- **The derivative pass.** `saturated` at 75 % of `Dgemm` on the 3080 and 68 %
  on the gfx1200. Its fit is 95 % and 93 %.

## Verdicts

A share is of the L-RSB step unless it says otherwise. "Port" waits on a
prototype: these are computed bounds.

| Row or lever | 3080 | gfx1200 | Verdict |
|---|---:|---:|---|
| Walks backwards: a shared-factor batch as one gemm | 69 s, 9.5 % (decapentaene 1.5 s, 5.5 %) | 71 s, 8.4 % (1.6 s, 4.2 %) | **Port.** The saving is each call's flops over rates measured at the step's shapes, and the outputs agree to rounding |
| Walks backwards: fetches and drains beside kernels | at most 64 s, 8.7 % | about 1 s | **Not settled here.** The ceiling is measured, what a third slot's memory costs is not. A prototype of one fetch and one drain over seeded blocks at the step's tile would settle it |
| Walks backwards: one walk over three seeds | 33 s, 4.6 % | 29 s, 3.4 % | **Not settled here.** A third seed cuts each bar slot from a half to a third, so it drains more often. A plan and one walk at three seeds would settle it |
| CI RDMs: `syrk` and `syr2k` as gemms | 3.0 s, 0.4 % (decapentaene 2.3 s, 8.1 %) | 4.1 s, 0.5 % (3.0 s, 7.9 %) | **Port.** Small at 530 AOs. It grows with the determinants, so CAS(12,12) gains more; that was not measured |
| Rank-1 half-transform as a `gemv` | none, 169 GFLOP/s already | about 35 s, 4.1 % | **Not settled here.** Timing `gemv` at that shape on the gfx1200 would settle it |
| Srsi's 10 × 10 sums over 684,288 rows | at most 3.0 s, 0.4 % | at most 30 s, 3.5 % | **Not settled here.** Timing it as a batch over runs of rows, or as a `gemv` a column, would settle it |
| D^PT2's second forward walk, kept | 1.0 s, 0.1 % | 1.4 s, 0.2 % | **No port** |
| Fewer syncs in the CASSCF and the Z-vectors | at most 3 % of the rows | the same | **No port** |
| Derivative pass, right-hand sides, walk forward | 64 to 93 % of `Dgemm` | 53 to 95 % | **No port** from this page |

By the issue's rule no row qualifies for a prototype: none over 5 % is `idle`
or `memory-bound`. One scope is: Srsi backwards on the gfx1200, 13.9 % of
decapentaene's step at 18 % of `Dgemm`, which the first lever addresses. The
other levers are inside `saturated` rows, and whether they become issues is
the milestone's call.

## Running it

```bash
git apply experimental/step_efficiency/meter.patch \
  experimental/step_redundancy/scopes_5410.patch   # at b76b01451
# build the release binary as step_redundancy/README.md says, then
cd experimental/step_efficiency
python3 efficiency.py run --system lrsb-cas10 --binary <it> --mode meter
python3 efficiency.py run --system lrsb-cas10 --binary <it> --mode trace
nsys export --type sqlite -o trace.sqlite trace.nsys-rep  # in the run's directory
python3 efficiency.py table --system lrsb-cas10           # exits 1 on a failed line
python3 efficiency.py levers --system lrsb-cas10          # after shapes.py
```

`run` takes the card's lock itself and reads the `previous` and `earlier`
that `step_redundancy` left in its `runs/`. `--card hip` is the gfx1200, and
`--source cuda` starts it from the 3080's points. `table` and `levers` take
the last tag of each mode, and write the blocks between the comments above;
the text around them is by hand. `levers` reads what `shapes.py` wrote to
`runs/efficiency/shapes-<card>.json`. Decapentaene's binary had `meter.patch`
alone.

| File | What |
|---|---|
| `efficiency.py` | The runs, the join by timestamp, the tables |
| `sample.py` | One run with the sampler beside it, and the profiler if asked |
| `peak.py` | `Dgemm` at four cubes and the copy rates, in the run's own hold |
| `shapes.py` | A batched gemm or a `syrk` against the gemm it could be |
| `meter.patch` | The counters, `FB_METER`: calls, shapes and bytes by trace scope |
| `efficiency.json` | The rows the tables are written from, and the probed shapes' rates |
