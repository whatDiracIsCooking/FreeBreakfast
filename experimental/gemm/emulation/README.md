# emulation — why fp64 emulation made a run slower (#2225)

`[resources] fp64_emulation_bits` (PR #2223) puts every BLAS handle of a run
into cuBLAS fixed-point fp64 emulation. The earlier probe
(`experimental/mixed_precision_gemm`, `emulated-dgemm`) timed K's product
3.3× faster that way, yet a gly10 DF-RHF SCF iteration went from 2.81 s to
6.66 s. This crate finds where the time goes.

**Answer: the emulated math mode also reaches `Dgemv`.** The J/K pass's two
gemvs (`integrals/gpu/src/df_eri/pass.rs`: γ_Q = 2 M_Q · C, and J's
s += Σ_Q γ_Q B_Q) run as emulated GEMMs, 100 to 170 times slower than the
memory-bound native gemv. J's gemv alone is about 4.1 s of each gly10
iteration. The handle workspace is a second, smaller cost. It is not the
cause, and no call ever fell back to native.

## The probe

`emulation-probe key=value ...` makes one cuBLAS call per process,
native or emulated, under the conditions a run puts it in: a workspace bound
with `cublasSetWorkspace`, a `wwr_malloc` ballast that leaves a set amount
free, a sync after every call, and `beta = 1` into a nonzero C. The handle
is set as `wwr_blas_set_fp64_emulation` sets it: EAGER, FIXED mantissa
control, 53 bits and `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH`. The calls are
the ones the run makes: `Dgemm(N, T)` for K (`Dsyrk` when native),
`DgemmStridedBatched` for the half-transform, and `Dgemv` for γ and J. Each
call gets its own slot for the bit-count pointer, so a fallback (-1) shows
wherever it happens. The doc comment in `src/main.rs` lists the keys and
what the output line holds.

`run.sh [OUT [PARTS]]` runs the three experiments below while holding both
of the card's cross-session locks. `profile.sh BINARY DIR` runs a native and
an emulated gly10 DF-RHF under `nsys`.

```bash
cmake --preset cuda && cmake --build --preset cuda     # from the root
cd experimental/gemm/emulation
cargo build --release          # FB_RUST_BUILD_DIR=<build-cuda> from a worktree
./run.sh results.txt
```

## Measured (2026-12-02, RTX 3080, CUDA 13.0, 53 bits)

n = 734 and n_occ = 155 (gly10, cc-pVDZ). The run's batches are 62 rows on
the 3080 (the trace below), not the 200 the issue estimated. `k9920` is
therefore close to the run's K product. Times are the mean of 10 calls
after a first one.

### 1. The workspace emulation needs

Synced after every call. "Pool" is what cuBLAS took from the stream-ordered
memory pool over the call, beyond the bound workspace. It is all handed
back at the sync, because the tree leaves the pool's release threshold
at 0.

| shape | native | emu, ws none | 128 MiB | 512 MiB | 1 GiB | 2 GiB | 4 GiB | pool taken when short |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K, inner 9,920 | syrk 20.1 / gemm 25.5 ms | 8.6 | 8.5 | **3.8** | 3.8 | 3.8 | 3.8 | 192 MiB |
| K, inner 31,000 | syrk 57.3 / gemm 82.0 | 26.0 | 25.5 | **14.7** | 14.8 | 14.7 | 14.5 | 448 MiB |
| half, 64 blocks | 25.9 | 37.2 | 37.2 | 37.9 | **20.8** | 20.7 | 21.1 | 672 MiB |
| half, 200 blocks | 79.9 | 132.0 | 132.0 | 132.8 | 132.1 | **84.7** | 84.5 | 1,920 MiB |

- **cuBLAS takes all of its scratch from the pool when the workspace is
  short.** It never uses part of a workspace that is too small. Bold marks
  the first size at which the pool stays untouched.
- **The need grows with the shape.** For K it goes from 192 to 448 MiB as
  the inner dimension triples. For the half-transform it is about 9.6 MiB
  a block (672 → 1,920 MiB from 64 to 200 blocks). No fixed size covers
  every batch.
- **A short workspace costs 1.8× (K) and 1.6–1.8× (half-transform)** with
  a sync after every call. The pool's memory is handed back at each sync
  and taken again at the next call.
- **Even with enough workspace, the half-transform barely gains:** 20.8 vs
  25.9 ms at 64 blocks, and it loses at 200 (84.7 vs 79.9).
- Every emulated call reported 53 bits. None fell back to native.

### 2. The run's conditions, from the probe as merged

| shape | probe as merged (ws none, sync at end, beta 0) | ws 128 MiB | 2 GiB free | sync each | beta 1 | all four | all four, threshold max | native, all four |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K, inner 31,000 | 15.9 ms | 16.2 | 16.3 | 26.0 | 15.6 | 25.6 | **15.1** | syrk 56.9 |
| half, 64 blocks | 22.6 | 22.6 | 22.7 | 37.3 | 22.8 | 37.9 | **21.4** | 25.97 |

- Only the sync after every call matters. It costs about 1.65× because the
  pool is handed back at each sync. A release threshold of `UINT64_MAX`
  removes that cost, but leaves the scratch reserved outside the budget.
- The ballast changes nothing at these shapes (448 and 672 MiB fit in
  2 GiB), and `beta = 1` changes nothing either. No call fell back to
  native.
- **K under the run's conditions stays 2.2× faster than native `Dsyrk`.**
  Experiment 2 does not reproduce the slowdown, so the issue's fallback
  (a trace of the real run) came next.

### The trace: gly10 DF-RHF, native and emulated, under `nsys`

Both runs converge in 19 iterations to the same energy (−2144.284111689077).
They take **2.68 s/iter native and 6.61 s/iter emulated** (the PR measured
2.81 and 6.66). The GPU's kernel time doubles, from 65 s to 137.5 s.
`cudaMallocAsync` totals only 1.65 s, so allocation is a minor cost. The
kernels themselves are what is slow.

Grouping the emulated kernels into calls (each call is a run of
`max_scale_pack` kernels and the `imma` kernel after it), and matching the
groups to native calls by their count:

| call (count over the run) | native per call | emulated per call | emulated total |
|---|---:|---:|---:|
| J's `Dgemv(N)`, n² × 62 (1,137) | 0.39 ms (`gemv2N`) | **68.7 ms** | **78.1 s** |
| half-transform, 62 blocks (1,083) | 25.3 ms | 18.8–25.8 + 2.5 ms | 24.7 s |
| K's product, inner ≈ 9,600 (1,062) | 17.6 ms (`syrk`) | 10.0 ms | 10.6 s |
| γ's `Dgemv(T)` and others (1,284) | 0.4 ms (`dot`) | 3.4 ms | 4.3 s |

### 3. The gemvs alone

Run with `beta = 1` and a sync after every call.

| gemv | native | emulated, ws none | emulated, ws 4 GiB | bits | pool when short |
|---|---:|---:|---:|---:|---:|
| J's, `Dgemv(N)` 538,756 × 62 | 0.40 ms | 81.5 ms | 68.3 ms (171×) | 53 | 544 MiB |
| γ's, `Dgemv(T)` 113,770 × 62 | 0.093 ms | 34.1 ms | 10.1 ms (108×) | 53 | 960 MiB |

cuBLAS's documentation of the math mode lists the GEMM routines. Under
`CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH` it also emulates `Dgemv`, which
reports 53 bits through the bit-count pointer, but not `Dsyrk`, which never
writes the pointer (`experimental/mixed_precision_gemm`). A gemv is memory
bound, so splitting it into int8 slices only adds work.

## What follows for #2225

- **Whole-handle emulation cannot win.** Setting the math mode on the
  handle sends the gemvs through emulation. J's gemv alone costs about
  60 × 68 ms ≈ 4.1 s per gly10 iteration, more than the whole native
  iteration. A larger workspace would not change that.
- **Selective emulation is what remains (the issue's option A, second
  branch).** Leave the handle's math mode at its default and emulate only
  K's product, with `cublasGemmEx(..., CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT)`
  or by switching the math mode around that one call. Bind a workspace large
  enough for K's shape (512 MiB covers inner 31,000) inside the budget's
  ledger. Expected gain: K goes from about 17.6 to 3.8 ms × 60 calls per
  iteration, which saves about 0.8 s of the 2.68 s (about 1.4×). Emulating
  the half-transform as well would save at most another 0.3 s, needs 1 GiB
  or more of workspace at 62 blocks, and loses at 200 blocks.
- **If that is not wanted, remove the feature (option B).** The whole-handle
  form measured here is slower by construction.
