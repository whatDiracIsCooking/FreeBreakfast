# mixed_precision_gemm — fp16 inputs, fp32 accumulate

One GEMM, `C = A B`, with A and B in fp16 and C in fp32, accumulated in fp32,
through WarpWraps' `wwr_blas_gemm_ex` (`R_16F`, `R_16F`, `R_32F`,
`COMPUTE_32F`, `GEMM_DEFAULT`). That is cuBLAS's `cublasGemmEx` or hipBLAS's
`hipblasGemmEx`, whichever backend the linked `libwwr_capi_blas.so` was built
for. Both backends have been run.

It only exercises the call. There is no fp64 comparison. As a sanity check,
the binary compares 64 sampled entries of one call against a host fp32 sum
over the same fp16 values. The bar is `K · ε_fp32` relative to the largest
sampled |C|.

A second binary, `emulated-dgemm`, probes cuBLAS's fp64 fixed-point
emulation at the DF K pass's shapes. See "fp64 emulation probe" below.

## Layout

| File | What |
|---|---|
| `src/main.rs` | A stream and BLAS handle (`Gpu`), typed device buffers (`Buffer<T>`), `gemm_f16_f32`, and the demo `mixed-precision-gemm [M [N [K [REPS]]]]` (defaults 4096, M, N, 20) |
| `src/bin/emulated_dgemm.rs` | `emulated-dgemm [REPS]` (default 5), CUDA only, behind the `cublas` feature |
| `build.rs` | Finds the three C ABI libraries in the CMake build directory, then adds the search path and an rpath; with `cublas`, also `$CUDA_PATH/lib64` (default `/usr/local/cuda`) |

It links three `wwr-sys` units. `runtime_api` covers the stream, memory and
copies, `blas` covers `gemm_ex`, and `fp16` covers `wwr_float2half` and
`wwr_half2float` for the host-side rounding.

## Build and run

```bash
# from the repository root: only the three libraries are needed
cmake --preset cuda
cmake --build build-cuda --target wwr.capi.runtime_api wwr.capi.blas wwr.capi.fp16
cd experimental/mixed_precision_gemm
cargo run --release -- 8192 8192 8192 10
```

For HIP, build the same three targets with the `hip` preset into `build-hip`.
Then build into a target directory of the HIP build's own, because the rpath
is baked into the binary:

```bash
FB_RUST_BUILD_DIR=$PWD/../../build-hip cargo build --release --target-dir target/hip
target/hip/release/mixed-precision-gemm 8192 8192 8192 10
```

The workspace's `clippy.toml` applies here too. It flags the raw
`wwr_malloc_async` and `wwr_stream_synchronize`, which the crates reach only
through `fb_core_gpu`. That rule is for the workspace, and this crate is
outside it.

Neither gate builds or runs this crate. It is checked by hand only.

## Measured (2026-12-01)

Both cards are in one box. Each run held both of its card's locks in
`.sccache/gpu-locks`, and the CUDA run also waited until the 3080 had no other
compute process. The 3080 ran the binary built against `build-cuda`. The
RX 9060 XT (gfx1200) ran the same source built against `build-hip`
(`FB_RUST_BUILD_DIR=build-hip cargo build --release --target-dir target/hip`).
Each time is the mean over the timed calls (20, or 5 from 16384 up), measured
on the host between two syncs. The error column is max |err| / max |C| over the
64 sampled entries, and every one is well under its `K · ε_fp32` bar.

| M = N = K | RTX 3080 (CUDA) per call | TFLOP/s | error | RX 9060 XT (HIP) per call | TFLOP/s | error |
|---|---|---|---|---|---|---|
| 256 | 0.009 ms | 3.8 | 3.7e-7 | 0.014 ms | 2.4 | 6.7e-7 |
| 4096 | 2.61 ms | 52.7 | 7.2e-6 | 2.29 ms | 60.1 | 4.6e-6 |
| 8192 | 17.9 ms | 61.4 | 1.3e-5 | 24.7 ms | 44.5 | 1.0e-5 |
| 16384 | 144 ms | 61.1 | 2.4e-5 | 328 ms | 26.8 | 2.1e-5 |
| 32768 | 1130 ms | 62.3 | 4.2e-5 | 3113 ms | 22.6 | 3.4e-5 |

The 3080 levels off at 61 to 62 TFLOP/s from 8192 up. That is a little above
its nominal dense fp16-input, fp32-accumulate tensor-core peak of 59.5 TFLOP/s,
which is quoted at the 1.71 GHz boost clock, and the card clocks higher than
that. GeForce cards run fp32 accumulation at half their fp16-accumulate rate.

gfx1200 peaks at 4096 and then falls off. It is 2.7× below its own 4096 rate
at 32768. Untuned large shapes on this card have shown a cliff like this
before, with fp32 `sgemm` at 8192, so these large-shape rates are what the
default `gemm_ex` algorithm reaches here, not what the card can do. Nothing
here looks for a faster solution.

## fp64 emulation probe (`emulated-dgemm`)

The question was whether a third SCF tier is feasible: fp32 turns first,
then fp64 emulated on the int8 tensor cores at fewer than 53 mantissa bits,
then native fp64. This probe only checks feasibility. It times single
BLAS calls at the shapes of the DF K pass's fp64 pass
(`integrals/gpu/src/df_eri/pass.rs`). It does not time an SCF turn.

It calls cuBLAS directly, because WarpWraps wraps neither
`CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` nor the emulation setters. The
handle uses the EAGER strategy and FIXED mantissa control. Each emulated
call runs once with the bit-count pointer set. That pointer reports the
mantissa bits cuBLAS used, or -1 if it declined and ran native fp64. A
`-7` (the sentinel the probe writes first) means the call never looked at
emulation. The error is max |C − C_fp64| / max |C_fp64| against native
`Dgemm`. The inputs are `u · 2^-s`, with u uniform in [−1, 1) and s
uniform in [0, 20), so each row holds a spread of magnitudes, as B's rows
do.

```bash
cmake --preset cuda
cmake --build build-cuda --target wwr.capi.runtime_api wwr.capi.blas wwr.capi.fp16
cd experimental/mixed_precision_gemm
cargo run --release --features cublas --bin emulated-dgemm -- 5
```

### Measured (2026-12-02, RTX 3080, CUDA 13.0.88)

One run, 5 timed calls per row, holding both of the card's locks.
gly5 and gly10 are cc-pVDZ over cc-pVDZ-JKFIT (n_ao 379 and 734, n_occ
80 and 155). The K product is `C = A Aᵀ` with A n × (n_occ · rows). The
pass runs it as a `Dsyrk`.

| shape | native `Dsyrk` | native `Dgemm` | emulated 53 bits | 40 | 32 | 24 | `Sgemm` |
|---|---:|---:|---:|---:|---:|---:|---:|
| gly5 K, 256 rows (inner 20,480) | 26.5 ms | 18.3 ms | 6.0 ms | 5.0 | 3.8 | 3.1 | 0.40 |
| gly10 K, 64 rows (inner 9,920) | 19.8 ms | 27.2 ms | 5.0 ms | 4.1 | 3.2 | 2.6 | 0.52 |
| gly10 K, 200 rows (inner 31,000) | 57.9 ms | 84.3 ms | 17.7 ms | 13.6 | 10.5 | 8.4 | 1.58 |
| gly10 half-transform, 64 × (734²)(734 × 155), strided batched | — | 26.5 ms | 24.7 ms | 20.1 | 16.7 | 13.6 | 0.99 |
| error (max over the K rows) | 1.5e-14 | 0 (reference) | 1.9e-15 | 3.8e-13 | 1.2e-11 | 2.0e-8 | 2.0e-6 |

- **Emulation engages at every shape,** including an inner dimension of
  31,000. That is above the ~25,000 where the nevpt2 demo saw it decline
  at M ≈ 20k, but the outputs here are far smaller (n² ≤ 734²).
- **On the K product, 53 bits is already 3.3× faster than the pass's
  `Dsyrk` at gly10** (17.7 vs 57.9 ms), at fp64 accuracy. Dropping to 32
  bits adds another 1.7× and costs four orders of magnitude of error.
  fp32 is still about 11× faster than 53-bit emulation.
- **`CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH` reaches plain `Dgemm`** (the
  same times and bits as `GemmEx`), **but not `Dsyrk`.** syrk's bit-count
  pointer is never written (`-7`), and its time does not move. To use
  emulation, the pass would run K as a GEMM.
- **The half-transform barely gains:** 1.07× at 53 bits and 1.6× at 32.
  Its GEMMs are small, 734 × 155 × 734 each.

So feasibility is not ruled out, but the "< 53 bits" middle tier is a
small lever on top of a bigger one. Running K's product as an emulated
53-bit GEMM is fp64 in all but name, and needs no new switching rule. What
neither tier's payoff can be read from here is K's share of an fp64 turn
(the gemvs, gathers and streaming are untouched), nor cuBLAS's own
workspace, which falls outside the budget's ledger.
