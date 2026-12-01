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

## Layout

| File | What |
|---|---|
| `src/main.rs` | A stream and BLAS handle (`Gpu`), typed device buffers (`Buffer<T>`), `gemm_f16_f32`, and the demo `mixed-precision-gemm [M [N [K [REPS]]]]` (defaults 4096, M, N, 20) |
| `build.rs` | Finds the three C ABI libraries in the CMake build directory, then adds the search path and an rpath |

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
