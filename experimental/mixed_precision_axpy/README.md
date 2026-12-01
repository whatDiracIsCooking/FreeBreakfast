# mixed_precision_axpy — fp32 x into fp64 y, one fma per element

`y ← α x + y`, where α and y are fp64 and x is fp32. Each `x[i]` is widened to
fp64, which is exact, and folded in by one fused multiply-add,
`y[i] = fma(α, (double)x[i], y[i])`. Each element is therefore the correctly
rounded `α x[i] + y[i]`, which is the same value bit for bit as the host's
`f64::mul_add`. The kernel is `axpy.cu`, a functor launched by WarpWraps'
`parallel_for` (`extension/parallel_for/parallel_for.cuh`). That launch puts
one index on each thread, with four warps to a block. The fma is wwr's
`wwr::fma` (`wrappers/math/math.cuh`), which is `::fma` for a double on both
backends. The CUDA build's SASS for the kernel is one `F2F.F64.F32` and one
`DFMA`.

The binary checks one call against the host's `f64::mul_add` over **every**
element, bit for bit. It also counts the elements on which the unfused
`α * x + y` would differ, so a device that had not fused would fail on about a
quarter of them. α is 1/√2, so `α x[i]` is rarely exact.

## Layout

| File | What |
|---|---|
| `axpy.cu` | The functor and `fb_mp_axpy(stream, n, alpha, x, y)`, an `extern "C"` launcher returning the launch's vendor status |
| `src/main.rs` | A stream (`Gpu`), typed device buffers (`Buffer<T>`), `axpy`, and the demo `mixed-precision-axpy [M [N [REPS]]]` over M·N elements (defaults 4096, M, 20) |
| `build.rs` | Compiles `axpy.cu` into `libfb_mp_axpy.so`. It uses the compiler, backend, architecture and `WWR_WARP_SIZE` from the CMake build's `CMakeCache.txt`, and the flags that build gives the kernel libraries: nvcc under CUDA, or clang `-x hip` with libc++ under HIP. It then links that library and wwr's `runtime_api` C ABI library, with an rpath to each |

The sizes are the GEMM prototype's (`../mixed_precision_gemm`): M = N, so the
vectors are as long as that prototype's C.

## Build and run

```bash
# from the repository root: only wwr's runtime_api library is needed
cmake --preset cuda
cmake --build build-cuda --target wwr.capi.runtime_api
cd experimental/mixed_precision_axpy
cargo run --release -- 8192 8192 20
```

For HIP, configure the `hip` preset and build the same target into
`build-hip`. Then build into a target directory of the HIP build's own,
because both the rpath and the device code are baked into the binary:

```bash
FB_RUST_BUILD_DIR=$PWD/../../build-hip cargo build --release --target-dir target/hip
target/hip/release/mixed-precision-axpy 8192 8192 20
```

The workspace's `clippy.toml` applies here too. It flags the raw
`wwr_malloc_async` and `wwr_stream_synchronize`, which the crates reach only
through `fb_core_gpu`. That rule is for the workspace, and this crate is
outside it.

Neither gate builds or runs this crate. It is checked by hand only.

## Measured (2026-12-01)

Both cards are in one box, and each run held both of its card's locks in
`.sccache/gpu-locks`. Each time is the mean over the timed calls (20, or 5
from 16384 up), measured on the host between two syncs. The bandwidth counts
20 bytes per element: x read (4), y read (8) and y written (8). At every size
and on both cards, all elements matched the host fma bit for bit, and the
unfused result differed on 26% of them.

| M = N (n = M·N) | RTX 3080 (CUDA) per call | GB/s | RX 9060 XT (HIP) per call | GB/s |
|---|---|---|---|---|
| 256 (65,536) | 0.003 ms | 427 | 0.025 ms | 53 |
| 4096 (16.8 M) | 0.498 ms | 673 | 1.30 ms | 259 |
| 8192 (67.1 M) | 2.07 ms | 649 | 4.68 ms | 287 |
| 16384 (268 M) | 7.93 ms | 677 | 23.7 ms | 226 |
| 32768 (1.07 G) | does not fit | — | 85.3 ms | 252 |

The kernel is bandwidth-bound, and the size where each card's rate levels off
is about its DRAM bandwidth. The 3080 reaches 650 to 680 GB/s, about 88% of its
nominal 760 GB/s. The RX 9060 XT reaches 230 to 290 GB/s against its nominal
320 GB/s, 70 to 90%. At 256 the HIP launch latency (about 25 µs a call) is all
there is.

At 32768, x and y take 12 GiB, more than the 3080's 10 GiB, so the first
allocation fails with `WWR_STATUS_MEMORY_ALLOCATION`. The RX 9060 XT has
16 GiB and runs it.
