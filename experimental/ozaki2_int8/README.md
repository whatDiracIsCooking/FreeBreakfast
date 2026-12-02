# ozaki2_int8 — fp64 GEMM from int8 GEMMs (Ozaki scheme II)

Can Ozaki scheme II replace the DF K pass's fp64 `Dsyrk`? It computes
`C = Xᵀ Y` in fp64 from int8 × int8 → int32 GEMMs, one per modulus. It is
the INT8 member of the family in Mazumder, Calotoiu and Hoefler,
*FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have*
(arXiv 2609.37693), and the scheme GEMMul8 runs. cuBLAS's own emulation
(`mixed_precision_gemm`'s `emulated-dgemm`) is Ozaki scheme I. ROCm has no
emulation at all. This probe is one source for both backends.

It answers three questions:
- is it exact;
- is it faster than native fp64 and than cuBLAS's emulation at the K
  pass's shapes;
- does it run on gfx1200.

On both cards it is exact, and it is faster at every shape and every
moduli count. It does not wire anything into the K pass.

## How it works

X is k × m and Y is k × n, column-major with leading dimension k, so a
column of X is a row of A = Xᵀ. One call runs four phases on one stream:

| Phase | Where | What |
|---|---|---|
| scale | `ozaki.cu` | One power of two per column, the largest that keeps every scaled entry below `2^bits` |
| reduce | `ozaki.cu` | Truncate each scaled entry to an int64, and write its balanced residue modulo every m_i as one int8 plane per modulus |
| gemm | vendor BLAS | One strided-batched `GemmEx` over all the moduli, int8 in, int32 out, `COMPUTE_32I`: cuBLAS or hipBLAS, called from `ozaki.cu` because WarpWraps' C ABI has no int8 type |
| reconstruct | `ozaki.cu` | Take each int32 output mod m_i, rebuild the integer by Garner's mixed-radix CRT in unsigned 128-bit arithmetic, take the balanced representative, round once to fp64 and unscale |

The moduli are the pairwise-coprime integers taken greedily down from
256, the first n of them:

> 256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193

Their product P is 2^126.6 at n = 16. The probe gives each column
`bits` bits, the most for which the CRT window `P > 2 k (2^bits − 1)²`
holds. So the number of moduli is the accuracy dial, as the mantissa
bit count is cuBLAS's: 16 moduli keep 54 to 56 bits, and 8 keep 23
to 25. The int32 accumulator is exact while `128² k < 2^31`, that is
for k up to 131,071.

cuBLAS's int8 tensor-core GEMM needs m, k and every leading dimension
to be a multiple of 4, and returns `NOT_SUPPORTED` otherwise. The probe
pads m and n with zero columns in the planes. gly5's n of 379 needs
this.

### What the checks show

- **bitwise:** 64 sampled entries per case, compared with the same
  truncated integers multiplied exactly on the host (i128) and rounded
  once. All 64 match at every shape, moduli count and spread, on both
  cards, so the pipeline returns fl(A′B′), the correctly rounded
  product of the truncated operands.
- **error:** max |C − C_Dgemm| / max |C_Dgemm| over the whole output, the
  same measure as `emulated-dgemm`, so the two probes compare.

Truncation is the only loss. It keeps `bits` bits below each column's
largest entry. With 16 moduli that is 54 to 56 bits, more than a double
holds, so the column's largest entries lose nothing.

## Layout

| File | What |
|---|---|
| `ozaki.cu` | The scale, reduce and reconstruct kernels, and the vendor `GemmEx` call. One source: nvcc under CUDA, clang `-x hip` under HIP |
| `src/main.rs` | The `Moduli` table, the `Emulation` buffers and call, native `Dgemm` and `Dsyrk` for reference and timing, the host exact check, and the driver `ozaki2-int8 [REPS [SPREAD [SQUARE...]]]` (defaults 5 and 20) |
| `build.rs` | Compiles `ozaki.cu` into `libfb_ozaki2.so`, as `mixed_precision_axpy`'s does, linked against cuBLAS or hipBLAS. It then links that library and wwr's `runtime_api` and `blas` C ABI libraries, with an rpath to each |

## Build and run

```bash
# from the repository root
cmake --preset cuda
cmake --build build-cuda --target wwr.capi.runtime_api wwr.capi.blas
cd experimental/ozaki2_int8
cargo run --release -- 10 20 4096 8192
```

For HIP, configure the `hip` preset and build the same two targets into
`build-hip`. Then build into a target directory of the HIP build's own:

```bash
FB_RUST_BUILD_DIR=$PWD/../../build-hip cargo build --release --target-dir target/hip
target/hip/release/ozaki2-int8 10 20 4096 8192
```

The arguments are, in order:
- REPS: the timed calls per row.
- SPREAD: the inputs are `u · 2^-s`, with u uniform in [−1, 1) and s
  uniform in [0, SPREAD).
- SQUARE: one m = n = k case per size given, after the three DF K
  shapes.

clippy warns about the raw `wwr_malloc_async` and
`wwr_stream_synchronize`, as it does for the sibling prototypes. That
rule is the workspace's, and this crate is outside it. Neither gate
builds or runs this crate.

## Measured (2026-12-02)

Both cards are in one box, and every run held all of its card's locks.
The CUDA runs also waited until the 3080 had no other compute process.
Each time is the mean of 10 calls after one untimed call, measured on
the host between two syncs. The phase columns come from 10 further
calls with a sync after each phase, so they need not sum to ms/call.

The shapes are the DF K pass's, from `emulated-dgemm`: gly5 and gly10
in cc-pVDZ over cc-pVDZ-JKFIT. K = A Aᵀ, so Y = X, and the pass runs it
as a `Dsyrk`. The emulation computes the full square as one GEMM.

### RTX 3080 (CUDA 13.0.88), spread 2^-[0, 20)

`emulated-dgemm`'s cuBLAS Ozaki-I GemmEx ran in the same session under
the same locks.

| shape | native `Dsyrk` | native `Dgemm` | cuBLAS emu, 53 bits | Ozaki II, 16 moduli (54–55 bits) | 12 (39–40) | 8 (23–24) |
|---|---:|---:|---:|---:|---:|---:|
| gly5 K, 256 rows (379², inner 20,480) | 26.5 ms | 16.9 | 4.94 | **1.33** | 1.10 | 0.82 |
| gly10 K, 64 rows (734², inner 9,920) | 18.5 ms | 26.0 | 4.25 | **1.65** | 1.36 | 1.05 |
| gly10 K, 200 rows (734², inner 31,000) | 58.7 ms | 83.5 | 15.6 | **6.00** | 4.44 | 3.29 |
| error at gly10, 200 rows | 1.5e-14 | 0 (ref.) | 1.9e-15 | 2.1e-15 | 4.0e-12 | 2.6e-7 |

At fp64 accuracy, 16 moduli are:
- **10–20× faster than the pass's `Dsyrk`:** 9.8× at gly10's 200 rows,
  11× at 64 rows, 20× at gly5;
- **2.6–3.7× faster than cuBLAS's 53-bit emulation,** whose time was
  15.6 ms on the same card in the same session.

At 12 moduli Ozaki II is as accurate as cuBLAS at 32 to 40 bits, and
2 to 3× faster.

Square sizes, X ≠ Y:

| m = n = k | native `Dgemm` | 16 moduli | speedup | prep / gemm / rec | error |
|---|---:|---:|---:|---|---:|
| 4096 | 313 ms | 19.8 ms | 15.8× | 3.0 / 11.2 / 5.6 | 5.4e-15 |
| 8192 | 2465 ms | 120 ms | 20.5× | 12.1 / 84.7 / 22.8 | 8.8e-15 |

At 8192 the 16 int8 GEMMs reach 208 TOP/s. At gly10's 200 rows they
reach 143 TOP/s.

### RX 9060 XT (gfx1200, ROCm), spread 2^-[0, 20)

ROCm has no fp64 emulation, so native is the only baseline.

| shape | native `Dsyrk` | native `Dgemm` | Ozaki II, 16 moduli | 12 | 8 | error at 16 |
|---|---:|---:|---:|---:|---:|---:|
| gly5 K, 256 rows | 88.8 ms | 27.4 | **3.65** | 2.79 | 2.14 | 6.7e-15 |
| gly10 K, 64 rows | 50.0 ms | 39.3 | **3.42** | 2.50 | 1.85 | 7.2e-15 |
| gly10 K, 200 rows | 150 ms | 116 | **10.7** | 8.51 | 6.13 | 4.4e-15 |
| square 4096 (`Dgemm`) | — | 320 | 38.6 | 28.5 | 19.0 | 5.4e-15 |
| square 8192 (`Dgemm`) | — | 2469 | 250 | 187 | 124 | 8.5e-15 |

At fp64 accuracy it is 14–24× faster than hipBLAS's `Dsyrk`, which is
slow here: 150 ms against 116 ms for `Dgemm` on the same product. That
makes it the first fp64-accurate route past gfx1200's fp64 ceiling.

On this card prep is about 45% of a K-shape call, against about 32% on
the 3080. Reduce writes 16 bytes of planes for every 8 bytes it reads,
and the card has the lower memory bandwidth. The error at 16 moduli is
4 to 7e-15 here against 2e-15 on the 3080. The difference is the native
reference's own error: the emulated entries are exact on both cards.

### Spread 2^-[0, 40): skewed rows

The scheme fixes its moduli count before it sees the operands, and
entries far below their column's largest entry lose low bits. Doubling
the spread changes nothing measurable in the global error: at gly10's
200 rows, 16 moduli give 3.4e-15 on the 3080 and 6.6e-15 on gfx1200.
The times are within noise of the spread-20 runs.

That error is relative to the largest |C|, so it cannot see a small
entry of C that has lost relative accuracy. The paper's per-entry bound
says that loss can exceed native's once a row's largest entry is about
k/2 times its mean magnitude. **This probe does not measure that.**
Doing so needs real B tensors and a per-entry measure against |A||B|.

## What it does not show

- **The K pass's real B.** The inputs are synthetic, with the same
  distribution as `emulated-dgemm`'s.
- **Memory.** The probe holds 16 int8 planes per operand and 16 int32
  outputs. At gly10's 200 rows that is 364 MB of planes and 35 MB of
  outputs, against 182 MB for the fp64 operand. A pass would size them
  in `fb_core_gpu::budget`. That is the opposite of cuBLAS's emulation,
  whose scratch is outside the budget and OOMed the gly10 gradient.
- **A whole SCF.** As with `emulated-dgemm`, a single-call win has to
  survive the pass's other calls. The emulation here is per call by
  construction, so the Dgemv trap of #2225 cannot happen.
- **Optimized phases.** Every kernel is a first cut. Reconstruct does
  about 120 modular steps per entry and is 19% of the call at 8192 on
  the 3080. Reduce is bandwidth-bound and could write the planes of
  several moduli per pass. The int8 GEMM is the vendor's default
  algorithm.
