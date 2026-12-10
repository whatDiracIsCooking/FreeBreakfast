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

On both consumer cards it is exact, and it is faster at every shape and
every moduli count. On a GH200, whose fp64 runs on tensor cores, it is
exact and slower than native fp64 at every K shape ("GH200"). On the pass's own operands from a gly10 SCF ("Real B"),
16 moduli are more accurate than native `Dsyrk` in absolute terms and
pass an energy gate fixed in advance. It does not wire anything into
the K pass. "Where it goes" is the plan for a runtime switch that sends
every fp64 GEMM through it.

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
| `src/main.rs` | The `Moduli` table, the `Emulation` buffers and call, native `Dgemm` and `Dsyrk` for reference and timing, the host exact check, and the driver `ozaki2-int8 [REPS [SPREAD [SQUARE...]]]` (defaults 5 and 20). Also `ozaki2-int8 replay DIR BATCHES CALL...`, which runs captured operands against a Dot2 host reference ("Real B") |
| `capture.patch` | The throwaway capture of the K pass's operands, applied by hand and never merged ("Real B") |
| `time_k.patch` | The throwaway timing of the K pass's product under `FB_TIME_K`, applied by hand and never merged ("The two modes of rocBLAS's fp64") |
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

`OZAKI_SYRK_FIRST`, set to anything, times each symmetric shape's
`Dsyrk` before its `Dgemm` ("The two modes of rocBLAS's fp64").

clippy warns about the raw `wwr_malloc_async` and
`wwr_stream_synchronize`, as it does for the sibling prototypes, and about
the replay reference's `std::thread::scope`. That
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

The two native columns are rocBLAS's slow mode, which this driver lands
in because its first fp64 call is a `Dgemm`. In the fast mode `Dsyrk`
takes 20, 19.5 and 60 ms at the three K shapes and `Dgemm` 15.7, 27.4
and 83 ms, on the same inputs. "The two modes of rocBLAS's fp64" under
"Real B" has the measurement, and which mode a K pass runs in.

On this card prep is about 45% of a K-shape call, against about 32% on
the 3080. Reduce writes 16 bytes of planes for every 8 bytes it reads,
and the card has the lower memory bandwidth. The error at 16 moduli is
4 to 7e-15 here against 2e-15 on the 3080. The difference is the native
reference's own error: the emulated entries are exact on both cards.

### GH200 480GB (CUDA 13.0, aarch64), spread 2^-[0, 20) (2026-12-03)

A data-centre card: Hopper's fp64 runs on tensor cores, at about 47 to
62 TFLOP/s in `Dgemm` here, against the 3080's 0.5. One card, nothing
else on it. Same driver and inputs as above; `emulated-dgemm` ran in
the same session.

| shape | native `Dsyrk` | native `Dgemm` | cuBLAS emu, 53 bits | Ozaki II, 16 moduli | 12 | 8 | error at 16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| gly5 K, 256 rows | 0.38 ms | **0.14** | 2.26 | 0.45 | 0.38 | 0.25 | 1.5e-15 |
| gly10 K, 64 rows | **0.19** ms | 0.23 | 2.76 | 0.55 | 0.39 | 0.29 | 9.2e-16 |
| gly10 K, 200 rows | 0.61 ms | **0.63** | 5.51 | 2.51 | 1.77 | 1.52 | 2.3e-15 |
| square 4096 (`Dgemm`) | — | **2.21** | — | 5.77 | 4.06 | 2.61 | 5.4e-15 |
| square 8192 (`Dgemm`) | — | 20.2 | — | 30.6 | 21.8 | **14.2** | 8.8e-15 |

**Native fp64 wins.** At fp64 accuracy Ozaki II is 2.4 to 4× slower
than the faster native product at the K shapes, and 1.5 to 2.6× at the
squares. Even 8 moduli (24 bits) lose at every K shape. The only win is
square 8192 at 10 moduli or fewer (1.1 to 1.4×), at accuracy the K pass
cannot use. The 64 sampled entries match the host's exact product at
every row, as on the other cards.

Ozaki II still beats cuBLAS's own emulation by 2.2 to 5×, which is
never worth turning on here: at 53 bits it is 9 to 16× slower than
native `Dgemm`.

The phases say why. At gly10's 200 rows prep takes 0.87 ms and
reconstruct 0.10, already longer than the whole native `Dsyrk`, and
the 16 int8 GEMMs take 1.57 ms, about 340 TOP/s. At gly5 and gly10's 64
rows, prep alone is 0.3 ms, longer than native. The scheme's edge is
the ratio of int8 to fp64 peak throughput, about 500 on the 3080 and about
30 here, and 16 moduli plus the passes over memory need more than 30.

So a K-pass Ozaki route is a consumer-card route: it would have to be
off on a card with fp64 tensor cores (the A100 and H100 class too, by
the same ratio, though only the GH200 was measured). Real B was not
replayed here: its errors are card-independent (bitwise equal on the
3080 and gfx1200), and the synthetic shapes already settle the speed.

### Spread 2^-[0, 40): skewed rows

The scheme fixes its moduli count before it sees the operands, and
entries far below their column's largest entry lose low bits. Doubling
the spread changes nothing measurable in the global error: at gly10's
200 rows, 16 moduli give 3.4e-15 on the 3080, 6.6e-15 on gfx1200 and
2.8e-15 on the GH200.
The times are within noise of the spread-20 runs.

That error is relative to the largest |C|, so it cannot see a small
entry of C that has lost relative accuracy. The paper's per-entry bound
says that loss can exceed native's once a row's largest entry is about
k/2 times its mean magnitude. "Real B" below measures it on the pass's
own operands.

## Real B: the K pass's own operands (2026-12-02)

The question: does truncating the real K operand cost accuracy the SCF
would notice? The scheme scales each AO's vector by its largest entry,
and an entry 2^t below that keeps only `bits − t` bits. The two error
bounds per entry K_μν are:

| | Error bound on K_μν |
|---|---|
| native fp64 | u · Σ \|x_μ\|\|x_ν\| |
| Ozaki II | 2^-bits · (max\|x_μ\| · Σ\|x_ν\| + max\|x_ν\| · Σ\|x_μ\|) |

On a peaked vector the second is far larger, so small entries lose
relative accuracy. What the SCF needs is absolute accuracy: the energy
is tr(D K), and the Fock matrix is diagonalised whole. So the gate is
absolute, and was fixed before the run:

- |ΔK_μν| ≤ 1e-13 · max |K| for every entry;
- the pass's exchange energy error, batches × |−¼ tr(D ΔK)|, ≤ 1e-12 Eh.

The relative error per entry is reported, not gated.

### Capture and replay

`capture.patch` is a throwaway patch to `integrals/gpu/src/df_eri/pass.rs`,
never merged. With `FB_DUMP_K=<dir>` it logs every Occupied contraction,
and writes the operand of each call listed in `FB_DUMP_K_CALLS`: the
`B_Q C` blocks (n × k·rows) and C, as raw f64.

```bash
git apply experimental/ozaki2_int8/capture.patch
cargo build --release --locked -p fb-steps --bin free-breakfast
FB_DUMP_K=$DIR FB_DUMP_K_CALLS=0,29,59,88,1062,1091,1102,1120 \
  target/release/free-breakfast steps/examples/gly10.toml --output $OUT
git checkout integrals/gpu/src/df_eri/pass.rs
experimental/ozaki2_int8/target/release/ozaki2-int8 replay $DIR 59 0 29 59 88 1062 1091 1102 1120
```

The replay transposes each operand to the probe's layout, zero-padding
the inner dimension to a multiple of 4. The reference is `Xᵀ X` by
Ogita, Rump and Oishi's Dot2 on the host, which works as if in twice
the working precision and takes under half a second per batch on 24
threads. D = 2 C Cᵀ from the same call's C. The 64-entry bitwise check
against the host's i128 product runs too, and is 64/64 everywhere.

### What was captured

gly10 in cc-pVDZ over cc-pVDZ-JKFIT on the 3080, as
`steps/examples/gly10.toml`. The run converged in 19 iterations to
E = −2144.284111689077. Each pass is 59 batches: 57 of 62 aux rows, one
of 57 and one of 15. The guess pass's factor has 237 columns, and every
later pass's has the 155 occupied orbitals.

| calls | pass | inner k |
|---|---|---:|
| 0, 29 | the SAD guess's | 14,694 |
| 59, 88 | the first from orbitals | 9,610 |
| 1062, 1091 | the converged last | 9,610 |
| 1102 (15 rows), 1120 (57 rows) | the converged last | 2,325 and 8,835 |

The vectors are peaked. Each AO's max |x| over its mean |x| has a median
of 41 to 630 across the batches, and a largest value of 475 to 4229. That
stays below k/2 everywhere, the paper's threshold.

### Results: the gate passes at 16 moduli on every batch

| call | `Dsyrk` ms | 16 moduli ms | max\|ΔK\|/max\|K\|, `Dsyrk` | 16 | 14 | 12 | \|ΔE\| per batch, `Dsyrk` | 16 | 14 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 32.3 | 2.65 | 4.0e-15 | 5.2e-17 | 1.8e-14 | 6.2e-12 | 4.2e-14 | 2.6e-16 | 4.1e-13 |
| 29 | 27.2 | 2.61 | 3.9e-16 | 2.0e-17 | 1.9e-14 | 3.6e-12 | 5.2e-15 | 2.4e-16 | 1.7e-13 |
| 59 | 18.2 | 1.78 | 1.5e-14 | 1.3e-16 | 3.9e-14 | 4.7e-12 | 9.4e-14 | 9.1e-16 | 6.3e-13 |
| 88 | 18.5 | 1.84 | 5.3e-16 | 2.0e-17 | 2.8e-14 | 3.3e-12 | 4.1e-15 | 1.3e-16 | 1.8e-13 |
| 1062 | 17.6 | 1.84 | 7.4e-15 | 7.9e-17 | 2.4e-14 | 3.2e-12 | 5.4e-14 | 7.2e-16 | 4.9e-13 |
| 1091 | 18.0 | 1.91 | 2.6e-15 | 6.1e-17 | 2.9e-14 | 4.0e-12 | 1.3e-14 | 2.7e-16 | 2.0e-13 |
| 1102 | 4.36 | 0.59 | 1.0e-15 | 6.4e-17 | 1.7e-14 | 1.8e-12 | 2.0e-16 | 1.5e-17 | 1.2e-14 |
| 1120 | 16.7 | 1.63 | 4.6e-15 | 1.3e-16 | 1.8e-14 | 4.9e-12 | 7.0e-16 | 1.7e-17 | 4.3e-15 |

The ΔE columns are in Eh.

- **Absolute error:** 16 moduli are 15 to 115× more accurate than
  native `Dsyrk`, at most 1.3e-16 of max |K| against native's 4e-16 to
  1.5e-14. They keep 55 bits and round once, while native accumulates a
  rounding at each of about 10,000 additions.
- **Energy:** the worst batch at 16 moduli is 9.1e-16 Eh, or 5.4e-14 Eh
  over 59 batches. That is 20× under the bar. Native's worst batch, 9.4e-14
  Eh, would itself be 5.5e-12 over a pass. The bar was set below native's
  own error, and 16 moduli still clear it.
- **Fewer moduli:** 14 moduli fail the energy bar (up to 3.7e-11 over a
  pass) while keeping |ΔK| at 2 to 4e-14 of max |K|. 12 moduli are at
  about 4e-12. This is the dial for early SCF turns, where fp32 is used
  today. It is not tested in a run.
- **Speed at the pass's real shapes:** 7.4 to 12× over `Dsyrk`: about 10× at
  the 62-row batches, for example 1.84 ms against 17.6 ms, and 7.4× at
  the 15-row one.

The table above is the RTX 3080's.

### On gfx1200 (RX 9060 XT, ROCm)

The same eight captures were replayed, with the probe built against
`build-hip` and the card's locks held. **Every batch passes the gate at
16 moduli.** Every Ozaki error figure is identical to the 3080's: the
global, per-entry, energy and binned errors at 16, 14 and 12 moduli. A
diff of the two logs with the times stripped is empty. As expected, the
emulated product is the same integers, rounded once, on either card.
hipBLAS's `Dsyrk` errors differ from cuBLAS's only in the last digit of
a few figures.

| call | `Dsyrk` ms | 16 moduli ms | speedup |
|---|---:|---:|---:|
| 0 | 29.8 | 4.99 | 6.0× |
| 29 | 29.6 | 4.76 | 6.2× |
| 59 | 19.3 | 3.53 | 5.5× |
| 88 | 19.3 | 3.59 | 5.4× |
| 1062 | 19.6 | 3.61 | 5.4× |
| 1091 | 19.5 | 3.51 | 5.6× |
| 1102 | 5.39 | 1.45 | 3.7× |
| 1120 | 18.1 | 3.25 | 5.6× |

That is 3.7 to 6.2×, not the synthetic table's 11 to 24×. The emulation
takes the same time as on synthetic data: 3.5 ms at 62 rows, against
3.4 ms at the synthetic 64. hipBLAS's `Dsyrk` is what moves: 19 ms here,
against 48 to 50 ms for the same shape in the synthetic driver. On the
3080, `Dsyrk` is 17.6 ms real against 18.5 ms synthetic, so the gap is
gfx1200's alone. It is not the operand, and neither figure is the one
a K pass sees. The next section has both.

### The two modes of rocBLAS's fp64 (gfx1200)

The gap between the two drivers is a mode rocBLAS's fp64 products run in
for a whole process. It is not the data.

**The data does not move it.** Four operands in the capture's format
were replayed beside call 1062, at its shape (734², inner 9,610):
synthetic with the driver's distribution, uniform with no spread, the
real entries shuffled, and the real magnitudes with random signs.
`Dsyrk` takes 19.1 to 19.7 ms on all of them, in two processes.

**The first fp64 call does not decide it.** In a first round, at
gly10's 64 rows (734², inner 9,920), a copy of the driver that times
`Dsyrk` first came out fast in all 4 processes, and the driver as it is
(`Dgemm` first) slow in 7 of 9. A second round (#2233), the same copy
under `OZAKI_SYRK_FIRST`, came out slow in all 3 `Dsyrk`-first
processes and fast in 1 of 3 `Dgemm`-first ones. A raw rocBLAS program
(`mode.cpp` below) was slow in every order, 6 processes. The variable
decides it, every time:

| | `Dgemm` ms | `Dsyrk` ms | processes |
|---|---:|---:|---|
| env unset, either order | 35 to 39 | 50.4 to 50.7 | slow in 18 of 25 |
| env unset, the fast processes | 27.4 to 27.5 | 19.5 to 19.9 | 7 of 25 |
| `ROCBLAS_USE_HIPBLASLT=1`, either order | 35 to 39 | 50.4 to 50.5 | slow in 5 of 6 |
| `ROCBLAS_USE_HIPBLASLT=0`, either order | 28.4 | 19.3 to 20.2 | fast in all 5 |

**Which kernel each mode runs.** `AMD_LOG_LEVEL=3` prints every
launch's `ShaderName`. Unless the variable is 0, rocBLAS sends a
`Dgemm` to hipBLASLt, and a `Dsyrk` too: rocBLAS's `Dsyrk` does its
diagonal blocks with its own `rocblas_syrkx_herkx_*` kernels and hands
its 7 off-diagonal blocks to the same GEMM path. hipBLASLt picks the
kernel once per process for this untuned shape (#1575):

| mode | kernel (`Cijk_A?ik_B?jk_D_B_UserArgs_…` is hipBLASLt's) | `Dsyrk` ms |
|---|---|---:|
| slow, most processes | hipBLASLt `…_D_B_UserArgs_MT64x64x8_…` | 50.7 |
| fast, some processes | hipBLASLt `…_D_B_UserArgs_MT8x16x8_…` | 19.9 |
| `ROCBLAS_USE_HIPBLASLT=0` | rocBLAS's Tensile `Cijk_Ailk_Bjlk_DB_MT32x32x8_…` | 19.3 |

So the slow mode is hipBLASLt's `MT64x64x8` macro tile, chosen for a
734-wide output that 64-wide tiles cover in 12 × 12 workgroups, against
hipBLASLt's `MT8x16x8` or Tensile's `MT32x32x8`. Nothing in the
process's calls was seen to steer the choice. `HIPBLASLT_LOG_MASK=2`
logs nothing because the choice is made inside rocBLAS's call.

**rocBLAS reads the variable when a handle is created.** `mode.cpp` with
`setenv("ROCBLAS_USE_HIPBLASLT", "0", 1)` before `rocblas_create_handle`
runs fast (`Dgemm` 27.1 ms, `Dsyrk` 19.2). Set after the create, it is
slow (35.1, 48.9).

`mode.cpp`, the raw program, is 40 lines: `rocblas_dgemm` (N, T) and
`rocblas_dsyrk` (lower, N) at 734², inner 9,920, uniform inputs, 5 timed
calls after one warm-up, `gs` or `sg` for the order. Built with `hipcc
-O2 --offload-arch=gfx1200 mode.cpp -lrocblas`. It was not kept.

**A K pass runs in the slow mode, and its product is not a `Dsyrk`.**
On HIP the pass makes K by a `gemm` (`K_BY_SYRK` is true on CUDA
alone). `time_k.patch`, a throwaway patch like `capture.patch`, syncs
either side of K's product under `FB_TIME_K` and logs its time. gly10
as in `steps/examples/gly10.toml`, one run each, the median of the 1,044
calls at inner 9,610, with the 58 guess-pass calls at 14,694 after it:

| K's product | env unset | `ROCBLAS_USE_HIPBLASLT=1` | `ROCBLAS_USE_HIPBLASLT=0` |
|---|---:|---:|---:|
| `gemm`, as the pass ships | 34.3 ms, 52.2 | 34.5, 52.2 | 25.5, 38.2 |
| `syrk`, `K_BY_SYRK` set true by hand | 44.0, 66.7 | 44.0, 66.8 | 17.4, 26.2 |

Every run converges in 19 iterations to E = −2144.284111689077 (the
`syrk` run with the variable at 0 ends in 076). The unset column is the
slow mode in both rows.

So against the replay's 3.5 ms at 62 rows and 5.0 ms on the guess pass:

- **against the pass as it ships, 16 moduli are about 10×** (34.3 ms
  and 52.2 ms);
- **against the best native route measured, about 5×**: a `syrk` with
  the hipBLASLt routing off, 17.4 ms and 26.2 ms. That route is not what
  the pass does today (#2231).

The replay table's 3.7 to 6.2× is against a `Dsyrk` in the fast mode,
which no K pass runs.

### Whole runs in each mode (#2233)

gly10 as in `steps/examples/gly10.toml`, release, with no timing patch:
the SCF loop's time per iteration, from iteration 0's log line to
iteration 18's, over 18. Three rounds of the four, one process at a time
under the card's locks, `K_BY_SYRK` forced true by hand for the `syrk`
row:

| K's product | env unset | `ROCBLAS_USE_HIPBLASLT=0` |
|---|---|---|
| `gemm`, as HIP ships | 3.969, 4.307, 4.293 s | 3.385, 3.390, 3.392 s |
| `syrk` | 4.666, 4.674, 4.676 s | 2.945, 2.936, 2.934 s |

Every run converges in 19 iterations to E = −2144.284111689077 (the
`syrk` runs with the variable at 0 end in 076). The whole runs took
94–99 s as HIP ships and 69 s for the `syrk` with the variable at 0.

- With the variable at 0, the `syrk` is 26–32% faster an iteration than
  what ships. The run's other GEMMs are in these times, and none of them
  got slower.
- The unset `gemm` runs spread from 3.97 to 4.31 s, the per-process
  kernel choice again. Which kernel the 3.97 s run got was not logged;
  its time lies between the two modes.
- #1858 measured `K_BY_SYRK`'s HIP verdict (+15%, keep the `gemm`) in
  the slow mode. #2231 turns the routing off and makes K a `syrk` on
  HIP.

### Small entries lose relative accuracy, as predicted

The replay bins each entry by |K_μν| / max |K| and reports the median
and the largest |ΔK_μν| / |K_μν| in each bin. For call 1062:

| | ≥ 1e-2 | 1e-4 to 1e-2 | 1e-6 to 1e-4 | 1e-8 to 1e-6 | < 1e-8 |
|---|---|---|---|---|---|
| `Dsyrk` | 2.3e-15 \| 1.1e-14 | 2.6e-15 \| 4.8e-14 | 2.7e-15 \| 2.6e-13 | 5.4e-15 \| 5.7e-12 | 2.1e-12 \| 9.0e-3 |
| 16 moduli | 1.5e-16 \| 1.5e-15 | 1.6e-16 \| 9.3e-14 | 3.8e-16 \| 1.1e-11 | 3.9e-14 \| 2.3e-10 | 1.7e-10 \| 1.0e1 |

Down to 1e-4 of max |K|, 16 moduli are as accurate as native or better.
Below that, their relative error grows faster than native's. Under 1e-8,
some entries are lost entirely: the largest relative error is 10, and up
to 88 on the guess pass. Measured against Σ|x_μ||x_ν| the worst entry is
off by about the whole sum. Native's worst entry is off by 40 to 240 u.
Those entries are below 1e-8 of max |K|, so in absolute terms they are
under the 1e-16 floor above. Nothing in an SCF reads K's small entries
relative to themselves. A consumer that does (a screened K, a local
correlation method) would need this rechecked.

### What this does not show

- **A whole SCF with it wired in.** That is the next step. It needs an
  int8 `GemmEx` in WarpWraps' C ABI, and planes sized in the budget.
- **Other molecules or bases.** gly10 is a chain, so its vectors are
  peaked. A compact molecule's would be flatter, which is easier.
  Diffuse functions (aug-) are the case to check.

## Where an SCF turn's time goes (2026-12-02)

Before Ozaki II goes past K's product (other GEMMs, an eigensolver),
the turn was timed by stage with `[scf] stage_sync = true`. Each stage
ends in a sync, so the stages sum to the loop's wall time and each is
the device's own. `steps/examples/gly10.toml` with that line, and the
same file pointed at `tests/data/gly20.xyz`, release, one run each, every
run under its card's locks. The CUDA and HIP runs went at the same time,
on their own cards. The gfx1200 ran what #2231 ships: K by a `syrk`,
`ROCBLAS_USE_HIPBLASLT=0`. Each figure is the mean of the 19 turns:

| | gly10, 3080 | gly10, gfx1200 | gly20, 3080 | gly20, gfx1200 |
|---|---:|---:|---:|---:|
| AOs, aux functions | 734, 3,606 | 734, 3,606 | 1,444, 7,096 | 1,444, 7,096 |
| rows of B resident | 2,464 of 3,606 | all | 474 of 7,096 | 1,371 of 7,096 |
| turn | 2.765 s | 2.986 s | 47.60 s | 38.12 s |
| `jk`, the J/K pass | 2.722 s (98.4%) | 2.872 s (96.2%) | 47.38 s (99.5%) | 37.63 s (98.7%) |
| `eigensolve`: `X F X`, `syevd`, `C = X C'` | 30.9 ms (1.1%) | 53.5 ms (1.8%) | 134.5 ms (0.3%) | 181.9 ms (0.5%) |
| `fock` | 7.4 ms | 7.9 ms | 60.1 ms | 59.3 ms |
| `diis` | 2.5 ms | 49.7 ms | 12.1 ms | 231.5 ms |
| `density` | 0.4 ms | 0.6 ms | 3.4 ms | 3.3 ms |
| broadcast, reduce, read | < 0.2 ms | < 0.2 ms | < 0.2 ms | < 0.2 ms |

Every run converges in 19 iterations: gly10 to E = −2144.284111689077
(076 on the gfx1200), gly20 to −4212.581026009108 (109 on the gfx1200).

- **The J/K pass is the turn.** It is 96 to 99.5% of every turn, and
  its share grows with the molecule. Everything outside it together is
  under 4% at gly10 and under 1.3% at gly20.
- **Diagonalization is not a target at these sizes.** The eigensolve
  is 1.8% of a gly10 turn at most and 0.5% of a gly20 one. Doubling the
  molecule multiplies the turn by 13 to 17 and the eigensolve by 3.4 to
  4.4. An Ozaki eigensolver (a two-stage reduction, or purification in
  place of it) would only start to count well past gly20.
- **The gfx1200's DIIS step is 20× the 3080's**: 49.7 ms against 2.5 at
  gly10, 231 against 12 at gly20. It is under 1% of the turn, so it is
  only an oddity here. It is the stage a slow small fp64 BLAS call would
  show up in.
- **Inside `jk` the stages say nothing.** J's contraction, K's product
  and the upload of B's non-resident rows are one stage. On the gfx1200
  at gly10, where all of B is resident, the `syrk` of K's product took
  17.4 ms a batch in "Whole runs in each mode", with 58 batches a turn.
  That is about 1.0 s of the 2.87 s, about a third. That figure was timed
  with a sync either side, so it is an estimate. At gly20, with 81 to
  93% of B streamed every pass, the upload's share is not known.

So the next measurement is inside the pass: J, K's product and B's
upload timed apart on each card. That decides whether a general Ozaki
route has more to win than K's product.

## Where it goes: a runtime fp64 GEMM swap (planned, 2026-12-10)

Nothing below is built or measured. It is the design agreed for taking
the scheme out of this probe, and the measurements that decide its open
points.

### The switch

One `[resources]` key, a TOML boolean, `fp64_emulation = true`,
replaces `fp64_emulation_bits` and the cuBLAS Ozaki-I path behind it
(`docs/gpu_layer.md`). Default off. When on, it is a **blanket swap**:
every `f64` `GpuResources::gemm` runs as Ozaki II at 16 moduli, with no
size threshold and no per-card guard. Whether it pays on a card and a
molecule is the user's call. On a card with fp64 tensor cores (the
GH200 above) it is slower, and the key's doc line says so.

The dispatch lives inside the wrapper, as `syrk`'s emulation does
today (`core/gpu/src/device/gpu/blas.rs`), so no call site changes.

What stays native whatever the key:

- `gemv` and `symv`: memory-bound, and emulating them is what made
  #2225 2.4× slower.
- `gemm_strided_batched`: many small products by construction.
- `native_syrk`: the Cholesky's trailing update, which must leave C's
  other triangle alone.
- Every `f32` call.

Two fallbacks to native are correctness, not tuning:

- **A non-finite input.** Truncation to an int64 does not carry a NaN or
  an Inf. The scale phase already takes each column's max, so it sees
  one and sends the call native.
- **A call the workspace cannot hold** even at its smallest slab. The run
  warns once.

### `syrk` and `symm`: by timing

Each joins the swap only if emulation wins at its own call sites'
shapes on both consumer cards. Otherwise it stays native.

- **`syrk`** as a full-square product beats native `Dsyrk` 7.4–12× on
  the 3080 and about 5× on the gfx1200 at K's shapes ("Real B"). Still
  owed: small and near-square shapes, where the wasted half of the
  square costs most. A reconstruct that writes only the requested
  triangle would make it behave as the native `syrk` does.
- **`symm`** (A symmetric, one triangle stored) is unmeasured. Its
  production call sites are two: `integrals/gpu/src/df_eri/mo_product.rs`
  and `integrals/gpu/src/conventional/pass.rs`. The comparison is
  three-way at their shapes: native `Dsymm`, native `Dgemm` on a mirrored
  A, and Ozaki with a reduce that reads the stored triangle for both
  halves.

### Scratch: a fixed workspace, no new arguments

The probe holds all 16 planes of a whole operand, about twice its fp64
bytes. A wrapper cannot ask its callers for that. Instead `GpuResources`
reserves one workspace from `fb_core_gpu::budget` at setup, and a call
of any size streams through it:

- **Slabs over the inner dimension.** Each column's scale is fixed from
  the whole operand first. Then each k-slab's planes are written, its
  int8 GEMMs run, and each int32 output is reduced mod m_i into a
  residue accumulator. The CRT window is sized for the total k, so the
  result is the same integers. This also lifts the int32 bound of k ≤
  131,071.
- **Chunks of moduli**, a few planes at a time rather than 16, when a
  slab is still too big, at the cost of re-reading the operand.

The workspace bounds the slab, not the call. What does not shrink is
the residue accumulators, 16 bytes per entry of C.

### Plumbing

- WarpWraps' C ABI gains one call: a strided-batched `GemmEx`, int8 in,
  int32 out, on cuBLAS and hipBLAS. The probe calls the vendor directly
  from `ozaki.cu` for want of it.
- The scale, reduce and reconstruct kernels move into a kernel library
  `fb-core-gpu` links from inside `core/`. `alpha`, `beta` and the two
  `op`s fold into reduce's indexing and reconstruct.
- Tested bitwise against the host's i128 product, as here.

### Accuracy: the tests decide

Only K's product has real-operand evidence ("Real B"), and nothing in
an SCF reads K's small entries relative to themselves. Gradients,
response and correlated methods might. The check is the existing tests
with the key on: tier 4 and the nightly's cases, to see which
tolerances break. A second pass does not fit the push gate's budget, so
it is a nightly leg.

### A target past K: NEVPT2's dm3 and f3

`cpp-final:src/nevpt2/rdm`'s build of dm3, f3ca and f3ac is, per tile
of determinants, three GEMMs of one shape: `dm3 += L2 Rᵀ` and
`f3 += L2 Wᵀ` per order, each n⁴ × n² with the tile's width as the
inner dimension. At CAS(12,12) (853,776 determinants, 9 tiles on the
16 GiB gfx1200) that is a 20,736 × 144 product over about 95,000, the
long-inner shape where the squares above gained 8–20×.

By flop count the three are about 1.5e13 flops at CAS(12,12). At the
gfx1200's `Dgemm` rate measured here (about 0.45 TFLOP/s) that is about
34 s of the 42 s the C++ test recorded. So the build would be about 80%
GEMM, and 10× on it would take it to about 12 s. This is an estimate
from two unrelated measurements, not a timing. The adjoint has the same
GEMMs transposed, and QD-NEVPT2 runs the build per pair of states.

What this case forces:

- **The fixed workspace.** The build plans its tile to nearly the whole
  card (16.1 GB at CAS(12,12)). Planes for a whole tile cannot exist.
  With slabbing, a 1 GiB workspace holds about 3,200 determinants of
  planes at n = 12, so a tile is about 30 slabs.
- **Its own replay.** A row of L2 or R runs across determinants, so it
  follows the CI coefficients, far more peaked than K's operands. The
  per-entry bound scales as a row's max times the other row's sum, and
  NEVPT2's denominators cancel. The C++ tests held dm3 and f3 to 1e-12
  of the largest entry. Capture L2 and R from a real CAS(10,10) and
  CAS(12,12) and replay them, as "Real B" did for K.
- **The consume step stays native.** `W = (tu|vw) · L2` is strided
  batched GEMMs with an inner dimension of n² = 144, about 5% of the
  GEMM work, so a visible share once the three are 10× faster.

The first evidence is cheap: synthetic rows in this driver at
20,736 × 144, inner 95,000 and one slab of 3,200, on both consumer
cards.

## What it does not show

- **The K pass's real B** in the timing tables above. Those inputs are
  synthetic, with the same distribution as `emulated-dgemm`'s. "Real B"
  has the pass's own.
- **Memory.** The probe holds 16 int8 planes per operand and 16 int32
  outputs. At gly10's 200 rows that is 364 MB of planes and 35 MB of
  outputs, against 182 MB for the fp64 operand. The runtime swap would
  stream them through a fixed workspace from `fb_core_gpu::budget`
  instead ("Where it goes"). That is the opposite of cuBLAS's emulation,
  whose scratch is outside the budget and OOMed the gly10 gradient.
- **A whole SCF.** As with `emulated-dgemm`, a single-call win has to
  survive the pass's other calls. The emulation here is per call by
  construction, so the Dgemv trap of #2225 cannot happen.
- **Optimized phases.** Every kernel is a first cut. Reconstruct does
  about 120 modular steps per entry and is 19% of the call at 8192 on
  the 3080. Reduce is bandwidth-bound and could write the planes of
  several moduli per pass. The int8 GEMM is the vendor's default
  algorithm.
