# rocBLAS fp64 defects on the gfx1200, reproduced (#4142, #4111)

Two rocBLAS faults on the RX 9060 XT (gfx1200). The tree works around both in
`core/gpu/src/device/gpu/blas.rs`. These programs are kept so that the
workarounds' bounds can be re-checked on any ROCm bump without rebuilding the
evidence. Each program uses hipBLAS only, is built by hand, and is checked or
timed against the host or against another BLAS call.

| Program | Fault | The tree's workaround |
|---|---|---|
| `issue4118_wide.cpp` | rocBLAS's own fp64 gemm writes every column of C past 2²¹ wrong and reports no error (#4118) | `WIDE`: a C of more than 2²⁰ columns runs as gemms of at most 2²⁰ columns (`GpuResources::gemm`, `gemm_strided_batched`; PR 4133) |
| `issue4104_dot.cpp` | rocBLAS serves an fp64 gemm whose C fits one 32 × 32 tile with a single workgroup that walks all of k: about 0.4 to 1.9 µs an element of k (#4104) | `ONE_TILE` and `LONG_K`: such a product at k ≥ 1024 runs as one gemv a column of C (`by_columns`; PR 4114) |

**Re-run them** after any ROCm bump in `docker/` (`ROCM_VERSION` in
`docker/Dockerfile.hip`, `docker/install-rocm.sh`), and before touching `WIDE`,
`ONE_TILE` or `LONG_K`. Both faults reproduce on ROCm 10.0.0 (TheRock:
rocBLAS 5.6, hipBLAS 3.6, hipBLASLt 1.4, HIP 7.15), measured 2026-12-17. They
were found on ROCm 7.2.4.

## Build and run

From the repository root, in the HIP devcontainer, with the card's lock taken
by `run.sh`:

```bash
experimental/rocblas_gfx1200/run.sh
```

`run.sh` does the following:
- Builds each program with `hipcc -O2 <file>.cpp -lhipblas`.
- Runs each twice: once with `ROCBLAS_USE_HIPBLASLT=0`, the tree's setting
  (#2231), which routes gemms to rocBLAS's own solutions, and once with the
  library's default, hipBLASLt's gemms.
- Writes each output to the `.out` file beside its program.

The wide check needs under 1 GB of device memory, and the dot timing about
512 MiB. The whole run takes about 3 minutes.

## `issue4118_wide`: past 2²¹ columns

The program computes `C (6 × N) = A (6 × 6) B (6 × N)` in fp64, N N, and checks
it against a host product for N = 2²¹ − 32, 2²¹, 2²¹ + 32, 2.2 M and 3.5 M. Six
rows is n_act in PC-NEVPT2's Sijr and Srsi einsums, which are what found the
fault: 3.5 M columns at L-RSB put its PC energy 0.16 Eh off on HIP.

The program also checks, at the same widths, every other rocBLAS routine the
tree calls:
- `gemm_strided_batched` with a batch of one and of three;
- `gemv` in both orientations (a sum over N, and a y of N);
- `geam` N N and transposed (an N × 6 result);
- `dgmm` from the right;
- `symm` from the left.

Every operand is uniform in [−1, 1] from fixed seeds. An element counts as off
when it differs from the host's by more than 1e-12. The exception is gemv's sum
over N, which is held to N·ε.

Measured on the gfx1200 (`issue4118_wide.out`):

| | `ROCBLAS_USE_HIPBLASLT=0` (the tree's) | default (hipBLASLt) |
|---|---|---|
| gemm, N = 2²¹ | 0 off | 0 off |
| gemm, N = 2²¹ + 32 | **192 off** (the 32 columns past 2²¹), worst 1.9 | 0 off |
| gemm, N = 2.2 M | **617,088 off**, worst 3.1 | 0 off |
| gemm, N = 3.5 M | **8,417,088 off**, worst 3.4 | 0 off |
| gemm_strided_batched, batch 1 | the same as gemm | 0 off |
| gemm_strided_batched, batch 3 | three times gemm's (576, 1,851,264, 25,251,264) | 0 off |
| gemv, geam, dgmm, symm, every N | 0 off | 0 off |

These are #4118's counts: 0 at 2²¹, 192 at 2²¹ + 32, 617,088 at 2.2 M and
8,417,088 at 3.5 M, all exact under hipBLASLt. The worst errors differ from
#4118's (1.1e-1 at 2²¹ + 32) only because the operands are different random
numbers. **Only gemm and its strided batch fail**, and `WIDE` covers both. No
other routine the tree calls fails past 2²¹, so nothing else needs a
workaround.

## `issue4104_dot`: a one-tile C with a long k

The program times a `1 × 1 × K` fp64 gemm (a dot product spelled as a gemm)
against `hipblasDdot` over the same vectors. It is #4111's program as that issue
gives it.

Measured on the gfx1200 (`issue4104_dot.out`):

| K | gemm, `ROCBLAS_USE_HIPBLASLT=0` (ms) | gemm, default (ms) | ddot (ms) |
|---|---|---|---|
| 1,024 | 0.160 | 0.925 | 0.057 |
| 16,384 | 1.90 | 10.8 | 0.058 |
| 131,072 | 15.0 | 84.3 | 0.075 |
| 1,048,576 | 118 | 683 | 0.086 |
| 4,194,304 | 721 | 3,113 | 0.72 |
| 24,295,041 | 10,173 | 46,280 | 1.8 |

The default routing reproduces #4111's numbers within noise: 0.918, 11.3, 89.9,
723 and 3,108 ms, and 47.2 s at the largest K. Under the tree's
`ROCBLAS_USE_HIPBLASLT=0` the gemm is 4 to 6 times faster than under the
default, but still 1,000 to 5,600 times slower than ddot from K = 10⁶ up. So
`by_columns` is still worth its gemvs on either routing.

**The RTX 3080, for contrast** (`issue4104_dot_cuda.cu`, the same program on
cuBLAS; `nvcc -O2 issue4104_dot_cuda.cu -lcublas`, CUDA 13; measured
2026-12-17, `issue4104_dot_cuda.out`): the 1 × 1 × K gemm runs at ddot's speed
at every K, 0.017 ms at K = 1,024 and 0.55 ms at K = 24,295,041 against ddot's
0.016 and 0.56 ms. cuBLAS splits k across the device; rocBLAS's one-workgroup
solution does not, which is the whole of #4104's gap.
