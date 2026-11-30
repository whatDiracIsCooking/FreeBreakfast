# multi_gpu_dsyevd — `dsyevd` over two GPUs

Can two GPUs return what one card's `dsyevd` returns, all eigenvalues
ascending and all eigenvectors, sooner? On two A100s, modestly: from an order
of about 14,000 the solver here is ahead, 1.2× at 20,000 to 23,000. The larger
gain is reach. The vendor's `dsyevd` takes orders up to 23,154 through its
32-bit workspace argument; this one ran 44,000.

Everything goes through WarpWraps' C ABI (`wwr-sys`: the runtime, BLAS and the
dense solver), so nothing names CUDA or HIP. Only CUDA was run.

## What one card's `dsyevd` spends its time on

`dsyevd-phases` and `dsyevd-blocks`, on one A100-PCIE-40GB:

| n = 16,384 | Time | Rate |
|---|---|---|
| `dsyevd`, vectors | 7.57 s | |
| `dsytrd` (to tridiagonal) | 6.46 s | 0.9 TFLOP/s |
| `dormtr` (back-transform) | 0.76 s | 11.6 TFLOP/s |
| the tridiagonal solve, by difference | 0.35 s | |
| `dgemm`, `dsyrk`, `dpotrf`, `dtrsm` | | 13 to 15 TFLOP/s |
| `dgemv` over the square | 1.6 ms | 1,310 GB/s |
| `dsymv` over one triangle | 1.6 ms | 690 GB/s |
| `dsyevd` on an already tridiagonal matrix | 7.10 s | |
| device 1 to device 0, n² doubles | 0.10 s | 20.8 GB/s |

The tridiagonalization is 85% of the time. It is level-2 work bound by memory
bandwidth, a matrix-vector product per column, and runs fifteen times below
the card's level-3 rate. That rules three designs out:

- **Sharing the back-transform.** It splits by columns with no communication,
  but it is a tenth of the time.
- **Sharing the tridiagonalization.** Two cards would each multiply half the
  trailing matrix per column. `dgemv` over a half square moves as many bytes
  as the vendor's product over one triangle, and each column adds a round trip
  between the cards, so there is nothing to gain at these orders. And a
  tridiagonalization of one's own has nowhere to go: the vendor has no
  tridiagonal eigensolver to hand its result to, and its `dsyevd` does not
  notice a tridiagonal input.
- **A two-stage reduction** (dense to band at level 3, band to tridiagonal on
  the host). The same missing tridiagonal solver, plus a bulge chase and the
  blocked application of its reflectors: MAGMA's design, not an experiment's.

What is left is the one family that ends in the vendor's `dsyevd` on smaller
dense matrices: split the spectrum, with level-3 work alone.

## The algorithm

`src/solver.rs`, one thread per card, the two exchanging device pointers and
scalars over a pair of channels:

1. **Shift and scale.** `sigma` is the middle of the widest gap among the
   central tenth of the eigenvalues of a 2,048-row principal submatrix, so
   about half the spectrum falls on each side. Sixteen power-iteration steps
   bound `||A - sigma I||`.
2. **Sign function.** `S = sign(A - sigma I)` by the dynamically weighted
   Halley iteration (QDWH, Nakatsukasa, Bai and Gygi) in its Cholesky form:
   `X <- (b/c) X + (a - b/c) (I + c X^2)^-1 X`. Each card holds half of `X`'s
   columns. Per iteration each does a `dsyrk` and two `dtrsm` on its half;
   device 0 sums the two partial `X X^T`, factors, and sends the factor back.
   The two triangles that cross are packed first, 53% of the square. The
   iteration stops when `|n - ||X||_F^2|` is below `1e-5` twice in a row.
3. **Bases.** `trace(S)` gives the two counts. Device 0 takes the projector
   `(I - S) / 2`, device 1 `(I + S) / 2`. A projector's own columns span its
   range: the `m` with the largest diagonal entries, one Cholesky-QR, one more
   product with the projector to clear what rounding left outside the range,
   and a second Cholesky-QR give an orthonormal `V`. If the chosen columns are
   near dependent (pivot ratio below `1e-6`), a random sketch replaces them.
4. **Half problems.** Each card forms `V^T A V`, runs the vendor's `dsyevd`
   on it, and multiplies the eigenvectors by `V`.

Device 0 ends with the eigenvalues below `sigma` and device 1 with those
above, so the two results side by side are `dsyevd`'s output.

`syevd` is the entry point, host to host: it reads `a`'s lower triangle and
leaves the eigenvectors in `a` and the eigenvalues in `w`. Below
`SPLIT_MIN_ORDER` (14,000), with one device, or if the split fails, it runs
the vendor's solver on device 0.

## Results

Two A100-PCIE-40GB joined by a PCIe host bridge, CUDA 13.0, random symmetric
matrices unless noted. Both columns are host to host, uploads and downloads
included.

| n | Split, two cards | Vendor, one card | Speedup |
|---|---|---|---|
| 8,192 | 1.71 s | 1.28 s | 0.75 |
| 12,000 | 3.62 s | 3.42 s | 0.94 |
| 14,000 | 5.09 s | 5.21 s | 1.02 |
| 16,384 | 7.04 s | 8.30 s | 1.18 |
| 20,000 | 12.09 s | 14.22 s | 1.18 |
| 23,000 | 17.44 s | 21.15 s | 1.21 |
| 30,000 | 36.4 s | cannot run | |
| 40,000 | 80.7 s | cannot run | |
| 44,000 | 107.1 s | cannot run | |

The other test spectra at n = 20,000: a Fock-like diagonal spread over
decades with a small random coupling (`skewed`) 13.8 s against 14.1 s, 1.03×,
with six sign iterations and halves of 10,596 and 9,404; eigenvalues in
clusters of eight (`clustered`) 13.1 s against 14.5 s, 1.10×. An uneven split
costs time twice, in the larger half's `dsyevd` and in its basis.

At 44,000 the check does not fit one card and measures every eighth
eigenpair.

Where the split's time goes at n = 23,000 (17.4 s): sign iteration 9.3 s
(five iterations), the vendor's `dsyevd` on the halves 3.0 s, bases 1.9 s,
projection 1.4 s, setup 0.7 s, back-multiplication and download 0.6 s, the
exchange of `S` 0.4 s.

### Why it is 1.2× and not 2×

The split costs about 24 n³ flops of level-3 work (17 in five sign
iterations, the rest in the two cards' bases, projections and
back-multiplications), against the 4/3 n³ of the
tridiagonalization it replaces. A fifteen-fold rate advantage buys that back
with a little to spare. Inside an iteration the cards share the `dsyrk` and
the solves, but the factorization is one card's and the other waits for it.
The ratio does not improve with n: both sides grow as n³.

It would look different on other hardware. On cards whose fp64 level-3 rate is
close to their memory-bound rate (consumer cards, with no fp64 tensor cores)
the split would lose outright.

### Reach

The vendor's `dsyevd` asks for about 4 n² doubles of workspace through an
`int`, which stops it at n = 23,154 (`dsyevd-limit`), on a card whose memory
would hold larger. The split needs each half to fit that call, so it reaches
about 44,000: at 46,000 the halves came out 22,529 and 23,471, and the larger
one was refused. Memory peaks at 2.75 n² doubles a card while it keeps its
columns of `A`, and 2.25 n² when it reads `A` from the host a second time
instead, which it does when the first does not fit. A 64-bit `syevd` in
WarpWraps' C ABI would lift the vendor's own limit to its memory, about
30,000 on these cards.

## Accuracy

Orthogonality and the eigenvalues match the vendor's (`||Z^T Z - I||_F /
sqrt(n)` about `1e-14`; eigenvalues within `5e-15` of the largest). The
residual `||A Z - Z W||_F / ||A||_F` is `1.5e-13` to `4.5e-13` against the
vendor's `1e-14`.

The cause is the first sign iteration. Its weights are the fastest for a
spectrum that may come within `0.1 / n` of the shift, and they make
`I + c X^2` a matrix of condition number about `1e7`, whose Cholesky solve
loses those digits. Starting the weights from a larger bound at n = 8,192:

| First bound | Sign iterations | Residual |
|---|---|---|
| `1e-8` | 6 | `2.2e-12` |
| `1.2e-5` (the default, `0.1 / n`) | 6 | `2.1e-13` |
| `1e-4` | 8 | `5.8e-14` |
| `1e-2` | 12 | `9.8e-15` |

`Options::weight_floor` (`--weight-floor`) is the knob done properly: the
weights never assume a bound below it, while the true bound is still tracked.
At `1e-3` it takes six iterations for five: at n = 16,384, 8.2 s for 7.5 s
and a residual of `2.6e-14` for `1.6e-13`; at n = 23,000, 19.4 s for 17.4 s
(1.09× the vendor's time, down from 1.21×) and `3.1e-14` for `1.5e-13`. It is
off by default.

The residual also depends on the spectrum: `4.8e-14` on the skewed matrix and
`1.1e-14` on the clustered one at n = 20,000, with the default weights.

## What was not done

- **More than two cards.** The split is one level, two halves. Four cards
  would split each half again, on a pair of cards each.
- **HIP.** Nothing here is CUDA-specific, but no AMD card was at hand.
- **A shift in a true gap.** The sign iteration takes one iteration fewer
  when the shift sits half a spacing from its neighbours, and finding two
  adjacent eigenvalues near the median costs more than it saves.
- **A stable first iteration.** The QR form of the first one or two
  iterations would restore the residual without `weight_floor`'s extra
  iteration, at more than twice the cost of each.

## Build and run

```bash
cmake --preset cuda                 # from the repository root
ninja -C build-cuda libwwr_capi_runtime_api.so libwwr_capi_blas.so libwwr_capi_solver.so
cd experimental/multi_gpu_dsyevd
cargo test --release                                             # host cases
cargo test --release -- --include-ignored --test-threads=1       # and the two-GPU ones
cargo run --release --bin multi-gpu-dsyevd -- 16384 23000        # split against vendor
cargo run --release --bin multi-gpu-dsyevd -- --no-single 40000
cargo run --release --bin dsyevd-phases -- 16384                 # one card's phases
cargo run --release --bin dsyevd-blocks -- 16384                 # the building blocks
cargo run --release --bin dsyevd-limit                           # the vendor's largest order
```

`build.rs` looks for the libraries under `build-cuda` or `build-hip`,
or `FB_RUST_BUILD_DIR`. `--spectrum random|clustered|skewed` picks the test
matrix, and `FB_DSYEVD_TRACE=1` prints the sign iteration's progress.

Nothing in ctest or either gate runs cargo here. This directory is checked by
hand only.

## Files

| File | What |
|---|---|
| `src/solver.rs` | The split, `syevd`, `syevd_split`, `syevd_single`, `Options`, `Timings` |
| `src/device.rs` | `Gpu` (a stream, a BLAS and a solver handle on one device), `Buffer`, `View`, and the BLAS and solver calls used |
| `src/check.rs` | Residual and orthogonality of a result, on device 0 |
| `src/host.rs` | Test matrices, and the lower-to-upper fill |
| `src/main.rs` | `multi-gpu-dsyevd`, the comparison |
| `src/bin/` | `dsyevd-phases`, `dsyevd-blocks`, `dsyevd-limit`, the measurements above |
| `tests/split.rs` | Host cases, and four that need two GPUs |
