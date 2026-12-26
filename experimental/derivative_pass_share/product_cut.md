# The fit's product cut along k

The derivative pass's fit forms X = Ã B̃ᵀ, `n_aux × n_aux` from two
`n_aux × k` arrays, k = n_mo² (280 900 at L-RSB). On an H100 one gemm over
all of k ran at half the rate of 4131-column chunks (`README.md`, "`fit`").
This page measures the cut at ten widths and six aux counts on the
workstation's two cards (milestone 146, #7112).

## The verdict

**No port. The tree's cut, at most 16 384 columns a gemm, stays.**

| Lever | RTX 3080 | gfx1200 | Verdict |
|---|---|---|---|
| Today's cut (`DEVICE_CHUNK` = 16 384) against one gemm | 0.96 to 1.05× the time at 256 aux and up | 1.00× | Keep: it costs at most 5 % here and saved 40 % on the H100 |
| A narrower cut, 4096 | 0.99 to 1.05× the one gemm; at most 4.7 % over 16 384 | 1.00 to 1.01× | Not settled here: neither card gains. An H100 run of both widths in one process would settle it |
| Under 4096 | up to 1.36× (2048 at 256 aux) | up to 1.03× | No port |

**The width to use is a range: at least 4096 and at most 16 384 columns.**

- **The upper end comes from the H100**, the only card seen to slow down on
  a long k: 0.759 s whole, 0.455 s at 16 384, 0.361 s in production's 4131.
  Neither card here has that fault, so neither can move this end.
- **The lower end comes from the 3080.** From 4096 up, a cut costs at most
  5 % at 256 aux and more. Below that, single shapes fall off with no
  pattern: 2048 loses 35 % at 256 aux and 5 % at 2578, and 512 runs 3.8
  times slower at 128 aux.
- **Neither end is a card's best width.** The 3080's best is 16 384 at 512
  and 2578 aux, and no cut at all at 1024 and 1600. The gfx1200 has none:
  its widths from 4096 up are within 1 %.
- **Memory agrees with a cut.** The fit solves a chunk of the partner in a
  buffer of `n_aux × width`: 338 MB at 16 384 and L-RSB's 2578 aux, 84 MB at
  4096.

**There is little left to win on these cards.** On L-RSB at CAS(8,8) the
3080's product is 26.4 s of a 692 s step (3.8 %, #7110's run). That is 424
GFLOP/s, in chunks of about 4131, against 454 for a square gemm of the same
flops: reaching the square's rate would save 0.3 % of the step (computed).

**The gfx1200 shows no large-gemm cliff in fp64.**
`../mixed_precision_gemm/README.md` found one in fp16 inputs and fp32
accumulation from 8192 up. Here the square stays at 434 to 435 GFLOP/s from
2624³ to 12 288³, and the product at 2578 aux at 425 to 428.

## The tables

Median milliseconds a product, GFLOP/s, and the time over the one gemm's.
k = 280 900 throughout. The first column's number in brackets is the gemms a
product makes. One run a card.

### RTX 3080 (CUDA)

| Width (gemms) | n_aux 128 | n_aux 256 | n_aux 512 | n_aux 1024 | n_aux 1600 | n_aux 2578 |
|---|---|---|---|---|---|---|
| **one gemm** (1) | 22.7 ms, 405 | 84.9 ms, 434 | 338.5 ms, 435 | 1301.8 ms, 452 | 3172.1 ms, 453 | 8552.7 ms, 437 |
| 131 072 (3) | 30.5 ms, 302 (1.344×) | 84.9 ms, 434 (1.000×) | 337.5 ms, 436 (0.997×) | 1306.4 ms, 451 (1.004×) | 3179.7 ms, 452 (1.002×) | 8536.5 ms, 437 (0.998×) |
| 65 536 (5) | 30.6 ms, 301 (1.346×) | 84.9 ms, 434 (1.000×) | 338.2 ms, 435 (0.999×) | 1325.5 ms, 444 (1.018×) | 3187.3 ms, 451 (1.005×) | 8509.2 ms, 439 (0.995×) |
| 32 768 (9) | 30.7 ms, 300 (1.351×) | 85.0 ms, 433 (1.001×) | 338.2 ms, 436 (0.999×) | 1322.6 ms, 445 (1.016×) | 3204.6 ms, 449 (1.010×) | 8430.6 ms, 443 (0.986×) |
| 16 384 (18) | 25.5 ms, 361 (1.122×) | 85.9 ms, 429 (1.012×) | 324.4 ms, 454 (0.958×) | 1366.5 ms, 431 (1.050×) | 3267.6 ms, 440 (1.030×) | 8425.5 ms, 443 (0.985×) |
| 8 192 (35) | 25.8 ms, 357 (1.134×) | 86.8 ms, 424 (1.023×) | 328.0 ms, 449 (0.969×) | 1365.8 ms, 431 (1.049×) | 3267.0 ms, 440 (1.030×) | 8427.6 ms, 443 (0.985×) |
| 4 096 (69) | 27.5 ms, 335 (1.211×) | 88.7 ms, 415 (1.044×) | 339.8 ms, 433 (1.004×) | 1366.2 ms, 431 (1.049×) | 3268.4 ms, 440 (1.030×) | 8428.8 ms, 443 (0.986×) |
| 2 048 (138) | 28.0 ms, 328 (1.234×) | 115.0 ms, 320 (1.355×) | 340.3 ms, 433 (1.005×) | 1368.5 ms, 430 (1.051×) | 3270.4 ms, 440 (1.031×) | 8957.4 ms, 417 (1.047×) |
| 1 024 (275) | 23.0 ms, 400 (1.014×) | 85.8 ms, 429 (1.010×) | 341.1 ms, 432 (1.008×) | 1369.5 ms, 430 (1.052×) | 3275.4 ms, 439 (1.033×) | 8633.1 ms, 432 (1.009×) |
| 512 (549) | 86.5 ms, 106 (3.809×) | 86.7 ms, 424 (1.022×) | 342.9 ms, 430 (1.013×) | 1373.8 ms, 429 (1.055×) | 3284.5 ms, 438 (1.035×) | 8673.5 ms, 430 (1.014×) |
| The square of the same flops | 1664³: 457 | 2624³: 457 | 4160³: 456 | 6656³: 452 | 8960³: 454 | 12288³: 454 |

`Dgemm` at 4096³: 450 GFLOP/s.

### gfx1200 (HIP, the RX 9060 XT)

| Width (gemms) | n_aux 128 | n_aux 256 | n_aux 512 | n_aux 1024 | n_aux 1600 | n_aux 2578 |
|---|---|---|---|---|---|---|
| **one gemm** (1) | 30.1 ms, 305 | 90.3 ms, 408 | 343.7 ms, 428 | 1358.5 ms, 434 | 3329.3 ms, 432 | 8727.3 ms, 428 |
| 131 072 (3) | 30.2 ms, 305 (1.001×) | 89.9 ms, 409 (0.996×) | 343.6 ms, 429 (1.000×) | 1358.1 ms, 434 (1.000×) | 3326.4 ms, 432 (0.999×) | 8732.8 ms, 428 (1.001×) |
| 65 536 (5) | 30.2 ms, 304 (1.003×) | 89.8 ms, 410 (0.995×) | 343.6 ms, 429 (1.000×) | 1358.2 ms, 434 (1.000×) | 3328.3 ms, 432 (1.000×) | 8730.1 ms, 428 (1.000×) |
| 32 768 (9) | 30.2 ms, 305 (1.000×) | 89.9 ms, 410 (0.995×) | 343.7 ms, 428 (1.000×) | 1358.1 ms, 434 (1.000×) | 3330.2 ms, 432 (1.000×) | 8735.5 ms, 427 (1.001×) |
| 16 384 (18) | 30.2 ms, 304 (1.003×) | 90.0 ms, 409 (0.997×) | 343.9 ms, 428 (1.000×) | 1358.4 ms, 434 (1.000×) | 3329.6 ms, 432 (1.000×) | 8717.6 ms, 428 (0.999×) |
| 8 192 (35) | 30.4 ms, 302 (1.009×) | 90.2 ms, 408 (0.999×) | 344.1 ms, 428 (1.001×) | 1359.3 ms, 433 (1.001×) | 3331.4 ms, 432 (1.001×) | 8733.6 ms, 428 (1.001×) |
| 4 096 (69) | 30.2 ms, 305 (1.001×) | 90.6 ms, 406 (1.003×) | 345.3 ms, 426 (1.005×) | 1361.3 ms, 433 (1.002×) | 3332.9 ms, 432 (1.001×) | 8753.0 ms, 427 (1.003×) |
| 2 048 (138) | 30.4 ms, 303 (1.007×) | 92.3 ms, 399 (1.023×) | 345.1 ms, 427 (1.004×) | 1361.3 ms, 433 (1.002×) | 3335.9 ms, 431 (1.002×) | 8733.7 ms, 428 (1.001×) |
| 1 024 (275) | 31.0 ms, 297 (1.028×) | 91.6 ms, 402 (1.014×) | 344.3 ms, 428 (1.002×) | 1362.5 ms, 432 (1.003×) | 3342.1 ms, 430 (1.004×) | 8749.6 ms, 427 (1.003×) |
| 512 (549) | 32.2 ms, 286 (1.068×) | 93.1 ms, 396 (1.031×) | 347.0 ms, 424 (1.010×) | 1369.0 ms, 430 (1.008×) | 3357.4 ms, 428 (1.008×) | 8782.4 ms, 425 (1.006×) |
| The square of the same flops | 1664³: 403 | 2624³: 434 | 4160³: 435 | 6656³: 435 | 8960³: 434 | 12288³: 434 |

`Dgemm` at 4096³: 434 GFLOP/s.

**The small counts are not a molecule's.** 128 and 256 aux functions go with
some 25 to 50 orbitals, so a k of 600 to 2700, which no width from 4096 up
cuts. They are in the table to show where a gemm's shape alone matters. With about five
aux functions an orbital, a 16 384 cut first acts near 640 aux.

## The check

Every cut product is within 1e-10 of the one gemm's, as max |Δ| over max |X|:
at most 1.3e-14 on the 3080 and 4.7e-14 on the gfx1200. The bar is k · ε ≈
6e-11 for reordered fp64 sums.

## What is timed

- **Operands.** Ã and B̃ are seeded uniform in [-1, 1). They lie in one
  device buffer, 8.6 GB on the 3080 and 11.7 GB on the gfx1200. Each is
  `n_aux × 280 900` doubles: 0.29, 0.58, 1.15, 2.30, 3.60 and 5.79 GB.
- **An overlap at 2578 aux on the 3080.** Two operands of 5.79 GB do not fit
  its 10 GB, so there B̃ starts 136 089 columns after Ã in the same buffer
  and the two share columns. The gemm still reads 11.6 GB. Every other case,
  and the gfx1200's 2578, has them apart.
- **A time** is a whole product, its gemms enqueued back to back, from a
  drained stream to one drain. Medians of 5 rounds, 3 past 1024 aux, after a
  round that is not timed. A round runs every width once, so a drift of the
  clock falls on all of them.
- **The square** is `Dgemm` at n³ of the same flops, n to the nearest 64, one
  call after an untimed one.
- **The load** was 5 to 6 of 24 threads at the start of each run, and 12 at
  the end of the 3080's, from builds beside it.

**Not measured.** `DEVICE_CHUNK` also cuts the fit's triangular solves, which
ran faster whole on the H100 (0.84 against 1.32 s). A narrower product need
not narrow them: the product's gemm can be cut inside the solve's chunk.

## Running it

After the CMake build, from the repository root:

```bash
cd experimental/derivative_pass_share
FB_RUST_BUILD_DIR=$PWD/../../build-cuda cargo build --locked --release \
    --bin store --target-dir ../../target/cuda
cd ../..
bash -c '. devtools/lib.sh && with_gpu_card cuda \
    target/cuda/release/store product 8.6'
```

The last argument is the operands' device memory in GB. For the gfx1200, `hip`
for every `cuda` and `product 11.7`. It exits 1 when a product is past the
bar. A card takes about 10 minutes.
