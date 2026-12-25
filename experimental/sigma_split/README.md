# sigma_split: a sigma's time by launch group, its gemm against its gathers

One product `σ = Hc` of `fb_ci::sigma::Sigma::apply` is, a vector at a time,
D zeroed, D gathered from c, one gemm `G = D [½ (tu|vw) | k]`, and σ taken
from G. This crate times each group at seeded singlets of CAS(10,10) and
CAS(12,12), one root and two, and sets the gemm beside the card's own gemm
and the gathers beside the card's own copy (milestone 146, #7111).

## The verdict

**The gemm bounds a sigma on both cards, at both sizes.** At CAS(12,12) it is
80 % of the sigma on the RTX 3080 and 74 % on the gfx1200. The two gathers
(the gather and the scatter) together are 18 % and 22 %.

| Lever | RTX 3080, CAS(12,12) | gfx1200, CAS(12,12) | Verdict |
|---|---|---|---|
| The gemm alone: the ceiling | 5.07× | 3.85× | The place to look |
| Its rows cut to a singlet's free coefficients, 1.89× fewer (#7121) | 1.61× (measured) | 1.74× (measured) | [`compressed.md`](compressed.md): port for a singlet; the CI solvers need a preconditioner that keeps one first |
| Its rate raised to the card's 4096³ `Dgemm` | 1.19× (computed) | 1.18× (computed) | Not settled here: no shape was tried but the library's |
| Both gathers alone: the ceiling | 1.21× | 1.28× | No port: under the quarter of a sigma #7122 asks for, at every size, root count and card (at most 22.1 %) |
| Both gathers run at the card's copy rate | 1.09× (computed) | 1.03× (computed) | No port: the same row's bound, less |

"Computed" is arithmetic on the tables below, and "measured" is
`compressed.md`'s own run.

- **The gemm is a dense one at its shape's rate.** In the sigma it runs at
  361 GFLOP/s on the 3080 and 341 on the gfx1200 at CAS(12,12), where the
  same shape on its own gives 325 and 336. It is not slowed by what is around
  it. That is 80 % of each card's 4096³ rate. Why the 3080's is faster
  inside the sigma than alone was not looked into; the two differ in C's
  leading dimension.
- **The gathers run near the copy's rate on the gfx1200 and well under it on
  the 3080.** At CAS(12,12) the gather and the scatter move 257 and 237 GB/s
  against the gfx1200's 292, and 398 and 288 against the 3080's 687. At
  CAS(10,10) the gfx1200's gather passes the copy (470 GB/s): these are bytes
  the threads ask for, and a cache serves part of them.
- **Two roots cost two of one** at CAS(12,12), on both cards: the library
  takes a block one vector at a time.

## The split

Medians of 100 calls in one process a card, one run each, beside
other sessions' builds (load 3 to 12 of 24 threads). "Less drains" is the
part's share once the drains the scopes add are taken off (see "What is
timed"). "Ceiling" is Amdahl's, `1 / (1 − share)`: the most a sigma gains
if that part cost nothing, from the measured share.

### RTX 3080 (CUDA)

| | CAS(10,10), 1 root | 2 roots | CAS(12,12), 1 root | 2 roots |
|---|---|---|---|---|
| `apply`, synced, ms | 0.818 | 1.630 | 18.120 | 36.228 |
| Gemm, ms | 0.654 | 1.307 | 14.604 | 29.209 |
| Gather, ms | 0.107 | 0.213 | 2.165 | 4.335 |
| Scatter, ms | 0.050 | 0.100 | 1.032 | 2.041 |
| Everything else (zero), ms | 0.023 | 0.046 | 0.390 | 0.779 |
| Parts' sum, ms | 0.835 | 1.665 | 18.191 | 36.364 |
| **Gemm**: share (less drains) | 78.4 % (79.9 %) | 78.5 % (79.8 %) | 80.3 % (80.5 %) | 80.3 % (80.5 %) |
| Gather: share (less drains) | 12.9 % (12.5 %) | 12.8 % (12.5 %) | 11.9 % (11.8 %) | 11.9 % (11.8 %) |
| Scatter: share (less drains) | 5.9 % (5.4 %) | 6.0 % (5.5 %) | 5.7 % (5.7 %) | 5.6 % (5.6 %) |
| Zero: share (less drains) | 2.8 % (2.2 %) | 2.8 % (2.2 %) | 2.1 % (2.0 %) | 2.1 % (2.0 %) |
| **Gather + scatter**: share (less drains) | 18.8 % (17.9 %) | 18.8 % (18.0 %) | 17.6 % (17.5 %) | 17.5 % (17.4 %) |
| Ceiling: gemm / gather + scatter | 4.63× / 1.23× | 4.65× / 1.23× | 5.07× / 1.21× | 5.08× / 1.21× |
| Gemm, GFLOP/s | 300 | 300 | 361 | 361 |
| The card's `Dgemm`, the same shape / 4096³, GFLOP/s | 304 / 447 | 297 / 447 | 325 / 449 | 324 / 450 |
| Gather / scatter, GB/s | 428 / 324 | 432 / 323 | 398 / 288 | 397 / 292 |
| The card's copy, 64 / 512 MiB, GB/s | 674 / 687 | 650 / 687 | 676 / 687 | 676 / 687 |
| Parts' sum over `apply`; a drain, µs | 1.021; 6 | 1.022; 5 | 1.004; 6 | 1.004; 6 |

### gfx1200 (HIP, the RX 9060 XT)

| | CAS(10,10), 1 root | 2 roots | CAS(12,12), 1 root | 2 roots |
|---|---|---|---|---|
| `apply`, synced, ms | 0.769 | 1.427 | 20.541 | 41.101 |
| Gemm, ms | 0.638 | 1.195 | 15.449 | 30.924 |
| Gather, ms | 0.098 | 0.194 | 3.356 | 6.715 |
| Scatter, ms | 0.076 | 0.146 | 1.255 | 2.514 |
| Everything else (zero), ms | 0.043 | 0.084 | 0.802 | 1.604 |
| Parts' sum, ms | 0.854 | 1.620 | 20.862 | 41.757 |
| **Gemm**: share (less drains) | 74.6 % (82.2 %) | 73.8 % (81.5 %) | 74.1 % (74.8 %) | 74.1 % (74.8 %) |
| Gather: share (less drains) | 11.4 % (9.3 %) | 12.0 % (10.0 %) | 16.1 % (15.8 %) | 16.1 % (15.8 %) |
| Scatter: share (less drains) | 8.9 % (6.5 %) | 9.0 % (6.5 %) | 6.0 % (6.0 %) | 6.0 % (6.0 %) |
| Zero: share (less drains) | 5.0 % (1.9 %) | 5.2 % (2.1 %) | 3.8 % (3.4 %) | 3.8 % (3.4 %) |
| **Gather + scatter**: share (less drains) | 20.4 % (15.8 %) | 21.0 % (16.4 %) | 22.1 % (21.8 %) | 22.1 % (21.8 %) |
| Ceiling: gemm / gather + scatter | 3.94× / 1.26× | 3.82× / 1.27× | 3.85× / 1.28× | 3.85× / 1.28× |
| Gemm, GFLOP/s | 308 | 329 | 341 | 341 |
| The card's `Dgemm`, the same shape / 4096³, GFLOP/s | 303 / 400 | 312 / 422 | 336 / 428 | 336 / 426 |
| Gather / scatter, GB/s | 470 / 211 | 472 / 221 | 257 / 237 | 257 / 237 |
| The card's copy, 64 / 512 MiB, GB/s | 302 / 297 | 294 / 295 | 292 / 292 | 302 / 291 |
| Parts' sum over `apply`; a drain, µs | 1.111; 28 | 1.135; 28 | 1.016; 27 | 1.016; 26 |

## Launches and bytes a sigma

The same on both cards, counted, not measured. The gemm counts as one
launch: how many the vendor's library makes inside it is not seen.

| | CAS(10,10), 1 root | 2 roots | CAS(12,12), 1 root | 2 roots |
|---|---|---|---|---|
| Rows (the packed triangle) × pairs | 31 878 × 55 | same | 427 350 × 78 | same |
| Chunks of D a vector | 1 | 1 | 4 | 4 |
| Launches: gemm + gather + scatter + zero | 1 + 1 + 1 + 1 | 2 + 2 + 2 + 2 | 4 + 4 + 1 + 4 | 8 + 8 + 2 + 8 |
| The gemm's flops, Gflop | 0.196 | 0.393 | 5.267 | 10.533 |
| The gemm's operands, GB | 0.028 | 0.057 | 0.537 | 1.074 |
| The gather: c read, D read and written, GB | 0.046 | 0.092 | 0.862 | 1.723 |
| The scatter: G and c read, σ written, GB | 0.016 | 0.032 | 0.297 | 0.595 |
| The zero: D written, GB | 0.014 | 0.028 | 0.267 | 0.533 |
| The replacement lists, both gathers, GB | 0.031 | 0.061 | 0.574 | 1.149 |

These are the bytes the threads load and store, not what reaches the card's
memory: a cache serves some of them. The lists are kept apart because they
are small tables read over and over (0.31 MB at CAS(12,12)), and no GB/s
here counts them.

## The parts

- **Gemm**: `GpuResources::gemm`, a chunk of D's rows (at most 64 MiB of D)
  by `P × (P + 1)`.
- **Gather**: `fb_ci_gather_d`, D from c.
- **Scatter**: `fb_ci_sigma_from_g`, σ from G. The library has no scatter:
  this kernel is also written as a gather, a thread owning its σ element and
  reading G over its links. It is the half of the product that puts G back
  onto the determinants, which is what the issue's word means here.
- **Zero**: D's `memset` a chunk, the only thing left over.

## What is timed

**The sigma is the library's, at commit cb212fda8** (`ci/` last changed at
3739ea4ec); `fb-ci` is not changed. `Sigma::apply` has no seam between its
launches, so `Card::split` issues them from here: the same two kernels of
`libfb_ci_kernels.so` through their C ABI, `fb-core-gpu`'s gemm and zero,
with `apply`'s arguments in its order, each under a scope that ends in a
drain of the stream. Its σ equals `apply`'s bit for bit in all eight cases.
The gemm's right factor is built here by `set_integrals`' rule, since the
library's table is private; the equal bits check that too.

**Coverage** (the ledger's bar, 5 %: the named rows against the total
measured under the same scopes): the parts sum to 0.999 to 1.000 of the scoped
sigma's wall at every size, root count and card.

**The scopes' cost.** `apply` alone drains once, and the scoped walk once a
launch, so the parts sum to more than `apply`'s own synced time by a drain
for every launch after the first. The "less drains" shares take one off every
launch, as if each cost the same.

- On the 3080 that is 5 to 6 µs a drain. The sum is 0.4 % over `apply` at
  CAS(12,12) and at most 2.2 % at CAS(10,10), so the 5 % bar holds against
  `apply` too.
- On the gfx1200 it is 26 to 28 µs: 1.6 % over at CAS(12,12), but 11 and 13 %
  at CAS(10,10), whose zero takes 43 µs in all. **There the sum misses 5 %
  against the unscoped `apply`**, and the "less drains" shares are the ones
  to read; the gemm's is the larger.
- An earlier gfx1200 run, with ten warm-up calls a case in place of a second
  of them, held the bar against `apply` and failed at CAS(10,10) the same way
  (1.08 and 1.13). This page's run replaces it.

**The layout** is `Layout::Symmetric`, the packed triangle a singlet's
solver runs on over one set for both spins, with G whole in the scratch, not
blocked. A seeded vector is any packed triangle, normalized: even under the
α↔β swap, as a singlet is, but not projected onto S = 0. A sigma's launches
and reads do not depend on the vector's values.

**The card's rates**, in the same process after each case: `Dgemm` at the
sigma's chunk × (P + 1) × P, at tight leading dimensions, 100 calls enqueued
under one drain; `Dgemm` at 4096³, 4 calls; and the device-to-device copy of
64 and 512 MiB, 100 calls, the bytes read and the bytes written both counted,
as the gathers' are.

## Running it

From the repository root, after the CMake build (`cmake --preset cuda &&
cmake --build --preset cuda`, or `hip`):

```bash
cd experimental/sigma_split
FB_RUST_BUILD_DIR=$PWD/../../build-cuda cargo build --locked --release --target-dir ../../target/cuda
cd ../..
bash -c '. devtools/lib.sh && with_gpu_card cuda target/cuda/release/split'
```

It takes no arguments and exits 1 when a σ is past 1e-10 relative of
`apply`'s or the coverage past 5 %. For the gfx1200, `hip` for every `cuda`.

## For a prototype sigma beside it

`src/lib.rs` is the harness and `src/bin/split.rs` this page's run. `Case`
is the seeded inputs, `with_card` puts them and the library's sigma on
GPU 0, `Card::apply` is the reference, `Clock` the scopes, and
`Card::gemm_rate` and `Card::copy_rate` the card's rates. `build.rs` compiles
every `kernels/*.cu`. `src/singlet.rs` and `src/bin/compressed.rs` are the
first such prototype, [`compressed.md`](compressed.md) its page.
