# `step_fp32_walks`: the walks backwards' gemms in fp32

The class walks backwards are the carried step's largest stage and keep a gemm
running for most of their seconds (#7114). This page times those gemms in fp32
on seeded blocks, against the one fp64 gemm a product that
[`../step_one_gemm/`](../step_one_gemm/README.md) found (#7161), and measures
the bars' error (#7700, milestone 153). It then runs the fp32 walks in the
carried step itself (#7701). The changes are patches; no crate on main is
touched.

**The answer: the saving is real, and the coupling misses its bar, so no port
as it stands.** In the step, on the RTX 3080, fp32 against the one fp64 gemm:

| | Walks, one gemm | fp32 | Saved | Computed | Gradients, largest error | Coupling, largest relative error |
|---|---:|---:|---:|---:|---:|---:|
| The L-RSB geometry, CAS(10,10), `cold` | 274.7 s | 146.4 s | **128.3 s**, 15.5 % of 827.3 s | 136.4 s | 1.4e-7 | **2.9e-6** |
| Decapentaene, CAS(10,10), `step` | 5.74 s | 4.14 s | 1.60 s, 6.0 % of 26.5 s | 1.65 s | 1.4e-7 | 1.5e-7 |
| PSB3, CAS(6,6), `step` | 1.18 s | 0.97 s | 0.21 s, 3.5 % of 5.97 s | none | 2.8e-7 | 6.8e-7 |

The bars are 1e-6 hartree/bohr on a gradient and 1e-6 relative on the coupling.
Every gradient holds. The coupling fails on the largest molecule, by 2.9 times
("The step").

On the seeded blocks, at the L-RSB geometry's shapes, with the conversion
counted:

| | RTX 3080 | gfx1200 |
|---|---:|---:|
| The step's gemms, fp64 over fp32 with its casts | **30×** (141.1 s → 4.7) | 14× (141.5 s → 10.4) |
| The slowest of the twelve largest shapes | 17× | 8× |
| A seeded walk whole, uploads included, the eleven walks | 1.5 to 34× | 1.4 to 17× |
| The walks backwards as a stage, 279.0 s, computed | **1.96×** | not computed: no step there |

- **Against the bar of 1.3×** every product passes, and so does every seeded
  walk. By class, computed, the five that hold 98.9 % of the walks' seconds
  pass (1.4 to 2.3×). Sr, Si and Sij, 1.1 % together, do not: their seconds
  are not in these gemms.
- **The bars' error** is at most 8.3e-7 of their norm on the 3080 and 1.1e-6
  on the gfx1200, every element within 3 % of the rounding bound.
- **On decapentaene's gradients** that is about 2e-8 hartree/bohr, computed; the
  step measured up to 2.4e-7, as norms ("The answers").
- **The gain belongs to these two cards.** Their fp64 runs at a small fraction
  of fp32. A GH200's does not, and there the gain is computed at under 1.3×
  ("The target cards").

## The fp32 form

`fb_mrpt::integrals`' `reverse` makes two products a call, X̄ += C̄ Y and
Ȳ += C̄ᵀ X, `q × n` with `k` terms summed into an element. Each fp64 gemm
becomes four kernels:

1. C̄ cast to fp32, **once a call**: every tile and both products read it.
2. The shared factor's run or tile of B cast, once a product.
3. The `Sgemm`, into an fp32 scratch it overwrites.
4. That scratch added onto the fp64 bar, widened exactly (`fb_recipes::axpy`).

So the sum over a walk's tiles, batches and seeds stays in fp64, and an
element carries the rounding of one gemm at a time. The scratch is C̄'s length
and twice the longest run of B, in floats: half the bytes of C̄ and of the two
slots. A batch that is not one gemm (the whole Λ) is refused; the carried step
has none.

**The bound.** Each element is held to `k ε₃₂ Σ|C̄||B|`, ε₃₂ = 2⁻²³, with k the
terms one gemm sums, a streamed tile's and not the whole block's. The two
casts, the product and the k − 1 adds each round by at most ε₃₂ / 2, so k + 2
of them stay under it. The sum is read from the same walk over absolute
values.

## The seeded walks

One warm walk each, `B_cv` and `B_vc` streamed, so both forms' seconds hold
the same uploads. Decapentaene and the L-RSB geometry have the counts, widths
and slots of the step's logged calls. Full L-RSB has those of
[`walks.md`](../step_redundancy/walks.md)'s slab counts, and its 256 MiB slot
cut for three seeds. "Largest Δ / largest" and ‖Δ‖ / ‖bar‖ are over all five
bars, against the same card's fp64 one-gemm form in the same process.

<!-- ledger.py: walks decapentaene -->

### Decapentaene, CAS(10,10)

| Walk | Batch | k | 3080: fp64, ms | fp32, ms | × | Largest Δ / largest | ‖Δ‖ / ‖bar‖ | Δ / bound | gfx1200: fp64, ms | fp32, ms | × | ‖Δ‖ / ‖bar‖ | Δ / bound | fp32 scratch, MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Srsi | 79 | 2356 | 39.16 | 4.19 | 9.3 | 2.0e-06 | 7.8e-07 | 1.8e-03 | 43.04 | 5.64 | 7.6 | 7.9e-07 | 1.6e-03 | 32 |
| SrsiT | 79 | 2385 | 47.93 | 6.50 | 7.4 | 1.0e-06 | 5.0e-07 | 1.9e-03 | 44.52 | 6.74 | 6.6 | 7.1e-07 | 3.1e-03 | 32 |
| Srs | 159 | 1590 | 23.54 | 0.81 | 29.2 | 1.4e-06 | 7.1e-07 | 8.8e-04 | 26.18 | 2.15 | 12.2 | 7.1e-07 | 8.4e-04 | 27 |
| Sijr | 79 | 2356 | 11.66 | 3.24 | 3.6 | 7.4e-07 | 3.9e-07 | 4.5e-03 | 11.98 | 3.70 | 3.2 | 6.4e-07 | 1.2e-02 | 20 |
| Sijrs | 15 | 2385 | 115.17 | 7.40 | 15.6 | 5.6e-07 | 4.5e-07 | 4.6e-04 | 125.61 | 12.31 | 10.2 | 8.7e-07 | 1.2e-03 | 62 |
| Sir1 | 159 | 2356 | 10.14 | 5.98 | 1.7 | 5.5e-07 | 3.3e-07 | 2.7e-02 | 11.32 | 6.27 | 1.8 | 6.1e-07 | 2.7e-02 | 19 |
| Sir2 | 159 | 1590 | 6.33 | 0.25 | 24.9 | 7.1e-07 | 3.7e-07 | 7.4e-03 | 6.17 | 0.75 | 8.3 | 5.5e-07 | 7.3e-03 | 19 |
| Sr | 159 | 1590 | 2.09 | 0.17 | 12.3 | 4.8e-07 | 2.9e-07 | 2.3e-02 | 2.35 | 0.56 | 4.2 | 5.2e-07 | 2.3e-02 | 18 |
| Si | 31 | 310 | 0.48 | 0.06 | 7.7 | 2.3e-07 | 1.7e-07 | 2.2e-02 | 0.50 | 0.18 | 2.8 | 2.6e-07 | 2.2e-02 | 17 |
| Sij | 31 | 310 | 1.37 | 0.11 | 13.0 | 2.6e-07 | 1.8e-07 | 1.7e-03 | 1.32 | 0.22 | 6.0 | 3.2e-07 | 4.5e-03 | 18 |
| h2e | 10 | 100 | 0.23 | 0.04 | 5.4 | 2.9e-07 | 1.8e-07 | 9.9e-03 | 0.20 | 0.09 | 2.3 | 1.8e-07 | 9.9e-03 | 17 |

<!-- end: walks decapentaene -->

<!-- ledger.py: walks lrsb-cas10 -->

### The L-RSB geometry, CAS(10,10)

| Walk | Batch | k | 3080: fp64, ms | fp32, ms | × | Largest Δ / largest | ‖Δ‖ / ‖bar‖ | Δ / bound | gfx1200: fp64, ms | fp32, ms | × | ‖Δ‖ / ‖bar‖ | Δ / bound | fp32 scratch, MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Srsi | 18 | 4320 | 169.01 | 10.27 | 16.5 | 1.7e-06 | 6.9e-07 | 8.9e-04 | 189.61 | 15.50 | 12.2 | 9.7e-07 | 1.9e-03 | 111 |
| SrsiT | 18 | 3024 | 249.49 | 122.59 | 2.0 | 5.0e-07 | 3.9e-07 | 1.7e-02 | 253.52 | 110.44 | 2.3 | 7.1e-07 | 1.6e-02 | 111 |
| Srs | 213 | 4320 | 217.04 | 6.34 | 34.2 | 8.3e-07 | 5.9e-07 | 3.7e-04 | 246.19 | 14.19 | 17.3 | 1.0e-06 | 6.3e-04 | 120 |
| Sijr | 36 | 2992 | 87.16 | 12.98 | 6.7 | 9.3e-07 | 4.7e-07 | 1.7e-03 | 87.22 | 17.21 | 5.1 | 7.7e-07 | 3.6e-03 | 95 |
| Sijrs | 2 | 3024 | 848.27 | 122.14 | 6.9 | 4.6e-07 | 4.9e-07 | 1.0e-03 | 918.21 | 137.31 | 6.7 | 7.9e-07 | 9.8e-04 | 210 |
| Sir1 | 432 | 2992 | 189.19 | 128.67 | 1.5 | 5.4e-07 | 4.2e-07 | 2.9e-02 | 183.80 | 135.23 | 1.4 | 7.0e-07 | 2.9e-02 | 99 |
| Sir2 | 432 | 4320 | 95.23 | 3.05 | 31.2 | 1.1e-06 | 6.1e-07 | 3.5e-03 | 102.70 | 7.51 | 13.7 | 9.2e-07 | 3.1e-03 | 99 |
| Sr | 432 | 4320 | 16.17 | 0.95 | 17.1 | 1.0e-06 | 5.0e-07 | 2.7e-02 | 13.77 | 2.47 | 5.6 | 8.4e-07 | 2.7e-02 | 86 |
| Si | 88 | 880 | 3.23 | 0.25 | 12.9 | 5.2e-07 | 2.5e-07 | 2.6e-02 | 3.34 | 0.61 | 5.5 | 4.0e-07 | 2.6e-02 | 85 |
| Sij | 88 | 880 | 21.52 | 0.82 | 26.2 | 5.2e-07 | 3.5e-07 | 7.6e-04 | 21.25 | 1.83 | 11.6 | 5.3e-07 | 1.5e-03 | 87 |
| h2e | 10 | 100 | 0.50 | 0.06 | 7.8 | 2.9e-07 | 1.8e-07 | 1.1e-02 | 0.42 | 0.15 | 2.7 | 1.8e-07 | 1.1e-02 | 85 |

<!-- end: walks lrsb-cas10 -->

<!-- ledger.py: walks lrsb -->

### Full L-RSB, CAS(12,12)

| Walk | Batch | k | 3080: fp64, ms | fp32, ms | × | Largest Δ / largest | ‖Δ‖ / ‖bar‖ | Δ / bound | gfx1200: fp64, ms | fp32, ms | × | ‖Δ‖ / ‖bar‖ | Δ / bound | fp32 scratch, MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Srsi | 31 | 5172 | 337.08 | 18.63 | 18.1 | 2.0e-06 | 7.3e-07 | 1.0e-03 | 380.62 | 28.84 | 13.2 | 1.0e-06 | 1.0e-03 | 154 |
| SrsiT | 31 | 2155 | 407.42 | 107.94 | 3.8 | 4.5e-07 | 4.2e-07 | 9.1e-03 | 436.63 | 110.29 | 4.0 | 6.3e-07 | 7.8e-03 | 154 |
| Srs | 216 | 5172 | 312.36 | 8.45 | 36.9 | 1.5e-06 | 7.9e-07 | 2.8e-04 | 355.52 | 20.50 | 17.3 | 1.1e-06 | 4.7e-04 | 152 |
| Sijr | 144 | 2088 | 348.34 | 39.55 | 8.8 | 5.4e-07 | 4.4e-07 | 1.5e-03 | 372.70 | 43.56 | 8.6 | 7.1e-07 | 2.9e-03 | 151 |
| Sijrs | 5 | 2155 | 1967.67 | 119.21 | 16.5 | 9.0e-07 | 8.3e-07 | 1.4e-03 | 2050.45 | 177.62 | 11.5 | 8.3e-07 | 1.5e-03 | 409 |
| Sir1 | 216 | 2088 | 109.89 | 56.14 | 2.0 | 4.4e-07 | 3.3e-07 | 2.5e-02 | 109.94 | 56.05 | 2.0 | 6.0e-07 | 2.5e-02 | 112 |
| Sir2 | 216 | 2592 | 69.53 | 2.13 | 32.6 | 9.8e-07 | 4.4e-07 | 1.0e-03 | 72.90 | 5.34 | 13.6 | 7.6e-07 | 2.7e-03 | 112 |
| Sr | 431 | 5172 | 21.57 | 1.25 | 17.3 | 4.8e-07 | 3.1e-07 | 1.8e-02 | 21.72 | 3.33 | 6.5 | 9.2e-07 | 1.7e-02 | 104 |
| Si | 87 | 1044 | 4.28 | 0.30 | 14.1 | 4.1e-07 | 2.6e-07 | 1.7e-02 | 4.96 | 0.80 | 6.2 | 4.4e-07 | 1.7e-02 | 102 |
| Sij | 87 | 1044 | 29.55 | 0.99 | 29.7 | 1.0e-06 | 4.8e-07 | 1.3e-03 | 29.75 | 2.26 | 13.2 | 5.8e-07 | 1.3e-03 | 105 |
| h2e | 12 | 144 | 0.62 | 0.08 | 7.5 | 4.1e-07 | 2.2e-07 | 8.8e-03 | 0.81 | 0.19 | 4.2 | 2.2e-07 | 8.5e-03 | 101 |

<!-- end: walks lrsb -->

**Every element is inside its bound**, the worst at 2.9 % of it on both cards.
The seeded C̄ and B are uniform in (−1, 1), so their sums cancel at random. A
real bar that cancels harder keeps the same bound and has a larger relative
error; this page does not measure one.

**The walks that gain least are those that upload most for their flops.**
Sir1 and SrsiT read the whole of B_vc or B_cv, 0.78 GB on the L-RSB geometry,
for few terms. Their fp32 passes are nearly all gather and upload.

## The products alone

GFLOP/s at q = 2578, the mean of the two products a shape stands for (C̄ as
stored and transposed). `Dgemm` is the one-gemm form itself, onto its bar.
`Sgemm` is the bare gemm. "With its casts" is all four kernels in one timing,
**with the whole of C̄'s cast charged to each product**, where a walk shares it
between them. These are the L-RSB CAS(10,10) step's twelve largest shapes by
flops.

<!-- ledger.py: products lrsb-cas10 -->

| n, k | 3080: `Dgemm` | `Sgemm` | fp32 with its casts | × | casts and add, of it | gfx1200: `Dgemm` | `Sgemm` | fp32 with its casts | × |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 180, 3024 | 332 | 13176 | 7484 | 22.5 | 43 % | 348 | 5736 | 3241 | 9.3 |
| 180, 6480 | 333 | 13355 | 7740 | 23.3 | 42 % | 351 | 5744 | 3324 | 9.5 |
| 864, 3024 | 386 | 17906 | 13406 | 34.8 | 25 % | 386 | 7611 | 5849 | 15.2 |
| 864, 5616 | 393 | 17236 | 13494 | 34.4 | 22 % | 386 | 7447 | 6028 | 15.6 |
| 864, 6480 | 386 | 18264 | 14192 | 36.7 | 23 % | 387 | 7437 | 6093 | 15.8 |
| 1584, 4320 | 383 | 19370 | 15674 | 41.0 | 20 % | 382 | 7821 | 6680 | 17.5 |
| 3024, 180 | 395 | 16785 | 6832 | 17.3 | 60 % | 378 | 8245 | 3071 | 8.1 |
| 3024, 864 | 390 | 17220 | 12120 | 31.0 | 29 % | 385 | 8321 | 5934 | 15.4 |
| 4320, 1584 | 397 | 19322 | 15052 | 37.9 | 23 % | 386 | 8323 | 6602 | 17.1 |
| 5616, 864 | 389 | 19297 | 13542 | 34.8 | 30 % | 385 | 8486 | 6129 | 15.9 |
| 6480, 180 | 364 | 16602 | 6841 | 18.8 | 59 % | 382 | 8389 | 3157 | 8.3 |
| 6480, 864 | 390 | 18672 | 13284 | 34.0 | 29 % | 386 | 8376 | 6139 | 15.9 |

<!-- end: products lrsb-cas10 -->

Full L-RSB's shapes, by the widths above:

<!-- ledger.py: products lrsb -->

| n, k | 3080: `Dgemm` | `Sgemm` | fp32 with its casts | × | casts and add, of it | gfx1200: `Dgemm` | `Sgemm` | fp32 with its casts | × |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 144, 2088 | 390 | 10332 | 5869 | 15.1 | 42 % | 338 | 4607 | 2592 | 7.7 |
| 372, 2155 | 374 | 17133 | 10764 | 28.8 | 38 % | 372 | 7550 | 4755 | 12.8 |
| 1044, 2088 | 390 | 18047 | 13394 | 34.4 | 26 % | 381 | 7503 | 5878 | 15.4 |
| 1044, 2592 | 391 | 18366 | 13862 | 35.4 | 25 % | 381 | 7505 | 5993 | 15.7 |
| 2088, 144 | 405 | 15756 | 5714 | 14.1 | 63 % | 372 | 7871 | 2613 | 7.0 |
| 2088, 1044 | 355 | 17763 | 12753 | 36.0 | 29 % | 383 | 7949 | 5956 | 15.6 |
| 2088, 5172 | 403 | 19997 | 16619 | 41.2 | 18 % | 383 | 7819 | 6764 | 17.7 |
| 2155, 372 | 396 | 17247 | 9528 | 24.0 | 45 % | 378 | 8322 | 4325 | 11.4 |
| 2155, 2155 | 404 | 17963 | 14304 | 35.4 | 21 % | 382 | 8018 | 6658 | 17.4 |
| 2592, 1044 | 394 | 18644 | 13355 | 33.9 | 29 % | 385 | 8060 | 6078 | 15.8 |
| 2592, 5172 | 422 | 20981 | 17492 | 41.5 | 17 % | 388 | 8094 | 6982 | 18.0 |
| 5172, 2088 | 405 | 20058 | 16174 | 39.9 | 20 % | 387 | 8242 | 6860 | 17.7 |
| 5172, 2592 | 413 | 21157 | 17278 | 41.8 | 19 % | 387 | 8230 | 6940 | 17.9 |

<!-- end: products lrsb -->

The conversion takes 17 to 63 % of the fp32 form on the 3080, most where n or k
is a few hundred and the arrays are large for their flops. `Dgemm` reads 332 to
397 GFLOP/s here at the step's shapes, under the 431 to 449 of
[`../step_efficiency/`](../step_efficiency/README.md)'s probe at four like
shapes; the cause was not looked for.

## The saving in the step, computed

Each logged gemm of #7161's one-gemm step on the 3080, times the seconds
measured here at its shape. Shapes under 0.01 % of the walks' flops are left
as they are. "In the step" is everything in the class's scope, measured in
that run; the gfx1200's columns take the 3080 step's calls.

<!-- ledger.py: step lrsb-cas10 -->

### The L-RSB geometry, CAS(10,10)

| Walk backwards | In the step, s | Gemms | Gflop | 3080: fp64, s | fp32, s | × | Saved, s | gfx1200: fp64, s | fp32, s | Saved, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sr backwards | 1.29 | 12 | 27 | 0.08 | 0.01 | 14.5 | 0.08 | 0.08 | 0.01 | 0.07 |
| si backwards | 1.12 | 12 | 5 | 0.00 | 0.00 |  | 0.00 | 0.00 | 0.00 | 0.00 |
| sij backwards | 0.78 | 12 | 48 | 0.12 | 0.00 | 27.7 | 0.12 | 0.13 | 0.01 | 0.12 |
| sir backwards | 4.28 | 132 | 470 | 1.31 | 0.07 | 19.5 | 1.25 | 1.34 | 0.15 | 1.19 |
| srs backwards | 4.90 | 32 | 1155 | 2.86 | 0.07 | 41.0 | 2.79 | 2.96 | 0.17 | 2.80 |
| srsi backwards | 110.04 | 3360 | 20322 | 54.56 | 2.08 | 26.2 | 52.48 | 54.40 | 4.73 | 49.67 |
| sijr backwards | 12.50 | 152 | 2070 | 5.34 | 0.16 | 33.4 | 5.18 | 5.40 | 0.35 | 5.05 |
| sijrs backwards | 144.11 | 1672 | 29806 | 76.80 | 2.26 | 34.0 | 74.54 | 77.23 | 4.97 | 72.26 |
| **all eight** | 279.02 | 5384 | 53904 | 141.08 | 4.65 | 30.4 | 136.43 | 141.54 | 10.38 | 131.16 |

The step is 669.8 s with #7161's one gemm, so 136.4 s is 20.4 % of it, and the walks go from 279.0 s to 142.6 s, 1.96×.

<!-- end: step lrsb-cas10 -->

<!-- ledger.py: step decapentaene -->

### Decapentaene, CAS(10,10)

| Walk backwards | In the step, s | Gemms | Gflop | 3080: fp64, s | fp32, s | × | Saved, s | gfx1200: fp64, s | fp32, s | Saved, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sr backwards | 1.05 | 12 | 4 | 0.01 | 0.00 | 11.6 | 0.01 | 0.01 | 0.00 | 0.01 |
| si backwards | 1.06 | 12 | 1 | 0.00 | 0.00 | 8.9 | 0.00 | 0.00 | 0.00 | 0.00 |
| sij backwards | 0.22 | 12 | 2 | 0.01 | 0.00 | 15.7 | 0.01 | 0.01 | 0.00 | 0.01 |
| sir backwards | 0.33 | 40 | 23 | 0.07 | 0.00 | 15.9 | 0.06 | 0.07 | 0.01 | 0.06 |
| srs backwards | 0.29 | 12 | 59 | 0.15 | 0.01 | 28.8 | 0.14 | 0.16 | 0.01 | 0.14 |
| srsi backwards | 1.61 | 88 | 367 | 0.92 | 0.03 | 28.7 | 0.89 | 0.97 | 0.07 | 0.90 |
| sijr backwards | 0.32 | 28 | 36 | 0.10 | 0.00 | 23.4 | 0.10 | 0.10 | 0.01 | 0.09 |
| sijrs backwards | 0.82 | 20 | 190 | 0.46 | 0.01 | 34.2 | 0.45 | 0.50 | 0.03 | 0.47 |
| **all eight** | 5.69 | 224 | 682 | 1.71 | 0.06 | 28.2 | 1.65 | 1.82 | 0.13 | 1.68 |

The step is 26.5 s with #7161's one gemm, so 1.7 s is 6.2 % of it, and the walks go from 5.7 s to 4.0 s, 1.41×.

<!-- end: step decapentaene -->

**The gemms nearly vanish, and what is left is half the stage.** Of the L-RSB
walks' 279.0 s, 138 s are not in these products: the slabs built again inside
the walks (22,936 Gflop of gemms over the same B, 43 % of these products'),
the fetches and drains, and the einsums. fp32 in `reverse` touches none of
them.

Three things pull the measured step under the 136 s:

- #7161's measured saving was 12 % under the one computed this way.
- At the probe's 431 to 449 GFLOP/s the fp64 gemms are about 123 s and the
  saving about 118 s, 18 % of the step.
- The fp32 scratch has to come out of the plan: at most 210 MiB a walk on this
  geometry. The step's plan peaks at 7.81 GiB under an 8000 MiB cap, so it
  would take rows from another claim.

## The gradient's error, computed

The answers are linear in the walks' products, so decapentaene's step was run
twice with one binary on the 3080, its products times 1 and times 2
(`FB_WALKS_SCALE`), and the difference is what they give each answer, through
the orbital source and the Z-vectors too. The error is that part's norm times
the largest ‖Δ‖ / ‖bar‖ of decapentaene's walks above.

<!-- ledger.py: share -->

| Answer | Norm | The walks' part | Share | Its error, 3080 | Its error, gfx1200 |
|---|---:|---:|---:|---:|---:|
| root 0 | 0.0705 | 0.0241 | 0.342 | 1.9e-08 | 2.1e-08 |
| root 1 | 0.3195 | 0.0292 | 0.091 | 2.3e-08 | 2.5e-08 |
| coupling | 0.7214 | 0.0830 | 0.115 | 6.5e-08 | 7.2e-08 |

<!-- end: share -->

**So about 2e-8 hartree/bohr on a gradient and 7e-8 on the coupling**, both as
norms over every component, against the 1e-6 the carried step is held to. It is
an estimate and no bound: it scales the walks' part by one relative error,
where the real error has its own direction and the bars' relative error is the
seeded arrays'. **The step's error is larger** ("The answers").

Both runs took 3 macro iterations, 9 orbital Hessian products and 544 CASSCF
sigmas. Times 1 took 6, 7 and 7 Z-vector products (state 0, state 1, h_PQ),
150 J/K passes and 26.4 s; times 2 took 11, 11 and 12, 178 and 28.3 s, since
the carried start is no longer near its answer.

## The switch off

With no switch set, `reverse` is the crate's old path bit for bit on the 3080,
checked two ways over the bars of all 33 walks (three systems, eleven walks):

- **Against the unpatched crate:** the same example built without the patch's
  source gives bars of the same FNV-1a hash of every double's bits.
- **After an fp32 pass, in one process:** the off form gives the same bits
  again, so the fp32 form leaves nothing behind.

The gfx1200 ran the second check alone, and passed it.

**With `fp32_step.patch` and the meter over it** the off path is still the
crate's, bit for bit, on the 3080. The example built from that tree, no switch
set, gives the unpatched crate's hash on all 55 walks: those 33, and PSB3's
eleven at its step's counts and widths with B_cv in whole and in half slots,
the two ways that step streams it.

## The step

One binary, two switches: `FB_ONE_GEMM` is the one fp64 gemm and
`FB_FP32_WALKS` the fp32 form, so that fp32 is not credited with the one gemm's
saving. In the tables `batched` is both off, today's crate. Every run is one
run on the RTX 3080, the meter on, from the same starts within a system.

- **The L-RSB geometry ran `one` and `fp32` alone**, 14 and 12 minutes. That
  pair is what isolates fp32. The third leg, batches to one gemm, is #7161's on
  this geometry's `step`: 61.1 s. The walks are the same in `cold` and in
  `step`, by calls and within 1 s.
- **Calls** are the device layer's, a gemm or a kernel each. An fp32 product
  makes three in place of one, and each slab one more for C̄.
- **The fp32 form takes the slabs alone.** `h2e`'s adjoint is outside the eight
  scopes and stays one fp64 gemm.

<!-- ledger.py: lrsb-cas10 cold -->

### The L-RSB geometry at SA2-CAS(10,10), `cold`

| Walk backwards | Calls, one | Calls, fp32 | s, one | s, fp32 | one − fp32, s | Computed, s |
|---|---:|---:|---:|---:|---:|---:|
| sr backwards | 1192 | 1222 | 1.28 | 1.25 | 0.03 | 0.08 |
| si backwards | 1824 | 1854 | 1.11 | 1.13 | -0.02 | 0.00 |
| sij backwards | 1560 | 1590 | 0.78 | 0.27 | 0.51 | 0.12 |
| sir backwards | 2248 | 2524 | 4.25 | 2.87 | 1.38 | 1.25 |
| srs backwards | 894 | 974 | 4.88 | 2.58 | 2.30 | 2.79 |
| srsi backwards | 9248 | 16160 | 107.38 | 56.74 | 50.65 | 52.48 |
| sijr backwards | 1177 | 1505 | 12.43 | 7.40 | 5.04 | 5.18 |
| sijrs backwards | 4061 | 7397 | 142.56 | 74.11 | 68.45 | 74.54 |
| **all eight** | 22204 | 33226 | 274.67 | 146.35 | 128.32 | 136.43 |
| **the step** | 499518 | 510342 | 827.34 | 698.48 | 128.86 |  |

- The plan's peak: 7.79 GiB one, 7.78 GiB fp32
- Its scratch region: 3.49 GiB one, 3.67 GiB fp32
- The card's sampled peak, MiB: 9425 one, 9412 fp32
- Syncs: 214906 one, 214980 fp32
- Rows the claims were granted, one gemm and fp32: EriRows 2578 and 2578 of 2578, LambdaCore 11 and 5 of 88, BMoCorners 0 and 0 of 520, BMoWhole 0 and 0 of 1, GammaStores 0 and 0 of 530, LambdaRest 0 and 0 of 442
- one. Counts: 5 CASSCF macro iterations, 25 orbital Hessian products, 522 J/K passes, 1461 sigmas in the CASSCF's CI-response solves and 7567 in the Z-vectors', 31, 31, 34 Z-vector products (state 0, state 1, h_PQ), 499518 calls, 214906 syncs. Load average at the start 2.3.
- fp32. Counts: 5 CASSCF macro iterations, 25 orbital Hessian products, 522 J/K passes, 1461 sigmas in the CASSCF's CI-response solves and 7567 in the Z-vectors', 31, 31, 34 Z-vector products (state 0, state 1, h_PQ), 510342 calls, 214980 syncs. Load average at the start 1.1.

<!-- end: lrsb-cas10 cold -->

<!-- ledger.py: decapentaene step -->

### Decapentaene SA2-CAS(10,10), `step`

| Walk backwards | Calls, batched | Calls, one | Calls, fp32 | s, batched | s, one | s, fp32 | one − fp32, s | Computed, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sr backwards | 1192 | 1192 | 1222 | 1.05 | 1.05 | 1.10 | -0.05 | 0.01 |
| si backwards | 1824 | 1824 | 1854 | 1.07 | 1.08 | 1.09 | -0.01 | 0.00 |
| sij backwards | 1560 | 1560 | 1590 | 0.43 | 0.23 | 0.13 | 0.10 | 0.01 |
| sir backwards | 2080 | 2080 | 2172 | 0.44 | 0.34 | 0.27 | 0.07 | 0.06 |
| srs backwards | 648 | 648 | 678 | 0.39 | 0.29 | 0.25 | 0.04 | 0.14 |
| srsi backwards | 772 | 772 | 972 | 2.64 | 1.62 | 0.64 | 0.98 | 0.89 |
| sijr backwards | 514 | 514 | 576 | 0.35 | 0.32 | 0.29 | 0.03 | 0.10 |
| sijrs backwards | 72 | 72 | 114 | 0.80 | 0.82 | 0.37 | 0.45 | 0.45 |
| **all eight** | 8662 | 8662 | 9178 | 7.17 | 5.74 | 4.14 | 1.60 | 1.65 |
| **the step** | 68512 | 68495 | 69069 | 27.96 | 26.53 | 25.02 | 1.51 |  |

- The plan's peak: 4.91 GiB batched, 4.91 GiB one, 4.89 GiB fp32
- Its scratch region: 1.94 GiB batched, 1.94 GiB one, 2.05 GiB fp32
- The card's sampled peak, MiB: 6413 batched, 6413 one, 6418 fp32
- Syncs: 9487 batched, 9485 one, 9494 fp32
- Rows the claims were granted, one gemm and fp32: EriRows 976 and 976 of 976, LambdaCore 31 and 31 of 31, BMoCorners 190 and 190 of 190, BMoWhole 1 and 1 of 1, GammaStores 200 and 182 of 200, LambdaRest 4 and 0 of 169
- batched. Counts: 3 CASSCF macro iterations, 9 orbital Hessian products, 150 J/K passes, 544 sigmas in the CASSCF's CI-response solves and 1500 in the Z-vectors', 6, 7, 7 Z-vector products (state 0, state 1, h_PQ), 68512 calls, 9487 syncs. Load average at the start 1.9.
- one. Counts: 3 CASSCF macro iterations, 9 orbital Hessian products, 150 J/K passes, 544 sigmas in the CASSCF's CI-response solves and 1499 in the Z-vectors', 6, 7, 7 Z-vector products (state 0, state 1, h_PQ), 68495 calls, 9485 syncs. Load average at the start 2.1.
- fp32. Counts: 3 CASSCF macro iterations, 9 orbital Hessian products, 150 J/K passes, 544 sigmas in the CASSCF's CI-response solves and 1499 in the Z-vectors', 6, 7, 7 Z-vector products (state 0, state 1, h_PQ), 69069 calls, 9494 syncs. Load average at the start 1.3.

<!-- end: decapentaene step -->

<!-- ledger.py: psb3 step -->

### PSB3 SA3-CAS(6,6), QD states 0 and 1, `step`

| Walk backwards | Calls, batched | Calls, one | Calls, fp32 | s, batched | s, one | s, fp32 | one − fp32, s | Computed, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sr backwards | 1971 | 1971 | 2016 | 0.18 | 0.18 | 0.22 | -0.04 |  |
| si backwards | 3024 | 3024 | 3069 | 0.20 | 0.20 | 0.20 | -0.00 |  |
| sij backwards | 2712 | 2712 | 2757 | 0.12 | 0.06 | 0.05 | 0.01 |  |
| sir backwards | 3624 | 3624 | 3762 | 0.16 | 0.14 | 0.12 | 0.01 |  |
| srs backwards | 1122 | 1122 | 1167 | 0.10 | 0.08 | 0.07 | 0.01 |  |
| srsi backwards | 889 | 889 | 1075 | 0.65 | 0.32 | 0.17 | 0.15 |  |
| sijr backwards | 907 | 907 | 1000 | 0.10 | 0.09 | 0.09 | 0.00 |  |
| sijrs backwards | 103 | 103 | 182 | 0.14 | 0.11 | 0.05 | 0.07 |  |
| **all eight** | 14352 | 14352 | 15028 | 1.66 | 1.18 | 0.97 | 0.21 |  |
| **the step** | 131024 | 131024 | 131700 | 6.45 | 5.97 | 5.85 | 0.12 |  |

- The plan's peak: 1.30 GiB batched, 1.30 GiB one, 1.32 GiB fp32
- Its scratch region: 292.74 MiB batched, 292.74 MiB one, 310.34 MiB fp32
- The card's sampled peak, MiB: 2764 batched, 2749 one, 2783 fp32
- Syncs: 13187 batched, 13187 one, 13187 fp32
- Rows the claims were granted, one gemm and fp32: EriRows 604 and 604 of 604, LambdaCore 19 and 19 of 19, BMoCorners 118 and 118 of 118, BMoWhole 1 and 1 of 1, GammaStores 124 and 124 of 124, LambdaRest 105 and 105 of 105
- batched. Counts: 6 CASSCF macro iterations, 48 orbital Hessian products, 371 J/K passes, 2809 sigmas in the CASSCF's CI-response solves and 4625 in the Z-vectors', 25, 25, 31 Z-vector products (state 0, state 1, h_PQ), 131024 calls, 13187 syncs. Load average at the start 2.0.
- one. Counts: 6 CASSCF macro iterations, 48 orbital Hessian products, 371 J/K passes, 2809 sigmas in the CASSCF's CI-response solves and 4625 in the Z-vectors', 25, 25, 31 Z-vector products (state 0, state 1, h_PQ), 131024 calls, 13187 syncs. Load average at the start 2.1.
- fp32. Counts: 6 CASSCF macro iterations, 48 orbital Hessian products, 371 J/K passes, 2809 sigmas in the CASSCF's CI-response solves and 4625 in the Z-vectors', 25, 25, 31 Z-vector products (state 0, state 1, h_PQ), 131700 calls, 13187 syncs. Load average at the start 2.2.

<!-- end: psb3 step -->

**The saving is the computed one**, 6 % under it on the L-RSB geometry and 3 %
under on decapentaene, both inside the issue's quarter. It is nearly all of the
step's gain too: the L-RSB run fell by 128.9 s, 0.5 s more than its walks. The
counts of iterations, products, passes and sigmas are equal in each pair.

What is left of the L-RSB walks is mostly not gemms onto the bars: 96 s of the
146 s are in the `block fetch` scopes and 37 s in the `bars drain` ones, which
hold the waits for the bus and for the slabs' own fp64 gemms.

### The plan

The fp32 scratch is counted in the plan, not allocated beside it. It is the
tail of `nevpt2_response`'s walk scratch, sized by the class that needs most at
the batch width its fp64 scratch fits. It comes on top of the walk's 1 GiB cap,
so no batch is narrower for it.

| | Scratch region, one gemm | fp32 | Rows given up | Plan's peak, one gemm | fp32 |
|---|---:|---:|---|---:|---:|
| The L-RSB geometry | 3.49 GiB | 3.67 GiB | 6 of Λ's 11 core rows on the card (188 MiB) | 7.79 GiB | 7.78 GiB |
| Decapentaene | 1.94 GiB | 2.05 GiB | 18 of 200 Γ stores, and Λ's 4 other rows | 4.91 GiB | 4.89 GiB |
| PSB3 | 293 MiB | 310 MiB | none | 1.30 GiB | 1.32 GiB |

On the L-RSB geometry the lost rows send 15.8 GB more down in the walks, 247.9 GB
against 232.1. That cost is inside the measured saving.

### The answers

Largest component and norm of each difference: hartree/bohr for a gradient, and
relative to the coupling's own largest component and norm for the coupling.

<!-- ledger.py: answers -->

| Run | Compared | Root 0, largest | Root 1, largest | Coupling, largest | Root 0, norm | Root 1, norm | Coupling, norm |
|---|---|---:|---:|---:|---:|---:|---:|
| PSB3 SA3-CAS(6,6), QD states 0 and 1, `step` | unpatched twice | 1.7e-12 | 2.2e-12 | 7.0e-10 | 3.3e-12 | 3.9e-12 | 6.2e-10 |
| PSB3 SA3-CAS(6,6), QD states 0 and 1, `step` | switch off against unpatched | 2.6e-12 | 7.8e-12 | 9.7e-10 | 5.6e-12 | 1.4e-11 | 1.0e-09 |
| PSB3 SA3-CAS(6,6), QD states 0 and 1, `step` | one gemm against batches | 1.2e-12 | 1.3e-11 | 3.4e-10 | 2.2e-12 | 2.7e-11 | 3.0e-10 |
| PSB3 SA3-CAS(6,6), QD states 0 and 1, `step` | fp32 against one gemm | 2.8e-07 | 5.2e-08 | 6.8e-07 | 3.7e-07 | 9.5e-08 | 5.2e-07 |
| Decapentaene SA2-CAS(10,10), `step` | unpatched twice | 7.4e-13 | 7.6e-13 | 4.7e-12 | 1.3e-12 | 1.4e-12 | 4.1e-12 |
| Decapentaene SA2-CAS(10,10), `step` | switch off against unpatched | 3.8e-13 | 4.8e-13 | 3.2e-12 | 8.4e-13 | 8.6e-13 | 3.1e-12 |
| Decapentaene SA2-CAS(10,10), `step` | one gemm against batches | 2.2e-13 | 3.8e-13 | 3.5e-12 | 6.8e-13 | 8.3e-13 | 3.2e-12 |
| Decapentaene SA2-CAS(10,10), `step` | fp32 against one gemm | 1.4e-07 | 8.0e-08 | 1.5e-07 | 2.4e-07 | 1.6e-07 | 1.5e-07 |
| The L-RSB geometry at SA2-CAS(10,10), `cold` | fp32 against one gemm | 1.4e-07 | 6.0e-08 | 2.9e-06 | 2.7e-07 | 1.4e-07 | 2.3e-06 |

<!-- end: answers -->

**fp32 holds the gradients and misses the coupling.** The L-RSB coupling is off
by 1.15e-6 of its 0.393 largest component. PSB3's passes with a third of its
bar to spare.

**The seeded estimate was low.** On decapentaene it gave gradient norms of 2e-8
and they are 2.4e-7 and 1.6e-7. For the coupling it gave 6.5e-8, 9e-8 relative,
and the norm is off by 1.5e-7. The cause was not settled. Two things the
estimate leaves out would each raise it:

- The walks' part of an answer is a net sum. Where the classes' bars cancel,
  each one's rounding is larger against the sum than against itself.
- z^c divides by the inactive orbital gaps, whose smallest are 6.8e-5 hartree
  here, 1.4e-4 on decapentaene and 2.5e-3 on PSB3. On PSB3 fp32 moves z^c by
  5.6e-6 of its norm and the orbital Z-vector by 1.1e-6.

Summed over the atoms every error is under 5e-12, so fp32 leaves the answers'
translational invariance as it was.

**The switch off misses its bar of 1e-12 on PSB3.** Switched off, the patched
step is within 4.8e-13 hartree/bohr of the unpatched on decapentaene's
gradients and 7.8e-12 on PSB3's. The couplings, relative, are within 3.2e-12
and 9.7e-10. The bar lies under the unpatched step's own spread on PSB3: two
runs of that binary differ by 2.2e-12 on the gradients and 7.0e-10 on the
coupling. So a whole step there cannot tell the patch from the spread, and two
other checks were made of what the patch changes:

- **The walks' bars are the crate's bit for bit** with the switch off, PSB3's
  shapes among them ("The switch off").
- **PSB3's plan is the unpatched step's.** `budget.txt` gives every buffer,
  offset, claim and row alike; only the card's and the host's readings and the
  heap's unbudgeted growth differ. Every scope of `timing.json` has the same
  count and syncs, and the SCF and the solves the same iterations. The
  unpatched binary has no meter, so its single calls were not compared.

Neither check covers the step outside the walks, and 7.8e-12 is 3.5 times the
one unpatched pair's gradient spread.

Decapentaene's plan fills the card, so it follows the free memory read at the
start: the switched-off run was granted 4 of Λ's 169 other rows and the
unpatched one none. The two unpatched runs' plans differ as well, 187 and 200
of 200 Γ stores.

## The target cards

The 3080 runs `Sgemm` 40 to 51 times as fast as `Dgemm` at the step's shapes and
the gfx1200 16 to 22 times. A data-centre card runs fp64 gemms on tensor cores:
[`../ozaki2_int8/`](../ozaki2_int8/README.md) measured 47 to 62 TFLOP/s of
`Dgemm` on a GH200, whose nominal fp32 rate is 67. No `Sgemm` was measured
there. By those numbers fp32 is at most 1.1 to 1.4× before a cast is paid, and
the casts and the add take about a fifth of the fp32 form or more on the
3080. So the gain
on the target card is computed at **under 1.3×** on the gemms. Its walks
backwards are 20.0 % of the 51.0 s step, so even if they were nothing but these
gemms, fp32 would save under 4.6 % of it, 2.4 s, computed.

## Verdict

| Row | RTX 3080 | gfx1200 | Verdict |
|---|---:|---:|---|
| The slabs' products in fp32, on a card with slow fp64, a run that asks for the coupling | 128.3 s, 15.5 % of the L-RSB `cold` run; coupling off by 2.9e-6 relative | 131.2 s, computed; no step run | **No port as it stands:** the coupling is past 1e-6 |
| The same, gradients alone | not run alone; gradients within 2.8e-7 on all three systems | no step run | **Not settled here:** the bar holds, but every run here also walked the coupling's seed. An L-RSB run without `[nac]`, one gemm and fp32, would settle its saving |
| The same on a GH200 or its like | under 1.3× on the gemms, computed from a measured `Dgemm` and a nominal fp32 rate | | **No port** by those numbers; an `Sgemm` timed there would settle it |
| Sr, Si and Sij | 0.5 s of 3.2 s on the L-RSB geometry | not run | **No gain worth its own form** |
| The one fp64 gemm (#7161, #7424) | 1.43 s on decapentaene, 0.48 s on PSB3; 61.1 s on the L-RSB `step`, #7161's | not run | **Port**, unchanged by this page: it moves no answer and needs no scratch |

## Running it

```bash
git apply experimental/step_fp32_walks/fp32_walks.patch     # at e30e0c360
# build the CMake project as step_redundancy/README.md says, then, a card each,
FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --release --locked \
  --target-dir target/cuda -p fb-mrpt --example fp32_walks \
  --features step-fp32-walks
FB_RUST_BUILD_DIR=$PWD/build-cuda cargo build --release --locked \
  --target-dir target/cuda -p fb-steps --bin fbf
cd experimental/step_fp32_walks
python3 fp32_walks.py shapes --meters <#7161's runs>
python3 fp32_walks.py run --card cuda --binary <example> walks   # and products
python3 fp32_walks.py share --binary <fbf> --starts <decapentaene's runs>
python3 fp32_walks.py table                      # exits 1 on a failed check
```

The step, `fp32_walks.patch` applied, on the RTX 3080:

```bash
git apply experimental/step_efficiency/meter.patch \
  experimental/step_fp32_walks/fp32_step.patch    # then build `fbf` as above
cd experimental/step_redundancy                   # an unpatched `fbf`'s path
python3 ledger.py run --system decapentaene --binary <unpatched>  # and psb3
cd ../step_fp32_walks
python3 fp32_step.py run --system decapentaene --form fp32 --binary <patched>
python3 fp32_step.py run --system lrsb-cas10 --form fp32 --name cold \
  --binary <patched> --lrsb ../../.temp/nevpt2/rsb/sim
python3 fp32_step.py bits --crate <crate's example> --binary <patched example>
python3 fp32_step.py table                        # exits 1 past a bar, as here
```

The L-RSB runs start from milestone 146's `converged` run on the same card.

`run` and `share` take the card's lock themselves. For the crate's own bits,
apply the patch's `mrpt/gpu/Cargo.toml` alone and build the example without
the feature. `bits`' patched example is built without it too, all three patches
applied.

| File | What |
|---|---|
| `fp32_walks.patch` | `reverse`'s two products through one function, `shared`, in three forms (the crate's batches, one fp64 gemm, that gemm in fp32), `adjoint_as` to choose one, and `FB_ONE_GEMM` and `FB_WALKS_SCALE` for the binary, which has no fp32 switch |
| `seeded.rs` | The seeded walks and products, `fb-mrpt`'s example `fp32_walks` under the patch |
| `fp32_walks.py` | The runs and the tables, over `../step_efficiency/efficiency.py` |
| `fp32_walks.json` | The rows the tables are written from |
| `fp32_step.patch` | Over `fp32_walks.patch`: the slabs' products in fp32 at `FB_FP32_WALKS=1`, and their scratch in the PC-QD walk's plan. Any other walk refuses the switch |
| `fp32_step.py` | The step's runs in each form and their tables, over `../step_redundancy/`'s harness |
| `fp32_step.json` | The rows those tables are written from |
