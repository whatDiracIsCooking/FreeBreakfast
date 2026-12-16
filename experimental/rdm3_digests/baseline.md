# The H100 baseline of `rdm3`, `trans_rdm3` and their adjoints

Today's `fb_ci::rdm` builds, at e760d93d, run by `src/bin/baseline.rs` on
one NVIDIA H100 80GB HBM3 (sm_90, CUDA 13.0, driver 580.196.11, the
card's lock held), CAS(10,10) and CAS(12,12) with N_α = N_β, the
harness's random inputs (`random_inputs`: an even unit vector, an even
ket for the transitions, `(tu|vw)` with its eightfold symmetry, random
bars on dm3, f3ca and f3ac), at the steps' tiles: `RDM3_TILE_BYTES`
(64 MiB, 822 determinants at CAS(10,10), 399 at CAS(12,12)) for `rdm3`
and `trans_rdm3`, and the adjoints' 512 MiB for `rdm3_adjoint`,
`trans_rdm3_adjoint` and the gradient path's `rdm3` (its own row).

Each phase is its kernels' GPU time in ms from one `nsys` run of one
call (`baseline --size N --build NAME --profile` under
`nsys profile -t cuda`), summed by kernel: the gather is
`rdm3_gather_kernel`, the transposed gather `rdm3_gather_adjoint_kernel`,
fdm2 and the wedge their kernels and their adjoints'; the digests are the
`n² × n⁴ × width` gemms and the consume the `width × n × n²` ones, told
apart by their launch counts, which are `rdm3_counts`' (for the adjoints,
the gemms over 50 µs a launch against those under it, cuBLASLt's split-K
reduces with the small ones). The call is its synced host wall time
(`Card::timed`), the second of the run's two calls (the first, beside it
in the run's log, includes cuBLAS's first-use cost at CAS(10,10): 130 ms
against 111 for `rdm3`). The counts are `rdm3_counts` and
`trans_rdm3_counts`, which carry to the RTX 3080's table in
`docs/nevpt2.md` ("Measured", #3698); its "after" column is beside each
H100 one.

| `rdm3`, 64 MiB tile | Counts a call, CAS(10,10); CAS(12,12) | (10,10) 3080 | H100 | (12,12) 3080 | H100 |
|---|---|---|---|---|---|
| The gather of R and L2 | 63 504; 853 776 determinants walked, 78; 2 140 tiles, the tile's 5.23; 144.6 GB written | 30 | 11.4 | 796 | 357.0 |
| The digests, `dm3 += L2 Rᵀ` and `f3 += L2 Wᵀ` | 234; 6 420 gemms, each `n² × n⁴ × width` | 1 239 | 20.3 | 40 266 | 812.5 |
| The consume, both orders | 8 580; 333 840 gemm launches | 134 | 33.1 | 10 932 | 1 530.9 |
| fdm2 and the wedge, once | 4 launches | 4 | 3.6 | 9 | 8.5 |
| Kernels, summed | | | 68.4 | | 2 708.9 |
| **The call** | the tile's 25.6; 711.1 GB read back | **1 409** | **111.4** | **52 271** | **3 156.5** |

| `rdm3`, 512 MiB tile (the gradient path's) | CAS(10,10); CAS(12,12) | (10,10) H100 | (12,12) H100 |
|---|---|---|---|
| The gather | 10; 268 tiles | 7.0 | 177.3 |
| The digests | 30; 804 gemms | 18.1 | 455.3 |
| The consume | 1 100; 41 808 gemm launches | 8.6 | 265.4 |
| fdm2 and the wedge | 4 launches | 3.5 | 8.5 |
| **The call** | | **39.0** | **971.7** |

| `trans_rdm3`, 64 MiB scratch | Counts a call, CAS(10,10); CAS(12,12) | (10,10) 3080 | H100 | (12,12) 3080 | H100 |
|---|---|---|---|---|---|
| The gather of R and L2 | 63 504; 853 776 determinants, 77; 2 119 tiles, 5.13; 142.6 GB written | 30 | 10.6 | 788 | 356.2 |
| dm3's digest | 77; 2 119 gemms | 408 | 4.3 | 13 291 | 281.4 |
| dm1's and dm2's gemvs | 154; 4 238 | 10 | 2.4 | 287 | 73.4 |
| **The call** | the tile's 10.3; 285.2 GB read back | **426** | **18.1** | **14 685** | **735.1** |

The adjoints have no 3080 row; their tiles are the 512 MiB cap's, 20 at
CAS(10,10) and 535 (`rdm3_adjoint`, with the f3 bars) and 532
(`trans_rdm3_adjoint`) at CAS(12,12):

| `rdm3_adjoint` | Launches (10,10); (12,12) | (10,10) H100 | (12,12) H100 |
|---|---|---|---|
| The gather of R and L2 | 80; 2 140 | 7.3 | 196.1 |
| The digests, forward (dm3's) and transposed (`L2̄ += acc̄ B`, `B̄ = acc̄ᵀ L2`) | 159; 3 745 gemms | 37.3 | 1 154.9 |
| The consume and its transpose, with the split-K reduces | 14 203; 545 700 | 64.6 | 2 164.6 |
| The transposed gather, onto the vector's bar | 20; 535 | 26.9 | 4 472.6 |
| The wedge's, fdm2's and the integrals' adjoints, once | 6 | 0.4 | 0.8 |
| Device zeros and copies | 91; 2 154 | 2.3 | 46.8 |
| **The call** | | **155.9** | **8 781.6** |

| `trans_rdm3_adjoint` | Launches (10,10); (12,12) | (10,10) H100 | (12,12) H100 |
|---|---|---|---|
| The gather of R and L2 | 80; 2 128 | 7.3 | 195.0 |
| dm3's transposed digest, `L2̄ = dm3̄ R` and `R̄ = dm3̄ᵀ L2` | 60; 1 596 gemms | 8.7 | 423.4 |
| The transposed gather, R̄ onto the ket and L2̄ onto the bra | 40; 1 064 | 26.7 | 4 451.8 |
| Device zeros and copies | 31; 543 | 2.0 | 44.8 |
| **The call** | | **44.9** | **5 124.7** |

**Real vectors beside the random one** (`baseline --real PATH`, `rdm3`
at the 64 MiB tile, the same random `(tu|vw)`, since a run writes no
active-space integrals; the first call in its process):

| Vector | Call, ms | max \|dm3\|, \|f3ca\|, \|f3ac\| | dm1 trace − N |
|---|---|---|---|
| Random even, CAS(10,10) | 129.9 (first), 111.4 (second) | 2.52, 15.5, 14.4 | −5.0e-14 |
| Decapentaene π CAS(10,10), its CASSCF root | 118.4 | 7.66, 52.7, 45.3 | 8.9e-15 |
| Random even, CAS(12,12) | 3 194.3 (first), 3 156.5 (second) | 2.52, 15.9, 14.2 | −1.8e-14 |
| L-RSB SA2-CAS(12,12), root 0 | 3 207.1 | 7.76, 55.3, 47.6 | −6.2e-14 |
| L-RSB SA2-CAS(12,12), root 1 | 3 203.4 | 7.60, 53.7, 46.3 | 4.3e-14 |

A real vector costs what a random one does: every build is dense over
the determinants, so its time depends on the shape alone.

## What changed rank against the 3080

- **The digests are no longer the cost of `rdm3` at the step's tile.**
  They are 61 and 50 times faster than on the 3080 (18.8 TFLOP/s at
  both sizes, 2 × n² × n⁴ × n_det × 3 flops), while the consume's
  launch-bound gemms (4 µs each) are only 4 and 7 times faster. At
  CAS(12,12) the consume is 57 % of the kernels' time, the digests
  30 % and the gather 13 %, against 77 % digests on the 3080. At CAS(10,10)
  it is the same order: consume 48 %, digests 30 %, gather 17 %.
- **Kernels are not the whole call.** Their sum is 61 % of `rdm3`'s call
  at CAS(10,10) and 86 % at CAS(12,12). The gaps between 8 580 and 333 840
  small launches are the rest. The 512 MiB tile, at an eighth of the
  launches, makes the same call 2.9 and 3.2 times faster (39.0 and
  971.7 ms), and its digests run at 33.6 TFLOP/s at CAS(12,12), half
  the card's FP64 tensor peak.
- **`trans_rdm3`'s gather now outweighs its digest** at CAS(12,12):
  356 ms against 281, where the 3080's digest was 17 times its gather.
- **The adjoints are their transposed gathers.** One thread a
  determinant, each walking every link in series, is 51 % of
  `rdm3_adjoint` and 87 % of `trans_rdm3_adjoint` at CAS(12,12):
  4.47 and 4.45 s. That is the forward gather's old shape, before
  #3698 made it one thread a link. After it, `rdm3_adjoint`'s 545 700
  consume launches are the next 25 %.

## The checks the run makes

Every build was called twice in the run, and the second call's outputs
were compared with the first's at a bar of 0 by `compare`. Nothing is
atomic and every sum has a fixed order, so the bar is exact, and every
output came out at `0.000e0`. The even and odd vectors' dm1, from
`trans_rdm3` at bra = ket, trace to N within 1e-12. The bar is the
roundoff of a sum over 63 504 and 853 776 unit-weighted squares. The
runs measured 5e-15 to 6e-14. The logs are the run's own and are not
committed.

HIP was not run.
