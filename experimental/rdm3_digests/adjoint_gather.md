# The adjoints' transposed gather over the tile's own links (#4208)

Section 7.2 of the acceleration page, on `rdm3_adjoint` and
`trans_rdm3_adjoint`, by `src/bin/adjoint_gather.rs` and
`kernels/adjoint_gather.cu`. It ran on the H100 of `baseline.md` (sm_90,
CUDA 13.0, driver 580.196.11) with the card's lock held. The inputs are the
harness's at CAS(10,10) and CAS(12,12), N_α = N_β: the even random vector
and its ket, the random `(tu|vw)`, and the random bars on dm3, f3ca and
f3ac. The real inputs are decapentaene's CAS(10,10) root and L-RSB's
SA2-CAS(12,12) roots 0 and 1, with the size's random `(tu|vw)` and bars.
The tiles are the adjoints' 512 MiB: 20 at CAS(10,10), and 535
(`rdm3_adjoint`) and 532 (`trans_rdm3_adjoint`) at CAS(12,12).

## What runs

Each adjoint is `fb_ci::rdm`'s, launch for launch and at the same tile,
except for the transposed gather:

- fb-ci's own kernels, called by their C ABI names: the gather of R and
  L2 (`fb_ci_rdm3_gather`), the consume's copy of the integrals, and the
  wedge's, fdm2's and the integrals' adjoints.
- The tile's gemms, copied from fb-ci's private `digest_adjoint`,
  `consume_w` and `consume_adjoint`.
- In place of `fb_ci_rdm3_gather_adjoint`, `fb_adjoint_gather`.

`fb_ci_rdm3_gather_adjoint` runs one thread for each determinant J of the
whole vector, every tile. Each thread walks J's own lists and adds only
the K inside the tile. `fb_adjoint_gather` is the forward
`rdm3_gather_kernel` run backwards. It has one thread for each pair (link
e of K's own, tile determinant K), with K fastest, and launches the α
links and then the β links. Where the forward read `ket[M]` into
`R[tu, K]` and `bra[J]` into `L2[pqrs, K]`, this adds `R̄[tu, K]` onto
`r_y[M]` and `L2̄[pqrs, K]` onto `l2_y[J]`. The adds are fp64 `atomicAdd`s,
since threads share targets. A warp's reads of R̄ and L2̄ are coalesced,
in the column where the forward wrote them.

For one vector, both targets are the vector's bar. For the transition,
`r_y` is the ket's bar and `l2_y` the bra's, so one pass over the links
replaces today's two launches a tile (R̄ alone, then L2̄ alone).

## Compare

The bar is 1e-10 relative to each tensor's max norm. All the compares
below are from one run (`adjoint_gather --size 10 --size 12 --real
<decapentaene> --real <L-RSB>`), against the harness's reference
(`reference::rdm3_adjoint` and `reference::trans_rdm3_adjoint`):

| Case | `vector_bar` | `eri_bar` | `bra_bar` | `ket_bar` |
|---|---|---|---|---|
| Random even, CAS(10,10) | 3.9e-15 | 0 | 4.1e-15 | 6.1e-16 |
| Decapentaene CAS(10,10), root 0 (transition: root 0, random ket) | 2.4e-15 | 0 | 4.2e-15 | 3.2e-16 |
| Random even, CAS(12,12) | 7.0e-15 | 0 | 6.2e-15 | 6.3e-16 |
| L-RSB CAS(12,12), root 0 (transition: roots 0 and 1) | 6.4e-15 | 0 | 4.4e-15 | 5.8e-16 |
| L-RSB CAS(12,12), root 1 | 6.9e-15 | 0 | | |

The worst is 7.0e-15. `eri_bar` is bitwise equal to the reference's,
since nothing upstream of it changed. Decapentaene has one root, so its
transition uses the harness's random ket. Its `bra_bar`, which depends on
the ket alone, is therefore the random case's to roundoff, and its
`ket_bar` is the one that reads the real vector.

## Seconds and link visits

The transposed gather's GPU time comes from one `nsys profile -t cuda` run
of `adjoint_gather --size N --build adjoint|trans --profile`, one call,
summed over the two `gather_kernel` instances. The call is `Card::timed`'s
synced wall time with no profiler attached, from the compare run. The
first call and the second are both given, since the reference call in the
same process ran first.

"Link words read" counts the words of the transposed gather's walk. Today,
each tile walks every determinant's α and β lists (84 words at
CAS(12,12), 60 at CAS(10,10)), and for L2 the second hop's list after
each first link. That is `tiles · n_det · (passes · 84 + 84²)`, with two
passes for the transition. Here, the walk covers each tile determinant's
own first links and their second hops, `n_det · (84 + 84²)`, once per
call.

| Transposed gather | (10,10) baseline | (10,10) here | (12,12) baseline | (12,12) here |
|---|---|---|---|---|
| `rdm3_adjoint`, ms | 26.9 | 3.3 | 4 472.6 | 101.6 |
| `trans_rdm3_adjoint`, ms | 26.7 | 3.3 | 4 451.8 | 100.1 |
| Launches a call, `rdm3_adjoint`; `trans_rdm3_adjoint` | 20; 40 | 40; 40 | 535; 1 064 | 1 070; 1 064 |
| Link words read, `rdm3_adjoint` | 4.65e9 | 2.32e8 | 3.26e12 | 6.10e9 |
| Link words read, `trans_rdm3_adjoint` | 4.73e9 | 2.32e8 | 3.28e12 | 6.10e9 |

| The call, ms (calls 1, 2) | (10,10) reference, this run | (10,10) here | (12,12) reference, this run | (12,12) here |
|---|---|---|---|---|
| `rdm3_adjoint`, random even | 207.0 | 135.1, 135.0 | 8 865.3 | 4 495.3, 4 496.2 |
| `rdm3_adjoint`, decapentaene / L-RSB root 0 | 160.8 | 137.1, 137.1 | 8 852.5 | 4 484.0, 4 483.2 |
| `trans_rdm3_adjoint`, random even | 44.9 | 21.4, 21.3 | 5 120.4 | 770.9, 771.1 |
| `trans_rdm3_adjoint`, decapentaene / L-RSB | 45.0 | 21.4, 21.4 | 5 122.2 | 770.7, 770.9 |

At CAS(12,12) the gather is 44× faster in both adjoints. `rdm3_adjoint`'s
call drops 8.85 s → 4.49 s (1.97×) and `trans_rdm3_adjoint`'s drops 5.12 s →
0.77 s (6.6×). The 207.0 ms reference at CAS(10,10) is the process's
first `rdm3_adjoint`, so it includes cuBLAS's first-use cost; the later
reference calls in the run are 160.8 ms, and `baseline.md`'s is 155.9.

The gather now makes 6.1e9 atomic adds a call at CAS(12,12), one per link
word, in about 100 ms. That is about 60 G adds/s, and it reads L2̄'s
141.6 GB once at about 1.4 TB/s. What remains of `rdm3_adjoint` at
CAS(12,12) is the gemms: the consume and its transpose with cuBLASLt's
split-K reduces (about 2.1 s of kernel time over 545 700 launches) and
the digests (1.16 s).

## Two more savings of §7.2, counted and not built

Both figures come from the `rdm3_adjoint` profile above. The digest gemms
are told apart by shape and duration: each tile has seven equal-flop
gemms, the forward `dm3 += L2 Rᵀ` and two transposes (`L2̄ += acc̄ B`,
`B̄ = acc̄ᵀ L2`) for each of dm3's bar and the two raw f3 bars.

1. **Pass in the dm3 the builders already hold.** `rdm3_adjoint` rebuilds
   dm3 tile by tile, using one forward digest gemm a tile, only so that
   `fb_ci_rdm3_eri_adjoint` can read it after the last tile. If the
   caller passed in the dm3 from its `rdm3`, the adjoint would drop
   those gemms and dm3's zero.
   - CAS(12,12): 535 gemms, 2 · n² · n⁴ · n_det = 5.10 TFLOP, **162.9 ms**
     of kernel time.
   - CAS(10,10): 20 gemms, 0.13 TFLOP, **6.3 ms**.
   - The gather of R and L2 stays, because the transposed digests read
     both.
2. **Skip the f3 rows that the wedge's transpose zeroes.**
   `rdm3_wedge_raw_adjoint_kernel` writes zero to every raw bar element
   `(i, c, j, b, d, e)` with i < j. Those are n(n−1)/2 · n² of the n⁴
   columns `(i, c, j, b)` of each raw bar, as the digest reads it: 9 504
   of 20 736 at CAS(12,12) (45.8 %), and 4 500 of 10 000 at CAS(10,10).
   Both transposes of the two raw-bar digests could skip them (`acc̄ B`'s
   zero output columns, and `acc̄ᵀ L2`'s zero share of the contraction).
   That is 4 of the 7 digest gemms.
   - CAS(12,12): the three `L2̄ += acc̄ B` gemms a tile take 573.4 ms and
     the three `B̄ = acc̄ᵀ L2` take 418.8 ms. Two thirds of those at
     45.8 % is **303 ms**, and 9.35 TFLOP.
   - CAS(10,10): 20.0 ms and 10.8 ms, giving **9.2 ms**.
   - For a fixed `(i, c)` the nonzero columns are contiguous, j ≤ i,
     `(i + 1) n` of them. The skip is therefore n² narrower gemms a
     digest, or one pack of the raw bar's kept columns per call.

Together, at CAS(12,12), these two would take about 0.47 s more off
`rdm3_adjoint`'s 4.49 s. Neither applies to `trans_rdm3_adjoint`, which
has no f3 bars and no forward digest.

The run's logs and `.nsys-rep` files are not committed. HIP was not run.
