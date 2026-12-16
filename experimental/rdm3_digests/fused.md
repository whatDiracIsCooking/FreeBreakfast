# `rdm3` through Φ̃: one-hop gathers and one fused gemm a tile (#4207)

Levers 3 and 4 of the acceleration page on `rdm3`, by `src/bin/fused.rs`
and `kernels/fused.cu`, run on the H100 of `baseline.md` (sm_90,
CUDA 13.0, with the card's lock held). The inputs are the same: CAS(10,10)
and CAS(12,12) with N_α = N_β, the harness's random `(tu|vw)`, the even
random vector, and the real roots of decapentaene's CAS(10,10) and
L-RSB's SA2-CAS(12,12). Spin folding (lever 1, #4205), pair packing
(lever 2) and column compaction (lever 5, #4209) are not used here. Every
determinant is walked and L2 keeps its `n⁴` rows.

## What runs

Once a vector:

1. D = ⟨c|E_pq|J⟩ is built by fb-ci's `fb_ci_rdm_gather_d`.
   `fb_fused_phi` turns it into Φ[J, pq], `n²`-double rows, and into
   Φ⁺[J, x ≥ y] = Φ[J, xy] + Φ[J, yx], which is column-major over the
   `T = n(n+1)/2` pairs.
2. `fb_fused_eri_pairs` packs `(wu|xy)` over w ≥ u and x ≥ y into a
   T × T matrix, and `fb_fused_pair_index` maps each string to its link
   for each pair rs, or to −1.
3. One gemm gives Φ̃ = Φ⁺ · (wu|xy), `n_det × T` (78 columns at
   CAS(12,12)).

Per tile of K, as three launches. #4209's compaction can sit between the
first two.

4. `fb_fused_gather_b` builds B[K] = [R | W_ca | W_ac], `3 n²` doubles.
   One warp takes a determinant and walks its own α links and then its β
   links. A link a⁺_p a_q|K⟩ = s|J⟩ adds s c_J to R[qp],
   s Φ̃[J, (u p)] to W_ca[q, u] for every u, and s Φ̃[J, (t q)] to
   W_ac[t, p] for every t. These are fb-ci's two consumes, one hop each:
   W_ca[t, u, K] = Σ (ki|uj) ⟨K|E_tj E_ki|c⟩ and W_ac[t, u, K] =
   Σ (ik|jt) ⟨K|E_ju E_ik|c⟩. Each output element always takes the same
   lane, so its sum runs in link order in shared memory.
5. `fb_fused_gather_l2` builds L2[K, rs, pq] = Σ s Φ[J, pq]. It takes the
   α link of K with pair rs and then the β one, both found through the
   pair index. One thread computes one element, pq fastest, so a warp
   reads a contiguous run of one of Φ's 144-double rows and writes a
   contiguous run of L2. Every element is written once, so the tile is
   never zeroed.
6. One gemm adds B · L2ᵀ into `Out`, which is `3 n² × n⁴` (72 MiB at
   CAS(12,12)). It reads L2 once instead of fb-ci's five times.

After the last tile, `fb_fused_scatter` moves Out's columns (rs n² + pq)
into dm3, f3ca and f3ac. Then fb-ci's `fb_ci_rdm3_fdm2` and
`fb_ci_rdm3_wedge` run per order, as `rdm3` runs them. W_ca's rows are
(t, u) = (f, a) and W_ac's are (a, f), which are fb-ci's orders, so
nothing past the scatter is transposed.

## Correct: 45 compares, all within 1e-10

In one run (`fused --size 10 --size 12 --real <decapentaene> --real
<L-RSB>`), each of dm3, f3ca and f3ac was compared with the harness's
`reference::rdm3` at the 64 MiB tile. The compare is `max |got − want| /
max |want|` with a bar of 1e-10, and it covered five vectors (the random
vector at both sizes, decapentaene, and L-RSB's two roots) at each of the
three tile widths. All 45 compares passed. The largest error was
1.24e-14, and every CAS(10,10) one was under 3e-15. That fits a reordered
fp64 sum. The log ends `fused: all compares ok`.

## Counts a call

From the shape, as `rdm3_counts` gives them. The tile is B and L2,
`3 n² + n⁴` doubles a determinant. The bin prints these counts.

| | CAS(10,10) | CAS(12,12) |
|---|---|---|
| Width at 64 MiB / 256 MiB / 1 GiB | 814 / 3 257 / 13 030 | 396 / 1 585 / 6 340 |
| Tiles at each width | 79 / 20 / 5 | 2 156 / 539 / 135 |
| Launches at each width: 7 once, 3 a tile, 5 after | 249 / 72 / 27 | 6 480 / 1 629 / 417 |
| Baseline launches at 64 MiB: gathers, gemms and the consume | 78 × 2 + 234 + 8 580 + 4 | 2 140 × 2 + 6 420 + 333 840 + 4 |
| Tile written: B and L2 | 5.2 GB | 144.6 GB |
| Tile read back, by the one gemm | 5.2 GB (baseline 25.6) | 144.6 GB (baseline 711.1) |
| Fused gemm, 2 · 3n² · n⁴ · n_det | 0.38 TFLOP | 15.30 TFLOP |
| Φ̃ gemm, 2 · T² · n_det | 0.4 GFLOP | 10.4 GFLOP |
| Memory outside the tile: D, Φ, Φ⁺, Φ̃, Out, pairs, index, fdm2 | 173 MiB | 2 961 MiB |

The baseline's fixed scratch is `2 n⁴` doubles (0.3 MiB at CAS(12,12)).
This one holds about 3 GB more at CAS(12,12): D and Φ at 983 MB each, and
Φ⁺ and Φ̃ at 532 MB each. D is dead once Φ is written and Φ⁺ once Φ̃ is,
so a port that aliases them, or that builds Φ directly in rows, needs
Φ + Φ̃ (1.5 GB). That is a port question, like `state.rs`'s spans.

## Seconds

Each phase is its kernels' GPU time in ms from one `nsys profile -t cuda`
run of `fused --size N --tile T --profile`, one call each. The call is
the synced wall time from the acceptance run (call 1; call 2 beside it
where it differed). The baseline columns are `baseline.md`'s 64 MiB
`rdm3`.

**CAS(12,12)**

| Phase | Baseline 64 MiB | 64 MiB | 256 MiB | 1 GiB |
|---|---|---|---|---|
| Once a vector: D, Φ / Φ⁺, Φ̃ gemm, pairs, index | — | 0.9 + 9.4 + 0.5 + 0.0 = 10.8 | 10.8 | 10.8 |
| B = [R, W_ca, W_ac], one hop (replaces the consume) | consume 1 530.9 | 107.4 | 28.7 | 15.7 |
| L2 from Φ's rows (baseline: R and L2, two hops) | gather 357.0 | 164.6 | 116.7 | 109.5 |
| The gemm(s) | digests 812.5 (3 a tile) | 447.7 (1 a tile) | 361.0 | 330.4 |
| Scatter, fdm2, wedge | 8.5 | 0.05 + 0.6 + 7.9 = 8.6 | 8.6 | 8.9 |
| Kernels, summed | 2 708.9 | 739.1 | 525.8 | 475.3 |
| **The call** | **3 156.5** | **742.2** | **526.2** (549.4) | **476.5** (503.5) |
| Against the baseline | 1× | 4.3× | 6.0× | 6.6× |
| Fused gemm rate | 18.8 TFLOP/s | 34.2 | 42.4 | 46.3 |

**CAS(10,10)**

| Phase | Baseline 64 MiB | 64 MiB | 256 MiB | 1 GiB |
|---|---|---|---|---|
| Once a vector | — | 0.05 + 0.23 + 0.02 = 0.3 | 0.3 | 0.3 |
| B, one hop | consume 33.1 | 2.7 | 0.8 | 0.6 |
| L2 from Φ's rows | gather 11.4 | 6.0 | 4.2 | 3.8 |
| The gemm(s) | digests 20.3 | 8.7 | 8.4 | 8.3 |
| Scatter, fdm2, wedge | 3.6 | 3.3 | 3.3 | 3.3 |
| Kernels, summed | 68.4 | 20.9 | 17.1 | 16.3 |
| **The call** | **111.4** | **21.2** | **17.1** | **16.3** |
| Against the baseline | 1× | 5.3× | 6.5× | 6.8× |

Each real vector took what the random one did, within 0.5 % at every
width (decapentaene 21.3 / 17.2 / 16.4 ms, L-RSB's roots 743–745 /
526–528 / 477 ms). The build is dense over the determinants.

## What it says

- **The consume is gone.** Its 333 840 launches and 1.53 s at CAS(12,12)
  become one warp-per-determinant gather a tile. That gather costs 107 ms
  at 64 MiB, where 396 warps a tile cannot fill the card, and 16 ms at
  1 GiB.
- **The call is its kernels.** The sum is within 2 % of the call at every
  width, against 86 % of the baseline's call at CAS(12,12) and 61 % at
  CAS(10,10), so the launch gaps went with the small gemms.
- **The gemm is now the cost**: 60 % of the call at 64 MiB and 69 % at
  1 GiB. Its flops are the baseline's three digests (15.3 TFLOP), but one
  `432 × 20 736 × width` gemm a tile runs at 34 to 46 TFLOP/s against the
  three `144 × 20 736 × width` ones at 18.8. Pair packing (lever 2) and
  spin folding (#4205) are what reduce the flops from here.
- **L2's gather is next**, at 110 to 165 ms. It writes 144.6 GB, about
  1.3 TB/s at 1 GiB and 40 % of the card's HBM bandwidth. Compaction
  (#4209) writes less of it.
- **Tile width (lever 4).** 64 MiB to 256 MiB gives 1.41×, and 256 MiB to
  1 GiB gives 1.10× more. At 1 GiB, the walk's span, the tile is 6 340
  determinants. Beyond 256 MiB most of the gain is the gemm's rate and
  B's occupancy. The tile is 64 MiB, 256 MiB or 1 GiB on top of the
  fixed part above. Aliasing `state.rs`'s spans is the port's question.
- At 256 MiB and 1 GiB the second call in a process ran 4 to 6 % slower
  than the first (549 against 526 ms, 503 against 477) for every vector,
  and the 64 MiB calls did not. The kernels and their order are the
  same, so this was not looked into. The tables give call 1 and call 2.

The run's logs and `.nsys-rep` files are not committed. HIP was not run.
