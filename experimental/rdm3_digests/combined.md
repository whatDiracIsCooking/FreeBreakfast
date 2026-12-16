# `rdm3` and `trans_rdm3` with every lever (#4210)

Levers 1 to 5 of the acceleration page in one `rdm3` and one `trans_rdm3`,
by `src/bin/combined.rs` and `kernels/combined.cu`, each lever a switch.
The run is on the H100 of `baseline.md` (sm_90, CUDA 13.0, the card's lock
held), with the harness's inputs: CAS(10,10) and CAS(12,12) with
N_α = N_β, its random `(tu|vw)`, the even random vector and its even ket,
and the real roots of decapentaene's CAS(10,10) and L-RSB's SA2-CAS(12,12).

## What runs

Once a vector, as `fused.md` describes: D of the bra (`fb_ci_rdm_gather_d`),
Φ and Φ⁺ (`fb_fused_phi`), the pair index (`fb_fused_pair_index`), and for
`rdm3` the integrals' pairs and Φ̃ = Φ⁺ (wu|xy) in one gemm. Φ and Φ̃ keep
every determinant's row: a link from a triangle element reaches any
determinant.

Per tile of columns:

1. **B by one hop** (lever 3). `combined_gather_b` is `fb_fused_gather_b`
   with column k set to triangle element `begin + k` (lever 1, spin_fold's
   order) and the column scaled by √2 off the diagonal. For `trans_rdm3`
   it writes R alone, `n²` rows from the ket: there is no W.
2. **Compaction** (lever 5), at 1e-13 on `max |B[K, :]|`:
   `fb_compact_columns` for `rdm3`, and for `trans_rdm3`'s n²-row B
   `combined_compact_columns`, the same three kernels with the row length
   as an argument. The host reads the kept count, one sync a tile.
3. **L2 by one hop, wedge rows only** (lever 2). `combined_gather_l2` is
   `fb_fused_gather_l2` over the triangle (or the kept list), and it writes
   only the rows (pq) ≥ (rs), 10 440 of 20 736 at n = 12. The rows are in
   rs-major order, so a warp still reads one contiguous run of a Φ row.
   **#4206's pack is gone**: the gather writes the packed rows itself, and
   no full L2 is ever written.
4. **One gemm a tile**, `Out += B L2ᵀ`: `432 × 10 440 × width` for `rdm3`,
   `144 × 10 440 × width` for `trans_rdm3`.

After the last tile, `combined_scatter` moves Out's rs-major columns into
pair_wedge's pq-major packed tensors. `pair_wedge_dm2` traces dm2 from the
packed dm3 and `pair_wedge_rebuild` unpacks dm3. For `rdm3`,
`fb_ci_rdm3_fdm2` takes each order's fdm2 from the whole dm3 and the
rebuild unpacks f3ca and f3ac. For `trans_rdm3`, `pair_wedge_dm1` gives dm1
from dm2, so no gemv runs.

**Each switch off.**

- Lever 1 off walks every determinant.
- Lever 2 off writes L2's whole `n⁴` rows. `rdm3` then ends with
  `fb_fused_scatter`, fdm2 and `fb_ci_rdm3_wedge`. `trans_rdm3` packs its
  scattered dm3 once with `pair_wedge_pack` to trace dm2 and dm1.
- Lever 3 off is the two-hop build at the same tile width: `fb_rdm3_fold_gather`,
  then `pair_wedge_pack`, a digest per output, and for `rdm3` fb-ci's consume
  (its `consume_w`, copied as `pair_wedge.rs` copies it). Compaction needs
  lever 3's B, so it is off too.
- Lever 4 off is the steps' 64 MiB tile.
- Lever 5 off drops the compaction.

## Which levers apply to `trans_rdm3`

| Lever | `trans_rdm3` |
|---|---|
| 1, spin fold | Applies. bra and ket have the same parity: both even here, as the bin checks. |
| 2, pair wedge | Applies to dm3. dm2 and dm1 are traced from the packed dm3, so there is no gemv. |
| 3, Φ / one-hop / fused gemm | The one-hop gathers apply: L2 from the bra's Φ, R from the ket. There is no W, so nothing to fuse, and no Φ̃. The digest is still one gemm a tile, now NT on k-major tiles. |
| 4, wide tile | Applies. |
| 5, compaction | Applies on R's columns (`combined_compact_columns`). |

## Correct: 162 compares, all within 1e-10

The acceptance run was `combined --size 10 --size 12 --real
<decapentaene> --real <L-RSB>`. It covers nine cases: `rdm3` of the random
even vector at both sizes, of decapentaene's root and of L-RSB's roots 0
and 1, and `trans_rdm3` from the random even vector to its ket at both
sizes, from decapentaene's root to the random even ket, and from L-RSB's
root 0 to root 1. Each case ran in all six configurations, two calls each.
Every output of the second call was compared with the harness's
`reference::rdm3` or `reference::trans_rdm3` at the steps' 64 MiB tile,
by `max |got − want| / max |want|` against a bar of 1e-10.

All 162 compares passed (dm3, f3ca, f3ac; dm1, dm2, dm3). The largest error
was 1.40e-14, decapentaene's f3ca with the fold off, and every other one was
under that. That is a reordered fp64 sum. The log ends `combined: all
compares ok`. Every tile at 1e-13 kept all its columns, on the real vectors
as on the random one, as #4209 found.

## Seconds a call

**The call** is the synced wall time of call 1 (`Card::timed`) from the
acceptance run, on the random even vector. Call 2 was within 0.5 %, and
so was every real vector at its size, so this run shows no second-call
slowdown. The reference is the same run's `reference::rdm3` or
`trans_rdm3` call.

| Call, ms | `rdm3` (10,10) | `rdm3` (12,12) | `trans_rdm3` (10,10) | `trans_rdm3` (12,12) |
|---|---|---|---|---|
| Reference, 64 MiB (`baseline.md`) | 115.0 | 3 135.7 | 23.1 | 735.2 |
| Every lever (compaction on) | 6.5 | 173.9 | 4.2 | 117.7 |
| **Compaction off (the headline)** | **5.7** | **167.4** | **3.9** | **113.6** |
| Against the reference | 20× | **18.7×** | 5.9× | **6.5×** |
| Best single lever (`fused.md` 1 GiB; `spin_fold.md`) | 16.3 | 476.5 | 9.1 | 367.8 |

Compaction off is faster at every size, so it is the headline.

**Each lever's marginal share** is the call with that lever switched off,
less the call with every lever on (compaction on, 173.9 ms and 117.7 ms at
CAS(12,12)). The `×` column is how much slower the call is with it off.

| Lever off | `rdm3` (12,12) ms | × | (10,10) ms | `trans_rdm3` (12,12) ms | × | (10,10) ms |
|---|---|---|---|---|---|---|
| 1, spin fold | 317.6 (+143.7) | 1.83 | 10.5 | 206.5 (+88.8) | 1.75 | 7.2 |
| 2, pair wedge | 279.9 (+106.0) | 1.61 | 11.5 | 171.7 (+54.0) | 1.46 | 5.4 |
| 3, Φ / one-hop / fused gemm | 416.2 (+242.3) | 2.39 | 14.5 | 167.3 (+49.6) | 1.42 | 6.2 |
| 4, wide tile (64 MiB) | 238.3 (+64.4) | 1.37 | 7.6 | 164.9 (+47.2) | 1.40 | 5.5 |
| 5, compaction | 167.4 (−6.5) | 0.96 | 5.7 | 113.6 (−4.1) | 0.97 | 3.9 |

Lever 3 is `rdm3`'s largest share and lever 1 is `trans_rdm3`'s. Each of
the four exact levers costs 1.4× to 2.4× when it is switched off, and the
shares are not additive. Compaction keeps every column, so it buys nothing
and costs its flags, scan and per-tile sync: 6.5 ms (3.9 %) and 4.1 ms
(3.6 %).

## Phases against `baseline.md`

Each phase is its kernels' GPU time in ms from one `nsys profile -t cuda`
run per configuration and build (`combined --size N --config KEY --build
B --profile`, one call each), summed by kernel. The count beside a phase
is its launches.

**`rdm3`, CAS(12,12)**

| Phase | Baseline 64 MiB | all | no-compact | no-fold | no-wedge | no-fused | narrow |
|---|---|---|---|---|---|---|---|
| Tiles (width) | 2 140 (399) | 35 (12 345) | 35 | 70 (12 345) | 68 (6 340) | 101 (4 265) | 555 (771) |
| Once a vector: D, Φ / Φ⁺, Φ̃ gemm, pairs, index | — | 10.8 | 10.8 | 10.8 | 10.8 | 0.0 | 10.8 |
| B, one hop (no-fused: the consume) | consume 1 530.9 | 6.6 | 6.6 | 12.7 | 7.8 | 127.1 (15 756 gemms) | 29.1 |
| Compaction: flags + scan + pack | — | 5.3 | — | 10.6 | 7.0 | — | 26.4 |
| L2, one hop (no-fused: two-hop gather 88.0 + pack 29.2) | gather 357.0 | 64.1 | 63.5 | 110.0 | 78.6 | 117.2 | 72.1 |
| The gemm(s) | digests 812.5 | 85.3 | 85.7 | 170.9 | 165.2 | 145.5 (303) | 88.0 |
| Scatter, dm2, fdm2, rebuild (no-wedge: fb-ci's wedge) | 8.5 | 0.7 | 0.7 | 0.7 | 8.6 | 0.6 | 0.7 |
| Kernels, summed | 2 708.9 | 172.8 | 167.3 | 315.7 | 278.0 | 390.5 | 227.1 |
| **The call** | **3 156.5** | **173.9** | **167.4** | **317.6** | **279.9** | **416.2** | **238.3** |

**`trans_rdm3`, CAS(12,12)**

| Phase | Baseline 64 MiB | all | no-compact | no-fold | no-wedge | no-fused | narrow |
|---|---|---|---|---|---|---|---|
| Tiles (width) | 2 119 (403) | 34 (12 681) | 34 | 68 | 67 (6 428) | 100 (4 285) | 540 (792) |
| Once a vector: D, Φ, index | — | 10.3 | 10.3 | 10.3 | 10.3 | — | 10.3 |
| R, one hop | (in the gather) | 3.7 | 3.7 | 7.5 | 4.6 | — | 19.3 |
| Compaction | — | 3.0 | — | 5.9 | 3.5 | — | 11.6 |
| L2, one hop (no-fused: two-hop gather 87.9 + pack 29.3) | gather 356.2 | 64.1 | 63.5 | 110.0 | 78.6 | 117.2 | 71.6 |
| dm3's gemm | digest 281.4 | 36.1 | 36.1 | 72.1 | 73.9 | 48.9 | 41.1 |
| dm1's, dm2's gemvs (here: scatter, traced, and the rebuild) | 73.4 | 0.05 | 0.05 | 0.05 | 0.05 | 0.03 | 0.05 |
| Kernels, summed | | 117.2 | 113.6 | 205.8 | 171.0 | 166.1 | 153.9 |
| **The call** | **735.1** | **117.7** | **113.6** | **206.5** | **171.7** | **167.3** | **164.9** |

At CAS(10,10), every lever on, the kernels sum to 5.96 ms (`rdm3`) and
4.13 ms (`trans_rdm3`), and 5.60 and 3.90 with compaction off. The
largest phases are the L2 gather (2.5 ms) and the gemm (2.2 ms; 0.9 ms for
`trans_rdm3`). The other configurations' sums are 10.4 / 11.3 / 13.7 /
7.1 ms for `rdm3` and 7.1 / 5.3 / 6.2 / 5.2 ms for `trans_rdm3`, in the
order no-fold, no-wedge, no-fused, narrow.

**Counts at CAS(12,12), every lever on.**

- **The columns.** 427 350 triangle elements against 853 776
  determinants, in 35 tiles of 12 345, the page's "width up to ≈ 12 300".
  `trans_rdm3` takes 34 tiles of 12 681.
- **L2.** The tiles write 35.7 GB of it in all, against the baseline's
  144.6 GB. The gemm reads it back once, against the baseline's 711.1 GB.
- **The fused gemm.** 3.86 TFLOP (2 · 432 · 10 440 · 427 350), against the
  baseline's three digests' 15.30. It runs at 45.2 TFLOP/s.
  `trans_rdm3`'s is 1.29 TFLOP at 35.6 TFLOP/s.
- **Launches.** The profile counts 117 kernel launches for `rdm3`, not
  counting the zeros: 5 once a vector, 3 a tile and 7 after the tiles.
  Compaction adds 3 a tile, for 222. `trans_rdm3` makes 109. The
  baseline makes 342 544.

## Memory

From the bin's lines, in MiB: what the configuration holds outside the
tile, plus the tile. The outputs are not counted.

| Configuration | `rdm3` (12,12) | `trans_rdm3` (12,12) | `rdm3` (10,10) | `trans_rdm3` (10,10) |
|---|---|---|---|---|
| all | 2 962 + 1 065 | 2 408 + 1 038 | 174 + 1 081 | 132 + 1 044 |
| **no-compact (the headline)** | **2 962 + 1 024** | **2 407 + 1 024** | **174 + 1 024** | **131 + 1 024** |
| no-fold | 2 962 + 1 065 | 2 408 + 1 038 | 174 + 1 081 | 132 + 1 044 |
| no-wedge | 2 961 + 1 045 | 2 419 + 1 031 | 173 + 1 054 | 135 + 1 034 |
| no-fused | 35 + 1 024 | 11 + 1 024 | 12 + 1 024 | 4 + 1 024 |
| narrow | 2 962 + 66 | 2 408 + 65 | 174 + 68 | 131 + 65 |

The fixed part at CAS(12,12) is `fused.md`'s: D and Φ at 983 MB each, and
Φ⁺ and Φ̃ at 532 MB each. D is dead once Φ is written, and Φ⁺ once Φ̃ is.
Aliasing them would leave Φ + Φ̃, about 1.5 GB, which is a port question.
`trans_rdm3` holds D, Φ and Φ⁺ (`fb_fused_phi` writes Φ⁺, which it never
reads). It needs Φ alone, 983 MB. With compaction on, the packed B (41 MiB
for `rdm3`) adds to the tile.

## What it says

- **`rdm3` at CAS(12,12) takes 167 ms against 3 136 ms**, which is 18.7×.
  That is 2.85× faster than the best single lever (fused at 1 GiB,
  477 ms). `trans_rdm3` takes 114 ms against 735 ms (6.5×), which is 3.2×
  faster than the fold alone (368 ms).
- **The pipeline is two phases now.** The fused gemm is 51 % of `rdm3`'s
  kernel time (85.7 ms), and the L2 gather is 38 % (63.5 ms). For
  `trans_rdm3` the gather is first, at 56 %, and the gemm 32 %. Everything
  else is under 11 ms.
- **The wedge gather is the next cost.** It writes 35.7 GB in 64 ms, about
  560 GB/s, against `fused.md`'s 1.3 TB/s for the whole L2. Its grid still
  spans every `(rs, pq)` and idles the threads with pq < rs, so half the
  grid does no work. A grid over the wedge's rows alone is the obvious
  next step.
- **Folding halves everything that walks the columns**: 1.83× and 1.75×.
  **The wedge** halves the gemm and the L2 writes, and its rebuild costs
  under 1 ms: 1.61× and 1.46×. **Lever 3** is worth the most for `rdm3`
  (2.39×), where it removes 15 756 consume gemms. For `trans_rdm3` (1.42×)
  it replaces the two-hop gather, its zeroing and the pack (117.2 ms) with
  the one-hop R and L2 (67.2 ms), and its digest takes 36.1 ms where the
  two-hop one took 48.9.
- **The wide tile buys 1.37× and 1.40×.** At 64 MiB the B gather and the
  compaction flags run on 771-wide tiles that cannot fill the card.
- **Compaction keeps 100 % of columns and costs 3.6 to 3.9 %**, as #4209
  found alone. The switch stays, off by default.

The run's logs and `.nsys-rep` files are not committed. HIP was not run.
