# Lever 2: the pair wedge, `(pq) ≥ (rs)` before the digests

`src/bin/pair_wedge.rs` and `kernels/pair_wedge.cu` (#4206), run on the one
NVIDIA H100 80GB HBM3 (sm_90, CUDA 13.0, driver 580.196.11, the card's
lock held) at CAS(10,10) and CAS(12,12), N_α = N_β, against `fb_ci::rdm`'s
builds as the harness calls them (`reference::rdm3` and
`reference::trans_rdm3`, the 64 MiB `RDM3_TILE_BYTES` tile). The lever
runs alone, over every determinant: it is not stacked on the spin fold.

## What it does

Every digest is `L2 Xᵀ` with L2's composite pairs `(pq, rs)` as its rows,
`X` being R for dm3 and W for the f3s. The commutator
`[E_pq, E_rs] = δ_qr E_ps − δ_ps E_rq` gives every row `(ab) < (cd)` from
the row `(cd, ab)`:

```text
T[ab, cd, tu] = T[cd, ab, tu] − δ_da Y[cb, tu] + δ_cb Y[ad, tu]
```

Here `Y[ab, tu] = ⟨E_ab X_tu⟩` is dm2 for dm3, and each order's fdm2 for
its f3. That is the identity `fb_ci_rdm3_wedge` already applies on the
first index's order, `p < r`. The wedge applies it on the composite
pair's order instead, which covers 10 440 of 20 736 rows at n = 12 (5 050
of 10 000 at n = 10), where `p ≥ r` covers 11 232.

- **Per tile**, `fb_ci_rdm3_gather` writes R and the whole L2 as it does
  today. The consume still reads every row: `W[a, f, K]` contracts the
  first pair against every `(x f)`. `pair_wedge_pack` then copies the
  wedge's rows into a packed tile, `pq (pq + 1) / 2 + rs`, and dm3's digest
  and the two f3 digests each run as one gemm over the packed rows. The
  consume's gemms are `fb_ci`'s, as `spin_fold.rs` copies them.
- **After the last tile**, `pair_wedge_dm2` takes dm2 from the packed dm3
  alone. It traces the middle pair, `Σ_t dm3[pq, tt, rs] = N dm2[pq, rs]`,
  and reads each term from the wedge. The swapped terms' commutator
  remainder is `dm2[pq, rs]` itself times `[q > p] − [p > q]`, so
  `dm2 = S / (N − [q > p] + [p > q])`. `pair_wedge_rebuild` unpacks dm3
  with that dm2. `fb_ci_rdm3_fdm2` takes each order's fdm2 from the whole
  dm3, and the rebuild unpacks each f3 with its fdm2. That last step stands
  in for `fb_ci_rdm3_wedge`: the reference takes its `p < r` rows from the
  `p > r` ones, and the wedge does the same and also takes the `p = r,
  q < s` rows through the same identity.
- **`trans_rdm3`** runs the same gather, pack and one digest a tile. It
  runs no gemv. dm2 is traced from the packed transition dm3 as above
  (`N̂` commutes through, so the identity holds between two vectors), and
  `pair_wedge_dm1` gives `dm1 = Σ_t dm2[pq, tt] / N`.

The tile keeps the reference's width (822 and 399 determinants; 832 and
403 for `trans_rdm3`), so the counts of launches match the reference's.
That costs memory beyond the reference's scratch: the packed tile
(10 440 × width), the three packed outputs (10 440 × n² each) and dm2,
which comes to 5.68 M doubles (45 MB) at CAS(10,10) and 8.70 M (70 MB) at
CAS(12,12).

## The checks

One run (`pair_wedge --size 10 --size 12 --real <decapentaene> --real
<L-RSB>`). Each case is one reference call and one wedge call, compared
at 1e-10 relative to the tensor's max norm:

| Case | Outputs | Largest error |
|---|---|---|
| CAS(10,10), random even | `rdm3` dm3, f3ca, f3ac | 6.9e-16 |
| CAS(10,10), random (even, ket) | `trans_rdm3` dm1, dm2, dm3 | 5.8e-16 |
| CAS(10,10), decapentaene π root; it and the random even ket | both builds | 1.2e-15 |
| CAS(12,12), random even | `rdm3` | 1.5e-15 |
| CAS(12,12), random (even, ket) | `trans_rdm3` | 2.3e-15 |
| CAS(12,12), L-RSB SA2 roots 0 and 1; root 0 to root 1 | both builds | 3.6e-15 |
| Every `rdm3` case above | the three-pair sort's dm3 entries | 1.0e-15 (0 at CAS(12,12)) |

All 32 compares pass. The bar is the path bar: a reordered fp64 sum over
at most ~10⁶ determinants rounds near 1e-13, and the run measured at most
3.6e-15. dm1 and dm2 of `trans_rdm3`, traced rather than taken by gemv,
agree just as closely.

## Counts and seconds against `baseline.md`

Each phase is its kernels' GPU time in ms from one `nsys profile -t cuda`
run of `pair_wedge --size N --profile`, which makes one call of each
build, summed by kernel. As in `baseline.md`, the gather includes the
tile's two zero launches, and the digests and the consume are told apart
by their launch counts (the digests are `n² × rows × width`, one gemm
each). **The call** is `Card::timed` from the checking run, with the
reference's call from the same process beside it (after one untimed warm-up
reference call per size).

| `rdm3`, 64 MiB tile | Counts, CAS(10,10); CAS(12,12) | (10,10) baseline | wedge | (12,12) baseline | wedge |
|---|---|---|---|---|---|
| The gather of R and L2 | as the baseline's: 78; 2 140 tiles | 11.4 | 11.4 | 357.0 | 357.5 |
| The pack | 78; 2 140 launches, 5 050; 10 440 rows of 10 000; 20 736 | | 4.2 | | 116.2 |
| The digests | 234; 6 420 gemms, 0.19; 7.70 TFLOP (from 0.38; 15.30) | 20.3 | 11.1 | 812.5 | **361.4** |
| The consume, both orders | 8 580; 333 840 gemm launches | 33.1 | 33.6 | 1 530.9 | 1 575.6 |
| fdm2, dm2 and the rebuilds, once | 2 fdm2, 1 dm2, 3 rebuild launches | 3.6 | 0.3 | 8.5 | 0.6 |
| Kernels, summed | | 68.4 | 60.6 | 2 708.9 | 2 411.2 |
| **The call**, reference beside it in the run | | 80.4 | **76.9** | 3 205.1 | **2 906.9** |

| `trans_rdm3`, 64 MiB scratch | Counts, CAS(10,10); CAS(12,12) | (10,10) baseline | wedge | (12,12) baseline | wedge |
|---|---|---|---|---|---|
| The gather of R and L2 | 77; 2 119 tiles | 10.6 | 10.6 | 356.2 | 356.8 |
| The pack | 77; 2 119 launches | | 4.2 | | 115.9 |
| dm3's digest | 77; 2 119 gemms | 4.3 | 2.1 | 281.4 | **123.5** |
| dm1's and dm2's gemvs | none (from 154; 4 238) | 2.4 | 0 | 73.4 | 0 |
| dm2, dm1 and the rebuild, once | 3 launches | | 0.01 | | 0.03 |
| Kernels, summed | | | 16.8 | | 596.3 |
| **The call**, reference beside it in the run | | 21.7 | **17.3** | 738.5 | **613.9** |

The real vectors cost what the random ones do: 76.7 ms and 2 910 /
2 915 ms for `rdm3`, 17.5 and 613.5 ms for `trans_rdm3`.

**The two-pair wedge.** The digests are 2.25× cheaper at CAS(12,12)
(812.5 → 361.4 ms) and 1.83× at CAS(10,10), against the row ratio
20 736 / 10 440 = 1.99. At n = 12 the packed digest runs at 21.3 TFLOP/s
against the baseline's 18.8 (cuBLAS picks a 64 × 64 tile for it).
The pack, one read of L2 and one write of half of it a tile, gives back
116 ms of the 451 saved. The call is 1.10× faster for `rdm3` and 1.20×
for `trans_rdm3` at CAS(12,12), and 1.05× and 1.25× at CAS(10,10). The
consume does not move: it is 65 % of the wedge's kernel time, and lever 3
targets it. The pack exists only because the consume reads the whole L2.
Once W comes from a one-hop gather (#4207's B), the gather can write the
packed rows alone, which saves the pack and half the gather's L2 writes.

**The three-pair sort, dm3 only.** Sorting all three pairs,
`(pq) ≥ (rs) ≥ (tu)`, leaves 508 080 unique dm3 entries at n = 12, and
254 618 with the real-vector reversal `dm3_pqrstu = dm3_utsrqp` (171 700
and 86 185 at n = 10), against 1 503 360 in the wedge. The digest was
measured over a gemm-shaped cover of it: the rows packed rs-major
(`pair_wedge_pack`'s other order), with one gemm per first index r of
`rs`, `n² − rs` rows by columns `tu < (r + 1) n`, so 12 gemms a tile and
567 216 entries (195 250 at n = 10). Its entries match the reference's dm3,
but no rebuild of the rest was written, and the reversal was counted, not
built:

| dm3's digest | (10,10) | (12,12) |
|---|---|---|
| Wedge, one gemm a tile | 3.7 ms (a third of the three digests' 11.1) | 123.5 ms (`trans_rdm3`'s) |
| Sort, n gemms a tile, 37.7 % of the wedge's flops | 7.1 ms (780 gemms, 462 with split-K reduces) | 213.9 ms (25 680 gemms, 4.5 TFLOP/s) |

**The sort is slower than the wedge.** Its flops are 38 % of the wedge's,
but its 12 narrow gemms a tile run at a fifth of the wedge's rate. It also
saves nothing on the f3s, whose third index is W's and not part of the
sorted operator string. The f3s stay at 10 440 rows, so even at full gemm
rate the sort would cut the three digests' flops by only 21 %
(3 × 10 440 → 2 × 10 440 + 3 939). The reversal holds only for one real
vector, so `trans_rdm3` cannot take it. It would also need a second packed
layout of L2 beside the f3s' pq-major one. The sort is not worth building
until dm3's digest is split from the f3s.

HIP was not run.
