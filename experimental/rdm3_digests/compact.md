# `rdm3` through Φ̃ with column compaction ahead of the fused gemm (#4209)

Lever 5 of the acceleration page on `rdm3`, by `src/bin/compact.rs` and
`kernels/compact.cu`. It is `fused.md`'s build with one step added to
each tile. The run is on the same H100 (sm_90, CUDA 13.0, the card's lock
held), with the same inputs: the harness's random `(tu|vw)`, the even
random vector as the control, and the real roots of decapentaene's
CAS(10,10) and L-RSB's SA2-CAS(12,12). The tile is 1 GiB, the widest one
`fused.md` measured and its best (6 340 determinants at CAS(12,12),
13 030 at CAS(10,10)).

## What runs

Once a vector and per tile, it does what `fused.md` describes: fused.cu's
entry points are called by their own names. Between the tile's two
gathers, `fb_compact_columns` runs three kernels:

1. **Flags.** One thread takes one determinant K of the tile and keeps K
   when `max |B[K, :]| ≥ tol` over its `3 n²` doubles of
   `[R | W_ca | W_ac]`.
2. **Scan.** One block numbers the kept K in ascending order into a list
   and writes their count. The list is the same every run, and nothing is
   atomic.
3. **Pack.** The kept rows of B are copied, in list order, into a packed
   B of the same width.

The host then reads the count, which is one sync a tile.
`fb_compact_gather_l2` builds L2 for the listed determinants alone. It is
fused.cu's L2 gather with `begin + index[j]` in place of `begin + k`, the
same sum in the same order. The one gemm runs over the kept width. A tile
with nothing kept skips both.

`tol = 0` keeps every determinant, so it is `fused`'s build plus the
compaction's three kernels and its sync. The bin runs it as the control
for the threshold and for the timing.

## The threshold's bound

When a determinant K is dropped, each element of Out loses
`B[i, K] L2[j, K]`, and that term is at most `tol · max |L2|` in size.
L2[K, rs, pq] adds at most two links' `±Φ[J, pq]` (the α link of pair rs
and the β one), so `|L2| ≤ 2 max |Φ|`. dm3 is a block of Out, so it moves
by at most

    δ = dropped · tol · 2 max |Φ|.

fdm2 sums `n³` elements of dm3 against `(lc|ba)`. The wedge copies f3 and
adds at most two fdm2 elements to each element. So f3ca and f3ac move by
at most `(1 + 2 S) δ`, where S is the largest `Σ_{cba} |(lc|ba)|` over l.
The bin prints the bound relative to each tensor's max norm, and it checks
the change from the `tol = 0` build against that bound plus 1e-13, the
path's own rounding.

## Kept: every column, on both real vectors

These numbers are from one run (`compact --size 12 --real <decapentaene>
--real <L-RSB>`), at `tol = 0` and then at the issue's 1e-13:

| Vector | Determinants | Kept at 1e-13 | Per tile | Dropped, bound |
|---|---|---|---|---|
| Random even, CAS(12,12) (control) | 853 776 | 100 % | 135 of 135 tiles whole | 0, 0 |
| Decapentaene CAS(10,10) | 63 504 | 100 % | 5 of 5 whole | 0, 0 |
| L-RSB CAS(12,12), root 0 | 853 776 | 100 % | 135 of 135 whole | 0, 0 |
| L-RSB CAS(12,12), root 1 | 853 776 | 100 % | 135 of 135 whole | 0, 0 |

Like the random control, the real vectors keep every column. Some K has
`|B[K, :]| ≥ 1e-13` somewhere in all `3 n²` of its doubles. The reason is
that W_ca and W_ac reach K two hops away through Φ̃ = Φ⁺ (wu|xy), and Φ̃
is dense in its 78 pair columns. A determinant whose own coefficient is
tiny still has some neighbour J with a sizeable Φ̃[J, ·].

A diagnostic sweep in a second run (`--tol 0 1e-10 1e-8 1e-6 1e-4` on
both real vectors) finds the threshold where anything starts to drop:

| Vector | 1e-10 | 1e-8 | 1e-6 | 1e-4 |
|---|---|---|---|---|
| Decapentaene | 0 dropped | 0 | 0 | 0 |
| L-RSB root 0 | 0 | 0 | 0 | 4 of 853 776 (99.9995 % kept; 3 of 135 tiles touched, 99.95 % kept in the worst) |
| L-RSB root 1 | 0 | 0 | 0 | 0 |

At 1e-4 on L-RSB root 0 the bound held: dm3 moved by 1.8e-11 against a
bound of 1.7e-4, f3ca by 9.5e-11 against 4.1e-2, and f3ac by 1.06e-10
against 4.7e-2. f3ac's change is over the milestone's 1e-10 bar against
the reference, though, so that sweep run exits `FAIL` on that one compare.
1e-4 is not an exact threshold, and that row is a diagnostic only.
Compaction would pay only at a threshold far above 1e-13, and even there
it drops almost nothing. These vectors have no sparse columns to remove.

## Correct: 24 compares, all within 1e-10

The acceptance run made 24 compares: dm3, f3ca and f3ac of the four
vectors at `tol = 0` and at 1e-13, each against the harness's
`reference::rdm3` at its 64 MiB tile, `max |got − want| / max |want|`,
with a bar of 1e-10. All 24 passed. The largest error was 1.24e-14
(decapentaene's f3ac), and the errors match `fused`'s, digit for digit,
on the vectors both runs share. In every 1e-13 build the change from the
`tol = 0` build is exactly 0, because nothing was dropped, and that is
within the bound of 0 plus rounding. The log ends `compact: all checks
ok`.

## Seconds, at 1 GiB

Each phase is its kernels' GPU time in ms, from one `nsys profile -t cuda`
run of `compact --size N --tol 1e-13 --profile` (one call). The `fused`
column is `fused.md`'s 1 GiB one. The calls are synced wall times from
the acceptance run (call 1, with call 2 beside it). The `fused` control
call was rerun on the L-RSB roots in this session, right after the
acceptance run.

**CAS(12,12)**

| Phase | `fused` 1 GiB | `compact` 1 GiB, 1e-13 |
|---|---|---|
| Once a vector: D, Φ / Φ⁺, Φ̃ gemm, pairs, index | 10.8 | 0.87 + 9.42 + 0.51 + 0.01 = 10.8 |
| B = [R, W_ca, W_ac], one hop | 15.7 | 15.5 |
| Compaction: flags + scan + pack (135 each) | — | 7.5 + 4.4 + 2.4 = 14.3 |
| L2 for the kept determinants | 109.5 | 111.0 |
| The gemm, over the kept width | 330.4 | 330.5 |
| Scatter, fdm2, wedge | 8.9 | 0.05 + 0.62 + 8.17 = 8.8 |
| Kernels, summed | 475.3 | 490.9 |
| **The call**, L-RSB roots (random) | **476.8 / 476.9** (504.1 / 506.9), rerun this session | **493.2 / 493.2** (517.0 / 519.5); random 493.1 (516.2) |

**CAS(10,10)**

| Phase | `fused` 1 GiB | `compact` 1 GiB, 1e-13 |
|---|---|---|
| Once a vector | 0.3 | 0.31 |
| B, one hop | 0.6 | 0.60 |
| Compaction: flags + scan + pack (5 each) | — | 0.24 + 0.31 + 0.13 = 0.67 |
| L2 for the kept determinants | 3.8 | 3.89 |
| The gemm | 8.3 | 8.29 |
| Scatter, fdm2, wedge | 3.3 | 3.30 |
| Kernels, summed | 16.3 | 17.1 |
| **The call**, decapentaene | **16.4** (`fused.md`) | **17.3** (17.3) |

## What it says

- **Compaction is slower than `fused` on these vectors**: 493 ms against
  477 at CAS(12,12), which is 3.4 % slower, and 17.3 against 16.4 ms at
  CAS(10,10). It keeps every column, so it buys nothing. It costs its
  three kernels (14.3 ms at CAS(12,12), mostly the per-thread flag pass
  over B) and one sync per tile. The call is 2.3 ms over its kernels,
  where `fused`'s is 1.2 ms over.
- **The page's 30 to 70 % trim does not appear** on decapentaene or
  L-RSB at 1e-13. Even at 1e-4 it drops 4 of 853 776. The column norm
  that gates the drop is the norm of B, and W makes B two hops dense
  through Φ̃, so a sparse c does not give a sparse B. This was measured
  with the harness's random `(tu|vw)`. Real integrals were not tried:
  they change W's size, not how far it reaches.
- The second-call slowdown that `fused.md` saw is here too, at the same
  size: 493 to 517 ms, against `fused`'s rerun 477 to 504. It is not
  compaction's.
- Memory is `fused`'s plus the packed B and the kept list: 21 MiB and
  50 KiB at CAS(12,12).

The run's logs and `.nsys-rep` files are not committed. HIP was not run.
