# `rdm3_digests`: the rdm3 acceleration prototypes, and their verdict

Milestone 78. Five levers from `.temp/nevpt2/acceleration/acceleration.html`
(the page), and the adjoints' transposed gather from its section 7.2. Each
was prototyped against `fb_ci::rdm`'s `rdm3`, `trans_rdm3`, `rdm3_adjoint`
and `trans_rdm3_adjoint` on one NVIDIA H100 80GB (sm_90, CUDA 13.0), with
the card's lock held. The inputs were CAS(10,10) and CAS(12,12) with
N_α = N_β, the harness's random vectors and `(tu|vw)`, decapentaene's
CAS(10,10) root, and L-RSB's SA2-CAS(12,12) roots. Each lever's results
file is beside this one. This page is the verdict, written from those
files alone with no new run. Every number below names the file it is quoted
from. A number marked **computed** is arithmetic on quoted numbers, and the
working is shown. A number marked **predicted** is an RTX 3080 time,
derived from counts and a rate in `docs/nevpt2.md`'s "Measured" (#3698).
HIP was not run.

| File | Issue, PR | What |
|---|---|---|
| [`baseline.md`](baseline.md) | #4204, #4219 | Today's four builds by phase, and the harness |
| [`spin_fold.md`](spin_fold.md) | #4205, #4221 | Lever 1: the spin-swap triangle |
| [`pair_wedge.md`](pair_wedge.md) | #4206, #4224 | Lever 2: the pair wedge; the three-pair sort's digest |
| [`fused.md`](fused.md) | #4207, #4222 | Levers 3 and 4: Φ, one-hop gathers and one fused gemm; tile widths |
| [`compact.md`](compact.md) | #4209, #4223 | Lever 5: column compaction |
| [`adjoint_gather.md`](adjoint_gather.md) | #4208, #4227 | The adjoints' transposed gather over the tile's own links |
| [`combined.md`](combined.md) | #4210, #4232 | Levers 1 to 5 together, each switched off alone |

## Building and running it

The crate sits outside the workspace, and no gate builds it. `build.rs`
compiles every `kernels/*.cu` into `libfb_rdm3_digests.so` with the flags of
the CMake build. That build is `FB_RUST_BUILD_DIR`, or the repository's
`build-cuda` if that is unset, so build it first: `cmake --preset cuda &&
cmake --build --preset cuda` from the repository root. Then run
`cargo build --locked --release` here. There is one binary per results
file (`src/bin/<file>.rs`), and each file gives its command line. Run every
binary under the card's lock:
`bash -c '. devtools/lib.sh && with_gpu_card cuda <binary> …'`.
`src/lib.rs`'s top section is the harness: the inputs, the reference
calls, `compare` and the timer.

## The verdict

**The four exact levers pay, and they multiply. Compaction and the
three-pair sort do not pay.** On the H100 at CAS(12,12), `rdm3` goes from
3 135.7 to 167.4 ms (18.7×) and `trans_rdm3` from 735.2 to 113.6 ms (6.5×)
(`combined.md`, with compaction off). The adjoints' transposed gather goes
from 4 472.6 to 101.6 ms. It takes `rdm3_adjoint` from 8 865.3 to
4 495.3 ms and `trans_rdm3_adjoint` from 5 120.4 to 770.9 ms
(`adjoint_gather.md`). Every prototype matched today's build within the
milestone's 1e-10 relative bar. The worst error in any file is 1.40e-14
(`combined.md`).

## Seconds, build by build

All times are one call's synced wall time on the H100, in ms. "Today" is
the reference call from the same file's run, unless the row says
otherwise.

### `rdm3`

| Build | CAS(10,10) | CAS(12,12) | File |
|---|---|---|---|
| Today, 64 MiB tile (the second call) | 111.4 | 3 156.5 | `baseline.md` |
| Today, 512 MiB tile (the gradient path's) | 39.0 | 971.7 | `baseline.md` |
| Lever 1, spin fold: today → folded | 79.8 → 41.9 | 3 118.4 → 1 566.3 | `spin_fold.md` |
| Lever 2, pair wedge, alone with its pack: today → wedge | 80.4 → 76.9 | 3 205.1 → 2 906.9 | `pair_wedge.md` |
| Levers 3 and 4, through Φ̃ at 64 MiB / 256 MiB / 1 GiB (call 1) | 21.2 / 17.1 / 16.3 | 742.2 / 526.2 / 476.5 | `fused.md` |
| Lever 5, compaction at 1e-13: `fused` 1 GiB → compact | 16.4 → 17.3 | 476.8 → 493.2 (L-RSB root 0, rerun) | `compact.md` |
| Combined: the run's reference | 115.0 | 3 135.7 | `combined.md` |
| **Combined, every exact lever (compaction off)** | **5.7** | **167.4** | `combined.md` |
| Combined, compaction on | 6.5 | 173.9 | `combined.md` |
| Combined, the fold off / the wedge off / lever 3 off / the 64 MiB tile | 10.5 / 11.5 / 14.5 / 7.6 | 317.6 / 279.9 / 416.2 / 238.3 | `combined.md` |

### `trans_rdm3`

| Build | CAS(10,10) | CAS(12,12) | File |
|---|---|---|---|
| Today, 64 MiB scratch (the second call) | 18.1 | 735.1 | `baseline.md` |
| Lever 1: today → folded | 18.1 → 9.1 | 733.7 → 367.8 | `spin_fold.md` |
| Lever 2, alone: today → wedge | 21.7 → 17.3 | 738.5 → 613.9 | `pair_wedge.md` |
| Combined: the run's reference | 23.1 | 735.2 | `combined.md` |
| **Combined, every exact lever (compaction off)** | **3.9** | **113.6** | `combined.md` |
| Combined, compaction on | 4.2 | 117.7 | `combined.md` |
| Combined, the fold off / the wedge off / lever 3 off / the 64 MiB tile | 7.2 / 5.4 / 6.2 / 5.5 | 206.5 / 171.7 / 167.3 / 164.9 | `combined.md` |

`fused.md` and `compact.md` built `rdm3` alone.

### `rdm3_adjoint`

| Build | CAS(10,10) | CAS(12,12) | File |
|---|---|---|---|
| Today, 512 MiB tile | 155.9 | 8 781.6 | `baseline.md` |
| Today, its transposed gather alone (kernel time) | 26.9 | 4 472.6 | `baseline.md` |
| The transposed gather over the tile's own links: the run's reference → ported (call 1) | 160.8 → 135.1 | 8 865.3 → 4 495.3 | `adjoint_gather.md` |
| That gather alone (kernel time) | 3.3 | 101.6 | `adjoint_gather.md` |
| Counted, not built: hand in dm3 | −6.3 | −162.9 | `adjoint_gather.md` |
| Counted, not built: skip the f3 bar columns the wedge zeroes | −9.2 | −303 | `adjoint_gather.md` |

The CAS(10,10) reference is 160.8 ms, the run's later reference calls. The
run's first one, 207.0 ms, carried cuBLAS's first use. After the gather,
`rdm3_adjoint` at CAS(12,12) is its consume and its transpose (about 2.1 s
over 545 700 launches) and its digests (1.16 s) (`adjoint_gather.md`).

### `trans_rdm3_adjoint`

| Build | CAS(10,10) | CAS(12,12) | File |
|---|---|---|---|
| Today, 512 MiB tile | 44.9 | 5 124.7 | `baseline.md` |
| Today, its transposed gather alone (kernel time) | 26.7 | 4 451.8 | `baseline.md` |
| The ported gather: the run's reference → ported (call 1) | 44.9 → 21.4 | 5 120.4 → 770.9 | `adjoint_gather.md` |
| That gather alone (kernel time) | 3.3 | 100.1 | `adjoint_gather.md` |

## Counts at CAS(12,12)

| | Today | With the levers | File |
|---|---|---|---|
| `rdm3`'s columns walked | 853 776 determinants | 427 350 triangle elements | `spin_fold.md` |
| `rdm3`'s tiles (width) | 2 140 (399) | 35 (12 345) | `combined.md` |
| `rdm3`'s launches | 342 544 | 117 (222 with compaction) | `combined.md` |
| L2's rows | 20 736 | 10 440, (pq) ≥ (rs) | `pair_wedge.md` |
| L2 written / read back | 144.6 / 711.1 GB | 35.7 GB, read once | `combined.md` |
| The digests' flops | 15.30 TFLOP, three gemms a tile | 3.86 TFLOP, one gemm a tile at 45.2 TFLOP/s | `combined.md` |
| `trans_rdm3`'s tiles; BLAS calls or launches; digest flops | 2 119; 2 119 gemms and 4 238 gemvs; 5.10 TFLOP (the page's G) | 34; 109 launches; 1.29 TFLOP at 35.6 TFLOP/s | `baseline.md`, `combined.md` |
| Fixed memory outside the tile, `rdm3` / `trans_rdm3` | `2 n⁴` doubles (0.3 MiB) | 2 962 / 2 407 MiB, plus the 1 GiB tile | `fused.md`, `combined.md` |
| The adjoints' link words read, `rdm3_adjoint` / `trans_rdm3_adjoint` | 3.26e12 / 3.28e12 | 6.10e9 / 6.10e9 | `adjoint_gather.md` |

Of the 2 962 MiB, D and Φ⁺ are dead before
the tiles start. Aliasing them leaves Φ + Φ̃, about 1.5 GB, and
`trans_rdm3` needs Φ alone, 983 MB (`combined.md`, "Memory"). Where that
memory comes from is the port's question, and it is the reason #4235
lands after milestone 72.

## The RTX 3080, predicted

The RTX 3080 runs FP64 at 465 GFLOP/s at most, so the digests are its
cost. Its rates come from `docs/nevpt2.md`'s #3698 "after" columns:

| Rate | Value | From |
|---|---|---|
| `rdm3`'s digests, CAS(12,12) | 380 GFLOP/s | 15.30 TFLOP in 40 266 ms |
| `trans_rdm3`'s digest, CAS(12,12) | 384 GFLOP/s | G = 2 · 144 · 20 736 · 853 776 = 5.10 TFLOP in 13 291 ms |
| `rdm3`'s digests, CAS(10,10) | 307 GFLOP/s | 0.38 TFLOP in 1 239 ms |
| `trans_rdm3`'s digest, CAS(10,10) | 311 GFLOP/s | 2 · 100 · 10 000 · 63 504 = 0.127 TFLOP in 408 ms |
| The gather's writes, CAS(12,12) / CAS(10,10) | 182 / 174 GB/s | 144.6 GB in 796 ms / 5.23 GB in 30 ms |

Each prediction is the combined build's two large phases: its gemm's flops
at the digest rate, plus its L2 bytes at the gather rate. Those two phases
are 89 % of the H100's kernel time for `rdm3` and 88 % for `trans_rdm3`
(`combined.md`). The rest is not predicted, so each prediction is a floor.
The CAS(10,10) flops and bytes are **computed** from the shape. They use
31 878 triangle elements (`spin_fold.md`) and 5 050 wedge rows
(`pair_wedge.md`): 2 · 432 · 5 050 · 31 878 = 139 GFLOP for `rdm3`, 46
GFLOP for `trans_rdm3`, and 1.29 GB of L2.

| Call, s | 3080 measured, #3698 | 3080 **predicted**, every exact lever | Working |
|---|---|---|---|
| `rdm3`, CAS(12,12) | 52.27 | **10.4** | 3.86 TFLOP at 380 GFLOP/s = 10.2, + 35.7 GB at 182 GB/s = 0.20 |
| `trans_rdm3`, CAS(12,12) | 14.69 | **3.6** | 1.29 TFLOP at 384 GFLOP/s = 3.36, + 0.20 |
| `rdm3`, CAS(10,10) | 1.41 | **0.46** | 139 GFLOP at 307 GFLOP/s = 0.45, + 1.29 GB at 174 GB/s = 0.007 |
| `trans_rdm3`, CAS(10,10) | 0.43 | **0.16** | 46 GFLOP at 311 GFLOP/s = 0.15, + 0.007 |
| `rdm3`, CAS(12,12), the fold alone | 52.27 | **26** | half of every count (`spin_fold.md`) |

On the 3080 the levers are worth their flop ratio, 15.30 → 3.86 TFLOP
(4.0×) for `rdm3`, and not the H100's 18.7×. The H100's extra factor comes
from launch gaps and narrow gemms, which the 3080's slower FP64 hides. The
adjoints have no 3080 measurement. Their gemm floor at 380 GFLOP/s is
**predicted** at about 100 s for `rdm3_adjoint`, from the page's 38.2 TFLOP
(section 7.1). Handing in dm3 (#4238) takes that to about 87 s (33.1
TFLOP). `trans_rdm3_adjoint` is about 27 s, from 10.2 TFLOP at
384 GFLOP/s. The transposed gather adds to all three, and its 3080 rate
was not measured.

## Which levers carry to the adjoints (the page's section 7.3)

Only the transposed gather was built on the adjoints. The levers below
carry by count, and none was prototyped on an adjoint:

| Lever | `rdm3_adjoint` | `trans_rdm3_adjoint` |
|---|---|---|
| 1, spin fold | Holds. The bar has the vector's parity. The gather, the gemms and the transposed walk run over 427 350 columns instead of 853 776. | Holds, as for the build. |
| 2, pair wedge | Holds. Each bar is folded onto the packed rows first, so every transposed gemm runs 10 440 rows of 20 736. This also covers the 9 504-of-20 736 f3 bar columns the wedge's transpose zeroes (about 303 ms counted, `adjoint_gather.md`). | Holds. The remainder goes onto the dm2 bar. |
| 3, Φ / one-hop / fused gemm | The largest gain. Six large gemms a tile become two. The 864 small gemms a tile go (545 700 launches and about 2.1 s at CAS(12,12), `baseline.md` and `adjoint_gather.md`). The every-determinant walk drops from 7 056 links to 84. | The one-hop transposes hold, and there is nothing to fuse. |
| 4, wide tile | Holds. The adjoint holds L2 and its bar, so its tile is half as wide under the same bytes. Since #4208 the transposed gather reads its link words once a call, not once a tile, so a wider tile no longer costs it more. | Holds. |
| 5, compaction | Holds for `L2̄ += acc̄ B` alone. It is not ported, because the forward build kept 100 % of its columns (`compact.md`). | As the one-vector adjoint. |

## What it means for the RPSB step

The target is one PC-QD-NEVPT2 energy, gradient and coupling for L-RSB's
SA(2)-CAS(12,12), carried from the last MD step, in 2 minutes or less on
an H100. Section 7.4 of the page counts what one QD Lagrangian over n = 2
roots (a gradient's or a coupling's) runs: n `rdm3`, n(n−1) `trans_rdm3`,
n `rdm3_adjoint` and n(n−1) `trans_rdm3_adjoint`, which is two of each.
The step runs two Lagrangians. **Computed** from the H100 calls above:

| One Lagrangian, CAS(12,12), H100 | Today | Every port below |
|---|---|---|
| 2 × `rdm3` | 2 × 971.7 (512 MiB, `baseline.md`) | 2 × 167.4 (`combined.md`) |
| 2 × `trans_rdm3` | 2 × 735.1 (64 MiB, `baseline.md`) | 2 × 113.6 (`combined.md`) |
| 2 × `rdm3_adjoint` | 2 × 8 781.6 (`baseline.md`) | 2 × (4 495.3 − 162.9) (`adjoint_gather.md`) |
| 2 × `trans_rdm3_adjoint` | 2 × 5 124.7 (`baseline.md`) | 2 × 770.9 (`adjoint_gather.md`) |
| **Sum** | **31.2 s** | **10.8 s** |

So the rdm3 family drops from about 62 s to about 22 s of the step's
120 s, counting the two Lagrangians and before #4150 removes the builders'
second build. The QD energy's two `rdm3` and one `trans_rdm3` add 0.45 s
with every port, against 7.05 s today at the energy step's 64 MiB tile.
#4004's one transition build per unordered pair would take a further
2 × (113.6 + 770.9) ms off each Lagrangian. These sums mix tiles: the
combined builds ran at 1 GiB and the gradient path's cap is 512 MiB.
They are an estimate of the budget, not a run.

**After the ports, `rdm3_adjoint` is 80 % of what is left** (8.66 of
10.8 s). That is its consume transpose and its digests, which are levers
1 to 3 carried to the adjoint (the table above), and none of them is
prototyped yet. The forward builds are no longer the cost at CAS(12,12).

## Ported, and not ported

Each port issue is one PR. Each is checked in one run against today's build
at 1e-10 relative and against the steps' existing tests. It is labelled
`lands-anytime` when it stays inside `ci/gpu/src/rdm/` and
`ci/kernels/rdm/` with `rdm3`'s signature unchanged. It is labelled
`lands-after-m72` when it touches `mcscf/gpu/src/nevpt2/`'s `state.rs`,
`adjoint.rs`, `qd_adjoint.rs` or their siblings.

| Issue | What it ports | Measured | Lands | Depends on |
|---|---|---|---|---|
| #4233 | The adjoints' transposed gather (`adjoint_gather.cu`) | 4 472.6 → 101.6 ms | anytime | — |
| #4234 | Lever 1, the spin fold, in `rdm3` and `trans_rdm3` (`spin_fold.cu`) | 3 118.4 → 1 566.3 ms; 733.7 → 367.8 ms | anytime | — |
| #4235 | Lever 3: Φ, the one-hop gathers and one fused gemm (`fused.cu`, `combined.cu`) | 416.2 → 173.9 ms, lever 3's share in `combined.md` | after m72 (the scratch takes Φ and Φ̃) | #4234 |
| #4236 | Lever 2, the pair wedge, on the one-hop L2 (`combined.cu`, `pair_wedge.cu`) | 279.9 → 173.9 ms, the wedge's share in `combined.md` | anytime, after #4235 | #4235 |
| #4237 | Lever 4: the energy step's tile at the gradient path's 512 MiB cap | 3 156.5 → 971.7 ms on today's build | after m72 (`state.rs`) | — |
| #4238 | `rdm3_adjoint` takes the dm3 its caller holds | −162.9 ms, counted | after m72 (the callers) | — |

**Not ported:**

- **Lever 5, column compaction (#4209).** At 1e-13 it kept 100 % of the
  columns on every vector, and it made the call slower: 493.2 against
  476.8 ms (`compact.md`). In the combined build it costs 6.5 ms for
  `rdm3` and 4.1 ms for `trans_rdm3` (`combined.md`). Even at 1e-4 it
  drops 4 of 853 776 determinants.
- **The three-pair sort, `(pq) ≥ (rs) ≥ (tu)` (#4206).** Its dm3 digest
  took 213.9 ms against the wedge's 123.5 ms at CAS(12,12)
  (`pair_wedge.md`). It saves nothing on the f3s, and its reversal holds
  for one real vector only.
- **Skipping the f3 bar columns the wedge zeroes (#4208's second saving,
  about 303 ms counted).** This is not filed on its own: lever 2 carried
  to the adjoint covers those columns.

## Notes on the results files

- `combined.md`'s "Seconds a call" table labels its first row "Reference,
  64 MiB (`baseline.md`)". The text under the table says the reference is
  that run's own call, and its numbers (115.0, 3 135.7, 23.1, 735.2 ms)
  are not `baseline.md`'s (111.4, 3 156.5, 18.1, 735.1). This page quotes
  them as the run's reference.
- `fused.md` and `compact.md` saw the second call in a process run 4 to 6 %
  slower at 256 MiB and 1 GiB. `combined.md`'s run shows none, within
  0.5 %. Nobody looked into it. The tables quote call 1.
- `combined.md`'s `trans_rdm3` L2 row repeats `rdm3`'s to the digit except
  at 64 MiB. That is expected: the gather is the same, over the bra's Φ
  and the same triangle and wedge rows.
