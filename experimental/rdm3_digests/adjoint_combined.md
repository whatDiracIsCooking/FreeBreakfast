# The adjoints with levers 1 to 3 (#4240, #4408 – #4411)

Levers 1 to 3 of the acceleration page, carried to `rdm3_adjoint` and
`trans_rdm3_adjoint`, on top of #4208's transposed gather (`adjoint_gather.md`).
The code is `src/bin/adjoint_combined.rs` and `kernels/adjoint_combined.cu`,
with each lever behind a switch.

**Card and inputs.** Every run was on one **NVIDIA GeForce RTX 3080** (sm_86,
CUDA 13.0.88, driver 580.126.20), under the card's lock, at the adjoints'
512 MiB tile. The inputs are the harness's:

- CAS(10,10) and CAS(12,12) with N_α = N_β.
- The random even vector and its even ket. The random odd vector, for
  `rdm3_adjoint` at CAS(10,10) only.
- The random `(tu|vw)` and random bars on dm3, f3ca and f3ac.
- The real roots: decapentaene's CAS(10,10) root, and L-RSB's SA2-CAS(12,12)
  roots 0 and 1.

**Comparing with other files.** The baseline and the transposed gather were
rerun in the same process as each lever. `baseline.md`'s and
`adjoint_gather.md`'s H100 seconds cannot be compared with these. The counts
carry to another card; the seconds do not. HIP was not run.

## What runs

Each adjoint is a set of switches:

- **Off: the transposed gather.** With every switch off, the call is
  `adjoint_gather.rs`'s: `fb-ci`'s adjoint launch for launch, over every
  determinant, with `fb_adjoint_gather`. Since #4233, `fb-ci`'s own adjoint
  carries that gather, so the reference and this row run the same algorithm.
- **Lever 1, the spin fold (#4240).**
  - The tile's columns are the swap triangle's. Each off-diagonal column is
    scaled by √2, through `fb_ci_rdm3_gather`'s `folded` (#4234).
  - Every digest and consume transposes as before, because each multiplies two
    folded columns.
  - The transposed gather over the same columns, at the same √2, gives g, the
    gradient of the triangle's sum.
  - `fb_adjoint_combined_mirror` then writes the full bar, `(g + σ S g) / 2`.
    Here σ is the vector's swap parity and S the swap of the two strings. An
    off-diagonal column stands for itself and its mirror, whose gradient is σ S
    of its own, and the diagonal counts once.
- **Lever 2, the pair wedge (#4408).**
  - The digests run over L2's rows `(pq) ≥ (rs)` alone: 10 440 of 20 736 at
    n = 12.
  - Each n⁶ bar goes back once, first, through the `pair_wedge_rebuild` that
    made its tensor (`fb_adjoint_combined_rebuild_adjoint`). The f3s' fdm2 bars
    go through `fb_ci_rdm3_fdm2_adjoint` onto dm3's bar. dm3's Y bar goes
    through the dm2 trace (`fb_adjoint_combined_dm2_adjoint`) onto its packed
    bar.
  - Without lever 3, the packed tile's bar goes onto its rows of L2̄
    (`fb_adjoint_combined_unpack_add`).
- **Lever 3: Φ̃, the one-hop gathers and two gemms a tile (#4409, #4410,
  #4411).** The forward is `combined.cu`'s:
  - Once a vector: Φ, Φ⁺ and `Φ̃ = Φ⁺ (wu|xy)`.
  - Per tile: B = [R | W_ca | W_ac] and L2, each by one hop, and one gemm,
    `Out += B L2ᵀ`.
  - The transition has R alone, from the ket, and L2 from the bra's Φ. It has
    no W, so no Φ̃.

  Backwards:
  - Out̄ is formed once from the bars (the scatter's transpose).
  - Per tile, two gemms: `B̄ = Out̄ L2` and `L2̄ = Out̄ᵀ B`.
  - The one-hop gathers' transposes add B̄ onto the vector's bar and Φ̃̄, and
    L2̄ onto Φ̄, by fp64 atomics.
  - After the last tile, two more gemms give `pairs̄ = Φ̃̄ Φ⁺` and
    `Φ⁺̄ = Φ̃̄ᵀ pairs`. Then D̄ is formed from Φ̄ and Φ⁺̄, and D's transpose adds
    it onto the vector's bar.
  - The integrals' bar is `fb_ci_rdm3_eri_adjoint` over the resummed dm3 and
    the fdm2 bars, plus `pairs̄` on the stored elements. Lever 3 has no consume.

  Memory at CAS(12,12):
  - Φ and D are 938 MiB each, and Φ⁺ and Φ̃ 508 MiB each.
  - With their bars that is 5 784 MiB unaliased, or 3 400 MiB with three
    aliases: D's buffer holds Φ̄, Φ's holds D̄, and Φ̃'s holds Φ⁺̄.
  - Beside the 512 MiB tile, that comes to 3.9 GB, which fits on the 10 GB
    3080.

## Correct: one run, every check within its bar

The acceptance run was one process: `adjoint_combined --size 10 --size 12
--lever3 --dot --real <decapentaene> --real <L-RSB>`, 22.8 min including
the wait for the lock. It ended `adjoint_combined: all checks ok`.

| Check | Count | Bar | Worst |
|---|---|---|---|
| Each row's bars against `reference::rdm3_adjoint` / `trans_rdm3_adjoint` (relative to the tensor's max norm) | 70 / 70 | 1e-10 | 9.6e-15 |
| Lever 3's transposes against their forwards in `fused.cu`, `fb-ci` and `combined.cu`, eleven checks a size at CAS(10,10) and CAS(12,12) and the tile's width, `⟨F x, y⟩ = ⟨x, Fᵀ y⟩` relative to `‖F x‖ ‖y‖` | 22 / 22 | 1e-12 | 1.6e-16 |
| The wedge's three transposes against `pair_wedge.cu`'s forwards, same check | 6 / 6 | 1e-12 | 7.6e-17 |
| Each folded adjoint (fold; + wedge; + Φ̃) against a central difference of `reference::rdm3` / `trans_rdm3` along a parity-keeping direction, CAS(10,10) (relative to max \|E±\|) | 12 / 12 | 1e-10 | 9.3e-14 |

The 70 compares are every row of the tables below:
- `vector_bar` and `eri_bar` for `rdm3_adjoint`;
- `bra_bar` and `ket_bar` for `trans_rdm3_adjoint`;
- on the random even vector at both sizes, the random odd vector, decapentaene,
  and L-RSB's roots 0 and 1;
- the transitions even → ket, decapentaene → the random ket, and L-RSB 0 → 1.

The worst error, 9.6e-15, is a reordered fp64 sum. The atomics' order follows
the schedule, so the result moves by roundoff alone. The end-to-end dot test
ran at CAS(12,12) in #4240's and #4408's runs, for the fold and for fold +
wedge (worst 2.0e-13). Here it ran at CAS(10,10) only, to keep the shared
card free.

**Lever 3's `eri_bar` is compared folded onto the eightfold symmetry**, on
both sides (`fold_eightfold`: each element is the sum over its class).

- Lever 3 reads `(tu|vw)` through its stored pairs alone (`w ≥ u`, `x ≥ y`),
  as `fb_fused_eri_pairs` and the forward read it. `fb-ci`'s consume reads
  every element.
- So per element, the two bars are different gradients of one function on
  symmetric integrals. Folded, both are the gradient along each class's one
  stored value. That is what a caller with symmetric integrals reads:
  `fb_ci::rdm::rdm3_adjoint` says "a caller whose integrals carry the eightfold
  symmetry folds the bar itself".
- The dot test along a symmetric `(tu|vw)` direction holds the folded bar
  independently, at 1.3e-14 for fold + wedge + Φ̃.
- The rows without lever 3 are compared element by element.

## Seconds and counts, CAS(12,12)

One call each, with `Card::timed`'s synced wall time. The reference, the
gather and the headline ran in the same process, one card each.

| `rdm3_adjoint`, ms | Reference (fb-ci today) | Transposed gather | **Every lever on** | vs reference |
|---|---|---|---|---|
| Random even | 117 153.1 | 115 225.6 | **22 898.4** | 5.12× |
| L-RSB root 0 | 116 296.6 | 116 196.9 | **23 157.1** | 5.02× |
| L-RSB root 1 | 118 619.2 | 118 239.0 | **23 425.1** | 5.06× |

| `trans_rdm3_adjoint`, ms | Reference | Transposed gather | **Every lever on** | vs reference |
|---|---|---|---|---|
| Random even → its ket | 27 163.8 | 27 614.4 | **7 731.6** | 3.51× |
| L-RSB 0 → 1 | 28 348.4 | 28 292.3 | **7 530.5** | 3.76× |

| Counts | Reference / gather | Every lever on |
|---|---|---|
| Columns walked | 853 776 | 427 350 |
| `rdm3_adjoint` tiles; BLAS launches; gemm flops | 535; 395 365; 38.24 TFLOP | 139; 420; 9.03 TFLOP |
| `trans_rdm3_adjoint` tiles; BLAS launches; gemm flops | 532; 1 064; 10.20 TFLOP | 135; 270; 2.57 TFLOP |
| The transposed gather's link words read | 6.10e9 | 3.05e9 |
| Achieved gemm rate, `rdm3_adjoint` | 326 GFLOP/s (whole call) | 411 GFLOP/s (gemm time, below) |

How the counts are made:
- The flops are the gemms', per column:
  - Without lever 3, `rdm3_adjoint` makes seven `n² × rows` products (the dm3
    resum, and three digests' two transposes each) plus the consumes' `12 n⁵`.
  - With lever 3, it makes three `3 n² × rows` products (the resum a third of
    one) and Φ̃'s three gemms once, `2 T² n_det` each.
  - `trans_rdm3_adjoint` makes two `n² × rows` products.
  - Rows are `n⁴`, or the wedge's 10 440.
- The reference walks only the tile's own links (#4233), like the gather.

**Earlier pieces, from their own runs on this card** (the same inputs):

| Call, CAS(12,12), random even | Fold (#4240) | + wedge (#4408) | + Φ̃ (here) |
|---|---|---|---|
| `rdm3_adjoint`, s | 58.9 | 40.9 | **22.9** |
| `trans_rdm3_adjoint`, s | 13.8 | 7.6 | **7.7** |

### Phases of the headline calls

Each phase is its kernels' GPU time from one `nsys profile -t cuda` run of
`adjoint_combined --size 12 --first --lever3`. That run makes one call of
each adjoint with every lever on, the random even vector, summed by kernel.

| Phase | `rdm3_adjoint` ms (launches) | `trans_rdm3_adjoint` ms (launches) |
|---|---|---|
| gemms (a tile's two transposes and the resum; Φ̃'s three once) | 21 966.4 (420) | 6 674.8 (270) |
| L2 by one hop, the wedge's rows | 401.7 (139) | 409.3 (135) |
| L2's transpose onto Φ̄ (atomics) | 352.7 (278) | 353.4 (270) |
| B's transpose onto the vector's bar and Φ̃̄ (atomics) | 188.9 (278) | 3.3 (270) |
| B (or R) by one hop | 20.1 (139) | 14.0 (135) |
| Once: D, Φ, Φ⁺, the pairs, the index | 33.7 (4) | 36.8 (3) |
| Once: back through Φ and D, the mirror, the pairs' bar | 25.3 (4) | 23.2 (4) |
| Once: the bars to Out̄, dm3's unpack, `eri_bar` | 1.8 (13) | 0.2 (4) |
| Copies and zeros | 26.0 (164) | 1.4 (1) |
| **Sum** | **23 016.6** | **7 516.3** |

The gemms are 95.4 % of `rdm3_adjoint` (9.03 TFLOP in 21.97 s, 411 GFLOP/s)
and 88.8 % of `trans_rdm3_adjoint`. The one-hop gathers and their atomic
transposes are the rest. The 3080 is at its FP64 gemm rate: the README's
"The RTX 3080, predicted" used 380 GFLOP/s.

The reference's and the gather's own phases were not profiled on this card.
Their calls are 38.24 TFLOP in about 117 s, 326 GFLOP/s overall.
`baseline.md` and `adjoint_gather.md` have their H100 phases.

## Each lever's share, CAS(10,10)

The random even vector, one call each, from the acceptance run.
Decapentaene's root and the odd vector are within 5 %.

| `rdm3_adjoint`, ms | Time | Tiles | BLAS launches | TFLOP |
|---|---|---|---|---|
| Reference | 3 443.9 | 20 | 10 340 | 0.965 |
| Transposed gather | 3 471.5 | 20 | 10 340 | 0.965 |
| Fold + wedge (lever 3 off) | 1 079.2 | 13 | 6 721 | 0.264 |
| Wedge + Φ̃ (fold off) | 1 143.2 | 11 | 36 | 0.450 |
| Fold + Φ̃ (wedge off) | 1 161.1 | 10 | 33 | 0.447 |
| **Every lever on** | **598.5** | 6 | 21 | 0.227 |

| `trans_rdm3_adjoint`, ms | Time | Tiles | BLAS launches | TFLOP |
|---|---|---|---|---|
| Reference | 846.7 | 20 | 40 | 0.254 |
| Transposed gather | 848.9 | 20 | 40 | 0.254 |
| Fold + wedge (lever 3 off) | 240.1 | 12 | 24 | 0.064 |
| Wedge + Φ̃ (fold off) | 374.6 | 10 | 20 | 0.128 |
| Fold + Φ̃ (wedge off) | 448.4 | 10 | 20 | 0.128 |
| **Every lever on** | **213.4** | 5 | 10 | 0.064 |

**Marginal shares** are the call with one lever off, less the call with every
lever on:

| Lever off | `rdm3_adjoint` ms | × | `trans_rdm3_adjoint` ms | × |
|---|---|---|---|---|
| 1, the fold | 1 143.2 (+544.7) | 1.91 | 374.6 (+161.2) | 1.76 |
| 2, the wedge | 1 161.1 (+562.6) | 1.94 | 448.4 (+235.0) | 2.10 |
| 3, Φ̃ / one-hop / two gemms | 1 079.2 (+480.7) | 1.80 | 240.1 (+26.7) | 1.13 |

**What the shares show.**

- **The fold and the wedge** each halve the flops of both adjoints. Each is
  worth about its flop ratio here, since the 3080's FP64 is the bottleneck.
- **Lever 3 is `rdm3_adjoint`'s.**
  - It replaces the consume's `n + 5 n²` gemms a tile (6 721 launches at
    CAS(10,10), 249 043 at CAS(12,12)) with three a tile.
  - That lifts the rate from 251 to 411 GFLOP/s at CAS(12,12): 40.9 → 22.9 s
    on top of the fold and the wedge.
- **On the transition, lever 3 has nothing to fuse.** Its flops are unchanged
  (0.064 TFLOP), and it adds the one-hop L2 gather and its transpose.
  - It buys 1.13× at CAS(10,10). Nobody profiled why that size gains and
    CAS(12,12) does not.
  - At CAS(12,12) it is level with fold + wedge: 7.7 s against #4408's 7.6 s,
    from another run.
  - The page's section 7.3 expected this: "the one-hop transposes hold, and
    there is nothing to fuse".

## What it means for the RPSB step

**Computed** from the CAS(12,12) calls above. One QD Lagrangian over n = 2
roots runs two `rdm3_adjoint` and two `trans_rdm3_adjoint` (README, "What it
means for the RPSB step").

- On the 3080, today's adjoints cost 2 × 117.2 + 2 × 27.2 = 288.8 s a
  Lagrangian.
- With every lever, they cost 2 × 22.9 + 2 × 7.7 = **61.2 s**, 4.7× less.

The step runs two Lagrangians. The 3080 rate is the FP64 gemm ceiling, so the
remaining cost is the flops: 9.03 TFLOP a `rdm3_adjoint` and 2.57 a
`trans_rdm3_adjoint`. Handing in dm3 (#4238) would take the resum's third of
a gemm off `rdm3_adjoint`'s three. That is a seventh of its tile flops,
9.03 to about 7.7 TFLOP, **computed**.
