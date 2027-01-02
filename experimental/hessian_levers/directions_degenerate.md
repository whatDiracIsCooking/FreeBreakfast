# `directions_degenerate`: the degenerate pairs' terms with no stored Ḃ

Issue #7909. `fb_mrpt::nevpt2::hessian::degenerate_terms` adds the terms of
each near-degenerate inactive pair to a PC Hessian, at one root and at a QD
state. It reads the stack of every coordinate's Ḃ in one place, once a pair.
This prototype (`src/bin/directions_degenerate/`) takes that pairing from W
and T instead, so the last reader of the stack beside the product and the
rotation terms ([`directions.md`](directions.md)) no longer needs it.

**It works, and adds no product.** On H₂CO in cc-pVDZ with four forced pairs
the card holds 2.3 MiB against 26.8, with the same scratch at one pair a walk,
and the part equals today's to 1e-13. The cost is one derivative walk for
every b pairs, or none to a few when the pairs' columns ride in the product's
own walks. At L-RSB the 987 GiB stack goes.

**At `pc_floor`'s default, 1e-10, a QD state's part moves by up to 7.5e-10
between two plans.** Each plan builds B again, and one barely kept mode of the
product, which both ways call, amplifies the rounding. On one B the
two ways agree to 3.8e-16 there ("The default floor at a QD state").

## The algorithm

With Ḃ_i = W_i + O(B, T_i), T = τ + κ, and Λ̇_P the pair's π/4 reading turned
back to C:

```text
⟨Ḃ_i, Λ̇_P⟩ = ⟨W_i, Λ̇_P⟩ + ⟨T_i, O*_B(Λ̇_P)⟩
```

1. The second term is taken in the reading: O*_B, and a gemv over the
   `n_mo²` stack T.
2. The first waits for a walk, which makes W an atom at a time. The Λ̇_P are
   its columns, b pairs a walk, in b slabs of `n_aux n_mo²`.
3. The turned B of a reading takes the last of those slabs, and a pair's π/4
   reading is taken after its 0 and π/8 ones. So one pair a walk needs no
   slab beyond today's scratch, and b pairs need b − 1.

The readings at 0 and π/8 and the partners' M_PP′ pair with nothing, and are
unchanged. So is the weight slot, which pairs with ṗ alone.

## The walks it adds

For n_p pairs, k coordinates and b columns a walk:

| | Walks added | Slabs added to the walk |
|---|---|---|
| Walks of their own | ⌈n_p / b⌉ | b − 1 |
| Beside the product's batches | ⌈(k + n_p) / b⌉ − ⌈k / b⌉ | none, where the last batch has room |

The second row is counted, not built. A product batch's walk reads b Λ̇ slabs
in any case, and its last batch is often short: at L-RSB (k = 183) and b = 4
it has one free column, so one pair adds no walk, and two to five add one.
The pairs' columns have to stand when that last walk starts, so their readings
run before it, in the scratch the product has left.

## Measured

CUDA, the RTX 3080, one run at 17297229a, before its rebase. Error is the
part's largest difference from today's, over its largest element. Its bar is
1e-10, at one root with `pc_floor` 1e-10, and at the QD state with 3e-7, the
floor of the test whose setup the issue names
(`nevpt2_pc_qd_degenerate_weight_slot_device.rs`). "Today, again" is today's
function a second time. The last three rows are a QD state at the default
floor, and hold no bar. Each row builds its own B. The bytes exclude the ERI manager's own.

| Case | Variant | Device held, MiB | Device scratch, MiB | Host, MiB | Counts | Seconds | Error |
|---|---|---|---|---|---|---|---|
| H₂CO, PC, one root | today | 26.8 | 20.5 | 1.1 | — | 9.398 | — |
| H₂CO, PC, one root | today, again | 26.8 | 20.5 | 1.1 | — | 9.426 | 6.1e-14 |
| H₂CO, PC, one root | 1 a walk | 2.3 | 20.5 | 1.1 | products 16, walks 4 | 9.490 | 5.2e-14 |
| H₂CO, PC, one root | 2 a walk | 2.3 | 22.6 | 1.1 | products 16, walks 2 | 9.476 | 7.3e-14 |
| H₂CO, PC, one root | 3 a walk | 2.3 | 24.6 | 1.1 | products 16, walks 2 | 9.493 | 1.0e-13 |
| H₂CO, PC, one root | 4 a walk | 2.3 | 26.6 | 1.1 | products 16, walks 1 | 9.478 | 6.7e-14 |
| H₂CO, PC-QD, three roots | today | 26.8 | 21.0 | 5.7 | — | 41.965 | — |
| H₂CO, PC-QD, three roots | today, again | 26.8 | 21.0 | 5.7 | — | 41.815 | 8.5e-14 |
| H₂CO, PC-QD, three roots | 1 a walk | 2.3 | 21.0 | 5.7 | products 16, walks 4 | 41.871 | 4.7e-14 |
| H₂CO, PC-QD, three roots | 2 a walk | 2.3 | 23.1 | 5.7 | products 16, walks 2 | 41.803 | 6.4e-14 |
| H₂CO, PC-QD, three roots | 3 a walk | 2.3 | 25.1 | 5.7 | products 16, walks 2 | 41.994 | 5.3e-14 |
| H₂CO, PC-QD, three roots | 4 a walk | 2.3 | 27.2 | 5.7 | products 16, walks 1 | 41.931 | 5.2e-14 |
| H₂CO, PC-QD, three roots, `pc_floor` 1e-10 | today | 26.8 | 21.0 | 5.7 | — | 41.832 | — |
| H₂CO, PC-QD, three roots, `pc_floor` 1e-10 | today, again | 26.8 | 21.0 | 5.7 | — | 41.909 | 2.3e-11 |
| H₂CO, PC-QD, three roots, `pc_floor` 1e-10 | 1 a walk | 2.3 | 21.0 | 5.7 | products 16, walks 4 | 41.680 | 7.5e-10 |

- **The pairing alone**: on one and the same Λ̇, W and T's two terms equal
  ⟨Ḃ, Λ̇⟩ to 9.7e-16 of its largest element in every row; the bar is 1e-12.
- **Both terms count**: of a largest G of 2.35e-2 at one root, the T term
  reaches 2.33e-2 and the W term 1.47e-3.
- **Λ̇_Q is symmetric** at one root and at the QD state: O*_B's symmetric form,
  one gemm, differs from the full one by at most 1.1e-15. A port can take it.
- Every width takes 16 products, as today: three a pair, and four for the
  partners. They are nearly all of the seconds, so the seconds are equal
  within 1 %.
- The seconds of the pairing and the walks were not taken apart. A walk here
  only uploads W; a real one took about 1.84 s on H₂CO in cc-pVTZ
  ([`directions.md`](directions.md)).

## The default floor at a QD state

The first run of this prototype (c306fdaed) took the QD state at `pc_floor`
1e-10 and missed the 1e-10 bar: 2.2e-10 at one pair a walk, and 9.8e-11,
3.5e-11 and 3.6e-11 at two, three and four. The run above kept one width
there, and missed by more: 7.5e-10. Every row of the table is a plan of its
own, which builds its ERI manager and its B again, so the rows compare
slightly different points. `--probe` takes that apart (57dc91f02, one run).

**The scratch is not read stale.** One `qd_pc_hessian_product` was called
again at fixed inputs, at each of the four pairs' π/4 points:

| Three roots, floor 1e-10, the largest over the pairs | h̄̇ | Λ̇ | ẏ |
|---|---|---|---|
| (a) the scratch left as it was | 0 | 0 | 1.0e-15 |
| (b) the scratch written with 1.0 | 0 | 0 | 5.0e-16 |
| (c) the scratch written with NaN | 0 | 0 | 4.1e-16 |
| (d) another plan's B, 1.5e-13 away | 3.9e-10 | 4.0e-10 | 3.0e-10 |

(b) and (c) write the product's device scratch, its output, both pinned ends,
the host work, the report's slabs and the solver's flag. The sigma's own
device scratch was out of reach and is not covered.

**It is conditioning, in Sijr of root 1.** The smallest kept modes, over each
metric's largest eigenvalue, are root 1's: Srs 6.39e-8, Sir 8.55e-8 and Sijr
1.92e-7. Raising the floor past them one at a time, at the first pair:

| Floor | What it cuts next | Another plan's B moves Λ̇ by |
|---|---|---|
| 1e-10 | nothing of these | 5.1e-11 |
| 6.46e-8 | Srs, 6.39e-8 | 4.3e-11 |
| 8.63e-8 | Sir, 8.55e-8 | 4.7e-11 |
| 1.94e-7 | Sijr, 1.92e-7 | 6.3e-14 |

- The Sijr mode alone carries the noise: cutting it lowers it 750 times.
- **The numbers.** eps / 1.92e-7 is 1.2e-9, the size of the miss; eps / floor
  is 2.2e-6, what a mode at the floor itself could give. B's 1.5e-13 comes
  out as 4.0e-10 in the product, 2.7e3 times larger, well under the
  1 / 1.92e-7 = 5.2e6 a solve could reach. A small mode need not amplify:
  Srs's, three times smaller, does not show.
- One root has no such mode: its smallest is 7.76e-5, and another plan's B
  moves the product by at most 2.0e-13.

**What bar holds at 1e-10.**

- **On one B, 1e-12.** In one plan the copy at one pair a walk differs from
  today's by 3.8e-16, and today's from itself by 9.6e-17.
- **Across two plans, not 1e-10.** The largest difference seen is 7.5e-10,
  the copy against today's; today's own one repeat gave 2.3e-11. A port's test should compare on one B, or take a floor above the mode, as
  the 3e-7 case does.

## At L-RSB, on paper

530 orbitals, 2578 aux functions, 183 coordinates, two roots of 924²
determinants; a slab is 5.40 GiB.

| GiB | Today | b = 1 | 2 | 4 |
|---|---|---|---|---|
| The stack the pairing reads | 987.4 (Ḃ) | 0.38 (T) | 0.38 | 0.38 |
| `degenerate_terms`' own scratch | 16.2 | 16.2 | 21.6 | 32.4 |
| The walk's W^x, in the product's scratch | none | 16.2 | 16.2 | 16.2 |

T is a stack #7855's form already holds.

**Flops a pair, all fp64.** O*_B takes 4 n_aux n_mo³, or 2 n_aux n_mo³ by its
symmetric form; the gemv over T takes 2 k n_mo². The gemm over W takes
2 k n_aux n_mo², what today's gemv over Ḃ takes. No product is added.

**Bytes moved.** Here W is a seeded stack on the host, sent up an atom at a
time in each walk, and the seconds above include that. A real walk makes W^x
on the card and sends only S^x and h^x.

**A card with fp64 at 1/2 rate.** The gain is in bytes, which carry over. The
added gemms are fp64, so they should cost less there than on this card, at
1/64. What a derivative walk costs there was not measured.

## What a port should take

- **The walk as a stage of its own.** Here it is a closure called inside
  `degenerate_terms`. A real walk takes `&mut Held`, which the readings
  borrow, so the port splits the function: the readings of a batch of pairs,
  the walk, then the partners and the sum. That split also lets the columns
  ride in a product batch's walk.
- **One copy of each operation, #7855's.** O*_B is
  `src/bin/directions/transform.rs`, used here by `#[path]`. The W rows are
  one gemm an atom in both; #7855's `Source::pass` also applies Q and
  accumulates the next W, so a port takes that one.

## The runs

One process, CUDA, the RTX 3080. The point is skew H₂CO's converged B, h and
CI vectors in cc-pVDZ, at one root and at SA(3). On it stand four forced
pairs, two of them sharing a virtual and one in the core; no pair is really
degenerate. ḣ, W, T, ċ, φ, d, the QD state's W and its weight slot are seeded.
W and T are not symmetric. Today's function is the crate's own, on
Ḃ = W + O(B, T) formed on the card.

O*_B's dot-product test is #7855's, of the same function: ⟨O*_B(Λ), t⟩ and
⟨Λ, O(B, t)⟩ differ by 1.4e-18 of |Λ||B||t|, under the bar of 1e-12
([`directions.md`](directions.md)). It was not run again.

Copied from `mrpt/gpu/src/nevpt2/hessian/degenerate.rs` at 31f766bfb:
everything under `degenerate_terms`, private there, with the pairing changed
and a pair's readings reordered. Not covered: a real derivative walk, a
molecule with a real degenerate pair, and HIP.

```bash
(cd experimental/hessian_levers && cargo build --locked --release --bin directions_degenerate)
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/hessian_levers/target/release/directions_degenerate'
bash -c '. devtools/lib.sh && with_gpu_card cuda \
  experimental/hessian_levers/target/release/directions_degenerate --probe'
```
