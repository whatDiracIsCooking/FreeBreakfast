# own_terms — the ladder and the ring's exchange part, backwards

`src/own_terms.rs`, checked by `tests/own_terms.rs` on the seeded system
(#6207). The method is `../../README.md`, "The CCSD gradient", "The residual
backwards"; the forwards are `../../ccsd/notes/r2_ladder.md`'s and
`../../ccsd/notes/r2_ring.md`'s.

Both terms are a strong pair's from its own dressed blocks. Each function
takes `Λ` as `r_bar` and an `Option` of where the blocks' adjoints go, with
another inside it for the overlaps'; the doubles' `t̄` does not depend on either, to the bit.
**The Λ iterations need the blocks'**: `B̃̄_vv` and `B̃̄_oo` reach `t̄_1` through
the dressing. They need no overlap's.

## The ladder

`R = Σ_K B t Bᵀ`, `B = B̃^K_ac`. With `Ȳ = Λ B`, the size of `B_vv` and kept:

1. `Ȳ^K_ad = Σ_b Λ_ab B^K_bd`;
2. `t̄_cd = Σ_Ka B^K_ac Ȳ^K_ad`: the forward's contraction with `Bᵀ` for B, and
   no four-index integral;
3. `B̄ += Ȳ tᵀ`;
4. `Y = B t`, the forward's own intermediate again;
5. `B̄ += Λᵀ Y`.

**The count**, each line one product of `2 X n³` operations, X fitting
functions and n PNOs; the forward has two:

| | products | over the forward's |
|---|---|---|
| `t̄` alone (1, 2) | 2 | 1 |
| `B̄` alone (1, 3, 4, 5) | 4 | 2 |
| both | 5 | 2.5 |

The issue asked for a factor of two, and the doubles' adjoint alone for the
iterations. It is two and a half in both passes, the iterations needing `B̄`
too, because `Λ B` and `B t` are each needed, each then meets the other
matrix, and `t̄` takes one more. Keeping the
forward's Y would bring it to four, for an array the size of `B_vv` a pair
held from the forward to the reverse, which the residual's structure (a
pair's dressed blocks read once and dropped) does not have.

## The exchange part

With `I^e_ac,k = Σ_K B̃_ac B̃_ke` formed as the forward forms it, everything
is a product of `n` by `n · n_occ` matrices:

- `t̄`, in p's space: `T̄^f −= Λ^eᵀ I^e` and `T̄^e′ −= Λ^eᵀ I^f`, `Λ⁰ = Λ`,
  `Λ¹ = Λᵀ`, `T′` with its two orbitals exchanged. The two of one end and one
  k are added before the carry, so there is one `sandwiched_adjoint` a
  (e, k), as the forward has one `sandwiched`.
- `Ī^e −= Λ^e T^f` and `Ī^f −= Λ^e T^e′`, then `B̃̄_vv += Σ_ek B̃_ke Ī^e` and
  `B̃̄_ke += Σ_ac Ī^e B̃_ac`: once a pair and an end.

`t̄` alone makes the forward's products and no more; with the blocks' it is
that and the same again.

## Results

Four-point stencil at 1/8 over every strong pair, each array moved alone,
bar 1e-10: the ladder 6.6e-16; the exchange part 1.2e-13 in the doubles,
5.1e-16 in the blocks, 3.1e-15 in the overlaps.
