# pno — two kept spaces of one pair density, backwards

`src/pno.rs`, checked by `tests/pno.rs` (#6205). The method is
`../../README.md`, "The CCSD gradient", "Two cuts of one density"; every
piece is `../../mp2_gradient/notes/pno.md`'s, called here in the order this
gradient needs.

## The chain

`pair_adjoint` takes a `Point` (K in the domain's quasi-canonical PAOs, their
energies, `F_ii`, `F_jj`, `T_D`, and K in the redundant PAOs), the pair's
`KeptSpace` (its PNOs and `Q̄`), a diagonal pair's singles space, and the
pair's `Own` energy:

1. `d̄ = T_Dᵀ Q̄` for each space.
2. A strong pair: `correction`, `ΔE_PNO`'s partials. A weak pair:
   `pao_energy` (`K̄ += 2 T̃`, `φ̄ += D[T]`, `F̄_ii`, `F̄_jj −= ⟨T̃, T⟩`, in the
   whole PAO space), and `exchange` of its multiplier.
3. `absorb_fock` of the `f̄` those made.
4. `D̄ = subspace(D, d, d̄) + subspace(D, d_i, d̄_i)`, then **one** `density`.
5. `T̄_D = Q̄ dᵀ + Q̄_i d_iᵀ + K T_D k̄ᵀ + Kᵀ T_D k̄`, k̄ the adjoint of
   `k = T_Dᵀ K T_D`; and `K̄ = T_D k̄ T_Dᵀ`.

`T̄_D` is at fixed φ: `φ̄` is returned beside it, and
`pao::invariant_domain_adjoint` takes the two.

## Decisions

- **The residual's Fock blocks are not absorbed here.** Their `f̄` is in `Q̄`
  and `F̃̄` already (`spaces`), and once more would count it twice. Only
  `ΔE_PNO`'s and a weak pair's `f̄` go through `absorb_fock`. The singles
  space has no such `f̄`.
- **A weak pair's multiplier comes in whole**, `k̄ = λ` and
  `f̄ = sym(λ tᵀ + λᵀ t)`, from `energy`, which also has its Fock elements'
  share, `−⟨λ, t⟩` each: the caller adds that. Zeros for both turn the
  multipliers off, for the study.
- **`Response` has one `PnoResponse` a space.** With both off the call makes
  no eigendecomposition.
- **The asymmetry of `dᵀ d̄` is returned, not refused.** It vanishes for the
  whole energy at converged amplitudes and multipliers, so what is allowed is
  the pair stage's to say (`mp2_gradient::pairs::ASYMMETRY` there).
- **A count of zero, or of every PAO, has no response** and an infinite gap.

## The check

The function differenced is a seeded one of `Q Qᵀ` and `Q f Qᵀ` of both
spaces with the pair's own energy, moved in K, F̃, `T_D` and the Fock
elements. The occupations' gaps are planted: the amplitudes are block
diagonal between the two cuts. The bar is 1e-7 of the adjoint's largest
element; where nothing is dropped a strong pair's function does not depend on
K or the Fock elements at all, their adjoint is rounding, and the error is
held at 1e-7 itself.

Worst over the test's 60 draws of a kind, and over 600 by hand:

| Moved | 60 | 600 |
|---|---|---|
| K | 1.3e-9 | 2.9e-9 |
| F̃ | 1.3e-9 | 1.6e-9 |
| `T_D` | 1.0e-9 | 1.3e-9 |
| `F_ii`, `F_jj` | 3.3e-9 | 6.0e-8 |
| two equal cuts against one (bar 1e-12) | 3.0e-14 | 3.1e-13 |

The Fock elements' step is the pair's own, not the fixed 1e-4: their adjoint
can be a thousandth of the function's size, or less where it nearly cancels.
Over 600 pairs with i ≠ j the worst is 1.7e-7 at twice the step, where it
falls 16-fold a halving from above, the stencil's h⁴; 2.9e-8 at the step; and
5.8e-7 at half of it, by rounding.
