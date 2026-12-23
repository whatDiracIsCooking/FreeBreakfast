# pno — a pair's PNO stage backwards

`src/pno.rs`, checked by `tests/pno_chain.rs` (#5754). The method is
`../../README.md`, "The gradient", "The PNOs"; the forward functions are
`../../mp2/notes/pno.md`'s.

## The pieces

`Input` is what a pair's PNO stage is a function of: K, ε, `F_ii`, `F_jj`
in its quasi-canonical PAOs, and the pair (i = j takes the forward code's
`1 / (1 + δ_ij)`). Every function adds to an `InputAdjoint` (`K̄`, `φ̄`,
`F̄_ii`, `F̄_jj`) and a `PnoAdjoint` (`d̄` and `f̄`), φ being the PAO Fock
block and f the PNO one:

- `exchange`, from the adjoint `X̄` of `dᵀ K d`: `K̄ += d X̄ dᵀ`,
  `d̄ += K d X̄ᵀ + Kᵀ d X̄`.
- `pair_energy`, the semicanonical pair energy in the PNOs at given
  `(d, e)`. It is stationary in its own amplitudes, as the Hylleraas
  functional of one uncoupled pair, so its partials are that functional's:
  `2T̃` for `dᵀ K d`, `D[T]` for the Fock block, `−⟨T̃, T⟩` for `F_ii` and
  `F_jj` each.
- `correction`, `ΔE_PNO`: the same partials in the PAOs, less
  `pair_energy`'s.
- `density`, from a symmetric `D̄`: `T̄ = 2 (T̃ D̄ + D̄ T̃)`, using that the
  map `T → T̃` is self-adjoint, then through `T = −K / Δ`:
  `λ = T̄ / Δ`, `K̄ −= λ`, `φ̄ −= sym(λ Tᵀ + λᵀ T)` and `F̄_ii`,
  `F̄_jj += ⟨λ, T⟩`.

## Decisions

- **`φ̄` is the whole PAO block**, `ε̄` its diagonal (`energies()`): every ε
  here is `φ = diag(ε)` read at its diagonal, and with the whole adjoint the
  domain's rediagonalization needs no `1 / (ε_a − ε_b)`
  (`pao::invariant_domain_adjoint`).
- **`f̄` is the whole block**, `ē` its diagonal: the partial with respect to
  the forward code's `e` is the diagonal, and the eigenvectors' response
  needs the rest. `residual::PairPartials::virtual_fock` has the same
  layout, so the pair stage starts a `PnoAdjoint` from it.
- **For i = j both `F̄_ii` and `F̄_jj` are filled**, as the forward functions
  take two arguments; the caller adds both to the one element.

## What the tests show

100 seeded pairs a test (n in 5..=60, one in four diagonal), step 1e-4 along
unit directions, each input alone; the error over that adjoint's largest
element, bar 1e-6. Worst:

| Forward function | K | ε | φ | `F_ii`, `F_jj` | d | e |
|---|---|---|---|---|---|---|
| D | 2.3e-11 | 1.9e-9 | 3.9e-10 | 2.2e-8 | | |
| `dᵀ K d` | 4.4e-11 | | | | 3.4e-11 | |
| `ε_ij[PNO]` | | | | | 7.2e-9 | 1.4e-8 |
| `ΔE_PNO` | 4.2e-8 | 1.8e-9 | 1.9e-9 | 2.9e-7 | 3.2e-8 | 1.6e-8 |

The PNO count is drawn from 1 to n − 1: at n the correction is identically
zero and so is its derivative. φ is moved along whole symmetric matrices:
the forward at `diag(ε) + h V = W e Wᵀ` is the forward functions' in the
basis W.
