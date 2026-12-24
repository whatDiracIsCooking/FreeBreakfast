# energy — the strong pairs' energies and the weak pairs' amplitudes, backwards

`src/energy.rs`, checked by `tests/energy.rs` on the seeded system (#6215).
The method is `../../README.md`, "The CCSD gradient", "The energy backwards"
and "The weak pairs"; the forward is `../../ccsd/notes/energy.md`'s and
`../../mp2/src/pno.rs`' `amplitudes`.

## A strong pair's energy

`pair_energy_adjoint` is the adjoint of `Equations::pair_energy`,
`(2 − δ_ij) ⟨t_ij + t_i t_jᵀ, L[K]⟩`.

- **Its amplitudes' part is the Λ equations' right-hand side**, constant but
  for the singles in it: `2 L[K]` in the doubles, `2 L[K] t_j` and
  `2 L[K]ᵀ t_i` through the carries `S^{i,ij}`, `S^{j,ij}` in the singles. A
  diagonal pair's two singles are one LMO's, and both are added.
- **K is undressed**: `B̄_kc` here belongs to `Equations::pairs`, not to a
  dressed set, so it is added after the dressing's adjoint and never enters it.

## A weak pair's amplitudes

They are constants of the iteration, so their adjoint is **one division, that
pair's whole Λ**: `t_w` solves `k + f t + t f − (F_ii + F_jj) t = 0`, so
`λ_w = −t̄_w / Δ`, and `k̄`, `f̄` and `F̄` are that equation's partials at fixed t.

- `f̄` is the whole block though f is a diagonal: the PNOs are canonical at
  the reference alone, and a displaced f has off-diagonal elements. The test
  moves f whole and solves in its eigenbasis.
- `WeakAdjoint`'s `exchange` and `fock` are what `pno::pair_adjoint` takes
  for a weak pair. **`element` is for the caller to add**, once to `F̄_ii` and
  once to `F̄_jj`.
- `t̄_w` must be complete first: the strong pairs' couplings, the singles
  residual and pair w's own parts.

## Results

| | worst | bar |
|---|---|---|
| a strong pair's energy, in the amplitudes, `B_kc`, the overlaps | 4.1e-13, 4.9e-16, 2.6e-14 | 1e-10 |
| a weak pair's amplitudes, in K, the whole f, `F_ii + F_jj` | 5.7e-14, 1.7e-12, 1.5e-12 | 1e-8 |

The first is an exact stencil. The second is a four-point difference at 2e-3
along unit directions, relative to the adjoint's largest element: its own
error is at most `64 (h / Δ)⁴`, 1e-9 at Δ = 1, under the bar.
