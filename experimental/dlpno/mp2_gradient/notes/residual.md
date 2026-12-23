# residual — the Hylleraas functional's partial derivatives

`src/residual.rs` (#5753), checked by `tests/residual.rs`. The method is
`../../README.md`, "The gradient", "The amplitudes"; the functional and its
stationarity are `../../mp2/notes/residual.md`'s.

## What it returns

`partials(equations, t)`, at any T, in the layout `Equations` holds:

- per pair, `K̄ = 2T̃` (`exchange`); the virtual Fock block's adjoint
  `f̄ = D[T]` (`virtual_fock`), whose diagonal is `ē` (`energies()`); one
  `S̄` per stored partner (`kj`, `ik`);
- the occupied Fock's `F̄`, symmetric.

With `w = 2 − δ_ij`, `w (2T − Tᵀ) = T̃` for both kinds of pair, so
`E_H = Σ_{i≤j} ⟨T̃, K + R⟩` and every partial is read off one term:

- `⟨T̃, 2K⟩` gives `K̄`: K enters R once and the functional once more;
- `⟨T̃, f T + T f⟩` gives `T̃ Tᵀ + Tᵀ T̃`, whose symmetric part is
  `T̃ᵀ T + T̃ Tᵀ = D[T]`;
- `−(F_ii + F_jj) ⟨T̃, T⟩`;
- `−F_pq ⟨T̃, S X Sᵀ⟩`, X the partner's amplitudes as the term reads them:
  `S̄ = −F_pq (T̃ S Xᵀ + T̃ᵀ S X)` and `F̄_pq = −⟨S, T̃ᵀ S X⟩`, the second
  product serving both. Four products a partner, where the residual takes
  two.

## Decisions

- **The whole `f̄`, not `ē` alone.** `Pair` holds only the block's diagonal,
  but the PNOs' response needs the rest (`../../README.md`, "The PNOs").
- **An overlap is one adjoint per stored partner.** `S^{ij,kl}` and
  `S^{kl,ij}` are stored as two arrays and each has its own; a caller that
  makes both from one `S̃` adds both.
- **A partner skipped by `f_cut` has a zero block**, so the lists stay
  aligned with `Equations`; its `F_ik` gets nothing.
- **`F̄` is assembled serially** after the pairs, in their order, so it does
  not depend on the thread count.

## What the tests show

100 seeded systems a test (n_occ 2..6, a space of 3..12, n_ij in 1..=n, 0.7
of the off-diagonal pairs), random unconverged T, steps 0.5 and 1: the
stencil is exact at any step, and its rounding, `u |E_H| / h`, falls with a
larger one. Worst relative error against the central difference, bar 1e-10:

| Input | Worst |
|---|---|
| `K` | 2.2e-14 |
| ε | 2.2e-14 |
| `F_ii` | 3.0e-13 |
| `F_ik` | 5.3e-12 |
| the overlaps | 5.6e-12 |
| the virtual Fock block off its diagonal | 3.1e-12 |

The last evaluates `E_H` in the PNOs that diagonalize `diag(ε) + h V`, so
the reference is `residual` itself and not the formula. With `f_cut` in the
middle of the couplings the partials equal, to the bit, those of the
equations with the skipped partners removed.
