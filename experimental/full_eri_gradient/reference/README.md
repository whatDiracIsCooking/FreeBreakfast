# The full-ERI gradient's references

The reference data for milestone 69's prototype, and the dense numpy model
of its two tile layouts (#3202). The model works from PySCF's `int2e_ip1`
over every element. It is the arbiter of the conventions below: a
convention is corrected here first, and the PR that corrects it says so.
Python only, no GPU.

## What it writes

Three systems, all over this tree's own `data/basis` files handed to PySCF
as explicit spherical shells: water and benzene (`tests/data/benzene.xyz`)
in cc-pVDZ, and water in cc-pVTZ (f on O). Each RHF is converged to
`conv_tol` 1e-12 and `conv_tol_grad` 1e-10. The files are in `data/`:

| File | What |
|------|------|
| `<system>.json` | The atoms (bohr), `nao`, `n_pp`, the shell row cuts (`shell_rows`, `n_pp` last), the energy, and `two_electron`. That is the two-electron term of PySCF's exact RHF gradient at the converged density: `n_atom × 3`, dE/dR in hartree/bohr, PySCF's `grad_elec` `get_veff` term |
| `<system>_density.npy` | The converged `D`, `nao × nao`, `'<f8'` |
| `h2o_ccpvtz_tiles.json` | The two tiles below, with their packed row and column ranges and shapes |
| `h2o_ccpvtz_tile_f_a.npy` | Layout A's tile below the diagonal, `[4][3][rows][cols]`: `T^m, T^n, T^l, T^s`. Its rows are the first H's first p shell's row block, and its columns are O's f shell's row block |
| `h2o_ccpvtz_tile_f_b.npy` | The same tile in layout B, `[2][3][rows][cols]`: `M^m, M^n` |
| `h2o_ccpvtz_tile_diagonal.npy` | The f block's diagonal tile, `[2][3][rows][rows]`: `M^m, M^n`, both halves. It is the same in both layouts |

Every array is in the **tree's AO order and normalization**. The order is
the BSE document's, one shell per contraction column. For these sets that
is PySCF's order too, and the generator asserts it. The tree never
renormalizes a contraction, so its function is `d` times PySCF's, where `d`
is the published contraction's norm (`steps/tests/data/molecule.py`). A
written `D` is PySCF's divided by `d_m d_n`, and a tile element is PySCF's
times `d_m d_n d_l d_s`. The gradient is the same in both.

## Conventions

These are the design section's conventions, as the model holds them.

- **Packing.** `pidx(m, n) = m (m + 1) / 2 + n` for `m >= n`.
  `Dp[pidx(l, s)] = D_ls + D_sl` off the diagonal and `D_ll` on it.
  `E2 = ½ Dpᵀ G Dp`, where
  `G[(mn),(ls)] = (mn|ls) − ¼ (ml|ns) − ¼ (ms|nl)`.
- **Slots.** `G^w[(mn),(ls)]` is the derivative `d/dR` (not nabla) of the
  element by the centre of the function at index `w`, with the other three
  held. With `I = int2e_ip1 = (∇m n|l s) = −d/dR_m (mn|ls)` and
  `Q[m,n,l,s] = I[m,n,l,s] − ¼ I[m,l,n,s] − ¼ I[m,s,n,l]`:

  ```text
  G^m[(mn),(ls)] = −Q[m,n,l,s]     G^l[(mn),(ls)] = −Q[l,s,m,n]
  G^n[(mn),(ls)] = −Q[n,m,l,s]     G^s[(mn),(ls)] = −Q[s,l,m,n]
  ```

  `M^m` and `M^n` are `G^m` and `G^n` over the whole `n_pp × n_pp`.
  Since `G` is symmetric under the swap of its two pairs,
  `G^l[(mn),(ls)] = M^m[(ls),(mn)]` and `G^s[(mn),(ls)] = M^n[(ls),(mn)]`.
- **The diagonal pair** `m = n`: the row's two slots each hold the
  derivative at their own index, `M^m = M^n = −Q[m,m,l,s]`. The fold adds
  both, so nothing is halved.
- **The diagonal element** `(mn) = (ls)` needs no special case either.
  Layout A's diagonal tile holds `M^m` and `M^n` whole, both halves of the
  square, and applies only the first column of lines. The transposed lines
  are what would count an element twice. A kernel that writes only the
  lower half of a diagonal tile, with four slots and both line columns,
  would have to halve its diagonal elements instead.
- **Lines**, with `x = Dp`. In layout A, a tile below the diagonal adds
  `v^m[rows] += T^m x[cols]`, `v^n[rows] += T^n x[cols]`,
  `v^m[cols] += (T^l)ᵀ x[rows]` and `v^n[cols] += (T^s)ᵀ x[rows]`, and a
  diagonal tile adds the first two with `M^m` and `M^n`. In layout B,
  every tile adds `v^m[rows] += M^m x[cols]` and `v^n[rows] += M^n x[cols]`.
- **Fold.** `g[A, k] = Σ_(mn) Dp_mn ([m on A] v^m_k[mn] + [n on A] v^n_k[mn])`,
  in hartree/bohr, with no factor of ½. The ½ of `E2` cancels against the
  two pair positions that `M^m` and `M^n` each stand for.
- **Signs.** Every slot is a `d/dR`, so the fold is the gradient itself.
  `int2e_ip1` is `−d/dR`, which is where the minus signs above come from.
- **Tiles.** Ranges of packed rows cut at shell row blocks. Each range is
  as many whole blocks as keep its square tile within the budget's bytes
  (12 values an element in A, 6 in B). A lone block is kept whatever its
  size. Rows and columns use the same cut.

## Checks

For each system, layout A and layout B each give a gradient within 1e-10
hartree/bohr of `two_electron`, at both tile budgets (256 KiB and 4 MiB).
The two budgets also agree within that bar. The generator asserts all of
this. It prints `|Σ_A g|` but does not gate it.

## Regenerating

From the checkout root (PySCF is in the `tools` dependency group):

```bash
uv run --frozen --group tools experimental/full_eri_gradient/reference/generate.py
```

BLAS and OpenMP are pinned to one thread, and nothing run-dependent is
written, so a rerun rewrites every file in `data/` byte for byte. A run
takes about 2.5 minutes on one thread, about 128 s of it benzene's. For
benzene the model holds `int2e_ip1` and `Q` whole, 4 GB each, plus one
temporary of that size while `Q` is formed.
