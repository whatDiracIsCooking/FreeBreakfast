# localize — the adjoint through the Foster–Boys maximum (#5761)

`src/localize.rs`, checked by `tests/localize.rs`. It reverses
`fb_dlpno_mp2::localize::localize_from_fock` (`../../mp2/notes/localize.md`)
with `boys`'s second derivatives (`boys.md`): the map
`(C_val, M^x, F_ao) → (C_loc, F_ij)`, `M^x` the AO dipoles.

## The surface

- `localize_adjoint(localized, dipoles, nao, f_ao, C̄_loc, F̄_ij, out)`:
  `localized` is the forward's own result.
- `LocalizeAdjoint { c_val, dipoles, f_ao }`: the three targets, borrowed.

The orbital stage passes the transformation's `C̄_loc` and the pair stage's
`F̄_ij`, and as targets the valence columns of `pao::ReferenceAdjoint`'s
`c_occ` (from `nao · n_core` on), its `f_ao`, and a buffer in
`dipole_integrals`' layout for the dipoles.

## The formulas

With `A_ji = κ_ij = −A_ij` the turn of the LMOs, `dC_loc = dC_val U +
C_loc A`. In order:

    F̄ ← sym(F̄),  C̄_loc += 2 F_ao C_loc F̄,  F̄_ao += C_loc F̄ C_locᵀ
    Λ = C_locᵀ C̄_loc,  H z = −(Λ_ji − Λ_ij)
    D̄^x_ij = D̄^x_ji = 2 z_ij (D^x_ii − D^x_jj),  i < j
    D̄^x_ii += 4 z_ij D^x_ij,  D̄^x_jj −= 4 z_ij D^x_ij
    C̄_loc += 2 M^x C_loc D̄^x,  M̄^x += C_loc D̄^x C_locᵀ
    C̄_val += C̄_loc Uᵀ

The condition is `4 Q_ij = 0`. Its change at fixed U is `4 dQ`, the turn
that restores it `κ = −H⁻¹ 4 dQ`, and the energy's change
`Σ (Λ_ji − Λ_ij) κ_ij = Σ z_ij 4 dQ_ij`. C is not assumed orthonormal
anywhere, as the forward does not.

## Decided

- **A converged maximum only.** The formulas drop every term in `Q_ij`. A
  debug contract asks for `|Q_ij|` at most 1e-8 of the largest squared
  centroid distance, a hundred times what the forward's default tolerance
  leaves; a frozen energy's 1e-12 is far inside it.
- **The start has no adjoint.** `Start::Given` picks the maximum, its order
  and signs, and the maximum does not move with it. So where a frozen
  energy builds the start from C and S, neither gets a term from that.
- **No adjoint for the centroids**: only the maps read them, and they are
  frozen. Nor for the origin.
- **Borrowed targets**, so that `C̄_val` lands in the columns of the one
  `C̄_occ` the projector's adjoint also adds to, with no copy.
- **Errors.** A Hessian that is not negative definite is `boys::solve`'s
  `Error::numerical`, and nothing has been accumulated. The solve's
  tolerance is 1e-11 of its right-hand side.

## Checked by

At the converged LMOs of the goldens (1e-12), six seeded draws of w over
`(C_loc, F_ij)` and a unit direction in each argument, the displaced
localizations started from the reference's U; relative to that argument's
adjoint's largest element, step 1e-4, bar 1e-6:

| Molecule | `−H`'s eigenvalues, bohr² | `C_val` | dipoles | `F_ao` |
|---|---|---|---|---|
| `h2o` | 1.41 to 10.1 | 7.5e-9 | 8.8e-9 | 5.8e-12 |
| `h2o_dimer` | 1.34 to 169 | 7.8e-9 | 3.2e-9 | 1.5e-11 |
| `butane` | 17.7 to 356 | 4.0e-10 | 3.0e-9 | 1.9e-11 |

`F_ao` enters `F_ij` linearly and moves no LMO, so its row is rounding; the
dipoles' is the response alone. By the step, `C_val` then dipoles: h² down
to 1e-4, and below it the localization's tolerance over h.

| Step | `h2o` | `h2o_dimer` | `butane` |
|---|---|---|---|
| 1e-2 | 7.8e-5, 7.8e-7 | 6.1e-5, 2.8e-7 | 2.9e-6, 2.1e-9 |
| 1e-3 | 7.8e-7, 8.0e-9 | 6.1e-7, 2.6e-9 | 2.9e-8, 3.6e-10 |
| 1e-4 | 7.5e-9, 8.8e-9 | 6.4e-9, 4.5e-9 | 3.0e-10, 2.8e-9 |
| 1e-5 | 2.8e-8, 9.4e-8 | 9.2e-9, 2.7e-8 | 7.7e-10, 2.7e-9 |
| 1e-6 | 1.1e-7, 5.1e-7 | 4.0e-8, 4.3e-7 | 1.6e-8, 1.3e-7 |

An energy of the span alone, `⟨G, C_loc C_locᵀ⟩ + tr F_ij`, has no
response: its `C̄_val` is `2 (G + F_ao) C_val` to 1.9e-15 and its dipole
adjoint 1.7e-16 of that (bar 1e-10).
