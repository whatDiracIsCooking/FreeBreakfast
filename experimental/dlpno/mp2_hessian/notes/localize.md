# localize — the Foster–Boys orbitals to first order

`src/localize.rs`, checked by `tests/localize.rs` (#6103). The method is
`../../README.md`, "The Hessian", "The forward tangents"; what is
differentiated is `../../mp2/notes/localize.md`'s `localize_from_fock`, with
`../../mp2_gradient/notes/boys.md`'s second derivatives.

## The surface

`localize_tangent(localized, dipoles, nao, f_ao, inputs_v)`, from a
`LocalizeInputTangent { c_val, dipoles, f_ao }`, borrowed so that `C_val^v`
can be the valence columns of a whole `C^v`, to a `LocalizedTangent`:
`C_loc^v`, `F_ij^v`, the LMO dipoles' `D^{x,v}` and the turn κ.
`localize_adjoint`'s tangent reads the first, third and fourth.

## The equations

At fixed U, `C₁ = C_val^v U`, and for each matrix over the LMOs,
`X = C_locᵀ M C_loc` with M a dipole or `F_ao`,

    X₁ = C₁ᵀ M C_loc + C_locᵀ M C₁ + C_locᵀ M^v C_loc.

The condition `4 Q_ij = 4 Σ_x D_ij (D_ii − D_jj) = 0` moves with it, and the
turn restores it:

    H κ = −4 Σ_x [D₁,ij (D_ii − D_jj) + D_ij (D₁,ii − D₁,jj)],
    C_loc^v = C₁ + C_loc A,   X^v = X₁ + [X, A],   A_ji = κ_ij = −A_ij,

so `U^v = U A`. C is not assumed orthonormal, as the forward does not.

## Decisions

- **A converged maximum only**, by the debug contract `localize_adjoint` has:
  `|Q_ij|` at most 1e-8 of the largest squared centroid distance.
- **No tangent for the start or the origin**: the start picks the maximum
  and the maximum does not move with it; the origin is frozen.
- **The solve's tolerance is the adjoint's**, 1e-11 of the right-hand side.
- **`F_ao^v` alone turns nothing**: `F_ij` is linear in it, κ is exactly
  zero.

## What the tests show

At the converged LMOs of the goldens (1e-12 rad), six seeded unit directions
in each argument and six in all three at once, two-point difference at step
1e-4, the largest elementwise error over the tangent's largest element, bar
1e-6. `C_loc^v`, `F_ij^v`, `D^{x,v}`:

| Molecule | along `C_val` | along the dipoles | along `F_ao`, `F_ij^v` alone | along all |
|---|---|---|---|---|
| `h2o` | 3.2e-8, 1.2e-8, 1.9e-8 | 2.4e-7, 1.8e-7, 3.0e-8 | 1.9e-11 | 3.1e-8, 1.8e-8, 1.5e-8 |
| `h2o_dimer` | 5.7e-8, 6.6e-8, 7.7e-8 | 5.4e-8, 7.6e-8, 6.4e-8 | 7.5e-11 | 6.3e-8, 3.5e-8, 3.6e-8 |
| `butane` | 3.8e-9, 2.4e-9, 1.9e-9 | 8.7e-8, 5.6e-8, 4.6e-8 | 2.0e-10 | 5.3e-9, 2.7e-9, 1.7e-9 |

By the step, `C_loc^v` along `C_val`, then along the dipoles: h² down to
1e-4, where the localizations' tolerance over h takes over. A dipole
direction's tangent is the turn alone and small, so it meets that first.

| Step | `h2o` | `h2o_dimer` | `butane` |
|---|---|---|---|
| 1e-2 | 3.1e-4, 1.7e-5 | 6.1e-4, 4.1e-6 | 2.2e-5, 4.3e-8 |
| 1e-3 | 3.1e-6, 1.6e-7 | 6.1e-6, 3.8e-8 | 2.2e-7, 8.9e-9 |
| 1e-4 | 3.2e-8, 2.4e-7 | 5.7e-8, 5.4e-8 | 3.8e-9, 8.7e-8 |
| 1e-5 | 1.5e-7, 1.1e-6 | 6.0e-8, 6.9e-7 | 7.3e-9, 1.4e-7 |

Against `localize_adjoint`, by the pairing over seeded `C̄_loc` and `F̄_ij`,
bar 1e-9 for the two solves' 1e-11: 9.9e-15 on `h2o`, 3.2e-11 on
`h2o_dimer`, 4.5e-11 on `butane`.
