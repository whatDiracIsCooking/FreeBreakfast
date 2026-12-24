# localize_adjoint — the localization's adjoint to first order

`src/localize_adjoint.rs`, checked by `tests/localize_adjoint.rs` (#6110).
The method is `../../README.md`, "The Hessian", "The reverse tangents"; what
is differentiated is `../../mp2_gradient/notes/localize.md`'s
`localize_adjoint`, whose formulas and signs these are.

## The surface

- `localize_adjoint_tangent(localized, dipoles, nao, f_ao, inputs_v,
  localized_v, bar, bar_v, out_v)`: the adjoint's arguments, the inputs'
  tangents, `localize_tangent`'s result for them (`localize.md`), and
  `C̄_loc`, `F̄_ij` with their derivatives, each a `LocalizedAdjoint`. The
  targets are `../mp2_gradient`'s own `LocalizeAdjoint`, borrowed, so
  `C̄_val^v` lands in the valence columns of a whole `C̄_occ^v`.
- `hessian_vector_tangent(d, d_v, n, z)`: `H^v z` at fixed z.

## The equations

`C̄₁ = C̄_loc + 2 F_ao C_loc F̄` and `Λ = C_locᵀ C̄₁`, with `C̄₁^v` and `Λ^v` the
product rule. The solve and its derivative:

    H z = −(Λ_ji − Λ_ij),
    H z^v = −(Λ_ji − Λ_ij)^v − H^v z.

`D̄(z, D)`, the adjoint of the LMO dipoles, is linear in each argument, so
`D̄^v = D̄(z^v, D) + D̄(z, D^v)`. With `C̄₂ = C̄₁ + 2 Σ_x M^x C_loc D̄^x`:

    M̄^{x,v} = sym[(C_loc^v D̄ + C_loc D̄^v) C_locᵀ + C_loc D̄ C_loc^vᵀ],
    F̄_ao^v  = the same with F̄ for D̄,
    C̄_val^v = C̄₂^v Uᵀ + C̄₂ Aᵀ Uᵀ,

since `U^v = U A(κ)`. No derivative of the terms in `Q_ij` appears: the
gradient drops them because `Q_ij = 0`, which holds all along the path.

## Decisions

- **`H^v z` is a polarization**, no third derivative written by hand. H is
  quadratic in D, so `(H[D + s D^v] − H[D − s D^v]) z / 2s` is exact at any
  s; `s = |D| / |D^v|` makes the two parts of one size, and a small or large
  `D^v` loses no digits.
- **z is solved for again**, once a direction. `localize_adjoint` does not
  return it; the solve is over 78 unknowns on butane.
- **Both solves are at the adjoint's tolerance**, 1e-11 of the right-hand
  side. A Hessian that is not negative definite is `boys::solve`'s error,
  the targets untouched.

## What the tests show

`H^v z` on 60 seeded D and `D^v`, n in 2..=13, `D^v` from 1e-4 to 1e2 of D
in size: 1.2e-15 from the exact stencil, at a step not the function's own
(bar 1e-12).

At the converged LMOs of the goldens (1e-12 rad), six seeded draws of
`C̄_loc`, `F̄_ij` and a unit direction a row, two-point difference of
`localize_adjoint` at step 1e-4, the largest elementwise error over the
tangent's largest element, bar 1e-6. `C̄_val^v`, `M̄^v`, `F̄_ao^v`:

| Along | `h2o` | `h2o_dimer` | `butane` |
|---|---|---|---|
| `C_val` | 5.6e-8, 1.2e-7, 2.1e-8 | 2.9e-7, 3.9e-7, 7.6e-8 | 9.8e-9, 1.7e-8, 3.0e-9 |
| dipoles | 6.4e-8, 8.1e-8, 1.0e-7 | 1.6e-7, 1.4e-7, 1.0e-7 | 5.0e-8, 5.5e-8, 6.6e-8 |
| `F_ao` | 3.3e-11, 8.3e-11, 0 | 1.2e-7, 8.4e-8, 0 | 4.2e-10, 5.1e-10, 0 |
| all three | 8.5e-8, 7.1e-8, 5.1e-8 | 4.9e-7, 3.4e-7, 2.0e-7 | 1.5e-8, 2.8e-8, 2.5e-9 |
| all three, `C̄_loc` and `F̄_ij` moving too | 8.7e-8, 1.1e-7, 4.5e-8 | 3.5e-7, 3.3e-7, 1.2e-7 | 1.1e-8, 9.1e-9, 1.3e-9 |

By the step, all three moving, `C̄_val^v` then `M̄^v`: h², so the dimer's
4.9e-7 is the difference's truncation and not a term.

| Step | `h2o` | `h2o_dimer` | `butane` |
|---|---|---|---|
| 1e-2 | 8.7e-4, 7.2e-4 | 4.9e-3, 3.4e-3 | 2.1e-5, 7.6e-5 |
| 1e-3 | 8.7e-6, 7.2e-6 | 4.9e-5, 3.4e-5 | 2.1e-7, 7.6e-7 |
| 1e-4 | 8.5e-8, 7.1e-8 | 4.9e-7, 3.4e-7 | 1.5e-8, 2.8e-8 |
| 1e-5 | 9.3e-8, 1.4e-7 | 8.8e-8, 6.7e-8 | 3.5e-8, 7.5e-8 |

The Hessian-vector product of a seeded linear functional of `(C_loc, F_ij)`
is symmetric to 5.9e-14 on `h2o`, 3.3e-11 on `h2o_dimer` and 5.7e-11 on
`butane` (bar 1e-8), relative to the largest term of either pairing.
