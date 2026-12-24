# partials — the Hylleraas partials' derivative

`src/partials.rs`, checked by `tests/partials.rs` (#6095). The method is
`../../README.md`, "The Hessian", "The reverse tangents"; the partials are
`../../mp2_gradient/notes/residual.md`'s.

`partials_tangent(equations, [T, T^v], tangent)` is the product rule on, per
pair and per partner (X the partner's amplitudes as its term reads them):

    K̄ = 2 T̃,                       K̄^v = 2 T̃^v,
    f̄ = D[T] = T̃ᵀ T + T̃ Tᵀ,        f̄^v = M + Mᵀ,  M = T̃ᵀ T^v + T̃ T^vᵀ,
    S̄ = −F (T̃ᵀ S X + T̃ S Xᵀ),
    F̄_pq = −⟨S, T̃ᵀ S X⟩,  F̄_ii = F̄_jj = −⟨T̃, T⟩,  ⟨T̃, T⟩^v = 2 ⟨T̃, T^v⟩,

`F̄^v` half to each order, as `F̄` is. The result is a `Partials`.

## Decisions

- **The coefficients' tangent is `amplitudes`' `EquationsTangent`**, not a
  second type of slices: #6094 landed first, and the pair stage holds one.
- **`K^v` and `f^v` are not read**: the functional is linear in both, and
  their partials are functions of T alone.
- **`f̄^v` is symmetrized and doubled**, so it is symmetric to the bit; T̃^v's
  two products are the transpose of T^v's two and are not formed.
- **Nothing relies on stationarity**: T need not solve its equations.

## What the tests show

60 seeded sets of equations a row, half of them with a cutoff that skips
couplings, amplitudes random; the central difference of `partials` at step
1e-4, over the output's largest element, bar 1e-7. Worst:

| Moving | `K̄^v` | `f̄^v` | `S̄^v` | `F̄^v` |
|---|---|---|---|---|
| T | 2.4e-12 | 4.1e-12 | 1.9e-12 | 3.4e-11 |
| S | 0 | 0 | 5.9e-12 | 2.0e-11 |
| F | 0 | 0 | 6.1e-12 | 0 |
| all | 2.4e-12 | 4.1e-12 | 2.3e-8 | 5.5e-9 |

One at a time every output is at most quadratic, so the difference is exact
to rounding; together it truncates at h². `F̄^v` and each `f̄^v` are symmetric
within 1e-15 of their largest element. With T still,
`⟨a, ∂(partials)[b]⟩ − ⟨b, ∂(partials)[a]⟩` is 2.2e-16 of the pairing summed
in magnitude, bar 1e-12.
