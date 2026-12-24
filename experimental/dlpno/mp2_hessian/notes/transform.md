# transform — the sparse transformation and its adjoint to first order

`src/transform.rs`, checked by `tests/transform.rs` (#6102). The method is
`../../README.md`, "The Hessian", "The forward tangents"; what is
differentiated is `../../mp2/notes/transform.md`'s `transform` and
`../../mp2_gradient/notes/transform.md`'s `transform_adjoint`.

## The equations

Per aux shell, with `C_K` and `P̃_K` the coefficients the maps leave and
`w_K` the slabs' adjoints,

    B = C_Kᵀ I_K P̃_K,   h̄ = P̃_K w_K,
    C̄ = I_K h̄ᵀ,   P̃̄ = (I_Kᵀ C_K) w_Kᵀ,   Γ_K = C_K h̄.

B is linear in I, C and P̃; `C̄` in w, I and P̃; `P̃̄` in w, I and C; Γ in w, C
and P̃. Each derivative is the sum over its own three with one replaced:

| Replaced | `B^v` | `C̄^v` | `P̃̄^v` | `Γ^v` |
|---|---|---|---|---|
| `w^v` | | yes | yes | yes |
| `I^v` | yes | yes | yes | |
| `C^v` | yes | | yes | yes |
| `P̃^v` | yes | yes | | yes |

A column's number of terms is its function's number of arguments; a row is
one call of the function itself, `transform` for the first column and
`transform_adjoint` for the other three.

## The surface

- `TransformInputsTangent { eri, c, paos }`: `(μν|K)^v`, packed as
  `geometry`'s `IntegralsTangent::eri`, `C_loc^v` and `P̃^v`.
- `transform_tangent(at, at_v) -> Vec<Slab>`: three transformations, the
  slabs over the forward's own lists. `at` is the gradient's
  `TransformInputs`.
- `transform_adjoint_tangent(at, at_v, slabs_bar, slabs_bar_v, out)`: four
  adjoints, **added** to `out`, the gradient's `TransformAdjoint` of
  buffers, as `transform_adjoint` adds to it: `out.paos` may be the buffer
  the fit's or the projector's share is in already.

## Decisions

- **`(μν|K)^v` is stored, the integrals are not**: it goes through
  `eri3::PackedTensor`, and `at.eri` is the caller's block source, an
  `Eri3` in the code. So a direction computes the integrals five times, two
  forwards and three backwards, and nothing three-index but `I^v`, `Γ^v`
  and the scratch below is held.
- **An output a replaced argument does not reach is dropped.** The adjoint
  returns all three outputs together, so three of the four calls form one
  that is no part of the derivative (the table's empty cells). It goes to a
  scratch buffer, for `I^v` a Γ of 23 MB on butane and 160 MB on octane,
  freed before the next call. A variant of the adjoint that skips an output
  would save it and a product a shell, and would be a second copy.
- **The maps are frozen**, so each call cuts its term as the forward does
  and an element outside them stays exactly zero.

## Results

Seeded random arguments and derivatives, host only. (a) is the four-point
difference with every argument moved together, at step 1: a cubic, which
four points differentiate exactly and three do not. Largest error over the
largest element, bar 1e-10. (b) is `⟨w, B^v⟩` against
`⟨C̄, C^v⟩ + ⟨P̃̄, P̃^v⟩ + ⟨Γ, I^v⟩`, bar 1e-11 relative.

| Case | `B^v` | `C̄^v` | `P̃̄^v` | `Γ^v` | (b) | left out |
|---|---|---|---|---|---|---|
| h2o_dimer, default maps | 7.5e-16 | 1.0e-15 | 1.4e-15 | 5.6e-16 | 4.5e-14 | 0 |
| butane, default maps | 1.6e-15 | 2.7e-15 | 2.2e-15 | 7.9e-16 | 1.6e-13 | 0 |
| h2o, four seeded cut maps, worst | 4.7e-16 | 9.4e-16 | 8.1e-16 | 6.0e-16 | 1.6e-14 | 15 441 or more |

"Left out" counts the elements of `C̄^v`, `P̃̄^v` and `Γ^v` outside the maps,
each exactly zero. The default maps leave none out on these molecules, so
the cut maps are what tests that.
