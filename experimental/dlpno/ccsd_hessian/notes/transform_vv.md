# transform_vv — `(μ̃ ν̃|K)` and `(i j|K)` to first order, both ways

`src/transform_vv.rs`, checked by `tests/transform_vv.rs` (#6580). The method
is `../../README.md`, "The CCSD Hessian", "The two like-index transformations
to first order"; what is differentiated is
`../../ccsd/notes/transform_vv.md`'s `transform_like` and
`../../ccsd_gradient/notes/transform_vv.md`'s `transform_like_adjoint`.

## The equations

Per aux shell, with `C_K` either set's coefficients cut by the maps and `X̄^K`
the set's adjoint,

    J^{K,v} = C_Kᵀ I_K^v C_K + C_K^vᵀ I_K C_K + C_Kᵀ I_K C_K^v,
    C̄^v    = 2 (I_K C_K X̄^{K,v} + I_K^v C_K X̄^K + I_K C_K^v X̄^K),
    Γ_K^v  = C_K X̄^{K,v} C_Kᵀ + C_K^v X̄^K C_Kᵀ + C_K X̄^K C_K^vᵀ.

I and `X̄` enter linearly, and the function is called again with the
derivative in their place. **The coefficients do not**: they stand on both
sides of J and of Γ, so those two are quadratic in them, and a call with `C^v`
in C's place gives `C^vᵀ I C^v`. A function f at most quadratic in C has

    f'(C; C^v) = [f(C + s C^v) − f(C − s C^v)] / 2s

exactly, at any s. `C̄`, linear in C, obeys it too, so the one pair of calls
gives all three outputs.

## The surface

- `transform_like_tangent(at, at_v) -> PairIntegrals`: both sets, over the
  forward's lists; three transformations. `at` is the gradient's
  `LikeInputs`, `at_v` is `mp2_hessian::transform::TransformInputsTangent`,
  the same `(μν|K)^v`, `C_loc^v` and `P̃^v` that `transform_tangent` takes.
- `transform_like_adjoint_tangent(at, at_v, sets_bar, sets_bar_v, out)`: four
  adjoints, **added** to `out`, the gradient's `TransformAdjoint` of buffers,
  so one `C̄_loc^v`, `P̃̄^v` and `Γ^v` serve this and
  `transform_adjoint_tangent` in either order.

## Decisions

- **The difference and not a second body.** The mixed product `C^vᵀ I C`
  exists in neither function, and writing it is writing both again with their
  cuts. The two calls cost what the two terms would.
- **s makes `s C^v` as large as C**, so nothing cancels but rounding of J's
  own size, and is a power of two, so scaling rounds nothing. Each set has
  its own. Where `C^v` is zero the weight is too, and the terms are exact
  zeros.
- **The weights ride on `X̄`** backwards, in which the adjoint is linear, so
  the two calls add straight into `out` and hold no second Γ. The call with
  `I^v` does need one, for the Γ that is no part of the derivative, as
  `mp2_hessian`'s.

## Results

h2o_dimer (48 AOs), everything seeded and symmetric nowhere. Four-point
difference at step 1, which is exact for these cubics, each argument moved
alone and all together; the largest error over the largest element, bar
1e-10:

| Maps | `J^v` | `C̄^v` | `P̃̄^v` | `Γ^v` | left out |
|---|---|---|---|---|---|
| defaults, which cut nothing here | 8.5e-16 | 1.3e-15 | 1.2e-15 | 8.5e-16 | 0 |
| looser, the diagonal pairs alone | 6.9e-16 | 6.3e-16 | 8.4e-16 | 6.1e-16 | 252 |
| the same with `L(K→ν)` thinned | 8.3e-16 | 9.5e-16 | 9.1e-16 | 6.2e-16 | 119 827 |

"Left out" counts the elements of `C̄^v`, `P̃̄^v` and `Γ^v` outside the maps,
each exactly zero. With every derivative scaled by 1e-7 and by 1e7 the
tangents scale with it to 1.8e-15, bar 1e-13.

A planted mistake, the sign of the second call left out for the LMO set
backwards, fails both tests.
