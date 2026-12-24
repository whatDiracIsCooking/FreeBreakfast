# domain_adjoint — the fixed-rank domain's invariant adjoint to first order

`src/domain_adjoint.rs`, checked by `tests/domain_adjoint.rs` (#6109). The
method is `../../README.md`, "The Hessian", "The reverse tangents"; what is
differentiated is `../../mp2_gradient/notes/pao.md`'s invariant route.

## The equations

With `domain.md`'s frame, `V_k^v = V_x η`, `V_x^v = −V_k ηᵀ`,
`R^v = −½ R (Tᵀ S̃^v T)`, and `M = T̄ + 2 F̃_D T φ̄`:

    F̄̃^v = (T φ̄ Tᵀ)^v,
    M^v = T̄^v + 2 (F̃^v T φ̄ + F̃ T^v φ̄ + F̃ T φ̄^v),
    S̄̃^v = −½ (T A Tᵀ)^v + sym((V_x Y V_kᵀ)^v),   A = sym(Tᵀ M),

    Y N_k − N_x Y = B,   B = V_xᵀ M Rᵀ,
    Y^v N_k − N_x Y^v = B^v − Y N_k^v + N_x^v Y,
    B^v = V_xᵀ M^v Rᵀ − η V_kᵀ M Rᵀ + V_xᵀ M R^vᵀ,

`N_k = V_kᵀ S̃_D V_k` and `N_x = V_xᵀ S̃_D V_x`, diagonal at the reference and
moving by the whole blocks of `S̃_D^v`. Both equations divide by
`s_k − s_x`; the gap enters squared, and no gap inside a set enters.

## What the caller provides

`[T̄, T̄^v]` and `[φ̄, φ̄^v]`, the derivatives in `domain_tangent`'s frame, the
one `pno`'s tangents take `φ^v` in, and `φ̄^v` whole. `T̄` is at fixed φ, as
the gradient's. The result accumulates into a `PaosAdjoint`, the derivative
of the gradient's, and is frame-free.

The returned **asymmetry** is the antisymmetric part of
`(Tᵀ M)^v = (Tᵀ T̄)^v + (2 Tᵀ F̃_D T φ̄)^v` over the largest element of its two
terms and of the same two undifferentiated: rounding for an invariant energy,
along a translation too, where the tangent's own terms are rounding
(`notes/pairs_adjoint.md`, "The guards"). It sees a missing off-diagonal
`φ̄^v_ab` only times `ε_a − ε_b`, so not at all between two exactly degenerate
PAOs: there it is no check on `φ̄^v`.

## Decisions

- **It takes `DomainTangent`'s `Span`** and decomposes nothing: the gap error
  is `domain_tangent`'s, and this function cannot fail. The caller asserts
  the asymmetry, as with the gradient's.
- **`[X, X^v]` pairs** are one argument each.

## What the tests show

100 seeded domains a test, `../../mp2_gradient/tests/pao.rs`'s (overlap
eigenvalues from 1 to 1e-3 kept, the largest dropped 1e-4 below) and one in
six with nothing dropped, on its invariant energy; S̃ and F̃ moving at once.
Two-point difference of the adjoint at step 1e-8, over the tangent's largest
element, bar 1e-5; the two identities at 1e-8:

| Energies | `S̄̃^v` | `F̄̃^v` | `⟨a, H b⟩ − ⟨b, H a⟩` | asymmetry |
|---|---|---|---|---|
| separated | 1.8e-7 | 2.2e-7 | 8.8e-14 | 1.3e-14 |
| in exact pairs | 5.3e-7 | 3.2e-7 | 1.2e-13 | 5.1e-15 |

With `φ̄^v`'s diagonal alone the asymmetry is 8.0e-4 or more at separated
energies (bar: over 1e-4).

**The stencil.** The error falls as h² until the adjoint's rounding, over
the step, meets it (the worse of the two tests):

| h | 1e-6 | 1e-7 | 1e-8 | 1e-9 |
|---|---|---|---|---|
| `S̄̃^v` | 8.0e-5 | 8.0e-7 | 5.3e-7 | 6.3e-6 |
| `F̄̃^v` | 4.9e-5 | 5.0e-7 | 3.2e-7 | 6.1e-6 |
