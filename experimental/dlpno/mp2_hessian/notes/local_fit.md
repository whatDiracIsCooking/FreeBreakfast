# local_fit — a pair's exchange block to first order, both ways

`src/local_fit.rs`, checked by `tests/local_fit.rs` (#6101). The method is
`../../README.md`, "The Hessian", "The forward tangents" and "The reverse
tangents"; what is differentiated is `../../mp2/notes/local_fit.md`'s
`exchange_block` and `../../mp2_gradient/notes/local_fit.md`'s adjoint.

With `X_i = V⁻¹ B^iᵀ` (aux × PAO) over the pair's lists:

    K^v = B^{i,v} X_j + X_iᵀ (B^{j,v}ᵀ − V^v X_j),
    X_i^v = V⁻¹ (B^{i,v}ᵀ − V^v X_i),
    B̄^{i,v} = K̄^v X_jᵀ + K̄ X_j^vᵀ,   B̄^{j,v} = K̄^vᵀ X_iᵀ + K̄ᵀ X_i^vᵀ,
    V̄^v = −sym(X_i^v K̄ X_jᵀ + X_i K̄^v X_jᵀ + X_i K̄ X_j^vᵀ).

## The surface

- `PairFit::new(pair, slabs, paos, aux, metric)`: the Cholesky factor of
  `V_(ij)`, `[X_i, X_j]` and where the lists sit in the slabs. It depends on
  the reference alone.
- `fit.exchange_block_tangent(slabs_v, metric_v)`: `K^v`, no solve.
- `fit.exchange_block_adjoint_tangent(slabs_v, metric_v, [K̄, K̄^v], out_v)`:
  one solve, into a `FitAdjoint` of the derivatives.

`slabs_v` is `B^v`, one array an LMO in `Slab::values`' layout, as
`FitAdjoint::slabs` is, and `metric_v` the packed `V^v`.

## Decisions

- **The factor is a value of its own**, `PairFit`, and holds `X_i` too, which
  is as independent of v. A caller makes one a pair and direction and hands
  it from the forward to the reverse pass, or keeps them all for every
  direction: one fit is `n_aux² + 2 n_aux n_pao` numbers a pair.
- **The two functions cannot fail**: a metric block that is not positive
  definite is `PairFit::new`'s error, naming the pair.
- **A diagonal pair's one slab takes both sides**, is solved once, and
  `K̄^v` need not be symmetric, as in the gradient.
- **The contracts are always on**, as the gradient's.

## What the tests show

40 seeded pairs, one in four diagonal, κ(V) = 1e6; elementwise against the
five-point difference of `exchange_block` and `exchange_block_adjoint`, over
the tangent's largest element, bar 1e-6. The slabs' and `K̄`'s step is 1, the
metric's 1e-2 of its smallest eigenvalue. Worst:

| Moving | `K^v` | `B̄^v` | `V̄^v` |
|---|---|---|---|
| the slabs (exact) | 3.7e-15 | 2.4e-15 | 3.5e-15 |
| `K̄` (exact) | | 7.2e-16 | 8.2e-16 |
| the metric | 1.0e-7 | 7.0e-8 | 6.6e-8 |
| all at once | 4.8e-10 | 4.3e-10 | 1.0e-9 |

The metric's row is rounding, `ε κ` = 2e-10 of the function over a step that
changes it by little. In the joint direction every argument moves by about
1e-2 of itself, so a two-point difference truncates at 1e-4 (7.2e-5 seen),
which is why it is five points.

`⟨K̄, K^v⟩` against the gradient's adjoint paired with `(B^v, V^v)`: 9.7e-13
relative, bar 1e-11.
